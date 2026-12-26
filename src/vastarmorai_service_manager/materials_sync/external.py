"""Officially linked WeChat content, kept separate from first-party absence observations."""
from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import CancelledError
from dataclasses import dataclass
from datetime import date
import json
import logging
import re
from time import time
import tomllib
from typing import TYPE_CHECKING

import anyio

from vastarmorai_mcp_materials import official_copies, vector_store
from vastarmorai_mcp_materials.materials import parse_document

from .. import state
from . import adapters, assets, external_wechat as wx
from .adapters.contracts import ORIGIN
from .fetcher import BudgetExceeded, Fetcher, WechatStopped, WechatWait
from .ordered import _Pending, _tasks
from .schema import encode, fingerprint
from .verification import Rendered

if TYPE_CHECKING:
    from .engine import _Round


@dataclass(frozen=True)
class Feed:
    menu: str
    name: str
    folder: str
    catalog: str
    kind: str

    @property
    def path(self) -> str:
        return self.folder + "/index.md"


@dataclass(frozen=True)
class _Collected:
    key: str
    path: str
    url: str
    article: wx.Article
    final_url: str
    html_digest: str
    facts: dict
    digest: str
    gaps: list[dict]
    interrupted_images: list[str]


_FEEDS = (
    Feed("catalog:support", "技术支持", "ServiceSupport/TechnicalSupport",
         "technical_support_catalog", "technical_support_article"),
    Feed("catalog:media", "产品评测", "SocialMedia/ProductReviews", "product_review_catalog", "product_review_entry"),
    Feed("catalog:media", "产品视频", "SocialMedia/ProductVideos", "product_video_catalog", "product_video_entry"),
    Feed("catalog:media", "社群服务", "SocialMedia/CommunityService", "", "community_service"),
)
_CHANGED = "微信文章或原件已变化，旧内容暂停引用"
_DETACHED = "官网不再关联此微信资料，旧内容暂停引用"
_HISTORICAL = "本轮未重新核验微信正文，仅可参考标注日期的历史证据。"
_PARTIAL = "微信专辑目录不完整，已排除有冲突或已撤回的条目，无法确认最新一篇。"
_LIMIT = "外链采集预算不足，待下次补采"
_STOPPED = "微信访问受限，本轮后续图片待补采"
_INCOMPLETE = "前一张微信图片未完成核验，待下次补采"


class _Report(dict):
    """Queue state is private and deliberately excluded from the persisted JSON report."""
    cursor: dict | None = None


def _cache(repository, uid: str):
    return vector_store.cache_path(repository.path).with_name(f"materials-wechat-{uid}.json")


def committed(repository, report: dict) -> None:
    """Called after the publisher and task transaction succeeded. Lost progress is replayable."""
    cursor = getattr(report.get("external"), "cursor", None)
    if cursor:
        try:
            head = repository.head()
            path = _cache(repository, head.uuid)
            previous = state.read_json(path)
            if previous is not None and (previous.get("uuid") != head.uuid
                                         or previous.get("cache") != "materials-wechat"):
                raise ValueError("外链缓存不属于当前资料库")
            if head.uuid == cursor["uuid"]:
                state.write_json(path, {**cursor, "cache": "materials-wechat", "version": head.active})
        except (OSError, ValueError, RecursionError):
            logging.getLogger(__name__).warning("外链补采进度未保存，下一轮将重新核对归属")


def _identity(url: str) -> str:
    try:
        return wx.identity(url)
    except ValueError:
        return ""


def _fingerprint(value) -> str:
    return fingerprint(encode(value).encode())


def _render(path, metadata, body) -> Rendered:
    def field(value):
        return value.isoformat() if isinstance(value, date) else json.dumps(value, ensure_ascii=False)

    fields = "\n".join(f"{name} = {field(value)}" for name, value in metadata.items())
    raw = f"+++\n{fields}\n+++\n\n{body.strip()}\n"
    doc = parse_document(path, raw)
    return Rendered(raw, doc.body, doc.metadata["source_status"] != "body_verified", doc.metadata)


def _archived(edition, path):
    """Read the actual TOML. The retrieval view adds the share card URL and hides video prose."""
    raw = edition.snapshot.documents[path]
    header, body = re.split(r"\r?\n\+\+\+[ \t]*\r?\n", raw, maxsplit=1)
    return tomllib.loads(header[3:]), body


def _bindings(crawl: _Round):
    """Index legacy URLs by stable ID. A manifest disagreement is never resolved by title."""
    manifest = crawl.repository.maintenance("source-manifest").get("wechat", {})
    lookup = {row["document_path"]: row["identity"] for row in manifest.get("articles", ())}
    published = defaultdict(set)
    for row in manifest.get("articles", ()):
        for membership in row.get("memberships", ()):
            if value := _date(membership.get("published_date")):
                published[row["identity"]].add(value)
    bindings = defaultdict(list)
    for edition in crawl.history:
        for feed in _FEEDS:
            for path, doc in edition.manual.get(feed.kind, {}).items():
                key = _identity(doc.metadata["source_url"])
                if key.count("|") != 3:
                    continue
                stored = edition.sources[path].get("wechatIdentity")
                verified = stored or lookup.get(path, key)
                bindings[key].append((edition, doc, verified == key))
    return bindings, published


def _date(value):
    try:
        return date.fromisoformat(str(value)).isoformat()
    except ValueError:
        return None


def _changed(entry, doc, previous_dates):
    if entry.title and entry.title != " ".join(doc.title.split()):
        return True
    existing = doc.metadata.get("published_date") or (doc.video_details or {}).get("publishedDate")
    dates = {value} if (value := _date(existing)) else previous_dates
    return bool(entry.published and dates and dates != {entry.published})


def _album_content(feed, root, entries):
    links = [wx.endpoint(e.key) for e in entries]
    rows = [f"- {e.published} [{e.title}]({link})" for e, link in zip(entries, links, strict=True)]
    body = f"# {feed.name}\n\n专辑目录仅证明标题、发布日期和入口。\n\n" + "\n".join(rows)
    return links, body, _fingerprint([root, body])


def _partial_album(source):
    return bool(source.get("albumFingerprint") and source["albumFingerprint"] != source.get("fingerprint"))


def _archived_albums(edition):
    """Only the dated roster itself can attest to historical article membership."""
    for feed in _FEEDS:
        if not feed.catalog:
            continue
        for path, doc in edition.manual.get(feed.catalog, {}).items():
            source = edition.sources[path]
            members = set(source.get("facts", {}).get("members", ()))
            members.update(_identity(u) for u in doc.metadata.get("related_urls", ()))
            verified = None
            if path not in edition.snapshot.restrictions and doc.metadata.get("source_status") == "body_verified":
                verified = _date(source.get("verifiedDate")) or _date(doc.metadata.get("verified_at"))
            yield path, feed, _identity(doc.source_url), members, verified


def _membership_warning(feed, verified):
    when = f"上次核验日期为 {verified}" if verified else "上次核验日期未知"
    return f"微信「{feed.name}」归属本轮未能核验，{when}。"


def _previous_groups(doc, key):
    roots = {root for u in doc.metadata.get("related_urls", ()) if (root := _identity(u)).count("|") == 1}
    if doc.metadata["page_type"] == "community_service":
        roots.add(key)
    return roots


class Batch:
    def __init__(self, crawl: _Round, fetcher: Fetcher):
        self.crawl = crawl
        self.fetcher = fetcher
        self.start = fetcher.requests, fetcher.bytes
        self.when = crawl.now.isoformat()
        self.date = crawl.now.date().isoformat()
        self.report = _Report(complete=True, albums=0, memberships=0, articles=0, verified=0, images=0, videos=0,
                              blocked=0, pending=0, issueCount=0, issues=[], requests=0, bytes=0)
        self.changes, self.sources, self.links, self.assets = {}, {}, {}, {}
        self.entries: dict[str, wx.Entry] = {}
        self.catalogs: dict[str, list[wx.Entry]] = {}
        self.album_digests: dict[str, str] = {}
        self.withdrawn_albums: set[str] = set()
        self.catalog_owners = defaultdict(list)
        self.excluded: set[str] = set()
        # A withdrawn article can predate its first local document. Keep this
        # observation independent of album membership, active version and cursor.
        self.withdrawn_articles = {
            key for url in crawl.withdrawn
            if url.startswith("https://mp.weixin.qq.com/s?") and (key := _identity(url))
            and wx.endpoint(key) == url
        }
        self.previously_excluded = self.withdrawn_articles.copy()
        self.article_observations: dict[str, bool] = {}
        self.reverified: set[str] = set()
        self.collected: list[_Collected] = []
        self.groups: dict[str, dict[str, Feed]] = defaultdict(dict)
        self.roots: dict[str, Feed] = {}
        self.failed: set[str] = set()
        self.unavailable_images: set[str] = set()
        self.owners = defaultdict(list)
        self.ambiguous: set[str] = set()
        self.priority: set[str] = set()
        self.held: set[str] = set()
        self.bindings = {}
        self.unresolved: set[Feed] = set()
        self.unassigned: set[str] = set()
        self.group_warnings: dict[str, str] = {}
        self.uid = crawl.snapshot.head.uuid
        self.cursor = {}
        self.retry = {}
        self.photos = {}
        self.next_album = None
        self.exhausted = False
        self.restrictions = defaultdict(dict)
        self.membership_edits = set()
        self.limits = defaultdict(dict)

    def merge(self, changes, sources, links, downloaded):
        changes.update(self.changes)
        sources.update(self.sources)
        links.update(self.links)
        downloaded.update(self.assets)

    def _issue(self, url, reason, *, blocked=False):
        self.report["complete"] = False
        self.report["blocked"] += int(blocked)
        self.report["issueCount"] += 1
        if len(self.report["issues"]) < 100:
            self.report["issues"].append({"url": url, "reason": reason})

    def _restrict(self, edition, path, reason):
        if path in self.restrictions[edition]:
            return
        if path not in edition.blocked and path not in edition.snapshot.restrictions and edition is self.crawl.active:
            self.crawl._report(path, "restricted", reason, edition.sources[path].get("url", ORIGIN + "/"),
                               external=True)
        if edition is self.crawl.active and path in self.membership_edits:
            # An unverified membership edit may not undo a later article withdrawal.
            self.changes.pop(path, None)
        self.restrictions[edition][path] = reason

    def _flush(self):
        # All retained copies and their citations must be blocked in the same transaction.
        if self.restrictions or self.limits or self.article_observations:
            self.crawl._restrict(self.restrictions, memberships=self.limits, withdrawn=self.article_observations)
            self.restrictions.clear()
            self.limits.clear()
            self.article_observations.clear()

    def _write(self, path, raw, source, *, force=False):
        old = self.crawl.snapshot.documents.get(path)
        self.sources[path] = source
        if not force and old == raw and path not in self.crawl.snapshot.restrictions and path not in self.crawl.active.blocked:
            return
        self.changes[path] = raw
        self.crawl._report(path, "changed" if old else "added", "微信官方关联资料更新", source["url"], external=True)

    def _warn(self, path, *, attempted=True):
        if path in self.crawl.sources:
            source = self.sources.setdefault(path, self.crawl.sources[path].copy())
            source["warning"] = _HISTORICAL + self.group_warnings.get(path, "")
            if _partial_album(source):
                source["warning"] += _PARTIAL
            source.pop("bodyCheckedAt", None)
            if attempted:
                source["lastAttemptAt"] = self.when

    def _menu_unavailable(self):
        # A homepage outage is not a new membership observation. Reconstruct the
        # dates from retained rosters without changing restrictions or the queue.
        active = self.crawl.active
        albums, dates = {}, {}
        for path, feed, root, members, verified in _archived_albums(active):
            albums[root] = feed
            dates.update({(root, member): verified for member in members})
            self._warn(path, attempted=False)
        for feed in _FEEDS:
            for path, doc in active.manual.get(feed.kind, {}).items():
                if key := _identity(doc.metadata.get("source_url", "")):
                    self.group_warnings[path] = "".join(
                        _membership_warning(albums.get(root, feed), dates.get((root, key)))
                        for root in sorted(_previous_groups(doc, key))
                    )
                    self._warn(path, attempted=False)

    def _exclude(self, key, *, observed=False):
        # A new article may have no local document to propagate a restriction from.
        if observed:
            self.article_observations[wx.endpoint(key)] = True
        self.excluded.add(key)
        self.photos.pop(key, None)
        for edition, path in self.catalog_owners[key]:
            self._restrict(edition, path, "微信专辑条目存在冲突或已撤回，旧目录暂停引用")

    def _load(self):
        try:
            stored = state.read_json(_cache(self.crawl.repository, self.uid)) or {}
        except (ValueError, OSError, RecursionError):
            return
        if stored.get("uuid") != self.uid or stored.get("cache") != "materials-wechat":
            return
        retry = stored.get("retry")
        if isinstance(retry, dict):
            now = int(time())
            self.retry = {key: at for key, at in retry.items()
                          if type(at) is int and now < at <= now + 3600}
        if stored.get("version") == self.crawl.snapshot.version:
            self.cursor = stored

    def _paused(self, key):
        return self.retry.get(key, 0) > time()

    def _stopped(self):
        return self.fetcher.wechat_stopped or self.exhausted

    def _resume_photos(self):
        """Keep an unvisited sibling's cursor only while its exact article and image are still eligible."""
        previous = self.cursor.get("photos")
        if not isinstance(previous, dict):
            return
        active = self.crawl.active
        for key, marker in previous.items():
            if not isinstance(marker, str) or key in self.excluded:
                continue
            for edition, doc, _ in self.bindings.get(key, ()):
                path = doc.relative_path
                if edition is not active or path in active.snapshot.restrictions or path in active.blocked:
                    continue
                images = active.sources[path].get("facts", {}).get("description_images", ())
                if any(marker == _fingerprint(url) for url in images):
                    self.photos[key] = marker
                break

    def _stop_on(self, key, error):
        if isinstance(error, wx.Blocked):
            # Start the cooldown when the response arrives, even if the
            # coordinator is still waiting for an earlier picture.
            self.fetcher.wechat_stopped = True
            self.retry[key] = int(time()) + 900
        elif isinstance(error, BudgetExceeded):
            self.exhausted = True

    def _roots(self, menus):
        for name in ("catalog:support", "catalog:media"):
            feeds = {f.name: f for f in _FEEDS if f.menu == name}
            if name not in menus or not menus[name].facts.get("entries"):
                self.unresolved.update(feeds.values())
                self._issue(ORIGIN + "/", "官网首页未取得完整的服务支持和社群媒体栏目")
                continue
            for entry in menus[name].facts.get("entries", ()):
                if not isinstance(entry, dict) or not isinstance(entry.get("url"), str):
                    self._issue(ORIGIN + "/", "官网微信栏目入口不完整")
                    self.unresolved.update(feeds.values())
                    continue
                feed = feeds.get(entry.get("title"))
                if not feed:
                    if entry["url"].startswith("https://mp.weixin.qq.com/"):
                        self._issue(ORIGIN + "/", f"未识别微信栏目 {str(entry.get('title', ''))[:100]}")
                        if key := _identity(entry["url"]):
                            self.unassigned.add(key)
                    continue
                key = _identity(entry["url"])
                if not key or (key.count("|") == 1) != bool(feed.catalog) or key in self.roots or feed in self.roots.values():
                    self._issue(ORIGIN + "/", f"{feed.name}微信入口暂未适配")
                    self.unresolved.add(feed)
                    continue
                self.roots[key] = feed

    def _uncertain(self, root, feed):
        return root in self.failed or (root not in self.roots and (feed in self.unresolved or root in self.unassigned))

    def _catalog(self, feed, root, entries):
        path, url = feed.path, wx.endpoint(root)
        excluded = [e.key for e in entries if e.key in self.excluded]
        entries = [e for e in entries if e.key not in self.excluded]
        links, body, digest = _album_content(feed, root, entries)
        prior = self.crawl.sources.get(path, {})
        for edition in self.crawl.history:
            if path in edition.sources and (not entries or edition.sources[path].get("fingerprint") != digest):
                self._restrict(edition, path, "微信专辑目录已更新，旧目录暂停引用")
        if not entries:
            # No artificial empty article or catalogue. The durable article
            # observation also covers restart, rollback and single-version export.
            return
        # A filtered list can have exactly the same visible digest as a complete
        # older edition. Latest-publication queries require the complete roster.
        observation = dict(checkedAt=self.when, albumFingerprint=self.album_digests[root],
                           excludedMembers=excluded, warning=_PARTIAL if excluded else "")
        if prior.get("fingerprint") == digest:
            self._write(path, self.crawl.snapshot.documents[path], {**prior, **observation})
            return
        metadata = dict(title=feed.name, source_url=url, section=path.split("/")[0], page_type=feed.catalog,
                        collected_at=self.date, verified_at=self.date, last_checked_at=self.date,
                        language="zh-CN", related_urls=links, asset_urls=[], source_status="body_verified",
                        transcription_status="not_required", coverage_notes=["仅列出无冲突的专辑条目，不代表正文已核验。"])
        self._write(path, _render(path, metadata, body).raw,
                    dict(url=url, finalUrl=url, locator="js_album_item", fingerprint=digest,
                         facts={"members": [e.key for e in entries]}, **observation))

    async def _roster(self):
        order = [key for key, f in self.roots.items() if f.catalog]
        first = self.cursor.get("nextAlbum")
        if first in order:
            split = order.index(first)
            order = order[split:] + order[:split]
        for index, root in enumerate(order):
            if self.fetcher.cancelled():
                raise CancelledError
            if self._stopped():
                # These albums supplied no membership evidence. In particular,
                # never mistake a skipped album for a detached one.
                self.failed.update(order[index:])
                break
            feed = self.roots[root]
            url = wx.endpoint(root)
            if self._paused(root):
                self.failed.add(root)
                self._issue(url, "微信专辑仍在访问退避期", blocked=True)
                self.next_album = order[(index + 1) % len(order)]
                continue
            before = self.fetcher.requests
            try:
                entries = await wx.album(self.fetcher, root)
            except wx.Withdrawn as exc:
                self.withdrawn_albums.add(root)
                self._issue(url, f"微信专辑首页已撤下，{exc}")
                continue
            except ValueError as exc:
                self.failed.add(root)
                self._warn(feed.path, attempted=self.fetcher.requests > before)
                self._issue(url, _LIMIT if isinstance(exc, BudgetExceeded) else str(exc),
                            blocked=isinstance(exc, wx.Blocked))
                self._stop_on(root, exc)
                if isinstance(exc, (wx.Blocked, BudgetExceeded, WechatWait, WechatStopped)):
                    # A long album can consume the whole remaining budget before its second page.
                    advance = isinstance(exc, wx.Blocked) or self.fetcher.requests > before
                    self.next_album = order[(index + int(advance)) % len(order)]
                continue
            self.report["albums"] += 1
            self.report["memberships"] += len(entries)
            self.catalogs[root] = entries
            self.album_digests[root] = _album_content(feed, root, entries)[2]
        # Rotation must not change the canonical path or tool of a shared article.
        for root, feed in self.roots.items():
            if not feed.catalog:
                self.groups[root][root] = feed
                self.entries.setdefault(root, wx.Entry(root))
            for entry in self.catalogs.get(root, ()):
                if (other := self.entries.get(entry.key)) and other.title and other != entry:
                    self.ambiguous.add(entry.key)
                    self._issue(wx.endpoint(entry.key), "微信多专辑标题或日期不一致")
                self.entries[entry.key] = entry
                self.groups[entry.key][root] = feed

    def _reconcile(self):
        historical = defaultdict(dict)
        dates = {}
        for edition in self.crawl.history:
            for path, feed, root, members, verified in _archived_albums(edition):
                historical[edition][root] = feed
                source = edition.sources[path]
                if _partial_album(source):
                    if not source.get("warning"):
                        # Older databases did not distinguish a partial list in the MCP view.
                        self._restrict(edition, path, _PARTIAL)
                    if edition is self.crawl.active:
                        self.previously_excluded.update(source.get("excludedMembers", ()))
                        if root in self.catalogs and "excludedMembers" not in source:
                            self.previously_excluded.update(e.key for e in self.catalogs[root] if e.key not in members)
                if self._uncertain(root, feed):
                    if edition is self.crawl.active:
                        self._warn(path, attempted=False)
                elif root in self.withdrawn_albums or root not in self.roots:
                    self._restrict(edition, path, _DETACHED)
                elif (root in self.album_digests
                      and source.get("albumFingerprint", source.get("fingerprint")) != self.album_digests[root]):
                    # A complete roster is authoritative even if the first article request is cancelled.
                    self._restrict(edition, path, "微信专辑目录已更新，旧目录暂停引用")
                for member in members:
                    self.catalog_owners[member].append((edition, path))
                    if edition is self.crawl.active:
                        dates[root, member] = verified
        for key, bindings in self.bindings.items():
            confirmed = self.groups.get(key, {})
            if len({d.relative_path for _, d, _ in bindings}) > 1 or not all(ok for _, _, ok in bindings):
                self.ambiguous.add(key)
                self._issue(wx.endpoint(key), "微信来源身份无法唯一匹配")
            for edition, doc, _ in bindings:
                path = doc.relative_path
                previous = _previous_groups(doc, key)
                row = self.entries.get(key)
                if (key in self.withdrawn_articles and edition is self.crawl.active
                        and path not in edition.snapshot.restrictions and path not in edition.blocked):
                    # A cancellation or failed preload must not erase a withdrawal.
                    # Only a re-collected article in an already published version
                    # can release the observation, never a directory row alone.
                    source = edition.sources[path]
                    if source.get("wechatIdentity") == key and source.get("htmlSha256"):
                        self.previously_excluded.discard(key)
                        self.article_observations[wx.endpoint(key)] = False
                if key in self.ambiguous:
                    self._restrict(edition, path, "微信文章身份或标题有冲突，暂停引用")
                elif row and _changed(row, doc, self.published[key]):
                    self._restrict(edition, path, _CHANGED)
                    if edition is self.crawl.active:
                        self.priority.add(key)
                else:
                    # Keep only the memberships whose own evidence was inconclusive.
                    # A complete album always takes precedence over its archived roster.
                    groups = dict(confirmed)
                    original_feed = next(f for f in _FEEDS if f.kind == doc.metadata["page_type"])
                    for root in sorted(previous - confirmed.keys()):
                        feed = historical[edition].get(root, self.roots.get(root, original_feed))
                        if self._uncertain(root, feed):
                            groups[root] = feed
                    if not groups and (previous or original_feed not in self.unresolved):
                        self._restrict(edition, path, _DETACHED)
                        continue
                    if edition is self.crawl.active:
                        self.group_warnings[path] = "".join(
                            _membership_warning(groups[root], dates.get((root, key)))
                            for root in sorted(groups.keys() - confirmed.keys())
                        )
                        self._warn(path, attempted=False)
                    if groups and path not in edition.snapshot.restrictions:
                        self._limit(edition, doc, groups)
                        if row and edition is self.crawl.active:
                            self.groups[key] = groups
                            self._membership(path, doc, key)
        for key in self.ambiguous:
            self._exclude(key, observed=True)
        self._flush()

    def _limit(self, edition, doc, groups):
        """Remove obsolete aliases immediately, including on editions that can be exported or reactivated."""
        path = doc.relative_path
        metadata, body = _archived(edition, path)
        old = metadata.get("wechat_categories", [doc.category])
        current = {f.folder.split("/")[0] for f in groups.values()}
        allowed = [category for category in old if category in current]
        if not allowed:
            self._restrict(edition, path, _DETACHED)
            return
        previous = metadata.get("related_urls", [])
        links = [u for u in previous if (key := _identity(u)).count("|") != 1 or key in groups]
        if old == allowed and previous == links:
            return
        raw = edition.snapshot.documents[path]
        metadata.update(wechat_categories=allowed, related_urls=links)
        self.limits[edition.snapshot.version][path] = raw, _render(path, metadata, body).raw

    def _membership(self, path, doc, key):
        """A surviving membership can keep the verified, dated article without its detached album."""
        groups = self.groups[key]
        metadata, body = _archived(self.crawl.active, path)
        previous = metadata.get("related_urls", ())
        urls = [wx.endpoint(k) for k, f in groups.items() if f.catalog]
        categories = sorted({f.folder.split("/")[0] for f in groups.values()})

        def is_album(url):
            return _identity(url).count("|") == 1

        published = self.entries[key].published
        if published and not _date(metadata.get("published_date")):
            metadata["published_date"] = published
        elif ({_identity(u) for u in previous if is_album(u)} == {_identity(u) for u in urls}
                and sorted(doc.metadata.get("wechat_categories", [doc.category])) == categories):
            return
        metadata.update(wechat_categories=categories,
                        related_urls=[u for u in previous if not is_album(u)] + urls)
        source = {**self.sources[path], "wechatIdentity": key, "url": metadata["source_url"]}
        if source.get("verifiedDate"):
            metadata["verified_at"] = source["verifiedDate"]
        self._write(path, _render(path, metadata, body).raw, source)
        self.membership_edits.add(path)

    def _target(self, entry: wx.Entry):
        feed = next(iter(self.groups[entry.key].values()))
        for edition, doc, _ in self.bindings.get(entry.key, ()):
            if edition is self.crawl.active or (doc.relative_path not in self.crawl.snapshot.documents
                                                and doc.relative_path not in self.changes):
                return doc.relative_path, doc.metadata["source_url"]
        name = _fingerprint(entry.key)[:24]
        path = feed.folder + f"/wechat-{name}.md" if feed.catalog else feed.path
        return path, wx.endpoint(entry.key)

    def _observe_image(self, url, digest):
        # Shared bytes may belong to more than one article. Recheck all owners,
        # even when a second article is still waiting behind an access challenge.
        for edition, path in self.owners[url]:
            if edition.originals[url]["sha256"] != digest:
                self._restrict(edition, path, _CHANGED)
        self._flush()

    async def _image_window(self, queue, prepare, consume):
        """Bound both in-flight requests and completed responses waiting for their turn."""
        slots: deque[_Pending[assets.Original]] = deque()
        width = min(2, self.fetcher.limits.max_in_flight)
        barrier = None
        try:
            async with _tasks() as group:
                while queue or slots:
                    if self.fetcher.cancelled():
                        raise CancelledError
                    while queue and len(slots) < width and not barrier and not self._stopped():
                        # A completed sibling might already contain a gap.
                        if slots and slots[0].ready.is_set():
                            break
                        slot = _Pending[assets.Original](queue.popleft())
                        group.start_soon(slot.run, prepare)
                        slots.append(slot)
                    if not slots:
                        break
                    await slots[0].ready.wait()
                    if self.fetcher.cancelled():
                        raise CancelledError
                    barrier = consume(slots.popleft(), barrier)
        except (CancelledError, anyio.get_cancelled_exc_class()):
            for slot in slots:
                if not slot.ready.is_set():
                    continue
                if isinstance(slot.value, assets.Original):
                    self._observe_image(slot.url, slot.value.metadata["sha256"])
                elif isinstance(slot.value, (wx.Withdrawn, assets.InvalidOriginal)):
                    self._observe_image(slot.url, None)
            raise
        return barrier

    async def _images(self, key, article):
        client = wx.Images(self.fetcher)
        ids = {url: _fingerprint(url) for url in article.images}
        first = self.photos.pop(key, None)
        images = list(ids)
        start = next((i for i, url in enumerate(images) if ids[url] == first), None)
        order = images[start:] + images[:start] if start is not None else images
        gaps = {}
        eligible = []
        resume = None
        for offset, url in enumerate(order):
            if self._paused(ids[url]):
                gaps[url] = "微信图片仍在访问退避期"
                resume = resume or order[(offset + 1) % len(order)]
            elif url in self.unavailable_images:
                gaps[url] = "微信原件已失效"
            else:
                eligible.append(url)
        queue = deque(url for url in eligible if url not in self.assets)

        async def prepare(url):
            if self.exhausted:
                raise BudgetExceeded(_LIMIT)
            # The anonymous image client never sends validators. Avoid a
            # redundant disk check which could reorder the request starts.
            try:
                return await assets.prepare(self.crawl.repository, client, url, {}, self.crawl.now,
                                            check=self.crawl.check, limiter=self.crawl.parsers)
            except (BudgetExceeded, wx.Blocked) as exc:
                self._stop_on(ids[url], exc)
                raise

        interrupted = []

        def consume(slot, barrier):
            nonlocal resume
            url = slot.url
            try:
                original = slot.result()
            except ValueError as exc:
                gaps[url] = _LIMIT if isinstance(exc, BudgetExceeded) else str(exc)
                if isinstance(exc, (wx.Withdrawn, assets.InvalidOriginal)):
                    # A confirmed withdrawal is a completed observation.
                    self.unavailable_images.add(url)
                    self._observe_image(url, None)
                    return barrier
                if not barrier:
                    # Rotate past only the first gap, in the article's order.
                    # A shared picture need not have a network slot of its own.
                    position = eligible.index(url)
                    interrupted.extend(eligible[position:])
                    resume = eligible[(position + 1) % len(eligible)]
                    first_wait = start is None and isinstance(exc, WechatWait)
                    if (isinstance(exc, BudgetExceeded) or first_wait) and url not in self.fetcher.attempted:
                        resume = url
                if isinstance(exc, (wx.Blocked, WechatStopped)):
                    return barrier or _STOPPED
                return barrier or (_LIMIT if isinstance(exc, BudgetExceeded) else _INCOMPLETE)
            # A later response may disprove a shared old image even when the
            # replacement cannot be published beyond the first interrupted URL.
            if barrier:
                gaps[url] = barrier
            else:
                self.assets[url] = original.save(self.crawl.repository)
            self._observe_image(url, original.metadata["sha256"])
            return barrier

        if queue:
            barrier = await self._image_window(queue, prepare, consume)
            for url in interrupted:
                gaps.setdefault(url, barrier)
        # Give unsent requests the first turn after a stop. On later passes
        # skipping a buffered success again could starve it indefinitely.
        if start is None and self._stopped():
            resume = next((url for url in interrupted
                           if url not in self.fetcher.attempted and url not in self.assets), resume)
        if resume:
            self.photos[key] = ids[resume]
        return [{"url": url, "reason": gaps[url]} for url in order if url in gaps], interrupted

    async def _article(self, entry) -> bool:
        """Return whether any picture request was sent after checking the body."""
        key = entry.key
        path, url = self._target(entry)
        before = self.fetcher.requests
        try:
            response = await wx.request(self.fetcher, wx.endpoint(key))
        finally:
            if self.fetcher.requests > before:
                self._warn(path, attempted=True)
        article = wx.article(entry, response.body)
        facts = dict(title=article.title, publisher=article.publisher, published=article.published,
                     description_images=list(article.images), video=article.video, duration=article.duration)
        digest = _fingerprint([key, facts, article.text])
        if not self.crawl.check:
            self.crawl.repository.put_blob(response.body)
        for edition, old, _ in self.bindings.get(key, ()):
            if edition.sources[old.relative_path].get("fingerprint") != digest:
                self._restrict(edition, old.relative_path, _CHANGED)
        self._flush()
        before_images = self.fetcher.requests
        gaps, interrupted = await self._images(key, article)
        self.collected.append(_Collected(key, path, url, article, response.url, fingerprint(response.body),
                                         facts, digest, gaps, interrupted))
        return self.fetcher.requests > before_images

    def _render_article(self, item: _Collected):
        """Merge reviews only after all owners have had a chance to recheck shared bytes."""
        from . import reviews

        key, path, url, article, digest = item.key, item.path, item.url, item.article, item.digest
        prior = self.crawl.sources.get(path, {})
        groups = self.groups[key]
        links = [wx.endpoint(k) for k, feed in groups.items() if feed.catalog]
        scope = sorted({f.folder.split("/")[0] for f in groups.values()})
        feed = next(iter(groups.values()))
        available = {u: self.assets[u] for u in article.images if u in self.assets and u not in self.unavailable_images}
        # A different article may resolve this one's gap, but its independent
        # downloads cannot add links beyond the first unresolved picture.
        for index, picture in enumerate(item.interrupted_images):
            if picture not in available and picture not in self.unavailable_images:
                for later in item.interrupted_images[index + 1:]:
                    available.pop(later, None)
                break
        withdrawn = self.unavailable_images | (set(prior.get("withdrawn", ())) - available.keys())
        gaps = [dict(gap) for gap in item.gaps if gap["url"] not in available]
        if not gaps:
            self.photos.pop(key, None)
        if gaps or article.unsupported:
            self.held.add(key)
            blocked = next((gap for gap in gaps if self._paused(_fingerprint(gap["url"]))), None)
            self._issue(wx.endpoint(key), (blocked or gaps[0])["reason"] if gaps else "微信正文含未适配图片",
                        blocked=bool(blocked))
        if (prior.get("fingerprint") == digest and path not in self.crawl.snapshot.restrictions
                and path not in self.crawl.active.blocked):
            retry = {gap["url"]: gap for gap in gaps}
            visible = self.crawl.snapshot.official_sources.get(path, {})
            dated = {row["url"]: row for row in visible.get("reviewedFacts", ())
                     if row.get("method") == "vision" and row.get("status") == "approved"}
            for picture in article.images:
                if (picture not in available and picture not in withdrawn
                        and picture in self.crawl.links.get(path, ())):
                    available[picture] = self.crawl.originals[picture]
                    row = dated.get(picture)
                    if (row and picture in retry and row["sha256"] == available[picture]["sha256"]
                            and (receipt := official_copies.dated_image_review(prior, row))):
                        retry[picture]["datedReview"] = receipt
        video_only = article.video and not article.text
        image_only = not article.text and not video_only
        status = "metadata_unchanged" if video_only else "changed_unverified" if image_only else "body_verified"
        metadata = dict(title=article.title, source_url=url, section=path.split("/")[0], page_type=feed.kind,
                        collected_at=self.date, verified_at="unknown" if image_only else self.date,
                        last_checked_at=self.date, language="zh-CN", related_urls=links,
                        asset_urls=[u for u in article.images if u not in withdrawn],
                        source_status=status, wechat_categories=scope, publisher=article.publisher,
                        transcription_status="source_only" if video_only else "unverified" if image_only else "not_required",
                        image_transcription_status="unverified" if article.images and not video_only else "not_required",
                        coverage_notes=["仅核验公开文字及元数据，图片另行核验，不包含视频画面和语音。"])
        if article.published:
            metadata["published_date"] = article.published
        if article.duration:
            metadata["duration_seconds"] = article.duration
        raw = _render(path, metadata, f"# {article.title}\n\n{article.text}")
        source = dict(url=url, finalUrl=item.final_url, htmlSha256=item.html_digest, locator="#js_content",
                      checkedAt=self.when, lastAttemptAt=self.when, fingerprint=digest,
                      identityKey="wechat:" + key, wechatIdentity=key,
                      facts=item.facts, officialText=raw.body, reviewableManual=image_only, missingAssets=gaps)
        if gaps or article.unsupported:
            source["warning"] = "部分微信原图未完成核验。"
        if warning := self.group_warnings.get(path):
            source["warning"] = source.get("warning", "") + warning
        source["withdrawn"] = sorted(withdrawn.intersection(article.images))
        if not video_only:
            raw = reviews.merge(self.crawl.repository, path, raw, prior, source, available, check=self.crawl.check)
        files = [u for u in article.images if u in available]
        old = self.crawl.snapshot.documents.get(path)
        previous = _archived(self.crawl.active, path)[0] if old else {}
        if (old and prior.get("fingerprint") == digest and self.crawl.links.get(path, []) == files
                and sorted(previous.get("wechat_categories", [])) == scope
                and set(previous.get("related_urls", [])) == set(links)
                and prior.get("reviewedFacts") == source.get("reviewedFacts")
                and prior.get("withdrawn", []) == source["withdrawn"]
                and all(self.crawl.originals[u]["sha256"] == available[u]["sha256"] for u in files)
                and path not in self.changes and path not in self.crawl.snapshot.restrictions
                and path not in self.crawl.active.blocked):
            self.sources[path] = {**prior, "warning": source.get("warning", ""),
                                  "checkedAt": self.when, "lastAttemptAt": self.when, "missingAssets": gaps}
        else:
            self._write(path, raw.raw, source, force=True)
            self.membership_edits.discard(path)
            self.links[path] = files
        if article.text and not gaps and not article.unsupported:
            self.sources[path]["bodyCheckedAt"] = self.when
        else:
            self.sources[path].pop("bodyCheckedAt", None)
        self.report["verified"] += int(bool(article.text))
        self.report["videos"] += int(video_only)

    async def run(self, menus):
        self._roots(menus)
        if not self.roots and len(self.unresolved) == len(_FEEDS):
            self._menu_unavailable()
            return
        self._load()
        self.bindings, self.published = _bindings(self.crawl)
        for bindings in self.bindings.values():
            for edition, doc, _ in bindings:
                for url in edition.links.get(doc.relative_path, ()):
                    self.owners[url].append((edition, doc.relative_path))
        await self._roster()
        self._reconcile()
        self._resume_photos()
        self.report["articles"] = len(self.entries)
        queue = [key for key in self.entries if key not in self.ambiguous]
        stamp = _fingerprint({key: sorted(groups) for key, groups in self.groups.items()})
        if self._stopped():
            # A partial roster cannot invalidate a prior article rotation.
            self.held.update(queue)
            queue = []
            stamp = self.cursor.get("stamp", stamp)
        elif self.cursor.get("stamp") != stamp:
            self.cursor = {}
        first = self.cursor.get("next")
        if first in queue:
            split = queue.index(first)
            queue = queue[split:] + queue[:split]
        # Give one changed article a head start, then reserve the next turn
        # for the ordinary cursor even if only one request fits in each run.
        promoted = self.cursor.get("promoted") if self._stopped() else None
        if queue and queue[0] not in self.priority and not self.cursor.get("promoted"):
            promoted = next((key for key in queue if key in self.priority and not self._paused(key)), None)
            if promoted:
                queue.remove(promoted)
                queue.insert(0, promoted)
        next_key = first if self._stopped() else None
        before_articles = self.fetcher.requests
        for index, key in enumerate(queue):
            if self.fetcher.cancelled():
                raise CancelledError()
            self.crawl.progress({"phase": "external", "done": index, "total": len(queue), "bytes": self.fetcher.bytes})
            before = self.fetcher.requests
            try:
                if self._paused(key):
                    self._issue(wx.endpoint(key), "微信文章仍在访问退避期", blocked=True)
                    self.held.add(key)
                    continue
                sent_picture = await self._article(self.entries[key])
                # If earlier articles used some of the budget, starting here
                # next time may leave room for this article's first picture.
                # A lone body taking the entire budget must still yield.
                if self.exhausted and not sent_picture and before > before_articles:
                    next_key = next_key or key
            except wx.Shared as exc:
                self.photos.pop(key, None)
                self._issue(wx.endpoint(key), str(exc))
                self.held.add(key)
                for edition, doc, _ in self.bindings.get(key, ()):
                    if doc.metadata.get("content_source_url") != exc.original:
                        self._restrict(edition, doc.relative_path, "微信分享页对应的原刊已变化")
                    elif edition is self.crawl.active and doc.relative_path in self.sources:
                        self.sources[doc.relative_path]["publisherEntryCheckedAt"] = self.when
                self._flush()
            except (wx.Withdrawn, wx.Disputed) as exc:
                self._exclude(key, observed=True)
                self._issue(wx.endpoint(key), str(exc))
                if isinstance(exc, wx.Disputed):
                    self.held.add(key)
                for edition, doc, _ in self.bindings.get(key, ()):
                    self._restrict(edition, doc.relative_path, _CHANGED)
                self._flush()
            except ValueError as exc:
                self._issue(wx.endpoint(key), _LIMIT if isinstance(exc, BudgetExceeded) else str(exc),
                            blocked=isinstance(exc, wx.Blocked))
                self.held.add(key)
                self._stop_on(key, exc)
                if isinstance(exc, WechatWait):
                    next_key = next_key or key
            if self._stopped():
                # A challenge in a picture pauses that picture alone. The
                # article was attempted, so hand the next turn to its sibling.
                advance = self.fetcher.wechat_stopped or self.fetcher.requests > before or key == promoted
                next_key = next_key or queue[(index + int(advance)) % len(queue)]
                self.held.update(queue[index + 1:])
                break
        for item in self.collected:
            if self.fetcher.cancelled():
                raise CancelledError()
            try:
                self._render_article(item)
                self.reverified.add(item.key)
            except ValueError as exc:
                self._issue(wx.endpoint(item.key), str(exc))
                self.held.add(item.key)
        for key in self.previously_excluded.intersection(self.entries) - self.reverified:
            self._exclude(key)
        for root, entries in self.catalogs.items():
            self._catalog(self.roots[root], root, entries)
        self._flush()
        self.report["images"] = len(self.assets)
        self.report["pending"] = len(self.held | self.ambiguous) + len(self.failed)
        self.report.cursor = {"uuid": self.uid, "stamp": stamp, "next": next_key, "photos": self.photos,
                              "nextAlbum": self.next_album, "retry": self.retry, "promoted": bool(promoted)}
        self.report["requests"] = self.fetcher.requests - self.start[0]
        self.report["bytes"] = self.fetcher.bytes - self.start[1]


async def collect(crawl: _Round, fetcher: Fetcher) -> Batch:
    batch = Batch(crawl, fetcher)
    await batch.run(crawl.records)
    return batch


async def supplement(crawl: _Round, fetcher: Fetcher) -> dict:
    """Recheck the single public menu before following links. Never change first-party missing counts."""
    batch = Batch(crawl, fetcher)
    try:
        response = await fetcher.get(ORIGIN + "/")
        if response.status != 200 or response.url != ORIGIN + "/":
            raise ValueError("官网入口暂时不可访问")
        menus = {record.key: record for record in adapters.parse_page(response.url, response.body).records}
    except ValueError as exc:
        batch._issue(ORIGIN + "/", str(exc))
        batch._menu_unavailable()
        if fetcher.cancelled():
            raise CancelledError()
        if batch.sources and not crawl.check:
            crawl.refresh(crawl.snapshot.version, sources=batch.sources, links={}, assets={})
        return dict(complete=False, errors=[str(exc)], external=batch.report)
    await batch.run(menus)
    if fetcher.cancelled():
        raise CancelledError()
    candidate = None
    if not crawl.check:
        updates = dict(sources=batch.sources, links=batch.links, assets=batch.assets)
        if batch.changes or batch.links:
            candidate = crawl.repository.stage(crawl.snapshot.version, batch.changes, **updates)
        elif batch.sources:
            crawl.refresh(crawl.snapshot.version, **updates)
    return dict(candidate=candidate, complete=True, errors=[], changes=crawl.changes, external=batch.report,
                counts=dict(requests=fetcher.requests, bytes=fetcher.bytes, pages=1, assets=len(batch.assets),
                            records=batch.report["articles"]))
