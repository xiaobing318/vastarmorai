"""One supervised crawl. Collect and verify before handing a private candidate to the publisher."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Awaitable, Callable
from concurrent.futures import CancelledError
from dataclasses import replace
from datetime import datetime
from time import monotonic
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import anyio
import psutil

from vastarmorai_mcp_materials.database import missing_assets_warning
from vastarmorai_mcp_materials.materials import parse_document

from . import adapters, assets, comparison, coverage, discovery, external, reviews, verification
from .adapters.contracts import ORIGIN, wallpaper_filter
from .adapters.columns import eligible, eligible_single
from .adapters.products import picture_archives
from .column_inventory import KINDS as COLUMN_KINDS
from .fetcher import BudgetExceeded, Fetcher, target
from .limits import CrawlLimits
from .ordered import _Pending, _tasks
from .history import UNLISTED, Evidence, asset_key, detail, news_disputes, resource_url
from .originals import Blob

if TYPE_CHECKING:
    from .repository import Repository


_EXTERNAL = (
    ("catalog:support", "智能小瀚", "smart_qa_entry", None),
)
_DETACHED = "官网外部入口已变更，旧关联内容尚未核验"
_UNRESOLVED = "官网条目的业务身份无法唯一确认，等待人工核验"
_ROOTS = {"news_article": ORIGIN + "/news/", "product_detail": ORIGIN + "/vga/",
          "driver_entry": ORIGIN + "/download/", "wallpaper": ORIGIN + "/wallpaper/"}
_CATALOGUES = {"news_catalog": "news_article", "product_series": "product_detail",
               "driver_group": "driver_entry", "driver_catalog": "driver_entry",
               "wallpaper_catalog": "wallpaper", "wallpaper_filter_catalog": "wallpaper"}
_ANSWER_FIELDS = ("invalidated_fields", "invalidated_sections", "reviewed_fields", "revoked_fields",
                  "image_transcription_status",
                  "asset_urls", "related_urls", "transcription_status", "source_status")


class _InvalidPage(ValueError):
    """官网内容校验失败会使历史证据失效，网络故障单独处理。"""


def _parse(url: str, raw: bytes, column: tuple[str, str] | None = None,
           single: bool = False) -> tuple[adapters.Page, Blob]:
    if column:
        page = (adapters.parse_single(url, raw, *column, from_map=not column[0]) if single
                else adapters.parse_column(url, raw, *column))
    else:
        page = adapters.parse_page(url, raw)
    if not page.records:
        raise ValueError("官网资料为空")
    text = verification.visible(raw)
    for record in page.records:
        verification.verify(record, text)
    return page, Blob(raw)


class _Parsers:
    """Track simultaneous permits handed to AnyIO worker threads."""

    def __init__(self, count: int):
        self.limiter = anyio.CapacityLimiter(count)
        self.peak = 0

    async def __aenter__(self):
        await self.limiter.acquire()
        self.peak = max(self.peak, self.limiter.borrowed_tokens)

    async def __aexit__(self, *exc):
        self.limiter.release()


class _Round:
    def __init__(self, repository: Repository, check: bool, progress: Callable[[dict], None],
                 refresh: Callable | None = None, *, limits: CrawlLimits = CrawlLimits()):
        self.repository, self.check, self.progress = repository, check, progress
        self.limits = limits
        self.parsers = _Parsers(limits.effective_threads)
        self.asset_stats = dict(total=0, successful=0, successfulAt45Minutes=0, failed=0, unattempted=0,
                                historicalProbes=0, peakBuffered=0, peakBufferedBytes=0)
        self.refresh = refresh or repository.refresh
        self.now = datetime.now(ZoneInfo("Asia/Shanghai"))
        self.active = Evidence(repository)
        self.snapshot = self.active.snapshot
        self.sources = self.active.sources
        self.originals = self.active.originals
        self.links = self.active.links
        self.paths = self.active.paths
        self.old = self.active.docs
        self.blocked = self.active.blocked
        self.history = [self.active]
        self.history.extend(Evidence(repository, version) for version in repository.confirmed_versions()
                            if version != self.snapshot.version)
        # Observe each identity at its active binding, or its newest retained
        # binding when absent from the live revision. Older URLs are aliases.
        self.bindings = {identity: evidence for evidence in reversed(self.history)
                         for identity in evidence.by_identity}
        self.strikes = repository.missing_by_identity()
        self.present: set[str] = set()
        self.products_complete = True
        self.probing_history = False
        self.discovery = discovery.Discovery(progress)
        self.discovery.columns.origins = set(repository.maintenance("columnOrigins"))
        self.previous_columns = {}
        self.previous_singles = set()
        self.previous_articles = set()
        self.navigation_history = set()
        for evidence in self.history:
            for path, doc in evidence.docs.items():
                if doc.metadata["page_type"] in {"product_detail", "news_article"}:
                    self.previous_articles.add(detail(doc.source_url))
                if doc.metadata["page_type"] in COLUMN_KINDS:
                    url = detail(doc.source_url)
                    if doc.metadata["page_type"] == "site_article":
                        self.previous_articles.add(url)
                    elif eligible_single(url):
                        self.previous_singles.add(url)
                    if eligible(url) or url in self.previous_singles:
                        self.previous_columns.setdefault(url, (doc.metadata.get("column", ""), doc.category))
                        if not evidence.sources[path].get("facts", {}).get("sitemap_only"):
                            self.navigation_history.add(url)
        self.probes: dict[str, set[str]] = defaultdict(set)
        self.pending_review: set[str] = set()
        self.confirmations: dict[str, int] = {}
        manifest = repository.maintenance("source-manifest.json")
        self.hashes = comparison.seed_hashes(manifest)
        self.seed_pages = comparison.seed_pages(manifest)
        self.reviewed = repository.maintenance("reviewed")
        self.unavailable: set[str] = set()
        self.resolved: set[str] = set()
        self.wallpages: dict[str, set[str]] = {}
        self.directories: set[str] = set()
        self.observed: dict[str, adapters.Record] = {}
        self.deferred: set[str] = set()
        self.buffered_assets: set[str] = set()
        self.records: dict[str, adapters.Record] = {}
        self.moves = defaultdict(lambda: defaultdict(list))
        self.destinations: dict[str, str] = {}
        self.provenance: dict[str, dict] = {}
        self.resources: dict[str, list[str]] = {}
        self.business_assets: set[str] = set()
        self.missing_assets: dict[str, str] = {}
        self.downloaded: dict[str, dict] = {}
        # Releases that keyed withdrawals by the original href may contain
        # several fragment aliases. Only a fresh download may clear them.
        self.withdrawn = defaultdict(set)
        for url in repository.withdrawn():
            self.withdrawn[resource_url(url)].add(url)
        self.missing: set[str] = set()
        self.invalid: dict[str, str] = {}
        self.changes: list[dict] = []
        self.restored: dict[str, str] = {}
        self.errors: list[str] = []
        self.pages = 0

    @property
    def asset_window(self) -> int:
        n = self.limits.max_in_flight
        return n if n <= 4 else min(24, 2 * n)

    async def _ordered[T](self, fetcher: Fetcher, phase: str, queue: deque[str],
                          prepare: Callable[[str], Awaitable[T]],
                          consume: Callable[[_Pending[T], bool], None], *, done: int = 0) -> None:
        # 队列只存网址。先完成的响应也占用窗口，直到按顺序处理完毕。
        window = self.asset_window if phase == "assets" else self.limits.max_in_flight
        slots: deque[_Pending[T]] = deque()
        try:
            async with _tasks() as group:
                while queue:
                    self.progress({"phase": phase, "done": done, "total": done + len(queue), "bytes": fetcher.bytes})
                    if fetcher.cancelled():
                        raise CancelledError
                    while len(slots) < min(window, len(queue)):
                        slot = _Pending[T](queue[len(slots)])
                        group.start_soon(slot.run, prepare)
                        slots.append(slot)
                    # A large original can take minutes to finish. Refresh the byte
                    # count without consuming later results or restarting a request.
                    with anyio.move_on_after(1) as sample:
                        await slots[0].ready.wait()
                    if sample.cancelled_caught:
                        continue
                    if fetcher.cancelled():
                        raise CancelledError
                    if phase == "assets":
                        ready = [slot.value for slot in slots if slot.ready.is_set()]
                        size = sum(len(v.body.data) for v in ready if isinstance(v, assets.Original) and v.body)
                        self.asset_stats["peakBuffered"] = max(self.asset_stats["peakBuffered"], len(ready))
                        self.asset_stats["peakBufferedBytes"] = max(self.asset_stats["peakBufferedBytes"], size)
                        del ready
                    consume(slots.popleft(), False)
                    queue.popleft()
                    done += 1
        except (BudgetExceeded, CancelledError, anyio.get_cancelled_exc_class()) as exc:
            # A failed commit can also raise CancelledError. Do not attempt further
            # writes when the repository itself interrupted the coordinator.
            if isinstance(exc, CancelledError) and not fetcher.cancelled():
                raise
            # Keep verified evidence in discovery order, including changes and
            # reappearances. Buffered results cannot supply candidate content.
            for slot in slots:
                if not slot.ready.is_set():
                    continue
                if not isinstance(slot.value, Exception) or isinstance(slot.value, (assets.InvalidOriginal, _InvalidPage)):
                    consume(slot, True)
            raise

    def _report(self, path: str, kind: str, detail: str, source: str, *, external: bool = False) -> None:
        change = {"path": path, "kind": kind, "detail": detail, "source": source}
        if external:
            change["scope"] = "external"
        self.changes.append(change)

    def _restrict(self, reasons: dict[Evidence, dict[str, str]], *, withdrawn: dict[str, bool] | None = None,
                  memberships: dict[int, dict[str, tuple[str, str]]] | None = None, buffered: bool = False) -> None:
        # A cancellation between two writes would otherwise let a rollback
        # revive invalid material. Include all dependents in this same commit.
        changes = {e.snapshot.version: restrictions for e in self.history
                   if (restrictions := e.restrictions(reasons.get(e, {})))}
        if buffered:
            # Keep these restrictions, including dependent paths, if an earlier
            # independent change is published after the budget runs out.
            self.deferred.update(reasons.get(self.active, {}))
        if not self.check and (withdrawn or changes or memberships):
            try:
                self.repository.restrict_versions(changes, withdrawn=withdrawn, memberships=memberships)
            except ValueError as exc:
                raise RuntimeError("未能提交资料失效状态") from exc

    def _defer_recovery(self, paths: set[str]) -> None:
        """Reappearing evidence cannot restore its dependents until it is accepted."""
        affected = comparison.affected_paths(self.active.dependents, paths)
        self.deferred.update(affected & self.snapshot.restrictions.keys())

    def _awaiting_directory(self, record: adapters.Record) -> str | None:
        if record.page_type in COLUMN_KINDS:
            columns = self.discovery.columns
            root = record.facts["column_url"]
            if root not in columns.verified:
                return "site_article:" + root
        kind = _CATALOGUES.get(record.page_type, record.page_type)
        if record.key in {"catalog:products", "catalog:graphics_cards"}:
            kind = "product_detail"
        if (kind in _ROOTS and _ROOTS[kind] in self.discovery.urls
                and (not self.probing_history or kind not in self.directories)):
            return kind
        return None

    def _defer_unconfirmed_reappearances(self) -> None:
        """One successfully parsed page cannot release a previously suspended binding."""
        catalogues = defaultdict(set)
        held = defaultdict(set)
        for key, record in self.records.items():
            kind = self._awaiting_directory(record)
            path = self.destinations[key]
            if not kind or path in self.invalid:
                continue
            if record.page_type in COLUMN_KINDS:
                # A partially read column cannot supply even a first publication.
                held[kind].add(path)
                continue
            if record.page_type != kind:
                catalogues[kind].add(path)
            for evidence in self.history:
                old = evidence.paths.get(evidence.match(record))
                if not old or self.bindings[evidence.identities[old]] is not evidence:
                    continue
                if (old in evidence.snapshot.restrictions or evidence.identities[old] in self.strikes
                        or evidence.docs[old].metadata.get("source_status") == "changed_unverified"):
                    held[kind].add(path)
                    break
        for kind, paths in held.items():
            # Also hold aggregate pages that could repeat the unconfirmed title or SKU.
            paths.update(catalogues[kind])
            self.deferred.update(paths)
            self._defer_recovery(paths)
            for path in sorted(paths):
                self._report(path, "restricted", "官网目录尚未完整互证，暂缓恢复引用", self.provenance[path]["url"])

    def _reappeared(self, identities: set[str]) -> None:
        # A confirmed reappearance breaks the streak even if this candidate
        # is cancelled, fails publication or is later rolled back.
        self.present.update(identities)
        reset = {identity: 0 for identity in identities if self.strikes.pop(identity, 0)}
        if reset and not self.check:
            self.repository.set_missing(reset)

    def _failed_page(self, url: str, message: str, *, unsafe: bool, buffered: bool = False) -> None:
        self.errors.append(f"{url} — {message}")
        catalogue = self.observed.get("catalog:graphics_cards")
        if not self.probing_history and (
                urlsplit(url).path.strip("/").partition("/")[0] in ("vga", *adapters.products.SERIES)
                or catalogue and url in catalogue.related_urls):
            self.products_complete = False
        if unsafe:
            self.resolved.add(url)
            reasons = {e: e.unavailable(url, message) for e in self.history}
            if url == ORIGIN + "/":
                for evidence in self.history:
                    reasons[evidence].update(self._external_entries(evidence, unavailable=True, buffered=buffered))
            self._restrict(reasons, buffered=buffered)
            self.invalid.update(reasons[self.active])
        else:
            self.unavailable.add(url)
            self._restrict({e: e.unverified_pages(self.active, {url}) for e in self.history[1:]})

    def _external_entries(self, evidence: Evidence, *, unavailable: bool = False,
                          buffered: bool = False) -> dict[str, str]:
        """Keep externally reviewed material only under its original official entry."""
        blocked = {}
        for role, title, kind, child_kind in _EXTERNAL:
            menu = self.observed.get(role)
            if not menu and not unavailable:
                continue
            parents = evidence.manual.get(kind, {})
            children = evidence.manual.get(child_kind, {}) if child_kind else {}
            targets = [entry["url"] for entry in menu.facts["entries"] if entry["title"] == title] if menu else []
            unchanged = (len(parents) == len(targets) == 1
                         and comparison.same_entry(next(iter(parents.values())).source_url, targets[0]))
            for path in (*parents, *children):
                if not unchanged:
                    blocked[path] = _DETACHED
                    if evidence is self.active:
                        self._report(path, "restricted", _DETACHED, ORIGIN + "/")
                elif not buffered and evidence is self.active and self.snapshot.restrictions.get(path) == _DETACHED:
                    self.restored[path] = self.snapshot.documents[path]
                    self._report(path, "changed", "官网恢复原入口，沿用原核验状态和日期", menu.source_url)
        return blocked

    def _directory(self, kind: str, reasons: dict[Evidence, dict[str, str]]) -> None:
        """Quarantine at the directory boundary. Only an entire successful run can advance counts."""
        self.directories.add(kind)
        for evidence in self.history:
            for key, path in evidence.paths.items():
                if evidence.docs[path].metadata["page_type"] == kind and key not in self.observed:
                    reasons[evidence][path] = "官网目录已缺少该条目，等待完整检查确认下架"

    def _catalogues(self, url: str, page: adapters.Page, reasons: dict[Evidence, dict[str, str]]) -> None:
        if any(record.page_type == "wallpaper_catalog" for record in page.records):
            self.wallpages[url] = {url, *(link for link in page.links if "?" not in link)}
            visited = set(self.wallpages)
            expected = {f"{ORIGIN}/wallpaper/" if i == 1 else f"{ORIGIN}/wallpaper_{i}/"
                        for i in range(1, len(visited) + 1)}
            if visited == expected and all(required == visited for required in self.wallpages.values()):
                self._directory("wallpaper", reasons)

    def _product(self, record: adapters.Record, path: str) -> tuple[adapters.Record, bool]:
        if ORIGIN + "/" not in self.unavailable:
            return verification.bind_banners(self.observed.get("official:official_channels"), record), False
        # A homepage outage says nothing about a previously verified banner.
        # Carry it only if the complete resulting product is otherwise identical.
        previous = self.sources.get(path, {})
        banners = previous.get("facts", {}).get("banners")
        if not banners or path in self.snapshot.restrictions:
            return record, False
        images = [image for banner in banners for image in banner["images"]]
        retained = replace(record, facts={**record.facts, "banners": banners},
                           related_urls=tuple(dict.fromkeys((*record.related_urls, ORIGIN + "/"))),
                           asset_urls=tuple(dict.fromkeys((*record.asset_urls, *images))))
        if verification.fingerprint(retained) == previous["fingerprint"]:
            return retained, True
        return record, False

    def _observe_page(self, url: str, page: adapters.Page, page_hash: str, proposed: dict[str, str], *,
                      buffered: bool) -> list[tuple[adapters.Record, str, str | None]]:
        """Compare verified facts against every retained binding before archiving any content."""
        returned = set()
        restrict = defaultdict(dict)
        same_page = self.seed_pages.get(urlsplit(url).path) == page_hash
        observed = []
        for record in page.records:
            retained = False
            prior_path = self.paths.get(self.active.match(record), proposed[record.key])
            if record.page_type == "product_detail":
                record, retained = self._product(record, prior_path)
            self.observed[record.key] = record
            digest = verification.fingerprint(record)
            observed.append((record, digest, prior_path if retained else None))
            for evidence in self.history:
                key = evidence.match(record)
                if key not in evidence.paths:
                    continue
                old_path = evidence.paths[key]
                identity = evidence.identities[old_path]
                if (key == record.key and self.bindings[identity] is evidence and not self._awaiting_directory(record)
                        and evidence.same_identity(old_path, record)):
                    returned.add(identity)
                if "fingerprint" not in evidence.sources[old_path]:
                    for resource in record.asset_urls:
                        if asset_key(resource) in self.hashes:
                            evidence.owners[asset_key(resource)].add(old_path)
                if key != record.key:
                    if not buffered:
                        self.moves[evidence][key].append(record.key)
                    restrict[evidence][old_path] = "同一组产品编号出现新的官网地址，等待核验"
                elif evidence.changed(old_path, record, digest, same_page):
                    restrict[evidence][old_path] = "官网事实已更新，等待新版本核验"
        for evidence in self.history:
            restrict[evidence].update(evidence.changed_citations(url, page))
            if url == ORIGIN + "/":
                restrict[evidence].update(self._external_entries(evidence, buffered=buffered))
        self._catalogues(url, page, restrict)
        self._restrict(restrict, buffered=buffered)
        self._reappeared(returned)
        return observed

    def _accept(self, url: str, page: adapters.Page, raw: Blob, *, buffered: bool) -> tuple[str, ...]:
        page_hash = raw.digest
        occupied = set(self.resources)
        proposed = {}
        for record in page.records:
            if record.key in proposed or record.key in self.observed:
                raise ValueError(f"条目标识发生冲突 {record.key}")
            path = self.active.destination(record, occupied)
            proposed[record.key] = path
            occupied.add(path)
        observed = self._observe_page(url, page, page_hash, proposed, buffered=buffered)
        if buffered:
            # Cross-source comparisons still use only material accepted for publication.
            self._defer_recovery(set(proposed.values()))
            self.unavailable.add(url)
            return ()
        if not self.check:
            self.repository.put_blob(raw)
        self.destinations.update(proposed)
        captured = datetime.now(ZoneInfo("UTC")).isoformat()
        seen = set()
        for record, digest, retained_from in observed:
            path = proposed[record.key]
            self.records[record.key] = record
            self.resources[path] = list(dict.fromkeys(map(resource_url, record.asset_urls)))
            seen.update(self.resources[path])
            self.provenance[path] = {
                "key": record.key, "url": url, "finalUrl": url, "locator": record.locator,
                "identityKey": record.identity_key,
                "htmlSha256": page_hash, "checkedHtmlSha256": page_hash,
                "capturedAt": captured, "facts": record.facts, "pageAssets": [],
                "officialText": record.body, "relatedUrls": list(record.related_urls),
                "checkedAt": self.now.isoformat(), "fingerprint": digest, "missing": 0,
            }
            if retained_from:
                self.provenance[path]["warning"] = "官网首页暂不可用，沿用上次核验的首页介绍。"
                self.provenance[path]["checkedAt"] = self.sources[retained_from]["checkedAt"]
        self.business_assets.update(seen)
        # Keep one ordered archive link per page resource. It is deliberately
        # absent from the verified record, fingerprint and citation graph.
        anchor = proposed[page.records[-1].key]
        extras = [u for u in dict.fromkeys(map(resource_url, page.assets)) if u not in seen]
        self.provenance[anchor]["pageAssets"] = extras
        self.resources[anchor].extend(extras)
        self.pages += 1
        return page.links

    def _listing_conflicts(self) -> None:
        """A conflicting row must not become eligible by staging it as a fresh document."""
        disputes = news_disputes(self.records)
        if disputes:
            self.errors.extend(sorted(set(disputes.values())))
        disputes.update(self.discovery.columns.disputes)
        disputes.update({key: "驱动分组与其他官网记录不一致，等待核验"
                         for key in self.discovery.driver_conflicts})
        disputes.update({key: "壁纸筛选结果与其他官网记录不一致，等待核验"
                         for key in self.discovery.wallpaper_conflicts})
        if not disputes:
            return
        self._restrict({e: {e.paths[k]: message for k, message in disputes.items() if k in e.paths}
                        for e in self.history})
        for key, reason in disputes.items():
            if path := self.destinations.get(key):
                self.invalid[path] = self.provenance[path]["warning"] = reason
                self.provenance[path]["listingConflict"] = True
                self._report(path, "conflict", reason, self.records[key].source_url)

    def _freeze_listings(self, seen: set[str], fetcher: Fetcher) -> None:
        """Capture direct membership before any fallback request can supply a record."""
        self.errors.extend(self.discovery.errors)
        self._listing_conflicts()
        if self.discovery.drivers_complete:
            reasons = defaultdict(dict)
            self._directory("driver_entry", reasons)
            self._restrict(reasons)
        if self.wallpages and "wallpaper" not in self.directories:
            self.errors.append("壁纸列表各分页未能互相印证")
        if (self.discovery.wallpaper_conflicts
                or any(wallpaper_filter(url) for url in self.discovery.urls - self.discovery.pages)):
            self.directories.discard("wallpaper")

        products = {key: record for key, record in self.records.items()
                    if record.page_type in ("catalog", "product_series")}
        if issues := comparison.validate_listing(products, set()):
            self.errors.extend(issues)
            self.products_complete = False
        elif "catalog:graphics_cards" in products:
            self.directories.add("product_detail")
        news = {key: record for key, record in self.records.items() if record.page_type == "news_catalog"}
        urls = {record.source_url for record in news.values()}
        if issues := comparison.validate_listing(news, urls):
            self.errors.extend(issues)
        elif news and all(self.destinations[key] not in self.invalid for key in news):
            self.directories.add("news_article")

        # A historical URL may only disprove the availability of its own binding.
        # Never probe an old alias in place of a moved SKU or a failed directory.
        delisted = set()
        complete_navigation = not self.errors and ORIGIN + "/" in self.discovery.pages
        detached = self.discovery.columns.detached(self.history)
        for evidence in self.history:
            for key, path in evidence.paths.items():
                doc = evidence.docs[path]
                kind = doc.metadata["page_type"]
                if key in self.records or key in self.moves[evidence]:
                    continue
                if kind in COLUMN_KINDS:
                    root = evidence.sources[path].get("facts", {}).get("column_url")
                    if (not complete_navigation and root not in self.discovery.columns.verified
                            and root not in detached):
                        continue
                elif (kind not in {"news_article", "product_detail"}
                      or _ROOTS[kind] in seen and kind not in self.directories):
                    continue
                identity = evidence.identities[path]
                url = detail(doc.source_url)
                if kind in COLUMN_KINDS and url in seen and (
                        url not in self.discovery.columns.routes or
                        url in self.discovery.columns.records and self.discovery.columns.records[url].key != key):
                    # A specialist catalogue has taken over a formerly generic route.
                    delisted.add(identity)
                if self.bindings[identity] is evidence and url not in seen:
                    if kind in COLUMN_KINDS:
                        if url not in self.previous_columns:
                            continue
                        fetcher.column_pages.add(url)
                    self.probes[url].add(identity)
                    if kind in COLUMN_KINDS or kind in self.directories:
                        delisted.add(identity)
                    if kind == "product_detail" and evidence.retained_product_url(path, url):
                        fetcher.product_pages.add(url)
        if delisted:
            # Failed or cancelled detail requests cannot undo a reliable removal
            # from the catalogue. They also cannot supply a missing observation.
            self._restrict_identities(delisted, "官网目录已移除该条目，暂停引用并等待复核")

    def _restrict_identities(self, identities: set[str], reason: str, *, buffered: bool = False) -> None:
        self._restrict({e: {e.by_identity[i]: reason for i in identities if i in e.by_identity}
                        for e in self.history}, buffered=buffered)

    def _history_result(self, url: str, page: adapters.Page | None, *, buffered: bool) -> None:
        """An unlisted but live page resets its own streak without reviving its contents."""
        identities = self.probes[url]
        message = UNLISTED if page else "官网详情已无法访问，等待完整检查确认下架"
        self._restrict_identities(identities, message, buffered=buffered)
        self.resolved.add(url)
        if page is None:
            if not buffered:
                self.missing.add(url)
            return
        self.pending_review.update(identities)
        returned = set()
        for identity in identities:
            evidence = self.bindings[identity]
            path = evidence.by_identity[identity]
            if any(evidence.same_identity(path, record) for record in page.records):
                returned.add(identity)
            if evidence is not self.active:
                self._report(path, "restricted", UNLISTED, url)
        self._reappeared(returned)

    async def _map_parents(self, fetcher: Fetcher, seen: set[str]) -> None:
        """Resolve overlapping map entries before concurrent workers bind any of their records."""
        columns = self.discovery.columns
        entries = columns.map_entries(seen, self.previous_articles)
        if not entries:
            return
        fetcher.column_pages.update(entries)
        cache = self.discovery.map_responses
        remaining = 8 * 1024 * 1024 - sum(len(item.body) for item in cache.values())
        pending = deque(entries)
        menus = {}

        async def inspect(url: str):
            response = None
            try:
                response = cache.get(url) or await fetcher.get(url)
                if response.url != url or response.status in {404, 410}:
                    return response, None
                page, _ = await anyio.to_thread.run_sync(
                    _parse, url, response.body, entries[url], url.endswith(".html"), limiter=self.parsers)
                return response, page
            except BudgetExceeded:
                raise
            except ValueError:
                # The ordinary scan records failures. This pass cannot admit
                # articles, update restrictions or count a missing observation.
                return response, None

        def register(slot: _Pending, buffered: bool) -> None:
            nonlocal remaining
            if buffered:
                return
            url = slot.url
            response, page = slot.result()
            if response and url not in cache and len(response.body) <= remaining:
                cache[url] = response
                remaining -= len(response.body)
            menus[url] = {}
            if page is None:
                return
            # A directory can be reached through any number of named pages.
            # Record its membership before admitting shortcuts as standalones.
            for target, _, _ in page.columns:
                if target.endswith(".html"):
                    columns.members.add(target)
            for target, title, category in (*page.columns, *page.single_pages):
                if target == url or target in seen:
                    continue
                if target.endswith(".html") and not columns.possible_single(target, self.previous_articles):
                    continue
                menus[url][target] = (title, category)
                if target not in entries:
                    if len(entries) + len(seen) >= 2000:
                        raise BudgetExceeded("官网栏目菜单超出发现上限")
                    entries[target] = (title, category)
                    fetcher.column_pages.add(target)
                    pending.append(target)

        await self._ordered(fetcher, "pages", pending, inspect, register, done=len(self.discovery.pages))
        columns.prefer_parents(menus)

    async def _scan(self, fetcher: Fetcher) -> None:
        queue = deque(adapters.SEEDS)
        seen = set(queue)
        visited = self.resolved
        columns = self.discovery.columns

        type Result = tuple[str, tuple[adapters.Page, Blob] | None]

        async def prepare(url: str) -> Result:
            response = self.discovery.map_responses.pop(url, None) or await fetcher.get(url)
            if response.url != url or response.status in {404, 410}:
                return response.url, None
            try:
                context = (self.previous_columns if self.probing_history else columns.routes).get(url)
                singles = self.previous_singles if self.probing_history else columns.standalone
                args = (context, url in singles) if context else ()
                parsed = await anyio.to_thread.run_sync(_parse, url, response.body, *args, limiter=self.parsers)
                if url in columns.routes and not self.probing_history:
                    parsed = columns.bind(url, parsed[0]), parsed[1]
            except ValueError as exc:
                raise _InvalidPage(str(exc)) from exc
            return response.url, parsed

        def consume(slot: _Pending[Result], buffered: bool) -> None:
            url = slot.url
            try:
                final, parsed = slot.result()
            except BudgetExceeded:
                raise
            except ValueError as exc:
                if isinstance(exc, _InvalidPage) and url in columns.routes:
                    columns.unsupported.add(url)
                self._failed_page(url, str(exc), unsafe=isinstance(exc, _InvalidPage), buffered=buffered)
                return
            # 重定向到首页或第一页，不能用作目录、分页或详情仍然存在的证据。
            if final != url:
                self._failed_page(url, f"官网页面重定向至其他地址 {final}", unsafe=True, buffered=buffered)
                return
            if self.probing_history:
                self._history_result(url, parsed[0] if parsed else None, buffered=buffered)
                return
            if parsed is None:
                self._failed_page(url, "官网链接失效，目录仍可见", unsafe=True, buffered=buffered)
                return
            if url in visited:
                return
            try:
                page = self.discovery.observe(url, parsed[0], buffered=buffered, fetcher=fetcher)
                links = self._accept(url, page, parsed[1], buffered=buffered)
            except BudgetExceeded:
                raise
            except ValueError as exc:
                self._failed_page(url, str(exc), unsafe=True, buffered=buffered)
                return
            if not buffered:
                columns.accepted(url, page)
            visited.add(url)
            for link in links:
                if link not in seen:
                    if len(seen) >= 2000:
                        raise BudgetExceeded("官网分页或链接数量超出限制")
                    queue.append(link)
                    seen.add(link)

        async def collect_columns(*, include_singles: bool) -> None:
            while True:
                pending = columns.admit(seen)
                if not pending and include_singles:
                    pending = columns.singles(seen, self.previous_articles)
                if not pending:
                    return
                self.discovery.urls.update(pending)
                fetcher.column_pages.update(pending)
                await self._ordered(fetcher, "pages", deque(pending), prepare, consume, done=len(seen) - len(pending))

        try:
            await self._ordered(fetcher, "pages", queue, prepare, consume)
            # A shortcut must never claim a detail before the last public
            # directory has had an opportunity to establish its membership.
            await collect_columns(include_singles=False)
        except BudgetExceeded:
            self.errors.extend(columns.validate())
            self._listing_conflicts()
            raise
        # The map can exhaust the remaining requests after all directories
        # have been read. Keep their restrictions but never count a removal.
        try:
            await self.discovery.survey_map(fetcher)
            columns.sitemap(self.discovery.map_roots, self.navigation_history)
            await self._map_parents(fetcher, seen)
            await collect_columns(include_singles=True)
            await self.discovery.finish(fetcher, self.records, False)
        except BudgetExceeded:
            self.errors.append("站点地图与新增栏目未完成核对")
            self.errors.extend(columns.validate())
            self.probing_history = True
            self._freeze_listings(seen, fetcher)
            raise
        self.probing_history = True
        self._freeze_listings(seen, fetcher)
        await self._ordered(fetcher, "pages", deque(self.probes), prepare, consume, done=len(seen))

    def _defer_product_moves(self) -> None:
        """An unreachable detail could still claim the SKU. Keep its old identity and strike."""
        known = {codes for evidence in self.history for codes in evidence.skus}
        groups = Counter(r.identity_key for r in self.records.values() if r.page_type == "product_detail")
        for key, record in list(self.records.items()):
            if record.page_type != "product_detail" or groups[record.identity_key] != 1:
                continue
            prior = self.paths.get(key)
            if prior and self.active.same_identity(prior, record):
                continue
            if not prior and frozenset(record.facts["skus"]) not in known:
                continue
            path = self.destinations.pop(key)
            self.records.pop(key)
            self.provenance.pop(path)
            self.resources.pop(path)
            self.invalid.pop(path, None)
            self.resolved.discard(record.source_url)
            self._report(path, "restricted", "产品采集不完整，暂缓确认官网地址或编号变化", record.source_url)
        self.business_assets = {resource_url(url) for r in self.records.values() for url in r.asset_urls}

    def _resolve_moves(self) -> None:
        """Reuse a logical path only when its former URL is no longer in use."""
        if not self.products_complete:
            self._defer_product_moves()
            return
        for evidence, moves in self.moves.items():
            for old, targets in moves.items():
                if old in self.records or len(targets) != 1:
                    continue
                new, = targets
                path = evidence.paths[new] = evidence.paths.pop(old)
                if evidence is self.active:
                    provisional = self.destinations[new]
                    self.destinations[new] = path
                    self.provenance[path] = self.provenance.pop(provisional)
                    self.resources[path] = self.resources.pop(provisional)
                    if provisional in self.invalid:
                        self.invalid[path] = self.invalid.pop(provisional)

    def _resolve_presence(self) -> None:
        """Prefer the live source, then an unambiguous move, then historical-only evidence."""
        aliases = defaultdict(set)
        historical = defaultdict(set)
        for evidence in self.history:
            for key, path in evidence.paths.items():
                record = self.records.get(key)
                identity = evidence.identities[path]
                if (evidence is not self.active and self.bindings[identity] is evidence
                        and record and evidence.same_identity(path, record)):
                    historical[key].add(identity)
                if alias := evidence.identity_key(path):
                    aliases[alias].add(identity)
        present = set()
        for key, record in self.records.items():
            if self._awaiting_directory(record):
                continue
            source = self.provenance[self.destinations[key]]
            alias = source["identityKey"]
            path = self.paths.get(key)
            if path and self.active.same_identity(path, record):
                present.add(self.active.identities[path])
            elif alias and not source.get("identityReview") and len(aliases[alias]) == 1:
                present.update(aliases[alias])
            else:
                present.update(historical.get(key, ()))
        self._reappeared(present)

    def _original_status(self, url: str, digest: str | None, *, buffered: bool = False) -> str | None:
        url = resource_url(url)
        reasons = {}
        before = None
        for evidence in self.history:
            reasons[evidence], previous = evidence.original(url, digest, self.hashes)
            if evidence is self.active:
                before = previous
        dead = digest is None
        if buffered and not dead:
            # A digest can disprove a transcript without supplying a replacement.
            # Only an accepted download can clear a prior withdrawal.
            self.buffered_assets.add(asset_key(url))
            self._restrict(reasons, buffered=True)
            return before
        aliases = self.withdrawn.get(url, ())
        update = {key: False for key in aliases if key != url}
        if dead != (url in aliases):
            update[url] = dead
        self._restrict(reasons, withdrawn=update, buffered=buffered)
        if dead:
            self.withdrawn[url] = {url}
        else:
            self.withdrawn.pop(url, None)
        return before

    async def _originals(self, fetcher: Fetcher) -> None:
        archives = {resource_url(url) for record in self.records.values() if record.page_type == "product_detail"
                    for url in picture_archives(record.facts)}
        owners = defaultdict(list)
        for path, urls in self.resources.items():
            if path in self.deferred:
                continue
            for url in urls:
                owners[url].append(path)
        # Only current records can gain attachments. A historical check can
        # revoke evidence but must never modify the old snapshot's bytes.
        scheduled = {asset_key(url) for url in owners}
        probes = {}
        for evidence in self.history:
            for path, doc in evidence.docs.items():
                if doc.metadata.get("page_type") == "product_detail":
                    facts = evidence.sources[path].get("facts", {})
                    archives.update(resource_url(u) for u in picture_archives(facts))
            for url, previous in evidence.originals_to_check(self.hashes):
                key = asset_key(url)
                if key not in scheduled:
                    probes[url] = previous
                    scheduled.add(key)
        # Share network work across equivalent spellings without rewriting the
        # source addresses used by links, withdrawal records or reviewed facts.
        aliases = defaultdict(list)
        current = set()
        for url in (*owners, *probes):
            try:
                address = target(url, asset=True, product_archive=url in archives)
                if url in archives:
                    fetcher.product_archives.add(address)
            except ValueError:
                address = url  # The fetcher will report the rejected original as before.
            aliases[address].append(url)
            if url in owners:
                current.add(address)
        pending = deque(aliases)
        stats = self.asset_stats
        stats.update(total=len(current), unattempted=len(current), historicalProbes=len(aliases) - len(current))

        def unresolved():
            return tuple(url for address in pending for url in aliases[address])

        if len(owners) > 2000:
            self._unverified_assets(unresolved(), "官网原件数量超出限制")
            raise BudgetExceeded("官网原件数量超出限制")

        async def prepare(address: str) -> assets.Original:
            urls = aliases[address]
            first = urls[0]
            previous = probes.get(first) or self.originals.get(first, {})
            restricted = any(url in self.withdrawn or any(
                p in self.snapshot.restrictions for p in self.active.owners.get(asset_key(url), ())
            ) for url in urls)
            return await assets.prepare(self.repository, fetcher, address, {} if restricted else previous,
                                        self.now, check=self.check or address not in current, limiter=self.parsers)

        def linked(url):
            return url in probes or url in self.business_assets or any(asset_key(url) in e.owners for e in self.history)

        def accept(url, item, buffered):
            if url not in probes and not buffered:
                self.downloaded[url] = item
            if not linked(url):
                return
            digest = self._original_status(url, item["sha256"], buffered=buffered)
            if buffered:
                paths = set(owners.get(url, ()))
                self._defer_recovery(paths.union(self.active.owners.get(asset_key(url), ())))
                if url in self.withdrawn:
                    self.deferred.update(paths)
            if url in probes:
                if probes[url]["sha256"] != item["sha256"]:
                    self._report("", "restricted", "历史原件摘要已变化，相关转录暂停引用", url)
            elif digest:
                self._report(owners[url][0], "asset", f"- {digest}\n+ {item['sha256']}", url)

        def consume(slot: _Pending[assets.Original], buffered: bool) -> None:
            urls = aliases[slot.url]
            try:
                original = slot.result()
                item = original.metadata if buffered else original.save(self.repository)
            except BudgetExceeded:
                raise
            except assets.InvalidOriginal as exc:
                for url in urls:
                    self.missing_assets[url] = str(exc)
                    if url in probes:
                        self._report("", "restricted", f"历史原件已失效，相关转录暂停引用。{exc}", url)
                    elif url in self.business_assets:
                        self.errors.append(f"{url} — {exc}")
                    if linked(url):
                        self._original_status(url, None, buffered=buffered)
                return
            except ValueError as exc:
                self._unverified_assets(tuple(urls), str(exc))
                for url in urls:
                    if url in probes or url in self.business_assets:
                        self.errors.append(f"{url} — {exc}")
                return
            if slot.url in current and not buffered:
                stats["successful"] += 1
                if monotonic() - fetcher.started_at <= 45 * 60:
                    stats["successfulAt45Minutes"] += 1
            for url in urls:
                accept(url, item, buffered)

        try:
            await self._ordered(fetcher, "assets", pending, prepare, consume)
        except BudgetExceeded as exc:
            self._unverified_assets(unresolved(), str(exc))
            raise
        finally:
            stats["unattempted"] = sum(u not in fetcher.attempted for u in pending if u in current)
            stats["failed"] = stats["total"] - stats["successful"] - stats["unattempted"]

    def _unverified_assets(self, urls: tuple[str, ...], reason: str) -> None:
        for url in urls:
            self.missing_assets.setdefault(url, reason)
        keys = {asset_key(url) for url in urls} - self.buffered_assets
        self._restrict({e: e.unverified_assets(self.active, keys) for e in self.history[1:]})

    def _confirmed_missing(self, doc) -> bool:
        kind = doc.metadata["page_type"]
        if self.errors:
            return False
        if kind in COLUMN_KINDS or kind in {"product_detail", "news_article"}:
            return detail(doc.source_url) in self.missing
        # Only inventories can prove a disappearance. Fixed policy, brand and
        # support pages cannot be removed just because their menu link vanished.
        return _CATALOGUES.get(kind, kind) in self.directories and kind != "driver_catalog"

    def _absence(self, path: str, changes: dict, sources: dict) -> None:
        doc = self.old[path]
        source = self.sources[path].copy()
        identity = self.active.identities[path]
        count = self.confirmations.get(identity)
        if identity in self.pending_review:
            source.update(missing=self.strikes.get(identity, 0), warning=UNLISTED)
            self._report(path, "restricted", UNLISTED, doc.source_url)
        elif path in self.invalid:
            self._report(path, "restricted", self.invalid[path], doc.source_url)
        elif not count and path in self.blocked:
            self._report(path, "restricted", self.blocked[path], doc.source_url)
        elif not count:
            source["warning"] = "本次官网检查不完整，沿用上次核验结果。"
        else:
            source.pop("warning", None)
            source.update(missing=count, checkedAt=self.now.isoformat())
            message = "官网已连续两轮确认下架" if count >= 2 else "官网目录缺失，等待下轮复核"
            if count >= 2:
                changes[path] = None
            self._report(path, "removed" if count >= 2 else "restricted", message, doc.source_url)
        sources[path] = source

    def _confirm_absences(self) -> None:
        """Count each identity once per complete round, including historical-only identities."""
        for evidence in self.history:
            for path in evidence.paths.values():
                identity = evidence.identities[path]
                if (self.bindings[identity] is not evidence or identity in self.present
                        or not self._confirmed_missing(evidence.docs[path])):
                    continue
                self.confirmations[identity] = min(2, self.strikes.get(identity, 0) + 1)
        # Only the authoritative binding determines absence. Every retained
        # copy and its own dependents must lose eligibility in the same commit.
        self._restrict_identities(set(self.confirmations), "官网目录缺失，等待下轮复核")

    def _compare_sources(self) -> None:
        current_records = {k: r for k, r in self.records.items() if self.destinations[k] not in self.deferred}
        notes = comparison.conflicts(current_records)
        if self.probes:
            blocked = {asset_key(url) for url in self.probes if url in self.resolved}
            notes = {key: [note for note in entries if not any(
                asset_key(url) in blocked for url in comparison.citations(note))]
                for key, entries in notes.items()}
        restrict = {}
        for evidence in self.history:
            reasons = {}
            for source in self.provenance.values():
                key = source["key"]
                path = evidence.paths.get(key)
                previous = evidence.sources.get(path, {})
                current = notes.get(key, [])
                if (verification.same_fingerprint(previous, self.records[key], source["fingerprint"])
                        and path not in evidence.blocked
                        and path not in evidence.snapshot.restrictions):
                    current = comparison.preserve_unavailable(current, previous.get("conflicts", ()), self.unavailable)
                if evidence is self.active:
                    source["conflicts"] = current
                    source["dependencies"] = comparison.dependencies(source)
                    if current != notes.get(key, []):
                        source["warning"] = "本轮未能复核关联的官方来源，沿用上次核验的差异记录。"
                        source["checkedAt"] = previous["checkedAt"]
                if "conflicts" in previous and current != previous["conflicts"]:
                    reasons[path] = "官方来源之间的对照结果已发生变化"
            restrict[evidence] = reasons
        self._restrict(restrict)

    def _confirmed_swap(self, path: str, source: dict, groups: dict, held: set[str]) -> bool:
        """Recognize only a complete one-to-one exchange of two known product endpoints."""
        if not self.products_complete or path not in self.active.product_codes:
            return False
        old = self.active.identity_key(path)
        new = source["identityKey"]
        if (not old or old == new or old in held or new in held or len(groups.get(old, ())) != 1
                or len(groups.get(new, ())) != 1):
            return False
        other = groups[old][0]
        return (other in self.active.product_codes and self.active.identity_key(other) == new
                and all(len(self.active.skus[self.active.product_codes[p]]) == 1
                        and self.paths.get(self.provenance[p]["key"]) == p
                        and detail(self.old[p].source_url) == self.provenance[p]["finalUrl"]
                        for p in (path, other)))

    def _conflicting_identities(self) -> None:
        """Resolve pending identities and their citations before judging effective changes."""
        held = set()
        endpoints = set()
        for evidence in self.history:
            for path, doc in evidence.docs.items():
                source = evidence.sources[path]
                if source.get("identityReview"):
                    if alias := evidence.identity_key(path):
                        held.add(alias)
                    endpoints.add(asset_key(source.get("finalUrl") or doc.source_url))
        groups = defaultdict(list)
        for path, source in self.provenance.items():
            if key := source["identityKey"]:
                groups[key].append(path)
        for path, source in self.provenance.items():
            key = source["identityKey"]
            record = self.records[source["key"]]
            if (not key or key in held or (self.active.needs_review(record, path)
                                          and not self._confirmed_swap(path, source, groups, held))):
                source["identityReview"] = True
        duplicates = {path for paths in groups.values() if len(paths) > 1 for path in paths}
        if duplicates:
            self.errors.append(f"{len(duplicates)} 条官网资料存在重复的业务身份，已暂停引用。")
            for path in duplicates:
                self.provenance[path]["identityReview"] = True
        # A missing page remains part of the candidate until its removal is
        # confirmed. Keep citations through that page in the dependency graph.
        sources = {path: comparison.with_endpoint(self.sources[path], doc.source_url)
                   for path, doc in self.old.items()}
        sources.update(self.provenance)
        unresolved = {path for path, source in sources.items() if source.get("identityReview")}
        if not unresolved and not endpoints:
            return
        dependents = comparison.dependents(sources)
        cited = {path for path, source in sources.items() if endpoints & comparison.reference_keys(source)}
        affected = comparison.affected_paths(dependents, unresolved | cited)
        restrict = defaultdict(dict)
        for path in affected:
            reason = _UNRESOLVED if path in unresolved else "关联的官网资料身份不明确，等待人工核验"
            if path not in self.provenance:
                if self.old[path].metadata.get("source_status") != "changed_unverified":
                    restrict[self.active][path] = reason
                continue
            self.invalid[path] = self.provenance[path]["warning"] = reason
            for evidence in self.history:
                previous = evidence.paths.get(self.provenance[path]["key"])
                if previous and evidence.docs[previous].metadata.get("source_status") != "changed_unverified":
                    restrict[evidence][previous] = reason
        self._restrict(restrict)

    def _refresh_observations(self, path: str, source: dict) -> dict:
        """A fresh fetch does not add missing bytes to an immutable archived page."""
        previous = self.sources.get(path)
        if not previous or not previous.get("htmlSha256"):
            return source
        observed = previous.copy()
        for key in ("lastAttemptAt", "publisherEntryCheckedAt"):
            if key in source:
                observed[key] = source[key]
        for key in ("checkedAt", "checkedHtmlSha256", "missingAssets", "missing", "warning", "listingConflict",
                    "reviewableManual", "bodyCheckedAt"):
            if key in source:
                observed[key] = source[key]
            else:
                observed.pop(key, None)
        gaps = {item["url"]: item for item in observed.get("missingAssets", ())}
        archived = set(map(resource_url, self.links.get(path, ())))
        for url in previous.get("pageAssets", ()):
            if url not in archived and url not in gaps:
                reason = "本轮已下载，历史快照未归档，等待下次有效发布" if url in self.downloaded else "历史快照未归档"
                gaps[url] = {"url": url, "reason": reason}
        if gaps:
            observed["missingAssets"] = list(gaps.values())
        return observed

    def _finish(self, fetcher: Fetcher) -> dict:
        self.progress({"phase": "compare", "done": 0, "total": len(self.records), "bytes": fetcher.bytes})
        changes = {path: raw for path, raw in self.restored.items() if path not in self.deferred}
        sources, links = {}, {}
        changed_links = False
        if not self.errors:
            self._confirm_absences()
        for key, path in self.paths.items():
            if key not in self.records:
                self._absence(path, changes, sources)
        for key, record in self.records.items():
            if fetcher.cancelled():
                raise CancelledError
            path = self.destinations[key]
            if path in self.deferred:
                continue
            prior = self.old.get(path)
            source = self.provenance[path]
            # Rolled-back or interrupted generations can still contain the
            # old BLOB. A timeout cannot prove that its transcript is safe.
            available = {u: self.downloaded[u] for u in self.resources[path] if u in self.downloaded}
            cached = {}
            if path not in self.blocked and path not in self.snapshot.restrictions:
                for original in self.links.get(path, ()):
                    url = resource_url(original)
                    if url not in self.withdrawn and url not in available:
                        # Preserve a legacy database key during an outage. Its
                        # replacement key is only stored on successful fetch.
                        cached[url] = original
                        available[url] = self.originals[original]
            src = self.sources.get(path, {})
            shared = set(source["pageAssets"])
            missing = [u for u in self.resources[path] if u not in self.downloaded]
            source["missingAssets"] = [{"url": url, "reason": self.missing_assets[url]} for url in missing]
            missing = [u for u in missing if u not in shared]
            known_dead = set(self.withdrawn).union(map(resource_url, src.get("withdrawn", ())))
            if path in self.snapshot.restrictions:
                # A failed publication or rollback can retain an old URL. Do
                # not expose unconfirmed originals while clearing restrictions.
                known_dead.update(missing)
            source["withdrawn"] = [u for u in missing if u in known_dead]
            if missing:
                source["warning"] = source.get("warning", "") + missing_assets_warning(len(missing))
            for note in source["conflicts"]:
                self._report(path, "conflict", note, record.source_url)
            baseline = parse_document(path, self.reviewed[path]) if path in self.reviewed else None
            verified = datetime.fromisoformat(source["checkedAt"]).date().isoformat()
            unchanged = verification.same_fingerprint(src, record, source["fingerprint"])
            if source.get("warning") and src.get("verifiedDate") and unchanged:
                verified = src["verifiedDate"]
            rendered = verification.render(
                path, record, baseline, available, verified,
                source["conflicts"], self.invalid.get(path, ""), prior=prior, withdrawn=frozenset(source["withdrawn"]),
            )
            rendered = reviews.merge(self.repository, path, rendered, src, source, available, check=self.check)
            sources[path] = source
            files = [cached.get(u, u) for u in self.resources[path] if u in available]
            files.extend(u for u in self.links.get(path, ()) if "://" not in u and u.rsplit("/", 1)[-1] in rendered.body)
            old_files = self.links.get(path, [])
            if files != old_files:
                links[path] = files
                old_shared = set(src.get("pageAssets", ()))
                if ([u for u in files if resource_url(u) not in shared]
                        != [u for u in old_files if resource_url(u) not in old_shared]):
                    changed_links = True
            if (prior and unchanged
                    and rendered.body.split() == prior.body.split()
                    and all(rendered.metadata.get(k) == prior.metadata.get(k) for k in _ANSWER_FIELDS)
                    and src.get("conflicts") == source["conflicts"]
                    and (rendered.restricted or path not in self.snapshot.restrictions and path not in self.blocked)):
                continue
            changes[path] = rendered.raw
            kind = "restricted" if rendered.restricted else "changed" if prior else "added"
            detail = comparison.changeset(prior.body if prior else "", rendered.body)
            self._report(path, kind, detail or "来源、关联资源或核验状态变化", record.source_url)

        self.external.merge(changes, sources, links, self.downloaded)
        candidate = None
        if not self.check:
            if fetcher.cancelled():
                raise CancelledError
            changed_assets = any(u in self.business_assets and u in self.originals
                                 and self.originals[u]["sha256"] != data["sha256"]
                                 for u, data in self.downloaded.items())
            updates = dict(sources=sources, assets=self.downloaded, links=links,
                           missing=self.confirmations if not self.errors else {})
            if changes or changed_assets or changed_links:
                candidate = self.repository.stage(self.snapshot.version, changes, **updates)
            else:
                # Preserve the evidence from publication, including the locator
                # and capture time, even if an unrelated template was replaced.
                updates["sources"] = {p: self._refresh_observations(p, s) for p, s in sources.items()}
                updates["links"] = {}
                updates["assets"] = {u: data for u, data in self.downloaded.items()
                                     if self.originals.get(u, {}).get("sha256") == data["sha256"]}
                self.refresh(self.snapshot.version, **updates)
        return {
            "candidate": candidate, "changes": self.changes, "complete": not self.errors, "errors": self.errors,
            "pendingReviewCount": len(self.pending_review), "coverage": coverage.round_summary(self),
            "discovery": self.discovery.report(), "external": self.external.report,
            "missingAssets": [{"url": url, "reason": reason} for url, reason in self.missing_assets.items()],
            "counts": {"pages": self.pages, "assets": len(self.downloaded), "records": len(self.records),
                       "bytes": fetcher.bytes, "requests": fetcher.requests},
        }

    async def execute(self, cancelled: Callable[[], bool], *, supplement: bool = False) -> dict:
        async with Fetcher(cancelled, limits=self.limits) as fetcher:
            durations = {}
            start = fetcher.started_at

            def phase(name: str) -> None:
                nonlocal start
                now = monotonic()
                durations[name] = round((now - start) * 1000)
                start = now

            if supplement:
                report = await external.supplement(self, fetcher)
                phase("external")
            else:
                report = await self._main(fetcher, phase)
            report["collection"] = {
                "settings": self.limits.as_dict(), "effectiveThreads": self.parsers.limiter.total_tokens,
                "peakParsers": self.parsers.peak, "durationMs": durations, **fetcher.stats,
            }
            if not supplement:
                report["collection"]["mainAssets"] = self.asset_stats
            return report

    async def _main(self, fetcher: Fetcher, phase: Callable[[str], None]) -> dict:
        self._restrict({
            e: {path: _UNRESOLVED for paths in e.ambiguous.values() for path in paths}
            for e in self.history if e.ambiguous
        })
        try:
            await self._scan(fetcher)
        except BudgetExceeded as exc:
            if not self.probing_history:
                self.products_complete = False
            self.errors.append(str(exc))
        self._resolve_moves()
        self._defer_unconfirmed_reappearances()
        # A failed index can hide entire pagination branches or product
        # series. Their URLs were never queued, so no fetch failure exists.
        unresolved = set().union(*(e.page_urls for e in self.history)) - self.resolved
        if self.errors:
            self.unavailable.update(unresolved)
        # A row can move to a different page or subgroup. Reading its old
        # page does not verify the row when the whole list did not load.
        incomplete = {"wallpaper", "driver_entry"} - self.directories
        unseen = {e: {path for key, path in e.paths.items()
                      if key not in self.observed and e.docs[path].metadata["page_type"] in incomplete}
                  for e in self.history[1:] if incomplete}
        self._restrict({e: e.unverified_pages(self.active, unresolved, unseen=unseen.get(e))
                        for e in self.history[1:]})
        self._compare_sources()
        self._conflicting_identities()
        self._resolve_presence()
        phase("pages")
        try:
            await self._originals(fetcher)
        except BudgetExceeded as exc:
            self.errors.append(str(exc))
        # A later withdrawal can remove the active evidence that allowed a
        # temporary outage earlier in this round. Recheck before publication.
        if unresolved or self.missing_assets or any(unseen.values()):
            missing = {asset_key(url) for url in self.missing_assets} - self.buffered_assets
            self._restrict({e: {**e.unverified_pages(self.active, unresolved, unseen=unseen.get(e)),
                                **e.unverified_assets(self.active, missing)} for e in self.history[1:]})
        # Only the main site's observations can establish a missing official record.
        phase("assets")
        self.external = await external.collect(self, fetcher)
        phase("external")
        report = self._finish(fetcher)
        phase("compare")
        return report


def run(repository: Repository, *, check: bool, cancelled: Callable[[], bool],
        progress: Callable[[dict], None], refresh: Callable | None = None,
        limits: CrawlLimits = CrawlLimits(), supplement: bool = False) -> dict:
    """Run inside a manager worker thread, interrupting slow network reads on shutdown."""
    async def guarded():
        process = psutil.Process()
        peak_rss = 0

        def sample_memory():
            nonlocal peak_rss
            try:
                peak_rss = max(peak_rss, process.memory_info().rss)
            except (psutil.Error, OSError):
                pass  # Resource telemetry must not interrupt verification.

        async def watch(scope):
            while not cancelled():
                sample_memory()
                await anyio.sleep(.2)
            scope.cancel()

        async with _tasks() as group:
            group.start_soon(watch, group.cancel_scope)
            try:
                crawl = _Round(repository, check, progress, refresh, limits=limits)
                report = await crawl.execute(cancelled, supplement=supplement)
                sample_memory()
                if peak_rss:
                    report["collection"]["peakRssBytes"] = peak_rss
                return report
            finally:
                group.cancel_scope.cancel()
        raise CancelledError

    if supplement and check:
        raise ValueError("检查差异不能同时提交外链补采")
    if cancelled():
        raise CancelledError
    return anyio.run(guarded)
