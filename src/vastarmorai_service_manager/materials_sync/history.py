"""Evidence from one retained version, including paths that only exist after rollback."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from hashlib import sha256
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from vastarmorai_mcp_materials.materials import parse_document

from . import adapters, comparison, verification
from .adapters.contracts import ORIGIN, business_key, wallpaper_filter
from .comparison import asset_key

if TYPE_CHECKING:
    from .repository import Repository


UNCHECKED = "历史版本独有的来源本轮未完成复核，暂停引用"
UNLISTED = "官网目录已移除该条目，但原详情仍可访问，暂停引用并等待核验"


def detail(source: str) -> str:
    parsed = urlsplit(source)
    query = "?" + parsed.query if parsed.query and wallpaper_filter(source) else ""
    return ORIGIN + parsed.path + query


def resource_url(url: str) -> str:
    """An HTTP resource keeps its authority and query, never the local fragment."""
    return url.partition("#")[0] if "://" in url else url


def news_disputes(records: dict[str, adapters.Record]) -> dict[str, str]:
    """同一新闻只允许在一页目录出现，标题和日期须与其详情相符。"""
    entries = defaultdict(list)
    articles = {}
    for record in records.values():
        if record.page_type == "news_catalog":
            for entry in record.facts["entries"]:
                entries[entry["url"]].append((record.key, entry))
        elif record.page_type == "news_article":
            articles[record.source_url] = record
    conflicts = {}
    for url, rows in entries.items():
        article = articles.get(url)
        entry = rows[0][1]
        if len(rows) > 1:
            reason = "新闻在不同目录分页重复出现"
        elif article and (entry["title"] != article.title
                          or entry["published_date"] != article.facts["published_date"]):
            reason = "新闻目录与详情的标题或发布日期不一致"
        else:
            continue
        for key, _ in rows:
            conflicts[key] = reason
        conflicts["news_article:" + urlsplit(url).path] = reason
    return conflicts


class Evidence:
    """Never infer that a previous version has the same documents or dependencies."""

    def __init__(self, repository: Repository, version: int | None = None):
        self.snapshot = repository.snapshot(version)
        self.identities = repository.identities(self.snapshot.version)
        self.by_identity = {identity: path for path, identity in self.identities.items()}
        self.page_evidence = {}
        self.attached = defaultdict(set)
        self.sources = repository.sources(self.snapshot.version)
        self.originals = repository.assets(self.snapshot.version)
        self.links = repository.links(self.snapshot.version)
        # Do not let private uploads participate in website identity, citation or absence checks.
        for path in self.sources.keys() - self.snapshot.documents.keys():
            if path.startswith("Knowledge/"):
                self.sources.pop(path)
                self.by_identity.pop(self.identities.pop(path))
                for url in self.links.pop(path, ()):
                    self.originals.pop(url, None)
        self.digests = defaultdict(set)
        for url, original in self.originals.items():
            self.digests[asset_key(url)].add(original["sha256"])
        endpoints = {}
        self.owners = defaultdict(set)
        self.page_urls = set()
        self.citations = defaultdict(dict)
        self.skus = defaultdict(list)
        self.product_codes = {}
        self.blocked: dict[str, str] = {}
        self.docs = {}
        self.manual = defaultdict(dict)
        self.paths = {}
        self.ambiguous = defaultdict(set)
        for path, raw in self.snapshot.documents.items():
            doc = parse_document(path, raw)
            endpoints[path] = comparison.with_endpoint(self.sources[path], doc.source_url)
            # A legacy key on a manually reviewed external article does not
            # make the article an official page or a target for discovery.
            if urlsplit(doc.source_url).hostname not in {"www.vastarmor.com", "www.vastarmor.com.cn"}:
                self.manual[doc.metadata.get("page_type")][path] = doc
                continue
            source = self.sources[path]
            if doc.metadata.get("page_type") == "official_channels":
                doc = verification.homepage_evidence(doc, source)
            key = source.get("key")
            if not isinstance(key, str) or not key or key.endswith(".md"):
                key = adapters.identify(path, doc.metadata, doc.body)
            if not key:
                self.manual[doc.metadata.get("page_type")][path] = doc
                continue
            if key in self.paths:
                self.ambiguous[key].add(self.paths.pop(key))
            if key in self.ambiguous:
                self.ambiguous[key].add(path)
            else:
                self.paths[key] = path
            self.docs[path] = doc
            self.page_urls.add(detail(doc.source_url))
            # A product cites only its own banner targets and images. Seed
            # transcripts also supply digests when the bytes are not archived.
            if doc.metadata["page_type"] == "product_detail":
                images = {(row["url"], image): None for row in source.get("facts", {}).get("banners", ())
                          for image in row["images"]}
                if banner := verification.reviewed_banner(doc):
                    images[banner[:2]] = banner[2]
                if images:
                    self.citations[ORIGIN + "/"][path] = [(*pair, digest) for pair, digest in images.items()]
            elif manual := verification.reviewed_manual(doc):
                self.citations[ORIGIN + "/Manual/"][path] = [(None, *manual)]
            # An official URL can serve several records or different bytes over time.
            # Compare the evidence itself, excluding checks and local path labels.
            self.page_evidence[path] = (
                asset_key(doc.source_url), asset_key(source.get("finalUrl") or doc.source_url),
                source.get("htmlSha256"), source.get("fingerprint"), doc.title, sha256(doc.body.encode()).digest(),
            )
            if doc.metadata["page_type"] == "product_detail":
                identity = source.get("facts", {}).get("skus") or doc.skus
                if identity:
                    codes = frozenset(s.upper() for s in identity)
                    self.product_codes[path] = codes
                    self.skus[codes].append(key)
            shared = set(source.get("pageAssets", ()))
            withdrawn = {asset_key(url) for url in source.get("withdrawn", ())}
            for url in self.links.get(path, ()):
                key = asset_key(url)
                if resource_url(url) not in shared and key not in withdrawn:
                    self.attached[path, key].add(self.originals[url]["sha256"])
            for url in (*doc.metadata.get("asset_urls", ()), *self.links.get(path, ())):
                if resource_url(url) not in shared:
                    self.owners[asset_key(url)].add(path)
        self.dependents = comparison.dependents(endpoints)
        self.page_urls.update(self.citations)
        for citations in self.citations.values():
            for path, images in citations.items():
                for _, url, digest in images:
                    self.owners[asset_key(url)].add(path)
                    if digest:
                        self.digests[asset_key(url)].add(digest)

    def changed_citations(self, url: str, page: adapters.Page) -> dict[str, str]:
        reasons = {path: "官网核验原图或链接归属已变化，暂停引用旧转录"
                   for path, images in self.citations.get(url, {}).items()
                   if not all(verification.cited_image_present(page.records, target, image)
                              for target, image, _ in images)}
        # A listing can already contradict a stored article, even if fetching
        # its replacement later times out or is cancelled.
        for record in page.records:
            if record.page_type not in {"news_catalog", "site_column"}:
                continue
            news = record.page_type == "news_catalog"
            for entry in record.facts.get("entries", ()):
                target = urlsplit(entry["url"]).path
                if news:
                    kind = "news_article"
                else:
                    kind = "site_column" if target.endswith("/") else "site_article"
                path = self.paths.get(f"{kind}:{target}")
                if path:
                    doc = self.docs[path]
                    date = doc.metadata.get("published_date")
                    # 新栏目日期可选。目录未标日期不代表已有日期失效。
                    listed = entry.get("published_date")
                    if doc.title != entry["title"] or (date and listed and str(date) != listed):
                        label = "新闻目录" if news else "栏目列表"
                        reasons[path] = f"官网{label}已更正标题或日期，等待重新核验详情"
        return reasons

    def retained_product_url(self, path: str, url: str) -> bool:
        """A new series can leave the public inventory after its first verified publication."""
        match = adapters.products.DETAIL.fullmatch(urlsplit(url).path)
        if not match or not adapters.products.series_name(match[1]):
            return False
        source = self.sources[path]
        return (path in self.product_codes and source.get("facts", {}).get("series") == match[1]
                and source.get("url") == source.get("finalUrl") == self.docs[path].source_url == url
                and source.get("key") == "product_detail:" + urlsplit(url).path
                and bool(source.get("htmlSha256") and source.get("fingerprint")))

    def identity_key(self, path: str) -> str | None:
        source = self.sources[path]
        doc = self.docs[path]
        try:
            return source.get("identityKey") or business_key(path, doc.metadata, doc.body, source.get("facts"))
        except (ValueError, KeyError, TypeError):
            return None

    def same_identity(self, path: str, record: adapters.Record) -> bool:
        """Source presence can be confirmed independently of permission to cite it."""
        original = self.identity_key(path)
        if not original or original != record.identity_key:
            return False
        return asset_key(self.docs[path].source_url) == asset_key(record.source_url)

    def _verified_path(self, identity: str) -> str | None:
        path = self.by_identity.get(identity)
        if (path not in self.docs or path in self.snapshot.restrictions or path in self.blocked
                or self.sources[path].get("identityReview")
                or self.docs[path].metadata.get("source_status") != "body_verified"):
            return None
        return path

    def unverified_pages(self, active: Evidence, unavailable: set[str], *,
                         unseen: set[str] | None = None) -> dict[str, str]:
        """An outage cannot validate evidence that would first appear on rollback."""
        if self.snapshot.version == active.snapshot.version:
            return {}
        reasons = {}
        unchecked = {path for url in unavailable for path in self.citations.get(url, ())}
        for path, doc in self.docs.items():
            if detail(doc.source_url) not in unavailable and path not in unchecked and not (unseen and path in unseen):
                continue
            current = active._verified_path(self.identities[path])
            if not current or self.page_evidence[path] != active.page_evidence[current]:
                reasons[path] = UNCHECKED
        return reasons

    def unverified_assets(self, active: Evidence, keys: set[str]) -> dict[str, str]:
        """A URL declaration alone cannot prove an attachment or its association with this record."""
        if self.snapshot.version == active.snapshot.version:
            return {}
        reasons = {}
        for key in keys:
            for path in self.owners.get(key, ()):
                current = active._verified_path(self.identities[path])
                archived = self.attached.get((path, key))
                if not current or not archived or archived != active.attached.get((current, key)):
                    reasons[path] = UNCHECKED
        return reasons

    def match(self, record: adapters.Record) -> str:
        """Resolve a unique move before checking whether its logical filename is occupied."""
        if record.page_type == "product_detail" and record.key not in self.paths:
            matches = self.skus.get(frozenset(record.facts["skus"]), ())
            if (len(matches) == 1 and matches[0] in self.paths
                    and not self.needs_review(record, self.paths[matches[0]])):
                return matches[0]
        return record.key

    def destination(self, record: adapters.Record, occupied: set[str]) -> str:
        """Keep legacy relative paths. An unrelated file cannot claim a new source by name."""
        if record.key in self.ambiguous:
            raise ValueError(f"资料库中的来源标识无法唯一确认 {record.key}")
        # SKU matches are tentative until every official detail URL is known.
        existing = self.paths.get(record.key)
        path = existing or record.path
        if not existing and (path in self.snapshot.documents or path in occupied):
            suffix = sha256(record.key.encode()).hexdigest()[:16]
            path = f"{path.removesuffix('.md')}-{suffix}.md"
            if path in self.snapshot.documents:
                raise ValueError(f"资料路径无法唯一确认 {record.key}")
        if path in occupied:
            raise ValueError(f"条目标识发生冲突 {record.key}")
        return path

    def needs_review(self, record: adapters.Record, path: str) -> bool:
        """A reused URL or multiple candidate products cannot prove a unique identity."""
        if self.sources.get(path, {}).get("identityReview"):
            return True
        if record.page_type != "product_detail":
            return False
        codes = frozenset(record.facts["skus"])
        return (len(self.skus.get(codes, ())) > 1
                or path in self.product_codes and self.product_codes[path] != codes)

    def originals_to_check(self, seed_hashes: dict[str, str]) -> Iterator[tuple[str, dict]]:
        """An unreachable page can still own an independently verifiable attachment."""
        for path, doc in self.docs.items():
            if (self.blocked.get(path) not in (None, UNCHECKED)
                    or self.snapshot.restrictions.get(path) not in (None, UNCHECKED)):
                continue
            shared = set(self.sources[path].get("pageAssets", ()))
            for url in self.links.get(path, ()):
                if (url.startswith(("https://www.vastarmor.com.cn/", "https://www.vastarmor.com/"))
                        and resource_url(url) not in shared):
                    yield resource_url(url), self.originals[url]
            if "fingerprint" not in self.sources[path]:
                # Some seed transcripts have verified digests but no local bytes.
                for url in doc.metadata.get("asset_urls", ()):
                    if digest := seed_hashes.get(asset_key(url)):
                        yield resource_url(url), {"sha256": digest}
        for citations in self.citations.values():
            for path, images in citations.items():
                if path not in self.blocked and path not in self.snapshot.restrictions:
                    for _, url, digest in images:
                        if digest:
                            yield resource_url(url), {"sha256": digest}

    def restrictions(self, reasons: dict[str, str]) -> dict[str, str]:
        """Expand dependencies in memory. The caller commits all retained versions together."""
        for dependent in comparison.affected_paths(self.dependents, set(reasons)) - reasons.keys():
            reasons[dependent] = "关联的官方来源已变化，旧版对照记录暂停引用"
        fresh = {path: reason for path, reason in reasons.items() if path not in self.blocked}
        self.blocked.update(fresh)
        return {path: reason for path, reason in fresh.items() if path not in self.snapshot.restrictions}

    def unavailable(self, url: str, message: str) -> dict[str, str]:
        return {path: message for path, doc in self.docs.items()
                if detail(doc.source_url) == url or path in self.citations.get(url, ())}

    def changed(self, path: str, record: adapters.Record, fingerprint: str, same_page: bool) -> bool:
        previous = self.sources[path]
        if "fingerprint" in previous:
            return not verification.same_fingerprint(previous, record, fingerprint)
        doc = self.docs[path]
        same_text = doc.title == record.title and doc.body.split() == record.body.split()
        return comparison.changed_from_seed(previous, record) or not (same_page or same_text)

    def original(self, url: str, digest: str | None,
                 seed_hashes: dict[str, str]) -> tuple[dict[str, str], str | None]:
        """Check bytes and dead links even if only the seed holds a transcription."""
        paths = self.owners.get(asset_key(url), ())
        if not paths:
            return {}, None
        digests = self.digests.get(asset_key(url), ())
        old = min((value for value in digests if value != digest), default=None)
        if not digests and any("fingerprint" not in self.sources[path] for path in paths):
            old = seed_hashes.get(asset_key(url))
        if digest is None or (old and digest != old):
            message = "原件已失效，相关转录已暂停" if not digest else "原件摘要发生变化，需重新核验相关转录"
            return {path: message for path in paths}, old
        return {}, None
