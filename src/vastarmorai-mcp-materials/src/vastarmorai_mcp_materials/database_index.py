"""Read-only publication handling for supervised materials instances."""
from __future__ import annotations

import http.client
import posixpath
import re
import sqlite3
import time
from collections.abc import Iterable
from dataclasses import dataclass, replace
from hashlib import sha256
from threading import Lock
from urllib.parse import urljoin

from . import database, knowledge_vectors, official_copies, official_metrics, preview_candidates, retrieval, vector_store, wechat
from .config import MaterialSettings, current_embedding
from .documents import _dated, _evidence_status, _in_category, _string_list
from .embedding_client import request_embeddings
from .materials import (
    MaterialDocument, MaterialIndex, SearchHit, _MaterialSnapshot, _Query,
    _finalise_content_views, _inherit_driver_attributes, _is_catalog, parse_document,
)
from .terms import _URL, _normalise
from .fragment_scope import frame_key, serving_copy, unavailable_frames
from .semantic_activity import SemanticAttempt


def _link_key(url: str) -> str:
    if url.startswith("https://www.vastarmor.com/"):
        url = "https://www.vastarmor.com.cn/" + url.removeprefix("https://www.vastarmor.com/")
    if url.startswith("https://www.vastarmor.com.cn/"):
        return url.partition("#")[0]
    if "mp.weixin.qq.com/" in url.lower():
        try:
            return "wechat:" + wechat.identity(url)
        except ValueError:
            # Ambiguous or incomplete identities can only match the original URL.
            pass
    return url


def _catalog_links(document: MaterialDocument) -> set[str]:
    urls = _URL.findall(document.body)
    if document.metadata.get("page_type") == "site_column":
        # related_urls records the parent. Only explicit child links in the
        # listing propagate a restriction up the hierarchy, never down it.
        for href in re.findall(r"\]\(([^()\s]+)\)", document.body):
            if not href.startswith(("http://", "https://")):
                try:
                    urls.append(urljoin(document.source_url, href))
                except ValueError:
                    continue
    else:
        urls.extend(_string_list(document.metadata.get("related_urls")))
    return {_link_key(url.rstrip("，。；")) for url in urls}


def _references(catalog: MaterialDocument, source: MaterialDocument, links: set[str]) -> bool:
    """Cover old relative links, absolute source links and plain SKU tables."""
    column = catalog.metadata.get("page_type") == "site_column"
    if not column and source.category != catalog.category and not _in_category(source, catalog.category):
        return False
    link = posixpath.relpath(source.relative_path, posixpath.dirname(catalog.relative_path))
    if f"]({link})" in catalog.body:
        return True
    if not column and not _is_catalog(source) and catalog.skus & source.skus:
        return True
    if _is_catalog(source) and _link_key(catalog.source_url) == _link_key(source.source_url):
        # Sibling catalogues can legitimately share URLs and SKUs.
        return False
    # For a share card the catalogue may cite either the WeChat page or the
    # publisher. Never treat the parent album in related_urls as the article.
    urls = {source.source_url, source.metadata.get("source_url"), source.metadata.get("content_source_url")}
    return any(url and _link_key(url) in links for url in urls)


def build_snapshot(source: database.Snapshot) -> _MaterialSnapshot:
    """Construct the identical evidence set for retrieval and vector indexing."""
    # The SQLite read transaction has ended before parsing starts. Reject the
    # whole candidate if even one document is malformed.
    documents = [
        parse_document(path, raw, restricted=path in source.restrictions, managed=True)
        for path, raw in database.snapshot_rows(source.documents.items())
    ]
    for i, doc in enumerate(documents):
        # The same body may have been rechecked since the last content revision.
        checked = source.checked_at.get(doc.relative_path)
        if checked and doc.metadata.get("source_status") == "body_verified":
            doc.metadata.update(verified_at=checked, last_checked_at=checked)
        if attempted := source.attempted_at.get(doc.relative_path):
            doc.metadata["last_checked_at"] = attempted
        undated_history = doc.relative_path in source.warnings and not _dated(doc.metadata)
        if (undated_history or not doc.body) and _evidence_status(doc.metadata) == "verified":
            # A failed visit can only retain prior evidence with a known date.
            documents[i] = parse_document(
                doc.relative_path, source.documents[doc.relative_path], restricted=True, managed=True,
            )
    # A catalog often repeats the SKU, capacity and title of an unverified
    # leaf. Withhold such a table too, including in overview and vector search.
    blocked = [doc for doc in documents if doc.metadata.get("source_status") == "changed_unverified"]
    links = {}
    while blocked:
        dependents = []
        for i, doc in enumerate(documents):
            if not _is_catalog(doc) or doc.metadata.get("source_status") == "changed_unverified":
                continue
            if i not in links:
                links[i] = _catalog_links(doc)
            if any(_references(doc, leaf, links[i]) for leaf in blocked):
                documents[i] = parse_document(
                    doc.relative_path, source.documents[doc.relative_path], restricted=True, managed=True,
                )
                dependents.append(documents[i])
        blocked = dependents
    official, sources, measurements = {}, {}, {}
    for i, doc in enumerate(documents):
        if (_is_catalog(doc) or doc.metadata.get("page_type") == "driver_entry"
                or _evidence_status(doc.metadata) != "verified"):
            continue
        record = source.official_sources.get(doc.relative_path)
        if record is not None and official_copies.eligible(doc.source_url, record):
            sources[doc.relative_path] = record
        copy = source.official.get(doc.relative_path)
        if not copy or copy.get("state") not in ("ready", "partial"):
            continue
        official[doc.relative_path] = copy = serving_copy(copy, official=True)
        if (doc.relative_path in sources and not doc.video_details and not doc.metadata.get("invalidated_fields")
                and not doc.metadata.get("invalidated_sections") and (rows := official_metrics.collect(copy, record))):
            measurements[doc.relative_path] = rows
        blocked = unavailable_frames(copy)
        hints = [line for part in copy["fragments"] if frame_key(part) not in blocked
                 for line in part.get("observations", ())]
        interpretation = "\n".join(dict.fromkeys(_normalise(h) for h in hints if isinstance(h, str) and h.strip()))
        documents[i] = replace(doc, interpretation=interpretation)
    return _MaterialSnapshot(
        documents=tuple(_finalise_content_views(_inherit_driver_attributes(documents))),
        version=source.version, epoch=source.head.epoch, warnings=source.warnings,
        knowledge=source.knowledge,
        official=official, official_sources=sources, measurements=measurements,
        restricted_paths={
            doc.relative_path: f"{doc.category}/_restricted/{sha256(doc.relative_path.encode()).hexdigest()}.md"
            for doc in documents if doc.metadata.get("source_status") == "changed_unverified"
        },
    )


def evidence_statuses(source: database.Snapshot) -> dict[str, str]:
    """Use the exact same filtered snapshot for the manager and both retrieval paths."""
    snapshot = build_snapshot(source)
    statuses = {}
    for document in snapshot.documents:
        path = document.relative_path
        status = _evidence_status(document.metadata)
        if path in snapshot.restricted_paths:
            status = "restricted"
        statuses[path] = status
    return statuses


@dataclass(frozen=True, slots=True)
class _ReadyIndex:
    version: int
    epoch: int
    model: str
    stamp: vector_store.Stamp
    vectors: retrieval.Vectors
    token: str = ""


class KnowledgeRevisionChanged(RuntimeError):
    """The knowledge snapshot changed before the search result could be returned."""


class DatabaseIndex(MaterialIndex):
    """Keep the published and prepared documents separate until the database commits."""

    def __init__(self, settings: MaterialSettings):
        super().__init__(settings)
        if settings.database is None:
            raise ValueError("缺少资料数据库路径")
        self.path = settings.database
        self._uuid = self._serving_head().uuid
        self._prepared: _MaterialSnapshot | None = None
        self._rebuild = Lock()
        self._prepared_operation: int | None = None
        self._cache = vector_store.cache_path(self.path)
        self._ready: _ReadyIndex | None = None
        self._building: vector_store.Manifest | None = None
        self.search_parallel = self._search_capacity(current_embedding(settings))

    @staticmethod
    def _search_capacity(embedding) -> int:
        return embedding.parallel if embedding and embedding.parallel else 4

    def search_knowledge(self, query: str = "", limit: int | None = None) -> dict:
        from .knowledge import search
        from .query import MAX_QUERY_CHARACTERS

        limit = self.settings.default_limit if limit is None else limit
        if type(limit) is not int or not 1 <= limit <= self.settings.max_limit:
            raise ValueError("录入资料的返回数量超出范围")
        if not isinstance(query, str) or len(query) > MAX_QUERY_CHARACTERS:
            raise ValueError("请缩短资料查询内容")
        snapshot = self._current_snapshot()
        head = self._head()
        if (snapshot.version, snapshot.epoch) == (head.active, head.epoch):
            result = search(self.settings, head, snapshot.knowledge, query, limit)
            if self._still_current(snapshot):
                return result
        raise KnowledgeRevisionChanged("资料已经变化，请重新查询")

    def vector_token(self) -> str:
        """A scheduling hint only. Queries still check the live head, file and model."""
        ready, snapshot = self._ready, self._snapshot
        if ready and (ready.version, ready.epoch) == (snapshot.version, snapshot.epoch):
            return ready.token
        return ""

    def _refresh_vectors(self, snapshot: _MaterialSnapshot, head: database.Head) -> None:
        # Loading and verification happen on the lifespan worker. Queries take
        # an immutable reference or use lexical retrieval without waiting.
        settings = current_embedding(self.settings)
        self.search_parallel = self._search_capacity(settings)
        if not settings or (snapshot.version, snapshot.epoch) != (head.active, head.epoch):
            self._ready = self._building = None
            return
        try:
            model = retrieval.model_key(settings)
            stamp = vector_store.stamp(self._cache)
            ready = self._ready
            if ready and (ready.version, ready.epoch, ready.model, ready.stamp) == (
                    head.active, head.epoch, model, stamp):
                return
            # Long foreground sessions can pause a partial build indefinitely.
            # Avoid re-tokenizing every document on each lifespan poll.
            target = self._building
            if (target is None or target.revision != head.revision
                    or target.model != model):
                target = self._building = vector_store.manifest(head.revision, snapshot.documents, settings)
            vectors = vector_store.load(self._cache, target)
            if vectors and stamp == vector_store.stamp(self._cache) and self._still_current(snapshot):
                self._building = None
                self._ready = _ReadyIndex(head.active, head.epoch, model, stamp, vectors,
                                          vector_store.ready_token(head.revision, model, stamp))
                return
        except (OSError, sqlite3.Error, ValueError, TypeError, OverflowError, RecursionError):
            pass
        self._ready = None

    def _rank_single(
        self, snapshot: _MaterialSnapshot, candidates: list[MaterialDocument], scope: _Query,
    ) -> list[SearchHit]:
        lexical = super()._rank_single(snapshot, candidates, scope)
        if snapshot.official:
            lexical = retrieval.rank_interpretations(scope, lexical)
        ready = self._ready
        if (ready is None or not candidates or (ready.version, ready.epoch) != (snapshot.version, snapshot.epoch)
                or not retrieval.can_expand(scope, lexical)):
            return lexical
        attempt = SemanticAttempt(scope._budget)
        budget = attempt.budget
        if time.monotonic() >= budget.deadline:
            return lexical
        scored, matches = 0, {}
        try:
            settings = current_embedding(self.settings)
            if (not settings or retrieval.model_key(settings) != ready.model
                    or ready.stamp != vector_store.stamp(self._cache)):
                return lexical

            def score(paths: Iterable[str]) -> dict[str, float]:
                nonlocal scored, matches
                prompt = retrieval.query_prompt(scope.text, settings)
                vector = attempt.request(request_embeddings, settings, prompt)
                deadline = budget.deadline
                eligible = tuple(paths)
                scores = retrieval.vector_scores(vector, eligible, ready.vectors, deadline=deadline)
                images = {}
                if snapshot.official and settings.vision:
                    revision = f"{self._uuid}:{snapshot.version}:{snapshot.epoch}"
                    images = knowledge_vectors.official_scores(
                        self.settings, revision, vector, eligible, snapshot.official, deadline,
                    )
                scored, matches = len(scores), retrieval.qualified_scores(scores, images, settings)
                return matches

            # Already thresholded per modality. A lower image score must survive rank fusion.
            hits = retrieval.hybrid_hits(candidates, scope, lexical, score, 0, deadline=budget)
            if (time.monotonic() < budget.deadline and self._ready is ready
                    and ready.stamp == vector_store.stamp(self._cache) and settings == current_embedding(self.settings)
                    and time.monotonic() < budget.deadline):
                attempt.accept(scored, matches)
                return hits
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, OverflowError, RecursionError):
            pass
        attempt.discard()
        preview_candidates.scores().clear()
        return lexical

    def _serving_head(self) -> database.Head:
        with database.reader(self.path, timeout=0.18) as db:
            if db.execute("SELECT 1 FROM transfer_manifest LIMIT 1").fetchone():
                raise ValueError("请先在目标机器导入资料数据库，不能直接使用导出文件")
            return database.read_head(db)

    def _head(self, head: database.Head | None = None) -> database.Head:
        head = head or self._serving_head()
        if head.uuid != self._uuid:
            raise RuntimeError("运行中的资料库已被替换，请停服后检查迁入文件")
        return head

    def _still_current(self, snapshot: _MaterialSnapshot) -> bool:
        head = self._head()
        return (snapshot.version, snapshot.epoch) == (head.active, head.epoch)

    def _cached(self, head: database.Head) -> tuple[_MaterialSnapshot | None, bool]:
        """Only pointer inspection and promotion take the shared query lock."""
        with self._lock:
            prepared = self._prepared
            active = (head.active, head.epoch)
            same_operation = self._prepared_operation == head.operation
            if prepared and same_operation and (prepared.version, prepared.epoch) == active:
                self._snapshot, self._prepared = prepared, None
            current = self._snapshot
            if (current.version, current.epoch) != active:
                return None, False
            ready = (prepared is not None and same_operation
                     and (prepared.version, prepared.epoch) == (head.pending, head.epoch + 1))
            return current, ready

    def _current_snapshot(self) -> _MaterialSnapshot:
        current, _ = self._cached(self._head())
        if current:
            return current
        # Coalesce misses, including restriction-only changes. Health and
        # already-prepared versions never wait on this slower path.
        with self._rebuild:
            for _ in range(2):
                current, _ = self._cached(self._head())
                if current:
                    return current
                source = database.snapshot(self.path)
                self._head(source.head)
                rebuilt = build_snapshot(source)
                if self._still_current(rebuilt):
                    with self._lock:
                        self._snapshot = rebuilt
                    return rebuilt
        raise RuntimeError("资料限制已变化，请稍后重新检索")

    def refresh_if_changed(self) -> bool:
        """Called by a single lifespan worker, even when the service has no clients."""
        previous = self._snapshot
        active = self._current_snapshot()
        head = self._head()
        _, ready = self._cached(head)
        if head.pending is None:
            with self._lock:
                self._prepared = None
        elif not ready:
            # A cancelled publication or a newer restriction must never
            # receive a readiness acknowledgement.
            source = database.snapshot(self.path, head.pending)
            self._head(source.head)
            candidate = build_snapshot(source)
            latest = self._head()
            if (candidate.version, candidate.epoch, source.head.operation) == (
                    latest.pending, latest.epoch, latest.operation):
                with self._lock:
                    self._prepared = replace(candidate, epoch=latest.epoch + 1)
                    self._prepared_operation = latest.operation
        self._refresh_vectors(active, head)
        return previous is not active

    def health(self) -> dict[str, int | str | None]:
        head = self._head()
        current, ready = self._cached(head)
        # Report the last loaded count during a rebuild, without acknowledging
        # either version until the matching safety epoch has been loaded.
        return {
            "materialsUuid": head.uuid,
            "materialsOperation": head.operation if ready else None,
            "materialsEpoch": head.epoch if ready else None,
            "materialsVersion": current.version if current else None,
            "materialsPrepared": head.pending if ready else None,
            "documentCount": len((current or self._snapshot).documents),
        }
