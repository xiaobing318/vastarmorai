"""Read official originals and publish their derived copies through the managed cutover."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError
import json
from os.path import commonprefix
import sqlite3
from typing import TYPE_CHECKING

from vastarmorai_mcp_materials import database, official_copies
from vastarmorai_mcp_materials.documents import _evidence_status

from . import catalog, originals, reviews, reviews_cache
from .schema import fingerprint

if TYPE_CHECKING:
    from .publisher import Publisher
    from .repository import Repository


_STALE = "官网资料或可用原件已变化，请刷新后重试"


def pending(repository: Repository, processor: str, *, retry: bool = False,
            stamps: dict[str, str] | None = None) -> tuple[str, list[str]]:
    """Select one pass. Incomplete results need a new input, processor or an explicit retry."""
    with catalog._view(repository.path) as (db, head, version, eligibility):
        if head.pending is not None:
            raise catalog.StaleRevision(_STALE)
        candidates = [
            (path, raw, url, encoded, database.link_digests(db, version, path))
            for path, raw, url, encoded, reviewable in db.execute(
                "SELECT path,raw,url,source,json_extract(source,'$.reviewableManual') FROM documents "
                "WHERE version=? AND restriction='' AND section<>'Knowledge'", (version,))
            if eligibility.get(path) == "verified" or reviewable
        ]
    ordered = []
    for path, raw, url, encoded, links in candidates:
        source = json.loads(encoded)
        if not official_copies.eligible(url, source):
            continue
        copy = official_copies.current(path, raw, source, links, private=True)
        if copy and copy["processor"] == processor and (not retry or copy["state"] == "ready"):
            continue
        meta, _ = official_copies.page(raw)
        if eligibility.get(path) == "verified":
            available = official_copies.available(source, links)
        elif not (available := official_copies.reviewable(meta, source, links)):
            continue
        if stamps is not None:
            # Register a retry identity even when reading a document's private
            # decisions or checkpoint will subsequently fail.
            stamps[path] = reviews_cache.key(processor, official_copies.binding(path, raw, source, links),
                                             source.get("reviewedFacts", []), source.get("conflicts", []))
        ordered.append((meta.get("page_type") != "product_detail", not available, path))
    return head.revision, [path for _, _, path in sorted(ordered)]


def _previous(db: sqlite3.Connection, head: database.Head, path: str, url: str, source: dict, body: str) -> dict:
    """Skip unrelated publications but never cross a restriction, different source or completed copy."""
    if not body or source.get("understanding") or head.previous is None or head.previous > head.active:
        return {}
    rows = db.execute(
        "SELECT d.version,d.raw,d.source,d.restriction,d.url FROM identities here JOIN identities prior USING(identity) "
        "JOIN documents d ON d.version=prior.version AND d.path=prior.path "
        "JOIN versions v ON v.id=d.version AND v.confirmed=1 "
        "WHERE here.version=? AND here.path=? AND d.version<=? ORDER BY d.version DESC",
        (head.active, path, head.previous),
    )
    for older, raw, encoded, restriction, origin in rows:
        previous = json.loads(encoded)
        meta, text = official_copies.page(raw)
        if (restriction or url != origin or not text or not official_copies.eligible(origin, previous)
                or previous.get("identityKey") != source.get("identityKey")
                or _evidence_status(meta) != "verified"):
            break
        if text != body:
            # When the opening is identical, keep enough context on both sides of the first change.
            offset = 0 if max(len(body), len(text)) <= 4000 else max(0, len(commonprefix((text, body))) - 1000)
            return {"version": older, "digest": fingerprint(text.encode()), "offset": offset,
                    "excerpt": text[offset:offset + 4000]}
        if previous.get("understanding"):
            break
    return {}


def comparisons(repository: Repository, revision: str, paths: list[str], saved: dict) -> dict:
    """Pin only the comparison window before the worker's own batches rotate older editions out."""
    wanted, result = set(paths), {}
    if not wanted:
        return {}
    rollback = repository.maintenance("lastRollback").get("epoch", 0)
    with catalog._view(repository.path, revision=revision) as (db, head, version, eligibility):
        retained = catalog.confirmed(db)
        rows = db.execute(
            "SELECT path,identity,raw,source,url FROM documents JOIN identities USING(version,path) "
            "WHERE version=? AND restriction='' AND section<>'Knowledge' AND json_type(source,'$.understanding') IS NULL",
            (version,),
        )
        for path, identity, raw, encoded, url in rows:
            if path not in wanted or eligibility.get(path) != "verified":
                continue
            source = json.loads(encoded)
            _, body = official_copies.page(raw)
            history = _previous(db, head, path, url, source, body)
            old = saved.get(path)
            if not history and not old:
                continue
            stamp = official_copies.binding(path, raw, source, database.link_digests(db, version, path))
            if (old and old["epoch"] >= rollback and old["version"] not in retained and old["identity"] == identity
                    and old["binding"] == stamp and fingerprint(old["excerpt"].encode()) == old["checksum"]
                    and version > old["active"] and head.epoch - old["epoch"] == version - old["active"]):
                # A restriction, rollback or other safety observation breaks this contiguous series.
                result[path] = old
            elif history:
                result[path] = {**history, "identity": identity, "binding": stamp,
                                "checksum": fingerprint(history["excerpt"].encode()),
                                "active": version, "epoch": head.epoch}
    return result


def read(repository: Repository, path: str, revision: str, *, review: bool = False) -> dict:
    """Keep evidence, attachment order and any previous text in one pinned view."""
    with catalog._view(repository.path, revision=revision) as (db, head, version, eligibility):
        if head.pending is not None:
            raise catalog.StaleRevision(_STALE)
        row = db.execute(
            "SELECT raw,title,url,source,digest IS NOT NULL FROM documents LEFT JOIN source_pages USING(version,path) "
            "WHERE version=? AND path=? AND restriction='' AND section<>'Knowledge'", (version, path),
        ).fetchone()
        if not row:
            raise catalog.StaleRevision(_STALE)
        raw, title, url, encoded, archived = row
        source = json.loads(encoded)
        if not official_copies.eligible(url, source):
            raise catalog.StaleRevision(_STALE)
        links = official_copies.available(source, database.link_digests(db, version, path))
        meta, body = official_copies.page(raw)
        stamp = official_copies.binding(path, raw, source, links)
        if eligibility.get(path) != "verified":
            if not (links := official_copies.reviewable(meta, source, links)):
                raise catalog.StaleRevision(_STALE)
            body = ""
        elif source.get("reviewBase"):
            # An approved excerpt did not verify the page's former placeholder body.
            body = ""
        previous = _previous(db, head, path, url, source, body)
        context = reviews.review_context(db, head, path, title, raw, source, links) if review else {}
    source.pop("reviewedFacts", None)
    source.pop("understanding", None)
    return {**context, "path": path, "raw": raw, "body": body, "previousBody": previous.get("excerpt", ""),
            "title": title, "url": url,
            "comparisonOffset": previous.get("offset", 0),
            "source": source, "links": links, "archived": bool(archived),
            "binding": stamp}


def publish(repository: Repository, publisher: Publisher, revision: str, copies: dict[str, dict],
            cancelled: Callable[[], bool], *, proofs: dict[str, set[str]] | None = None) -> dict:
    if cancelled():
        raise CancelledError
    if not copies:
        raise ValueError("缺少待发布的官网理解副本")
    changes, sources = {}, {}
    for path, copy in copies.items():
        if cancelled():
            raise CancelledError
        # Rejections don't change the revision. Re-read them while publication
        # excludes other review writers, before replacing any paired Markdown.
        record = read(repository, path, revision, review=True)
        if record["binding"] != copy.get("binding"):
            raise catalog.StaleRevision(_STALE)
        changes[path] = reviews.render_copy(repository, record, copy, (proofs or {}).get(path, set()), cancelled)
        sources[path] = record["source"]
    head = repository.head()
    if head.pending is not None or head.revision != revision:
        raise catalog.StaleRevision(_STALE)
    parent = head.active
    targets = publisher.capture()
    report = {"complete": True, "counts": {"records": len(copies)}}
    version = repository.stage(parent, changes, sources=sources, expected_revision=revision, understandings=copies)
    try:
        if cancelled():
            raise CancelledError
        publisher.publish(targets, parent, version, cancelled, task=None, report=report)
    except BaseException:
        repository.discard(version)
        raise
    finally:
        originals.prune_blobs(repository.path)
    return {**report, "revision": repository.head().revision}
