"""Read official originals and publish their derived copies through the managed cutover."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError
from copy import deepcopy
import json
from os.path import commonprefix
import sqlite3
from typing import TYPE_CHECKING

from vastarmorai_mcp_materials import database, evidence_projection, official_copies
from vastarmorai_mcp_materials.documents import _evidence_status
from vastarmorai_mcp_materials.fragment_scope import blocked_frames, frame_key, optional_charts

from . import catalog, official_wait, originals, review_safety, reviews, reviews_cache, veto
from .pipeline.official_evidence import supplement
from .schema import fingerprint

if TYPE_CHECKING:
    from .publisher import Publisher
    from .repository import Repository


_STALE = "官网资料或可用原件已变化，请刷新后重试"


def pending(repository: Repository, processor: str, *, retry: bool = False,
            execution: str = "", compatible: frozenset[str] = frozenset(),
            stamps: dict[str, str] | None = None, trials: dict | None = None,
            targeted_only: bool = False, parked: dict[str, tuple[str, str]] | None = None,
            selected: dict[str, tuple[str, str]] | None = None) -> tuple[str, list[str]]:
    """Select one pass. Incomplete results need a new input, processor or an explicit retry."""
    execution = execution or processor
    rollback = repository.maintenance("lastRollback").get("epoch", 0)
    with catalog._view(repository.path) as (db, head, version, eligibility):
        if head.pending is not None:
            raise catalog.StaleRevision(_STALE)
        attachments = reviews_cache.attachments(db, head, repository.vision_model)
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
        binding, copy_binding = official_wait.identities(path, raw, source, links)
        marker = official_wait.disposition(source, binding)
        trial = (trials or {}).get(binding)
        authorized = official_wait.authorized(trial, marker, rollback)
        if (marker or targeted_only) and not authorized:
            # Rollback can restore a waiting edition while a later reader's hold is still private.
            # A targeted worker can recover an interrupted cutover only for its published round.
            if marker and parked is not None and (not targeted_only or trial and trial["base"]
                    and all(marker.get(k) == v for k, v in official_wait.outcome(trial).items())):
                parked[path] = (binding, copy_binding)
            continue
        copy = official_copies.current(path, raw, source, links, private=True)
        same_layout = "skipOrigin" not in copy or copy["skipOrigin"] == official_wait.layout_key(binding)
        if not authorized and copy.get("skipped") and ("skipOrigin" not in copy or not same_layout):
            # A legacy exclusion may lack the ordered attachment/layout binding. Never infer
            # its reason or replay a possibly final decision through a routine backfill.
            continue
        if not authorized and copy and same_layout and (copy["processor"] == processor or copy["processor"] in compatible):
            # Legacy copies used their execution hash as the only processor identity.
            previous_run = copy.get("executionProcessor", copy["processor"])
            if ((copy["state"] == "ready" or (not retry and previous_run == execution))
                    and not supplement(copy, attachments.get(path, []))):
                # Reusing an older edition does not settle another execution's open round.
                if parked is not None:
                    parked[path] = (binding, copy["binding"])
                continue
        meta, _ = official_copies.page(raw)
        if eligibility.get(path) == "verified":
            available = official_copies.available(source, links)
        elif not (available := official_copies.reviewable(meta, source, links)):
            continue
        if stamps is not None:
            # Register a retry identity even when reading a document's private
            # decisions or checkpoint will subsequently fail.
            stamps[path] = official_wait.failure_stamp(execution, binding, trial["base"] if authorized else "", source)
        if selected is not None:
            selected[path] = (binding, copy_binding)
        ordered.append((meta.get("page_type") != "product_detail", not available, path))
    return head.revision, [path for _, _, path in sorted(ordered)]


def _previous(db: sqlite3.Connection, head: database.Head, path: str, url: str, source: dict, body: str,
              origin: str, limits: veto.Index | None) -> dict | None:
    """Return None only on exhausting retained history. An empty result also bars cached text."""
    if (not body or source.get("understanding") or source.get("reviewBase")
            or head.previous is not None and head.previous > head.active):
        return {}
    limits = limits or veto.index(db)
    # A diff has no per-paragraph redaction. Any hold on this exact ordered
    # original bars the window, including where a changed reader cannot map the old position.
    if origin in limits.articles:
        return {}
    if head.previous is None:
        return None
    rows = db.execute(
        "SELECT d.version,d.path,d.raw,d.source,d.restriction,d.url "
        "FROM identities here JOIN identities prior USING(identity) "
        "JOIN documents d ON d.version=prior.version AND d.path=prior.path "
        "JOIN versions v ON v.id=d.version AND v.confirmed=1 "
        "WHERE here.version=? AND here.path=? AND d.version<=? ORDER BY d.version DESC",
        (head.active, path, head.previous),
    )
    for older, prior_path, raw, encoded, restriction, prior_url in rows:
        previous = json.loads(encoded)
        meta, text = official_copies.page(raw)
        if (restriction or url != prior_url or not text or not official_copies.eligible(prior_url, previous)
                or previous.get("identityKey") != source.get("identityKey")
                or previous.get("reviewBase") or _evidence_status(meta) != "verified"):
            return {}
        # A comparison cannot quote unresolved or excluded passages from a former edition.
        copy = previous.get("understanding", {})
        if (previous.get("summaryDisposition") or text == body and copy
                or any(p.get("url") == prior_url and p.get("name") == "正文.md" for p in copy.get("skipped", ()))
                or any(p.get("url") == prior_url and p.get("name") == "正文.md" and review_safety.held(p)
                       for p in copy.get("fragments", ()))):
            return {}
        if text == body and not limits.articles:
            continue
        # An older unprocessed edition may predate a verdict on the same ordered original.
        links = database.link_digests(db, older, prior_path)
        prior_origin, prior_binding = official_wait.identities(prior_path, raw, previous, links)
        if prior_origin in limits.articles:
            return {}
        if text != body:
            # When the opening is identical, keep enough context on both sides of the first change.
            offset = 0 if max(len(body), len(text)) <= 4000 else max(0, len(commonprefix((text, body))) - 1000)
            return {"version": older, "digest": fingerprint(text.encode()), "offset": offset,
                    "excerpt": text[offset:offset + 4000], "url": url, "previousPath": prior_path,
                    "previousOrigin": prior_origin, "previousBinding": prior_binding}
    return None


def comparisons(repository: Repository, revision: str, paths: list[str], saved: dict) -> dict:
    """Pin only the comparison window before the worker's own batches rotate older editions out."""
    wanted, result = set(paths), {}
    if not wanted:
        return {}
    rollback = repository.maintenance("lastRollback").get("epoch", 0)
    with catalog._view(repository.path, revision=revision) as (db, head, version, eligibility):
        if head.previous is None and not saved:
            return {}
        retained = catalog.confirmed(db)
        limits = veto.index(db)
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
            origin, stamp = official_wait.identities(path, raw, source, database.link_digests(db, version, path))
            old = saved.get(path)
            history = _previous(db, head, path, url, source, body, origin, limits)
            if history:
                result[path] = {**history, "identity": identity, "binding": stamp, "origin": origin,
                                "checksum": fingerprint(history["excerpt"].encode()),
                                "active": version, "epoch": head.epoch}
            elif (history is None and old and old["epoch"] >= rollback and old["version"] not in retained
                  and old["identity"] == identity and old["binding"] == stamp and old.get("origin") == origin
                  and old.get("url") == url and old.get("previousOrigin")
                  and old["previousOrigin"] not in limits.articles
                  and fingerprint(old["excerpt"].encode()) == old["checksum"]
                  and version > old["active"] and head.epoch - old["epoch"] == version - old["active"]):
                # Only a continuous series may reuse a pruned window. An excerpt cannot disprove a later hold.
                result[path] = old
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
        originals_in_order = database.link_digests(db, version, path)
        links = official_copies.available(source, originals_in_order)
        meta, body = official_copies.page(raw)
        origin, stamp = official_wait.identities(path, raw, source, originals_in_order)
        if eligibility.get(path) != "verified":
            if not (links := official_copies.reviewable(meta, source, links)):
                raise catalog.StaleRevision(_STALE)
            body = ""
        elif source.get("reviewBase"):
            # An approved excerpt did not verify the page's former placeholder body.
            body = ""
        context = {}
        tables = []
        if review:
            context = reviews.review_context(db, head, path, title, raw, source, links, repository.vision_model)
            if any(url.lower().partition("?")[0].endswith(".xlsx") for url in links):
                assets = {url: {**json.loads(meta), "sha256": links[url]} for url, meta in db.execute(
                    "SELECT url,metadata FROM assets JOIN links USING(version,url) WHERE version=? AND path=?",
                    (version, path)) if url in links}
                tables = [r for r in reviews_cache.inputs(path, title, source, assets) if r["method"] == "xlsx"]
        previous = {}
        if head.previous is not None:
            previous = _previous(db, head, path, url, source, body, origin, context.get("denials")) or {}
    # Recover a missing private table cache after migration without holding a reader over XML parsing.
    if tables and reviews_cache.prepare_tables(repository.path, tables, source.get("facts", {})):
        with catalog._view(repository.path, revision=revision) as (db, head, _, _):
            context = reviews.review_context(db, head, path, title, raw, source, links, repository.vision_model)
    # Permit only source-bound exclusions to outlive an execution. Neither old summaries
    # nor their approvals are a checkpoint for the replacement processor.
    previous_copy = official_copies.current(path, raw, source, originals_in_order, private=True) if review else {}
    layout = official_wait.layout_key(origin)
    marker = official_wait.disposition(source, origin) or {}
    restrictions = review_safety.restrictions(*(value for value in (previous_copy, marker)
                                               if value.get("skipOrigin", layout) == layout))
    if review:
        # A rollback can restore the exact same binding and old private checkpoint,
        # while a later edition has already restricted one of its attachments.
        limits = context["denials"]
        if limits.unsafe and body and meta.get("source_url") == url and url not in links:
            limits.inline = (url, "正文.md", fingerprint(body.encode()))
        if article := limits.article_holds(origin, url, body):
            context["stamp"] = reviews_cache.key(context["stamp"], sorted(article.items()))
            for position, verdict in article.items():
                if restrictions.get(position) != "blocked":
                    restrictions[position] = verdict
        scoped = [(digest, sorted(limits.unsafe[digest]), sorted(limits.unsafe_blocked.get(digest, ())))
                  for digest in sorted(set(links.values())) if digest in limits.unsafe]
        if scoped:
            context["stamp"] = reviews_cache.key(context["stamp"], scoped)
            for part in (*previous_copy.get("fragments", ()), *previous_copy.get("skipped", ())):
                if part.get("sha256") in limits.unsafe and (part["url"], part["name"]) != (url, "正文.md"):
                    verdict = limits.unsafe_judgment(part)
                    if verdict and restrictions.get(frame_key(part)) != "blocked":
                        restrictions[frame_key(part)] = verdict
    source.pop("reviewedFacts", None)
    source.pop("understanding", None)
    return {**context, "path": path, "raw": raw, "body": body, "previousBody": previous.get("excerpt", ""),
            "title": title, "url": url,
            "skipOrigin": previous_copy.get("skipOrigin"),
            "skipped": previous_copy.get("skipped", []) if previous_copy.get("skipOrigin") == layout else [],
            "pixelReads": [p for p in previous_copy.get("fragments", [])
                           if p.get("textOutcome") or p.get("imageAttempts")],
            "comparisonOffset": previous.get("offset", 0),
            "source": source, "links": links, "archived": bool(archived),
            "binding": stamp, "origin": origin, "_holds": review_safety.pack(restrictions)}


def isolate(parts: list[dict], skipped: list[dict]) -> list[dict]:
    """Keep original text independently from a full-frame reading containing rejected positions."""
    if not skipped:
        return parts
    blocked = blocked_frames({"skipped": skipped})
    optional = optional_charts(parts, skipped)
    safe = []
    for part in parts:
        if frame_key(part) in blocked:
            part = {k: v for k, v in part.items() if k not in (
                "observations", "observationModel", "_observations", "_scene", "_disputed", "automatic")}
            if part.get("visual") and frame_key(part) not in optional:
                part.update(summary="", uncertain="")
            # Original passages occupy a stable prefix. Never promote a model suggestion
            # or an attachment supplement from the same incomplete frame into that prefix.
            count = part.get("literalCount", 0)
            literals = part.get("candidates", [])[:count]
            pending = part.get("pending", [])
            if None in literals:
                # A sparse edition must contain exactly its remaining literal
                # occurrences. A supplement cannot fill any omitted slot.
                if (not evidence_projection.valid_inputs(part) or len(part["candidates"]) != count
                        or pending != [value for value in literals if value is not None]):
                    raise ValueError("同帧原文与候选位置不匹配")
            elif len(literals) != count or pending[:count] != literals:
                raise ValueError("同帧原文与候选位置不匹配")
            part["pending"] = pending if None in literals else literals
            if "candidates" in part:
                part["candidates"] = literals.copy()
            if "rows" in part:
                part["rows"] = part["rows"][:count]
            if "unconfirmedRows" in part:
                part["unconfirmedRows"] = [i for i in part["unconfirmedRows"] if i < count]
            if not literals and part.get("text"):
                part["unreviewedText"] = [[0, len(part["text"])]]
            if "deferred" in part:
                part["deferred"] = {k: v for k, v in part["deferred"].items() if k in literals}
        safe.append(part)
    return safe


def _stamp(revision, path, copy, ids):
    # Proof IDs bind owner, processor, archive member, fragment and claim. Also bind the
    # omitted positions, which are intentionally not part of any positive proof.
    candidates = [(part["url"], part["sha256"], part["name"], part["location"], part["pending"])
                  for part in copy["fragments"] if part.get("pending")]
    return reviews_cache.key(revision, path, copy["binding"], copy["processor"], copy.get("skipped"),
                             candidates, sorted(ids))


def counterchecks(repository, revision, copies, proofs, cancelled):
    """Return only veto IDs bound to the pending publication. Never persist the omitted text."""
    results = {}
    for path, copy in copies.items():
        ids = proofs.get(path)
        if not ids or not copy.get("skipped"):
            continue
        if cancelled():
            raise CancelledError
        record = read(repository, path, revision, review=True)
        if record["binding"] != copy.get("binding"):
            raise catalog.StaleRevision(_STALE)
        stamp = _stamp(revision, path, copy, ids)
        vetoes = reviews.omitted_conflicts(repository, record, copy, ids, cancelled)
        results[path] = stamp, frozenset(vetoes)
    return results


def publish(repository: Repository, publisher: Publisher, revision: str, copies: dict[str, dict],
            cancelled: Callable[[], bool], *, proofs: dict[str, set[str]] | None = None,
            dispositions: dict | None = None, origins: dict | None = None, vetted: dict | None = None,
            receipt: Callable[[int, bool], None] | None = None) -> dict:
    if cancelled():
        raise CancelledError
    if not copies and not dispositions:
        raise ValueError("缺少待发布的官网理解副本")
    if vetted is None:
        vetted = counterchecks(repository, revision, copies, proofs or {}, cancelled)
    # Rendering consumes the private negatives. A cancelled publication must
    # leave the original checkpoint intact for the next attempt.
    copies = deepcopy(copies)
    changes, sources = {}, {}
    for path, marker in (dispositions or {}).items():
        record = read(repository, path, revision)
        if (path in copies or not official_wait.disposition({"summaryDisposition": marker}, record["origin"])
                or record["source"].get("summaryDisposition") == marker):
            raise catalog.StaleRevision(_STALE)
        # Do not replace the last usable copy or its independently approved evidence.
        sources[path] = {**record["source"], "summaryDisposition": marker}
    for path, copy in copies.items():
        if cancelled():
            raise CancelledError
        # Recheck the safety epoch and decisions under the publication gate.
        record = read(repository, path, revision, review=True)
        if (record["binding"] != copy.get("binding")
                or origins is not None and record["origin"] != origins.get(path)):
            raise catalog.StaleRevision(_STALE)
        ids = (proofs or {}).get(path, set())
        vetoes = ()
        if path in vetted or (ids and copy.get("skipped")):
            stamp, vetoes = vetted.get(path, (None, ()))
            if stamp != _stamp(revision, path, copy, ids):
                raise catalog.StaleRevision(_STALE)
        if copy.get("skipped"):
            parts = isolate(copy["fragments"], copy["skipped"])
            if parts != copy["fragments"]:
                copy.update(fragments=parts, overview="")
        # Recheck the current source-bound restrictions even for a restored, already reviewed draft.
        review_safety.seal(copy, record)
        if any(map(review_safety.held, copy["fragments"])):
            copy["skipOrigin"] = official_wait.layout_key(record["origin"])
        changes[path] = reviews.render_copy(repository, record, copy, ids, cancelled, vetoes=vetoes)
        record["source"].pop("summaryDisposition", None)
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
        if receipt:
            receipt(version, False)
        publisher.publish(targets, parent, version, cancelled, task=None, report=report)
        if receipt:
            receipt(version, True)
    except BaseException:
        repository.discard(version)
        raise
    finally:
        originals.prune_blobs(repository.path)
    return {**report, "revision": repository.head().revision}
