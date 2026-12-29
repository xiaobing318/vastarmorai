"""Review one official document against its immutable, numbered original occurrences."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import CancelledError
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import PurePosixPath
import re
import sqlite3
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from vastarmorai_mcp_materials import database, evidence_projection as evidence, knowledge, official_copies
from vastarmorai_mcp_materials.fragment_scope import frame_key, unavailable_frames
from vastarmorai_mcp_materials.materials import parse_document

from . import catalog, official_wait, review_overlap, review_safety, reviews, reviews_cache as cache, veto
from .pipeline import constraints, contracts, official_evidence
from .schema import encode, writer


_STALE = "官网原件、审核证据或资料修订已变化，请重新核对"
_INVALID = "请在同一份官网资料中选择有效的审核决定"
_PRIVATE = {"owner", "model", "input", "claim", "_viewpoint", "_issue"}


@dataclass
class _Page:
    path: str
    title: str
    raw: str
    source: dict
    links: dict
    positions: dict
    authorized: bool
    permitted: set[int]
    conflicts: set[str]
    numbers: tuple

    @property
    def copy(self):
        return self.source["understanding"]


def _numbers(copy):
    """The source position counts every skipped input. The saved fragment index does not."""
    gaps = copy.get("skipped", ())
    size = len(copy.get("fragments", ())) + len(gaps)
    missing = {g["position"] for g in gaps if type(g.get("position")) is int and 0 <= g["position"] < size}
    if len(missing) != len(gaps):
        return ()
    return tuple(number for number in range(size) if number not in missing)


def _page(db, version, path, eligibility, items):
    current = db.execute(
        "SELECT title,raw,source FROM documents WHERE version=? AND path=? AND section<>'Knowledge' AND restriction=''",
        (version, path),
    ).fetchone()
    if not current:
        raise catalog.StaleRevision(_STALE)
    title, raw, encoded = current
    source = json.loads(encoded)
    links = database.link_digests(db, version, path)
    allowed = eligibility.get(path) == "verified" or bool(
        official_copies.reviewable(official_copies.page(raw)[0], source, links))
    copy = official_copies.current(path, raw, source, links, private=True)
    parts = copy.get("fragments", ())
    numbers = _numbers(copy)
    excluded = unavailable_frames(copy)
    origins = Counter(evidence.origin(part, copy["binding"]) for part in parts)
    layout = official_wait.layout_key(official_wait.origin(path, raw, source, links))
    permitted = {i for i, part in enumerate(parts)
                 if part.get("safety") == "allowed" and frame_key(part) not in excluded
                 and "owner" not in part and origins[evidence.origin(part, copy["binding"])] == 1
                 and evidence.complete_inputs(copy, part, official=True, layout=layout,
                                              position=numbers[i] if numbers else None)}
    indices = {id(part): index for index, part in enumerate(parts)}
    positions = {}
    originals = {}
    for part, text, row in cache.proposals(path, title, raw, source, links):
        # A repeated label with the same old proposal ID does not locate a unique occurrence.
        key = row["id"]
        positions[key] = (indices[id(part)], part, row) if key not in positions else None
        originals[key] = text
    proposed = []
    for key, point in positions.items():
        if not point or point[0] not in permitted or key not in items:
            continue
        _, part, row = point
        status = items[key]["status"]
        if (row["kind"] == "fact" and not row.get("error") and
                (status == "approved" or status == "pending" and _witness(part, row))):
            # Compare the source row just as publication does. Display labels
            # flatten different models into apparently conflicting fields.
            proposed.append((part, originals[key], row, "", ""))
    checked = {row["id"] for _, _, row, _, _ in proposed}
    conflicts = reviews._conflicting(copy, proposed, checked, source.get("reviewedFacts", ())) if proposed else set()
    return _Page(path, title, raw, source, links, positions, allowed, permitted, conflicts, numbers)


def _witness(part, row):
    """A finished review alone does not prove which independent observation was compared."""
    if not cache.reviewed(row):
        return ""
    proof = row["proof"]
    index = proof["evidence"]
    if row["kind"] == "record":
        if index == row["index"] and proof.get("evidenceDigest") == proof["digest"]:
            return row["text"]
        return ""
    if row.get("row") and (index != row["index"] or proof.get("evidenceDigest") != proof["digest"]):
        return ""
    witnesses = part.get("witnesses", {}).get(row["kind"], ())
    if not isinstance(witnesses, list) or not 0 <= index < len(witnesses):
        return ""
    value = witnesses[index]
    if (not isinstance(value, str) or not knowledge._public(value) or review_safety.FORGED.search(value)
            or evidence.digest(value) != proof.get("evidenceDigest")):
        return ""
    if evidence.is_inference(part, row["kind"], row["index"]):
        if (part.get("visual") and not re.fullmatch("[a-f0-9]{64}", str(proof.get("blindInput", "")))
                or constraints.inconsistent(row["text"], value)):
            return ""
    return value


def _restricted(result, reason, queue="restricted"):
    result.update(status="blocked", text="受限内容", reason=reason, queue=queue)
    for key in ("basis", "condition", "proof", "deferred", "error", "state"):
        result.pop(key, None)
    return result


def _decision(row, page, failure):
    result = {k: v for k, v in row.items() if k not in _PRIVATE}
    result.update(itemId=row["id"], document=page.path, location=row["locator"],
                  choices=[], text=row["text"][:1600], queue=None)
    if row.get("automatic") and row["status"] == "approved":
        result["state"] = result["queue"] = "automatic"
    point = page.positions.get(row["id"])
    # Grouping never expands the decision or preview permissions.
    queue = "restricted"
    if row["status"] not in ("rejected", "revoked"):
        if row["id"] in page.conflicts or (row.get("proof") or {}).get("decision") == "conflict":
            queue = "conflict"
        elif row.get("_issue") in ("pending", "conflict"):
            queue = row["_issue"]
        elif (not failure and not point and row["status"] == "pending" and not row.get("error")
              and row["method"] != "understanding" and page.authorized):
            queue = "deferred"
    error = failure or row.get("error")
    if not page.authorized or not page.source.get("fingerprint") or page.source.get("identityReview"):
        error = "该官网资料尚未通过来源核验"
    if not point or point[0] not in page.permitted or not knowledge._public(row["text"]):
        error = error or "请等待同一原件及位置的独立复核"
    if error:
        return _restricted(result, error, queue)
    _, part, candidate = point
    if row["status"] in ("rejected", "revoked"):
        return result
    kind, index = candidate["kind"], candidate["index"]
    decision = candidate.get("proof") or candidate.get("_viewpoint")
    if (candidate.get("error") or part.get("safety") != "allowed"
            or candidate.get("proof") != row.get("proof") or candidate["claim"] != row["claim"]
            or candidate["owner"] != row["owner"] or candidate["model"] != row["model"]
            or candidate["sha256"] != row["sha256"] or page.links.get(row["url"]) != row["sha256"]
            or not evidence.valid_inputs(part) or not decision or decision.get("manual") == "rejected"):
        return _restricted(result, candidate.get("error") or "审核证据不完整或当前画面受限")
    original = dict(name=part["name"], sha256=part["sha256"], visual=bool(part.get("visual")))
    if part.get("text") and knowledge._public(part["text"]):
        original["text"] = part["text"][:1600]
    if kind == "record" and len(row["text"]) <= 4096:
        original["records"] = [json.loads(row["text"])]
    result["original"] = original
    if (row["id"] in page.conflicts or decision.get("decision") == "conflict"
            or "冲突" in candidate.get("deferred", "")):
        result.pop("state", None)
        result.update(status="blocked", reason="复核与原件存在冲突，暂不能采纳", queue="conflict")
        return result
    if evidence.is_inference(part, kind, index):
        result["choices"].append("original")
        if page.numbers and part.get("visual") and not part.get("chart") and not part.get("records"):
            result["choices"].append("guide")
    witness = _witness(part, candidate)
    if witness:
        result["basis"] = witness[:600]
    if row["status"] == "pending":
        result["queue"] = "pending" if candidate.get("deferred") == review_overlap.REASON else "deferred"
        if witness and decision.get("decision") == "uncertain" and not (
                kind == "fact" and evidence.needs_heading(part, index)):
            result["choices"].insert(0, "accept")
        else:
            result.update(status="blocked", reason=review_overlap.REASON if result["queue"] == "pending"
                          else "缺少独立复核证据")
    if candidate.get("deferred"):
        result.setdefault("reason", candidate["deferred"])
    return result


def _fresh(db, head, model):
    with cache.lock:
        slot = cache.local(db, head)
        return cache.collect(db, head, slot, model, fresh=True).items.copy(), slot.data.get("error")


def _previews(page, banned, holds):
    """Administrative locators only. This does not issue a public reference or authorize any pixels."""
    from .knowledge_store import preview_blocked

    for index, part in enumerate(page.source.get("understanding", {}).get("fragments", ())):
        name, digest = part["name"], part["sha256"]
        scope = veto.official_scope(part)
        path = PurePosixPath(urlsplit(part["url"]).path)
        if path.suffix.lower() != ".zip" and path.name != name:
            continue
        if (index in page.permitted and part.get("visual") and scope and not part.get("chart")
                and digest not in banned and not preview_blocked(holds, digest, scope)):
            yield index


def generation(repository, revision):
    """A new private interpretation or rejection can arrive between two pages of the same revision."""
    with cache.reading(repository.path) as (db, head):
        if head.revision != revision or head.pending is not None:
            raise catalog.StaleRevision(_STALE)
        return cache.local(db, head).generation


def documents(repository, head):
    """A direct link can precede the first list request or outlive the in-memory directory."""
    with cache.reading(repository.path) as (db, current):
        if current.revision != head.revision or current.pending is not None:
            raise catalog.StaleRevision(_STALE)
        slot = cache.local(db, current)
        return tuple(cache.collect(db, current, slot, repository.vision_model).by_path)


def _entries(repository, revision=None, document=None, *, summary=False):
    from .review_manual import preview_access

    entries, requested, excluded = [], {}, set()
    with catalog._view(repository.path, revision=revision) as (db, head, version, eligibility):
        if head.pending is not None:
            raise catalog.StaleRevision(_STALE)
        banned, holds = (set(), ()) if summary else veto.previews(db)
        with cache.lock:
            slot = cache.local(db, head)
            queue = cache.collect(db, head, slot, repository.vision_model)
            failure = slot.data.get("error")
            banned.update(queue.banned)
            paths = (document,) if document is not None else queue.by_path
            grouped = {p: {key: queue.items[key] for key in queue.by_path.get(p, ())} for p in paths}
        for path, items in grouped.items():
            if not items:
                continue
            page = _page(db, version, path, eligibility, items)
            previews = (set(_previews(page, banned, holds))
                        if not summary and page.authorized and page.numbers else set())
            for row in items.values():
                entry = _decision(row, page, failure)
                if summary:
                    yield entry, None
                    continue
                point = page.positions.get(row["id"])
                pos = (path, point[0]) if point else None
                if pos and pos[1] in previews and "original" in entry and (
                        entry["status"] in ("pending", "approved") or "guide" in entry["choices"]):
                    requested[pos] = True
                elif pos and not row.get("opinionOnly"):
                    excluded.add(pos)
                entries.append((entry, page if document else None, pos))
    if summary:
        return
    try:
        permitted = preview_access(repository, head, requested, excluded, repository.vision_model, official=True)
    except (OSError, ValueError, sqlite3.Error):
        permitted = {}
    catalog.ensure(repository.path, revision=head.revision)
    for entry, page, pos in entries:
        if pos in permitted and "original" in entry:
            entry["previewIndex"] = pos[1]
            entry["original"]["preview"] = True
        yield entry, page


def summaries(repository, head):
    return Counter((row["document"], row.get("title") or row["document"], row["queue"])
                   for row, _ in _entries(repository, head.revision, summary=True))


def rows(repository, *, document=None):
    """Release both read locks before the caller starts pagination or other work."""
    return [entry for entry, _ in _entries(repository, document=document)]


def _preview_point(repository, revision, document, index):
    for entry, page in _entries(repository, revision, document):
        if entry.get("previewIndex") == index:
            return _position(page, entry["id"], revision), page.copy["fragments"][index]
    raise catalog.StaleRevision(_STALE)


def preview(repository, revision, document, index):
    """An authenticated reviewer may inspect the exact original supplied to the model."""
    from . import preview_raster

    if (type(index) is not int or index < 0 or not isinstance(document, str) or not document
            or not isinstance(revision, str) or not revision):
        raise ValueError(_INVALID)
    point, part = _preview_point(repository, revision, document, index)
    view, _ = _read(repository, part, point)
    image = preview_raster.from_bytes("review.png", view["image"], "图片 总览")
    png = preview_raster.overview(image)
    if (point, part) != _preview_point(repository, revision, document, index):
        raise catalog.StaleRevision(_STALE)
    return png


def _select(repository, version, revision, decisions, allowed):
    if (type(version) is not int or not isinstance(revision, str) or not revision
            or not isinstance(decisions, dict) or not decisions
            or any(not isinstance(k, str) or not isinstance(v, str) or v not in allowed
                   for k, v in decisions.items())):
        raise ValueError(_INVALID)
    with catalog._view(repository.path, version, revision) as (db, head, _, eligibility):
        if head.active != version or head.pending is not None:
            raise catalog.StaleRevision(_STALE)
        items, failure = _fresh(db, head, repository.vision_model)
        if decisions.keys() - items.keys():
            raise catalog.StaleRevision(_STALE)
        paths = {items[key]["path"] for key in decisions}
        if len(paths) != 1:
            raise ValueError(_INVALID)
        page = _page(db, version, paths.pop(), eligibility, items)
        for key, action in decisions.items():
            if action not in _decision(items[key], page, failure)["choices"]:
                raise catalog.StaleRevision(_STALE)
    return page


def locate(repository, *, version, revision, ids):
    """Server-only guide inputs. No caller-provided text, attachment or proof is trusted."""
    if not isinstance(ids, list) or any(not isinstance(k, str) for k in ids) or len(ids) != len(set(ids)):
        raise ValueError(_INVALID)
    page = _select(repository, version, revision, dict.fromkeys(ids, "guide"), {"guide"})
    return {key: _location(page, key) for key in ids}


def _location(page, key):
    fragment, part, row = page.positions[key]
    point = row.get("proof") or row["_viewpoint"]
    return dict(document=page.path, owner=row["owner"], binding=page.copy["binding"],
                url=row["url"], sha256=row["sha256"], name=part["name"], location=part["location"],
                fragment=fragment, kind=row["kind"], index=row["index"], digest=point["digest"],
                origin=point["origin"])


def _commit(repository, version, revision, page, negatives):
    from .repository import _check_version

    if not negatives:
        return revision
    with writer(repository.path) as db:
        head, _ = catalog.selection(db, version, revision)
        if head.active != version or head.pending is not None:
            raise catalog.StaleRevision(_STALE)
        _check_version(db, version)
        current = db.execute("SELECT raw,source FROM documents WHERE version=? AND path=? AND restriction=''",
                             (version, page.path)).fetchone()
        if (not current or current[0] != page.raw or json.loads(current[1]) != page.source
                or database.link_digests(db, version, page.path) != page.links):
            raise catalog.StaleRevision(_STALE)
        veto.remember_official_opinions(db, ((page.positions[row["id"]][1], row) for row in negatives))
        return database.read_head(db).revision


@dataclass(frozen=True)
class _Plan:
    version: int
    revision: str
    model: str
    page: _Page = field(repr=False)
    decisions: tuple
    positions: dict = field(repr=False)


def _position(page, key, revision):
    index, part, row = page.positions[key]
    number = page.numbers[index]
    member = encode({k: part[k] for k in ("url", "sha256", "name")})
    return dict(_location(page, key), guideRevision=revision, value=row["text"], row=0,
                source=page.copy["binding"], channelSource="official", number=number, member=member,
                model=page.copy["processor"], inputDigest=part.get("inputDigest"),
                hasVisual=True, pixelsOnly=part.get("textOutcome") == "empty")


def _read(repository, part, point):
    from .official_understanding import _original

    path = PurePosixPath(urlsplit(part["url"]).path)
    if path.suffix.lower() != ".zip" and part["name"] != path.name:
        raise catalog.StaleRevision(_STALE)
    view = _original(repository, part, True)
    view.update({k: part[k] for k in ("url", "sha256", "name")})
    channels = {k: bool(view[k]) for k in ("image", "text", "records")}
    source = point["source"]
    fingerprint = contracts.Position("official", source, point["number"], point["member"]).fingerprint([view])
    if (not channels["image"] or view["records"] != part.get("records", [])
            or "channels" in part and channels != part["channels"]
            or evidence.origin(view, source) != point["origin"]
            or point["inputDigest"] is not None and fingerprint != point["inputDigest"]):
        raise catalog.StaleRevision(_STALE)
    return view, fingerprint


def begin(repository, *, version, revision, decisions, cancelled):
    """Validate the entire sheet before committing only explicit opinion denials."""
    if cancelled():
        raise CancelledError
    if not isinstance(decisions, dict):
        raise ValueError(_INVALID)
    model = repository.vision_model
    decisions = decisions.copy()
    page = _select(repository, version, revision, decisions, {"accept", "original", "guide"})
    negatives = [page.positions[k][2] for k, action in decisions.items() if action == "original"]
    if cancelled():
        raise CancelledError
    revision = _commit(repository, version, revision, page, negatives)
    positions = {}
    for key, action in decisions.items():
        if action == "guide":
            if cancelled():
                raise CancelledError
            point = _position(page, key, revision)
            if point["inputDigest"] is None:
                _, point["inputDigest"] = _read(repository, page.positions[key][1], point)
            positions[key] = point
    return revision, _Plan(version, revision, model, page, tuple(decisions.items()), positions)


def _check(repository, plan):
    if not isinstance(plan, _Plan) or repository.vision_model != plan.model:
        raise catalog.StaleRevision(_STALE)
    with database.reader(repository.path) as db:
        head, _ = catalog.selection(db, plan.version, plan.revision)
        if head.active != plan.version or head.pending is not None:
            raise catalog.StaleRevision(_STALE)
        page = plan.page
        row = db.execute("SELECT raw,source FROM documents WHERE version=? AND path=?",
                         (plan.version, page.path)).fetchone()
        if (not row or row[0] != page.raw or json.loads(row[1]) != page.source
                or database.link_digests(db, plan.version, page.path) != page.links):
            raise catalog.StaleRevision(_STALE)


def _target(repository, plan, item_id):
    _check(repository, plan)
    if (item_id, "guide") not in plan.decisions or item_id not in plan.positions:
        raise catalog.StaleRevision(_STALE)
    point = _position(plan.page, item_id, plan.revision)
    saved = plan.positions[item_id]
    revision = saved.get("guideRevision")
    if isinstance(revision, str) and re.fullmatch("[0-9a-f]{64}", revision):
        point["guideRevision"] = revision
    if point["inputDigest"] is None:
        point["inputDigest"] = saved.get("inputDigest")
    if (point != saved or not isinstance(point["inputDigest"], str)
            or not re.fullmatch("[a-f0-9]{64}", point["inputDigest"])):
        raise catalog.StaleRevision(_STALE)
    return plan.page.positions[item_id][1], point


def fragment(repository, plan, item_id):
    """The blind verifier receives only a freshly decoded original from the sealed location."""
    part, point = _target(repository, plan, item_id)
    view, _ = _read(repository, part, point)
    _check(repository, plan)
    return view


def unsafe(repository, plan, item_id, verdict):
    """A negative blind review is effective immediately, even when no candidate can be published."""
    from .repository import _check_version

    if verdict not in ("blocked", "unknown"):
        raise ValueError(_INVALID)
    # The verifier already reopened the exact frame. A later decoder failure
    # must not prevent recording its negative assessment.
    part, _ = _target(repository, plan, item_id)
    with writer(repository.path) as db:
        head, _ = catalog.selection(db, plan.version, plan.revision)
        if head.active != plan.version or head.pending is not None:
            raise catalog.StaleRevision(_STALE)
        _check_version(db, plan.version)
        veto.remember_unsafe(db, part, verdict)
        return database.read_head(db).revision


def _replace(page, key, point, suggestion):
    """Replace one inference without renumbering any original rows, proofs or witnesses."""
    from . import review_guidance

    review_guidance.check(point, suggestion)
    number, part, row = page.positions[key]
    kind, index = row["kind"], row["index"]
    value, proof = suggestion["value"], suggestion["proof"].copy()
    aligned = suggestion["witnesses"].get(kind, [])
    if (suggestion["guideRevision"] != point["guideRevision"]
            or not re.fullmatch("[a-f0-9]{64}", point["guideRevision"])
            or not isinstance(value, str) or not knowledge._public(value)
            or not evidence.is_inference(part, kind, index) or proof.get("stage") != "verify"
            or proof.get("origin") != point["origin"] or "manual" in proof or proof.get("evidence") != 0
            or len(aligned) != 1 or (proof["kind"], proof["index"]) != (kind, index)):
        raise ValueError(_INVALID)
    if kind == "observation":
        part.setdefault("observationCandidates", list(evidence.values(part, kind)))
    values = evidence.values(part, kind)
    old = values[index]
    if old != row["text"] or value != old and value in values:
        raise ValueError(_INVALID)
    values[index] = value
    witnesses = part.setdefault("witnesses", {}).setdefault(kind, [])
    proof["evidence"] = len(witnesses)
    witnesses.extend(aligned)
    part["proofs"] = [p for p in part["proofs"] if (p["kind"], p["index"]) != (kind, index)]
    part["proofs"].append(proof)
    if evidence.approved(part, page.copy["binding"], kind).get(index) != proof:
        raise ValueError(_INVALID)
    if kind == "fact":
        if part["pending"].count(old) != 1 or evidence.needs_heading(part, index):
            raise ValueError(_INVALID)
        part["pending"][part["pending"].index(old)] = value
        part.get("deferred", {}).pop(old, None)
        for field in ("automatic", "approved", "facts"):
            if old in part.get(field, ()):
                part[field].remove(old)
        part.setdefault("automatic", []).append(value)
    else:
        part["observationModel"] = suggestion["model"]
        reviews.project_observations(part, page.copy["binding"])
    return number, kind, index


def _guided(repository, plan, page, positions, facts, date, check, cancelled):
    """Reapply the publication rules to the new wording, including original and cross-page vetoes."""
    original = plan.page
    title = original.title
    with database.reader(repository.path) as db:
        head, _ = catalog.selection(db, plan.version, plan.revision)
        context = reviews.review_context(db, head, page.path, title, page.raw, original.source,
                                         page.links, plan.model)
    record = dict(context, path=page.path, title=title, raw=page.raw, source=page.source,
                  links=page.links, manual={})
    numbers = {id(part): i for i, part in enumerate(page.copy["fragments"])}
    readings = list(reviews.proposals(record, page.copy))
    native = reviews.proposals(record, page.copy, native=True)
    changed = set()
    for part, _, row, reason, _ in (*readings, *native):
        pos = numbers[id(part)], row["kind"], row["index"]
        if pos not in positions:
            continue
        if (reason or row["id"] in facts or row.get("deferred") or not _witness(part, row)
                or not evidence.supported(row["proof"])):
            raise ValueError(_INVALID)
        check(row, page.source, part)
        facts[row["id"]] = dict(row, status="approved", date=date, automatic=True,
                                basis="独立复核与原件一致。")
        changed.add(row["id"])
    if len(changed) != len(positions):
        raise ValueError(_INVALID)
    verified = {k for k, row in facts.items() if row["status"] == "approved"}
    conflicts = reviews._conflicting(page.copy, readings, verified, facts.values())
    conflicts.update(reviews.omitted_conflicts(repository, record, page.copy, verified, cancelled))
    if not changed.isdisjoint(conflicts):
        raise ValueError("重新理解的结果与同一份官网原件中的证据冲突")


def finish(repository, *, plan, guided, cancelled):
    """The publisher owns preloading and the single final cutover."""
    if cancelled():
        raise CancelledError
    _check(repository, plan)
    expected = {key for key, action in plan.decisions if action == "guide"}
    if not isinstance(guided, dict) or expected != guided.keys() or expected != plan.positions.keys():
        raise ValueError(_INVALID)
    version, revision = plan.version, plan.revision
    page = deepcopy(plan.page)
    report = dict(revision=revision, candidate=None, complete=True, errors=[], changes=[],
                  counts={"records": len(plan.decisions)})
    if cancelled():
        raise CancelledError
    check = reviews._original_checker(repository)
    doc = parse_document(page.path, page.raw)
    prior = page.source.pop("reviewedFacts", [])
    facts = {row["id"]: row for row in prior}
    date = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    positions = set()
    for key, action in plan.decisions:
        if cancelled():
            raise CancelledError
        _, part, row = page.positions[key]
        if action == "guide":
            fragment(repository, plan, key)
            positions.add(_replace(page, key, plan.positions[key], guided[key]))
            facts.pop(key, None)
            continue
        if action == "original":
            facts.pop(key, None)
            reviews.withhold_opinion(part, row, page.copy["binding"])
            continue
        check(row, page.source, part)
        decision = official_evidence.decide(part, page.copy["binding"], row, "approved")
        if row["kind"] == "fact":
            part.get("deferred", {}).pop(row["text"], None)
        fact = dict(row, status="approved", date=date, manual="approved", proof=decision)
        fact.pop("deferred", None)
        facts[key] = fact
    if positions:
        _guided(repository, plan, page, positions, facts, date, check, cancelled)
    if doc.metadata.get("page_type") == "product_detail":
        removed = [row for row in prior if row["id"] not in facts]
        if removed:
            page.source["retiredFields"] = reviews._labels(page.source.get("retiredFields", ()), removed)
    raw = reviews._append(reviews._base(doc, page.source, prior), page.source, list(facts.values())).raw
    if cancelled():
        raise CancelledError
    _check(repository, plan)
    report["candidate"] = repository.stage(version, {page.path: raw}, sources={page.path: page.source},
                                           understandings={page.path: page.copy}, expected_revision=revision)
    report["changes"].append(dict(path=page.path, kind="changed", source=doc.source_url, detail="审核官网原件摘录"))
    return report


def apply(repository, *, version, revision, decisions, cancelled):
    if not isinstance(decisions, dict) or "guide" in decisions.values():
        raise ValueError(_INVALID)
    _, plan = begin(repository, version=version, revision=revision, decisions=decisions, cancelled=cancelled)
    return finish(repository, plan=plan, guided={}, cancelled=cancelled)
