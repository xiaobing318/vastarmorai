"""Project one sealed document before its first write to a portable database."""

from __future__ import annotations

import json
import sqlite3

from vastarmorai_mcp_materials import database, evidence_projection as evidence, manual_frames, official_copies
from vastarmorai_mcp_materials.fragment_scope import unavailable_frames
from vastarmorai_mcp_materials.materials import parse_document

from . import knowledge_store, official_wait, review_safety, reviews_cache
from .schema import encode


_PAGE = (
    "seed", "key", "url", "finalUrl", "locator", "identityKey", "identityReview", "wechatIdentity",
    "htmlSha256", "checkedHtmlSha256", "capturedAt", "checkedAt", "verifiedDate", "lastAttemptAt",
    "publisherEntryCheckedAt", "bodyCheckedAt", "fingerprint", "albumFingerprint", "excludedMembers",
    "facts", "pageAssets", "officialText", "relatedUrls", "columnReader", "dependencies", "conflicts",
    "missing", "warning", "listingConflict", "withdrawn", "reviewableManual", "retiredFields",
)
_PAIR = (
    "id", "dataset", "name", "digest", "publishedAt", "model", "processor", "executionProcessor",
    "state", "hasVisual", "skipLayout", "skipped", "skipDetails", "textOnly", "imageAttempts", "reviewPositions",
)
_POSITION = ("url", "name", "sha256", "location", "position", "safety")
_ATTEMPTS = ("imageAttempts", "textAttempts", "textOutcome")
_PART = (
    *_POSITION, *_ATTEMPTS, "owner", "visual", "chart", "text", "records", "sheetName", "unreviewedText",
    "channels", "inputDigest", "pixelDigest",
)
_CELL = ("text", "field", "row", "locator", "scope", "condition", "fieldIndex", "value", "held", "placeholder")
_PROOF = (
    "kind", "index", "row", "digest", "location", "origin", "input", "stage", "effort", "decision",
    "evidence", "evidenceDigest", "execution", "blindInput", "recordsDigest", "manual", "withheld",
)
_REVIEW = (
    "id", "claim", "path", "title", "url", "sha256", "owner", "input", "model", "scope", "condition",
    "method", "kind", "text", "locator", "index", "row", "fieldIndex", "status", "date", "manual", "automatic",
)


def _fields(row, keys):
    return {key: row[key] for key in keys if key in row}


def _slots(values, indices, omitted=()):
    """Numbering is part of the proof, even for duplicate values on the same page."""
    result = [None] * (max((*indices, *omitted), default=-1) + 1)
    for index in indices:
        result[index] = values[index]
    return result


def _opinions(part, original, kind):
    """Retain the original offsets and denial digests, never the rejected descriptions."""
    saved = part.get("opinionVetoes", {}).get(kind, {})
    result = {int(key): digest for key, digest in saved.items()}
    if not any(map(evidence.opinion_only, part["proofs"])):
        return result
    for index, proof in evidence.decisions(part, original, kind).items():
        if evidence.opinion_only(proof):
            result[index] = proof["digest"]
    return result


def _fragment(part, view, original, *, reviews=None):
    """Keep physical inputs and only the occurrences backed by the issued edition."""
    if not evidence.valid_inputs(part) or "proofs" in part and not isinstance(part["proofs"], list):
        raise ValueError("迁出的原件位置或候选编号无效")
    issued = _fields(part, _PART)
    if view.get("frameBlocked") or not view:
        issued["frameBlocked"] = True
    if reviews is None:
        issued.update(facts=view.get("facts", []), approved=view.get("approved", []), pending=[])
        if view.get("automatic"):
            issued["automatic"] = view["automatic"]
    else:
        # The website uses pending as the ordered input for finding a published
        # review. A successful model pass alone is not a publication.
        issued["pending"] = []
    if "proofs" not in part:
        if view.get("facts") or reviews or part.get("opinionVetoes"):
            raise ValueError("已发布的原件位置缺少核验证据")
        return issued

    accepted = {
        "fact": {ref["index"] for ref in view.get("factRefs", ())},
        "record": {ref["index"] for ref in view.get("recordRefs", ())},
        "observation": set(evidence.approved(part, original, "observation")) if view.get("observations") else set(),
    }
    if reviews:
        accepted = {kind: {row["index"] for row in reviews if row.get("kind", "fact") == kind
                           and row.get("proof")} for kind in accepted}
    elif reviews is not None and accepted["observation"]:
        # With no excerpt rows, publication() admits only independently
        # approved native records and manually confirmed observations.
        accepted["observation"] = {
            i for i, proof in evidence.approved(part, original, "observation").items()
            if proof.get("manual") == "approved"
        }

    issued["proofs"] = []
    for kind, indices in accepted.items():
        omitted = _opinions(part, original, kind) if kind != "record" else {}
        if omitted:
            issued.setdefault("opinionVetoes", {})[kind] = {str(i): omitted[i] for i in sorted(omitted)}
        if not indices and not omitted:
            continue
        decisions = evidence.approved(part, original, kind)
        if not indices <= decisions.keys():
            raise ValueError("已发布的原件位置缺少核验证据")
        proofs = [_fields(decisions[i], _PROOF) for i in sorted(indices)]
        issued["proofs"].extend(proofs)
        if kind == "record":
            # The reopened chart is checked against all of its native rows.
            continue
        witnesses = {p["evidence"] for p in proofs if p["decision"] == "supported"}
        if witnesses:
            issued.setdefault("witnesses", {})[kind] = _slots(part["witnesses"][kind], witnesses)
        if kind == "observation":
            issued["observationCandidates"] = _slots(evidence.values(part, kind), indices, omitted)
            if view.get("observations"):
                issued.update(observations=view["observations"], observationModel=view["observationModel"])
        else:
            values = issued["candidates"] = _slots(part["candidates"], indices, omitted)
            if "worksheet" in part:
                # A cell is an input to a particular decision. Never serialize
                # a neighbouring proposal under the guise of its row metadata.
                cells = part["worksheet"]
                issued["worksheet"] = [_fields(cells[i], _CELL) if i in indices and i < len(cells) and cells[i]
                                       else None for i in range(len(values))]
            if "literalCount" in part:
                issued["literalCount"] = min(part["literalCount"], len(values))
            if "rows" in part:
                issued["rows"] = part["rows"][:len(values)]
            if "unconfirmedRows" in part:
                issued["unconfirmedRows"] = [i for i in part["unconfirmedRows"] if i < len(values)]
            if reviews is not None:
                issued["pending"] = [text for text in values if text is not None]
                if automatic := [text for text in issued["pending"] if text in part.get("automatic", ())]:
                    issued["automatic"] = automatic
    return issued


def _manual(path, item, stamps):
    frames = manual_frames.references(item)
    before = database.serving_pair(item)
    result = _fields(item, _PAIR)
    if frames:
        result["frameSet"] = item["frameSet"]
    result["overview"] = ""
    result["relatedDigests"] = [_fields(link, ("name", "digest")) for link in item["relatedDigests"]]
    result["fragments"] = [
        _fragment(part, view, item.get("skipLayout"))
        for part, view in zip(item["fragments"], before["fragments"], strict=True)
    ]
    source = knowledge_store._source(result)
    after = database.serving_pair(result)
    _check(before, after)
    raw = database.pair_raw(result)
    index = knowledge_store.fields(path, raw, source)
    stamps[item["stamp"]] = item["id"], result["stamp"]
    return raw, source, index


def _check(before, after):
    """The serialized result must revalidate without losing a hold or changing a public occurrence."""
    if before.get("frameSeal") != after.get("frameSeal") or not unavailable_frames(before) <= unavailable_frames(after):
        raise ValueError("迁出的原件缺少画面限制")
    for left, right in zip(before.get("fragments", ()), after.get("fragments", ()), strict=True):
        for key in ("factRefs", "recordRefs", "facts", "records", "observations"):
            if left.get(key, []) != right.get(key, []):
                raise ValueError("迁出的原件与已发布证据不一致")


def _disposition(marker):
    result = _fields(marker, ("binding", "state", "attempts", "location", "skipOrigin"))
    if marker.get("reason") == "isolated":
        result["reason"] = "isolated"
    if "_holds" in marker:
        result["_holds"] = review_safety.pack(review_safety.restrictions(marker))
    # Preserve the suspension without copying the source's private retry round.
    result["id"] = evidence.digest(result)[:32]
    return result


def _official(db, version, path, raw, source, restriction):
    result = _fields(source, _PAGE)
    if "reviewBase" in source:
        result["reviewBase"] = _fields(source["reviewBase"], (
            "source_status", "transcription_status", "coverage_notes", "verified_at"))
    if "missingAssets" in source:
        result["missingAssets"] = [_fields(gap, ("url", "reason")) for gap in source["missingAssets"]]
    if not ("reviewedFacts" in source or "understanding" in source or "summaryDisposition" in source):
        return raw, result

    links = database.link_digests(db, version, path)
    if "summaryDisposition" in source:
        marker = official_wait.disposition(source, official_wait.origin(path, raw, source, links))
        if marker:
            result["summaryDisposition"] = _disposition(marker)

    visible = source.copy()
    if restriction and visible.get("reviewedFacts"):
        from . import veto

        # A restricted historical edition can still carry the old excerpt in
        # both its metadata and its body. Remove it before either reaches disk.
        limits = veto.index(db)
        limits.revoked.update(reviews_cache.revoked(db))
        visible["reviewedFacts"] = [row for row in visible["reviewedFacts"]
                                    if not veto.denied(row, source, limits)]
        if not visible["reviewedFacts"] and (copy := source.get("understanding")):
            # Removing all rows must never invoke publication's no-excerpt
            # fallback for a native decision that was just withdrawn.
            visible["understanding"] = dict(copy, fragments=[dict(part, proofs=[]) for part in copy["fragments"]])
    original = raw
    raw, view = official_copies.publication(path, original, visible, links)
    if raw != original and restriction:
        # Retracting the last excerpt can return a source-only page to
        # changed_unverified. Its archived copy then has no public frames.
        raw, view = official_copies.publication(path, raw, visible, links)
    approved = {}
    for row in visible.get("reviewedFacts", ()):
        if row.get("status") != "approved":
            continue
        issued = _fields(row, _REVIEW)
        if row.get("proof"):
            issued["proof"] = _fields(row["proof"], _PROOF)
        if official_copies.retained_transcript(path, source, row, links.get(row["url"])):
            for gap in result["missingAssets"]:
                if gap.get("url") == row["url"]:
                    gap["datedReview"] = official_copies.dated_image_review(result, issued)
        approved[row["id"]] = issued
    if approved:
        result["reviewedFacts"] = list(approved.values())
    if copy := official_copies.current(path, raw, source, links, private=True):
        issued = _fields(copy, ("binding", "processor", "executionProcessor", "state", "skipOrigin"))
        if "skipped" in copy:
            issued["skipped"] = [_fields(gap, (*_POSITION, *_ATTEMPTS, "reason", "attempts"))
                                 for gap in copy["skipped"]]
        issued.update(overview="", fragments=[])
        for index, part in enumerate(copy["fragments"]):
            public = view["fragments"][index] if view else {}
            matches = [approved[key] for key in public.get("reviewIds", ()) if key in approved]
            issued["fragments"].append(_fragment(part, public, copy["binding"], reviews=matches))
        result["understanding"] = issued
    replay = result.copy()
    checked, after = official_copies.publication(path, raw, replay, links)
    if checked != raw or replay.get("reviewedFacts", []) != result.get("reviewedFacts", []):
        raise ValueError("迁出的官网原件与核验摘录不一致")
    _check(view, after)
    return raw, result


def document(source: sqlite3.Connection, row: tuple, stamps: dict[str, tuple[str, str]]) -> tuple:
    """Transform a SELECT * FROM documents row from the already verified source snapshot."""
    version, path, raw, encoded, restriction, *index = row
    data = json.loads(encoded)
    if index[0] == "Knowledge":
        raw, projected, index = _manual(path, data["knowledge"], stamps)
    else:
        original = raw
        raw, projected = _official(source, version, path, raw, data, restriction)
        if raw != original:
            from .repository import _fields as page_fields

            index = page_fields(path, parse_document(path, raw))
    return version, path, raw, encode(projected), restriction, *index
