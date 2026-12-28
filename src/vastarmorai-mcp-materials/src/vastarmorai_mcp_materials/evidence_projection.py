"""Bind each decision to the original occurrence, including repeated identical rows."""

from hashlib import sha256
import json
import re

_FIELDS = {"fact": "candidates", "record": "records", "observation": "observations"}
_HASH = re.compile(r"[a-f0-9]{64}")
MAX_ATTEMPTS = 3


def opinion_only(proof: dict) -> bool:
    """A refusal of an inference is neither a fact approval nor a pixel decision."""
    return (isinstance(proof, dict) and proof.get("opinionOnly") is True and proof.get("withheld") is True
            and "manual" not in proof and proof.get("kind") in ("fact", "observation"))


def is_inference(part: dict, kind: str, index: int) -> bool:
    if type(index) is not int or index < 0 or kind not in ("fact", "observation"):
        return False
    supplied = values(part, kind)
    if not isinstance(supplied, list) or index >= len(supplied):
        return False
    if kind == "observation":
        return True
    count = part.get("literalCount")
    rows = part.get("rows")
    cells = part.get("worksheet", [])
    return (type(count) is int and 0 <= count <= index
            and (rows is None or isinstance(rows, list) and index < len(rows)
                 and type(rows[index]) is int and rows[index] == 0)
            and isinstance(cells, list) and (index >= len(cells) or cells[index] is None))


def _omitted(part, kind):
    """The supervisor also checks each omitted digest against the library denial ledger."""
    saved = part.get("opinionVetoes", {})
    if not isinstance(saved, dict) or not saved.keys() <= {"fact", "observation"}:
        return None
    slots = saved.get(kind, {})
    if not isinstance(slots, dict) or kind in saved and not slots:
        return None
    omitted = set()
    for key, value in slots.items():
        if not (isinstance(key, str) and re.fullmatch("0|[1-9][0-9]{0,17}", key)
                and isinstance(value, str) and _HASH.fullmatch(value)):
            return None
        index = int(key)
        if not is_inference(part, kind, index) or values(part, kind)[index] is not None:
            return None
        omitted.add(index)
    return omitted


def _slots(part, kind):
    proposals = values(part, kind)
    if (not isinstance(proposals, list)
            or not all(s is None or isinstance(s, str) and s for s in proposals)):
        return False
    if None not in proposals:
        return True
    # Portable copies can omit a private occurrence before a later approval.
    # A trailing slot may only bind an explicit denial in the library ledger.
    proofs = part.get("proofs")
    omitted = _omitted(part, kind)
    if (not isinstance(proofs, list) or omitted is None
            or proposals[-1] is None and len(proposals) - 1 not in omitted
            or part.get("frameBlocked") is not True and proposals.count(None) != len(omitted)):
        return False
    issued = [p.get("index") for p in proofs if isinstance(p, dict) and p.get("kind") == kind]
    positions = [i for i, value in enumerate(proposals) if value is not None]
    return all(type(i) is int for i in issued) and sorted(issued) == positions


def valid_inputs(part: dict) -> bool:
    """Check the submitted channels and disjoint ranges of the original that could not be reviewed."""
    if "opinionVetoes" in part and (not part["opinionVetoes"] or _omitted(part, "fact") is None
                                    or _omitted(part, "observation") is None):
        return False
    if "observationCandidates" in part and not _slots(part, "observation"):
        return False
    if "candidates" in part or "unconfirmedRows" in part:
        candidates = part.get("candidates")
        count = part.get("literalCount", 0)
        if not _slots(part, "fact") or type(count) is not int or not 0 <= count <= len(candidates):
            return False
        if "rows" in part:
            rows = part["rows"]
            if (not isinstance(rows, list) or len(rows) != len(candidates)
                    or any(type(row) is not int or row < 0 for row in rows)):
                return False
        uncertain = part.get("unconfirmedRows", [])
        if (not isinstance(uncertain, list) or any(type(i) is not int or not 0 <= i < len(candidates)
                or not part.get("rows") or not part["rows"][i] for i in uncertain)
                or uncertain != sorted(set(uncertain))):
            return False
    if "channels" in part:
        channels = part["channels"]
        if (not isinstance(channels, dict) or channels.keys() != {"image", "text", "records"}
                or any(type(value) is not bool for value in channels.values())
                or channels["image"] and part.get("visual") is not True):
            return False
    text = part.get("text", "")
    ranges = part.get("unreviewedText", [])
    if not isinstance(text, str) or not isinstance(ranges, list):
        return False
    end = 0
    for span in ranges:
        if (not isinstance(span, list) or len(span) != 2 or not all(type(n) is int for n in span)
                or not end <= span[0] < span[1] <= len(text)):
            return False
        end = span[1]
    return True


def complete_inputs(item, part, *, official, layout, position) -> bool:
    """A missing channel blocks reloading the frame without suppressing independent text."""
    attempts = item.get("imageAttempts", {})
    if (not valid_inputs(part) or part.get("unreviewedText") or part.get("frameBlocked")
            or "imageAttempts" in part or not isinstance(attempts, dict) or part.get("location") in attempts
            or part.get("visual") and item.get("model") == ""):
        return False
    channels = part.get("channels")
    if channels:
        if (bool(part.get("visual")) != channels["image"] or bool(part.get("text")) != channels["text"]
                or bool(part.get("records")) != channels["records"]):
            return False
    elif part.get("inputDigest"):
        return False
    # A confirmed empty text layer can be followed by a separate, image-only reading.
    if official:
        if part.get("textOutcome") != "empty":
            return part.get("textOutcome") is None or bool(channels and channels["text"])
        count = part.get("textAttempts")
        if (not layout or item.get("skipOrigin") != layout or type(part.get("position")) is not int
                or part["position"] != position):
            return False
    else:
        label = part.get("location")
        empty = item.get("textOnly", {})
        if not isinstance(empty, dict):
            return False
        if "pixelDigest" not in part and label not in empty:
            return True
        count = empty.get(label)
        if (not isinstance(part.get("pixelDigest"), str) or not _HASH.fullmatch(part["pixelDigest"])
                or not isinstance(item.get("skipLayout"), str) or not _HASH.fullmatch(item["skipLayout"])):
            return False
    if type(count) is not int or not 1 <= count <= MAX_ATTEMPTS or part.get("visual") is not True or part.get("text"):
        return False
    if part.get("records") or part.get("chart"):
        return official and _complete_chart(part, item.get("binding"))
    return True


def digest(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(encoded.encode()).hexdigest()


def origin(part: dict, original: str) -> str:
    scope = [original, part.get("url"), part.get("name"), part.get("sha256"), part["location"]]
    if "owner" in part:
        scope.append(part["owner"])
    return digest(scope)


def records_digest(part: dict, original: str, rows: list[dict]) -> str:
    """Bind the entire reopened sequence, including rows beyond an example or a single batch."""
    return digest([origin(part, original), part.get("position"), part.get("textAttempts"),
                   part.get("inputDigest"), rows])


def _complete_chart(part, original):
    rows = part.get("records")
    if (part.get("channels") != {"text": False, "image": True, "records": True}
            or part.get("chart") is not True or part.get("text") != "" or part.get("literalCount")
            or not isinstance(rows, list) or not rows or part.get("safety") != "allowed"
            or not isinstance(part.get("inputDigest"), str) or not _HASH.fullmatch(part["inputDigest"])):
        return False
    resolved = approved(part, original, "record")
    if len(resolved) != len(rows):
        return False
    expected = records_digest(part, original, rows)
    return all(p["stage"] == "verify" and p["decision"] == "supported" and not p.get("withheld")
               and p.get("recordsDigest") == expected and isinstance(p.get("blindInput"), str)
               and _HASH.fullmatch(p["blindInput"]) and p["input"] != p["blindInput"] for p in resolved.values())


def values(part: dict, kind: str):
    if kind == "observation" and "observationCandidates" in part:
        return part["observationCandidates"]
    return part.get(_FIELDS[kind], ())


def reference(part: dict, kind: str, index: int) -> dict:
    if type(index) is not int or index < 0:
        raise ValueError("原件证据编号无效")
    value = values(part, kind)[index]
    if value is None:
        raise ValueError("原件证据位置为空")
    result = {"index": index, "digest": digest(value)}
    if kind == "fact":
        row = part["rows"][index] if "rows" in part else 0
        if type(row) is not int or row < 0:
            raise ValueError("原件证据行号无效")
        result["row"] = row
    return result


def manual(part: dict, original: str, kind: str, index: int, decision: str) -> dict:
    """Preserve an independent assessment when an administrator overrides the outcome."""
    if decision not in ("approved", "rejected"):
        raise ValueError("人工决定无效")
    ref = reference(part, kind, index)
    scope = origin(part, original)
    prior = decisions(part, original, kind).get(index)
    if opinion_only(prior):
        raise ValueError("已拒绝的模型观点不能再次核准")
    if prior is None:
        prior = dict(ref, kind=kind, location=part["location"], origin=scope, stage="manual",
                     input=digest([scope, kind, ref]), effort="", evidence=-1, decision="uncertain")
    return dict(prior, manual=decision)


def _witness(part, proof, kind, index) -> bool:
    if proof.get("decision") != "supported":
        return True
    number = proof["evidence"]
    if number < 0:
        return False
    if kind == "record":
        return number == index and proof["evidenceDigest"] == proof["digest"]
    witnesses = part["witnesses"][kind]
    return (isinstance(witnesses, list) and isinstance(witnesses[number], str)
            and bool(witnesses[number].strip()) and proof["evidenceDigest"] == digest(witnesses[number]))


def needs_heading(part: dict, index: int) -> bool:
    """An inferred claim cannot supply the missing headings for its own source rows."""
    unresolved = part.get("unconfirmedRows")
    return bool(unresolved and (index in unresolved or not part["rows"][index]))


def _valid(part, proof, scope, kind, index) -> bool:
    try:
        ref = reference(part, kind, index)
        opinion = opinion_only(proof)
        if "opinionOnly" in proof and not (opinion and is_inference(part, kind, index)):
            return False
        return (proof.get("digest") == ref["digest"] and proof.get("origin") == scope
                and type(proof.get("row", 0)) is int and proof.get("row", 0) == ref.get("row", 0)
                and proof.get("location") == part["location"]
                and isinstance(proof.get("input"), str) and bool(_HASH.fullmatch(proof["input"]))
                and isinstance(proof.get("effort"), str)
                and type(proof.get("withheld", False)) is bool
                and (kind != "fact" or proof.get("decision") != "supported" or proof.get("manual")
                     or proof.get("withheld") or not needs_heading(part, index))
                and type(proof.get("evidence")) is int and proof["evidence"] >= -1
                and proof.get("decision") in ("supported", "conflict", "uncertain")
                and _witness(part, proof, kind, index)
                and (proof.get("stage") == "verify"
                     or proof.get("stage") == "manual"
                     and (proof.get("manual") in ("approved", "rejected")
                          or opinion and proof["decision"] == "uncertain" and proof["evidence"] == -1)
                     and proof["input"] == digest([scope, kind, ref]))
                and ("manual" not in proof or proof["manual"] in ("approved", "rejected")))
    except (IndexError, KeyError, TypeError, ValueError):
        return False


def decisions(part: dict, original: str, kind: str = "fact") -> dict[int, dict]:
    """Ignore missing, duplicated, stale and malformed proofs, preserving other occurrences."""
    proofs = part.get("proofs")
    if (not isinstance(proofs, list) or not isinstance(original, str) or not _HASH.fullmatch(original)
            or not isinstance(values(part, kind), list) or not part.get("location")):
        return {}
    scope = origin(part, original)
    seen, resolved = set(), {}
    for proof in proofs:
        if not isinstance(proof, dict) or proof.get("kind") != kind or type(index := proof.get("index")) is not int:
            continue
        if index in seen:
            resolved.pop(index, None)
            continue
        seen.add(index)
        if _valid(part, proof, scope, kind, index):
            resolved[index] = proof
    return resolved


def supported(proof: dict) -> bool:
    if "opinionOnly" in proof:
        return False
    if "manual" in proof:
        return proof["manual"] == "approved"
    return (not proof.get("withheld") and proof["stage"] == "verify"
            and proof["decision"] == "supported" and proof["evidence"] >= 0)


def approved(part: dict, original: str, kind: str = "fact") -> dict[int, dict]:
    if part.get("safety") != "allowed":
        return {}
    return {index: proof for index, proof in decisions(part, original, kind).items() if supported(proof)}


class Projection(dict):
    """An in-process, already filtered view. Serialized input must always be checked again."""


def _rows(part, original, kind):
    approvals = approved(part, original, kind)
    for i in sorted(approvals):
        yield i, values(part, kind)[i], approvals[i]


def _opinion_positions(part, original, kind):
    positions = _omitted(part, kind)
    if positions is None:
        return set()
    proofs = part.get("proofs")
    if isinstance(proofs, list) and any(map(opinion_only, proofs)):
        positions.update(i for i, proof in decisions(part, original, kind).items() if opinion_only(proof))
    return positions


def project(part: dict, original: str, *, official: bool, denied: bool) -> dict:
    """Allowlist fields. No private text, neighbouring summaries, reasons or declined rows survive."""
    from .knowledge import _public
    from . import knowledge_metrics as metrics, preview_observations

    positions = ("url", "name", "sha256", "location", "visual", "safety", "chart")
    result = {key: part[key] for key in positions if key in part}
    if denied:
        return result
    facts, refs, records, record_refs = [], [], [], []
    approved_texts = set(part.get("facts", ()))
    legacy = not {"proofs", "candidates", "factRefs", "recordRefs"}.intersection(part)
    if legacy and not official:
        manual_texts = set(part.get("approved", ())) - set(part.get("automatic", ()))
        for i, text in enumerate(part.get("facts", ())):
            if text in manual_texts and _public(text):
                facts.append(text)
                refs.append({"index": i, "digest": digest(text), "row": 0})
    else:
        for i, text, proof in _rows(part, original, "fact"):
            if (official or text in approved_texts) and _public(text):
                facts.append(text)
                refs.append({"index": i, "row": proof.get("row", 0), "digest": proof["digest"]})
    for i, row, proof in _rows(part, original, "record"):
        try:
            if metrics.valid_record(row) and _public(metrics.describe(row)):
                records.append(row)
                record_refs.append({"index": i, "digest": proof["digest"]})
        except (KeyError, TypeError, ValueError):
            continue
    count = part.get("literalCount", 0)
    if type(count) is int and count > 0:
        result["literals"] = [text for text, ref in zip(facts, refs, strict=True) if ref["index"] < count]
    links = set(part.get("approved", ()))
    if part.get("visual") and "插图 " in part.get("location", "") and type(count) is int:
        # HTML and Office text is beside the illustration rather than part of its pixels.
        links.intersection_update(text for text, ref in zip(facts, refs, strict=True) if ref["index"] >= count)
    result.update(facts=facts, approved=[text for text in facts if text in links],
                  factRefs=refs, records=records, recordRefs=record_refs)
    if part.get("automatic"):
        result["automatic"] = [text for text in result["approved"] if text in part["automatic"]]
    if official:
        # Official attachment excerpt links are checked again against reviewedFacts.
        result["pending"] = facts
    observations = preview_observations.observations(part)
    confirmed = [line for _, line, _ in _rows(part, original, "observation")]
    if observations != confirmed:
        confirmed = []
    if confirmed:
        result.update(observations=confirmed, observationModel=part["observationModel"])
    omitted = _opinion_positions(part, original, "fact")
    observations_omitted = _opinion_positions(part, original, "observation")
    withheld = {part["candidates"][i] for i in omitted}
    if (not (facts or records or confirmed) and (part.get("text") or part.get("safety") != "allowed")
            or len(facts) + len(omitted) != len(part.get("candidates", part.get("facts", ())))
            or len(records) != len(part.get("records", ()))
            or len(confirmed) + len(observations_omitted) != len(values(part, "observation"))
            or part.get("unconfirmedObservations") or part.get("deferred") or part.get("rejected")
            or set(part.get("pending", ())) - set(facts) - withheld
            or (approved_texts | links) - set(facts) or part.get("imageAttempts")):
        result["frameBlocked"] = True
    return result
