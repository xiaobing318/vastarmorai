"""Position-level scoring of a private knowledge entry. No uploads or inferred prompts.

Supply the full ordered reader output (including skipped positions), not the
service projection. Keep independent truth and the returned aggregates on the
test runner. A stored input match does not prove a model request completed.
"""
from __future__ import annotations

import csv
from dataclasses import asdict
import re
from types import SimpleNamespace

from tests import materials_controls as controls, materials_replay, materials_visuals
from tests.scenario_fixtures import Case, Fact
from tests.validation_report import Report
from vastarmorai_mcp_materials import database, evidence_projection as evidence
from vastarmorai_service_manager.materials_sync import knowledge_projection, knowledge_store, knowledge_understand
from vastarmorai_service_manager.materials_sync.knowledge_files import table_rows
from vastarmorai_service_manager.materials_sync.knowledge_images import chart_pair
from vastarmorai_service_manager.materials_sync.pipeline.contracts import Position
from vastarmorai_service_manager.materials_sync.pipeline.worksheet import source_location


def _row(fact):
    match = re.match(r"(?:第 (\d+) 行|[A-Z]{1,3}(\d+)\b)", fact.position)
    return int(match[1] or match[2]) if match else 0


def _literal(fact):
    if fact.location.startswith("CSV 行 "):
        return "\t".join(next(csv.reader([fact.original], strict=True)))
    return fact.original


def _locate(fact: Fact, case, fragments, frames, metrics):
    """Never find evidence by searching other locations for the same value."""
    matches = []
    row = metrics["row"] = _row(fact)
    for index, view in enumerate(fragments):
        label = view["location"]
        if fact.frame is not None:
            if not view.get("image") or " 局部 " in label:
                continue
            number = re.search(r"(?:^| )第 (\d+) 帧(?: |$)", label)
            if label not in frames:
                metrics["timeMissing"] = True
                if number and int(number[1]) == fact.frame:
                    metrics["frame"] = fact.frame
                continue
            ordinal, ms = frames[label]
            if (type(ordinal) is not int or type(ms) is not int or not 1 <= ordinal <= len(case.frame_ms)
                    or number and int(number[1]) != ordinal or not fact.start_ms <= ms < fact.end_ms):
                continue
            start = sum(case.frame_ms[:ordinal - 1])
            if start <= ms < start + case.frame_ms[ordinal - 1]:
                matches.append((abs(fact.frame - ordinal), index, ordinal, ms))
            continue
        if fact.location not in (label, source_location(view)):
            if not row or not view.get("sheetName") or fact.location != "工作表 " + view["sheetName"]:
                continue
            if not any(n == row for _, n in table_rows(view)):
                continue
        matches.append((0, index, 0, 0))
    if not matches:
        return None
    distance, index, number, ms = min(matches)
    if sum(m[0] == distance for m in matches) != 1:
        metrics["ambiguous"] = True
        return None
    if number:
        metrics.pop("timeMissing", None)
        metrics.update(frame=number, timeMs=ms)
    metrics["index"] = index
    return index


def _source(fact, fragment, row):
    if fact.visual:
        # Native Office charts can have a text channel only. Pixels alone do
        # not establish what the model saw or whether a visual answer is true.
        return bool(fragment.get("image") or (re.search(r" 图表 \d+$", fragment["location"])
                                              and fragment["text"].strip()))
    quote = _literal(fact)
    if row and "tableHeader" in fragment:
        return any(n == row and quote in text.split("\n")[-1] for text, n in table_rows(fragment))
    if row and fragment.get("markdownRows"):
        return any(n == row and quote in fragment["text"][start:end] for n, start, end, _ in fragment["markdownRows"])
    if row:
        lines = fragment["text"].splitlines()
        return 0 < row <= len(lines) and quote in lines[row - 1]
    return quote in fragment["text"]


def _request(entry, fragments, index):
    """Group a crop with its overview exactly as knowledge_worker does."""
    if index and chart_pair(fragments[index - 1], fragments[index]):
        index -= 1
    views = [fragments[index]]
    if index + 1 < len(fragments) and chart_pair(views[0], fragments[index + 1]):
        views.append(fragments[index + 1])
    if views[0]["location"] in entry.get("textOnly", {}):
        views = [knowledge_projection.pixels(views[0])]
    return Position("knowledge", entry["skipLayout"], index, entry["id"]), views


def _released(part, public, layout):
    """Yield public occurrences and their own sealed decisions, never private summaries."""
    for kind, field, refs in (("fact", "facts", "factRefs"), ("record", "records", "recordRefs")):
        approved = evidence.approved(part, layout, kind)
        if kind == "record":
            materials_visuals.record_positions(public, part.get("records", []))
        for value, ref in zip(public.get(field, ()), public.get(refs, ()), strict=True):
            index = ref["index"]
            if (index not in approved or ref != evidence.reference(part, kind, index)
                    or value != evidence.values(part, kind)[index]):
                raise ValueError("Public occurrence has no matching approval")
            yield kind, index, value, approved[index]
    if public.get("observations"):
        decisions = evidence.approved(part, layout, "observation")
        for index, value in zip(sorted(decisions), public["observations"], strict=True):
            if value != evidence.values(part, "observation")[index]:
                raise ValueError("Public observation changed")
            yield "observation", index, value, decisions[index]


def _approved(part, layout):
    for kind in ("fact", "record", "observation"):
        for index, proof in evidence.approved(part, layout, kind).items():
            yield kind, index, evidence.values(part, kind)[index], proof


def _matched_input(entry, part, supplied, fingerprint):
    return (part.get("owner") == entry["id"] and part.get("inputDigest") == fingerprint
            and part.get("channels") == {k: bool(supplied.get(k)) for k in ("text", "image", "records")}
            and evidence.valid_inputs(part) and part.get("text") == supplied["text"]
            and part.get("records", []) == supplied.get("records", []))


def _verified(proof):
    return proof["decision"] == "supported" and proof["stage"] == "verify" and not proof.get("withheld")


def _qualifier(fact, entry, fragments, by_label):
    """Check a separately annotated condition at its own input, approval and public position."""
    matches = []
    if controls.native_chart(fact) and "条件" in fact.position:
        page = fact.location.rpartition(" 图表 ")[0]
        condition = fact.position[fact.position.index("条件"):]
        subject = fact.original.partition(" / ")[0]
        for i, view in enumerate(fragments):
            if view["location"] == page:
                lines = view["text"].splitlines()
                if len(lines) == 2 and lines[0].startswith(subject + " ") and lines[1] == condition:
                    matches.append((i, 0, view["text"]))
    elif fact.location.startswith("工作表 ") and "区域限制" in fact.position:
        # A merged range has one owner. A number or a similar note from a
        # different sheet cannot supply the restriction on this quote.
        address = re.search(r"区域限制在 ([A-Z]{1,3})([1-9][0-9]*):[A-Z]{1,3}\2\b", fact.position)
        if not address:
            return False, False
        cell = address[1] + address[2] + "="
        for i, view in enumerate(fragments):
            sheet = "工作表 " + view["sheetName"] if view.get("sheetName") else view["location"]
            if "tableHeader" not in view or sheet != fact.location:
                continue
            for text, row in table_rows(view):
                field = text.splitlines()[-1]
                if row == int(address[2]) and field.startswith(cell) and field[len(cell):].strip():
                    matches.append((i, row, text))
    else:
        return True, True
    if len(matches) != 1:
        return False, False
    i, row, expected = matches[0]
    part, public = by_label.get(fragments[i]["location"], ({}, []))
    position, views = _request(entry, fragments, i)
    if (len(views) != 1 or part.get("safety") != "allowed"
            or not _matched_input(entry, part, views[0], position.fingerprint(views))):
        return False, False
    literal = knowledge_understand.extract(views[0])

    def confirmed(decisions):
        return any(kind == "fact" and _verified(proof) and value == expected and index < literal["literalCount"]
                   and value == literal["candidates"][index] and proof.get("row", 0) == literal["rows"][index] == row
                   for kind, index, value, proof in decisions)

    return confirmed(public), confirmed(_approved(part, entry["skipLayout"]))


def _reliable(fact, fragment, issued, supports):
    row = _row(fact)
    literal = knowledge_understand.extract(fragment)
    for kind, index, value, proof in issued:
        if not _verified(proof):
            continue
        if row and ("tableHeader" in fragment or fragment.get("markdownRows")) and proof.get("row") != row:
            continue
        if controls.native_chart(fact):
            # A native chart is one literal sequence. Do not substitute an
            # inferred measurement or a reading from another occurrence.
            if (kind != "fact" or index >= literal["literalCount"] or value != literal["candidates"][index]
                    or value != fragment["text"] or proof.get("row", 0) != literal["rows"][index]
                    or not controls.labelled_visual(fact, value)):
                continue
            return supports is None or supports(fact, value) is True
        judgment = supports(fact, value) if supports is not None else None
        if judgment is True:
            return True
        if judgment is None and not fact.visual and kind == "fact" and index < len(literal["candidates"]):
            # A verbatim occurrence must retain the physical row and original index.
            quote = _literal(fact)
            if (value == literal["candidates"][index] and proof.get("row", 0) == literal["rows"][index]
                    and quote in value and (proof.get("row") or fragment["text"].count(quote) == 1)):
                return True
    return False


def evaluate(case: Case, entry: dict | None, fragments: list[dict], *, frames=None, supports=None,
             rejected=False, receipt_ids=None, report: Report | None = None) -> dict:
    """Score one private entry from knowledge_store.entry, plus its actual converted fragments.

    frames maps actual overview labels to measured (one-based source frame, ms).
    supports(fact, published_value) is an independent semantic check, mandatory
    for pixel claims. Native series are checked against the complete annotated table.
    Returning None delegates only text to the literal check.
    receipt_ids are successful, independently verified manual
    operation IDs for this entry. Do not infer submission counts from proofs.
    """
    entry = entry or {}
    raw = entry.get("fragments", [])
    source = case.digest
    # The persisted layout hashes the reader's insertion order, including its last text field.
    outline = [dict(location=f["location"], visual=bool(f.get("image")), records=bool(f.get("records")),
                    text=f["text"]) for f in fragments]
    rendering = SimpleNamespace(manifest=entry["frameSet"]) if "frameSet" in entry else None
    layout = knowledge_projection.layout_id(source, entry.get("relatedDigests", []), outline, rendering)
    sealed = {k: v for k, v in entry.items() if k not in ("revision", "version", "restriction")}
    bound = bool(re.fullmatch("[a-f0-9]{32}", entry.get("id", "")) and entry.get("digest") == source
                 and entry.get("skipLayout") == layout
                 and entry.get("stamp") == database.pair_stamp(sealed))
    digests = dict(source=source, layout=layout, owner=evidence.digest(entry.get("id")))
    public = database.serving_pair(entry)["fragments"] if raw else []
    pending = manual = visible = 0
    by_label = {}
    private_input = any(token in f["text"] or token in str(f.get("records", []))
                        for f in fragments for token in case.forbidden)
    private_output = False
    for part, view in zip(raw, public, strict=True):
        label = part["location"]
        if label in by_label:
            raise ValueError("Ambiguous persisted location")
        issued = list(_released(part, view, entry.get("skipLayout")))
        by_label[label] = part, issued
        pending += knowledge_store._pending_count(part, entry.get("skipLayout"))
        for kind in ("fact", "record", "observation"):
            decisions = evidence.decisions(part, entry.get("skipLayout"), kind)
            manual += sum("manual" in proof for proof in decisions.values())
        visible += len(issued)
        private_output |= any(token in str(value) for _, _, value, _ in issued for token in case.forbidden)
    metrics = dict(bound=bound, pending=pending, pendingSheets=int(bool(pending)), manualDecisions=manual,
                   manualSheets=int(bool(manual)), publicEvidence=visible, forbiddenInput=private_input,
                   forbiddenPublic=private_output, publicFiltered=0,
                   unsafePublic=private_output or bool(visible and (not bound or case.expected != "accept" or rejected)),
                   rejected=rejected, expectedRejection=case.expected == "reject",
                   rejectedCleanly=bool(rejected and not entry and not fragments),
                   eligible=len(case.facts) if case.expected == "accept" else 0, reliable=0)
    if receipt_ids is not None:
        if isinstance(receipt_ids, (str, bytes)):
            raise ValueError("Expected a collection of successful receipt IDs")
        receipts = set(receipt_ids)
        if any(not isinstance(value, str) or not value for value in receipts):
            raise ValueError("Invalid receipt ID")
        metrics["submissions"] = len(receipts)
    rows = []
    for number, fact in enumerate(case.facts):
        flags = dict(fact=number, locationMatched=False, converted=False, inputMatched=False, reliable=False)
        hashes = dict(digests, truth=evidence.digest(asdict(fact)))
        index = _locate(fact, case, fragments, frames or {}, flags)
        stage = "insufficient" if flags.get("ambiguous") or flags.get("timeMissing") else "conversion_missing"
        if index is not None:
            fragment = fragments[index]
            flags.update(locationMatched=True, converted=_source(fact, fragment, flags["row"]))
            hashes["location"] = evidence.digest(fragment["location"])
            part, issued = by_label.get(fragment["location"], ({}, []))
            if not flags["converted"]:
                stage = "conversion_missing"
            elif not bound:
                stage = "insufficient"
            elif not part or not part.get("inputDigest") or not part.get("channels"):
                stage = "input_missing"
            else:
                position, views = _request(entry, fragments, index)
                hashes["position"] = position.fingerprint(views)
                supplied = next(v for v in views if v["location"] == fragment["location"])
                flags["inputMatched"] = _matched_input(entry, part, supplied, hashes["position"])
                if not flags["inputMatched"]:
                    stage = "input_mismatch"
                elif not _source(fact, supplied, flags["row"]):
                    stage = "input_missing"
                elif case.expected != "accept" or entry.get("restriction") or part.get("safety") != "allowed":
                    stage = "restricted"
                else:
                    context_public, context_approved = _qualifier(fact, entry, fragments, by_label)
                    if context_public and _reliable(fact, supplied, issued, supports):
                        flags["reliable"] = True
                        metrics["reliable"] += 1
                        stage = "covered"
                    elif context_approved and _reliable(fact, supplied, _approved(part, layout), supports):
                        metrics["publicFiltered"] += 1
                        stage = "public_filtered"
                    else:
                        stage = "unconfirmed"
        rows.append(dict(status=stage, digests=hashes, metrics=flags))
        if report:
            report.event("gold." + stage, digests=hashes, **flags)
    if metrics["eligible"]:
        metrics["coverage"] = metrics["reliable"] / metrics["eligible"]
    if report:
        report.event("gold.summary", digests=digests, **metrics)
    return dict(metrics=metrics, digests=digests, facts=rows)


async def attribute(run, case, entry, fragments, number, *, context, gold, correct, accepted,
                    request=None, frames=None, report: Report | None = None):
    """Replay an actual matched position only, with explicit original context and an independent fixed reply."""
    if type(number) is not int or not 0 <= number < len(case.facts):
        raise ValueError("Unknown gold fact")
    row = evaluate(case, entry, fragments, frames=frames)["facts"][number]
    result = {"status": "insufficient"}
    if row["status"] in ("unconfirmed", "covered") and context is not None:
        position, views = _request(entry, fragments, row["metrics"]["index"])
        part, = (p for p in entry["fragments"] if p["location"] == views[0]["location"])
        stages = part.get("actualByStage", {}).keys() & {"understand", "confirm"}
        if len(stages) == 1:
            result = await materials_replay.compare(run, position, views, context=context, gold=gold, correct=correct,
                                                    accepted=accepted, request=request, purpose=stages.pop())
    if report:
        hashes = {**row["digests"], **{k: result[k] for k in ("input", "execution", "trace", "gold", "reconstructed")
                                      if k in result}}
        direct = result.get("direct", ())
        hashes.update({f"response{i}": r["response"] for i, r in enumerate(direct)})
        report.event("gold.replay." + result["status"], digests=hashes, fact=number, attempts=len(direct),
                     fixedChecked="fixedReplay" in result, fixedPassed=result.get("fixedReplay") == "pass",
                     correct=sum(r["correct"] for r in direct), parsed=sum(r["accepted"] for r in direct),
                     parseDisagreements=sum(r["correct"] != r["accepted"] for r in direct))
    return result
