"""Process independent originals in bounded waves and publish through one durable cursor."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import closing, ExitStack
from functools import partial
from hashlib import sha256
from itertools import chain
import sqlite3
import time

import httpx
from vastarmorai_mcp_materials import evidence_projection as evidence
from vastarmorai_mcp_materials import manual_frames
from vastarmorai_mcp_materials.fragment_scope import blocked_frames, frame_key, optional_charts
from vastarmorai_mcp_materials.knowledge_metrics import veto_key

from . import evidence_review, knowledge_decisions, knowledge_frames, knowledge_receipt, knowledge_retained
from . import knowledge_store as store
from . import knowledge_projection, knowledge_understand as understand, knowledge_undo, review_safety
from ..admin_auth import AdminError
from .catalog import StaleRevision
from .knowledge_files import TABLE_READER, iter_fragments
from .knowledge_images import chart_pair
from .knowledge_projection import binding as _binding
from .pipeline import analysis, contracts, markdown, markdown_history, progress
from .pipeline.decisions import opinion_key, project_facts, proof_for_action, single_approval
from .pipeline.readers import cpu as _cpu
from .schema import encode
from .reasoning_policy import compatible
from .summary_isolation import require_evidence, usable
from .summary_policy import EmptyMaterial, MAX_ATTEMPTS, MissingSummary
from .vision import _Pause, _Unreleased
from .vision_dispatch import preparation_width, producer_tasks
from .vision_model import InvalidImage


_FAILURES = (httpx.HTTPError, OSError, InvalidImage, RuntimeError, ValueError, sqlite3.Error, AdminError)


class _IncompleteReplacement(ValueError):
    """Another model attempt cannot restore a passage cut by the original reader."""


def _check_replacement(parts):
    if (any(p.get("unreviewedText") for p in parts)
            and not any(p.get("candidates") or p.get("records") or p.get("observationCandidates") for p in parts)):
        raise _IncompleteReplacement("原文未完整覆盖，已保留旧资料，请补齐原文后重新录入")


def review(item: dict, command: dict) -> None:
    """The UI supplies indices from an exact revision, never its own fact text."""
    position, number = command["fragment"], command["fact"]
    if any(type(i) is not int or i < 0 for i in (position, number)):
        raise ValueError("审核位置无效")
    action = command["action"]
    if action not in ("approve", "reject", "revoke"):
        raise ValueError("未知的审核操作")
    try:
        part = item["fragments"][position]
        if "kind" in command:
            _review_at(item, position, action, command["kind"], number)
            return
        if "proofs" in part:
            raise ValueError("请按原始编号审核证据")
        if action == "approve":
            raise ValueError("该事实已处理或缺少独立复核依据")
        fact = part["approved" if action == "revoke" else "pending"].pop(number)
    except (KeyError, IndexError):
        raise ValueError("审核候选已变化，请刷新后重试") from None
    part.get("deferred", {}).pop(fact, None)
    part.setdefault("rejected", []).append(fact)
    item["revoke"] = [{"location": part["location"], "fact": fact}]
    if action == "revoke":
        part["facts"].remove(fact)
        if fact in part.get("automatic", ()):
            part["automatic"].remove(fact)


def _review_at(item, position, action, kind, number):
    part = item["fragments"][position]
    original = item["skipLayout"]
    proof = proof_for_action(part, action, kind, number, original)
    if action == "approve" and evidence.is_inference(part, kind, number):
        opinion_key(item, position, kind, number, proof)
    value = evidence.values(part, kind)[number]
    decision = "approved" if action == "approve" else "rejected"
    if decision == "approved" and kind == "fact" and any(
            veto_key(value) == veto_key(x) for x in part.get("rejected", ())):
        raise ValueError("该事实已被拒绝")
    if proof.get("stage") == "manual" and proof.get("manual") == "rejected":
        part["proofs"].append(proof)
    else:
        proof.update(evidence.manual(part, original, kind, number, decision))
    if decision == "rejected":
        item["revoke"] = [{"location": part["location"], "fact": encode(value) if kind == "record" else value,
                           "kind": kind, "index": number, "digest": proof["digest"]}]
    if kind == "fact":
        reasons = dict(part.get("deferred", {}))
        if markdown_history.applicable(item) and "|" in part.get("text", ""):
            markdown.retain_vetoes(part, reasons)
        project_facts(part, original, reasons)
    elif kind == "observation":
        allowed = evidence.approved(part, original, kind)
        if allowed:
            part.update(observations=[part["observationCandidates"][i] for i in sorted(allowed)],
                        observationModel=item["model"])
        else:
            part.pop("observations", None)
            part.pop("observationModel", None)
        if len(allowed) == len(part["observationCandidates"]):
            part.pop("unconfirmedObservations", None)
        else:
            part["unconfirmedObservations"] = True


def preserve_review(part: dict, previous: dict) -> None:
    """Keep human decisions. Recheck earlier automatic and unresolved claims on the same evidence."""
    if part["location"] != previous["location"] or part["text"] != previous["text"]:
        return
    automatic = previous.get("automatic", ())
    part["rejected"] = list(previous.get("rejected", ()))
    blocked = {veto_key(x) for x in part["rejected"]}
    part["approved"] = [x for x in previous.get("approved", ())
                        if x not in automatic and veto_key(x) not in blocked]
    part["facts"] = [x for x in dict.fromkeys(part["facts"] + part["approved"])
                     if veto_key(x) not in blocked]
    # A new scene reading has already separated observations from literal
    # text. Replaying omitted machine proposals would bypass that separation.
    if not part.get("_scene") and not part.get("_observations") and not part.get("chart") and not part.get("worksheet"):
        part["pending"].extend(previous.get("pending", ()))
        part["pending"].extend(automatic)


def _candidates(part: dict) -> list[str]:
    if not part["pending"]:
        return []
    vetoes = {veto_key(text) for text in part.get("rejected", ())}
    return [text for text in part["pending"] if veto_key(text) not in vetoes]


def _prepare(part, previous, original):
    if previous:
        preserve_review(part, previous)
    for text in (*part["pending"], *part["facts"]):
        if text not in part["candidates"]:
            part["candidates"].append(text)
            part["rows"].append(0)
    if not previous:
        part["pending"] = _candidates({**part, "pending": part["candidates"]})
        return
    old = previous.get("candidates", ())
    if not old and not previous.get("proofs"):
        for i, text in enumerate(part["candidates"]):
            if text in part["facts"] and part["candidates"].count(text) == 1:
                part.setdefault("proofs", []).append(evidence.manual(part, original, "fact", i, "approved"))
        project_facts(part, original, {})
        return
    # A model can reorder image proposals. Only a verified occurrence may carry a previous decision.
    for kind in ("fact", "record", "observation"):
        if kind == "observation" and part.get("_observations"):
            part["observationCandidates"] = list(map(understand.observation, part["_observations"]))
        values = evidence.values(part, kind)
        for i, proof in evidence.decisions(previous, original, kind).items():
            if not proof.get("manual"):
                continue
            value = evidence.values(previous, kind)[i]
            if i >= len(values) or evidence.digest(values[i]) != proof["digest"]:
                if kind != "fact" or proof.get("row") or values.count(value) != 1:
                    continue
                i = values.index(value)
            if kind == "fact" and proof.get("row", 0) != part["rows"][i]:
                continue
            decision = evidence.manual(part, original, kind, i, proof["manual"])
            if kind == "fact" and "markdownHold" in proof and i == proof["index"]:
                decision["markdownHold"] = proof["markdownHold"]
            part.setdefault("proofs", []).append(decision)
    if part.get("proofs") or part.get("rejected"):
        project_facts(part, original, {})
    else:
        part["pending"] = part["candidates"].copy()


async def _verify(part, fragment, model, generate, original, checkpoint):
    if (not fragment or fragment["location"] != part["location"]
            or fragment["text"] != part["text"] or fragment["records"] != part["records"]
            or bool(fragment["image"]) != part["visual"]):
        raise ValueError("复核片段与原件不符")
    if not model:
        fragment["image"] = None
    decisions = await analysis.verify(part, fragment, model, part["pending"], generate, original, checkpoint)
    if fragment.get("markdownRows"):
        markdown.retain_vetoes(part, decisions)
    project_facts(part, original, decisions)


def _exclude_frame_readings(parts, skipped, details=(), original=""):
    """A later gap can invalidate a reading of the whole image from an earlier position."""
    blocked = blocked_frames({"skipped": skipped})
    optional = optional_charts(parts, skipped, details)
    for part in parts:
        if not part["visual"] or frame_key(part) not in blocked:
            continue
        if frame_key(part) not in optional:
            part["summary"] = ""
            part["uncertain"] = ""
        part.pop("observations", None)
        part.pop("observationModel", None)
        if "proofs" in part:
            # A separately reopened passage can stand alone even if a sibling crop cannot be used.
            count = part.get("literalCount", 0)
            for proof in part["proofs"]:
                if proof["kind"] == "observation" or (proof["kind"] == "fact" and not proof.get("manual")
                        and (proof["index"] >= count or not 0 <= proof["evidence"] < count)):
                    proof["withheld"] = True
            project_facts(part, original, part.get("deferred", {}))
            continue
        part.pop("deferred", None)
        part["pending"] = []
        # Keep literal passages and human decisions. An automatic claim could
        # have used pixels from the excluded part of the page.
        automatic = set(part.pop("automatic", ()))
        if automatic:
            for key in ("facts", "approved"):
                part[key] = [fact for fact in part[key] if fact not in automatic]


def _defer_conflicts(parts: list[dict], omitted) -> None:
    """A reading confirmed on one page may contradict another page in this original."""
    automatic = {fact for part in parts for fact in part.get("automatic", ())}
    if not automatic:
        return
    sources = (text for part in parts for text in (part["text"], *part.get("approved", ()), *part.get("_counter", ())))
    conflicts = evidence_review.conflicts(chain(sources, omitted), automatic)
    for part in parts:
        disputed = [fact for fact in part.get("automatic", ()) if fact in conflicts]
        if not disputed:
            continue
        for field in ("automatic", "approved", "facts"):
            part[field] = [fact for fact in part[field] if fact not in disputed]
        part["pending"].extend(disputed)
        for proof in part.get("proofs", ()):
            if (proof["kind"] == "fact" and not proof.get("manual")
                    and part["candidates"][proof["index"]] in disputed):
                proof["withheld"] = True
        part.setdefault("deferred", {}).update(dict.fromkeys(disputed, "与同一原件中其他片段的证据冲突"))


def initial(item: dict, cancelled) -> dict:
    """Validate all originals, but publish no evidence until the model has supplied a summary."""
    visual = False
    for fragment in iter_fragments(item["name"], item["data"], item["related"], cancelled=cancelled,
                                   manual=True, frames=item.get("_frames")):
        visual |= fragment["image"] is not None
    return {"fragments": [], "overview": "", "state": "pending", "model": "", "hasVisual": visual}


def _table(name: str) -> bool:
    return name.lower().endswith((".csv", ".xlsx", ".docx", ".pptx")) and not name.startswith("https://")


def _processor(name: str, model: str) -> str:
    if _table(name):
        return sha256((TABLE_READER + ":" + model).encode()).hexdigest()
    return model


def _policy(entry, identities):
    model = identities["visual" if entry.get("hasVisual") else "text"]
    return _processor(entry["name"], model or identities["text"])


def _up_to_date(item, processors, execution):
    """A ready copy survives a level change. An incomplete copy belongs to just one run policy."""
    mode = "visual" if item.get("hasVisual") else "text"
    if item.get("state") == "skipped":
        return True
    if item.get("state") == "ready":
        # 0.20 additionally hashed table reader versions into the effort-bound model.
        return any(item.get("model") == ids[mode] and item.get("processor") == _policy(item, ids)
                   for ids in processors)
    return (item.get("state") == "partial" and not item.get("model") and not execution[mode]
            and item.get("executionProcessor", item.get("processor")) == _policy(item, execution))


def _resume(item, checkpoint, execution, cancelled, previous, identities, retained=None):
    """Keep the source decisions separate from the current model's generated content."""
    binding = _binding(item)
    if not checkpoint or checkpoint.get("binding") != binding:
        checkpoint = {}

    def signature(layout, processors):
        return _policy({"name": item["name"], "hasVisual": any(p["visual"] for p in layout)}, processors)

    prior = checkpoint.get("layout")
    # Only in-flight Markdown drafts need a new extraction. Do not invalidate a published copy.
    reader = {"markdownReader": 2} if markdown_history.applicable(item) else {}
    projector = bool(execution.get("visual"))
    synthesizing = "_synthesis" in checkpoint
    if synthesizing and item.get("digest") and sha256(item["data"]).hexdigest() != item["digest"]:
        raise ValueError("待综合的原件已变化，无法沿用已核准的内容")
    ready = False
    reusable = None
    if (prior and checkpoint.get("skipLayout") and reader.items() <= checkpoint.items()
            and (checkpoint.get("projector") == projector or not any(p["visual"] for p in prior))):
        current = signature(prior, execution)
        same_reader = checkpoint.get("_reader") == signature(prior, identities)
        ready = synthesizing and same_reader and progress.valid_synthesis(checkpoint, checkpoint["skipLayout"])
        if checkpoint.get("processor") == current and (not synthesizing or ready):
            reusable = checkpoint
        complete = checkpoint["fragments"]
        # A gap being held for the next round is not a new page in flight.
        visited = len(complete) + sum(len(checkpoint.get(k, ())) for k in ("empty", "missing", "unavailable"))
        if (not synthesizing and same_reader and visited < len(prior)
                and progress.review_started([*complete, checkpoint.get("verifying", {})])):
            reusable = {**checkpoint, "processor": current}
    sealed = isinstance(retained, knowledge_retained.PhysicalLimits)
    if reusable is not None:
        if not sealed or retained.bind(dict(item, skipLayout=checkpoint["skipLayout"], fragments=prior,
                                            skipDetails=[]), checkpoint=True):
            return reusable

    # Only the private checkpoint keeps the omitted text, for conflict checks. After
    # a cutover, recover it from the original without rendering or inferring again.
    layout = list(iter_fragments(item["name"], item["data"], item["related"], outline=True, outline_text=True,
                                 cancelled=cancelled, manual=True, frames=item.get("_frames")))
    digest = item.get("digest") or sha256(item["data"]).hexdigest()
    assets = [{"name": k, "digest": sha256(v).hexdigest()} for k, v in item["related"].items()]
    layout_id = knowledge_projection.layout_id(digest, assets, layout, item.get("_frames"))
    if sealed:
        retained.bind(dict(item, relatedDigests=assets, skipLayout=layout_id, fragments=layout, skipDetails=[]))
    text = {part["location"]: part.pop("text") for part in layout}
    if reusable is not None:
        if layout != prior or layout_id != checkpoint["skipLayout"]:
            raise ValueError("原件布局已变化，请核对后重新理解")
        return reusable
    if ready and layout == prior and layout_id == checkpoint["skipLayout"]:
        return {**checkpoint, "processor": signature(layout, execution)}
    result = {**reader, "fragments": [], "processor": signature(layout, execution), "binding": binding, "layout": layout,
              "_reader": signature(layout, identities), "skipLayout": layout_id, "projector": projector,
              "empty": {}, "unavailable": {}, "attempts": {}, "reasons": {}}

    source = checkpoint or previous or {}
    if (source.get("textOnly") or source.get("imageAttempts")) and source.get("skipLayout", layout_id) != layout_id:
        raise ValueError("原件布局已变化，请核对后重新理解")
    knowledge_projection.restore(result, source, text)
    unsupported = set()
    if prior:
        # A change mid-round must not spend a second attempt on an unresolved position.
        if prior != layout or checkpoint.get("skipLayout", layout_id) != layout_id:
            raise ValueError("原件布局已变化，请核对后重新理解")
        result.update(round=checkpoint.get("round"), missing=checkpoint.get("missing", {}).copy(),
                      _readings=checkpoint.get("_readings", {}).copy())
        labels = checkpoint["empty"]
        details = checkpoint.get("reasons", {})
        counts = checkpoint.get("attempts", {})
        complete = {p["location"] for p in checkpoint["fragments"]}
        result["attempts"].update({k: v for k, v in counts.items()
                                   if k not in complete and k not in labels and k not in checkpoint["unavailable"]})
        labels = list(labels) + list(checkpoint["unavailable"])
        details = {**details, **dict.fromkeys(checkpoint["unavailable"], "unsupported")}
        if result["missing"].keys() - result["attempts"].keys():
            raise ValueError("旧处理断点缺少位置实次，请核对后重新理解")
    else:
        # A completed private draft may be reopened before activation. Once published,
        # the pair itself owns the decisions, including in a restored historical version.
        if (not source.get("skipped") or source.get("digest", digest) != digest
                or source.get("relatedDigests", assets) != assets):
            return result
        if source.get("skipLayout", layout_id) != layout_id:
            raise ValueError("原件布局已变化，请核对后重新理解")
        labels = source["skipped"]
        # A legacy partial copy without a projector could not have sent a textless frame.
        if source.get("state") == "partial" and not source.get("model"):
            unsupported = {p["location"] for p in layout if p["visual"] and not text[p["location"]].strip()}
        details = {d["location"]: d["reason"] for d in source.get("skipDetails", ())}
        counts = {d["location"]: d["attempts"] for d in source.get("skipDetails", ())}

    for label in labels:
        if label not in text:
            raise ValueError("已跳过的位置不再对应原件，请核对后重新理解")
        reason = details.get(label)
        if reason == "unsupported":
            if not counts.get(label) or label in result["textOnly"] or label in result["imageAttempts"]:
                continue
            # An older reader did not distinguish missing pixels from excluded text.
            # Leave only this ambiguous position out until an explicit new reading.
        elif reason == "detail" or not reason and label in unsupported:
            continue
        result["empty"][label] = text[label]
        if reason:
            result["reasons"][label] = reason
            result["attempts"][label] = counts[label]
    # A chart with its optional crop is one inseparable model input, also in older drafts.
    for first, second in zip(layout, layout[1:]):
        if not chart_pair(first, second):
            continue
        pair = first["location"], second["location"]
        if any(result["reasons"].get(k) == "unsupported" for k in pair):
            # One ambiguous legacy position cannot authorize just half of a chart.
            for k in pair:
                result["empty"][k] = text[k]
        elif first["location"] not in result["empty"]:
            result["empty"].pop(second["location"], None)
    return result


def _reconcile_positions(item, draft, gaps, execution, cancelled, identities):
    """An ordinary retry may target an older draft of the same published pair."""
    if not draft or draft.get("binding") != _binding(item):
        return {**gaps, "binding": _binding(item)} if gaps else draft
    current = knowledge_projection.deferred_positions(draft)
    if current == (gaps or {}) or current is None:
        return draft
    seed = {"binding": _binding(item), "skipLayout": draft["skipLayout"], **(gaps or {})}
    if seed["skipLayout"] != draft["skipLayout"]:
        raise ValueError("原件布局已变化，请核对后重新理解")
    seed["_holds"] = review_safety.pack(review_safety.restrictions(draft))
    if not gaps or not draft.get("layout"):
        return seed
    blocked = set(gaps["skipped"])
    finished = knowledge_projection.read_locations(draft)
    if finished & blocked or not set(current.get("skipped", ())) <= blocked:
        # The draft itself is stale. Keep holds without reusing superseded results.
        return seed
    # Recover unvisited text from the bound original for conflict checks,
    # without repeating completed work or erasing the in-flight round.
    restored = _resume(item, seed, execution, cancelled, None, identities)
    if restored["layout"] != draft["layout"] or restored["skipLayout"] != draft["skipLayout"]:
        raise ValueError("原件布局已变化，请核对后重新理解")
    for label in restored["empty"]:
        draft["unavailable"].pop(label, None)
    for label in list(draft.get("missing", {})):
        if restored["reasons"].get(label) == "missing":
            restored["empty"].pop(label)
            restored["reasons"].pop(label)
        else:
            draft["missing"].pop(label)
    for field in ("empty", "attempts", "reasons", "textOnly", "imageAttempts"):
        draft[field] = restored[field]
    return draft


def _remaining(layout, checkpoint, attempt):
    """A pause resumes this round. Only a new round can reopen its unresolved positions."""
    # A reopened draft can contain exhausted gaps from an earlier pass. They
    # still veto a whole-original empty verdict. Preserve the counts separately
    # from the text used for checking conflicting claims.
    counts = checkpoint["attempts"]
    missing = checkpoint.setdefault("missing", {})
    for label in list(checkpoint["empty"]):
        if checkpoint["reasons"].get(label) == "missing":
            text = checkpoint["empty"].pop(label)
            if counts[label] >= MAX_ATTEMPTS:
                missing[label] = text
            del checkpoint["reasons"][label]
    if checkpoint.get("round") != attempt:
        checkpoint.update(round=attempt, missing={k: v for k, v in missing.items()
                                                  if counts.get(k, 0) >= MAX_ATTEMPTS})
    done = [part["location"] for part in checkpoint["fragments"]]
    for field in ("empty", "missing", "unavailable"):
        done.extend(checkpoint[field])
    positions = {part["location"]: i for i, part in enumerate(layout)}
    skip = set(done)
    if len(positions) != len(layout) or len(skip) != len(done) or not skip <= positions.keys():
        raise ValueError("片段位置已变化，无法沿用旧的处理进度")
    for first, second in zip(layout, layout[1:]):
        if chart_pair(first, second) and (first["location"] in skip) != (second["location"] in skip):
            raise ValueError("图表与局部片段的进度不一致")
    return positions, skip


def _column_reader(item, checkpoint, previous, replacement):
    """Do not reinterpret a legacy decision against a different set of row numbers."""
    if not item["name"].lower().endswith(".xlsx"):
        return False
    if checkpoint and checkpoint.get("binding") == _binding(item):
        if "columnReader" in checkpoint:
            return checkpoint["columnReader"]
        if checkpoint.get("verifying") or checkpoint.get("fragments"):
            return False
    for source in (previous, replacement):
        if not source or source.get("columnReader") or source.get("digest") != item.get("digest"):
            continue
        if (source.get("reviewVetoes") or source.get("reviewPositions")
                or any(p.get("rejected") or p.get("approved") or any(d.get("manual") for d in p.get("proofs", ()))
                       for p in source.get("fragments", ()))):
            return False
    return True


async def interpret(item, previous, checkpoint, identities, generate, save, cancelled, *, reload=None, pool=None,
                    execution=None, attempt=1, reprocess=False, retained=None, replacement=None, capture=None):
    """Advance by physical source position, independently of the number of accepted fragments."""
    source = item["name"], item["data"], item["related"]
    cpu = partial(_cpu, pool)
    execution = execution or identities
    resumed = await cpu(_resume, item, checkpoint, execution, cancelled, None if reprocess else previous, identities,
                        retained)
    column_reader = _column_reader(item, checkpoint, previous, replacement)
    if item["name"].lower().endswith(".xlsx"):
        resumed["columnReader"] = column_reader
    text_only = resumed.setdefault("textOnly", {})
    image_attempts = resumed.setdefault("imageAttempts", {})
    # A new model or a fresh retry budget discards generated evidence, never a
    # restriction bound to these exact bytes, ordered attachments and positions.
    bound = [source for source in (checkpoint, previous, replacement) if source
             and source.get("binding", resumed["binding"]) == resumed["binding"]]
    other = await cpu(markdown_history.restrictions, item, resumed["skipLayout"], item["data"], bound, retained)
    saved = knowledge_retained.evidence(retained, resumed["skipLayout"], resumed["layout"])
    denied = review_safety.restrictions(*(p for p in bound if p.get("skipLayout") == resumed["skipLayout"]), saved, other)
    if denied:
        resumed["_holds"] = review_safety.pack(denied)
    if previous is None and resumed is not checkpoint:
        await cpu(save, resumed)
    checkpoint = resumed
    layout = checkpoint["layout"]
    visual = any(p["visual"] for p in layout)
    model = identities["visual" if visual else "text"]
    if previous is None and not model:
        raise ValueError("对应的模型能力暂不可用，已保留旧资料")
    positions, skip = _remaining(layout, checkpoint, attempt)
    parts = checkpoint["fragments"]
    prior = {}
    markdown_prior = knowledge_decisions.markdown_source(item, previous or replacement)
    if previous and previous.get("skipLayout", resumed["skipLayout"]) == resumed["skipLayout"]:
        prior = {part["location"]: part for part in previous["fragments"]}
    # Never pass a whole-frame description to a neighbour before all its views are accepted.
    frames = defaultdict(set)
    for descriptor in layout:
        frames[frame_key(descriptor)].add(descriptor["location"])
    attempts = checkpoint["attempts"]
    reasons = checkpoint["reasons"]
    remaining = iter(location for location in positions if location not in skip)
    checks = None
    streams = ExitStack()
    try:
        pages = None
        for location in remaining:
            i = positions[location]
            if pages is None:
                pages = await cpu(iter_fragments, *source, completed=i, resume_at=location, skip=skip,
                                  cancelled=cancelled, product_columns=column_reader,
                                  manual=True, frames=item.get("_frames"))
                streams.enter_context(closing(pages))
            fragment = await cpu(next, pages, None)
            if not fragment or fragment["location"] != location:
                raise ValueError("片段位置与原件不符")
            if (layout[i]["visual"], layout[i]["records"]) != (bool(fragment["image"]), bool(fragment["records"])):
                raise ValueError("片段角色与原件不符")
            group = [fragment]
            if i + 1 < len(layout) and chart_pair(fragment, layout[i + 1]):
                detail = await cpu(next, pages, None)
                if not chart_pair(fragment, detail) or detail["location"] != next(remaining, None):
                    raise ValueError("缺少同一图表的局部片段")
                group.append(detail)
            if not model and (location in text_only or image_attempts.get(location) or not fragment["text"].strip()):
                checkpoint["unavailable"].update((p["location"], p["text"]) for p in group)
                await cpu(save, checkpoint)
                continue
            verifying = "verifying" in checkpoint
            if verifying:
                results = [checkpoint.pop("verifying"), *checkpoint.pop("_paired", ())]
                if results[0]["location"] != location:
                    raise ValueError("复核位置与原件不符")
            else:
                accepted = {p["location"] for p in parts}
                prior_parts = [p for p in parts if positions[p["location"]] < i and frame_key(p) not in denied
                               and frames[frame_key(p)] <= accepted]
                context = "\n".join(p["summary"] for p in (prior_parts[:1] + prior_parts[-1:]
                                                          if len(prior_parts) > 1 else prior_parts))
                try:
                    if location in text_only and len(group) != 1:
                        raise ValueError("待补画面不能拆分成对图表")
                    sent = [knowledge_projection.pixels(fragment)] if location in text_only else group
                    position = contracts.Position("knowledge", checkpoint["skipLayout"], i, item.get("id", ""))
                    results = await analysis.read(position, sent, bool(model), generate, checkpoint,
                                                  partial(cpu, save, checkpoint), context=context)
                except (EmptyMaterial, MissingSummary) as exc:
                    if isinstance(exc, MissingSummary) and exc.blocked:
                        denied[frame_key(fragment)] = "blocked"
                        checkpoint["_holds"] = review_safety.pack(denied)
                        if capture:
                            capture.observe(fragment, "blocked")
                    field = "empty" if isinstance(exc, EmptyMaterial) else "missing"
                    if not model and fragment["image"] and field == "empty":
                        field = "unavailable"  # Only the text was read. The pixels are still unknown.
                    for page, original_page in zip(sent, group, strict=True):
                        label = page["location"]
                        checkpoint[field][label] = original_page["text"]
                        count = attempts.get(label, 0)
                        if model and page["image"]:
                            count = image_attempts.get(label, count)
                        attempts[label] = count + 1
                        if field == "unavailable":
                            text_only[label] = attempts.pop(label)
                        if field == "missing" and page["image"] and attempts[label] < MAX_ATTEMPTS:
                            # An unanswered text request did not send the page image.
                            image_attempts[label] = attempts[label] if model else 0
                        else:
                            image_attempts.pop(label, None)
                        if field == "empty":
                            reasons[label] = "empty"
                    await cpu(save, checkpoint)
                    continue
            if len(results) > 1:
                # A chart and its crop share a frame, including a resumed paired result.
                denied = review_safety.frames(results, denied)
            for offset, (part, source_part) in enumerate(zip(results, group)):
                if capture:
                    capture.observe(source_part, part.get("safety"))
                review_safety.inherit(part, denied)
                attempts.pop(part["location"], None)
                image_attempts.pop(part["location"], None)
                if part["location"] in text_only:
                    digest = sha256(fragment["image"]).hexdigest()
                    if part.setdefault("pixelDigest", digest) != digest:
                        raise ValueError("待补画面与已读画面不符")
                if not verifying or offset:
                    view = knowledge_projection.pixels(source_part) if part["location"] in text_only else source_part
                    analysis.propose(part, view)
                    if item.get("id"):
                        part["owner"] = item["id"]
                    previous_part = prior.get(part["location"])
                    if view.get("markdownRows") and previous_part and not any(previous_part.get("rows", ())):
                        previous_part = markdown.previous_passages(previous_part, checkpoint["skipLayout"], part,
                                                                  positional=bool(markdown_prior))
                    if fragment["records"]:
                        part["chart"] = True
                        part["pending"] = []
                    _prepare(part, previous_part, checkpoint["skipLayout"])
                if review_safety.held(part):
                    part.pop("_review", None)
                    project_facts(part, checkpoint["skipLayout"], dict.fromkeys(part["pending"], review_safety.REASON))
                elif part["pending"] or part.get("_observations") or part["records"]:
                    checkpoint["verifying"] = part
                    if len(results) > 1 and not offset:
                        checkpoint["_paired"] = results[1:]
                    await cpu(save, checkpoint)
                    if checks is None:
                        original = await cpu(reload) if reload else item
                        if (original["data"] != item["data"] or original["related"] != item["related"]
                                or original.get("frameSet") != item.get("frameSet")):
                            raise StaleRevision("复核原件已变化")
                        reread = await cpu(iter_fragments, original["name"], original["data"], original["related"],
                                           completed=i, resume_at=location, skip=skip, cancelled=cancelled,
                                           product_columns=column_reader, manual=True, frames=original.get("_frames"))
                        checks = streams.enter_context(closing(reread))
                    evidence = await cpu(next, (page for page in checks if page["location"] == location), None)
                    if location in text_only:
                        evidence = knowledge_projection.pixels(evidence)
                        if sha256(evidence["image"]).hexdigest() != part["pixelDigest"]:
                            raise ValueError("待复核的画面与已读画面不符")
                    async def save_review(updated):
                        checkpoint["verifying"] = updated
                        if capture:
                            capture.observe(source_part, updated.get("safety"))
                        await cpu(save, checkpoint)

                    await _verify(part, evidence, model, generate, checkpoint["skipLayout"], save_review)
                    if capture:
                        capture.observe(source_part, part.get("safety"))
                    review_safety.inherit(part, denied)
                    checkpoint.pop("verifying")
                    checkpoint.pop("_paired", None)
                part.pop("_scene", None)
                part.pop("_disputed", None)
                parts.append(part)
            if len(group) > len(results):
                # Commit the optional crop's absence atomically with the verified overview.
                label = group[1]["location"]
                image_attempts.pop(label, None)
                checkpoint["empty"][label] = group[1]["text"]
                reasons[label] = "detail"
                attempts[label] = attempts.get(label, 0) + 1
            parts.sort(key=lambda part: positions[part["location"]])
            await cpu(save, checkpoint)
    finally:
        await cpu(streams.close)
    if cancelled():
        raise CancelledError
    missing = checkpoint["missing"]
    for label in missing:
        count = attempts[label]
        if count < MAX_ATTEMPTS:
            raise MissingSummary(label, attempts=count)
    if missing and not parts:
        raise MissingSummary(next(iter(missing)), attempts=MAX_ATTEMPTS)
    omitted = {**checkpoint["empty"], **missing, **checkpoint["unavailable"]}
    skipped = [location for location in positions if location in omitted]
    reasons.update(dict.fromkeys(missing, "missing"))
    reasons.update(dict.fromkeys(checkpoint["unavailable"], "unsupported"))
    details = [{"location": label, "reason": reasons[label], "attempts": attempts.get(label, text_only.get(label, 0))}
               for label in skipped if label in reasons and (label in attempts or reasons[label] == "unsupported")]
    for detail in details:
        review_safety.inherit(detail, denied)
    if not parts:
        if checkpoint["unavailable"]:
            raise ValueError("原件需要视觉投影，当前模型无法读取")
        raise EmptyMaterial(skipped=skipped, has_visual=visual, skip_details=details,
                            skip_layout=checkpoint["skipLayout"] if denied else "")
    # A skipped passage may veto a conflicting claim. Its text never leaves the private checkpoint.
    if skipped:
        _exclude_frame_readings(parts, skipped, details, checkpoint["skipLayout"])
    await cpu(_defer_conflicts, parts, omitted.values())
    for part in parts:
        part.pop("_counter", None)
    if skipped:
        require_evidence(parts, details)
    review_safety.apply(parts, manual=True, denied=denied)
    if markdown_prior:
        await cpu(knowledge_decisions.reread_markdown, item, markdown_prior, checkpoint["skipLayout"], parts)
    if previous is None and item.get("expected"):
        _check_replacement(parts)
    safe = [p for p in parts if p["summary"] and not review_safety.held(p)]
    if len(safe) <= 1 or len(safe) == 2 and chart_pair(*safe):
        overview = "\n".join(p["summary"] for p in safe)
    else:
        checkpoint["_synthesis"] = await cpu(progress.synthesis_key, checkpoint)
        await cpu(save, checkpoint)
        overview = await generate(contracts.request("synthesize", understand.synthesize, fragments=safe))
    return {"fragments": parts, "processor": checkpoint["processor"], "binding": _binding(item),
            "model": model, "state": "ready" if model else "partial", "skipped": skipped,
            "hasVisual": visual, "overview": overview, "skipDetails": details,
            **({"columnReader": True} if column_reader else {}),
            "skipLayout": checkpoint["skipLayout"], **({"textOnly": text_only} if text_only else {}),
            **({"imageAttempts": image_attempts} if image_attempts else {})}


class KnowledgeWorker:
    def __init__(self, vision):
        self.vision = vision
        self.scheduler = vision.scheduler
        self.repository = vision.repository
        self.queue = self.scheduler.intake
        self.checked = None
        self.retry_at = 0.0
        self._cooling: dict[str, float] = {}
        self._batch_view = None
        self._unrecorded: dict[str, tuple[dict, list]] = {}

    def _check(self, job):
        writes = self.vision.writes
        return (self.queue.cancelled(job) or not self.scheduler.available or self.vision._stop.is_set()
                or writes.draining or writes.closed)

    def _schedule_missing(self, revision):
        identities = self.vision.identities
        if not identities:
            return
        execution = self.vision.execution or identities
        target_scan = revision, execution["text"], execution["visual"]
        if self.checked == target_scan or not self.vision.current():
            return
        entries = store.list_entries(self.repository)
        policies = {item["id"]: _policy(item, execution) for item in entries}
        queued = self.queue.active_ids(entries, policies)
        processors = compatible(identities, self.vision.levels)
        groups = defaultdict(list)
        for item in entries:
            if item["restriction"] or item["id"] in queued:
                continue
            if not _up_to_date(item, processors, execution):
                groups[item["dataset"]].append(item["id"])
        for group in groups.values():
            for batch in store.batches(self.repository, group, revision):
                self.queue.enqueue(batch, revision)
        self.checked = target_scan

    def _current(self, item):
        existing = store.entry(self.repository, item["id"])
        if existing["restriction"] or existing["stamp"] != item["expectedStamp"]:
            raise StaleRevision("已跳过变化、撤下或重新审核的条目")
        return existing

    def _approval(self, job):
        if len(job["items"]) != 1 or job.get("batchId"):
            raise ValueError("每次只能核准一条录入资料")
        current = self._current(job["items"][0])
        if current["revision"] != job["baseRevision"]:
            raise StaleRevision("当前资料版本已变化，请刷新后重新确认")
        key = single_approval(self.repository, current, job.get("fragment"), job.get("kind"), job.get("fact"))
        return current, key

    @staticmethod
    def _refresh(job, previous):
        return (job["action"] == "enrich" and not job.get("batchId") and not job.get("retryReading")
                and not job.get("replacement") and previous["state"] == "ready")

    def _already_serving(self, previous, identities, draft, history):
        """A queued refresh can outlive the model change that requested it."""
        processors = compatible(identities, self.vision.levels)
        if not _up_to_date(previous, processors, self.vision.execution or identities):
            return False
        limits = knowledge_retained.read(self.queue, previous, history)
        if isinstance(limits, knowledge_retained.PhysicalLimits):
            limits.bind(previous, knowledge_decisions.PublishedSafety(self.repository.path).load_original)
        return knowledge_retained.covered(previous, draft, limits)

    def _replacement(self, item):
        revision = store.rebase(self.repository, item, replacement=True)
        if item["expected"] == item["digest"]:
            current = store.entry(self.repository, item["id"], revision=revision)
            if knowledge_retained.same(item, current):
                return current
        return None

    async def _process(self, probe, job, index, identities, pool, history):
        from .knowledge_summary import attempt

        action = job["action"]
        item = job["items"][index]
        cancelled = partial(self._check, job)
        cpu = partial(_cpu, pool)
        if cancelled():
            raise CancelledError
        revision = (await cpu(self.repository.head)).revision if identities else None
        if revision is not None and getattr(history, "revision", revision) != revision:
            raise _Pause
        refresh = False

        def positions(draft):
            # A lease can be superseded by a review before the job reaches its merge.
            if refresh and draft.get("skipLayout") and draft.get("binding") == _binding(item):
                return knowledge_projection.deferred_positions(draft)

        def check_current():
            if revision is not None:
                progress.require_current(self.vision)
                if self.repository.head().revision != revision:
                    raise _Pause

        if action == "import" and not item["expected"]:
            loaded = await cpu(self.queue.load, job, index)
            await cpu(knowledge_frames.prepare, self.queue, job, index, loaded, cancelled)
            result = await cpu(initial, loaded, cancelled)
        elif action == "approve":
            await cpu(self._approval, job)
            result = {"state": "ready"}
        elif action in ("reject", "revoke"):
            result = await cpu(self._current, item)
            review(result, job)
        else:
            # A confirmed replacement may lift the withdrawal, never grant an
            # old approval or bypass a frame denial. Do not resume its old text.
            previous = None if action == "import" else await cpu(self._current, item)
            replacement = await cpu(self._replacement, item) if action == "import" else None
            execution = self.vision.execution or identities
            job["attemptPolicy"] = _policy(previous or item, execution)
            item = await cpu(self.queue.load, job, index)
            await cpu(knowledge_frames.prepare, self.queue, job, index, item, cancelled)
            capture = await cpu(knowledge_retained.Capture, previous or replacement, item)
            checkpoint = await cpu(self.queue.read, job, index)
            refresh = self._refresh(job, previous)
            if refresh and await cpu(self._already_serving, previous, identities, checkpoint, history):
                # Keep unfinished work in place in case the model changes again before commit.
                def keep():
                    check_current()
                    saved = dict(checkpoint or {})
                    saved.setdefault("state", "current")
                    self.queue.save(job, index, saved, complete="已有有效理解，等待合并核对")

                await cpu(keep)
                return
            if checkpoint and checkpoint.get("state") == "current":
                checkpoint.pop("state")
            if refresh:
                gaps = await cpu(self.queue.positions, item)
                checkpoint = await cpu(_reconcile_positions, item, checkpoint, gaps, execution, cancelled, identities)
            retained = await cpu(knowledge_retained.read, self.queue, previous or item, history)
            if checkpoint and checkpoint.get("state") in ("ready", "partial") and checkpoint.get("skipped"):
                # Reopened pre-upgrade drafts can have passed the old, pre-isolation length test.
                require_evidence(checkpoint["fragments"], checkpoint.get("skipDetails", ()))
            if previous is None and checkpoint and checkpoint.get("layout"):
                visual = any(fragment["visual"] for fragment in checkpoint["layout"])
                job["attemptPolicy"] = _policy({**item, "hasVisual": visual}, execution)

            def save(value):
                check_current()
                # The replacement's actual model is known only after its outline.
                job["attemptPolicy"] = value["processor"]
                self.queue.save(job, index, value, holds=capture.flush(self.repository, value["skipLayout"]),
                                positions=positions(value))

            async def generate(request):
                if cancelled():
                    raise CancelledError
                if (await cpu(self.repository.head)).revision != revision:
                    raise _Pause
                return await progress.dispatch(self.vision, probe, request, cancelled)

            contracts.configure(generate, self.vision)
            try:
                result = await interpret(item, previous, checkpoint, identities, generate, save, cancelled,
                                         reload=partial(self.queue.load, job, index), pool=pool, execution=execution,
                                         attempt=attempt(job, job["items"][index]), retained=retained,
                                         replacement=replacement, capture=capture,
                                         reprocess=action == "reprocess" or job.get("retryReading", False))
            except EmptyMaterial as exc:
                visual = exc.has_visual
                # Only a previously issued pending original can acquire a skipped edition.
                state = "empty" if previous and previous.get("state") == "pending" else "retained"
                descriptor = {"name": item["name"], "hasVisual": visual}
                result = {"state": state, "fragments": [], "skipped": exc.skipped, "overview": "",
                          "skipDetails": exc.skip_details,
                          **({"skipLayout": exc.skip_layout} if exc.skip_layout else {}),
                          "hasVisual": visual, "model": "", "binding": _binding(item),
                          "processor": _policy(descriptor, identities),
                          "executionProcessor": _policy(descriptor, execution), "reasoningEffort": self.vision.level}
        if cancelled():
            raise CancelledError
        message = "原件已暂存" if result["state"] == "pending" else "已处理，等待合并发布"

        def finish():
            check_current()
            self.queue.save(job, index, result, complete=message, positions=positions(result))

        await cpu(finish)

    def _record_failures(self):
        # A failed write keeps this and all later claims pending. Never repeat a
        # successful sibling's charge or call the model before the write retries.
        for uid in tuple(self._unrecorded):
            delay = self.queue.failures(*self._unrecorded[uid])
            del self._unrecorded[uid]
            if delay:
                self._cooling[uid] = time.monotonic() + delay
                self.retry_at = max(self.retry_at, self._cooling[uid])

    @staticmethod
    def _error(job, index, exc):
        if isinstance(exc, MissingSummary):
            return index, exc, ""
        message = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        policy = "" if isinstance(exc, (StaleRevision, _IncompleteReplacement)) else job.get("attemptPolicy", "")
        return index, message or "模型处理失败，请重试", policy

    async def _wave(self, probe, job):
        identities = None
        if job["action"] in ("enrich", "reprocess") or job.get("replacement"):
            # A withdrawal can invalidate work while the model is offline. Retire
            # that hole immediately instead of waiting indefinitely for a slot.
            if job.get("replacement") or self.repository.head().revision != job["baseRevision"]:
                first = job["items"][job["done"]]
                try:
                    if job.get("replacement"):
                        store.rebase(self.repository, first, replacement=True)
                    else:
                        self._current(first)
                except StaleRevision:
                    if job["action"] != "enrich":
                        raise
                    self.queue.save(job, job["done"], {"state": "skipped"}, complete="跳过已变更的条目")
                    return
            if not self.vision._allowed() or not await probe.ready(self.scheduler.settings()["idleSeconds"]):
                raise _Pause
            identities = dict(await self.vision.prepare(probe))
        width = getattr(self.vision, "parallelism", 1)

        if not width:
            if identities is not None:
                raise _Pause
            # Local staging and safety decisions do not require a model slot.
            width = 1
        elif job["action"] == "enrich" and not job.get("retryReading") and not job.get("replacement"):
            # A full first wave can earn another lane. Re-read its width before
            # preparing the next one instead of stranding a second short wave.
            # Keep the larger window for independent uploads and at the cap.
            if len(job["items"]) - len(job["ready"]) < width or width >= self.vision.capacity.limit:
                width = preparation_width(width)

        async def read(owner, index, history):
            # An attempt belongs to this original, never the current position of another task.
            attempt = owner.copy()
            try:
                await self._process(probe, attempt, index, identities, pool, history)
            except _Pause as exc:
                # An unsent item can lose its allowance while a sibling is
                # generating or saving its checkpoint. Drain both before yielding.
                if self._check(owner):
                    raise
                return exc
            except _FAILURES as exc:
                if self._check(owner):
                    raise CancelledError from exc
                if isinstance(exc, StaleRevision) and owner["action"] == "enrich":
                    await _cpu(pool, self.queue.save, owner, index, {"state": "skipped"}, complete="跳过已变更的条目")
                else:
                    return self._error(attempt, index, exc)

        async def process(owner, indices):
            # Distinct uploads can span revisions. Recheck each batch's history
            # against today's catalogue before letting it join the dispatcher.
            try:
                history = {}
                if identities:
                    history = await _cpu(pool, knowledge_retained.history, self.repository,
                                         [owner["items"][i]["id"] for i in indices])
                    if owner is not job and owner.get("batchId") and history.revision != owner["baseRevision"]:
                        await _cpu(pool, knowledge_undo.check_history, self.queue, owner, history.revision)
            except _FAILURES as exc:
                if not self._check(owner):
                    self._unrecorded[owner["id"]] = owner, [self._error(owner, indices[0], exc)]
                return
            tasks = producer_tasks(read(owner, i, history) for i in indices)
            try:
                outcomes = await asyncio.gather(*tasks)
                return next((r for r in outcomes if isinstance(r, _Pause)), None)
            except (_Pause, CancelledError) as exc:
                # Pausing one job leaves independent uploads free to finish.
                return exc
            finally:
                for task in tasks:
                    if not task.done() and not task.cancelling():
                        task.cancel()
                outcomes = await asyncio.gather(*tasks, return_exceptions=True)
                if errors := [outcome for outcome in outcomes if isinstance(outcome, tuple)]:
                    self._unrecorded[owner["id"]] = owner, errors
                for outcome in outcomes:
                    if isinstance(outcome, _Unreleased):
                        raise outcome

        # One decoder thread per wave gives every Qt iterator a stable owner.
        # Only decoded business data crosses back to the inference event loop.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="knowledge-reader") as pool:
            groups = {}
            for owner, index in await _cpu(pool, self.queue.readings, job, width, self._cooling):
                groups.setdefault(owner["id"], (owner, []))[1].append(index)
            tasks = producer_tasks(process(*group) for group in groups.values())
            try:
                interruptions = await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    if not task.done() and not task.cancelling():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                # Splitting a failed claim can change the queue generation.
                # Wait for every participating job before recording failures.
                self._record_failures()
            for interrupted in interruptions:
                if interrupted:
                    raise interrupted

    async def _commit(self, probe, job):
        action = job["action"]
        cancelled = partial(self._check, job)
        if action == "withdraw":
            with self.scheduler.knowledge_work(publish=True):
                item = job["items"][0]
                store.withdraw(self.repository, self.scheduler.publisher, item["id"],
                               store.rebase(self.repository, item), cancelled)
            return True
        if not job.get("batchId") and knowledge_receipt.legacy_published(self.repository, job):
            self.checked = None
            return True
        if action == "approve":
            from . import review_manual

            # A completed checkpoint may have been prepared under weaker rules.
            # Rebuild from the original decision and issue the normal one-use receipt.
            item, key = await asyncio.to_thread(self._approval, job)
            intent = partial(knowledge_receipt.prepare, self.queue, job)
            with self.scheduler.knowledge_work(publish=True):
                if key:
                    review_manual.apply(self.repository, self.scheduler.publisher, version=item["version"],
                                        revision=job["baseRevision"], decisions={key: "accept"},
                                        cancelled=cancelled, intent=intent)
                else:
                    review(item, job)
                    item.update(expected=item["digest"], expectedStamp=item["stamp"], baseRevision=job["baseRevision"])
                    store.publish(self.repository, self.scheduler.publisher, [item], cancelled, intent=intent,
                                  expected_revision=job["baseRevision"])
                knowledge_undo.recover(self.queue)
            return False
        items = []
        identities = None
        stale = set()
        history = (knowledge_retained.history(self.repository, [item["id"] for item in job["items"]])
                   if action in ("enrich", "reprocess") or job.get("replacement") else {})
        for i, entry in enumerate(job["items"]):
            if cancelled():
                raise CancelledError
            result = self.queue.read(job, i)
            if not result or not result.get("state"):
                raise ValueError("处理进度不完整，请重试")
            if action == "import" and entry["expected"] and result["state"] not in ("ready", "retained"):
                raise ValueError("替换资料尚未完成理解，已保留旧资料")
            if action == "enrich":
                if result["state"] == "skipped":
                    continue
                try:
                    previous = self._current(entry)
                except StaleRevision:
                    continue
            elif action == "reprocess":
                previous = self._current(entry)
            if manual_frames.required(entry) and (action in ("enrich", "reprocess") or job.get("replacement")):
                entry = self.queue.bound(job, i)
            source = entry
            # An explicit empty decision is terminal for the bound original. It has
            # no generated evidence to invalidate when the model or level changes.
            if result["state"] in ("empty", "retained"):
                if result.get("binding") != _binding(entry):
                    raise StaleRevision("已跳过的资料已变化")
                if result["state"] == "retained":
                    issued = self._replacement(entry) if action == "import" else self._current(entry)
                    if issued and result.get("skipLayout"):
                        # A pre-upgrade job can already be complete in the private
                        # queue but still awaiting its first cleanup.
                        with self.queue._db() as db:
                            if self.queue._claim(db, job) is None:
                                raise CancelledError
                            knowledge_retained.remember(db, issued, result)
                    continue
                if self._current(entry)["state"] != "pending":
                    raise StaleRevision("只可跳过尚未完成理解的原件")
                result["state"] = "skipped"
            elif action in ("enrich", "reprocess") or job.get("replacement"):
                if identities is None:
                    identities = await self.vision.prepare(probe)
                if action == "enrich" and self._refresh(job, previous):
                    if self._already_serving(previous, identities, result, history):
                        self.checked = None
                        continue
                    if result.get("skipLayout") and not knowledge_projection.reconcile_completed(
                            result, self.queue.positions(entry)):
                        stale.add(entry["id"])
                        continue
                if result["state"] == "current":
                    stale.add(entry["id"])
                    continue
                descriptor = {"name": entry["name"], "hasVisual": result["hasVisual"]}
                policy = _policy(descriptor, self.vision.execution or identities)
                job["attemptPolicy"] = policy
                # A pre-upgrade waiting draft may have closed a late gap too early.
                if (result.get("skipped") and not usable(result["fragments"])
                        or result.get("processor") != policy or result.get("binding") != _binding(entry)
                        or result.get("model") != identities["visual" if result["hasVisual"] else "text"]
                        or any(d["reason"] == "missing" and d["attempts"] < MAX_ATTEMPTS
                               for d in result.get("skipDetails", ()))):
                    stale.add(entry["id"])
                    continue
                if action == "import":
                    _check_replacement(result["fragments"])
                    self._replacement(entry)
                    source = self.queue.load(job, i)
                knowledge_retained.seal(self.queue, source if action == "import" else previous, result, history)
                # Private progress uses the execution fingerprint until every lane has passed this check.
                result.update(processor=_policy(descriptor, identities), executionProcessor=policy,
                              reasoningEffort=self.vision.level)
                if action != "import" and any(part.get("automatic") for part in result["fragments"]):
                    # Check the original bytes again after a restart or a long wait for siblings.
                    self.queue.load(job, i)
            if action == "import" and source is entry:
                source = self.queue.load(job, i)
            items.append({**result, **source})
        if stale:
            self.queue.reopen(job, stale)
            return False

        def stop_publish():
            # Recheck the worker through the reader preload and final cutover.
            # Initial extraction and human decisions do not require a live model.
            return cancelled() or (identities is not None and not self.vision.current())

        with self.scheduler.knowledge_work(publish=True):
            if identities and not self.vision.current():
                raise _Pause
            if job.get("batchId") and items:
                store.publish(self.repository, self.scheduler.publisher, items, stop_publish,
                              intent=partial(knowledge_undo.prepare, self.queue, job))
                # Settling the cutover and queueing pending readings must be one private transaction.
                knowledge_undo.recover(self.queue)
                return False
            if not items:
                if job.get("batchId"):
                    knowledge_undo.check_history(self.queue, job, self.repository.head().revision)
                return True
            outcome = store.publish(self.repository, self.scheduler.publisher, items, stop_publish,
                                    intent=partial(knowledge_receipt.prepare, self.queue, job))
            knowledge_undo.recover(self.queue)
        if action == "import" and (pending := [item["id"] for item in items if item["state"] == "pending"]):
            # Publication is durable. A later idle scan can recover a missed enqueue.
            try:
                self.queue.enqueue(pending, outcome["revision"])
            except (AdminError, OSError, ValueError, sqlite3.Error):
                self.checked = None
                self.scheduler.log.warning("资料已发布，将重新检查待理解的条目")
        # The private intent was settled above. After interruption, the next
        # worker pass finishes it and rediscovers any pending legacy reading.
        return False

    async def step(self, probe, *, defer_inference=False):
        with self.scheduler.knowledge_work():
            if self._unrecorded:
                self._record_failures()
                return True
            if knowledge_undo.recover(self.queue) or knowledge_undo.compensate(self):
                self.checked = None
                return True
            now = time.monotonic()
            if now >= self.retry_at:
                self._cooling.clear()
            else:
                self._cooling = {uid: until for uid, until in self._cooling.items() if until > now}
            job = self.queue.next_job(defer_inference=defer_inference, cooling=self._cooling)
            if not job:
                if not defer_inference:
                    self._schedule_missing(self.repository.head().revision)
                return False
            if job["id"] in self._cooling:
                return False
            try:
                if job.get("batchId"):
                    revision = self.repository.head().revision
                    if revision != job["baseRevision"] and self._batch_view != (job["id"], revision):
                        knowledge_undo.check_history(self.queue, job, revision)
                        self._batch_view = job["id"], revision
                if job["action"] == "withdraw" or job["done"] == len(job["items"]):
                    with self.queue.publishing(job):
                        if await self._commit(probe, job):
                            self.queue.finish(job)
                else:
                    await self._wave(probe, job)
            except (_Pause, _Unreleased, CancelledError):
                raise
            except _FAILURES as exc:
                if self._unrecorded:
                    raise
                if not self._check(job):
                    self._unrecorded[job["id"]] = job, [self._error(job, job["done"], exc)]
                    self._record_failures()
            return True
