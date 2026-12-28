"""Advance one source position from preliminary assessment through a complete interpretation."""

from __future__ import annotations

from .. import knowledge_understand as understand
from ..summary_policy import EmptyMaterial, MissingSummary
from . import assessment, progress
from .contracts import effort, request
from .readers import channels, pixels


async def _interpret(generate, purpose, reason, views, context, pixels_only, location):
    first = views[0]
    pair = len(views) == 2
    if pair:
        options = {"pixels_only": True} if pixels_only else {}
        operation = request(purpose, understand.understand_chart, reason=reason,
                            overview=first, detail=views[1], **options)
    else:
        operation = request(purpose, understand.understand, reason=reason, fragment=first, context=context)
    operation.location = location
    response = await generate(operation)
    results = response if pair else [response]
    if not results or not results[0].get("summary", "").strip():
        raise MissingSummary(first["location"])
    if len(results) > len(views) or any(
        result.get(field, view[field]) != view[field]
        for result, view in zip(results, views) for field in ("location", "text")
    ):
        raise ValueError("片段位置与原件不符")
    return [part for part in results if part.get("summary", "").strip()]


async def read(position, group, visual, generate, draft, persist, *, context="", pixels_only=False):
    """Resume a pending confirmation without repeating its first read or spending another round."""
    has_native_rows = bool(group[0].get("records"))
    views = channels(group, visual)
    if pixels_only:
        views = [pixels(view) for view in views]
    state = progress.restore(draft, position, views)
    if "validity" not in state:
        operation = request("validity", assessment.screen, fragment=views[0],
                            detail=views[1] if len(views) == 2 else None)
        operation.location = state["input"]
        outcome = await generate(operation)
        if outcome not in assessment.OUTCOMES:
            outcome = "uncertain"
        state = progress.record(draft, position, state, generate, "validity", validity=outcome)
        await persist()

    reason = {"suspicious": "初筛疑似无信息", "uncertain": "初筛不确定"}.get(state["validity"], "")
    if state.get("confirm"):
        reason = "理解判空，使用最高有效档确认"
    while True:
        purpose = "confirm" if reason else "understand"
        try:
            results = await _interpret(generate, purpose, reason, views, context, pixels_only, state["input"])
        except EmptyMaterial:
            if not reason and effort(generate, purpose) != effort(generate, "confirm"):
                state = progress.record(draft, position, state, generate, purpose, confirm=True)
                await persist()
                reason = "理解判空，使用最高有效档确认"
                continue
            # Neither an example nor a later pixels-only pass can rule out the original records.
            if has_native_rows and views[0].get("image"):
                progress.record(draft, position, state, generate, purpose, confirm=False)
                raise MissingSummary(views[0]["location"]) from None
            progress.finished(draft, position)
            raise
        except MissingSummary:
            progress.record(draft, position, state, generate, purpose, confirm=False)
            raise
        break
    levels = {**state["actualByStage"], purpose: effort(generate, purpose)}
    for part, view, submitted in zip(results, group, views):
        part["visual"] = bool(view.get("image"))
        part["channels"] = {key: bool(submitted.get(key)) for key in ("text", "image", "records")}
        part["inputDigest"] = state["input"]
        part["actualByStage"] = levels.copy()
        if reason:
            part["confirmReason"] = reason
    progress.finished(draft, position)
    return results


def propose(part, view):
    """Keep original occurrences ahead of any new model candidates at this source position."""
    literal = understand.extract(view)
    if view.get("sheetName"):
        part["sheetName"] = view["sheetName"]
    if view.get("productCells"):
        part["worksheet"] = view["productCells"]
    candidates = literal["candidates"]
    rows = literal["rows"]
    for text in part.get("pending", ()):
        if text not in candidates:
            candidates.append(text)
            rows.append(0)
    part.update(location=view["location"], text=view["text"], records=literal["records"], facts=[], proofs=[],
                candidates=candidates, rows=rows, pending=candidates.copy(), literalCount=literal["literalCount"],
                unreviewedText=literal["unreviewedText"], unconfirmedRows=literal["unconfirmedRows"])


async def verify(part, fragment, model, candidates, generate, original, checkpoint, *, incremental=False):
    from .. import evidence_review

    options = {"incremental": True} if incremental else {}
    decisions = await evidence_review.verify_part(part, fragment, model, candidates, generate, origin=original,
                                                   checkpoint=checkpoint, **options)
    if decisions.keys() != set(candidates):
        raise ValueError("独立复核结果不完整")
    return decisions
