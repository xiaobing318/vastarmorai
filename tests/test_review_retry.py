"""Compare numbered decisions with and without a durable opportunity to recover omissions."""
from copy import deepcopy
import json
import logging
from unittest.mock import AsyncMock

import pytest

from tests.fixtures.pipeline import part as _part, read as _payload
from tests.review_responses import official_draft, response
from vastarmorai_mcp_materials import evidence_projection as projection
from vastarmorai_service_manager.materials_sync import (
    evidence_review, knowledge_worker, official_understanding, vision_model,
)


_ORIGIN = "b" * 64


def _text(values):
    source = dict(location="段落 1", text="\n\n".join(values), records=[], image=None)
    return source, _part(source, values, visual=False, literalCount=len(values))


async def _review(part, source, generate, checkpoint, model=""):
    return await evidence_review.verify_part(part, source, model, part["candidates"], generate,
                                             origin=_ORIGIN, checkpoint=checkpoint)


@pytest.mark.parametrize("official", [False, True])
async def test_shadow_omissions_recovered_without_allowing_negative_controls(monkeypatch, official, caplog):
    values = ["甲适用室内。", "乙适用室外。", "丙尚待确认。", "丁有其他读数。", "戊适用室内。", "己适用室外。"]
    source, part = _text(values)
    # One supported, one uncertain, one conflict and three omissions.
    initial = response((0, 0), (2, 2, "uncertain"), (3, 3, "conflict"))
    if official:
        part.update(url="https://example.invalid/manual.pdf", name="manual.pdf", sha256="c" * 64)
    else:
        part["owner"] = "entry"
    old = deepcopy(part)
    await _review(old, source, AsyncMock(return_value=initial), None)
    assert set(projection.approved(old, _ORIGIN)) == {0}
    calls, saved = [], []

    async def generate(operation):
        ids = _payload(operation)["原序号"]
        calls.append(ids)
        if len(calls) == 1:
            return initial
        assert ids == [1, 4, 5]
        assert saved[-1]["_review"]["retries"]
        # A swapped paragraph and a repeated omission must not pass.
        return response((0, 0), (1, 2))

    generate.review_log = logging.getLogger("review")
    caplog.set_level(logging.INFO, logger="review")
    if official:
        draft = official_draft(monkeypatch, part, source, _ORIGIN)
        await official_understanding._review(None, {}, "", generate, draft,
                                              lambda: saved.append(deepcopy(draft["fragments"][0])))
        part, = draft["fragments"]
        assert draft["_proofs"] == ["0", "1"]
    else:
        async def save(current):
            saved.append(deepcopy(current))

        await knowledge_worker._verify(part, source, "", generate, _ORIGIN, save)
        assert part["automatic"] == values[:2]
    assert len(calls) == 2 and "_review" not in part
    assert caplog.messages.count("materials-review-retry kind=passage missing=3") == 1
    assert set(projection.approved(part, _ORIGIN)) == {0, 1}
    assert [row["decision"] for row in part["proofs"]] == [
        "supported", "supported", "uncertain", "conflict", "conflict", "uncertain",
    ]


async def test_rows_keep_index_and_real_row_even_when_content_is_duplicated():
    header, line = "型号\t温度", "A11\t15 ℃"
    values = [header + "\n" + line] * 4
    text = "\n".join([header, *[line] * 4])
    source = dict(location="CSV 行 1–5", text=text, records=[], image=None, tableHeader=header)
    part = _part(source, values, rows=[2, 3, 4, 5])
    calls = []

    async def infer(op):
        payload = _payload(op)
        calls.append(payload)
        if len(calls) == 1:
            return response((0, 0), (2, 2))
        assert payload["原序号"] == [1, 3] and payload["原行号"] == [3, 5]
        assert payload["证据"] == payload["候选"] == {"0": values[1], "1": values[3]}
        return response((0, 1), (1, 1))

    await _review(part, source, infer, AsyncMock())
    assert len(calls) == 2 and set(projection.approved(part, _ORIGIN)) == {0, 2, 3}
    assert [(row["row"], row["evidence"]) for row in part["proofs"]] == [(2, 0), (3, 3), (4, 2), (5, 3)]
    assert len({row["input"] for row in part["proofs"]}) == 2


@pytest.mark.parametrize("pause", ["before", "inflight", "answered", "corrupted", "lost-budget"])
async def test_restart_cannot_repeat_registered_attempt_even_if_missing_or_corrupt(pause):
    source, part = _text(["草木喜湿。", "砂石透水。"])
    saved, calls = [], []

    async def save(current):
        saved.append(deepcopy(current))
        if len(saved) == (2 if pause == "before" else 3):
            raise InterruptedError

    async def generate(request):
        calls.append(_payload(request)["原序号"])
        if pause == "inflight" and len(calls) == 2:
            raise InterruptedError
        return response((0, 0))

    with pytest.raises(InterruptedError):
        await _review(part, source, generate, save)
    assert calls == ([[0, 1]] if pause == "before" else [[0, 1], [1]])
    restored = json.loads(json.dumps(saved[-1]))
    state = restored["_review"]
    reservation, = state["retries"].values()
    assert reservation["candidates"] == reservation["evidence"] == [1]
    if pause == "corrupted":
        state["replies"][reservation["input"]]["checksum"] = "0" * 64
    if pause == "lost-budget":
        del state["retries"]
    no_send = AsyncMock(side_effect=AssertionError("duplicate dispatch"))
    await _review(restored, source, no_send, AsyncMock())
    no_send.assert_not_called()
    expected = {0, 1} if pause == "answered" else {0}
    assert set(projection.approved(restored, _ORIGIN)) == expected


@pytest.mark.parametrize("first", [
    response(), response((0, 0), (1, 1, "uncertain")), response((1, 1), blocked=True),
    response((0, 0), (0, 1)), response((2, 0)),
])
async def test_no_budget_spent_on_empty_explicit_held_or_malformed_votes(first):
    source, part = _text(["甲有两个接口。", "乙有三个接口。"])
    generate = AsyncMock(return_value=first)
    await _review(part, source, generate, AsyncMock())
    generate.assert_awaited_once()
    assert not set(projection.approved(part, _ORIGIN)) - {0}


@pytest.mark.parametrize("second,allowed", [
    (response((0, 0), blocked=True), False), (response((0, 2), blocked=True), False),
    ('{"decisions":[]}', False), (response((0, 1)), True), (response((0, 0, "uncertain")), True),
    (response((0, 0, "conflict")), True), (response(), True), (vision_model.ContextOverflow(), True),
    (vision_model.EmptyResponse(), False), ("", False), (response((0, 0, "invalid")), False),
])
async def test_retry_cannot_escalate_insufficient_evidence(second, allowed):
    source, part = _text(["甲有两个接口。", "乙有三个接口。"])
    generate = AsyncMock(side_effect=[response((0, 0)), second])
    await _review(part, source, generate, AsyncMock())
    assert generate.await_count == 2 and (part["safety"] == "allowed") == allowed
    assert set(projection.approved(part, _ORIGIN)) == ({0} if allowed else set())


async def test_conflicting_readings_and_human_rejections_do_not_enter_retry():
    values = ["外壳黑色。", "甲功耗 20 W", "甲功耗 40 W", "人工否决。", "底座为圆形。"]
    source, part = _text(values)
    part["rejected"] = [values[3]]
    generate = AsyncMock(return_value=response((0, 0)))
    await _review(part, source, generate, AsyncMock())
    assert [_payload(c.args[0])["原序号"] for c in generate.await_args_list] == [[0, 1, 2, 4], [4]]
    assert set(projection.approved(part, _ORIGIN)) == {0, 4}
    assert all(projection.decisions(part, _ORIGIN)[i]["decision"] == "conflict" for i in (1, 2))


async def test_supplement_keeps_blind_evidence_offset_and_cannot_resurrect_a_replaced_model():
    source, part = _text(["说明只适用于本图。"])
    source.update(image=b"frame")
    values = ["底座黑色", "外框白色"]
    part.update(visual=True, candidates=values, literalCount=0)
    evidence = list(reversed(values))
    calls, saved = [], []

    async def save(current):
        saved.append(deepcopy(current))

    async def generate(op):
        if op.purpose == "verify":
            return json.dumps({"blocked": False, "facts": evidence})
        payload = _payload(op)
        assert list(payload["证据"].values()) == evidence
        calls.append(payload["原序号"])
        return response((0, 1 if len(calls) == 1 else 0))

    await _review(part, source, generate, save, "first")
    assert calls == [[0, 1], [1]]
    assert [p["evidence"] for p in part["proofs"]] == [2, 1]
    assert set(projection.approved(part, _ORIGIN)) == {0, 1}
    restored = saved[-1]
    changed = AsyncMock(side_effect=['{"blocked":false,"facts":[]}'])
    await _review(restored, source, changed, save, "second")
    assert changed.await_count == 1 and not projection.approved(restored, _ORIGIN)
