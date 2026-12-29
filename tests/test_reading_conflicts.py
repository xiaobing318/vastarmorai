"""Counterevidence stays private, source-bound and separate from blind positive evidence."""

import json
from unittest.mock import AsyncMock

import pytest

from tests.evidence_fixtures import assert_private_witness
from tests.document_inputs import mock_upload
from tests.review_responses import paired, response
from tests.fixtures.pipeline import _publisher
from tests.fixtures.manual_inputs import _pdf, _picture
from tests.fixtures.manual_readings import _blind, _proposal, _reading, _source
from tests.fixtures.manual_search import CONFIG
from tests.fixtures.manual_store import _ID, _request, repo
from tests.fixtures.website_review import _prepare, _body
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from tests.fixtures.website_store import _MANUAL
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.config import load_server_config
from vastarmorai_mcp_materials.server import create_mcp, KNOWLEDGE_TOOL
from vastarmorai_service_manager.materials_sync import (
    adapters, evidence_review as review, knowledge_worker as manual, knowledge_understand as u, knowledge_store,
    official_understanding as official, official_store, reviews, reviews_cache,
)
from vastarmorai_service_manager.materials_sync.repository import Repository


_A = "ORIOLE 排量: 18 L/min"
_B = "ORIOLE 排量: 19 L/min"
_FULL = _reading()
_RATING = _reading(metric="评分", value="60", unit="分")
_COUNTER = "ORIOLE QUIET 评分为 61 分"
_OPPOSITE = "ORIOLE QUIET 排量: +18.61 L/min"
_PART = _reading(condition="")
_SHORT = {"subject": "ORIOLE", "metric": "排量", "value": "31"}
_ONE = {"subject": "ORIOLE", "value": "31"}
_SAFE = _reading(subject="ROBIN", condition="FAST", metric="转速", value="37", unit="rpm")
_FLOW = {**_PART, "metric": "flow"}
_PDF = "ORIOLE QUIET flow: +18.61 L/min"
_RATE = _reading(condition="单卡", metric="解码速度", value="42", unit="tokens/s")
_BOUND = "ORIOLE 一卡 生成速度低于 40 tokens/s，乙状态正常"
_MULTIWORD = dict(_RATE, subject="ORIOLE AI PRO X17")
_OBS = [{"subject": "门", "relation": "颜色", "value": "红色", "reference": ""}]


def _alignment(op):
    assert op.keywords["image"] is None
    payload = json.loads(op.keywords["prompt"].splitlines()[-1])
    witnesses = list(payload["证据"].values())
    return response(*((int(i), witnesses.index(value)) for i, value in payload["候选"].items() if value in witnesses))


@pytest.mark.parametrize("left,right", [
    (_A, _B), (_FULL, _OPPOSITE), (_PART, _OPPOSITE), (_SHORT, _FULL), (_ONE, _OPPOSITE),
    ("ORIOLE 排量: 31", _FULL), ("ORIOLE 排量: 31", _OPPOSITE), ("ORIOLE: 31", _OPPOSITE),
    ("ORIOLE: 31", _FULL), ("ORIOLE: 31", "ORIOLE: 32"),
    ({"metric": "排量", "value": "31"}, _OPPOSITE), (_FULL, {"condition": "QUIET", "value": "31"}),
    (_PART, "ORIOLE QUIET 排量 = -18.60 L/min"), (_PART, "ORIOLE QUIET 排量：\n-18.60 L/min"),
    (_PART, "ORIOLE QUIET 排量 -18.60 L/min"), (_PART, "ORIOLE QUIET 排量: +18.6000000000000001 L/min"),
    (_reading(subject="ORIOLE D"), "ORIOLE D 排量: 31"),
    (_reading(subject="ORIOLE D", condition=""), "ORIOLE D QUIET 排量: 31 L/min"),
])
@pytest.mark.parametrize("reverse", [False, True])
async def test_two_readings_veto_in_both_directions_and_on_either_pass(left, right, reverse):
    if reverse:
        left, right = right, left
    claim, opposite, safe = map(u.visual_fact, (left, right, _SAFE))
    for first, blind in [([left, right], [left]), ([left], [left, right])]:
        part = u.extract(_source())
        u._interpret(part, _proposal(*first, _SAFE))
        part = json.loads(json.dumps(part))

        async def generate(op):
            if op.purpose == "align":
                return _alignment(op)
            assert op.purpose == "verify"
            assert "ORIOLE" not in op.keywords["prompt"] and part["summary"] not in op.keywords["prompt"]
            return _blind(*blind, _SAFE)

        await manual._verify(part, _source(), "v", generate, "a" * 64, None)
        assert part["automatic"] == [safe] and part["summary"]
        assert opposite not in part["facts"] and claim not in part["facts"]


@pytest.mark.parametrize("left,right", [
    (_PART, _SAFE), (_FULL, _reading(condition="FAST", value="31")),
    (_FULL, "ORIOLE FAST 排量: 31 L/min"), (_PART, "ORIOLES QUIET 排量: 31 L/min"),
    (_PART, "ORIOLE QUIET 进量: 31 L/min"), (_PART, "ORIOLE QUIET 排量: 31 Hz"),
    (_PART, "ORIOLE QUIET 排量: 31 l/min"), (_PART, "ORIOLE QUIET 排量: +18.600 L/min"),
    (_ONE, "ORIOLES QUIET 排量: 31 L/min"), (_ONE, "ROBIN QUIET 排量: 21 L/min"),
    (_PART, _reading(unit="W", value="31")), (_SHORT, _reading(subject="ORIOLE D")),
])
def test_no_substrings_no_cross_unit_inference_no_loss_of_precision(left, right):
    pair = list(map(u.visual_fact, (left, right)))
    assert not review.conflicts(pair, pair)


async def test_damaged_reading_scope_respects_complete_labels():
    part = u.extract(_source())
    other = "ORIOLES QUIET 排量: +18.61 L/min"
    u._interpret(part, _proposal(_OPPOSITE, other, {"subject": "ORIOLE", "value": "uncertain"}))
    await manual._verify(part, _source(), "v", paired(_blind(_OPPOSITE, other)), "a" * 64, None)
    assert part["automatic"] == [other] and part["pending"] == [_OPPOSITE]


def test_attachments_and_archive_members_have_independent_conflict_domains():
    claim = u.visual_fact(_PART)
    source = {"url": "https://example.invalid/img.zip", "name": "front.png", "sha256": "a" * 64}
    candidate = (source, claim, {"id": "approval"}, "", None)
    for change in ({}, {"name": "rear.png"}, {"sha256": "b" * 64}, {"url": "https://example.invalid/a.zip"}):
        fragment = {**source, **change, "_counter": [_OPPOSITE]}
        assert bool(reviews._conflicting({"fragments": [fragment]}, [candidate], {"approval"}, [])) == (not change)


def test_human_fact_vetoes_automatic_neighbor_without_undoing_human_decision():
    human = {"approved": [_OPPOSITE], "text": "", "facts": [_OPPOSITE]}
    claim, other = u.visual_fact(_PART), u.visual_fact(_SAFE)
    auto = {"text": "", "automatic": [claim, other], "approved": [claim, other], "facts": [claim, other], "pending": []}
    manual._defer_conflicts([auto, human], [])
    assert auto["pending"] == [claim] and auto["automatic"] == [other]
    assert human == {"approved": [_OPPOSITE], "text": "", "facts": [_OPPOSITE]}


@pytest.mark.parametrize("bound", [
    "R9700 一卡 生成速度低于 40 tokens/s",
    "R9700 一卡 生成速度低于 40 tokens/s，乙状态正常",
    "一卡下，R9700生成速度低于 40 tokens/s",
])
def test_private_checkpoint_keeps_named_bounds_without_creating_a_candidate(bound):
    draft = {}
    review.reading_conflicts.remember(draft, [bound, bound, "状态正常"])
    assert draft == {"_counter": [bound]}
    claim = "R9700 · 单卡 · 解码速度: 42 tokens/s"
    assert review.conflicts([claim, *draft["_counter"]], [claim]) == {claim}


@pytest.mark.parametrize("other,veto", [
    ("一卡下，R9700生成速度至少 42 tokens/s", True),
    ("一卡下，R9700生成速度等于 42 tokens/s", True),
    ("一卡下，R9700生成速度低于 42 tokens/s", False),
    ("一卡下，R9700生成速度至少 40 tokens/s", False),
    ("双卡下，R9700生成速度至少 42 tokens/s", False),
    ("一卡下，R9700生成速度至少 42 tokens/min", False),
    ("一卡下，R9700提示词处理速度至少 42 tokens/s", False),
])
def test_flat_ranges_can_share_an_explicit_front_or_middle_condition(other, veto):
    pair = ["R9700 单卡 解码速度低于 42 tokens/s", other]
    assert review.conflicts(pair, pair) == (set(pair) if veto else set())


@pytest.mark.parametrize("claim,other,veto", [
    ("ORIOLE · 单卡 · 解码速度: 42 tokens/s", "ORIOLE 生成速度低于 40 tokens/s", True),
    ("ORIOLE · 单卡 · 解码速度: 42 tokens/s", "ORIOLE 生成速度低于 42 tokens/s", True),
    ("ORIOLE · 单卡 · 解码速度: 42 tokens/s", "ORIOLE 生成速度至多 42 tokens/s", False),
    ("ORIOLE · 单卡 · 解码速度: 42 tokens/s", "ORIOLE 生成速度低于 40 tokens/min", False),
    ("ORIOLE · 单卡 · 解码速度: 42 tokens/s", "ORIOLE 双卡 生成速度低于 40 tokens/s", False),
    ("ORIOLE · 单卡 · 解码速度: 42 tokens/s", "ORIOLE 提示词处理速度低于 40 tokens/s", False),
    ("ORIOLE · 单卡 · 解码速度: 42 tokens/s", "ORIOLES 生成速度低于 40 tokens/s", False),
    ("ORIOLE · — · 解码速度: 42 tokens/s", "单卡下，ORIOLE 生成速度低于 40 tokens/s", True),
    ("设备 ORIOLE · 单卡 · 解码速度: 42 tokens/s", "工位 ORIOLE 生成速度低于 40 tokens/s", False),
    ("设备 ORIOLE · 单卡 · 解码速度: 42 tokens/s", "ORIOLE 生成速度低于 40 tokens/s", True),
    ("单卡下，ORIOLE 解码速度低于 42 tokens/s", "ORIOLE 生成速度至少 42 tokens/s", True),
    ("单卡下，ORIOLE 解码速度低于 42 tokens/s", "ORIOLE 生成速度至少 41 tokens/s", False),
    ("Radeon AI PRO R9700 单卡 解码速度低于 42 tokens/s", "Radeon AI PRO R9700 生成速度至少 42 tokens/s", True),
    ("Radeon AI PRO R9700 单卡 解码速度低于 42 tokens/s", "Radeon AI PRO R9700X 生成速度至少 42 tokens/s", False),
    ("Radeon AI PRO R9700 单卡 解码速度低于 42 tokens/s", "Radeon AI PRO R9700生成速度至少 42 tokens/s", True),
    ("Radeon AI PRO R9700 单卡 解码速度低于 42 tokens/s", "Radeon AI PRO R9700双卡生成速度至少 42 tokens/s", False),
    ("Radeon AI PRO R9700 单卡 解码速度低于 42 tokens/s", "Radeon AI PRO R9700XT生成速度至少 42 tokens/s", False),
    ("Radeon AI PRO R9700 · 单卡 · 解码速度: 42 tokens/s", "Radeon AI PRO R9700生成速度低于 40 tokens/s", True),
    ("设备 Radeon AI PRO R9700 · 单卡 · 解码速度: 42 tokens/s",
     "Radeon AI PRO R9700工位生成速度低于 40 tokens/s", False),
])
def test_unqualified_counterevidence_is_checked_in_both_directions(claim, other, veto):
    pair = [claim, other]
    for checked in [pair, pair[:1], pair[1:]]:
        assert review.conflicts(pair, checked) == (set(checked) if veto else set())


@pytest.mark.parametrize("suffix,conflict", [
    ("一卡生成速度", False), ("一卡下 生成速度", False), (" 一卡 生成速度", False),
    ("双卡生成速度", True), ("XT一卡生成速度", True), ("生成速度", True), ("一卡平均生成速度", True),
])
def test_card_count_beside_a_multiword_model_is_not_an_extra_model_digit(suffix, conflict):
    first = "Radeon AI PRO R9700 单卡 解码速度低于 42 tokens/s"
    second = f"Radeon AI PRO R9700{suffix} <42 tokens/s"
    assert review.constraints.inconsistent(first, second) == conflict


def test_an_unspecified_mode_does_not_join_independent_modes_or_roles():
    first = "设备 ORIOLE · 单卡 · 解码速度: 42 tokens/s"
    second = "设备 ORIOLE · 双卡 · 解码速度: 60 tokens/s"
    third = "工位 ORIOLE · 单卡 · 解码速度: 80 tokens/s"
    rows = [first, second, third, "ORIOLE 生成速度低于 90 tokens/s"]
    assert not review.conflicts(rows, rows)
    rows[-1] = "设备 ORIOLE 生成速度低于 50 tokens/s"
    assert review.conflicts(rows, rows) == {second, rows[-1]}


@pytest.mark.parametrize("website", [False, True])
@pytest.mark.parametrize("first,blind,case,allowed", [
    ([_RATING, _COUNTER], [_RATING], "picture", False),
    ([_COUNTER, _RATING], [_RATING], "observation", False),
    ([_RATING], [_RATING, _COUNTER], "picture", False),
    ([_A, _B], [_A], "picture", False),
    ([_B, _A], [_A], "picture", False),
    ([_A, _B], [_A, _B], "picture", False),
    ([_FULL, _OPPOSITE], [_FULL], "picture", False),
    ([_PART, _OPPOSITE], [_PART], "observation", False),
    (["ORIOLE 排量: 31", _FULL], ["ORIOLE 排量: 31"], "picture", False),
    (["ORIOLE: 31", _OPPOSITE], ["ORIOLE: 31"], "picture", False),
    ([_ONE], [_ONE], "picture", True),
    ([_FLOW], [_FLOW], "same", False),
    ([_FLOW], [_FLOW], "retained", False),
    ([_FLOW], [_FLOW], "omitted", False),
    ([_ONE], [_ONE], "omitted", False),
    ([_FLOW], [_FLOW], "first only", False),
    ([_FLOW], [_FLOW], "second only", False),
    ([_RATE], [_RATE], "first only", False),
    ([_RATE], [_RATE], "second only", False),
    ([_MULTIWORD], [_MULTIWORD], "first only", False),
    ([_MULTIWORD], [_MULTIWORD], "second only", False),
    ([dict(_RATE, condition="双卡")], [dict(_RATE, condition="双卡")], "second only", True),
    ([_reading(metric="flow", condition="FAST")], [_reading(metric="flow", condition="FAST")], "omitted", True),
])
async def test_private_counterevidence_survives_restart_and_cannot_supply_mcp_answers(
        repo, website, first, blind, case, allowed):
    texts = {"picture": [], "observation": [], "same": [_PDF], "first only": ["Source", "Counter"],
             "second only": ["Source", "Counter"]}.get(case, ["Source", _PDF])
    if texts:
        pytest.importorskip("PySide6.QtPdf")
        name = "test.pdf"
        data = _pdf([f"BT /F1 5 Tf 2 45 Td ({s}) Tj ET".encode() for s in texts])
    else:
        name = "test.png"
        data = _picture()
    calls = []
    images = {}
    target = u.visual_fact(blind[0])
    counter = _BOUND if "解码速度" in target else _PDF
    if blind[0] == _MULTIWORD:
        counter = "ORIOLE AI PRO X17生成速度低于 40 tokens/s"

    async def generate(op):
        if op.purpose == "validity":
            return "valid"
        if op.purpose == "align":
            return _alignment(op)
        if op.purpose == "verify":
            prompt = op.keywords["prompt"]
            payload = json.loads(prompt.splitlines()[-1])
            assert "未核实的解释" not in prompt and op.keywords["image"]
            assert payload == {} and target not in prompt
            if images[op.keywords["image"]] == "PDF 第 2 页":
                return _blind(_SAFE, *([counter] if case == "second only" else []))
            calls.append("blind")
            return _blind(*blind)
        if op.func is u.synthesize:
            return "两处独立说明"
        assert op.func is u.understand
        page = op.keywords["fragment"]
        images[page["image"]] = page["location"]
        text = page["text"]
        if text == _PDF and case == "omitted":
            answer = {"summary": "", "noInformation": True}
        elif text == _PDF and case == "retained":
            answer = json.loads(_proposal())
        elif text == "Counter":
            answer = json.loads(_proposal(_SAFE, *([counter] if case == "first only" else [])))
        else:
            calls.append("first")
            answer = json.loads(_proposal(*first))
            if case == "observation":
                answer["observations"] = _OBS
        mock = AsyncMock(return_value=json.dumps(answer))
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(u.vision_model, "deep_complete", mock)
            return await op(None, 0)

    def no():
        return False

    if website:
        url = ORIGIN + "/static/upload/" + name
        rec = adapters.Record(_MANUAL, ORIGIN + "/Manual/", "使用说明", "user_manual", "# 使用说明",
                              "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                              asset_urls=(url,), source_only=True)
        _prepare(repo, [rec], data)
        revision = repo.head().revision
        record = official_store.read(repo, _MANUAL, revision, review=True)
        draft = dict(binding=record["binding"], processor="reader", fragments=[], overview="")
        await official.interpret(repo, record, True, generate, draft, no, width=2)
        draft = official._restore(official._checkpoint(draft))
        assert official._valid_draft(draft, record)
        await official._review(repo, record, True, generate, draft, no, width=2)
        draft = official._restore(official._checkpoint(draft))
        assert official._valid_draft(draft, record)
        copy = {k: v for k, v in draft.items() if not k.startswith("_")}
        proofs = {_MANUAL: set(draft.get("_proofs", ()))}
        official_store.publish(repo, _publisher(repo), revision, {_MANUAL: copy}, no, proofs=proofs)
    else:
        item = _request(repo, data=data) | mock_upload(name, data)
        initial, models = manual.initial(item, no), {"text": "t", "visual": "v"}
        saved = {}

        def pause(checkpoint):
            if "verifying" in checkpoint:
                saved.update(json.loads(json.dumps(checkpoint)))
                raise InterruptedError

        with pytest.raises(InterruptedError):
            await manual.interpret(item, initial, {}, models, generate, pause, no)
        assert saved["verifying"]["_counter"]
        result = await manual.interpret(item, initial, saved, models, generate, lambda _: None, no)
        knowledge_store.publish(repo, _publisher(repo), [item | result], no)

    assert calls == ["first", "blind"]
    repo = Repository(repo.path)
    repo.initialize(repo.path.parent / "no-seed")
    if website:
        stored = repo.sources()[_MANUAL]["understanding"]
        with database.reader(repo.path) as db:
            original = reviews_cache.original(db, stored["fragments"][0]["sha256"])
        assert (target in _body(repo, _MANUAL)) == allowed
    else:
        stored = knowledge_store.entry(repo, _ID)
        original = knowledge_store.original(repo, _ID)[0]
    assert data == original and "_counter" not in str(stored)
    part = stored["fragments"][0]
    assert bool(part["summary"]) and (target in part.get("automatic", [])) == allowed
    assert (target in part.get("deferred", {})) != allowed
    if case == "omitted":
        assert stored["skipped"] and _PDF not in str(stored)
    if case == "second only":
        assert_private_witness(repo, stored, counter)
    if case == "observation":
        assert _OPPOSITE not in str(stored) and _COUNTER not in str(stored)
    if _COUNTER in blind:
        assert_private_witness(repo, stored, _COUNTER)
    mcp, _ = create_mcp(load_server_config(CONFIG, database=repo.path))
    tool = "get_service_support_info" if website else KNOWLEDGE_TOOL
    response = await mcp.call_tool(tool, {"query": "ORIOLE"})
    assert json.loads(response.content[0].text) == response.structuredContent
    rows = [row["content"] for row in response.structuredContent["results"]]
    assert any(target in row for row in rows) == allowed
    if case in ("omitted", "second only", "first only"):
        assert counter not in str(rows)
