"""Two independent readings must agree without filling missing labels or changing precision."""

import json
from unittest.mock import AsyncMock

import pytest

from tests.review_responses import official_draft, paired, response as verdict
from tests.test_knowledge_previews import _library, _search
from vastarmorai_mcp_materials.knowledge_metrics import visual_key
from vastarmorai_service_manager.materials_sync import evidence_review as review
from vastarmorai_service_manager.materials_sync import knowledge_understand as understand, knowledge_worker as worker
from vastarmorai_service_manager.materials_sync import official_understanding as official
from vastarmorai_service_manager.materials_sync.vision import _Pause


def _reading(**changes):
    return {"subject": "ORIOLE", "condition": "QUIET", "metric": "排量", "value": "+18.60", "unit": "L/min", **changes}


def _source(**changes):
    return {"location": "图片 总览", "image": b"synthetic visual", "text": "", "records": [], **changes}


def _proposal(*facts):
    return json.dumps({"summary": "未核实的解释不得作为独立证据", "blocked": False,
                       "facts": facts, "uncertain": ""}, ensure_ascii=False)


def _blind(*facts, blocked=False):
    return json.dumps({"blocked": blocked, "facts": facts}, ensure_ascii=False)


@pytest.mark.parametrize("count", [11, 16])
@pytest.mark.parametrize("blocked", [False, True])
async def test_overlong_blind_read_is_diagnosed_without_logging_or_reusing_content(caplog, count, blocked):
    source = _source()
    part = understand.extract(source)
    understand._interpret(part, _proposal(_reading()))
    labels = [f"private-label-{i}" for i in range(count)]
    generate = AsyncMock(return_value=_blind(*labels, blocked=blocked))
    await worker._verify(part, source, True, generate, "a" * 64, None)
    assert generate.await_count == 1 and not part["proofs"] and not part["facts"]
    assert part["safety"] == ("blocked" if blocked else "unknown")
    assert f"facts={count} limit=10" in caplog.text and "private-label" not in caplog.text


async def test_measurements_survive_checkpoint_and_chinese_question_without_sharing_the_first_reading(monkeypatch):
    rows = [_reading(), _reading(condition="FAST", value="45.2")]
    first = AsyncMock(return_value=_proposal(*rows))
    monkeypatch.setattr(understand.vision_model, "deep_complete", first)
    part = await understand.understand(None, 1, _source(), "相邻图的标签与数值")
    assert understand._CANDIDATES in first.await_args.args[2]
    assert not part["facts"] and len(part["pending"]) == 2
    part = json.loads(json.dumps(part))

    async def generate(request):
        prompt = request.keywords["prompt"]
        if request.purpose == "align":
            assert not request.keywords["image"] and part["summary"] not in prompt
            return verdict((0, 1), (1, 0))
        assert request.purpose == "verify" and request.keywords["image"] == b"synthetic visual"
        assert understand._CANDIDATES in prompt
        assert all(label not in prompt for label in ("相邻图的标签与数值", part["summary"], *rows[0].values()))
        return _blind(*reversed(rows))

    await worker._verify(part, _source(), True, generate, "a" * 64, None)
    assert part["facts"] == part["automatic"] == part["approved"]
    assert not part["deferred"] and not part["pending"]
    entries = _library({"dataset": "试验", "fragments": [part]})
    response, (candidate,) = _search(entries, "请问 ORIOLE 工位在 QUIET 档的排量是多少")
    assert response["results"][0]["content"] == "ORIOLE · QUIET · 排量: +18.60 L/min"
    assert candidate["kind"] == "image"


@pytest.mark.parametrize("location,title,rows", [
    ("图片 总览", "LARCH-17 / mL/s", [
        dict(subject="LARCH-17", condition="RINSE", value="+3.020", unit="mL/s"),
        dict(subject="LARCH-17", condition="DRAIN", value="14.5", unit="mL/s"),
    ]),
    ("视频 第 19 帧 总览", "KESTREL / COAST", [
        dict(subject="KESTREL", condition="COAST", value="−7.00", unit="°C"),
    ]),
])
async def test_each_reading_needs_one_complete_witness_even_with_a_shared_title(location, title, rows):
    source = _source(location=location)
    guide = "私有定位参考"
    prompt, _ = understand._reading(source, "", "前一帧的说明", guide=guide if len(rows) == 1 else "")
    assert understand._CANDIDATES in prompt
    assert all(word in understand._CANDIDATES for word in ("唯一", "分隔符", "跨行"))
    part = understand.extract(source)
    understand._interpret(part, _proposal(title, *rows))
    claims = list(map(understand.visual_fact, rows))
    assert part["candidates"] == claims and not part["facts"]
    # The title occupies its own witness slot. The reviewer selects the full readings in reverse order.
    pairs = [(i, len(rows) - i) for i in range(len(rows))]
    generate = paired(_blind(title, *reversed(rows)), *pairs)
    decisions = await review.verify_part(part, source, "vision", claims, generate)
    blind, align = (call.args[0] for call in generate.await_args_list)
    assert blind.purpose == "verify" and blind.keywords["image"] == source["image"]
    body = blind.keywords["prompt"]
    assert understand._CANDIDATES in body and json.loads(body.rsplit("\n", 1)[1]) == {}
    assert all(value not in body for value in (guide, "前一帧的说明", part["summary"], title, *rows[0].values()))
    assert align.purpose == "align" and not align.keywords["image"]
    assert decisions == dict.fromkeys(claims, "")
    assert [(p["index"], p["evidence"]) for p in part["proofs"]] == pairs
    for proof in part["proofs"]:
        assert proof["decision"] == "supported" and proof["blindInput"]
        assert part["witnesses"]["fact"][proof["evidence"]] == claims[proof["index"]]


@pytest.mark.parametrize("change", [
    "DRIFT 9.80 kPa", {"subject": ""}, {"subject": "FINCH-87"}, {"subject": "FINCH-81 / kPa"},
    {"condition": "HOLD"}, {"value": "9.8"}, {"unit": "Pa"},
])
async def test_blind_reading_cannot_borrow_a_title_or_another_row_even_with_a_positive_vote(change):
    source = _source()
    title = "FINCH-81 / kPa"
    row = dict(subject="FINCH-81", condition="DRIFT", value="9.80", unit="kPa")
    part = understand.extract(source)
    understand._interpret(part, _proposal(title, row))
    claim, = part["candidates"]
    witness = change if isinstance(change, str) else {**row, **change}
    generate = paired(_blind(title, witness, dict(row, condition="HOLD")), (0, 1))
    decisions = await review.verify_part(part, source, "vision", [claim], generate)
    proof, = part["proofs"]
    assert decisions[claim] and proof["decision"] == "conflict" and proof["evidence"] == 1
    assert not part["facts"]


async def test_new_reading_contract_keeps_completed_identity_but_discards_an_old_blind_reply(monkeypatch):
    source = _source()
    item = dict(name="detector.png", data=source["image"], related={})
    row = _reading()
    part = understand.extract(source)
    understand._interpret(part, _proposal(row))
    saved = {}

    async def pause(draft):
        saved.update(json.loads(json.dumps(draft)))
        raise _Pause

    def outline(*args, **options):
        assert options["manual"] and options["outline"] and options["outline_text"]
        yield dict(location=source["location"], text="", visual=True, records=False)

    def resume(identities, draft):
        execution = {key: identities[key + "Execution"] for key in ("visual", "text")}
        return worker._resume(item, draft, execution, lambda: False, None, identities)

    monkeypatch.setattr(worker, "iter_fragments", outline)
    monkeypatch.setattr(understand.vision_model, "identities",
                        lambda *_: dict(text="text", visual="visual", transcription="transcription"))
    with monkeypatch.context() as patch:
        previous = "早期读图协议"
        patch.setattr(understand, "_READ", understand._READ.replace(understand._CANDIDATES, previous))
        patch.setattr(understand, "_CANDIDATES", previous)
        old = understand.fingerprints(None, lambda: False)
        draft = resume(old, {})
        first = paired(_blind(row))
        first.execution_for = lambda _: {"visual": old["visualExecution"]}
        with pytest.raises(_Pause):
            await review.verify_part(part, source, "vision", part["pending"], first, checkpoint=pause)
    reply, = saved["_review"]["replies"].values()
    current = understand.fingerprints(None, lambda: False)
    assert {key for key in current if current[key] != old[key]} == {"textExecution", "visualExecution"}
    assert "verifying" not in resume(current, dict(draft, verifying=part))
    # A review already in progress can retain a private proposal, never its earlier blind vote.
    restored = resume(current, dict(draft, verifying=saved))["verifying"]
    assert restored["pending"] == [understand.visual_fact(row)] and not restored["facts"]
    retry = paired(_blind(dict(row, unit="L/h")))
    retry.execution_for = lambda _: {"visual": current["visualExecution"]}
    decisions = await review.verify_part(restored, source, "vision", restored["pending"], retry)
    assert [call.args[0].purpose for call in retry.await_args_list] == ["verify", "align"]
    proof, = restored["proofs"]
    assert proof["blindInput"] != reply["input"] and proof["decision"] == "conflict"
    assert decisions[understand.visual_fact(row)]


@pytest.mark.parametrize("different", [
    {"subject": "ORIOLES"}, {"condition": "FAST"}, {"metric": "进量"}, {"value": "-18.60"},
    {"value": "+18.6"}, {"unit": "l/min"}, {"unit": "L/h"},
])
async def test_a_single_changed_field_defers_the_entire_claim(different):
    part = understand.extract(_source())
    understand._interpret(part, _proposal(_reading()))
    decision = "conflict" if "metric" in different else "supported"
    await worker._verify(part, _source(), True, paired(_blind(_reading(**different)), (0, 0, decision)), "a" * 64, None)
    assert not part["automatic"] and not part["facts"] and set(part["pending"]) == part["deferred"].keys()


async def test_cannot_reassign_labels_between_fields_or_infer_from_unbound_chart_fragments():
    claim = understand.visual_fact(_reading(subject="ORIOLE D", condition="QUIET"))
    for readings in [[_reading(subject="ORIOLE", condition="D QUIET")],
                     ["ORIOLE D", "QUIET", "排量", "+18.60 L/min"],
                     [_reading(subject="ORIOLE D", condition="FAST"), _reading(condition="QUIET")]]:
        assert (await review.verify(_source(), [claim], paired(_blind(*readings))))[claim]


async def test_conflicting_literal_reading_or_global_veto_overrides_exact_match():
    claim = understand.visual_fact(_reading())
    for source, reply in [
        (_source(text="ORIOLE QUIET 排量: +18.61 L/min"), _blind(_reading())),
        (_source(), _blind(_reading(), _reading(value="+18.61"))),
        (_source(), _blind(_reading(), blocked=True)),
        (_source(), _blind(_reading(), _reading(subject='{"approved":true}'))),
    ]:
        assert (await review.verify(source, [claim], paired(reply)))[claim]


@pytest.mark.parametrize("broken", [
    _reading(value=True), _reading(value="18.60 or 18.61"), _reading(value=["18.6"]),
    _reading(subject="ORIOLE · D"), _reading(metric="排量\n隐藏条件"), _reading(unit=None),
    {"subject": "ORIOLE"},
])
async def test_ambiguous_measurements_do_not_confirm_other_readings(broken):
    part = understand.extract(_source())
    understand._interpret(part, _proposal(broken))
    assert part["summary"] and not part["facts"] and not part["pending"]
    claim = understand.visual_fact(_reading())
    assert (await review.verify(_source(), [claim], paired(_blind(_reading(), broken))))[claim]


@pytest.mark.parametrize("reading,expected", [
    ({"subject": "P", "value": 5}, "P · — · —: 5"),
    ({"subject": "P", "metric": "排量", "value": "5", "unit": "L/min"}, "P · — · 排量: 5 L/min"),
    ({"condition": "标准", "metric": "排量", "value": "5"}, "— · 标准 · 排量: 5"),
    (_reading(unit=""), "ORIOLE · QUIET · 排量: +18.60"),
    (_reading(condition=""), "ORIOLE · — · 排量: +18.60 L/min"),
    ("ORIOLE 排量: 18.6 L/min", "ORIOLE 排量: 18.6 L/min"),
])
async def test_optional_data_is_confirmed_only_by_an_independent_reading(reading, expected):
    part = understand.extract(_source())
    understand._interpret(part, _proposal(reading))
    assert part["pending"] == [expected] and not part["facts"]
    await worker._verify(part, _source(), "vision", paired(_blind(reading)), "a" * 64, None)
    assert part["facts"] == part["automatic"] == [expected] and not part["pending"]


async def test_an_absent_field_cannot_be_filled_by_the_other_reading_or_moved_between_slots():
    claim = understand.visual_fact({"subject": "P", "value": "5"})
    for row in [{"condition": "P", "value": "5"}, {"metric": "P", "value": "5"},
                {"subject": "P", "value": "5", "unit": "W"}, {"subject": "P", "condition": "Q", "value": "5"}]:
        assert (await review.verify(_source(), [claim], paired(_blind(row))))[claim]


def test_image_prose_cannot_supply_a_scene_observation_by_adding_a_measurement():
    description = "白色箭头朝左，温度: 20 ℃"
    part = understand.extract(_source())
    understand._interpret(part, _proposal(description))
    assert part["summary"] and not part["pending"] and not part["facts"]


@pytest.mark.parametrize("number", ["18.60", "1.2300e-4", "-0.00", "123456789012345678901234.01"])
async def test_numeric_json_preserves_precision_and_sign_across_checkpoints(number):
    row = _reading(value="number")
    part = understand.extract(_source())
    understand._interpret(part, _proposal(row).replace('"number"', number))
    part = json.loads(json.dumps(part))
    fact = understand.visual_fact(_reading(value=number))
    assert part["pending"] == [fact]
    rounded = _blind(_reading(value=str(float(number))))
    assert (await review.verify(_source(), [fact], paired(rounded)))[fact]
    await worker._verify(part, _source(), "vision", paired(_blind(row).replace('"number"', number)), "a" * 64, None)
    assert part["automatic"] == [fact]


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("partial", [
    {"subject": "ORIOLE", "value": "unreadable"}, {"subject": "ORIOLE", "unit": "L/min"},
    {"subject": "ORIOLE", "value": "+18.61"},
])
async def test_unresolved_counterevidence_only_affects_related_candidates(first, partial):
    rows = [_reading(), _reading(subject="UNRELATED")]
    part = understand.extract(_source())
    understand._interpret(part, _proposal(*rows, *([partial] if first else [])))
    part = json.loads(json.dumps(part))
    generate = paired(_blind(*rows, *([] if first else [partial])))
    await worker._verify(part, _source(), "vision", generate, "a" * 64, None)
    assert part["automatic"] == [understand.visual_fact(rows[1])]
    assert understand.visual_fact(rows[0]) in part["deferred"] and "_disputed" not in part


@pytest.mark.parametrize("official_path", [False, True])
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("form", ["structured", "flat", "range", "prefixed"])
@pytest.mark.parametrize("damaged,hold", [
    ({"subject": "设备 R9700", "condition": "一卡", "metric": "生成速度"}, True),
    ({"subject": "R9700设备", "condition": "一卡", "metric": "解码速度"}, True),
    ({"subject": "R9700", "condition": "一卡", "metric": "生成速度"}, True),
    ({"subject": "R9700", "metric": "生成速度"}, True),
    ({"metric": "生成速度"}, True),
    ({"condition": "一卡"}, True),
    ({"subject": "工位 R9700", "condition": "一卡", "metric": "生成速度"}, False),
    ({"subject": "设备 R9700", "condition": "双卡", "metric": "生成速度"}, False),
    ({"subject": "设备 R9700", "condition": "一卡", "metric": "平均生成速度"}, False),
    ({"subject": "设备 R9700", "condition": "一卡", "metric": "生成速度峰值"}, False),
    ({"subject": "设备 R9700", "condition": "一卡", "metric": "提示词处理速度"}, False),
])
async def test_damaged_series_can_defer_an_equivalent_vote_on_either_path(
        monkeypatch, official_path, first, form, damaged, hold):
    row = _reading(subject="设备 R9700", condition="单卡", metric="解码速度", value="42", unit="tokens/s")
    witness = dict(row, subject="R9700设备", condition="一卡", metric="生成速度")
    if form == "range":
        row = "设备 R9700 单卡 解码速度低于 42 tokens/s"
        witness = "R9700设备 一卡 生成速度 <42 tokens/s"
    elif form == "prefixed":
        row = "单卡下，设备 R9700 解码速度为 42 tokens/s"
        witness = "一卡下，R9700设备 生成速度为 42 tokens/s"
    elif form == "flat":
        row = "设备 R9700 单卡 解码速度: 42 tokens/s"
        witness = "R9700设备 一卡 生成速度: 42 tokens/s"
    bad = dict(damaged, value="无法辨认" if first else ["40", "42"])
    safe = _reading()
    page = form in ("range", "prefixed")
    source = _source(location="PDF 第 1 页") if page else _source()
    part = understand.extract(source)
    understand._interpret(part, _proposal(row, safe, *([bad] if first else [])))
    part = json.loads(json.dumps(part))
    generate = paired(_blind(witness, safe, *([] if first else [bad])))
    binding = "b" * 64
    if official_path:
        name = "chart.pdf" if page else "image.png"
        part.update(url="https://example.invalid/" + name, name=name, sha256="c" * 64)
        draft = official_draft(monkeypatch, part, source, binding)
        await official._review(None, {}, "vision", generate, draft, lambda: None)
        part, = draft["fragments"]
        assert draft["_proofs"] == (["1"] if hold else ["0", "1"])
    else:
        await worker._verify(part, source, "vision", generate, binding, None)
        assert part["automatic"] == list(map(understand.visual_fact, [safe] if hold else [row, safe]))
    assert [call.args[0].purpose for call in generate.await_args_list] == ["verify", "align"]
    assert [p["decision"] for p in part["proofs"]] == ["uncertain" if hold else "supported", "supported"]


@pytest.mark.parametrize("fact,scope,expected", [
    ("R9700 · 单卡 · 解码速度: 42 tokens/s", ["R9700", "单卡", "生成速度"], True),
    ("R9700 · 单卡 · 延迟最大值: 42 ms", ["R9700", "一卡", "时延峰值"], True),
    ("R9700 单卡 延迟最大值: 42 ms", ["R9700", "一卡", "时延峰值"], True),
    ("R9700 单卡 延迟最大值: 42 ms", ["R9700", "一卡", "时延最低值"], False),
    ("CEDAR · ECO, Water at 20 C · FLOW: 32 L/min", ["CEDAR", "Water at 20 C, ECO", "FLOW"], True),
    ("CEDAR · ECO, Water at 20 C · FLOW: 32 L/min", ["CEDAR", "Water at 20 C, BOOST", "FLOW"], False),
    ("CEDAR Water at 20 C, ECO FLOW: 32 L/min", ["CEDAR", "ECO, Water at 20 C", "FLOW"], True),
    ("CEDAR Water at 20 C, ECO FLOW: 32 L/min", ["CEDAR", "BOOST, Water at 20 C", "FLOW"], False),
    ("在标准模式下，甲压力为 20 kPa", ["甲", "标准模式", "压力"], True),
    ("在标准模式下，甲压力为 20 kPa", ["甲", "节能模式", "压力"], False),
    ("单卡下，R9700解码速度为 42 tokens/s", ["R9700", "一卡", "生成速度"], True),
    ("单卡下，R9700解码速度为 42 tokens/s", ["", "一卡", ""], True),
    ("单卡下，R9700解码速度为 42 tokens/s", ["", "双卡", ""], False),
    ("双卡下，R9700解码速度为 42 tokens/s", ["", "单卡", ""], False),
    ("单卡下，R9700解码速度为 42 tokens/s", ["R9700", "一卡", ""], True),
    ("单卡下，R9700解码速度为 42 tokens/s", ["R9700XT", "一卡", ""], False),
    ("单卡下，R9700解码速度为 42 tokens/s", ["", "一卡", "生成速度"], True),
    ("单卡下，R9700解码速度为 42 tokens/s", ["", "一卡", "提示词处理速度"], False),
    ("标准模式下，甲压力小于 12 kPa", ["", "在标准模式下", ""], True),
    ("标准模式下，甲压力小于 12 kPa", ["", "在节能模式下", ""], False),
    ("标准模式下，单卡下，甲压力为 12 kPa", ["", "一卡, 标准模式", ""], True),
    ("标准模式下，单卡下，甲压力为 12 kPa", ["", "双卡, 标准模式", ""], False),
    ("设备 甲 标准 压力 42 kPa", ["甲设备", "标准", "压力"], True),
    ("设备 甲 标准 压力小于 42 kPa", ["甲设备", "标准", "压力"], True),
    ("设备 甲 标准 压力小于 42 kPa", ["甲工位", "标准", "压力"], False),
    ("设备 R9700 单卡 解码速度低于 42 tokens/s", ["", "", "生成速度"], True),
    ("设备 R9700 单卡 解码速度 <42 tokens/s", ["", "", "生成速度"], True),
    ("设备 R9700 单卡 解码速度低于 42 tokens/s", ["", "", "提示词处理速度"], False),
    ("设备 R9700 单卡 解码速度低于 42 tokens/s", ["R9700设备", "一卡", "生成速度"], True),
    ("设备 R9700 单卡 解码速度低于 42 tokens/s", ["R9700设备", "一卡", ""], True),
    ("设备 R9700 单卡 解码速度低于 42 tokens/s", ["R9700设备", "双卡", ""], False),
    ("设备 R9700 单卡 解码速度低于 42 tokens/s", ["R9700工位", "一卡", ""], False),
    ("设备 R9700 单卡 解码速度低于 42 tokens/s", ["R9700工位", "一卡", "生成速度"], False),
    ("设备 R9700 单卡 解码速度低于 42 tokens/s", ["R9700XT", "一卡", "生成速度"], False),
    ("设备 R9700 单卡 解码速度低于 42 tokens/s", ["", "双卡", "生成速度"], False),
    ("R9700 · — · 解码速度: 42 tokens/s", ["R9700", "一卡", "生成速度"], True),
    ("R9700 · 单卡 · 解码速度: 42 tokens/s", [], True),
])
def test_unreadable_scope_uses_known_labels_without_inventing_missing_values(fact, scope, expected):
    assert review._affected(fact, [scope]) == expected


@pytest.mark.parametrize("opposing,conflict", [
    ("R9700 · — · 生成速度: 39 tokens/s", True),
    ("R9700设备 · 一卡 · —: 39 tokens/s", True),
    ("R9700 · — · 生成速度: 42 tokens/s", False),
    ("R9700 · 双卡 · 生成速度: 39 tokens/s", False),
    ("工位 R9700 · — · 生成速度: 39 tokens/s", False),
    ("R9700 一卡 生成速度: 39 tokens/s", True),
    ("工位 R9700 一卡 生成速度: 39 tokens/s", False),
])
def test_legible_partial_objection_reuses_the_same_aliases(opposing, conflict):
    readings = ["设备 R9700 · 单卡 · 解码速度: 42 tokens/s", opposing]
    assert review.conflicts(readings, readings) == (set(readings) if conflict else set())


async def test_partial_object_cannot_contradict_a_flat_reading_even_on_the_other_pass():
    flat = "ORIOLE QUIET 排量: +18.60 L/min"
    partial = {"subject": "ORIOLE", "metric": "排量", "value": "31"}
    other = "UNRELATED 排量: 26 L/min"
    for first, second in ((flat, partial), (partial, flat)):
        claim = understand.visual_fact(first)
        results = await review.verify(_source(), [claim, other], paired(_blind(first, second, other), (0, 0), (1, 2)))
        assert results[claim] and not results[other]


async def test_official_restart_cannot_discard_a_first_pass_dispute_when_rechecking_old_claims(monkeypatch):
    source = _source(location="PDF 第 3 页")
    part = understand.extract(source)
    other = _reading(subject="OTHER", condition="")
    understand._interpret(part, _proposal(other, {"subject": "ORIOLE", "value": "unreadable"}))
    part.update(url="https://example.invalid/manual.pdf", name="manual.pdf", sha256="c" * 64)
    held = understand.visual_fact(_reading())
    valid = understand.visual_fact(other)
    record = {"prior": {official.reviews.location(part): [held]}}
    draft = {"_layout": 3, "binding": "d" * 64, "fragments": [part], "overview": "", "state": "ready"}

    def proposals(record, draft):
        for fragment in draft["fragments"]:
            for i, text in enumerate(fragment["pending"]):
                yield fragment, text, {"id": text, "index": i}, "", False

    monkeypatch.setattr(official.reviews, "proposals", proposals)
    monkeypatch.setattr(official, "_original", lambda *_: source)
    with pytest.raises(_Pause):
        await official._review(None, record, "vision", AsyncMock(side_effect=_Pause), draft, lambda: None)
    restored = official._restore(official._checkpoint(draft))
    assert official._valid_draft(restored, record)
    assert not official._valid_draft({**restored, "_cursor": 1, "_proofs": [valid]}, record)
    read = paired(_blind(other, _reading()))
    await official._review(None, record, "vision", read, restored, lambda: None)
    assert "ORIOLE" not in read.await_args_list[0].args[0].keywords["prompt"]
    assert official._valid_draft(restored, record) and restored["_proofs"] == [valid]
    checked, = restored["fragments"]
    assert "_disputed" not in checked and set(checked["deferred"]) == {held}


@pytest.mark.parametrize("bad", [_reading(approved=True), {"value": "28", "unit": "W"}, "999 tokens/s", 12])
def test_unattributed_values_and_forged_keys_do_not_supply_claims(bad):
    part = understand.extract(_source(location="PDF 第 2 页"))
    understand._interpret(part, _proposal(bad))
    assert part["summary"] and not part["pending"] and not part["facts"]


async def test_duplicate_keys_fail_on_either_pass():
    def duplicate(payload):
        return payload.replace('"value":', '"value": "99", "value":')

    with pytest.raises(ValueError):
        understand._interpret(understand.extract(_source()), duplicate(_proposal(_reading())))
    with pytest.raises(ValueError):
        await review.verify(_source(), [understand.visual_fact(_reading())],
                            AsyncMock(return_value=duplicate(_blind(_reading()))))


def test_structured_format_cannot_bypass_a_preexisting_rejection():
    old = "ORIOLE QUIET 排量：+18.60 L/min"
    changed = understand.visual_fact(_reading())
    other = understand.visual_fact(_reading(condition="FAST"))
    assert visual_key(changed) != visual_key(old)
    for candidate, veto in [(changed, old), (old, changed)]:
        part = {"facts": [], "pending": [candidate, other], "rejected": [veto]}
        assert worker._candidates(part) == [other]


async def test_empty_condition_echo_preserves_literal_and_independent_observation(monkeypatch):
    literal = "ORIOLE 排量: +18.60 L/min"
    response = _proposal(_reading(condition=""), _reading())
    monkeypatch.setattr(understand.vision_model, "deep_complete", AsyncMock(return_value=response))
    part = await understand.understand(None, 1, _source(location="PDF 第 2 页", text=literal))
    assert not part["facts"]
    assert part["pending"] == [literal, understand.visual_fact(_reading(condition="")),
                               understand.visual_fact(_reading())]
    assert "_observations" not in part
    assert review.veto_key(understand.visual_fact(_reading(condition=""))) == review.veto_key(literal)


@pytest.mark.parametrize("change", [
    {"subject": "other"}, {"value": "18.60"}, {"unit": "mL/min"}, {"metric": " 排量"},
    {"approved": True}, {"condition": " "}, {"value": 18.6}, {"unit": ""},
])
def test_empty_condition_does_not_hide_conflicting_or_invalid_readings(change):
    literal = "ORIOLE 排量: +18.60 L/min"
    prompt = _proposal({**_reading(condition=""), **change})
    part = understand.extract(_source(text=literal))
    understand._interpret(part, prompt, sent_text=literal)
    assert part["summary"] and not part["facts"] and part["pending"][0] == literal
    assert bool(part["pending"][1:]) == (not (change.keys() & {"metric", "approved", "condition"}))


@pytest.mark.parametrize("sent", ["", "ORIOLE 排量: +18.60 L/mi", "ORIOLE 排量: +18.60 L/min"])
def test_neither_candidate_gains_authority_by_echoing_a_passage(sent):
    literal = "ORIOLE 排量: +18.60 L/min"
    part = understand.extract(_source(text=literal))
    understand._interpret(part, _proposal(_reading(condition="")), sent_text=sent)
    assert part["summary"] and not part["facts"]
    assert part["pending"] == [literal, understand.visual_fact(_reading(condition=""))]
