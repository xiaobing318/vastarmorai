"""Both sources require numbered support, including every native chart measurement."""

from copy import deepcopy
import json
import struct
from unittest.mock import AsyncMock
import zlib

import pytest

from tests.review_responses import official_draft, response, supported
from tests.test_knowledge_files import _picture, _record
from vastarmorai_service_manager.materials_sync import evidence_review as review, knowledge_files, vision_model
from vastarmorai_service_manager.materials_sync.vision import _Pause


def source(text="", **values):
    return {"location": "附件 1", "text": text, "records": [], "image": None, **values}


def part(fragment, candidates, **more):
    return {k: fragment[k] for k in ("location", "text", "records")} | {
        "safety": "allowed", "summary": "私有说明", "pending": candidates, "candidates": candidates, **more,
    }


def read(request):
    assert request.purpose == "align" and request.func is vision_model.deep_complete
    assert request.keywords.get("image") is None and "max_tokens" not in request.keywords
    prompt = request.keywords["prompt"]
    assert "私有说明" not in prompt
    return json.loads(prompt.rsplit("\n", 1)[1])


@pytest.mark.parametrize("official", [False, True])
async def test_review_binds_both_sources_and_requires_numbered_support_for_identical_text(official):
    from vastarmorai_mcp_materials import evidence_projection as projection

    text = "X17 仅适用于室内。"
    doc = source(text)
    proposed = ["X17 只限室内使用。", text]
    draft = part(doc, proposed)
    if official:
        draft.update(url="https://domain.invalid/asset.zip", name="member.txt", sha256="a" * 64)

    async def infer(request):
        payload = read(request)
        request.effort = "low"
        assert payload["候选"] == {"0": proposed[0], "1": text}
        assert payload["证据"] == {"0": text}
        return response((1, 0, "uncertain"), (0, 0))

    result = await review.verify_part(draft, doc, "", proposed, infer, origin="b" * 64)
    assert draft["actualByStage"]["verify"] == "low"
    assert not result[proposed[0]] and result[text]
    first, second = draft["proofs"]
    assert first["kind"] == "fact" and first["index"] == first["evidence"] == 0
    assert first["origin"] == projection.origin(draft, "b" * 64)
    assert first["digest"] == projection.digest(proposed[0]) and first["location"] == draft["location"]
    assert first["decision"] == "supported" and second["decision"] == "uncertain"
    assert first["stage"] == "verify" and first["effort"] == "low" and len(first["input"]) == 64


async def test_copying_the_alignment_format_example_cannot_publish_a_verbatim_candidate():
    from vastarmorai_service_manager.materials_sync.pipeline.review import ALIGN

    # Exercise the exact sample received by a model that merely copies the requested format.
    sample, _ = json.JSONDecoder().raw_decode(ALIGN[ALIGN.index("{"):])
    text = "冷却介质为水。"
    doc = source(text)
    draft = part(doc, [text], literalCount=1)

    async def echo(request):
        assert request.purpose == "align" and ALIGN in request.keywords["prompt"]
        return json.dumps(sample)

    result = await review.verify_part(draft, doc, "", [text], echo)
    assert result[text] and draft["proofs"][0]["decision"] == "uncertain"
    assert not draft.get("approved")


async def test_pixels_are_blind_then_independent_numbered_evidence_can_support_paraphrases():
    doc = source(image=b"frame")
    proposals = ["R740 采用风冷散热", "A14 支持热插拔"]
    draft = part(doc, proposals)
    events = []

    async def infer(request):
        events.append(request.purpose)
        if request.purpose == "verify":
            assert request.keywords["image"] == doc["image"]
            assert all(label not in request.keywords["prompt"] for label in ("私有说明", "R740", "A14"))
            return json.dumps({"blocked": False, "facts": ["A14 支持热插拔", "R740 由风扇冷却"]})
        assert read(request)["证据"]["1"] == "R740 由风扇冷却"
        return response((0, 1), (1, 0, "conflict"))

    result = await review.verify_part(draft, doc, "vision", proposals, infer)
    assert events == ["verify", "align"]
    assert not result[proposals[0]] and result[proposals[1]]
    assert [proof["evidence"] for proof in draft["proofs"]] == [1, 0]


@pytest.mark.parametrize("wrong", ["R741 ECO 额定功率 18 W", "R740 MAX 额定功率 18 W",
                                     "R740 ECO 额定功率 18 kW", "R740 ECO 额定功率 17 W",
                                     "R740 ECO 不支持额定功率 18 W", "R740 额定功率 18 W"])
async def test_conflicts_cannot_be_overridden_by_an_alignment_vote(wrong):
    original = "R740 ECO 额定功率 18 W"
    doc = source(image=b"pixels")
    infer = AsyncMock(side_effect=[json.dumps({"blocked": False, "facts": [original]}), response((0, 0))])
    assert (await review.verify(doc, [wrong], infer))[wrong]


@pytest.mark.parametrize("official", [False, True])
@pytest.mark.parametrize("original,claim", [
    ("A 支持快充，B 不支持快充。", "A 不支持快充，B 支持快充。"),
    ("白鹭可快速充电，黄鹂无法快速充电。", "白鹭不支持快充，黄鹂支持快充。"),
    ("A 支持快充而 B 不支持快充。", "A 不支持快充而 B 支持快充。"),
    ("A 支持快充 B 不支持快充。", "A 不支持快充 B 支持快充。"),
    ("A supports charging, B does not support charging.", "A does not support charging, B supports charging."),
    ("甲支持快充但不支持无线充电。", "甲不支持快充但支持无线充电。"),
    ("甲支持快充且不支持无线充电", "甲不支持快充且支持无线充电"),
    ("甲支持快充并且不支持无线充电", "甲不支持快充并且支持无线充电"),
    ("甲支持快充且不支持无线充电", "甲支持无线充电且不支持快充"),
])
async def test_a_positive_model_vote_cannot_swap_the_negated_subject(monkeypatch, official, original, claim):
    from vastarmorai_mcp_materials import evidence_projection
    from vastarmorai_service_manager.materials_sync import knowledge_worker, official_understanding

    doc = source(original)
    draft = part(doc, [claim], visual=False)
    infer = AsyncMock(return_value=response((0, 0)))
    binding = "b" * 64
    if official:
        draft.update(url="https://example.invalid/manual.pdf", name="manual.pdf", sha256="c" * 64)
        copy = official_draft(monkeypatch, draft, doc, binding)
        await official_understanding._review(None, {}, "", infer, copy, lambda: None)
        draft, = copy["fragments"]
        assert not copy.get("_proofs")
    else:
        draft["owner"] = "library-entry"
        await knowledge_worker._verify(draft, doc, "", infer, binding, None)
        assert not draft["automatic"] and draft["pending"] == [claim]
    infer.assert_awaited_once()
    assert draft["proofs"][0]["decision"] == "conflict"
    assert not evidence_projection.approved(draft, binding)


@pytest.mark.parametrize("official", [False, True])
@pytest.mark.parametrize("original,claim,accepted", [
    ("甲压力小于 12 kPa，乙压力大于 30 kPa", "甲压力大于 12 kPa，乙压力小于 30 kPa", False),
    ("甲压力小于 12 kPa，乙压力大于 30 kPa", "乙压力小于 12 kPa，甲压力大于 30 kPa", False),
    ("甲压力小于 12 kPa，乙压力大于 30 kPa", "甲压力 < 12 kPa，乙压力 > 30 kPa", True),
    ("甲压力小于 12 kPa，乙压力大于 30 kPa", "乙压力 > 30 kPa，甲压力 < 12 kPa", True),
    ("甲压力不超过 12 kPa，乙压力至少 30 kPa", "甲压力 ≤12 kPa，乙压力 >=30 kPa", True),
    ("甲压力不超过 12 kPa，乙压力至少 30 kPa", "甲压力 <12 kPa，乙压力 >=30 kPa", False),
    ("A机功率小于 20 W，B机功率 10 W", "A机功率 20 W，B机功率小于 10 W", False),
    ("A机功率小于 20 W，B机功率 10 W", "A机功率 <20 W，B机功率 10 W", True),
    ("甲机功率小于 20 W，乙机功率 30 W", "乙机功率小于 20 W，甲机功率 30 W", False),
    ("甲压力为 12 kPa，乙压力为 30 kPa", "乙压力为 12 kPa，甲压力为 30 kPa", False),
    ("甲压力 12 kPa，乙压力 30 kPa", "乙压力 12 kPa，甲压力 30 kPa", False),
    ("甲压力12 kPa，乙压力30 kPa", "乙压力12 kPa，甲压力30 kPa", False),
    ("甲压力12kPa，乙压力30kPa", "乙压力为 30 kPa，甲压力为 12 kPa", True),
    ("甲压力为 12 kPa，乙压力等于 30 kPa", "乙压力 = 30 kPa，甲压力：12 kPa", True),
    ("甲机功率小于 20 W，乙机功率 30 W", "乙机功率为 30 W，甲机功率 <20 W", True),
    ("甲机 · 标准 · 延迟最大值: 99 ms", "甲机 · 标准 · 延迟最小值: 99 ms", False),
    ("甲机 · 标准 · 延迟最大值: 99 ms", "甲机 · 标准 · 延迟峰值: 99 ms", True),
    ("甲机流量最小值为 99 L/min", "甲机流量为 99 L/min", False),
    ("标准模式下，甲压力12 kPa", "甲压力12 kPa", False),
    ("标准模式下，甲压力12 kPa，乙状态正常", "甲压力12 kPa，乙状态正常", False),
    ("标准模式下，甲压力12 kPa，乙状态正常", "节能模式下，甲压力12 kPa，乙状态正常", False),
    ("标准模式下，甲压力12 kPa，乙状态正常", "标准模式下，甲压力为 12 kPa，乙状态正常", True),
    ("标准模式下，甲支持快充", "节能模式下，甲支持快充", False),
    ("标准模式下，甲压力12 kPa", "节能模式下，甲压力为 12 kPa", False),
    ("标准模式下，甲压力小于 12 kPa", "节能模式下，甲压力 <12 kPa", False),
    ("标准模式下，甲压力小于 12 kPa", "在标准模式下，甲压力 <12 kPa", True),
    ("标准模式下，甲压力12 kPa", "标准模式下，乙压力12 kPa", False),
    ("甲机标准模式压力 12 kPa", "甲机节能模式压力 12 kPa", False),
    ("标准模式下，甲压力12 kPa，节能模式下，乙压力12 kPa",
     "标准模式下，乙压力12 kPa，节能模式下，甲压力12 kPa", False),
    ("标准模式下，甲压力12 kPa，节能模式下，甲压力12 kPa",
     "标准模式下，甲压力12 kPa，标准模式下，甲压力12 kPa", False),
    ("标准模式下，甲入口压力12 kPa，节能模式下，甲出口压力12 kPa",
     "节能模式下，甲入口压力12 kPa，标准模式下，甲出口压力12 kPa", False),
    ("甲机 · 标准模式 · 压力: 12 kPa", "乙机 · 标准模式 · 压力: 12 kPa", False),
    ("甲机 · 标准模式 · 压力: 12 kPa", "甲机 · 节能模式 · 压力: 12 kPa", False),
    ("R9700 · 单卡 · 总吞吐量: 42 tokens/s", "R9700 · 双卡 · 总吞吐量: 42 tokens/s", False),
    ("R9700 · 单卡 · 总吞吐量: 42 tokens/s", "R9700 · 一卡 · 总吞吐量: 42 tokens/s", True),
    ("R9700 · 单卡 · 总吞吐量: 42 tokens/s", "R9700 · — · 总吞吐量: 42 tokens/s", False),
    ("R9700 · 单卡 · 提示词处理速度: 42 tokens/s", "R9700 · 单卡 · 解码速度: 42 tokens/s", False),
    ("R9700 · 单卡 · 解码速度: 42 tokens/s", "R9700 · 单卡 · 速度: 42 tokens/s", False),
    ("R9700 · 单卡 · 总吞吐量: 42 tokens/s", "R9700 · 单卡 · 输出吞吐量: 42 tokens/s", False),
    ("R9700 · 单卡 · 输出吞吐量: 42 tokens/s", "R9700 · 单卡 · 吞吐量: 42 tokens/s", False),
    ("R9700 · 单卡 · 提示词处理速度: 42 tokens/s", "R9700 · 一卡 · 预填充速度: 42 tokens/s", True),
    ("R9700 · 单卡 · 解码速度: 42 tokens/s", "R9700 · 单卡 · 生成速度: 42 tokens/s", True),
    ("R9700 · 单卡 · 延迟: 42 ms", "R9700 · 单卡 · 时延: 42 ms", True),
    ("设备 甲 · 标准 · 压力: 12 kPa", "工位 甲 · 标准 · 压力: 12 kPa", False),
    ("甲工位 · 标准 · 压力: 12 kPa", "设备 甲 · 标准 · 压力: 12 kPa", False),
    ("甲设备 · 标准 · 压力: 12 kPa", "设备 甲 · 标准 · 压力: 12 kPa", True),
    ("甲设备 · 标准 · 压力: 12 kPa", "甲 · 标准 · 压力: 12 kPa", True),
    ("甲 · 标准 · 压力: 12 kPa", "工位 甲 · 标准 · 压力: 12 kPa", True),
    ("机型 甲 · 标准 · 压力: 12 kPa", "甲机型 · 标准 · 压力: 12 kPa", True),
    ("R9700 · 单卡 · 平均解码速度: 42 tokens/s", "R9700 · 一卡 · 生成速度: 42 tokens/s", False),
    ("R9700 · 单卡 · 首字延迟: 42 ms", "R9700 · 一卡 · 平均时延: 42 ms", False),
    ("R9700 · 单卡 · 解码速度最大值: 42 tokens/s", "R9700 · 一卡 · 生成速度峰值: 42 tokens/s", True),
    ("R9700 单卡 解码速度 42 tokens/s", "R9700 一卡 生成速度为 42 tokens/s", True),
    ("设备 甲 压力 12 kPa", "设备 乙 压力 12 kPa", False),
    ("设备甲压力为12 kPa", "设备乙压力为12 kPa", False),
    ("设备甲压力为12 kPa", "设备甲压力等于 12 kPa", True),
    ("设备 甲压力 12 kPa", "设备 乙压力 12 kPa", False),
    ("设备 甲 压力 12 kPa", "工位 甲 压力 12 kPa", False),
    ("设备 甲 压力 12 kPa", "设备 甲 压力 -12 kPa", False),
    ("设备 甲 压力 12 kPa", "甲设备的压力为 12 Pa", False),
    ("压力 12 kPa", "设备 甲 压力 12 kPa", False),
    ("设备 甲 压力 12 kPa", "压力 12 kPa", False),
    ("工位 白鹭 入口压力 12 kPa", "工位 黄鹂 入口压力 12 kPa", False),
    ("型号 海鸥 额定功率 12 W", "型号 飞燕 额定功率 12 W", False),
    ("设备 甲 压力 12 kPa", "甲设备的压力为 12 kPa", True),
    ("设备 甲 压力 12 kPa", " 设备  甲   压力为 12 kPa ", True),
    ("设备 甲 压力 12 kPa，设备 乙 流量 12 L/min", "设备 乙 压力 12 kPa，设备 甲 流量 12 L/min", False),
    ("设备 甲 压力 12 kPa，设备 乙 流量 12 L/min", "乙设备的流量为 12 L/min，甲设备的压力为 12 kPa", True),
    ("甲机适用于室内", "甲机适用于室外", False),
    ("甲机适用范围：标准版", "甲机适用范围：专业版", False),
    ("甲机适用于室内，乙机适用于室外", "甲机适用于室外，乙机适用于室内", False),
    ("甲机仅适用于室内", "甲机只限室内使用", True),
    ("设备 X17 仅适用于室内", "工位 X17 仅适用于室内", False),
    ("设备 甲 仅适用于室内", "工位 甲 仅适用于室内", False),
    ("甲设备仅适用于室内", "甲工位只限室内使用", False),
    ("设备 甲 仅适用于室内", "甲设备只限室内使用", True),
    ("设备 X17 仅适用于室内", "X17 只限室内使用", True),
    ("甲仅适用于室内", "工位 甲 仅适用于室内", True),
    ("冷却器仅适用于设备 甲", "冷却器只限甲工位使用", False),
    ("冷却器仅适用于设备 甲", "冷却器只限甲设备使用", True),
    ("冷却器仅适用于设备 甲", "冷却器只限甲使用", True),
    ("设备甲仅适用于室内，工位甲仅适用于室外", "工位甲仅适用于室内，设备甲仅适用于室外", False),
    ("CEDAR · Water at 20 C, ECO · FLOW: 32 L/min", "CEDAR · ECO, Water at 20 C · FLOW: 32 L/min", True),
    ("CEDAR · Water at 20 C, ECO · FLOW: 32 L/min", "CEDAR · ECO, Water at -20 C · FLOW: 32 L/min", False),
    ("CEDAR · Water at 20 C, ECO · FLOW: 32 L/min", "CEDAR · ECO, Water at 20 C · FLOW: 32 L/h", False),
    ("CEDAR · Water at 20 C, ECO · FLOW: 32 L/min", "CEDAR · ECO, Water at 20 C · FLOW: -32 L/min", False),
    ("CEDAR · Water at 20 C, ECO · FLOW: 32 L/min", "CEDAR · ECO, Water at 20 C · FLOW: 32.0 L/min", False),
    ("CEDAR · Water at 20 C, ECO · FLOW: 32 L/min", "CEDAR · ECO, Water at 20 C · FLOW MAX: 32 L/min", False),
    ("CEDAR · Water < 20 C, ECO · FLOW: 32 L/min", "CEDAR · ECO, Water > 20 C · FLOW: 32 L/min", False),
    ("CEDAR · Water at 20 C, ECO · FLOW: 32 L/min", "CEDAR · ECO, Air at 20 C · FLOW: 32 L/min", False),
    ("CEDAR · Water at 20 C, ECO · FLOW: 32 L/min", "CEDAR · ECO, Water at 20 C, ECO · FLOW: 32 L/min", False),
    ("甲支持快充且不支持无线充电", "甲支持快充并且不支持无线充电", True),
])
async def test_blind_comparison_binds_operators_to_their_subject_and_number(monkeypatch, official,
                                                                          original, claim, accepted):
    from vastarmorai_mcp_materials import evidence_projection
    from vastarmorai_service_manager.materials_sync import knowledge_worker, official_understanding

    doc = source(image=b"picture")
    draft = part(doc, [claim], visual=True, literalCount=0)
    infer = AsyncMock(side_effect=[json.dumps({"blocked": False, "facts": [original]}), response((0, 0))])
    binding = "b" * 64
    if official:
        draft.update(url="https://example.invalid/leaf.png", name="leaf.png", sha256="c" * 64)
        copy = official_draft(monkeypatch, draft, doc, binding)
        await official_understanding._review(None, {}, "vision", infer, copy, lambda: None)
        draft, = copy["fragments"]
        assert bool(copy.get("_proofs")) == accepted
    else:
        draft["owner"] = "library-entry"
        await knowledge_worker._verify(draft, doc, "vision", infer, binding, None)
        assert bool(draft["automatic"]) == accepted
    assert [call.args[0].purpose for call in infer.await_args_list] == ["verify", "align"]
    assert draft["proofs"][0]["decision"] == ("supported" if accepted else "conflict")
    assert bool(evidence_projection.approved(draft, binding)) == accepted


async def test_reordered_conditions_need_positive_support_and_keep_other_modes_independent():
    source_rows = ["CEDAR · Water at 20 C, ECO · FLOW: 32 L/min", "CEDAR · Water at 20 C, BOOST · FLOW: 64 L/min"]
    proposed = ["CEDAR · ECO, Water at 20 C · FLOW: 32 L/min", "CEDAR · BOOST, Water at 20 C · FLOW: 64 L/min"]
    blind = json.dumps({"blocked": False, "facts": source_rows})
    for status in ("uncertain", "conflict", "supported"):
        model = AsyncMock(side_effect=[blind, response((0, 0, status), (1, 1))])
        outcome = await review.verify(source(image=b"figure"), proposed, model)
        assert bool(outcome[proposed[0]]) == (status != "supported") and not outcome[proposed[1]]


def test_reordered_measurements_contradict_only_the_same_complete_series():
    first = "CEDAR · Water at 20 C, ECO · FLOW: 32 L/min"
    contrary = "CEDAR · ECO, Water at 20 C · FLOW: 78 L/min"
    safe = "CEDAR · BOOST, Water at 20 C · FLOW: 54 L/min"
    other = "MAPLE · ECO, Water at 20 C · FLOW: 99 L/min"
    readings = [first, contrary, safe, other]
    assert review.conflicts(readings, readings) == {first, contrary}
    assert review.conflicts(readings, [first, safe, other]) == {first}
    assert review.conflicts(readings, [contrary, safe, other]) == {contrary}


def test_missing_role_does_not_merge_two_explicit_objects():
    device = "设备 甲 · 标准 · 压力: 12 kPa"
    station = "甲工位 · 标准 · 压力: 18 kPa"
    unnamed = "甲 · 标准 · 压力: 12 kPa"
    rows = [device, station, unnamed]
    assert review.conflicts(rows, rows) == {station, unnamed}
    assert not review.conflicts(rows, [device])


@pytest.mark.parametrize("other,conflict", [
    ("甲机 标准 压力小于 12 kPa", True), ("甲机 标准 压力 12 kPa", True),
    ("甲机 标准 压力为 12 kPa", True), ("甲机 标准 压力: 12 kPa", True),
    ("甲机 标准 压力 20 kPa", False), ("甲机 标准 压力为 20.0 kPa", False),
    ("甲机 标准 压力等于 2e1 kPa", False), ("甲机 标准 压力 ≤20 kPa", False),
    ("甲机 节能 压力 12 kPa", False), ("甲机 标准 压力小于 12 Pa", False),
])
def test_structured_measurement_preserves_complete_flat_label_and_unit(other, conflict):
    claim = "甲机 · 标准 · 压力: 20 kPa"
    rows = [claim, other]
    assert review.conflicts(rows, rows) == (set(rows) if conflict else set())
    assert review.conflicts(rows, [claim]) == ({claim} if conflict else set())
    assert review.conflicts(rows, [other]) == ({other} if conflict else set())


def test_clause_polarity_is_bound_across_the_original_without_losing_qualifiers():
    claim = "A 支持快充，B 不支持快充"
    contrary = "A 不支持快充，B 支持快充"
    safe = "C 支持快充"
    assert review.conflicts([claim, contrary, safe], [claim, contrary, safe]) == {claim, contrary}
    assert review.conflicts([claim, "B 支持快充"], [claim, "B 支持快充"]) == {claim, "B 支持快充"}
    qualified = [f"在标准模式下，{claim}", f"在节能模式下，{contrary}"]
    assert not review.conflicts(qualified, qualified)


@pytest.mark.parametrize("first,second,conflict", [
    ("低于 12 W", "低于 30 W", False), ("至多 30 W", "至少 12 W", False),
    ("不高于 12 W", "不少于 12 W", False), ("高于 12 W", "至多 12 W", True),
    ("不低于 12 kPa", "小于 12 kPa", True), ("小于 12 kPa", "不低于 30 Pa", False),
])
def test_named_bounds_intersect_instead_of_claiming_an_exact_reading(first, second, conflict):
    readings = ["装置 A " + text for text in (first, second)]
    assert review.conflicts(readings, readings) == (set(readings) if conflict else set())


@pytest.mark.parametrize("link", ["为", "等于", ":", "：", "=", "＝", " ", ""])
@pytest.mark.parametrize("prefix,suffix", [("", ""), ("标准模式下，", ""), ("", "，乙状态正常")])
@pytest.mark.parametrize("omitted", [False, True])
def test_exact_pressure_can_contradict_another_page_on_either_path(monkeypatch, link, prefix, suffix, omitted):
    _check_pages(monkeypatch, omitted, f"{prefix}甲压力小于 12 kPa", f"{prefix}甲压力{link}20 kPa{suffix}", True)


@pytest.mark.parametrize("omitted", [False, True])
@pytest.mark.parametrize("limit,other,conflict", [
    ("标准模式下，甲压力小于 12 kPa", "在标准模式下，甲压力为 20 kPa", True),
    ("标准模式下，甲压力不超过 12 kPa", "在标准模式下，甲压力为 12 kPa", False),
    ("标准模式下，甲压力小于 12 kPa", "在节能模式下，甲压力为 20 kPa", False),
    ("标准模式下，甲压力小于 12 kPa", "在标准模式下，乙压力为 20 kPa", False),
    ("标准模式下，甲压力小于 12 kPa", "在标准模式下，甲压力为 20 Pa", False),
    ("标准模式下，甲压力小于 12 kPa", "在标准模式下，甲压差为 20 kPa", False),
    ("标准模式下，甲压力小于 12 kPa", "甲 · 在标准模式下 · 压力: 20 kPa", True),
    ("甲机 · 标准模式 · 压力: 20 kPa", "在标准模式下，甲机 压力小于 12 kPa", True),
    ("设备 甲 压力小于 12 kPa", "甲设备的压力为 20 kPa", True),
    ("设备 甲 压力小于 12 kPa", "工位 甲 压力为 20 kPa", False),
    ("设备甲压力小于 12 kPa", "设备甲压力为 20 kPa", True),
    ("设备甲压力小于 12 kPa", "设备乙压力为 20 kPa", False),
    ("单卡下，R9700总吞吐量小于 40 tokens/s", "R9700 · 一卡 · 总吞吐量: 42 tokens/s", True),
    ("R9700 单卡 总吞吐量小于 40 tokens/s", "R9700 · 一卡 · 总吞吐量: 42 tokens/s", True),
    ("R9700 单卡 总吞吐量小于 40 tokens/s", "R9700 · 双卡 · 总吞吐量: 42 tokens/s", False),
    ("R9700 单卡 总吞吐量小于 40 tokens/s", "R9700 · 一卡 · 输出吞吐量: 42 tokens/s", False),
    ("R9700 单卡 总吞吐量小于 40 tokens/s", "R9800 · 一卡 · 总吞吐量: 42 tokens/s", False),
    ("R9700 · 单卡 · 总吞吐量: 40 tokens/s", "R9700 · 一卡 · 总吞吐量: 42 tokens/s", True),
    ("R9700 · 单卡 · 解码速度: 40 tokens/s", "R9700 · 一卡 · 提示词处理速度: 42 tokens/s", False),
    ("R9700 · 单卡 · 解码速度: 40 tokens/s", "R9700 · 单卡 · 生成速度: 42 tokens/s", True),
    ("R9700 · 单卡 · 解码速度: 40 tokens/s", "R9700 · 一卡 · 生成速度: 42 tokens/s", True),
    ("R9700 · 单卡 · 解码速度: 40 tokens/s", "R9700 一卡 生成速度为 42 tokens/s", True),
    ("R9700 单卡 解码速度低于 40 tokens/s", "R9700 · 一卡 · 生成速度: 42 tokens/s", True),
    ("R9700 单卡 解码速度低于 40 tokens/s", "R9700 一卡 生成速度为 42 tokens/s", True),
    ("R9700 · 单卡 · 解码速度: 40 tokens/s", "R9700 · 一卡 · 生成速度: 40 tokens/s", False),
    ("R9700 · 单卡 · 解码速度: 40 tokens/s", "R9700 · 单卡 · 生成速度: 42 tokens/min", True),
    ("R9700 · 单卡 · 解码速度: 40 tokens/s", "R9700 · 一卡 · 生成速度: 40 tokens/min", True),
    ("R9700 · 单卡 · 解码速度: 40 tokens/s", "R9700 一卡 生成速度低于 42 tokens/min", False),
    ("R9700 单卡 解码速度 40 tokens/s", "R9700 一卡 生成速度 42 tokens/min", False),
    ("R9700 · 单卡 · 解码速度: 40 tokens/s", "R9700 · 双卡 · 生成速度: 42 tokens/s", False),
    ("R9700 · 单卡 · 解码速度: 40 tokens/s", "R9700 · 一卡 · 平均生成速度: 42 tokens/s", False),
    ("R9700 · 单卡 · 平均解码速度: 40 tokens/s", "R9700 · 一卡 · 平均生成速度: 42 tokens/s", True),
    ("R9700 · 单卡 · 提示词处理速度: 40 tokens/s", "R9700 · 一卡 · 预填充速度: 42 tokens/s", True),
    ("R9700 · 单卡 · 解码速度最大值: 40 tokens/s", "R9700 · 一卡 · 生成速度峰值: 42 tokens/s", True),
    ("R9700 · 单卡 · 解码速度最大值: 40 tokens/s", "R9700 · 一卡 · 生成速度中位数: 42 tokens/s", False),
    ("R9700 · 单卡 · 首字延迟: 40 ms", "R9700 · 一卡 · 平均时延: 42 ms", False),
    ("设备 甲 · 标准 · 压力: 12 kPa", "甲设备 · 标准 · 压力: 20 kPa", True),
    ("设备 甲 · 标准 · 压力: 12 kPa", "甲 · 标准 · 压力: 20 kPa", True),
    ("甲 · 标准 · 压力: 12 kPa", "设备 甲 · 标准 · 压力: 20 kPa", True),
    ("设备 甲 · 标准 · 压力: 12 kPa", "甲设备 标准 压力为 20 kPa", True),
    ("设备 甲 · 标准 · 压力: 12 kPa", "工位 甲 · 标准 · 压力: 20 kPa", False),
    ("设备 甲 · 标准 · 压力: 12 kPa", "工位 甲 标准 压力为 20 kPa", False),
])
def test_scoped_readings_across_pages_on_either_path(monkeypatch, omitted, limit, other, conflict):
    _check_pages(monkeypatch, omitted, limit, other, conflict)


def _check_pages(monkeypatch, omitted, limit, outside, conflict):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from vastarmorai_service_manager.materials_sync import knowledge_worker, reviews

    original = {"name": "rig.pdf", "sha256": "d" * 64, "url": "https://example.invalid/rig.pdf"}
    pages = [dict(original, location=f"PDF 第 {i} 页", text=text, automatic=[text], facts=[text],
                  approved=[text], pending=[]) for i, text in enumerate([limit, outside], 1)]
    included = pages[:1] if omitted else pages
    copy = {"fragments": included, "skipped": pages[1:] if omitted else []}
    candidates = [(row, row["text"], {"id": row["text"]}, "", False) for row in included]
    verified = {row["text"] for row in included}
    blocked = reviews._conflicting(copy, candidates, verified, [])
    if omitted:
        monkeypatch.setattr(reviews, "proposals", lambda *_: candidates)
        monkeypatch.setattr(reviews.database, "reader", lambda _: nullcontext())
        monkeypatch.setattr(reviews.cache, "original", lambda *_: b"pdf")
        monkeypatch.setattr(reviews, "iter_fragments", lambda *args, **kwargs: (page for page in pages))
        blocked.update(reviews.omitted_conflicts(SimpleNamespace(path=""), {}, copy, verified, lambda: False))
    assert blocked == (verified if conflict else set())
    knowledge_worker._defer_conflicts(included, [outside] if omitted else [])
    for row in included:
        assert row["automatic"] == ([] if conflict else [row["text"]])
        assert row["pending"] == ([row["text"]] if conflict else [])


@pytest.mark.parametrize("other", [
    "甲压力为 11 kPa", "甲压力：12 kPa", "甲压力等于 20 Pa", "乙压力 = 20 kPa",
    "甲高速压力 20 kPa", "甲压力约为 20 kPa", "甲压力不等于 20 kPa", "甲压力为 Q20",
    "甲压力约20 kPa", "甲压力20", "甲压力20 Pa", "高速模式下，甲压力20 kPa",
    "A1=设备\tB1=甲压力\nA3=型号\tB3=20 kPa", "甲 · 高速 · 压力: 20 kPa",
])
def test_equality_keeps_exact_boundaries_conditions_and_units(other):
    claims = ["甲压力不超过 12 kPa", other]
    assert not review.conflicts(claims, claims)


@pytest.mark.parametrize("limit,other", [
    ("标准模式下，甲压力小于 12 kPa", "节能模式下，甲压力20 kPa"),
    ("当阀门关闭时，甲压力小于 12 kPa", "当阀门打开时，甲压力20 kPa，乙状态正常"),
    ("在标准模式下，甲压力小于 12 kPa", "甲压力20 kPa"),
])
def test_named_quantity_does_not_borrow_a_different_precondition(limit, other):
    assert not review.conflicts([limit, other], [limit, other])


@pytest.mark.parametrize("text", ["型号20A", "设备编号20 W", "序列号20B", "甲压力约20 kPa", "甲压力20"])
def test_unqualified_codes_and_approximate_values_do_not_form_single_point_intervals(text):
    assert not review.constraints.named_bounds(text)


def test_trailing_prose_can_veto_without_becoming_a_reordered_equivalent():
    text = "甲压力为 20 kPa，乙状态正常"
    assert not review.constraints.named_bounds(text)
    assert review.conflicts(["甲压力小于 12 kPa", text], ["甲压力小于 12 kPa"]) == {"甲压力小于 12 kPa"}


@pytest.mark.parametrize("first,second,conflict", [
    ("延迟最大值", "延迟最小值", True), ("延迟中位数", "延迟上限", True),
    ("延迟最大值", "延迟峰值", False), ("延迟中位数", "延迟", True),
])
def test_structured_image_metric_preserves_statistic_without_native_records(first, second, conflict):
    left, right = (f"甲机 · 标准 · {metric}: 99 ms" for metric in (first, second))
    assert review.constraints.inconsistent(left, right) == conflict


async def test_semantic_vote_can_keep_a_paraphrase_with_the_same_negated_subject():
    claim = "A 支持快充，B 不支持快充"
    doc = source("A 可使用快速充电；B 无法使用快速充电。")
    outcomes = await review.verify(doc, [claim], AsyncMock(return_value=response((0, 0))))
    assert not outcomes[claim]


async def test_unreviewed_or_reassigned_row_is_not_supported_even_for_identical_text():
    header = "型号\t温度"
    item = "A11\t15 ℃"
    doc = source("\n".join([header, item, item, item]), tableHeader=header, location="CSV 行 1–4")
    values = [header + "\n" + item] * 3
    draft = part(doc, values, rows=[2, 3, 4])
    infer = AsyncMock(return_value=response((0, 2), (1, 1)))
    result = await review.verify_part(draft, doc, "", values, infer)
    assert result[values[0]]
    assert [p["row"] for p in draft["proofs"]] == [2, 3, 4]
    assert [p["decision"] for p in draft["proofs"]] == ["conflict", "supported", "uncertain"]


def chart(size):
    png = _picture()
    doc = next(knowledge_files.iter_fragments("chart.png", _record(png)))
    native, = doc["records"]
    records = [dict(native, concurrency=i + 1) for i in range(size)]
    chunk = b"tEXtRecords\0" + json.dumps(records).encode()
    png = png[:-12] + struct.pack(">I", len(chunk) - 4) + chunk + struct.pack(">I", zlib.crc32(chunk)) + png[-12:]
    doc = next(knowledge_files.iter_fragments("chart.png", png))
    assert doc["records"] == records
    return doc


async def test_records_use_reopened_source_and_resume_only_unfinished_batches():
    doc = chart(103)
    draft = part(doc, [])
    sent = []
    saved = {}
    blind = []

    async def save(current):
        saved.update(deepcopy(current))

    async def generate(request):
        if request.purpose == "verify":
            blind.append(request.keywords["image"])
            assert "median" not in request.keywords["prompt"]
            return '{"blocked":false,"facts":[]}'
        payload = read(request)
        assert 0 < len(payload["候选"]) < len(doc["records"])
        assert payload["证据"] == payload["候选"]
        ids = payload["原序号"]
        assert [doc["records"][i] for i in ids] == list(payload["证据"].values())
        if sent and len(sent) == 1:
            sent.append([])
            raise _Pause
        sent.append(ids)
        return response(*((i, i, "conflict" if n == 0 else "supported") for i, n in enumerate(ids) if n < 102))

    generate.context = 8192
    with pytest.raises(_Pause):
        await review.verify_part(draft, doc, "v", [], generate, origin="c" * 64, checkpoint=save)
    assert "_review" in saved and not saved.get("proofs")
    resumed = json.loads(json.dumps(saved))
    await review.verify_part(resumed, doc, "v", [], generate, origin="c" * 64, checkpoint=save)
    assert "_review" not in resumed
    assert blind == [doc["image"]] and [i for batch in sent for i in batch] == list(range(103))
    assert [proof["index"] for proof in resumed["proofs"]] == list(range(103))
    assert [proof["decision"] for proof in resumed["proofs"]] == ["conflict", *(["supported"] * 101), "uncertain"]


async def test_unbound_or_conflicting_native_record_cannot_be_confirmed():
    doc = chart(3)
    changed = deepcopy(part(doc, []))
    changed["records"][1]["model"] = "different"
    with pytest.raises(ValueError):
        await review.verify_part(changed, doc, "vision", [], AsyncMock())
    doc["records"][0] = dict(doc["records"][1], maximum=60, median=56)
    draft = part(doc, [])

    async def generate(request):
        if request.purpose == "verify":
            return '{"blocked":false,"facts":[]}'
        return supported(request)

    await review.verify_part(draft, doc, "vision", [], generate)
    assert [p["decision"] for p in draft["proofs"]] == ["conflict", "conflict", "supported"]


@pytest.mark.parametrize("mutation", ["level", "execution", "context", "record", "origin", "corruption"])
async def test_restarted_batches_are_bound_to_content_execution_and_request(mutation):
    doc = chart(42)
    draft = part(doc, [])
    saved = {}
    calls = []
    level, execution, original = "high", "A", "f" * 64

    async def save(current):
        saved.update(deepcopy(current))

    async def infer(request):
        if request.purpose == "verify":
            return '{"blocked":false,"facts":[]}'
        calls.append(read(request)["原序号"])
        if len(calls) == 2:
            raise _Pause
        return supported(request)

    infer.effort = lambda _: level
    infer.execution_for = lambda purpose: {"visual": execution, "stage": purpose}
    with pytest.raises(_Pause):
        await review.verify_part(draft, doc, "same-model", [], infer, origin=original, checkpoint=save)
    assert saved["actualByStage"]["verify"] == level
    if mutation == "level":
        level = "low"
    elif mutation == "execution":
        execution = "B"
    elif mutation == "context":
        infer.context = 20480
    elif mutation == "record":
        doc["records"][0]["concurrency"] = 200
        saved["records"] = doc["records"]
    elif mutation == "origin":
        original = "c" * 64
    else:
        reply = list(saved["_review"]["replies"].values())[-1]
        reply["reply"] = response((0, 0, "conflict"))
    restored = deepcopy(saved)
    await review.verify_part(restored, doc, "same-model", [], infer, origin=original, checkpoint=save)
    assert calls[2] == calls[0]
    assert all(p["effort"] == level and p["decision"] == "supported" for p in restored["proofs"])


async def test_long_originals_are_reviewed_complete_while_generated_facts_remain_bounded():
    literal = "一段保留全部限定条件的文字" * 55
    extra = literal + "另加推论"
    doc = source(literal)
    draft = part(doc, [literal, extra], literalCount=1)
    infer = AsyncMock(return_value=response((0, 0)))
    outcomes = await review.verify_part(draft, doc, "", [literal, extra], infer)
    assert not outcomes[literal] and outcomes[extra]
    infer.assert_awaited_once()
    payload = read(infer.await_args.args[0])
    assert payload["候选"] == payload["证据"] == {"0": literal}


async def test_independent_pixels_veto_a_native_measurement_even_after_positive_vote():
    doc = chart(2)
    draft = part(doc, [])
    blind = json.dumps({"blocked": False, "facts": [
        dict(subject="PRO R1", condition="并发 2", metric="总吞吐量", value="99", unit="tokens/s"),
    ]})
    infer = AsyncMock(side_effect=[blind, response((0, 0), (1, 1))])
    await review.verify_part(draft, doc, "vision", [], infer, origin="f" * 64)
    assert [p["decision"] for p in draft["proofs"]] == ["supported", "conflict"]


async def test_late_transcription_keeps_earlier_approval_and_its_own_witness():
    from vastarmorai_mcp_materials import evidence_projection as evidence

    doc = source(image=b"frame")
    draft = part(doc, ["R120 电源指示灯点亮"])
    original = "c" * 64
    first = json.dumps({"blocked": False, "facts": ["R120 供电指示灯已亮"]})
    await review.verify_part(draft, doc, "vision", draft["candidates"],
                             AsyncMock(side_effect=[first, response((0, 0))]), origin=original)
    before = evidence.approved(draft, original)[0]
    draft["candidates"].append("R120 处于待机状态")
    second = json.dumps({"blocked": False, "facts": ["R120 正在待机"]})
    await review.verify_part(draft, doc, "vision", [draft["candidates"][-1]],
                             AsyncMock(side_effect=[second, response((0, 0))]), origin=original, incremental=True)
    approvals = evidence.approved(draft, original)
    assert approvals[0] == before and approvals[1]["evidence"] == 1
    assert draft["witnesses"]["fact"] == ["R120 供电指示灯已亮", "R120 正在待机"]


async def test_no_independent_permission_from_an_existing_manual_veto():
    from vastarmorai_mcp_materials import evidence_projection as evidence

    doc = source("会议室主要使用自然光。")
    proposed = [doc["text"]]
    draft = part(doc, proposed)
    original = "f" * 64
    draft["proofs"] = [evidence.manual(draft, original, "fact", 0, "rejected")]
    generate = AsyncMock(side_effect=supported)
    reasons = await review.verify_part(draft, doc, "", proposed, generate, origin=original)
    assert reasons[doc["text"]] and not evidence.approved(draft, original)
    generate.assert_not_called()


@pytest.mark.parametrize(("left", "right", "ok"), [
    ("冷却方式：风扇散热", "冷却方式：由风扇冷却", True),
    ("设备 Z1 额定功率 18 W", "Z1 的额定功率为 18 W.", True),
    ("A 机功耗 36 W，B 机功耗 60 W", "A 机功耗 60 W，B 机功耗 36 W", False),
    ("A 设备使用 8 年", "A 设备使用 8 天", False),
    ("A 设备处于开启状态", "A 设备处于关闭状态", False),
    ("A 设备亮起蓝色指示灯", "A 设备亮起黄色指示灯", False),
])
async def test_semantic_support_preserves_assignments_units_and_explicit_states(left, right, ok):
    reasons = await review.verify(source(right), [left], AsyncMock(return_value=response((0, 0))))
    assert bool(reasons[left]) is not ok


async def test_a_visual_candidate_cannot_use_the_text_layer_after_an_empty_blind_read():
    doc = source("A120 已启用散热器。", image=b"frame")
    text = doc["text"]
    generated = "A120 的散热装置已开启。"
    draft = part(doc, [text, generated], literalCount=1, visual=True)
    infer = AsyncMock(side_effect=['{"blocked":false,"facts":[]}', response((0, 0)), response((0, 0))])
    outcome = await review.verify_part(draft, doc, "vision", [text, generated], infer)
    assert not outcome[text] and outcome[generated]
    assert infer.await_count == 2


async def test_context_overflow_splits_only_unresolved_records():
    doc = chart(9)
    draft = part(doc, [])
    sent = []

    async def infer(request):
        if request.purpose == "verify":
            return '{"blocked":false,"facts":[]}'
        ids = read(request)["原序号"]
        if len(ids) > 2 or ids == [4]:
            raise vision_model.ContextOverflow()
        if 4 in ids:
            raise vision_model.ContextOverflow()
        sent.extend(ids)
        return supported(request)

    await review.verify_part(draft, doc, "vision", [], infer)
    assert sent == [0, 1, 2, 3, 5, 6, 7, 8]
    assert [p["index"] for p in draft["proofs"]] == sent
    assert len(draft["records"]) == 9


@pytest.mark.parametrize("kind", ["fact", "record"])
async def test_unsent_entry_has_no_permission_to_approve_in_either_source(kind):
    from vastarmorai_service_manager.materials_sync import knowledge_store, reviews
    from vastarmorai_service_manager.materials_sync.pipeline.decisions import proof_for_action

    doc = chart(1) if kind == "record" else source("X17 仅适用于室内。")
    candidates = [] if kind == "record" else [doc["text"]]
    draft = part(doc, candidates)
    origin = "7" * 64

    async def infer(request):
        if request.purpose == "verify":
            return '{"blocked":false,"facts":[]}'
        raise vision_model.ContextOverflow()

    deferred = await review.verify_part(draft, doc, "vision", candidates, infer, origin=origin)
    assert draft["proofs"] == []
    assert knowledge_store._pending_count(draft, origin) == 1
    assert knowledge_store._unverified_count(draft) == 1
    assert not reviews._reviewed({"method": "understanding", "index": 0, "kind": kind})
    if kind == "fact":
        assert "未取得独立复核" in deferred[doc["text"]] and not draft.get("actualByStage")
    with pytest.raises(ValueError, match="证据缺失"):
        proof_for_action(draft, "approve", kind, 0, origin)
