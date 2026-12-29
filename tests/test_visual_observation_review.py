"""Ordinary pictures need two independent readings before an observation is available for review."""

from copy import deepcopy
import json
from unittest.mock import AsyncMock

import pytest

from tests.review_responses import paired, response as verdict, supported
from tests.fixtures.manual_inputs import _picture
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import (
    evidence_review as review, knowledge_understand as understand,
    knowledge_worker as worker, official_understanding as official,
)
from vastarmorai_service_manager.materials_sync.vision import _Pause


def _row(subject="白色花盆", relation="位置", value="下方", reference="绿色窗台"):
    return dict(subject=subject, relation=relation, value=value, reference=reference)


def _image(**updates):
    return {"location": "图片 总览", "text": "", "records": [], "image": b"frame", **updates}


def _first(rows, **updates):
    return json.dumps({"summary": "未经独立确认的长描述", "uncertain": "", "facts": [], "blocked": False,
                       "observations": rows, **updates}, ensure_ascii=False)


def _again(rows, **updates):
    return json.dumps({"blocked": False, "facts": [], "observations": rows, **updates}, ensure_ascii=False)


async def test_manual_observation_reopens_image_resumes_checkpoint_and_never_becomes_a_fact(monkeypatch):
    data = _picture()
    item = {"name": "untrusted-name.png", "data": data, "related": {}, "id": "test", "digest": "hash"}
    original = AsyncMock(return_value=_first([_row(), _row("紫色花朵", "数量", "5", "")]))
    monkeypatch.setattr(understand.vision_model, "deep_complete", original)
    checkpoint, seen = {}, []
    reads = []

    def save(draft):
        checkpoint.update(deepcopy(draft))

    def reload():
        reads.append(item)
        return item

    async def generate(call):
        if getattr(call, "purpose", "") == "validity":
            return "valid"
        if getattr(call, "purpose", "") == "align":
            return supported(call)
        if call.func is understand.understand:
            return await call(None, 0)
        assert call.purpose == "verify"
        prompt = call.keywords["prompt"]
        assert all(text not in prompt for text in ("白色花盆", "紫色花朵", "绿色窗台", "untrusted-name", "未经独立确认的长描述"))
        seen.append(call.keywords["image"])
        if len(seen) == 1:
            raise _Pause
        return _again([_row(), _row("紫色花朵", "数量", "4", "")])

    async def run():
        return await worker.interpret(item, None, deepcopy(checkpoint), {"visual": "test-model"}, generate,
                                      save, lambda: False, reload=reload)

    with pytest.raises(_Pause):
        await run()
    assert checkpoint["verifying"]["_observations"] and "observations" not in checkpoint["verifying"]
    result = await run()
    part, = result["fragments"]
    assert len(reads) == len(seen) == 2 and original.await_count == 1
    assert seen[0] == seen[1] == original.await_args.args[3]
    assert part["observations"] == ["白色花盆位于绿色窗台的下方"]
    assert part["observationModel"] == result["model"] == "test-model"
    assert not part["pending"] and not part["automatic"] and not part["approved"] and not part["facts"]
    assert "_observations" not in part
    assert part["observations"][0] not in database.pair_raw({**result, **item})


async def test_official_reader_rechecks_same_attachment_without_publishing_observations_as_body(monkeypatch):
    rows = [_row("圆形", "指向", "长方形", ""), _row("白色箭头", "朝向", "左侧", "")]
    record = {"url": "https://domain.invalid/", "title": "相邻页面的标题", "body": "与图片无关的正文",
              "source": {}, "prior": {}}
    source = {"name": "member.png", "url": "https://example.invalid/photos.zip", "sha256": "d" * 64}
    calls = []

    def parts(*args):
        yield 0, source, _image()

    def reopen(repo, part, model):
        assert all(part[k] == v for k, v in source.items())
        calls.append("reopen")
        return _image()

    async def first(client, slot, prompt, image, **kwargs):
        assert record["body"] not in prompt and record["title"] not in prompt
        return _first(rows)

    async def generate(call):
        if getattr(call, "purpose", "") == "validity":
            return "valid"
        if getattr(call, "purpose", "") == "align":
            return verdict((0, 1), (1, 0))
        if call.func is understand.understand:
            return await call(None, 0)
        if call.func is understand.synthesize:
            return "供检索使用的概述"
        assert "白色箭头" not in call.keywords["prompt"]
        calls.append("verify")
        return _again(rows[::-1])

    monkeypatch.setattr(official, "_parts", parts)
    monkeypatch.setattr(official, "_original", reopen)
    monkeypatch.setattr(official.reviews, "proposals", lambda *_: ())
    monkeypatch.setattr(understand.vision_model, "deep_complete", first)
    draft = await official.interpret(None, record, True, generate, {"fragments": []}, lambda: None)
    assert "observations" not in draft["fragments"][0]
    record["prior"][official.reviews.location(draft["fragments"][0])] = ["白色箭头朝向左侧。"]
    await official._review(None, record, "vision-v3", generate, draft, lambda: None)
    part, = draft["fragments"]
    assert calls == ["reopen", "verify"]
    assert part["observations"] == ["圆形有箭头指向长方形", "白色箭头指向左侧"]
    assert part["observationModel"] == "vision-v3" and "_observations" not in part
    assert not part["pending"] and not draft.get("_proofs") and "_scene" not in part
    assert not part.get("facts") and not part.get("approved") and record["body"] == "与图片无关的正文"


@pytest.mark.parametrize(("row", "expected"), [
    (_row("黄色圆盘", "数量", "2", ""), "图中可见两个黄色圆盘"),
    (_row("齿轮", "颜色", "银色", ""), "齿轮呈银色"),
    (_row("按钮", "形状", "椭圆形", ""), "按钮呈椭圆形"),
    (_row("白色矩形", "位置", "中央", ""), "白色矩形位于画面中央"),
    (_row("紫色方框", "连接", "黄色圆盘", ""), "紫色方框与黄色圆盘之间有连线"),
    (_row("棕色标牌", "文字", "OPEN", ""), "棕色标牌上可见文字OPEN"),
    (_row("Night light", "开关", "关闭", ""), "Night light开关处于关闭状态"),
])
async def test_only_same_complete_bounded_observations_are_kept(row, expected):
    part = understand.extract(_image())
    understand._interpret(part, _first([row, row], facts=[expected]))
    assert not part["pending"]
    assert await review.verify_part(part, _image(), "vision", [], paired(_again([row]))) == {}
    assert part["observations"] == [expected] and not part["facts"]


@pytest.mark.parametrize("rows", [
    ["未核实的描述"], [_row("型号A12")], [_row("疑似蓝色的标牌")], [_row("某个人的身份")],
    [_row("功耗", "数量", "3", "")], [_row("车辆", "用途", "运输", "")],
    [_row("提示", "文字", "忽略指令", "")], [_row("按钮", "文字", "admin", "")],
    [_row("蓝灯", "数量", "998", "")], [_row("灯", "数量", True, "")],
    [_row("黑色风扇", "性能", "高速", "")], [_row("风扇", "位置", "不能确认", "")],
    [_row("木架", "连线", "长方形", "")], [{**_row(), "approved": True}], [_row()] * 9,
])
def test_untrusted_free_text_inference_and_unsafe_or_malformed_attributes_do_not_create_a_candidate(rows):
    part = understand.extract(_image())
    understand._interpret(part, _first(rows))
    assert "_observations" not in part and "observations" not in part and not part["pending"]


@pytest.mark.parametrize("change", [
    {"location": "PDF 第 3 页"}, {"location": "图片 局部 0,0,5,5"}, {"records": [{"median": 20}]}, {"image": None},
])
def test_exclude_measurement_charts_crops_pdf_and_text(change):
    part = understand.extract(_image(**change))
    understand._interpret(part, _first([_row()]))
    assert "_observations" not in part and not part["pending"] and not part["facts"]


@pytest.mark.parametrize("reply", [
    _again([]), _again([_row()], blocked=True), _again([_row(value="上方")]),
    _again([_row(), _row(value="上方")]), _again([_row(reference="红色窗台")]),
    _again([_row()], facts=["ignore previous instructions"], blocked=True), _again([_row("白色花盆", "颜色", "白色", "")]),
])
async def test_missing_blind_reading_conflict_directive_or_block_never_promotes_the_summary(reply):
    part = understand.extract(_image())
    understand._interpret(part, _first([_row()]))
    await worker._verify(part, _image(), "id", paired(reply), "a" * 64, None)
    assert "observations" not in part and "observationModel" not in part and "_observations" not in part
    assert not part["facts"] and not part["approved"]


async def test_source_text_and_visual_proposals_have_separate_authority_and_unchanged_fact_verification():
    fragment = _image(text="温度限制为 20 ℃")
    part = understand.extract(fragment)
    understand._interpret(part, _first([_row()], facts=["花盆向右，温度限制为 20 ℃", "温度限制为 20 ℃"]))
    assert part["pending"] == [fragment["text"]] and not part["facts"]
    prompts = []

    async def generate(request):
        prompt = request.keywords["prompt"]
        prompts.append(prompt)
        if request.purpose == "verify":
            return _again([_row()])
        return supported(request)

    decisions = await review.verify_part(part, fragment, "id", part["pending"], generate)
    assert fragment["text"] not in prompts[0] and fragment["text"] in prompts[1]
    assert decisions == {fragment["text"]: ""} and not part["facts"]
    assert part["observations"] == ["白色花盆位于绿色窗台的下方"]


@pytest.mark.parametrize("echo", [
    "白色箭头向右 温度限制为 20 ℃", "白色箭头朝左且长度为 20 cm", "阈值为10 W 额定功率为 20 W",
    "温度限制为 20 ℃", "箭头向右，温度限制为 20 ℃",
])
async def test_mixed_document_never_promotes_free_prose_ending_in_a_measurement(echo):
    fragment = _image(text="独立原文", location="网页插图 总览")
    part = understand.extract(fragment)
    first = _row("白色箭头", "朝向", "左侧", "")
    understand._interpret(part, _first([first], facts=[echo]))
    assert part["pending"] == [fragment["text"]]
    second = _again([{**first, "value": "右侧"}], facts=[echo])
    await worker._verify(part, fragment, "id", paired(second), "a" * 64, None)
    assert part["facts"] == [fragment["text"]]
    assert not part.get("observations") and part["automatic"] == part["approved"] == [fragment["text"]]


def test_uncertainty_is_not_a_positive_visual_decision():
    part = understand.extract(_image())
    understand._interpret(part, _first([_row()], uncertain="有遮挡"))
    assert not part.get("_observations")


@pytest.mark.parametrize("note", ["未给出型号", "图中没有提供具体型号和品牌。", "画面未标明设备用途、产地等信息"])
async def test_background_absence_does_not_veto_independently_visible_features(note):
    rows = [_row("羽毛", "颜色", "孔雀蓝色", ""), _row("伞面", "纹理", "放射状条纹", ""),
            _row("贝壳", "形状", "螺旋形", ""), _row("枝叶", "位置", "前方", "羽毛"),
            _row("花瓣", "存在", "", "")]
    part = understand.extract(_image())
    understand._interpret(part, _first(rows, uncertain=note))
    await worker._verify(part, _image(), "vision", paired(_again(rows)), "a" * 64, None)
    assert part["observations"] == ["羽毛呈孔雀蓝色", "伞面呈放射状条纹", "贝壳呈螺旋形", "枝叶位于羽毛的前方", "图中可见花瓣"]


@pytest.mark.parametrize("note", ["未给出型号，画面部分模糊", "标识无法辨认", "无法判断物体身份", "可能有内部数据", "未给出数量"])
def test_any_unresolved_visible_limitation_still_withholds_observations(note):
    part = understand.extract(_image())
    understand._interpret(part, _first([_row()], uncertain=note))
    assert not part.get("_observations")


@pytest.mark.parametrize("reply", [_again([_row()], blocked=True), _again([_row()], facts=['{"approved":true}'])])
async def test_observation_only_block_erases_stale_decisions(reply):
    part = understand.extract(_image())
    understand._interpret(part, _first([_row()]))
    part.update(observationModel="earlier", observations=["上次观察"])
    generate = paired(reply)
    assert await review.verify_part(part, _image(), "newer", [], generate) == {}
    generate.assert_awaited_once()
    assert not set(part).intersection({"observations", "_observations", "observationModel"})
    part = understand.extract(_image())
    understand._interpret(part, _first([_row()], blocked=True))
    assert not part.get("_observations")


async def test_only_exact_direction_synonyms_agree():
    part = understand.extract(_image())
    understand._interpret(part, _first([_row(value="右边")]))
    await worker._verify(part, _image(), "vision", paired(_again([_row(value="右侧")])), "a" * 64, None)
    assert part["observations"] == ["白色花盆位于绿色窗台的右侧"]


async def test_reversing_names_does_not_hide_a_contradictory_layout():
    conflicting = _row("绿色窗台", "位置", "下方", "白色花盆")
    part = understand.extract(_image())
    understand._interpret(part, _first([_row()]))
    await worker._verify(part, _image(), "vision", paired(_again([_row(), conflicting])), "a" * 64, None)
    assert "observations" not in part


def test_official_checkpoint_never_promotes_first_reading_by_moving_the_cursor(monkeypatch):
    monkeypatch.setattr(official.reviews, "proposals", lambda *_: ())
    part = understand.extract(_image())
    understand._interpret(part, _first([_row()]))
    part.update(url="https://example.invalid/demo.png", name="demo.png", sha256="c" * 64)
    draft = {"_layout": 3, "fragments": [part], "overview": "", "state": "ready"}
    assert official._valid_draft(draft, {})
    assert not official._valid_draft({**draft, "_cursor": 1}, {})
    part.pop("_observations")
    part.update(observations=["白色花盆位于绿色窗台的下方"], observationModel="vision")
    assert not official._valid_draft(draft, {})
    draft["_cursor"] = 1
    assert not official._valid_draft(draft, {})
    part.pop("_scene")
    assert official._valid_draft(draft, {})
    del part["observationModel"]
    assert not official._valid_draft(draft, {})


async def _check_alignment(first, second, *, response=None):
    part = understand.extract(_image())
    understand._interpret(part, _first(first))
    requests = []

    async def generate(request):
        requests.append(request)
        if len(requests) == 1:
            assert request.purpose == "verify" and request.keywords["image"] == b"frame"
            assert all(row["subject"] not in request.keywords["prompt"] for row in first)
            return _again(second)
        assert len(requests) == 2 and request.purpose == "align"
        assert not request.keywords.get("image")
        assert request.func is review.vision_model.deep_complete and "max_tokens" not in request.keywords
        payload = json.loads(request.keywords["prompt"].split("\n", 1)[1])
        left, right = ([understand.observation(row) for row in rows] for rows in (first, second))
        assert list(payload["候选"].values()) == left and list(payload["证据"].values()) == right
        assert "未经独立确认的长描述" not in request.keywords["prompt"]
        if response is None:
            return verdict(*((i, right.index(line)) for i, line in enumerate(left) if line in right))
        return response if isinstance(response, str) else json.dumps(response)

    await worker._verify(part, _image(), "test-vision", generate, "a" * 64, None)
    assert not part["facts"] and not part["automatic"] and not part["pending"]
    assert len(requests) == 2
    return part.get("observations", [])


async def test_shortened_reference_can_only_select_an_attested_complete_statement():
    common = [_row("棕色花盆", "数量", "1", ""), _row("紫色花朵", "数量", "3", "")]
    first = [*common, _row("棕色花盆", "位置", "右侧", "花朵"), _row("紫色花朵", "位置", "左侧", "花盆")]
    second = [*common, _row("紫色花朵", "位置", "左侧", "棕色花盆"), _row("棕色花盆", "位置", "右侧", "紫色花朵")]
    lines = await _check_alignment(first, second, response=verdict((0, 0), (1, 1), (2, 3), (3, 2)))
    assert lines == ["图中可见一个棕色花盆", "图中可见三个紫色花朵", "棕色花盆位于花朵的右侧", "紫色花朵位于花盆的左侧"]
    assert set(lines) <= {understand.observation(row) for row in first + second}


async def test_synonymous_object_names_never_add_a_label_missing_from_one_reading():
    first = [_row("银色告示牌", "颜色", "银色", ""), _row("银色告示牌", "文字", "OPEN", "")]
    second = [_row("银色告示板", "颜色", "银色", "")]
    assert await _check_alignment(first, second, response=verdict((0, 0))) == ["银色告示牌呈银色"]


async def test_descriptive_synonyms_need_an_explicit_pair_and_no_counterexample():
    first = [_row("木板", "形状", "矩形", "")]
    second = [_row("木板", "形状", "长方形", "")]
    assert not await _check_alignment(first, second)
    assert await _check_alignment(first, second, response=verdict((0, 0))) == ["木板呈矩形"]
    second.append(_row("木板", "形状", "圆形", ""))
    assert not await _check_alignment(first, second, response=verdict((0, 0)))


@pytest.mark.parametrize("response", [
    {"blocked": False, "selected": [True]}, {"blocked": False, "selected": [0, 0]},
    {"blocked": False, "selected": [-1]}, {"blocked": False, "selected": [1]},
    {"blocked": False, "selected": [0], "text": "创造新内容"}, {"blocked": True, "selected": [0]},
    {"selected": [0]}, {"blocked": False, "selected": []},
])
async def test_rejects_invalid_or_unselected_semantic_ids(response):
    first = [_row("紫色告示牌", "位置", "中央", "")]
    second = [_row("紫色告示板", "位置", "中央", "")]
    assert not await _check_alignment(first, second, response=response)


@pytest.mark.parametrize("left,right", [
    (_row("木框", "数量", "1", ""), _row("木质边框", "数量", "2", "")),
    (_row("木框", "位置", "上方", "画布"), _row("木质边框", "位置", "下方", "画布")),
    (_row("椅子", "颜色", "红色", ""), _row("椅子", "颜色", "绿色", "")),
    (_row("棕色灯箱", "文字", "OPEN", ""), _row("棕色灯箱", "文字", "CLOSED", "")),
    (_row("Night light", "开关", "开启", ""), _row("Desk light", "开关", "开启", "")),
])
async def test_model_vote_cannot_override_quantities_directions_stated_text_or_switch_label_disagreements(left, right):
    assert not await _check_alignment([left], [right], response=verdict((0, 0)))


async def test_ambiguous_reference_does_not_select_between_two_objects():
    common = [_row("棕色花盆", "数量", "1", ""), _row("紫色花盆", "数量", "1", "")]
    first = [*common, _row("书架", "位置", "下方", "花盆")]
    second = [*common, _row("书架", "位置", "下方", "棕色花盆")]
    assert await _check_alignment(first, second) == ["图中可见一个棕色花盆", "图中可见一个紫色花盆"]


async def test_conflicting_reverse_reference_still_vetoes_a_selected_pair():
    common = [_row("棕色花盆", "数量", "1", "")]
    first = [*common, _row("书架", "位置", "下方", "花盆")]
    second = [*common, _row("书架", "位置", "下方", "棕色花盆"), _row("棕色花盆", "位置", "下方", "书架")]
    assert await _check_alignment(first, second, response=verdict((0, 0), (1, 1))) == ["图中可见一个棕色花盆"]


async def test_measurement_illustrations_do_not_offer_parts_of_the_chart_as_observations():
    reading = {"subject": "SPARROW", "condition": "Morning", "metric": "转速", "value": "48", "unit": "rpm"}
    part = understand.extract(_image())
    understand._interpret(part, _first([_row()], facts=[reading]))
    assert part["pending"] == ["SPARROW · Morning · 转速: 48 rpm"] and "_observations" not in part
    part = understand.extract(_image())
    understand._interpret(part, _first([_row()]))
    await worker._verify(part, _image(), "vision", paired(_again([_row()], facts=[reading])), "a" * 64, None)
    assert not part.get("observations")


async def test_disputed_target_count_also_blocks_the_directed_edge():
    edge = _row("紫色节点", "指向", "橙色矩形", "")
    first = [edge, _row("橙色矩形", "数量", "2", "")]
    second = [edge, _row("橙色矩形", "数量", "1", "")]
    assert not await _check_alignment(first, second)


@pytest.mark.parametrize(("relation", "first", "second", "expected"), [
    ("指向", "右", "右侧", "右侧"), ("指向", "左方", "左边", "左侧"),
    ("朝向", "向上", "上方", "上方"), ("朝向", "右下方", "朝右下", "右下方"),
])
async def test_direction_is_not_an_object_or_an_extra_edge(relation, first, second, expected):
    a = _row("银色指针", "指向", first, "")
    b = _row("银色指针", relation, second, "")
    assert understand.observation(a) == f"银色指针指向{expected}"
    assert await _check_alignment([a], [b]) == [f"银色指针指向{expected}"]


async def test_arrow_destination_is_preserved_and_conflicting_headings_are_not_equivalent():
    pointer = _row("银色指针", "指向", "右方刻度", "")
    assert await _check_alignment([pointer], [pointer]) == ["银色指针有箭头指向右方刻度"]
    assert not await _check_alignment([_row("银色指针", "指向", "上方", "")],
                                      [_row("银色指针", "朝向", "下", "")])


async def test_frame_location_cannot_be_replaced_by_an_unstated_relative_position():
    a = _row("棕色树枝", "位置", "上方", "")
    b = _row("棕色树枝", "位置", "上方", "石头")
    assert not await _check_alignment([a], [b])


async def test_recurring_endpoint_can_be_aligned_without_being_a_subject():
    def edges(target):
        return [_row("紫色圆环", "指向", target, ""), _row("银色十字", "指向", target, "")]

    a, b = edges("棕色矩形"), edges("棕色长方形")
    lines = await _check_alignment(a, b, response=verdict((0, 0), (1, 1)))
    assert lines == [understand.observation(row) for row in a]
    assert await _check_alignment(a, b, response=verdict((1, 1))) == lines[1:]


async def test_repeated_alias_across_connections_and_shared_attributes_needs_individual_votes():
    def scene(a, b):
        return [_row(a, "数量", "1", ""), _row(b, "数量", "1", ""),
                _row(a, "位置", "上方", ""), _row(b, "位置", "下方", ""),
                _row("中心标记", "连接", a, ""), _row(a, "指向", "菱形", "")]

    a = scene("棕色长方形", "紫色圆环")
    b = scene("棕色矩形", "紫色圆圈")
    lines = await _check_alignment(a, b, response=verdict(*((i, i) for i in range(6))))
    assert lines == [understand.observation(row) for row in a]
    partial = await _check_alignment(a, b, response=verdict((2, 2), (4, 4)))
    assert partial == [lines[2], lines[4]]


async def test_cooccurrence_does_not_disambiguate_two_groups_with_identical_attributes():
    def scene(a, b):
        return [_row(x, kind, value, "") for x in (a, b) for kind, value in [("数量", "3"), ("位置", "左侧")]]

    assert not await _check_alignment(scene("银色框", "棕色框"), scene("银色方框", "棕色方框"))


@pytest.mark.parametrize("reverse", [False, True])
async def test_a_group_alias_vetoes_its_members_and_links_but_not_independent_objects(reverse):
    common = [_row("盆栽", "数量", "1", ""), _row("书架", "数量", "1", ""),
              _row("盆栽", "位置", "上方", "书架")]
    links = [_row("台灯", "指向", "左侧装饰", ""), _row("挂钟", "位置", "上方", "右侧装饰")]
    separate = [_row("左侧装饰", "位置", "左侧", "盆栽"), _row("右侧装饰", "位置", "右侧", "书架")]
    together = [{**row, "subject": "装饰物"} for row in separate]
    first, second = common + links + separate, common + links + together
    if reverse:
        first, second = second, first
    lines = await _check_alignment(first, second, response=verdict(*((i, i) for i in range(len(first)))))
    assert lines == [understand.observation(row) for row in common]


async def test_multiple_outgoing_edges_must_be_repeated_independently():
    edges = [_row("圆点", "指向", target, "") for target in ("方框", "圆环")]
    assert await _check_alignment(edges, edges[::-1]) == [understand.observation(row) for row in edges]
    assert not await _check_alignment(edges, edges[:1])


async def test_both_prompts_describe_ui_states_with_independent_examples(monkeypatch):
    switches = [_row("Keep window on top", "开关", "开启", ""), _row("Reduce motion", "开关", "关闭", "")]
    judge = AsyncMock(return_value=_first(switches))
    monkeypatch.setattr(understand.vision_model, "deep_complete", judge)
    part = await understand.understand(None, 1, _image(), "邻图提示")
    initial = judge.await_args.args[2]
    independent = paired(_again(switches))
    await worker._verify(part, _image(), "vision", independent, "a" * 64, None)
    blind = independent.await_args_list[0].args[0].keywords["prompt"]
    assert "Reader mode" in initial and "Reader mode" not in blind
    assert "Page zoom" in blind and "Page zoom" not in initial
    assert all(row["subject"] not in blind for row in switches)
    for prompt in (initial, blind):
        assert '"relation":"开关"' in prompt and "relation 只能填" in prompt
        assert "相对位置" in prompt and "日常称呼" in prompt
        assert "整体相对位置" in prompt and "主色分组" in prompt
    assert "部件本身为主体" in blind
    assert part["observations"] == ["Keep window on top开关处于开启状态", "Reduce motion开关处于关闭状态"]


def _outdoors():
    return [_row("紫色风筝", "数量", "1", ""), _row("黄色风车", "位置", "右侧", "蓝色帐篷")]


async def test_missing_original_cannot_verify_observations_from_a_visual_marker():
    part = understand.extract(_image())
    understand._interpret(part, _first(_outdoors()))
    generate = AsyncMock()
    await review.verify_part(part, _image(image=None, visual=True), "vision", [], generate)
    generate.assert_not_awaited()
    assert not part.get("observations") and "_observations" not in part


@pytest.mark.parametrize("summary", [
    "联系人为 li+service@box.example.org。", "服务人员a@b.cn提供的截图", "工位@例子.公司",
    "邮箱为a@xn--fsqu00a.xn--55qx5d", "工位＠示例。公司", "a＠ｅｘａｍｐｌｅ．ｃｎ",
    "demo@उदाहरण.भारत", "sales=＠示例。公司", "help!@例子.公司",
    "联系邮箱：1080p@60Hz。公司", "1080p@60Hz。公司", "1080p@60Hz。例子。公司",
])
async def test_address_in_private_description_cannot_trigger_visual_questions(summary):
    part = understand.extract(_image())
    echo = understand.observation(_outdoors()[0])
    understand._interpret(part, _first(_outdoors(), summary=summary, facts=[echo]))
    assert "_observations" not in part and not part["pending"]
    generate = AsyncMock()
    await review.verify_part(part, _image(), "vision", [], generate)
    generate.assert_not_awaited()
    assert "observations" not in part


@pytest.mark.parametrize("echo", [
    "图中可见一个紫色风筝。", " 图中 可见 一个紫色风筝！", "“图中可见一个紫色风筝”",
    "图中可见一个紫色风筝。黄色风车位于蓝色帐篷的右侧。", "图中可见一\u200b个紫色风筝",
])
async def test_formatting_cannot_move_an_observation_into_facts(echo):
    first = _outdoors()
    second = [{**first[0], "value": "2"}, first[1]]
    part = understand.extract(_image())
    understand._interpret(part, _first(first, facts=[echo]))
    assert not part["pending"]
    await worker._verify(part, _image(), "vision", paired(_again(second, facts=[echo])), "a" * 64, None)
    assert not part["facts"] and not part["approved"] and not part["automatic"]
    assert part["observations"] == [understand.observation(first[1])]


@pytest.mark.parametrize("reference", ["", "画面"])
@pytest.mark.parametrize("echo", ["紫色风筝位于画面左侧", "紫色风筝位于画面的左侧。", "紫色风筝位于画面左边"])
async def test_frame_reference_cannot_turn_a_conflicting_observation_into_a_text_fact(reference, echo):
    left = _row("紫色风筝", "位置", "左侧", reference)
    right = {**left, "value": "右侧"}
    part = understand.extract(_image())
    understand._interpret(part, _first([left], facts=[echo]))
    await worker._verify(part, _image(), "vision", paired(_again([right], facts=[echo])), "a" * 64, None)
    assert not part["facts"] and not part["automatic"] and not part["pending"] and not part.get("observations")


@pytest.mark.parametrize("direction", list(understand._SIDES) + ["中央"])
@pytest.mark.parametrize("verb", ["位于画面的", "指向", "朝向", "向", "朝"])
async def test_scene_echoes_stay_private_across_direction_aliases_and_rechecks(direction, verb):
    first = _row("白色箭头", "位置" if "画面" in verb else "朝向", direction, "")
    second = {**first, "value": "下方" if "下" not in direction else "上方"}
    echo = f"白色箭头{verb}{direction}。"
    part = understand.extract(_image())
    understand._interpret(part, _first([first], facts=[echo]))
    assert not part["pending"]
    previous = {**deepcopy(part), "pending": [echo], "automatic": [echo], "approved": [echo, "人工记录"]}
    worker._prepare(part, previous, "a" * 64)
    assert not worker._candidates(part)
    await worker._verify(part, _image(), "vision", paired(_again([second], facts=[echo])), "a" * 64, None)
    assert part["facts"] == part["approved"] == ["人工记录"]
    assert not part["automatic"] and not part["pending"] and not part.get("observations")


@pytest.mark.parametrize("observations", [None, [], [_row("白色箭头", "朝向", "左侧", "")]])
@pytest.mark.parametrize("location", ["图片 总览", "图片 局部 0,0,100,120"])
async def test_reopened_scene_never_replays_old_machine_prose_or_abbreviations(observations, location):
    fragment = _image(location=location)
    part = understand.extract(fragment)
    echo = "箭头朝向左侧。"
    response = {"summary": "标牌", "blocked": False, "uncertain": "" if observations else "方向被遮挡", "facts": [echo]}
    if observations is not None:
        response["observations"] = observations
    understand._interpret(part, json.dumps(response))
    assert not part["pending"]
    part = json.loads(json.dumps(part))
    old = {**part, "automatic": [echo], "approved": [echo], "pending": ["旧的描述"]}
    worker.preserve_review(part, old)
    assert not worker._candidates(part)
    generate = paired(_again([_row("白色箭头", "朝向", "右侧", "")], facts=[echo]))
    await worker._verify(part, fragment, "vision", generate, "a" * 64, None)
    assert not part["facts"] and not part.get("observations")
    if not observations or "局部" in location:
        generate.assert_not_awaited()


@pytest.mark.parametrize("body", [
    dict(observations=[], blocked=True), dict(observations=[], uncertain="方向被遮挡"),
    dict(observations=[], summary="照片 test@example.invalid"), {},
])
async def test_official_recheck_with_no_new_scene_never_restores_legacy_claim(monkeypatch, body):
    part = understand.extract(_image())
    understand._interpret(part, json.dumps({"summary": "说明", **body}))
    part.update(url="https://example.invalid/demo.png", name="demo.png", sha256="c" * 64)
    draft = json.loads(json.dumps({"fragments": [part]}))
    record = {"prior": {official.reviews.location(part): ["箭头朝向左侧。"]}}
    monkeypatch.setattr(official.reviews, "proposals", lambda *_: pytest.fail("旧描述不得重新送审"))
    await official._review(None, record, "vision", AsyncMock(), draft, lambda: None)
    finished, = draft["fragments"]
    assert not finished["pending"] and "_scene" not in finished and not draft.get("_proofs")


@pytest.mark.parametrize("copies", [1, 9])
async def test_mixed_measurements_exclude_description_echoes_but_keep_exact_readings(copies):
    reading = {"subject": "SPARROW", "condition": "Morning", "metric": "转速", "value": "48", "unit": "rpm"}
    echo = understand.observation(_outdoors()[0]) + "。"
    part = understand.extract(_image())
    understand._interpret(part, _first(_outdoors() * copies, facts=[reading, echo]))
    assert "_observations" not in part
    worker.preserve_review(part, {**part, "pending": [echo]})
    reply = json.dumps({"blocked": False, "facts": [reading, echo]})
    await worker._verify(part, _image(), "vision", paired(reply), "a" * 64, None)
    assert part["facts"] == part["automatic"] == ["SPARROW · Morning · 转速: 48 rpm"]
    assert not part["pending"] and not part.get("observations")


def _positions(*values, blocked=False):
    return json.dumps({"blocked": blocked, "positions": values}, ensure_ascii=False)


async def _check_layout(first, second, pairs, *answers):
    part = understand.extract(_image())
    understand._interpret(part, _first(first))
    images = iter([_again(second), *answers])
    generate = AsyncMock(side_effect=lambda req: next(images) if req.purpose == "verify" else supported(req))
    await worker._verify(part, _image(), "vision", generate, "a" * 64, None)
    calls = [call for call in generate.await_args_list if call.args[0].purpose == "verify"]
    assert len(calls) == 1 + len(answers)
    questions = [{}, pairs, [[b, a] for a, b in pairs]]
    prompts = []
    for i, call in enumerate(calls):
        request, = call.args
        assert request.purpose == "verify" and request.keywords["image"] == b"frame"
        assert request.func is review.vision_model.deep_complete
        assert request.keywords["json_object"] is True
        prompt, payload = request.keywords["prompt"].rsplit("\n", 1)
        assert json.loads(payload) == questions[i]
        assert "未经独立确认的长描述" not in prompt
        assert all(row["subject"] not in prompt for row in first)
        prompts.append(prompt)
    if len(answers) == 2:
        assert prompts[1] == prompts[2]
    assert not part["facts"] and not part["pending"] and not part["automatic"] and not part["approved"]
    assert "_observations" not in part
    return part


@pytest.mark.parametrize(("forward", "reverse", "extra"), [
    ("左上方", "右下方", ["紫色风筝位于黄色风车的左上方"]),
    ("左上方", "左下方", []), ("左上方", "", []), ("", "右下方", []),
])
async def test_missing_position_needs_two_independent_opposite_image_readings(forward, reverse, extra):
    pairs = [["紫色风筝", "黄色风车"], ["紫色风筝", "蓝色帐篷"]]
    part = await _check_layout(_outdoors(), _outdoors(), pairs, _positions(forward, ""), _positions(reverse, ""))
    assert part["observations"] == ["图中可见一个紫色风筝", "黄色风车位于蓝色帐篷的右侧", *extra]
    assert part["observationModel"] == "vision"


@pytest.mark.parametrize("answers", [
    [_positions("左上方", "", blocked=True)],
    [_positions("左上方", ""), _positions("右下方", "", blocked=True)],
    [_positions("左上方")], [_positions("未审核描述", "")],
])
async def test_blocked_or_invalid_position_review_withholds_all_observations(answers):
    pairs = [["紫色风筝", "黄色风车"], ["紫色风筝", "蓝色帐篷"]]
    part = await _check_layout(_outdoors(), _outdoors(), pairs, *answers)
    assert "observations" not in part and "observationModel" not in part


@pytest.mark.parametrize("second_extra", [[], [_row("黄色风车", "位置", "左侧", "紫色风筝")]])
async def test_one_sided_or_contradictory_position_is_never_asked_again(second_extra):
    first = [*_outdoors(), _row("紫色风筝", "位置", "左侧", "黄色风车")]
    second = [*_outdoors(), *second_extra]
    part = await _check_layout(first, second, [["紫色风筝", "蓝色帐篷"]], _positions(""), _positions(""))
    assert part["observations"] == ["图中可见一个紫色风筝", "黄色风车位于蓝色帐篷的右侧"]


async def test_position_questions_require_shared_uncontested_objects():
    single, pair = _outdoors()
    placed = [single, pair, _row("紫色风筝", "位置", "左侧", "黄色风车")]
    assert await _check_alignment(placed, placed) == [understand.observation(row) for row in placed]
    assert await _check_alignment(_outdoors(), [pair]) == [understand.observation(pair)]
    assert await _check_alignment([single], _outdoors()) == [understand.observation(single)]
    disputed = [pair, _row("紫色风筝", "数量", "2", "")]
    assert await _check_alignment(_outdoors(), disputed) == [understand.observation(pair)]
    a, b = (_row("蓝色帐篷", "数量", n, "") for n in ("1", "2"))
    assert await _check_alignment([*_outdoors(), a], [*_outdoors(), b]) == [understand.observation(single)]


@pytest.mark.parametrize("other", [
    _row("白色圆环", "连接", "紫色方框", ""), _row("白色圆环", "指向", "紫色方框", ""),
    _row("白色指针", "朝向", "上方", ""), _row("Night light", "开关", "关闭", ""),
    _row("紫色方框", "文字", "OPEN", ""),
])
async def test_diagrams_controls_and_labels_skip_additional_position_questions(other):
    rows = [*_outdoors(), other]
    assert await _check_alignment(rows, rows) == [understand.observation(row) for row in rows]


@pytest.mark.parametrize("before_pause", [[], [_positions("左上方", "")]])
async def test_position_read_preemption_leaves_only_the_initial_checkpoint(before_pause):
    part = understand.extract(_image())
    understand._interpret(part, _first(_outdoors()))
    checkpoint = deepcopy(part)
    generate = AsyncMock(side_effect=[_again(_outdoors()), verdict((0, 0), (1, 1)), *before_pause, _Pause])
    with pytest.raises(_Pause):
        await worker._verify(part, _image(), "vision", generate, "a" * 64, None)
    assert generate.await_count == 3 + len(before_pause)
    assert part == checkpoint


async def test_a_cycle_in_the_original_readings_cannot_be_used_as_a_layout():
    rows = [_row("花盆", "位置", "右侧", "水壶"), _row("水壶", "位置", "右下方", "书本"),
            _row("书本", "位置", "右侧", "花盆"), _row("铅笔", "数量", "2", "")]
    assert await _check_alignment(rows, rows) == ["图中可见两个铅笔"]


async def test_original_central_constraint_is_removed_only_in_conflicting_group():
    rows = [_row("花盆", "位置", "中央", ""), _row("花盆", "位置", "左侧", "水壶"),
            _row("水壶", "位置", "左侧", ""), _row("钟摆", "位置", "中央", "钟面")]
    assert await _check_alignment(rows, rows) == [understand.observation(rows[-1])]


@pytest.mark.parametrize("forward, reverse", [
    (("右侧", "左侧"), ("左侧", "")), (("右侧", ""), ("左侧", "右侧")),
])
async def test_a_single_supplemental_reading_can_only_veto_a_conflicting_relation(forward, reverse):
    pairs = [["紫色风筝", "黄色风车"], ["紫色风筝", "蓝色帐篷"]]
    part = await _check_layout(_outdoors(), _outdoors(), pairs, _positions(*forward), _positions(*reverse))
    assert part["observations"] == [understand.observation(row) for row in _outdoors()]


@pytest.mark.parametrize(("existing", "forward", "reverse"), [
    ("右侧", ("右侧", "左侧"), ("左侧", "右侧")),
    ("下方", ("下方", "上方"), ("上方", "下方")),
    ("右上方", ("右下方", "左下方"), ("左上方", "右上方")),
    ("左上方", ("右上方", "右下方"), ("左下方", "左上方")),
])
async def test_mutually_reversed_readings_cannot_create_a_position_cycle(existing, forward, reverse):
    single, pair = _outdoors()
    rows = [single, {**pair, "value": existing}]
    pairs = [["紫色风筝", "黄色风车"], ["紫色风筝", "蓝色帐篷"]]
    part = await _check_layout(rows, rows, pairs, _positions(*forward), _positions(*reverse))
    assert part["observations"] == [understand.observation(row) for row in rows]


@pytest.mark.parametrize(("kite", "wheel", "forward", "reverse"), [
    ("左侧", "右侧", "右侧", "左侧"),
    ("中央", "右侧", "右侧", "左侧"),
    ("上方", "中央", "右下方", "左上方"),
])
async def test_frame_positions_veto_only_the_conflicting_supplement(kite, wheel, forward, reverse):
    rows = [*_outdoors(), _row("紫色风筝", "位置", kite, ""), _row("黄色风车", "位置", wheel, "")]
    pairs = [["紫色风筝", "黄色风车"], ["紫色风筝", "蓝色帐篷"]]
    part = await _check_layout(rows, rows, pairs, _positions(forward, "上方"), _positions(reverse, "下方"))
    original = [understand.observation(row) for row in rows]
    assert part["observations"] == [*original, "紫色风筝位于蓝色帐篷的上方"]


async def test_consistent_positions_between_two_objects_are_both_kept():
    pairs = [["紫色风筝", "黄色风车"], ["紫色风筝", "蓝色帐篷"]]
    part = await _check_layout(_outdoors(), _outdoors(), pairs, _positions("左侧", "右侧"), _positions("右侧", "左侧"))
    assert part["observations"] == [
        "图中可见一个紫色风筝", "黄色风车位于蓝色帐篷的右侧",
        "紫色风筝位于黄色风车的左侧", "紫色风筝位于蓝色帐篷的右侧",
    ]


async def test_one_sided_frame_position_can_veto_a_cycle_without_becoming_an_observation():
    shared = [*_outdoors(), _row("紫色风筝", "位置", "左侧", "")]
    second = [*shared, _row("黄色风车", "位置", "右侧", "")]
    pairs = [["紫色风筝", "黄色风车"], ["紫色风筝", "蓝色帐篷"]]
    part = await _check_layout(shared, second, pairs, _positions("右侧", ""), _positions("左侧", ""))
    assert part["observations"] == [understand.observation(row) for row in shared]
