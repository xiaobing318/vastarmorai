"""Ordinary and chart readings share one decision and keep independent positions isolated."""

import json
from unittest.mock import AsyncMock

import httpx
import pytest

from tests.test_admin_settings import deployment
from tests.test_knowledge_readings import _reading
from tests.test_knowledge_search import _record
from tests.test_knowledge_store import repo
from tests.test_knowledge_understand import PNG, _fragment
from tests.test_materials_vision import _stream
from tests.test_reasoning_policy import service
from tests.test_vision_wave import server
from vastarmorai_service_manager.materials_sync import knowledge_understand as reader, reasoning_policy, vision_model
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


@pytest.mark.parametrize("chart", [False, True])
@pytest.mark.parametrize("reply,outcome", [
    ({"summary": "", "noInformation": True}, EmptyMaterial),
    ({"summary": " ", "facts": [], "observations": [], "noInformation": True}, EmptyMaterial),
    ({"noInformation": True}, MissingSummary),
    ({"summary": "", "noInformation": "true"}, MissingSummary),
    ({"summary": "", "noInformation": 1}, MissingSummary),
    ({"summary": "画面含数据", "noInformation": True}, MissingSummary),
    ({"summary": "", "noInformation": True, "facts": ["位置"]}, MissingSummary),
    ({"summary": "", "noInformation": True, "observations": [{}]}, MissingSummary),
    ({"summary": "", "noInformation": True, "detail": "有文字"}, MissingSummary),
    ({"summary": "", "noInformation": True, "uncertain": "模糊"}, MissingSummary),
    ({"summary": "", "noInformation": False}, MissingSummary),
    ({"summary": "无法判断。"}, MissingSummary),
    ({"summary": "不能作答。"}, MissingSummary),
    ({"summary": "不能作答。", "noInformation": False}, MissingSummary),
    ({"summary": "无法理解。"}, MissingSummary),
    ({"summary": "无法识别本页内容。"}, MissingSummary),
    ({"summary": "无法辨认此图片的内容。"}, MissingSummary),
    ({"summary": "I cannot answer."}, MissingSummary),
    ({"summary": "I'm unable to read this page.", "noInformation": False}, MissingSummary),
    ({"summary": "抱歉，我无法回答这个问题。"}, MissingSummary),
    ({"summary": "暂无摘要"}, MissingSummary),
    ({"summary": "No summary."}, MissingSummary),
    ({"summary": "读不出"}, MissingSummary),
    ({"summary": "看不清。"}, MissingSummary),
    ({"summary": "..."}, MissingSummary),
    ({"summary": ""}, MissingSummary),
    ({"summary": 42}, MissingSummary),
    ({}, MissingSummary),
])
async def test_first_response_decides_at_the_original_position(monkeypatch, chart, reply, outcome):
    send = AsyncMock(return_value=json.dumps(reply))
    monkeypatch.setattr(vision_model, "deep_complete", send)
    fragment = _fragment(image=PNG, records=[_record()] if chart else [])
    with pytest.raises(outcome) as error:
        await reader.understand(None, 1, fragment)
    if outcome is MissingSummary:
        assert error.value.location == fragment["location"]
    send.assert_awaited_once()
    assert "noInformation" in send.await_args.args[2] and send.await_args.kwargs["json_object"]


@pytest.mark.parametrize("chart", [False, True])
@pytest.mark.parametrize("summary", ["曲线表示流量，具体数值不确定。", "无法识别本页内容时请核对原件。",
                                     "I cannot answer the timing question. The chart shows flow."])
async def test_local_qualification_preserves_a_substantive_reading(monkeypatch, chart, summary):
    reply = json.dumps({"noInformation": False, "summary": summary})
    monkeypatch.setattr(vision_model, "deep_complete", AsyncMock(return_value=reply))
    fragment = _fragment(image=PNG, records=[_record()] if chart else [])
    assert summary in (await reader.understand(None, 1, fragment))["summary"]


@pytest.mark.parametrize("facts", ["text", ["broken"] * 11, [{"invalid": 5}], ["x" * 601]])
def test_bad_optional_candidates_cannot_discard_a_summary_or_pass_scene_review(facts):
    part = reader.extract(dict(_fragment(image=PNG), location="原图 总览"))
    summary = "标签注明该型号在断电时无法判断温度。"
    reader._interpret(part, json.dumps({"summary": summary, "facts": facts,
                                       "observations": [{"subject": "按钮", "relation": "数量", "value": "1"}]}))
    assert part["summary"] == summary and part["_scene"]
    assert not part["pending"] and "_observations" not in part


def test_each_well_formed_measurement_still_needs_an_independent_reading():
    part = reader.extract(_fragment(image=PNG))
    reader._interpret(part, json.dumps({"summary": "显示各运行模式的排量。", "noInformation": False, "uncertain": 3,
                                       "facts": [_reading(condition=""), _reading(), None]}))
    assert part["pending"] == [reader.visual_fact(_reading(condition="")), reader.visual_fact(_reading())]
    assert not part["facts"] and part["uncertain"] == ""


async def test_program_example_is_never_a_model_summary(monkeypatch):
    part = _fragment(image=PNG, records=[_record()])
    reply = json.dumps({"summary": reader._example(part["records"])})
    monkeypatch.setattr(vision_model, "deep_complete", AsyncMock(return_value=reply))
    with pytest.raises(MissingSummary):
        await reader.understand(None, 1, part)


async def test_only_completed_unusable_replies_count_as_a_missing_summary():
    async def request(_):
        return httpx.Response(200, text=reply)

    async with httpx.AsyncClient(transport=httpx.MockTransport(request), base_url="http://unit") as client:
        reply = _stream("  ")
        with pytest.raises(vision_model.EmptyResponse):
            await vision_model.deep_complete(client, 1, "读取")
        for fragment in (_fragment(text="文字"), _fragment(image=PNG, records=[_record()])):
            with pytest.raises(MissingSummary):
                await reader.understand(client, 1, fragment)
        for reply in (_stream('{"summary":"<think>"}'),
                      _stream('{"summary":"","summary":"正文","noInformation":true}'),
                      _stream('{"summary":"","noInformation":true,"facts":["\\u003cthink\\u003e"]}')):
            with pytest.raises(MissingSummary):
                await reader.understand(client, 1, _fragment(text="文字"))
        for reply in (_stream("").replace("[DONE]", ""), _stream("", "length")):
            with pytest.raises(vision_model.InvalidImage) as error:
                await reader.understand(client, 1, _fragment(text="文字"))
            assert not isinstance(error.value, vision_model.InvalidReply)


async def test_only_valid_summaries_feed_the_bounded_excerpt(monkeypatch):
    fragments = [dict(location="首页", summary="有效说明", text="隐藏原文"),
                 dict(location="第二页", summary="", text="其他原文")]
    send = AsyncMock(side_effect=vision_model.EmptyResponse)
    monkeypatch.setattr(vision_model, "deep_complete", send)
    assert await reader.synthesize(None, 1, fragments) == "有效片段说明节选\n首页 有效说明"
    large = [dict(location=str(i), summary="正文" * 1000) for i in range(100)]
    assert len(await reader.synthesize(None, 1, large)) == reader._OVERVIEW_LIMIT
    send.side_effect = vision_model.InvalidImage
    with pytest.raises(vision_model.InvalidImage):
        await reader.synthesize(None, 1, fragments)


async def test_completed_identities_survive_prompt_change_but_checkpoints_do_not(service, monkeypatch):
    monkeypatch.setattr(vision_model, "identities",
                        lambda *_: dict(text="text", visual="visual", transcription="ocr", model="a" * 64))
    identities = reader.fingerprints(None, lambda: False)
    previous = {key: identities[key] for key in ("text", "visual", "transcription")}
    assert previous["text"] != previous["visual"]
    runtime = service.start()
    assert await runtime.prepare(service.probe) == previous
    old = reasoning_policy.execution(previous, "high")
    assert old in reasoning_policy.compatible(runtime.identities, runtime.levels)
    first = runtime.execution
    assert first != reasoning_policy.execution(previous, runtime.level)
    service.save(runtime, "quick")
    assert await runtime.prepare(service.probe) == previous
    assert first != runtime.execution
    other = service.start()
    assert await other.prepare(service.probe) == previous
    assert other.execution == runtime.execution and other.preview_generation == runtime.preview_generation
    monkeypatch.setattr(reader, "_DECISION", reader._DECISION + "新的首读规则")
    changed = service.start()
    assert await changed.prepare(service.probe) == previous
    assert all(changed.execution[key] != runtime.execution[key] for key in ("text", "visual"))


async def test_raster_policy_changes_only_visual_execution_and_public_grants(service, monkeypatch):
    from vastarmorai_service_manager.materials_sync import knowledge_images

    monkeypatch.setattr(vision_model, "identities",
                        lambda *_: dict(text="text", visual="visual", transcription="ocr", model="a" * 64))
    initial = service.start()
    copies = await initial.prepare(service.probe)
    monkeypatch.setattr(knowledge_images, "RASTER_POLICY", "other-composite")
    changed = service.start()
    assert await changed.prepare(service.probe) == copies
    assert initial.execution["text"] == changed.execution["text"]
    assert initial.execution["visual"] != changed.execution["visual"]
    assert initial.execution_for("ocr")["transcription"] != changed.execution_for("ocr")["transcription"]
    assert initial.preview_generation != changed.preview_generation


@pytest.mark.parametrize("outcome", [EmptyMaterial, MissingSummary])
async def test_complete_business_outcomes_leave_other_slots_running(server, monkeypatch, outcome):
    complete = vision_model.deep_complete

    async def infer(client, slot, *args, **kwargs):
        value = await complete(client, slot, *args, **kwargs)
        if slot == 3:
            raise outcome
        return value

    monkeypatch.setattr(vision_model, "deep_complete", infer)
    for event in server.streaming + server.finish:
        event.set()
    async with server.run(2) as task:
        first, second = await task
    assert isinstance(first, outcome) and second == "2"
    assert server.issued == [3, 2] and not server.vision.unreleased


@pytest.mark.parametrize("outcome", [EmptyMaterial, MissingSummary])
async def test_unconfirmed_response_never_settles_a_position(server, monkeypatch, outcome):
    monkeypatch.setattr(vision_model, "deep_complete", AsyncMock(side_effect=outcome))
    async with server.run(1) as task:
        first, = await task
    assert isinstance(first, vision_model.InvalidImage)
    assert not server.issued
