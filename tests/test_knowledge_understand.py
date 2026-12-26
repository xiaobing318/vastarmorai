"""Exercise the exact private SmartXH protocol without loading any weights."""

import base64
from concurrent.futures import CancelledError
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from tests.test_knowledge_search import _record
from vastarmorai_service_manager.materials_sync import knowledge_understand as knowledge, vision_model as model


PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _fragment(text="", image=None, records=None):
    return {"location": "第 2 页", "text": text, "image": image, "records": records or []}


def _stream(reply):
    mid = len(reply) // 2
    values = [{"delta": {"content": reply[:mid]}}, {"delta": {"content": reply[mid:]}},
              {"delta": {}, "finish_reason": "stop"}]
    return "".join("data: " + json.dumps({"choices": [value]}) + "\n\n" for value in values) + "data: [DONE]\n"


def test_projection_change_only_invalidates_visual_copies(tmp_path, monkeypatch):
    preset = tmp_path / "models.ini"
    model_file = tmp_path / "smart.gguf"
    projection = tmp_path / "projector.gguf"
    model_file.write_bytes(b"GGUFsmart")
    projection.write_bytes(b"GGUFprojection")
    text_only = f"[SmartXH]\nmodel = {model_file.as_posix()}\n"
    preset.write_text(text_only)

    def identities():
        return knowledge.fingerprints(preset, lambda: False)

    first = identities()
    assert first["text"] and first["visual"] == first["transcription"] == ""
    with pytest.raises(ValueError):
        model.fingerprint(preset, lambda: False)
    preset.write_text(text_only + f"mmproj={projection.as_posix()}\n")
    second = identities()
    assert second["transcription"] == model.fingerprint(preset, lambda: False)
    projection.write_bytes(b"GGUFnewprojection")
    third = identities()
    assert first["text"] == second["text"] == third["text"]
    assert len({first["visual"], second["visual"], third["visual"]}) == 3
    with monkeypatch.context() as patch:
        patch.setattr(knowledge, "_COUNTER_VERSION", "counter-v3")
        previous = identities()
        assert previous["transcription"] == third["transcription"]
        for kind in ("text", "visual"):
            assert previous[kind] == third[kind]
            assert previous[kind + "Execution"] != third[kind + "Execution"]
    with monkeypatch.context() as patch:
        patch.setattr("vastarmorai_service_manager.materials_sync.evidence_review.FINGERPRINT", "changed")
        changed = identities()
        assert changed["text"] != third["text"] and changed["visual"] != third["visual"]
        assert changed["transcription"] == third["transcription"]
    monkeypatch.setattr(knowledge, "_READER", "next")
    assert identities()["text"] != third["text"] and identities()["visual"] != third["visual"]
    with pytest.raises(CancelledError):
        knowledge.fingerprints(preset, lambda: True)
    projection.unlink()
    with pytest.raises(FileNotFoundError):
        identities()


def test_literal_passages_preserve_conditions_and_do_not_clip_numbers():
    row = "双卡，输入 2048，输出 128，总吞吐 1737.015747 tokens/s。"
    long = "段" * 597 + "1737.015747 tokens/s"
    fragment = _fragment(f"仅限本次测试\r\n{row}\n{long}\n还需复核。")
    answer = knowledge.extract(fragment)
    assert answer["text"] == fragment["text"]
    assert answer["candidates"] == answer["pending"] == ["仅限本次测试\n" + row, long, "还需复核。"]
    assert answer["summary"] == "" and answer["facts"] == [] and not answer["visual"]


@pytest.mark.parametrize("image", [None, PNG])
async def test_typed_inputs_retain_literal_and_visual_candidates_without_granting_approval(image):
    original = "仅双卡测试，延迟 12 ms。"
    claim = "单卡测试，延迟 12 ms。"
    reply = {"summary": "这是性能测试", "facts": [original, claim, claim], "uncertain": "单卡样本待确认",
             "records": [{"median": 12}], "approved": True}

    def request(req):
        assert req.url.path == "/v1/chat/completions" and req.url.params["autoload"] == "false"
        body = json.loads(req.content)
        assert body["model"] == "SmartXH" and body["id_slot"] == 6 and body["temperature"] == 0
        assert body["tool_choice"] == "none" and "tools" not in body
        assert body["response_format"] == {"type": "json_object"}
        assert body["chat_template_kwargs"]["enable_thinking"] is True
        assert body["reasoning_effort"] == "xhigh" and body["reasoning_control"]
        assert not {"max_tokens", "reasoning_budget_tokens", "thinking_budget_tokens"} & body.keys()
        parts = body["messages"][0]["content"]
        assert parts[0]["type"] == "text"
        assert "邻页型号" in parts[0]["text"] and original in parts[0]["text"]
        assert "base64" not in parts[0]["text"]
        if image is None:
            assert len(parts) == 1
        else:
            assert parts[1] == {"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(image).decode()}}
        return httpx.Response(200, text=_stream(json.dumps(reply, ensure_ascii=False)))

    fragment = _fragment(original, image)
    async with httpx.AsyncClient(transport=httpx.MockTransport(request), base_url="http://unit",
                                 params={"model": "SmartXH"}) as client:
        with model.reasoning("xhigh"):
            answer = await knowledge.understand(client, 6, fragment, "邻页型号")
    assert answer["summary"] == reply["summary"] and answer["uncertain"] == reply["uncertain"]
    assert not answer["facts"] and answer["pending"] == answer["candidates"] == ([original, claim] if image else [original])
    assert answer["visual"] == bool(image) and answer["records"] == []
    assert "image" not in answer and "approved" not in answer
    assert json.loads(json.dumps(answer)) == answer


async def test_checked_records_remain_exact_instead_of_regenerating_them(monkeypatch):
    rows = [_record(2, 866.98291, pp=512), _record(2, 1737.015747), _record(2, 450, concurrency=2),
            _record(3, 1698.837158), _record(2, 1737.015747, source="A2"), _record(3, 320, concurrency=2)]
    reply = {"summary": "柱形高度表示批量吞吐量。模型擅自写入了 1700 tokens/s。延迟为一百秒。",
             "facts": ["错误标记"], "records": [_record(4, 7000)], "uncertain": "个别标签模糊"}
    complete = AsyncMock(return_value=json.dumps(reply))
    monkeypatch.setattr(model, "deep_complete", complete)
    result = await knowledge.understand(None, 2, _fragment(image=PNG, records=rows))
    assert result["records"] == rows and not result["facts"] and not result["pending"]
    assert result["uncertain"] == reply["uncertain"]
    caption, original = result["summary"].split("\n\n")
    assert "未核实" in caption and reply["summary"] in caption
    assert original == knowledge._example(rows) and "1700" not in original and "一百秒" not in original
    assert result["safety"] == "unknown"
    prompt = complete.await_args.args[2]
    assert complete.await_args.kwargs["json_object"] and "max_tokens" not in complete.await_args.kwargs
    assert "不写数字" not in prompt and "严格用以下" not in prompt
    for text in (prompt, result["summary"]):
        for field in ("1737.015747 tokens/s", "1698.837158 tokens/s", "Qwen4-35B-A3B", "R9700", "Q6_K",
                      "批量", "native", "输入 2048", "生成 128", "上下文 98304", "并发 8", "1 轮", "1 个样本"):
            assert field in text
        assert text.count("1737.015747") == 1 and "866.98291" not in text and "7000" not in text
        assert "2 卡的批量总吞吐量中位数更高" in text
    assert knowledge._example(rows) == knowledge._example(rows[::-1])


@pytest.mark.parametrize("changed", [
    {"gpu": "R9600D"}, {"model": "New"}, {"quantization": "Q8_0"}, {"mode": "off"}, {"split": "8k"},
    {"metric": "output_tps"}, {"category": "variant"}, {"channel": "fixed"}, {"rounds": 2},
    {"pp": 512}, {"tg": 512}, {"ctx": 8192}, {"sample_count": 4}, {"concurrency": 4},
])
def test_chart_never_compares_mismatched_conditions(changed):
    text = knowledge._example([_record(), _record(3, 45, **changed)])
    assert "缺少仅卡数不同的同条件记录" in text and text.count("tokens/s") == 1


def test_conflict_is_excluded_even_after_a_later_duplicate():
    rows = [_record(), _record(2, 59.5), _record(), _record(3, 554, metric="unknown")]
    assert "冲突" in knowledge._example(rows)
    text = knowledge._example([*rows, _record(3, 1.75, metric="latency_s", channel="speed", split="throughput_8k", pp=0)])
    assert "1.75 秒" in text and "throughput_8k" in text and "已排除" in text
    assert "pp=0" in text and "输入 0" not in text
    assert all(term not in text for term in ("143.1", "59.5", "554"))
    assert "中位数相同" in knowledge._example([_record(3), _record(2)])


@pytest.mark.parametrize("repeat", [True, False])
async def test_scan_caption_cannot_become_evidence(monkeypatch, repeat):
    caption = "图片展示了串行和并行执行的过程。"
    reply = {"summary": caption, "facts": [caption] if repeat else []}
    monkeypatch.setattr(model, "deep_complete", AsyncMock(return_value=json.dumps(reply)))
    result = await knowledge.understand(None, 2, _fragment(image=PNG))
    assert not result["facts"] and not result["pending"] and result["summary"] == caption


async def test_one_request_for_overview_and_detail_with_disjoint_evidence():
    calls = []
    overview = dict(_fragment(image=PNG, records=[_record()]), location="图片 总览")
    detail = dict(_fragment(image=PNG), location="图片 局部 0,0,1,1")

    def request(req):
        body = json.loads(req.content)
        calls.append(body)
        parts = body["messages"][0]["content"]
        assert "max_tokens" not in body and len(req.content) <= 32 << 20
        assert body["chat_template_kwargs"]["enable_thinking"] and "reasoning_effort" not in body
        assert body["response_format"] == {"type": "json_object"}
        assert [part["type"] for part in parts] == ["text", "image_url", "image_url"]
        assert "图片 局部 0,0,1,1" in parts[0]["text"]
        assert "base64" not in parts[0]["text"]
        return httpx.Response(200, text=_stream(json.dumps({"summary": "吞吐量随并发变化", "detail": "纵轴为每秒处理量"})))

    async with httpx.AsyncClient(transport=httpx.MockTransport(request), base_url="http://unit",
                                 params={"model": "SmartXH"}) as client:
        chart, crop = await knowledge.understand_chart(client, 6, overview, detail)
    assert len(calls) == 1
    assert chart["records"] == overview["records"] and not crop["records"]
    assert chart["location"] == overview["location"] and crop["location"] == detail["location"]
    assert "吞吐量" in chart["summary"] and "纵轴" in crop["summary"]
    assert not chart["facts"] and not crop["facts"]


@pytest.mark.parametrize("detail", [None, "", "横轴是并发数", "横轴 是 并发数。"])
async def test_missing_or_repeated_crop_cannot_replace_a_real_interpretation(monkeypatch, detail):
    reply = {"summary": "横轴是并发数", "detail": detail}
    monkeypatch.setattr(model, "deep_complete", AsyncMock(return_value=json.dumps(reply)))
    part, = await knowledge.understand_chart(None, 0, _fragment(image=PNG, records=[_record()]), _fragment(image=PNG))
    assert part["summary"].startswith("图表总览 · 模型说明（未核实）\n横轴是并发数") and part["records"] == [_record()]


@pytest.mark.parametrize("detail", ["999 tokens/s", "局部有3组曲线，标出了 X2 型号的结果。"])
@pytest.mark.parametrize("blocked,expected", [(True, "blocked"), (False, "allowed"), (None, "unknown")])
async def test_numeric_chart_notes_remain_descriptive(monkeypatch, detail, blocked, expected):
    reply = {"summary": "X2 测试有 3 组曲线。", "uncertain": "第2组单位不清。", "detail": detail,
             "facts": [{"value": "999"}], "blocked": blocked}
    monkeypatch.setattr(model, "deep_complete", AsyncMock(return_value=json.dumps(reply)))
    chart, crop = await knowledge.understand_chart(
        None, 0, _fragment(image=PNG, records=[_record()]), _fragment(image=PNG))
    assert reply["summary"] in chart["summary"] and chart["uncertain"] == reply["uncertain"]
    assert crop["summary"].endswith(detail) and "未核实" in crop["summary"]
    assert chart["records"] == [_record()] and not crop["records"]
    for part in (chart, crop):
        assert not part["facts"] and not part["pending"] and part["safety"] == expected


async def test_new_pixels_do_not_repeat_an_excluded_text_read(monkeypatch):
    read = AsyncMock(return_value=json.dumps({"summary": "柱状图有 2 组", "detail": "纵轴单位为秒", "blocked": False}))
    monkeypatch.setattr(model, "deep_complete", read)
    original = _fragment("跳过原文", PNG, [_record()])
    crop = _fragment("跳过局部", PNG)
    parts = await knowledge.understand_chart(None, 0, original, crop, pixels_only=True)
    assert len(parts) == 2
    for part in parts:
        assert not part["text"] and not part["facts"] and not part["records"] and part["safety"] == "allowed"
        assert "实测示例" not in part["summary"]
    assert "跳过" not in read.await_args.args[2] and "记录示例" not in read.await_args.args[2]
    assert read.await_args.args[3] == read.await_args.kwargs["detail"] == PNG
    assert original == _fragment("跳过原文", PNG, [_record()])


@pytest.mark.parametrize("limited", ["pixels", "bytes"])
async def test_two_views_share_one_pixel_and_encoded_transfer_budget(monkeypatch, limited):
    request = AsyncMock(return_value="读图")
    monkeypatch.setattr(model, "_request", request)
    if limited == "pixels":
        monkeypatch.setattr(model, "_MAX_PIXELS", 1)
    else:
        monkeypatch.setattr(model, "_MAX_BYTES", 2048 + len(base64.b64encode(PNG)) + 8)
    assert await model.complete(None, 0, "图", PNG) == "读图"
    with pytest.raises(model.InvalidImage):
        await model.complete(None, 0, "图", PNG, detail=PNG)
    request.assert_awaited_once()


@pytest.mark.parametrize("result", ["bad", [], {}, {"summary": "", "facts": []},
                                    {"summary": 123}, {"summary": "\ud800"}])
async def test_invalid_interpretations_do_not_replace_source(monkeypatch, result):
    monkeypatch.setattr(model, "deep_complete", AsyncMock(return_value=json.dumps(result)))
    source = _fragment("已确认的原文", PNG)
    with pytest.raises(ValueError):
        await knowledge.understand(None, 0, source)
    assert source == _fragment("已确认的原文", PNG)


@pytest.mark.parametrize("image", [b"%PDF-1.7", b"\x89PNG\r\n\x1a\n", PNG[:16] + b"\xff" * 8 + PNG[24:]])
async def test_malformed_or_unbounded_views_are_not_dispatched(image):
    with pytest.raises(model.InvalidImage):
        await model.complete(None, 0, "读取图片", image)


async def test_synthesis_uses_bounded_fragment_summaries_and_cannot_add_facts(monkeypatch):
    complete = AsyncMock(return_value="全文概述")
    monkeypatch.setattr(model, "deep_complete", complete)
    rows = [dict(knowledge.extract(_fragment()), summary=f"段落{i} " + "例" * 1300) for i in range(512)]
    assert await knowledge.synthesize(None, 0, rows[:1]) == rows[0]["summary"]
    complete.assert_not_called()
    summary = await knowledge.synthesize(None, 0, rows)
    assert "128 个片段" in summary and "512 个片段" in summary and summary.endswith("全文概述")
    prompt = complete.await_args.args[2]
    assert "段落0 " in prompt and "段落511 " in prompt and len(prompt) < 16000
    assert not any(row["facts"] for row in rows)


async def test_synthesis_can_use_late_context_and_identifies_missing_fragments(monkeypatch):
    complete = AsyncMock(return_value="两页分别交代环境与实测范围。")
    monkeypatch.setattr(model, "deep_complete", complete)
    rows = [{"location": "第一页", "summary": "配置" * 500 + "系统为 Ubuntu", "uncertain": "表头模糊"},
            {"location": "第二页", "summary": "实测覆盖不代表全部项目"}]
    assert await knowledge.synthesize(None, 0, rows) == complete.return_value
    prompt = complete.await_args.args[2]
    assert all(term in prompt for term in ("第一页", "第二页", "Ubuntu", "表头模糊", "实测覆盖"))
    rows.append({"location": "第三页", "summary": ""})
    assert "3 个片段中 2 个片段" in await knowledge.synthesize(None, 0, rows)


def test_evidence_preserves_blank_columns_and_table_rows():
    from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments

    page, = iter_fragments("values.csv", b"station,ECO,BOOST\nA1,,10\nB2,20,\n")
    row = "station\tECO\tBOOST\nA1\t\t10\nB2\t20\t"
    assert page["text"] == row
    part = knowledge.extract(page)
    assert not part["facts"] and part["rows"] == [2, 3]
    assert part["pending"] == ["station\tECO\tBOOST\nA1\t\t10", "station\tECO\tBOOST\nB2\t20\t"]


async def test_long_document_explanation_keeps_complete_business_fields(monkeypatch):
    explanation = "覆盖范围与性能结果分开列示。" * 240
    request = AsyncMock(side_effect=[json.dumps({"summary": explanation}), explanation * 2, "字" * 8193])
    monkeypatch.setattr(model, "deep_complete", request)
    part = await knowledge.understand(None, 0, _fragment(image=PNG))
    assert part["summary"] == explanation
    assert await knowledge.synthesize(None, 0, [part, part]) == explanation * 2
    excerpt = await knowledge.synthesize(None, 0, [part, part])
    assert excerpt.startswith("有效片段说明节选") and explanation in excerpt and len(excerpt) <= 8192
