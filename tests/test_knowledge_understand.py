"""Exercise the exact private SmartXH protocol without loading any weights."""

import base64
from concurrent.futures import CancelledError
import json
from unittest.mock import AsyncMock

import httpx
import pytest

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
    assert answer["facts"] == ["仅限本次测试\n" + row, "还需复核。"]
    assert answer["summary"] == "" and answer["pending"] == [] and not answer["visual"]


@pytest.mark.parametrize("image", [None, PNG])
async def test_typed_inputs_and_only_source_evidence_automatically_admitted(image):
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
        assert body["chat_template_kwargs"]["enable_thinking"] is False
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
    async with httpx.AsyncClient(transport=httpx.MockTransport(request), base_url="http://unit") as client:
        answer = await knowledge.understand(client, 6, fragment, "邻页型号")
    assert answer["summary"] == reply["summary"] and answer["uncertain"] == reply["uncertain"]
    assert answer["facts"] == [original] and answer["pending"] == [claim]
    assert answer["visual"] == bool(image) and answer["records"] == []
    assert "image" not in answer and "approved" not in answer
    assert json.loads(json.dumps(answer)) == answer


async def test_checked_records_remain_exact_instead_of_regenerating_them(monkeypatch):
    rows = [{"median": i, "gpu": "显卡"} for i in range(60)]
    complete = AsyncMock(return_value="不同硬件下的吞吐量随并发变化。")
    monkeypatch.setattr(model, "complete", complete)
    result = await knowledge.understand(None, 2, _fragment(image=PNG, records=rows))
    assert result["records"] == rows and not result["facts"] and not result["pending"]
    assert result["summary"] == complete.return_value
    prompt = complete.await_args.args[2]
    assert prompt.count('"median"') == 3
    assert complete.await_args.kwargs["max_tokens"] < 256


async def test_scan_without_literal_evidence_is_reviewable_but_private(monkeypatch):
    caption = "图片展示了串行和并行执行的过程。"
    monkeypatch.setattr(model, "complete", AsyncMock(return_value=json.dumps({"summary": caption})))
    result = await knowledge.understand(None, 2, _fragment(image=PNG))
    assert not result["facts"] and result["pending"] == [caption]


async def test_one_request_for_overview_and_detail_with_disjoint_evidence():
    calls = []
    overview = dict(_fragment(image=PNG, records=[{"median": 12}]), location="图片 总览")
    detail = dict(_fragment(image=PNG), location="图片 局部 0,0,1,1")

    def request(req):
        body = json.loads(req.content)
        calls.append(body)
        parts = body["messages"][0]["content"]
        assert body["max_tokens"] <= 160 and len(req.content) <= 32 << 20
        assert [part["type"] for part in parts] == ["text", "image_url", "image_url"]
        assert "图片 局部 0,0,1,1" in parts[0]["text"]
        assert "base64" not in parts[0]["text"]
        return httpx.Response(200, text=_stream("吞吐量随并发变化\n纵轴为每秒处理量"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(request), base_url="http://unit") as client:
        chart, crop = await knowledge.understand_chart(client, 6, overview, detail)
    assert len(calls) == 1
    assert chart["records"] == overview["records"] and not crop["records"]
    assert chart["location"] == overview["location"] and crop["location"] == detail["location"]
    assert "吞吐量" in chart["summary"] and "纵轴" in crop["summary"]
    assert not chart["facts"] and not crop["facts"]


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
                                    {"summary": 123}, {"summary": "摘要", "facts": "12 ms"},
                                    {"summary": "摘要", "facts": ["x" * 601]}, {"summary": "\ud800"}])
async def test_invalid_interpretations_do_not_replace_source(monkeypatch, result):
    monkeypatch.setattr(model, "complete", AsyncMock(return_value=json.dumps(result)))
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
    monkeypatch.setattr(model, "complete", complete)
    rows = [dict(knowledge.extract(_fragment()), summary=f"段落{i} " + "例" * 1300) for i in range(512)]
    assert await knowledge.synthesize(None, 0, rows[:1]) == rows[0]["summary"]
    complete.assert_not_called()
    assert await knowledge.synthesize(None, 0, rows) == "全文概述"
    prompt = complete.await_args.args[2]
    assert "段落0 " in prompt and "段落511 " in prompt and len(prompt) < 16000
    assert not any(row["facts"] for row in rows)


def test_evidence_preserves_blank_columns_and_table_rows():
    from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments

    page, = iter_fragments("values.csv", b"station,ECO,BOOST\nA1,,10\nB2,20,\n")
    row = "station\tECO\tBOOST\nA1\t\t10\nB2\t20\t"
    assert page["text"] == row
    assert knowledge.extract(page)["facts"] == [row]
