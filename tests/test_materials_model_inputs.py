"""Probe actual first-read HTTP bodies from both pipelines, using only synthetic files and a mock transport."""
from __future__ import annotations

from base64 import b64decode
from hashlib import sha256
import json
from pathlib import PurePosixPath

import httpx
import pytest

from tests import knowledge_samples as samples, test_knowledge_files as fixtures
from tests.preview_samples import illustrated_word
from tests.review_responses import supported
from tests.test_knowledge_store import repo
from tests.test_materials_vision import _stream
from tests.test_product_images import package
from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_understand, knowledge_worker
from vastarmorai_service_manager.materials_sync import official_understanding, vision_model
from vastarmorai_service_manager.materials_sync.pipeline import assessment
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


@pytest.fixture(scope="module")
def documents():
    pytest.importorskip("PySide6.QtPdf")
    from PySide6.QtGui import QImage

    files = samples.samples()
    files.update({"copy.markdown": files["spec.md"], "page.htm": files["page.html"],
                  "copy.jpeg": files["rotated.jpg"], "pages.pdf": fixtures._pdf(),
                  "blank.pdf": samples._pdf("1 g 0 0 360 180 re f")})
    assert {PurePosixPath(name).suffix for name in files} == knowledge_files.SUPPORTED_SUFFIXES
    files["image.docx"] = illustrated_word("正文", files["chart.png"])
    large = QImage.fromData(files["chart.png"]).scaled(3400, 900)
    files["pair.png"] = fixtures._record(samples._encode(large, "PNG"))
    return files


async def _read(repo, official, item, generate, safety):
    name, data = item["name"], item["data"]
    if official:
        url = "https://www.vastarmor.com.cn/static/upload/" + name
        record = dict(title="合成样本", url=url, body="", links={url: repo.put_blob(data)}, source={})
        result = await official_understanding.interpret(repo, record, True, generate, {"fragments": []}, lambda: None)
        assert all(p["url"] == url and p["sha256"] == sha256(data).hexdigest() for p in result["fragments"])
    else:
        result = await knowledge_worker.interpret(item, None, None, {"text": "t", "visual": "v"}, generate,
                                                  lambda _: None, lambda: False)
    assert result["state"] == "ready" and not result.get("skipped")
    assert bool(result["overview"].strip()) == (safety == "allowed")
    assert all(p["safety"] == safety for p in result["fragments"])
    return result["fragments"]


@pytest.mark.parametrize(("official", "level"), [(False, "low"), (True, "")])
@pytest.mark.parametrize(("verdict", "safety"), [
    ({"blocked": False}, "allowed"),
    ({"blocked": True}, "blocked"),
    ({}, "unknown"),
    ({"blocked": "false"}, "unknown"),
])
async def test_both_sources_send_each_format_as_json_with_the_bound_text_images_and_effort(
        repo, documents, official, level, verdict, safety):
    files = dict(documents)
    members = ("nested/chart.png", "rotated.jpg")
    if official:
        files["pictures.zip"] = package((members[0], files["chart.png"]), (members[1], files["rotated.jpg"]))

    for name, data in files.items():
        item = dict(name=name, data=data) if official else samples.mock_upload(name, data)
        blank = name == "blank.pdf"
        calls = []
        screens = []
        positions = []

        def respond(request):
            assert request.url.path == "/v1/chat/completions" and request.url.params["autoload"] == "false"
            body = json.loads(request.content)
            assert body["model"] == "fixture" and body["response_format"] == {"type": "json_object"}
            assert body["reasoning_control"] is True and body["chat_template_kwargs"]["enable_thinking"] is True
            assert body.get("reasoning_effort") == (level or None) and ("reasoning_effort" in body) == bool(level)
            prompt, *pictures = body["messages"][0]["content"]
            source = json.loads(prompt["text"].splitlines()[-1])
            images = [b64decode(image["image_url"]["url"].split(",", 1)[1], validate=True) for image in pictures]
            if "validity" in prompt["text"]:
                assert "noInformation" not in prompt["text"] and "summary" not in prompt["text"]
                screens.append((source, images))
                return httpx.Response(200, text=_stream('{"validity":"valid"}'))
            assert "noInformation" in prompt["text"] and "summary" in prompt["text"]
            calls.append((source, images))
            reply = {"noInformation": blank, "summary": "" if blank else "流量图示和设备适用条件", **verdict}
            if len(images) == 2:
                reply["detail"] = "可辨认横坐标与标记"
            return httpx.Response(200, text=_stream(json.dumps(reply)))

        async def generate(operation):
            if operation.purpose == "align":
                assert operation.keywords["image"] is None
                return supported(operation)
            if operation.purpose == "verify":
                assert operation.keywords["image"] in [image for _, batch in calls for image in batch]
                assert json.loads(operation.keywords["prompt"].splitlines()[-1]) == {}
                return '{"blocked":false,"facts":[]}'
            if operation.func == knowledge_understand.synthesize:
                return "合成页段综合说明"
            if operation.purpose == "validity":
                assert operation.func is assessment.screen
                assert len(screens) == len(calls)
                return await operation(client, 0)
            assert operation.purpose == "understand"
            if operation.func == knowledge_understand.understand_chart:
                views = [operation.keywords[k] for k in ("overview", "detail")]
            else:
                assert operation.func == knowledge_understand.understand
                views = [operation.keywords["fragment"]]
            positions.extend(v["location"] for v in views)
            count = len(calls)
            try:
                return await operation(client, 0)
            finally:
                assert len(screens) == len(calls) == count + 1
                source, images = calls[-1]
                preliminary, original = screens[-1]
                assert preliminary["位置"] == views[0]["location"] and preliminary["原文"] == views[0]["text"]
                assert original == images
                assert images == [v["image"] for v in views if v.get("image")]
                if knowledge_understand.ordinary_image(views[0]):
                    assert source == {}  # Do not forward neighbouring text to a visual observation.
                else:
                    assert source["位置"] == views[0]["location"] and source["原文"] == views[0]["text"]
                if len(views) == 2:
                    assert source["局部"] == views[1]["location"] and len(images) == 2
                    assert preliminary["局部"] == source["局部"]

        async with httpx.AsyncClient(base_url="http://fixture", params={"model": "fixture"},
                                      transport=httpx.MockTransport(respond)) as client:
            with vision_model.reasoning(level, lambda: None):
                if blank:
                    # A safety veto or malformed verdict conflicts with a definitive empty-page decision.
                    with pytest.raises(EmptyMaterial if verdict.get("blocked", False) is False else MissingSummary):
                        await _read(repo, official, item, generate, safety)
                    assert positions == ["PDF 第 1 页"] and len(calls[0][1]) == 1
                    continue
                result = await _read(repo, official, item, generate, safety)
        assert positions == [part["location"] for part in result] and all(p["summary"] for p in result)
        if name == "pictures.zip":
            assert [part["name"] for part in result] == list(members) and len(calls) == 2
        elif name == "pages.pdf":
            assert positions == ["PDF 第 1 页", "PDF 第 2 页"] and all(len(images) == 1 for _, images in calls)
        elif name == "image.docx":
            assert len(calls) == 2 and not calls[0][1] and calls[1][1]
        elif name.endswith(".pptx"):
            expected, = knowledge_files.iter_fragments(name, data)
            assert calls[0][0]["原文"] == expected["text"] and not calls[0][1]
            if official:
                assert positions == ["幻灯片 1"]
            else:
                assert positions == ["幻灯片 1", "幻灯片 1 整页"]
                assert calls[1][0]["原文"] == ""
                assert calls[1][1] == [item["_frames"].read(page=1)]
        elif name == "pair.png":
            assert len(calls) == 1 and len(calls[0][1]) == 2 and len(positions) == 2
        else:
            assert len(calls) == 1
            visual = PurePosixPath(name).suffix in knowledge_files.IMAGE_TYPES or name.endswith(".pdf")
            assert bool(calls[0][1]) == visual
