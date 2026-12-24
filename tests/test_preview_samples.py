"""Offline checks for the synthetic preview acceptance runner. No user services or model files needed."""
from __future__ import annotations

import base64
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import httpx
from mcp import types
from mcp.shared.exceptions import McpError
import pytest

from tests import deep_samples, knowledge_live, preview_live as live, preview_protocol as protocol, preview_samples as data
from tests.test_knowledge_search import HEAD, SETTINGS
from vastarmorai_mcp_materials import database, knowledge, knowledge_previews, preview_candidates
from vastarmorai_service_manager.materials_sync import knowledge_worker, preview_raster as raster


@pytest.fixture(scope="module")
def sample_set():
    pytest.importorskip("PySide6.QtPdf")
    return data.samples(full=True)


def test_independent_answers_match_extracted_rows_not_distractors(sample_set):
    entries = {}
    for name, payload in sample_set.items():
        result = knowledge_worker.initial({"name": name, "data": payload, "related": {}}, lambda: False)
        entries[name] = dict(result, id=name, dataset="合成样本", stamp="test", name=name)
    assert len(entries["panel.gif"]["fragments"]) == 2
    assert entries["report.docx"]["fragments"][1]["visual"]
    assert "999" not in entries["page.html"]["fragments"][0]["text"]
    assert "999" not in entries["meter.xlsx"]["fragments"][0]["text"]
    assert knowledge_live._records(sample_set["baseline.png"])[0]["median"] == 126.4
    for case in data.cases(full=True):
        # Only OCR can approve claims that have no literal source in these offline checks.
        if case.source != "knowledge" or (case.name in entries and not any(
                part["facts"] or part["records"] for part in entries[case.name]["fragments"])):
            continue
        with preview_candidates.capture() as candidates:
            result = knowledge.search(SETTINGS, HEAD, entries, case.query, 5)
        if not case.values:
            assert not result["results"] and not candidates
            continue
        assert all(value in result["results"][0]["content"] for value in case.values), case.query
        assert candidates[0]["owner"] == case.name
        proof = knowledge_previews.resolve(entries, candidates[0])
        assert proof is not None
        if case.kind == "table":
            row, = proof["rows"]
            assert proof["columns"] == data.COLUMNS and row == [case.values[0], "ECO", "", case.values[1]]
        if case.kind == "pdf":
            assert entries[case.name]["fragments"][candidates[0]["index"]]["location"] == f"PDF 第 {case.page} 页"


def test_independent_pixels_for_every_image_and_official_member(sample_set):
    from vastarmorai_service_manager.materials_sync.product_images import product_image_at

    for case in data.cases(full=True):
        if case.kind not in ("image", "pdf") or case.source != "knowledge" or case.query.startswith("有没有"):
            continue
        expected = protocol._expected(case, sample_set)
        if case.name == "baseline.png":
            assert expected.size().toTuple() == (7680, 4320) and expected.pixel(1023, 1023) == 0xffffffff
        label = f"PDF 第 {case.page} 页" if case.page else ("图片 第 2 帧 总览" if case.frame else "图片 总览")
        assert expected == raster.from_bytes(case.name, sample_set[case.name], label)
    images = {"产品/正面.png": sample_set["baseline.png"], "产品/反面.png": sample_set["different-load.png"]}
    archive = data.archive(images)
    for name, payload in images.items():
        assert product_image_at(archive, name) == payload


def test_manifest_preserves_mcp_contract_and_forbidden_images_stay_hidden():
    case, _, forbidden, *_ = data.cases()
    result = dict(materialsVersion=HEAD.active, materialsEpoch=HEAD.epoch, source="后台录入资料",
                  results=[dict(content=" ".join(case.values))])
    reply = types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(result))],
                                 structuredContent=result)
    assert protocol.manifest(reply, forbidden, HEAD) == []
    with pytest.raises(AssertionError, match="缺少"):
        protocol.manifest(reply, case, HEAD)
    item = {"source": "knowledge", "caption": "相关图片", "kind": "image", "ref": "a" * 32}
    reply.meta = {"vastarmorai/previews": {"version": 1, "items": [item]}}
    assert protocol.manifest(reply, case, HEAD) == [item]
    with pytest.raises(AssertionError, match="反例"):
        protocol.manifest(reply, forbidden, HEAD)
    reply.meta["vastarmorai/previews"]["items"][0]["caption"] = "private-test-bench.png"
    with pytest.raises(AssertionError, match="说明"):
        protocol.manifest(reply, case, HEAD)


async def test_followup_needs_a_new_lookup_with_matching_measurement():
    payload = data.chart("R8301")
    row = knowledge_worker.initial({"name": "a.png", "data": payload, "related": {}}, lambda: False)
    entries = {"a": dict(row, id="a", dataset="合成样本", stamp="test", name="a.png")}

    def lookup(query):
        result = knowledge.search(SETTINGS, HEAD, entries, query, 5)
        return dict(call={"function": {"name": protocol.KNOWLEDGE_TOOL}}, result=result, text=json.dumps(result))

    class Replay:
        async def turn(self, messages, trace):
            trace["steps"] = self.followup if messages else [lookup(data.EXACT)]
            trace["answer"] = "126.4 和 158.2 tokens/s，输入 512 生成 128 上下文 8192 并发 4，每组一个样本。"
            messages.append(trace["answer"])

    chat = Replay()
    dual = lookup(data.EXACT.replace("单卡和双卡", "双卡"))
    chat.followup = [dual]
    await protocol.answer(chat, "", followup=True)
    wrong = dual["text"].replace("R8301", "R8302")
    for calls in ([], [lookup(data.EXACT.replace("单卡和双卡", "单卡"))],
                  [dict(dual, call={"function": {"name": "get_service_support_info"}})],
                  [dict(dual, text=wrong, result=json.loads(wrong))], [dict(dual, text="{}")]):
        chat.followup = calls
        with pytest.raises(AssertionError, match="本轮"):
            await protocol.answer(chat, "", followup=True)


def test_browser_requires_stopped_websearch_and_closed_gateway(monkeypatch):
    web = "vastarmorai-mcp-websearch"
    material = dict(id="vastarmorai-mcp-materials", type="materials", enabled=True, status="running")
    service = dict(id=web, type="websearch", enabled=True, status="running")
    calls = []

    def admin(request):
        calls.append(request.method)
        if request.method == "POST":
            assert request.url.path.endswith("/services/" + web + "/stop")
            service.update(enabled=False, status="stopped")
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, json={"services": [material, service]})

    def probe(url, **options):
        assert options["trust_env"] is False and options["json"]["method"] == "tools/list"
        assert url == gateway + "/" + web + "/mcp"
        return httpx.Response(response, json={"error": "mcp_service_unavailable"})

    gateway = "http://127.0.0.1:19001"
    response = 503
    monkeypatch.setattr(live.knowledge_formats, "_isolated", lambda *_: calls.append("guard"))
    monkeypatch.setattr(live.httpx, "post", probe)
    monkeypatch.setattr(live.sys, "stdin", iter(["continue"]))
    with httpx.Client(base_url="http://127.0.0.1:19000", transport=httpx.MockTransport(admin)) as client:
        live._browser(client, gateway, None, stage="before-restart")
        live._browser(client, gateway, None, stage="after-restart")
        assert calls == ["guard", "POST", "GET", "guard", "GET"]
        response = 200
        with pytest.raises(AssertionError, match="联网搜索仍可用"):
            live._browser(client, gateway, None, stage="after-restart")
        service.update(enabled=True, status="running")
        with pytest.raises(AssertionError, match="仅允许资料服务运行"):
            live._browser(client, gateway, None, stage="after-restart")


async def test_resource_checker_rejects_metadata_wrong_pixels_and_missing_revocation(sample_set):
    files = {"baseline.png": sample_set["different-load.png"]}
    item = {"ref": "f" * 32}
    case = data.cases()[0]
    expected = protocol._expected(case, files)
    dimensions = {"width": 960, "height": 480, "tileSize": 1024}

    class Replies:
        payload = raster.overview(expected)

        async def read_resource(self, uri):
            if self.payload is None:
                raise McpError(types.ErrorData(code=-32002, message="Preview expired"))
            block = types.BlobResourceContents(uri=uri, mimeType="image/png",
                                               blob=base64.b64encode(self.payload).decode())
            return types.ReadResourceResult(contents=[block])

    session = Replies()
    stats = await protocol._image(session, item, dimensions, expected, time.monotonic())
    assert stats["tileCount"] == 1 and stats["peakBase64Bytes"] > 0
    with pytest.raises(AssertionError, match="失效"):
        await protocol.unavailable(session, item["ref"])
    session.payload = files[case.name]
    with pytest.raises(AssertionError, match="元数据"):
        await protocol._image(session, item, dimensions, expected, time.monotonic())
    session.payload = raster.overview(raster.from_bytes("staff.png", sample_set["staff.png"], "图片 总览"))
    with pytest.raises(AssertionError, match="预览像素"):
        await protocol._image(session, item, dimensions, expected, time.monotonic())
    session.payload = None
    await protocol.unavailable(session, item["ref"])


def test_upload_rejects_nonisolated_destinations_and_cancels_a_failed_draft():
    seen = []

    def simulate(request):
        route = request.url.path.split("/")[-1]
        seen.append(route)
        if route == "upload":
            return httpx.Response(400)
        if route == "control":
            assert json.loads(request.content)["action"] == "cancel"
        return httpx.Response(200, json={"id": "a" * 32, "revision": "test", "entries": []})

    for host in ("https://example.invalid", "http://127.0.0.1:19000"):
        with httpx.Client(base_url=host, transport=httpx.MockTransport(simulate)) as client:
            with pytest.raises(ValueError):
                live.upload(client, {}, live._DATASET)
            client.headers["X-CSRF-Token"] = "test"
            if host.startswith("https:"):
                with pytest.raises(ValueError):
                    live.upload(client, {}, live._DATASET)
                continue
            assert not seen
            with pytest.raises(httpx.HTTPStatusError):
                live.upload(client, {"a.txt": b"test"}, live._DATASET)
    assert seen == ["status", "create", "upload", "control"]


@pytest.mark.parametrize("failure", [TimeoutError, KeyboardInterrupt, SystemExit])
def test_runner_always_closes_private_stack_and_removes_fixture(monkeypatch, failure):
    observed = []

    @contextmanager
    def interrupted(cli, root, args, snapshot, *, key):
        observed.append(root.parent)
        assert key and deep_samples._PATH in database.snapshot(snapshot).documents
        try:
            yield None, "", None, None
        finally:
            observed.append("closed")

    def interrupt(*args):
        raise failure

    with TemporaryDirectory() as parent:
        monkeypatch.setattr(live.smoke, "PROJECT", Path(parent))
        monkeypatch.setattr(live.materials_installed, "deployment", interrupted)
        monkeypatch.setattr(live.materials_live, "_runtime", interrupt)
        monkeypatch.setattr(live.preview_samples, "samples", lambda **_: {})
        with pytest.raises(failure):
            live.run(SimpleNamespace(package=None, full=False, browser=False))
        assert observed[1] == "closed" and not observed[0].exists()
        assert not list((Path(parent) / "build").iterdir())
