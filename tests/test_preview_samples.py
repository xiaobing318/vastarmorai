"""Offline checks for the synthetic preview acceptance runner. No user services or model files needed."""
from __future__ import annotations

import base64
from contextlib import asynccontextmanager, contextmanager
from hashlib import sha256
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
from tests.evidence_fixtures import accepted
from tests.test_knowledge_search import HEAD, SETTINGS
from vastarmorai_mcp_materials import database, knowledge, knowledge_previews, preview_candidates
from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_understand, preview_raster as raster


@pytest.fixture(scope="module")
def sample_set():
    pytest.importorskip("PySide6.QtPdf")
    return data.samples(full=True)


def _completed(name, payload, owner=None):
    fragments = [knowledge_understand.extract(part) for part in knowledge_files.iter_fragments(name, payload, {})]
    assert all(not part["facts"] for part in fragments)
    item = accepted(dict(state="ready", id=owner or name, name=name, dataset="合成样本",
                         digest=sha256(payload).hexdigest(), fragments=fragments))
    item["stamp"] = database.pair_stamp(item)
    return item


def test_independent_answers_match_extracted_rows_not_distractors(sample_set):
    entries = {name: _completed(name, payload) for name, payload in sample_set.items()}
    assert len(entries["panel.gif"]["fragments"]) == 2
    assert entries["report.docx"]["fragments"][1]["visual"]
    assert "999" not in entries["page.html"]["fragments"][0]["text"]
    assert "999" not in entries["meter.xlsx"]["fragments"][0]["text"]
    assert knowledge_live._records(sample_set["baseline.png"])[0]["median"] == 126.4
    for name in ("baseline.png", "staff.png", "instruction.png"):
        source = data.SOURCE if name == "baseline.png" else data.PRIVATE_SOURCE
        assert {row["source"] for row in knowledge_live._records(sample_set[name])} == {source}
        assert protocol._PRIVATE.search(source)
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
    entries = {"a": _completed("a.png", payload, "a")}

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


async def test_two_offline_readers_verify_the_same_chart_without_sharing_private_refs(monkeypatch):
    second = live.materials_installed._SECOND
    sessions, expired = [], []

    @asynccontextmanager
    async def connect(gateway, model, *, reader=""):
        assert reader in ("", second)
        sessions.append(reader)
        yield SimpleNamespace(session=reader)

    async def check(session, case, *_args, **_kwargs):
        return {"ref": "peer" if session else "primary"}

    async def unavailable(session, value):
        assert not session
        expired.append(value)

    async def info(session, item):
        assert not session and item == {"ref": "primary"}

    async def done(*_args, **_kwargs):
        pass

    monkeypatch.setattr(protocol.customer_stack, "connect", connect)
    monkeypatch.setattr(protocol, "check", check)
    monkeypatch.setattr(protocol, "unavailable", unavailable)
    monkeypatch.setattr(protocol, "info", info)
    monkeypatch.setattr(protocol, "answer", done)
    errors, anchor = await protocol.suite("http://127.0.0.1", "", {}, HEAD, full=False)
    assert sessions == [second, "", ""] and not errors and anchor == {"ref": "primary"}
    assert "peer" in expired


@pytest.mark.parametrize("fault", ["service", "config", "gateway", "proxy", "cron"])
def test_browser_allows_only_two_packaged_materials_readers(monkeypatch, tmp_path, fault):
    services = [dict(id=name, type="materials", enabled=True, status="running") for name in sorted(live._READERS)]
    config = tmp_path / "config.json"
    expected = dict(gateway={"maxConcurrentMcpRequests": 1, "enableCorsProxy": False}, materialsSync={"enabled": False},
                    mcpServers=[dict(s) for s in services])
    config.write_text(json.dumps(expected))
    runtime = dict(configPath=str(config), endpoints=dict.fromkeys(["admin", "gateway", "public", "llama", *live._READERS]))
    calls = []

    def admin(request):
        calls.append(request.method)
        assert request.method == "GET" and request.url.path.endswith("/services")
        return httpx.Response(200, json={"services": services})

    gateway = "http://127.0.0.1:19001"
    monkeypatch.setattr(live.knowledge_formats, "_isolated", lambda *_: calls.append("guard"))
    monkeypatch.setattr(live.materials_live, "_runtime", lambda *_: (None, runtime))
    monkeypatch.setattr(live.httpx, "post", lambda *_a, **_kw: pytest.fail("Unexpected extra request"))
    monkeypatch.setattr(live.sys, "stdin", iter(["continue"]))
    with httpx.Client(base_url="http://127.0.0.1:19000", transport=httpx.MockTransport(admin)) as client:
        live._browser(client, gateway, None, stage="before-restart")
        live._browser(client, gateway, None, stage="after-restart")
        assert calls == ["guard", "GET", "guard", "GET"]
        if fault == "service":
            services[0].update(type="websearch")
        elif fault == "config":
            expected["mcpServers"][0].update(type="websearch")
        elif fault == "gateway":
            runtime["endpoints"]["vastarmorai-mcp-websearch"] = ""
        elif fault == "proxy":
            expected["gateway"]["enableCorsProxy"] = True
        else:
            expected["materialsSync"]["enabled"] = True
        config.write_text(json.dumps(expected))
        with pytest.raises(AssertionError):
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
        monkeypatch.setattr(live, "_verify_readers", interrupt)
        monkeypatch.setattr(live.preview_samples, "samples", lambda **_: {})
        with pytest.raises(failure):
            live.run(SimpleNamespace(package=None, full=False, browser=False, work_root=Path(parent) / "build"))
        assert observed[1] == "closed" and not observed[0].exists()
        assert not list((Path(parent) / "build").iterdir())
