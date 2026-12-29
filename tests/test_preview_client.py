"""MCP wire contract and fail-closed boundaries for managed presentation data."""

import asyncio
from base64 import b64decode
from dataclasses import replace
import json
import time
from unittest.mock import AsyncMock

import anyio
import httpx
from mcp import types
from mcp.shared.exceptions import McpError
import pytest
from starlette.testclient import TestClient

from tests.fixtures.manual_inputs import _picture
from tests.fixtures.manual_search import CONFIG
from tests.fixtures.manual_store import _withdraw, repo
from tests.fixtures.manual_verification import NAME, channel as loopback, manager
from tests.fixtures.manual_preview import _add, _allow
from vastarmorai_mcp_materials import knowledge_verify as channel, preview_candidates, preview_client as client
from vastarmorai_mcp_materials.config import load_server_config
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, create_mcp


_REF = "0123456789abcdef" * 2
_URI = f"vastarmorai://preview/{_REF}/"
_HEADING = {"kind": "image", "source": "knowledge", "caption": "合成吞吐量对比"}
_ITEM = {**_HEADING, "ref": _REF}
_INFO = {**_HEADING, "width": 7680, "height": 4320, "tileSize": 1024}


def _json(value):
    return 200, "application/json", channel.encode(value)


@pytest.fixture
def reader(repo, monkeypatch):
    monkeypatch.setattr(channel, "_peer", {"port": 12345})
    monkeypatch.setattr(channel, "post", AsyncMock(return_value=_json({"items": [_ITEM]})))
    return create_mcp(load_server_config(CONFIG, database=repo.path))


async def test_metadata_scoped_to_actual_invocation(reader, monkeypatch):
    mcp, index = reader
    head = index._head()

    def search(query, limit):
        assert preview_candidates.enabled()
        preview_candidates.add({"owner": "private", "proof": {"index": int(query)}})
        return {"category": "Knowledge", "source": "后台录入资料", "status": "ok",
                "materialsVersion": head.active, "materialsEpoch": head.epoch,
                "results": [{"content": query}], "truncated": False, "answerGuidance": "保留单位"}

    async def register(path, body, deadline, limit):
        value = json.loads(body)
        assert path.endswith("/previews/register") and value["revision"] == head.revision
        assert time.monotonic() < deadline <= time.monotonic() + 0.25
        candidate, = value["candidates"]
        ref = str(candidate["proof"]["index"]) * 32
        await asyncio.sleep(0)
        return _json({"items": [{**_ITEM, "ref": ref}]})

    monkeypatch.setattr(index, "search_knowledge", search)
    channel.post.side_effect = register
    replies = await asyncio.gather(*(mcp.call_tool(KNOWLEDGE_TOOL, {"query": q}) for q in ("1", "2")))
    assert not preview_candidates.enabled()
    for q, reply in zip(("1", "2"), replies, strict=True):
        wire = reply.model_dump(mode="json", by_alias=True, exclude_none=True)
        assert wire.pop("_meta") == {"vastarmorai/previews": {"version": 1, "items": [{**_ITEM, "ref": q * 32}]}}
        assert json.loads(wire["content"][0]["text"]) == wire["structuredContent"]
        assert wire["structuredContent"]["results"] == [{"content": q}]
        assert "private" not in reply.model_dump_json() and q * 32 not in str(wire)
    channel.post.side_effect = TimeoutError
    reply = await mcp.call_tool(KNOWLEDGE_TOOL, {"query": "3"})
    assert reply.meta is None and reply.structuredContent["results"] == [{"content": "3"}]


async def test_no_registration_for_missing_restricted_or_stale_evidence(reader, monkeypatch):
    _, index = reader
    head = index._head()
    result = {"results": [{}], "materialsVersion": head.active, "materialsEpoch": head.epoch}
    limiter = anyio.CapacityLimiter(1)
    for change in ({"results": []}, {"materialsEpoch": head.epoch + 1}, {"responseMode": "metadata_only"},
                   {"responseMode": "source_unverified"}, {"responseMode": "partial_evidence"}):
        assert await client.register(index, head, result | change, [{}], limiter) is None
    channel.post.assert_not_awaited()
    monkeypatch.setattr(index, "_head", lambda: replace(head, epoch=head.epoch + 1))
    assert await client.register(index, head, result, [{}], limiter) is None
    channel.post.assert_awaited_once()


async def test_bounded_registration_filters_non_public_fields(reader, monkeypatch):
    _, index = reader
    head = index._head()
    result = {"results": [{}], "materialsVersion": head.active, "materialsEpoch": head.epoch}
    limiter = anyio.CapacityLimiter(1)
    for change in ({"source": "x"}, {"kind": "file"}, {"kind": "pdf"}, {"page": True}, {"ref": "ABC"},
                   {"caption": "/private/path"}, {"path": "private.pdf"}):
        channel.post.return_value = _json({"items": [_ITEM | change]})
        assert await client.register(index, head, result, [{}], limiter) is None
    candidates = [{"text": "甲" * n} for n in (6400, 20_000, 6500)] + [{"k": i} for i in range(13)]
    batches = list(client._batches(head.revision, candidates))
    assert all(len(b) <= 32 * 1024 and len(json.loads(b)["candidates"]) <= 12 for b in batches)
    assert [c for b in batches for c in json.loads(b)["candidates"]] == [candidates[0], *candidates[2:]]

    async def stalled(*args):
        await asyncio.sleep(5)

    channel.post.reset_mock()
    channel.post.side_effect = [_json({"items": [_ITEM]}), _json({"items": [_ITEM]}), _json({"items": []})]
    assert await client.register(index, head, result, candidates, limiter) == {
        "vastarmorai/previews": {"version": 1, "items": [_ITEM]}}
    assert len({call.args[2] for call in channel.post.await_args_list}) == 1
    channel.post.side_effect = stalled
    monkeypatch.setattr(client, "_REGISTER_BUDGET", 0.01)
    async with asyncio.timeout(1):
        assert await client.register(index, head, result, candidates, limiter) is None


async def test_mcp_read_resource_text_and_opaque_binary(reader):
    mcp, _ = reader
    handler = mcp._mcp_server.request_handlers[types.ReadResourceRequest]

    async def read(part):
        request = types.ReadResourceRequest(params=types.ReadResourceRequestParams(uri=_URI + part))
        result = await handler(request)
        content, = result.root.contents
        assert str(content.uri) == _URI + part
        return content

    assert not await mcp.list_resources()
    for info in (_INFO, {**_INFO, "kind": "pdf", "page": 2},
                 {**_HEADING, "kind": "text", "text": "普通段落"},
                 {**_HEADING, "kind": "table", "columns": ["型号", "数值", "单位"], "rows": [["A", "", "MHz"]]}):
        channel.post.return_value = _json(info)
        item = await read("info")
        assert item.mimeType == "application/json" and json.loads(item.text) == info
    data = _picture()
    channel.post.return_value = 200, "image/png", data
    for part, view, x, y in (("preview", "preview", 0, 0), ("tile/7/4", "tile", 7, 4)):
        item = await read(part)
        assert item.mimeType == "image/png" and b64decode(item.blob) == data
        path, raw, _, cap = channel.post.await_args.args
        assert path.endswith("/previews/read") and cap < 6 * 1024 * 1024
        assert json.loads(raw) == {"ref": _REF, "view": view, "x": x, "y": y}


def test_max_resource_sse_envelope_fits_eight_mib(reader, monkeypatch):
    # Exercise the full transport budget independently of raster compression.
    mcp, _ = reader
    data = bytes(client._IMAGE_LIMIT)
    monkeypatch.setattr(client, "read", AsyncMock(return_value=client.ReadResourceContents(data, "image/png")))
    headers = {"accept": "application/json, text/event-stream", "origin": "http://127.0.0.1:31810"}
    version = "2025-06-18"
    with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:31813", headers=headers) as http:
        init = http.post("/mcp", json={
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": version, "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
        })
        http.headers.update({"mcp-session-id": init.headers["mcp-session-id"], "mcp-protocol-version": version})
        ready = http.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert ready.status_code == 202
        response = http.post("/mcp", json={
            "jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": _URI + "preview"},
        })
        assert response.headers["content-type"].startswith("text/event-stream")
        assert len(response.content) <= 8 * 1024 * 1024
        event, = [line[5:] for line in response.content.splitlines() if line.startswith(b"data:")]
        item, = json.loads(event)["result"]["contents"]
        assert b64decode(item["blob"], validate=True) == data


async def test_invalid_uris_unmanaged_reader_and_errors_never_echo_references(reader, caplog):
    mcp, _ = reader
    for uri in ("file:///tmp/example", _URI.upper() + "info", _URI + "tile/01/2", _URI + "tile/32/0",
                _URI + "preview?x=1", _URI + "info#x", _URI + "tile/-1/0", _URI + "preview/../info"):
        with pytest.raises(McpError) as error:
            await mcp.read_resource(uri)
        assert error.value.error.code == -32002 and _REF not in str(error.value)
    with pytest.raises(McpError):
        await client.read(_URI + "info", managed=False)
    channel.post.assert_not_awaited()
    for reply, expected in (((410, "", b""), -32002), ((503, "", b""), -32000),
                            (_json({**_INFO, "path": "private"}), -32000), (_json({**_INFO, "width": True}), -32000),
                            ((200, "image/png", b"private"), -32000), (ValueError(_REF), -32000)):
        channel.post.side_effect = [reply]
        with pytest.raises(McpError) as error:
            await mcp.read_resource(_URI + "info")
        assert error.value.error.code == expected and _REF not in str(error.value)
    assert _REF not in caplog.text


async def test_authenticated_channel_limits_streamed_bytes_and_disables_proxies(monkeypatch):
    monkeypatch.setattr(channel, "_peer", {"port": 12345, "key": "key", "name": "managed"})
    real_client = httpx.AsyncClient

    class Chunks(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"a" * 600
            yield b"b" * 500
            pytest.fail("read beyond the byte budget")

    def respond(request):
        assert request.url.host == "127.0.0.1" and request.headers["authorization"] == "Bearer key"
        assert request.headers["x-materials-reader"] == "managed" and request.headers["accept-encoding"] == "identity"
        assert request.extensions["trace"]
        return httpx.Response(200, stream=Chunks())

    def isolated(**options):
        assert not options["trust_env"] and not options["follow_redirects"]
        return real_client(transport=httpx.MockTransport(respond), **options)

    monkeypatch.setattr(httpx, "AsyncClient", isolated)
    with pytest.raises(ValueError):
        await channel.post("/test", b"{}", time.monotonic() + 5, 1024)


async def test_supervisor_authenticates_each_request(repo, loopback, manager):
    from vastarmorai_service_manager.materials_sync import knowledge_verify

    manager.materials_sync.intake = queue = _add(repo)
    manager.materials_sync.repository = repo
    manager.materials_sync.vision._resident = knowledge_verify.model.resident.return_value
    knowledge_verify.model.complete.return_value = '{"selected":[0]}'
    manager.materials_sync.vision.identities = {"visual": "model"}
    manager.materials_sync.vision.current = lambda purpose: purpose == "public_review"
    _allow(queue)
    mcp, _ = create_mcp(load_server_config(CONFIG, database=repo.path))

    async def ask():
        return await mcp.call_tool(KNOWLEDGE_TOOL, {"query": "核准事实"})

    reply = await ask()
    item, = reply.meta["vastarmorai/previews"]["items"]
    assert item["kind"] == "image"
    uri = f"vastarmorai://preview/{item['ref']}/"
    resource, = await mcp.read_resource(uri + "info")
    assert json.loads(resource.content)["width"] == 1048
    tile, = await mcp.read_resource(uri + "tile/1/0")
    assert tile.mime_type == "image/png" and tile.content.startswith(b"\x89PNG")

    manager.mcp_owners[NAME]["createTime"] += 1
    with pytest.raises(McpError):
        await mcp.read_resource(uri + "info")
    manager.mcp_owners[NAME]["createTime"] -= 1
    channel._peer["createTime"] += 1
    degraded = await ask()
    assert degraded.meta is None and degraded.structuredContent == reply.structuredContent
    channel._peer["createTime"] -= 1
    _withdraw(repo)
    with pytest.raises(McpError) as error:
        await mcp.read_resource(uri + "preview")
    assert error.value.error.code == -32002


async def test_nonverbal_observations_require_a_bound_registration_before_answering(reader, monkeypatch):
    mcp, index = reader
    head = index._head()
    candidate = {"owner": "private", "index": 0, "kind": "image", "proof": {"visual": [0], "binding": "raw"}}
    approved = {**_ITEM, "caption": "画面右侧有两颗红球", "observation": 0}

    approved["statement"] = approved["caption"] + "。左侧有一只方盒"

    def search(query, limit):
        preview_candidates.add(candidate)
        return {"category": "Knowledge", "source": "后台录入资料", "status": "no_results",
                "materialsVersion": head.active, "materialsEpoch": head.epoch,
                "results": [], "truncated": False, "answerGuidance": "只看核准内容"}

    monkeypatch.setattr(index, "search_knowledge", search)
    for items in ([], [dict(approved, observation=True)], [dict(approved, observation=1)],
                  [dict(approved, caption="/private/path")], [_ITEM]):
        channel.post.return_value = _json({"items": items})
        reply = await mcp.call_tool(KNOWLEDGE_TOOL, {"query": "红球在什么位置"})
        assert reply.structuredContent["status"] == "no_results" and not reply.structuredContent["results"]
        assert reply.meta is None
    for selection in ([], [-1], [1], [False], ["0"]):
        channel.post.side_effect = [_json({"items": [approved]}), _json({"selected": selection})]
        reply = await mcp.call_tool(KNOWLEDGE_TOOL, {"query": "红球在什么位置"})
        assert reply.meta is None and reply.structuredContent["status"] == "no_results"
    channel.post.side_effect = [_json({"items": [approved]}), _json({"selected": [0]})]
    reply = await mcp.call_tool(KNOWLEDGE_TOOL, {"query": "红球在什么位置"})
    assert reply.structuredContent["status"] == "ok"
    assert approved["statement"] in reply.structuredContent["results"][0]["content"]
    assert json.loads(reply.content[0].text) == reply.structuredContent
    assert "observation" not in reply.model_dump_json() and "statement" not in reply.model_dump_json()
    path, body, deadline, _ = channel.post.await_args.args
    assert path.endswith("/previews/select")
    assert json.loads(body) == {"revision": head.revision, "query": "红球在什么位置",
                                "refs": [_REF], "deadline": deadline}
    assert "private" not in reply.model_dump_json()
    assert reply.meta["vastarmorai/previews"]["items"][0]["ref"] == _REF


def test_official_observation_only_supplements_its_returned_owner(reader):
    _, index = reader
    rows = [{"relativePath": "a", "content": "甲"}, {"relativePath": "b", "content": "乙"}]
    result = {"results": rows, "category": "Products"}
    items = {_REF: dict(_ITEM, source="official")}
    client._attach(result, items, {_REF: ("absent", _ITEM["caption"])}, index.settings, None)
    assert not items and result["results"] == rows
    items = {_REF: dict(_ITEM, source="official")}
    client._attach(result, items, {_REF: ("b", _ITEM["caption"])}, index.settings, None)
    assert result["results"][0]["content"] == "甲"
    assert result["results"][1]["content"].endswith(_ITEM["caption"])


async def test_visual_selection_is_ordered_and_cannot_remove_direct_evidence(reader, monkeypatch):
    _, index = reader
    head = index._head()
    candidates = [{"kind": "table"}] + [
        {"owner": str(i), "kind": "image", "proof": {"visual": [0]}} for i in (1, 2)
    ]
    direct = dict(_ITEM, kind="table")
    pictures = [dict(_ITEM, observation=i, ref=str(i) * 32, caption=line, statement=line)
                for i, line in enumerate(("圆形位于画面左侧", "方形位于画面右侧"), 1)]
    registration = _json({"items": [direct, *pictures]})
    original = {"category": "Knowledge", "materialsVersion": head.active, "materialsEpoch": head.epoch,
                "results": [{"content": "已有数据"}], "status": "ok"}
    limiter = anyio.CapacityLimiter(1)

    async def ask(selection, limit=3):
        channel.post.side_effect = [registration, selection]
        result = original.copy()
        meta = await client.register(index, head, result, candidates, limiter, query="比较图形", limit=limit)
        return result["results"], meta and meta["vastarmorai/previews"]["items"]

    for failed in (TimeoutError, (204, "", b""), _json({"selected": []}), _json({"selected": [0, 2]})):
        assert await ask(failed) == (original["results"], [direct])
    rows, items = await ask(_json({"selected": [1, 0]}), limit=2)
    assert [item["ref"] for item in items] == [_REF, "2" * 32]
    assert len(rows) == 2 and rows[-1]["content"].endswith(pictures[1]["statement"])
    assert original["results"] == [{"content": "已有数据"}]
    monkeypatch.setattr(index, "_head", iter([head, replace(head, epoch=head.epoch + 1)]).__next__)
    assert await ask(_json({"selected": [0]})) == (original["results"], None)


async def test_denied_first_batch_backfills_without_exposing_more_than_twelve(reader):
    _, index = reader
    head = index._head()
    result = {"results": [{"content": "已有正文"}], "materialsVersion": head.active, "materialsEpoch": head.epoch}
    candidates = [{"owner": str(n), "kind": "table"} for n in range(36)]
    replies = [dict(_ITEM, kind="table", ref=f"{i:032x}") for i in range(20)]
    channel.post.side_effect = [_json({"items": []}), _json({"items": replies[:8]}), _json({"items": replies[8:]})]
    meta = await client.register(index, head, result, candidates, anyio.CapacityLimiter(1))
    assert meta["vastarmorai/previews"]["items"] == replies[:12]
    assert all(len(json.loads(call.args[1])["candidates"]) == 12 for call in channel.post.await_args_list)


async def test_frame_cannot_repeat_across_registration_batches(reader):
    _, index = reader
    head = index._head()
    result = {"category": "Knowledge", "status": "ok", "results": [{"content": "已有正文"}],
              "materialsVersion": head.active, "materialsEpoch": head.epoch}
    candidates = preview_candidates.Candidates()
    candidates.extend({"owner": str(n), "index": 1, "kind": "image", "proof": {"fact": 0}} for n in range(12))
    candidates.rows["0", 1] = 0
    candidates.append({"owner": "0", "index": 0, "kind": "image", "proof": {"visual": [0]}})
    line = "画面上方有一个圆形"
    direct = dict(_ITEM, frame="d" * 64, observation=0, statement=line)
    overview = dict(direct, ref="e" * 32, caption=line)
    channel.post.side_effect = [_json({"items": [direct]}), _json({"items": [overview]}), _json({"selected": [0]})]
    meta = await client.register(index, head, result, candidates, anyio.CapacityLimiter(1), query="什么形状")
    assert json.loads(channel.post.await_args.args[1])["refs"] == [_REF]
    assert meta["vastarmorai/previews"]["items"] == [_ITEM]
    row, = result["results"]
    assert row["content"].count(line) == 1


@pytest.mark.parametrize("early", [False, True])
async def test_refill_keeps_first_batch_and_revalidates_head(reader, monkeypatch, early):
    from types import SimpleNamespace

    _, index = reader
    head = index._head()
    result = {"results": [{"content": "可用正文"}], "materialsVersion": head.active, "materialsEpoch": head.epoch}
    candidates = [{"owner": str(n), "kind": "table"} for n in range(13)]
    first = dict(_ITEM, kind="table")
    ticks = 0.0

    async def slow(path, body, cutoff, size):
        nonlocal ticks
        if not ticks:
            ticks = 0.147 if early else 0.02
            return _json({"items": [first]})
        assert cutoff < client._REGISTER_BUDGET
        ticks = cutoff
        raise TimeoutError

    monkeypatch.setattr(client, "time", SimpleNamespace(monotonic=lambda: ticks))
    channel.post.side_effect = slow
    for current in [head, replace(head, epoch=head.epoch + 1)]:
        ticks = 0.0
        channel.post.reset_mock()
        monkeypatch.setattr(index, "_head", lambda: current)
        meta = await client.register(index, head, result, candidates, anyio.CapacityLimiter(1))
        assert channel.post.await_count == (1 if early else 2)
        if current == head:
            assert meta["vastarmorai/previews"]["items"] == [first]
        else:
            assert meta is None
