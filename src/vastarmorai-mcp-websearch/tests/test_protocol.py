import base64
import json
import xml.etree.ElementTree as ET
from importlib.resources import files

import httpx
import pytest
from jsonschema import Draft7Validator
from vastarmorai_mcp_runtime.runtime import ServerSettings

from vastarmorai_mcp_websearch import TOOL_NAMES, engines, pages, paid, search
from vastarmorai_mcp_websearch.config import WebConfig, installation_key_file
from vastarmorai_mcp_websearch.network import Response
from vastarmorai_mcp_websearch.serp import Candidate
from vastarmorai_mcp_websearch.server import create_app


HEADERS = {"accept": "application/json, text/event-stream", "origin": "http://127.0.0.1:8282"}


async def _rpc(client, method, params, headers, request_id=1):
    data = {"jsonrpc": "2.0", "method": method, "params": params}
    if request_id is not None:
        data["id"] = request_id
    response = await client.post("/mcp", headers=headers, json=data)
    response.raise_for_status()
    return response


async def _connect(client):
    response = await _rpc(client, "initialize", {
        "protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": {"name": "websearch-protocol-test", "version": "1"},
    }, HEADERS)
    server_info = response.json()["result"]["serverInfo"]
    instructions = response.json()["result"]["instructions"]
    assert "资料服务不可用" in instructions
    assert "官网当前公开的对应业务页面为准" in instructions
    assert "不得联网补答" in instructions
    assert instructions.index("先用 web_search") < instructions.index("再用 web_open 核对原文")
    assert server_info["name"] == "vastarmorai-mcp-websearch"
    icon, = server_info["icons"]
    assert icon["mimeType"] == "image/svg+xml"
    header, encoded = icon["src"].split(",", 1)
    assert header == "data:image/svg+xml;base64"
    content = base64.b64decode(encoded, validate=True)
    assert content == files("vastarmorai_mcp_websearch").joinpath("assets", "icon.svg").read_bytes()
    svg = ET.fromstring(content)
    assert svg.tag == "{http://www.w3.org/2000/svg}svg"
    assert svg.findtext("{http://www.w3.org/2000/svg}title") == "联网搜索"
    headers = HEADERS | {
        "mcp-session-id": response.headers["mcp-session-id"], "mcp-protocol-version": "2025-06-18",
    }
    await _rpc(client, "notifications/initialized", {}, headers, None)
    return headers


@pytest.mark.asyncio
async def test_two_real_mcp_sessions_share_contract_but_isolate_pages(monkeypatch):
    async def candidates(name, args):
        return [Candidate("https://example.org/", "Example", "First line")], []

    monkeypatch.setattr(engines, "ENGINE_CATALOG", {"fixture": {"scope": "general"}})
    monkeypatch.setattr(engines, "search_variant", candidates)
    async def open_page(url):
        return pages.parse_page(Response(url, 200, {"content-type": "text/plain"}, b"First line\nSecond line"))

    monkeypatch.setattr(pages, "open_page", open_page)
    config = WebConfig(ServerSettings(
        "vastarmorai-mcp-websearch", "127.0.0.1", 8483, 10, "/mcp", "/health", (HEADERS["origin"],),
    ), "2025-06-18", "auto", auto_engine_order=("fixture",))
    app = create_app(config)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8483",
    ) as client:
        assert (await client.get("/health")).json()["status"] == "ok"
        owner = await _connect(client)
        other = await _connect(client)
        tools = (await _rpc(client, "tools/list", {}, owner)).json()["result"]["tools"]
        assert [tool["name"] for tool in tools] == list(TOOL_NAMES)
        descriptions = {tool["name"]: tool["description"] for tool in tools}
        assert "资料服务不可用" in descriptions["web_search"]
        for tool in ("web_search", "web_open"):
            assert "官网当前公开的对应业务页面为准" in descriptions[tool]
            assert "不得联网补答" in descriptions[tool]
        assert "再用 web_open 核对原文" in descriptions["web_search"]
        assert all("outputSchema" not in tool and tool["inputSchema"]["type"] == "object" for tool in tools)
        search_schema = next(tool["inputSchema"] for tool in tools if tool["name"] == "web_search")
        assert search_schema["properties"]["query"]["maxLength"] == 10_000
        open_input = Draft7Validator(next(tool["inputSchema"] for tool in tools if tool["name"] == "web_open"))
        assert open_input.is_valid({"url": "https://example.org/", "max_lines": 1})
        assert open_input.is_valid({"page_id": "cached", "start_line": 2})
        assert not open_input.is_valid({"start_line": 2})
        assert not open_input.is_valid({"url": "https://example.org/", "page_id": "cached"})

        async def call(name, args, headers=owner, *, error=False):
            result = (await _rpc(client, "tools/call", {"name": name, "arguments": args}, headers)).json()["result"]
            assert result["isError"] is error
            assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
            return result["structuredContent"]

        status = await call("web_search_status", {})
        assert status["provider"]["state"] == "unknown" and status["settings"]["provider"] == "auto"
        invalid = await call("web_search", {"query": "", "limit": 21}, error=True)
        assert invalid["error"]["code"] == "invalid_argument"
        for args in ({}, {"url": "https://example.org/", "page_id": "cached"}):
            invalid_open = (await call("web_open", args, error=True))["error"]
            assert invalid_open["code"] == "invalid_argument" and "exactly one" in invalid_open["message"]
        invalid_limit = (await call("web_search", {"query": "GPU", "limit": 21}, error=True))["error"]
        assert "/limit" in invalid_limit["message"] and "20" in invalid_limit["message"]
        invalid_status = (await call("web_search_status", {"probe": True}, error=True))["error"]
        assert "empty object" in invalid_status["message"]
        unknown = (await _rpc(client, "tools/call", {"name": "unknown", "arguments": {}}, owner)).json()
        assert unknown["error"]["code"] == -32602
        successful = await call("web_search", {"query": "example", "limit": 1})
        assert successful["status"] == "ok" and successful["provider"] == "fixture"
        assert not successful["cache"]["hit"]
        assert (await call("web_search", {"query": "example", "limit": 1}))["cache"]["hit"]
        fresh = await call("web_open", {"url": successful["results"][0]["url"], "max_lines": 1.0})
        assert fresh["next_start_line"] == 2 and fresh["cache"]["hit"] is False
        page_id = fresh["page_id"]
        cached = await call("web_open", {"page_id": page_id, "start_line": 2})
        assert cached["cache"]["hit"] is True and cached["lines"][0]["text"] == "Second line"
        found = await call("web_find", {"page_id": page_id, "pattern": "SECOND"})
        assert found["matches"] == [{"line": 2, "text": "Second line"}]
        status = await call("web_search_status", {})
        assert status["settings"]["auto_engine_order"] == ["fixture"]
        assert status["engine_states"]["fixture"]["state"] == "available"
        stolen = await call("web_open", {"page_id": page_id}, other, error=True)
        assert stolen["error"]["code"] == "page_unavailable"
        (await client.delete("/mcp", headers=owner)).raise_for_status()
        expired = await client.post("/mcp", headers=owner, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert expired.status_code == 404
        (await client.delete("/mcp", headers=other)).raise_for_status()


@pytest.mark.asyncio
@pytest.mark.parametrize("allow", [True, False])
async def test_paid_fallback_and_live_key_repair_over_mcp(tmp_path, monkeypatch, allow):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    keys = installation_key_file()
    keys.parent.mkdir()
    requests = []

    async def commercial(url, *, headers, **options):
        requests.append("deepseek")
        if headers["Authorization"] == "Bearer expired-secret":
            return Response(url, 402, {}, b"confidential error body")
        assert headers["Authorization"] == "Bearer fresh-secret"
        return Response(url, 200, {}, b'{"results":[{"url":"https://example.org","title":"Example"}]}')

    async def free(name, args):
        requests.append(name)
        assert "secret" not in json.dumps(args)
        return [Candidate("https://example.org/", "Example", "First line")], []

    monkeypatch.setattr(paid, "fetch", commercial)
    monkeypatch.setattr(engines, "ENGINE_CATALOG", {"fixture": {"scope": "general"}})
    monkeypatch.setattr(engines, "search_variant", free)
    monkeypatch.setattr(search, "_INTERVAL", 0)
    config = WebConfig(ServerSettings(
        "vastarmorai-mcp-websearch", "127.0.0.1", 8483, 10, "/mcp", "/health", (HEADERS["origin"],),
    ), "2025-06-18", "deepseek", auto_engine_order=("fixture",), fallback_to_free=allow)
    app = create_app(config)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8483",
    ) as client:
        owner = await _connect(client)

        async def call(*, query="example", status=False, error=False):
            name = "web_search_status" if status else "web_search"
            args = {} if status else {"query": query, "limit": 1}
            result = (await _rpc(client, "tools/call", {"name": name, "arguments": args}, owner)).json()["result"]
            assert "secret" not in json.dumps(result) and "confidential" not in json.dumps(result)
            assert result["isError"] is error
            assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
            return result["structuredContent"]

        for document in ('{"keys":{}}', '{"keys":{"deepseek":"invalid secret"}}'):
            keys.write_text(document, encoding="utf-8")
            missing = await call(error=not allow)
            if allow:
                assert missing["provider"] == "fixture" and missing["cache"]["ttl_seconds"] == 0
                assert missing["failures"][0]["skipped"] == "missing_key"
            else:
                assert missing["error"]["code"] == "provider_not_configured"
        assert requests == (["fixture"] * 2 if allow else [])
        requests.clear()
        keys.write_text('{"keys":{"deepseek":"expired-secret"}}', encoding="utf-8")
        for _ in range(2):
            failed = await call(error=not allow)
            if allow:
                assert failed["cache"] == {"ttl_seconds": 0, "hit": False}
                assert failed["failures"][0]["reason"] == "insufficient_balance"
        status = await call(status=True)
        assert status["settings"]["fallback_to_free"] is allow
        assert status["settings"]["provider"] == "deepseek"
        assert status["primary"]["state"] == "cooling_down"
        assert status["primary"]["last_error"] == "insufficient_balance"
        if allow:
            assert status["provider"]["last_provider"] == "fixture"
        assert requests == ["deepseek"] + (["fixture"] * 2 if allow else [])
        requests.clear()

        corrupt = b'{"keys":{"deepseek":"confidential'
        keys.write_bytes(corrupt)
        assert (await call(error=True))["error"]["code"] == "key_file_error"
        assert (await call(status=True))["settings"]["readiness_reason"] == "key_file_error"
        assert not requests and keys.read_bytes() == corrupt
        keys.write_text('{"keys":{"deepseek":"fresh-secret"}}', encoding="utf-8")
        assert (await call())["provider"] == "deepseek"
        assert (await call())["cache"] == {"hit": True, "ttl_seconds": 1800}
        assert (await call(status=True))["primary"]["state"] == "available"
        keys.write_bytes(corrupt)
        assert (await call(error=True))["error"]["code"] == "key_file_error"
        assert requests == ["deepseek"]
        too_long = await call(query="x" + " " * 10_000, error=True)
        assert too_long["error"]["code"] == "invalid_argument" and "10000" in too_long["error"]["message"]
        keys.write_text('{"keys":{"deepseek":"fresh-secret"}}', encoding="utf-8")
        assert (await call(query="🔍" * 10_000))["provider"] == "deepseek"
        assert requests == ["deepseek", "deepseek"]
        (await client.delete("/mcp", headers=owner)).raise_for_status()
