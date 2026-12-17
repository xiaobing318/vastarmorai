"""Exercise both published MCP contracts offline, without simulating a model's decisions."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from vastarmorai_mcp_materials.config import AppConfig, MaterialSettings
from vastarmorai_mcp_materials.safety import STOP_NOTICE
from vastarmorai_mcp_materials.server import create_mcp
from vastarmorai_mcp_runtime.runtime import ServerSettings
from vastarmorai_mcp_websearch import engines, pages
from vastarmorai_mcp_websearch.config import WebConfig
from vastarmorai_mcp_websearch.network import Response, WebError
from vastarmorai_mcp_websearch.serp import Candidate
from vastarmorai_mcp_websearch.server import create_app


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "2025-06-18"
OFFICIAL = "https://www.vastarmor.com.cn/vga/"


def server(name, port):
    return ServerSettings(name, "127.0.0.1", port, 10, "/mcp", "/health", ())


def fallback(text):
    assert text.index("先用 web_search") < text.index("再用 web_open")
    assert "官方" in text and "限制" in text and "不猜测" in text


@pytest.fixture
def materials():
    config = AppConfig(ROOT / "vastarmorai.json", PROTOCOL, server("materials", 8383),
                       MaterialSettings(ROOT / "src/vastarmorai-materials", 5, 10, 6000, 24000))
    return create_mcp(config)[0]


async def test_without_web_tools_missing_evidence_and_danger_stay_distinct(materials):
    for tool in await materials.list_tools():
        fallback(tool.description)
        assert STOP_NOTICE in tool.description
        assert "safetyStop=true" in tool.description and "不联网" in tool.description
    missing = await materials.call_tool("get_products_info", {"query": "RX 9999 XT 规格"})
    output = json.loads(missing.content[0].text)
    assert output == missing.structuredContent and output["status"] == "no_results"
    fallback(output["nextStep"])
    assert "人工" in output["nextStep"]
    hazard = await materials.call_tool("get_products_info", {"query": "RX 9999 XT 正在冒烟，还能试吗"})
    result = hazard.structuredContent
    assert result["safetyStop"] and not result["results"] and "停止试机" in result["safeAnswer"]
    assert result["safeAnswer"] in hazard.content[0].text
    for text in (hazard.content[0].text, json.dumps(result)):
        assert "web_search" not in text and "web_open" not in text


@pytest.mark.parametrize("readable", [True, False])
async def test_open_official_source_for_missing_comparison_target(materials, monkeypatch, readable):
    comparison = await materials.call_tool("get_products_info", {"query": "RX 9060 XT LP 与 RX 9999 XT 对比"})
    fallback(comparison.structuredContent["answerGuidance"])
    assert "web_open" in comparison.content[0].text
    known, missing = comparison.structuredContent["evidenceScopes"]
    assert known["returned"] and not missing["returned"] and missing["status"] == "no_results"
    assert "9999" in missing["query"] and "9060" not in missing["query"]
    requests = []

    async def candidates(name, args):
        requests.append(("search", args["query"]))
        return [Candidate("https://example.org/", "RX 9999 XT", "unrelated"),
                Candidate(OFFICIAL, "RX 9999 XT", "unverified snippet")], []

    async def page(url):
        requests.append(("open", url))
        if not readable:
            raise WebError("unsupported_content", "Fixture has no readable content.")
        return Response(url, 200, {"content-type": "text/plain"}, b"Fixture catalog text")

    monkeypatch.setattr(engines, "ENGINE_CATALOG", {"fixture": {"scope": "general"}})
    monkeypatch.setattr(engines, "search_variant", candidates)
    monkeypatch.setattr(pages, "fetch", page)
    app = create_app(WebConfig(server("websearch", 8483), PROTOCOL, "auto", auto_engine_order=("fixture",)))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8483", trust_env=False,
        headers={"accept": "application/json, text/event-stream"},
    ) as client:
        async def rpc(identifier, method, **params):
            data = {"jsonrpc": "2.0", "method": method, "params": params}
            if identifier:
                data["id"] = identifier
            response = (await client.post("/mcp", json=data)).raise_for_status()
            if method == "initialize":
                client.headers["mcp-session-id"] = response.headers["mcp-session-id"]
                client.headers["mcp-protocol-version"] = PROTOCOL
            if identifier:
                return response.json()["result"]

        await rpc(1, "initialize", protocolVersion=PROTOCOL, capabilities={}, clientInfo={"name": "qa", "version": "1"})
        await rpc(None, "notifications/initialized")
        descriptions = {t["name"]: t["description"] for t in (await rpc(2, "tools/list"))["tools"]}
        fallback(descriptions["web_search"])
        assert all(STOP_NOTICE in desc and "safetyStop=true" in desc and "safeAnswer" in desc
                   for desc in descriptions.values())
        assert "资料服务不可用" in descriptions["web_search"] and "本轮禁止全部联网，不回答并列问题" in descriptions["web_open"]
        search = await rpc(3, "tools/call", name="web_search",
                           arguments={"query": missing["query"], "domains": ["vastarmor.com.cn"]})
        row, = json.loads(search["content"][0]["text"])["results"]
        assert row["url"] == OFFICIAL
        opened = await rpc(4, "tools/call", name="web_open", arguments={"url": row["url"]})
        result = json.loads(opened["content"][0]["text"])
        assert requests == [("search", missing["query"]), ("open", OFFICIAL)]
        assert result == opened["structuredContent"] and opened["isError"] is not readable
        if readable:
            assert result["lines"][0]["text"] == "Fixture catalog text"
        else:
            assert result["error"]["code"] == "unsupported_content" and "lines" not in result
        (await client.delete("/mcp")).raise_for_status()
