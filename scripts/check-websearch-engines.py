"""Run live MCP fallback checks for one candidate or an ordered combination.

Only the commercial responses (402, then 200) are simulated. Inspect the returned links and the offline
parser tests before changing the release catalog. This script never edits it.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx

from vastarmorai_mcp_websearch import engines, paid, search
from vastarmorai_mcp_websearch.config import load_config
from vastarmorai_mcp_websearch.network import Response
from vastarmorai_mcp_websearch.server import create_app


CASES = (
    ({"query": "长城 北京", "language": "zh-CN"}, r"万里长城|萬里長城|长城脚下|中国长城博物馆|八达岭|居庸关|慕田峪|长城.{0,20}世界文化遗产|great wall of china"),
    ({"query": "Python programming language", "language": "en"}, "python"),
    ({"query": "AMD Radeon RX 9070 XT"}, r"rx[\s_-]*9070[\s_-]*xt(?![a-z0-9])"),
    ({"query": "Python", "domains": ["python.org"]}, "python"),
)
PROTOCOL = "2025-06-18"


async def payment_required(url, **options):
    return Response(url, 402, {}, b"")


async def rpc(client, method, params):
    request = {"jsonrpc": "2.0", "method": method, "params": params}
    if method != "notifications/initialized":
        request["id"] = 1
    response = await client.post("/mcp", json=request)
    response.raise_for_status()
    return response


async def initialize(client):
    client.headers.pop("mcp-session-id", None)
    response = await rpc(client, "initialize", {
        "protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": {"name": "qualification", "version": "1"},
    })
    client.headers.update({"mcp-session-id": response.headers["mcp-session-id"], "mcp-protocol-version": PROTOCOL})
    await rpc(client, "notifications/initialized", {})


async def tool(client, name, arguments):
    response = await rpc(client, "tools/call", {"name": name, "arguments": arguments})
    return response.json()["result"]["structuredContent"]


def in_scope(url, domains):
    host = urlsplit(url).hostname or ""
    return not domains or any(host == d or host.endswith("." + d) for d in domains)


async def check(client, order, arguments, marker):
    start = time.monotonic()
    result = await tool(client, "web_search", arguments)
    elapsed = time.monotonic() - start
    print(arguments["query"], f"{elapsed:.3f}s", result.get("provider", result.get("error")), flush=True)
    if "error" in result:
        print((await tool(client, "web_search_status", {}))["engine_states"], flush=True)
        return False
    rows = result["results"]
    domains = arguments.get("domains", [])
    if (elapsed > 5.9 or result["provider"] not in order or result["cache"] != {"hit": False, "ttl_seconds": 0}
            or not result["failures"] or result["failures"][0].get("reason") != "insufficient_balance"
            or any(not in_scope(row["url"], domains) or result["provider"] not in row["sources"] for row in rows)):
        return False
    matches = [row for row in rows if re.search(marker, row["title"] + " " + row["snippet"], re.I)]
    for row in matches[:3]:
        opened = await tool(client, "web_open", {"url": row["url"], "max_lines": 100})
        if opened.get("lines") and in_scope(opened["url"], domains):
            text = opened["title"] + " " + " ".join(line["text"] for line in opened["lines"])
            if re.search(marker, text, re.I):
                print("  ", opened["url"], flush=True)
                return True
    return False


async def verify_recovery(client):
    """Retry the identical query with the same key after a real cooldown interval."""
    async def recovered(url, **options):
        rows = [{"title": "Recovered", "url": f"https://example.org/{i}"} for i in range(3)]
        return Response(url, 200, {}, json.dumps({"results": rows}).encode())

    async def unexpected(*args, **options):
        raise AssertionError("A recovered primary must not forward the query")

    with patch.object(paid, "fetch", recovered), patch.object(search, "fetch", unexpected):
        result = await tool(client, "web_search", CASES[0][0])
        status = await tool(client, "web_search_status", {})
        if (result.get("provider") != "deepseek" or result["cache"]["hit"] or result["failures"]
                or not result["results"] or status["primary"]["state"] != "available"):
            raise RuntimeError("The same query did not return to the recovered primary")
        print("Same-key primary recovery passed", flush=True)


async def run(home: Path, order: list[str]) -> bool:
    config = home / "config" / "websearch.json"
    config.parent.mkdir()
    config.with_name("vastarmorai-secrets.json").write_text('{"keys":{"deepseek":"test"}}', encoding="utf-8")
    config.write_text(json.dumps({
        "server": {"name": "vastarmorai-mcp-websearch", "host": "127.0.0.1", "preferredPort": 31814,
                   "portSearchLimit": 1, "mcpPath": "/mcp", "healthPath": "/health", "allowedOrigins": []},
        "protocolVersion": PROTOCOL,
        "websearch": {"provider": "deepseek", "autoEngineOrder": order},
    }), encoding="utf-8")
    app = create_app(load_config(config))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:31814",
        headers={"accept": "application/json, text/event-stream"}, trust_env=False,
    ) as client:
        await initialize(client)
        passed = 0
        for number in (1, 2):
            if number == 2:
                await asyncio.sleep(61)  # Let the real authentication and rate windows expire.
                await verify_recovery(client)
                await client.delete("/mcp")
                await initialize(client)
            print(f"Round {number}", order, flush=True)
            for args, marker in CASES:
                passed += await check(client, order, args, marker)
        await client.delete("/mcp")
    print(f"{passed}/{2 * len(CASES)} passed")
    return passed == 2 * len(CASES)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order", nargs="+", choices=sorted(search._SEARCH_MODES.keys() | engines.ENGINE_CATALOG.keys()))
    order = parser.parse_args().order
    if len(set(order)) != len(order):
        parser.error("Duplicate engine IDs")
    candidates = {name: {"id": name, "label": name, "scope": "general"}
                  for name in order if name not in engines.ENGINE_CATALOG}
    # 6.0 s including the normal 0.1 s reserve leaves 5.9 s for the real free chain.
    with (TemporaryDirectory(prefix="websearch-check-") as root, patch.dict(os.environ, HOME=root, VASTARMORAI_HOME=root),
          patch.dict(engines.ENGINE_CATALOG, candidates), patch.object(paid, "fetch", payment_required),
          patch.object(search, "_DEADLINE", 6.0)):
        os.environ.pop("_VASTARMORAI_HOME_HANDOFF", None)
        for area in ("CONFIG", "DATA", "STATE", "CACHE"):
            os.environ[f"XDG_{area}_HOME"] = str(Path(root) / area.lower())
        return int(not asyncio.run(run(Path(root), order)))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda sig, _: sys.exit(128 + sig))
    raise SystemExit(main())
