"""Loopback requests, managed routes and observable upstream responses."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from starlette.requests import Request

from vastarmorai_service_manager import gateway, state


SERVICE_ID = "vastarmorai-mcp-materials"
TOOLS = ("get_product", "get_support")
MCP_URLS = {SERVICE_ID: "http://127.0.0.1:8383/mcp"}


class _TrackedStream(httpx.AsyncByteStream):
    def __init__(self, release: asyncio.Event | None = None):
        self.release = release
        self.close_count = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"data: first\n\n"
        if self.release is not None:
            await self.release.wait()
        yield b"data: last\n\n"

    async def aclose(self) -> None:
        await asyncio.sleep(0)
        self.close_count += 1


def _set_upstream_client(app, client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    # Protocol-only tests share a mock transport. Pool isolation uses real HTTP.
    app.state.proxy.client = client
    app.state.proxy.relay_client = client
    app.state.proxy.mcp_clients = {method: client for method in ("GET", "POST", "DELETE")}


def _request(app, method: str = "GET") -> Request:  # type: ignore[no-untyped-def]
    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": "/vastarmorai-mcp-materials/mcp",
            "raw_path": b"/vastarmorai-mcp-materials/mcp",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 50000),
            "server": ("gateway", 80),
            "root_path": "",
            "app": app,
        },
        receive,
    )


def _root_config(**gateway_overrides: Any) -> dict[str, Any]:
    gateway = {
        "host": "127.0.0.1",
        "port": 8282,
        "healthPath": "/vastarmorai/health",
        "bootstrapVersion": "20260817-1",
        "allowedOrigins": ["https://chat.example"],
        "maxRequestBodyBytes": 128,
        "maxConcurrentMcpRequests": 4,
    }
    gateway.update(gateway_overrides)
    return {
        "gateway": gateway,
        "managedMcpServers": [{
            "id": SERVICE_ID,
            "displayName": SERVICE_ID,
            "enabled": True,
            "useProxy": False,
            "url": f"/{SERVICE_ID}/mcp",
            "tools": list(TOOLS),
        }],
    }


def _with_second_server(config: dict[str, Any]) -> dict[str, Any]:
    servers = config["managedMcpServers"]
    service_id = "vastarmorai-mcp-second"
    second = {**servers[0], "id": service_id, "displayName": service_id, "url": f"/{service_id}/mcp"}
    servers.append(second)
    return second


async def _read_http_request(reader: asyncio.StreamReader) -> tuple[str, str, bytes]:
    header_block = await reader.readuntil(b"\r\n\r\n")
    header_lines = header_block.split(b"\r\n")
    method, target, _ = header_lines[0].decode("ascii").split(" ", 2)
    headers = {
        name.strip().casefold(): value.strip()
        for line in header_lines[1:]
        if line and b":" in line
        for name, value in (line.decode("latin-1").split(":", 1),)
    }
    body_length = int(headers.get("content-length", "0"))
    body = await reader.readexactly(body_length) if body_length else b""
    return method, target, body


async def _write_http_response(
    writer: asyncio.StreamWriter,
    status: str,
    content_type: str,
    body: bytes,
) -> None:
    writer.write(
        f"HTTP/1.1 {status}\r\n".encode("ascii")
        + f"Content-Type: {content_type}\r\n".encode("ascii")
        + f"Content-Length: {len(body)}\r\n".encode("ascii")
        + b"Connection: close\r\n\r\n"
        + body
    )
    await writer.drain()
    writer.close()
    await writer.wait_closed()


MODEL = "/v1/chat/completions"

RESUME = "/v1/stream"


@asynccontextmanager
async def clients(upstream, **settings):
    app = gateway.create_gateway_app(_root_config(**settings), "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as internal:
        _set_upstream_client(app, internal)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://gateway") as browser:
            yield app, browser


def managed_gateway(tmp_path, monkeypatch, **settings):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "user"))
    path = state.default_config_path()
    root = state.state_dir(path)
    run_id = "a" * 32
    state.write_state(root, {"runId": run_id, "configPath": str(path)})
    directory = root / run_id
    config = directory / "gateway.json"
    raw = {
        **_root_config(**settings), "mcpUrls": MCP_URLS,
        "routeFile": str(directory / "mcp-routes.json"),
        "routeAckFile": str(directory / "mcp-routes.ack.json"),
        "usageDb": str(state.data_dir(path) / "analytics.sqlite3"),
    }
    state.write_json(config, raw)
    return config, raw
