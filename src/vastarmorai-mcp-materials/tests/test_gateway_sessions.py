from __future__ import annotations

import asyncio
import json
import signal
import socket
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from vastarmorai_service_manager.gateway import create_gateway_app
from vastarmorai_mcp_materials.server import TOOL_CATEGORIES, create_mcp

from .helpers import make_config, write_material


SERVICE_ID = "vastarmorai-mcp-materials"
MANAGED_SERVER = {"id": SERVICE_ID, "displayName": SERVICE_ID, "url": f"/{SERVICE_ID}/mcp", "tools": list(TOOL_CATEGORIES)}


class _LoopbackServer(uvicorn.Server):
    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        # _serve owns shutdown. Keeping the process's signal handlers in place
        # stops the SSE watcher from treating fixture shutdown as process exit.
        yield


@asynccontextmanager
async def _serve(app: Starlette) -> AsyncIterator[str]:
    """Use real loopback HTTP, with every listener and server owned by this test."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    task: asyncio.Task[None] | None = None
    server: uvicorn.Server | None = None
    try:
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        sock.setblocking(False)
        port = sock.getsockname()[1]
        server = _LoopbackServer(uvicorn.Config(
            app, host="127.0.0.1", port=port, access_log=False, log_level="warning",
            timeout_graceful_shutdown=2,
        ))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        async with asyncio.timeout(5):
            while not server.started:
                if task.done():
                    await task
                    raise AssertionError("test HTTP server stopped before startup")
                await asyncio.sleep(0.01)
        yield f"http://127.0.0.1:{port}"
    finally:
        try:
            if server is not None:
                server.should_exit = True
            if task is not None:
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=5)
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
        finally:
            sock.close()


def _rpc_response(response: httpx.Response) -> dict[str, Any]:
    assert response.status_code == 200, response.text
    if response.headers.get("content-type", "").startswith("application/json"):
        return response.json()
    for line in response.text.splitlines():
        if line.startswith("data:"):
            return json.loads(line[5:].strip())
    raise AssertionError(f"No JSON-RPC result in response: {response.text}")


@pytest.mark.asyncio
async def test_real_mcp_session_can_list_call_and_delete_while_get_sse_is_open(tmp_path: Path) -> None:
    write_material(
        tmp_path, "Products/GraphicsCards/SuperAlloy/example.md",
        title="RX 9070 XT 超合金 ULTRA 升级版",
        source_url="https://www.vastarmor.com/superAlloy/product37-1.html",
        page_type="product_detail",
        body="| 参数 | 值 |\n| --- | --- |\n| 型号 | AH-9070XT16TVCCBRG8R |\n| 显存 | 16GB GDDR6 |",
    )
    mcp, _ = create_mcp(make_config(tmp_path))
    mcp_app = mcp.streamable_http_app()
    origin = "http://127.0.0.1:8282"
    headers = {
        "accept": "application/json, text/event-stream",
        "content-type": "application/json",
        "origin": origin,
    }
    sigterm_handler = signal.getsignal(signal.SIGTERM)

    async with _serve(mcp_app) as mcp_url:
        gateway = create_gateway_app(
            {"gateway": {
                "allowedOrigins": [origin],
                "maxConcurrentMcpRequests": 1,
                "maxConcurrentMcpStreams": 1,
            }, "managedMcpServers": [MANAGED_SERVER]},
            mcp_url, {SERVICE_ID: mcp_url + "/mcp"},
        )
        route = MANAGED_SERVER["url"]
        async with _serve(gateway) as gateway_url:
            assert signal.getsignal(signal.SIGTERM) is sigterm_handler
            async with httpx.AsyncClient(base_url=gateway_url, trust_env=False, timeout=5) as client:
                initialized = await client.post(route, headers=headers, json={
                    "jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18", "capabilities": {},
                        "clientInfo": {"name": "gateway-session-test", "version": "1"},
                    },
                })
                assert _rpc_response(initialized)["result"]["protocolVersion"] == "2025-06-18"
                session_headers = headers | {
                    "mcp-session-id": initialized.headers["mcp-session-id"],
                    "mcp-protocol-version": "2025-06-18",
                }
                notification = await client.post(route, headers=session_headers, json={
                    "jsonrpc": "2.0", "method": "notifications/initialized",
                })
                assert notification.status_code == 202

                async with client.stream("GET", route, headers=session_headers) as receive_stream:
                    assert receive_stream.status_code == 200
                    assert receive_stream.headers["content-type"].startswith("text/event-stream")
                    assert not receive_stream.is_closed
                    assert gateway.state.proxy._mcp_stream_slots.locked()
                    extra_stream = await client.get(route, headers=session_headers)
                    assert extra_stream.status_code == 429

                    listed = await client.post(route, headers=session_headers, json={
                        "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {},
                    })
                    assert {
                        tool["name"] for tool in _rpc_response(listed)["result"]["tools"]
                    } == set(TOOL_CATEGORIES)
                    called = await client.post(route, headers=session_headers, json={
                        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                        "params": {
                            "name": "get_products_info",
                            "arguments": {"query": "AH-9070XT16TVCCBRG8R", "limit": 1},
                        },
                    })
                    result = _rpc_response(called)["result"]
                    assert result["isError"] is False
                    assert result["structuredContent"]["status"] == "ok"
                    assert result["structuredContent"]["results"][0]["sourceUrl"].endswith("product37-1.html")
                    assert gateway.state.proxy._mcp_stream_slots.locked()

                    deleted = await client.delete(route, headers=session_headers)
                    assert deleted.status_code == 200
                    await asyncio.wait_for(receive_stream.aread(), timeout=2)

                after_delete = await client.post(route, headers=session_headers, json={
                    "jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": {},
                })
                assert after_delete.status_code == 404
                # The client may receive the final body before ASGI releases the POST slot.
                proxy = gateway.state.proxy
                async with asyncio.timeout(2):
                    while (proxy._mcp_stream_slots.locked() or proxy._mcp_slots.locked()
                           or proxy._mcp_delete_slots._value != 4):
                        await asyncio.sleep(0.01)
                assert proxy._mcp_stream_slots._value == proxy._mcp_slots._value == 1
                assert proxy._mcp_delete_slots._value == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(("saturated_lane", "stream_limit"), [("mcp", 100), ("llama", 16)])
async def test_real_upstream_pools_remain_independent_and_recover_after_stream_disconnects(
    saturated_lane: str, stream_limit: int,
) -> None:
    active: set[str] = set()
    opened: set[str] = set()
    closed: set[str] = set()

    async def upstream(request: Request) -> Response:
        is_stream = request.method == "GET" and request.url.path in {"/mcp", "/llama-stream"}
        if not is_stream:
            return JSONResponse({"method": request.method, "path": request.url.path})
        token = request.query_params["stream"]

        async def events() -> AsyncIterator[bytes]:
            active.add(token)
            opened.add(token)
            try:
                yield b": ready\n\n"
                await asyncio.Event().wait()
            finally:
                active.remove(token)
                closed.add(token)

        return StreamingResponse(events(), media_type="text/event-stream")

    upstream_app = Starlette(routes=[
        Route("/{path:path}", upstream, methods=["GET", "POST", "DELETE"]),
    ])
    async with _serve(upstream_app) as upstream_url:
        gateway = create_gateway_app(
            {"gateway": {
                "maxConcurrentMcpRequests": 1,
                "maxConcurrentMcpStreams": 100,
                "connectTimeoutSeconds": 2,
            }, "managedMcpServers": [MANAGED_SERVER]},
            upstream_url, {SERVICE_ID: upstream_url + "/mcp"},
        )
        proxy = gateway.state.proxy
        route = MANAGED_SERVER["url"]
        async with _serve(gateway) as gateway_url:
            upstream_clients = [proxy.client, *proxy.mcp_clients.values()]
            # The test client's pool must not introduce the same 100-connection
            # bottleneck that this regression exercises inside the gateway.
            async with httpx.AsyncClient(
                base_url=gateway_url, trust_env=False, timeout=10,
                limits=httpx.Limits(max_connections=128),
            ) as client:
                tasks: list[asyncio.Task[None]] = []
                releases: list[asyncio.Event] = []
                stream_tokens: list[str] = []
                responses: dict[str, httpx.Response] = {}

                async def hold_stream(path: str, token: str, ready: asyncio.Event, release: asyncio.Event) -> None:
                    async with client.stream("GET", path, params={"stream": token}) as response:
                        assert response.status_code == 200
                        assert response.headers["content-type"].startswith("text/event-stream")
                        chunks = response.aiter_bytes()
                        assert await anext(chunks) == b": ready\n\n"
                        responses[token] = response
                        ready.set()
                        await release.wait()

                def start_stream(path: str, token: str) -> asyncio.Event:
                    ready = asyncio.Event()
                    release = asyncio.Event()
                    releases.append(release)
                    stream_tokens.append(token)
                    tasks.append(asyncio.create_task(hold_stream(path, token, ready, release)))
                    return ready

                try:
                    stream_path = route if saturated_lane == "mcp" else "/llama-stream"
                    ready = [start_stream(stream_path, f"{saturated_lane}-{index}") for index in range(stream_limit)]
                    async with asyncio.timeout(10):
                        await asyncio.gather(*(event.wait() for event in ready))
                    assert len(active) == stream_limit
                    assert opened == active
                    rejected = await client.get(stream_path, params={"stream": "over-budget"})
                    assert rejected.status_code == 429
                    assert "over-budget" not in opened

                    if saturated_lane == "mcp":
                        assert proxy._mcp_stream_slots.locked()
                        llama = await client.get("/llama-ready")
                        assert llama.status_code == 200
                        assert llama.json() == {"method": "GET", "path": "/llama-ready"}
                    else:
                        assert proxy._read_slots.locked()
                        mcp_ready = start_stream(route, "mcp-independent")
                        async with asyncio.timeout(5):
                            await mcp_ready.wait()
                        assert len(active) == stream_limit + 1
                        assert proxy._mcp_stream_slots._value == 99

                    posted, deleted = await asyncio.gather(
                        client.post(route, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
                        client.delete(route),
                    )
                    assert posted.status_code == 200
                    assert posted.json() == {"method": "POST", "path": "/mcp"}
                    assert deleted.status_code == 200
                    assert deleted.json() == {"method": "DELETE", "path": "/mcp"}
                    assert active == set(stream_tokens)

                    # Exercise both explicit response closure and cancellation
                    # while the downstream task still owns an open stream.
                    for index, token in enumerate(stream_tokens):
                        if index % 2 == 0:
                            await responses[token].aclose()
                    for index, task in enumerate(tasks):
                        if index % 2 == 0:
                            releases[index].set()
                        else:
                            task.cancel()
                    outcomes = await asyncio.gather(*tasks, return_exceptions=True)
                    assert all(
                        outcome is None or isinstance(outcome, asyncio.CancelledError)
                        for outcome in outcomes
                    )
                    assert all(response.is_closed for response in responses.values())
                    async with asyncio.timeout(2):
                        while (
                            active or proxy._mcp_stream_slots._value != 100
                            or proxy._read_slots._value != 16
                            or proxy._mcp_slots._value != 1 or proxy._mcp_delete_slots._value != 4
                        ):
                            await asyncio.sleep(0.01)
                    assert closed == opened
                    assert closed == set(stream_tokens)

                    # A fresh stream proves the released GET connection and
                    # semaphore can actually be reused after all disconnects.
                    async with client.stream("GET", stream_path, params={"stream": "after-cleanup"}) as fresh:
                        assert fresh.status_code == 200
                        chunks = fresh.aiter_bytes()
                        assert await anext(chunks) == b": ready\n\n"
                    async with asyncio.timeout(2):
                        while active or proxy._mcp_stream_slots._value != 100 or proxy._read_slots._value != 16:
                            await asyncio.sleep(0.01)
                    assert closed == opened
                finally:
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        assert proxy.client is None
        assert proxy.mcp_clients == {}
        assert len(upstream_clients) == 4
        assert all(client is not None and client.is_closed for client in upstream_clients)
