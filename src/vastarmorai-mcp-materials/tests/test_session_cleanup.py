from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.server.fastmcp import FastMCP
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from vastarmorai_mcp_materials import database, knowledge_verify
from vastarmorai_mcp_materials.database_index import DatabaseIndex
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, create_mcp

from .helpers import make_config
from .test_mcp_server import _sse_json


HEADERS = {
    "accept": "application/json, text/event-stream",
    "content-type": "application/json",
    "origin": "http://127.0.0.1:8282",
}
TOOLS_REQUEST = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}


def _with_principal(app: ASGIApp) -> ASGIApp:
    """Supply an authenticated principal so SDK owner retention is exercised."""
    async def authenticated(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            scope["user"] = AuthenticatedUser(AccessToken(
                token="test-token", scopes=[],
                client_id=headers.get(b"x-test-principal", b"owner").decode(),
            ))
        await app(scope, receive, send)

    return authenticated


async def _initialize(client: httpx.AsyncClient) -> dict[str, str]:
    response = await client.post("/mcp", headers=HEADERS, json={
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "session-cleanup-test", "version": "1"},
        },
    })
    assert response.status_code == 200
    headers = HEADERS | {
        "mcp-session-id": response.headers["mcp-session-id"],
        "mcp-protocol-version": "2025-06-18",
    }
    response = await client.post("/mcp", headers=headers, json={
        "jsonrpc": "2.0", "method": "notifications/initialized",
    })
    assert response.status_code == 202
    return headers


async def _raw_request(
    app: ASGIApp, method: str, headers: dict[str, str], send: Send,
    disconnect: asyncio.Event | None = None,
) -> None:
    sent_request = False
    disconnected = disconnect if disconnect is not None else asyncio.Event()

    async def receive() -> Message:
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    scope: Scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1", "method": method, "scheme": "http",
        "path": "/mcp", "raw_path": b"/mcp", "root_path": "", "query_string": b"",
        "headers": [(key.encode(), value.encode()) for key, value in
                    (headers | {"host": "127.0.0.1:8383"}).items()],
        "server": ("127.0.0.1", 8383), "client": ("127.0.0.1", 12345),
    }
    await app(scope, receive, send)


def _paused_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, fail: bool,
) -> tuple[FastMCP, asyncio.Event, asyncio.Event, asyncio.Event]:
    config = make_config(tmp_path)
    head = database.Head(active=1, previous=None, pending=None, epoch=1)
    loop = asyncio.get_running_loop()
    started, release, preview_done = asyncio.Event(), asyncio.Event(), asyncio.Event()
    searched = threading.Event()

    def current_head(index: DatabaseIndex) -> database.Head:
        if searched.is_set():
            # Only stall the version check after retrieval.
            searched.clear()
            loop.call_soon_threadsafe(started.set)
            asyncio.run_coroutine_threadsafe(release.wait(), loop).result(timeout=5)
            if fail:
                raise OSError("head unavailable")
        return head

    def search(query: str, limit: int | None) -> dict:
        searched.set()
        return {
            "category": "Knowledge", "source": "后台录入资料", "status": "no_results",
            "materialsVersion": 1, "materialsEpoch": 1, "results": [], "truncated": False, "answerGuidance": "",
        }

    async def preview_post(*args: Any) -> tuple[int, str, bytes]:
        if stage == "preview-close":
            # httpcore shields connection cleanup at the end of a preview exchange.
            with anyio.CancelScope(shield=True):
                started.set()
                await release.wait()
                preview_done.set()
        elif stage == "send" and not started.is_set():
            # Pause the original reply after the application handler has returned.
            session = mcp.get_context().session
            send = session._send_response

            async def delayed_send(request_id: int | str, response: Any) -> None:
                if request_id == 3 and not started.is_set():
                    started.set()
                    try:
                        await release.wait()
                    finally:
                        preview_done.set()
                await send(request_id, response)

            monkeypatch.setattr(session, "_send_response", delayed_send)
        return (404, "", b"") if fail else (200, "image/png", b"\x89PNG\r\n\x1a\n")

    monkeypatch.setattr(DatabaseIndex, "_serving_head", current_head)
    monkeypatch.setattr(DatabaseIndex, "diagnostic_snapshot", lambda self: (0, ()))
    monkeypatch.setattr(DatabaseIndex, "refresh_if_changed", lambda self: False)
    mcp, index = create_mcp(replace(config, materials=replace(config.materials, database=tmp_path / "unused")))
    monkeypatch.setattr(index, "search_knowledge", search)
    monkeypatch.setattr(knowledge_verify, "configured", lambda: True)
    monkeypatch.setattr(knowledge_verify, "post", preview_post)
    return mcp, started, release, preview_done


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["final-head", "preview-close", "send"])
@pytest.mark.parametrize("fail", [False, True])
async def test_cancel_during_final_work_or_reply_keeps_both_sessions_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, fail: bool,
) -> None:
    mcp, started, release, preview_done = _paused_server(tmp_path, monkeypatch, stage, fail)
    method = "tools/call" if stage == "final-head" else "resources/read"
    params = ({"name": KNOWLEDGE_TOOL, "arguments": {"query": ""}} if method == "tools/call"
              else {"uri": "vastarmorai://preview/" + "a" * 32 + "/preview"})
    request = {"jsonrpc": "2.0", "id": 3, "method": method, "params": params}
    app = mcp.streamable_http_app()
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8383",
    ) as client:
        headers, other = await _initialize(client), await _initialize(client)
        listening = asyncio.Event()

        async def stream_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                assert message["status"] == 200
                listening.set()

        stream = asyncio.create_task(_raw_request(app, "GET", headers, stream_send))
        call = asyncio.create_task(client.post("/mcp", headers=headers, json=request))
        try:
            with anyio.fail_after(3):
                await listening.wait()
                await started.wait()
                cancelled = await client.post("/mcp", headers=headers, json={
                    "jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 3},
                })
                assert cancelled.status_code == 202
                # Wait for the SDK's actual cancellation response before unblocking the handler.
                reply = _sse_json(await call)
                assert reply["id"] == 3 and "cancel" in reply["error"]["message"].lower()
                assert (await client.get("/health/activity")).json()["active"] == int(method == "tools/call")
                release.set()
                if method == "resources/read":
                    await preview_done.wait()
                while (await client.get("/health/activity")).json()["active"]:
                    await anyio.sleep(0)

                for session in (other, headers):
                    listed = await client.post("/mcp", headers=session, json=TOOLS_REQUEST)
                    assert listed.status_code == 200
                    assert _sse_json(listed)["result"]["tools"]
                # The next uncancelled request must still return its own result or error.
                retried = _sse_json(await client.post("/mcp", headers=headers, json=request | {"id": 4}))
                if method == "tools/call":
                    assert retried["result"]["isError"] is fail
                    assert (await client.get("/health/activity")).json()["active"] == 0
                elif fail:
                    assert retried["error"]["code"] == -32002
                else:
                    assert retried["result"]["contents"][0]["mimeType"] == "image/png"
                assert not stream.done()
                for session in (other, headers):
                    assert (await client.delete("/mcp", headers=session)).status_code == 200
                await stream
        finally:
            release.set()
            call.cancel()
            stream.cancel()
            await asyncio.gather(call, stream, return_exceptions=True)


@pytest.mark.asyncio
async def test_repeated_delete_releases_transports_and_owners_without_harming_active_sessions(
    tmp_path: Path,
) -> None:
    mcp, _ = create_mcp(make_config(tmp_path))
    app = mcp.streamable_http_app()
    manager = mcp.session_manager
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_with_principal(app)),
        base_url="http://127.0.0.1:8383",
    ) as client:
        active = await _initialize(client)
        active_id = active["mcp-session-id"]
        active_transport = manager._server_instances[active_id]

        # SDK validation still decides whether DELETE may terminate a session.
        denied = await client.delete("/mcp", headers=active | {"x-test-principal": "other"})
        assert denied.status_code == 404
        invalid = await client.delete("/mcp", headers=active | {"mcp-protocol-version": "invalid"})
        assert invalid.status_code == 400
        assert not active_transport.is_terminated

        for _ in range(20):
            headers = await _initialize(client)
            session_id = headers["mcp-session-id"]
            assert session_id in manager._session_owners
            response = await client.delete("/mcp", headers=headers)
            assert response.status_code == 200
            assert set(manager._server_instances) == {active_id}
            assert set(manager._session_owners) == {active_id}
            assert manager._server_instances[active_id] is active_transport
            expired = await client.post("/mcp", headers=headers, json=TOOLS_REQUEST)
            assert expired.status_code == 404
            still_active = await client.post("/mcp", headers=active, json=TOOLS_REQUEST)
            assert still_active.status_code == 200

        assert (await client.delete("/mcp", headers=active)).status_code == 200
        assert not manager._server_instances
        assert not manager._session_owners


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect_stream", [False, True])
async def test_delete_closes_sse_and_concurrent_tool_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disconnect_stream: bool,
) -> None:
    mcp, index = create_mcp(make_config(tmp_path))
    app = mcp.streamable_http_app()
    authenticated = _with_principal(app)
    started = threading.Event()
    release = threading.Event()
    original_search = index.search

    def delayed_search(*args: Any, **kwargs: Any) -> dict[str, Any]:
        started.set()
        if not release.wait(5):
            raise TimeoutError("session cleanup test did not release the worker")
        return original_search(*args, **kwargs)

    monkeypatch.setattr(index, "search", delayed_search)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=authenticated), base_url="http://127.0.0.1:8383",
    ) as client:
        headers = await _initialize(client)
        other = await _initialize(client)
        stream_started = asyncio.Event()
        disconnect = asyncio.Event()

        async def stream_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                assert message["status"] == 200
                stream_started.set()

        stream = asyncio.create_task(_raw_request(authenticated, "GET", headers, stream_send, disconnect))
        tool: asyncio.Task[httpx.Response] | None = None
        try:
            with anyio.fail_after(2):
                await stream_started.wait()
            tool = asyncio.create_task(client.post("/mcp", headers=headers, json={
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "get_products_info", "arguments": {"query": ""}},
            }))
            with anyio.fail_after(2):
                while not started.is_set():
                    await anyio.sleep(0.01)
            if disconnect_stream:
                disconnect.set()
                with anyio.fail_after(2):
                    await stream

            with anyio.fail_after(2):
                response = await client.delete("/mcp", headers=headers)
                assert response.status_code == 200
                await stream
            assert headers["mcp-session-id"] not in mcp.session_manager._server_instances
            assert headers["mcp-session-id"] not in mcp.session_manager._session_owners
            assert (await client.post("/mcp", headers=other, json=TOOLS_REQUEST)).status_code == 200
        finally:
            release.set()
            disconnect.set()
            with anyio.fail_after(3):
                await stream
                if tool is not None:
                    await tool


@pytest.mark.asyncio
@pytest.mark.parametrize("send_failure", ["cancel", "disconnect"])
async def test_delete_response_cancellation_or_disconnect_still_releases_session(
    tmp_path: Path, send_failure: str,
) -> None:
    mcp, _ = create_mcp(make_config(tmp_path))
    app = mcp.streamable_http_app()
    authenticated = _with_principal(app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=authenticated), base_url="http://127.0.0.1:8383",
    ) as client:
        headers = await _initialize(client)
        send_started = asyncio.Event()

        async def failed_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                assert message["status"] == 200
                send_started.set()
                if send_failure == "disconnect":
                    raise OSError("test client disconnected during DELETE response")
                await asyncio.Event().wait()

        request = asyncio.create_task(_raw_request(authenticated, "DELETE", headers, failed_send))
        try:
            with anyio.fail_after(2):
                await send_started.wait()
            if send_failure == "cancel":
                request.cancel()
            with pytest.raises(asyncio.CancelledError if send_failure == "cancel" else OSError):
                await request
            assert not mcp.session_manager._server_instances
            assert not mcp.session_manager._session_owners
            assert (await client.post("/mcp", headers=headers, json=TOOLS_REQUEST)).status_code == 404
        finally:
            if not request.done():
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)
