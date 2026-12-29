"""Recent gateway traffic stays in the current run and cannot become foreground work."""

import asyncio
import logging
import os
import time

import httpx
import pytest

from tests.fixtures.gateway import MCP_URLS, SERVICE_ID, _root_config, _set_upstream_client
from vastarmorai_service_manager.admin_listener import AdminListener
from vastarmorai_service_manager.gateway import create_gateway_app
from vastarmorai_service_manager.processes import identity
from vastarmorai_service_manager.session_live_ipc import LIVE_KEY_HEADER, RECENT_REQUESTS_PATH, LivePeer
from vastarmorai_service_manager.supervisor import reserve_listener


KEY = "private-run-key"
PRIVATE = {LIVE_KEY_HEADER: KEY}
LOCAL = "http://127.0.0.1"
MODEL = "/v1/chat/completions"
MCP = f"/{SERVICE_ID}/mcp"


def _gateway(tmp_path, key=KEY):
    raw = {**_root_config(), "usageDb": str(tmp_path / "usage.sqlite3")}
    return create_gateway_app(raw, "http://127.0.0.1:8283", MCP_URLS, live_key=key)


async def _recent(client):
    response = await client.get(RECENT_REQUESTS_PATH, headers=PRIVATE)
    response.raise_for_status()
    assert response.headers["cache-control"] == "no-store"
    return response.json()["requests"]


async def test_recent_only_finished_business_requests_newest_first(tmp_path):
    app = _gateway(tmp_path)
    requests = []

    def remote(request):
        requests.append(request.url.path)
        return httpx.Response(200, content=b"private reply")

    async with (httpx.AsyncClient(transport=httpx.MockTransport(remote)) as upstream,
                httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=LOCAL) as web):
        _set_upstream_client(app, upstream)
        assert await _recent(web) == []
        started = time.time()
        for count in range(1, 23):
            response = await web.post(MODEL + "?token=private", content=b"x" * count,
                                      headers={"authorization": "Bearer private", "cookie": "id=private"})
            response.raise_for_status()
        rows = await _recent(web)
        assert [row["requestBytes"] for row in rows] == list(range(22, 2, -1))
        for row in rows:
            assert set(row) == {"at", "route", "status", "outcome", "durationMs", "requestBytes", "responseBytes"}
            assert row["route"] == "llama_completion" and row["outcome"] == "complete"
            assert row["status"] == 200 and row["responseBytes"] == len(b"private reply")
            assert started <= row["at"] <= time.time() and row["durationMs"] >= 0

        await web.get("/v1/models")
        await web.get(MCP)
        await web.post("/vastarmorai/tasks/heartbeat")
        assert await _recent(web) == rows
        await web.post(MCP)
        await web.post("/v1/embeddings")
        await web.get("/v1/stream")
        assert [row["route"] for row in (await _recent(web))[:3]] == ["llama_other", "llama_embedding", "mcp"]
        assert len(requests) == 27
    async with httpx.AsyncClient(transport=httpx.ASGITransport(_gateway(tmp_path)), base_url=LOCAL) as fresh:
        assert await _recent(fresh) == []


async def test_recent_stream_and_exception_keep_only_completion_metadata(tmp_path):
    started = asyncio.Event()

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"secret fragment"
            started.set()
            await asyncio.Event().wait()

    def remote(request):
        if request.url.path == MODEL:
            return httpx.Response(200, stream=Stream())
        raise RuntimeError("secret details")

    app = _gateway(tmp_path)
    async with (httpx.AsyncClient(transport=httpx.MockTransport(remote)) as upstream,
                httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=LOCAL) as web):
        _set_upstream_client(app, upstream)
        task = asyncio.create_task(web.post(MODEL, content="secret prompt"))
        try:
            await asyncio.wait_for(started.wait(), 2)
            assert await _recent(web) == []
            assert (await web.post(MCP)).status_code == 500
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        cancelled, failed = await _recent(web)
        assert cancelled["outcome"] == "cancelled" and cancelled["responseBytes"] == len(b"secret fragment")
        assert failed["outcome"] == "error" and failed["status"] == 500
        assert "secret" not in str([cancelled, failed])


async def test_completion_aliases_record_no_status_before_headers_and_keep_real_500(tmp_path):
    started = asyncio.Event()

    async def remote(request):
        if request.url.path == "/v1/completions":
            started.set()
            await asyncio.Event().wait()
        return httpx.Response(500)

    app = _gateway(tmp_path)
    async with (httpx.AsyncClient(transport=httpx.MockTransport(remote)) as upstream,
                httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=LOCAL) as web):
        _set_upstream_client(app, upstream)
        task = asyncio.create_task(web.post("/v1/completions"))
        try:
            await asyncio.wait_for(started.wait(), 2)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert (await web.post("/completions")).status_code == 500
        failed, cancelled = await _recent(web)
        assert failed["route"] == cancelled["route"] == "llama_completion"
        assert failed["status"] == 500 and failed["outcome"] == "complete"
        assert cancelled["status"] is None and cancelled["outcome"] == "cancelled"
        assert cancelled["responseBytes"] == 0


@pytest.mark.parametrize(("address", "url"), [("127.0.0.1", LOCAL), ("::1", "http://[::1]:12345")])
async def test_poll_is_private_silent_and_does_not_touch_activity_or_storage(tmp_path, caplog, address, url):
    caplog.set_level(logging.INFO, logger="vastarmorai.gateway")
    app = _gateway(tmp_path)
    before = app.state.writes.business_snapshot()
    local = httpx.ASGITransport(app, client=(address, 1234))
    async with httpx.AsyncClient(transport=local, base_url=url) as web:
        for headers in [{}, {LIVE_KEY_HEADER: "wrong"}, [*PRIVATE.items(), *PRIVATE.items()],
                        {**PRIVATE, "Origin": LOCAL}, {**PRIVATE, "X-Forwarded-For": "127.0.0.1"},
                        {**PRIVATE, "CF-Connecting-IP": "203.0.113.1"}, {**PRIVATE, "Host": "chat.example"},
                        {**PRIVATE, "Sec-Fetch-Site": "none"}, {**PRIVATE, "Cookie": "a=b"}]:
            assert (await web.get(RECENT_REQUESTS_PATH, headers=headers)).status_code == 403
        assert (await web.get(RECENT_REQUESTS_PATH + "?q=x", headers=PRIVATE)).status_code == 400
        assert await _recent(web) == await _recent(web) == []
        app.state.writes.draining = True
        assert (await web.get(RECENT_REQUESTS_PATH, headers=PRIVATE)).status_code == 503
    app.state.writes.draining = False
    remote = httpx.ASGITransport(app, client=("192.0.2.1", 1234))
    async with httpx.AsyncClient(transport=remote, base_url=LOCAL) as web:
        assert (await web.get(RECENT_REQUESTS_PATH, headers=PRIVATE)).status_code == 403
    after = app.state.writes.business_snapshot()
    assert after["sequence"] == before["sequence"] == after["active"] == 0
    assert before["lastActivityNs"] == after["lastActivityNs"]
    assert not any(record.name == "vastarmorai.gateway" for record in caplog.records)
    assert not list(tmp_path.iterdir())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(_gateway(tmp_path, None)), base_url=LOCAL) as web:
        assert (await web.get(RECENT_REQUESTS_PATH, headers=PRIVATE)).status_code == 404


async def test_verified_loopback_gateway_returns_idle_snapshot(tmp_path):
    with reserve_listener("127.0.0.1", 0, "recent requests test") as sock:
        port = sock.getsockname()[1]
        server = AdminListener(_gateway(tmp_path), sock)
        peer = LivePeer("127.0.0.1", port, identity(os.getpid()), KEY)
        try:
            server.start(5)
            assert await peer.recent_requests() == []
        finally:
            await peer.close()
            server.stop()
