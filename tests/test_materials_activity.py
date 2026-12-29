"""Foreground activity reaches the worker without relying on maintenance counters."""
import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import ExitStack
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from tests.test_gateway import MCP_URLS, SERVICE_ID, _root_config, _set_upstream_client
from tests.test_gateway_model import MODEL, RESUME, clients
from vastarmorai_mcp_runtime.activity import BusinessActivity
from vastarmorai_service_manager import gateway, processes
from vastarmorai_service_manager.admin_listener import AdminListener
from vastarmorai_service_manager.materials_sync.activity import IdleGate
from vastarmorai_service_manager.request_gate import HEARTBEAT_TIMEOUT
from vastarmorai_service_manager.session_live_ipc import ACTIVITY_PATH, LIVE_KEY_HEADER, WAVE_HEADER
from vastarmorai_service_manager.supervisor import reserve_listener


KEY = "activity-key"
CHAT = "https://chat.example"


@pytest.mark.parametrize("method,path,tracked", [
    ("POST", MODEL, True), ("GET", RESUME, True), ("POST", f"/{SERVICE_ID}/mcp", True),
    ("GET", f"/{SERVICE_ID}/mcp", False), ("GET", "/health", False), ("GET", "/_app/app.js", False),
])
async def test_whole_response_and_cancellation(method, path, tracked, caplog):
    caplog.set_level(logging.INFO, logger="vastarmorai.gateway")
    started, release = asyncio.Event(), asyncio.Event()

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"first"
            started.set()
            await release.wait()

    async with clients(lambda _: httpx.Response(200, stream=Stream())) as (app, web):
        sample = app.state.writes.business_snapshot
        before = sample()
        request = asyncio.create_task(web.request(method, path))
        try:
            await asyncio.wait_for(started.wait(), 2)
            assert sample()["active"] == int(tracked)
        finally:
            request.cancel()
            release.set()
            await asyncio.gather(request, return_exceptions=True)
        after = sample()
        assert after["active"] == 0
        assert after["sequence"] - before["sequence"] == 2 * int(tracked)
        summary, = [json.loads(row.getMessage()) for row in caplog.records
                    if row.name == "vastarmorai.gateway" and '"event":"http_request"' in row.getMessage()]
        if tracked:
            assert before["sampledNs"] <= summary["activityStartNs"] <= summary["activityEndNs"] <= after["sampledNs"]
        else:
            assert "activityStartNs" not in summary


async def test_verified_gateway_activity_excludes_polling_and_expired_webui_leases(tmp_path):
    raw = {**_root_config(), "usageDb": str(tmp_path / "usage.sqlite3")}
    app = gateway.create_gateway_app(raw, "http://127.0.0.1:8283", MCP_URLS, live_key=KEY)
    private = {LIVE_KEY_HEADER: KEY}
    origin = {"Origin": CHAT}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=CHAT) as client:
        for headers in [{}, {LIVE_KEY_HEADER: "bad"}, {**private, **origin}, {**private, "X-Forwarded-For": "127.0.0.1"}]:
            assert (await client.get(ACTIVITY_PATH, headers=headers)).status_code == 403

        async def read():
            response = await client.get(ACTIVITY_PATH, headers=private)
            assert response.headers["Cache-Control"] == "no-store"
            response.raise_for_status()
            return response.json()

        body = {"id": str(uuid.uuid4()), "token": "1" * 64}
        url = "/vastarmorai/tasks/"
        assert (await client.post(url + "start", json=body)).status_code == 403
        assert (await read())["sequence"] == (await read())["sequence"] == 0
        assert (await client.post(url + "start", headers=origin, json=body)).status_code == 204
        sample = await read()
        assert sample["active"] == sample["sequence"] == 1 and body["token"] not in str(sample)
        app.state.writes.tasks[body["id"]] -= HEARTBEAT_TIMEOUT + 1
        assert (await read())["active"] == 0
        assert (await client.post(url + "heartbeat", headers=origin, json=body)).status_code == 204
        assert (await read())["active"] == 1
        end = {**body, "state": "cancelled", "elapsedMs": 5}
        assert (await client.post(url + "finish", headers=origin, json=end)).status_code == 204
        done = await read()
        assert done["active"] == 0 and done["sequence"] == 3
        app.state.writes.draining = True
        assert (await client.get(ACTIVITY_PATH, headers=private)).status_code == 503


async def test_handoff_only_waits_for_the_current_authenticated_wave(tmp_path):
    forwarded = []
    raw = {**_root_config(), "usageDb": str(tmp_path / "usage.sqlite3")}
    app = gateway.create_gateway_app(raw, "http://127.0.0.1:8283", MCP_URLS, live_key=KEY)

    def serve(request):
        forwarded.append(request.url.path)
        return httpx.Response(200, content=b"ok")

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as upstream, \
            httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=CHAT) as browser:
        _set_upstream_client(app, upstream)
        private = {LIVE_KEY_HEADER: KEY, WAVE_HEADER: "120"}
        for extra in ({LIVE_KEY_HEADER: ""}, {"Origin": CHAT}, {"X-Forwarded-For": "127.0.0.1"}):
            assert (await browser.post(ACTIVITY_PATH, headers=private | extra)).status_code == 403
        for invalid in ("", "0", "+2", "1e3", "1" * 20):
            assert (await browser.post(ACTIVITY_PATH, headers=private | {WAVE_HEADER: invalid})).status_code == 400
        assert (await browser.post(ACTIVITY_PATH, headers=private, content=b"data")).status_code == 400
        assert (await browser.post(ACTIVITY_PATH, headers=private)).json()["active"] == 0
        first = asyncio.create_task(browser.post(MODEL))
        second = asyncio.create_task(browser.post(MODEL))
        try:
            async with asyncio.timeout(2):
                while app.state.writes.business_snapshot()["active"] != 2:
                    await asyncio.sleep(0)
            await browser.post(ACTIVITY_PATH, headers=private | {WAVE_HEADER: "-119"})
            assert (await browser.get("/v1/models")).status_code == 200
            assert forwarded == ["/v1/models"]
            assert (await browser.post(ACTIVITY_PATH, headers=private | {WAVE_HEADER: "-120"})).status_code == 200
            assert (await second).status_code == (await first).status_code == 200
            assert forwarded == ["/v1/models", MODEL, MODEL]
        finally:
            first.cancel()
            second.cancel()
            await asyncio.gather(first, second, return_exceptions=True)


async def test_priority_wait_expires_after_a_bounded_interval_or_a_lost_worker(monkeypatch):
    from vastarmorai_service_manager.gateway_priority import InferenceHandoff

    lease = InferenceHandoff()
    lease.observe(55)
    lost = asyncio.create_task(lease.before_generation())
    await asyncio.sleep(0)
    lost.cancel()
    with pytest.raises(asyncio.CancelledError):
        await lost
    assert not lease._released.is_set()
    # Cancellation of an individual foreground stream must not release all of its peers.
    monkeypatch.setattr(lease, "MAX_WAIT", .01)
    await asyncio.wait_for(lease.before_generation(), 1)
    lease.observe(-55)
    lease.observe(55)
    assert lease._released.is_set()
    monkeypatch.setattr(lease, "LEASE", 0)
    lease.observe(56)
    await asyncio.wait_for(lease.before_generation(), 1)
    assert not lease._released.is_set()


def test_worker_observes_verified_gateway_and_all_mcp_peers(tmp_path):
    seen = []
    direct = BusinessActivity()
    overrides = {}

    async def tool_activity(request):
        seen.append(request.headers.get(LIVE_KEY_HEADER))
        return JSONResponse({**direct.snapshot(), **overrides})

    another = BusinessActivity()

    async def other_activity(request):
        return JSONResponse(another.snapshot())

    def listen(app):
        sock = stack.enter_context(reserve_listener("127.0.0.1", 0, "activity test"))
        server = AdminListener(app, sock)
        stack.callback(server.stop)
        server.start(5)
        return sock.getsockname()[1]

    with ExitStack() as stack:
        raw = {**_root_config(), "usageDb": str(tmp_path / "usage.sqlite3")}
        app = gateway.create_gateway_app(raw, "http://127.0.0.1:8283", MCP_URLS, live_key=KEY)
        port = listen(app)
        mcp = listen(Starlette(routes=[Route("/health/activity", tool_activity)]))
        second = listen(Starlette(routes=[Route("/health/activity", other_activity)]))
        owner = processes.identity(os.getpid())
        manager = SimpleNamespace(
            route_generation=0, _live_key=KEY, database_readers={SERVICE_ID, "other"},
            config=SimpleNamespace(raw=_root_config(port=port)),
            expected_materials=lambda: [SERVICE_ID, "other"],
            runtime={"status": "running", "processes": {"gateway": owner, SERVICE_ID: owner, "other": owner},
                     "endpoints": {SERVICE_ID: f"http://127.0.0.1:{mcp}/mcp",
                                   "other": f"http://127.0.0.1:{second}/mcp"}},
            instance_states={SERVICE_ID: {"status": "running", "port": mcp},
                             "other": {"status": "running", "port": second}},
            mcp_owners={SERVICE_ID: owner.copy(), "other": owner.copy()},
        )
        gate = IdleGate(manager)
        stack.callback(gate.close)
        assert not gate.ready(30)
        assert gate.ready(0)
        assert not gate._probe.business_observed
        another.enter()
        direct.enter()
        assert not gate.ready(0)
        assert gate._probe.business_observed
        direct.leave()
        assert not gate.ready(0) and not gate.ready(0)
        another.leave()
        assert not gate.ready(0) and gate.ready(0)
        # A request starts and finishes entirely between two probes.
        app.state.writes.business.enter()
        app.state.writes.business.leave()
        assert not gate.ready(0)
        assert gate._probe.business_observed
        assert not gate.ready(5)
        assert not gate._probe.business_observed
        assert gate.ready(0)
        for bad in ({"active": False}, {"sequence": -1}, {"sampledNs": time.monotonic_ns() - 1_000_000_000}):
            overrides.update(bad)
            assert not gate.ready(0)
            assert not gate._probe.business_observed
            overrides.clear()
        manager.route_generation += 1
        assert not gate.ready(0)
        manager.route_generation -= 1
        manager.instance_states["other"]["status"] = "stopping"
        assert not gate.ready(0)
        manager.instance_states["other"]["status"] = "running"
        manager.mcp_owners[SERVICE_ID]["createTime"] -= 5
        assert not gate.ready(0)
        assert seen and all(header is None for header in seen)
