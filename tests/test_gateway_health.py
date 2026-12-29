"""Health probes observe the same route and process boundaries as tool calls."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests.fixtures.gateway import MCP_URLS, SERVICE_ID, _root_config
from vastarmorai_service_manager import gateway_health, gateway_routes, processes, state
from vastarmorai_service_manager.gateway import create_gateway_app
from vastarmorai_service_manager.gateway_health import MaterialsHealth
from vastarmorai_service_manager.gateway_routes import RouteRegistry
from vastarmorai_service_manager.session_live_ipc import LivePeer
from vastarmorai_service_manager.supervisor import Supervisor


ROUTE = f"/{SERVICE_ID}/mcp"
SECOND = "vastarmorai-mcp-second"
HEALTH = "/vastarmorai/health"
OK = {"status": "ok", "documentCount": 1, "materialErrors": 0}


def registry_at(directory):
    return RouteRegistry(directory / "routes.json", directory / "ack.json", {},
                         lambda urls: {f"/{name}/mcp": url for name, url in urls.items()})


async def publish(registry, expected, urls=None, *, age=0):
    owner = processes.identity(os.getpid())
    owner["createTime"] -= age
    state.write_json(registry.source, {
        "generation": registry.generation + 1, "expectedMaterials": expected, "mcpUrls": urls or {},
        "mcpOwners": {name: owner for name in urls or {}},
    })
    await registry.update()


def test_failed_hot_enable_publishes_expectation_without_route(tmp_path, monkeypatch):
    from vastarmorai_service_manager import config

    raw = json.loads((Path(__file__).parents[1] / "vastarmorai.json").read_bytes())
    raw["mcpServers"][0]["enabled"] = False
    manager = Supervisor(SimpleNamespace(path=state.default_config_path(), raw=raw, log_dir=tmp_path))
    manager.publish_routes()
    assert state.read_json(manager.routes_file)["expectedMaterials"] == []

    def fail(_):
        raise RuntimeError("unreachable")

    enabled = json.loads(json.dumps(raw))
    enabled["mcpServers"][0]["enabled"] = True
    manager.store = SimpleNamespace(set_enabled=lambda *args, **kwargs: None)
    monkeypatch.setattr(config, "load_config", lambda *args, **kwargs: SimpleNamespace(raw=enabled))
    monkeypatch.setattr(manager, "start_mcp", fail)
    monkeypatch.setattr(manager, "persist", lambda **kwargs: None)
    with pytest.raises(RuntimeError, match="操作失败"):
        manager.change_instance("start", SERVICE_ID, {})
    snapshot = state.read_json(manager.routes_file)
    assert snapshot["generation"] == 2
    assert snapshot["expectedMaterials"] == [SERVICE_ID]
    assert snapshot["mcpUrls"] == {}


@pytest.mark.parametrize("invalid", [None, "string", [5], [SERVICE_ID, SERVICE_ID], ["../../etc"]])
async def test_invalid_expectation_cannot_change_live_routes(tmp_path, invalid):
    registry = registry_at(tmp_path)
    await publish(registry, [SERVICE_ID], MCP_URLS)
    with pytest.raises(ValueError, match="expected Materials"):
        await publish(registry, invalid)
    assert registry.generation == 0 and state.read_json(registry.acknowledgement)["generation"] == 0
    assert registry.expected_materials == (SERVICE_ID,)
    assert ROUTE in registry.upstreams


async def test_typed_topology_requires_valid_expectations_and_allows_explicit_stop(tmp_path):
    registry = RouteRegistry(tmp_path / "routes.json", tmp_path / "ack.json", {}, lambda _: {}, managed=[
        {"id": SERVICE_ID, "type": "materials"}, {"id": SECOND, "type": "websearch"},
    ])
    await publish(registry, [SERVICE_ID])
    for wrong in ({}, {"expectedMaterials": [SECOND]}, {"expectedMaterials": ["vastarmorai-mcp-unknown"]}):
        state.write_json(registry.source, {"generation": 1, "mcpUrls": {}, "mcpOwners": {}, **wrong})
        with pytest.raises(ValueError, match="expected Materials"):
            await registry.update()
        assert registry.expected_materials == (SERVICE_ID,)
    await publish(registry, [])
    assert registry.expected_materials == ()


async def test_aggregate_mixed_health_and_hot_recovery(tmp_path, monkeypatch):
    registry = registry_at(tmp_path)
    health = MaterialsHealth(registry, registry.upstreams, [])
    observations = {"8383": "ok", "8384": "degraded"}

    async def probe(_, url, trace):
        assert callable(trace)
        return observations[str(httpx.URL(url).port)]

    monkeypatch.setattr(health, "_probe", probe)
    await publish(registry, [])
    assert await health.status() == "disabled"
    await publish(registry, [SERVICE_ID])
    assert await health.status() == "unavailable"
    await publish(registry, [SERVICE_ID, SECOND], MCP_URLS)
    assert await health.status() == "degraded"
    urls = {**MCP_URLS, SECOND: "http://127.0.0.1:8384/mcp"}
    await publish(registry, [SERVICE_ID, SECOND], urls)
    assert await health.status() == "degraded"
    observations["8384"] = "ok"
    await publish(registry, [SERVICE_ID, SECOND], urls)
    assert await health.status() == "ok"
    await publish(registry, [])
    assert await health.status() == "disabled"
    await health.close()


async def test_single_flight_survives_disconnected_waiter_and_caches_for_five_seconds(monkeypatch):
    health = MaterialsHealth(None, {ROUTE: MCP_URLS[SERVICE_ID]}, [{"type": "materials", "id": SERVICE_ID}])
    called = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def probe(_, url, trace):
        called.append(url)
        started.set()
        await release.wait()
        return "ok"

    assert gateway_health.CACHE_SECONDS == 5
    monkeypatch.setattr(gateway_health, "CACHE_SECONDS", .05)
    monkeypatch.setattr(health, "_probe", probe)
    waiters = [asyncio.create_task(health.status()) for _ in range(10)]
    try:
        await asyncio.wait_for(started.wait(), 2)
        waiters[0].cancel()
        release.set()
        assert await asyncio.gather(*waiters[1:]) == ["ok"] * 9
        assert await health.status() == "ok" and len(called) == 1
        await asyncio.sleep(.06)
        assert await health.status() == "ok" and len(called) == 2
    finally:
        release.set()
        await health.close()
        await asyncio.gather(*waiters, return_exceptions=True)


async def test_one_deadline_partial_timeout_preserves_usable_routes(tmp_path, monkeypatch):
    registry = registry_at(tmp_path)
    third = "vastarmorai-mcp-third"
    urls = {**MCP_URLS, SECOND: "http://127.0.0.1:8384/mcp", third: "http://127.0.0.1:8385/mcp"}
    await publish(registry, list(urls), urls)
    health = MaterialsHealth(registry, registry.upstreams, [])
    cancelled = []

    async def probe(_, url, trace):
        if url == MCP_URLS[SERVICE_ID]:
            return "ok"
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(url)

    assert gateway_health.PROBE_SECONDS == 1
    monkeypatch.setattr(health, "_probe", probe)
    assert await asyncio.wait_for(health.status(), 1.5) == "degraded"
    assert len(cancelled) == 2 and not any(registry.active.values())
    await health.close()


async def test_probe_is_leased_and_late_success_cannot_restore_old_owner(tmp_path, monkeypatch):
    registry = registry_at(tmp_path)
    await publish(registry, [SERVICE_ID], MCP_URLS)
    health = MaterialsHealth(registry, registry.upstreams, [])
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def probe(_, url, trace):
        if started.is_set():
            return "degraded"
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            return "ok"  # Simulate a late response racing withdrawal.

    monkeypatch.setattr(health, "_probe", probe)
    old = asyncio.create_task(health.status())
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert registry.active[ROUTE]
        await publish(registry, [SERVICE_ID], MCP_URLS, age=30)
        assert cancelled.is_set()
        assert await old != "ok"
        assert await health.status() == "degraded"
    finally:
        await health.close()
        await asyncio.gather(old, return_exceptions=True)


async def test_late_result_on_unchanged_route_cannot_extend_original_deadline(tmp_path, monkeypatch):
    registry = registry_at(tmp_path)
    await publish(registry, [SERVICE_ID], MCP_URLS)
    health = MaterialsHealth(registry, registry.upstreams, [])
    started = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]

    async def probe(_, url, trace):
        index = registry.generation
        started[index].set()
        await release[index].wait()
        return ("ok", "degraded")[index]

    monkeypatch.setattr(gateway_health, "PROBE_SECONDS", .5)
    monkeypatch.setattr(health, "_probe", probe)
    callers = [asyncio.create_task(health.status())]
    try:
        await asyncio.wait_for(started[0].wait(), 2)
        await publish(registry, [SERVICE_ID], MCP_URLS)
        monkeypatch.setattr(gateway_health, "PROBE_SECONDS", 5)
        callers.append(asyncio.create_task(health.status()))
        await asyncio.wait_for(started[1].wait(), 2)
        release[0].set()
        assert await asyncio.wait_for(callers[0], 1) == "unavailable"
        assert not callers[1].done()
        release[1].set()
        assert await callers[1] == await health.status() == "degraded"
    finally:
        await health.close()
        await asyncio.gather(*callers, return_exceptions=True)


@asynccontextmanager
async def local_endpoint(payload: bytes):
    requests = []
    workers = set()

    async def reply(reader, writer):
        workers.add(asyncio.current_task())
        try:
            if line := await reader.readline():
                requests.append(line + await reader.readuntil(b"\r\n\r\n"))
                writer.write(f"HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\n\r\n".encode() + payload)
                await writer.drain()
        finally:
            writer.close()
            workers.discard(asyncio.current_task())

    server = await asyncio.start_server(reply, "127.0.0.1", 0)
    try:
        yield server.sockets[0].getsockname()[1], requests
    finally:
        server.close()
        await server.wait_closed()
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)


async def test_probe_verifies_tcp_owner_before_request_bytes(tmp_path):
    registry = registry_at(tmp_path)
    health = MaterialsHealth(registry, registry.upstreams, [])
    async with local_endpoint(json.dumps(OK).encode()) as (port, requests):
        urls = {SERVICE_ID: f"http://127.0.0.1:{port}/mcp"}
        await publish(registry, [SERVICE_ID], urls)
        assert await health.status() == "ok"
        await publish(registry, [SERVICE_ID], urls, age=60)
        assert await health.status() == "unavailable"
        assert len(requests) == 1 and requests[0].startswith(b"GET /health ")
    await health.close()


async def test_delayed_mcp_accept_sends_one_request_on_the_verified_socket(tmp_path, monkeypatch):
    registry = registry_at(tmp_path)
    check = gateway_routes._accepted_by_owner
    attempts = []
    async with local_endpoint(b"{}") as (port, requests):
        url = f"http://127.0.0.1:{port}/mcp"
        await publish(registry, [SERVICE_ID], {SERVICE_ID: url})

        def delayed(owner, server, client):
            assert not requests
            attempts.append((owner, server, client))
            return len(attempts) > 5 and check(owner, server, client)

        monkeypatch.setattr(gateway_routes, "_accepted_by_owner", delayed)
        async with httpx.AsyncClient(trust_env=False) as client:
            reply = await client.post(url, extensions={"trace": registry.connection_trace(ROUTE)})
        assert reply.status_code == 200 and len(set(attempts)) == 1
        assert len(requests) == 1 and requests[0].startswith(b"POST /mcp ")


class PendingSocket:
    closed = False

    def get_extra_info(self, name):
        return {"server_addr": ("127.0.0.1", 1), "client_addr": ("127.0.0.1", 2)}[name]

    async def aclose(self):
        self.closed = True


def test_accept_requires_both_addresses_established_and_same_live_process(monkeypatch):
    stream = PendingSocket()
    server, client = stream.get_extra_info("server_addr"), stream.get_extra_info("client_addr")
    connection = SimpleNamespace(laddr=server, raddr=client, status="LISTEN")
    process = SimpleNamespace(create_time=lambda: 42, net_connections=lambda kind: [connection],
                              is_running=lambda: True)
    monkeypatch.setattr(gateway_routes.psutil, "Process", lambda pid: process)
    check = gateway_routes._accepted_by_owner
    owner = (1, 42)
    assert not check(owner, server, client)
    connection.status = gateway_routes.psutil.CONN_ESTABLISHED
    assert not check(owner, client, client)
    assert not check(owner, server, server)
    assert check(owner, server, client)
    process.is_running = lambda: False
    with pytest.raises(httpx.ConnectError):
        check(owner, server, client)


@pytest.mark.parametrize("cause", ["timeout", "accept_cap", "withdraw", "identity"])
async def test_accept_probe_stops_and_closes_unverified_socket(tmp_path, monkeypatch, cause):
    registry = registry_at(tmp_path)
    await publish(registry, [SERVICE_ID], MCP_URLS)
    stream = PendingSocket()
    trace = registry.connection_trace(ROUTE)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    attempts = []

    def unseen(*args):
        attempts.append(args)
        loop.call_soon_threadsafe(started.set)
        if cause == "identity":
            raise httpx.ConnectError("process changed")
        return False

    monkeypatch.setattr(gateway_routes, "_accepted_by_owner", unseen)
    monkeypatch.setattr(gateway_routes, "_ACCEPT_TIMEOUT", 0.08 if cause == "accept_cap" else 5)
    await trace("connection.connect_tcp.started", {"timeout": 0.01 if cause == "timeout" else 5})
    if cause == "timeout":
        await asyncio.sleep(0.02)
    async with asyncio.timeout(2):
        if cause == "withdraw":
            task = asyncio.create_task(trace("connection.connect_tcp.complete", {"return_value": stream}))
            registry.lease(ROUTE, task)
            try:
                await started.wait()
                await publish(registry, [])
                assert task.cancelled() and not registry.active[ROUTE]
                assert state.read_json(registry.acknowledgement) == {"generation": 1}
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        else:
            with pytest.raises(httpx.ConnectError):
                await trace("connection.connect_tcp.complete", {"return_value": stream})
    assert stream.closed
    if cause == "identity":
        assert len(attempts) == 1
    elif cause == "timeout":
        assert not attempts
    else:
        assert attempts


@pytest.mark.parametrize(("payload", "expected"), [
    (json.dumps(OK).encode(), "ok"),
    (json.dumps({**OK, "materialErrors": 1}).encode(), "degraded"),
    (b'invalid', "unavailable"), (b'[]', "unavailable"), (b'{"status":[]}', "unavailable"),
    (b'{"status":"ok"}', "unavailable"),
    # Keep PYTEST_CURRENT_TEST within the Windows environment variable limit.
    pytest.param(b" " * gateway_health.MAX_REPLY_BYTES + json.dumps(OK).encode(), "unavailable",
                 id="oversized-health-response"),
])
async def test_static_gateway_includes_custom_materials_and_retains_top_level_status(payload, expected):
    raw = _root_config()
    raw["managedMcpServers"][0].update(id=SECOND, url=f"/{SECOND}/mcp", type="materials")
    async with local_endpoint(payload) as (port, requests):
        app = create_gateway_app(raw, "http://127.0.0.1:8283", {SECOND: f"http://127.0.0.1:{port}/tools/mcp"})
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://gateway",
        ) as web:
            health = (await web.get(HEALTH)).raise_for_status().json()
            assert health["status"] == "ok" and health["materialsStatus"] == expected
            assert len(requests) == 1 and requests[0].startswith(b"GET /health ")


@pytest.mark.parametrize(("payload", "expected"), [
    (b'{"status":"ok","materialsStatus":"unavailable"}', "unavailable"),
    (b'{"status":"ok","materialsStatus":"degraded"}', "degraded"),
    (b'{"status":"ok","materialsStatus":[]}', "unknown"),
    (b'{"status":"ok"}', "unknown"), (b"invalid", "unknown"),
])
async def test_admin_uses_verified_gateway_without_live_secret(payload, expected):
    async with local_endpoint(payload) as (port, requests):
        peer = LivePeer("127.0.0.1", port, processes.identity(os.getpid()), "private-key")
        try:
            assert await peer.materials_status() == expected
            assert len(requests) == 1 and requests[0].startswith(b"GET /vastarmorai/health ")
            assert b"private-key" not in requests[0]
        finally:
            await peer.close()
