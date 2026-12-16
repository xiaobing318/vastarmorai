"""The gateway may only open the databases and route records for its own run."""
import asyncio
import sys
import threading
from pathlib import Path

import pytest

from tests.test_gateway import MCP_URLS, SERVICE_ID, _root_config
from vastarmorai_mcp_runtime.paths import home_lease, linux_home_file
from vastarmorai_service_manager import gateway, state
from vastarmorai_service_manager.gateway_routes import LeasedRoutes, RouteRegistry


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


@pytest.mark.parametrize("managed", [True, False])
@pytest.mark.parametrize("field", ["usageDb", "routeFile", "routeAckFile"])
def test_invalid_gateway_paths_are_rejected_before_service_start(tmp_path, monkeypatch, managed, field):
    config, raw = managed_gateway(tmp_path, monkeypatch)
    assert gateway.read_gateway_config(config, managed=managed) == raw
    external = tmp_path / "outside"
    state.write_json(config, {**raw, field: str(external)})
    with pytest.raises(ValueError, match=field):
        gateway.read_gateway_config(config, managed=managed)
    assert not external.exists()


def test_persistent_gateway_requires_the_generated_configuration(tmp_path, monkeypatch):
    config, raw = managed_gateway(tmp_path, monkeypatch)
    other = config.with_name("copy.json")
    state.write_json(other, raw)
    with pytest.raises(ValueError):
        gateway.read_gateway_config(other)
    state.write_json(config, _root_config())
    with pytest.raises(ValueError):
        gateway.read_gateway_config(config, managed=True)


def test_gateway_rejects_wrong_run_and_unsupported_database_links(tmp_path, monkeypatch):
    config, raw = managed_gateway(tmp_path, monkeypatch)
    wrong = config.parent.parent / ("b" * 32) / "gateway.json"
    state.write_json(wrong, raw)
    with pytest.raises(ValueError):
        gateway.read_gateway_config(wrong)
    db = Path(raw["usageDb"]).with_name("sessions.sqlite3-wal")
    db.parent.mkdir(parents=True, exist_ok=True)
    external = tmp_path / "outside"
    external.write_bytes(b"untouched")
    db.hardlink_to(external)
    with pytest.raises(ValueError):
        gateway.read_gateway_config(config)
    assert external.read_bytes() == b"untouched"


def test_static_gateway_holds_home_lease_until_shutdown(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "user"))
    if sys.platform == "linux":
        setting = linux_home_file()
        setting.parent.mkdir(parents=True)
        setting.write_text(f"VASTARMORAI_HOME={tmp_path / 'selected'}\n", encoding="utf-8")
        setting.chmod(0o600)
    config = tmp_path / "static.json"
    state.write_json(config, {**_root_config(), "mcpUrls": MCP_URLS})
    calls = []

    def serve(app, **kwargs):
        if sys.platform == "linux":
            setting.unlink()
            assert state.paths().home == tmp_path / "selected"
        with pytest.raises(RuntimeError), home_lease(exclusive=True):
            pytest.fail("cannot purge while a gateway is active")
        calls.append(app)

    monkeypatch.setattr(gateway, "serve_gateway", serve)
    gateway.main(["--config", str(config), "--llama-url", "http://127.0.0.1:12345"])
    assert len(calls) == 1
    assert state.paths().home == tmp_path / "user"
    with home_lease(exclusive=True):
        pass


@pytest.mark.parametrize("redirect_operation", ["read", "read_file", "acknowledge"])
async def test_route_update_rechecks_the_path_inside_each_worker(tmp_path, monkeypatch, redirect_operation):
    run = tmp_path / "run"
    outside = tmp_path / "outside"
    redirect = tmp_path / "redirect"
    outside.mkdir()
    try:
        redirect.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Windows symlink creation requires privileges")
    source, ack = run / "routes.json", run / "ack.json"
    route = f"/{SERVICE_ID}/mcp"
    registry = RouteRegistry(source, ack, {}, lambda urls: {route: urls[SERVICE_ID]} if urls else {})
    state.write_json(source, {
        "generation": 1, "mcpUrls": MCP_URLS, "mcpOwners": {SERVICE_ID: {"pid": 123, "createTime": 42}},
    })
    await registry.update()
    retire = {"generation": 2, "mcpUrls": {}, "mcpOwners": {}}
    state.write_json(source, retire)
    state.write_json(outside / source.name, retire)
    sentinel = outside / ack.name
    sentinel.write_bytes(b"untouched")
    to_thread = asyncio.to_thread
    operations = iter(["read", "acknowledge"])

    async def dispatch(function, *args):
        def worker():
            operation = next(operations)
            if operation == "read" and redirect_operation == "read_file":
                source.unlink()
                source.symlink_to(outside / source.name)
            elif operation == redirect_operation:
                run.rename(tmp_path / "original")
                redirect.rename(run)
            return function(*args)
        return await to_thread(worker)

    monkeypatch.setattr(asyncio, "to_thread", dispatch)
    with pytest.raises(ValueError):
        await registry.update()
    assert sentinel.read_bytes() == b"untouched"
    assert registry.generation == 1
    assert registry.upstreams == {route: MCP_URLS[SERVICE_ID]}
    assert registry.owners == {route: (123, 42)}


@pytest.mark.parametrize("failure", [True, False])
async def test_new_route_cannot_accept_requests_before_acknowledgement(tmp_path, monkeypatch, failure):
    source, ack = tmp_path / "routes.json", tmp_path / "ack.json"
    old = f"/{SERVICE_ID}/mcp"
    service = "vastarmorai-mcp-websearch"
    new = f"/{service}/mcp"
    url = "http://127.0.0.1:8384/mcp"
    registry = RouteRegistry(source, ack, {}, lambda urls: {f"/{key}/mcp": value for key, value in urls.items()})
    state.write_json(source, {
        "generation": 1, "mcpUrls": MCP_URLS, "mcpOwners": {SERVICE_ID: {"pid": 123, "createTime": 42}},
    })
    await registry.update()
    state.write_json(source, {
        "generation": 2, "mcpUrls": {service: url}, "mcpOwners": {service: {"pid": 456, "createTime": 84}},
    })
    acknowledge = registry._acknowledge
    loop = asyncio.get_running_loop()
    waiting = asyncio.Event()
    release = threading.Event()

    def blocked_ack(generation):
        if generation == 2:
            loop.call_soon_threadsafe(waiting.set)
            assert release.wait(5)
            if failure:
                raise OSError("acknowledgement failed")
        acknowledge(generation)

    attempted = asyncio.Event()
    accepted = []
    statuses = []

    async def downstream(scope, receive, send):
        accepted.append(scope["path"])
        attempted.set()
        await asyncio.Event().wait()

    async def send(message):
        if message["type"] == "http.response.start":
            statuses.append(message["status"])
            attempted.set()

    monkeypatch.setattr(registry, "_acknowledge", blocked_ack)
    leased = LeasedRoutes(downstream, registry, frozenset([old, new]))
    update = asyncio.create_task(registry.update())
    tasks = [update]
    try:
        await asyncio.wait_for(waiting.wait(), 2)
        assert old not in registry.upstreams
        request = asyncio.create_task(leased({"type": "http", "path": new}, None, send))
        tasks.append(request)
        await asyncio.wait_for(attempted.wait(), 2)
        release.set()
        if failure:
            with pytest.raises(OSError, match="acknowledgement failed"):
                await update
            assert registry.upstreams == {old: MCP_URLS[SERVICE_ID]}
            assert registry.owners == {old: (123, 42)}
            assert registry.generation == 1
        else:
            await update
            assert registry.upstreams == {new: url}
            assert registry.owners == {new: (456, 84)}
            assert registry.generation == 2
        state.write_json(source, {"generation": 3, "mcpUrls": {}, "mcpOwners": {}})
        await registry.update()
        assert state.read_json(ack) == {"generation": 3}
        assert not registry.active.get(new)
        assert not accepted
        assert statuses == [503]
    finally:
        release.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
