"""The injected Materials tools must follow the same generation as the live listener."""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.fixtures.gateway import MCP_URLS, SERVICE_ID, TOOLS, _root_config, _with_second_server
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL
from vastarmorai_service_manager import state
from vastarmorai_service_manager.gateway import create_gateway_app
from vastarmorai_service_manager.supervisor import Supervisor


@pytest.fixture
def stack(tmp_path):
    raw = json.loads((Path(__file__).parents[1] / "vastarmorai.json").read_bytes())
    manager = Supervisor(SimpleNamespace(path=state.default_config_path(), raw=raw, log_dir=tmp_path))
    manager.runtime["endpoints"].update(MCP_URLS)
    manager.mcp_owners[SERVICE_ID] = {"pid": 123, "createTime": 1}

    def create(*, builtin=False):
        config = _root_config()
        _with_second_server(config)["type"] = "websearch"
        materials = config["managedMcpServers"][0]
        materials["type"] = "materials"
        if builtin:
            materials["tools"] = [*TOOLS, KNOWLEDGE_TOOL]
        config.update(routeFile=str(manager.routes_file), routeAckFile=str(manager.ack_file))
        return create_gateway_app(config, "http://127.0.0.1:8283", MCP_URLS).state.proxy

    return manager, create


def injected_card(proxy):
    html = proxy.render_index(b"<head></head>").decode()
    data = html.split("const desired = ", 1)[1].splitlines()[0]
    return next(item for item in json.loads(data) if item["id"] == SERVICE_ID)


@pytest.mark.parametrize("initial", [True, False])
async def test_same_id_and_port_switches_in_both_directions(stack, initial):
    manager, create = stack
    proxy = create(builtin=initial)
    for generation, builtin in enumerate((initial, not initial, initial), start=1):
        manager.database_readers.clear()
        if builtin:
            manager.database_readers.add(SERVICE_ID)
        manager.mcp_owners[SERVICE_ID]["createTime"] = generation
        manager.publish_routes()
        await proxy.registry.update()
        card = injected_card(proxy)
        assert card["enabled"]
        assert card["tools"] == ([*TOOLS, KNOWLEDGE_TOOL] if builtin else list(TOOLS))
        assert proxy.registry.generation == generation
    manager.runtime["endpoints"].clear()
    manager.publish_routes()
    assert state.read_json(manager.routes_file)["databaseReaders"] == []
    await proxy.registry.update()
    assert not injected_card(proxy)["enabled"]
    assert KNOWLEDGE_TOOL not in injected_card(proxy)["tools"]


async def test_old_generation_and_ack_failure_keep_last_confirmed_capabilities(stack, monkeypatch):
    manager, create = stack
    proxy = create()
    manager.publish_routes()
    await proxy.registry.update()
    manager.database_readers.add(SERVICE_ID)
    manager.mcp_owners[SERVICE_ID]["createTime"] += 1
    manager.write_routes()  # Same generation is a replay.
    await proxy.registry.update()
    assert KNOWLEDGE_TOOL not in injected_card(proxy)["tools"]
    manager.route_generation = 0
    manager.write_routes()
    with pytest.raises(ValueError, match="regressed"):
        await proxy.registry.update()
    manager.route_generation = 1
    manager.publish_routes()

    def fail(generation):
        raise OSError("no acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(proxy.registry, "_acknowledge", fail)
        with pytest.raises(OSError):
            await proxy.registry.update()
    assert proxy.registry.generation == 1
    assert injected_card(proxy)["enabled"] and KNOWLEDGE_TOOL not in injected_card(proxy)["tools"]
    await proxy.registry.update()
    assert KNOWLEDGE_TOOL in injected_card(proxy)["tools"]


async def test_capability_withdrawal_drains_reader_and_disables_preview_before_ack(stack, monkeypatch):
    manager, create = stack
    proxy = create(builtin=True)
    manager.database_readers.add(SERVICE_ID)
    manager.publish_routes()
    await proxy.registry.update()
    assert injected_card(proxy)["preview"]
    reader = asyncio.create_task(asyncio.Event().wait())
    proxy.registry.lease(f"/{SERVICE_ID}/mcp", reader)
    loop = asyncio.get_running_loop()
    writing = asyncio.Event()
    resume = threading.Event()
    acknowledge = proxy.registry._acknowledge

    def delayed(generation):
        loop.call_soon_threadsafe(writing.set)
        assert resume.wait(timeout=5)
        acknowledge(generation)

    monkeypatch.setattr(proxy.registry, "_acknowledge", delayed)
    manager.database_readers.clear()
    manager.publish_routes()
    updating = asyncio.create_task(proxy.registry.update())
    try:
        await asyncio.wait_for(writing.wait(), timeout=5)
        assert reader.cancelled()
        assert not injected_card(proxy)["enabled"]
        assert not injected_card(proxy)["preview"]
        assert proxy.registry.generation == 1
    finally:
        resume.set()
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
        await updating
    assert injected_card(proxy)["enabled"] and not injected_card(proxy)["preview"]


@pytest.mark.parametrize("invalid", [None, SERVICE_ID, [{}], [SERVICE_ID, SERVICE_ID],
                                     ["vastarmorai-mcp-second"], ["vastarmorai-mcp-unknown"]])
async def test_invalid_capability_list_is_rejected_before_ack(stack, invalid):
    manager, create = stack
    proxy = create()
    manager.publish_routes()
    await proxy.registry.update()
    snapshot = state.read_json(manager.routes_file)
    snapshot.update(generation=2, databaseReaders=invalid)
    state.write_json(manager.routes_file, snapshot)
    with pytest.raises(ValueError, match="database"):
        await proxy.registry.update()
    assert state.read_json(manager.ack_file) == {"generation": 1}
    assert KNOWLEDGE_TOOL not in injected_card(proxy)["tools"]


@pytest.mark.parametrize("missing", ["expected", "endpoint"])
async def test_database_reader_requires_enabled_materials_and_active_route(stack, missing):
    manager, create = stack
    proxy = create()
    manager.publish_routes()
    snapshot = state.read_json(manager.routes_file)
    if missing == "expected":
        snapshot["expectedMaterials"] = []
    else:
        snapshot.update(mcpUrls={}, mcpOwners={})
    snapshot["databaseReaders"] = [SERVICE_ID]
    state.write_json(manager.routes_file, snapshot)
    with pytest.raises(ValueError, match="database"):
        await proxy.registry.update()
    assert not manager.ack_file.exists()


def run_script(proxy, storage):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js unavailable")
    script = proxy.render_index(b"").decode().split(">", 1)[1].split("</script>", 1)[0]
    program = (
        "const values = new Map(Object.entries(" + json.dumps(storage) + "))\n"
        "global.localStorage = {getItem: k => values.get(k) ?? null, setItem: (k, v) => values.set(k, v)}\n"
        "global.window = {location: {origin: 'https://example.test'}}\n"
        + script
        + "\nconsole.log(JSON.stringify([window.__vastarmoraiMaterials, Object.fromEntries(values)]))"
    )
    result = subprocess.run([node], input=program, capture_output=True, check=True, timeout=10, text=True)
    return json.loads(result.stdout)


async def test_bootstrap_updates_preview_sources_without_granting_or_reinstating_permissions(stack):
    manager, create = stack
    proxy = create()
    allowed = "LlamaUi.alwaysAllowedTools"
    storage = {}
    for builtin in (False, True, False, True):
        manager.database_readers = {SERVICE_ID} if builtin else set()
        manager.publish_routes()
        await proxy.registry.update()
        sources, storage = run_script(proxy, storage)
        assert sources == ([{"id": SERVICE_ID, "url": f"https://example.test/{SERVICE_ID}/mcp"}] if builtin else [])
        assert f"mcp-{SERVICE_ID}:{KNOWLEDGE_TOOL}" not in json.loads(storage[allowed])
    proxy = create(builtin=True)
    await proxy.registry.update()
    _, storage = run_script(proxy, {})
    tool = f"mcp-{SERVICE_ID}:{KNOWLEDGE_TOOL}"
    permissions = json.loads(storage[allowed])
    permissions.remove(tool)
    storage[allowed] = json.dumps(permissions)
    for builtin in (False, True):
        manager.database_readers = {SERVICE_ID} if builtin else set()
        manager.publish_routes()
        await proxy.registry.update()
        _, storage = run_script(proxy, storage)
        assert tool not in json.loads(storage[allowed])
