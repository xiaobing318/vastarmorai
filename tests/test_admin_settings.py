from __future__ import annotations

import copy
import json
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from pathlib import Path

import httpx
import pytest

from vastarmorai_service_manager import admin_settings, state
from vastarmorai_service_manager.admin_settings import AdminSettings, RevisionConflict


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    from vastarmorai_service_manager import installation

    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    path = installation.initialize()
    config = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    config["mcpServers"][0]["settings"]["root"] = "corpus"
    (path.parent / "corpus").mkdir()
    search = config["mcpServers"][1]
    search["settings"] = {"provider": "auto"}
    second = copy.deepcopy(search)
    second.update(id="vastarmorai-mcp-secondary", enabled=False, settings={"provider": "brave"})
    config["mcpServers"].append(second)
    state.write_json(path, config)
    return AdminSettings(path)


def _secondary_profile(store):
    path = store.path.parent / "profiles" / ("b" * 24) / store.path.name
    state.write_json(path, state.read_json(store.path))
    marker = store.path.parent / "layout.json"
    layout = state.read_json(marker)
    origin = {"directory": str(store.path.parent / "legacy")}
    layout.update(defaultProfile="a" * 24, importedFrom=origin, sharedFiles=[], profiles={
        name: {"config": str(target), "source": origin, "files": [],
               "data": str(state.data_dir(target)), "runtime": str(state.state_dir(target))}
        for name, target in (("a" * 24, store.path), ("b" * 24, path))
    })
    state.write_json(marker, layout)
    return path


def test_pending_edit_cannot_overwrite_external_configuration(deployment, tmp_path):
    store = deployment
    external = tmp_path / "external.json"
    original = {"keep": True}
    state.write_json(external, original)
    state.write_json(store.pending, {
        "configPath": str(external), "after": state.read_json(store.path),
        "before": admin_settings._digest(original), "keysDigest": admin_settings._digest(store._secrets()),
    })
    with pytest.raises(ValueError, match="受管配置"):
        store.recover_pending()
    assert state.read_json(external) == original
    assert store.pending.exists()


def test_shared_key_preserves_other_keys_and_disabled_service(deployment):
    store = deployment
    state.write_json(store.secrets_path, {"keys": {"exa": "keep-this-value"}, "note": "preserved"})
    snapshot = store.snapshot()
    web = snapshot["instances"][1]["id"]
    sibling = snapshot["instances"][2]["id"]
    affected = store.apply(web, snapshot["revision"], {"provider": "brave"}, "installed-provider-key")
    assert affected == [web, sibling]
    updated = store.snapshot()
    assert updated["instances"][2]["enabled"] is False
    assert updated["configuredKeys"]["brave"] and updated["configuredKeys"]["exa"]
    assert "installed-provider-key" not in json.dumps(updated)
    assert "keep-this-value" not in json.dumps(updated)
    assert state.read_json(store.secrets_path) == {
        "keys": {"exa": "keep-this-value", "brave": "installed-provider-key"}, "note": "preserved",
    }
    with pytest.raises(RevisionConflict):
        store.apply(web, snapshot["revision"], {"provider": "auto"})
    assert not store.apply(web, updated["revision"], {"provider": "brave", "referencesFile": ""}, "")
    assert state.read_json(store.secrets_path)["keys"]["brave"] == "installed-provider-key"
    assert not store.pending.exists()


def test_validate_files_and_keys_before_saving(deployment):
    store = deployment
    snapshot = store.snapshot()
    material, web, _ = snapshot["instances"]
    with pytest.raises(ValueError, match="materials.root"):
        store.apply(material["id"], snapshot["revision"], {**material["settings"], "root": "absent"})
    with pytest.raises(ValueError, match="file is unavailable"):
        store.apply(web["id"], snapshot["revision"], {"provider": "brave", "referencesFile": "absent.json"}, "valid")
    with pytest.raises(ValueError, match="Invalid provider key"):
        store.apply(web["id"], snapshot["revision"], {"provider": "auto"}, "private-input")
    assert store.snapshot() == snapshot
    assert store._secrets() == {"keys": {}}


def test_instance_auto_order_reaches_child_config_and_preserves_legacy_defaults(deployment, monkeypatch):
    from vastarmorai_mcp_websearch import config as web_config, engines
    from vastarmorai_service_manager.config import load_config

    catalog = {name: {"id": name, "label": name.title(), "scope": "general"} for name in ("first", "second")}
    monkeypatch.setattr(engines, "ENGINE_CATALOG", catalog)
    monkeypatch.setattr(engines, "DEFAULT_AUTO_ORDER", ("first", "second"))
    store = deployment
    child_path = store.path.with_name("child.json")

    def write_child():
        launch = load_config(store.path, validate_files=False)
        service = launch.raw["mcpServers"][1]
        child = launch.mcp_config(service)
        state.write_json(child_path, child)
        return child["websearch"]

    previous_bytes = store.path.read_bytes()
    assert "autoEngineOrder" not in write_child()
    assert web_config.load_config(child_path).auto_engine_order == ("first", "second")
    assert store.path.read_bytes() == previous_bytes
    prior = store.snapshot()
    web = prior["instances"][1]["id"]
    custom = {"provider": "auto", "autoEngineOrder": ["second", "first"]}
    assert store.apply(web, prior["revision"], custom) == [web]
    after = store.snapshot()
    assert after["instances"][1]["settings"] == custom
    assert after["instances"][2] == prior["instances"][2]
    assert write_child() == custom
    assert web_config.load_config(child_path).auto_engine_order == ("second", "first")
    assert store.apply(web, after["revision"], custom) == []
    with pytest.raises(RevisionConflict):
        store.apply(web, prior["revision"], {"provider": "auto"})

    bad = {**custom, "autoEngineOrder": ["unregistered"]}
    with pytest.raises(ValueError, match="autoEngineOrder"):
        store.apply(web, after["revision"], bad)
    standalone = state.read_json(child_path)
    state.write_json(child_path, {**standalone, "websearch": bad})
    with pytest.raises(ValueError, match="autoEngineOrder"):
        web_config.load_config(child_path)
    assert store.snapshot() == after
    assert store.apply(web, after["revision"], {"provider": "auto"}) == [web]
    assert "autoEngineOrder" not in write_child()


def test_existing_bom_encoded_keys_can_be_read_and_updated(deployment):
    store = deployment
    store.secrets_path.write_text(json.dumps({"keys": {"exa": "existing"}}), encoding="utf-8-sig")
    snapshot = store.snapshot()
    assert snapshot["configuredKeys"]["exa"]
    assert "existing" not in json.dumps(snapshot)
    store.apply(snapshot["instances"][1]["id"], snapshot["revision"], {"provider": "brave"}, "new")
    assert json.loads(store.secrets_path.read_text(encoding="utf-8-sig"))["keys"] == {
        "exa": "existing", "brave": "new",
    }


@pytest.mark.asyncio
async def test_separate_configurations_use_rotated_installation_key_without_restart(deployment, monkeypatch):
    from vastarmorai_mcp_websearch import config as web_config
    from vastarmorai_mcp_websearch.search import SearchEngine
    from vastarmorai_mcp_websearch.server import create_app
    from vastarmorai_service_manager.config import load_config

    store = deployment
    snapshot = store.snapshot()
    service_id = snapshot["instances"][1]["id"]
    store.apply(service_id, snapshot["revision"], {"provider": "brave"}, "first-key")
    other_path = _secondary_profile(store)
    other_config = state.read_json(store.path)
    other_config["admin"]["port"] += 100
    other_config["gateway"]["port"] += 100
    state.write_json(other_path, other_config)
    upstream_keys = []

    async def upstream(self, args, provider, credential, **kwargs):
        upstream_keys.append(credential)
        return {"provider": provider, "status": "ok", "results": [{"url": "https://example.org/document"}]}

    monkeypatch.setattr(SearchEngine, "search", upstream)

    async def tool(client, name, arguments):
        response = await client.post("/mcp", json={
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        })
        response.raise_for_status()
        return response.json()["result"]["structuredContent"]

    async with AsyncExitStack() as stack:
        clients = []
        for path in [store.path, other_path]:
            launch = load_config(path, validate_files=False)
            service = next(s for s in launch.raw["mcpServers"] if s["id"] == service_id)
            child_path = path.parent / "websearch-child.json"
            state.write_json(child_path, launch.mcp_config(service))
            app = create_app(web_config.load_config(child_path))
            await stack.enter_async_context(app.router.lifespan_context(app))
            client = await stack.enter_async_context(httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:31814",
                headers={"Accept": "application/json, text/event-stream"},
            ))
            initialize = await client.post("/mcp", json={
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                           "clientInfo": {"name": "rotation-check", "version": "1"}},
            })
            initialize.raise_for_status()
            client.headers.update({"mcp-session-id": initialize.headers["mcp-session-id"],
                                   "mcp-protocol-version": "2025-06-18"})
            ready = await client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
            ready.raise_for_status()
            clients.append(client)
        for client in clients:
            assert not (await tool(client, "web_search", {"query": "same-query"}))["cache"]["hit"]
        store.apply(service_id, store.snapshot()["revision"], {"provider": "brave"}, "rotated-key")
        for client in clients:
            assert not (await tool(client, "web_search", {"query": "same-query"}))["cache"]["hit"]
            assert not (await tool(client, "web_search", {"query": "another-query"}))["cache"]["hit"]
            status = await tool(client, "web_search_status", {})
            assert status["settings"]["provider_ready"]
            assert "rotated-key" not in json.dumps(status)
        assert upstream_keys == ["first-key"] * 2 + ["rotated-key"] * 4


def test_multiple_settings_objects_detect_concurrent_writes(deployment):
    store = deployment
    other = AdminSettings(store.path)
    snapshot = store.snapshot()
    web = snapshot["instances"][1]["id"]

    def update(args):
        writer, provider = args
        try:
            writer.apply(web, snapshot["revision"], {"provider": provider})
            return True
        except RevisionConflict:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(update, [(store, "brave"), (other, "exa")])) == [False, True]
    store.set_enabled(web, False)
    assert other.snapshot()["instances"][1]["enabled"] is False


def _rotate_installation_key(config_path, install_root, provider, barrier, results):
    os.environ["VASTARMORAI_HOME"] = str(install_root.parent)
    writer = AdminSettings(config_path)
    snapshot = writer.snapshot()
    barrier.wait(timeout=20)  # Both processes read the same initial key file.
    service_id = snapshot["instances"][1]["id"]
    settings = {"provider": provider}
    try:
        writer.apply(service_id, snapshot["revision"], settings, provider + "-test-key")
        retried = False
    except RevisionConflict:
        writer.apply(service_id, writer.snapshot()["revision"], settings, provider + "-test-key")
        retried = True
    results.put((str(writer.pending), retried))


def test_independent_processes_and_profiles_serialize_installation_key_writes(deployment):
    store = deployment
    other_config = _secondary_profile(store)
    context = multiprocessing.get_context("spawn")
    barrier, results = context.Barrier(2), context.Queue()
    workers = [
        context.Process(target=_rotate_installation_key,
                        args=(path, store.secrets_path.parent, provider, barrier, results))
        for path, provider in ((store.path, "brave"), (other_config, "exa"))
    ]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(30)
            assert worker.exitcode == 0
        first, second = results.get(timeout=3), results.get(timeout=3)
        assert first[0] == second[0] == str(store.pending)
        assert sorted([first[1], second[1]]) == [False, True]
        assert store._secrets()["keys"] == {"brave": "brave-test-key", "exa": "exa-test-key"}
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
        results.close()


def test_interrupted_two_file_save_recovers_and_never_journals_credentials(deployment, monkeypatch):
    store = deployment
    snapshot = store.snapshot()
    web = snapshot["instances"][1]["id"]
    write = state.write_json

    def simulate_exit(path, document):
        if path == store.path:
            raise SystemExit()
        write(path, document)

    with monkeypatch.context() as patch:
        patch.setattr(admin_settings.state, "write_json", simulate_exit)
        with pytest.raises(SystemExit):
            store.apply(web, snapshot["revision"], {"provider": "tavily"}, "private-input")
    assert "private-input" not in store.pending.read_text(encoding="utf-8")
    restarted = AdminSettings(store.path)
    restarted.recover_pending()
    assert state.read_json(store.path)["mcpServers"][1]["settings"] == {"provider": "tavily"}
    restored = restarted.snapshot()
    assert restored["instances"][1]["settings"] == {"provider": "tavily"}
    assert restored["configuredKeys"]["tavily"]
    assert not store.pending.exists()


def test_corrupt_key_store_is_never_replaced(deployment):
    store = deployment
    snapshot = store.snapshot()
    content = b'{"keys":"private-unparseable-value"}'
    store.secrets_path.write_bytes(content)
    with pytest.raises(ValueError, match="^Invalid installation provider key file$"):
        store.apply(snapshot["instances"][1]["id"], snapshot["revision"], {"provider": "brave"}, "new")
    assert store.secrets_path.read_bytes() == content


def test_bad_unicode_in_one_key_does_not_block_another_provider_update(deployment):
    store = deployment
    store.secrets_path.write_text(json.dumps({"keys": {"brave": "\ud800"}}), encoding="utf-8")
    snapshot = store.snapshot()
    assert not snapshot["configuredKeys"]["brave"]
    store.apply(snapshot["instances"][1]["id"], snapshot["revision"], {"provider": "deepseek"}, "updated")
    assert store._secrets()["keys"] == {"brave": "\ud800", "deepseek": "updated"}
