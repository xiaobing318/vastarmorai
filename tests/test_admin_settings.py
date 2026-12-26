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

from tests import isolated_settings
from vastarmorai_service_manager import admin_settings, state
from vastarmorai_service_manager.admin_auth import API_PATH
from vastarmorai_service_manager.admin_settings import AdminSettings, RevisionConflict
from vastarmorai_service_manager.materials_sync.limits import CrawlLimits


ROOT = Path(__file__).resolve().parents[1]
GATEWAY_API = API_PATH + "/gateway-settings"


@pytest.fixture
def deployment(tmp_path, tmp_path_factory, monkeypatch):
    path, home, identity = isolated_settings.initialize(tmp_path, tmp_path_factory.getbasetemp(), monkeypatch)
    config = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    config["mcpServers"][0]["settings"]["root"] = "corpus"
    isolated_settings.verify(home, identity, path)
    (path.parent / "corpus").mkdir()
    search = config["mcpServers"][1]
    search["settings"] = {"provider": "auto"}
    second = copy.deepcopy(search)
    second.update(id="vastarmorai-mcp-secondary", enabled=False, settings={"provider": "brave"})
    config["mcpServers"].append(second)
    isolated_settings.verify(home, identity, path)
    state.write_json(path, config)
    store = AdminSettings(path)
    store.test_root = (home, identity)
    return store


def _secondary_profile(store):
    path = store.path.parent / "profiles" / ("b" * 24) / store.path.name
    isolated_settings.verify(*store.test_root, path)
    state.write_json(path, state.read_json(store.path))
    marker = store.path.parent / "layout.json"
    layout = state.read_json(marker)
    origin = {"directory": str(store.path.parent / "legacy")}
    layout.update(defaultProfile="a" * 24, importedFrom=origin, sharedFiles=[], profiles={
        name: {"config": str(target), "source": origin, "files": [],
               "data": str(state.data_dir(target)), "runtime": str(state.state_dir(target))}
        for name, target in (("a" * 24, store.path), ("b" * 24, path))
    })
    isolated_settings.verify(*store.test_root, path)
    state.write_json(marker, layout)
    return path


def test_model_paths_and_hybrid_are_saved_as_one_revision(deployment, monkeypatch):
    original, revision = deployment.launch_snapshot()
    paths = {"installDirectory": "安装", "modelsRoot": "模型", "modelsPreset": "chat.ini"}
    embedding = {"modelsPreset": "embedding.ini", "device": "cpu"}
    deployment.save_paths(revision, paths, embedding=embedding, hybrid=False)
    saved, updated = deployment.launch_snapshot()
    assert saved == {
        **original,
        "llamaServer": {**original["llamaServer"], **paths},
        "embeddingServer": {**original["embeddingServer"], **embedding},
        "materialsSync": {**original["materialsSync"], "hybrid": False},
    }
    with pytest.raises(RevisionConflict):
        deployment.save_paths(revision, {}, embedding={"device": "auto"}, hybrid=True)
    with pytest.raises(ValueError, match="llamaServer"):
        deployment.save_paths(updated, {"modelsPreset": ""})
    for invalid in ({"modelsRoot": "bad"}, {"installDirectory": "bad"}, {"device": "gpu"},
                    {"inputBytes": "2000"}, {"modelsPreset": 1}, {"modelsPreset": ""}):
        with pytest.raises(ValueError, match="embeddingServer"):
            deployment.save_paths(updated, {"modelsRoot": "bad"}, embedding=invalid, hybrid=True)
    with pytest.raises(ValueError, match="materialsSync"):
        deployment.save_paths(updated, {"modelsRoot": "bad"}, hybrid=1)
    assert deployment.launch_snapshot() == (saved, updated)
    monkeypatch.setattr(state, "write_json", lambda *_: pytest.fail("unchanged settings must not rewrite the file"))
    deployment.save_paths(updated, paths, embedding=embedding, hybrid=False)


def test_model_settings_reject_old_profiles_without_rewriting_them(deployment):
    document = state.read_json(deployment.path)
    document["configurationVersion"] = 4
    document.pop("embeddingServer")
    state.write_json(deployment.path, document)
    original = deployment.path.read_bytes()
    _, revision = deployment.launch_snapshot()
    with pytest.raises(ValueError, match="configurationVersion"):
        deployment.save_paths(revision, {"modelsRoot": "new"}, embedding={"device": "auto"}, hybrid=True)
    assert deployment.path.read_bytes() == original


def test_materials_schedule_uses_shared_revision_and_preserves_unrelated_fields(deployment):
    document = state.read_json(deployment.path)
    document.pop("materialsSync")
    defaults = {"enabled": False, "dailyAt": "03:00", "maxVersions": 3, "hybrid": True, "idleSeconds": 30,
                "validityEffort": "auto", "reasoningEffort": "auto", "reviewEffort": "auto",
                "previewEffort": "auto", "reasoningModel": "",
                **CrawlLimits().as_dict()}
    document.pop("admin")
    state.write_json(deployment.path, document)
    snapshot = deployment.materials_snapshot()
    assert snapshot == {"revision": deployment.snapshot()["revision"], "settings": defaults}
    assert state.read_json(deployment.path) == document
    settings = {"enabled": True, "dailyAt": "23:59", "hybrid": False, "maxVersions": 7,
                "idleSeconds": 120, "requestsPerSecond": 1}
    result = deployment.save_materials(snapshot["revision"], settings)
    assert result == deployment.materials_snapshot()
    assert result["settings"] == defaults | settings
    assert state.read_json(deployment.path) == {**document, "materialsSync": settings}
    with pytest.raises(RevisionConflict):
        deployment.save_materials(snapshot["revision"], defaults)
    changes = {"maxInFlight": 7, "networkRetries": 0}
    result = deployment.save_materials(result["revision"], changes)
    assert result["settings"] == defaults | settings | changes
    result = deployment.save_materials(result["revision"], {"enabled": False, "dailyAt": "03:00"})
    updated = {**settings, **changes, "enabled": False, "dailyAt": "03:00"}
    assert result["settings"] == defaults | updated
    assert state.read_json(deployment.path) == {**document, "materialsSync": updated}
    deployment.set_enabled(document["mcpServers"][0]["id"], False)
    with pytest.raises(RevisionConflict):
        deployment.save_materials(result["revision"], defaults)
    assert deployment.materials_snapshot()["settings"] == result["settings"]


def test_new_schedule_is_registered_before_restarting_can_observe_it(deployment, monkeypatch):
    current = deployment.materials_snapshot()
    enabled = {"enabled": True}
    observed = []
    write = state.write_json

    def observe(path, document):
        if path.name == "materials.activation.json":
            observed.append((document["dailyAt"], state.read_json(deployment.path)["materialsSync"]["enabled"]))
        write(path, document)

    monkeypatch.setattr(state, "write_json", observe)
    updated = deployment.save_materials(current["revision"], enabled)
    assert observed == [("03:00", False)]
    updated = deployment.save_materials(updated["revision"], {"hybrid": False, "requestsPerSecond": 1})
    assert len(observed) == 1
    deployment.save_materials(updated["revision"], {"dailyAt": "19:30"})
    assert observed[-1] == ("19:30", True)


@pytest.mark.parametrize("section", [None, {"requestsPerSecond": 1, "hybrid": False}])
def test_mcp_edits_preserve_missing_materials_settings(deployment, section):
    document = state.read_json(deployment.path)
    if section is None:
        del document["materialsSync"]
    else:
        document["materialsSync"] = section
    state.write_json(deployment.path, document)
    web = document["mcpServers"][1]["id"]
    deployment.set_enabled(web, False)
    assert state.read_json(deployment.path).get("materialsSync") == section
    deployment.apply(web, deployment.snapshot()["revision"], {"provider": "brave"}, "installed-provider-key")
    assert state.read_json(deployment.path).get("materialsSync") == section


def test_bad_materials_schedule_never_modifies_the_configuration(deployment):
    original = deployment.path.read_bytes()
    revision = deployment.materials_snapshot()["revision"]
    for invalid in (None, {}, {"reasoningModel": ""}, {"enabled": False, "dailyAt": "24:00"},
                    {"enabled": 1, "dailyAt": "03:00"}, {"enabled": True, "dailyAt": "01:00", "extra": 0},
                    {"enabled": False, "dailyAt": "03:00", "requestsPerSecond": True},
                    {"enabled": False, "dailyAt": "03:00", "requestsPerSecond": 9},
                    {"enabled": False, "dailyAt": "03:00", "maxVersions": 0},
                    {"enabled": False, "dailyAt": "03:00", "idleSeconds": 3601}):
        with pytest.raises(ValueError, match="materialsSync"):
            deployment.save_materials(revision, invalid)
        assert deployment.path.read_bytes() == original


def test_concurrent_materials_edits_commit_only_one_revision(deployment):
    other = AdminSettings(deployment.path)
    current = deployment.materials_snapshot()
    changes = [{"maxInFlight": 7}, {"idleSeconds": 45}]
    with ThreadPoolExecutor(max_workers=2) as pool:
        edits = [pool.submit(store.save_materials, current["revision"], change)
                 for store, change in zip((deployment, other), changes)]
    failures = [edit.exception() for edit in edits if edit.exception()]
    assert len(failures) == 1 and isinstance(failures[0], RevisionConflict)
    saved = deployment.materials_snapshot()
    assert saved == next(edit.result() for edit in edits if not edit.exception())
    assert saved["settings"] in [current["settings"] | change for change in changes]


def test_stale_probe_never_resets_an_intervening_choice_or_another_stage(deployment):
    identity = "a" * 64
    raw = state.read_json(deployment.path)
    raw["materialsSync"] = dict(reasoningModel=identity, validityEffort="tiny", reviewEffort="quick")
    state.write_json(deployment.path, raw)
    stale = deployment.materials_snapshot()
    current = deployment.save_materials(stale["revision"], {"dailyAt": "08:10"})
    assert current["settings"] == stale["settings"] | {"dailyAt": "08:10"}
    for change in ({"reasoningModel": "b" * 64}, {"reviewEffort": "deep"},
                   {"reviewEffort": "auto", "reasoningModel": ""},
                   {"reviewEffort": "auto", "reasoningModel": "b" * 64}):
        with pytest.raises(ValueError, match="materialsSync"):
            deployment.save_materials(current["revision"], change)
    stale = {"validityEffort": "low", "reviewEffort": "quick"}
    assert not deployment.reset_reasoning(identity, stale, current=lambda: True)
    assert not deployment.reset_reasoning(identity, {"reviewEffort": "quick"}, current=lambda: False)
    assert deployment.materials_snapshot() == current
    assert deployment.reset_reasoning(identity, {"reviewEffort": "quick"}, current=lambda: True)
    with pytest.raises(RevisionConflict):
        deployment.save_materials(current["revision"], {"maxVersions": 1})
    saved = state.read_json(deployment.path)["materialsSync"]
    assert saved == {**raw["materialsSync"], "dailyAt": "08:10", "reviewEffort": "auto"}
    assert deployment.reset_reasoning(identity, {"validityEffort": "tiny"}, current=lambda: True)
    assert state.read_json(deployment.path)["materialsSync"] == {
        **saved, "validityEffort": "auto", "reasoningModel": "",
    }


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


def test_gateway_capacity_round_trip_preserves_unrelated_settings_and_requires_restart(deployment):
    from vastarmorai_service_manager.config import load_config

    store = deployment
    document = state.read_json(store.path)
    current = document["gateway"]
    current["maxRequestBodyBytes"] = 13579
    current["maxModelRequestMiB"] = 128
    del current["enableCorsProxy"]
    document["llamaServer"]["arguments"].append("--webui_mcp_proxy")
    state.write_json(store.path, document)
    state.write_json(store.secrets_path, {"keys": {"exa": "private-value"}})
    launch = load_config(store.path, validate_files=False)
    running = launch.raw["gateway"]
    before = store.gateway_snapshot(running)
    assert "private-value" not in json.dumps(before)
    assert before["revision"] == store.snapshot()["revision"]
    assert before["defaults"] == {
        "maxModelRequestMiB": 256, "maxConcurrentModelRequests": 8,
        "modelRequestBodyTimeoutSeconds": 120, "enableCorsProxy": False,
    }
    assert before["ranges"] == {
        "maxModelRequestMiB": {"minimum": 1, "maximum": 1024},
        "maxConcurrentModelRequests": {"minimum": 1, "maximum": 64},
        "modelRequestBodyTimeoutSeconds": {"minimum": 1, "maximum": 600},
    }
    assert not before["restartRequired"]
    assert before["saved"] == before["effective"] == {**before["defaults"], "maxModelRequestMiB": 128}
    settings = {
        "maxModelRequestMiB": 1024, "maxConcurrentModelRequests": 64,
        "modelRequestBodyTimeoutSeconds": 600, "enableCorsProxy": True,
    }
    saved = store.save_gateway(running, before["revision"], settings)
    assert saved == store.gateway_snapshot(running)
    assert saved["restartRequired"] and saved["effective"] == before["effective"]
    assert saved["saved"] == settings and saved["revision"] != before["revision"]
    current.update(settings)
    assert state.read_json(store.path) == document
    assert "--ui-mcp-proxy" not in launch.llama_argv(31812, launch.preset)
    restart = load_config(store.path, validate_files=False)
    assert "--ui-mcp-proxy" in restart.llama_argv(31812, restart.preset)
    after = store.gateway_snapshot(restart.raw["gateway"])
    assert after["effective"] == settings and not after["restartRequired"]
    assert store.save_gateway(restart.raw["gateway"], after["revision"], settings) == after
    assert store._secrets() == {"keys": {"exa": "private-value"}}


def test_gateway_rejects_incomplete_malformed_and_extra_fields_without_writes(deployment):
    before = deployment.gateway_snapshot({})
    original = deployment.path.read_bytes()
    valid = before["defaults"]
    for settings in (
        None, [], {}, {key: value for key, value in valid.items() if key != "enableCorsProxy"},
        {**valid, "port": 31337}, {**valid, "enableCorsProxy": "true"},
        {**valid, "maxModelRequestMiB": 0}, {**valid, "maxConcurrentModelRequests": False},
        {**valid, "modelRequestBodyTimeoutSeconds": 601},
    ):
        with pytest.raises(ValueError):
            deployment.save_gateway({}, before["revision"], settings)
    assert deployment.path.read_bytes() == original
    assert deployment.gateway_snapshot({}) == before


def test_gateway_revision_serializes_mcp_and_gateway_edits(deployment):
    other = AdminSettings(deployment.path)
    before = deployment.gateway_snapshot({})
    web = other.snapshot()["instances"][1]["id"]

    def update_gateway():
        deployment.save_gateway({}, before["revision"], {**before["saved"], "maxConcurrentModelRequests": 5})

    def update_mcp():
        other.apply(web, before["revision"], {"provider": "brave"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        edits = [pool.submit(update) for update in (update_gateway, update_mcp)]
    errors = [future.exception() for future in edits if future.exception() is not None]
    assert len(errors) == 1 and isinstance(errors[0], RevisionConflict)
    latest = other.gateway_snapshot({})
    assert latest["revision"] == deployment.snapshot()["revision"] != before["revision"]
    state.write_json(other.secrets_path, {"keys": {"brave": "changed"}})
    with pytest.raises(RevisionConflict):
        deployment.save_gateway({}, latest["revision"], latest["defaults"])
    assert deployment.gateway_snapshot({})["saved"] == latest["saved"]


def test_gateway_save_failure_keeps_original_file_and_removes_staged_write(deployment, monkeypatch):
    before = deployment.gateway_snapshot({})
    original = deployment.path.read_bytes()
    files = set(deployment.path.parent.iterdir())
    replace = os.replace

    def fail_publish(source, destination):
        if destination == deployment.path:
            raise OSError("failed to publish")
        replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_publish)
    with pytest.raises(OSError, match="failed to publish"):
        deployment.save_gateway({}, before["revision"], {**before["saved"], "enableCorsProxy": True})
    assert deployment.path.read_bytes() == original
    assert set(deployment.path.parent.iterdir()) == files
    assert deployment.gateway_snapshot({}) == before


@pytest.fixture
async def gateway_console(deployment, monkeypatch):
    from tests.admin_client import reader_app
    from vastarmorai_service_manager import admin_auth

    monkeypatch.setattr(admin_auth, "PASSWORD_ITERATIONS", 25)
    app = reader_app(state.data_dir(deployment.path))
    origin = "http://127.0.0.1:31811"
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url=origin, headers={"Origin": origin},
    ) as client:
        yield app, client


async def test_gateway_api_requires_login_csrf_valid_fields_and_current_revision(gateway_console):
    from tests.admin_client import login

    app, client = gateway_console
    assert (await client.get(GATEWAY_API)).status_code == 401
    assert (await client.put(GATEWAY_API, json={})).status_code == 401
    await login(client)
    response = (await client.get(GATEWAY_API)).raise_for_status()
    assert "no-store" in response.headers["cache-control"]
    view = response.json()
    body = {"revision": view["revision"], "settings": {**view["saved"], "maxModelRequestMiB": 512}}
    for headers, code in [
        ({"Origin": "http://127.0.0.1:31810"}, "invalid_origin"),
        ({"X-CSRF-Token": ""}, "invalid_csrf"),
    ]:
        rejected = await client.put(GATEWAY_API, json=body, headers=headers)
        assert rejected.status_code == 403 and rejected.json()["error"] == code
    for invalid in [
        {**body, "revision": 123}, {**body, "extra": 1},
        {**body, "settings": {**body["settings"], "port": 31890}},
    ]:
        assert (await client.put(GATEWAY_API, json=invalid)).status_code == 400
    assert (await client.get(GATEWAY_API)).json() == view
    saved = (await client.put(GATEWAY_API, json=body)).raise_for_status().json()
    assert saved["effective"] == view["effective"] and saved["restartRequired"]
    assert saved["saved"] == body["settings"]
    conflict = await client.put(GATEWAY_API, json={**body, "settings": view["defaults"]})
    assert conflict.status_code == 409 and conflict.json()["error"] == "stale_revision"
    assert app.state.writes.drain()
    blocked = await client.put(GATEWAY_API, json={"revision": saved["revision"], "settings": view["defaults"]})
    assert blocked.status_code == 503 and blocked.json()["error"] == "maintenance"
    assert (await client.get(GATEWAY_API)).json() == saved


async def test_gateway_api_reports_read_and_write_failures_without_leaking_details(
    gateway_console, deployment, monkeypatch,
):
    from tests.admin_client import login

    _, client = gateway_console
    await login(client)
    view = (await client.get(GATEWAY_API)).raise_for_status().json()
    settings = {**view["saved"], "enableCorsProxy": True}

    def fail(*_):
        raise OSError("private failure details")

    with monkeypatch.context() as patch:
        patch.setattr(state, "write_json", fail)
        response = await client.put(GATEWAY_API, json={"revision": view["revision"], "settings": settings})
        assert response.status_code == 503 and response.json() == {"error": "settings_write_failed"}
    assert (await client.get(GATEWAY_API)).json() == view
    deployment.path.write_bytes(b"broken configuration")
    response = await client.get(GATEWAY_API)
    assert response.status_code == 503 and response.json() == {"error": "settings_unavailable"}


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


def _rotate_installation_key(config_path, home, identity, provider, barrier, results):
    isolated_settings.verify(home, identity, config_path)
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
    home, identity = store.test_root
    isolated_settings.verify(home, identity, other_config)
    workers = [
        context.Process(target=_rotate_installation_key,
                        args=(path, home, identity, provider, barrier, results))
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
