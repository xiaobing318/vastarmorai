from __future__ import annotations

import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from vastarmorai_mcp_websearch.config import installation_key_file
from vastarmorai_service_manager import installation, state
from vastarmorai_service_manager.admin_settings import AdminSettings, RevisionConflict
from vastarmorai_service_manager.config import read_json

PROJECT = Path(__file__).resolve().parents[1]


def sandbox(tmp_path, monkeypatch):
    executable = tmp_path / "程序 目录" / "vastarmorai-gui"
    templates = executable.parent / "defaults"
    (templates / "configure").mkdir(parents=True)
    for filename in ("vastarmorai.json", "vastarmorai.schema.json", "configure/SmartXH.ini",
                     "configure/websearch-references.json"):
        shutil.copyfile(PROJECT / filename, templates / filename)
    material = templates / "src/vastarmorai-materials/index.md"
    material.parent.mkdir(parents=True)
    material.write_text("original", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setattr(sys, "_MEIPASS", str(templates), raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    for key in ("CONFIG", "DATA", "STATE", "CACHE"):
        monkeypatch.setenv(f"XDG_{key}_HOME", str(tmp_path / key.lower()))
    monkeypatch.delenv("VASTARMORAI_STATE_DIR", raising=False)
    return installation.paths()


@pytest.fixture
def user(tmp_path, monkeypatch):
    return sandbox(tmp_path, monkeypatch)


def test_new_install_and_concurrent_initialization(user, tmp_path, monkeypatch):
    before = list(state.application_root().rglob("*"))
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(lambda _: installation.initialize(), range(3)))
    path = user.config / "vastarmorai.json"
    assert results == [path] * 3
    assert path == state.default_config_path()
    assert list(state.application_root().rglob("*")) == before
    assert state.state_dir(path).parent == state.io_directory(user.state)
    assert state.data_dir(path).parent == state.io_directory(user.data)
    assert state.data_dir(path).name == state.state_dir(path).name
    assert Path(read_json(path)["logging"]["directory"]) == user.state / "logs"
    assert Path(read_json(path)["mcpServers"][0]["settings"]["root"]) == user.data / "src/vastarmorai-materials"
    assert (user.config / "configure/SmartXH.ini").is_file()
    assert (user.data / "src/vastarmorai-materials/index.md").is_file()
    assert user.cache.is_dir()
    assert installation_key_file() == user.config / "vastarmorai-secrets.json"
    assert read_json(installation_key_file()) == {"keys": {}}
    shared_lock = AdminSettings(path).lock_dir
    override = tmp_path / "service state"
    monkeypatch.setenv("VASTARMORAI_STATE_DIR", str(override))
    assert state.data_dir(path) == state.state_dir(path) == state.state_dir(path, base=override)
    assert AdminSettings(path).lock_dir == shared_lock
    assert installation.initialize() == path


def test_source_layout_does_not_depend_on_xdg(user, monkeypatch):
    monkeypatch.delattr(sys, "frozen")
    config = state.default_config_path()
    assert config == PROJECT / "vastarmorai.json"
    assert state.data_dir(config) == state.state_dir(config) == state.state_dir(config, base=PROJECT / ".runtime")
    assert installation_key_file() == PROJECT / "vastarmorai-secrets.json"


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX XDG paths")
def test_relative_xdg_values_use_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("CONFIG", "DATA", "STATE", "CACHE"):
        monkeypatch.setenv(f"XDG_{key}_HOME", "relative")
    user = installation.paths()
    assert user.config == tmp_path / ".config/vastarmorai"
    assert user.data == tmp_path / ".local/share/vastarmorai"
    assert user.state == tmp_path / ".local/state/vastarmorai"
    assert user.cache == tmp_path / ".cache/vastarmorai"


def test_upgrade_refreshes_only_unmodified_resources(user, monkeypatch):
    config = installation.initialize()
    editor = AdminSettings(config)
    raw, revision = editor.launch_snapshot()
    editor.save_paths(revision, {"modelsRoot": "我的模型"})
    with pytest.raises(RevisionConflict):
        editor.save_paths(revision, {"modelsRoot": "stale"})
    assert editor.launch_snapshot()[0]["llamaServer"]["modelsRoot"] == "我的模型"
    with pytest.raises(ValueError):
        editor.save_paths(editor.launch_snapshot()[1], {"arguments": "overridden"})
    state.write_json(installation_key_file(), {"keys": {"tavily": "example"}})
    original = config.read_bytes()
    preset = user.config / "configure/SmartXH.ini"
    preset.write_bytes(b"operator")
    refs = user.config / "configure/websearch-references.json"
    refs.unlink()
    defaults = installation.default_root()
    for file in ("configure/SmartXH.ini", "src/vastarmorai-materials/index.md", "configure/extra.ini"):
        (defaults / file).write_bytes(b"changed")
    monkeypatch.setattr(installation, "__version__", "0.12.1")
    assert installation.initialize() == config
    assert config.read_bytes() == original
    assert preset.read_bytes() == b"operator"
    assert not refs.exists()
    assert (user.config / "configure/extra.ini").read_bytes() == b"changed"
    assert (user.data / "src/vastarmorai-materials/index.md").read_bytes() == b"changed"
    assert read_json(installation_key_file())["keys"]["tavily"] == "example"
    assert read_json(user.config / "layout.json")["applicationVersion"] == "0.12.1"


def test_damaged_or_future_layout_refuses_writes(user):
    config = installation.initialize()
    original = config.read_bytes()
    marker = user.config / "layout.json"
    state.write_json(marker, {**read_json(marker), "layoutVersion": 2})
    with pytest.raises(ValueError, match="版本不兼容"):
        installation.initialize()
    assert config.read_bytes() == original


def test_no_first_run_overwrite_and_no_staged_files_on_disk_error(user, monkeypatch):
    path = state.default_config_path()
    state.write_json(path, {"operator": True})
    with pytest.raises(ValueError, match="缺少布局记录"):
        installation.initialize()
    assert read_json(path) == {"operator": True}
    path.unlink()

    def fail(*_):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfileobj", fail)
        with pytest.raises(OSError, match="disk full"):
            installation.initialize()
    assert not list(user.config.rglob("*.tmp"))
    assert not (user.config / "layout-pending.json").exists()
    assert not path.exists()
    assert installation.initialize() == path


def test_shared_settings_lock_is_anchored_to_config(user, tmp_path, monkeypatch):
    config = installation.initialize()
    first = AdminSettings(config)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("VASTARMORAI_STATE_DIR", str(tmp_path / "state-override"))
    second = AdminSettings(tmp_path / "other.json")
    assert second.pending == first.pending == state.io_directory(user.config / ".settings/pending.json")
    assert second.secrets_path == first.secrets_path == user.config / "vastarmorai-secrets.json"


def test_explicit_configuration_works_with_broken_default_and_rejects_damaged_own_data(user, tmp_path):
    custom = tmp_path / "custom.json"
    shutil.copyfile(PROJECT / "vastarmorai.json", custom)
    default = state.default_config_path()
    state.write_json(default, {"configurationVersion": 999})
    foreign = state.data_dir(default) / "sessions.sqlite3"
    foreign.parent.mkdir(parents=True)
    foreign.write_bytes(b"damaged")
    installation.prepare_config(custom)
    assert read_json(default) == {"configurationVersion": 999}
    assert foreign.read_bytes() == b"damaged"
    assert read_json(installation_key_file()) == {"keys": {}}
    state.write_json(state.data_dir(custom) / "admin-auth.json", {"algorithm": "unknown"})
    with pytest.raises(ValueError, match="凭据"):
        installation.prepare_config(custom)
    assert not (user.config / "layout-pending.json").exists()


def test_registration_excludes_unmanaged_sentinels_and_survives_custom_first(user, tmp_path):
    custom = tmp_path / "first.json"
    raw = read_json(PROJECT / "vastarmorai.json")
    raw["logging"]["directory"] = str(user.state / "logs")
    state.write_json(custom, raw)
    data = state.data_dir(custom)
    runtime = state.state_dir(custom)
    state.write_json(data / "unrelated.json", {})
    state.write_json(runtime / "last-run.json", {"unrelated": True})
    state.write_json(user.state / "logs/external", {})
    state.write_json(user.config / "keep-me.json", {})
    installation.prepare_config(custom)
    assert not state.default_config_path().exists()
    assert installation.initialize() == state.default_config_path()
    manifest = read_json(user.config / "layout.json")
    assert "config/keep-me.json" not in manifest["managedFiles"]
    assert "config/managed-configs.json" in manifest["managedFiles"]
    records = read_json(user.config / "managed-configs.json")["profiles"]
    assert {r["config"] for r in records} == {str(custom), str(state.default_config_path())}
    assert records[0]["preexisting"] == {
        "data": ["unrelated.json"], "runtime": ["last-run.json"], "logs": ["external"],
    }


@pytest.mark.parametrize("condition", ["valid", "missing", "damaged"])
def test_uninstall_inventory_preserves_unrelated_and_existing_profile_files(user, tmp_path, monkeypatch, condition):
    from vastarmorai_service_manager import lifecycle_gate, maintenance_data

    monkeypatch.setattr(lifecycle_gate, "local_app_data", lambda: user.config.parent.parent)
    path = state.default_config_path()
    existing = state.state_dir(path) / "last-run.json"
    state.write_json(existing, {"private": True})
    other = user.data / "src/vastarmorai-materials/keep.txt"
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_bytes(b"personal")
    state.write_json(user.config / "unrelated.json", {})
    installation.initialize()
    generated = state.data_dir(path) / "admin-auth.json"
    state.write_json(generated, {"created": True})
    custom = tmp_path / "custom.json"
    raw = read_json(path)
    # A stopped profile may reference a path inside a usually managed subtree.
    raw["llamaServer"]["modelsRoot"] = str(user.config / "configure")
    state.write_json(custom, raw)
    installation.prepare_config(custom)
    if condition == "missing":
        custom.unlink()
    elif condition == "damaged":
        custom.write_bytes(b"{")
    before = custom.read_bytes() if custom.exists() else None
    maintenance_data.purge()
    assert existing.exists() and other.read_bytes() == b"personal"
    assert (user.config / "unrelated.json").exists()
    assert (custom.read_bytes() if custom.exists() else None) == before
    assert (user.config / "configure/SmartXH.ini").exists()
    assert not (user.data / "src/vastarmorai-materials/index.md").exists()
    assert not path.exists() and not generated.exists()
    preset = user.config / "configure/SmartXH.ini"
    original = preset.read_bytes()
    assert installation.initialize() == path
    assert "config/configure/SmartXH.ini" not in read_json(user.config / "layout.json")["managedFiles"]
    (installation.default_root() / "configure/SmartXH.ini").write_bytes(b"new template")
    monkeypatch.setattr(installation, "__version__", "0.12.1")
    monkeypatch.setattr(maintenance_data, "__version__", "0.12.1")
    installation.initialize()
    assert preset.read_bytes() == original
    maintenance_data.purge()
    assert preset.read_bytes() == original


def test_registration_protects_historical_external_resources_before_config_loss(user, tmp_path):
    custom = tmp_path / "profiles/example.json"
    raw = read_json(installation.initialize())
    llama = raw["llamaServer"]
    llama.update(installDirectory="../llama", modelsRoot="../models", modelsDirectory="扫描")
    raw["mcpServers"][0]["settings"]["root"] = "../external-materials"
    state.write_json(custom, raw)
    installation.prepare_config(custom)
    catalog = user.config / "managed-configs.json"
    initial = read_json(catalog)
    record = initial["profiles"][1]
    assert set(record["protectedPaths"]) == {
        str(tmp_path / folder) for folder in ("llama", "models", "models/扫描", "external-materials")
    }
    assert str(user.data / "src/vastarmorai-materials") not in initial["profiles"][0]["protectedPaths"]

    llama["modelsRoot"] = str(user.data / "src/vastarmorai-materials")
    state.write_json(custom, raw)
    installation.prepare_config(custom)
    second = read_json(catalog)
    assert len(second["profiles"]) == 2
    assert set(record["protectedPaths"]) | {
        str(user.data / "src/vastarmorai-materials"), str(user.data / "src/vastarmorai-materials/扫描"),
    } == set(second["profiles"][1]["protectedPaths"])
    installation.prepare_config(custom)
    assert read_json(catalog) == second


def test_previous_catalog_without_protected_paths_is_backfilled(user):
    config = installation.initialize()
    catalog = user.config / "managed-configs.json"
    initial = read_json(catalog)
    legacy = read_json(catalog)
    del legacy["profiles"][0]["protectedPaths"]
    state.write_json(catalog, legacy)
    installation.prepare_config(config)
    assert read_json(catalog) == initial
