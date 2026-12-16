from __future__ import annotations

import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tests.test_installation import NEXT_VERSION, sandbox
from vastarmorai_service_manager import installation, migration, session_archive, state, taskflow
from vastarmorai_service_manager.analytics import UsageStore
from vastarmorai_service_manager.config import read_json


@pytest.fixture
def legacy(tmp_path, monkeypatch):
    user = sandbox(tmp_path, monkeypatch)
    source = tmp_path / "旧版 0.11.0"
    shutil.copytree(installation.default_root(), source)
    config = source / "vastarmorai.json"
    raw = read_json(config)
    raw["logging"]["directory"] = "./logs"
    state.write_json(config, raw)
    state.write_json(source / "manifest.json", {
        "product": "vastarmorai", "version": "0.11.0", "architecture": "x86_64",
        "bundleFormat": "onedir", "platform": "windows" if os.name == "nt" else "linux",
    })
    (source / "VERSION.txt").write_text("0.11.0\n", encoding="utf-8")
    state.write_json(source / "vastarmorai-secrets.json", {"keys": {"brave": "placeholder"}})
    old = state.state_dir(source / "vastarmorai.json", base=source / ".runtime")
    old.mkdir(parents=True)
    return source, old, user


def test_import_wal_sessions_tasks_credentials_resources_and_idempotence(legacy):
    source, old, user = legacy
    source_config = source / "vastarmorai.json"
    old_config = source_config.read_bytes()
    material = Path("src/vastarmorai-materials/index.md")
    (source / material).write_bytes(b"operator material")
    state.write_json(source / "configure/websearch-references.json", {"links": []})
    (source / "logs").mkdir()
    (source / "logs/service.log").write_bytes(b"history")
    credentials = {"algorithm": "pbkdf2-sha256", "iterations": 600000, "salt": "ad" * 16, "digest": "ef" * 32}
    state.write_json(old / "admin-auth.json", credentials)
    state.write_json(old / "stop-request.json", {"runId": "stale"})
    usage = old / "analytics.sqlite3"
    UsageStore(usage)
    taskflow._initialize(usage)
    installed = installation.initialize()
    with session_archive.open_db(old / "sessions.sqlite3") as session, closing(sqlite3.connect(usage)) as db:
        session.execute("INSERT INTO archives(id,source,conv_id) VALUES ('id','origin','conv')")
        session.execute("INSERT INTO archive_payloads(archive_id,sha256,size,data) VALUES ('id','h',3,X'616263')")
        with db:
            db.execute("UPDATE usage_config SET clean_stop=1")
            db.execute("INSERT INTO webui_tasks(id,token_hash,started) VALUES ('id',X'AA',31)")
        assert (old / "sessions.sqlite3-wal").stat().st_size > 0
        assert (old / "analytics.sqlite3-wal").stat().st_size > 0
        path = migration.import_legacy(source)
    assert path == installed
    data = state.data_dir(path)
    with closing(sqlite3.connect(data / "sessions.sqlite3")) as db:
        assert db.execute("SELECT data FROM archive_payloads").fetchone() == (b"abc",)
    with closing(sqlite3.connect(data / "analytics.sqlite3")) as db:
        assert db.execute("SELECT started FROM webui_tasks").fetchone() == (31,)
        assert db.execute("SELECT clean_stop FROM usage_config").fetchone() == (1,)
    assert read_json(data / "admin-auth.json") == credentials
    assert not (data / "stop-request.json").exists()
    raw = read_json(path)
    assert "directory" not in raw["logging"]
    assert Path(raw["llamaServer"]["modelsRoot"]) == source.parent / "ModelsData/TransformerModels"
    assert Path(raw["llamaServer"]["modelsPreset"]) == user.config / "configure/SmartXH.ini"
    assert (user.data / material).read_bytes() == b"operator material"
    assert (user.state / "logs/service.log").read_bytes() == b"history"
    assert read_json(user.config / "configure/websearch-references.json") == {"links": []}
    assert read_json(user.config / "vastarmorai-secrets.json") == {"keys": {"brave": "placeholder"}}
    assert "placeholder" not in (user.state / "migration.json").read_text(encoding="utf-8")
    assert source_config.read_bytes() == old_config
    assert (old / "admin-auth.json").is_file()
    state.write_json(path, {**raw, "admin": {"host": "127.0.0.1", "port": 4242}})
    assert migration.import_legacy(source) == path
    assert installation.initialize() == path
    assert read_json(path)["admin"]["port"] == 4242


def test_external_config_state_root_and_material_path(legacy, tmp_path):
    source, _, user = legacy
    raw = read_json(source / "vastarmorai.json")
    raw["mcpServers"][0]["settings"]["root"] = "./资料"
    external = tmp_path / "配置" / "local.json"
    state.write_json(external, raw)
    shared = tmp_path / "runtime"
    before = external.read_bytes()
    with pytest.raises(ValueError, match="不含此配置"):
        migration.import_legacy(source, config_path=external, state_root=shared)
    old = state.state_dir(external, base=shared)
    UsageStore(old / "analytics.sqlite3")
    path = migration.import_legacy(source, config_path=external, state_root=shared)
    assert path == user.config / "vastarmorai.json"
    assert Path(read_json(path)["mcpServers"][0]["settings"]["root"]) == external.parent / "资料"
    assert state.data_dir(path).parent == state.io_directory(user.data)
    assert state.state_dir(path).parent == state.io_directory(user.state)
    assert state.data_dir(path).name == state.state_dir(path).name
    with pytest.raises(ValueError):
        installation.prepare_config(external)
    assert external.read_bytes() == before
    assert (state.data_dir(path) / "analytics.sqlite3").is_file()
    assert (old / "analytics.sqlite3").is_file()
    assert old != state.data_dir(path)


@pytest.mark.parametrize("kind", ["manifest", "credential", "config", "keys", "sessions", "analytics", "active", "space"])
def test_unsupported_or_busy_profile_stops_without_publishing(legacy, monkeypatch, kind):
    source, old, user = legacy
    if kind == "manifest":
        (source / "VERSION.txt").write_bytes(b"0.9.0")
    elif kind == "credential":
        state.write_json(old / "admin-auth.json", {"algorithm": "other"})
    elif kind == "config":
        state.write_json(source / "vastarmorai.json", {"configurationVersion": 5})
    elif kind == "keys":
        state.write_json(source / "vastarmorai-secrets.json", {"keys": {"brave": "invalid key"}})
    elif kind == "sessions":
        with session_archive.open_db(old / "sessions.sqlite3") as db:
            db.execute("PRAGMA user_version=4")
    elif kind == "analytics":
        (old / "analytics.sqlite3").write_bytes(b"invalid sqlite")
    elif kind == "active":
        state.write_state(old, {"runId": "active"})
    else:
        full = shutil.disk_usage(source)._replace(free=1)
        monkeypatch.setattr(shutil, "disk_usage", lambda path: full)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        migration.import_legacy(source)
    assert not (user.config / "layout.json").exists()
    assert not state.default_config_path().exists()
    assert not (user.state / "migration.json").exists()


def test_recover_interrupted_import_after_replacement(legacy, monkeypatch):
    source, old, user = legacy
    UsageStore(old / "analytics.sqlite3")
    replace = os.replace

    def interrupted(staged, target):
        if Path(target).name == "analytics.sqlite3":
            raise OSError("interrupted")
        return replace(staged, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            migration.import_legacy(source)
    assert (user.config / "layout-pending.json").exists()
    path = installation.initialize()
    assert (state.data_dir(path) / "analytics.sqlite3").is_file()
    assert migration.import_legacy(source) == path
    assert not (user.config / "layout-pending.json").exists()
    assert not list(user.data.rglob("*.tmp"))


def test_never_overwrite_changed_installation(legacy):
    source, _, _ = legacy
    path = installation.initialize()
    state.write_json(path, {**read_json(path), "admin": {"host": "127.0.0.1", "port": 7654}})
    with pytest.raises(ValueError, match="拒绝覆盖"):
        migration.import_legacy(source)
    assert read_json(path)["admin"]["port"] == 7654


def test_concurrent_imports_serialize_and_keep_old_profile(legacy):
    from concurrent.futures import ThreadPoolExecutor

    source, old, user = legacy
    UsageStore(old / "analytics.sqlite3")
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(migration.import_legacy, [source] * 3))
    assert results == [user.config / "vastarmorai.json"] * 3
    assert (old / "analytics.sqlite3").is_file()
    assert (state.data_dir(results[0]) / "analytics.sqlite3").is_file()
    assert not list(user.config.rglob("*.tmp"))


def test_moved_portable_directory_cannot_silently_drop_old_data(legacy, tmp_path):
    source, old, user = legacy
    UsageStore(old / "analytics.sqlite3")
    moved = source.rename(tmp_path / "moved")
    with pytest.raises(ValueError, match="原始路径"):
        migration.import_legacy(moved)
    assert not (user.config / "vastarmorai.json").exists()


def test_recovery_keeps_operator_edits_and_rejects_staged_tampering(legacy, monkeypatch):
    source, old, user = legacy
    UsageStore(old / "analytics.sqlite3")
    replace = os.replace

    def fail_before_publication(staged, target):
        if Path(target).name != "layout-pending.json":
            raise OSError("interrupted")
        return replace(staged, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_before_publication)
        with pytest.raises(OSError, match="interrupted"):
            migration.import_legacy(source)
    config = state.default_config_path()
    state.write_json(config, {"operator": 1})
    with pytest.raises(ValueError, match="文件内容已改变"):
        installation.initialize()
    assert read_json(config) == {"operator": 1}
    config.unlink()
    staged = next(state.data_dir(config).glob("*.tmp"))
    staged.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="文件内容已改变"):
        installation.initialize()
    assert not (user.config / "layout.json").exists()
    assert not config.exists()


def test_interrupted_backup_cleans_sqlite_artifacts(legacy, monkeypatch):
    source, old, user = legacy
    UsageStore(old / "analytics.sqlite3")

    def fail(database, staged):
        staged.with_name(staged.name + "-journal").write_bytes(b"unfinished")
        raise OSError("disk full")

    monkeypatch.setattr(migration, "_backup", fail)
    with pytest.raises(OSError, match="disk full"):
        migration.import_legacy(source)
    assert not list(user.data.rglob("*.tmp*"))
    assert not (user.config / "layout-pending.json").exists()
    assert not state.default_config_path().exists()


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX symlink creation")
def test_migration_rejects_resource_and_lock_links(legacy, tmp_path):
    source, old, user = legacy
    external = tmp_path / "unrelated"
    external.write_bytes(b"")
    lock = old / "launcher.lock"
    lock.symlink_to(external)
    with pytest.raises(ValueError, match="链接"):
        migration.import_legacy(source)
    assert external.read_bytes() == b""
    lock.unlink()
    (source / "configure/other.ini").symlink_to(external)
    with pytest.raises(ValueError, match="链接"):
        migration.import_legacy(source)
    assert not (user.config / "configure/other.ini").exists()


def test_pending_admin_write_or_unknown_sqlite_layout_stops_import(legacy):
    source, old, _ = legacy
    settings = state.state_dir(source / "vastarmorai-secrets.json", base=source / ".runtime") / "settings"
    pending = settings / "pending.json"
    state.write_json(pending, {"keysDigest": "unknown"})
    with pytest.raises(ValueError, match="设置尚未写完"):
        migration.import_legacy(source)
    assert pending.is_file()
    pending.unlink()
    with closing(sqlite3.connect(old / "analytics.sqlite3")) as db:
        db.execute("CREATE TABLE future_version(id INT)")
    with pytest.raises(ValueError, match="表结构"):
        migration.import_legacy(source)
    assert not state.default_config_path().exists()


def _account(source, name):
    config = source / name
    state.write_json(config, read_json(source / "vastarmorai.json"))
    root = state.state_dir(config, base=source / ".runtime")
    UsageStore(root / "analytics.sqlite3")
    state.write_json(root / "admin-auth.json", {
        "algorithm": "pbkdf2-sha256", "iterations": 600000,
        "salt": "ab" * 16, "digest": name[:2] * 32,
    })
    return config, root


def test_separate_portable_profiles_preserve_independent_credentials_and_database(legacy):
    source, _, user = legacy
    one, first = _account(source, "aa.json")
    two, second = _account(source, "bb.json")
    first_path = migration.import_legacy(source, config_path=one)
    assert first_path == state.default_config_path()
    state.write_state(state.state_dir(first_path), {"runId": "unrelated"})
    second_path = migration.import_legacy(source, config_path=two)
    assert second_path == user.config / "profiles" / second.name / "vastarmorai.json"
    assert installation.imported_configs() == [first_path, second_path]
    assert migration.import_legacy(source, config_path=one) == first_path
    assert migration.import_legacy(source, config_path=two) == second_path
    assert state.data_dir(first_path) != state.data_dir(second_path)
    assert state.state_dir(first_path) != state.state_dir(second_path)
    for path, old in ((first_path, first), (second_path, second)):
        assert installation.require_managed_config(path) == path
        installation.prepare_config(path)
        assert "directory" not in read_json(path)["logging"]
        assert read_json(state.data_dir(path) / "admin-auth.json") == read_json(old / "admin-auth.json")
        assert (state.data_dir(path) / "analytics.sqlite3").is_file()
        assert (old / "analytics.sqlite3").is_file()
    marker = read_json(user.config / "layout.json")
    assert set(marker["profiles"]) == {first.name, second.name}
    for field in ("config", "data", "runtime"):
        changed = read_json(user.config / "layout.json")
        changed["profiles"][second.name][field] = marker["profiles"][first.name][field]
        state.write_json(user.config / "layout.json", changed)
        with pytest.raises(ValueError):
            installation.require_managed_config(second_path)
    state.write_json(user.config / "layout.json", marker)
    for path in (user.config / "layout.json", user.config / "managed-configs.json",
                 user.state / "migration.json", user.state / "migrations" / f"{second.name}.json"):
        assert "placeholder" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("initialize", [True, False])
def test_deleted_resources_never_reappear(legacy, monkeypatch, initialize):
    source, _, user = legacy
    if initialize:
        installation.initialize()
    for relative in ("configure/websearch-references.json", "src/vastarmorai-materials/index.md"):
        (source / relative).unlink()
    migration.import_legacy(source)
    monkeypatch.setattr(installation, "__version__", NEXT_VERSION)
    installation.initialize()
    assert not (user.config / "configure/websearch-references.json").exists()
    assert not (user.data / "src/vastarmorai-materials/index.md").exists()


@pytest.mark.parametrize("resource", ["vastarmorai-secrets.json", "src/vastarmorai-materials/index.md"])
def test_second_account_cannot_replace_shared_resources(legacy, resource):
    source, _, user = legacy
    two, second = _account(source, "bb.json")
    one, _ = _account(source, "aa.json")
    migration.import_legacy(source, config_path=one)
    if resource.endswith("json"):
        state.write_json(source / resource, {"keys": {"brave": "different"}})
    else:
        (source / resource).write_bytes(b"changed")
    with pytest.raises(ValueError, match="共享资源"):
        migration.import_legacy(source, config_path=two)
    assert not (user.config / "profiles" / second.name / "vastarmorai.json").exists()
    assert read_json(user.config / "vastarmorai-secrets.json")["keys"]["brave"] == "placeholder"
    assert (user.data / "src/vastarmorai-materials/index.md").read_bytes() == b"original"


def test_reimport_detects_changed_destination_root_and_missing_database(legacy, tmp_path):
    source, old, user = legacy
    UsageStore(old / "analytics.sqlite3")
    path = migration.import_legacy(source)
    marker = user.config / "layout.json"
    previous = read_json(marker)
    changed = read_json(marker)
    changed["profiles"][old.name]["runtime"] = str(tmp_path / "elsewhere")
    state.write_json(marker, changed)
    with pytest.raises(ValueError, match="状态根已更改"):
        migration.import_legacy(source)
    state.write_json(marker, previous)
    (state.data_dir(path) / "analytics.sqlite3").unlink()
    with pytest.raises(ValueError, match="不完整"):
        migration.import_legacy(source)


def test_interrupted_second_import_recovers_without_touching_first_account(legacy, monkeypatch):
    source, _, user = legacy
    one, _ = _account(source, "aa.json")
    two, second = _account(source, "bb.json")
    first = migration.import_legacy(source, config_path=one)
    credentials = (state.data_dir(first) / "admin-auth.json").read_bytes()
    replace = os.replace

    def interrupt(before, after):
        if Path(after).name == "admin-auth.json":
            raise OSError("interrupted")
        return replace(before, after)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            migration.import_legacy(source, config_path=two)
    assert installation.initialize() == first
    restored = migration.import_legacy(source, config_path=two)
    assert (state.data_dir(first) / "admin-auth.json").read_bytes() == credentials
    assert (state.data_dir(restored) / "admin-auth.json").read_bytes() == (second / "admin-auth.json").read_bytes()
    assert not (user.config / "layout-pending.json").exists()
    assert not list(user.data.rglob("*.tmp"))
