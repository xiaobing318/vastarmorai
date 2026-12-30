"""旧运行配置不可导入或覆盖，同版更新继续校验原有数据。"""

from __future__ import annotations

import sqlite3
from contextlib import closing, nullcontext

import pytest

from tests.fixtures.setup import NEXT_VERSION, sandbox
from vastarmorai_service_manager import (
    cli, installation, lifecycle_gate, maintenance_data, migration, session_archive, state, taskflow, ui_assets,
)
from vastarmorai_service_manager.analytics import UsageStore
from vastarmorai_service_manager.config import read_json


@pytest.fixture
def installed(tmp_path, monkeypatch):
    user = sandbox(tmp_path, monkeypatch)
    installation.initialize()
    return user


def snapshot(root):
    return {file: file.read_bytes() for file in root.rglob("*") if file.is_file()}


@pytest.mark.parametrize(("kind", "reason"), [
    ("layout", "空目录初始化"), ("runtime", "configurationVersion"), ("journal", "空目录初始化"),
    ("renumbered", "required"),
])
def test_old_configuration_is_never_rewritten(installed, kind, reason, monkeypatch, capsys):
    # The synthetic frozen installation only has defaults. Reach the actual
    # configuration checks without requiring a native package gate or compiled UI.
    monkeypatch.setattr(lifecycle_gate, "_installed", lambda: False)
    monkeypatch.setattr(ui_assets, "ui_read_lock", nullcontext)
    monkeypatch.setattr(cli, "_start_with_assets", lambda *a, **kw: pytest.fail("incompatible profile accepted"))
    home = installed.home
    config = installed.config / "vastarmorai.json"
    marker = installed.config / "layout.json"
    if kind == "layout":
        raw = read_json(marker)
        raw["formats"]["configurationVersion"] = 6
        state.write_json(marker, raw)
    elif kind in {"runtime", "renumbered"}:
        raw = read_json(config)
        if kind == "runtime":
            raw["configurationVersion"] = 6
            # An old profile's pending imports must not be recovered by V7.
            state.write_json(state.data_dir(config) / "materials.import.json", {"legacy": True})
        else:
            raw.pop("embeddingServer")
        raw["materialsSync"]["hybrid"] = False
        state.write_json(config, raw)
    else:
        state.write_json(installed.config / "layout-pending.json", {"configurationVersion": 6, "ready": True})
    original = snapshot(home)
    for command in ("--Initialize", "--Start", "--Restart"):
        assert cli.main([command]) == 1
        assert reason in capsys.readouterr().err
        assert snapshot(home) == original
    if kind != "renumbered":
        with pytest.raises(ValueError, match=reason):
            installation.prepare_config(config, allow_repair=True)
    with pytest.raises(RuntimeError):
        maintenance_data.purge()
    assert snapshot(home) == original


def test_current_gui_repair_defers_refresh_and_registration(installed, monkeypatch):
    config = installed.config / "vastarmorai.json"
    raw = read_json(config)
    raw["embeddingServer"]["device"] = "unknown"
    state.write_json(config, raw)
    monkeypatch.setattr(installation, "__version__", NEXT_VERSION)
    original = snapshot(installed.home)
    with pytest.raises(ValueError, match="embeddingServer.device"):
        installation.initialize()
    installation.prepare_config(config, allow_repair=True)
    assert snapshot(installed.home) == original
    raw["embeddingServer"]["device"] = "cpu"
    state.write_json(config, raw)
    installation.prepare_config(config)
    assert read_json(installed.config / "layout.json")["applicationVersion"] == NEXT_VERSION


def test_upgrade_preserves_sessions_tasks_and_credentials(installed, monkeypatch):
    config = installed.config / "vastarmorai.json"
    data = state.data_dir(config)
    admin = data / "admin-auth.json"
    state.write_json(admin, {"algorithm": "pbkdf2-sha256", "iterations": 600000, "salt": "ad" * 16, "digest": "ef" * 32})
    usage = data / "analytics.sqlite3"
    UsageStore(usage)
    taskflow._initialize(usage)
    with session_archive.open_db(data / "sessions.sqlite3") as session, closing(sqlite3.connect(usage)) as db:
        session.execute("INSERT INTO archives(id,source,conv_id) VALUES ('id','origin','conv')")
        session.execute("INSERT INTO archive_payloads(archive_id,sha256,size,data) VALUES ('id','h',3,X'616263')")
        with db:
            db.execute("INSERT INTO webui_tasks(id,token_hash,started) VALUES ('id',X'AA',31)")
    original = admin.read_bytes()
    monkeypatch.setattr(installation, "__version__", NEXT_VERSION)
    assert installation.initialize() == config
    assert admin.read_bytes() == original
    with session_archive.open_db(data / "sessions.sqlite3") as session, closing(sqlite3.connect(usage)) as db:
        assert session.execute("SELECT data FROM archive_payloads").fetchone()["data"] == b"abc"
        assert db.execute("SELECT started FROM webui_tasks").fetchone() == (31,)


@pytest.mark.parametrize("change", [
    "ALTER TABLE webui_tasks DROP COLUMN run_id",
    "ALTER TABLE webui_task_run DROP COLUMN owner",
    "ALTER TABLE webui_task_run DROP COLUMN closed",
])
def test_task_database_requires_complete_ownership_schema(tmp_path, change):
    path = tmp_path / "analytics.sqlite3"
    taskflow.activate_run(path, "c" * 32)
    migration.validate_data(tmp_path, full=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute(change)
    with pytest.raises(ValueError, match="表结构"):
        migration.validate_data(tmp_path)


@pytest.mark.parametrize("name", [
    "sessions.sqlite3", "analytics.sqlite3", "sessions.sqlite3-wal", "analytics.sqlite3-shm",
    "analytics.sqlite3-journal", "admin-auth.json",
])
def test_foreign_data_aborts_before_refresh(installed, monkeypatch, name):
    config = installed.config / "vastarmorai.json"
    path = state.data_dir(config) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"foreign")
    original = snapshot(installed.home)
    monkeypatch.setattr(installation, "__version__", NEXT_VERSION)
    with pytest.raises(ValueError):
        installation.initialize()
    assert snapshot(installed.home) == original
