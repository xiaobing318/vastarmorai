"""Recovery boundaries for the sampler and gateway sharing analytics.sqlite3."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import sqlite3
import threading

import pytest

from vastarmorai_service_manager import analytics, migration, taskflow


def _existing(path, other):
    if other == "tasks":
        taskflow._initialize(path)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("INSERT INTO webui_tasks(id,token_hash,started) VALUES('saved',X'AB',42)")
    else:
        analytics.UsageStore(path, "Asia/Shanghai").begin(42, 40)


@pytest.mark.parametrize(("initializer", "operation", "object_name"), [
    (analytics.UsageStore, sqlite3.SQLITE_CREATE_TABLE, "usage_cursor"),
    (analytics.UsageStore, sqlite3.SQLITE_INSERT, "usage_config"),
    (analytics.UsageStore, sqlite3.SQLITE_TRANSACTION, "COMMIT"),
    (taskflow._initialize, sqlite3.SQLITE_CREATE_TABLE, "webui_task_maintenance"),
    (taskflow._initialize, sqlite3.SQLITE_CREATE_INDEX, "webui_task_abandoned"),
    (taskflow._initialize, sqlite3.SQLITE_TRANSACTION, "COMMIT"),
])
@pytest.mark.parametrize("existing", [False, True])
def test_interruption_rolls_back_a_whole_group_and_next_start_can_retry(
        tmp_path, monkeypatch, initializer, operation, object_name, existing):
    path = tmp_path / "analytics.sqlite3"
    other = "tasks" if initializer is analytics.UsageStore else "usage"
    if existing:
        _existing(path, other)
    connect = sqlite3.connect

    def interrupted(*args, **kwargs):
        db = connect(*args, **kwargs)
        if args[0] != ":memory:":
            db.set_authorizer(lambda op, name, *_: sqlite3.SQLITE_DENY if (op, name) == (operation, object_name)
                              else sqlite3.SQLITE_OK)
        return db

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", interrupted)
        with pytest.raises(sqlite3.DatabaseError):
            initializer(path)

    expected = (migration.TASKS if other == "tasks" else migration._baseline(False)) if existing else {}
    with closing(connect(path)) as db:
        assert migration._columns(db) == expected
    migration.validate_data(tmp_path, full=True)
    initializer(path)
    migration.validate_data(tmp_path, full=True)
    with closing(connect(path)) as db:
        if initializer is analytics.UsageStore:
            assert db.execute("SELECT count(*) FROM usage_config").fetchone() == (1,)
        if existing and other == "tasks":
            assert db.execute("SELECT id,started FROM webui_tasks").fetchall() == [("saved", 42)]
        elif existing:
            assert db.execute("SELECT timezone,managed_since FROM usage_config").fetchall() == [("Asia/Shanghai", 40)]


@pytest.mark.parametrize("sql", [
    "PRAGMA application_id=123",
    "PRAGMA user_version=2",
    "CREATE TABLE unrelated(name)",
    "CREATE VIEW anything AS SELECT 1",
    "CREATE TABLE unrelated(name); DROP TABLE unrelated",
    "CREATE TABLE usage_config(id)",
])
def test_recovery_rejects_foreign_or_used_analytics_database(tmp_path, sql):
    path = tmp_path / "analytics.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(sql)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        migration.validate_data(tmp_path, full=True)
    assert path.read_bytes() == before
    for initialize in (analytics.UsageStore, taskflow._initialize):
        with pytest.raises(sqlite3.DatabaseError):
            initialize(path)
        assert path.read_bytes() == before


def test_empty_analytics_recovery_does_not_relax_archive_validation(tmp_path):
    (tmp_path / "sessions.sqlite3").touch()
    with pytest.raises(ValueError):
        migration.validate_data(tmp_path)


def test_first_open_can_resume_after_legacy_wal_setup(tmp_path):
    path = tmp_path / "analytics.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        db.executescript("BEGIN IMMEDIATE; CREATE TABLE usage_config(id); ROLLBACK;")
        assert db.execute("PRAGMA page_count").fetchone() == (1,)
    migration.validate_data(tmp_path, full=True)
    analytics.UsageStore(path)
    migration.validate_data(tmp_path, full=True)


def test_sampler_and_gateway_can_initialize_together(tmp_path):
    path = tmp_path / "analytics.sqlite3"
    first_open = threading.Barrier(2, timeout=5)

    def start(initializer):
        first_open.wait()
        initializer(path)

    with ThreadPoolExecutor(max_workers=2) as workers:
        list(workers.map(start, (analytics.UsageStore, taskflow._initialize)))
    migration.validate_data(tmp_path, full=True)
    with closing(sqlite3.connect(path)) as db:
        assert migration._columns(db) == migration.TASKS | migration._baseline(False)
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
