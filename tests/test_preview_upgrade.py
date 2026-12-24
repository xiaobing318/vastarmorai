"""Offline checks for the private DEB rehearsal. These tests never launch a service."""
from __future__ import annotations

from contextlib import closing
import shutil
import sqlite3
import sys

import pytest

from tests import preview_upgrade as upgrade
from tests.test_knowledge_intake import queue
from vastarmorai_mcp_runtime.paths import home_lease
from vastarmorai_service_manager.materials_sync import preview_store


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux DEB rehearsal")


def _fixture(queue):
    revision = queue.repository.head().revision
    job = queue.create("owner", "Synthetic dataset", revision)
    queue.upload(job, "owner", "sample.txt", upgrade.DATA)
    return upgrade.Fixture(job, revision, "archive", "digest")


def test_restore_preserves_private_queue_and_new_data(queue, tmp_path):
    db = queue.repository.path
    home = db.parent
    protected = (db, queue.path)
    fixture = _fixture(queue)
    with home_lease(home, exclusive=True):
        assert upgrade._check_queue(db, fixture, upgrade.OLD, seed=True) == queue.path
        before = upgrade._backup(home, tmp_path / "before", protected)
        with pytest.raises(ValueError, match="schema"):
            upgrade._check_queue(db, fixture, upgrade.NEW)
        assert {"pending", "allowed", "denied", "retry"} <= preview_store.stats(queue, "").keys()
        assert upgrade._check_queue(db, fixture, upgrade.NEW) == queue.path
        with preview_store.connection(queue) as conn:
            record = ["frame", 1, "allowed", 0]
            conn.execute("INSERT INTO preview_reviews VALUES(?,?,?,?,?)", [*record, preview_store.fingerprint(record)])
        with preview_store.connection(queue) as conn:
            assert conn.execute("SELECT status FROM preview_reviews WHERE key='frame'").fetchone()[0] == "allowed"
        (home / "new").mkdir()
        (home / "new/session").write_bytes(b"after")
        after = upgrade._backup(home, tmp_path / "after", protected)
        upgrade._restore(home, before, after)
        assert upgrade._check_queue(db, fixture, upgrade.OLD) == queue.path
        assert (after.backup / "new/session").read_bytes() == b"after"
        assert not (home / "new").exists()
    queue.control(fixture.job, "owner", "resume")
    assert queue.load(queue.next_job(), 0)["data"] == upgrade.DATA


@pytest.mark.parametrize("failure", ["before", "after", "live", "inode"])
def test_refuse_changed_snapshot_or_data_before_any_restore(tmp_path, failure):
    home = tmp_path / "home"
    target = home / "registered"
    with home_lease(home, exclusive=True):
        target.write_bytes(b"old")
        before = upgrade._backup(home, tmp_path / "before", (target,))
        target.write_bytes(b"new")
        after = upgrade._backup(home, tmp_path / "after", (target,))
        if failure == "inode":
            shutil.copy2(target, tmp_path / "replacement").replace(target)
        elif failure == "live":
            (home / "unexpected").write_bytes(b"another writer")
        else:
            (tmp_path / failure / "registered").write_bytes(b"bad")
        original = upgrade._inventory(home)
        with pytest.raises(ValueError, match="replaced|changed|verification"):
            upgrade._restore(home, before, after)
        assert upgrade._inventory(home) == original


@pytest.mark.parametrize("kind", ["hard", "symbolic"])
def test_snapshot_rejects_links(tmp_path, kind):
    external = tmp_path / "outside"
    external.write_bytes(b"private")
    home = tmp_path / "home"
    with home_lease(home, exclusive=True):
        link = home / "link"
        if kind == "hard":
            link.hardlink_to(external)
        else:
            link.symlink_to(external)
        with pytest.raises(ValueError, match="link"):
            upgrade._backup(home, tmp_path / "before", ())
        assert not (tmp_path / "before").exists()
    assert external.read_bytes() == b"private"


def test_snapshot_refuses_active_home(tmp_path):
    home = tmp_path / "home"
    with home_lease(home), pytest.raises(RuntimeError, match="无法锁定应用目录"), home_lease(home, exclusive=True):
        pytest.fail("The offline rehearsal must not run until the last service has stopped")


def test_queue_integrity_check_detects_lost_data(queue):
    fixture = _fixture(queue)
    db = queue.repository.path
    upgrade._check_queue(db, fixture, upgrade.OLD, seed=True)
    with closing(sqlite3.connect(queue.path)) as conn, conn:
        conn.execute("UPDATE pieces SET data=x'00'")
    with pytest.raises(ValueError, match="uploaded data"):
        upgrade._check_queue(db, fixture, upgrade.OLD)


def test_private_migration_checks_ownership_before_creating_tables(queue, tmp_path):
    _fixture(queue)
    shutil.copy2(queue.path, tmp_path / "replacement").replace(queue.path)
    with pytest.raises(ValueError, match="导入队列与当前资料库不匹配"):
        preview_store.stats(queue, "")
    with closing(sqlite3.connect(queue.path.as_uri() + "?mode=ro", uri=True)) as conn:
        assert not conn.execute("SELECT name FROM sqlite_schema WHERE name LIKE 'preview_%'").fetchall()


def test_stack_cleanup_runs_on_interruption(tmp_path, monkeypatch):
    config = tmp_path / "home/config/vastarmorai.json"
    cleanups = []

    def command(cli, args, *other, **options):
        if "--Start" in args:
            raise KeyboardInterrupt()

    monkeypatch.setattr(upgrade.smoke, "command", command)
    monkeypatch.setattr(upgrade.smoke, "cleanup_stack", lambda path, tracked, stop: cleanups.append(path))
    with pytest.raises(KeyboardInterrupt):
        upgrade._exercise(tmp_path, tmp_path / "cli", {"VASTARMORAI_HOME": str(tmp_path / "home")},
                          {}, "temporary", upgrade.OLD)
    assert cleanups == [config]
