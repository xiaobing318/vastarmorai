"""Offline checks for the private DEB rehearsal. These tests never launch a service."""
from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys

import pytest

from tests import preview_upgrade as upgrade
from tests.fixtures.manual_uploads import queue
from tests.fixtures.manual_store import repo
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
        assert upgrade._check_queue(db, fixture, seed=True, preview_ready=False) == queue.path
        before = upgrade._backup(home, tmp_path / "before", protected)
        with pytest.raises(ValueError, match="schema"):
            upgrade._check_queue(db, fixture)
        assert {"pending", "allowed", "denied", "retry"} <= preview_store.stats(queue, "").keys()
        assert upgrade._check_queue(db, fixture) == queue.path
        with preview_store.connection(queue) as conn:
            record = ["frame", 1, "allowed", 0]
            conn.execute("INSERT INTO preview_reviews VALUES(?,?,?,?,?)", [*record, preview_store.fingerprint(record)])
        with preview_store.connection(queue) as conn:
            assert conn.execute("SELECT status FROM preview_reviews WHERE key='frame'").fetchone()[0] == "allowed"
        (home / "new").mkdir()
        (home / "new/session").write_bytes(b"after")
        after = upgrade._backup(home, tmp_path / "after", protected)
        upgrade._restore(home, before, after)
        assert upgrade._check_queue(db, fixture, preview_ready=False) == queue.path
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
    upgrade._check_queue(db, fixture, seed=True, preview_ready=False)
    with closing(sqlite3.connect(queue.path)) as conn, conn:
        conn.execute("UPDATE pieces SET data=x'00'")
    with pytest.raises(ValueError, match="uploaded data"):
        upgrade._check_queue(db, fixture, preview_ready=False)


def test_private_migration_checks_ownership_before_creating_tables(queue, tmp_path):
    _fixture(queue)
    shutil.copy2(queue.path, tmp_path / "replacement").replace(queue.path)
    with pytest.raises(ValueError, match="导入队列与当前资料库不匹配"):
        preview_store.stats(queue, "")
    with closing(sqlite3.connect(queue.path.as_uri() + "?mode=ro", uri=True)) as conn:
        assert not conn.execute("SELECT name FROM sqlite_schema WHERE name LIKE 'preview_%'").fetchall()


def test_stack_cleanup_runs_on_interruption(tmp_path, monkeypatch):
    config = tmp_path / "home/config/vastarmorai.json"
    config.parent.mkdir(parents=True)
    raw = {"gateway": {"port": 1}, "admin": {"port": 2}, "llamaServer": {"preferredPort": 3}, "mcpServers": []}
    config.write_text(json.dumps(raw), encoding="utf-8")
    cleanups = []

    def command(cli, args, *other, **options):
        if "--Initialize" in args:
            return str(config)
        if "--Start" in args:
            raise KeyboardInterrupt()

    monkeypatch.setattr(upgrade.smoke, "command", command)
    monkeypatch.setattr(upgrade.materials_installed, "_loopback_ports", lambda ports: None)
    monkeypatch.setattr(upgrade.upgrade_recovery, "arm", lambda *args: None)
    monkeypatch.setattr(upgrade.smoke, "cleanup_stack", lambda path, tracked, stop: cleanups.append(path))
    with pytest.raises(KeyboardInterrupt):
        upgrade._exercise(tmp_path, tmp_path / "cli", {"VASTARMORAI_HOME": str(tmp_path / "home")},
                          raw, "temporary")
    assert cleanups == [config]


def test_current_rejection_survives_rollback_and_reopen(repo):
    key, digest = upgrade._rejected_image(repo)
    repo.initialize(repo.path.parent / "missing")
    upgrade._check_rejection(repo, key, digest)
    assert preview_store.stats(upgrade.knowledge_intake.Intake(repo), "")["denied"] == 2


def test_start_failure_restores_only_the_fake_server_and_cleans_up(tmp_path, monkeypatch):
    executable = tmp_path / "llama.cpp-bin/bin/llama-server"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"fake")
    cleanups = []

    def interrupt(*args, **kwargs):
        assert not executable.exists()
        raise KeyboardInterrupt()

    monkeypatch.setattr(upgrade.subprocess, "run", interrupt)
    monkeypatch.setattr(upgrade.upgrade_recovery, "arm", lambda *args: None)
    monkeypatch.setattr(upgrade.smoke, "cleanup_stack", lambda path, tracked, stop: cleanups.append(path))
    with pytest.raises(KeyboardInterrupt):
        upgrade._failed_start(tmp_path, tmp_path / "cli", {"VASTARMORAI_HOME": str(tmp_path / "home")})
    assert executable.read_bytes() == b"fake"
    assert cleanups == [tmp_path / "home/config/vastarmorai.json"]


def test_rehearsal_probes_private_profile_and_drops_external_settings(tmp_path, monkeypatch):
    external = tmp_path / "outside"
    monkeypatch.setenv("VASTARMORAI_HOME", str(external))
    monkeypatch.setenv("_VASTARMORAI_HOME_HANDOFF", str(external))
    monkeypatch.setenv("LLAMA_API_KEY", "external")
    monkeypatch.setenv("https_proxy", "external")

    def probe(root, old, new, base, version, env, identity):
        assert {"_VASTARMORAI_HOME_HANDOFF", "LLAMA_API_KEY", "https_proxy"}.isdisjoint(env)
        assert upgrade.materials_installed._check_profile(root, env, identity, probe=True) == (
            root / "home/config/vastarmorai.json"
        )
        assert Path.home() == root / "profile"
        assert Path(os.environ["VASTARMORAI_HOME"]) == root / "home"
        raise InterruptedError("before CLI")

    monkeypatch.setattr(upgrade, "_round_trip", probe)
    with upgrade._workspace(tmp_path) as work:
        with pytest.raises(InterruptedError, match="before CLI"):
            upgrade._rehearse(work / "升级 演练", tmp_path / "before", tmp_path / "after", "base", "target")
    assert not work.exists() and not external.exists()
    assert os.environ["VASTARMORAI_HOME"] == os.environ["_VASTARMORAI_HOME_HANDOFF"] == str(external)


def test_rehearsal_reports_deferred_cleanup_after_workspace_rename(tmp_path, monkeypatch):
    def unavailable(path):
        raise OSError("busy")

    monkeypatch.setattr(shutil, "rmtree", unavailable)
    with pytest.raises(RuntimeError, match="cleanup failed"), upgrade._workspace(tmp_path) as work:
        (work / "private.deb").write_bytes(b"fixture")
    assert not work.exists()
    assert len(list(tmp_path.glob(".reclaim-preview-upgrade-*/private.deb"))) == 1
