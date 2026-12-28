"""Real format-three exports, private side files and interrupted offline replacement."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
import shutil
import subprocess
import sys
from threading import Event
import time
from types import SimpleNamespace

import pytest

from tests.test_materials_repository import DOC, KEY
from vastarmorai_mcp_materials import vector_store
from vastarmorai_mcp_runtime.paths import home_lease
from vastarmorai_service_manager import lifecycle_gate, processes, state
from vastarmorai_service_manager.materials_sync import (
    backup, import_backup, import_idle, knowledge_intake, ownership, preview_store, vector_cache,
)
from vastarmorai_service_manager.materials_sync.import_materials import (
    import_materials, inspect_import, recover_import_locked,
)
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.request_gate import Preparation, Writes


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "中文 用户"))
    monkeypatch.setattr(lifecycle_gate, "_catalog", lambda: tmp_path / "catalog")
    config = state.default_config_path()
    config.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).parents[1] / "vastarmorai.json", config)
    seed = tmp_path / "seed"
    (seed / KEY).parent.mkdir(parents=True)
    (seed / KEY).write_text(DOC, encoding="utf-8")
    source = Repository(tmp_path / "other" / "materials.sqlite3")
    source.initialize(seed)
    target = Repository(state.data_dir(config) / "materials.sqlite3")
    transfer = tmp_path / "官方 录入.sqlite3"
    backup.export_database(source.path, transfer)
    return config, target, transfer, seed


def _files(folder):
    return {p.name: (p.stat().st_ino, p.read_bytes()) for p in folder.iterdir() if p.is_file()}


def _original(profile):
    config, target, transfer, seed = profile
    target.initialize(seed)
    intake = knowledge_intake.Intake(target)
    with preview_store.connection(intake):
        pass
    return config, target, transfer


def test_empty_inspection_and_import(profile):
    config, target, transfer, _ = profile
    source = transfer.read_bytes()
    plan = inspect_import(config, transfer)
    assert not plan.exists and plan.run_id is None and not target.path.parent.exists()
    assert plan.transfer.complete and plan.transfer.versions == (1,)
    progress = []
    result = import_materials(plan, progress=progress.append)
    assert result.backup is None and progress
    assert target.head().uuid == result.uuid != plan.transfer.uuid
    assert target.head().active == result.active == 1
    assert not ownership.is_owned(target.path)
    assert ownership.registered(target.path, ownership.registration(target.path))
    assert transfer.read_bytes() == source
    assert sorted(p.name for p in target.path.parent.iterdir()) == ["materials.registration.json", "materials.sqlite3"]
    target.initialize(Path("unused"))
    assert KEY in target.snapshot().documents
    with pytest.raises(RuntimeError):
        import_materials(plan)


def deny_work_cleanup(monkeypatch, target):
    rmdir = Path.rmdir

    def deny(path):
        if path.parent == target.parent and path.name.startswith("materials-backup-"):
            assert not target.with_suffix(".import.json").exists() and not list(path.iterdir())
            raise PermissionError("simulated cleanup failure")
        return rmdir(path)

    monkeypatch.setattr(Path, "rmdir", deny)


@pytest.mark.parametrize("via_cli", [False, True])
def test_empty_import_cleanup_warning_preserves_commit(profile, monkeypatch, capsys, via_cli):
    from vastarmorai_service_manager import cli

    config, target, transfer, _ = profile
    plan = inspect_import(config, transfer)
    with monkeypatch.context() as patch:
        deny_work_cleanup(patch, target.path)
        if via_cli:
            assert cli.main(["--ImportMaterials", str(transfer)]) == 0
            warning, err = capsys.readouterr()
            assert not err and "导入完成" in warning and "已生效" in warning and "警告" in warning
        else:
            result = import_materials(plan)
            assert result.backup is None and result.uuid == target.head().uuid
            warning = result.cleanup_warning
    work, = target.path.parent.glob("materials-backup-*")
    assert str(work) in warning and "simulated cleanup failure" in warning and "手动" in warning
    assert not target.path.with_suffix(".import.json").exists()
    head = target.head()
    assert head.uuid == ownership.registration(target.path)["uuid"] != plan.transfer.uuid
    assert head.active == plan.transfer.active and KEY in target.snapshot().documents
    with state.LauncherLock(state.state_dir(config)):
        recover_import_locked(config)
    assert target.head() == head
    work.rmdir()


def test_confirm_replace_keeps_complete_backup(profile):
    config, target, transfer = _original(profile)
    original = target.head()
    cache = vector_store.cache_path(target.path)
    vector_cache._create(cache)
    files = _files(target.path.parent)
    vectors = _files(cache.parent)
    plan = inspect_import(config, transfer)
    with pytest.raises(FileExistsError):
        import_materials(plan)
    assert _files(target.path.parent) == files
    result = import_materials(plan, replace=True)
    assert _files(result.backup) == {**files, **{"cache-" + k: v for k, v in vectors.items()}}
    assert target.head().uuid == result.uuid != original.uuid
    assert not cache.exists() and not ownership.is_owned(target.path)
    assert not any(target.path.parent.glob("knowledge-intake-*"))
    assert Repository(result.backup / target.path.name).head() == original
    assert ownership.is_owned(result.backup / target.path.name)
    with pytest.raises(RuntimeError):
        import_materials(plan, replace=True)


def test_single_version_append_reexport(profile):
    config, target, transfer, _ = profile
    source = Repository(transfer.parent / "other" / "materials.sqlite3")
    version = source.stage(1, {})
    source.activate(version, 1)
    single = transfer.with_name("单版本.sqlite3")
    backup.export_database(source.path, single, version=version)
    plan = inspect_import(config, single)
    assert not plan.transfer.complete
    result = import_materials(plan)
    assert result.versions == (version,)
    single.unlink()
    later = target.stage(version, {})
    target.activate(later, version)
    target.initialize(Path("unused"))
    all_versions = transfer.with_name("重新导出.sqlite3")
    backup.export_database(target.path, all_versions)
    updated = inspect_import(config, all_versions)
    assert updated.transfer.complete and updated.transfer.versions == (version, later)
    again = import_materials(updated, replace=True)
    assert again.active == later and target.head().active == later


@pytest.mark.parametrize("stage", ["start", "copy", "switch"])
def test_cancel_keeps_old_library(profile, stage):
    config, target, transfer = _original(profile)
    files = _files(target.path.parent)
    plan = inspect_import(config, transfer)
    messages = []
    phase = {"start": 0, "copy": 2, "switch": 4}[stage]
    with pytest.raises(InterruptedError):
        import_materials(plan, replace=True, progress=messages.append, cancelled=lambda: len(messages) >= phase)
    assert sorted(p.name for p in target.path.parent.iterdir()) == sorted(files)
    assert files == _files(target.path.parent)


@pytest.mark.parametrize("kind", ["source", "same", "journal", "wal", "hardlink", "registration", "legacy"])
def test_preflight_fails_closed(profile, kind):
    config, target, transfer = _original(profile)
    if kind == "same":
        transfer = target.path
    elif kind == "hardlink":
        transfer.with_suffix(".alias").hardlink_to(transfer)
    elif kind in ("journal", "wal"):
        transfer.with_name(transfer.name + "-" + kind).write_bytes(b"pending")
    elif kind == "registration":
        target.path.with_suffix(".registration.json").unlink()
    elif kind == "legacy":
        target.path.with_suffix(".migration.json").write_text("{}")
    elif kind == "source":
        plan = inspect_import(config, transfer)
        transfer.write_bytes(b"changed")
    files = _files(target.path.parent)
    with pytest.raises((ValueError, RuntimeError)):
        if kind == "source":
            import_materials(plan, replace=True)
        else:
            inspect_import(config, transfer)
    assert files == _files(target.path.parent)


@pytest.mark.parametrize("blocked", ["paused", "failed", "draft", "queued", "running", "batch", "candidate",
                                    "operation", "staging", "task", "unfinished", "receipt", "preview"])
def test_blocked_private_work_is_never_discarded(profile, blocked):
    from vastarmorai_service_manager.materials_sync.schema import writer

    config, target, transfer = _original(profile)
    intake = knowledge_intake.Intake(target)
    if blocked == "candidate":
        target.stage(1, {})
    elif blocked == "task":
        target.start("upload", "update")
    elif blocked == "unfinished":
        target.start("sync", "update")
        with writer(target.path) as db:
            db.execute("UPDATE tasks SET status='failed'")
        with pytest.raises(RuntimeError, match="结束记录"):
            import_idle.busy(target.path, intake.uid)
    elif blocked in ("operation", "staging"):
        with writer(target.path) as db:
            db.execute("INSERT INTO review_operations VALUES ('id','owner','library','sheet',1,'r',1,'s',"
                       "?,0,'','{}')", ("failed" if blocked == "operation" else "staging",))
        with pytest.raises(RuntimeError, match="审核"):
            import_idle.busy(target.path, intake.uid)
    elif blocked == "receipt":
        with writer(target.path) as db:
            db.execute("INSERT OR REPLACE INTO maintenance VALUES('localKnowledgeReceipts',?)", ('{"x":1}',))
    elif blocked == "preview":
        intake.path.with_suffix(".preview.json").write_text("{}")
    elif blocked == "batch":
        with intake._db() as db:
            db.execute("INSERT INTO batches(id,owner,dataset,status,revision,total,updated) "
                       "VALUES('id','a','d','conflict','r',1,0)")
    else:
        with intake._db() as db:
            db.execute("INSERT INTO jobs(id,action,dataset,baseRevision,status,owner,updated,args) "
                       "VALUES('id','import','d','r',?,'a',0,'{}')", (blocked,))
    plan = inspect_import(config, transfer)
    files = _files(target.path.parent)
    with pytest.raises((RuntimeError, ValueError)):
        import_materials(plan, replace=True)
    assert sorted(p.name for p in target.path.parent.iterdir()) == sorted(files)
    assert files == _files(target.path.parent)


def _fail_after_move(monkeypatch, at):
    mover = import_backup._move
    count = 0

    def move(*args):
        nonlocal count
        mover(*args)
        count += 1
        if count == at:
            raise OSError("simulated failure")

    monkeypatch.setattr(import_backup, "_move", move)


@pytest.mark.parametrize("at", range(1, 7))
def test_every_move_can_be_undone(profile, monkeypatch, at):
    config, target, transfer = _original(profile)
    plan = inspect_import(config, transfer)
    files = _files(target.path.parent)
    _fail_after_move(monkeypatch, at)
    with pytest.raises(OSError, match="simulated"):
        import_materials(plan, replace=True)
    assert sorted(p.name for p in target.path.parent.iterdir()) == sorted(files)
    assert files == _files(target.path.parent)


def test_uncertain_rollback_blocks_reopening_until_repaired(profile, monkeypatch):
    config, target, transfer = _original(profile)
    plan = inspect_import(config, transfer)
    files = _files(target.path.parent)
    with monkeypatch.context() as patch:
        _fail_after_move(patch, 5)
        patch.setattr(import_backup, "recover", lambda _: (_ for _ in ()).throw(OSError()))
        with pytest.raises(RuntimeError, match="回滚"):
            import_materials(plan, replace=True)
    journal = target.path.with_suffix(".import.json")
    work, = target.path.parent.glob("materials-backup-*")
    assert journal.is_file()
    unknown = work / "unknown"
    unknown.write_bytes(b"mine")
    interrupted = _files(target.path.parent)
    with state.LauncherLock(state.state_dir(config)):
        with pytest.raises(RuntimeError, match="阻止启动"):
            recover_import_locked(config)
        assert unknown.read_bytes() == b"mine" and _files(target.path.parent) == interrupted
        unknown.unlink()
        recover_import_locked(config)
        recover_import_locked(config)
    assert not journal.exists() and not work.exists() and _files(target.path.parent) == files


@pytest.mark.parametrize("at", ["copy", "first", "last", "empty"])
def test_process_exit_before_commit_rolls_back_on_next_open(profile, at):
    config, target, transfer, _ = profile
    if at != "empty":
        _original(profile)
    original = _files(target.path.parent) if target.path.exists() else {}
    script = """
import os, sys
from pathlib import Path
from vastarmorai_service_manager.materials_sync import import_backup
from vastarmorai_service_manager.materials_sync.import_materials import inspect_import, import_materials
at = sys.argv[3]
def exit_after(action, *args):
    result = action(*args)
    os._exit(73)
old_move = import_backup._move
old_copy = import_backup._copy
if at == "copy":
    import_backup._copy = lambda *args: exit_after(old_copy, *args)
elif at == "first":
    import_backup._move = lambda *args: exit_after(old_move, *args)
else:
    import_backup._verify = lambda *args: os._exit(73)
plan = inspect_import(Path(sys.argv[1]), Path(sys.argv[2]))
import_materials(plan, replace=True)
"""
    process = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(config), str(transfer), at],
                             timeout=45, capture_output=True)
    assert process.returncode == 73, process.stderr
    with pytest.raises(RuntimeError, match="中断"):
        inspect_import(config, transfer)
    with state.LauncherLock(state.state_dir(config)):
        recover_import_locked(config)
    assert _files(target.path.parent) == original
    assert sorted(p.name for p in target.path.parent.iterdir()) == sorted(original)


def test_wait_only_for_original_run_and_durable_materials(profile):
    config, target, transfer = _original(profile)
    root = state.state_dir(config)
    run = "b" * 32
    directory = root / run
    directory.mkdir(parents=True)
    writes = Writes(run)
    writes.tasks["chat"] = time.monotonic()
    writes.active = 1
    manager = SimpleNamespace(directory=directory, root=root, run_id=run, commands=Queue(),
                              preparation=Preparation(directory, writes, root / "maintenance-response.json"),
                              config=SimpleNamespace(path=config))
    request = directory / import_idle.REQUEST
    waiting = Event()
    slot = "2026-12-01T15:00:00+08:00"
    target.start("daily", "scheduled", slot)
    with subprocess.Popen([sys.executable, "-I", "-B", "-c", "import sys; sys.stdin.read()"],
                          stdin=subprocess.PIPE) as process:
        live = dict(runId=run, status="running", configPath=str(config), processes={},
                    supervisor=processes.identity(process.pid, "supervisor"))
        state.write_state(root, live)
        plan = inspect_import(config, transfer)
        assert plan.run_id == run
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(import_materials, plan, replace=True,
                                     progress=lambda msg: waiting.set() if "等待" in msg else None)
            try:
                assert waiting.wait(10)
                with state.LauncherLock(root, timeout=0):
                    assert not state.stop_requested(root, run) and not request.exists()
                target.finish("daily", "success", {})
                limit = time.monotonic() + 10
                while not request.exists() and not future.done() and time.monotonic() < limit:
                    time.sleep(.05)
                assert request.exists()
                import_idle.poll_import_stop(manager)
                assert not state.stop_requested(root, run) and not writes.draining
                writes.active = 0
                import_idle.poll_import_stop(manager)
                assert state.stop_requested(root, run) and writes.draining and not writes.closed
            finally:
                state.finish_state(root, {**live, "status": "stopped"})
                process.stdin.close()
                process.wait(timeout=5)
            result = future.result(timeout=20)
    assert not request.exists() and result.active == 1
    assert ownership.registration(target.path)["lastSlot"] == slot
    assert Repository(result.backup / target.path.name).report("daily")["status"] == "success"


def test_frozen_shared_leases_and_late_maintenance(profile, tmp_path, monkeypatch):
    config, target, transfer = _original(profile)
    files = _files(target.path.parent)
    package = tmp_path / "package"
    package.mkdir()
    (package / "runtime.lock").touch()
    (package / "generation").write_text("f" * 32)
    (package / "version").write_text(lifecycle_gate.__version__)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", Path(__file__).parents[1], raising=False)
    monkeypatch.setattr(lifecycle_gate, "_staged", lambda: package)
    monkeypatch.setattr(lifecycle_gate, "_catalog", lambda: package / "catalog")
    plan = inspect_import(config, transfer)
    original = import_backup._verify

    def maintenance(path, uid):
        original(path, uid)
        if uid != plan.target_uuid:
            (package / "maintenance").touch()

    with lifecycle_gate.runtime_lease(), home_lease():
        monkeypatch.setattr(import_backup, "_verify", maintenance)
        with pytest.raises(RuntimeError, match="维护"):
            import_materials(plan, replace=True)
        assert (package / "catalog/launcher.lock").exists()
        assert files == _files(target.path.parent)
        (package / "maintenance").unlink()
        monkeypatch.setattr(import_backup, "_verify", original)
        assert import_materials(plan, replace=True).active == 1


def test_profile_lock_serializes_start_and_two_imports(profile):
    config, target, transfer = _original(profile)
    plan = inspect_import(config, transfer)
    started, release = Event(), Event()

    def checkpoint(message):
        if "同盘" in message:
            started.set()
            assert release.wait(10)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(import_materials, plan, replace=True, progress=checkpoint)
        assert started.wait(10)
        try:
            with pytest.raises(RuntimeError, match="启停"), state.LauncherLock(state.state_dir(config), timeout=0):
                pytest.fail("startup admitted during import")
            second = executor.submit(import_materials, plan, replace=True)
        finally:
            release.set()
        result = first.result(timeout=15)
        with pytest.raises(RuntimeError):
            second.result(timeout=15)
    assert target.head().uuid == result.uuid
    assert list(target.path.parent.glob("materials-backup-*")) == [result.backup]


def test_disk_budget_precedes_request_to_stop(profile, monkeypatch):
    config, target, transfer = _original(profile)
    plan = inspect_import(config, transfer)
    files = _files(target.path.parent)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    monkeypatch.setattr(import_idle, "wait", lambda *_: pytest.fail("stopped before checking space"))
    with pytest.raises(OSError, match="空间"):
        import_materials(plan, replace=True)
    assert files == _files(target.path.parent)


@pytest.mark.parametrize("change", ["run", "version"])
def test_confirmation_does_not_follow_an_intervening_start_or_publication(profile, change):
    config, target, transfer = _original(profile)
    plan = inspect_import(config, transfer)
    if change == "version":
        target.activate(target.stage(1, {}), 1)
    else:
        state.write_json(state.state_dir(config) / "last-run.json", {"runId": "c" * 32})
    files = _files(target.path.parent)
    with pytest.raises(RuntimeError, match="预检"):
        import_materials(plan, replace=True)
    assert _files(target.path.parent) == files


def test_unmapped_target_restriction_is_never_lost(profile):
    config, target, transfer = _original(profile)
    marker = ownership.registration(target.path)
    state.write_json(target.path.with_suffix(".registration.json"), {**marker, "knowledgeHolds": {"6" * 64: 1}})
    plan = inspect_import(config, transfer)
    files = _files(target.path.parent)
    with pytest.raises(ValueError, match="安全限制"):
        import_materials(plan, replace=True)
    assert files == _files(target.path.parent)


def test_unknown_recovery_record_blocks_all_start_paths(profile, monkeypatch):
    from vastarmorai_service_manager import cli, config as settings, installation, supervisor

    config, target, transfer = _original(profile)
    journal = target.path.with_suffix(".import.json")
    state.write_json(journal, {"format": "old", "target": str(transfer)})
    files = _files(target.path.parent)
    with pytest.raises(RuntimeError, match="阻止启动"):
        installation.initialize()
    launcher = settings.load_config(config, validate_files=False, validate_mcp_files=False)
    manager = supervisor.Supervisor(launcher)
    monkeypatch.setattr(manager, "start_services", lambda: pytest.fail("service must not start"))
    with pytest.raises(RuntimeError, match="阻止启动"):
        manager.run()
    monkeypatch.setattr(settings, "load_config", lambda *a, **k: launcher)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **k: pytest.fail("child must not start"))
    with pytest.raises(RuntimeError, match="阻止启动"):
        cli._start_with_assets(config, detach=True, restart=False)
    assert state.read_state(manager.root) is None and files == _files(target.path.parent)


def test_cancel_while_waiting_for_an_in_memory_write(profile):
    import os

    config, target, transfer = _original(profile)
    run = "a" * 32
    root = state.state_dir(config)
    directory = root / run
    directory.mkdir(parents=True)
    state.write_state(root, dict(runId=run, status="running", configPath=str(config), processes={},
                                 supervisor=processes.identity(os.getpid(), "supervisor")))
    plan = inspect_import(config, transfer)
    request = directory / import_idle.REQUEST
    cancel = Event()
    writes = Writes(run)
    writes.active = 1
    manager = SimpleNamespace(directory=directory, root=root, run_id=run, commands=Queue(),
                              preparation=Preparation(directory, writes, root / "maintenance-response.json"),
                              config=SimpleNamespace(path=config))
    original = _files(target.path.parent)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(import_materials, plan, replace=True, cancelled=cancel.is_set)
        try:
            limit = time.monotonic() + 10
            while not request.exists() and not future.done() and time.monotonic() < limit:
                time.sleep(.05)
            import_idle.poll_import_stop(manager)
            assert state.read_json(request)["waiting"]
        finally:
            cancel.set()
        with pytest.raises(InterruptedError):
            future.result(timeout=10)
    writes.active = 0
    import_idle.poll_import_stop(manager)
    assert not state.stop_requested(root, run) and not request.exists() and not writes.draining
    assert original == _files(target.path.parent)


def test_failure_to_flush_the_commit_restores_the_source(profile, monkeypatch):
    config, target, transfer = _original(profile)
    plan = inspect_import(config, transfer)
    files = _files(target.path.parent)
    journal = target.path.with_suffix(".import.json")
    sync = vector_cache._sync_parent
    interrupted = False

    def fail_once(path):
        nonlocal interrupted
        if path == journal and not journal.exists() and not interrupted:
            interrupted = True
            raise OSError("simulated flush error")
        return sync(path)

    monkeypatch.setattr(vector_cache, "_sync_parent", fail_once)
    with pytest.raises(OSError, match="flush error"):
        import_materials(plan, replace=True)
    assert interrupted and files == _files(target.path.parent)
    assert sorted(p.name for p in target.path.parent.iterdir()) == sorted(files)


def test_unattached_vectors_are_not_an_empty_profile(profile):
    config, target, transfer, _ = profile
    cache = vector_store.cache_path(target.path)
    vector_cache._create(cache)
    before = _files(cache.parent)
    with pytest.raises(ValueError, match="缓存"):
        inspect_import(config, transfer)
    assert not target.path.exists() and before == _files(cache.parent)
