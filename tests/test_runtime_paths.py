"""A run may outlive the directory tree that was checked at startup."""

import json
import os
import signal
import stat
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from vastarmorai_service_manager import gateway, lifecycle_gate, state
from vastarmorai_service_manager.request_gate import Preparation, Writes
from vastarmorai_service_manager.supervisor import Supervisor, cleanup_runtime_files


@pytest.mark.parametrize("sequence", [(0, 1), (0, 0, 1), (0, 0, 0, 1), (0, 0, 0, 0), (0, 2), (0, 0, 2), (2,)])
def test_runtime_read_rechecks_only_retired_inodes(tmp_path, monkeypatch, sequence):
    target = tmp_path / "runtime.json"
    target.write_text('{"status":"running"}', encoding="utf-8")
    original = Path.lstat
    links = iter(sequence)

    def lookup(item):
        info = original(item)
        if item == target:
            return SimpleNamespace(st_mode=info.st_mode, st_nlink=next(links))
        return info

    monkeypatch.setattr(Path, "lstat", lookup)
    if sequence[-1] == 1:
        assert state.read_state(tmp_path) == {"status": "running"}
    else:
        with pytest.raises(ValueError, match="硬链接"):
            state.read_state(tmp_path)
    assert not list(links)


def test_runtime_read_rejects_retired_reparse_point_without_retry(tmp_path, monkeypatch):
    target = tmp_path / "runtime.json"
    target.write_text('{"status":"running"}', encoding="utf-8")
    original = Path.lstat
    lookups = 0

    def lookup(item):
        nonlocal lookups
        info = original(item)
        if item == target:
            lookups += 1
            if lookups == 1:
                return SimpleNamespace(st_mode=info.st_mode, st_nlink=0,
                                       st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return info

    monkeypatch.setattr(Path, "lstat", lookup)
    with pytest.raises(ValueError, match="链接或联接"):
        state.read_state(tmp_path)
    assert lookups == 1


@pytest.fixture
def running(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "user"))
    user = state.paths()
    manager = Supervisor(SimpleNamespace(
        path=state.default_config_path(), log_dir=user.state / "logs",
        raw=json.loads((state.application_root() / "vastarmorai.json").read_bytes()),
    ))
    manager.directory.mkdir(parents=True)
    outside = tmp_path / "outside" / manager.root.name / manager.run_id
    outside.mkdir(parents=True)
    link = tmp_path / "redirect"
    try:
        link.symlink_to(outside.parent.parent, target_is_directory=True)
    except OSError:
        if os.name == "nt":
            pytest.skip("Windows symlink creation requires privileges")
        raise

    def redirect():
        user.state.rename(tmp_path / "original")
        link.rename(user.state)

    return manager, outside, redirect


def test_unchanged_runtime_skips_writes_but_still_repairs_missing_or_changed_records(running, monkeypatch):
    manager, _, redirect = running
    writes = []
    original = state.write_state

    def count(root, data):
        original(root, data)
        writes.append(data["runId"])

    def checkpoint():
        manager.last_persist = 0
        manager.persist()

    monkeypatch.setattr(state, "write_state", count)
    manager.persist(force=True)
    checkpoint()
    checkpoint()
    assert len(writes) == 1
    manager.runtime["endpoints"]["gateway"] = "http://127.0.0.1:1"
    checkpoint()
    path = manager.root / "runtime.json"
    path.write_bytes(path.read_bytes() + b"corrupt")
    checkpoint()
    assert state.read_state(manager.root)["endpoints"] == manager.runtime["endpoints"]
    path.unlink()
    checkpoint()
    manager.persist(force=True)
    assert len(writes) == 5
    redirect()
    with pytest.raises(ValueError):
        checkpoint()


def test_runtime_cleanup_cannot_delete_files_across_redirect(running):
    manager, outside, redirect = running
    names = ("models.ini", "gateway.json", "gateway.stop", "mcp-routes.json",
             "vastarmorai-mcp-materials.config.json", "vastarmorai-mcp-materials.runtime.json")
    for name in names:
        (outside / name).write_bytes(b"untouched")
    redirect()
    with pytest.raises(ValueError):
        cleanup_runtime_files(manager.root, manager.runtime)
    assert all((outside / name).read_bytes() == b"untouched" for name in names)


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX directory replacement with open logs")
def test_supervisor_stops_on_redirect_without_retirement(running, monkeypatch, capsys):
    manager, outside, redirect = running
    sentinel = outside.parent / "runtime.json"
    sentinel.write_bytes(b"untouched")
    original = signal.getsignal(signal.SIGINT)

    def start():
        redirect()
        manager.persist(force=True)

    monkeypatch.setattr(manager, "start_services", start)
    monkeypatch.setattr(lifecycle_gate, "retire", lambda _: pytest.fail("unconfirmed retirement"))
    assert manager.run() == 1
    assert manager.runtime["status"] == "cleanup_failed"
    assert "无法安全清理" in capsys.readouterr().err
    assert signal.getsignal(signal.SIGINT) == original
    assert sentinel.read_bytes() == b"untouched"
    assert set(outside.parent.iterdir()) == {outside, sentinel}


@pytest.mark.parametrize("stage", ["request", "reply"])
def test_maintenance_cannot_acknowledge_redirected_request(running, monkeypatch, stage):
    manager, outside, redirect = running
    monkeypatch.setattr(lifecycle_gate, "maintenance_pending", lambda: True)
    command = {"runId": manager.run_id, "token": "a" * 32}
    for root in (manager.root, outside.parent):
        state.write_json(root / "maintenance-request.json", command)
    sentinel = outside / "gateway.ready"
    sentinel.write_bytes(b"untouched")
    preparation = Preparation(manager.directory, Writes(), manager.directory / sentinel.name)

    def verify(request):
        assert stage == "reply" and request == command
        redirect()
        return True

    if stage == "request":
        redirect()
    with pytest.raises(ValueError):
        preparation.poll(verify)
    assert not preparation.ready and preparation.approved is None
    assert sentinel.read_bytes() == b"untouched"


@pytest.mark.parametrize("stage", ["accept", "closed"])
def test_gateway_rechecks_stop_and_exit_paths(running, monkeypatch, stage):
    manager, outside, redirect = running
    monkeypatch.setattr(lifecycle_gate, "maintenance_pending", lambda: True)
    directory = manager.directory
    command = {"runId": manager.run_id, "token": "a" * 32}
    state.write_json(manager.root / "maintenance-request.json", command)
    state.write_json(outside / "gateway.stop", command)
    app = SimpleNamespace(state=SimpleNamespace(directory=directory, writes=Writes(), shutdown_complete=True))

    def until(ready):
        deadline = time.monotonic() + 5
        while not ready():
            assert time.monotonic() < deadline
            time.sleep(0.01)

    class Server:
        started = True
        should_exit = False

        def __init__(self, *_):
            pass

        def run(self):
            until(lambda: state.read_json(directory / "gateway.ready") is not None)
            if stage == "accept":
                redirect()
            else:
                state.write_json(directory / "gateway.stop", command)
            until(lambda: self.should_exit)
            if stage == "closed":
                assert state.read_json(directory / "gateway.accepted") == command
                redirect()

    monkeypatch.setattr(gateway.uvicorn, "Server", Server)
    with pytest.raises(ValueError):
        gateway.serve_gateway(app)
    assert list(outside.iterdir()) == [outside / "gateway.stop"]
    assert not (outside.parent / "launcher.lock").exists()
