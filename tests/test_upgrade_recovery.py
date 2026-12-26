"""Exercise abandoned Linux rehearsals without running an application or a package."""

from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

import pytest

from scripts import temporary_workspace
from tests import preview_upgrade as upgrade, upgrade_recovery as recovery
from vastarmorai_service_manager import processes, state


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux DEB rehearsal")


def _arm(folder: Path, stage="old"):
    root = folder / recovery.PROFILE
    upgrade.materials_installed._prepare_profile(root, restart=False)
    config = root / "home/config/vastarmorai.json"
    config.write_text("{}", encoding="utf-8")
    bundle = folder / stage / "payload/usr/lib/vastarmorai" / upgrade.smoke.source_version(upgrade.smoke.PROJECT)
    (bundle / ".vastarmorai-test-gate").mkdir(parents=True)
    (bundle / ".vastarmorai-test-gate/runtime.lock").touch()
    binary = bundle / "vastarmorai-cli"
    shutil.copyfile(Path(sys.executable).resolve(), binary)
    binary.chmod(0o700)
    recovery.arm(root, bundle / "bin" / binary.name)
    return root, binary


def _mark_dead(folder: Path):
    marker = folder / ".vastarmorai-test"
    owner = state.read_json(marker)
    owner["process"]["createTime"] = 1
    state.write_json(marker, owner)


def _abandoned(parent: Path, stage="old"):
    folder = parent / ("preview-upgrade-" + uuid.uuid4().hex)
    folder.mkdir()
    state.write_json(folder / ".vastarmorai-test", {
        "id": uuid.uuid4().hex, "path": str(folder), "directory": temporary_workspace._directory_id(folder),
        "process": processes.identity(os.getpid()),
    })
    root, binary = _arm(folder, stage)
    _mark_dead(folder)
    return root, binary


@contextmanager
def _supervisor(root: Path, binary: Path, **overrides):
    config = root / "home/config/vastarmorai.json"
    directory = state.state_dir(config, base=root / "home/state")
    run = uuid.uuid4().hex
    done = root.parent.parent / "received.json"
    (root / "_supervisor").write_text("""
from pathlib import Path
import os, time
request = Path(os.environ['REQUEST'])
for _ in range(500):
    if request.is_file():
        Path(os.environ['DONE']).write_bytes(request.read_bytes())
        break
    time.sleep(0.02)
""", encoding="utf-8")
    env = {
        "PYTHONHOME": sys.base_prefix, "LD_LIBRARY_PATH": str(Path(sys.base_prefix) / "lib"),
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
        "HOME": str(root / "profile"), "VASTARMORAI_HOME": str(root / "home"),
        "REQUEST": str(directory / "stop-request.json"), "DONE": str(done), **overrides,
    }
    with subprocess.Popen([binary, "_supervisor", "--config", config, "--run-id", run], cwd=root, env=env) as child:
        try:
            runtime = {"runId": run, "supervisor": processes.identity(child.pid), "configPath": str(config)}
            state.write_state(directory, runtime)
            yield runtime, directory, child, done
        finally:
            if child.poll() is None:
                child.terminate()


@pytest.mark.parametrize("ready", [False, True])
def test_next_run_requests_only_the_orphaned_supervisor_to_stop(tmp_path, ready):
    root, binary = _abandoned(tmp_path, "new" if ready else "old")
    with _supervisor(root, binary) as (runtime, _, child, done):
        if ready:
            recovery.capture(root, runtime)
        with upgrade._workspace(tmp_path):
            assert child.wait(timeout=1) == 0
            assert state.read_json(done) == {"runId": runtime["runId"]}
            assert not root.parent.exists()
    assert list(tmp_path.iterdir()) == [done]


@pytest.mark.parametrize("change", ["runId", "birth", "executable", "profile", "lock", "HOME", "VASTARMORAI_HOME"])
def test_foreign_or_replaced_runtime_is_never_stopped(tmp_path, change):
    root, binary = _abandoned(tmp_path)
    overrides = {change: str(tmp_path)} if change.isupper() else {}
    with _supervisor(root, binary, **overrides) as (runtime, directory, child, done):
        if change == "runId":
            state.write_state(directory, dict(runtime, runId=uuid.uuid4().hex))
        elif change == "birth":
            state.write_state(directory, dict(runtime, supervisor=dict(runtime["supervisor"], createTime=1)))
        elif change == "executable":
            binary.rename(binary.with_suffix(".old"))
            binary.touch()
        elif change == "profile":
            (root / "profile").rename(root / "old-profile")
            (root / "profile").mkdir()
        elif change == "lock":
            lock = root / "home/.home.lock"
            lock.rename(lock.with_suffix(".old"))
            lock.touch()
        with pytest.raises(RuntimeError), upgrade._workspace(tmp_path):
            pytest.fail("Unverified service was ignored")
        assert child.poll() is None and not done.exists()
        assert not (directory / "stop-request.json").exists() and root.exists()


def test_another_run_in_the_same_profile_cannot_replace_the_recorded_run(tmp_path):
    root, binary = _abandoned(tmp_path)
    with _supervisor(root, binary) as (runtime, _, _, _):
        recovery.capture(root, runtime)
    with _supervisor(root, binary) as (_, directory, child, _):
        with pytest.raises(RuntimeError, match="run ID"):
            recovery.capture(root, None)
        with pytest.raises(RuntimeError, match="run ID"), upgrade._workspace(tmp_path):
            pytest.fail("The new run was mistaken for the original supervisor")
        assert child.poll() is None and not (directory / "stop-request.json").exists()


def test_unknown_workspace_never_triggers_recovery(tmp_path):
    root, binary = _abandoned(tmp_path)
    marker = root.parent / ".vastarmorai-test"
    state.write_json(marker, dict(state.read_json(marker), directory=[0, 0]))
    with _supervisor(root, binary) as (_, directory, child, _):
        with upgrade._workspace(tmp_path):
            assert child.poll() is None and not (directory / "stop-request.json").exists()
        assert marker.exists()


@pytest.mark.parametrize("name", [".home.lock", "launcher.lock", "runtime.lock"])
def test_original_lock_contention_prevents_rename_on_exit_and_retry(tmp_path, name):
    import fcntl

    with ExitStack() as held:
        with pytest.raises(RuntimeError), upgrade._workspace(tmp_path) as folder:
            _arm(folder)
            lock, = folder.rglob(name)
            stream = held.enter_context(lock.open("rb"))
            fcntl.flock(stream, fcntl.LOCK_SH)
        assert lock.exists()
        _mark_dead(folder)
        with pytest.raises(RuntimeError), upgrade._workspace(tmp_path):
            pytest.fail("A new rehearsal started with the old lock held")
        assert os.path.samestat(lock.stat(), os.fstat(stream.fileno()))
    with upgrade._workspace(tmp_path):
        assert not folder.exists()
    assert not list(tmp_path.iterdir())


def test_rename_failure_keeps_original_lock_and_marker(tmp_path, monkeypatch):
    import fcntl

    monkeypatch.setattr(temporary_workspace, "_in_use", lambda *args, **kwargs: False)

    def locked(path, destination):
        assert path == folder and destination.parent == path.parent
        with (root / "home/.home.lock").open("rb") as stream, pytest.raises(BlockingIOError):
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        raise PermissionError("rename refused")

    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="rename refused"):
        with upgrade._workspace(tmp_path) as folder:
            root, _ = _arm(folder)
            patch.setattr(Path, "rename", locked)
    assert (folder / ".vastarmorai-test").is_file() and (root / "home/.home.lock").is_file()


def test_recovery_of_partial_claim_checks_its_lock_without_reusing_the_old_path(tmp_path, monkeypatch):
    import fcntl

    monkeypatch.setattr(temporary_workspace, "_in_use", lambda *args, **kwargs: False)

    def interrupt(path):
        (path / ".vastarmorai-test").unlink()
        raise PermissionError("interrupted deletion")

    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="interrupted deletion"):
        with upgrade._workspace(tmp_path) as folder:
            _arm(folder)
            patch.setattr(shutil, "rmtree", interrupt)
    proof, = tmp_path.glob(".reclaim-*.json")
    owner = state.read_json(proof)
    owner["process"]["createTime"] = owner["claimant"]["createTime"] = 1
    state.write_json(proof, owner)
    claimed = proof.with_suffix("")
    folder.mkdir()
    (folder / "preserve").touch()
    with (claimed / recovery.PROFILE / "home/.home.lock").open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        with pytest.raises(RuntimeError), upgrade._workspace(tmp_path):
            pytest.fail("The renamed workspace is still in use")
        assert proof.is_file() and claimed.is_dir()
    with upgrade._workspace(tmp_path):
        assert not proof.exists() and not claimed.exists()
    assert (folder / "preserve").is_file()
