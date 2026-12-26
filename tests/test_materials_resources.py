"""The installed workload must report only the sampled instance, even on an interrupted run."""

import json
import os
import threading

import pytest

from tests import materials_resources as resources
from tests.test_materials_repository import root, store
from vastarmorai_service_manager import processes


def test_peak_belongs_to_verified_process_only(tmp_path):
    owner = processes.identity(os.getpid())
    sample = resources.Peaks()
    directory = tmp_path / str(owner["pid"])
    directory.mkdir()
    (directory / "vram_1").write_text("128")
    sample.sample(owner, tmp_path)
    (directory / "vram_1").write_text("12")
    (directory / "vram_2").write_text("42")
    sample.sample(owner, tmp_path)
    assert sample.samples == 2 and sample.rss > 0 and sample.vram == {"1": 128, "2": 42}
    (directory / "vram_1").write_text("500")
    sample.sample(dict(owner, createTime=0), tmp_path)
    assert sample.skipped == 1 and sample.vram["1"] == 128


def test_resource_monitor_releases_thread_on_exception(capsys):
    with pytest.raises(InterruptedError):
        with resources.monitor({"supervisor": processes.identity(os.getpid()), "runId": "isolated"}, 60):
            raise InterruptedError
    assert json.loads(capsys.readouterr().out)["run"] == "isolated"
    assert all(t.name != "materials-resources" for t in threading.enumerate())


def test_stopped_report_ignores_other_runs_and_partial_work(store, tmp_path):
    for name in ("previous", "new"):
        path = tmp_path / name / "supervisor.log"
        path.parent.mkdir()
        path.write_text(
            "materials-vision dispatch monotonic_ns=10 purpose=verify wave=1 request=4 slot=1\n"
            "materials-vision complete monotonic_ns=2000010 purpose=verify wave=1 request=4 slot=1\n"
            "materials-vision dispatch monotonic_ns=3000000 purpose=verify wave=2 request=5 slot=1\n"
            "materials-vision cancel monotonic_ns=4000000 purpose=verify wave=2 request=5 slot=1\n"
        )
    stats = resources.audit(store.path, tmp_path, "new")
    assert stats["vision"]["verify"] == dict(dispatch=2, complete=1, cancel=1, completedMs=2)
    store.start("live", "update")
    with pytest.raises(AssertionError):
        resources.audit(store.path, tmp_path, "new")
    store.finish("live", "interrupted", {})
    store.stage(1, {})
    with pytest.raises(AssertionError, match="候选"):
        resources.audit(store.path, tmp_path, "new")


@pytest.mark.skipif(os.name != "posix", reason="Linux package workload")
@pytest.mark.parametrize("event", ["finished", "lost", "other_run", "reused_pid", "moved_root"])
def test_runner_death_requests_only_the_captured_run(tmp_path, event):
    import subprocess
    import sys
    from scripts.temporary_workspace import profile_environment
    from tests import materials_watch
    from vastarmorai_service_manager import state

    root = tmp_path / "隔离 运行"
    home = root / "home"
    config = home / "config/vastarmorai.json"
    directory = state.state_dir(config, base=home / "state")
    directory.mkdir(parents=True)
    (root / "profile").mkdir()
    env = dict(profile_environment(root), VASTARMORAI_HOME=str(home))
    runtime = {"runId": "a" * 32, "supervisor": processes.identity(os.getpid()), "configPath": str(config)}
    state.write_state(directory, runtime)
    if event == "finished":
        with materials_watch.watching(root, env, runtime):
            pass
    else:
        captured = dict(runtime, directories=[materials_watch._identity(p) for p in (root, home, directory)])
        if event == "other_run":
            captured["runId"] = "b" * 32
        elif event == "reused_pid":
            captured["supervisor"]["createTime"] -= 60
        elif event == "moved_root":
            captured["directories"][0][1] += 1
        # EOF without a completion record is what the watcher receives on SIGKILL.
        subprocess.run([sys.executable, "-I", "-B", materials_watch.__file__], cwd=root, env=env, check=True,
                       input=json.dumps(captured).encode() + b"\n", timeout=15)
    assert bool(state.stop_request(directory, runtime["runId"])) == (event == "lost")


@pytest.mark.skipif(not os.path.exists("/proc/self/status"), reason="Linux package workload")
@pytest.mark.parametrize("mismatch", ["", "home", "run", "pid", "folder", "role"])
def test_reclaim_requires_independent_live_launcher_identity(tmp_path, monkeypatch, mismatch):
    import time
    from tests import materials_watch as watch, frozen_smoke
    from vastarmorai_service_manager import state

    root = tmp_path / "隔离 服务"
    home = root / "home"
    config = home / "config/vastarmorai.json"
    config.parent.mkdir(parents=True)
    config.write_text("{}")
    directory = state.state_dir(config, base=home / "state")
    directory.mkdir(parents=True)
    runtime = {"runId": "b" * 32, "configPath": str(config), "supervisor": processes.identity(os.getpid())}
    created = time.time()
    if mismatch == "pid":
        runtime["supervisor"]["createTime"] -= 60
    state.write_state(directory, runtime)
    run = "a" * 32 if mismatch == "run" else runtime["runId"]
    role = "_gateway" if mismatch == "role" else "_supervisor"
    monkeypatch.setattr(watch.psutil.Process, "cmdline", lambda self: [
        runtime["supervisor"]["executablePath"], role, "--config", str(config), "--run-id", run,
    ])
    monkeypatch.setattr(watch.psutil.Process, "environ", lambda self: {
        "HOME": str((tmp_path if mismatch == "home" else root) / "profile")
    })
    stopped = []
    monkeypatch.setattr(frozen_smoke, "require_stopped", lambda runs, timeout: stopped.extend(runs))
    owner = dict(path=str(root if mismatch == "folder" else tmp_path),
                 created=min(created, runtime["supervisor"]["createTime"]))
    if mismatch in ("home", "run", "role"):
        with pytest.raises(RuntimeError, match="归属"):
            watch.recover(tmp_path, owner)
    else:
        watch.recover(tmp_path, owner)
    assert bool(state.stop_request(directory, run)) == (not mismatch)
    assert stopped == ([] if mismatch else [runtime])
