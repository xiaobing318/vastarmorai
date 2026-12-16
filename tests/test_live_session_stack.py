"""Exercise the private browser-test harness without requiring a browser."""
from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from vastarmorai_service_manager import state


@pytest.fixture
def stack(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    return runpy.run_path(str(Path(__file__).with_name("run-live-session-stack.py")))


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("failure", [None, TimeoutError, KeyboardInterrupt, FileExistsError])
def test_stack_retires_its_exact_run_and_cleans_ready_file(stack, tmp_path, monkeypatch, failure, frozen):
    ready = tmp_path / "ready.json"
    executable = None
    if frozen:
        bundle = tmp_path / "测试安装"
        (bundle / "_internal").mkdir(parents=True)
        (bundle / "defaults").mkdir()
        suffix = ".exe" if os.name == "nt" else ""
        for role in ("cli", "gui", "maintenance"):
            (bundle / f"vastarmorai-{role}{suffix}").touch()
        executable = bundle / f"vastarmorai-cli{suffix}"
    home = tmp_path / "home"
    config = home / "config/vastarmorai.json"
    directory = state.state_dir(config, base=home / "state")
    runtime = {"runId": "f" * 32, "configPath": str(config), "status": "running"}
    seen = []
    if failure is FileExistsError:
        ready.write_text("operator file", encoding="utf-8")

    def launcher(argv, **kwargs):
        assert kwargs["env"]["VASTARMORAI_HOME"] == str(home)
        if frozen:
            assert argv[0] == str(tmp_path / executable.name)
            for key, name in (("LOCALAPPDATA", "Local"), ("APPDATA", "Roaming")):
                folder = Path(kwargs["env"][key])
                assert folder == tmp_path / "user/AppData" / name and folder.is_dir()
            for area in ("CONFIG", "DATA", "STATE", "CACHE"):
                assert kwargs["env"][f"XDG_{area}_HOME"] == str(tmp_path / "user" / area.lower())
        action = argv[1 if frozen else 4:]
        seen.append(action)
        if action == ["--Initialize"]:
            config.parent.mkdir(parents=True)
            config.write_bytes((stack["PROJECT"] / "vastarmorai.json").read_bytes())
        elif action == ["--Start", "--Detach"]:
            assert json.loads(config.read_bytes())["llamaServer"]["modelsPreset"] == "./models.ini"
            assert config.with_name("models.ini").is_file()
            state.write_state(directory, runtime)
        elif action == ["--Stop", "--RunId", runtime["runId"]]:
            (directory / "runtime.json").unlink()
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(runtime))

    def driver(command, env, timeout):
        assert env["VASTARMORAI_HOME"] == str(home)
        assert Path(env["QA_ARCHIVE_DB"]) == state.io_directory(home / "data" / directory.name / "sessions.sqlite3")
        assert json.loads(ready.read_bytes())["runId"] == runtime["runId"]
        if failure:
            raise failure()
        return 0

    run = stack["run"]
    namespace = run.__globals__
    monkeypatch.setitem(namespace, "build_fake_llama", lambda root, source: None)
    monkeypatch.setitem(namespace, "run_driver", driver)
    monkeypatch.setattr(subprocess, "run", launcher)
    if failure:
        with pytest.raises(failure):
            run(tmp_path, ["driver"], ready, None, 5, executable)
    else:
        assert run(tmp_path, ["driver"], ready, None, 5, executable) == 0
    assert seen == [
        ["--Initialize"], ["--Start", "--Detach"], ["--Status", "--Json"], ["--Stop", "--RunId", runtime["runId"]],
    ]
    assert state.read_state(directory) is None
    if failure is FileExistsError:
        assert ready.read_text(encoding="utf-8") == "operator file"
    else:
        assert not ready.exists()


def test_driver_timeout_cleans_up_before_returning(stack, tmp_path):
    environment = dict(os.environ, TMPDIR=str(tmp_path), TEMP=str(tmp_path), TMP=str(tmp_path))
    with pytest.raises(subprocess.TimeoutExpired):
        stack["run_driver"]([sys.executable, "-IB", "-c", "import time; time.sleep(30)"], environment, .2)
