"""Exercise each native developer entry using the same public contract."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
ENTRY = "vastarmorai-dev.ps1" if WINDOWS else "vastarmorai-dev.sh"


def command(root: Path, *args: str) -> list[str]:
    shell = (["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File"]
             if WINDOWS else ["bash"])
    return [*shell, str(root / ENTRY), *args]


@pytest.fixture
def cold(tmp_path: Path) -> Path:
    checkout = tmp_path / "独立 checkout"
    (checkout / "scripts").mkdir(parents=True)
    for name in [ENTRY, "scripts/dev-options.txt"]:
        shutil.copyfile(ROOT / name, checkout / name)
    return checkout


@pytest.mark.parametrize("args", [
    ("--Help", "--Status"), ("--Status", "--Status"), ("--Action", "Start"), ("start", "--detach"),
    ("--Setup", "--Check"), ("--RecreateVenv",), ("--Start", "--Json"), ("--Test", "--SkipBrowser"),
    ("--Build", "--SkipSync", "--BuildConfig", "config"), ("--Setup", "--RuntimeConfig", "one"),
    ("--Stop", "--InstallDir", "pkg", "--RuntimeConfig", "path"), ("--Status", "--InstallDir"),
    ("--Build", "--Replace", "--Replace"), ("--Setup", "--BuildConfig", "--Check"),
    ("--BuildUi", "--"), ("--BuildUi", "--Skip"), ("--setup",), ("--BuildConfig=other", "--Setup"),
    ("--Build", "--RuntimeConfig", "config"), ("--VerifyPackage", "--Package", "file"),
    ("--VerifyArchive", "--Archive", "file"), ("--Deploy", "--Archive", "file", "--Sha256", "x"),
    ("--Setup", "--BuildConfig", "  "), ("--Logs", "--Lines", "--Role", "launcher"),
])
def test_invalid_developer_input_precedes_side_effects(cold: Path, args: tuple[str, ...]) -> None:
    before = sorted(cold.rglob("*"))
    result = subprocess.run(command(cold, *args), cwd=cold.parent, capture_output=True, timeout=30)
    assert result.returncode == 2, result
    assert sorted(cold.rglob("*")) == before


def test_root_zero_arguments_means_help_without_python(cold: Path) -> None:
    default, explicit = [subprocess.check_output(command(cold, *args), cwd=cold.parent, timeout=30)
                         for args in ([], ["--Help"])]
    assert default == explicit
    assert all(op in default for op in (b"--Setup", b"--BuildUi", b"--VerifyPackage", b"--Start"))
    assert not (cold / ".build-tools").exists()


def test_native_service_arguments_and_callers_directory(tmp_path: Path) -> None:
    relative = "中文 配置/config/vastarmorai.json"
    command_line = command(ROOT, "--Json", "--RuntimeConfig", relative, "--Status")
    result = subprocess.run(command_line, cwd=tmp_path, capture_output=True, timeout=30,
                            env={**os.environ, "VASTARMORAI_HOME": str(tmp_path / "中文 配置")})
    assert result.returncode == 0, result
    assert Path(json.loads(result.stdout)["configPath"]) == (tmp_path / relative).resolve()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("args", [
    ("--VerifyPackage", "--Package", "missing", "--Sha256", "0" * 63),
    ("--VerifyPackage", "--Tag", "vastarmorai-v0.01.0", "--Sha256", "0" * 64, "--Package", "missing"),
])
def test_package_syntax_before_opening_any_file(tmp_path: Path, args: tuple[str, ...]) -> None:
    assert subprocess.run(command(ROOT, *args), cwd=tmp_path, timeout=30).returncode == 2
    assert not list(tmp_path.iterdir())


def test_build_lock_remains_until_last_writer_exits(cold: Path) -> None:
    # Terminate the calling wrapper while a real child holds the writer lease.
    import time
    import psutil

    for name in ("scripts/invoke-locked-build.ps1", "scripts/process_lock.py", "scripts/__init__.py"):
        shutil.copyfile(ROOT / name, cold / name)
    scripts = cold / "scripts"
    helper = ("import pathlib, sys, subprocess\n"
              "root = pathlib.Path(__file__).resolve().parents[1]\n"
              "sys.path.insert(0, str(root))\n"
              "from scripts.process_lock import writer_options\n"
              "target = root / 'child.py'\n"
              "subprocess.run([sys.executable, str(target)], cwd=root, check=True, **writer_options())\n")
    (scripts / "write.py").write_text(helper)
    (cold / "child.py").write_text(
        "import os, pathlib, time\npathlib.Path('pid').write_text(str(os.getpid()))\n"
        "while not pathlib.Path('finish').exists(): time.sleep(0.05)\n")
    if WINDOWS:
        (scripts / "setup-dev-environment.ps1").write_text(
            "& $env:TEST_WRITER_PYTHON (Join-Path $PSScriptRoot 'write.py')\nexit $LASTEXITCODE\n")
    else:
        (scripts / "setup-dev-environment.sh").write_text(
            'exec "$TEST_WRITER_PYTHON" "$(dirname "$0")/write.py"\n')
    env = {**os.environ, "TEST_WRITER_PYTHON": sys.executable}
    first = subprocess.Popen(command(cold, "--Setup"), cwd=cold, env=env)
    child = None
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and first.poll() is None:
            if (cold / "pid").exists() and (pid := (cold / "pid").read_text()).isdigit():
                child = psutil.Process(int(pid))
                break
            time.sleep(0.05)
        assert child is not None
        first.kill()
        first.wait(timeout=10)
        other = subprocess.run(command(cold, "--Setup"), cwd=cold, env=env, timeout=20)
        assert other.returncode == 1
        assert (cold / "pid").read_text() == str(child.pid)
    finally:
        (cold / "finish").touch()
        if first.poll() is None:
            first.wait(timeout=15)
        if child is not None:
            try:
                child.wait(timeout=10)
            except psutil.NoSuchProcess:
                pass
    assert subprocess.run(command(cold, "--Setup"), cwd=cold, env=env, timeout=30).returncode == 0


@pytest.mark.parametrize("operation", ["--Build", "--Dev", "--BuildUi"])
def test_no_browser_bypass_in_ci_even_before_setup(cold: Path, operation: str) -> None:
    result = subprocess.run(command(cold, operation, "--SkipBrowser"), cwd=cold.parent,
                            env={**os.environ, "CI": "true"}, timeout=30)
    assert result.returncode == 2
    assert not (cold / ".build-tools").exists()


def test_install_dir_dispatches_without_checkout_python(cold: Path) -> None:
    program = "vastarmorai-cli.exe" if WINDOWS else "vastarmorai-cli"
    installed = ROOT / ".venv" / ("Scripts" if WINDOWS else "bin") / program
    expected = subprocess.check_output([str(installed), "--Version"], timeout=30).strip()
    for version in ("独立 1", "独立 2"):
        directory = cold.parent / version
        directory.mkdir()
        shutil.copy2(installed, directory / program)
        (directory / "vastarmorai.json").write_bytes(b"{")
        actual = subprocess.check_output(command(cold, "--InstallDir", version, "--Version"),
                                         cwd=cold.parent, timeout=30)
        assert expected and expected in actual
    assert not (cold / ".venv").exists()


@pytest.mark.skipif(WINDOWS, reason="Requires native POSIX symlinks")
def test_install_dir_rejects_linked_paths(cold: Path) -> None:
    directory = cold.parent / "安装 1"
    directory.mkdir()
    program = directory / "vastarmorai-cli"
    program.write_bytes(b'#!/bin/sh\nprintf "%s\\n" "$@"\n')
    program.chmod(0o755)
    linked = cold.parent / "linked"
    linked.symlink_to(directory)
    args = command(cold, "--Status", "--InstallDir", directory.name, "--Json")
    assert subprocess.check_output(args, cwd=cold.parent, timeout=30).splitlines() == [b"--Status", b"--Json"]
    assert subprocess.run(command(cold, "--Version", "--InstallDir", linked.name),
                          cwd=cold.parent, timeout=30).returncode == 1
    config = directory / "vastarmorai.json"
    config.symlink_to(program)
    assert subprocess.run(args, cwd=cold.parent, timeout=30).returncode == 1
    config.unlink()
    program.rename(config)
    program.symlink_to(config)
    assert subprocess.run(args, cwd=cold.parent, timeout=30).returncode == 1


@pytest.mark.skipif(WINDOWS, reason="Requires native POSIX signals")
@pytest.mark.parametrize("interrupt", ["SIGTERM", "SIGINT"])
def test_outer_test_interrupt_reaps_workers_and_removes_scratch(cold: Path, interrupt: str) -> None:
    import signal
    import time

    import psutil

    from vastarmorai_service_manager.ui_assets import directory_digest, ui_write_lock

    (cold / ".venv").symlink_to(ROOT / ".venv", target_is_directory=True)
    for name in ("__init__.py", "dev-commands.py", "run-python-tests.py", "temporary_workspace.py"):
        shutil.copyfile(ROOT / "scripts" / name, cold / "scripts" / name)
    (cold / "scripts/ui_build.py").write_text("def validate_frontends(*args): pass\n")
    batch = {"skipBrowser": False, "batch": "0" * 32}
    with ui_write_lock(cold):
        for app in ("admin", "chat"):
            dist = cold / "ui" / app / "dist"
            dist.mkdir(parents=True)
            (dist / "index.html").touch()
            batch[app] = {"inputs": "0" * 64, "output": directory_digest(dist)}
        record = cold / ".build-tools/ui/batch.json"
        record.parent.mkdir()
        record.write_text(json.dumps(batch))

    (cold / "test_child.py").write_text(
        "import pathlib, subprocess, sys, time\n"
        "def test_sleep():\n"
        "    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(90)'])\n"
        "    pathlib.Path('worker').write_text(str(child.pid))\n"
        "    time.sleep(90)\n"
    )
    env = os.environ.copy()
    env.pop("GITHUB_ACTIONS", None)
    outer = subprocess.Popen(command(cold, "--Test"), cwd=cold, env=env)
    child = None
    try:
        end = time.monotonic() + 25
        marker = cold / "worker"
        while time.monotonic() < end and outer.poll() is None:
            if marker.exists() and (pid := marker.read_text()).isdigit():
                child = psutil.Process(int(pid))
                break
            time.sleep(0.05)
        assert child is not None
        with pytest.raises(ValueError):
            with ui_write_lock(cold):
                pytest.fail("UI batch released while tests are active")
        outer.send_signal(getattr(signal, interrupt))
        assert outer.wait(timeout=30) == (130 if interrupt == "SIGINT" else 143)
        assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
        assert not list((cold / "build").glob("verification-*"))
        with ui_write_lock(cold):
            pass
    finally:
        if outer.poll() is None:
            outer.terminate()
            outer.wait(timeout=30)
        if child is not None and child.is_running():
            try:
                child.kill()
                child.wait(timeout=5)
            except psutil.NoSuchProcess:
                pass


def test_ci_runner_fails_on_partial_collection_or_unexpected_skips() -> None:
    import runpy
    from types import SimpleNamespace

    guard = runpy.run_path(str(ROOT / "scripts/run-python-tests.py"))["RequiredTests"]()
    session = SimpleNamespace(items=[], exitstatus=0)
    with pytest.raises(pytest.UsageError, match="Missing required CI tests"):
        guard.pytest_collection_finish(session)
    guard.required.clear()
    guard.suites.clear()
    guard.pytest_runtest_logreport(SimpleNamespace(
        nodeid="tests/example", when="setup", skipped=True, longrepr=("example", 0, "Skipped: missing tool")
    ))
    guard.pytest_sessionfinish(session, 0)
    assert session.exitstatus == 1


def test_recover_only_claimed_dead_workspaces(tmp_path: Path) -> None:
    from scripts.temporary_workspace import temporary_workspace

    code = (
        "import os,sys,pathlib\n"
        "sys.path.insert(0,sys.argv[1])\n"
        "from scripts.temporary_workspace import temporary_workspace\n"
        "with temporary_workspace(pathlib.Path(sys.argv[2]),'verification-') as folder:\n"
        "    os._exit(17)\n"
    )
    result = subprocess.run([sys.executable, "-IB", "-c", code, str(ROOT), str(tmp_path)],
                            stdout=subprocess.PIPE, text=True, timeout=20)
    assert result.returncode == 17
    abandoned, = tmp_path.glob("verification-*")
    assert abandoned.parent == tmp_path and abandoned.exists()
    unrelated = tmp_path / "verification-unrelated"
    unrelated.mkdir()
    shutil.copyfile(abandoned / ".vastarmorai-test", unrelated / ".vastarmorai-test")
    with temporary_workspace(tmp_path, "verification-") as live:
        assert not abandoned.exists()
        with temporary_workspace(tmp_path, "verification-"):
            assert Path(live).exists()
    assert list(tmp_path.iterdir()) == [unrelated]


@pytest.mark.skipif(WINDOWS, reason="Requires native POSIX signals")
@pytest.mark.parametrize("interruption", [KeyboardInterrupt(), SystemExit(143)])
def test_test_runner_grace_period_expiry_preserves_interruption(monkeypatch, interruption):
    import runpy
    import signal
    from unittest.mock import Mock

    from vastarmorai_service_manager import processes

    run_worker = runpy.run_path(str(ROOT / "scripts/run-python-tests.py"))["run_worker"]
    job, worker = Mock(), Mock()
    worker.process.wait.side_effect = [interruption, subprocess.TimeoutExpired("pytest", 15)]
    worker.process.poll.return_value = None
    monkeypatch.setattr(processes, "WindowsJob", lambda: job)
    monkeypatch.setattr(processes, "spawn_owned", lambda *args, **kwargs: worker)
    monkeypatch.setattr(processes, "refresh_owned", Mock())
    stop = Mock(return_value=True)
    monkeypatch.setattr(processes, "terminate_owned", stop)
    with pytest.raises(type(interruption)) as caught:
        run_worker(["pytest"], {})
    assert caught.value is interruption
    worker.process.send_signal.assert_called_once_with(signal.SIGINT)
    worker.process.wait.assert_called_with(timeout=15)
    stop.assert_called_once_with(worker.record)
    worker.join_output.assert_called_once_with()
    job.close.assert_called_once_with()
