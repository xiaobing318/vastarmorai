"""Exercise each native developer entry using the same public contract."""
from __future__ import annotations

from contextlib import contextmanager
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


def _test_checkout(cold: Path, workers: int) -> dict[str, str]:
    import importlib.util

    from vastarmorai_service_manager.ui_assets import directory_digest, ui_write_lock

    if workers > 1 and not all(importlib.util.find_spec(name) for name in ("xdist", "execnet")):
        pytest.skip("Run --Setup to install pytest-xdist for parallel worker checks")
    (cold / ".venv").symlink_to(ROOT / ".venv", target_is_directory=True)
    # Keep nested pytest discovery inside this checkout. The parent conftest
    # cannot release an interrupted runner's profile before its child exits.
    for name in ("pyproject.toml", "conftest.py"):
        shutil.copyfile(ROOT / name, cold / name)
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

    (cold / "tests").mkdir()
    env = os.environ.copy()
    env.pop("GITHUB_ACTIONS", None)
    env.pop("CI", None)
    env.pop("VASTARMORAI_TEST_ROOT", None)
    env["VASTARMORAI_TEST_WORKERS"] = str(workers)
    return env


@pytest.mark.skipif(WINDOWS, reason="Requires native POSIX signals")
@pytest.mark.parametrize("interrupt", ["SIGTERM", "SIGINT"])
@pytest.mark.parametrize("workers", [1, 2])
def test_outer_test_interrupt_reaps_workers_and_removes_scratch(cold: Path, interrupt: str, workers: int) -> None:
    import signal
    import time

    import psutil

    from vastarmorai_service_manager.ui_assets import ui_write_lock

    env = _test_checkout(cold, workers)
    (cold / "tests/test_child.py").write_text(
        "import os, pathlib, subprocess, sys, tempfile, time\n"
        "def test_sleep():\n"
        "    work = pathlib.Path(tempfile.gettempdir())\n"
        "    if 'PYTEST_XDIST_WORKER' in os.environ:\n"
        "        assert work.name.startswith('worker-')\n"
        "        work = work.parent\n"
        "    assert work.parent == pathlib.Path.cwd() / 'build' and work.name.startswith('verification-')\n"
        "    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(90)'])\n"
        "    pathlib.Path('worker').write_text(str(child.pid))\n"
        "    time.sleep(90)\n"
    )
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
        assert not list((cold / "build").iterdir())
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


@pytest.mark.skipif(WINDOWS, reason="Requires native POSIX symlinks")
def test_parallel_full_run_isolates_workers_and_counts_skips(cold: Path, tmp_path: Path) -> None:
    env = _test_checkout(cold, 2)
    root = tmp_path / "test volume"
    root.mkdir()
    env["VASTARMORAI_TEST_ROOT"] = str(root)
    (cold / "tests/test_pool.py").write_text("""
import os, pathlib, pytest, tempfile

work = pathlib.Path(tempfile.gettempdir())
assert 'VASTARMORAI_TEST_WORKERS' not in os.environ
for name in ('HOME', 'TMPDIR', 'VASTARMORAI_HOME', 'UV_CACHE_DIR', 'PYINSTALLER_CONFIG_DIR'):
    assert pathlib.Path(os.environ[name]).is_relative_to(work)
worker = os.environ.get('PYTEST_XDIST_WORKER', 'serial')
pathlib.Path('seen-' + worker).write_text(str(work), encoding='utf-8')

@pytest.mark.parametrize('number', range(12))
def test_once(number, tmp_path):
    pathlib.Path('processed-' + str(number)).touch(exist_ok=False)
    assert pathlib.Path(os.environ['VASTARMORAI_HOME']).is_relative_to(work)
    assert tmp_path.is_relative_to(work.parent if worker != 'serial' else work)

@pytest.mark.skip(reason='setup skip')
def test_skip():
    pass
""", encoding="utf-8")
    result = subprocess.run(command(cold, "--Test"), cwd=cold.parent, env=env, text=True,
                            capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    locations = {Path(path.read_text(encoding="utf-8")) for path in cold.glob("seen-*")}
    expected = min(2, os.process_cpu_count() or 1)
    assert len(locations) == expected and all(path.is_relative_to(root) for path in locations)
    assert len(list(cold.glob("processed-*"))) == 12
    if expected == 2:
        assert "Verified 13 unique tests across 2 workers" in result.stdout
    assert "12 passed, 1 skipped" in result.stdout and not list(root.iterdir())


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


@pytest.mark.parametrize("mode", ["local", "ci", "damaged-cache"])
def test_test_runner_stages_verified_converters_only_in_ci(tmp_path, monkeypatch, mode):
    import runpy
    from unittest.mock import Mock

    from scripts import converter_bundle
    from vastarmorai_service_manager import processes

    parent = tmp_path / "work"
    parent.mkdir()
    external = tmp_path / "existing"
    external.mkdir()
    monkeypatch.setenv("VASTARMORAI_TEST_ROOT", str(parent))
    monkeypatch.setenv("VASTARMORAI_TEST_CONVERTERS", str(external))
    monkeypatch.setenv("GITHUB_ACTIONS", "false" if mode == "local" else "true")
    staged = []

    def stage(destination, *, offline):
        assert offline and destination.parent.parent == parent
        assert (destination.parent / ".vastarmorai-test").is_file()
        destination.mkdir()
        staged.append(destination)
        if mode == "damaged-cache":
            raise ValueError("cache mismatch")
        return destination

    monkeypatch.setattr(converter_bundle, "stage_converters", stage)
    monkeypatch.setattr(processes, "WindowsJob", Mock())
    monkeypatch.setattr(processes, "terminate_owned", Mock(return_value=True))
    worker = Mock()
    worker.process.wait.return_value = 0
    launch = Mock(return_value=worker)
    monkeypatch.setattr(processes, "spawn_owned", launch)
    run = runpy.run_path(str(ROOT / "scripts/run-python-tests.py"))["main"]
    if mode == "damaged-cache":
        with pytest.raises(ValueError, match="cache mismatch"):
            run(["-q"])
        launch.assert_not_called()
    else:
        assert run(["-q"]) == 0
        env = launch.call_args.kwargs["env"]
        expected = external if mode == "local" else Path(env["TMPDIR"]) / "converters"
        assert Path(env["VASTARMORAI_TEST_CONVERTERS"]) == expected
        assert staged == ([] if mode == "local" else [expected])
    assert external.is_dir() and not list(parent.iterdir())


def test_ci_guard_requires_native_converters_and_rejects_skipped_probes():
    import runpy
    from types import SimpleNamespace

    guard = runpy.run_path(str(ROOT / "scripts/run-python-tests.py"))["RequiredTests"]()
    native = {node.split("::")[1] for node in guard.required if node.startswith("tests/test_conversion_sandbox.py::")}
    assert native == {
        "test_real_process_can_only_read_staged_data_and_cannot_connect[False]",
        "test_real_startup_refuses_an_incomplete_sandbox",
        "test_real_limits_cancellation_and_cleanup",
        "test_packaged_ffprobe_and_ffmpeg",
        "test_packaged_impress_renders_bilingual_pptx_and_picture",
        "test_packaged_impress_omits_hidden_slides_and_notes",
        "test_packaged_media_inputs_match_their_visible_sources",
        *(["test_real_process_can_only_read_staged_data_and_cannot_connect[True]"] if WINDOWS else []),
    }
    guard.suites.clear()
    for node in guard.required.copy():
        if node.endswith("test_packaged_ffprobe_and_ffmpeg"):
            guard.pytest_runtest_logreport(SimpleNamespace(
                nodeid=node, when="setup", skipped=True, longrepr=("example", 0, "Skipped: requires packaged converters"),
            ))
        else:
            guard.pytest_runtest_logreport(SimpleNamespace(nodeid=node, when="call", passed=True, skipped=False))
    session = SimpleNamespace(exitstatus=0)
    guard.pytest_sessionfinish(session, 0)
    assert session.exitstatus == 1 and len(guard.required) == len(guard.skipped) == 1


@pytest.mark.parametrize("character", ["X", "🧪"])
def test_ci_rejects_long_ids_before_setup_and_never_prints_the_payload(character):
    import runpy
    from types import SimpleNamespace

    guard = runpy.run_path(str(ROOT / "scripts/run-python-tests.py"))["RequiredTests"]()
    guard.required.clear()
    guard.suites.clear()
    units = len(character.encode("utf-16-le")) // 2
    name = "tests/test_example.py::test_payload"
    small = f"{name}[{character * (32000 // units)}]"
    large = f"{name}[{character * (32760 // units)}]"
    guard.pytest_collection_finish(SimpleNamespace(items=[SimpleNamespace(nodeid=small)]))
    with pytest.raises(pytest.UsageError, match="short pytest id") as caught:
        guard.pytest_collection_finish(SimpleNamespace(items=[SimpleNamespace(nodeid=large)]))
    assert name in str(caught.value) and character * 8 not in str(caught.value)


def test_ci_procfs_skip_requires_the_exact_linux_test_and_reason():
    import runpy

    expected = runpy.run_path(str(ROOT / "scripts/run-python-tests.py"))["expected_skip"]
    node = ("tests/test_analytics_sampler.py::"
            "test_owned_root_socket_checks_both_endpoints_without_walking_other_processes")
    reason = "Linux procfs per-process connections"
    assert expected(node, reason, windows=True)
    assert not expected(node, reason, windows=False)
    assert not expected(node + "_other", reason, windows=True)
    assert not expected(node, "Linux procfs unavailable", windows=True)


def test_ci_platform_exceptions_cannot_mask_missing_tools_or_unrelated_skips():
    import runpy

    expected = runpy.run_path(str(ROOT / "scripts/run-python-tests.py"))["expected_skip"]
    for file, reason in (
        ("test_materials_rebuild.py", "Linux DEB acceptance"),
        ("test_materials_installed_isolation.py", "Requires SIGKILL"),
        ("test_vision_calibration.py", "Linux-only DEB calibration"),
        ("test_vision_resources.py", "The isolated HIP probe is Linux only"),
    ):
        node = f"tests/{file}::test_case"
        assert expected(node, reason, windows=True)
        assert not expected(node, reason, windows=False)
        assert not expected("tests/test_other.py::test_case", reason, windows=True)
    assert not expected("tests/test_vision_resources.py::test_case", "Device tree requires symlink support",
                        windows=True)
    assert expected("tests/test_windows_package.py::test_case", "Tests Windows x64 WiX tooling", windows=False)
    assert not expected("tests/test_windows_package.py::test_case", "Tests Windows x64 WiX tooling", windows=True)
    for windows in (True, False):
        for reason in ("requires packaged converters", "requires a native C compiler", "Node.js is unavailable"):
            assert not expected("tests/test_conversion_sandbox.py::test_case", reason, windows=windows)


@contextmanager
def _active_home(folder: Path):
    with subprocess.Popen([sys.executable, "-IB", "-c", "import sys\nsys.stdin.read()"],
                          stdin=subprocess.PIPE, env={**os.environ, "VASTARMORAI_HOME": str(folder)}) as service:
        try:
            yield service
        finally:
            service.stdin.close()
            try:
                service.wait(timeout=5)
            except subprocess.TimeoutExpired:
                service.kill()


def test_pytest_prepares_known_folders_only_for_isolated_windows_profiles(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts import temporary_workspace

    home = tmp_path / "临时用户"
    env = temporary_workspace.profile_environment(home)
    assert not home.exists()
    if not WINDOWS:
        assert temporary_workspace.prepare_test_profile(home) == env
        assert not home.exists()
        monkeypatch.setattr(temporary_workspace, "os", SimpleNamespace(name="nt"))
    assert temporary_workspace.prepare_test_profile(home) == env
    profile = home / "profile"
    assert Path(env["USERPROFILE"]) == profile
    for key, name in (("LOCALAPPDATA", "Local"), ("APPDATA", "Roaming")):
        assert Path(env[key]) == profile / "AppData" / name
        assert Path(env[key]).is_dir()
    assert not (home / "config").exists()
    if WINDOWS:
        # A fresh interpreter cannot reuse a successful lookup cached by a previous test.
        subprocess.run(
            [sys.executable, "-IB", "-c",
             "from vastarmorai_service_manager.lifecycle_gate import local_app_data\n"
             "assert local_app_data().is_dir()"],
            cwd=home, env=dict(os.environ, **env), check=True, timeout=30,
        )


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
    incomplete = tmp_path / "verification-partial1"
    incomplete.mkdir()
    marker = json.loads((abandoned / ".vastarmorai-test").read_bytes())
    info = incomplete.stat()
    marker.update(path=str(incomplete.resolve()), directory=[info.st_dev, info.st_ino],
                  process={"pid": marker["process"]["pid"]})
    (incomplete / ".vastarmorai-test").write_text(json.dumps(marker), encoding="utf-8")
    # A detached service can keep using its home after its launcher exits.
    with _active_home(abandoned) as service, temporary_workspace(tmp_path, "verification-"):
        assert service.poll() is None and abandoned.exists()
    with temporary_workspace(tmp_path, "verification-") as live:
        assert not abandoned.exists()
        with temporary_workspace(tmp_path, "verification-"):
            assert Path(live).exists()
    assert set(tmp_path.iterdir()) == {unrelated, incomplete}


@pytest.mark.parametrize("mode", ["default", "explicit", "nested"])
def test_direct_pytest_outside_checkout_recovers_only_its_own_runs(cold: Path, mode: str) -> None:
    for name in ("pyproject.toml", "conftest.py", "scripts/__init__.py", "scripts/temporary_workspace.py"):
        shutil.copyfile(ROOT / name, cold / name)
    probe = cold / "test_profile.py"
    probe.write_text("""
import multiprocessing
import os
from pathlib import Path
import signal
import tempfile

from scripts.temporary_workspace import profile_environment

work = Path(tempfile.gettempdir())
assert work.parent == Path(__file__).resolve().parent / "build"
assert Path(os.environ["VASTARMORAI_HOME"]).is_relative_to(work)
assert "_VASTARMORAI_HOME_HANDOFF" not in os.environ
assert all(Path(os.environ[k]).is_relative_to(work) for k in
           ("HOME", "APPDATA", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "PYINSTALLER_CONFIG_DIR", "UV_CACHE_DIR"))
if os.name == "nt":
    assert all(Path(os.environ[k]).is_dir() for k in ("USERPROFILE", "LOCALAPPDATA", "APPDATA"))
if os.environ["EXIT_CASE"] == "collection":
    Path(os.environ["VASTARMORAI_HOME"]).mkdir(exist_ok=True)
    Path(os.environ["VASTARMORAI_HOME"], "test").touch()
    raise RuntimeError("collection probe")

def test_isolated(tmp_path):
    base = Path(os.environ["CALLER_BASE"]) if os.environ["CALLER_BASE"] else work
    assert tmp_path.is_relative_to(base)
    if base != work:
        assert not work.is_relative_to(base)
        (base / "pytest-owned").touch()
    home = Path(os.environ["VASTARMORAI_HOME"])
    assert home.is_relative_to(work)
    assert all(os.environ[k] == v for k, v in profile_environment(home).items())
    if os.name == "nt":
        assert all(Path(os.environ[k]).is_dir() for k in ("USERPROFILE", "LOCALAPPDATA", "APPDATA"))
    # Spawn primitives start an interpreter-wide resource tracker on POSIX.
    event = multiprocessing.get_context("spawn").Event()
    event.set()
    assert event.is_set()
    # Deliberately leave a file for the session owner to reclaim.
    Path(tempfile.mkdtemp(), "output").write_bytes(b"temporary")
    match os.environ["EXIT_CASE"]:
        case "abort":
            os._exit(17)
        case "fail":
            raise TimeoutError("test deadline")
        case "interrupt":
            os.kill(os.getpid(), signal.SIGTERM)
""", encoding="utf-8")
    profile = cold.parent / "用户 数据"
    profile.mkdir()
    sentinel = profile / "original"
    sentinel.write_bytes(b"operator")
    cases = {"abort": 17, "fail": 1, "pass": 0, "collection": pytest.ExitCode.INTERRUPTED}
    if not WINDOWS:
        cases["interrupt"] = pytest.ExitCode.INTERRUPTED
    explicit = mode != "default"
    caller = cold / "build/verification-original" if mode == "nested" else cold.parent
    if mode == "nested":
        caller.mkdir(parents=True)
        (caller / "keep").touch()
    for case, expected in cases.items():
        base = caller / ("临时 根 " + case)
        base.mkdir()
        opts = ["--basetemp", str(base)] if explicit else []
        result = subprocess.run(
            [sys.executable, "-IB", "-X", "utf8", "-m", "pytest", "-q", *opts, str(probe)],
            cwd=cold.parent, capture_output=True, encoding="utf-8", timeout=30,
            env={**os.environ, "_VASTARMORAI_HOME_HANDOFF": "stale", "EXIT_CASE": case, "PYTEST_ADDOPTS": "",
                 "VASTARMORAI_HOME": str(profile), "CALLER_BASE": str(base) if explicit else ""},
        )
        assert result.returncode == expected, result.stdout + result.stderr
        assert list(profile.iterdir()) == [sentinel] and sentinel.read_bytes() == b"operator"
        if case == "collection":
            assert "collection probe" in result.stdout and not list(base.iterdir())
        elif explicit:
            assert (base / "pytest-owned").is_file()
        folders = [path for path in (cold / "build").iterdir() if path != caller]
        if mode == "nested":
            assert (caller / "keep").is_file()
        if case == "abort":
            assert len(folders) == 1 and (folders[0] / ".vastarmorai-test").is_file()
            assert folders[0].name.startswith("collection-" if mode == "nested" else "verification-")
        else:
            assert not folders


def test_parallel_workspaces_do_not_reap_each_other(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import threading

    from scripts.temporary_workspace import temporary_workspace

    root = tmp_path / ("测试 路径 " * 9).strip()
    barrier = threading.Barrier(2, timeout=10)

    def write_and_wait():
        with temporary_workspace(root, "verification-") as folder:
            marker = Path(folder, "output")
            marker.touch()
            barrier.wait()
            assert marker.exists()
        return folder

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(write_and_wait) for _ in range(2)]
    assert len({future.result() for future in results}) == 2
    assert not list(root.iterdir())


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


@pytest.mark.parametrize("interruption", ["exit", "partial", "first-exit"])
def test_reclaim_survives_interruption_and_rechecks_identity(tmp_path, interruption):
    from concurrent.futures import ThreadPoolExecutor

    code = """
import os, pathlib, sys
sys.path[:0] = [sys.argv[1], str(pathlib.Path(sys.argv[1]) / "src")]
from scripts import temporary_workspace as scratch
root, mode = pathlib.Path(sys.argv[2]), sys.argv[3]
if mode == "start":
    with scratch.temporary_workspace(root, "verification-") as work:
        pathlib.Path(work, "test").touch()
        os._exit(17)
if mode in ("exit", "partial", "first-exit"):
    def interrupt(path):
        if mode == "exit":
            os._exit(18)
        (path / ".vastarmorai-test").unlink()
        if mode == "first-exit":
            os._exit(19)
        raise PermissionError("temporary lock")
    scratch.shutil.rmtree = interrupt
if mode == "first-exit":
    with scratch.temporary_workspace(root, "verification-") as work:
        pathlib.Path(work, "test").touch()
else:
    scratch._recover(root, "verification-")
"""

    def run(mode):
        return subprocess.run([sys.executable, "-IB", "-c", code, str(ROOT), str(tmp_path), mode],
                              timeout=30, capture_output=True, encoding="utf-8")

    if interruption != "first-exit":
        assert run("start").returncode == 17
    result = run(interruption)
    if interruption == "first-exit":
        assert result.returncode == 19, result.stderr
    elif interruption == "exit":
        assert result.returncode == 18, result.stderr
    else:
        assert result.returncode == 0 and "temporary lock" in result.stderr
    proof, = tmp_path.glob(".reclaim-*.json")
    original = Path(json.loads(proof.read_bytes())["path"])
    assert original.parent == tmp_path.resolve()
    payload = proof.with_suffix("")
    assert (payload / "test").exists() and not original.exists()
    assert (payload / ".vastarmorai-test").exists() == (interruption == "exit")
    original.mkdir()
    (original / "keep").touch()
    fake = tmp_path / (".reclaim-verification-" + "a" * 32)
    fake.mkdir()
    (fake / "keep").touch()
    shutil.copyfile(proof, fake.with_suffix(".json"))
    saved = tmp_path / "saved"
    payload.rename(saved)
    payload.mkdir()
    (payload / "keep").touch()
    assert "replaced" in run("recover").stderr
    assert proof.exists() and (payload / "keep").exists()
    payload.rename(tmp_path / "unrelated")
    if not WINDOWS:
        payload.symlink_to(saved, target_is_directory=True)
        assert run("recover").returncode == 0 and payload.is_symlink() and proof.exists()
        payload.unlink()
    saved.rename(payload)
    with _active_home(payload) as service:
        assert run("recover").returncode == 0
        assert service.poll() is None and proof.exists() and payload.exists()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, ["recover", "recover"]))
    assert all(r.returncode == 0 for r in results)
    assert not proof.exists() and not payload.exists(), [r.stderr for r in results]
    assert (fake / "keep").exists() and (original / "keep").exists()


@pytest.mark.parametrize("replacement", ["directory", "file", "copied-marker", "missing-marker", "other-owner"])
def test_first_exit_never_deletes_unverified_workspace(tmp_path, replacement):
    from scripts.temporary_workspace import temporary_workspace

    saved = tmp_path / "saved"
    with temporary_workspace(tmp_path, "verification-") as work:
        folder = Path(work)
        marker = folder / ".vastarmorai-test"
        if replacement in ("directory", "file", "copied-marker"):
            folder.rename(saved)
            if replacement != "file":
                folder.mkdir()
            if replacement == "copied-marker":
                shutil.copyfile(saved / marker.name, marker)
        elif replacement == "missing-marker":
            marker.unlink()
        else:
            owner = json.loads(marker.read_bytes())
            owner["id"] = "different"
            marker.write_text(json.dumps(owner), encoding="utf-8")
        foreign = folder if replacement == "file" else folder / "alien"
        foreign.write_bytes(b"unrelated")
    assert foreign.read_bytes() == b"unrelated"
    assert not list(tmp_path.glob(".reclaim-*"))


def test_first_exit_does_not_move_workspace_used_by_surviving_service(tmp_path):
    from contextlib import ExitStack

    from scripts.temporary_workspace import temporary_workspace

    with ExitStack() as services:
        with temporary_workspace(tmp_path, "verification-") as work:
            folder = Path(work)
            service = services.enter_context(_active_home(folder))
        assert service.poll() is None and (folder / ".vastarmorai-test").exists()
        assert not list(tmp_path.glob(".reclaim-*"))


def test_first_exit_excludes_own_environment_and_scans_once(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts import temporary_workspace as scratch

    scans = []
    with scratch.temporary_workspace(tmp_path, "verification-") as work:
        class Creator(SimpleNamespace):
            def environ(self):
                return {"TMPDIR": work, "VASTARMORAI_HOME": work}

        def active_processes(attrs):
            scans.append(attrs)
            yield Creator(pid=os.getpid(), info={"username": scratch.psutil.Process().username()},
                          create_time=lambda: float("inf"), cwd=lambda: str(tmp_path), cmdline=lambda: [])

        monkeypatch.setattr(scratch.psutil, "process_iter", active_processes)
    assert len(scans) == 1 and not list(tmp_path.iterdir())
