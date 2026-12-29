from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import toolchain as setup


ROOT = Path(__file__).resolve().parents[1]


def raw_config() -> dict:
    return {
        "$schema": "./build-config.schema.json",
        "configurationVersion": 1,
        "python": {"version": "3.14.6", "installDirectory": "./.build-tools/python"},
        "dependencyGroups": ["dev", "build"],
    }


def write_config(root: Path, raw: dict | None = None, location: Path | None = None):
    path = location or root / "build-config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw if raw is not None else raw_config()), encoding="utf-8")
    return setup.load_config(path, root)


def test_isolated_helper_loads_only_the_checkout(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/__init__.py").write_text("raise RuntimeError('unexpected import')", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(ROOT / "scripts/build-config.py"), "--help"],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
    )
    assert result.returncode == 0, result.stderr
    assert "build-config.py" in result.stdout and not list(tmp_path.rglob("__pycache__"))


def test_helper_default_uses_real_repository_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(setup, "prepare_environment", lambda config, uv, **options: calls.append((config, options)))
    assert setup.main(["--uv", "unused-uv", "--check"]) == 0
    config, options = calls[0]
    assert config.config_path == ROOT / "scripts/build-config.json"
    assert config.config_path.name in {path.name for path in (ROOT / "scripts").iterdir()}
    assert config.raw == json.loads((ROOT / "scripts/build-config.json").read_text(encoding="utf-8"))
    assert options == {"check": True, "recreate": False}


@pytest.mark.parametrize("groups", [[], ["dev"], ["build"], ["dev", "build"], ["build", "dev"]])
def test_groups_select_locked_groups_without_implicit_dev(tmp_path: Path, groups: list[str]) -> None:
    raw = raw_config()
    raw["dependencyGroups"] = groups
    config = write_config(tmp_path, raw)
    command = setup.sync_command(config, "local uv")
    assert command[:5] == ["local uv", "sync", "--locked", "--no-default-groups", "--python"]
    assert command[5] == config.python_version == "3.14.6"
    assert "--managed-python" in command
    assert "--no-python-downloads" in command and "--no-config" in command
    assert [command[index + 1] for index, value in enumerate(command) if value == "--group"] == groups


@pytest.mark.parametrize("field,value", [
    ("configurationVersion", True), ("configurationVersion", 2), ("configurationVersion", 1.0),
    ("$schema", "other.schema.json"), ("dependencyGroups", ["runtime"]), ("dependencyGroups", "dev"),
    ("dependencyGroups", ["dev", "dev"]), ("dependencyGroups", [True]), ("extra", "value"),
])
def test_invalid_config_rejected_before_mutation(tmp_path: Path, field: str, value: object) -> None:
    raw = raw_config()
    raw[field] = value
    with pytest.raises(setup.ConfigError):
        write_config(tmp_path, raw)
    assert not (tmp_path / ".build-tools").exists()
    assert not (tmp_path / ".venv").exists()


@pytest.mark.parametrize("version", ["3.14", "3.14.06", "3.14.6rc1", "3.15.0", "3.13.9", 3.14, "3.14.6\n"])
def test_only_exact_supported_stable_python_versions(tmp_path: Path, version: object) -> None:
    raw = raw_config()
    raw["python"]["version"] = version
    with pytest.raises(setup.ConfigError):
        write_config(tmp_path, raw)


@pytest.mark.parametrize("path", [
    ".build-tools", "./.build-tools", ".build-tools/uv", ".build-tools/UV/cache", ".build-tools/jq/child",
    ".build-tools/LOCKS", ".build-tools/locks/x", ".build-tools/chat-ui", ".build-tools/UI/py",
    ".build-tools/tmp", ".build-tools/setup.lock", ".build-tools/SETUP.LOCK/python",
    "./python", "../.build-tools/python", ".build-tools/../python", "/tmp/python",
    "C:python", "C:/python", "\\\\server\\share", ".build-tools\\python", ".build-tools/python/",
    ".build-tools//python", ".build-tools/./python", ".build-tools/python.", ".build-tools/python ",
    ".build-tools/a:b", ".build-tools/py\nthon", ".build-tools/NUL", ".build-tools/con.txt",
])
def test_managed_paths_reject_unsafe_or_nonportable_locations(tmp_path: Path, path: str) -> None:
    raw = raw_config()
    raw["python"]["installDirectory"] = path
    with pytest.raises(setup.ConfigError):
        write_config(tmp_path, raw)


def test_config_outside_root_still_resolves_unicode_path_from_project(tmp_path: Path) -> None:
    root = tmp_path / "项目 with spaces"
    root.mkdir()
    raw = raw_config()
    raw["python"]["installDirectory"] = "./.build-tools/Python 中文 3.14"
    config = write_config(root, raw, tmp_path / "settings" / "custom.json")
    assert config.python_directory == root / ".build-tools/Python 中文 3.14"


def test_duplicate_json_keys_rejected(tmp_path: Path) -> None:
    path = tmp_path / "build-config.json"
    path.write_text('{"python": {}, "python": {}}', encoding="utf-8")
    with pytest.raises(setup.ConfigError, match="Duplicate"):
        setup.load_config(path, tmp_path)


@pytest.mark.skipif(os.name == "nt", reason="Windows symlink creation requires separate privileges")
def test_install_path_rejects_symlink_ancestor(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "project"
    (root / ".build-tools").mkdir(parents=True)
    (root / ".build-tools/python").symlink_to(outside, target_is_directory=True)
    with pytest.raises(setup.ConfigError, match="symbolic link"):
        write_config(root)


def test_environment_ignores_external_selection_and_keeps_caches_local(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    inherited = {"PATH": "keep", "UV_PROJECT_ENVIRONMENT": "outside", "UV_INDEX_URL": "external",
                 "UV_PYTHON": "global", "PYTHONPATH": "other", "VIRTUAL_ENV": "old", "PYTHONHOME": "global"}
    env = setup.environment(config, inherited)
    assert inherited["UV_PROJECT_ENVIRONMENT"] == "outside"
    assert env["PATH"] == "keep"
    assert env["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / ".venv")
    assert env["UV_PYTHON_INSTALL_DIR"] == str(tmp_path / ".build-tools/python")
    assert env["UV_CACHE_DIR"] == str(tmp_path / "build/cache/uv")
    assert env["UV_PYTHON_DOWNLOADS"] == "never"
    assert not {"UV_INDEX_URL", "UV_PYTHON", "PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME"} & env.keys()
    offline = setup.environment(config, {**inherited, "UV_OFFLINE": "true", "npm_config_offline": "true"})
    assert offline["UV_OFFLINE"] == "1" and offline["npm_config_offline"] == "true"
    assert "UV_INDEX_URL" not in offline


@pytest.mark.parametrize("windows", [True, False])
def test_only_windows_limits_uv_filesystem_concurrency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, windows: bool) -> None:
    config = write_config(tmp_path)
    monkeypatch.setattr(setup, "WINDOWS", windows)
    env = setup.environment(config, {"UV_CONCURRENT_DOWNLOADS": "500"})
    expected = {"UV_CONCURRENT_DOWNLOADS": "4", "UV_CONCURRENT_BUILDS": "1", "UV_CONCURRENT_INSTALLS": "1"}
    if windows:
        assert {key: env[key] for key in expected} == expected
    else:
        assert not expected.keys() & env.keys()


def info(config, venv: bool = False) -> dict:
    base = config.python_directory / "cpython-3.14.6"
    return {"version": "3.14.6", "bits": 64, "machine": "AMD64", "base_prefix": str(base),
            "base_executable": str(base / "python.exe"),
            "prefix": str(config.root / ".venv" if venv else base),
            "executable": str(setup.venv_python(config.root / ".venv") if venv else base / "python.exe")}


def fixture_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = write_config(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nrequires-python = ">=3.14,<3.15"\n[dependency-groups]\ndev=[]\nbuild=[]\n', encoding="utf-8"
    )
    (tmp_path / "uv.lock").write_text('version = 1\nrequires-python = "==3.14.*"\n', encoding="utf-8")
    uv = tmp_path / ".build-tools/uv" / setup.UV_VERSION / ("uv.exe" if os.name == "nt" else "uv")
    uv.parent.mkdir(parents=True)
    uv.write_bytes(b"test uv")
    monkeypatch.setattr(setup, "probe_python", lambda path, config: info(config, path == setup.venv_python(config.root / ".venv")))
    monkeypatch.setattr(setup, "check_dependencies", lambda config: None)
    monkeypatch.setattr(setup, "_active_venv_processes", lambda venv: [])
    return config, uv


def make_venv(root: Path, marker: str = "previous") -> Path:
    venv = root / ".venv"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text("home = configured-python\n", encoding="utf-8")
    (venv / "marker.txt").write_text(marker, encoding="utf-8")
    return venv


def test_same_version_external_base_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, _ = fixture_project(tmp_path, monkeypatch)
    make_venv(tmp_path)
    external = info(config, True)
    external["base_prefix"] = str(tmp_path / "external")
    monkeypatch.setattr(setup, "probe_python", lambda *_: external)
    with pytest.raises(setup.ConfigError, match="outside configured"):
        setup.validate_venv(config)


def test_check_never_syncs_or_creates_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, uv = fixture_project(tmp_path, monkeypatch)
    make_venv(tmp_path)
    before = {str(path.relative_to(tmp_path)): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: pytest.fail("check must not run uv sync"))
    setup.prepare_environment(config, uv, check=True)
    after = {str(path.relative_to(tmp_path)): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert before == after


def test_unrecognized_venv_never_replaced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, uv = fixture_project(tmp_path, monkeypatch)
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv/private").write_bytes(b"keep")
    with pytest.raises(setup.ConfigError, match="unrecognized"):
        setup.prepare_environment(config, uv, recreate=True)
    assert (tmp_path / ".venv/private").read_bytes() == b"keep"
    assert not (tmp_path / ".build-tools/setup.lock").exists()


def test_existing_venv_requires_explicit_recreation_on_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, uv = fixture_project(tmp_path, monkeypatch)
    make_venv(tmp_path)
    monkeypatch.setattr(setup, "validate_venv", lambda *_: (_ for _ in ()).throw(setup.ConfigError("wrong base")))
    with pytest.raises(setup.ConfigError, match="--RecreateVenv"):
        setup.prepare_environment(config, uv)
    assert (tmp_path / ".venv/marker.txt").read_text(encoding="utf-8") == "previous"


def test_successful_recreate_removes_backup_after_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, uv = fixture_project(tmp_path, monkeypatch)
    make_venv(tmp_path)

    def sync(command, **kwargs):
        assert command[0] == str(uv)
        assert kwargs["pass_fds"] == (9,)
        assert not (tmp_path / ".venv").exists()
        make_venv(tmp_path, "new")

    monkeypatch.setattr(setup, "writer_options", lambda: {"pass_fds": (9,)})
    monkeypatch.setattr(setup.subprocess, "run", sync)
    setup.prepare_environment(config, uv, recreate=True)
    assert (tmp_path / ".venv/marker.txt").read_text(encoding="utf-8") == "new"
    assert not list((tmp_path / "build").glob("build-config-venv-backup-*"))
    assert not (tmp_path / ".build-tools/setup.lock").exists()


@pytest.mark.parametrize("failure_stage", ["sync", "verification"])
def test_failed_recreate_restores_previous_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_stage: str) -> None:
    config, uv = fixture_project(tmp_path, monkeypatch)
    make_venv(tmp_path)

    def sync(command, **kwargs):
        make_venv(tmp_path, "incomplete")
        if failure_stage == "sync":
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(setup.subprocess, "run", sync)
    if failure_stage == "verification":
        monkeypatch.setattr(setup, "check_dependencies", lambda *_: (_ for _ in ()).throw(RuntimeError("missing dependency")))
    with pytest.raises((subprocess.CalledProcessError, RuntimeError)):
        setup.prepare_environment(config, uv, recreate=True)
    assert (tmp_path / ".venv/marker.txt").read_text(encoding="utf-8") == "previous"
    assert not list((tmp_path / "build").glob("build-config-venv-backup-*"))


def test_failed_initial_setup_cleans_only_new_venv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, uv = fixture_project(tmp_path, monkeypatch)
    unrelated = tmp_path / "build/existing-cache"
    unrelated.parent.mkdir()
    unrelated.write_bytes(b"keep")

    def sync(command, **kwargs):
        make_venv(tmp_path)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(setup.subprocess, "run", sync)
    with pytest.raises(subprocess.CalledProcessError):
        setup.prepare_environment(config, uv)
    assert not (tmp_path / ".venv").exists()
    assert unrelated.read_bytes() == b"keep"


@pytest.mark.parametrize("recreate", [False, True])
def test_active_environment_never_mutated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recreate: bool) -> None:
    config, uv = fixture_project(tmp_path, monkeypatch)
    make_venv(tmp_path)
    monkeypatch.setattr(setup, "_active_venv_processes", lambda venv: [1234])
    with pytest.raises(setup.ConfigError, match="1234"):
        setup.prepare_environment(config, uv, recreate=recreate)
    assert (tmp_path / ".venv/marker.txt").is_file()


@pytest.mark.parametrize("argv0,cwd_relative,activated,expected", [
    ("./.venv/bin/python", ".", False, [1234]),
    ("../.venv/bin/python", "nested", False, [1234]),
    ("./.venv-other/bin/python", ".", False, []),
    ("python", ".", True, [1234]),
    ("python3.14", ".", True, [1234]),
    ("python", ".", False, []),
    ("bash", ".", True, []),
])
def test_linux_process_detection_uses_process_cwd_and_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv0: str, cwd_relative: str,
    activated: bool, expected: list[int],
) -> None:
    root = tmp_path / "项目 with spaces"
    root.mkdir()
    proc = tmp_path / "proc"
    process = proc / "1234"
    process.mkdir(parents=True)
    (process / "cmdline").write_bytes(argv0.encode() + b"\0launcher.py\0")
    (process / "environ").write_bytes(
        b"PATH=/usr/bin\0" + (b"VIRTUAL_ENV=" + os.fsencode(root / ".venv") + b"\0" if activated else b"")
    )
    original_readlink = Path.readlink

    def readlink(path):
        if path == process / "cwd":
            return root / cwd_relative
        return original_readlink(path)

    monkeypatch.setattr(Path, "readlink", readlink)
    assert setup._linux_active_venv_processes(root / ".venv", proc) == expected


def test_linux_process_scan_handles_disappearing_process(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    (proc / "1234").mkdir(parents=True)
    (proc / "self").mkdir()
    assert setup._linux_active_venv_processes(tmp_path / ".venv", proc) == []


def test_legacy_lock_file_is_not_used_for_mutex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, uv = fixture_project(tmp_path, monkeypatch)
    lock = tmp_path / ".build-tools/setup.lock"
    lock.write_text("1234\n", encoding="utf-8")
    make_venv(tmp_path)
    monkeypatch.setattr(setup.subprocess, "run", lambda *_args, **_kwargs: None)
    setup.prepare_environment(config, uv)
    assert lock.read_text(encoding="utf-8") == "1234\n"


def test_helper_cannot_recreate_its_own_virtual_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, uv = fixture_project(tmp_path, monkeypatch)
    monkeypatch.setattr(setup, "probe_python", lambda *_: info(config, True))
    with pytest.raises(setup.ConfigError, match="managed base Python"):
        setup.prepare_environment(config, uv, recreate=True)
    assert not (tmp_path / ".build-tools/setup.lock").exists()


def windows_error(code: int) -> PermissionError:
    error = PermissionError("file is temporarily locked")
    error.winerror = code
    return error


def fake_retry_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    elapsed = [0.0]
    sleeps = []
    monkeypatch.setattr(setup, "WINDOWS", True)
    monkeypatch.setattr(setup.time, "monotonic", lambda: elapsed[0])

    def sleep(seconds):
        sleeps.append(seconds)
        elapsed[0] += seconds

    monkeypatch.setattr(setup.time, "sleep", sleep)
    return sleeps


@pytest.mark.parametrize("code", [5, 32, 33])
def test_windows_transient_file_lock_retries_then_returns(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    sleeps = fake_retry_clock(monkeypatch)
    attempts = []

    def operation():
        attempts.append(1)
        if len(attempts) < 4:
            raise windows_error(code)
        return "ready"

    assert setup._retry_windows_file_operation(operation, "test path") == "ready"
    assert sleeps == [0.2, 0.4, 0.8]
    assert len(attempts) == 4


def test_windows_file_lock_retry_is_bounded_and_keeps_context(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps = fake_retry_clock(monkeypatch)
    error = windows_error(5)

    def operation():
        raise error

    with pytest.raises(PermissionError) as caught:
        setup._retry_windows_file_operation(operation, "old .venv -> backup")
    assert caught.value is error
    assert sum(sleeps) == pytest.approx(10.0)
    assert max(sleeps) <= 1.0
    assert any("old .venv -> backup" in note and "10.0s" in note for note in error.__notes__)


@pytest.mark.parametrize("windows,code", [(True, 2), (True, 3), (True, 87), (False, 5)])
def test_other_filesystem_errors_fail_without_retry(monkeypatch: pytest.MonkeyPatch, windows: bool, code: int) -> None:
    sleeps = fake_retry_clock(monkeypatch)
    monkeypatch.setattr(setup, "WINDOWS", windows)

    def operation():
        raise windows_error(code)

    with pytest.raises(PermissionError):
        setup._retry_windows_file_operation(operation, "test path")
    assert sleeps == []


def test_owned_venv_cleanup_retries_transient_locks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = write_config(tmp_path)
    venv = make_venv(tmp_path)
    sleeps = fake_retry_clock(monkeypatch)
    original = setup.shutil.rmtree
    attempts = []

    def rmtree(path):
        attempts.append(path)
        if len(attempts) == 1:
            raise windows_error(32)
        original(path)

    monkeypatch.setattr(setup.shutil, "rmtree", rmtree)
    setup._remove_owned_venv(venv, config)
    assert not venv.exists()
    assert sleeps == [0.2]


@pytest.mark.parametrize("locked_phase", ["backup", "rollback"])
def test_recreation_moves_retry_transient_windows_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, locked_phase: str,
) -> None:
    config, uv = fixture_project(tmp_path, monkeypatch)
    venv = make_venv(tmp_path)
    sleeps = fake_retry_clock(monkeypatch)
    original = Path.rename
    attempts = []

    def rename(source, destination):
        phase = "backup" if source == venv else "rollback"
        if phase == locked_phase and not attempts:
            attempts.append(phase)
            raise windows_error(5)
        return original(source, destination)

    def sync(command, **kwargs):
        make_venv(tmp_path, "incomplete")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(setup.subprocess, "run", sync)
    with pytest.raises(subprocess.CalledProcessError):
        setup.prepare_environment(config, uv, recreate=True)
    assert sleeps == [0.2]
    assert (venv / "marker.txt").read_text(encoding="utf-8") == "previous"
    assert not list((tmp_path / "build").glob("build-config-venv-backup-*"))
