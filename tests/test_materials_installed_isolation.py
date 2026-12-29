"""Exercise installed-profile selection without a package, server, model or operator profile."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import pytest

from tests import materials_installed as installed
from vastarmorai_mcp_runtime import paths as runtime


def _tree(folder):
    def record(path):
        info = path.lstat()
        return (info.st_dev, info.st_ino, info.st_mode, info.st_mtime_ns, info.st_size,
                path.read_bytes() if path.is_file() else None)
    return {p.relative_to(folder): record(p) for p in (folder, *folder.rglob("*"))}


def _register(profile, target):
    registration = profile / ".config/vastarmorai/vastarmorai.conf"
    registration.parent.mkdir(parents=True)
    registration.write_text(f"VASTARMORAI_HOME={target}\n", encoding="utf-8")


def test_standalone_profiles_end_with_strict_recovery_and_no_authority(tmp_path, monkeypatch):
    original = installed.temporary_workspace
    registrations = {tmp_path / "other": ()}
    observed = []

    def watch(parent, prefix, *, strict, recover):
        assert parent == tmp_path and strict and recover is installed.materials_watch.recover
        observed.append(prefix)
        return original(parent, prefix, strict=strict, recover=recover)

    monkeypatch.setattr(installed, "_INITIALIZED", registrations)
    monkeypatch.setattr(installed, "temporary_workspace", watch)
    for prefix in ("materials-installed-", "knowledge-live-"):
        with pytest.raises(TimeoutError):
            with installed.workspace(tmp_path, prefix) as folder:
                registrations[folder / "stack"] = ()
                raise TimeoutError
        assert not folder.exists() and not list(tmp_path.iterdir())
        assert set(registrations) == {tmp_path / "other"}
    assert observed == ["materials-installed-p3_", "knowledge-live-p3_"]


@pytest.mark.skipif(os.name != "posix", reason="Requires SIGKILL")
def test_killed_run_is_recovered_without_claiming_previous_experiments(tmp_path):
    script = """
import os, signal, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from scripts.temporary_workspace import temporary_workspace
with temporary_workspace(Path(sys.argv[2]), sys.argv[3], strict=True) as folder:
    (Path(folder) / "sentinel").write_bytes(b"test")
    print(folder, flush=True)
    os.kill(os.getpid(), signal.SIGKILL)
"""

    def interrupt(prefix):
        result = subprocess.run([sys.executable, "-IB", "-c", script, installed.smoke.PROJECT, tmp_path, prefix],
                                capture_output=True, text=True, timeout=20)
        assert result.returncode == -signal.SIGKILL, result.stderr
        folder = Path(result.stdout.strip())
        assert folder.parent == tmp_path and (folder / "sentinel").read_bytes() == b"test"
        return folder

    legacy = interrupt("materials-live-")
    untouched = _tree(legacy)
    abandoned = interrupt("materials-live-p3_")
    with installed.workspace(tmp_path, "materials-live-") as active:
        assert not abandoned.exists()
        with installed.workspace(tmp_path, "materials-live-") as another:
            assert active != another and active.is_dir()
    assert list(tmp_path.iterdir()) == [legacy] and _tree(legacy) == untouched


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    outside = tmp_path / "域外 诱饵"
    _register(outside, outside / "registered")
    for name in ("config/vastarmorai.json", "data/materials.sqlite3", "data/materials.sqlite3-wal",
                 "data/materials.sqlite3-shm", "state/launcher.lock", "config/vastarmorai-secrets.json"):
        sentinel = outside / "registered" / name
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.write_bytes(b"unchanged")
    before = _tree(outside)
    monkeypatch.setattr(installed, "_INITIALIZED", {})
    monkeypatch.setattr(installed.smoke, "command", lambda *_: pytest.fail("Unexpected CLI invocation"))
    monkeypatch.setattr(installed.smoke, "write_json", lambda *_: pytest.fail("Unexpected config write"))
    with installed.temporary_workspace(tmp_path, "test-profile-") as work:
        yield Path(work) / "测试 stack", outside
    assert not Path(work).exists()
    assert _tree(outside) == before


def _enter(root, *, restart=False, live=False):
    args = SimpleNamespace(live=live, installed=True)
    with installed.deployment(root / "fake", root, args, None, restart=("fake", None) if restart else None):
        pytest.fail("No real launch permitted")


def test_windows_database_uses_registered_paths_and_rechecks_ownership(monkeypatch):
    import ntpath
    from pathlib import PureWindowsPath

    from tests import materials_live

    windows = SimpleNamespace(name="nt", path=ntpath)
    for module in (installed.state, installed.runtime_paths):
        monkeypatch.setattr(module, "os", windows)
        monkeypatch.setattr(module, "Path", PureWindowsPath)
    root = PureWindowsPath("C:/isolated/stack")
    home = root / "home"
    db = installed.state.io_directory(home / "data/profile") / "materials.sqlite3"
    assert db.parents[3] != root

    def stale(stack):
        assert stack == root
        raise ValueError("stale registration")

    monkeypatch.setitem(installed._INITIALIZED, root, ())
    monkeypatch.setattr(installed, "_identity", stale)
    with pytest.raises(ValueError, match="stale registration"):
        installed.rebuild_target(None, "", db)

    monkeypatch.setattr(installed.state, "state_dir", lambda config, *, base: (config, base))
    monkeypatch.setattr(installed.state, "read_state", lambda _: {"endpoints": {"gateway": "test"}})
    inputs, _ = materials_live._runtime(db, "test")
    assert inputs == (home / "config/vastarmorai.json", home / "state")


def test_import_preflight_rejects_unsealed_mismatched_or_processed_fixtures(workspace):
    from tests import materials_exchange as exchange
    from tests.validation_report import digest_file

    root, _ = workspace
    identity = installed._prepare_profile(root, False)
    env = installed.model_presets.environment(root / "profile")
    env.update(VASTARMORAI_HOME=str(root / "home"), TMPDIR=str(root), TMP=str(root), TEMP=str(root))
    config = installed._check_profile(root, env, identity)
    target = installed.state.data_dir(config, base=root / "home/data") / "materials.sqlite3"
    working = exchange.initialize(root.parent / "source").path
    frozen = working.parent / "frozen.sqlite3"
    exchange.export_database(working, frozen)
    exports = root.parent / "exchange"
    exchange.create(exports, "f" * 40)
    processed = exports / "materials.sqlite3"
    for source, digest, complete, reason in (
        (working, digest_file(working), True, "导出"),
        (frozen, "0" * 64, True, "摘要"),
        (frozen, digest_file(frozen), False, "范围"),
        (processed, digest_file(processed), True, "已含"),
    ):
        before = digest_file(source)
        with pytest.raises(ValueError, match=reason):
            installed._import_snapshot(root / "fake", root, env, identity, source, target,
                                       frozen_sha256=digest, complete=complete)
        assert not target.exists() and digest_file(source) == before


def test_untrusted_or_existing_directory_is_never_adopted(workspace):
    root, outside = workspace
    with pytest.raises((OSError, ValueError)):
        _enter(outside / "stack")
    root.mkdir()
    with pytest.raises(FileExistsError):
        _enter(root)
    with pytest.raises((OSError, ValueError)):
        _enter(root, restart=True)
    assert not list(root.iterdir())


@pytest.mark.parametrize("change", ["registration", "handoff", "HOME", "XDG_CONFIG_HOME", "VASTARMORAI_HOME",
                                    "TEMP", "redirect", "hardlink", "replace"])
def test_cannot_redirect_between_version_and_initialize(workspace, monkeypatch, change):
    root, outside = workspace
    commands = []

    def version(cli, command, cwd, env):
        commands.append(command)
        if change == "registration":
            _register(Path(env["HOME"]), outside / "registered")
        elif change == "redirect":
            try:
                (root / "home/data/corpus").symlink_to(outside, target_is_directory=True)
            except OSError:
                pytest.skip("No directory symlink support")
        elif change == "hardlink":
            sibling = root / "other"
            sibling.write_bytes(b"private")
            (root / "home/config/vastarmorai-secrets.json").hardlink_to(sibling)
        elif change == "replace":
            (root / "home/state").rename(root / "original")
            (root / "home/state").mkdir()
        else:
            key = "_VASTARMORAI_HOME_HANDOFF" if change == "handoff" else change
            env[key] = str(outside)
        return "test 0.21.0"

    monkeypatch.setattr(installed.smoke, "command", version)
    with pytest.raises(ValueError):
        _enter(root, live=True)
    assert commands == [["--Version"]]


def test_probe_checks_resolver_in_child_before_initialization(workspace, monkeypatch):
    root, outside = workspace
    run = subprocess.run

    def redirected(*args, **kwargs):
        kwargs["env"] = {**kwargs["env"], "VASTARMORAI_HOME": str(outside / "registered")}
        return run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", redirected)
    with pytest.raises(ValueError, match="child resolved"):
        _enter(root)


@pytest.mark.parametrize("case", ["return", "registration", "directory"])
def test_post_initialize_mutation_prevents_followup_writes(workspace, monkeypatch, case):
    root, outside = workspace

    def initialize(cli, command, cwd, env):
        assert command == ["--Initialize"]
        if case == "return":
            return str(outside / "registered/config/vastarmorai.json")
        if case == "registration":
            _register(root / "profile", outside / "registered")
        else:
            (root / "home/config").rename(root / "saved")
            (root / "home/config").mkdir()
        return str(installed.smoke.profile_config(env))

    monkeypatch.setattr(installed.smoke, "command", initialize)
    with pytest.raises(ValueError):
        _enter(root)
    assert not installed._INITIALIZED


def test_new_children_ignore_parent_binding_and_only_reuse_original_profiles(workspace, monkeypatch):
    root, outside = workspace
    monkeypatch.chdir(outside)
    monkeypatch.setattr(tempfile, "tempdir", str(outside))
    for key in ("HOME", "USERPROFILE", "TEMP", "TMPDIR", "XDG_CONFIG_HOME", "VASTARMORAI_HOME"):
        monkeypatch.setenv(key, str(outside))
    monkeypatch.setenv("_VASTARMORAI_HOME_HANDOFF", str(outside))
    commands = []

    def initialize(cli, command, cwd, env):
        assert command == ["--Initialize"]
        assert "_VASTARMORAI_HOME_HANDOFF" not in env
        assert Path(env["HOME"]) == cwd / "profile" and Path(env["TMPDIR"]) == cwd
        config = installed.smoke.profile_config(env)
        assert config == cwd / "home/config/vastarmorai.json"
        commands.append(cwd)
        if not config.exists():
            config.write_text('{"mcpServers":[]}', encoding="utf-8")
        return f"{config}\n"

    def stop(_count):
        raise InterruptedError("synthetic stop")

    def attempt(path, restart=False):
        with pytest.raises(InterruptedError, match="synthetic stop"):
            _enter(path, restart=restart)

    monkeypatch.setattr(installed.smoke, "command", initialize)
    monkeypatch.setattr(installed.smoke, "deployment_ports", stop)
    with runtime.bind_home(internal=True) as parent:
        assert parent.home == outside
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(attempt, (root, root.with_name("other"))))
        attempt(root, restart=True)
        (root / "home/data").rename(root / "swapped")
        (root / "home/data").mkdir()
        with pytest.raises(ValueError, match="restart"):
            _enter(root, restart=True)
        assert commands.count(root) == 2 and len(commands) == 3
        assert runtime.paths() == parent


@pytest.mark.parametrize("failure", [InterruptedError(), subprocess.TimeoutExpired("probe", 15)])
def test_probe_failure_never_launches(workspace, monkeypatch, failure):
    root, _ = workspace

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(type(failure)):
        _enter(root)


def test_replayed_workspace_marker_and_linked_parent_are_not_authority(workspace):
    root, outside = workspace
    copied = root.parent.parent / "copied"
    copied.mkdir()
    marker = ".vastarmorai-test"
    (copied / marker).write_bytes((root.parent / marker).read_bytes())
    with pytest.raises(ValueError, match="workspace"):
        _enter(copied / "stack")
    assert not (copied / "stack").exists()
    alias = root.parent.parent / "alias"
    try:
        alias.symlink_to(root.parent, target_is_directory=True)
    except OSError:
        pytest.skip("No directory symlink support")
    with pytest.raises(ValueError):
        _enter(alias / root.name)
    assert not root.exists()


def test_resolver_success_does_not_authorize_later_env_change(workspace, monkeypatch):
    root, outside = workspace
    run = subprocess.run

    def tamper(*args, **kwargs):
        result = run(*args, **kwargs)
        kwargs["env"]["VASTARMORAI_HOME"] = str(outside / "registered")
        return result

    monkeypatch.setattr(subprocess, "run", tamper)
    with pytest.raises(ValueError, match="profile changed"):
        _enter(root)


def test_unexpected_data_directory_prevents_writes(workspace, monkeypatch):
    root, outside = workspace

    def initialize(cli, command, cwd, env):
        assert command == ["--Initialize"]
        config = installed.smoke.profile_config(env)
        config.write_bytes((installed.smoke.PROJECT / "vastarmorai.json").read_bytes())
        return str(config)

    monkeypatch.setattr(installed.smoke, "command", initialize)
    monkeypatch.setattr(installed.smoke, "deployment_ports", range)
    monkeypatch.setattr(installed.state, "data_dir", lambda *_, **__: outside / "registered/data")
    args = SimpleNamespace(hybrid=True, latency=False, full_update=False, models_root=root, llama_install=root)
    with pytest.raises(ValueError, match="data directory"):
        with installed.deployment(root / "fake", root, args, None):
            pytest.fail("No real launch permitted")
