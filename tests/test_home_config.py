"""Linux desktop and terminal selection of the managed data directory."""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from vastarmorai_mcp_runtime.paths import bind_home, configured_home, home_environment, linux_home_file, paths
from vastarmorai_service_manager import cli, maintenance, state, update_package

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Requires native Linux user configuration")
HOME_KEY = "VASTARMORAI_HOME"
HANDOFF = "_VASTARMORAI_HOME_HANDOFF"


@pytest.fixture
def conf(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(HOME_KEY, str(tmp_path / "environment"))
    monkeypatch.delenv(HANDOFF, raising=False)
    for key in ("CONFIG", "DATA", "STATE", "CACHE"):
        monkeypatch.setenv(f"XDG_{key}_HOME", str(tmp_path / key.lower()))
    file = tmp_path / ".config/vastarmorai/vastarmorai.conf"
    file.parent.mkdir(parents=True)
    return file


def write_home(file, home):
    file.write_text(f"{HOME_KEY}={home}\n", encoding="utf-8")
    file.chmod(0o600)


def test_missing_file_preserves_environment_and_defaults(conf, tmp_path, monkeypatch):
    assert linux_home_file() == conf
    assert configured_home() is None
    assert paths().home == tmp_path / "environment"
    monkeypatch.setenv(HOME_KEY, "")
    assert paths().home == tmp_path / "data/vastarmorai"
    monkeypatch.setenv("XDG_DATA_HOME", "relative")
    assert paths().home == tmp_path / ".local/share/vastarmorai"


@pytest.mark.parametrize("terminal", [False, True])
def test_config_priority_and_readonly_queries(conf, tmp_path, monkeypatch, capsys, terminal):
    home = tmp_path / "中文 数据=1 $HOME"
    write_home(conf, home)
    if not terminal:
        monkeypatch.delenv(HOME_KEY)
    assert configured_home() == home
    assert cli.main(["--Status", "--Json"]) == 0
    assert json.loads(capsys.readouterr().out)["configPath"] == str(home / "config/vastarmorai.json")
    assert cli.main(["--Logs"]) == 0
    assert cli.main(["--Doctor"]) == 1
    old = tmp_path / "environment"
    assert cli.main(["--Status", "--RuntimeConfig", str(old / "config/vastarmorai.json")]) == 1
    assert not home.exists()
    assert not old.exists()
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("contents", [
    b"", b"UNKNOWN=/data", b"VASTARMORAI_HOME=", b"VASTARMORAI_HOME=relative",
    b"VASTARMORAI_HOME=~/data", b"VASTARMORAI_HOME=/", b"VASTARMORAI_HOME=/data/../other",
    b"VASTARMORAI_HOME=/bad\xff", b"VASTARMORAI_HOME=/bad\x00",
    b"VASTARMORAI_HOME=/one\nVASTARMORAI_HOME=/two",
])
def test_invalid_file_does_not_fall_back(conf, contents):
    conf.write_bytes(contents)
    conf.chmod(0o600)
    with pytest.raises(ValueError):
        paths()


def test_file_size_limit_in_bytes(conf, tmp_path):
    prefix = f"{HOME_KEY}={tmp_path}".encode()
    # Extra separators keep the path valid at the exact byte limit.
    suffix = "数据".encode()
    payload = prefix.ljust(8192 - len(suffix), b"/") + suffix
    conf.write_bytes(payload)
    conf.chmod(0o600)
    assert paths().home == tmp_path / "数据"
    conf.write_bytes(payload + b"\n")
    with pytest.raises(ValueError):
        paths()


def test_cli_ignores_invalid_file_only_for_standalone_commands(conf, tmp_path, monkeypatch, capsys):
    conf.write_text("invalid", encoding="utf-8")
    assert cli.main(["--Initialize"]) == 1
    assert conf.name in capsys.readouterr().err
    assert not (tmp_path / "environment").exists()
    assert cli.main(["--Help"]) == 0
    assert cli.main(["--Version"]) == 0
    package = tmp_path / "installer.deb"
    package.write_bytes(b"test")
    monkeypatch.setattr(update_package, "_deb_version", lambda path: "0.13.0")
    assert cli.main(["--VerifyPackage", "--Package", str(package), "--Sha256", update_package.digest(package)]) == 0


@pytest.mark.parametrize("kind", [
    "symlink", "dangling", "ancestor", "dangling_parent", "hardlink", "fifo", "owner", "group", "other",
])
def test_unsafe_file_never_overrides_or_falls_back(conf, tmp_path, kind, monkeypatch):
    target = tmp_path / "target"
    write_home(conf, tmp_path / "selected")
    if kind in {"ancestor", "dangling_parent"}:
        conf.parent.rename(target)
        conf.parent.symlink_to(target if kind == "ancestor" else tmp_path / "missing")
    elif kind == "hardlink":
        target.hardlink_to(conf)
    elif kind in {"symlink", "dangling", "fifo"}:
        conf.rename(target)
        if kind == "fifo":
            os.mkfifo(conf)
        else:
            conf.symlink_to(target if kind == "symlink" else tmp_path / "missing")
    elif kind == "owner":
        other = os.getuid() + 1
        monkeypatch.setattr(os, "getuid", lambda: other)
        monkeypatch.setattr(os, "geteuid", lambda: other)
    else:
        conf.chmod(0o620 if kind == "group" else 0o602)
    with pytest.raises(ValueError):
        paths()


def test_atomic_replacement_during_open_does_not_select_environment(conf, tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    replacement = conf.with_suffix(".new")
    write_home(conf, first)
    write_home(replacement, second)
    original = os.open

    def replace_then_open(path, *args, **kwargs):
        if Path(path).name == conf.name and replacement.exists():
            replacement.replace(conf)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", replace_then_open)
    assert paths().home == second
    assert not replacement.exists()


def test_continuous_atomic_replacement_retries_without_fallback(conf, tmp_path, monkeypatch):
    write_home(conf, tmp_path / "first")
    original = Path.lstat
    retired = []

    def replace_during_lookup(path):
        if path != conf:
            return original(path)
        with path.open("rb") as stream:
            replacement = conf.with_suffix(".new")
            write_home(replacement, tmp_path / "next")
            replacement.replace(conf)
            info = os.fstat(stream.fileno())
            retired.append(info.st_nlink)
            return info

    monkeypatch.setattr(Path, "lstat", replace_during_lookup)
    with pytest.raises(ValueError, match="读取期间发生变化"):
        paths()
    assert retired == [0, 0, 0]
    assert not (tmp_path / "environment").exists()


def test_process_snapshot_and_one_shot_handoff(conf, tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    write_home(conf, first)
    monkeypatch.setenv(HANDOFF, os.environ[HOME_KEY])
    with bind_home() as user:
        assert user.home == first
        assert HANDOFF not in os.environ
        replacement = conf.with_suffix(".new")
        write_home(replacement, second)
        replacement.replace(conf)
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(paths).result() == user
        child = home_environment({}, internal=True)
        assert child == {HOME_KEY: str(first), HANDOFF: str(first)}
        assert home_environment(child) == {HOME_KEY: str(first)}
        assert HANDOFF in child
        assert paths(second).home == second

    for key, value in child.items():
        monkeypatch.setenv(key, value)
    with bind_home(internal=True) as inherited:
        assert inherited.home == first
        assert HANDOFF not in os.environ
    with bind_home(internal=True) as fresh:
        assert fresh.home == second
    monkeypatch.setenv(HANDOFF, str(second))
    with pytest.raises(ValueError), bind_home(internal=True):
        pytest.fail("Mismatched handoff accepted")


def test_cli_pins_config_before_start_and_releases_it_on_exit(conf, tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    write_home(conf, first)
    monkeypatch.setenv(HANDOFF, os.environ[HOME_KEY])

    def start(config, **kwargs):
        assert HANDOFF not in os.environ
        assert config == first / "config/vastarmorai.json"
        write_home(conf, second)
        assert paths().home == first
        return 0

    monkeypatch.setattr(cli, "start", start)
    assert cli.main(["--Start"]) == 0
    assert paths().home == second


def test_maintenance_requires_matching_record_and_handoff(conf, tmp_path, monkeypatch):
    first, second = tmp_path / "original", tmp_path / "new"
    config = first / "config/vastarmorai.json"
    record = {"home": str(first), "runtimeConfig": str(config)}
    write_home(conf, second)
    child = maintenance._environment(record, None)
    assert child[HANDOFF] == child[HOME_KEY] == str(first)
    with pytest.raises(ValueError):
        maintenance._environment({**record, "home": str(second)}, None)

    state.write_json(tmp_path / "request.json", {
        "home": str(first), "config": str(config), "purge": False, "operation": "remove", "package": None,
    })
    seen = []
    monkeypatch.setattr(maintenance, "_handoff", lambda folder, error: seen.append(error))
    monkeypatch.setattr(maintenance, "_maintain", lambda *args: seen.append(paths().home))
    monkeypatch.setenv(HOME_KEY, str(first))
    assert maintenance._run(tmp_path) == 1  # A legacy helper cannot override the new setting.
    assert "不一致" in seen.pop()
    monkeypatch.setenv(HANDOFF, child[HANDOFF])
    assert maintenance._run(tmp_path) == 0
    assert seen == [first] and paths().home == second
    assert not first.exists() and not second.exists()
