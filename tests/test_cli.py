"""Public CLI contract, independent of local services."""
from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from vastarmorai_service_manager import __version__, cli, state, ui_assets


@pytest.mark.parametrize("argv", [
    ["--VerifyPackage"], ["--VerifyPackage", "--Package", "test", "--Sha256", "bad"],
    ["--VerifyPackage", "--Package", "test", "--Sha256", "1" * 64, "--Tag", "bad"],
    ["--Status", "--Tag", "vastarmorai-v0.12.0"], ["--VerifyPackage", "--Package", "test"],
    ["--ImportLegacy"], ["--Initialize", "--RuntimeConfig", "bad"], ["--ImportLegacy", "a", "--Start"],
    ["--LegacyStateDir", "x", "--Status"], ["--ImportLegacy", "a", "--Detach"],
    ["start"], ["status", "--json"], ["--start"], ["--Star"], ["--Action", "Start"],
    ["--version"], ["--config", "x"], ["--Help", "--Start"], ["--Help", "--Help"],
    ["--Version", "--RuntimeConfig", "x"], ["--Help", "--Json"], ["-h"], ["--"],
    ["--Start", "--"], ["--Start", "--Detach", "--Detach"], ["--Start", "--Start"],
    ["--Start", "--Restart"], ["--Start", "--RuntimeConfig=x"], ["--Doctor", "--RuntimeConfig"],
    ["--Status", "--RuntimeConfig", "--Stop x"], ["--Status", "--RuntimeConfig", "-"],
    ["--RuntimeConfig", "x"], ["--RuntimeConfig", "--Status"], ["--Status", "--RuntimeConfig", ""],
    ["--RuntimeConfig", "x", "--Logs", "--RuntimeConfig", "y"], ["--Detach"],
    ["--Status", "--Detach"], ["--InstallDir", "x", "--Version"], ["--Check"],
    ["--Logs", "--RunId", "a" * 32], ["--Stop", "--RunId", "bad"],
    ["--Logs", "--Lines", "0"], ["--Logs", "--Lines", "-1"], ["--Logs", "--Lines", "1_0"],
    ["--Logs", "--Lines", str(sys.maxsize + 1)], ["--Logs", "--Role", "../bad"],
    ["--Status", "--Follow"], ["--Logs", "--Json"], [""], [" "], ["--Start", ""],
])
def test_bad_arguments_rejected_before_accessing_services(argv, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid command reached the service layer")

    monkeypatch.setattr(state, "canonical_config", unexpected)
    assert cli.main(argv) == 2
    captured = capsys.readouterr()
    assert not captured.out and "vastarmorai-cli" in captured.err


def test_help_and_version_are_standalone(capsys):
    assert cli.main(["--Help"]) == 0
    help_text = capsys.readouterr().out
    for flag in ("Help", "Version", "VerifyPackage", "Package", "Sha256", "Tag", "Initialize", "ImportLegacy", "LegacyStateDir", "Start", "Stop", "Restart", "Status", "Doctor", "Logs",
                 "RuntimeConfig", "Detach", "RunId", "Json", "Role", "Lines", "Follow"):
        assert "--" + flag in help_text
    assert "--Action" not in help_text and "--config" not in help_text
    assert cli.main(["--Version"]) == 0
    assert capsys.readouterr().out == f"vastarmorai-cli {__version__}\n"


@pytest.mark.parametrize(("argv", "detach", "restart"), [
    ([], False, False),
    (["--Start"], False, False),
    (["--Detach", "--Start"], True, False),
    (["--Restart", "--Detach"], True, True),
])
def test_default_config_and_foreground_selection(argv, detach, restart, tmp_path, monkeypatch):
    received = []
    monkeypatch.setattr(cli, "start", lambda *args, **kwargs: received.append((args, kwargs)) or 0)
    monkeypatch.chdir(tmp_path)
    assert cli.main(argv) == 0
    assert received == [((state.default_config_path().resolve(),), {"detach": detach, "restart": restart})]


@pytest.mark.parametrize("raises", [False, True])
def test_double_click_failure_prompt_uses_original_arguments(monkeypatch, raises):
    prompts = []

    def failing_start(*args, **kwargs):
        if raises:
            raise OSError("no model")
        return 1

    monkeypatch.setattr(cli, "start", failing_start)
    monkeypatch.setattr(cli, "_double_clicked", lambda args: not args)
    monkeypatch.setattr("builtins.input", prompts.append)
    assert cli.main(["--Start"]) == 1
    assert not prompts
    assert cli.main([]) == 1
    assert len(prompts) == 1


def test_status_stop_and_logs_survive_invalid_config(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VASTARMORAI_STATE_DIR", "用户 状态")
    config = tmp_path / "service with spaces.json"
    config.write_text("not valid json", encoding="utf-8")
    args = ["--RuntimeConfig", config.name]
    assert cli.main(["--Status", "--Json", *args]) == 0
    captured = capsys.readouterr()
    assert not captured.err
    assert json.loads(captured.out) == {"status": "stopped", "configPath": str(config.resolve())}
    assert cli.main([*args, "--Stop", "--RunId", "b" * 32]) == 0
    assert cli.main(["--Logs", "--Role", "vastarmorai-mcp-websearch", *args]) == 0
    assert not (tmp_path / "用户 状态").exists()
    assert os.environ["VASTARMORAI_STATE_DIR"] == "用户 状态"


def test_log_follow_stops_without_stopping_the_service(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VASTARMORAI_STATE_DIR", str(tmp_path / "state"))
    config = tmp_path / "instance.json"
    directory = state.state_dir(config)
    state.write_state(directory, {"runId": "a" * 32, "logDirectory": str(tmp_path)})
    path = tmp_path / "launcher.log"
    path.write_text("old\nfirst\n", encoding="utf-8")
    sleeps = 0

    def on_poll(_):
        nonlocal sleeps
        if sleeps:
            raise KeyboardInterrupt
        with path.open("a", encoding="utf-8") as stream:
            stream.write("new\n")
        sleeps += 1

    monkeypatch.setattr(cli.time, "sleep", on_poll)
    assert cli.main(["--Logs", "--Follow", "--Role", "launcher", "--Lines", "1",
                     "--RuntimeConfig", str(config)]) == 130
    lines = capsys.readouterr().out.splitlines()
    assert "old" not in lines and lines[-2:] == ["first", "new"]
    assert state.read_state(directory)["runId"] == "a" * 32
    assert not state.stop_requested(directory, "a" * 32)


def test_restart_holds_ui_read_lock_during_handoff(tmp_path, monkeypatch):
    events = []

    @contextmanager
    def asset_lease():
        events.append("checked")
        try:
            yield
        finally:
            events.append("released")

    def restart(path: Path, *, detach: bool, restart: bool):
        assert path == tmp_path and detach and restart
        events.append("handoff")
        raise RuntimeError("startup failure")

    monkeypatch.setattr(ui_assets, "ui_read_lock", asset_lease)
    monkeypatch.setattr(cli, "_start_with_assets", restart)
    with pytest.raises(RuntimeError, match="startup failure"):
        cli.start(tmp_path, detach=True, restart=True)
    assert events == ["checked", "handoff", "released"]


def test_initialize_and_import_select_distinct_paths(tmp_path, monkeypatch, capsys):
    from vastarmorai_service_manager import installation, migration

    selected = tmp_path / "配置" / "vastarmorai.json"
    calls = []
    monkeypatch.setattr(installation, "initialize", lambda: selected)
    monkeypatch.setattr(migration, "import_legacy",
                        lambda path, **kw: calls.append((path, kw)) or selected)
    assert cli.main(["--Initialize"]) == 0
    assert capsys.readouterr().out.strip() == str(selected)
    assert cli.main(["--ImportLegacy", "旧 版本"]) == 0
    assert cli.main(["--RuntimeConfig", "custom.json", "--ImportLegacy", "old", "--LegacyStateDir", "state"]) == 0
    assert calls == [
        (Path("旧 版本"), {"config_path": None, "state_root": None}),
        (Path("old"), {"config_path": Path("custom.json"), "state_root": Path("state")}),
    ]


def test_verify_package_checks_digest_before_metadata(tmp_path, monkeypatch, capsys):
    from vastarmorai_service_manager import update_package

    path = tmp_path / ("installer.msi" if os.name == "nt" else "installer.deb")
    path.write_bytes(b"test")
    digest = update_package.digest(path)
    inspected = []
    reader = "_msi_version" if os.name == "nt" else "_deb_version"
    monkeypatch.setattr(update_package, reader, lambda path: inspected.append(path) or "0.12.1")
    args = ["--VerifyPackage", "--Package", str(path), "--Sha256"]
    assert cli.main([*args, "0" * 64]) == 1
    assert not inspected
    assert cli.main([*args, digest, "--Tag", "vastarmorai-v0.12.0"]) == 1
    assert cli.main([*args, digest.upper(), "--Tag", "vastarmorai-v0.12.1"]) == 0
    assert capsys.readouterr().out == f"vastarmorai 0.12.1 x86_64  SHA-256 {digest}\n"


@pytest.mark.parametrize("value", [None, "", "../用户 状态"])
def test_detached_child_resolves_same_state_root(tmp_path, monkeypatch, value):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(state, "application_root", lambda: tmp_path)
    key = "VASTARMORAI_STATE_DIR"
    if value is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, value)
    config = tmp_path / "service.json"
    expected = state.state_dir(config)
    env = dict(os.environ)
    cli._normalize_state_override(env)
    assert (key in env) == bool(value)
    monkeypatch.setattr(os, "environ", env)
    monkeypatch.chdir(tmp_path.parent)
    assert state.state_dir(config) == expected


def test_stop_failure_is_reported_but_does_not_poison_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_STATE_DIR", str(tmp_path))
    config = tmp_path / "config.json"
    directory = state.state_dir(config)
    run_id = "a" * 32
    state.write_state(directory, {"runId": run_id, "supervisor": {}, "status": "running"})
    original = state.request_stop

    def reject(root, identifier):
        original(root, identifier)
        current = state.read_state(root)
        current["stopError"] = "网关未确认排空"
        state.write_state(root, current)
        (root / "stop-request.json").unlink()

    monkeypatch.setattr(state, "request_stop", reject)
    with pytest.raises(RuntimeError, match="网关未确认排空"):
        cli.stop(config, timeout=1, expected_run_id=run_id)

    def running(_):
        assert state.stop_requested(directory, run_id)
        state.finish_state(directory, state.read_state(directory))
        return True

    monkeypatch.setattr(state, "request_stop", original)
    monkeypatch.setattr(cli.processes, "is_alive", running)
    monkeypatch.setattr(cli.processes, "identity_state", lambda *_: "dead")
    assert cli.stop(config, timeout=1, expected_run_id=run_id) == 0
