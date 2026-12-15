"""Public portable CLI contract, independent of local services."""
from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from vastarmorai_service_manager import __version__, cli, state, ui_assets


@pytest.mark.parametrize("argv", [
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
    for flag in ("Help", "Version", "Start", "Stop", "Restart", "Status", "Doctor", "Logs",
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
