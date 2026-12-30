"""Public CLI contract, independent of local services."""
from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from vastarmorai_mcp_runtime.paths import home_environment, home_lease
from vastarmorai_service_manager import __version__, cli, installation, state, ui_assets


@pytest.mark.parametrize("argv", [
    ["--VerifyPackage"], ["--VerifyPackage", "--Package", "test", "--Sha256", "bad"],
    ["--VerifyPackage", "--Package", "test", "--Sha256", "1" * 64, "--Tag", "bad"],
    ["--Status", "--Tag", "vastarmorai-v0.12.0"], ["--VerifyPackage", "--Package", "test"],
    ["--ImportLegacy"], ["--ImportLegacy", "old"], ["--Initialize", "--RuntimeConfig", "bad"], ["--ImportLegacy", "a", "--Start"],
    ["--ImportMaterials"], ["--ImportMaterials", ""], ["--ImportMaterials", "a", "--Start"],
    ["--ImportMaterials", "a", "--ImportMaterials", "b"], ["--ImportMaterials", "a", "--Json"],
    ["--Replace"], ["--Stop", "--Replace"], ["--ImportMaterials", "a", "--Replace", "--Replace"],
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


def test_help_and_version_are_standalone(capsys, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", "invalid/relative")
    assert cli.main(["--Help"]) == 0
    help_text = capsys.readouterr().out
    for flag in ("Help", "Version", "VerifyPackage", "Package", "Sha256", "Tag", "Initialize", "Start", "Stop", "Restart", "Status", "Doctor", "Logs",
                 "RuntimeConfig", "Detach", "RunId", "Json", "Role", "Lines", "Follow", "ImportMaterials", "Replace"):
        assert "--" + flag in help_text
    assert "--ImportLegacy" not in help_text and "--LegacyStateDir" not in help_text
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
    home = tmp_path / "用户 数据"
    monkeypatch.setenv("VASTARMORAI_HOME", str(home))
    config = state.default_config_path()
    config.parent.mkdir(parents=True)
    config.write_text("not valid json", encoding="utf-8")
    args = ["--RuntimeConfig", str(config.relative_to(tmp_path))]
    assert cli.main(["--Status", "--Json", *args]) == 0
    captured = capsys.readouterr()
    assert not captured.err
    assert json.loads(captured.out) == {"status": "stopped", "configPath": str(config.resolve())}
    assert cli.main([*args, "--Stop", "--RunId", "b" * 32]) == 0
    assert cli.main(["--Logs", "--Role", "vastarmorai-mcp-websearch", *args]) == 0
    assert not (home / "state").exists()
    assert os.environ["VASTARMORAI_HOME"] == str(home)


@pytest.mark.parametrize("command", ["--Status", "--Doctor", "--Logs"])
def test_readonly_commands_never_initialize_home(tmp_path, monkeypatch, command):
    home = tmp_path / "absent"
    monkeypatch.setenv("VASTARMORAI_HOME", str(home))
    assert cli.main([command]) == int(command == "--Doctor")
    assert not home.exists()


@pytest.mark.parametrize("command", ["--Start", "--Restart", "--Stop", "--Status", "--Doctor", "--Logs"])
def test_cli_rejects_unmanaged_paths_before_writes(tmp_path, monkeypatch, command):
    home = tmp_path / "user"
    monkeypatch.setenv("VASTARMORAI_HOME", str(home))
    for config in (tmp_path / "external.json", home / "config/custom.json",
                   home / "config/profiles" / ("b" * 24) / "vastarmorai.json"):
        assert cli.main([command, "--RuntimeConfig", str(config)]) == 1
    assert not home.exists()


def test_managed_debug_log_omits_sse_payloads_but_keeps_warnings(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("VASTARMORAI_LOG_LEVEL", "DEBUG")
    stream = logging.getLogger("sse_starlette.sse")
    with caplog.at_level(logging.DEBUG, logger=stream.name):
        assert cli.main(["_mcp", "--service-id", "vastarmorai-mcp-materials", "--type", "materials",
                         "--run-directory", str(tmp_path)]) == 1
        stream.debug("chunk: %s", "sample-response-data")
        stream.warning("sample-transport-warning")
        assert "sample-response-data" not in caplog.text
        assert "sample-transport-warning" in caplog.text


def test_private_roles_reject_unmanaged_paths_before_using_home(tmp_path, monkeypatch):
    home = tmp_path / "user"
    monkeypatch.setenv("VASTARMORAI_HOME", str(home))
    outside = str(tmp_path / "external.json")
    assert cli.main(["_supervisor", "--config", outside, "--run-id", "a" * 32]) == 1
    assert cli.main(["_gateway", "--config", outside, "--llama-url", "http://127.0.0.1:1"]) == 1
    assert cli.main(["_mcp", "--service-id", "vastarmorai-mcp-materials", "--type", "materials",
                     "--run-directory", str(tmp_path)]) == 1
    assert not home.exists()


def test_source_and_installed_cannot_launch_same_config_twice(tmp_path, monkeypatch):
    from vastarmorai_service_manager import config

    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    path = installation.initialize()
    instance = config.load_config(path, validate_files=False, validate_mcp_files=False)
    record = {"runId": "a" * 32, "configPath": str(path), "supervisor": cli.processes.identity(os.getpid())}
    state.write_state(state.state_dir(path), record)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(config, "load_config", lambda *args, **kw: instance)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *args, **kw: pytest.fail("duplicate launch"))
    with pytest.raises(RuntimeError, match="已经运行"):
        cli._start_with_assets(state.default_config_path(), detach=True, restart=False)
    assert state.read_state(state.state_dir(path)) == record


def test_rejects_runtime_log_redirects(tmp_path, monkeypatch, capsys):
    home = tmp_path / "user"
    monkeypatch.setenv("VASTARMORAI_HOME", str(home))
    config = state.default_config_path()
    root = state.state_dir(config)
    marker = {"runId": "a" * 32, "configPath": str(config), "logDirectory": str(tmp_path)}
    (tmp_path / "launcher.log").write_text("private")
    for name in ("last-run.json", "runtime.json"):
        state.write_json(root / name, marker)
        assert cli.main(["--Logs"]) == 1
    assert cli.main(["--Status"]) == 1
    assert "private" not in capsys.readouterr().out
    directory = home / "state/logs" / marker["runId"]
    directory.mkdir(parents=True)
    marker["logDirectory"] = str(directory)
    state.write_state(root, marker)
    (directory / "launcher.log").hardlink_to(tmp_path / "launcher.log")
    assert cli.main(["--Logs"]) == 1
    assert "private" not in capsys.readouterr().out
    (directory / "launcher.log").unlink()
    directory.rmdir()
    try:
        directory.symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
    else:
        assert cli.main(["--Logs"]) == 1
        assert "private" not in capsys.readouterr().out


def test_log_follow_stops_without_stopping_the_service(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    config = state.default_config_path()
    directory = state.state_dir(config)
    logs = tmp_path / "state/logs" / ("a" * 32)
    logs.mkdir(parents=True)
    state.write_state(directory, {"runId": "a" * 32, "configPath": str(config), "logDirectory": str(logs)})
    path = logs / "launcher.log"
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
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    config = state.default_config_path()
    events = []

    @contextmanager
    def asset_lease():
        events.append("checked")
        try:
            yield
        finally:
            events.append("released")

    def restart(path: Path, *, detach: bool, restart: bool):
        assert path == config and detach and restart
        with pytest.raises(RuntimeError), home_lease(exclusive=True):
            pytest.fail("launcher released its home during handoff")
        events.append("handoff")
        raise RuntimeError("startup failure")

    monkeypatch.setattr(ui_assets, "ui_read_lock", asset_lease)
    monkeypatch.setattr(installation, "prepare_config", lambda path: events.append("prepared"))
    monkeypatch.setattr(cli, "_start_with_assets", restart)
    with pytest.raises(RuntimeError, match="startup failure"):
        cli.start(config, detach=True, restart=True)
    assert events == ["checked", "prepared", "handoff", "released"]
    with home_lease(exclusive=True):
        pass


def test_initialize_selects_managed_configuration(tmp_path, monkeypatch, capsys):
    selected = tmp_path / "配置" / "vastarmorai.json"
    monkeypatch.setattr(installation, "initialize", lambda: selected)
    assert cli.main(["--Initialize"]) == 0
    assert capsys.readouterr().out.strip() == str(selected)
    assert cli.build_parser().parse_args(["--Logs", "--Role", "embedding"]).role == "embedding"


@pytest.mark.parametrize(("hybrid", "available", "device", "message"), [
    (True, True, "gpu", "llama-fit-params"), (True, True, "cpu", "仅使用 CPU"),
    (True, False, "gpu", "WARN 嵌入模型不可用"), (False, False, "gpu", "INFO 已停用混合检索"),
])
def test_doctor_checks_embedding_without_starting_or_writing(tmp_path, monkeypatch, capsys, hybrid, available,
                                                             device, message):
    from tests.fixtures.setup import sandbox
    from vastarmorai_service_manager import lifecycle_gate

    user = sandbox(tmp_path, monkeypatch)
    config = installation.initialize()
    raw = state.read_json(config)
    raw["materialsSync"]["hybrid"] = hybrid
    raw["embeddingServer"]["device"] = device
    for service in raw["mcpServers"]:
        service["enabled"] = False
    state.write_json(config, raw)
    executable = user.home / "llama.cpp-bin/bin" / ("llama-server.exe" if os.name == "nt" else "llama-server")
    executable.parent.mkdir(parents=True)
    executable.touch(mode=0o700)
    models = user.home / "ModelsData/TransformerModels"
    from tests.customer_stack import SMARTXH_FILES

    for name in (*SMARTXH_FILES,
                 "Qwen3-VL-Embedding-8B/Qwen3-VL-Embedding-8B.Q8_0.gguf",
                 "Qwen3-VL-Embedding-8B/Qwen3-VL-Embedding-8B.mmproj-Q8_0.gguf"):
        if available or name.startswith("SmartXH/"):
            (models / name).parent.mkdir(parents=True, exist_ok=True)
            (models / name).touch()
    monkeypatch.setattr(lifecycle_gate, "_installed", lambda: False)
    monkeypatch.setattr(ui_assets, "require_ui_assets", lambda: None)
    monkeypatch.setattr(cli.processes.psutil, "net_connections", lambda kind: [])
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: pytest.fail("doctor started a process"))
    before = {path: path.read_bytes() for path in user.home.rglob("*") if path.is_file()}
    assert cli.main(["--Doctor"]) == 0
    output = capsys.readouterr().out
    assert message in output
    if available:
        assert "OK 嵌入模型预设" in output and "Qwen3-VL-Embedding-8B.embedding.json" in output
    assert {path: path.read_bytes() for path in user.home.rglob("*") if path.is_file()} == before


def test_verify_package_checks_digest_before_metadata(tmp_path, monkeypatch, capsys):
    from vastarmorai_service_manager import update_package

    monkeypatch.setenv("VASTARMORAI_HOME", "invalid/relative")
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


@pytest.mark.parametrize("value", [None, "", "用户 数据"])
def test_detached_child_resolves_same_state_root(tmp_path, monkeypatch, value):
    monkeypatch.chdir(tmp_path)
    key = "VASTARMORAI_HOME"
    monkeypatch.setenv("LOCALAPPDATA" if os.name == "nt" else "XDG_DATA_HOME", str(tmp_path))
    if value is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, str(tmp_path / value) if value else "")
    config = state.default_config_path()
    expected = state.state_dir(config)
    original = dict(os.environ)
    env = home_environment(original)
    assert original == dict(os.environ)
    assert env[key] == str(state.paths().home)
    monkeypatch.setattr(os, "environ", env)
    monkeypatch.chdir(tmp_path.parent)
    assert state.state_dir(config) == expected


def test_stop_failure_is_reported_but_does_not_poison_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    config = state.default_config_path()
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


def test_runtime_io_and_locks_reject_redirected_parent(tmp_path):
    outside = tmp_path / "outside"
    root = tmp_path / "state" / "profile"
    (outside / "profile").mkdir(parents=True)
    try:
        root.parent.symlink_to(outside, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        pytest.skip("Windows symlink creation requires privileges")
    sentinel = outside / "profile" / "stop-request.json"
    sentinel.write_text('{"runId":"active"}')
    with pytest.raises(ValueError, match="链接"):
        state.stop_request(root, "active")
    with pytest.raises(ValueError, match="链接"):
        state.write_state(root, {"runId": "active"})
    with pytest.raises(ValueError, match="链接"), state.LauncherLock(root):
        pytest.fail("redirected lock acquired")
    with pytest.raises(ValueError, match="链接"):
        state.finish_state(root, {"runId": "active"}, locked=True)
    assert list(sentinel.parent.iterdir()) == [sentinel]
    assert sentinel.read_text() == '{"runId":"active"}'


def test_status_displays_only_setup_location(monkeypatch, capsys):
    from vastarmorai_service_manager.admin_setup import CODE_NAME

    config = state.default_config_path()
    root = state.state_dir(config)
    run_id = "a" * 32
    state.write_state(root, {"runId": run_id, "supervisor": {}, "status": "running"})
    monkeypatch.setattr(cli.processes, "is_alive", lambda _: True)
    monkeypatch.setattr(cli.processes, "identity_state", lambda _: "alive")
    code = root / run_id / CODE_NAME
    code.parent.mkdir(mode=0o700)
    code.write_text("must-never-be-shown")
    assert cli.status(config) == 0
    output = capsys.readouterr().out
    assert str(code) in output and "must-never-be-shown" not in output
    assert cli.status(config, json_output=True) == 0
    output = capsys.readouterr().out
    assert json.loads(output)["adminSetupCodePath"] == str(code) and "must-never-be-shown" not in output
    code.unlink()
    assert cli.status(config, json_output=True) == 0
    assert "adminSetupCodePath" not in json.loads(capsys.readouterr().out)
