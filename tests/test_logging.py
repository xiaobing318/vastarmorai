from __future__ import annotations

import json
import logging
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import psutil

from vastarmorai_service_manager import cli, processes, state
from vastarmorai_service_manager.logging_utils import close_logger, create_role_logger, prune_logs
from vastarmorai_service_manager.supervisor import Supervisor
import vastarmorai_service_manager.logging_utils as logging_utils


def test_log_directory_preflight_keeps_doctor_read_only_and_checks_a_real_write(tmp_path):
    target = tmp_path / "new" / "logs"
    logging_utils.check_log_directory(target)
    assert not target.parent.exists()
    logging_utils.check_log_directory(target, verify_write=True)
    assert target.is_dir()
    assert list(target.iterdir()) == []


def test_stat_access_failure_is_not_treated_as_a_missing_log_directory(tmp_path, monkeypatch):
    target = tmp_path / "denied"
    preflight_path = state.io_directory(target)
    original_stat = Path.stat

    def denied(path, *args, **kwargs):
        if path == preflight_path:
            raise PermissionError("stat denied")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)
    with pytest.raises(PermissionError, match="stat denied"):
        logging_utils.check_log_directory(target)


def test_role_log_contains_context_timezone_and_full_original_exception_chain(tmp_path: Path) -> None:
    logger = create_role_logger(tmp_path, "run-trace", "supervisor", {})
    try:
        logger.info("模型索引完成 count=%d", 7)
        try:
            try:
                raise ValueError("input token=synthetic-inner-token")
            except ValueError as error:
                raise RuntimeError("startup --api-key synthetic-outer-token failed") from error
        except RuntimeError:
            logger.exception("启动阶段失败 stage=llama")
    finally:
        close_logger(logger)
        close_logger(logger)
    content = (tmp_path / "run-trace" / "supervisor.log").read_text(encoding="utf-8")
    assert "模型索引完成 count=7" in content
    assert "runId=run-trace role=supervisor pid=" in content
    assert re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}[+-]\d{2}:\d{2}", content)
    assert "Traceback (most recent call last):" in content
    assert "ValueError: input token=synthetic-inner-token" in content
    assert "RuntimeError: startup --api-key synthetic-outer-token failed" in content
    assert content.count("The above exception was the direct cause") == 1
    assert "[REDACTED]" not in content
    assert not logger.propagate
    assert not logger.handlers


def test_real_rotation_is_bounded_and_utf8(tmp_path: Path) -> None:
    logger = create_role_logger(tmp_path, "run-rotate", "gateway", {"maxBytes": 300, "backupCount": 2})
    try:
        for index in range(30):
            logger.info("请求完成 requestId=%s status=200 中文", index)
    finally:
        close_logger(logger)
    files = sorted((tmp_path / "run-rotate").glob("gateway.log*"))
    assert len(files) == 3
    assert {path.name for path in files} == {"gateway.log", "gateway.log.1", "gateway.log.2"}
    assert "requestId=29" in files[0].read_text(encoding="utf-8")
    assert all("status=200 中文" in path.read_text(encoding="utf-8") for path in files)


@pytest.mark.parametrize(
    "text",
    [
        "--token synthetic-token --port 8282",
        "--password=synthetic-password mode=serve",
        'api_key="synthetic quoted value" status=200',
        "OPENAI_API_KEY=synthetic-env-value stage=start",
        "AUTH_TOKEN='synthetic env token value'",
        "Authorization: Bearer synthetic-auth-value\nstatus=200",
        "Authorization=Bearer synthetic-inline-value status=200",
        "Cookie: session=synthetic-cookie-value; preference=example",
        "headers={'Authorization': 'Bearer synthetic-dict-value', 'Accept': 'text/plain'}",
        'headers={"Cookie": "session=synthetic-json-value"}',
        "upstream=https://user:synthetic-url-value@example.test/health",
        "print_info: LF token = 42 '<synthetic>'",
        "print_info: FIM PRE token = 42 '<synthetic>'",
        "load: control-looking token:     42 '<synthetic>' was not control-type",
        "load: control token:     42 '<synthetic>' is not marked as EOG",
        "[child_pid=42 role=llama stderr] print_info: BOS token = 42 '<synthetic>'",
    ],
)
def test_explicit_diagnostic_text_is_written_unchanged(tmp_path: Path, text: str) -> None:
    logger = create_role_logger(tmp_path, "original-diagnostic", "llama", {})
    try:
        logger.info("%s", text)
        logger.info("%s", text)
    finally:
        close_logger(logger)
    content = (tmp_path / "original-diagnostic" / "llama.log").read_text(encoding="utf-8")
    assert content.count(text) == 2
    assert "[REDACTED]" not in content


def test_numeric_diagnostic_and_generated_log_context_are_preserved() -> None:
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "password=42 repeated=42", (), None)
    record.created = datetime(2026, 11, 5, 11, 57, 42, 957000, timezone.utc).timestamp()
    record.process = 42
    formatter = logging_utils._RoleFormatter("run-42", "role-42")
    result = formatter.format(record)
    timestamp = datetime.fromtimestamp(record.created).astimezone().isoformat(timespec="milliseconds")
    assert result == (
        f"{timestamp} INFO runId=run-42 role=role-42 pid=42 "
        "password=42 repeated=42"
    )


def _age_run(directory: Path, age_days: int = 40, *, active: bool = False, identity: dict | None = None) -> None:
    old = time.time() - age_days * 86400
    marker = directory / ".vastarmorai-log-run.json"
    value = json.loads(marker.read_text(encoding="utf-8"))
    value["createdAt"] = old
    if identity is not None:
        value["supervisor"] = identity
    elif not active:
        # Model a finished supervisor whose PID was reused by this test process.
        value["supervisor"]["createTime"] -= age_days * 86400
    marker.write_text(json.dumps(value), encoding="utf-8")
    for path in directory.iterdir():
        os.utime(path, (old, old))
    os.utime(directory, (old, old))


def _make_old_run(root: Path, run_id: str, age_days: int = 40, *, active: bool = False) -> Path:
    logger = create_role_logger(root, run_id, "supervisor", {})
    logger.info("completed")
    close_logger(logger)
    directory = root / run_id
    _age_run(directory, age_days, active=active)
    return directory


def test_shared_logs_preserve_other_configuration_live_supervisor(tmp_path: Path) -> None:
    # Two configurations share log_dir but supply only their own current runId.
    # Real, independent PIDs reproduce Linux unlink behavior without open files.
    first = _make_old_run(tmp_path, "configuration-a", active=True)
    second = _make_old_run(tmp_path, "configuration-b", active=True)
    stale = _make_old_run(tmp_path, "finished-configuration")
    child = subprocess.Popen(
        [sys.executable, "-B", "-c", "import sys; sys.stdin.readline()"],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        process = psutil.Process(child.pid)
        identity = {
            "pid": process.pid,
            "createTime": process.create_time(),
            "executable": os.path.normcase(os.path.realpath(process.exe())),
        }
        _age_run(first, identity=identity)
        prune_logs(tmp_path, 30, active_run_ids=[second.name])
        assert (first / "supervisor.log").is_file()
        assert (second / "supervisor.log").is_file()
        assert not stale.exists()
    finally:
        if child.stdin is not None:
            child.stdin.close()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)
    # Once that exact supervisor exits, retention can collect its old logs.
    prune_logs(tmp_path, 30, active_run_ids=[second.name])
    assert not first.exists()
    assert second.exists()


def test_rootlauncher_keeps_supervisor_identity_and_creation_timestamp(tmp_path: Path) -> None:
    directory = _make_old_run(tmp_path, "existing-supervisor", active=True)
    marker_path = directory / ".vastarmorai-log-run.json"
    initial = marker_path.read_bytes()
    initial_modified = marker_path.stat().st_mtime_ns
    logger = create_role_logger(tmp_path, directory.name, "rootlauncher", {})
    close_logger(logger)
    assert marker_path.read_bytes() == initial
    assert marker_path.stat().st_mtime_ns == initial_modified
    original = json.loads(initial)
    logger = create_role_logger(tmp_path, directory.name, "supervisor", {})
    close_logger(logger)
    updated = json.loads(marker_path.read_text(encoding="utf-8"))
    assert updated["createdAt"] == original["createdAt"]
    assert updated["supervisor"] == original["supervisor"]


@pytest.mark.parametrize("identity", [None, {}, {"pid": True}, {"pid": -1}])
def test_prune_preserves_unknown_supervisor_identity(tmp_path: Path, identity: dict | None) -> None:
    directory = _make_old_run(tmp_path, "unknown-supervisor")
    marker = directory / ".vastarmorai-log-run.json"
    value = json.loads(marker.read_text(encoding="utf-8"))
    value["supervisor"] = identity
    marker.write_text(json.dumps(value), encoding="utf-8")
    old = time.time() - 40 * 86400
    os.utime(marker, (old, old))
    os.utime(directory, (old, old))
    prune_logs(tmp_path, 30)
    assert (directory / "supervisor.log").exists()


def test_prune_preserves_inaccessible_supervisor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = _make_old_run(tmp_path, "inaccessible-supervisor")
    def denied(pid):
        raise psutil.AccessDenied(pid)
    monkeypatch.setattr(logging_utils.psutil, "Process", denied)
    prune_logs(tmp_path, 30)
    assert (directory / "supervisor.log").exists()


@pytest.mark.parametrize("executable", ["", "relative/path"])
def test_prune_retains_unverifiable_live_executable(tmp_path, monkeypatch, executable):
    directory = _make_old_run(tmp_path, "live-process", active=True)
    process = psutil.Process()
    monkeypatch.setattr(logging_utils.psutil, "Process", lambda pid: SimpleNamespace(
        create_time=process.create_time, exe=lambda: executable, is_running=lambda: True,
    ))
    prune_logs(tmp_path, 30)
    assert (directory / "supervisor.log").exists()


@pytest.mark.parametrize("field", ["createdAt", "createTime"])
@pytest.mark.parametrize("value", [0, -1, float("-inf"), 10**400, 253_402_300_799],
                         ids=["zero", "negative", "infinite", "huge", "future"])
def test_prune_retains_invalid_timestamps_and_cleans_other_runs(tmp_path, field, value):
    directory = _make_old_run(tmp_path, "broken-time")
    stale = _make_old_run(tmp_path, "finished")
    marker = directory / ".vastarmorai-log-run.json"
    data = json.loads(marker.read_text(encoding="utf-8"))
    target = data if field == "createdAt" else data["supervisor"]
    target[field] = value
    old = marker.stat().st_mtime
    marker.write_text(json.dumps(data), encoding="utf-8")
    os.utime(marker, (old, old))
    os.utime(directory, (old, old))
    prune_logs(tmp_path, 30)
    assert (directory / "supervisor.log").exists()
    assert not stale.exists()


def test_prune_keeps_runs_with_unbounded_retention(tmp_path):
    directory = _make_old_run(tmp_path, "retained")
    prune_logs(tmp_path, 10**400)
    assert (directory / "supervisor.log").exists()


def test_prune_isolates_inaccessible_run(tmp_path, monkeypatch):
    directory = _make_old_run(tmp_path, "locked")
    stale = _make_old_run(tmp_path, "finished")
    lstat = Path.lstat

    def denied(path):
        if path.name == directory.name:
            raise PermissionError("run metadata is unavailable")
        return lstat(path)

    monkeypatch.setattr(Path, "lstat", denied)
    prune_logs(tmp_path, 30)
    assert (directory / "supervisor.log").exists()
    assert not stale.exists()


@pytest.mark.parametrize("name", ["keep.txt", "foreign.log", "gateway.log.01", "llama.log.101"])
def test_prune_retains_entire_run_with_unrecognized_file(tmp_path, name):
    directory = _make_old_run(tmp_path, "foreign-file")
    (directory / name).write_text("keep", encoding="utf-8")
    _age_run(directory)
    stale = _make_old_run(tmp_path, "known-roles")
    for logfile in ("launcher.log", "gateway.log.1", "llama.log.100", "embedding.log", "vastarmorai-mcp-test-2.log.20"):
        (stale / logfile).touch()
    _age_run(stale)
    prune_logs(tmp_path, 30)
    assert (directory / "supervisor.log").is_file()
    assert (directory / name).read_text(encoding="utf-8") == "keep"
    assert not stale.exists()


def test_prune_only_stale_owned_inactive_runs(tmp_path: Path) -> None:
    stale = _make_old_run(tmp_path, "old-owned")
    active = _make_old_run(tmp_path, "old-active")
    recent = _make_old_run(tmp_path, "recent-owned", age_days=29)
    changed = _make_old_run(tmp_path, "old-still-writing")
    (changed / "supervisor.log").write_text("recent write", encoding="utf-8")
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("user file", encoding="utf-8")
    prune_logs(tmp_path, 30, active_run_ids=["old-active"])
    assert not stale.exists()
    assert active.exists() and recent.exists() and changed.exists()
    assert (unrelated / "keep.txt").read_text(encoding="utf-8") == "user file"


def test_prune_retains_invalid_markers_and_nested_directories(tmp_path: Path) -> None:
    invalid = _make_old_run(tmp_path, "invalid-marker")
    (invalid / ".vastarmorai-log-run.json").write_text('{"application":"other"}', encoding="utf-8")
    nested = _make_old_run(tmp_path, "nested-content")
    (nested / "unexpected").mkdir()
    (nested / "unexpected" / "keep.txt").write_text("keep", encoding="utf-8")
    prune_logs(tmp_path, 30)
    assert invalid.exists() and nested.exists()


def _symlink_or_skip(link: Path, target: Path, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError as error:
        pytest.skip(f"Symlink creation is unavailable on this host: {error}")


def test_prune_never_follows_linked_run_directory(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    outside = _make_old_run(tmp_path / "outside", "outside-run")
    link = logs / "outside-run"
    _symlink_or_skip(link, outside, directory=True)
    prune_logs(logs, 30)
    assert link.is_symlink()
    assert (outside / "supervisor.log").exists()


def test_prune_preserves_marked_run_containing_link(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    directory = _make_old_run(logs, "linked-file")
    outside = tmp_path / "outside.txt"
    outside.write_text("do not delete", encoding="utf-8")
    _symlink_or_skip(directory / "outside.log", outside)
    old = time.time() - 40 * 86400
    os.utime(directory, (old, old))
    prune_logs(logs, 30)
    assert directory.exists()
    assert outside.read_text(encoding="utf-8") == "do not delete"


def test_prune_never_follows_linked_root(tmp_path: Path) -> None:
    target = tmp_path / "real-logs"
    outside = _make_old_run(target, "old-real-run")
    link = tmp_path / "linked-logs"
    _symlink_or_skip(link, target, directory=True)
    prune_logs(link, 30)
    assert outside.exists()


def test_prune_never_follows_linked_parent(tmp_path: Path) -> None:
    target = tmp_path / "real-parent"
    outside = _make_old_run(target / "logs", "old-real-child")
    link = tmp_path / "linked-parent"
    _symlink_or_skip(link, target, directory=True)
    prune_logs(link / "logs", 30)
    assert outside.exists()


def test_reparse_point_attribute_is_respected_without_symlink_privileges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = _make_old_run(tmp_path, "junction-like-run")
    original_lstat = Path.lstat
    def reparse_lstat(path: Path):
        if path == state.io_directory(directory):
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x400)
        return original_lstat(path)
    monkeypatch.setattr(Path, "lstat", reparse_lstat)
    prune_logs(tmp_path, 30)
    assert (directory / "supervisor.log").exists()
    with pytest.raises(OSError, match="越界"):
        create_role_logger(tmp_path, "junction-like-run", "gateway", {})


def test_permission_failure_is_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def deny_open(*args, **kwargs):
        raise PermissionError("access denied password=synthetic-permission-value")
    monkeypatch.setattr(logging_utils, "_RoleRotatingHandler", deny_open)
    with pytest.raises(OSError, match="无法创建或写入日志目录.*access denied password=synthetic-permission-value"):
        create_role_logger(tmp_path, "read-only-run", "supervisor", {})


def test_create_refuses_existing_unowned_or_linked_directory(tmp_path: Path) -> None:
    unowned = tmp_path / "unowned"
    unowned.mkdir()
    with pytest.raises(OSError, match="拒绝接管"):
        create_role_logger(tmp_path, "unowned", "gateway", {})
    for run_id in ("../outside", "bad/name", "..", "x:y"):
        with pytest.raises(ValueError):
            create_role_logger(tmp_path, run_id, "gateway", {})


def test_logger_rejects_existing_hardlink_without_writing(tmp_path):
    close_logger(create_role_logger(tmp_path, "marked", "supervisor", {}))
    outside = tmp_path / "outside.txt"
    outside.write_text("private")
    (tmp_path / "marked/gateway.log").hardlink_to(outside)
    with pytest.raises((ValueError, OSError)):
        create_role_logger(tmp_path, "marked", "gateway", {})
    assert outside.read_text() == "private"


def test_log_path_error_is_explicit(tmp_path: Path) -> None:
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("occupied", encoding="utf-8")
    with pytest.raises(OSError, match="无法创建或写入日志目录"):
        create_role_logger(blocked, "run-fail", "supervisor", {})


def test_handler_failure_reports_original_write_error_without_replaying_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    logger = create_role_logger(tmp_path, "write-failure", "supervisor", {})
    handler = logger.handlers[0]
    def fail(_record: logging.LogRecord) -> bool:
        raise OSError("disk is full token=synthetic-write-error-value")
    monkeypatch.setattr(handler, "shouldRollover", fail)
    try:
        logger.error("record-that-cannot-be-written")
    finally:
        close_logger(logger)
    error_output = capsys.readouterr().err
    assert "日志写入失败" in error_output
    assert "disk is full token=synthetic-write-error-value" in error_output
    assert "record-that-cannot-be-written" not in error_output


def _make_supervisor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Supervisor:
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    raw = json.loads((Path(__file__).resolve().parents[1] / "vastarmorai.json").read_text(encoding="utf-8"))
    config = SimpleNamespace(path=state.default_config_path(), log_dir=state.paths().state / "logs", raw=raw)
    return Supervisor(config)


@pytest.mark.parametrize("failure", [None, "llama", "embedding"])
@pytest.mark.parametrize("smt", [1, 2])
def test_model_cpu_policy_is_confined_to_the_two_children(tmp_path, monkeypatch, failure, smt):
    from vastarmorai_service_manager import model_cpu, resource_capability

    supervisor = _make_supervisor(tmp_path, monkeypatch)
    supervisor.directory.mkdir(parents=True)
    monkeypatch.setattr(supervisor, "checkpoint", lambda: None)
    monkeypatch.setattr(supervisor, "persist", lambda **_: None)
    monkeypatch.setattr(resource_capability, "allow_at_launch", lambda _: True)
    monkeypatch.delenv("HSA_OVERRIDE_CPU_AFFINITY_DEBUG", raising=False)
    cores = tuple(tuple(range(i * smt, (i + 1) * smt)) for i in range(24))
    policy = model_cpu.Partition(cores[:12], cores[12:19])
    supervisor.cpu_partition = policy
    calls = []

    def spawn(args, *, name, env, cpus, **_):
        calls.append((name, args, env.get("HSA_OVERRIDE_CPU_AFFINITY_DEBUG"), cpus))
        if cpus and name == failure:
            raise processes.AffinityUnavailable("unavailable")
        return SimpleNamespace()

    monkeypatch.setattr(processes, "spawn_owned", spawn)
    try:
        command = ["llama-server"]
        supervisor.spawn("llama", command, tmp_path)
        assert calls[0] == ("llama", ["llama-server", "--threads", "12"], "0", policy.cpus("llama"))
        if failure == "llama":
            assert calls[1] == ("llama", command, None, ())
            assert supervisor.cpu_partition is None
        supervisor.spawn("gateway", ["gateway"], tmp_path)
        assert calls[-1] == ("gateway", ["gateway"], None, ())
        cache = supervisor.directory / "embedding-cache"
        cache.mkdir()
        if failure == "embedding":
            with pytest.raises(processes.AffinityUnavailable):
                supervisor.spawn("embedding", command, tmp_path, embedding_cache=cache)
        else:
            supervisor.spawn("embedding", command, tmp_path, embedding_cache=cache)
        assert calls[-1] == (("embedding", command, None, ()) if failure == "llama" else
                             ("embedding", ["llama-server", "--threads", "7"], "0", policy.cpus("embedding")))
        assert command == ["llama-server"] and "HSA_OVERRIDE_CPU_AFFINITY_DEBUG" not in os.environ
    finally:
        for job in supervisor.jobs.values():
            job.close()
        for logger in supervisor.loggers.values():
            close_logger(logger)


@pytest.mark.parametrize("level", ["INFO", "WARNING", "ERROR"])
def test_supervisor_masks_llama_api_keys_and_preserves_child_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, level: str,
) -> None:
    supervisor = _make_supervisor(tmp_path, monkeypatch)
    supervisor.directory.mkdir(parents=True)
    supervisor.config.raw["logging"]["level"] = level
    monkeypatch.setattr(processes, "WindowsJob", SimpleNamespace)
    monkeypatch.setattr(supervisor, "checkpoint", lambda: None)
    monkeypatch.setattr(supervisor, "persist", lambda **_: None)
    original = ["llama-server", "--api-key", "synthetic-argv-value", "--api_key=synthetic-inline", "--token=42"]
    visible = ["llama-server", "--api-key", "<redacted>", "--api_key=<redacted>", "--token=42"]
    child = SimpleNamespace()

    def spawn(argv, *, on_created, on_output, **_):
        assert argv == original
        on_created({"pid": 42})
        on_output("stdout", "stdout api_key=synthetic-stdout-value")
        on_output("stderr", "stderr token=synthetic-stderr-value")
        on_output("stderr", "ERROR: child failed")
        on_output("stderr", "Traceback (most recent call last):")
        return child

    monkeypatch.setattr(processes, "spawn_owned", spawn)
    try:
        assert supervisor.spawn("llama", original, tmp_path) is child
    finally:
        for logger in supervisor.loggers.values():
            close_logger(logger)
    content = (supervisor.config.log_dir / supervisor.run_id / "llama.log").read_text(encoding="utf-8")
    assert (f"argv={visible}" in content) == (level == "INFO")
    assert "synthetic-argv-value" not in content and "synthetic-inline" not in content
    assert "[child_pid=42 role=llama stdout] stdout api_key=synthetic-stdout-value" in content
    assert "[child_pid=42 role=llama stderr] stderr token=synthetic-stderr-value" in content
    assert "[REDACTED]" not in content
    assert "ERROR: child failed" in content
    assert "Traceback (most recent call last):" in content


def test_supervisor_preserves_original_runtime_and_cleanup_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    supervisor = _make_supervisor(tmp_path, monkeypatch)
    monkeypatch.setattr(processes, "WindowsJob", lambda: SimpleNamespace(close=lambda: None))

    def fail_start():
        raise RuntimeError("startup api_key=synthetic-startup-value")

    def fail_cleanup():
        raise OSError("cleanup token=synthetic-cleanup-value")

    monkeypatch.setattr(supervisor, "start_services", fail_start)
    monkeypatch.setattr(supervisor, "shutdown", fail_cleanup)
    assert supervisor.run() == 1
    saved = state.read_state(supervisor.root)
    assert saved["error"] == "startup api_key=synthetic-startup-value"
    assert saved["cleanupError"] == "cleanup token=synthetic-cleanup-value"
    content = (supervisor.config.log_dir / supervisor.run_id / "supervisor.log").read_text(encoding="utf-8")
    assert "RuntimeError: startup api_key=synthetic-startup-value" in content
    assert "OSError: cleanup token=synthetic-cleanup-value" in content
    assert "vastarmorai: startup api_key=synthetic-startup-value" in capsys.readouterr().err


def test_cli_preserves_original_error_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_doctor(_):
        raise ValueError("invalid token=synthetic-cli-value")

    monkeypatch.setattr(cli, "doctor", fail_doctor)
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    assert cli.main(["--Doctor", "--RuntimeConfig", str(state.default_config_path())]) == 1
    assert "vastarmorai: invalid token=synthetic-cli-value" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX directory replacement with open logs")
def test_rollover_rechecks_directory_before_renaming_logs(tmp_path):
    logger = create_role_logger(tmp_path, "run", "gateway", {"maxBytes": 1, "backupCount": 1})
    try:
        logger.info("original")
        directory = tmp_path / "run"
        directory.rename(tmp_path / "saved")
        outside = tmp_path / "outside"
        outside.mkdir()
        directory.symlink_to(outside, target_is_directory=True)
        for name in ("gateway.log", "gateway.log.1"):
            (outside / name).write_text(name)
        logger.info("roll over")
        assert logger.handlers[0].write_failed
        assert {p.name: p.read_text() for p in outside.iterdir()} == {
            "gateway.log": "gateway.log", "gateway.log.1": "gateway.log.1",
        }
    finally:
        close_logger(logger)
