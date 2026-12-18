"""Role logs with original diagnostics and conservative log retention."""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import tempfile
import time
import uuid
from collections.abc import Iterable
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

import psutil

from vastarmorai_mcp_runtime.paths import checked_path, paths

from .providers import is_service_id
from .state import io_directory

_MARKER = ".vastarmorai-log-run.json"
_APPLICATION = "vastarmorai"
_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")
_LOG_FILENAME = re.compile(r"([^.]+)\.log(?:\.(?:[1-9][0-9]?|100))?")


class _RoleFormatter(logging.Formatter):
    def __init__(self, run_id: str, role: str) -> None:
        super().__init__(
            f"%(asctime)s %(levelname)s runId={run_id} role={role} pid=%(process)d %(message)s"
        )

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        return datetime.fromtimestamp(record.created).astimezone().isoformat(timespec="milliseconds")


def recorded_log_directory(config: Path, record: dict) -> Path:
    """A runtime record may identify a run, but cannot select where to read files."""
    run_id = record.get("runId")
    if (record.get("configPath") != str(config) or not isinstance(run_id, str)
            or not re.fullmatch("[0-9a-f]{32}", run_id)):
        raise RuntimeError("日志运行记录与当前配置不匹配")
    expected = paths().state / "logs" / run_id
    if record.get("logDirectory") != str(expected):
        raise RuntimeError("日志目录与当前运行实例不匹配")
    return checked_path(expected)


def log_opener(name: str, flags: int) -> int:
    """Check the opened file on every append, including opens after rotation."""
    checked_path(Path(name))
    fd = os.open(name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0), 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError(f"日志必须是独立的常规文件：{name}")
        if os.name != "nt":
            os.fchmod(fd, 0o600)
        return fd
    except BaseException:
        os.close(fd)
        raise


class _RoleRotatingHandler(RotatingFileHandler):
    def _open(self):
        return open(self.baseFilename, self.mode, encoding=self.encoding, errors=self.errors, opener=log_opener)

    def doRollover(self) -> None:
        # The standard handler renames and deletes backups before reopening the log.
        checked_path(Path(self.baseFilename))
        for index in range(1, self.backupCount + 1):
            checked_path(Path(f"{self.baseFilename}.{index}"))
        super().doRollover()

    def handleError(self, record: logging.LogRecord) -> None:
        # Keep the write failure visible without recursively logging or replaying
        # a record that could itself have caused the formatting failure.
        import sys

        self.write_failed = True
        error = sys.exc_info()[1]
        try:
            sys.stderr.write(f"vastarmorai 日志写入失败：{self.baseFilename}: {error}\n")
        except Exception:
            pass


def _is_linklike(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _has_linklike_ancestor(path: Path) -> bool:
    return any(_is_linklike(candidate) for candidate in (path, *path.parents))


def check_log_directory(directory: Path, *, verify_write: bool = False) -> None:
    """Inspect the configured log root. Restart also verifies an actual log write."""
    root = io_directory(directory)
    if os.name == "nt" and any(len(part.encode("utf-16-le", "surrogatepass")) > 2 * 255 for part in root.parts[1:]):
        raise ValueError("Windows 日志路径的单个名称不能超过 255 个 UTF-16 代码单元")
    parent = root
    while True:
        try:
            info = parent.stat()
            break
        except FileNotFoundError:
            if parent == parent.parent:
                raise
            parent = parent.parent
    if not stat.S_ISDIR(info.st_mode) or not os.access(parent, os.W_OK | os.X_OK):
        raise ValueError(f"日志目录不可写：{directory}")
    if _has_linklike_ancestor(root):
        raise ValueError(f"日志根目录不能是符号链接或 junction：{directory}")
    if verify_write:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        probe = Path(tempfile.mkdtemp(prefix=".vastarmorai-log-check-", dir=root))
        try:
            with tempfile.TemporaryFile(dir=probe) as stream:
                stream.write(b"vastarmorai\n")
        finally:
            probe.rmdir()


def _component(value: str, name: str) -> str:
    if not isinstance(value, str) or not _COMPONENT.fullmatch(value):
        raise ValueError(f"日志 {name} 仅允许 1–128 位字母、数字、下划线、连字符")
    return value


def _valid_timestamp(value: object) -> bool:
    # Compare without coercing potentially huge JSON integers to floats.
    # Run timestamps are positive Unix seconds before 10000-01-01 UTC.
    return type(value) in (int, float) and 0 < value < 253_402_300_800


def valid_log_marker(value: object, run_id: str) -> bool:
    return (
        isinstance(value, dict)
        and value.get("application") == _APPLICATION
        and type(value.get("formatVersion")) is int and value["formatVersion"] == 1
        and value.get("runId") == run_id
        and _valid_timestamp(value.get("createdAt"))
    )


def _read_marker(directory: Path) -> dict | None:
    marker = directory / _MARKER
    if _is_linklike(marker):
        return None
    try:
        info = marker.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 4096:
            return None
        value = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return value if valid_log_marker(value, directory.name) else None


def _same_direct_child(path: Path, root: Path) -> bool:
    return not _is_linklike(path) and path.resolve().parent == root


def _supervisor_identity() -> dict:
    try:
        process = psutil.Process(os.getpid())
        executable = process.exe()
        if not executable or not os.path.isabs(executable):
            raise OSError("supervisor 可执行路径不可确认")
        return {
            "pid": process.pid,
            "createTime": process.create_time(),
            "executable": os.path.normcase(os.path.realpath(executable)),
        }
    except (psutil.Error, OSError) as error:
        raise OSError(f"无法记录 supervisor 进程身份：{error}") from error


def _supervisor_may_be_alive(marker: dict) -> bool:
    """Retain the run unless its recorded supervisor is definitely gone."""
    identity = marker.get("supervisor")
    if not isinstance(identity, dict):
        return True
    pid = identity.get("pid")
    created = identity.get("createTime")
    executable = identity.get("executable")
    if (
        not isinstance(pid, int) or isinstance(pid, bool) or pid < 1
        or not _valid_timestamp(created) or created > time.time()
        or not isinstance(executable, str) or not executable or not os.path.isabs(executable)
    ):
        return True
    try:
        process = psutil.Process(pid)
        actual_created = process.create_time()
        if not _valid_timestamp(actual_created) or actual_created > time.time():
            return True
        if abs(actual_created - created) > 0.001:
            return False
        actual_executable = process.exe()
        if not actual_executable or not os.path.isabs(actual_executable):
            return True
        if os.path.normcase(os.path.realpath(actual_executable)) != os.path.normcase(os.path.realpath(executable)):
            return False
        return process.is_running()
    except psutil.ZombieProcess:
        return True
    except psutil.NoSuchProcess:
        return False
    except (psutil.Error, OSError, ValueError, OverflowError):
        # AccessDenied and transient inspection failures cannot prove termination.
        return True


def _write_marker(directory: Path, marker: dict) -> None:
    temporary = directory / f".{_MARKER}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            if os.name != "nt":
                os.chmod(temporary, 0o600)
            json.dump(marker, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        target = directory / _MARKER
        if _is_linklike(target):
            raise OSError("日志实例标记不能是符号链接或 junction")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def create_role_logger(
    log_dir: Path, run_id: str, role: str, settings: dict
) -> logging.Logger:
    """Open a UTF-8 private log before starting services, or fail explicitly."""
    run_id = _component(run_id, "runId")
    role = _component(role, "role")
    level_name = str(settings.get("level", "INFO")).upper()
    level = logging.getLevelNamesMapping().get(level_name)
    if level not in (logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL):
        raise ValueError(f"不支持的日志级别：{level_name}")
    max_bytes = settings.get("maxBytes", 10 * 1024 * 1024)
    backups = settings.get("backupCount", 5)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValueError("日志 maxBytes 必须是正整数")
    if isinstance(backups, bool) or not isinstance(backups, int) or backups < 1:
        raise ValueError("日志 backupCount 必须是正整数")
    root = io_directory(Path(log_dir).expanduser().absolute())
    handler = None
    try:
        if _has_linklike_ancestor(root):
            raise OSError("日志根目录不能是符号链接或 junction")
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        root = root.resolve(strict=True)
        directory = root / run_id
        created = False
        try:
            directory.mkdir(mode=0o700)
            created = True
        except FileExistsError:
            pass
        if not _same_direct_child(directory, root) or not directory.is_dir():
            raise OSError("日志实例目录越界或不是普通目录")
        marker = (
            {"application": _APPLICATION, "formatVersion": 1, "runId": run_id, "createdAt": time.time()}
            if created else _read_marker(directory)
        )
        if marker is None:
            raise OSError("已有实例目录缺少有效的 vastarmorai 日志标记，拒绝接管")
        if role == "supervisor":
            marker["supervisor"] = _supervisor_identity()
        if created or role == "supervisor":
            _write_marker(directory, marker)
        logfile = directory / f"{role}.log"
        for candidate in (logfile, *(directory / f"{role}.log.{index}" for index in range(1, backups + 1))):
            if _is_linklike(candidate):
                raise OSError(f"日志文件不能是符号链接或 junction：{candidate.name}")
        handler = _RoleRotatingHandler(
            logfile, maxBytes=max_bytes, backupCount=backups, encoding="utf-8", errors="backslashreplace"
        )
        handler.setFormatter(_RoleFormatter(run_id, role))
        logger = logging.Logger(f"vastarmorai.{run_id}.{role}", level=level)
        logger.propagate = False
        logger.addHandler(handler)
        return logger
    except OSError as error:
        if handler is not None:
            handler.close()
        raise OSError(f"无法创建或写入日志目录 {root}：{error}") from error


def close_logger(logger: logging.Logger) -> None:
    """Flush and release role log handles, allowing repeated safe shutdown."""
    for handler in list(logger.handlers):
        try:
            handler.flush()
        finally:
            handler.close()
            logger.removeHandler(handler)


def capture_child_output(logger: logging.Logger, pid: int, role: str, stream: str, line: str) -> None:
    """Persist raw child output without applying the parent's event-level filter again."""
    record = logger.makeRecord(
        logger.name, logging.INFO, __file__, 0,
        "[child_pid=%s role=%s %s] %s", (pid, role, stream, line), None,
    )
    logger.handle(record)


def _owned_log_name(name: str) -> bool:
    if name == _MARKER:
        return True
    match = _LOG_FILENAME.fullmatch(name)
    if not match:
        return False
    role = match[1]
    return role in {"launcher", "supervisor", "gateway", "llama", "embedding"} or is_service_id(role)


def prune_logs(log_dir: Path, retention_days: int, active_run_ids: Iterable[str] = ()) -> None:
    """Delete only stale, marked, flat run directories without following links.

    Logs use a flat directory layout. Any unknown file, nested directory, reparse
    point, unmarked directory or concurrently modified entry is retained. A live
    supervisor is protected even when another configuration shares this root.
    Missing, invalid or unreadable supervisor identities are retained as well.
    """
    if isinstance(retention_days, bool) or not isinstance(retention_days, int) or retention_days < 1:
        raise ValueError("日志 retentionDays 必须是正整数")
    root = io_directory(Path(log_dir).expanduser().absolute())
    if not root.exists() or _has_linklike_ancestor(root):
        return
    root = root.resolve(strict=True)
    active = set(active_run_ids)
    now = time.time()
    retention_seconds = retention_days * 86400
    if retention_seconds >= now:
        return
    cutoff = now - retention_seconds
    for directory in root.iterdir():
        try:
            if directory.name in active or not _same_direct_child(directory, root) or not directory.is_dir():
                continue
            marker = _read_marker(directory)
            if marker is None or _supervisor_may_be_alive(marker):
                continue
            directory_info = directory.stat()
            entries = list(directory.iterdir())
            # Do not recursively delete anything: all owned log files are direct children.
            if any(not _owned_log_name(entry.name) or _is_linklike(entry) or not entry.is_file() for entry in entries):
                continue
            snapshots = [(entry, entry.stat()) for entry in entries]
            if any(info.st_nlink != 1 for _, info in snapshots):
                continue
            newest = max(
                float(marker["createdAt"]), directory_info.st_mtime,
                *(info.st_mtime for _, info in snapshots),
            )
            if not newest < cutoff:
                continue
            # Recheck identity and containment immediately before deletion.
            if not _same_direct_child(directory, root):
                continue
            current = directory.stat()
            if (current.st_dev, current.st_ino, current.st_mtime_ns) != (
                directory_info.st_dev, directory_info.st_ino, directory_info.st_mtime_ns
            ):
                continue
            if any(
                _is_linklike(entry) or entry.resolve().parent != directory
                or (entry.stat().st_dev, entry.stat().st_ino, entry.stat().st_mtime_ns)
                != (info.st_dev, info.st_ino, info.st_mtime_ns)
                for entry, info in snapshots
            ):
                continue
            # A different configuration may have started writing this directory.
            current_marker = _read_marker(directory)
            if current_marker != marker or _supervisor_may_be_alive(current_marker):
                continue
            # Keep the ownership marker until all log files have been removed.
            for entry, _ in sorted(snapshots, key=lambda item: item[0].name == _MARKER):
                if not _same_direct_child(directory, root) or _is_linklike(entry) or entry.resolve().parent != directory:
                    raise OSError("日志目录在清理期间发生变化")
                entry.unlink()
            directory.rmdir()
        except OSError:
            # Locked files and partial cleanup are recoverable on the next start.
            continue
