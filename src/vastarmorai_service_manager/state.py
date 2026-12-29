"""Per-configuration runtime state and cross-platform operation locks."""

from __future__ import annotations

import hashlib
from contextlib import nullcontext
import json
import os
import re
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from vastarmorai_mcp_runtime.paths import UserPaths, check_home as check_template_paths, checked_path, ordinary_path, paths


def application_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return paths().config / "vastarmorai.json"


def canonical_config(path: str | Path | None = None) -> Path:
    return Path(path or default_config_path()).expanduser().resolve()


def io_directory(path: Path) -> Path:
    """Allow long child filenames even when Windows system long paths are disabled."""
    if os.name != "nt":
        return path
    value = os.path.abspath(path)
    if value.startswith(("\\\\?\\", "\\\\.\\")):
        return Path(value)
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


def state_dir(config_path: str | Path, *, base: Path | None = None) -> Path:
    normalized = os.path.normcase(str(canonical_config(config_path)))
    key = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]
    root = base.expanduser().absolute() if base is not None else paths().state
    return checked_path(io_directory(root / key))


def checked_database(path: Path) -> Path:
    """SQLite can open its own journal and shared-memory sidecars on each connection."""
    path = checked_path(path.absolute())
    for suffix in ("-wal", "-shm", "-journal"):
        checked_path(path.with_name(path.name + suffix))
    return path


def checked_data_directory(directory: Path) -> Path:
    checked_path(directory / "admin-auth.json")
    checked_path(directory / "resource-monitor.json")
    for database in ("analytics.sqlite3", "sessions.sqlite3", "materials.sqlite3", "resources.sqlite3"):
        checked_database(directory / database)
    return directory


def data_dir(config_path: str | Path, *, base: Path | None = None) -> Path:
    return checked_data_directory(state_dir(config_path, base=base if base is not None else paths().data))


def check_home(user: UserPaths) -> None:
    root = application_root()
    check_template_paths(user, root / "defaults" if getattr(sys, "frozen", False) else root)


def require_managed_config(config: Path, user: UserPaths | None = None) -> Path:
    """Read the committed enrollment without initializing a home or recovering transactions."""
    user = user or paths()
    check_home(user)
    config = Path(config).expanduser().absolute()
    if os.name == "nt":
        candidate = ordinary_path(config)
        root = ordinary_path(user.config)
        if candidate.is_relative_to(root):
            config = user.config / candidate.relative_to(root)
    checked_path(config)
    if config == user.config / "vastarmorai.json":
        return config
    identifier = config.parent.name
    if (re.fullmatch("[0-9a-f]{24}", identifier)
            and config == user.config / "profiles" / identifier / "vastarmorai.json"):
        marker = read_json(checked_path(user.config / "layout.json")) or {}
        profiles = marker.get("profiles")
        expected = {name: str(getattr(user, name)) for name in ("config", "data", "state", "cache")}
        if (type(marker.get("layoutVersion")) is int and marker["layoutVersion"] == 1
                and marker.get("managedPaths") == expected and isinstance(profiles, dict)
                and isinstance(marker.get("defaultProfile"), str) and marker["defaultProfile"] in profiles
                and identifier != marker["defaultProfile"]):
            record = profiles.get(identifier)
            if (isinstance(record, dict) and record.get("config") == str(config)
                    and record.get("data") == str(data_dir(config, base=user.data))
                    and record.get("runtime") == str(state_dir(config, base=user.state))):
                return config
    raise ValueError(f"仅允许当前 VASTARMORAI_HOME 的默认配置或已登记的受管配置：{config}")


def require_run_directory(path: Path) -> Path:
    """Bind private service inputs to the current supervisor and its enrolled configuration."""
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("运行目录必须是绝对路径")
    directory = checked_path(io_directory(path))
    user = paths()
    if (directory.parent.parent != io_directory(user.state)
            or not re.fullmatch("[a-f0-9]{24}", directory.parent.name)
            or not re.fullmatch("[a-f0-9]{32}", directory.name)):
        raise ValueError("运行目录不属于当前 VASTARMORAI_HOME")
    record = read_json(checked_path(directory.parent / "runtime.json")) or {}
    if (record.get("runId") != directory.name or not isinstance(record.get("configPath"), str)
            or state_dir(require_managed_config(Path(record["configPath"]), user)) != directory.parent):
        raise ValueError("运行目录与当前实例不匹配")
    return directory


def read_json(path: Path) -> dict[str, Any] | None:
    deadline = time.monotonic() + 2
    while True:
        try:
            data = json.loads(checked_path(path.absolute()).read_text(encoding="utf-8"))
            break
        except FileNotFoundError:
            return None
        except PermissionError:
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)
    if not isinstance(data, dict):
        raise ValueError(f"运行记录必须是 JSON 对象：{path}")
    return data


def publish_new(source: Path, target: Path) -> None:
    """Atomically publish a staged file without replacing a concurrent creation."""
    if os.name == "nt":
        source.rename(target)
        return
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "renameat2"):
        raise OSError("当前文件系统不支持原子发布新文件")
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    # AT_FDCWD and RENAME_NOREPLACE prevent replacing a concurrent creation.
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(target))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path = checked_path(path.absolute())
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", errors="backslashreplace", newline="\n",
        prefix=".", suffix=".tmp", dir=path.parent, delete=False,
    )
    temporary = Path(stream.name)
    identity = None
    try:
        with stream:
            identity = os.fstat(stream.fileno())
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        deadline = time.monotonic() + 2
        while True:
            try:
                if not os.path.samestat(identity, checked_path(temporary).lstat()):
                    raise ValueError("运行记录暂存文件已被替换")
                os.replace(temporary, checked_path(path))
                return
            except PermissionError:
                if os.name != "nt" or time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
    except BaseException:
        try:
            if identity is not None and os.path.samestat(identity, checked_path(temporary).lstat()):
                temporary.unlink()
        except (OSError, ValueError):
            pass  # Never clean up an unverified replacement.
        raise


def read_state(root: Path) -> dict[str, Any] | None:
    return read_json(root / "runtime.json")


def write_state(root: Path, value: dict[str, Any]) -> None:
    write_json(root / "runtime.json", value)


def matches_state(root: Path, value: dict[str, Any]) -> bool:
    """Skip only an unchanged runtime file. Missing or damaged records need a fresh atomic write."""
    expected = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8", "backslashreplace")
    try:
        path = checked_path(root / "runtime.json")
        with path.open("rb") as stream:
            if stream.read(len(expected) + 1) != expected:
                return False
            return os.path.samestat(os.fstat(stream.fileno()), checked_path(path).lstat())
    except (FileNotFoundError, PermissionError):
        return False


class LauncherLock:
    """Keep the lock inode stable so waiting clients cannot lock a deleted file."""

    def __init__(self, root: Path, timeout: float = 15.0):
        self.root = root
        self.timeout = timeout
        self.stream = None

    def __enter__(self) -> "LauncherLock":
        path = checked_path(self.root.absolute() / "launcher.lock")
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        self.stream = os.fdopen(os.open(path, flags, 0o600), "a+b")
        info = os.fstat(self.stream.fileno())
        if info.st_nlink != 1 or not stat.S_ISREG(info.st_mode):
            self.stream.close()
            self.stream = None
            raise ValueError(f"运行锁不是独立的常规文件：{path}")
        if self.stream.seek(0, os.SEEK_END) == 0:
            self.stream.write(b"0")
            self.stream.flush()
        deadline = time.monotonic() + self.timeout
        while True:
            self.stream.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    self.stream.close()
                    self.stream = None
                    raise RuntimeError("另一个 vastarmorai 启停操作仍在进行") from None
                time.sleep(0.05)
        try:
            if not os.path.samestat(info, checked_path(path).lstat()):
                raise RuntimeError(f"运行锁已被替换：{path}")
            return self
        except BaseException:
            self.stream.close()
            self.stream = None
            raise

    def __exit__(self, *_: object) -> None:
        if self.stream is None:
            return
        self.stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()
        self.stream = None


def stop_request(root: Path, run_id: str) -> dict[str, Any] | None:
    request = read_json(root / "stop-request.json")
    return request if request and request.get("runId") == run_id else None


def request_stop(root: Path, run_id: str) -> None:
    existing = stop_request(root, run_id)
    if existing and existing != {"runId": run_id}:
        raise RuntimeError("维护停机已经提交，无法改为普通停机")
    write_json(root / "stop-request.json", {"runId": run_id})


def request_maintenance_stop(root: Path, run_id: str, token: str) -> None:
    """Publish under LauncherLock, serialized with release of the supervisor's write gate."""
    from . import lifecycle_gate

    request = {"runId": run_id, "token": token}
    command = {**request, "maintenance": True}
    existing = stop_request(root, run_id)
    if (existing and existing != command
            or read_json(root / "maintenance-request.json") != request
            or read_json(root / "maintenance-response.json") != {**request, "status": "ready"}
            or not lifecycle_gate.valid_transaction(token)):
        raise RuntimeError("维护事务已失效或排空确认不匹配，未提交停机")
    write_json(root / "stop-request.json", command)


def stop_requested(root: Path, run_id: str) -> bool:
    return stop_request(root, run_id) is not None


def _retire_file(path: Path) -> None:
    # Status/stop clients may still have this record open without delete sharing on Windows.
    deadline = time.monotonic() + 2
    while True:
        try:
            checked_path(path.absolute()).unlink(missing_ok=True)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (32, 33) or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def finish_state(root: Path, value: dict[str, Any], *, locked: bool = False) -> None:
    """Preserve diagnostics and only retire state belonging to this run."""
    # Startup retirement already holds this non-reentrant cross-process lock.
    with nullcontext() if locked else LauncherLock(root):
        current = read_state(root)
        write_json(root / "last-run.json", value)
        if current and current.get("runId") == value.get("runId"):
            _retire_file(root / "runtime.json")
        request = read_json(root / "stop-request.json")
        if request and request.get("runId") == value.get("runId"):
            _retire_file(root / "stop-request.json")
