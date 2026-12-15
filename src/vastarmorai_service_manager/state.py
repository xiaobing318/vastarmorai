"""Per-configuration runtime state and cross-platform operation locks."""

from __future__ import annotations

import hashlib
from contextlib import nullcontext
import json
import os
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from vastarmorai_mcp_runtime.paths import paths


def application_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    root = paths().config if getattr(sys, "frozen", False) else application_root()
    return root / "vastarmorai.json"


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
    if base is None:
        override = os.environ.get("VASTARMORAI_STATE_DIR")
        if override:
            base = Path(override)
        else:
            base = paths().state if getattr(sys, "frozen", False) else application_root() / ".runtime"
    return io_directory(base.expanduser().resolve() / key)


def data_dir(config_path: str | Path, *, base: Path | None = None) -> Path:
    """Keep explicit roots and source checkouts compatible with the 0.11.0 layout."""
    if base is None and getattr(sys, "frozen", False) and not os.environ.get("VASTARMORAI_STATE_DIR"):
        base = paths().data
    return state_dir(config_path, base=base)


def read_json(path: Path) -> dict[str, Any] | None:
    deadline = time.monotonic() + 2
    while True:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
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


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", prefix=".", suffix=".tmp", dir=path.parent, delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        deadline = time.monotonic() + 2
        while True:
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if os.name != "nt" or time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
    finally:
        temporary.unlink(missing_ok=True)


def read_state(root: Path) -> dict[str, Any] | None:
    return read_json(root / "runtime.json")


def write_state(root: Path, value: dict[str, Any]) -> None:
    write_json(root / "runtime.json", value)


class LauncherLock:
    """Keep the lock inode stable so waiting clients cannot lock a deleted file."""

    def __init__(self, root: Path, timeout: float = 15.0):
        self.root = root
        self.timeout = timeout
        self.stream = None

    def __enter__(self) -> "LauncherLock":
        path = self.root / "launcher.lock"
        if self.root.is_symlink() or self.root.is_junction() or path.is_symlink():
            raise ValueError(f"运行锁不能使用链接：{path}")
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
                return self
            except OSError:
                if time.monotonic() >= deadline:
                    self.stream.close()
                    self.stream = None
                    raise RuntimeError("另一个 vastarmorai 启停操作仍在进行") from None
                time.sleep(0.05)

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
            path.unlink(missing_ok=True)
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
