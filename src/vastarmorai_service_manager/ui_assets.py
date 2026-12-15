"""Resolve frozen assets or lease a verified pair of checkout UI builds."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

ROOT = Path(__file__).resolve().parents[2]
_BUILD_HINT = "请执行 vastarmorai-dev.ps1 或 vastarmorai-dev.sh 的 --BuildUi 操作"


def admin_ui_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "admin-ui"
    return ROOT / "ui/admin/dist"


def chat_ui_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "chat-ui"
    return ROOT / "ui/chat/dist"


def _reject_link(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"Unexpected link in UI assets or metadata: {path}")


def directory_digest(path: Path) -> str:
    """Hash every relative filename and file digest, surfacing traversal errors."""
    _reject_link(path)
    files = []
    pending = [path]
    while pending:
        for item in pending.pop().iterdir():
            _reject_link(item)
            if item.is_dir():
                pending.append(item)
            elif item.is_file():
                files.append((item.relative_to(path).as_posix(), item))
            else:
                raise ValueError(f"Unexpected UI asset: {item}")
    digest = hashlib.sha256()
    for name, item in sorted(files):
        with item.open("rb") as stream:
            digest.update(name.encode("utf-8") + b"\0" + hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def _lock_file(stream: BinaryIO, *, exclusive: bool) -> Callable[[], None]:
    # Locks belong to this open handle. Closing it releases the lock even on process exit.
    if os.name != "nt":
        import fcntl

        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(stream.fileno(), operation | fcntl.LOCK_NB)
        return lambda: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    import ctypes
    import msvcrt
    from ctypes import wintypes

    class Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
            ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    lock = kernel.LockFileEx
    lock.restype = wintypes.BOOL
    lock.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                     wintypes.DWORD, ctypes.POINTER(Overlapped))
    flags = 1 | (2 if exclusive else 0)  # FAIL_IMMEDIATELY, EXCLUSIVE_LOCK
    handle = msvcrt.get_osfhandle(stream.fileno())
    offset = Overlapped()
    if not lock(handle, flags, 0, 1, 0, ctypes.byref(offset)):
        raise ctypes.WinError(ctypes.get_last_error())

    def unlock() -> None:
        release = kernel.UnlockFileEx
        release.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                            ctypes.POINTER(Overlapped))
        release.restype = wintypes.BOOL
        if not release(handle, 0, 1, 0, ctypes.byref(offset)):
            raise ctypes.WinError(ctypes.get_last_error())

    return unlock


@contextmanager
def _lease(root: Path, *, exclusive: bool) -> Iterator[None]:
    # Never unlink this file. Replacing the inode would let two generations of users overlap.
    tools = root / ".build-tools"
    locks = tools / "locks"
    path = locks / "ui.lock"
    for component in (tools, locks, path):
        _reject_link(component)
    try:
        if exclusive:
            locks.mkdir(parents=True, exist_ok=True)
        if path.exists() and not path.is_file():
            raise ValueError(f"Invalid UI lock: {path}")
        stream = path.open("a+b" if exclusive else "rb")
    except OSError as exc:
        raise ValueError(f"无法打开前端锁 {path}。{_BUILD_HINT}") from exc
    with stream:
        try:
            unlock = _lock_file(stream, exclusive=exclusive)
        except OSError as exc:
            reason = ("前端资源正在使用，请先停止源码实例并等待测试或打包结束" if exclusive
                      else "正在切换前端资源，请稍后重试")
            raise ValueError(reason) from exc
        try:
            yield
        finally:
            unlock()


def _verify_batch(root: Path) -> dict[str, Any]:
    records = root / ".build-tools/ui"
    pending = records / "pending.json"
    completed = records / "batch.json"
    for path in (records, pending, completed, root / "ui"):
        _reject_link(path)
    if not completed.is_file() or (pending.exists() and not pending.is_file()):
        raise ValueError("Missing or invalid UI record")
    stamp = json.loads(completed.read_text(encoding="utf-8"))
    if not (isinstance(stamp, dict) and isinstance(stamp.get("batch"), str)
            and re.fullmatch(r"[a-f0-9]{32}", stamp["batch"]) and isinstance(stamp.get("skipBrowser"), bool)):
        raise ValueError("Invalid UI batch")
    if pending.exists():
        transaction = json.loads(pending.read_text(encoding="utf-8"))
        if not isinstance(transaction, dict) or transaction.get("batch") != stamp["batch"]:
            raise ValueError("Incomplete UI batch")
    for name in ("admin", "chat"):
        entry = stamp.get(name)
        folder = root / "ui" / name / "dist"
        _reject_link(folder.parent)
        _reject_link(folder)
        if not (isinstance(entry, dict) and isinstance(entry.get("inputs"), str)
                and re.fullmatch(r"[a-f0-9]{64}", entry["inputs"])
                and (folder / "index.html").is_file() and directory_digest(folder) == entry.get("output")):
            raise ValueError(f"Invalid {name} assets in {folder}")
    return stamp


@contextmanager
def ui_read_lock(root: Path | None = None) -> Iterator[dict[str, Any]]:
    """Read one complete pair until all users of its static files have stopped."""
    if getattr(sys, "frozen", False):
        for folder in (admin_ui_dir(), chat_ui_dir()):
            if not (folder / "index.html").is_file():
                raise ValueError(f"缺少前端入口 {folder / 'index.html'}。请重新解压完整发行包")
        yield {}
        return

    root = root or ROOT
    with _lease(root, exclusive=False):
        try:
            batch = _verify_batch(root)
        except (OSError, ValueError) as exc:
            raise ValueError(f"前端构建不完整或已损坏。{_BUILD_HINT}。{exc}") from exc
        yield batch


@contextmanager
def ui_write_lock(root: Path) -> Iterator[None]:
    """Switch or recover a pair without blocking on a running checkout."""
    with _lease(root, exclusive=True):
        yield


def require_ui_assets() -> None:
    with ui_read_lock():
        pass
