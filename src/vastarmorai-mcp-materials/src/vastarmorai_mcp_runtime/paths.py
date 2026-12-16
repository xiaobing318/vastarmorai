"""User directories and the lifetime lock shared by the desktop, CLI and MCP services."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class UserPaths:
    config: Path
    data: Path
    state: Path
    cache: Path

    @property
    def home(self) -> Path:
        return self.config.parent


def checked_path(path: Path) -> Path:
    """Check the lexical path before any resolution can conceal a redirect."""
    if not path.is_absolute() or ".." in path.parts or (os.name == "nt" and os.path.isreserved(path)):
        raise ValueError(f"无效的应用路径：{path}")
    for item in (*reversed(path.parents), path):
        try:
            info = item.lstat()
        except FileNotFoundError:
            break
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError(f"应用路径不能包含链接或联接：{item}")
        if item == path and not stat.S_ISDIR(info.st_mode) and (
                not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
            raise ValueError(f"应用文件不能使用特殊文件或硬链接：{item}")
        if item != path and not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"应用目录不是文件夹：{item}")
    return path


def ordinary_path(path: Path) -> Path:
    """Compare local drive paths independently of the Windows I/O prefix."""
    if os.name == "nt" and path.drive.startswith("\\\\?\\") and path.drive.endswith(":"):
        return Path(str(path)[4:])
    return path


def paths(home: Path | None = None) -> UserPaths:
    """Derive the same four directories in source and frozen builds without writing."""
    if home is None:
        override = os.environ.get("VASTARMORAI_HOME")
        if override:
            home = Path(override).expanduser()
        else:
            windows = os.name == "nt"
            base = Path(os.environ.get("LOCALAPPDATA" if windows else "XDG_DATA_HOME", ""))
            if not base.is_absolute():
                base = Path.home() / ("AppData/Local" if windows else ".local/share")
            home = base / "vastarmorai"
    if os.name == "nt":
        drive = home.drive.removeprefix("\\\\?\\")
        if len(drive) != 2 or drive[1] != ":" or not drive[0].isascii() or not drive[0].isalpha():
            raise ValueError(f"VASTARMORAI_HOME 必须是本机盘符下的绝对路径：{home}")
        home = ordinary_path(home)
        # Directory creation and startup both need the extended form on long local paths.
        if home.is_absolute() and len(str(home / "config/vastarmorai-secrets.json").encode("utf-16-le")) >= 2 * 260:
            home = Path("\\\\?\\" + str(home))
    if not home.is_absolute() or not home.name or ".." in home.parts:
        raise ValueError(f"VASTARMORAI_HOME 必须是文件系统根目录以外的绝对路径：{home}")
    # Reject links before resolving aliases such as POSIX // or Windows short names.
    original = checked_path(home)
    home = checked_path(original.resolve())
    if not home.name:
        raise ValueError("VASTARMORAI_HOME 不能指向文件系统根目录")
    if home.exists() and not home.is_dir():
        raise ValueError(f"VASTARMORAI_HOME 不是目录：{home}")
    directories = [checked_path(home / name) for name in ("config", "data", "state", "cache")]
    for directory in directories:
        if directory.exists() and not directory.is_dir():
            raise ValueError(f"应用目录不是文件夹：{directory}")
    return UserPaths(*directories)


def check_home(user: UserPaths, root: Path) -> None:
    """A template must never contain its own copy or a writable application directory."""
    home, root = ordinary_path(user.home), ordinary_path(root)
    if home == root:
        raise ValueError(f"VASTARMORAI_HOME 不能使用程序模板目录：{root}")
    for name in ("configure", "src/vastarmorai-materials", "src/data", "vastarmorai.json", "vastarmorai.schema.json"):
        source = root / name
        if home.is_relative_to(source) or any(
                source.is_relative_to(ordinary_path(folder)) for folder in (user.config, user.data, user.state, user.cache)):
            raise ValueError(f"VASTARMORAI_HOME 与模板路径重叠：{source}")


def home_environment(env: dict[str, str], home: Path | None = None) -> dict[str, str]:
    """Pin the selected root before changing working directory or launching a child."""
    return {**env, "VASTARMORAI_HOME": str(paths(home).home)}


@contextmanager
def home_lease(home: Path | None = None, *, exclusive: bool = False) -> Iterator[None]:
    """Keep the lock file outside the purge inventory. Contention must never block a drain."""
    root = paths(home).home
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = checked_path(root / ".home.lock")
    if lock.exists() and not lock.is_file():
        raise ValueError(f"应用目录锁必须是普通文件：{lock}")
    # All participants lock the same byte, even when the file has length zero.
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(lock, flags, 0o600), "r+b") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"应用目录锁不是独立的常规文件：{lock}")
        try:
            if os.name == "nt":
                import ctypes
                import msvcrt
                from ctypes import wintypes

                # LockFileEx supports shared locks. The synchronous handle releases on close.
                acquire = ctypes.WinDLL("kernel32", use_last_error=True).LockFileEx
                acquire.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                                    wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID]
                acquire.restype = wintypes.BOOL
                overlapped = (ctypes.c_void_p * 5)()
                if not acquire(msvcrt.get_osfhandle(stream.fileno()), 3 if exclusive else 1,
                               0, 1, 0, ctypes.byref(overlapped)):
                    raise ctypes.WinError(ctypes.get_last_error())
            else:
                import fcntl

                mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
                fcntl.flock(stream, mode | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"无法锁定应用目录，可能正在运行或维护：{root}") from exc
        if not os.path.samestat(info, checked_path(lock).lstat()):
            raise RuntimeError(f"应用目录锁已被替换：{lock}")
        yield
