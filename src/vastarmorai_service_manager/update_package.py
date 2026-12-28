"""Read native installer metadata without running the installer or any of its scripts."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import re
import stat
import subprocess
import sys
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import BinaryIO


UPGRADE_CODE = "{9027B0EB-41D9-4727-8D75-F94C873E134F}"
SUFFIX = {"linux": "deb", "windows": "msi"}
STABLE = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}")
FIRST_NATIVE = (0, 12, 0)
MAX_SIZE = 2 * 1024**3 - 1  # GitHub release asset limit
CHUNK = 1024**2


class UpdateError(RuntimeError):
    pass


class UpdateCancelled(UpdateError):
    pass


@dataclass(frozen=True)
class Package:
    path: Path
    version: str
    sha256: str
    size: int
    _verified: tuple[int, ...] | None = field(default=None, compare=False, repr=False)


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def check_cancelled(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise UpdateCancelled("已取消更新操作")


def version_key(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str) or len(version) > 32 or not STABLE.fullmatch(version):
        raise UpdateError("版本应为不带前导零的 X.Y.Z")
    major, minor, patch = map(int, version.split("."))
    if major > 255 or minor > 255 or patch > 65535:
        raise UpdateError("版本超出 Windows Installer 支持的范围")
    return major, minor, patch


def native_platform() -> str:
    if platform.machine().lower() in {"amd64", "x86_64"} and sys.maxsize > 2**32:
        if sys.platform == "win32":
            return "windows"
        if sys.platform == "linux":
            return "linux"
    raise UpdateError("仅支持 x86_64 Windows 和 Linux 安装包")


def filename(version: str, system: str, *, base: str | None = None) -> str:
    version_key(version)
    if base is not None:
        version_key(base)
        return f"vastarmorai-{base}-to-{version}-{system}-x86_64.delta.zst"
    return f"vastarmorai-{version}-{system}-x86_64.{SUFFIX[system]}"


def digest(path: Path, cancel: Event | None = None) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(CHUNK):
            check_cancelled(cancel)
            hasher.update(block)
    return hasher.hexdigest()


def _deb_version(path: Path) -> str:
    # Only read control fields. Do not inherit the frozen process's library paths.
    fields = subprocess.check_output(
        ["/usr/bin/dpkg-deb", "--field", path, "Package", "Version", "Architecture"],
        timeout=20, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
    ).splitlines()
    data = dict(line.split(": ", 1) for line in fields)
    if (len(fields) != 3 or data.get("Package") != "vastarmorai"
            or data.get("Architecture") != "amd64" or "Version" not in data):
        raise UpdateError("需要 vastarmorai 的 amd64 DEB 安装包")
    return data["Version"]


class _MsiDatabase:
    """Bounded, read-only access shared by the updater and the build verifier."""

    def __init__(self, library, handle: ctypes.c_uint) -> None:
        self.api = library
        self.handle = handle

    @staticmethod
    def check(status: int) -> None:
        if status:
            raise UpdateError(f"无法读取 MSI 元数据，Windows Installer 错误 {status}")

    @contextmanager
    def open_handle(self, function, *args) -> Iterator[ctypes.c_uint]:
        handle = ctypes.c_uint()
        self.check(function(*args, ctypes.byref(handle)))
        try:
            yield handle
        finally:
            self.api.MsiCloseHandle(handle)

    def _records(self, sql: str) -> Iterator[ctypes.c_uint]:
        with self.open_handle(self.api.MsiDatabaseOpenViewW, self.handle, sql) as view:
            self.check(self.api.MsiViewExecute(view, 0))
            try:
                while True:
                    row = ctypes.c_uint()
                    status = self.api.MsiViewFetch(view, ctypes.byref(row))
                    if status == 259:  # ERROR_NO_MORE_ITEMS
                        return
                    self.check(status)
                    try:
                        yield row
                    finally:
                        self.api.MsiCloseHandle(row)
            finally:
                self.api.MsiViewClose(view)

    def rows(self, sql: str, count: int) -> Iterator[tuple[str, ...]]:
        value = ctypes.create_unicode_buffer(65536)
        with closing(self._records(sql)) as records:
            for row in records:
                result = []
                for index in range(1, count + 1):
                    length = ctypes.c_uint(len(value))
                    self.check(self.api.MsiRecordGetStringW(row, index, value, ctypes.byref(length)))
                    result.append(value.value)
                yield tuple(result)

    def stream(self, sql: str, output: BinaryIO) -> None:
        with closing(self._records(sql)) as records:
            row = next(records, None)
            if row is None:
                raise UpdateError("MSI 文件流不存在")
            buffer = ctypes.create_string_buffer(CHUNK)
            total = 0
            while True:
                length = ctypes.c_uint(CHUNK)
                self.check(self.api.MsiRecordReadStream(row, 1, buffer, ctypes.byref(length)))
                if not length.value:
                    break
                total += length.value
                if total > MAX_SIZE:
                    raise UpdateError("MSI 文件流超过大小限制")
                output.write(buffer[:length.value])
            if next(records, None) is not None:
                raise UpdateError("MSI 文件流不唯一")

    def template(self) -> str:
        with self.open_handle(self.api.MsiGetSummaryInformationW, self.handle, None, 0) as summary:
            value = ctypes.create_unicode_buffer(256)
            kind = ctypes.c_uint()
            length = ctypes.c_uint(len(value))
            self.check(self.api.MsiSummaryInfoGetPropertyW(
                summary, 7, ctypes.byref(kind), None, None, value, ctypes.byref(length),
            ))
            if kind.value != 30:  # VT_LPSTR
                raise UpdateError("MSI 缺少架构信息")
            return value.value


@contextmanager
def msi_database(path: Path) -> Iterator[_MsiDatabase]:
    # Opening the database read-only avoids invoking any installation actions.
    api = ctypes.WinDLL("msi.dll")
    handle = ctypes.c_uint()
    _MsiDatabase.check(api.MsiOpenDatabaseW(str(path), None, ctypes.byref(handle)))
    try:
        yield _MsiDatabase(api, handle)
    finally:
        api.MsiCloseHandle(handle)


def _msi_version(path: Path) -> str:
    with msi_database(path) as db:
        def property_value(name: str) -> str:
            # Only constant property names from the three checks below enter this query.
            query = f"SELECT `Value` FROM `Property` WHERE `Property`='{name}'"
            with closing(db.rows(query, 1)) as rows:
                value = next(rows, None)
                if value is None or next(rows, None) is not None:
                    raise UpdateError(f"MSI 属性 {name} 不存在或不唯一")
                return value[0]

        if (db.template().partition(";")[0] != "x64"
                or property_value("ProductName") != "vastarmorai"
                or property_value("UpgradeCode").upper() != UPGRADE_CODE):
            raise UpdateError("需要 vastarmorai 的 x64 MSI 安装包")
        return property_value("ProductVersion")


def inspect_package(path: Path, *, cancel: Event | None = None, expected_sha256: str | None = None) -> Package:
    """Return the native product, architecture and version checked against the file bytes."""
    check_cancelled(cancel)
    system = native_platform()
    try:
        path = Path(path).absolute()
        if path.is_symlink() or not path.is_file() or path.suffix.lower() != "." + SUFFIX[system]:
            raise UpdateError(f"请选择本机的 .{SUFFIX[system]} 普通安装包文件")
        before = path.stat()
        if not 0 < before.st_size <= MAX_SIZE:
            raise UpdateError("安装包为空或超过大小限制")
        sha256 = digest(path, cancel)
        if expected_sha256 is not None and expected_sha256 != sha256:
            raise UpdateError("安装包 SHA-256 校验失败")
        version = _msi_version(path) if system == "windows" else _deb_version(path)
        if version_key(version) < FIRST_NATIVE:
            raise UpdateError("不支持早于 0.12.0 的安装包")
        check_cancelled(cancel)
        after = path.stat()
        if _stamp(before) != _stamp(after):
            raise UpdateError("安装包在校验过程中发生了变化")
        return Package(path, version, sha256, before.st_size, _stamp(after))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise UpdateError("无法读取安装包或其元数据") from exc


def _private_file(info: os.stat_result) -> bool:
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_ino > 0
            and (os.name == "nt" or info.st_uid == os.getuid())
            and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def staged_record(package: Package) -> dict:
    """Pin the exact private copy already hashed by inspect_package, without another full read."""
    info = package.path.lstat()
    if not _private_file(info) or _stamp(info) != package._verified:
        raise UpdateError("安装包暂存文件在校验后发生了变化")
    return {"version": package.version, "size": package.size, "sha256": package.sha256,
            "device": info.st_dev, "inode": info.st_ino}


def _record_name(record: dict) -> str:
    if (not isinstance(record, dict) or record.keys() != {"version", "device", "inode", "size", "sha256"}
            or not isinstance(record["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", record["sha256"])
            or not all(type(record[k]) is int for k in ("device", "inode", "size"))
            or not 0 < record["size"] <= MAX_SIZE or record["inode"] <= 0):
        raise UpdateError("安装包缓存记录损坏")
    return filename(record["version"], native_platform())


def cache_records(data: dict | None) -> dict[str, list[dict]]:
    """A replacement can be interrupted on either side of the rename. Keep both possible identities."""
    records = {}
    if data is None:
        return records
    if (type(data.get("version")) is not int or data["version"] not in (1, 2)
            or not isinstance(data.get("files"), list) or data.keys() - {"version", "files", "pending"}):
        raise UpdateError("安装包缓存清单格式错误")
    for item in data["files"]:
        if data["version"] == 1:
            # A legacy name alone grants no overwrite or deletion rights.
            if (not isinstance(item, str) or not item.startswith("vastarmorai-")
                    or item != filename(item.split("-")[1], native_platform())):
                raise UpdateError("安装包缓存清单包含无效文件名")
            name, candidates = item, []
        else:
            name, candidates = _record_name(item), [item]
        if name in records:
            raise UpdateError("安装包缓存清单包含重复版本")
        records[name] = candidates
    if "pending" in data:
        pending = data["pending"]
        records.setdefault(_record_name(pending), []).insert(0, pending)
    return records


def cached_record(path: Path, candidates: list[dict], cancel: Event | None = None, *, verify: bool = True) -> dict | None:
    """Only a full check authorizes a destructive action. Cheap identity checks are for preflight."""
    try:
        info = path.lstat()
        if not _private_file(info):
            return None
        for record in candidates:
            if (_record_name(record) != path.name or _stamp(info)[:3] !=
                    (record["device"], record["inode"], record["size"])):
                continue
            if not verify:
                return record
            package = inspect_package(path, expected_sha256=record["sha256"], cancel=cancel)
            if package.version == record["version"] and _stamp(info) == _stamp(path.lstat()):
                return record
    except UpdateCancelled:
        raise
    except (OSError, UpdateError):
        pass
    return None
