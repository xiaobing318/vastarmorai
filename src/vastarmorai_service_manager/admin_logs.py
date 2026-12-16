"""Bounded, authenticated views of the current supervisor's role logs."""
from __future__ import annotations

import codecs
import errno
import hashlib
import hmac
import io
import json
import os
import re
import stat
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .admin_auth import API_PATH, AdminError
from .logging_utils import _MARKER, _component, _has_linklike_ancestor, valid_log_marker
from .state import io_directory

_PAGE_BYTES = 64 * 1024
_PAGE_LINES = 200
_ANCHOR_BYTES = 32
_ROLES = ("launcher", "supervisor", "gateway", "llama")
_FILENAME = re.compile(r"([A-Za-z0-9_-]+)\.log(?:\.([1-9][0-9]{0,2}))?\Z")
_CURSOR = re.compile(r"([0-9a-f]{1,16})\.([0-9a-f]{1,16})\.(-?[0-9a-f]{1,20})\.[0-9a-f]{32}\Z")


def _changed() -> AdminError:
    return AdminError(409, "log_file_changed")


def _windows_open(path: Path, *, directory: bool = False, metadata_only: bool = False) -> int:
    import _winapi
    import ctypes
    import msvcrt

    # Pin the run directory's name for the request. Its child log handles still
    # share delete access so a writer can rotate a file during a read.
    share_read_write = 0x3
    share_delete = 0x4
    flags = 0x00200000  # FILE_FLAG_OPEN_REPARSE_POINT
    sharing = share_read_write
    if directory:
        flags |= 0x02000000  # FILE_FLAG_BACKUP_SEMANTICS permits opening a directory.
    else:
        sharing |= share_delete
    access = 0 if metadata_only else _winapi.GENERIC_READ
    handle = _winapi.CreateFile(str(path), access, sharing,
                                0, _winapi.OPEN_EXISTING, flags, 0)
    try:
        # Verify the path of the *open handle*, including its ancestor resolution.
        # A junction installed between the directory check and CreateFile must
        # never give access to a file outside this run.
        buffer = ctypes.create_unicode_buffer(32768)
        length = ctypes.windll.kernel32.GetFinalPathNameByHandleW(
            ctypes.c_void_p(handle), buffer, len(buffer), 0,
        )
        if not 0 < length < len(buffer) or Path(buffer.value) != path:
            raise _changed()
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        _winapi.CloseHandle(handle)
        raise


@contextmanager
def _directory_handle(directory: Path) -> Iterator[int | None]:
    if os.name == "nt":
        if _has_linklike_ancestor(directory):
            raise OSError("invalid run directory")
        descriptor = _windows_open(directory, directory=True)
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISDIR(info.st_mode) or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise OSError("invalid run directory")
            yield None  # Windows child opens use absolute paths under the pinned directory.
        finally:
            os.close(descriptor)
        return
    # Open every component relative to its parent so a concurrent symlink swap
    # cannot redirect an open. Keep the final directory pinned for the request.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = os.open(directory.anchor, flags)
    try:
        for part in directory.parts[1:]:
            child = os.open(part, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        yield descriptor
    finally:
        os.close(descriptor)


def _regular_info(info: os.stat_result, name: str) -> os.stat_result:
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise FileNotFoundError(name)
    return info


def _entry_info(directory: Path, parent_fd: int | None, name: str) -> os.stat_result:
    if parent_fd is not None:
        return _regular_info(os.stat(name, dir_fd=parent_fd, follow_symlinks=False), name)
    # A metadata-only open can identify even a log with an exclusive writer.
    fd = _windows_open(directory / name, metadata_only=True)
    try:
        return _regular_info(os.fstat(fd), name)
    finally:
        os.close(fd)


@contextmanager
def _regular_file(directory: Path, parent_fd: int | None, name: str) -> Iterator[tuple[BinaryIO, os.stat_result]]:
    if parent_fd is None:
        fd = _windows_open(directory / name)
    else:
        # O_NONBLOCK avoids waiting on a pipe planted in place of a log.
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
    try:
        info = _regular_info(os.fstat(fd), name)
        with os.fdopen(fd, "rb", buffering=0, closefd=False) as stream:
            yield stream, info
    finally:
        os.close(fd)


@contextmanager
def open_log_file(path: Path) -> Iterator[tuple[BinaryIO, os.stat_result]]:
    """Give CLI tails the same directory and regular-file checks as admin reads."""
    try:
        with _directory_handle(path.parent) as parent_fd:
            with _regular_file(path.parent, parent_fd, path.name) as (raw, info):
                with io.BufferedReader(raw) as stream:
                    yield stream, info
    except AdminError as exc:
        raise OSError("日志文件已被替换") from exc


def _identity(info: os.stat_result, run_id: str, name: str, backup: bool) -> str:
    # Size and last-write time change on every append to a live file. Backups
    # are immutable and can also use these values to detect an in-place rewrite.
    key = (run_id, name, info.st_dev, info.st_ino, getattr(info, "st_birthtime_ns", None),
           (info.st_size, info.st_mtime_ns) if backup else None)
    return hashlib.blake2s(repr(key).encode(), digest_size=16).hexdigest()


def _read(stream: BinaryIO, start: int, stop: int) -> bytes:
    stream.seek(start)
    data = stream.read(stop - start)
    if len(data) != stop - start:
        raise _changed()
    return data


def _cursor(identity: str, offset: int, raw: bytes, origin: int, prefix: bytes, snapshot: tuple[int, int]) -> str:
    index = offset - origin
    anchor = raw[max(0, index - _ANCHOR_BYTES):index]
    # A truncate-and-regrow may land on the same repeated diagnostic line.
    # Also bind the beginning, but never bytes beyond the cursor on a short file.
    size, mtime_ns = snapshot
    header = f"{offset:x}.{size:x}.{mtime_ns:x}"
    digest = hashlib.blake2s(f"{identity}/{header}/".encode("ascii") + prefix[:offset] + anchor, digest_size=16)
    return f"{header}.{digest.hexdigest()}"


def _left_boundary(raw: bytes, index: int) -> int:
    if raw[index - 1:index + 1] == b"\r\n":
        return index + 1
    # Keep the first decoder unit intact across the edge, including a single
    # replacement for several bytes of a malformed UTF-8 sequence.
    prefix = raw[max(0, index - 3):index]
    _, consumed = codecs.utf_8_decode(prefix, "replace", False)
    partial = len(prefix) - consumed
    if partial:
        lead = index - partial
        width = 2
        if raw[lead] >= 0xf0:
            width = 4
        elif raw[lead] >= 0xe0:
            width = 3
        char = raw[lead:lead + width]
        try:
            char.decode("utf-8")
            return lead + width
        except UnicodeDecodeError as exc:
            return max(index, lead + exc.end)
    return index


def _page(stream: BinaryIO, info: os.stat_result, identity: str, *, live: bool,
          before: str | None, after: str | None, byte_limit: int = _PAGE_BYTES) -> dict:
    snapshot = (info.st_size, info.st_mtime_ns)
    size, mtime_ns = snapshot
    prior_snapshot = snapshot
    cursor = after if after is not None else before
    position = size
    if cursor is not None:
        match = _CURSOR.fullmatch(cursor)
        if not match:
            raise AdminError(400, "invalid_log_request")
        position, prior_size, prior_mtime = (int(field, 16) for field in match.groups())
        prior_snapshot = (prior_size, prior_mtime)
        if position > prior_size or size < prior_size or (size == prior_size and mtime_ns != prior_mtime):
            raise _changed()
    if after is not None:
        start, stop = position, min(size, position + byte_limit)
    else:
        start, stop = max(0, position - byte_limit), position

    # Look behind for cursor anchors and one byte ahead for a split CRLF.
    origin = max(0, start - _ANCHOR_BYTES)
    raw = _read(stream, origin, min(size, stop + 1))
    prefix = raw[:_ANCHOR_BYTES] if origin == 0 else _read(stream, 0, min(size, _ANCHOR_BYTES))
    if cursor is not None and not hmac.compare_digest(
        _cursor(identity, position, raw, origin, prefix, prior_snapshot), cursor
    ):
        raise _changed()
    left, right = start - origin, stop - origin
    if after is None and start:
        left = _left_boundary(raw, left)
    if after is not None and stop < size and raw[right - 1:right + 1] == b"\r\n":
        right -= 1
    data = raw[left:right]
    # A live writer can be between bytes of a UTF-8 scalar. A later poll
    # resumes at its leading byte. Already-issued cursor boundaries are fixed.
    may_continue = after is not None or before is None
    final = not may_continue or (stop == size and not live)
    text, consumed = codecs.utf_8_decode(data, "replace", final)
    available_end = size - (len(data) - consumed) if stop == size else size
    data = data[:consumed]
    lines = data.splitlines(keepends=True)
    if len(lines) > _PAGE_LINES:
        if after is not None:
            data = b"".join(lines[:_PAGE_LINES])
        else:
            kept = b"".join(lines[-_PAGE_LINES:])
            left += len(data) - len(kept)
            data = kept
        text = data.decode("utf-8", errors="replace")
    # Raw launcher output can contain arbitrary bytes. Each bad byte renders
    # as a 3-byte replacement scalar. Keep the advertised text budget, too.
    if "\ufffd" in text and len(text.encode("utf-8")) > _PAGE_BYTES:
        return _page(stream, info, identity, live=live, before=before, after=after,
                     byte_limit=_PAGE_BYTES // 3)
    start = origin + left
    end = start + len(data)
    return {
        "identity": identity, "text": text,
        "before": _cursor(identity, start, raw, origin, prefix, snapshot),
        "after": _cursor(identity, end, raw, origin, prefix, snapshot),
        "hasEarlier": start > 0, "hasLater": end < available_end,
    }


class RunLogs:
    def __init__(self, root: Path, run_id: str, mcp_ids: Iterable[str], backup_count: int):
        self.run_id = _component(run_id, "runId")
        self.directory = io_directory(root.expanduser().absolute()) / self.run_id
        self.roles = dict.fromkeys((*_ROLES, *(_component(role, "role") for role in mcp_ids)))
        self.backup_count = backup_count

    @contextmanager
    def _run(self) -> Iterator[int | None]:
        with _directory_handle(self.directory) as descriptor:
            try:
                with _regular_file(self.directory, descriptor, _MARKER) as (stream, _):
                    raw = stream.read(4097)
                    if len(raw) > 4096 or not valid_log_marker(json.loads(raw.decode("utf-8")), self.run_id):
                        raise ValueError("invalid marker")
            except (ValueError, OSError, AdminError, RecursionError):
                raise AdminError(503, "logs_unavailable") from None
            yield descriptor

    def catalog(self, _: Request) -> JSONResponse:
        files: dict[str, dict[int, dict]] = {role: {} for role in self.roles}
        try:
            with self._run() as descriptor, os.scandir(
                self.directory if descriptor is None else descriptor
            ) as entries:
                for entry in entries:
                    match = _FILENAME.fullmatch(entry.name)
                    if not match or match[1] not in files:
                        continue
                    generation = int(match[2] or 0)
                    if generation > self.backup_count:
                        continue
                    try:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        info = _entry_info(self.directory, descriptor, entry.name)
                        identity = _identity(info, self.run_id, entry.name, generation > 0)
                    except (FileNotFoundError, IsADirectoryError, PermissionError, AdminError):
                        # One inaccessible or rotated file must not hide other sources.
                        continue
                    except OSError as exc:
                        if exc.errno == errno.ELOOP:
                            continue
                        raise
                    files[match[1]][generation] = {
                        "generation": generation, "name": entry.name, "identity": identity,
                    }
        except OSError:
            raise AdminError(503, "logs_unavailable") from None
        return JSONResponse({"runId": self.run_id, "sources": [
            {"id": role, "files": [items[slot] for slot in sorted(items)]}
            for role, items in files.items()
        ]})

    def file(self, request: Request) -> JSONResponse:
        role = request.path_params["source"]
        slot = request.path_params["generation"]
        if role not in self.roles or not re.fullmatch(r"0|[1-9][0-9]{0,2}", slot) or int(slot) > self.backup_count:
            raise AdminError(404, "log_file_missing")
        query = request.query_params
        expected = query.get("identity", "")
        if (not re.fullmatch(r"[0-9a-f]{32}", expected)
                or len(query.multi_items()) != len(query) or set(query) - {"identity", "before", "after"}
                or ("before" in query and "after" in query)):
            raise AdminError(400, "invalid_log_request")
        name = role + ".log" + ("." + slot if slot != "0" else "")
        try:
            with self._run() as descriptor:
                try:
                    with _regular_file(self.directory, descriptor, name) as (stream, info):
                        identity = _identity(info, self.run_id, name, slot != "0")
                        if identity != expected:
                            raise _changed()
                        result = _page(stream, info, identity, live=slot == "0",
                                       before=query.get("before"), after=query.get("after"))
                        if slot != "0":
                            latest = os.fstat(stream.fileno())
                            if _identity(latest, self.run_id, name, backup=True) != identity:
                                raise _changed()
                except (FileNotFoundError, IsADirectoryError):
                    raise AdminError(404, "log_file_missing") from None
        except OSError:
            raise AdminError(503, "logs_unavailable") from None
        return JSONResponse(result)


def log_routes(reader: RunLogs) -> list[Route]:
    return [
        Route(API_PATH + "/logs", reader.catalog),
        Route(API_PATH + "/logs/{source}/files/{generation}", reader.file),
    ]

