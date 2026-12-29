"""Session-bound, one-use exports with revision checks before each write."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import secrets
import sqlite3
import stat
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import StreamingResponse
from vastarmorai_mcp_runtime.paths import checked_path

from .. import processes, state
from ..admin_auth import API_PATH, AdminError, Session
from ..request_gate import Writes
from . import catalog


DOWNLOAD_PATH = API_PATH + "/materials-sync/download/"
EXPORT_PREFIX = ".vastarmorai-export-"
TICKET_SECONDS = 300
TRANSFER_IDLE_SECONDS = 60
CHUNK_BYTES = 1024 * 1024


class _Workspace:
    """Own only an exact set of export files in a private directory for this profile."""

    def __init__(self, path: Path):
        self.path = path
        info = checked_path(path).lstat()
        if (not stat.S_ISDIR(info.st_mode) or not info.st_ino or
                os.name != "nt" and (info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700)):
            raise ValueError("资料导出目录必须属于当前账户并且仅允许本人访问")
        self.identity = {"format": 1, "folder": path.name, "device": info.st_dev, "inode": info.st_ino}

    @classmethod
    def create(cls, directory: Path) -> _Workspace:
        path = checked_path(directory / (EXPORT_PREFIX + secrets.token_hex(16)))
        path.mkdir(mode=0o700)
        try:
            workspace = cls(path)
            owner = processes.identity(os.getpid(), "vastarmorai-materials-export")
            state.write_json(path / "owner.json", {**workspace.identity, "owner": owner})
            if os.name != "nt":
                fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            return workspace
        except BaseException:
            # No export bytes are written until the ownership marker is durable.
            checked_path(path / "owner.json").unlink(missing_ok=True)
            checked_path(path).rmdir()
            raise

    def cleanup(self) -> None:
        # Never recursively delete a directory. Preserve ambiguous files and links.
        try:
            if _Workspace(self.path).identity != self.identity:
                return
            allowed = ("snapshot-journal", "snapshot", "owner.json")
            if any(item.name not in allowed for item in self.path.iterdir()):
                return
            for name in allowed:
                checked_path(self.path / name).unlink(missing_ok=True)
            checked_path(self.path).rmdir()
        except (OSError, ValueError):
            logging.getLogger(__name__).warning("未能安全清理资料导出文件，已保留")

    @classmethod
    def recover(cls, directory: Path) -> None:
        """Never scan system temporary files or another deployment's exports."""
        for path in checked_path(directory).glob(EXPORT_PREFIX + "*"):
            if not re.fullmatch(r"[a-f0-9]{32}", path.name.removeprefix(EXPORT_PREFIX)):
                continue
            try:
                workspace = cls(path)
                marker = checked_path(path / "owner.json")
                if marker.stat().st_size > 64 * 1024:
                    continue
                record = state.read_json(marker) or {}
                owner = record.pop("owner", None)
                if (record == workspace.identity and isinstance(owner, dict)
                        and owner.get("name") == "vastarmorai-materials-export"
                        and type(owner.get("pid")) is int and 0 < owner["pid"] <= 2**32 - 1
                        and type(owner.get("createTime")) is float and owner["createTime"] > 0
                        and isinstance(owner.get("executablePath"), str) and Path(owner["executablePath"]).is_absolute()
                        and processes.identity_state(owner) == "dead"):
                    workspace.cleanup()
            except (OSError, ValueError, OverflowError, RecursionError):
                continue


@dataclass
class _Ticket:
    owner: Session
    database: bool
    source: Path
    version: int | None
    revision: str
    waiting: Callable | None = None
    stale: bool = False
    task: asyncio.Task | None = None
    folder: _Workspace | None = None
    filename: str = ""
    token: str = ""
    expiry: asyncio.TimerHandle | None = None
    transferring: asyncio.Task | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)

    def verify(self) -> None:
        if self.waiting:
            self.waiting(check_only=True)
        catalog.ensure(self.source, version=self.version, revision=self.revision)


class _Download(StreamingResponse):
    """Stop reading on disconnect, close the file on Windows before removing it."""

    def __init__(self, path: Path, filename: str, release: Callable[[], None],
                 verify: Callable[[], None] | None = None, *, owner: Session | None = None):
        super().__init__(self._chunks(), media_type="application/octet-stream", headers={
            "Accept-Ranges": "none",
            "Content-Disposition": f'attachment; filename="{quote(filename, safe="")}"',
        })
        self.path = path
        self.release = release
        self.verify = verify
        self.owner = owner

    def _read(self) -> bytes:
        chunk = self._source.read(CHUNK_BYTES)
        if chunk and self.verify:
            try:
                # Recheck after the file read, in the same worker. No live
                # database transaction survives the handoff to a slow client.
                self.verify()
            except (OSError, ValueError, sqlite3.Error):
                # Headers are already committed. Abort the incomplete download
                # without sending another response or a success terminator.
                raise ClientDisconnect from None
        return chunk

    async def _chunks(self):
        while True:
            if self.owner and not self.owner.active:
                raise ClientDisconnect
            chunk = await run_in_threadpool(self._read)
            if not chunk:
                return
            yield chunk

    async def __call__(self, scope, receive, send):
        loop = asyncio.get_running_loop()
        idle = asyncio.timeout(TRANSFER_IDLE_SECONDS)

        async def progress(message):
            # Revocation can race the disk read or the return from its worker.
            # Check immediately before handing bytes to ASGI, without a lock.
            if self.owner and not self.owner.active:
                if message["type"] == "http.response.start":
                    raise AdminError(401, "login_required")
                raise ClientDisconnect
            await send(message)
            idle.reschedule(loop.time() + TRANSFER_IDLE_SECONDS)

        try:
            with checked_path(self.path).open("rb") as self._source:
                self.headers["Content-Length"] = str(os.fstat(self._source.fileno()).st_size)
                async with idle:
                    await super().__call__(scope, receive, progress)
        finally:
            self.release()


class Downloads:
    """All ticket transitions run on the administration server's event loop."""

    def __init__(self, writes: Writes, directory: Path):
        self.directory = directory.absolute()
        _Workspace.recover(self.directory)
        self.writes = writes
        self.tickets: dict[str, _Ticket] = {}
        self.stopping = False

    def start(self, owner: Session, db: Path, digest: str | None, *, revision: str,
              version: int | None = None, waiting: Callable | None = None) -> str:
        # Bound disk use even if a client requests exports without consuming them.
        database = digest is None and waiting is None
        if len(self.tickets) >= 4 or (database and any(t.database for t in self.tickets.values())):
            raise AdminError(409, "materials_busy")
        identifier = secrets.token_hex(16)
        ticket = _Ticket(owner, database, db, version, revision, waiting)
        with self.writes.condition:
            if self.stopping or self.writes.draining or self.writes.closed:
                raise AdminError(503, "maintenance")
            if ticket.database:
                if self.writes.materials_busy:
                    raise AdminError(409, "materials_busy")
                self.writes.materials_busy = True
                self.writes.preparing_export = True
            self.writes.active += 1
        self.tickets[identifier] = ticket
        ticket.task = asyncio.create_task(self._prepare(identifier, ticket, digest))
        return identifier

    def _unclaimed(self, owner: Session, identifier: str) -> _Ticket:
        ticket = self.tickets.get(identifier)
        if not ticket or ticket.owner is not owner or ticket.transferring or ticket.cancelled.is_set():
            raise AdminError(404, "materials_not_found")
        return ticket

    def cancel(self, owner: Session, identifier: str) -> None:
        ticket = self._unclaimed(owner, identifier)
        ticket.cancelled.set()
        # A pending worker still owns its file and admission slot. It must finish
        # closing SQLite before cleanup. Claimed files belong to the stream instead.
        if ticket.expiry:
            self._drop(identifier)

    def _cancelled(self, ticket: _Ticket) -> bool:
        with self.writes.condition:
            return ticket.cancelled.is_set() or self.stopping or self.writes.draining

    async def _prepare(self, identifier: str, ticket: _Ticket, digest: str | None):
        try:
            from . import backup

            if self._cancelled(ticket):
                return
            ticket.folder = await run_in_threadpool(_Workspace.create, self.directory)
            if self._cancelled(ticket):
                raise InterruptedError
            target = ticket.folder.path / "snapshot"
            selection = {"version": ticket.version, "revision": ticket.revision}
            if ticket.waiting:
                ticket.filename = await run_in_threadpool(backup.export_waiting, ticket.waiting, target)
            elif digest is None:
                ticket.filename = await run_in_threadpool(backup.export_database, ticket.source, target,
                                                          lambda: self._cancelled(ticket), **selection)
            else:
                ticket.filename = await run_in_threadpool(backup.export_asset, ticket.source, digest, target, **selection)
            if self._cancelled(ticket) or not checked_path(target).is_file():
                raise InterruptedError
            ticket.token = secrets.token_hex(32)
        except Exception as exc:
            ticket.stale = isinstance(exc, catalog.StaleRevision)
            if not ticket.cancelled.is_set():
                logging.getLogger(__name__).warning("资料导出未完成 (%s)", type(exc).__name__)
            if ticket.folder:
                ticket.folder.cleanup()
                ticket.folder = None
        finally:
            with self.writes.condition:
                # Streaming checks the revision without holding the publication slot.
                if ticket.database:
                    self.writes.preparing_export = False
                    self.writes.materials_busy = False
                self.writes.active -= 1
                self.writes.condition.notify_all()
            if ticket.cancelled.is_set():
                self._drop(identifier)
            else:
                ticket.expiry = asyncio.get_running_loop().call_later(TICKET_SECONDS, self._drop, identifier)

    def _drop(self, identifier: str) -> None:
        ticket = self.tickets.pop(identifier, None)
        if ticket:
            if ticket.expiry:
                ticket.expiry.cancel()
            if ticket.folder:
                ticket.folder.cleanup()

    async def _verify(self, identifier: str, ticket: _Ticket) -> None:
        """Do not release a prepared snapshot if its safety revision is obsolete."""
        try:
            await run_in_threadpool(ticket.verify)
        except catalog.StaleRevision:
            if not ticket.transferring:
                self._drop(identifier)
            raise AdminError(409, "stale_revision") from None
        except (OSError, ValueError, sqlite3.Error):
            raise AdminError(503, "materials_unavailable") from None
        if self.tickets.get(identifier) is not ticket or ticket.transferring:
            raise AdminError(404, "materials_not_found")
        if not ticket.owner.active:
            self._drop(identifier)
            raise AdminError(401, "login_required")

    async def status(self, owner: Session, identifier: str) -> dict:
        ticket = self._unclaimed(owner, identifier)
        if not ticket.expiry:
            return {"status": "pending"}
        if not ticket.token:
            self._drop(identifier)
            if ticket.stale:
                raise AdminError(409, "stale_revision")
            return {"status": "failed"}
        await self._verify(identifier, ticket)
        if asyncio.get_running_loop().time() >= ticket.expiry.when():
            self._drop(identifier)
            raise AdminError(404, "materials_not_found")
        return {"status": "ready", "url": DOWNLOAD_PATH + ticket.token, "filename": ticket.filename}

    async def claim(self, owner: Session, request: Request) -> StreamingResponse:
        """Check the safety revision again before handing out prepared evidence."""
        if request.method != "GET":
            raise AdminError(405, "method_not_allowed")
        if "range" in request.headers:
            raise AdminError(416, "invalid_range")
        token = request.path_params["token"]
        for identifier, ticket in tuple(self.tickets.items()):
            if (ticket.token and ticket.token == token and ticket.owner is owner
                    and not ticket.transferring and ticket.expiry and ticket.folder):
                await self._verify(identifier, ticket)
                if asyncio.get_running_loop().time() >= ticket.expiry.when():
                    self._drop(identifier)
                    break
                # Claim before sending any bytes. No other request can claim this file.
                ticket.expiry.cancel()
                ticket.transferring = asyncio.current_task()
                return _Download(ticket.folder.path / "snapshot", ticket.filename,
                                 lambda: self._drop(identifier), ticket.verify, owner=ticket.owner)
        raise AdminError(404, "materials_not_found")

    async def close(self):
        self.stopping = True
        streams = {t.transferring for t in self.tickets.values()
                   if t.transferring and t.transferring is not asyncio.current_task()}
        for task in streams:
            task.cancel()
        await asyncio.gather(*streams, return_exceptions=True)
        await asyncio.gather(*(t.task for t in self.tickets.values() if t.task), return_exceptions=True)
        for identifier in list(self.tickets):
            self._drop(identifier)
