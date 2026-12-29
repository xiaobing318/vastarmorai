"""Separate reversible maintenance preparation from a final, bounded service stop."""

from __future__ import annotations

import asyncio
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path

from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from vastarmorai_mcp_runtime.activity import BusinessActivity
from vastarmorai_mcp_runtime.paths import checked_path

from . import lifecycle_gate, state


HEARTBEAT_TIMEOUT = 180.0
STOP_GRACE = 2.0
WRITE_TIMEOUT = 12.0


def resumes_generation(scope: Scope) -> bool:
    return scope["method"] == "GET" and scope["path"].rstrip("/") == "/v1/stream"


async def while_connected(request: Request, operation, *, writes: Writes | None = None):
    """Cancel a read on disconnect or final stop after consuming the request body."""
    async def disconnected():
        while (await request.receive())["type"] != "http.disconnect":
            pass

    reading = asyncio.create_task(operation)
    closed = asyncio.create_task(disconnected())
    try:
        if writes is not None:
            with writes.condition:
                if writes.stopping:
                    raise TaskClosed
                writes.streams.add(reading)
        done, _ = await asyncio.wait((reading, closed), return_when=asyncio.FIRST_COMPLETED)
        if closed in done:
            raise ClientDisconnect
    finally:
        for task in (reading, closed):
            task.cancel()
        try:
            await asyncio.gather(reading, closed, return_exceptions=True)
        finally:
            if writes is not None:
                with writes.condition:
                    writes.streams.discard(reading)
                    writes.condition.notify_all()
    # A read can finish before the event loop receives the cancellation.
    if writes is not None and writes.stopping:
        raise TaskClosed
    return reading.result()


class TaskClosed(RuntimeError):
    """An operation racing shutdown cannot obtain or renew a task lease."""


class Writes:
    """Block new work first. Seal the gate only after admitted tasks have finished."""

    def __init__(self, run_id: str = "") -> None:
        self.run_id = run_id
        self.condition = threading.Condition()
        self.task_commit = threading.Lock()
        self.active = 0
        # Only the update worker and the database snapshot preparation compete
        # for this slot. Streaming a finished download does not block updates.
        self.materials_busy = False
        self.preparing_export = False
        self.business = BusinessActivity()
        self.tasks: dict[str, float] = {}
        self.expire: Callable[[], None] | None = None
        self.interrupt: Callable[[], int] | None = None
        self.streams: set[asyncio.Task] = set()
        self.finish_by: float | None = None
        self.draining = False
        self.closed = False
        self.failed = False

    @property
    def stopping(self) -> bool:
        return self.finish_by is not None

    def allows_task(self, starting: bool) -> bool:
        with self.condition:
            return not self.closed and (self.finish_by is None or
                                        not starting and time.monotonic() < self.finish_by)

    def commit_task(self, identifier: str | None, starting: bool, commit: Callable[[], None],
                    removed: tuple[str, ...] = ()) -> None:
        # Serialize task acknowledgements without holding HTTP admission across disk I/O.
        with self.task_commit:
            if not self.allows_task(starting):
                raise TaskClosed
            commit()
            with self.condition:
                for expired in removed:
                    self.tasks.pop(expired, None)
                if identifier and starting:
                    # A heartbeat can already be committing when shutdown begins.
                    if self.stopping:
                        raise TaskClosed
                    self.tasks[identifier] = time.monotonic()
                elif identifier:
                    self.tasks.pop(identifier, None)
                if identifier:
                    self.business.touch()
                self.condition.notify_all()

    def begin_stop(self, grace: float = STOP_GRACE) -> None:
        """Stop dispatch and lease renewals before asking admitted streams to close."""
        with self.condition:
            if self.stopping:
                return
            self.draining = True
            self.finish_by = time.monotonic() + grace
            for stream in self.streams:
                try:
                    stream.get_loop().call_soon_threadsafe(stream.cancel)
                except RuntimeError:
                    # A closed loop cannot confirm completion. Still signal the others.
                    self.failed = True

    def finish_stop(self, timeout: float = WRITE_TIMEOUT) -> int:
        """Allow authenticated finishes briefly. Never extend that deadline with traffic."""
        self.begin_stop()
        deadline = time.monotonic() + timeout
        with self.condition:
            self.condition.wait_for(lambda: not self.tasks, min(self.finish_by, deadline) - time.monotonic())
            self.closed = True
            drained = self.condition.wait_for(
                lambda: not self.active and not self.streams, deadline - time.monotonic())
        # Never hold HTTP admission while waiting for SQLite or a task commit.
        interrupted = self.interrupt() if self.interrupt else 0
        if not drained:
            raise RuntimeError("停机等待业务写入或流关闭超时")
        if self.failed or self.tasks:
            raise RuntimeError("停机期间有业务写入未能确认")
        return interrupted

    def business_snapshot(self) -> dict[str, int]:
        """An abandoned browser task stops blocking once its last lease expires."""
        with self.condition:
            sample = self.business.snapshot()
            now = sample["sampledNs"]
            for seen in self.tasks.values():
                expiry = int((seen + HEARTBEAT_TIMEOUT) * 1_000_000_000)
                if expiry > now:
                    sample["active"] += 1
                else:
                    sample["lastActivityNs"] = max(sample["lastActivityNs"], expiry)
            return sample

    def stale_tasks(self) -> tuple[str, ...]:
        with self.condition:
            if self.active or self.failed:
                return ()
            cutoff = time.monotonic() - HEARTBEAT_TIMEOUT
            return tuple(key for key, seen in self.tasks.items() if seen < cutoff)

    def drain(self, timeout: float = 0) -> bool:
        with self.condition:
            self.draining = True
        # SQLite writers take the database lock before task_commit and condition.
        if self.expire and self.stale_tasks():
            self.expire()
        with self.condition:
            self.condition.wait_for(lambda: self.failed or not (self.active or self.tasks), timeout)
            if self.failed:
                raise RuntimeError("停机期间有业务写入失败，已中止维护")
            self.closed = not (self.active or self.tasks)
            return self.closed

    def resume(self) -> None:
        with self.condition:
            if not self.stopping:
                self.draining = self.closed = self.failed = False


class Preparation:
    """Both servers poll one run-specific request. The helper owns the all-instance timeout."""

    def __init__(self, directory: Path, writes: Writes, response: Path):
        self.directory = directory
        self.writes = writes
        self.response = response
        self.request: dict | None = None
        self.approved: dict | None = None
        self.ready = False
        self.replied = False

    def check_paths(self) -> None:
        """Distinguish a redirected control file from a transient read or write failure."""
        checked_path(self.directory.parent / "maintenance-request.json")
        checked_path(self.response)

    def poll(self, verify: Callable[[dict], bool] | None = None) -> None:
        path = self.directory.parent / "maintenance-request.json"
        try:
            request = state.read_json(path)
        except (OSError, ValueError):
            self.check_paths()
            request = None
        if not request and not self.request and not self.writes.failed:
            return
        pending = lifecycle_gate.maintenance_pending()
        if (not pending or not request or request.get("runId") != self.directory.name
                or set(request) != {"runId", "token"} or not isinstance(request["token"], str)
                or not re.fullmatch("[0-9a-f]{32}", request["token"])):
            if not pending or self.request:
                self.writes.resume()
                self.request = None
                self.replied = self.ready = False
            return
        if self.request != request:
            if self.request:
                self.writes.resume()
            self.request = request
            self.approved = None
            self.replied = self.ready = False
        if self.replied:
            return
        try:
            if not self.writes.drain() or (verify and not verify(request)):
                return
            reply = {**request, "status": "ready"}
        except (RuntimeError, OSError, ValueError) as exc:
            reply = {**request, "status": "failed", "error": str(exc)}
        try:
            if state.read_json(path) != request:
                return
            state.write_json(self.response, reply)
            self.ready = reply["status"] == "ready"
            if self.ready:
                self.approved = request
            self.replied = True
        except (OSError, ValueError):
            # Leave transient acknowledgement failures to the helper's timeout.
            self.check_paths()


class WriteGate:
    def __init__(self, app: ASGIApp, *, writes: Writes, stream: Callable[[Scope], bool] | None = None):
        self.app = app
        self.writes = writes
        self.stream = stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        writes = self.writes
        writing = scope["method"] not in {"GET", "HEAD", "OPTIONS"} or resumes_generation(scope)
        status = 500
        started = ended = False

        async def track(message: Message) -> None:
            nonlocal status, started, ended
            if message["type"] == "http.response.start":
                status = message["status"]
                started = True
            elif message["type"] == "http.response.body":
                ended = not message.get("more_body", False)
            await send(message)

        stream = None
        with writes.condition:
            if writes.stopping:
                blocked = (scope["method"] != "POST" or scope["path"] != "/vastarmorai/tasks/finish"
                           or not writes.tasks or not writes.allows_task(False))
            else:
                # Maintenance can be cancelled. Keep existing leases alive until it commits.
                blocked = writing and (writes.closed or (
                    scope["path"] not in {"/vastarmorai/tasks/finish", "/vastarmorai/tasks/heartbeat",
                                          "/vastarmorai/tasks/status"}
                    and (writes.draining or lifecycle_gate.maintenance_pending())
                ))
            if not blocked:
                if writing:
                    writes.active += 1
                if self.stream and self.stream(scope):
                    stream = asyncio.create_task(self.app(scope, receive, track))
                    writes.streams.add(stream)
        if blocked:
            reason = "stopping" if writes.stopping else "maintenance"
            response = JSONResponse({"error": reason}, status_code=503, headers={"X-Vastarmor-Gate": reason})
            await response(scope, receive, send)
            return

        completed = False
        try:
            if stream is None:
                await self.app(scope, receive, track)
            else:
                try:
                    await stream
                except asyncio.CancelledError:
                    if not writes.stopping or asyncio.current_task().cancelling():
                        raise
                    if not started:
                        await JSONResponse({"error": "stopping"}, status_code=503)(scope, receive, send)
                    elif not ended:
                        # No synthetic completion marker on an interrupted SSE stream.
                        await send({"type": "http.response.body", "body": b""})
            completed = True
        finally:
            with writes.condition:
                details = scope.get("state", {})
                # A long model stream may outlive the tab's last heartbeat. Give its
                # authenticated finish a fresh window once the response is complete.
                if not writes.stopping and (identifier := details.get("generationTask")) in writes.tasks:
                    writes.tasks[identifier] = time.monotonic()
                if stream is not None:
                    writes.streams.discard(stream)
                aborted = writes.stopping and (stream is not None or details.get("taskClosed"))
                failed = details.get("persistenceFailed") or (writing and (not completed or status >= 500)
                                                           and not aborted)
                if failed and (writes.draining or lifecycle_gate.maintenance_pending()):
                    writes.failed = True
                if writing:
                    writes.active -= 1
                writes.condition.notify_all()
