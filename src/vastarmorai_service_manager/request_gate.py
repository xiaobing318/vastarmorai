"""Keep maintenance reversible until each instance has acknowledged durable writes."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from pathlib import Path

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from vastarmorai_mcp_runtime.activity import BusinessActivity
from vastarmorai_mcp_runtime.paths import checked_path

from . import lifecycle_gate, state


HEARTBEAT_TIMEOUT = 180.0


class Writes:
    """Block new work first. Seal the gate only after admitted tasks have finished."""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.task_commit = threading.Lock()
        self.active = 0
        # Only the update worker and the database snapshot preparation compete
        # for this slot. Streaming a finished download does not block updates.
        self.materials_busy = False
        self.business = BusinessActivity()
        self.tasks: dict[str, float] = {}
        self.expire: Callable[[], None] | None = None
        self.draining = False
        self.closed = False
        self.failed = False

    def commit_task(self, identifier: str | None, starting: bool, commit: Callable[[], None],
                    removed: tuple[str, ...] = ()) -> None:
        # Serialize task acknowledgements without holding HTTP admission across disk I/O.
        with self.task_commit:
            commit()
            with self.condition:
                for expired in removed:
                    self.tasks.pop(expired, None)
                if identifier and starting:
                    self.tasks[identifier] = time.monotonic()
                elif identifier:
                    self.tasks.pop(identifier, None)
                if identifier:
                    self.business.touch()
                self.condition.notify_all()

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
    def __init__(self, app: ASGIApp, *, writes: Writes):
        self.app = app
        self.writes = writes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] in {"GET", "HEAD", "OPTIONS"}:
            await self.app(scope, receive, send)
            return
        # Both exceptions require the existing task id and its original token.
        writes = self.writes
        with writes.condition:
            blocked = writes.closed or (
                scope["path"] not in {"/vastarmorai/tasks/finish", "/vastarmorai/tasks/heartbeat"}
                and (writes.draining or lifecycle_gate.maintenance_pending())
            )
            if not blocked:
                writes.active += 1
        if blocked:
            await JSONResponse({"error": "maintenance"}, status_code=503)(scope, receive, send)
            return

        status = 500

        async def track(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        completed = False
        try:
            await self.app(scope, receive, track)
            completed = True
        finally:
            with writes.condition:
                details = scope.get("state", {})
                # A long model stream may outlive the tab's last heartbeat. Give its
                # authenticated finish a fresh window once the response is complete.
                if (identifier := details.get("generationTask")) in writes.tasks:
                    writes.tasks[identifier] = time.monotonic()
                failed = not completed or status >= 500 or details.get("persistenceFailed")
                if failed and (writes.draining or lifecycle_gate.maintenance_pending()):
                    writes.failed = True
                writes.active -= 1
                writes.condition.notify_all()
