"""Bounded, shared in-flight observation for confirmed resident main models."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock

import httpx
import psutil

from . import processes, resource_models
from .resource_models import Worker, live_max_age
from .resource_slots import SlotTracker
from .resource_transport import read_slots


@dataclass(frozen=True)
class Target:
    worker: Worker
    generation: str
    slots: int
    restriction: str | None


@dataclass(eq=False)
class _Stream:
    name: str
    target: Target
    interval: int
    due: float
    last_start: float = 0
    failures: int = 0
    tracker: SlotTracker | None = None
    observed: float | None = None
    result: dict = field(default_factory=lambda: {"liveStatus": "waiting"})


class LiveObserver:
    """Network tasks belong to the usage loop. Settings and stop can revoke them synchronously."""

    def __init__(self, router: dict):
        self._router = router
        self._lock = Lock()
        self._signal: tuple[asyncio.AbstractEventLoop, asyncio.Event] | None = None
        self._interval: int | None = None
        self._targets: dict[str, Target] = {}
        self._expires = 0.0
        self._streams: dict[str, _Stream] = {}
        self._disabled: dict[str, Worker] = {}

    def _wake(self) -> None:
        if self._signal:
            loop, event = self._signal
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                pass  # The accounting loop has closed.

    def configure(self, interval_ms: int | None) -> None:
        with self._lock:
            if self._interval != interval_ms:
                self._interval = interval_ms
                self._streams.clear()
                self._schedule()

    def reconcile(self, targets: dict[str, Target], stamp: float) -> None:
        with self._lock:
            self._targets = targets
            # A temporary gap in model events cannot undo a worker's access denial.
            self._disabled = {name: worker for name, worker in self._disabled.items()
                              if name not in targets or targets[name].worker == worker}
            self._expires = stamp + 15
            self._schedule()

    def revoke(self, name: str = "") -> None:
        with self._lock:
            if name:
                self._targets.pop(name, None)
            else:
                self._targets.clear()
            self._schedule()

    def _schedule(self) -> None:
        eligible = {name: target for name, target in self._targets.items()
                    if not target.restriction and name not in self._disabled and self._interval}
        period = max(self._interval or 0, 100 * len(eligible))
        now = resource_models.monotonic()
        streams = {}
        for index, (name, target) in enumerate(eligible.items()):
            old = self._streams.get(name)
            if old and old.target == target and old.interval == period:
                streams[name] = old
            else:
                streams[name] = _Stream(name, target, period, now + index * .1)
        self._streams = streams
        self._wake()

    @contextmanager
    def publication(self, models: list[dict]):
        """Keep revocation atomic with the host sampler's in-memory and queue append."""
        with self._lock:
            now = resource_models.monotonic()
            for row in models:
                if row.get("role") == "embedding" or row.get("status") != "loaded":
                    continue
                name = row["name"]
                target = self._targets.get(name)
                if not target or row["generation"] != target.generation or now >= self._expires:
                    row["liveStatus"] = "unverified"
                elif name in self._disabled:
                    row["liveStatus"] = "disabled"
                elif stream := self._streams.get(name):
                    row["liveIntervalMs"] = stream.interval
                    if stream.observed is not None and now - stream.observed > live_max_age(stream.interval):
                        row.update(liveAt=stream.result.get("liveAt"), liveStatus="stale")
                    else:
                        row.update(stream.result)
                else:
                    row["liveStatus"] = target.restriction or "waiting"
            yield models

    def alive(self, worker: Worker) -> bool:
        _, pid, born = worker
        try:
            proc = psutil.Process(pid)
            return (proc.create_time() == born and proc.status() not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)
                    and proc.ppid() == self._router["pid"] and processes.is_alive(self._router))
        except (OSError, psutil.Error):
            return False

    def _current(self, stream: _Stream, until: float) -> bool:
        return (self._streams.get(stream.name) is stream
                and resource_models.monotonic() < min(until, self._expires))

    def _publish(self, stream: _Stream, rows: object, at: float, stamp: float, until: float) -> None:
        # Only the single in-flight task for this stream mutates its differencer.
        tracker = stream.tracker or SlotTracker(stream.target.slots, stream.interval)
        result = tracker.observe(rows, at, stamp)
        with self._lock:
            if not self._current(stream, until):
                raise TimeoutError
            stream.tracker, stream.result, stream.observed = tracker, result, stamp
            stream.failures = 0

    async def _poll(self, client: httpx.AsyncClient, stream: _Stream) -> None:
        until = stream.last_start + 1

        def valid() -> bool:
            if not self.alive(stream.target.worker):
                return False
            with self._lock:
                return self._current(stream, until)

        try:
            async with asyncio.timeout_at(until):
                rows, at, stamp = await read_slots(client, stream.name, valid)
                self._publish(stream, rows, at, stamp, until)
        except Exception as exc:
            # Never log request objects, credentials, response text or native slot parameters.
            with self._lock:
                if self._streams.get(stream.name) is not stream:
                    return
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403, 404, 405, 501):
                    self._disabled[stream.name] = stream.target.worker
                    self._schedule()
                    return
                stream.tracker = None
                stream.result = {"liveStatus": "error", "liveAt": stream.result.get("liveAt")}
                stream.observed = None
                stream.failures = min(6, stream.failures + 1)
                stream.due = resource_models.monotonic() + min(5, .001 * stream.interval * 2**stream.failures)
        finally:
            # A slow response skips ticks. It does not leave an immediate catch-up request.
            now = resource_models.monotonic()
            period = stream.interval * .001
            if stream.due <= now:
                stream.due += (int((now - stream.due) / period) + 1) * period

    async def run(self, client: httpx.AsyncClient) -> None:
        wake = asyncio.Event()
        with self._lock:
            self._signal = asyncio.get_running_loop(), wake
        running: dict[_Stream, asyncio.Task] = {}
        starts: deque[float] = deque(maxlen=10)
        try:
            while True:
                wake.clear()
                for stream, task in list(running.items()):
                    if task.done():
                        del running[stream]
                        if not task.cancelled():
                            task.result()
                    elif not self._current(stream, float("inf")):
                        task.cancel()
                now = resource_models.monotonic()
                delay = None
                with self._lock:
                    if now >= self._expires:
                        self._streams.clear()
                    busy = {stream.name for stream in running}
                    ready = [s for s in self._streams.values() if s.name not in busy]
                    if ready and len(running) < 2:
                        due = min(s.due for s in ready)
                        if starts:
                            due = max(due, starts[-1] + .095)
                        if len(starts) == 10:
                            due = max(due, starts[0] + 1)
                        if due <= now:
                            stream = min((s for s in ready if s.due <= now), key=lambda s: (s.last_start, s.due))
                            stream.last_start = now
                            starts.append(now)
                            stream.due += stream.interval * .001
                            task = asyncio.create_task(self._poll(client, stream))
                            task.add_done_callback(lambda _: wake.set())
                            running[stream] = task
                            continue
                        delay = due - now
                try:
                    async with asyncio.timeout(delay):
                        await wake.wait()
                except TimeoutError:
                    pass
        finally:
            with self._lock:
                self._signal = None
                self._streams.clear()
            for task in running.values():
                task.cancel()
            await asyncio.gather(*running.values(), return_exceptions=True)
