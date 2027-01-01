"""Bounded, shared in-flight observation for confirmed resident chat and embedding models."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING

import httpx
import psutil

from . import processes, resource_models
from .resource_models import Worker, live_max_age
from .resource_slots import SlotTracker
from .resource_transport import read_slots

if TYPE_CHECKING:
    from vastarmorai_mcp_materials.config import EmbeddingSettings


@dataclass(frozen=True)
class Target:
    worker: Worker
    generation: str
    slots: int
    restriction: str | None


@dataclass(frozen=True)
class EmbeddingTarget(Target):
    settings: EmbeddingSettings = field(repr=False)
    current: Callable[[], bool] = field(repr=False, compare=False)

    def alive(self) -> bool:
        """Check the native worker as well as the authenticated router connection."""
        _, pid, born = self.worker
        try:
            worker = psutil.Process(pid)
            return (self.current() and worker.create_time() == born and worker.ppid() == self.settings.pid
                    and worker.status() not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD))
        except (psutil.Error, OSError):
            return False


# Public model IDs are always strings. The single private router has its own
# key even if its model name is also present on the main router.
type Key = str | None


@dataclass(eq=False)
class _Stream:
    name: Key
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
        self._targets: dict[Key, Target] = {}
        self._expires: dict[Key, float] = {}
        self._embedding_metrics: resource_models.EmbeddingMetrics | None = None
        self._streams: dict[Key, _Stream] = {}
        self._disabled: dict[Key, Worker] = {}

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
            self._revoke_main("")
            self._targets.update(targets)
            self._expires.update(dict.fromkeys(targets, stamp + 15))
            # A temporary gap in model events cannot undo a worker's access denial.
            self._disabled = {name: worker for name, worker in self._disabled.items()
                              if name not in targets or targets[name].worker == worker}
            self._schedule()

    def _revoke_main(self, name: str) -> None:
        for key in (name,) if name else list(self._targets):
            if key is not None:
                self._targets.pop(key, None)
                self._expires.pop(key, None)

    def revoke(self, name: str = "") -> None:
        with self._lock:
            self._revoke_main(name)
            self._schedule()

    def embedding(self, target: EmbeddingTarget | None, stamp: float) -> None:
        """Only the private sampler can register or withdraw the private route."""
        with self._lock:
            if target is None and None not in self._targets:
                return
            if target != self._targets.get(None) or stamp >= self._expires.get(None, 0):
                self._embedding_metrics = None
            if target and target.worker != self._disabled.get(None):
                self._disabled.pop(None, None)
            if target is None:
                self._targets.pop(None, None)
                self._expires.pop(None, None)
            else:
                self._targets[None] = target
                self._expires[None] = stamp + 15
            self._schedule()

    def metrics(self, target: EmbeddingTarget, text: str | None, count: int | None, at: float, stamp: float) -> None:
        with self._lock:
            if target != self._targets.get(None) or stamp >= self._expires.get(None, 0):
                return
            self._embedding_metrics = (resource_models.EmbeddingMetrics.sample(
                self._embedding_metrics, text, count, at, stamp) if text is not None else None)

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
                stream = _Stream(name, target, period, now + index * .1)
                # When a peer joins or leaves, keep the last reading until it
                # expires. Never carry it across a change in the worker itself.
                if old and old.target == target and old.observed is not None:
                    stream.result, stream.observed = old.result, old.observed
                streams[name] = stream
        self._streams = streams
        self._wake()

    @contextmanager
    def publication(self, models: list[dict]):
        """Keep revocation atomic with the host sampler's in-memory and queue append."""
        with self._lock:
            now = resource_models.monotonic()
            for row in models:
                name = None if row.get("role") == "embedding" else row["name"]
                if name is None:
                    # The runtime owns statusAt. Only a real metrics sample supplies at.
                    row["at"] = None
                if row.get("status") != "loaded":
                    continue
                target = self._targets.get(name)
                if (not target or row["generation"] != target.generation or now >= self._expires[name]
                        or isinstance(target, EmbeddingTarget) and row["name"] != target.settings.model):
                    row["liveStatus"] = "unverified"
                    continue
                if name is None and self._embedding_metrics and now - self._embedding_metrics.stamp <= 15:
                    row.update(self._embedding_metrics.fields)
                if name in self._disabled:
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
                and resource_models.monotonic() < min(until, self._expires.get(stream.name, 0)))

    def _publish(self, stream: _Stream, rows: object, at: float, stamp: float, until: float) -> None:
        # Only the single in-flight task for this stream mutates its differencer.
        tracker = stream.tracker or SlotTracker(stream.target.slots, stream.interval, embedding=stream.name is None)
        result = tracker.observe(rows, at, stamp)
        with self._lock:
            if not self._current(stream, until):
                raise TimeoutError
            stream.tracker, stream.result, stream.observed = tracker, result, stamp
            stream.failures = 0

    def _private_slots(self, stream: _Stream, target: EmbeddingTarget, until: float) -> tuple[list, float, float]:
        from vastarmorai_mcp_materials.embedding_client import observe_cancelled, observe_monitor, request_slots

        observed = None

        def mark(event: str) -> None:
            nonlocal observed
            if event == "body":
                observed = resource_models.time(), resource_models.monotonic()

        def cancelled() -> bool:
            with self._lock:
                if not self._current(stream, until):
                    return True
            return not target.current()

        if not target.alive():
            raise ValueError("嵌入模型进程已更改")
        with observe_cancelled(cancelled), observe_monitor(mark):
            rows = request_slots(target.settings, timeout=until - resource_models.monotonic())
        if not observed or not target.alive():
            raise ValueError("嵌入响应不完整或模型进程已更改")
        return rows, *observed

    async def _poll(self, client: httpx.AsyncClient, stream: _Stream) -> None:
        until = stream.last_start + 1

        def valid() -> bool:
            if not self.alive(stream.target.worker):
                return False
            with self._lock:
                return self._current(stream, until)

        try:
            if isinstance(stream.target, EmbeddingTarget):
                # Wait for the private socket to close before counting its
                # place as free, including after a settings or worker change.
                rows, at, stamp = await asyncio.to_thread(self._private_slots, stream, stream.target, until)
            else:
                async with asyncio.timeout_at(until):
                    rows, at, stamp = await read_slots(client, stream.name, valid)
            self._publish(stream, rows, at, stamp, until)
        except Exception as exc:
            # Never log request objects, credentials, response text or native slot parameters.
            with self._lock:
                if self._streams.get(stream.name) is not stream:
                    return
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else getattr(exc, "status", None)
                if status in (401, 403, 404, 405, 501):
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
                    elif stream.name is not None and not self._current(stream, float("inf")):
                        task.cancel()
                now = resource_models.monotonic()
                delay = None
                with self._lock:
                    expired = [key for key, deadline in self._expires.items() if now >= deadline]
                    if expired:
                        for key in expired:
                            self._targets.pop(key, None)
                            self._expires.pop(key)
                        self._schedule()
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
