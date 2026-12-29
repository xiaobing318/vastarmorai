"""One in-memory resource history per supervisor run. Admin reads never poll a service."""
from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from .resource_host import HostSampler


_INTERVAL = 5
_STALE = 15
_HISTORY = 180
_REQUESTS = 20
type Reader = Callable[[], list[dict] | None]


def _read(reader: Reader, limit: int | None = None) -> list[dict] | None:
    """Providers expose only public admin fields. Never retain their mutable objects or error messages."""
    try:
        rows = reader()
        if isinstance(rows, list):
            selected = rows[:limit]
            if all(isinstance(row, dict) for row in selected):
                return deepcopy(selected)
    except Exception:
        pass
    return None


@dataclass
class _Latest:
    rows: list[dict] = field(default_factory=list)
    at: float | None = None
    observed: float | None = None

    def update(self, rows: list[dict] | None, at: float, observed: float) -> None:
        if rows is None:
            self.observed = None
        else:
            self.rows, self.at, self.observed = rows, at, observed

    def stale(self, now: float) -> bool:
        return self.observed is None or now - self.observed > _STALE


class ResourceMonitor:
    def __init__(self, data_dir: Path, models_root: Path, *, models: Reader, requests: Reader, services: Reader):
        self._host = HostSampler(data_dir, models_root)
        self._models = models
        self._requests = requests
        self._services = services
        self._recent = _Latest()
        self._status = _Latest()
        self._samples = deque(maxlen=_HISTORY)
        self._last: float | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._requested = threading.Event()
        self._thread = threading.Thread(target=self._run, name="resource-monitor", daemon=True)
        self._reader = threading.Thread(target=self._run_requests, name="resource-requests", daemon=True)

    def start(self) -> None:
        with self._lock:
            if self._thread.ident is None and not self._stop.is_set():
                self._reader.start()
                self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._requested.set()
        deadline = time.monotonic() + 3
        for thread in (self._thread, self._reader):
            if thread.ident is not None and thread is not threading.current_thread():
                thread.join(timeout=max(0, deadline - time.monotonic()))

    def snapshot(self) -> dict:
        with self._lock:
            now = time.monotonic()
            stopped = self._stop.is_set()
            result = {
                "intervalSeconds": _INTERVAL, "stale": stopped or self._last is None or now - self._last > _STALE,
                "samples": list(self._samples),
                "requests": self._recent.rows, "requestsAt": self._recent.at,
                "requestsStale": stopped or self._recent.stale(now),
                "services": self._status.rows, "servicesAt": self._status.at,
                "servicesStale": stopped or self._status.stale(now),
            }
        # Nothing in the published samples is mutated. Copy outside the lock for callers.
        return deepcopy(result)

    def _sample(self) -> None:
        started, at = time.monotonic(), time.time()
        elapsed = None if self._last is None else started - self._last
        reset = bool(self._samples and at <= self._samples[-1]["at"])
        if reset or elapsed is not None and not 0 < elapsed < _INTERVAL * 1.5:
            elapsed = None
        sample = {"at": at, **self._host.sample(elapsed)}
        if self._stop.is_set():
            return
        sample["models"] = _read(self._models) or []
        if self._stop.is_set():
            return
        services = _read(self._services)
        service_at, service_stamp = time.time(), time.monotonic()
        with self._lock:
            if self._stop.is_set():
                return
            if reset:
                self._samples.clear()
            while self._samples and at - self._samples[0]["at"] >= _HISTORY * _INTERVAL:
                self._samples.popleft()
            self._samples.append(sample)
            self._last = started
            self._status.update(services, service_at, service_stamp)

    def _read_requests(self) -> None:
        started = time.monotonic()
        requests = _read(self._requests, _REQUESTS)
        with self._lock:
            if not self._stop.is_set():
                now = time.monotonic()
                self._recent.update(requests if now - started <= 2 else None, time.time(), now)

    def _run_requests(self) -> None:
        # A native socket ownership lookup can outlive the async HTTP timeout.
        # Coalesce ticks until it returns, keeping the host history independent.
        while not self._stop.is_set():
            self._requested.wait()
            if self._stop.is_set():
                break
            self._read_requests()
            self._requested.clear()

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self._sample()
            except Exception:
                # An unavailable host probe must not stop the loop or produce recurring log writes.
                pass
            if not self._stop.is_set():
                self._requested.set()
            remaining = started + _INTERVAL - time.monotonic()
            self._stop.wait(remaining if remaining > 0 else _INTERVAL)
