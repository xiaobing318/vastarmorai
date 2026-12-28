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
        self._thread = threading.Thread(target=self._run, name="resource-monitor", daemon=True)

    def start(self) -> None:
        with self._lock:
            if self._thread.ident is None and not self._stop.is_set():
                self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.ident is not None and self._thread is not threading.current_thread():
            # The loopback reader has a two-second budget. Never block shutdown indefinitely on a driver.
            self._thread.join(timeout=3)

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
        if self._stop.is_set():
            return
        requests = _read(self._requests, _REQUESTS)
        with self._lock:
            if self._stop.is_set():
                return
            if reset:
                self._samples.clear()
            self._samples.append(sample)
            self._last = started
            self._status.update(services, service_at, service_stamp)
            self._recent.update(requests, time.time(), time.monotonic())

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self._sample()
            except Exception:
                # An unavailable host probe must not stop the loop or produce recurring log writes.
                pass
            remaining = started + _INTERVAL - time.monotonic()
            self._stop.wait(remaining if remaining > 0 else _INTERVAL)
