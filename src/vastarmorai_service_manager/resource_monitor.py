"""One sampler per supervisor. Readers consume immutable observations without polling services."""
from __future__ import annotations

import logging
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .resource_host import HostSampler
from .resource_models import observed_by
from .resource_settings import ResourceSettings
from .resource_store import RETENTION_SECONDS, ResourceStore

if TYPE_CHECKING:
    from .resource_live import LiveObserver


_SLOW_INTERVAL = 5
_STALE = 15
_CAPACITY = 6000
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
    def __init__(self, data_dir: Path, models_root: Path, *, models: Reader, requests: Reader, services: Reader,
                 logger: logging.Logger | None = None, live: LiveObserver | None = None):
        self._log = logger or logging.getLogger(__name__)
        self._host = HostSampler(data_dir, models_root)
        self._models = models
        self._live = live
        self._requests = requests
        self._services = services
        self._settings = ResourceSettings(data_dir)
        self._active = self._settings.snapshot()
        self._store = ResourceStore(data_dir, logger=logger)
        self._samples: deque[dict] = deque(maxlen=_CAPACITY)
        self._sequence = 0
        self._epoch = secrets.token_hex(12)
        self._clear_sources()
        self._lock = threading.Lock()
        self._saving = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._run, name="resource-monitor", daemon=True)
        # A stalled mount must not hold up device discovery, MCP status or gateway reads.
        self._probes = {
            name: threading.Thread(target=self._periodic, args=(read,), name=f"resource-{name}", daemon=True)
            for name, read in (
                ("devices", self._host.refresh_devices), ("volumes", self._read_volumes),
                ("services", self._read_services), ("requests", self._read_requests),
            )
        }

    def _clear_sources(self) -> None:
        self._recent = _Latest()
        self._prior_requests: list[dict] = []
        self._status = _Latest()
        self._volumes = _Latest()
        self._model_rows: list[dict] | None = None
        self._last: float | None = None

    def settings(self) -> dict:
        with self._saving:
            return self._settings.snapshot()

    def save_settings(self, body: dict) -> dict:
        # Serialize disk replacement and activation without holding up samples during fsync.
        with self._saving:
            if self._stop.is_set():
                raise RuntimeError("资源采集正在停止")
            saved = self._settings.save(body)
            with self._lock:
                changed = self._active["settings"]["intervalMs"] != saved["settings"]["intervalMs"]
                self._active = deepcopy(saved)
                self._epoch = secrets.token_hex(12)
                if changed:
                    if self._live and self._thread.ident is not None and not self._stop.is_set():
                        self._live.configure(saved["settings"]["intervalMs"])
                    self._wake.set()
            return saved

    def _publish(self, sample: dict) -> None:
        while self._samples and sample["at"] - self._samples[0]["at"] >= RETENTION_SECONDS:
            self._samples.popleft()
        self._samples.append({**sample, "models": self._model_rows or [], "volumes": self._volumes.rows,
                              "volumesAt": self._volumes.at, "volumesStale": self._volumes.observed is None})
        self._sequence += 1

    def _restore(self, now: float) -> None:
        for source, at, payload in self._store.start(now):
            if source == "models":
                self._model_rows = observed_by(payload, at)
            elif source == "volumes":
                self._volumes = _Latest(payload, at)
            elif source == "services":
                self._status = _Latest(payload, at)
            elif source == "requests":
                self._recent = _Latest([], at)
                # Annotate only the admin response. The store keeps the original anonymous fields.
                self._prior_requests = [dict(row, previousRun=True) for row in payload]
            elif source == "host":
                if self._model_rows:
                    self._model_rows = observed_by(self._model_rows, at)
                self._publish(payload)
        # A new process has no live observations. Never extend an old model generation.
        self._model_rows = None

    def start(self) -> None:
        with self._lock:
            if self._thread.ident is None and not self._stop.is_set():
                self._restore(time.time())
                if self._live:
                    self._live.configure(self._active["settings"]["intervalMs"])
                for probe in self._probes.values():
                    probe.start()
                self._thread.start()

    def stop(self, deadline: float | None = None) -> None:
        end = time.monotonic() + 3
        if deadline is not None:
            end = min(end, deadline)
        with self._lock:
            self._stop.set()
            if self._live:
                self._live.configure(None)
            self._wake.set()
        # A blocked native probe must not consume the writer's flush budget.
        self._store.stop(end)
        for thread in (self._thread, *self._probes.values()):
            if thread.ident is not None and thread is not threading.current_thread():
                thread.join(timeout=max(0, end - time.monotonic()))
                if thread.is_alive():
                    self._log.warning("资源探测线程 %s 未及时退出，已停止接收其结果", thread.name)

    def _window(self, cursor: str | None, cutoff: float) -> tuple[bool, list[dict]]:
        prefix = self._epoch + "."
        start = (cursor or "").removeprefix(prefix)
        reset = True
        count = len(self._samples)
        if cursor and cursor.startswith(prefix) and start.isascii() and start.isdecimal() and len(start) <= 20:
            delta = self._sequence - int(start)
            if 0 <= delta <= count:
                reset, count = False, delta
        rows = []
        for sample in reversed(self._samples):
            if len(rows) == count or sample["at"] <= cutoff:
                break
            rows.append(sample)
        rows.reverse()
        return reset, rows

    def snapshot(self, cursor: str | None = None) -> dict:
        with self._lock:
            now, wall = time.monotonic(), time.time()
            stopped = self._stop.is_set()
            settings = self._active["settings"]
            minutes = settings["windowMinutes"]
            reset, samples = self._window(cursor, wall - minutes * 60)
            requests = [row for row in self._recent.rows + self._prior_requests
                        if wall - RETENTION_SECONDS < row.get("at", wall) <= wall]
            requests.sort(key=lambda row: row.get("at", wall), reverse=True)
            result = {
                "intervalSeconds": settings["intervalMs"] / 1000, "windowMinutes": minutes,
                "revision": self._active["revision"], "cursor": f"{self._epoch}.{self._sequence}",
                "reset": reset, "samples": samples, "snapshotAt": wall,
                "stale": stopped or self._last is None or now - self._last > _STALE,
                "requests": requests[:_REQUESTS], "requestsAt": self._recent.at,
                "requestsStale": stopped or self._recent.stale(now),
                "services": self._status.rows, "servicesAt": self._status.at,
                "servicesStale": stopped or self._status.stale(now),
            }
        result["storage"] = self._store.status()
        return deepcopy(result)

    def _sample(self) -> None:
        started, at = time.monotonic(), time.time()
        with self._lock:
            interval = self._active["settings"]["intervalMs"]
            elapsed = None if self._last is None else started - self._last
            previous = self._samples[-1] if self._samples else None
            reset = previous is not None and at <= previous["at"]
            if (previous is None or reset or interval != previous["intervalMs"]
                    or at - previous["at"] > interval * .0015
                    or elapsed is not None and not 0 < elapsed < interval * .0015):
                elapsed = None
        sample = {"at": at, "intervalMs": interval, "breakBefore": elapsed is None, **self._host.sample(elapsed)}
        if self._stop.is_set():
            return
        models = _read(self._models) or []
        with self._lock, self._live.publication(models) if self._live else nullcontext():
            if self._stop.is_set() or interval != self._active["settings"]["intervalMs"]:
                return
            # Timestamp completion so any slow observations attached below precede
            # this sample in both the in-memory and the restored timelines.
            sample["at"] = at = time.time()
            if reset or previous is not None and at <= previous["at"]:
                sample.update(breakBefore=True, cpuPercent=None, readBps=None, writeBps=None)
                self._epoch = secrets.token_hex(12)
                self._samples.clear()
                self._clear_sources()
                self._store.reset()
            models = observed_by(models, at)
            if models != self._model_rows:
                self._model_rows = models
                self._store.append("models", at, models)
            self._publish(sample)
            self._store.append("host", at, sample)
            self._last = started

    def _observe(self, source: str, reader: Reader, limit: int | None = None) -> None:
        started = time.monotonic()
        rows = _read(reader, limit)
        with self._lock:
            if self._stop.is_set():
                return
            now, at = time.monotonic(), time.time()
            if source == "requests" and now - started > 2:
                rows = None
            latest = {"requests": self._recent, "services": self._status, "volumes": self._volumes}[source]
            latest.update(rows, at, now)
            if rows is not None:
                self._store.append(source, at, rows)

    def _read_volumes(self) -> None:
        self._observe("volumes", self._host.volumes)

    def _read_services(self) -> None:
        self._observe("services", self._services)

    def _read_requests(self) -> None:
        self._observe("requests", self._requests, _REQUESTS)

    def _periodic(self, read: Callable[[], None]) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            read()
            remaining = started + _SLOW_INTERVAL - time.monotonic()
            self._stop.wait(remaining if remaining > 0 else _SLOW_INTERVAL)

    def _run(self) -> None:
        due = time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                if self._wake.is_set():
                    self._wake.clear()
                    due = time.monotonic()
                interval = self._active["settings"]["intervalMs"] / 1000
            try:
                self._sample()
            except Exception:
                # A failed probe creates a gap. Never replay missed ticks in a burst.
                pass
            due += interval
            now = time.monotonic()
            if due <= now:
                due += (int((now - due) / interval) + 1) * interval
            self._wake.wait(due - now)
