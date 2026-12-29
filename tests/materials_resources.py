"""Sample the isolated supervisor tree and summarize its private logs without copying requests."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time

import psutil

from tests.materials_latency import _vision_events
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager import processes


@dataclass
class Peaks:
    samples: int = 0
    skipped: int = 0
    rss: int = 0
    aggregate_vram: int = 0
    vram: dict[str, int] = field(default_factory=dict)
    worker_lost: bool = False
    checks: int = 0
    max_gap: float = 0.
    first_check: float = 0.
    last_check: float = 0.

    def observe_worker(self, worker: dict, now: float) -> None:
        if self.checks:
            self.max_gap = max(self.max_gap, now - self.last_check)
        else:
            self.first_check = now
        self.checks += 1
        self.last_check = now
        if not processes.is_alive(worker):
            self.worker_lost = True

    def sample(self, owner: dict, devices: Path = Path("/sys/class/kfd/kfd/proc")) -> None:
        if not processes.is_alive(owner):
            self.skipped += 1
            return
        rss = 0
        usage = Counter()
        try:
            supervisor = psutil.Process(owner["pid"])
            for proc in (supervisor, *supervisor.children(recursive=True)):
                try:
                    rss += proc.memory_info().rss
                    for path in (devices / str(proc.pid)).glob("vram_*"):
                        usage[path.name.removeprefix("vram_")] += int(path.read_text())
                except (FileNotFoundError, psutil.NoSuchProcess):
                    continue
        except (OSError, ValueError, psutil.Error):
            self.skipped += 1
            return
        if not processes.is_alive(owner):
            self.skipped += 1
            return
        self.samples += 1
        self.rss = max(self.rss, rss)
        # Per-device peaks can come from different sampling rounds.
        self.aggregate_vram = max(self.aggregate_vram, sum(usage.values()))
        for gpu, value in usage.items():
            self.vram[gpu] = max(self.vram.get(gpu, 0), value)


@contextmanager
def monitor(runtime: dict, interval: float = 1.0, *, worker: dict | None = None) -> Iterator[Peaks]:
    """Run alongside the workload. Neither the shutdown signal nor cleanup waits for a sampling interval."""
    owner = runtime["supervisor"]
    end = threading.Event()
    peaks = Peaks()
    started = time.monotonic()
    if worker:
        peaks.observe_worker(worker, started)

    def collect():
        while not end.is_set():
            if worker:
                peaks.observe_worker(worker, time.monotonic())
            peaks.sample(owner)
            end.wait(interval)

    thread = threading.Thread(target=collect, name="materials-resources")
    thread.start()
    try:
        yield peaks
    finally:
        end.set()
        thread.join()
        if worker:
            peaks.observe_worker(worker, time.monotonic())
        print(json.dumps({
            "run": runtime["runId"], "secondsObserved": round(time.monotonic() - started, 3),
            "sampleIntervalSeconds": interval, "samples": peaks.samples, "skipped": peaks.skipped,
            "workerChecks": peaks.checks, "workerLost": peaks.worker_lost, "maxWorkerGapSeconds": peaks.max_gap,
            "peakTreeRssMiB": round(peaks.rss / 2**20, 1) if peaks.samples else None,
            "peakTreeVramMiB": round(peaks.aggregate_vram / 2**20, 1) if peaks.vram else None,
            "peakTreeVramMiBByGpu": {gpu: round(value / 2**20, 1) for gpu, value in peaks.vram.items()} or None,
        }), flush=True)


def audit(db: Path, logs: Path, run_id: str) -> dict:
    """Check the stopped snapshot. Dispatch includes requests cancelled before sending."""
    with database.reader(db) as reader:
        assert reader.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert not reader.execute("PRAGMA foreign_key_check").fetchall()
        head = database.read_head(reader)
        assert head.pending is None, "普通停服后仍有未收尾的候选版本"
        assert not reader.execute("SELECT 1 FROM tasks WHERE status='running' LIMIT 1").fetchone()
    stats = {}
    sent = {}
    for event in _vision_events(logs, run_id):
        key = (event.wave, event.slot, event.request)
        row = stats.setdefault(event.purpose, Counter())
        if event.kind == "dispatch":
            sent[key] = event.stamp
            row["dispatch"] += 1
        if event.kind in ("cancel", "released", "unreleased", "complete"):
            row[event.kind] += 1
        if event.kind == "complete" and key in sent:
            row["completedMs"] += round((event.stamp - sent.pop(key)) / 1_000_000)
    return {"run": run_id, "integrity": "ok", "foreignKeyErrors": 0, "version": head.active,
            "epoch": head.epoch, "vision": stats}
