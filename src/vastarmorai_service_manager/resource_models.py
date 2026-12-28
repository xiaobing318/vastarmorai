"""In-memory public view of already verified llama observations."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
import secrets
import threading
from time import monotonic
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .analytics import SampleBatch, WorkerReading


type Worker = tuple[int, int, float]
_STALE = 15
_MAX_WINDOW = 7.5  # one five-second interval plus jitter, never bridge a missed sample
_GAUGES = {
    "llamacpp:requests_processing": "active",
    "llamacpp:requests_deferred": "queued",
    "llamacpp:n_tokens_max": "highWater",
    "llamacpp:prompt_tokens_seconds": "nativePromptTps",
    "llamacpp:predicted_tokens_seconds": "nativeGenerationTps",
}
_FIELDS = ("generation", "slots", "context", "used", "promptTps", "generationTps", *_GAUGES.values())


def slot_usage(row: dict) -> int:
    """Estimate logical tokens without counting decoded text already in the buffer twice."""
    decoded = row.get("next_token", [{}])[0].get("n_decoded", 0)
    return max(row.get("n_prompt_tokens", 0),
               row.get("n_prompt_tokens_processed", 0) + row.get("n_prompt_tokens_cache", 0) + decoded)


def _option(args: object, flags: tuple[str, str]) -> int | None:
    if isinstance(args, list):
        for flag, value in zip(args, args[1:]):
            if flag in flags and isinstance(value, str) and re.fullmatch(r"[0-9]{1,10}", value):
                number = int(value)
                if 0 < number < 2**31:
                    return number
    return None


def _gauges(text: str) -> dict:
    result = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts or (field := _GAUGES.get(parts[0])) is None:
            continue
        if len(parts) != 2 or field in result:
            result[field] = None
            continue
        result[field] = None
        try:
            value = Decimal(parts[1])
        except InvalidOperation:
            continue
        if not value.is_finite() or not 0 <= value < 2**53:
            continue
        if field.endswith("Tps"):
            result[field] = float(value)
        elif value == value.to_integral_value() and not ("e" in parts[1].lower() and value >= 1_000_000):
            result[field] = int(value)
    return result


def _row(name: str, at: float, status: str = "unavailable") -> dict:
    return {"name": name, "at": at, "status": status, **dict.fromkeys(_FIELDS)}


@dataclass
class _Point:
    row: dict
    stamp: float
    worker: Worker | None = None
    reading: WorkerReading | None = None
    slots: tuple[float, int, int] | None = None

    def rates(self, previous: _Point | None) -> None:
        old = previous.reading if previous else None
        current = self.reading
        if old and current and self.worker == previous.worker and 0 < self.stamp - previous.stamp <= _MAX_WINDOW:
            # A rollback in any bucket breaks the whole series, even when the PID was reused.
            if all(a is None or b is None or a <= b for a, b in zip(old.counts, current.counts, strict=True)):
                self.row["generation"] = previous.row["generation"]
                for key, index in (("promptTps", 0), ("generationTps", 2)):
                    # Legacy scientific output is an interval. Its lower bound is not an exact rate.
                    if not old.rounding[index] and not current.rounding[index]:
                        delta = current.counts[index] - old.counts[index]
                        self.row[key] = delta / (self.stamp - previous.stamp)
                return
        self.row["generation"] = secrets.token_hex(6)


class ResourceModels:
    """The sampler is the sole writer of model points. The scheduler only attaches slot totals."""

    def __init__(self):
        self._points: dict[str, _Point] = {}
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._points = {}

    def update(self, sample: SampleBatch, stamp: float, initial: dict[str, dict], confirmed: dict[str, dict],
               observations: dict[str, tuple[Worker, float, str]], changes: set[str]) -> None:
        previous = self._points
        gaps = changes.union(sample.gaps)
        points = {}
        if not sample.healthy:
            confirmed = {}
            for name, old in previous.items():
                points[name] = _Point(_row(name, old.row["at"]), old.stamp)
        for name, status in confirmed.items():
            # Keep canonical IDs (including owner/model), never paths, URLs or raw arguments.
            if (len(name) > 160 or name.lower().endswith(".gguf")
                    or not re.fullmatch(r"\w[\w .()+-]*(?:/\w[\w .()+-]*)?", name)):
                continue
            state = status["value"]
            if state not in ("loaded", "sleeping", "loading", "unloaded") or status.get("failed"):
                state = "unavailable"
            row = _row(name, sample.when, state)
            points[name] = _Point(row, stamp)
            args = status.get("args")
            # context_length is trained or per-request context depending on the native build.
            row["context"] = _option(args, ("--ctx-size", "-c"))
            row["slots"] = _option(args, ("--parallel", "-np"))
            if state != "loaded":
                continue
            if name not in observations or initial.get(name, {}).get("value") != "loaded":
                # Sleeping workers can return cached metrics during a wake-up.
                row["status"] = "unavailable"
                continue
            worker, seen, text = observations[name]
            reading = sample.workers[name]
            row["at"] = reading.read_until
            row.update(_gauges(text))
            point = points[name] = _Point(row, seen, worker, reading)
            point.rates(None if "" in gaps or name in gaps else previous.get(name))
        with self._lock:
            for name, point in points.items():
                old = previous.get(name)
                if old and point.worker and old.row["generation"] == point.row["generation"]:
                    point.slots = old.slots
            self._points = points

    def observe_slots(self, name: str, worker: Worker, rows: dict[int, dict]) -> None:
        # slot_snapshot has validated and stripped these rows. Never retain the rows themselves.
        slots = None
        if rows and all(not row["is_processing"] or "n_prompt_tokens" in row for row in rows.values()):
            total = sum(slot_usage(row) for row in rows.values())
            if type(total) is int and 0 <= total < 2**53:
                slots = (monotonic(), len(rows), total)
        with self._lock:
            point = self._points.get(name)
            if point and point.worker and worker == point.worker:
                point.slots = slots if point.row["slots"] in (None, len(rows)) else None

    def snapshot(self) -> list[dict]:
        now = monotonic()
        rows = []
        with self._lock:
            for name, point in self._points.items():
                if now - point.stamp > _STALE:
                    rows.append(_row(name, point.row["at"]))
                    continue
                row = point.row.copy()
                if point.slots and now - point.slots[0] <= _STALE:
                    _, row["slots"], row["used"] = point.slots
                rows.append(row)
        return rows
