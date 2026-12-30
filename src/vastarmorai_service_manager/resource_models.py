"""In-memory public view of already verified llama observations."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
import secrets
import threading
from time import monotonic, time
from typing import TYPE_CHECKING

from .resource_capability import option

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
_METRICS = ("promptTps", "generationTps", *_GAUGES.values())
_FIELDS = ("generation", "slots", "slotsAt", "context", "used", *_METRICS)
LIVE_METRICS = ("livePromptTps", "liveGenerationTps", "liveActive", "liveUsed", "idleCached", "idleReportedSlots",
                "livePromptWindowMs", "liveGenerationWindowMs")
LIVE_FIELDS = frozenset((*LIVE_METRICS, "liveStatus", "liveAt", "liveIntervalMs"))
LIVE_STATUSES = ("waiting", "live", "partial", "stale", "error", "sleep", "disabled", "unsafe", "unverified")


def live_max_age(interval_ms: int) -> float:
    """Expire live metrics after three target periods, bounded in seconds."""
    return min(15.0, max(1.5, 3 * interval_ms / 1000))


def _live_observed_by(row: dict, at: float) -> dict:
    if LIVE_FIELDS.isdisjoint(row):
        return row
    status = row.get("liveStatus")
    if (row.get("role") not in ("main", "embedding") or status not in LIVE_STATUSES
            or row.get("role") == "embedding" and any(
                row.get(key) is not None for key in ("liveGenerationTps", "liveGenerationWindowMs"))):
        return {key: value for key, value in row.items() if key not in LIVE_FIELDS}
    stamp, interval = row.get("liveAt"), row.get("liveIntervalMs")
    observed = type(stamp) in (int, float) and 0 <= stamp <= at
    active = status in ("live", "partial")
    if (active and row.get("status") == "loaded" and observed
            and type(interval) is int and 100 <= interval < 2**53
            and at <= stamp + live_max_age(interval)):
        return row
    if not active and (stamp is None or observed) and all(row.get(key) is None for key in LIVE_METRICS):
        return row
    # Keep the real observation time for stale readings, except after a clock rollback.
    result = {**row, **dict.fromkeys(row.keys() & LIVE_METRICS)}
    if active:
        result["liveStatus"] = "stale"
    if stamp is not None and not observed:
        result["liveAt"] = None
    return result


def observed_by(rows: list[dict], at: float) -> list[dict]:
    """A wall clock rollback may leave independently cached readings in the future."""
    result = []
    for row in rows:
        if (row.get("statusAt") or 0) > at:
            continue
        if (row.get("at") or 0) > at:
            row = {**row, "at": None, **dict.fromkeys(_METRICS)}
        if (row.get("slotsAt") or 0) > at:
            row = {**row, "slotsAt": None, "slots": None, "used": None}
        result.append(_live_observed_by(row, at))
    return result


def slot_usage(row: dict) -> int:
    """Estimate logical tokens without counting decoded text already in the buffer twice."""
    decoded = row.get("next_token", [{}])[0].get("n_decoded", 0)
    return max(row.get("n_prompt_tokens", 0),
               row.get("n_prompt_tokens_processed", 0) + row.get("n_prompt_tokens_cache", 0) + decoded)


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


@dataclass(frozen=True)
class EmbeddingMetrics:
    """Counters on the private route never enter the chat accounting batch."""

    stamp: float
    count: int | None
    fields: dict

    @classmethod
    def sample(cls, previous: EmbeddingMetrics | None, text: str, count: int | None,
               at: float, stamp: float) -> EmbeddingMetrics:
        fields = _gauges(text)
        fields.pop("nativeGenerationTps", None)
        fields.update(at=at, promptTps=None)
        if (previous and previous.count is not None and count is not None
                and 0 < stamp - previous.stamp <= _MAX_WINDOW and at >= previous.fields["at"]):
            delta = count - previous.count
            if delta > 0 or delta == 0 and fields.get("active") == fields.get("queued", 0) == 0:
                rate = delta / (stamp - previous.stamp)
                if 0 <= rate < 2**53:
                    fields["promptTps"] = rate
        return cls(stamp, count, fields)


def _row(name: str, at: float, status_at: float, status: str = "unavailable") -> dict:
    return {"name": name, "at": at, "statusAt": status_at, "status": status, **dict.fromkeys(_FIELDS)}


@dataclass(frozen=True)
class _Slots:
    stamp: float
    at: float
    count: int
    used: int


@dataclass
class _Point:
    row: dict
    stamp: float
    status_stamp: float
    worker: Worker | None = None
    reading: WorkerReading | None = None
    slots: _Slots | None = None

    def unavailable(self) -> dict:
        return _row(self.row["name"], self.row["at"], self.row["statusAt"])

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
                points[name] = _Point(old.unavailable(), old.stamp, old.status_stamp)
        for name, status in confirmed.items():
            # Keep canonical IDs (including owner/model), never paths, URLs or raw arguments.
            if (len(name) > 160 or name.lower().endswith(".gguf")
                    or not re.fullmatch(r"\w[\w .()+-]*(?:/\w[\w .()+-]*)?", name)):
                continue
            state = status["value"]
            if state not in ("loaded", "sleeping", "loading", "unloaded") or status.get("failed"):
                state = "unavailable"
            row = _row(name, sample.when, sample.when, state)
            points[name] = _Point(row, stamp, stamp)
            args = status.get("args")
            # context_length is trained or per-request context depending on the native build.
            row["context"] = option(args, ("--ctx-size", "-c"))
            row["slots"] = option(args, ("--parallel", "-np"))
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
            point = points[name] = _Point(row, seen, stamp, worker, reading)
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
        if rows and all("n_prompt_tokens" in row for row in rows.values()):
            total = sum(slot_usage(row) for row in rows.values())
            if type(total) is int and 0 <= total < 2**53:
                slots = _Slots(monotonic(), time(), len(rows), total)
        with self._lock:
            point = self._points.get(name)
            if point and point.worker and worker == point.worker:
                point.slots = slots if point.row["slots"] in (None, len(rows)) else None

    def snapshot(self) -> list[dict]:
        now = monotonic()
        rows = []
        with self._lock:
            for point in self._points.values():
                if now - point.status_stamp > _STALE:
                    rows.append(point.unavailable())
                    continue
                row = point.row.copy()
                if now - point.stamp > _STALE:
                    row.update(dict.fromkeys(_METRICS))
                if slots := point.slots:
                    row["slotsAt"] = slots.at
                    if now - slots.stamp <= _STALE:
                        row["slots"], row["used"] = slots.count, slots.used
                rows.append(row)
        return rows
