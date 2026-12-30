"""Best-effort ten-minute history. Only the writer thread opens write transactions."""
from __future__ import annotations

from collections import deque
from contextlib import closing
import json
import logging
from pathlib import Path
import re
import sqlite3
import threading
import time
import uuid

from .providers import is_service_id
from .resource_models import LIVE_FIELDS, LIVE_METRICS, LIVE_STATUSES
from .session_live_ipc import RECENT_LIMIT, _valid_summary
from .state import checked_database

RETENTION_SECONDS = 600
_PERIOD = 5
# Two 10 Hz sources and three slow sources, with one extra batch for scheduling jitter.
_QUEUE_SIZE = (RETENTION_SECONDS // _PERIOD + 1) * (2 * 10 * _PERIOD + 3)
_APPLICATION = 0x56525331  # VRS1
type Payload = dict | list[dict]
type Observation = tuple[str, float, Payload]
type Pending = tuple[int, str, float, Payload]

_HOST = {"cpuPercent", "logicalCpus", "ramTotal", "ramUsed", "ramAvailable", "readBps", "writeBps"}
_GPU = {"usage", "vramUsed", "vramTotal", "temperature", "hotspot", "memoryTemperature",
        "powerWatts", "linkWidth", "linkAt"}
_MODEL = {"at", "statusAt", "slotsAt", "slots", "context", "used", "promptTps", "generationTps", "active",
          "queued", "highWater", "nativePromptTps", "nativeGenerationTps", "liveAt", "liveIntervalMs", *LIVE_METRICS}
_BOUNDS = {**dict.fromkeys(("temperature", "hotspot", "memoryTemperature"), (-273.15, 300)),
           **dict.fromkeys(("at", "statusAt", "slotsAt", "linkAt", "liveAt"), (0, 253402300799)),
           **dict.fromkeys(LIVE_METRICS, (0, 2**53 - 1)), "liveIntervalMs": (100, 2**53 - 1),
           "usage": (0, 100), "cpuPercent": (0, 100), "linkWidth": (1, 32)}


def _measurements(row: dict, names: set[str], other: set[str]) -> bool:
    if not row.keys() <= names | other:
        return False
    for name in row.keys() & names:
        value = row[name]
        low, high = _BOUNDS.get(name, (0, 2**64 - 1))
        if value is not None and (type(value) not in (int, float) or not low <= value <= high):
            return False
    return True


def _card(row: dict) -> bool:
    return (isinstance(row, dict) and _measurements(row, _GPU, {"pci", "linkSpeed"})
            and isinstance(row.get("pci"), str)
            and re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", row["pci"])
            and (row.get("linkSpeed") is None or isinstance(row["linkSpeed"], str)
                 and re.fullmatch(r"[0-9]+(?:\.[0-9]+)? GT/s(?: PCIe)?", row["linkSpeed"]) is not None))


def _live_model(row: dict) -> bool:
    if LIVE_FIELDS.isdisjoint(row):
        return True
    if row.get("liveStatus") not in LIVE_STATUSES:
        return False
    for key in ("liveIntervalMs", "liveActive", "liveUsed", "idleCached", "idleReportedSlots"):
        if row.get(key) is not None and type(row[key]) is not int:
            return False
    if row["liveStatus"] in ("live", "partial"):
        return (row.get("status") == "loaded" and row.get("liveAt") is not None and row.get("liveIntervalMs") is not None
                and all(row.get(key) != 0 for key in ("livePromptWindowMs", "liveGenerationWindowMs")))
    return all(row.get(key) is None for key in LIVE_METRICS)


def _model(row: dict) -> bool:
    return (_measurements(row, _MODEL, {"name", "role", "generation", "status", "liveStatus"})
            and _live_model(row)
            and (row.get("role") != "embedding" or all(row.get(key) is None for key in (
                "liveGenerationTps", "liveGenerationWindowMs", "generationTps", "nativeGenerationTps")))
            and isinstance(row.get("name"), str) and len(row["name"]) <= 160
            and re.fullmatch(r"\w[\w .()+-]*(?:/\w[\w .()+-]*)?", row["name"])
            and row.get("role") in ("main", "embedding")
            and row.get("status") in ("loaded", "sleeping", "loading", "unloaded", "unavailable")
            and (row.get("generation") is None or isinstance(row["generation"], str)
                 and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", row["generation"]) is not None))


def _valid(source: str, at: float, payload: Payload) -> bool:
    """Check the same public fields on the way in and out, including anonymous gateway summaries."""
    if type(at) not in (int, float) or not 0 <= at < 253402300800:
        return False
    if source == "host":
        return (isinstance(payload, dict) and _measurements(payload, _HOST, {"at", "gpus", "breakBefore", "intervalMs"})
                and type(payload.get("at")) in (float, int) and payload["at"] == at
                and isinstance(payload.get("gpus"), list)
                and all(_card(gpu) for gpu in payload["gpus"])
                and type(payload.get("breakBefore")) is bool
                and type(payload.get("intervalMs")) is int and payload["intervalMs"] in range(100, 5001, 100))
    if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
        return False
    if source == "requests":
        return len(payload) <= RECENT_LIMIT and all(_valid_summary(row) for row in payload)
    if source == "services":
        return all(row.keys() == {"id", "status", "restarts"} and is_service_id(row["id"])
                   and row["status"] in ("starting", "running", "stopping", "stopped", "failed")
                   and type(row["restarts"]) is int and 0 <= row["restarts"] < 2**53 for row in payload)
    if source == "volumes":
        return all(_measurements(row, {"total", "free"}, {"roles"})
                   and row.get("roles") in (["data"], ["models"], ["data", "models"]) for row in payload)
    return source == "models" and all(_model(row) for row in payload)


def _schema(db: sqlite3.Connection, *, initialize: bool, verify: bool) -> None:
    identity = db.execute("PRAGMA application_id").fetchone()[0]
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if initialize and identity == 0 and version == 0 and not db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
        db.execute(f"PRAGMA application_id = {_APPLICATION}")
        db.execute("PRAGMA user_version = 1")
        db.execute("CREATE TABLE events(run TEXT, source TEXT, seq INTEGER, at REAL, payload BLOB,"
                   " PRIMARY KEY(run,source,seq)) STRICT")
        db.execute("CREATE INDEX events_at ON events(at)")
        db.execute("CREATE INDEX request_batches ON events(at) WHERE source='requests'")
        return
    if (identity != _APPLICATION or version != 1
            or db.execute("SELECT 1 FROM sqlite_schema WHERE type IN ('view','trigger') LIMIT 1").fetchone()):
        raise ValueError("无法核对资源数据库的格式")
    if verify and db.execute("PRAGMA quick_check(1)").fetchone() != ("ok",):
        raise ValueError("资源数据库损坏")


def _reason(exc: Exception) -> str:
    if isinstance(exc, ValueError):
        return "invalid"
    return getattr(exc, "sqlite_errorname", "io").removeprefix("SQLITE_").lower()


def _trim_requests(db: sqlite3.Connection, run: str, now: float) -> None:
    # Preserve the latest valid batch per run, including an empty batch. A gateway may
    # repeat a completed request long after its completion timestamp.
    db.execute("DELETE FROM events WHERE run=? AND source='requests' AND seq < "
               "(SELECT MAX(seq) FROM events WHERE run=? AND source='requests')", (run, run))
    for key, at, blob in db.execute("SELECT rowid, at, payload FROM events WHERE source='requests'").fetchall():
        try:
            batch = json.loads(blob)
        except (ValueError, RecursionError, TypeError):
            continue
        if _valid("requests", at, batch):
            kept = [row for row in batch if now - RETENTION_SECONDS < row["at"] <= now]
            if len(kept) != len(batch):
                db.execute("UPDATE events SET payload=? WHERE rowid=?", (json.dumps(kept).encode(), key))


def _restore(db: sqlite3.Connection, now: float) -> tuple[list[Observation], int]:
    events = []
    invalid = 0
    requests = {}
    # At most two fast observations per tick plus three slow probes every five seconds.
    rows = db.execute(
        "SELECT CAST(run AS BLOB), CAST(source AS BLOB), at, payload FROM events "
        "WHERE at > ? AND at <= ? ORDER BY at DESC,rowid DESC LIMIT 15000",
        (now - RETENTION_SECONDS, now),
    )
    for run, name, at, blob in rows:
        try:
            if not run or not re.fullmatch(rb"[a-f0-9]{32}", run) or not name:
                raise ValueError
            source = name.decode("ascii")
            payload = json.loads(blob)
            if not _valid(source, at, payload):
                raise ValueError
        except (ValueError, RecursionError, TypeError):
            invalid += 1
            continue
        if source == "requests":
            requests.setdefault(run, (at, payload))
        else:
            events.append((source, at, payload))
    events.reverse()
    if requests:
        recent = [row for _, batch in requests.values() for row in batch if now - RETENTION_SECONDS < row["at"] <= now]
        recent.sort(key=lambda row: row["at"], reverse=True)
        events.append(("requests", next(iter(requests.values()))[0], recent[:RECENT_LIMIT]))
        events.sort(key=lambda event: event[1])
    return events, invalid


class ResourceStore:
    def __init__(self, data_dir: Path, *, logger: logging.Logger | None = None):
        self._path = data_dir / "resources.sqlite3"
        self._log = logger or logging.getLogger(__name__)
        self._run = uuid.uuid4().hex
        self._seq = 0
        self._pending: deque[Pending] = deque(maxlen=_QUEUE_SIZE)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._write, name="resource-store", daemon=True)
        self._deadline = float("inf")
        self._shutdown_warned = False
        self._reset = False
        self._last: float | None = None
        self._verified = False
        self._reason: str | None = None
        self._dropped = 0

    def status(self) -> dict:
        with self._lock:
            return {"state": "degraded" if self._reason else "pending" if self._last is None else "ok",
                    "lastWriteAt": self._last, "dropped": self._dropped, "reason": self._reason}

    def _report(self, reason: str | None, *, dropped: int = 0, written: float | None = None) -> None:
        with self._lock:
            before, self._reason = self._reason, reason
            if written is not None:
                self._last = written
            self._dropped += dropped
            total = self._dropped
            final_loss = dropped > 0 and self._deadline != float("inf")
        if reason != before or final_loss:
            if reason:
                self._log.warning("资源监控存储降级，原因 %s，累计丢弃 %d 条", reason, total)
            else:
                self._log.info("资源监控存储恢复，累计丢弃 %d 条", total)

    def start(self, now: float) -> list[Observation]:
        events = []
        try:
            path = checked_database(self._path)
            if path.exists() and path.stat().st_size:
                with closing(sqlite3.connect(path, timeout=.1, autocommit=True)) as db:
                    _schema(db, initialize=False, verify=True)
                    events, invalid = _restore(db, now)
                    self._verified = True
                    if invalid:
                        self._report("invalid_rows", dropped=invalid)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._report(_reason(exc))
        with self._lock:
            if self._deadline == float("inf") and self._thread.ident is None:
                self._thread.start()
        return events

    def append(self, source: str, at: float, payload: Payload) -> None:
        """The monitor never mutates an observation after publishing it."""
        with self._lock:
            if self._deadline != float("inf"):
                return
            cutoff = time.time() - RETENTION_SECONDS
            while self._pending and self._pending[0][2] <= cutoff:
                self._pending.popleft()
            if at <= cutoff:
                return
            if len(self._pending) == self._pending.maxlen:
                self._dropped += 1
            self._seq += 1
            self._pending.append((self._seq, source, at, payload))

    def reset(self) -> None:
        """A wall-clock rollback starts a new timeline even if a write is in flight."""
        with self._lock:
            self._pending.clear()
            self._reset = True
            self._wake.set()

    def stop(self, deadline: float) -> None:
        with self._lock:
            self._deadline = min(deadline, self._deadline)
            self._wake.set()
        if self._thread.ident is not None and self._thread is not threading.current_thread():
            self._thread.join(max(0, deadline - time.monotonic()))
            with self._lock:
                if not self._thread.is_alive() or self._shutdown_warned:
                    return
                self._shutdown_warned = True
                self._reason = "shutdown_timeout"
            # The writer may still be inside SQLite. Only it can confirm actual losses.
            self._log.warning("资源监控写入线程未在停服期限内退出，尾批写入结果尚未确认")

    def _flush(self, pending: list[Pending], reset: bool) -> int:
        invalid = 0

        def records(now: float):
            # Stream the backlog only after acquiring the lock. A busy database
            # should not trigger a full re-encoding every five seconds.
            nonlocal invalid
            for seq, source, at, payload in pending:
                if time.monotonic() >= self._deadline:
                    raise TimeoutError
                if at <= now - RETENTION_SECONDS:
                    continue
                if at > now or not _valid(source, at, payload):
                    invalid += 1
                    continue
                if source == "requests":
                    payload = [row for row in payload if now - RETENTION_SECONDS < row["at"] <= now]
                yield self._run, source, seq, at, json.dumps(payload, allow_nan=False).encode()

        path = checked_database(self._path)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        with closing(sqlite3.connect(path, timeout=min(.1, remaining), autocommit=True)) as db:
            # Reserve the rollback journal's exclusive lock up front. A late reader must
            # not make COMMIT wait beyond the shutdown deadline.
            db.execute("BEGIN EXCLUSIVE")
            if time.monotonic() >= self._deadline:
                raise TimeoutError
            _schema(db, initialize=path.stat().st_size == 0, verify=not self._verified)
            now = time.time()
            if reset:
                db.execute("DELETE FROM events")
            else:
                db.execute("DELETE FROM events WHERE at <= ? OR at > ?", (now - RETENTION_SECONDS, now))
            db.executemany("INSERT INTO events VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING", records(now))
            _trim_requests(db, self._run, now)
            if time.monotonic() >= self._deadline:
                raise TimeoutError
            db.execute("COMMIT")
            self._verified = True
        return invalid

    def _retry(self, pending: list[Pending], reset: bool, closing_batch: bool) -> int:
        cutoff = time.time() - RETENTION_SECONDS
        fresh = [item for item in pending if item[2] > cutoff]
        with self._lock:
            if self._reset:
                return 0
            if closing_batch:
                return len(fresh)
            self._reset = reset
            fresh.extend(item for item in self._pending if item[2] > cutoff)
            self._pending = deque(fresh, maxlen=self._pending.maxlen)
            return len(fresh) - len(self._pending)

    def _write(self) -> None:
        while True:
            self._wake.wait(_PERIOD)
            with self._lock:
                self._wake.clear()
                closing_batch = self._deadline != float("inf")
                pending = list(self._pending)
                self._pending.clear()
                reset, self._reset = self._reset, False
            if pending or reset:
                try:
                    dropped = self._flush(pending, reset)
                except (OSError, ValueError, sqlite3.Error) as exc:
                    self._verified = False
                    dropped = self._retry(pending, reset, closing_batch)
                    self._report("timeout" if isinstance(exc, TimeoutError) else _reason(exc), dropped=dropped)
                else:
                    self._report("invalid_rows" if dropped else None, dropped=dropped, written=time.time())
            if closing_batch:
                return
