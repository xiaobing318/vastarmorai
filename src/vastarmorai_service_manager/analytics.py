"""Persistent lower-bound usage of the managed llama-server."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .analytics_sampler import UsageSampler
from .state import checked_database

__all__ = ["SampleBatch", "UsageSampler", "UsageStore", "WorkerReading"]


@dataclass(frozen=True)
class WorkerReading:
    generation: str
    born_at: float
    counts: tuple[int, int | None, int]
    rounding: tuple[int, int, int] = (0, 0, 0)
    read_from: float | None = None
    read_until: float | None = None


@dataclass(frozen=True)
class SampleBatch:
    when: float
    workers: dict[str, WorkerReading]
    gaps: tuple[str, ...] = ()
    healthy: bool = True
    final: bool = False
    has_observation: bool | None = None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS usage_config (
    id INTEGER PRIMARY KEY CHECK(id = 1),
    timezone TEXT NOT NULL, managed_since REAL, last_sample REAL, clean_stop INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS usage_cursor (
    model TEXT PRIMARY KEY, generation TEXT NOT NULL, stamp REAL NOT NULL,
    input INTEGER NOT NULL, cached INTEGER, output INTEGER NOT NULL, active INTEGER NOT NULL,
    read_from REAL
);
CREATE TABLE IF NOT EXISTS usage_baseline_margin (
    model TEXT PRIMARY KEY, input INTEGER NOT NULL, cached INTEGER NOT NULL, output INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS usage_day (
    day TEXT PRIMARY KEY, sampled INTEGER NOT NULL DEFAULT 0,
    gap INTEGER NOT NULL DEFAULT 0, uncertain INTEGER NOT NULL DEFAULT 0,
    partial INTEGER NOT NULL DEFAULT 0, active INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS usage_model_day (
    day TEXT NOT NULL, model TEXT NOT NULL, input INTEGER NOT NULL, cached INTEGER NOT NULL,
    output INTEGER NOT NULL, partial INTEGER NOT NULL, observed INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY(day, model)
);
"""


def _mark(db: sqlite3.Connection, day: str, *, sampled: bool = False, gap: bool = False,
          uncertain: bool = False, partial: bool = False, active: bool = False) -> None:
    db.execute("""
        INSERT INTO usage_day VALUES (?,?,?,?,?,?) ON CONFLICT(day) DO UPDATE SET
        sampled=max(sampled,excluded.sampled), gap=max(gap,excluded.gap),
        uncertain=max(uncertain,excluded.uncertain), partial=max(partial,excluded.partial),
        active=max(active,excluded.active)
    """, (day, sampled, gap, uncertain, partial, active))


class UsageStore:
    def __init__(self, path: Path, timezone: str = "Asia/Singapore"):
        from .migration import begin_analytics

        self.path = checked_database(Path(path))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connection()) as db:
            with db:
                begin_analytics(db, _SCHEMA)
                if "read_from" not in {row["name"] for row in db.execute("PRAGMA table_info(usage_cursor)")}:
                    db.execute("ALTER TABLE usage_cursor ADD COLUMN read_from REAL")
                if "observed" not in {row["name"] for row in db.execute("PRAGMA table_info(usage_model_day)")}:
                    db.execute("ALTER TABLE usage_model_day ADD COLUMN observed INTEGER NOT NULL DEFAULT 1")
                    # Older rows combined initial baselines and measured zeros.
                    # A gap day cannot prove which produced a historical zero.
                    db.execute("""
                        UPDATE usage_model_day SET observed=0
                        WHERE input=0 AND cached=0 AND output=0
                        AND day IN (SELECT day FROM usage_day WHERE gap=1)
                    """)
                db.execute("INSERT OR IGNORE INTO usage_config(id,timezone) VALUES (1,?)",
                           (timezone,))
            # Changing journal mode rewrites the header. Do it only after validation
            # and commit, while holding no transaction that could block a concurrent opener.
            deadline = time.monotonic() + 5
            while True:
                try:
                    db.execute("PRAGMA journal_mode=WAL").fetchone()
                    break
                except sqlite3.OperationalError as exc:
                    code = getattr(exc, "sqlite_errorcode", 0) & 0xff
                    if code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.02)
            self.zone = ZoneInfo(db.execute("SELECT timezone FROM usage_config").fetchone()[0])

    def _connection(self) -> sqlite3.Connection:
        db = sqlite3.connect(checked_database(self.path), timeout=5)
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(self._connection()) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def day(self, stamp: float) -> str:
        return datetime.fromtimestamp(stamp, self.zone).date().isoformat()

    def _mark_period(self, db: sqlite3.Connection, start: float, end: float,
                     *, gap: bool = False, uncertain: bool = False) -> None:
        first = date.fromisoformat(self.day(min(start, end)))
        last = date.fromisoformat(self.day(max(start, end)))
        for offset in range((last - first).days + 1):
            _mark(db, (first + timedelta(days=offset)).isoformat(), gap=gap, uncertain=uncertain)

    def begin(self, when: float, managed_since: float) -> None:
        """Start one sampler, preserving committed counters after a process restart."""
        with self._transaction(write=True) as db:
            info = db.execute("SELECT * FROM usage_config").fetchone()
            if info["last_sample"] is not None and not info["clean_stop"]:
                self._mark_period(db, info["last_sample"], when, gap=True)
            db.execute("UPDATE usage_config SET managed_since=?,clean_stop=0",
                       (managed_since,))

    def submit(self, sample: SampleBatch) -> None:
        """Commit each set of counter deltas and corresponding cursors atomically."""
        stamp = sample.when
        day = self.day(stamp)
        with self._transaction(write=True) as db:
            info = db.execute("SELECT * FROM usage_config").fetchone()
            last = info["last_sample"]
            if last is not None and stamp < last:
                self._mark_period(db, stamp, last, gap=True)
                return
            if last is not None and (sample.gaps or not sample.healthy):
                self._mark_period(db, last, stamp, gap=True)
            gap = bool(sample.gaps) or not sample.healthy
            observed_idle = (not sample.workers and sample.healthy and not gap
                             and sample.has_observation is not False)
            if observed_idle or gap:
                _mark(db, day, sampled=observed_idle, gap=gap)
            for model, reading in sample.workers.items():
                self._record(db, model, reading, stamp, info["managed_since"])
            if sample.healthy:
                retired = [row[0] for row in db.execute("SELECT model FROM usage_cursor WHERE active=1")
                           if row[0] not in sample.workers]
                if retired:
                    self._mark_period(db, last if last is not None else stamp, stamp, gap=True)
                    db.executemany("UPDATE usage_cursor SET active=0 WHERE model=?",
                                   ((model,) for model in retired))
            if sample.final:
                # An in-flight or direct request may still run between this
                # scrape and the supervisor actually reaping the llama processes.
                oldest_read = min((r.read_from if r.read_from is not None else stamp
                                   for r in sample.workers.values()), default=stamp)
                self._mark_period(db, oldest_read, stamp, gap=True)
                db.execute("UPDATE usage_cursor SET active=0")
            db.execute("UPDATE usage_config SET last_sample=?,clean_stop=0", (stamp,))

    def confirm_stopped(self, when: float, managed_since: float) -> None:
        """Close the unobserved tail only after the supervisor proves all model workers exited."""
        with self._transaction(write=True) as db:
            config = db.execute("SELECT managed_since,last_sample,clean_stop FROM usage_config").fetchone()
            if config["managed_since"] != managed_since or config["clean_stop"]:
                return
            last = config["last_sample"]
            self._mark_period(db, managed_since if last is None else last, when, gap=True)
            db.execute("UPDATE usage_config SET clean_stop=1")

    def _record(self, db: sqlite3.Connection, model: str, reading: WorkerReading,
                batch_end: float, managed_since: float | None) -> None:
        # The remote counter was read somewhere inside this model's own request
        # window. PID verification and other model reads can finish a day later.
        read_from = batch_end if reading.read_from is None else reading.read_from
        stamp = batch_end if reading.read_until is None else reading.read_until
        if not read_from <= stamp <= batch_end:
            self._mark_period(db, min(read_from, stamp, batch_end), max(read_from, stamp, batch_end),
                              gap=True)
            return
        day = self.day(stamp)
        previous = db.execute("SELECT * FROM usage_cursor WHERE model=?", (model,)).fetchone()
        values = reading.counts
        previous_values: tuple[int, int | None, int] = (0, 0, 0)
        start = reading.born_at
        unknown = managed_since is None or not managed_since <= start <= stamp
        if previous is not None:
            if previous["generation"] == reading.generation:
                start = previous["read_from"] if previous["read_from"] is not None else previous["stamp"]
                previous_values = (previous["input"], previous["cached"], previous["output"])
                unknown = previous["read_from"] is None or previous["stamp"] > read_from
            elif previous["active"]:
                self._mark_period(db, previous["stamp"], stamp, gap=True)

        # A reset inside one identity has no provable baseline. Keep the new
        # cursor but never subtract across that boundary.
        if any(current is not None and old is not None and current < old
               for current, old in zip(values, previous_values)):
            unknown = True
        if unknown:
            _mark(db, day, gap=True)
        # A rounded baseline for a pre-existing worker may hide usage predating
        # observation. Withhold its rounding interval once, across as many
        # scrapes as needed. A worker observed from birth has an exact zero baseline.
        held = [0, 0, 0]
        if previous is not None and previous["generation"] == reading.generation:
            margin = db.execute("SELECT input,cached,output FROM usage_baseline_margin WHERE model=?",
                                (model,)).fetchone()
            if margin is not None:
                held = list(margin)
        delta = [0, 0, 0]
        for i, (current, old) in enumerate(zip(values, previous_values)):
            if unknown or old is None or current is None:
                held[i] = reading.rounding[i]
            else:
                difference = current - old
                delta[i] = max(0, difference - held[i])
                held[i] = max(0, held[i] - difference)
        if any(held):
            db.execute("INSERT OR REPLACE INTO usage_baseline_margin VALUES(?,?,?,?)", (model, *held))
        else:
            db.execute("DELETE FROM usage_baseline_margin WHERE model=?", (model,))
        partial = values[1] is None or previous_values[1] is None
        different_dates = self.day(start) != day
        positive = any(delta)
        # A rounded counter can stay unchanged across midnight even though
        # actual tokens were consumed. Its subsequent ten-token jump might
        # contain just one token from today. Keep the lifetime floor while
        # marking both affected day buckets (and the peak) as uncertain.
        if not unknown and different_dates and (positive or any(reading.rounding)):
            self._mark_period(db, start, stamp, uncertain=True)
        advanced = not unknown and any(value is not None and old is not None and value > old
                                       for value, old in zip(values, previous_values))
        _mark(db, day, sampled=not unknown, partial=partial, active=advanced and not different_dates)
        if not unknown:
            db.execute("""
                INSERT INTO usage_model_day(day,model,input,cached,output,partial,observed) VALUES(?,?,?,?,?,?,1)
                ON CONFLICT(day,model) DO UPDATE SET input=input+excluded.input,
                cached=cached+excluded.cached, output=output+excluded.output,
                partial=max(partial,excluded.partial), observed=1
            """, (day, model, *delta, partial))
        db.execute("""
            INSERT INTO usage_cursor(model,generation,stamp,input,cached,output,active,read_from)
            VALUES(?,?,?,?,?,?,1,?) ON CONFLICT(model) DO UPDATE SET
            generation=excluded.generation,stamp=excluded.stamp,read_from=excluded.read_from,input=excluded.input,
            cached=excluded.cached,output=excluded.output,active=1
        """, (model, reading.generation, stamp, *values, read_from))

    def report(self, year: int | None = None, *, now: float | None = None) -> dict:
        today = date.fromisoformat(self.day(time.time() if now is None else now))
        if year is None:
            year = today.year
        if type(year) is not int or not 1 <= year <= 9999:
            raise ValueError("invalid year")
        start, end = f"{year:04d}-01-01", f"{year:04d}-12-31"
        with self._transaction() as db:
            days = db.execute("""
                SELECT d.*,coalesce(sum(m.input),0) AS input,coalesce(sum(m.cached),0) AS cached,
                       coalesce(sum(m.output),0) AS output FROM usage_day d
                LEFT JOIN usage_model_day m ON m.day=d.day GROUP BY d.day ORDER BY d.day
            """).fetchall()
            models = db.execute("""
                SELECT * FROM usage_model_day WHERE observed=1 AND day BETWEEN ? AND ? ORDER BY day,model
            """, (start, end)).fetchall()
        day_results = []
        lifetime = opening = peak = streak = longest = 0
        years = {today.year, year}
        previous_active = None
        peak_uncertain = False
        observed_since = None
        for row in days:
            stamp = date.fromisoformat(row["day"])
            years.add(stamp.year)
            if observed_since is None and row["sampled"]:
                observed_since = row["day"]
            counts = _counts(row)
            lifetime += counts["total"]
            if row["day"] < start:
                opening += counts["total"]
            peak = max(peak, counts["total"])
            peak_uncertain |= bool(row["gap"] or row["uncertain"] or row["partial"])
            if row["active"]:
                streak = streak + 1 if previous_active and (stamp - previous_active).days == 1 else 1
                previous_active = stamp
                longest = max(longest, streak)
            if start <= row["day"] <= end:
                coverage = ("uncertain" if row["uncertain"] else "gap" if row["gap"]
                            else "partial" if row["partial"] else "observed")
                day_results.append({**counts, "coverage": coverage, "hasObservation": bool(row["sampled"]),
                                    "gap": bool(row["gap"]),
                                    "uncertain": bool(row["uncertain"]), "active": bool(row["active"])})
        return {
            "year": year, "years": sorted(years), "timezone": self.zone.key,
            "today": today.isoformat(), "observedSince": observed_since,
            "lifetimeTokens": lifetime, "openingTokens": opening, "peakDailyTokens": peak,
            "peakUncertain": peak_uncertain, "longestStreak": longest,
            "currentStreak": streak if previous_active and 0 <= (today - previous_active).days <= 1 else 0,
            "days": day_results, "models": [{**_counts(row), "model": row["model"]} for row in models],
        }


def _counts(row: sqlite3.Row) -> dict:
    return {"date": row["day"], "input": row["input"], "cached": row["cached"],
            "output": row["output"], "total": row["input"] + row["cached"] + row["output"],
            "cachedAvailable": not row["partial"]}
