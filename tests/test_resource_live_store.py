"""Independent live and native observation clocks in the monitor and its local history."""
from contextlib import closing, contextmanager
import json
import sqlite3
import time
from types import SimpleNamespace

import pytest

from tests.resource_fixtures import counters
from vastarmorai_service_manager import resource_monitor as monitor, resource_store as store
from vastarmorai_service_manager.resource_models import observed_by


def native(at):
    return dict(name="fixture", role="main", generation="a", status="loaded", at=at - 4,
                statusAt=at - 3, slotsAt=at - 2, active=2, used=25, slots=4,
                generationTps=4.5, nativePromptTps=1.25)


def live(at):
    return dict(**native(at), liveAt=at, liveIntervalMs=500, liveStatus="live",
                livePromptWindowMs=410.25, liveGenerationWindowMs=511, livePromptTps=2.5,
                liveGenerationTps=0, liveActive=1, liveUsed=31, idleCached=12, idleReportedSlots=3)


@pytest.mark.parametrize(("period", "age"), [(100, 1.5), (500, 1.5), (800, 2.4), (5000, 15), (6500, 15)])
@pytest.mark.parametrize("status", ["live", "partial"])
def test_live_expiry_uses_its_own_timestamp_and_target_period(period, age, status):
    at = 1760000000.25
    original = {**live(at), "liveStatus": status, "liveIntervalMs": period}
    row = original.copy()
    assert observed_by([row], at + age) == [original]
    expired, = observed_by([row], at + age + .001)
    assert expired["liveStatus"] == "stale" and expired["liveAt"] == at
    assert expired["liveIntervalMs"] == period and expired.items() >= native(at).items()
    assert all(expired.get(key) is None for key in (
        "livePromptWindowMs", "liveGenerationWindowMs", "livePromptTps", "liveGenerationTps",
        "liveActive", "liveUsed", "idleCached", "idleReportedSlots"))
    assert observed_by([expired], at + age + 1) == [expired]
    assert original == row


def test_rollback_only_invalidates_the_clock_in_the_future():
    row = live(100)
    past, = observed_by([row], 99)
    assert past.items() >= native(100).items()
    assert past["liveStatus"] == "stale" and past["liveAt"] is past["liveUsed"] is None
    future, = observed_by([{**row, "at": 101, "slotsAt": 101}], 100)
    assert future["at"] is future["generationTps"] is future["slotsAt"] is future["used"] is None
    assert future["liveAt"] == 100 and future["liveStatus"] == "live" and future["liveUsed"] == 31
    embedding, = observed_by([{**row, "role": "embedding"}], 100)
    assert embedding == {**native(100), "role": "embedding"}
    asleep, = observed_by([{**row, "status": "sleeping"}], 100)
    assert asleep["liveStatus"] == "stale" and asleep["liveActive"] is None


@pytest.mark.parametrize("change", [
    {"role": "embedding"}, {"status": "unavailable"}, {"liveStatus": "unknown"},
    {"liveStatus": "disabled"}, {"liveStatus": ["live"]},
    {"liveAt": None}, {"liveAt": float("nan")}, {"liveAt": -1}, {"liveIntervalMs": 99},
    {"liveIntervalMs": 100.5}, {"livePromptTps": float("inf")}, {"liveGenerationTps": -1},
    {"livePromptWindowMs": -1}, {"liveGenerationWindowMs": 0}, {"liveActive": 1.5}, {"liveUsed": True},
    {"idleCached": 2**53}, {"idleReportedSlots": -1}, {"idleTokens": [1, 2]}, {"prompt": "private"},
])
def test_live_fields_have_a_strict_anonymous_schema(change):
    assert not store._valid("models", 100, [{**live(100), **change}])


@contextmanager
def opened(path):
    writer = store.ResourceStore(path)
    try:
        yield writer, writer.start(time.time())
    finally:
        writer.stop(time.monotonic() + 3)
        assert not writer._thread.is_alive()


def test_sqlite_preserves_status_and_missing_values_and_rejects_private_rows(tmp_path):
    now = time.time() - 1
    rows = [native(now), live(now),
            dict(**native(now), liveStatus="partial", liveAt=now, liveIntervalMs=100,
                 liveUsed=None, liveGenerationTps=0, liveGenerationWindowMs=None)]
    rows.extend(dict(**native(now), liveStatus=status, liveAt=None, liveIntervalMs=100)
                for status in ("waiting", "stale", "error", "sleep", "disabled", "unsafe", "unverified"))
    private = [{**live(now), "token": "private-source"}]
    with opened(tmp_path) as (writer, _):
        for row in rows + private:
            writer.append("models", now, [row])
    assert writer.status()["dropped"] == 1
    database = tmp_path / "resources.sqlite3"
    assert b"private-source" not in database.read_bytes()
    with closing(sqlite3.connect(database, autocommit=True)) as db:
        db.execute("INSERT INTO events VALUES (?, 'models', 1, ?, ?)",
                   ("f" * 32, now, json.dumps(private).encode()))
    with opened(tmp_path) as (reader, events):
        assert events == [("models", now, [row]) for row in rows]
        assert reader.status()["reason"] == "invalid_rows" and reader.status()["dropped"] == 1


@pytest.mark.parametrize("missing_stale_event", [False, True])
def test_unchanged_live_metrics_are_stored_once_and_expiry_replays_at_sample_time(
    tmp_path, counters, monkeypatch, missing_stale_event,
):
    at = time.time() - 20
    row = live(at)
    clock = SimpleNamespace(now=at, monotonic=time.monotonic)
    clock.time = lambda: clock.now
    monkeypatch.setattr(monitor, "time", clock)

    def create():
        return monitor.ResourceMonitor(tmp_path, tmp_path, models=lambda: [row], requests=list, services=list)

    first = create()
    try:
        first._restore(at)
        for offset in (0, .5, 1.5, 2, 2.5, 3):
            clock.now = at + offset
            if offset == .5:
                row.update(liveStatus="partial")
            if offset == 2.5:
                row.update(liveAt=clock.now, liveActive=0)
            first._sample()
        before = [sample["models"][0] for sample in first.snapshot()["samples"]]
    finally:
        first.stop()
    assert [r["liveStatus"] for r in before] == ["live", "partial", "partial", "stale", "partial", "partial"]
    assert all(r["generationTps"] == 4.5 and r["at"] == at - 4 for r in before)
    with opened(tmp_path) as (_, events):
        assert [stamp for name, stamp, _ in events if name == "models"] == [at, at + .5, at + 2, at + 2.5]
    if missing_stale_event:
        # Replaying a host tick after a missing model event must not extend the previous live observation.
        with closing(sqlite3.connect(tmp_path / "resources.sqlite3", autocommit=True)) as db:
            assert db.execute("DELETE FROM events WHERE source='models' AND at=?", (at + 2,)).rowcount == 1
    second = create()
    try:
        clock.now = at + 20
        second._restore(clock.now)
        assert [sample["models"][0] for sample in second.snapshot()["samples"]] == before
    finally:
        second.stop()


def test_history_round_trip_for_encoder_without_generation_or_task_details(tmp_path):
    at = time.time() - 1
    row = dict(name="fixture", role="embedding", status="loaded", generation="encoder", at=at - .1,
               liveStatus="live", liveAt=at, liveIntervalMs=200, livePromptTps=45, livePromptWindowMs=200,
               context=32768, liveUsed=579, liveActive=2, slots=8, promptTps=99, highWater=811, queued=1)
    assert observed_by([row], at) == [row]
    assert observed_by([row], at + 2)[0]["liveUsed"] is None
    for invalid in ("id_task", "prompt", "liveGenerationTps", "generationTps", "nativeGenerationTps"):
        assert not store._valid("models", at, [{**row, invalid: 1}])
    with opened(tmp_path) as (writer, _):
        writer.append("models", at, [row])
    with opened(tmp_path) as (_, events):
        assert events == [("models", at, [row])]
