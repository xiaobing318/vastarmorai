from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pytest

from vastarmorai_service_manager.analytics import SampleBatch, UsageStore, WorkerReading


def stamp(value: str) -> float:
    return datetime.fromisoformat(value + "+08:00").timestamp()


MONDAY = stamp("2026-11-30T12:00:00")


@pytest.fixture
def store(tmp_path):
    result = UsageStore(tmp_path / "analytics.sqlite3")
    result.begin(MONDAY, MONDAY)
    return result


def read(store, when, counts, *, born=MONDAY, gen="pid1:created1", model="SmartXH"):
    store.submit(SampleBatch(when, {model: WorkerReading(gen, born, counts)}))


def test_native_categories_and_restart_persistence(store):
    read(store, MONDAY + 1, (60, 40, 20))
    read(store, MONDAY + 3, (70, 46, 21))
    # Duplicate scrape after SQLite commit must be a no-op.
    read(UsageStore(store.path), MONDAY + 3, (70, 46, 21))
    usage = store.report(now=MONDAY + 4)
    assert usage["lifetimeTokens"] == usage["peakDailyTokens"] == 137
    assert usage["days"][0]["total"] == 137
    assert usage["models"] == [{"date": "2026-11-30", "model": "SmartXH", "input": 70,
                                "cached": 46, "output": 21, "total": 137, "cachedAvailable": True}]
    assert usage["observedSince"] == "2026-11-30"
    assert usage["longestStreak"] == usage["currentStreak"] == 1


def test_worker_replacement_lru_and_short_lived_worker(store):
    read(store, MONDAY + 1, (8, 3, 5))
    # SSE notices a worker entering and leaving entirely between scrapes.
    store.submit(SampleBatch(MONDAY + 2, {}, gaps=("brief",)))
    read(store, MONDAY + 3, (2, 1, 4), born=MONDAY + 2, gen="pid1:created2")
    usage = store.report(now=MONDAY + 4)
    assert usage["lifetimeTokens"] == 23
    assert usage["days"][0]["gap"]
    assert usage["peakUncertain"]


def test_unknown_baseline_and_missing_cached_metric(store):
    read(store, MONDAY + 1, (80, None, 6), born=MONDAY - 60)
    read(store, MONDAY + 5, (88, None, 8), born=MONDAY - 60)
    read(store, MONDAY + 8, (89, 31, 9), born=MONDAY - 60)
    result = store.report(now=MONDAY + 8)
    assert result["lifetimeTokens"] == 12
    assert not result["models"][0]["cachedAvailable"]
    assert result["days"][0]["gap"]
    assert result["days"][0]["active"]


def test_midnight_delta_marks_dates_and_does_not_establish_second_active_day(store):
    one = stamp("2026-11-30T23:59:59")
    two = stamp("2026-12-01T00:00:02")
    read(store, one, (3, 0, 0))
    read(store, two, (8, 4, 3))
    result = store.report(now=two)
    assert [row["total"] for row in result["days"]] == [3, 12]
    assert all(row["uncertain"] for row in result["days"])
    assert [row["active"] for row in result["days"]] == [True, False]
    assert result["longestStreak"] == result["currentStreak"] == 1
    read(store, two + 1, (8, 4, 4))
    assert store.report(now=two + 1)["longestStreak"] == 2


def test_per_model_read_window_survives_midnight_and_late_batch_verification(store):
    midnight = stamp("2026-12-01T00:00:00")
    store.submit(SampleBatch(midnight + 1, {
        "before": WorkerReading("g1", MONDAY, (10, 0, 0),
                                read_from=midnight - 2, read_until=midnight - 1),
        "across": WorkerReading("g2", MONDAY, (0, 0, 0),
                                read_from=midnight - 1, read_until=midnight + .5),
    }))
    # Both deltas could include work before midnight, even the one whose previous
    # response arrived JUST AFTER midnight. Neither proves activity on Dec 1.
    store.submit(SampleBatch(midnight + 5, {
        "before": WorkerReading("g1", MONDAY, (13, 0, 0),
                                read_from=midnight + 2, read_until=midnight + 3),
        "across": WorkerReading("g2", MONDAY, (4, 0, 0),
                                read_from=midnight + 3, read_until=midnight + 4),
    }))
    usage = store.report(now=midnight + 6)
    assert [(d["total"], d["active"], d["uncertain"]) for d in usage["days"]] == [
        (10, True, True), (7, False, True)]
    assert usage["currentStreak"] == 1


def test_gap_only_days_have_no_observed_zero_and_partial_days_keep_readings(store):
    store.submit(SampleBatch(MONDAY, {}, gaps=("unreadable",), has_observation=False))
    day = store.report(now=MONDAY)["days"][0]
    assert day["coverage"] == "gap" and not day["hasObservation"]
    assert store.report(now=MONDAY)["observedSince"] is None
    read(store, MONDAY + 5, (0, None, 0))
    day = store.report(now=MONDAY + 5)["days"][0]
    assert day["hasObservation"] and day["total"] == 0 and not day["cachedAvailable"]
    store.submit(SampleBatch(stamp("2026-12-01T12:00:00"), {}, has_observation=True))
    day = store.report(year=2026)["days"][-1]
    assert day["hasObservation"]


def test_each_model_must_establish_its_own_daily_observation(store):
    def sample(when, a, b):
        store.submit(SampleBatch(when, {
            "A": WorkerReading("a", MONDAY, (a, 0, 0)),
            "B": WorkerReading("b", MONDAY - 30, (b, 0, 0)),
        }))

    sample(MONDAY + 1, 10, 99)
    report = store.report(now=MONDAY + 2)
    assert report["days"][0]["hasObservation"]
    assert [(r["model"], r["total"]) for r in report["models"]] == [("A", 10)]
    sample(MONDAY + 3, 12, 99)
    assert [(r["model"], r["total"]) for r in store.report(now=MONDAY + 4)["models"]] == [
        ("A", 12), ("B", 0)]
    tomorrow = MONDAY + 86400
    sample(tomorrow, 15, 1)  # B reset. Its first read cannot establish a delta.
    assert [r["model"] for r in store.report(now=tomorrow)["models"] if r["date"] == "2026-12-01"] == ["A"]
    sample(tomorrow + 1, 15, 2)
    assert [(r["model"], r["total"]) for r in store.report(now=tomorrow)["models"]
            if r["date"] == "2026-12-01"] == [("A", 3), ("B", 1)]


def test_legacy_zero_row_on_mixed_gap_day_requires_new_evidence(store):
    read(store, MONDAY + 1, (5, 0, 0), model="A")
    with store._transaction(write=True) as db:
        db.execute("ALTER TABLE usage_model_day DROP COLUMN observed")
        db.execute("INSERT INTO usage_model_day VALUES('2026-11-30','B',0,0,0,0)")
        db.execute("UPDATE usage_day SET gap=1")
    reopened = UsageStore(store.path)
    assert [r["model"] for r in reopened.report(now=MONDAY + 2)["models"]] == ["A"]
    read(reopened, MONDAY + 2, (0, 0, 0), model="B")
    assert [(r["model"], r["total"]) for r in reopened.report(now=MONDAY + 3)["models"]] == [
        ("A", 5), ("B", 0)]


def test_preexisting_rounded_boundary_is_not_charged_as_usage(store):
    # At attachment the true counter could already have been 1,234,575.
    def observe(offset, lower):
        reading = WorkerReading("existing", MONDAY - 8, (lower, 0, 0), (10, 0, 0))
        store.submit(SampleBatch(MONDAY + offset, {"large": reading}))

    observe(0, 1_234_565)
    observe(1, 1_234_575)
    assert store.report()["lifetimeTokens"] == 0
    observe(2, 1_234_585)
    assert store.report()["lifetimeTokens"] == 10


def test_rounding_across_midnight_marks_peak_even_if_published_counter_did_not_change(store):
    midnight = stamp("2026-12-01T00:00:00")
    def observe(when, count):
        reading = WorkerReading("g", MONDAY, (count, 0, 0), rounding=(10, 0, 0))
        store.submit(SampleBatch(when, {"rounded": reading}))

    observe(midnight - 1, 1_234_565)
    observe(midnight + 1, 1_234_565)
    # The true counter could have gone from 1,234,574 to 1,234,575 today.
    # The display moves by ten, and it still proves activity today.
    observe(midnight + 4, 1_234_575)
    result = store.report(now=midnight + 5)
    assert result["lifetimeTokens"] == 1_234_575
    assert result["days"][1]["total"] == 10
    assert all(day["uncertain"] and day["active"] for day in result["days"])
    assert result["currentStreak"] == 2 and result["peakUncertain"]


def test_final_scrape_marks_tail_until_the_supervisor_confirms_shutdown(store):
    when = stamp("2026-11-30T23:59:59")
    store.submit(SampleBatch(when, {"m": WorkerReading("g", MONDAY, (9, 0, 6))}, final=True))
    assert store.report(now=when)["days"][0]["gap"]
    with store._transaction() as db:
        assert db.execute("SELECT clean_stop FROM usage_config").fetchone()[0] == 0
    store.confirm_stopped(when + 2, managed_since=MONDAY)
    with store._transaction() as db:
        assert db.execute("SELECT clean_stop FROM usage_config").fetchone()[0] == 1
    # The tail straddled midnight. Both days are flagged, but the shutdown
    # established that the same deployment generated no traffic on Dec 2.
    restart = stamp("2026-12-04T12:00:00")
    store.begin(restart, restart)
    days = store.report(now=restart)["days"]
    assert [(d["date"], d["gap"], d["hasObservation"]) for d in days] == [
        ("2026-11-30", True, True), ("2026-12-01", True, False)]


def test_unclean_restart_flags_gap_and_reset_preserves_confirmed_total(store):
    read(store, MONDAY + 1, (9, 0, 1))
    store.begin(MONDAY + 12, MONDAY)
    read(store, MONDAY + 13, (1, 0, 0))
    read(store, MONDAY + 14, (2, 0, 1))
    result = store.report(now=MONDAY + 14)
    assert result["lifetimeTokens"] == 12
    assert result["days"][0]["gap"]


def test_precollection_day_omitted_observed_zero_and_prior_year_baseline(store):
    assert store.report()["observedSince"] is None
    store.submit(SampleBatch(MONDAY + 1, {}))
    assert store.report(now=MONDAY + 1)["days"][0]["coverage"] == "observed"
    read(store, MONDAY + 2, (7, 0, 0))
    report = store.report(year=2027, now=MONDAY + 3)
    assert report["days"] == []
    assert report["openingTokens"] == 7
    with pytest.raises(ValueError):
        store.report(year=0)


def test_concurrent_dashboard_reads_observe_committed_snapshot(store):
    def writer():
        for i in range(1, 15):
            read(store, MONDAY + i, (i, i, 2 * i))

    with ThreadPoolExecutor(max_workers=3) as pool:
        future = pool.submit(writer)
        while not future.done():
            report = store.report(now=MONDAY + 15)
            assert report["lifetimeTokens"] == sum(row["total"] for row in report["models"])
        future.result()
    assert store.report()["lifetimeTokens"] == 56
