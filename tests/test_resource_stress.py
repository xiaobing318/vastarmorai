"""Check the 11-minute acceptance gates without sleeping or spawning services."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import httpx
import pytest

from tests import resource_stress as stress


def test_router_exposes_raw_busy_task_and_unused_slots():
    slots = runpy.run_path(str(Path(__file__).with_name("fake-customer-model.py")))["_slots"](112)
    assert [slot["id"] for slot in slots] == list(range(8))
    assert slots[0] == dict(id=0, n_ctx=32768, is_processing=True, id_task=1, n_prompt_tokens=208,
                            n_prompt_tokens_processed=80, n_prompt_tokens_cache=16, next_token=[{"n_decoded": 112}])
    for index, slot in enumerate(slots[1:], 1):
        assert slot == dict(id=index, n_ctx=32768, is_processing=False)


def test_busy_embedding_releases_one_task_and_starts_the_next_without_generation():
    slots = runpy.run_path(str(Path(__file__).with_name("fake-customer-model.py")))["_embedding_slots"]
    first, second = slots(1023), slots(1024)
    for rows in first, second:
        assert len(rows) == 8 and all(row["n_ctx"] == 32768 for row in rows)
        assert [row["id"] for row in rows if row["is_processing"]] == [0]
        assert "next_token" not in rows[0]
    assert first[0]["id_task"] != second[0]["id_task"]
    assert first[0]["n_prompt_tokens"] == 1023 and second[0]["n_prompt_tokens"] == 0


def test_admin_reader_advances_only_by_cursor_and_rejects_repeated_samples():
    def respond(request):
        cursor = request.url.params["cursor"]
        assert cursor in ("old", "next")
        return httpx.Response(200, headers={"cache-control": "no-store"}, json={
            "cursor": "next", "reset": False, "stale": False, "requests": [],
            "intervalSeconds": .1, "windowMinutes": 10, "samples": [{"at": 100}],
            "storage": {"state": "ok", "dropped": 0},
        })

    with httpx.Client(base_url="http://test.invalid", transport=httpx.MockTransport(respond)) as client:
        reader = stress._Reader(client, "old")
        reader.poll()
        assert reader.cursor == "next" and reader.stamps == [100]
        with pytest.raises(AssertionError, match="时间戳"):
            reader.poll()


@pytest.fixture
def measurement():
    readers = [SimpleNamespace(stamps=[n / 10 for n in range(6600)],
                               elapsed=[1] * 6270 + [101] * 330) for _ in range(2)]
    rss = [32 * 2**20] * 30 + [64 * 2**20] * 30
    full = {"samples": [{"at": n / 10} for n in range(600, 6600)], "storage": {"state": "ok", "dropped": 0}}
    return readers, rss, full


def test_accept_exact_sampling_and_rss_limits_with_independent_percentiles(measurement):
    readers, rss, full = measurement
    for reader in readers:
        del reader.stamps[:66]
    readers[1].elapsed[0] = 99
    report = stress._summary(readers, rss, 660, full)
    assert report["missed"] == 66 and report["p95Ms"] == [1, 99] and report["rssGrowthMiB"] == 32


@pytest.mark.parametrize("problem", ["missed", "p95", "rss", "unshared", "unbounded", "dropped", "history"])
def test_detect_monitor_and_reader_regressions(measurement, problem):
    readers, rss, full = measurement
    if problem == "missed":
        for reader in readers:
            del reader.stamps[:67]
    elif problem == "p95":
        readers[1].elapsed[0] = 100
    elif problem == "rss":
        rss[30:] = [65 * 2**20] * 30
    elif problem == "unshared":
        readers[1].stamps[5] += .01
    elif problem == "unbounded":
        full["samples"][0]["at"] = 0
    elif problem == "dropped":
        full["storage"]["dropped"] = 1
    elif problem == "history":
        del full["samples"][:100]
    with pytest.raises(AssertionError):
        stress._summary(readers, rss, 660, full)


def test_live_coverage_deduplicates_observations_and_accounts_for_missing_ticks(monkeypatch):
    def sample(at, live):
        model = dict(name="tool-loop", role="main", at=99, generationTps=0,
                     liveAt=live, liveActive=1, liveStatus="live", liveIntervalMs=100,
                     liveUsed=100 + round((live - 100) * 40), liveGenerationTps=40)
        return {"at": at, "models": [model]}

    reports = [sample(100.1, 100.05), sample(100.2, 100.05), sample(100.3, 100.25),
               sample(100.4, 100.35), sample(100.5, 100.45)]
    monkeypatch.setattr(stress, "_snapshot", lambda *_: dict(
        cursor="new", samples=reports, stale=False, storage={"state": "ok", "dropped": 0}, _bytes=800))
    monkeypatch.setattr(stress, "time", SimpleNamespace(monotonic=lambda: 1, time=lambda: 100.51))
    reader = stress._Reader(None, "seed")
    reader.poll()
    result = stress._observations(reader, 6)
    assert result["unique"] == result["positive"] == 4
    assert result["visibleMissed"] == 2 and result["growth"] == 3 and result["settlements"] == 1
    assert result["visibleWithinInterval"] == 1 and result["visibilityP95Ms"] == pytest.approx(460)
    assert result["medianTps"] == 40 and result["bytes"] == 800
    reports[0]["models"][0]["generationTps"] = 40
    with pytest.raises(AssertionError):
        stress._observations(reader, 6)


def test_slots_timing_excludes_adjacent_windows_and_detects_duplicate_producers():
    slots = [dict(path="/slots", begin=n / 10, first=n / 10 + .001, end=n / 10 + .004, size=123)
             for n in range(201)]
    events = [*slots, dict(path="/metrics", begin=10), dict(path="/models/sse", begin=11)]
    one = stress._probes(events, 1, 3)
    two = stress._probes(events, 10, 10)
    assert one["requests"] == 30 and two["requests"] == 100 and two["metrics"] == 1
    assert two["bytes"] == 12300 and two["missed"] == 0
    assert two["p95Bytes"] == two["maxBytes"] == 123
    assert two["firstChunkP95Ms"] == pytest.approx(1) and two["fullBodyP95Ms"] == pytest.approx(4)
    stress._shared(one, two)
    with pytest.raises(AssertionError):
        stress._shared(stress._probes(slots[::2], 1, 3), two)
    with pytest.raises(AssertionError):
        stress._shared(one, stress._probes(events + slots, 10, 10))
    dual = stress._probes(slots[::2], 1, 3, hz=5)
    assert dual["requests"] == 15 and dual["missed"] == 0
    with pytest.raises(AssertionError):
        stress._shared(one, two, hz=5)


@pytest.mark.parametrize("fault", [{"liveGenerationTps": 0}, {"generationTps": 40}, {"promptTps": 512},
                                  {"context": 8 * 32768}, {"queued": 0}, {"liveIntervalMs": 100}])
def test_two_same_name_models_expose_distinct_progress_and_settled_counts(monkeypatch, fault):
    reports = []
    for tick in range(6):
        base = dict(name="tool-loop", at=100, liveStatus="live", liveAt=100.1 + tick / 5,
                    liveIntervalMs=200, liveActive=1, slots=8, active=1)
        main = dict(base, role="main", liveGenerationTps=40, generationTps=0, liveUsed=96 + tick * 8)
        embedding = dict(base, role="embedding", liveUsed=102 * tick, highWater=1024, queued=2,
                         context=32768, livePromptTps=512, promptTps=640)
        reports.append(dict(at=100.2 + tick / 5, models=[embedding, main]))
    monkeypatch.setattr(stress, "_snapshot", lambda *_: dict(
        cursor="next", samples=reports, stale=False, storage={"state": "ok", "dropped": 0}, _bytes=900))
    reader = stress._Reader(None, "previous", ("main", "embedding"))
    reader.poll()
    assert stress._observations(reader, 6)["medianTps"] == 40
    result = stress._observations(reader, 6, "embedding")
    assert result["medianTps"] == 512 and result["settledMedianTps"] == 640
    assert result["unique"] == 6 and result["visibleMissed"] == 0
    for row in reports:
        row["models"][0].update(fault)
    with pytest.raises(AssertionError):
        reader = stress._Reader(None, "previous", ("main", "embedding"))
        reader.poll()
        stress._observations(reader, 6, "embedding")


@pytest.mark.parametrize("leaked", [False, True])
def test_live_decoding_never_enters_settled_token_ledger(leaked):
    def respond(request):
        assert request.url.path == stress.API_PATH + "/analytics"
        output = 300 + int(leaked)
        return httpx.Response(200, json=dict(
            year=2028, years=[2027, 2028], lifetimeTokens=96 + output,
            models=[dict(model="tool-loop", input=80, cached=16, output=output)]
            if request.url.params.get("year") == "2027" else []))

    with httpx.Client(base_url="http://test.invalid", transport=httpx.MockTransport(respond)) as client:
        if leaked:
            with pytest.raises(AssertionError):
                stress._ledger(client)
        else:
            assert stress._ledger(client) == {"input": 80, "cached": 16, "output": 300}
