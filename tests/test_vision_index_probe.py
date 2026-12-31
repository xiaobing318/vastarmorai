"""Fake local traces only. No running model or profile is needed."""
from copy import deepcopy
import json
from threading import Event
from time import monotonic_ns
from types import SimpleNamespace

import pytest

from tests import vision_index_probe as index
from tests.fixtures import vision_calibration as fixtures
from tests.vision_calibrate import Calibration


RUN = "sample-run"
PID = 914
KEY = "c" * 64
BINDING = f"materials-embedding-capacity pid={PID} binding={KEY}\n"
REPORT = dict(key=KEY, limits={"image": 2})
ROWS = [(0, True, 913), (1, False, 111), (2, True, 912)]
SAMPLE = (100, 120, 130, ROWS)


def event(kind, wave, stamp, lane, pid=PID):
    return (f"DEBUG materials-embedding {kind} monotonic_ns={stamp} pid={pid} "
            f"wave={wave} request={lane} count=2\n")


def log_dir(root):
    folder = root / "stack/home/state/logs" / RUN
    folder.mkdir(parents=True)
    return folder


def traces(root):
    folder = log_dir(root)
    first = [event("sent", 100, 110 + i, i) for i in range(2)]
    last = [event(k, 100, t + i, i) for k, t in (("headers", 140), ("complete", 150)) for i in range(2)]
    (folder / "supervisor.log.1").write_text(BINDING + "".join(first))
    log = folder / "supervisor.log"
    log.write_text("".join(last))
    data = dict(run=RUN, pid=PID, start=90, samples=[deepcopy(SAMPLE)], timeoutSeconds=2)
    return data, log


def test_observation_does_not_block_foreground_and_rechecks_identity(tmp_path, monkeypatch):
    folder = log_dir(tmp_path)
    db = tmp_path / "stack/home/data/profile/db"
    log = folder / "supervisor.log"
    contacted = Event()
    release = Event()
    settings = SimpleNamespace(pid=PID, background_timeout_seconds=5)
    monkeypatch.setattr(index, "_instance", lambda *_: (RUN, settings))

    def slots(peer):
        assert peer is settings
        contacted.set()
        assert release.wait(2)
        return [dict(id=i, is_processing=active, id_task=task) for i, active, task in ROWS]

    monkeypatch.setattr(index.embedding_client, "request_slots", slots)
    session = Calibration(None)
    with session.observe_index(db, "fake"):
        wave = monotonic_ns()
        log.write_text(BINDING + "".join(event("sent", wave, monotonic_ns(), i) for i in range(2)))
        assert contacted.wait(2)
        release.set()
    assert len(session._index["samples"]) == 1
    assert session._index["timeoutSeconds"] == 5
    assert "settings" not in session._index
    with log.open("a") as stream:
        for kind in ("headers", "complete"):
            for i in range(2):
                stream.write(event(kind, wave, monotonic_ns(), i))
    fixtures.probe(session, 2, 3)
    fixtures.write(tmp_path, fixtures.wave(2), fixtures.wave(3), dict(fixtures.FOREGROUND, width=2))
    report = session.collect(tmp_path)
    assert report["embedding"] == REPORT
    assert all(r["overlap"] is False for r in report["tiers"])
    assert all(v not in json.dumps(session._document) for v in (RUN, str(tmp_path), '"pid"', 'id_task'))


def test_changed_instance_loses_all_samples(tmp_path, monkeypatch):
    ready = Event()

    def instance(*_):
        if ready.is_set():
            return RUN, SimpleNamespace(pid=PID + 1, background_timeout_seconds=5)
        ready.set()
        return RUN, SimpleNamespace(pid=PID, background_timeout_seconds=5)

    log_dir(tmp_path)
    monkeypatch.setattr(index, "_instance", instance)
    with index.observe(tmp_path / "stack/home/data/profile/db", "fake") as data:
        assert ready.wait(2)
    assert not data


@pytest.mark.parametrize("fault", ["pid", "timestamp", "count", "duplicate", "partial", "interrupted",
                                   "slot", "task", "no-spare", "foreign", "no-sample", "stale"])
def test_bad_trace_cannot_qualify(tmp_path, fault):
    data, log = traces(tmp_path)
    assert index.confirmed(index.evidence(data, tmp_path)) == REPORT
    rows = data["samples"][0][3]
    if fault == "pid":
        data["pid"] += 1
    elif fault == "timestamp":
        data["samples"] = [(100, 120, 141, rows)]
    elif fault == "count":
        log.write_text(log.read_text().replace("count=2", "count=3"))
    elif fault == "duplicate":
        log.write_text(log.read_text() + event("sent", 100, 112, 1))
    elif fault == "partial":
        log.write_text("".join(log.read_text().splitlines(keepends=True)[:-1]))
    elif fault == "interrupted":
        log.write_text(log.read_text() + event("interrupted", 165, 170, 0))
    elif fault == "slot":
        rows[2] = (0, True, 912)
    elif fault == "task":
        rows[2] = (2, True, 913)
    elif fault == "no-spare":
        rows[:] = [(0, True, 16), (1, True, 20)]
    elif fault == "foreign":
        rows[1] = (1, True, 163)
    elif fault == "no-sample":
        data["samples"].clear()
    elif fault == "stale":
        data["start"] = 101
    assert index.evidence(data, tmp_path) == []


@pytest.mark.parametrize("changes", [
    {"width": True}, {"wave": False}, {"sample": [100, 130]}, {"sample": [120, 142]},
    {"busy": [0, 0]}, {"total": 2}, {"times": [[110, 140, 150], [111, 141, 2_000_000_200]]},
    {"extra": 1}, {"busy": [False, 1]},
    {"timeoutSeconds": False}, {"timeoutSeconds": 61}, {"timeoutSeconds": 0},
])
def test_handoff_revalidates_timing_and_slot_evidence(tmp_path, changes):
    data, _ = traces(tmp_path)
    row, = index.evidence(data, tmp_path)
    with pytest.raises(ValueError):
        index.confirmed([{**row, **changes}])
    with pytest.raises(ValueError):
        index.confirmed([row, row])


def test_profile_limit_applies_to_entire_image_wave(tmp_path):
    data, _ = traces(tmp_path)
    row, = index.evidence(data, tmp_path)
    row["times"][1][-1] = row["wave"] + 5_000_000_000
    with pytest.raises(ValueError):
        index.confirmed([row])
    row["timeoutSeconds"] = 5
    assert index.confirmed([row]) == REPORT
    row["times"][1][-1] += 1
    with pytest.raises(ValueError):
        index.confirmed([row])


def test_foreign_probe_run_and_missing_trials_cannot_promote_index(tmp_path):
    data, _ = traces(tmp_path)
    session = Calibration(None)
    fixtures.probe(session, 2)
    fixtures.write(tmp_path, fixtures.wave(2), dict(fixtures.FOREGROUND, width=2))
    session._index = {**data, "run": "other"}
    assert session.collect(tmp_path)["embedding"] == {}


def test_text_batch_has_one_http_lifetime_but_distinct_busy_slots(tmp_path):
    data, log = traces(tmp_path)
    with log.open("a") as stream:
        for kind, stamp in [("dispatch", 200), ("sent", 201), ("headers", 210), ("complete", 215)]:
            stream.write(f"materials-index {kind} monotonic_ns={stamp} pid={PID} batch=200 kind=text count=2\n")
    data["samples"].append((200, 203, 205, ROWS))
    rows = index.evidence(data, tmp_path)
    assert index.confirmed(rows) == dict(key=KEY, limits={"image": 2, "text": 2})
    assert rows[1]["times"] == [[201, 210, 215]]
    with pytest.raises(ValueError):
        index.confirmed([rows[0], dict(rows[1], key="f" * 64)])
    with log.open("a") as stream:
        stream.write(BINDING.replace(KEY, "f" * 64))
    assert index.evidence(data, tmp_path) == []


def test_embedding_width_above_seven_requires_a_contiguous_series(tmp_path):
    data, _ = traces(tmp_path)
    row, = index.evidence(data, tmp_path)
    text = [dict(row, total=12, width=n, busy=list(range(n)), channel="text", wave=99 + n, times=row["times"][:1])
            for n in range(2, 11)]
    assert index.confirmed(text[:-1]) == dict(key=KEY, limits={"text": 9})
    assert index.confirmed([text[0], text[-2]]) == dict(key=KEY, limits={"text": 2})
    assert index.confirmed([text[-2]]) == {}
    with pytest.raises(ValueError):
        index.confirmed(text)


def test_semantic_fallback_or_ambiguous_calls_cannot_count_as_mixed(tmp_path):
    folder = log_dir(tmp_path)
    log = folder / "vastarmorai-mcp-materials.log"
    call = dict(pid=PID, status="ok", enteredNs=101, sentNs=102, headersNs=120, endedNs=121, scoredNs=122, deadlineNs=123)
    row = dict(event="mcp_semantic", status="scored", scored=2, matches=1, returnedMatches=1, resultCount=1,
               startedNs=100, endedNs=124, calls=[call])

    def check(second, *, source="knowledge"):
        log.write_text("".join("INFO " + json.dumps(r) + "\n" for r in (row, second)))
        return index.semantic_hits(folder.parent, RUN, PID, 99, 125, 2, source=source)

    with pytest.raises(ValueError):
        check(row)
    other = dict(row, startedNs=101)
    assert check(other) == [call, call]
    for source, budget in (("official", 250_000_000), ("knowledge", 450_000_000)):
        deadline = call["enteredNs"] + budget
        exact = dict(call, deadlineNs=deadline)
        assert check(dict(other, calls=[exact]), source=source) == [call, exact]
        with pytest.raises(ValueError):
            check(dict(other, calls=[dict(call, deadlineNs=deadline + 1)]), source=source)
    for changes in (dict(status="fallback"), dict(matches=0), dict(endedNs=126),
                    dict(calls=[dict(call, status="timeout")]), dict(calls=[dict(call, pid=0)]),
                    dict(calls=[dict(call, deadlineNs=122)])):
        with pytest.raises(ValueError):
            check(dict(other, **changes))


def test_native_proof_requires_same_process_and_simultaneous_original_tasks():
    old = {(i, i + 99) for i in range(6)}
    rows = [dict(pid=PID, port=80, slot=i, task=i + 99, start=10 + i, end=30, startNs=110 + i) for i in range(8)]
    calls = [dict(sentNs=116, headersNs=121)] * 2
    assert index._native_overlap(rows, old, calls, PID, 0) == rows
    assert index._native_overlap(rows, set(), calls * 4, PID, 0) == rows
    assert index._native_overlap(rows, set(), calls * 3, PID, 0) is None
    for change in (dict(slot=0), dict(port=81), dict(pid=3), dict(task=99), dict(start=30), dict(startNs=200)):
        assert index._native_overlap([*rows[:-1], dict(rows[-1], **change)], old, calls, PID, 0) is None
        assert index._native_overlap([*rows[:-1], dict(rows[-1], **change)], set(), calls * 4, PID, 0) is None
    assert index._native_overlap([dict(rows[0], end=17), *rows[1:]], old, calls, PID, 0) is None


def release_proof(channel="image", foreground=6):
    return dict(pid=PID, channel=channel, wave=1, sampledNs=[3, 5],
                background=[(i, 10 + i) for i in range(6)],
                calls=[dict(enteredNs=n, endedNs=180) for n in (30, 20, 10, 50, 40, 60)[:foreground]])


@pytest.mark.parametrize("elapsed", [300_000_000, 500_000_000, 500_000_001])
def test_pressure_release_is_measured_from_actual_demand(elapsed):
    end = 30 + elapsed
    source = (f"materials-index sent monotonic_ns=2 pid={PID} batch=1 kind=text count=6\n"
              f"materials-index headers monotonic_ns={end-1} pid={PID} batch=1 kind=text count=6\n"
              f"materials-index complete monotonic_ns={end+1} pid={PID} batch=1 kind=text count=6\n"
              f"materials-index release kind=text pressure_ns=30 release_ns={end} count=6 limit=3\n").encode()
    proof = release_proof("text", 3)
    if elapsed > 500_000_000:
        with pytest.raises(ValueError, match="超过时限"):
            index._http_tiers(source, 8, proof)
    else:
        tier, = index._http_tiers(source, 8, proof)
        assert tier["releasedNs"] == end


def test_mixed_slots_requires_first_six_background_tasks_to_survive(tmp_path, monkeypatch):
    (log_dir(tmp_path) / "supervisor.log").write_text(
        f"materials-index sent monotonic_ns=21 pid={PID} batch=20 kind=text count=6\n")
    db = tmp_path / "stack/home/data/profile/db"
    settings = SimpleNamespace(pid=PID, parallel=8, started=1.0)
    old = {(i, 100 + i) for i in range(6)}
    new = {(i, 100 + i) for i in range(6, 8)}
    reported = []
    started = Event()

    def slots(*_):
        if not reported:
            reported.append(None)
            raise TimeoutError("native slot sample unavailable")
        if reported[-1] is None:
            reported.append(old)
            return old
        started.set()
        return old | new

    monkeypatch.setattr(index, "_instance", lambda *_: (RUN, settings))
    monkeypatch.setattr(index, "_busy", slots)
    monkeypatch.setattr(index, "semantic_hits", lambda *_, source: [
        dict(started=1.0, enteredNs=2, endedNs=2**63, sentNs=2, headersNs=2**63) for _ in range(2)])
    sample = index.mixed_slots(db, "local", lambda _: started.wait(2), timeout=1)
    assert set(sample["busy"]) == old | new and set(sample["background"]) == old


def test_release_uses_first_crossing_in_a_larger_unordered_burst():
    calls = [dict(enteredNs=n) for n in (30, 20, 10, 50, 40, 70, 60, 80)]
    assert index._trigger(8, 3, calls[:5]) == 30
    assert index._trigger(8, 0, calls) == 60


def image_completions():
    # Six at the initial native observation, five at F=3, three at F=6.
    lines = [event("sent", 1, 2, lane) for lane in range(6)]
    for lane, end in enumerate((15, 38, 47, 73, 72, 75)):
        lines += [event("headers", 1, end - 2, lane), event("complete", 1, end, lane)]
    return ("".join(lines).replace("count=2", "count=6") +
            "materials-index release kind=image pressure_ns=30 release_ns=46 count=5 limit=3 issued=6 target=3\n"
            "materials-index release kind=image pressure_ns=60 release_ns=74 count=3 limit=0 issued=6 target=3\n"
            ).encode()


def test_each_tier_tracks_surviving_requests_and_the_same_batch():
    source = image_completions()
    proof = release_proof()
    first, last = index._http_tiers(source, 8, proof)
    assert (first["triggerNs"], first["count"], first["remaining"], first["releasedNs"]) == (30, 5, 3, 46)
    assert (last["triggerNs"], last["count"], last["remaining"], last["releasedNs"]) == (60, 3, 0, 74)
    for before, after in (
        (b"count=5 limit", b"count=6 limit"), (b"count=3 limit", b"count=5 limit"),
        (b"wave=1 request=5", b"wave=2 request=5"), (b"issued=6", b"issued=7"),
        (b"kind=image", b"kind=text"), (b"release_ns=46", b"release_ns=120"),
        (b"complete monotonic_ns=73", b"interrupted monotonic_ns=73"),
    ):
        assert index._http_tiers(source.replace(before, after), 8, proof) is None
    with pytest.raises(ValueError, match="超额派发"):
        index._http_tiers(source + event("sent", 76, 80, 0).encode(), 8, proof)


def test_full_pause_distinguishes_inflight_work_from_a_new_wave():
    source = image_completions()
    proof = release_proof()
    for wave in (59, 60):
        assert index._http_tiers(source + event("sent", wave, 80, 0).encode(), 8, proof) is None
    for extra in (event("sent", 61, 62, 0, pid=PID + 1), event("sent", 181, 182, 0),
                  event("deferred", 61, 62, 0)):
        assert index._http_tiers(source + extra.encode(), 8, proof) == index._http_tiers(source, 8, proof)
    # A clear violation must survive an earlier ambiguous send or missing terminal log.
    ambiguous = event("sent", 59, 80, 0).encode()
    with pytest.raises(ValueError, match="超额派发"):
        index._http_tiers(ambiguous + event("sent", 76, 180, 0).encode(), 8, proof)


@pytest.mark.parametrize("transport", ["text", "single", "array"])
def test_partial_refills_count_only_actual_inputs_per_wave(transport):
    source = image_completions()
    proof = release_proof(foreground=3)

    def refill(wave, issued):
        if transport == "text":
            return (f"materials-index sent monotonic_ns={wave+1} pid={PID} "
                    f"batch={wave} kind=text count={issued}\n").encode()
        width = 6 if transport == "single" else issued
        return "".join(event("sent" if row < issued else "deferred", wave, wave + 1, row)
                       .replace("count=2", f"count={width} transport={transport}") for row in range(width)).encode()

    expected = index._http_tiers(source, 8, proof)
    assert index._http_tiers(source + refill(80, 3) + refill(100, 2), 8, proof) == expected
    # At 51 ns the original three tail requests are still waiting for headers.
    with pytest.raises(ValueError, match="已发 4 路，上限 3"):
        index._http_tiers(source + refill(50, 1), 8, proof)
    with pytest.raises(ValueError, match="已发 4 路，上限 3"):
        index._http_tiers(source + refill(80, 4), 8, proof)


def test_image_array_shares_a_single_http_lifetime():
    source = "".join(event(kind, 1, stamp, row).replace("count=2", "count=6 transport=array")
                     for kind, stamp in (("sent", 2), ("headers", 80), ("complete", 90))
                     for row in range(6)).encode()
    proof = release_proof()
    assert index._wave_times(source, proof) == [(80, 90)] * 6
    assert index._wave_times(source.replace(b"monotonic_ns=80", b"monotonic_ns=81", 1), proof) is None
    assert index._wave_times(source.replace(b"transport=array", b"transport=single", 1), proof) is None


def test_missing_original_wave_cannot_hide_a_confirmed_refill(tmp_path, monkeypatch):
    (log_dir(tmp_path) / "supervisor.log").write_text(event("sent", 76, 80, 0))
    db = tmp_path / "stack/home/data/profile/db"
    settings = SimpleNamespace(pid=PID, parallel=8, started=1.0)
    samples = iter([set(release_proof()["background"]), set()])
    calls = [dict(call, started=1.0) for call in release_proof()["calls"]]
    monkeypatch.setattr(index, "_instance", lambda *_: (RUN, settings))
    monkeypatch.setattr(index, "_busy", lambda *_: next(samples))
    monkeypatch.setattr(index, "semantic_hits", lambda *_, source: calls)
    with pytest.raises(ValueError, match="超额派发"):
        index.release_slots(db, "local", lambda _: True, timeout=1, foreground=6)


@pytest.mark.parametrize("elapsed", [300_000_000, 500_000_000, 500_000_001])
def test_later_release_cannot_hide_a_slow_first_tier(elapsed):
    end = 30 + elapsed
    source = (f"materials-index sent monotonic_ns=2 pid={PID} batch=1 kind=text count=6\n"
              f"materials-index headers monotonic_ns={end-1} pid={PID} batch=1 kind=text count=6 source=official\n"
              f"materials-index complete monotonic_ns={end+1} pid={PID} batch=1 kind=text count=6 source=official\n"
              f"materials-index release kind=text pressure_ns=30 release_ns={end} count=6 limit=3\n"
              f"materials-index release kind=text pressure_ns=60 release_ns={end} count=6 limit=0\n").encode()
    proof = release_proof("text")
    if elapsed > 500_000_000:
        with pytest.raises(ValueError, match="超时限|超过时限"):
            index._http_tiers(source, 8, proof)
    else:
        tiers = index._http_tiers(source, 8, proof)
        assert [(row["triggerNs"], row["remaining"]) for row in tiers] == [(30, 3), (60, 0)]
        assert tiers[-1]["count"] == 6


def test_release_needs_native_terminals_for_the_original_six_tasks(tmp_path, monkeypatch):
    from tests import slot_live

    proof = release_proof()
    log = log_dir(tmp_path) / "supervisor.log"
    log.write_bytes(image_completions())
    rows = [dict(pid=PID, port=9100, slot=i, task=10 + i, start=100 + i, end=10_100 + i * 1000,
                 endNs=20_000_000 + i * 1_000_000) for i in reversed(range(6))]
    monkeypatch.setattr(slot_live, "native_intervals", lambda *_: rows)
    monkeypatch.setattr(slot_live, "_clock_offset", lambda: 10_000_000)
    first, last = index._tier_releases(log.parent.parent, RUN, 8, proof, 10_000_000)
    assert first["httpReleasedNs"] == 46 and first["releasedNs"] == 13_000_000
    assert last["httpReleasedNs"] == 74 and last["releasedNs"] == 16_000_000
    partial = release_proof(foreground=3)
    assert index._tier_releases(log.parent.parent, RUN, 8, partial, 10_000_000) == [first]
    assert partial["native"] == proof["native"]
    assert last["nativeEndUs"] == 15_100 and len(proof["native"]) == 6
    with pytest.raises(ValueError, match="偏移"):
        index._tier_releases(log.parent.parent, RUN, 8, proof, 11_000_000)
    for change in (dict(pid=0), dict(port=1), dict(task=0), dict(slot=1), dict(start=11_000)):
        assert index._native_releases([dict(rows[0], **change), *rows[1:]], proof, [first, last], 0) is None
    assert index._native_releases(rows[1:], proof, [first, last], 0) is None
    assert index._native_releases(rows, proof, [first, last], 26_000_000) is None
    with pytest.raises(ValueError, match="超过时限"):
        index._native_releases([dict(rows[0], endNs=510_000_000), *rows[1:]], proof, [first, last], 0)


@pytest.mark.parametrize("trigger", [9_999_999, 10_000_000, 10_000_001, 10_999_999])
def test_same_millisecond_cannot_prove_native_release_after_crossing(trigger):
    proof = release_proof()
    rows = [dict(pid=PID, port=9100, slot=i, task=10 + i, start=100 + i, end=200 + i,
                 endNs=20_000_000) for i in range(6)]
    tier = dict(remaining=0, triggerNs=trigger, releasedNs=trigger + 1, releaseMs=.000001)
    result = index._native_releases(rows, proof, [tier], 10_000_000)
    if trigger < 10_000_000:
        assert result == rows and tier["releasedNs"] == 11_000_000
    else:
        assert result is None
