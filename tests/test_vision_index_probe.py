"""Fake local traces only. No running model or profile is needed."""
from copy import deepcopy
from dataclasses import replace
import json
from threading import Event
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import patch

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


SETTINGS = SimpleNamespace(pid=PID, started=1.0, parallel=8, worker_pid=PID + 1, worker_started=2.0, worker_port=80)
OFFSET = 3_000_000_500


def test_bracket_worker_even_for_a_reference_without_a_published_generation(tmp_path, monkeypatch):
    home = tmp_path / "stack/home"
    config = home / "config/vastarmorai.json"
    db = index.state.data_dir(config, base=home / "data") / "materials.sqlite3"
    gateway = "http://127.0.0.1:12345"
    service = dict(pid=PID, createTime=1.0, port=4123)
    runtime = dict(configPath=str(config), endpoints={"gateway": gateway}, runId="e" * 32, supervisor={},
                   processes={"embedding": service})
    settings = index.EmbeddingSettings(4123, "1" * 64, PID, 1.0, "local",
                                       str(home / "materials-embedding-1234567890123456.key"), parallel=8)
    monkeypatch.setattr(index.state, "read_state", lambda _: runtime)
    monkeypatch.setattr(index.processes, "is_alive", lambda _: True)
    monkeypatch.setattr(index, "current_embedding", lambda _: settings)
    worker = (80, PID + 1, 2.0)

    def workers(router, port, listing, private):
        assert router == service and port == 4123 and listing == ("GET", "/models") and private
        return {"local": worker}

    monkeypatch.setattr(index, "loaded_workers", workers)
    monkeypatch.setattr(index.embedding_client, "router_request", lambda _, *args: args)
    _, before = index._instance(db, gateway)
    assert before == replace(settings, worker_port=80, worker_pid=PID + 1, worker_started=2.0)
    worker = (80, PID + 1, 3.0)
    assert index._instance(db, gateway)[1] != before
    settings = before
    with pytest.raises(RuntimeError, match="进程已更换"):
        index._instance(db, gateway)


def _semantic_row(i, *, reference=False):
    call = dict(pid=PID, started=1.0, status="ok", enteredNs=110 + i, sentNs=120, headersNs=130,
                endedNs=135, scoredNs=140, deadlineNs=201 + i, demandSequence=i + 1, batchSize=2, batchRow=i)
    row = dict(event="mcp_semantic", tool="get_knowledge_info", status="scored", scored=2, matches=1,
               returnedMatches=1, resultCount=1, startedNs=100 + i, endedNs=150, activitySequence=i + 1, calls=[call])
    if not reference:
        row.update(mcpPid=11, mcpStarted=12.0)
        call.update(batchId=1, physicalDeadlineNs=201, workerPid=PID + 1, workerStarted=2.0, workerPort=80,
                    budgetStartNs=102 + i, probeNs=1, probeStatus="idle", probeResult="idle",
                    probeStartNs=112 + i, probeEndNs=113 + i, originalDeadlineNs=201 + i, processing=0, deferred=0)
    return row


def _task(i, start=123, end=128):
    return dict(slot=i, task=91 + i, pid=PID, port=80, startNs=OFFSET + start, endNs=OFFSET + end)


def _collect(folder, rows, *, source="knowledge", reference=False, native=None):
    log = folder / "vastarmorai-mcp-materials.log"
    log.write_text("".join("INFO " + json.dumps(r) + "\n" for r in rows))
    if reference or native is not None:
        with (patch("tests.slot_live._clock_offset", return_value=OFFSET),
              patch("tests.slot_live.native_intervals", return_value=[_task(0), _task(1)] if native is None else native)):
            return index.semantic_hits(folder.parent, RUN, PID, 99, 3_000_000_000, 2, source=source,
                                       reference=reference, settings=SETTINGS, offset=OFFSET)
    return index.semantic_hits(folder.parent, RUN, PID, 99, 3_000_000_000, 2, source=source,
                               reference=reference, settings=SETTINGS)


@pytest.mark.parametrize("reference", [True, False])
def test_semantic_fallback_or_ambiguous_calls_cannot_count_as_mixed(tmp_path, reference):
    folder = log_dir(tmp_path)
    a, b = (_semantic_row(i, reference=reference) for i in range(2))

    def check(second):
        return _collect(folder, [a, second], reference=reference)

    calls = check(b)
    assert [c["queryIndex"] for c in calls] == [0, 1]
    assert all(c["returnedMatches"] == 1 and c["scored"] == 2 for c in calls)
    with pytest.raises(index.SemanticFailure):
        _collect(folder, [a, b], reference=not reference)
    with pytest.raises(ValueError):
        check(a)
    for changes in (dict(status="fallback"), dict(matches=0), dict(endedNs=3_000_000_001), dict(returnedMatches=0),
                    dict(tool="get_about_vastarmor_info")):
        with pytest.raises(index.SemanticFailure) as error:
            check(dict(b, **changes))
        assert len(error.value.evidence["rows"]) == 2
        assert error.value.evidence["fallbacks"] == int(changes.get("status") == "fallback")
    for changes in (dict(status="timeout"), dict(pid=0), dict(started=0), dict(deadlineNs=140), dict(batchRow=0),
                    dict(batchSize=3), dict(sentNs=121), dict(headersNs=131)):
        with pytest.raises(ValueError):
            check(dict(b, calls=[dict(b["calls"][0], **changes)]))


@pytest.mark.parametrize("source,budget", [("official", 250_000_000), ("knowledge", 450_000_000)])
@pytest.mark.parametrize("reference", [True, False])
def test_only_managed_busy_queries_extend_the_original_deadline(tmp_path, source, budget, reference):
    folder = log_dir(tmp_path)
    rows = [_semantic_row(i, reference=reference) for i in range(2)]
    for row in rows:
        if source == "official":
            row["tool"] = "get_about_vastarmor_info"
        call = row["calls"][0]
        call["deadlineNs"] = (call["enteredNs"] if reference else call["budgetStartNs"]) + budget
        if not reference:
            call["originalDeadlineNs"] = call["deadlineNs"]
            call["physicalDeadlineNs"] = rows[0]["calls"][0]["deadlineNs"]
    assert len(_collect(folder, rows, source=source, reference=reference)) == 2
    rows[1]["calls"][0]["deadlineNs"] += 1
    with pytest.raises(ValueError):
        _collect(folder, rows, source=source, reference=reference)
    if reference:
        return
    for row in rows:
        call = row["calls"][0]
        call.update(probeStatus="busy", probeResult="busy", processing=6, deadlineNs=call["budgetStartNs"] + 2_000_000_000,
                    scoredNs=700_000_000, physicalDeadlineNs=2_000_000_102)
        row["endedNs"] = 700_000_001
    assert len(_collect(folder, rows, source=source)) == 2
    for changes in (dict(probeStatus="unknown"), dict(probeStatus="shared"), dict(deadlineNs=2_000_000_104),
                    dict(physicalDeadlineNs=2_000_000_103), dict(batchId=2), dict(demandSequence=1),
                    dict(workerPid=0), dict(workerPort=70), dict(workerStarted=1.0), dict(processing=0),
                    dict(processing=9), dict(deferred=-1), dict(probeNs=2), dict(originalDeadlineNs=200),
                    dict(probeEndNs=144), dict(probeStartNs=100)):
        with pytest.raises(ValueError):
            _collect(folder, [rows[0], dict(rows[1], calls=[dict(call, **changes)])], source=source)


def test_busy_probe_must_be_confirmed_within_both_time_bounds():
    first = _semantic_row(0)["calls"][0]
    first.update(probeStatus="busy", probeResult="busy", deferred=1, originalDeadlineNs=250_000_102,
                 deadlineNs=2_000_000_102, sentNs=60_000_200, probeEndNs=50_000_111, probeNs=49_999_999)
    index._probe_evidence(first, 250_000_000, SETTINGS)
    with pytest.raises(ValueError):
        index._probe_evidence(dict(first, probeEndNs=50_000_112, probeNs=50_000_000), 250_000_000, SETTINGS)
    with pytest.raises(ValueError):
        index._probe_evidence(dict(first, originalDeadlineNs=50_000_111), 250_000_000, SETTINGS)


@pytest.mark.parametrize("reference", [True, False])
def test_worker_native_port_is_checked_for_each_observed_transport(tmp_path, reference):
    folder = log_dir(tmp_path)
    rows = [_semantic_row(i, reference=reference) for i in range(2)]
    # Sequential native execution still covers both inputs of the same HTTP batch.
    native = [_task(0, 121, 123), _task(1, 125, 127)]
    calls = _collect(folder, rows, reference=reference, native=native)
    assert all(c["nativeCandidates"] == [(0, 91), (1, 92)] for c in calls)
    assert all(c["nativeEvidenceComplete"] and not c["nativeEvidenceAmbiguous"] for c in calls)
    for changes in (dict(port=82), dict(pid=PID + 1), dict(slot=8)):
        with pytest.raises(index.SemanticFailure, match="驻留进程"):
            _collect(folder, rows, reference=reference, native=[native[0], dict(native[1], **changes)])


@pytest.mark.parametrize("native,ambiguous", [
    ([], False), ([_task(0)], False), ([_task(0), _task(1, 131, 134)], False),
    ([_task(0), _task(1, 126, 144)], False), ([_task(0), _task(0)], True),
    ([_task(0), _task(1), _task(2)], True),
])
def test_missing_or_ambiguous_native_rows_block_only_the_reference(tmp_path, native, ambiguous):
    folder = log_dir(tmp_path)
    for reference in (True, False):
        rows = [_semantic_row(i, reference=reference) for i in range(2)]
        if reference:
            with pytest.raises(index.SemanticFailure, match="基线回查") as error:
                _collect(folder, rows, reference=True, native=native)
            assert error.value.evidence["native"] == native
            calls = error.value.evidence["calls"]
        else:
            calls = _collect(folder, rows, native=native)
        assert len(calls) == 2 and all(c["scored"] and c["returnedMatches"] for c in calls)
        assert all(not c["nativeEvidenceComplete"] and c["nativeEvidenceAmbiguous"] == ambiguous for c in calls)


def test_reference_requires_distinct_native_evidence_for_each_physical_request(tmp_path):
    folder = log_dir(tmp_path)
    rows = [_semantic_row(i, reference=True) for i in range(2)]
    rows[0]["calls"].append(dict(rows[0]["calls"][0], sentNs=137, enteredNs=136,
                                  headersNs=138, endedNs=139, batchSize=1, demandSequence=3))
    with pytest.raises(index.SemanticFailure, match="基线回查") as error:
        _collect(folder, rows, reference=True)
    assert any(c["nativeEvidenceAmbiguous"] for c in error.value.evidence["calls"])
    with pytest.raises(index.SemanticFailure, match="基线回查"):
        index.semantic_hits(folder.parent, RUN, PID, 99, 300, 2, reference=True, settings=SETTINGS)


def test_discarded_call_is_retained_but_cannot_substitute_for_a_hit(tmp_path):
    folder = log_dir(tmp_path)
    a, b = _semantic_row(0), _semantic_row(1)
    old = dict(a, event="mcp_semantic_discarded")
    old["calls"][0].pop("scoredNs")
    retry = dict(a["calls"][0], batchId=3, batchSize=1, demandSequence=3, scoredNs=145,
                 enteredNs=136, sentNs=137, headersNs=138, endedNs=139, probeStatus="shared", probeNs=0)
    a["calls"] = [retry]
    calls = _collect(folder, [a, old, b])
    assert len(calls) == 2 and index.metrics_probe_ns(calls) == 2
    assert calls[0]["discardedCalls"][0]["batchId"] == 1
    assert "returnedMatches" not in calls[0]["discardedCalls"][0]
    for bad in ([a, b], [a, b, old, old], [a, b, dict(old, mcpPid=77)], [old, b, dict(a, returnedMatches=0)],
                [old, b, dict(a, calls=[dict(retry, deadlineNs=203)])]):
        with pytest.raises(index.SemanticFailure):
            _collect(folder, bad)


def test_second_query_spends_only_remaining_budget(tmp_path):
    folder = log_dir(tmp_path)
    a, b = _semantic_row(0), _semantic_row(1)
    extra = dict(a["calls"][0], batchId=3, batchSize=1, demandSequence=3,
                 enteredNs=136, sentNs=137, headersNs=138, endedNs=139, probeStatus="shared", probeNs=0)
    a["calls"].append(extra)
    assert [c["queryIndex"] for c in _collect(folder, [a, b])] == [0, 0, 1]
    for change in (dict(deadlineNs=210, physicalDeadlineNs=210), dict(budgetStartNs=103),
                   dict(probeStatus="idle"), dict(probeNs=1)):
        with pytest.raises(ValueError):
            _collect(folder, [dict(a, calls=[a["calls"][0], dict(extra, **change)]), b])


def test_runtime_evidence_keeps_one_logical_hit_across_two_physical_calls(tmp_path, monkeypatch):
    from vastarmorai_mcp_materials import semantic_activity
    from vastarmorai_mcp_materials.records import _SemanticBudget
    from vastarmorai_mcp_runtime.activity import BusinessActivity

    def send(model, prompts, *, timeout):
        observe = index.embedding_client._REQUEST_OBSERVER.get()
        observe("sent")
        observe("headers")
        return [[1.0]]

    monkeypatch.setattr(index.embedding_client, "check_generation", lambda _: None)
    monkeypatch.setattr(index.embedding_client, "resident_pressure", lambda *_: (1, 0))
    activity = BusinessActivity(role="embedding")
    start, sequence = activity.enter()
    with semantic_activity.capture(activity) as trace:
        attempt = semantic_activity.SemanticAttempt(_SemanticBudget())
        for query in ("first", "second"):
            attempt.request(send, SETTINGS, query)
        attempt.accept(2, ["example.md"])
        report = trace.report([dict(content="hit", relativePath="example.md")])
    end, _ = activity.leave()
    folder = log_dir(tmp_path)
    row = dict(event="mcp_semantic", tool="get_about_vastarmor_info", startedNs=start, endedNs=end,
               activitySequence=sequence, resultCount=1, mcpPid=11, mcpStarted=1.0, **report)
    (folder / "mcp.log").write_text(json.dumps(row) + "\n")
    calls = index.semantic_hits(folder.parent, RUN, PID, start, end, 1, source="official", settings=SETTINGS)
    assert [c["probeStatus"] for c in calls] == ["busy", "shared"]
    assert [c["queryIndex"] for c in calls] == [0, 0]
    assert calls[0]["batchId"] != calls[1]["batchId"]


def test_joint_overlap_binds_both_workers_and_respects_separate_clock_origins():
    first = dict(pid=10, port=20, slot=1, task=7, start=5_000_000, end=9_000_000,
                 startNs=6_100_000_000, endNs=10_100_000_000)
    second = dict(pid=PID, port=80, slot=1, task=7, start=5_000_000, end=5_010_000,
                  startNs=7_100_000_000, endNs=7_110_000_000)

    def joint(embedding):
        return index.joint_overlap([first], [embedding], SETTINGS, main_pid=10, main_worker=(20, 11, 1.0))

    assert joint(second)["minimumNs"] == 10_000_000
    # Identical relative native ticks alone do not prove an overlap.
    assert joint(dict(second, startNs=11_000_000_000, endNs=11_010_000_000)) is None
    # An apparent 1 ms wall-clock intersection is within clock uncertainty.
    assert joint(dict(second, startNs=10_099_000_000, endNs=10_109_000_000)) is None
    for change in (dict(port=81), dict(pid=PID + 1), dict(end=4_000_000), dict(endNs=6_900_000_000)):
        with pytest.raises(ValueError):
            joint(dict(second, **change))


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


def release_proof(channel="image", foreground=8):
    return dict(pid=PID, channel=channel, wave=1, sampledNs=[3, 5],
                background=[(i, 10 + i) for i in range(6)],
                calls=[dict(enteredNs=n, endedNs=180) for n in (30, 20, 10, 50, 40, 60, 70, 80)[:foreground]])


@pytest.mark.parametrize("elapsed", [300_000_000, 500_000_000, 500_000_001])
def test_pressure_release_is_measured_from_actual_demand(elapsed):
    end = 30 + elapsed
    source = (f"materials-index sent monotonic_ns=2 pid={PID} batch=1 kind=text count=6\n"
              f"materials-index headers monotonic_ns={end-1} pid={PID} batch=1 kind=text count=6\n"
              f"materials-index complete monotonic_ns={end+1} pid={PID} batch=1 kind=text count=6\n"
              f"materials-index release kind=text pressure_ns=30 release_ns={end} count=6 limit=5\n").encode()
    proof = release_proof("text", 3)
    tier, = index._http_tiers(source, 8, proof)
    assert tier["releasedNs"] == end and tier["releaseMs"] == elapsed / 1e6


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
            reported.append(old)
            return old
        started.set()
        return old | new

    monkeypatch.setattr(index, "_instance", lambda *_: (RUN, settings))
    monkeypatch.setattr(index, "_wait_wave", lambda *_: dict(wave=20, channel="text"))
    monkeypatch.setattr(index, "_busy", slots)
    monkeypatch.setattr(index, "semantic_hits", lambda *_, **kwargs: [
        dict(started=1.0, enteredNs=2, endedNs=2**63, sentNs=2, headersNs=2**63, scoredNs=2**63, probeNs=10) for _ in range(2)])
    sample = index.mixed_slots(db, "local", lambda _: started.wait(2), timeout=1)
    assert set(sample["busy"]) == old | new and set(sample["background"]) == old


def test_incremental_trigger_ignores_old_and_partial_waves(tmp_path, monkeypatch):
    log = log_dir(tmp_path) / "supervisor.log"
    log.write_text(event("sent", 12, 13, 0) + event("sent", 12, 14, 1))
    chunks = iter([event("sent", 22, 24, 0), event("sent", 22, 25, 1).rstrip(), "\n"])

    def append(_):
        with log.open("a") as stream:
            stream.write(next(chunks))
    monkeypatch.setattr(index, "sleep", append)
    assert index._wait_wave(log, PID, 2, 20, monotonic_ns() + 10**9) == dict(wave=22, channel="image")


@pytest.mark.parametrize("last_wave", [True, False])
def test_exhausted_workload_checks_final_lines_and_never_invents_a_six_lane_run(tmp_path, monkeypatch, last_wave):
    log = log_dir(tmp_path) / "supervisor.log"
    log.write_text(f"materials-index sent monotonic_ns=23 pid={PID} batch=22 kind=text count=3\n")
    now = 25

    def tick(_):
        nonlocal now
        now += 1_000_000_001

    def exhausted():
        if last_wave:
            with log.open("a") as stream:
                stream.write(f"materials-index sent monotonic_ns=30 pid={PID} batch=26 kind=text count=6\n")
        return True

    monkeypatch.setattr(index, "sleep", tick)
    monkeypatch.setattr(index, "monotonic_ns", lambda: now)
    if last_wave:
        assert index._wait_wave(log, PID, 6, 20, 10**12, exhausted=exhausted)["wave"] == 26
    else:
        with pytest.raises(TimeoutError) as failure:
            index._wait_wave(log, PID, 6, 20, 10**12, exhausted=exhausted)
        assert failure.value.evidence == dict(reason="exhausted", backgroundInputs=6,
                                              maximumSent=3, attempts=0, hits=0)
    assert now < 2_000_000_000


@pytest.mark.parametrize("channel", ["text", "image"])
def test_trigger_retains_first_short_wave_even_if_completed_in_the_same_chunk(tmp_path, channel):
    log = log_dir(tmp_path) / "supervisor.log"
    if channel == "image":
        first = event("sent", 22, 24, 0) + event("sent", 22, 25, 1) + event("headers", 22, 26, 0)
    else:
        first = "".join(f"materials-index {kind} monotonic_ns={t} pid={PID} batch=22 kind=text count=2\n"
                        for kind, t in (("sent", 24), ("headers", 25), ("complete", 26)))
    log.write_text(first + event("sent", 33, 34, 0) + event("sent", 33, 35, 1))
    assert index._wait_wave(log, PID, 2, 20, monotonic_ns() + 10**9) == dict(wave=22, channel=channel)


def test_short_wave_may_finish_before_the_slot_probe_returns(tmp_path):
    folder = log_dir(tmp_path)
    log = folder / "supervisor.log"
    log.write_text(f"materials-index sent monotonic_ns=21 pid={PID} batch=20 kind=text count=6\n"
                   f"materials-index headers monotonic_ns=24 pid={PID} batch=20 kind=text count=6\n")
    assert index._background(folder.parent, RUN, PID, 22, 25, 6) == dict(channel="text", wave=20)
    assert index._background(folder.parent, RUN, PID, 24, 25, 6) is None
    with log.open("a") as stream:
        stream.write(f"materials-index sent monotonic_ns=26 pid={PID} batch=25 kind=text count=6\n")
    assert index._background(folder.parent, RUN, PID, 22, 27, 6) is None


@pytest.mark.parametrize("foreground", [1, 2, 3, 8])
def test_short_embedding_burst_needs_no_native_intersection_or_retry(tmp_path, monkeypatch, foreground):
    from tests import slot_live

    (log_dir(tmp_path) / "supervisor.log").write_text(
        f"materials-index sent monotonic_ns=21 pid={PID} batch=20 kind=text count=6\n")
    db = tmp_path / "stack/home/data/profile/db"
    old = {(i, 100 + i) for i in range(6)}
    queries = []
    monkeypatch.setattr(index, "_instance", lambda *_: (RUN, SETTINGS))
    monkeypatch.setattr(index, "_wait_wave", lambda *_: dict(wave=20, channel="text"))
    monkeypatch.setattr(index, "_busy", lambda *_: old if foreground == 3 and not queries else set())
    monkeypatch.setattr(slot_live, "native_intervals", lambda *_: [])
    monkeypatch.setattr(index, "semantic_hits", lambda *_, **kw: [
        dict(started=1.0, enteredNs=i, endedNs=i + 1, sentNs=i, headersNs=i + 1, scoredNs=i + 2, probeNs=7)
        for i in range(foreground)])
    probe = index.mixed_slots if foreground <= 2 else index.release_slots
    sample = probe(db, "local", lambda i: queries.append(i) is None, foreground=foreground, timeout=1)
    assert sample["hits"] == foreground and sample["attempts"] == 1
    assert sample["backgroundInputs"] == 6 and sample["nativeBackgroundObserved"] == (foreground == 3)
    assert sorted(queries) == list(range(foreground)) and sample["metricsProbeNs"] == foreground * 7
    assert not sample["fullIntersectionObserved"] and not sample.get("releaseObserved")


def test_release_uses_only_simultaneous_demand_in_a_larger_unordered_burst():
    calls = release_proof()["calls"]
    assert index._crossings(8, calls) == {5: 30, 4: 40, 3: 50, 2: 60, 1: 70, 0: 80}
    assert index._crossings(8, [dict(c, endedNs=c["enteredNs"] + 10) for c in calls]) == {}


def image_completions():
    lines = [event("sent", 1, 2, lane) for lane in range(6)]
    releases = []
    for lane, end in enumerate((35, 46, 57, 68, 79, 90)):
        lines += [event("headers", 1, end - 2, lane), event("complete", 1, end, lane)]
        releases.append(f"materials-index release kind=image pressure_ns={30 + lane * 10} release_ns={end - 1} "
                        f"count={6 - lane} limit={5 - lane} issued=6 target=3\n")
    return ("".join(lines).replace("count=2", "count=6") + "".join(releases)).encode()


def test_each_tier_tracks_surviving_requests_and_the_same_batch():
    source = image_completions()
    proof = release_proof()
    first, *_, last = index._http_tiers(source, 8, proof)
    assert (first["triggerNs"], first["count"], first["remaining"], first["releasedNs"]) == (30, 6, 5, 34)
    assert (last["triggerNs"], last["count"], last["remaining"], last["releasedNs"]) == (80, 1, 0, 89)
    for before, after in (
        (b"count=5 limit", b"count=6 limit"), (b"count=3 limit", b"count=5 limit"),
        (b"wave=1 request=5", b"wave=2 request=5"), (b"issued=6", b"issued=7"),
        (b"kind=image", b"kind=text"), (b"release_ns=34", b"release_ns=120"),
        (b"complete monotonic_ns=68", b"interrupted monotonic_ns=68"),
    ):
        assert index._http_tiers(source.replace(before, after), 8, proof) is None
    with pytest.raises(ValueError, match="超额派发"):
        index._http_tiers(source + event("sent", 91, 100, 0).encode(), 8, proof)


def test_full_pause_distinguishes_inflight_work_from_a_new_wave():
    source = image_completions()
    proof = release_proof()
    for wave in (79, 80):
        assert index._http_tiers(source + event("sent", wave, 100, 0).encode(), 8, proof) is None
    for extra in (event("sent", 61, 62, 0, pid=PID + 1), event("sent", 181, 182, 0),
                  event("deferred", 61, 62, 0)):
        assert index._http_tiers(source + extra.encode(), 8, proof) == index._http_tiers(source, 8, proof)
    # A clear violation must survive an earlier ambiguous send or missing terminal log.
    ambiguous = event("sent", 79, 100, 0).encode()
    with pytest.raises(ValueError, match="超额派发"):
        index._http_tiers(ambiguous + event("sent", 91, 100, 0).encode(), 8, proof)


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
    assert index._http_tiers(source + refill(91, 5) + refill(100, 2), 8, proof) == expected
    # At 40 ns the original five tail requests are still waiting for headers.
    with pytest.raises(ValueError, match="已发 6 路，上限 5"):
        index._http_tiers(source + refill(39, 1), 8, proof)
    with pytest.raises(ValueError, match="已发 6 路，上限 5"):
        index._http_tiers(source + refill(91, 6), 8, proof)


def test_image_array_shares_a_single_http_lifetime():
    source = "".join(event(kind, 1, stamp, row).replace("count=2", "count=6 transport=array")
                     for kind, stamp in (("sent", 2), ("headers", 80), ("complete", 90))
                     for row in range(6)).encode()
    proof = release_proof()
    assert index._wave_times(source, proof) == [(80, 90)] * 6
    assert index._wave_times(source.replace(b"monotonic_ns=80", b"monotonic_ns=81", 1), proof) is None
    assert index._wave_times(source.replace(b"transport=array", b"transport=single", 1), proof) is None


def test_missing_original_wave_cannot_hide_a_confirmed_refill(tmp_path, monkeypatch):
    (log_dir(tmp_path) / "supervisor.log").write_text(event("sent", 91, 100, 0))
    db = tmp_path / "stack/home/data/profile/db"
    settings = SimpleNamespace(pid=PID, parallel=8, started=1.0)
    samples = iter([set(release_proof()["background"]), set()])
    calls = [dict(call, started=1.0) for call in release_proof()["calls"]]
    monkeypatch.setattr(index, "_instance", lambda *_: (RUN, settings))
    monkeypatch.setattr(index, "_wait_wave", lambda *_: dict(wave=20, channel="text"))
    monkeypatch.setattr(index, "_busy", lambda *_: next(samples))
    monkeypatch.setattr(index, "semantic_hits", lambda *_, **kwargs: calls)
    with pytest.raises(ValueError, match="超额派发"):
        index.release_slots(db, "local", lambda _: True, timeout=1, foreground=8)


@pytest.mark.parametrize("elapsed", [300_000_000, 500_000_000, 500_000_001])
def test_each_release_uses_actual_demand_and_keeps_slow_samples(elapsed):
    end = 30 + elapsed
    source = (f"materials-index sent monotonic_ns=2 pid={PID} batch=1 kind=text count=6\n"
              f"materials-index headers monotonic_ns={end-1} pid={PID} batch=1 kind=text count=6 source=official\n"
              f"materials-index complete monotonic_ns={end+1} pid={PID} batch=1 kind=text count=6 source=official\n"
              + "".join(f"materials-index release kind=text pressure_ns={80-limit*10} release_ns={end} count=6 "
                        f"limit={limit}\n" for limit in reversed(range(6)))).encode()
    tiers = index._http_tiers(source, 8, release_proof("text"))
    assert [(row["triggerNs"], row["remaining"]) for row in tiers] == list(zip(range(30, 81, 10), reversed(range(6))))
    assert tiers[-1]["count"] == 6 and tiers[0]["releaseMs"] == elapsed / 1e6


def test_release_needs_native_terminals_for_the_original_six_tasks(tmp_path, monkeypatch):
    from tests import slot_live

    proof = release_proof()
    log = log_dir(tmp_path) / "supervisor.log"
    log.write_bytes(image_completions())
    rows = [dict(pid=PID, port=9100, slot=i, task=10 + i, start=100 + i, end=10_100 + i * 1000,
                 endNs=20_000_000 + i * 1_000_000) for i in reversed(range(6))]
    monkeypatch.setattr(slot_live, "native_intervals", lambda *_: rows)
    monkeypatch.setattr(slot_live, "_clock_offset", lambda: 10_000_000)
    first, *_, last = index._tier_releases(log.parent.parent, RUN, 8, proof, 10_000_000)
    assert first["httpReleasedNs"] == 34 and first["releasedNs"] == 11_000_000
    assert last["httpReleasedNs"] == 89 and last["releasedNs"] == 16_000_000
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
    assert index._native_releases([dict(rows[0], endNs=510_000_000), *rows[1:]], proof, [first, last], 0)
    assert last["releaseMs"] > 500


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
