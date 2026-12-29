"""Offline paired chat probes against simulated admin and streaming responses."""

import io
import json
import os
import stat
from types import SimpleNamespace

import httpx
import pytest

from tests import materials_latency as latency, materials_live as live


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setattr(latency.processes, "is_alive", lambda _: True)
    rss = iter([100, 900, *([100] * 19)] * 2)

    def manager(pid):
        assert pid == 10
        return SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=next(rss)))

    monkeypatch.setattr(latency.psutil, "Process", manager)
    return {"runId": "run", "supervisor": {"pid": 10}, "processes": {"llama": {"pid": 20}}}


def busy(done=0, **changes):
    return {"running": True, "taskId": "task", "action": "update", "hybridStatus": "ready",
            "visionStatus": "paused", "progress": {"phase": "pages", "done": done, "bytes": 50}, **changes}


@pytest.mark.parametrize(("extra", "command"), [(300, "crawl"), (301, "crawl task")])
def test_paired_console_samples_pin_task_and_exclude_warmups(extra, command, runtime, tmp_path, monkeypatch, capsys):
    requests = []
    now = 0
    statuses = iter([{"running": False, "hybridStatus": "ready"}] * 22 + [busy(i) for i in range(22)])

    def stream(request):
        nonlocal now
        assert request.headers["authorization"] == "Bearer private"
        requests.append(json.loads(request.content))
        group, index = divmod(len(requests) - 1, 21)
        now += (5000 if index in (0, 20) else 100 + extra * group) * 1_000_000
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"好"}}]}\n\ndata: [DONE]\n',
                              headers={"x-request-id": str(len(requests))})

    def chat(**options):
        return httpx.Client(transport=httpx.MockTransport(stream), **options)

    monkeypatch.setattr(latency, "httpx", SimpleNamespace(Client=chat, Limits=httpx.Limits))
    monkeypatch.setattr(latency, "time", SimpleNamespace(monotonic_ns=lambda: now))
    monkeypatch.setattr(latency, "status", lambda _: next(statuses))
    monkeypatch.setattr(live, "_runtime", lambda *_: (tmp_path, runtime))
    monkeypatch.setattr(live.sys, "stdin", io.StringIO(f"latency idle\nlatency {command}\nquit\n"))
    live.console(None, "http://localhost", tmp_path / "data/test/db", "private")
    output = capsys.readouterr().out
    assert "private" not in output
    rows = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    idle, passed, crawl, result = [row for row in rows if row.get("event") != "latencySample"]
    samples = [row for row in rows if row.get("event") == "latencySample"]
    assert len(samples) == 40 and all(row["outcome"] == "ok" and row["sawDone"] for row in samples)
    assert all("prompt" not in row for row in rows) and latency.SHORT_PROMPT not in output
    assert len(requests) == 42 and all(body == requests[0] for body in requests)
    assert requests[0]["model"] == "SmartXH" and requests[0]["messages"][0]["content"] == latency.SHORT_PROMPT
    assert len(idle["firstTokenMs"]) == len(crawl["firstTokenMs"]) == 20 and passed == {"passed": "idle"}
    assert idle["p95Ms"] == crawl["idleP95Ms"] == 100 and crawl["incrementP95Ms"] == extra
    assert crawl["taskId"] == "task" and crawl["phases"] == ["pages"]
    assert crawl["start"]["done"] == 1 and crawl["end"]["done"] == 21
    assert idle["supervisorSamplePeakRssBytes"] == crawl["supervisorSamplePeakRssBytes"] == 900
    if extra == 300:
        assert result == {"passed": "crawl"}
    else:
        assert result["failed"] == "latency" and "300 ms" in result["error"]


@pytest.mark.parametrize("bad", [
    {"running": False}, {"taskId": "another"}, {"action": "review"}, {"progress": {"phase": "compare"}},
    {"hybridStatus": "building"}, {"visionStatus": "processing"}, {"visionProgress": {"unreleased": 1}},
])
def test_crawl_rejects_interrupted_sample(bad, runtime, tmp_path, monkeypatch):
    statuses = iter([busy(0), busy(1), busy(2), busy(3, **bad)])
    monkeypatch.setattr(latency, "status", lambda _: next(statuses))
    monkeypatch.setattr(latency, "_request", lambda _, model: ("id", 10))
    with pytest.raises(ValueError):
        latency.crawl_latency(None, "http://localhost", "", runtime, tmp_path, "task")


@pytest.mark.parametrize("worker", [None, "index", "vision"])
def test_no_progress_or_competing_workers_cannot_pass(worker, runtime, tmp_path, monkeypatch):
    statuses = iter(busy(i if worker else 1) for i in range(22))
    monkeypatch.setattr(latency, "status", lambda _: next(statuses))
    monkeypatch.setattr(latency, "_request", lambda _, model: ("id", 10))
    monkeypatch.setattr(latency, "time", SimpleNamespace(monotonic_ns=iter([10] * 21 + [20]).__next__))
    if worker:
        run = tmp_path / "run"
        run.mkdir()
        (run / "supervisor.log").write_text(f"materials-{worker} dispatch monotonic_ns=15\n", encoding="utf-8")
    with pytest.raises(ValueError, match=worker or "进展"):
        latency.crawl_latency(None, "http://localhost", "", runtime, tmp_path, "")


def test_idle_and_crawl_must_share_a_live_instance(runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(live, "_runtime", lambda *_: (tmp_path, runtime))
    for baseline in (None, {"runId": "old"}, {"runId": "run", "modelPid": 99}):
        with pytest.raises(ValueError, match="latency idle"):
            live.latency(None, "", tmp_path / "data/test/db", "", "crawl", baseline)
    with pytest.raises(ValueError, match="空闲"):
        latency._crawl_point(busy(), None)


def test_unfinished_dispatch_from_previous_run_is_ignored(tmp_path):
    for run in ("old", "current"):
        (tmp_path / run).mkdir()
    stamp = "materials-vision dispatch monotonic_ns=8\nmaterials-vision cancel monotonic_ns=9\n"
    (tmp_path / "old/supervisor.log").write_text(stamp, encoding="ascii")
    latency._check_quiet(tmp_path, "current", 10, 20)
    (tmp_path / "current/supervisor.log.1").write_text(stamp, encoding="ascii")
    with pytest.raises(ValueError, match="vision"):
        latency._check_quiet(tmp_path, "current", 10, 20)


def test_linux_peak_is_the_supervisors_own_high_water_mark(runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(latency, "Path", lambda _: tmp_path)
    (tmp_path / "10").mkdir()
    (tmp_path / "10/status").write_text("VmRSS: 4 kB\nVmHWM:\t100 kB\n", encoding="ascii")
    assert latency.supervisor_peak(runtime) == 102400


def test_deep_trace_requires_one_matching_stream_through_release(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "supervisor.log").write_text("".join(
        f"materials-vision {kind} monotonic_ns={stamp} purpose=verify wave=22 request=25 slot=7\n"
        for stamp, kind in [(1, "dispatch"), (2, "streaming"), (5, "cancel"), (1_000_005, "released")]
    ), encoding="ascii")
    events = latency._vision_events(tmp_path, "run")
    row = dict(purpose="verify", request=25, slot=7, accepted=True, streaming=True)
    active = dict(wave=22, width=1, requests=[row])
    assert latency._measure_wave(active, events, 3, 0, prefill=False)["slotReleaseMs"] == 1
    for purpose in ("understand", "ocr"):
        with pytest.raises(AssertionError):
            latency._measure_wave(dict(active, requests=[dict(row, purpose=purpose)]), events, 3, 0, prefill=False)
    for changed in (events[1:], [events[0], *events[2:]], [*events[:-1], events[-1]._replace(purpose="ocr")],
                    [events[0], events[1]._replace(stamp=4), *events[2:]]):
        with pytest.raises(AssertionError):
            latency._measure_wave(active, changed, 3, 0, prefill=False)


def test_wait_for_deep_purpose_reports_the_observed_work(monkeypatch):
    clock = iter((0, 1, 901))
    monkeypatch.setattr(latency, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda _: None))
    monkeypatch.setattr(latency, "status", lambda _: dict(visionStatus="processing",
                                                         visionProgress=dict(purpose="align", streaming=True)))
    with pytest.raises(TimeoutError, match="verify.*1 samples.*processing.*align.*True"):
        latency._vision_state(None, purposes=("verify",))


def test_single_lane_probe_rejects_an_active_baseline_or_concurrent_wave(monkeypatch, tmp_path):
    calls = iter(range(42))
    monkeypatch.setattr(latency, "_request", lambda *_: (str(next(calls)), 100))
    monkeypatch.setattr(latency, "status", lambda _: {"hybridStatus": "ready", "visionStatus": "paused"})
    monkeypatch.setattr(latency, "_vision_state", lambda _: {"width": 2})
    run = tmp_path / "run"
    run.mkdir()
    (run / "supervisor.log").write_text("materials-vision dispatch monotonic_ns=5\n")
    with pytest.raises(ValueError, match="vision"):
        latency.vision_preemption(None, "http://localhost", "", tmp_path, run_id="run")
    with pytest.raises(AssertionError, match="并发波次"):
        latency.vision_preemption(None, "http://localhost", "", tmp_path, run_id="new")


@pytest.mark.parametrize(("fault", "reason"), [
    ("", None), ("late", "超过 5 秒"), ("unreleased", "释放失败"), ("stale", "未观察到后台恢复"),
    ("repeated_base", "基线采样请求标识"), ("repeated_trial", "前台采样请求标识"),
])
def test_deep_preemption_requires_both_kinds_of_stream(monkeypatch, tmp_path, capsys, fault, reason):
    start = latency.time.monotonic_ns() + 30_000_000_000
    events, entries = [], {}
    requests = []
    state = {"purpose": "ocr", "cancelled": 0}

    def request(chat, model):
        assert model == "test-model"
        number = len(requests) - latency.TRIALS - 1
        requests.append(number)
        if number < 0:
            identifier = "warm" if fault == "repeated_base" else f"warm{number}"
            i = len(requests)
            entries[identifier] = (100 * i, 100 * i + 40, 2 * i, 2 * i + 1)
            return identifier, 100
        stamp = start + 6_000_000_000 * number
        entries[str(number)] = (stamp + 10_000_000, stamp + 140_000_000, 1, 2)
        # Both phases individually fit within five seconds, even in the failing case.
        release = 5_010_000_000 + int(fault == "late")
        events.extend(latency._VisionEvent(stamp + t, kind, state["purpose"], number + 1, number + 12, 7)
                      for t, kind in ((0, "dispatch"), (5_000_000, "streaming"), (110_000_000, "cancel"),
                                      (release, "released")))
        state["cancelled"] += 1
        return ("0" if fault == "repeated_trial" else str(number)), 101

    def observe(client, *, purposes):
        state["purpose"] = purposes[0]
        row = dict(request=state["cancelled"] + 12, purpose=purposes[0], slot=7, accepted=True, streaming=True)
        resumed = 0 if fault == "stale" else state["cancelled"]
        return dict(**state, width=1, wave=state["cancelled"] + 1, requests=[row], resumed=resumed)

    def status(_):
        return dict(hybridStatus="ready", visionStatus="paused",
                    visionProgress=dict(**state, active=0, unreleased=int(fault == "unreleased"),
                                        resumed=max(0, state["cancelled"] - 1)))

    monkeypatch.setattr(latency, "_request", request)
    monkeypatch.setattr(latency, "_vision_state", observe)
    monkeypatch.setattr(latency, "status", status)
    monkeypatch.setattr(latency, "_entries", lambda logs, *, run_id, unique: entries if run_id == "run" else {})
    monkeypatch.setattr(latency, "_vision_events", lambda logs, run_id: events if run_id == "run" else [])
    if reason:
        with pytest.raises(AssertionError, match=reason):
            latency.vision_preemption(None, "http://localhost", "", tmp_path,
                                      deep=True, model="test-model", run_id="run")
        observations = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert observations[-1]["outcome"] == "failed" and all("requestId" not in row for row in observations)
        if fault == "late":
            assert observations[-1]["entryToReleaseNs"] == 5_000_000_001
        if fault == "unreleased":
            assert observations[-1]["after"]["unreleased"] == 1
        return
    latency.vision_preemption(None, "http://localhost", "", tmp_path, deep=True, model="test-model", run_id="run")
    observations = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    result = observations[-1]
    assert result["event"] == "latencySummary"
    assert len(observations[20]["traces"]) == 20
    for phase in ("baseline", "preempting"):
        samples = [row for row in observations if row.get("phase") == phase]
        assert [item["trial"] for item in samples] == list(range(1, 21))
        assert all(item["model"] == "test-model" and item["outcome"] == "ok" for item in samples)
    assert result["purposes"][:2] == ["understand", "verify"]
    assert len(result["baseline"]) == len(result["preempting"]) == len(result["purposes"]) == 20
    assert result["incrementP95"] == 1 and result["resumed"] == 19
    assert result["cancel"] == [100] * 20 and result["slotRelease"] == [4900] * 20
    assert result["entryToRelease"] == [5000] * 20 and result["maxEntryToReleaseMs"] == 5000


def test_wave_markers_and_isolated_unique_scans(monkeypatch, tmp_path):
    from tests import knowledge_live
    from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments
    from vastarmorai_service_manager.materials_sync.vision_calibration import read_private_bytes

    width = tmp_path / "calibration-width"
    for n in (1, 7):
        knowledge_live._calibration_width(tmp_path, n)
        assert read_private_bytes(width, 3) == str(n).encode("ascii")
        if os.name == "nt":
            # Windows chmod controls the read-only attribute. Mode bits do not describe its ACL.
            assert not width.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY
        else:
            assert width.stat().st_mode & 0o777 == 0o600
    for n in (-1, 0, 8):
        with pytest.raises(ValueError):
            knowledge_live._calibration_width(tmp_path, n)
    assert width.read_bytes() == b"7" and list(tmp_path.iterdir()) == [width]
    with pytest.raises(FileNotFoundError):
        knowledge_live._wave_import(None, "", tmp_path / "stack/home/data/id/db", 4)
    calls = []
    monkeypatch.setattr(knowledge_live, "_isolated", lambda *_: None)
    monkeypatch.setattr(knowledge_live, "_upload", lambda *args: calls.append(args[1:]))
    monkeypatch.setattr(knowledge_live, "_status", lambda _: {"revision": "current"})
    ids = iter(("fa32db", "012abc"))
    monkeypatch.setattr(knowledge_live.secrets, "token_hex", lambda n: next(ids))
    for n in (0, 513):
        with pytest.raises(ValueError):
            knowledge_live._wave_import(None, "", tmp_path, n)
    for _ in range(2):
        assert knowledge_live._wave_import(None, "", tmp_path, 3)["submitted"] == 3
    assert calls[0][0] != calls[1][0] and len({b for _, _, files in calls for b in files.values()}) == 6
    for _, revision, files in calls:
        assert revision == "current"
        for name, data in files.items():
            part, = iter_fragments(name, data)
            assert part["image"] and not part["text"] and not part["records"]


def test_completed_durations_are_independent_by_request_and_run(tmp_path):
    for name in ("current", "old"):
        (tmp_path / name).mkdir()
    (tmp_path / "old/supervisor.log").write_text(
        "materials-vision streaming monotonic_ns=1 purpose=ocr\n"
        "materials-vision complete monotonic_ns=1000000000 purpose=ocr\n")
    (tmp_path / "current/supervisor.log.1").write_text(
        "materials-vision streaming monotonic_ns=1000000000 purpose=verify wave=9 request=1 slot=7\n"
        "materials-vision streaming monotonic_ns=3000000000 purpose=verify wave=9 request=2 slot=6\n")
    (tmp_path / "current/supervisor.log").write_text(
        "materials-vision complete monotonic_ns=5000000000 purpose=verify wave=9 request=2 slot=6\n"
        "materials-vision complete monotonic_ns=62000000000 purpose=verify wave=9 request=1 slot=7\n"
        "materials-vision streaming monotonic_ns=63000000000 purpose=understand\n"
        "materials-vision complete monotonic_ns=64000000000 purpose=understand\n")
    assert latency.stream_durations(tmp_path, "current") == {"verify": 61, "understand": 1}
    with pytest.raises(ValueError, match="后台槽位"):
        latency._check_quiet(tmp_path, "current", 6_000_000_000, 7_000_000_000)
    latency._check_quiet(tmp_path, "current", 65_000_000_000, 66_000_000_000)


def _active(wave, *, prefill=False, mixed=True):
    requests = [
        dict(slot=7, request=wave * 10, purpose="understand", accepted=True, streaming=True),
        dict(slot=6, request=wave * 10 + 1, purpose="verify" if mixed else "understand", accepted=True,
             streaming=not prefill),
    ]
    return dict(active=2, width=2, requests=requests, wave=wave, cancelled=wave - 1, resumed=wave - 1, unreleased=0)


def _trace(progress, start):
    events = []
    for i, row in enumerate(progress["requests"]):
        for delta, kind in ((1, "dispatch"), (2, "prefill"), (3, "streaming"), (20, "cancel"), (140, "released")):
            if kind == "streaming" and not row["streaming"]:
                continue
            offset = delta + (3 if delta <= 3 else 1) * i
            events.append(latency._VisionEvent(start + offset * 1_000_000, kind, row["purpose"],
                                               progress["wave"], row["request"], row["slot"]))
    return sorted(events)


def test_wave_waits_for_overlapping_accepted_streams_and_missing_purpose(monkeypatch):
    active = _active(15)
    prefill = _active(12, prefill=True)
    assert latency._overlap(prefill, 2, True, set())
    assert not latency._overlap(active, 2, True, set())
    assert not latency._overlap(active, 1, False, set())
    incomplete = _active(13)
    incomplete["requests"][1]["accepted"] = False
    values = iter([_active(9), dict(active, active=1), prefill, incomplete, _active(14, mixed=False), active])
    monkeypatch.setattr(latency, "status", lambda _: {"visionStatus": "processing", "visionProgress": next(values)})
    monkeypatch.setattr(latency, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None))
    assert latency._next_wave(None, 2, 9, False, {"verify"}) == active
    for field in ("slot", "request"):
        other = _active(1)
        other["requests"][1][field] = other["requests"][0][field]
        with pytest.raises(AssertionError):
            latency._overlap(other, 2, False, set())


def test_warmup_does_not_interrupt_unconfirmed_slot(monkeypatch):
    active = _active(3)
    unconfirmed = _active(2, prefill=True)
    unconfirmed["requests"][1]["accepted"] = False
    values = iter([dict(active, active=1), unconfirmed, _active(2, prefill=True), active])
    monkeypatch.setattr(latency, "status", lambda _: {"visionStatus": "processing", "visionProgress": next(values),
                                                     "running": False, "hybridStatus": "disabled"})
    monkeypatch.setattr(latency, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None))
    assert latency._warmup_ready(None) == active


def test_wave_trace_requires_every_slot_at_gateway_entry():
    active = _active(9)
    events = _trace(active, 0)
    entered = 10_000_000
    report = latency._measure_wave(active, events, entered, 0, prefill=False)
    assert report["lastSlot"] == 6 and report["slotReleaseMs"] == 120
    assert report["cancelMs"] == 11 and report["entryToReleaseMs"] == 131
    for changes in ({"slot": 7}, {"purpose": "understand"}, {"kind": "unreleased"}, {"wave": 10}, {"request": 90}):
        with pytest.raises(AssertionError):
            latency._measure_wave(active, [*events[:-1], events[-1]._replace(**changes)], entered, 0, prefill=False)
    for first, last in ((2_000_000, 0), (entered, 1_000_000), (20_000_000, 0)):
        with pytest.raises(AssertionError):
            latency._measure_wave(active, events, first, last, prefill=False)
    with pytest.raises(AssertionError):
        latency._measure_wave(_active(9, prefill=True), events, entered, 0, prefill=True)
    simultaneous = sorted(e._replace(stamp=2_500_000) if e.slot == 6 and e.kind == "dispatch" else e for e in events)
    with pytest.raises(AssertionError, match="上一槽"):
        latency._measure_wave(active, simultaneous, entered, 0, prefill=False)


@pytest.mark.parametrize("purpose", [None, "align"])
@pytest.mark.parametrize(("prefill", "extra"), [(True, 301), (False, 300), (False, 301)])
def test_fixed_wave_measures_real_log_overlap_and_separate_prefill(runtime, tmp_path, monkeypatch, capsys,
                                                                  prefill, extra, purpose):
    from tests import knowledge_live
    from tests.vision_calibrate import Calibration

    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setattr(knowledge_live, "_model", lambda *args, **kwargs: {"workerPid": 21})
    monkeypatch.setattr(latency.processes, "identity", lambda pid: {"pid": pid})
    start = latency.time.monotonic_ns() + 30_000_000_000
    initial = 1 if prefill else 21
    rounds = 1 if prefill else 20
    calls, wave, paused = 0, 0, False

    def sample(number):
        active = _active(number, prefill=prefill, mixed=number == rounds)
        if purpose:
            for lane in active["requests"]:
                lane.update(purpose=purpose, stage="verify", effort="high", generation=3, calibration="a" * 64)
        return active

    def observe(_):
        nonlocal paused
        phase, progress = "waiting", {"active": 0, "unreleased": 0}
        if paused or wave == rounds:
            phase, progress, paused = "paused", dict(progress, cancelled=wave), False
        elif calls >= initial and (not prefill or waiting.pop()):
            phase = "processing"
            progress = sample(wave + 1)
        return {"running": False, "hybridStatus": "disabled", "visionStatus": phase, "visionProgress": progress}

    waiting = [True, False]

    def request(_, model):
        nonlocal calls, wave, paused
        assert model == "Qwen4-35B-A3B"
        calls += 1
        if calls <= initial:
            with (run / "gateway.log").open("a") as source:
                record = dict(event="http_request", route="llama_completion", requestId=str(calls), status=200,
                              outcome="complete", activityStartNs=calls * 100, activityEndNs=calls * 100 + 40,
                              activityStartSequence=2 * calls, activityEndSequence=2 * calls + 1)
                source.write(json.dumps(record, separators=(",", ":")) + "\n")
            return str(calls), 100
        wave += 1
        paused = True
        time_ns = start + wave * 1_000_000_000
        active = sample(wave)
        with (run / "supervisor.log").open("a") as source:
            for stamp, kind, purpose, w, request_id, slot in _trace(active, time_ns):
                source.write(f"materials-vision {kind} monotonic_ns={stamp} purpose={purpose} "
                             f"wave={w} request={request_id} slot={slot}\n")
        with (run / "gateway.log").open("a") as source:
            record = {"event": "http_request", "route": "llama_completion", "requestId": str(calls),
                      "activityStartNs": time_ns + 10_000_000, "activityEndNs": time_ns + 40_000_000,
                      "activityStartSequence": 2 * wave, "activityEndSequence": 2 * wave + 1}
            source.write(json.dumps(record, separators=(",", ":")) + "\n")
        return str(calls), 100 + extra

    monkeypatch.setattr(latency, "_request", request)
    monkeypatch.setattr(latency, "status", observe)

    def run_probe():
        return latency.wave_preemption(None, "http://localhost", "", runtime, tmp_path, 2, prefill=prefill,
                                       purpose=purpose, model="Qwen4-35B-A3B")

    if not prefill and extra > 300:
        with pytest.raises(AssertionError, match="抢占验收"):
            run_probe()
        return
    result = run_probe()
    if purpose:
        Calibration(None).record(2, prefill, result)
        assert result["purposes"] == [purpose] and result["purposesByWave"] == [[purpose] * 2] * rounds
        assert result["calibrationByWave"] == [["a" * 64] * 2] * rounds
    else:
        with pytest.raises(ValueError):
            Calibration(None).record(2, prefill, result)
        assert result["purposes"] == ["understand", "verify"]
        assert result["purposesByWave"] == [["understand"] * 2] * (rounds - 1) + [["understand", "verify"]]
    assert calls == initial + rounds
    assert result["waves"] == list(range(1, rounds + 1)) and result["lastSlots"] == [6] * rounds
    assert result["preempting"] == [100 + extra] * rounds and result["maxEntryToReleaseMs"] == 131
    assert result["resumed"] == rounds - 1 and result["unreleased"] == 0
    output = capsys.readouterr().out
    assert "requestId" not in output and "a" * 64 not in output
    lines = [json.loads(r) for r in output.splitlines() if '"lanes"' in r]
    assert len(lines) == rounds and all(len(line["lanes"]) == 2 for line in lines)
    if prefill:
        assert not result["baseline"] and "incrementP95" not in result
    else:
        assert len(result["baseline"]) == 20 and result["incrementP95"] == 300


def _early_trials(monkeypatch, tmp_path, deltas, *, total=5_000_000_000, fault=""):
    """One real log pair per simulated foreground request, with no private stream content."""
    run = tmp_path / "trial"
    run.mkdir()
    attempts, now = [], [0.0]
    statuses = []
    for i, delta in enumerate(deltas):
        wave = 2**54 + (i + 1) * 8_000_000_000  # A float timestamp would lose the one-nanosecond boundaries.
        row = dict(request=wave + 1, slot=7, purpose="verify", accepted=True, streaming=False)
        active = dict(wave=wave, width=1, active=1, requests=[row], resumed=i + 1, cancelled=i, unreleased=0)
        final = dict(active, active=0, requests=[], cancelled=i + 1)
        if fault == "stale" and i:
            active["resumed"] -= 1
        if fault == "duplicate":
            final["cancelled"] += 1
        if fault == "unreleased":
            final["unreleased"] = 1
        statuses.extend([dict(visionStatus="processing", visionProgress=active),
                         dict(visionStatus="paused", visionProgress=final)])
    states = iter(statuses)

    def request(_, model):
        assert model == "sample"
        delta = deltas[len(attempts)]
        p = statuses[len(attempts) * 2]["visionProgress"]
        wave, row = p["wave"], p["requests"][0]
        attempts.append(wave)
        request_id = f"redact-foreground-id-{wave}"
        entered = wave + 50
        markers = [("dispatch", wave + 2), ("prefill", wave + 3)]
        if fault == "missing-prefill":
            markers.pop()
        if delta is not None:
            markers.append(("streaming", entered + delta))
        markers.extend([("cancel", entered + 20), ("released", entered + total)])
        if fault == "duplicate-release":
            markers.append(markers[-1])
        if fault == "missing-release":
            markers.pop()
        with (run / "supervisor.log").open("a") as stream:
            for kind, stamp in markers:
                slot = 5 if fault == "slot" and kind == "released" else row["slot"]
                stream.write(f"materials-vision {kind} monotonic_ns={stamp} purpose=verify wave={wave} "
                             f"request={row['request']} slot={slot}\n")
        with (run / "gateway.log").open("a") as stream:
            record = dict(event="http_request", route="llama_completion", requestId=request_id,
                          activityStartNs=entered, activityEndNs=entered + 100,
                          activityStartSequence=1, activityEndSequence=1 if fault == "gateway" else 2)
            if fault == "rounded":
                record["activityStartNs"] = float(entered)
            stream.write((json.dumps(record, separators=(",", ":")) + "\n") * (2 if fault == "double-entry" else 1))
        return request_id, 82

    def observe(_):
        if fault == "deadline" and attempts:
            now[0] += latency._WAVE_WAIT / 2
        if fault == "missing-release" and attempts:
            now[0] += 7
        return next(states)

    monkeypatch.setattr(latency, "_request", request)
    monkeypatch.setattr(latency, "status", observe)
    monkeypatch.setattr(latency, "time", SimpleNamespace(monotonic=lambda: now[0], monotonic_ns=lambda: int(now[0] * 1e9),
                                                         sleep=lambda _: None))
    latency._early_preemption(None, None, "sample", tmp_path, "trial", 14, dict(cancelled=0, resumed=0))


def _early_reports(capsys):
    output = capsys.readouterr().out
    assert "redact-foreground-id" not in output
    return [json.loads(line) for line in output.splitlines()]


def test_confirmed_early_trial_is_separate_and_retains_each_missed_window(monkeypatch, tmp_path, capsys):
    _early_trials(monkeypatch, tmp_path, [-1, 0, 1])
    rows = _early_reports(capsys)
    assert [r["outcome"] for r in rows] == ["missedWindow", "missedWindow", "prefill"]
    assert [r["attempt"] for r in rows] == [1, 2, 3]
    assert [r["lanes"][0]["stage"] for r in rows] == ["streaming", "streaming", "prefill"]
    for i, report in enumerate(rows):
        assert report["trial"] == "prefill" and report["accepted"] and not report["streaming"]
        assert report["entryToReleaseNs"] == 5_000_000_000 and report["entryToReleaseMs"] == 5000
        assert report["lanes"][0]["cancelNs"] - report["enteredNs"] == 20
        assert report["resumed"] == report["after"]["cancelled"] == i + 1
        if i:
            assert rows[i - 1]["releasedNs"] < report["wave"]


def test_prefill_with_no_delta_at_cancellation(monkeypatch, tmp_path, capsys):
    _early_trials(monkeypatch, tmp_path, [None])
    report, = _early_reports(capsys)
    assert report["outcome"] == "prefill" and report["lanes"][0]["streamingNs"] is None


@pytest.mark.parametrize("delta", [None, -1, 0])
def test_prefill_timeout_is_fatal_even_at_a_missed_window(monkeypatch, tmp_path, capsys, delta):
    with pytest.raises(AssertionError, match="超过 5 秒"):
        _early_trials(monkeypatch, tmp_path, [delta], total=5_000_000_001)
    report, = _early_reports(capsys)
    assert report["outcome"] == "failed" and report["entryToReleaseNs"] == 5_000_000_001
    assert report["releasedNs"] - report["enteredNs"] == 5_000_000_001


@pytest.mark.parametrize(("fault", "reason"), [
    ("slot", "槽位"), ("duplicate", "多波取消"), ("unreleased", "释放失败"),
    ("missing-prefill", "预填事件"), ("duplicate-release", "取消与释放"), ("gateway", "时序无效"),
    ("double-entry", "重复入口"), ("rounded", "整数"),
])
def test_prefill_requires_intact_evidence_before_any_retry(monkeypatch, tmp_path, capsys, fault, reason):
    with pytest.raises(AssertionError, match=reason):
        _early_trials(monkeypatch, tmp_path, [-1], fault=fault)
    report, = _early_reports(capsys)
    assert report["outcome"] == "failed"


def test_missing_release_times_out_without_retry(monkeypatch, tmp_path, capsys):
    with pytest.raises(TimeoutError, match="未确认波次"):
        _early_trials(monkeypatch, tmp_path, [-1], fault="missing-release")
    report, = _early_reports(capsys)
    assert report["outcome"] == "failed" and report["events"][-1][1] == "cancel"


def test_early_probe_caps_attempts(monkeypatch, tmp_path, capsys):
    with pytest.raises(AssertionError, match="未命中预填"):
        _early_trials(monkeypatch, tmp_path, [0] * 3)
    assert [r["outcome"] for r in _early_reports(capsys)] == ["missedWindow"] * 3


@pytest.mark.parametrize(("fault", "failure", "reason"), [
    ("deadline", TimeoutError, "总时限"), ("stale", AssertionError, "未确认上一波取消后恢复"),
])
def test_early_probe_requires_recovery_inside_the_original_deadline(monkeypatch, tmp_path, capsys,
                                                                    fault, failure, reason):
    with pytest.raises(failure, match=reason):
        _early_trials(monkeypatch, tmp_path, [-1, None], fault=fault)
    first, second = _early_reports(capsys)
    assert first["outcome"] == "missedWindow" and second["outcome"] == "failed"
    assert "firstTokenMs" not in second


@pytest.mark.parametrize("tail", ("complete", "after", "duplicate", "missing", "broken"))
def test_http_tail_is_drained_without_changing_visible_token_time(tail, capsys, monkeypatch):
    now, reads = [100], []
    monkeypatch.setattr(latency, "time", SimpleNamespace(monotonic_ns=lambda: now[0] * 1_000_000))

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            now[0] += 15
            yield b'data: {"choices":[{"delta":{"reasoning_content":"private-thought"}}]}\n\n'
            now[0] += 40
            yield (b'data: {"choices":[{"delta":{"content":"private-answer"}}],'
                   b'"timings":{"prompt_n":9,"predicted_n":17,"draft_n":0,"prompt_ms":"private",'
                   b'"draft_n_accepted":-1,"cache_n":true,"private":881}}\n\n')
            now[0] += 20
            if tail != "missing":
                yield b"data: [DONE]\n\n"
            reads.append("tail")
            now[0] += 100
            if tail == "broken":
                raise httpx.ReadError("private-transport")
            if tail == "duplicate":
                yield b"data: [DONE]\n\n"
            elif tail == "after":
                yield b'data: {"choices":[]}\n\n'
            else:
                yield b": keepalive\n\n"

    def respond(request):
        assert request.headers["Authorization"] == "Bearer private-header"
        assert json.loads(request.content)["max_tokens"] == latency.ANSWER_BUDGET > 128
        return httpx.Response(200, stream=Body(), headers={"x-request-id": "private-id"})

    def request(chat):
        with latency._sample("Qwen3.8-27B", "run", "deep", "baseline", 1) as row:
            return latency._timed(chat, "Qwen3.8-27B", row, set())

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(respond),
                      headers={"Authorization": "Bearer private-header"}) as chat:
        if tail == "complete":
            assert request(chat) == ("private-id", 55)
        else:
            with pytest.raises(httpx.ReadError if tail == "broken" else AssertionError):
                request(chat)
    assert reads == ["tail"]
    output = capsys.readouterr().out
    assert "private" not in output and latency.SHORT_PROMPT not in output and "localhost" not in output
    record = json.loads(output)
    assert record["sawReasoning"] and not record["budgetExhausted"]
    assert record["firstReasoningMs"] == 15 and record["reasoningChars"] == len("private-thought")
    assert record["timings"] == {"prompt_n": 9, "predicted_n": 17, "draft_n": 0}
    assert record["answerBudget"] == latency.ANSWER_BUDGET
    assert record["firstTokenMs"] == 55 and record["firstTokenNs"] - record["startedNs"] == 55_000_000
    assert record["outcome"] == ("ok" if tail == "complete" else "failed")
    assert record["sawDone"] == (tail != "missing")
    if tail == "complete":
        assert record["drainedNs"] - record["doneNs"] == 100_000_000
    assert latency._OBSERVATION.get() is None


@pytest.mark.parametrize("size, rank", [(20, 19), (21, 20), (39, 38), (40, 38), (100, 95)])
def test_nearest_rank_requires_full_arms_and_keeps_one_nanosecond(size, rank, monkeypatch):
    monkeypatch.setattr(latency, "TRIALS", size)
    baseline = list(range(size, 0, -1))
    trial = [x + 300.000001 for x in baseline]
    assert latency._scores(baseline, trial) == dict(
        baselineP95=rank, preemptingP95=rank + 300.000001, incrementP95=300.000001)
    with pytest.raises(ValueError, match="全部"):
        latency._scores(baseline, trial[:-1])


def test_shortened_plan_and_invalid_timings_fail_closed(monkeypatch):
    monkeypatch.setattr(latency, "TRIALS", 19)
    with pytest.raises(ValueError, match="20"):
        latency._baseline(None, "demo", "run", "deep", set())
    for bad in (0, -1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="有效样本"):
            latency._p95([1] * 19 + [bad])


@pytest.mark.parametrize("fault", ("", "missing", "wrong_run", "duplicate", "disconnected", "sequence", "time"))
def test_baseline_cross_checks_gateway_logs_without_printing_ids(fault, tmp_path, capsys, monkeypatch):
    folder = tmp_path / "run"
    folder.mkdir()
    (tmp_path / "previous").mkdir()
    clock = iter((0, 5))
    monkeypatch.setattr(latency, "time", SimpleNamespace(monotonic=clock.__next__, monotonic_ns=lambda: 10))
    calls = []

    def request(chat, model):
        i = len(calls) + 1
        name = f"private-id-{i}"
        calls.append(name)
        entry = dict(event="http_request", route="llama_completion", status=200, outcome="complete", requestId=name,
                     activityStartNs=100 * i, activityEndNs=100 * i + 50, activityStartSequence=2 * i,
                     activityEndSequence=2 * i + 1)
        target = folder
        repeat = 1
        if i == 15:
            if fault == "sequence":
                entry["activityStartSequence"] = 1
            elif fault == "time":
                entry["activityEndNs"] = 10
            elif fault == "wrong_run":
                target = tmp_path / "previous"
            elif fault == "disconnected":
                entry["outcome"] = "client_disconnected"
            elif fault == "missing":
                repeat = 0
            elif fault == "duplicate":
                repeat = 2
        with (target / ("gateway.log.1" if i < 10 else "gateway.log")).open("a") as stream:
            stream.write(("prefix " + json.dumps(entry, separators=(",", ":")) + "\n") * repeat)
        return name, 10 + i

    monkeypatch.setattr(latency, "_request", request)

    def measure():
        return latency._baseline(None, "model", "run", "deep", set(), logs=tmp_path)

    if fault:
        with pytest.raises(AssertionError):
            measure()
    else:
        assert measure() == list(range(11, 31))
    output = capsys.readouterr().out
    assert "private" not in output and str(tmp_path) not in output
    rows = [json.loads(line) for line in output.splitlines()]
    assert len(rows) == 21 and all(r["outcome"] == "ok" for r in rows[:-1])
    assert rows[-1]["event"] == "gatewayBaseline"
    assert rows[-1]["outcome"] == ("failed" if fault else "ok")


def test_private_lane_bindings_are_never_written_even_during_failure(capsys):
    active = _active(1)
    for row in active["requests"]:
        row.update(stage=row["purpose"], generation=8, effort="high", input="private-prompt",
                   execution="private-execution", position="/private/location", calibration="a" * 64)
    with pytest.raises(RuntimeError):
        with latency._sample("Muse-Glimmer-1.5-30B", "run", "wave", "preempting", 1) as observation:
            latency._capture_wave(observation, active)
            observation.update(latency._measure_wave(active, _trace(active, 0), 10_000_000, 0, prefill=False))
            raise RuntimeError("private-reason")
    output = capsys.readouterr().out
    assert "private" not in output and "a" * 64 not in output
    row = json.loads(output)
    assert row["outcome"] == "failed" and row["model"] == "Muse-Glimmer-1.5-30B"
    assert row["observedLanes"][0]["effort"] == "high"
    assert row["lanes"][0]["reasoningStage"] == "understand" and row["lanes"][1]["generation"] == 8
