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
    assert result == {"passed": "crawl"}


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
    for n in (1, 7, 8, 16, 65536):
        knowledge_live._calibration_width(tmp_path, n)
        assert read_private_bytes(width, 7) == str(n).encode("ascii")
        if os.name == "nt":
            # Windows chmod controls the read-only attribute. Mode bits do not describe its ACL.
            assert not width.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY
        else:
            assert width.stat().st_mode & 0o777 == 0o600
    for n in (-1, 0, 65537):
        with pytest.raises(ValueError):
            knowledge_live._calibration_width(tmp_path, n)
    assert width.read_bytes() == b"65536" and list(tmp_path.iterdir()) == [width]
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


@pytest.mark.parametrize("early", [False, True])
def test_text_can_follow_confirmed_prefill_and_early_arrival_preserves_all_work(tmp_path, early):
    run = tmp_path / "run"
    run.mkdir()
    active = _active(7, prefill=early, mixed=False)
    first, last = active["requests"]
    first.update(channel="text", acceptedNs=3, submitted=True)
    last.update(channel="text", acceptedNs=0 if early else 6, submitted=True, accepted=not early)
    mode = "early" if early else False
    assert latency._overlap(active, 2, mode, set())
    if early:
        assert not latency._overlap(active, 2, True, set())
        last["submitted"] = False
        assert not latency._overlap(active, 2, mode, set())
        last["submitted"] = True
    times = [[(1, "dispatch"), (2, "prefill"), (8, "streaming")],
             [(4, "dispatch"), (11 if early else 5, "prefill"), (13 if early else 7, "streaming")]]
    with (run / "supervisor.log").open("w") as log:
        for i, events in enumerate(times):
            confirmed = 3 if i == 0 else 12 if early else 6
            for stamp, kind in [*events, (30, "complete")]:
                log.write(f"materials-vision {kind} monotonic_ns={stamp} purpose=understand wave=7 "
                          f"request={70 + i} slot={7 - i} elapsedMs=0.42 channel=text "
                          f"acceptedNs={confirmed if stamp >= confirmed else 0} pressureNs={10 if stamp >= 20 else 0}\n")
    trace = latency._vision_events(tmp_path, "run")

    def check(events):
        return latency._measure_wave(active, events, 10, 0, prefill=mode, shared=True)

    result = check(trace)
    a, b = result["lanes"]
    assert a["acceptedNs"] < b["dispatchedNs"] < a["streamingNs"]
    if early:
        assert not b["acceptedAtSample"] and b["submitted"]
        assert result["enteredNs"] < b["acceptedNs"] < b["completedNs"]
        for delay in (2_500_000_000, 5_000_000_000):
            slow = check([e._replace(stamp=e.stamp + delay, accepted_ns=e.accepted_ns + delay)
                          if e.slot == 6 and e.accepted_ns else e for e in trace])
            assert slow["lanes"][-1]["completedNs"] == 30 + delay
        with pytest.raises(AssertionError, match="前台到达后确权"):
            check([e._replace(stamp=9) if e.slot == 6 and e.kind == "prefill" else
                   e._replace(accepted_ns=10) if e.slot == 6 and e.accepted_ns else e for e in trace])
    with pytest.raises(AssertionError, match="自然完成"):
        check([e._replace(kind="cancel") if e.kind == "complete" else e for e in trace])
    first.update(channel="visual")
    with pytest.raises(AssertionError, match="上一槽未开始输出"):
        check([e._replace(channel="visual") if e.slot == 7 else e for e in trace])


def _pressure_trace(active, start, *, duration=10_000_000_000):
    for event in _trace(active, start):
        if event.kind == "released":
            continue
        if event.kind == "cancel":
            event = event._replace(kind="complete", stamp=start + duration + event.request)
        if event.kind == "streaming":
            event = event._replace(accepted_ns=event.stamp)
        yield event


def _handoffs(events):
    rows = []
    for event in events:
        if event.kind == "dispatch":
            for delay, kind in enumerate(("authorized", "submitted", "outbound"), 1):
                rows.append(event._replace(kind=kind, stamp=event.stamp + delay))
        elif event.kind == "complete":
            rows.append(event._replace(kind="delivered", stamp=event.stamp + 10))
    return sorted(rows)


def test_outbound_and_delivery_are_separate_from_default_stream_events(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "supervisor.log.1").write_text(
        "materials-vision selection monotonic_ns=0 purpose=understand candidates=4\n"
        "materials-vision dispatch monotonic_ns=1 purpose=understand wave=1 request=2 slot=7\n"
        "materials-vision authorized monotonic_ns=2 purpose=understand wave=1 request=2 slot=7\n"
        "materials-vision submitted monotonic_ns=3 purpose=understand wave=1 request=2 slot=7\n"
        "materials-vision outbound model=model purpose=understand reasoning=low monotonic_ns=4 "
        "wave=1 request=2 slot=7 field=present stage=understand generation=1 input=private\n")
    (run / "supervisor.log").write_text(
        "materials-vision complete monotonic_ns=6 purpose=understand wave=1 request=2 slot=7\n"
        "materials-vision returned monotonic_ns=8 purpose=understand wave=1 request=2 slot=7\n"
        "materials-vision delivered monotonic_ns=7 purpose=understand wave=1 request=2 slot=7\n")
    assert [e.kind for e in latency._vision_events(tmp_path, "run")] == ["dispatch", "complete"]
    assert latency._vision_handoffs(tmp_path, "run") == [
        latency._VisionEvent(2, "authorized", "understand", 1, 2, 7),
        latency._VisionEvent(3, "submitted", "understand", 1, 2, 7),
        latency._VisionEvent(4, "outbound", "understand", 1, 2, 7),
        latency._VisionEvent(7, "delivered", "understand", 1, 2, 7)]
    assert latency._vision_handoffs(tmp_path, "wrong") == []


def _foreground(start, count):
    tail = max(0, count - 8) * 7_500_000
    return [dict(startNs=start + 30_000_000 + i, endNs=start + 90_000_000 + tail + i, demand=i,
                 mainForwardNs=start + 31_000_000 + i, firstTokenNs=start + 84_000_000 + tail,
                 mainPinned=i <= 2, mainNativeQueue=i > 2, gatewayWaitMs=1)
            for i in range(1, count + 1)]


def _native(start, count, *, worker=21):
    def task(slot, number, begin, end):
        return dict(pid=worker, port=19000, slot=slot, task=number, start=begin * 1000, end=end * 1000,
                    startNs=start + begin * 1_000_000, endNs=start + end * 1_000_000)

    return [task(7 - i, i + 1, 1 + 3 * i, 9999) for i in range(6)] + [
        task(i % 2, i + 7, 33 + 15 * (i // 2), 47 + 15 * (i // 2)) for i in range(count)
    ]


@pytest.mark.parametrize("foreground,limit,extra", [(1, 6, 25), (2, 6, 25), (3, 5, 25), (6, 2, 300),
                                                   (7, 1, 301), (None, 0, 449)])
def test_shared_worker_runs_paired_twenty_round_trials(runtime, tmp_path, monkeypatch, foreground, limit, extra):
    from tests import knowledge_live, slot_live

    idle = dict(active=0, unreleased=0)
    progress, events, calls, native = idle, [], [], []
    start = latency.time.monotonic_ns() + 60_000_000_000
    monkeypatch.setattr(knowledge_live, "_model", lambda *a, **kw: {
        "workerPid": 21, "workerStarted": 12.5, "workerPort": 19000, "slots": 8})
    monkeypatch.setattr(latency.processes, "identity", lambda pid: {"pid": pid, "createTime": 12.5})
    monkeypatch.setattr(slot_live, "native_intervals", lambda *_: native)
    monkeypatch.setattr(slot_live, "_clock_offset", lambda: 0)
    monkeypatch.setattr(latency, "_request", lambda *_: ("warmup", 100))
    monkeypatch.setattr(latency, "status", lambda _: dict(running=False, hybridStatus="disabled",
                                                          visionStatus="waiting", visionProgress=progress))
    monkeypatch.setattr(latency, "_vision_events", lambda *_: events)
    monkeypatch.setattr(latency, "_vision_handoffs", lambda *_: _handoffs(events))

    def wave(client, width, last, prefill, required, *, purpose):
        nonlocal progress
        assert width == 6 and not prefill and purpose == "understand"
        rows = [dict(slot=7 - i, request=i + 1, purpose=purpose, stage=purpose, effort="high", generation=3,
                     execution="a" * 64, calibration="c" * 64 if foreground is None else "",
                     accepted=True, streaming=True) for i in range(6)]
        progress = dict(wave=last + 1, requests=rows, resumed=0, unreleased=0, width=6)
        return progress

    def burst(chat, model, observation, seen, logs, run, count):
        nonlocal progress
        assert count == (foreground or 8)
        calls.append(count)
        observation["firstTokenMs"] = 100 if len(calls) <= 20 else 100 + extra
        now = start + len(calls) * 15_000_000_000
        if len(calls) > 20:
            events[:] = _pressure_trace(progress, now)
            native[:] = _native(now, count, worker=runtime["processes"]["llama"]["pid"])
            progress = dict(progress, requests=[])
        return _foreground(now, count)

    monkeypatch.setattr(latency, "_burst", burst)
    monkeypatch.setattr(latency, "_next_wave", wave)
    report = latency.wave_preemption(None, "http://localhost", "", runtime, tmp_path, 6,
                                     foreground=foreground, purpose="understand")
    if foreground is None:
        from tests.vision_calibrate import Calibration
        Calibration(None).record(6, False, report)
    assert len(calls) == 40 and len(report["baseline"]) == len(report["samples"]) == 20
    assert report["incrementP95"] == extra and report["resumed"] == 0
    assert report["workerStarted"] == 12.5 and report["generation"] == 3
    assert report["retained"] == report["completed"] == [6] * 20
    assert report["backgroundLimit"] == [limit] * 20
    assert report["queued"] == [max(0, (foreground or 8) - 2)] * 20
    assert all(s["retained"] == 6 and s["excessDispatches"] == 0 for s in report["samples"])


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
            for stamp, kind, purpose, w, request_id, slot, *_ in _trace(active, time_ns):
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

    result = latency.wave_preemption(None, "http://localhost", "", runtime, tmp_path, 2, prefill=prefill,
                                     purpose=purpose, model="Qwen4-35B-A3B")
    if purpose:
        with pytest.raises(ValueError):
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
    assert result["waveToRelease"] == [131] * rounds and result["maxWaveToReleaseMs"] == 131
    assert result["resumed"] == rounds - 1 and result["unreleased"] == 0
    output = capsys.readouterr().out
    assert "requestId" not in output and "a" * 64 not in output
    lines = [json.loads(r) for r in output.splitlines() if '"lanes"' in r]
    assert len(lines) == rounds and all(len(line["lanes"]) == 2 for line in lines)
    if prefill:
        assert not result["baseline"] and "incrementP95" not in result
    else:
        assert len(result["baseline"]) == 20 and result["incrementP95"] == extra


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


@pytest.mark.parametrize("foreground,limit", [(2, 6), (3, 5), (5, 3), (6, 2), (7, 1), (8, 0), (16, 0)])
@pytest.mark.parametrize("mode", [False, True, "early"])
def test_shared_wave_finishes_without_cancellation(monkeypatch, foreground, limit, mode):
    from tests import slot_live

    rows = [dict(slot=7 - i, request=i + 1, purpose="understand", accepted=True, streaming=True) for i in range(6)]
    active = dict(wave=20, width=6, requests=rows)
    events = list(_pressure_trace(active, 0))
    if mode:
        for i, lane in enumerate(rows[:-1]):
            lane["acceptedNs"] = (3 + 3 * i) * 1_000_000
        rows[-1].update(streaming=False, submitted=True, accepted=mode != "early")
        events = sorted(e._replace(stamp=45_000_000, accepted_ns=41_000_000 if mode == "early" else 17_500_000)
                        if e.request == 6 and e.kind == "streaming" else e for e in events)
    monkeypatch.setattr(latency, "status", lambda *_: {"visionProgress": dict(unreleased=0)})
    monkeypatch.setattr(latency, "_vision_events", lambda *_: events)
    monkeypatch.setattr(latency, "_vision_handoffs", lambda *_: _handoffs(events))
    monkeypatch.setattr(slot_live, "native_intervals", lambda *_: _native(0, foreground))
    monkeypatch.setattr(slot_live, "_clock_offset", lambda: 0)
    traces = _foreground(0, foreground)

    def measure():
        return latency._pressure_release(None, None, "run", active, traces, 0,
                                         prefill=mode, slots=8, router_pid=21, worker_port=19000, offset=0)

    result = measure()
    assert result["retained"] == result["completed"] == 6 and result["backgroundLimit"] == limit
    assert result["queued"] == foreground - 2 and result["excessDispatches"] == 0
    assert result["completedNs"] > 5_000_000_000 and "releasedNs" not in result
    assert all(r["retained"] and r["completedNs"] > result["enteredNs"] for r in result["lanes"])
    expected = 2 + sum(15 * (i // 2) for i in range(foreground)) / foreground
    assert result["nativeAdmissionLowerMs"] < expected <= result["nativeAdmissionMs"]
    assert [t["limit"] for t in result["tiers"]] == list(range(6, limit - 1, -1))
    assert not any("cancelNs" in lane for lane in result["lanes"])
    events.append(events[-1]._replace(kind="cancel"))
    with pytest.raises(AssertionError, match="被取消"):
        measure()
    events.pop()
    if foreground > 2:
        traces[0].update(mainPinned=False, mainNativeQueue=True)
        traces[-1].update(mainPinned=True, mainNativeQueue=False)
        with pytest.raises(AssertionError, match="优先使用"):
            measure()
        traces[0].update(mainPinned=True, mainNativeQueue=False)
        traces[-1].update(mainPinned=False, mainNativeQueue=True)
    traces[-1]["mainNativeQueue"] = not traces[-1]["mainNativeQueue"]
    with pytest.raises(AssertionError, match="排队"):
        measure()


def test_background_replenishment_cannot_exceed_live_demand_limit():
    traces = _foreground(0, 6)
    events = [latency._VisionEvent(100 + i, "authorized", "understand", 1, i, i) for i in range(6)]
    for i in (3, 6):
        other = latency._VisionEvent(traces[i - 1]["startNs"], "authorized", "understand", 2, 8, 0)
        reservation = other._replace(kind="dispatch", stamp=traces[0]["startNs"] - 1)
        latency._dispatch_limits([*events, reservation, other._replace(kind="dispatch")], traces, 8)
        with pytest.raises(AssertionError, match="超额"):
            latency._dispatch_limits([*events, reservation, other], traces, 8)
    # Three active requests allow a fifth lane only when none are waiting.
    done = [e._replace(kind="complete", stamp=e.stamp + 100) for e in events[:2]]
    with pytest.raises(AssertionError, match="排队"):
        latency._dispatch_limits([*events, *done, other], traces[:3], 8)
    traces[2].update(mainNativeQueue=False, mainPinned=True)
    latency._dispatch_limits([*events, *done, other], traces[:3], 8)
    with pytest.raises(AssertionError, match="超额"):
        latency._dispatch_limits([*events, done[0], other], traces[:3], 8)


def test_prior_grant_racing_pressure_cannot_be_reused():
    traces = _foreground(0, 8)
    grant = latency._VisionEvent(100, "authorized", "understand", 1, 1, 7)
    sent = grant._replace(stamp=traces[-1]["mainForwardNs"] + 1, kind="outbound")
    assert latency._dispatch_limits([grant, sent], traces, 8) == [
        dict(wave=1, slot=7, authorizedNs=grant.stamp, outboundNs=sent.stamp)]
    for timeline in ([sent], [grant, sent, sent], [grant, grant]):
        with pytest.raises(AssertionError, match="授权"):
            latency._dispatch_limits(timeline, traces, 8)


def test_queued_foreground_cannot_claim_a_different_background_wave(monkeypatch):
    requests = [dict(slot=7 - i, request=i + 1, purpose="understand", accepted=True, streaming=True)
                for i in range(6)]
    active = dict(wave=20, width=6, requests=requests)
    events = list(_pressure_trace(active, 0))
    handoffs = _handoffs(events) + [latency._VisionEvent(35_000_000, "outbound", "understand", 21, 10, 7)]
    monkeypatch.setattr(latency, "status", lambda _: {"visionProgress": dict(unreleased=0)})
    monkeypatch.setattr(latency, "_vision_events", lambda *_: events)
    monkeypatch.setattr(latency, "_vision_handoffs", lambda *_: handoffs)
    with pytest.raises(AssertionError, match="其他后台波次"):
        latency._pressure_release(None, None, "run", active, _foreground(0, 6), 0, prefill=False, slots=8,
                                  router_pid=21, worker_port=19000, offset=0)


@pytest.mark.parametrize("fault", ["", "late-request", "late-wire", "missing", "duplicate", "wrong-slot", "order"])
def test_recovered_budget_requires_timely_wire_and_exact_lane_causality(monkeypatch, fault):
    ended = 2_000_000_000
    cutoff = ended + 5_000_000_000
    request = cutoff + 1 if fault == "late-request" else cutoff - 5
    outbound = cutoff if fault == "late-wire" else request + 4
    lane = dict(request=request, slot=7, purpose="understand", submitted=True, accepted=True,
                acceptedNs=outbound if fault == "order" else cutoff + 10)
    dispatch = latency._VisionEvent(request + 1, "dispatch", "understand", 3, request, 7)
    handoffs = _handoffs([dispatch])
    handoffs[-1] = handoffs[-1]._replace(stamp=outbound)
    if fault == "missing":
        handoffs.pop(0)
    elif fault == "duplicate":
        handoffs.insert(0, handoffs[0])
    elif fault == "wrong-slot":
        handoffs[1] = handoffs[1]._replace(slot=6)
    clock = iter([ended + 1000, cutoff + 100])
    responses = iter([[], [lane]])

    def status(_):
        p = dict(wave=3, parallelBudget=6, parallelForeground=0, parallelForegroundWaiting=0, requests=next(responses))
        return dict(visionStatus="processing", visionProgress=p)

    monkeypatch.setattr(latency, "status", status)
    monkeypatch.setattr(latency, "time", SimpleNamespace(monotonic=lambda: 0, monotonic_ns=lambda: next(clock),
                                                        sleep=lambda _: None))
    monkeypatch.setattr(latency, "_vision_events", lambda *_: [dispatch])
    monkeypatch.setattr(latency, "_vision_handoffs", lambda *_: handoffs)
    row = {"runId": "run"}
    if fault:
        with pytest.raises(AssertionError, match="完整空闲周期|缺少唯一|时序无效"):
            latency._observe_recovery(None, row, ended, 5, 10, None)
    else:
        latency._observe_recovery(None, row, ended, 5, 10, None)
        recovery = row["recovery"]
        assert recovery["beforeIdle"] and recovery["budgetObservedNs"] < request
        assert recovery["authorizedNs"] <= recovery["submittedNs"] < recovery["outboundNs"] == cutoff - 1
        assert recovery["observedNs"] > recovery["acceptedNs"] > cutoff


@pytest.mark.parametrize("case", [
    "live", "short", "too-early", "old-wave", "missing-grant", "duplicate", "foreign", "no-native",
    "no-service", "unconfirmed", "cancelled", "missing-delivery", "no-budget", "duplicate-signal", "late-live",
    "late-send", "only-late",
])
def test_recovery_during_last_pinned_chat_requires_unambiguous_new_work(tmp_path, monkeypatch, case):
    from tests import slot_live

    traces = _foreground(0, 6)
    clear = traces[-1]["endNs"]
    ended = traces[1]["endNs"] = clear + 37_000_000_000
    wave = 1 if case == "old-wave" else 2
    request = clear if case == "too-early" else clear + 1
    accepted = 0 if case == "unconfirmed" else request + 6
    task = -1 if case == "no-native" else 25
    worker = 10 if case == "foreign" else 9
    root = tmp_path / "run"
    root.mkdir()
    key = f"wave={wave} request={request} slot=7"

    def event(kind, delta):
        return f"materials-vision {kind} monotonic_ns={request + delta} purpose=understand {key}"

    events = [event("dispatch", 1)]
    if case != "missing-grant":
        events.append(event("authorized", 2))
    if case == "duplicate":
        events.append(event("authorized", 2))
    events.extend([event("submitted", 3), "materials-vision outbound model=test purpose=understand "
                  f"reasoning=low monotonic_ns={request + 4} {key}"])
    if case != "no-service":
        events.append(event("streaming", 5))
    if case == "duplicate-signal":
        events.append(event("streaming", 6))
    if case == "cancelled":
        events.append(event("cancel", 6))
    if case != "live":
        events.append(event("complete", 7) + f" elapsedMs=1 channel=text acceptedNs={accepted} pressureNs=0 "
                      f"authorizedNs={request + 2} submittedNs={request + 3} nativeTask={task} "
                      f"workerPid=23 workerStarted={worker}.5")
        if case != "missing-delivery":
            events.append(event("delivered", 8))
    (root / "supervisor.log").write_text("\n".join(events))
    lane = dict(slot=7, request=request, purpose="understand", submitted=True, accepted=True, acceptedNs=accepted)
    progress = dict(wave=wave, parallelBudget=6, parallelForeground=int(case == "no-budget"),
                    parallelForegroundWaiting=0, requests=[lane] if case == "live" else [])
    clock = iter([ended + 1000, ended + 5_000_000_000])
    monkeypatch.setattr(latency, "time", SimpleNamespace(monotonic=lambda: 0, monotonic_ns=lambda: next(clock),
                                                        sleep=lambda _: None))
    def current(_):
        if case in ("late-live", "late-send", "only-late"):
            if progress["requests"]:
                later = ended + 5_000_000_000 - (0 if case == "late-live" else 4)
                progress.update(wave=4, requests=[dict(lane, request=later,
                                                        acceptedNs=ended + 5_000_000_100)])
                newer = [e.replace(key, f"wave=4 request={later} slot=7").replace(
                    f"monotonic_ns={request + i}", f"monotonic_ns={later + i}") for i, e in enumerate(events[:4], 1)]
                (root / "supervisor.log").write_text("\n".join(([] if case == "only-late" else events) + newer))
            else:
                progress.update(wave=3, requests=[dict(lane, request=ended + 10, accepted=False)])
        return dict(visionStatus="processing", visionProgress=progress)

    if case in ("late-live", "late-send", "only-late"):
        # First check observes only a pending lane. The next poll finds a
        # new, late request, while the earlier short wave has been delivered.
        clock = iter([ended + 1000, ended + 5_000_001_000])
        (root / "supervisor.log").write_text("\n".join(events[:-1]))
    monkeypatch.setattr(latency, "status", current)
    row = dict(runId="run", workerPid=23, workerStarted=9.5, wave=1, completed=6, retained=6, queued=4,
               foregroundRequests=traces, busy=list(range(8)),
               suspended=dict(wave=1, observedNs=40_000_000, budget=0, foreground=6, waiting=0, nativeQueued=4))
    if case in ("live", "short", "late-live", "late-send"):
        latency._observe_recovery(None, row, ended, 5, 10, tmp_path)
        assert row["queueClearedNs"] == clear < row["recovery"]["request"] < ended
        assert row["recovery"]["budgetObservedNs"] > ended
        assert ("deliveredNs" in row["recovery"]) == (case != "live")
        slot_live._check_refill(row, 6)
    else:
        with pytest.raises((AssertionError, TimeoutError), match="恢复|完整空闲周期"):
            latency._observe_recovery(None, row, ended, 5, 10, tmp_path)
        assert row["recoverySamples"][-1]["lastNs"] > ended
        if case != "no-budget":
            assert row["budgetObservedNs"] > ended and "recoveryEvents" in row
        else:
            assert "budgetObservedNs" not in row and row["recoveryEvents"][-1][0] == "delivered"


def test_recovery_observations_preserve_only_recent_transitions_without_inputs():
    row = {}
    for i in range(20):
        p = dict(wave=i, parallelBudget=6, parallelForeground=1, parallelForegroundWaiting=0,
                 requests=[dict(request=i, slot=7, input="secret", submitted=True, acceptedNs=i + 1)])
        latency._record_recovery(row, p, i * 10)
        latency._record_recovery(row, p, i * 10 + 1)
    assert len(row["recoverySamples"]) == 8 and "secret" not in json.dumps(row)
    assert row["recoverySamples"][-1]["lastNs"] == 191 and row["recoverySamples"][0]["firstNs"] == 120


def test_early_queue_requires_delivery_and_unique_native_proof_without_live_confirmation(monkeypatch):
    from tests import slot_live

    requests = [dict(slot=7 - i, request=i + 1, purpose="understand", accepted=i < 5,
                     submitted=True, streaming=True) for i in range(6)]
    active = dict(wave=20, width=6, requests=requests)
    events = list(_pressure_trace(active, 0))
    requests[-1]["streaming"] = False
    events = sorted(e._replace(stamp=40_000_000 if e.kind == "prefill" else 45_000_000, accepted_ns=0)
                    if e.request == 6 and e.kind in ("prefill", "streaming") else e for e in events)
    native = _native(0, 6)
    native[5].update(start=32_000, startNs=32_000_000)
    traces = _foreground(0, 6)
    handoffs = _handoffs(events)
    readings = 0

    def handoff(*_):
        nonlocal readings
        readings += 1
        return handoffs[:-1] if readings == 1 else handoffs

    monkeypatch.setattr(latency, "status", lambda *_: {"visionProgress": dict(unreleased=0)})
    monkeypatch.setattr(latency, "_vision_events", lambda *_: events)
    monkeypatch.setattr(latency, "_vision_handoffs", handoff)
    monkeypatch.setattr(slot_live, "native_intervals", lambda *_: native)
    monkeypatch.setattr(slot_live, "_clock_offset", lambda: 0)

    def measure(timeout=2):
        return latency._pressure_release(None, None, "run", active, traces, 0, prefill="early", slots=8,
                                         router_pid=21, worker_port=19000, offset=0,
                                         deadline=latency.time.monotonic() + timeout)

    result = measure()
    last = result["lanes"][-1]
    assert readings == 2 and last["retained"] and last["nativeTask"] == 6 and last["acceptedNs"] == 0
    assert last["submittedNs"] < result["enteredNs"] < last["prefillNs"] < last["streamingNs"]
    assert last["completedNs"] < last["deliveredNs"]
    missing = handoffs.pop()
    with pytest.raises(TimeoutError, match="交付"):
        measure(.01)
    for change in (dict(slot=0), dict(request=44), dict(purpose="other"), dict(stamp=100)):
        handoffs.append(missing._replace(**change))
        with pytest.raises(AssertionError, match="交接|交付"):
            measure()
        handoffs.pop()
    handoffs.extend((missing, missing))
    with pytest.raises(AssertionError, match="重复"):
        measure()
    handoffs.pop()
    native.append(dict(native[5], task=777))
    with pytest.raises(AssertionError, match="一一对应"):
        measure()
    native.pop()
    original = native[5]
    for changes in (dict(pid=22), dict(startNs=10_000_000), dict(startNs=43_000_000),
                    dict(endNs=43_000_000), dict(task=-1), dict(end=32_000)):
        native[5] = dict(original, **changes)
        with pytest.raises(AssertionError, match="后台"):
            measure()
    native[5] = original
    events[:] = [e for e in events if e.request != 6 or e.kind != "streaming"]
    with pytest.raises(AssertionError, match="完整流证据"):
        measure()


def test_native_wait_rejects_missing_or_foreign_tasks(monkeypatch):
    from tests import slot_live

    rows = _native(0, 6)
    monkeypatch.setattr(slot_live, "native_intervals", lambda *_: rows)
    monkeypatch.setattr(slot_live, "_clock_offset", lambda: 0)
    lanes = [dict(slot=7 - i, submittedNs=1, acceptedNs=20_000_000, completedNs=10_000_000_000) for i in range(6)]
    traces = _foreground(0, 6)

    def measure():
        return latency._admission(None, "run", 21, 19000, 0, lanes, traces)

    assert len(measure()["nativeForeground"]) == 6
    traces[-1]["mainForwardNs"] = 48_000_000
    with pytest.raises(AssertionError, match="原生满槽"):
        measure()
    traces[-1]["mainForwardNs"] = 31_000_006
    last = rows.pop()
    with pytest.raises(AssertionError, match="前台原生任务"):
        measure()
    for changes in (dict(pid=1), dict(port=2300), dict(task=6), dict(startNs=2)):
        rows.append(dict(last, **changes))
        with pytest.raises(AssertionError):
            measure()
        rows.pop()


@pytest.mark.parametrize("fault", ["", "disjoint", "reused", "pressure"])
def test_measured_pressure_uses_overlapping_distinct_requests(tmp_path, monkeypatch, fault):
    from itertools import count

    folder = tmp_path / "run"
    folder.mkdir()
    counter = count(1)
    with (folder / "gateway.log").open("w") as log:
        for n in range(1, 4):
            entry = dict(event="http_request", requestId=str(n), route="llama_completion", status=200,
                         outcome="complete", activityStartNs=10, mainStartNs=10 + n, mainForwardNs=14,
                         mainPinned=n <= 2, mainNativeQueue=n == 3,
                         mainEndNs=12 if fault == "disjoint" and n == 1 else 20,
                         mainDemand=n if fault != "pressure" else 1)
            log.write(json.dumps(entry, separators=(",", ":")) + "\n")

    def request(chat, model):
        n = next(counter)
        latency._OBSERVATION.get().update(startedNs=8, firstTokenNs=15)
        return ("1" if fault == "reused" else str(n)), 100 + n

    monkeypatch.setattr(latency, "_request", request)
    seen, report = set(), {}
    if fault:
        with pytest.raises(AssertionError):
            latency._burst(None, "", report, seen, tmp_path, "run", 3)
    else:
        traces = latency._burst(None, "", report, seen, tmp_path, "run", 3)
        assert [t["demand"] for t in traces] == [1, 2, 3]
        assert [t["mainNativeQueue"] for t in traces] == [False, False, True]
        assert report["firstTokenMs"] == 103 and seen == {"1", "2", "3"}


def test_managed_index_continues_during_chat_when_no_semantic_pressure(tmp_path, monkeypatch):
    log = tmp_path / "run"
    log.mkdir()
    monkeypatch.setattr(latency, "_entries", lambda *a, **kw: {"a": (22, 30, 1, 2), "b": (43, 50, 3, 4)})
    traces = "".join(f"materials-index {kind} monotonic_ns={batch + i} pid=4 batch={batch} kind=text count=6\n"
                     for batch in (21, 41) for i, kind in enumerate(("dispatch", "sent", "headers", "complete")))
    supervisor = log / "supervisor.log"
    supervisor.write_text(traces)
    arguments = dict(worker=4, run_id="run", coexist=True, timeout_seconds=8)
    assert latency._check_trace(tmp_path, ["a"], **arguments)
    assert not latency._check_trace(tmp_path, ["a", "b"], **arguments)
    supervisor.write_text(traces + "materials-index suspended monotonic_ns=25\n")
    with pytest.raises(AssertionError, match="错误暂停"):
        latency._check_trace(tmp_path, ["a"], **arguments)


@pytest.mark.parametrize("fault", ["", "late", "upstream", "retry", "status", "truncated", "changed", "early",
                                   "sse", "empty", "clock"])
def test_foreground_overflow_requires_gateway_refusal_inside_sixteen_requests(runtime, tmp_path, monkeypatch, fault):
    from threading import Event, Lock
    from tests import slot_live
    from vastarmorai_service_manager import analytics_sampler

    gateway = "http://127.0.0.1:30001"
    runtime["endpoints"] = dict(gateway=gateway, llama="http://127.0.0.1:30000")
    rejected, lock, starts = Event(), Lock(), []
    handed = None

    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            assert rejected.wait(3)
            if fault == "sse":
                yield b'data: {"error":"upstream","choices":[]}\n\n'
            content = b" " if fault == "empty" else b"approved"
            yield b'data: {"choices":[{"delta":{"content":"' + content + b'"}}]}\n\n'
            reason = b"length" if fault == "truncated" else b"stop"
            yield b'data: {"choices":[{"delta":{},"finish_reason":"' + reason + b'"}]}\n\ndata: [DONE]\n\n'

    def handler(request):
        nonlocal handed
        assert request.headers["Authorization"] == "Bearer hidden"
        if request.url.path == "/models":
            return httpx.Response(200, json={})
        if request.url.path in ("/slots", "/metrics"):
            assert dict(request.url.params) == {"autoload": "false", "model": "sample"}
            if request.url.path == "/metrics":
                n = len(starts)
                return httpx.Response(200, text=f"llamacpp:requests_processing {min(n, 8)}\n"
                                                f"llamacpp:requests_deferred {max(0, n - 8)}\n")
            return httpx.Response(200, json=[dict(id=i, id_task=i, is_processing=bool(starts)) for i in range(8)])
        assert request.url.path == "/v1/chat/completions"
        if json.loads(request.content)["max_tokens"] == 1:
            assert len(starts) == 16
            handed = latency.time.monotonic_ns()
            rejected.set()
            return httpx.Response(503 if fault == "status" else 429,
                                  headers={"retry-after": "2" if fault == "retry" else "1"},
                                  json={"error": "busy" if fault == "upstream" else "model_concurrency_limit"})
        with lock:
            starts.append(latency.time.monotonic_ns())
            number = len(starts)
        if number > 8:
            # The native queue can withhold even the HTTP response headers.
            assert rejected.wait(3)
        return httpx.Response(200, stream=Stream(), headers={"x-request-id": str(number)})

    def entries(*_a, **_kw):
        end = max(starts) + 1 if fault == "late" else 2**63
        return {str(i): (t, end, i, t, t, False, False) for i, t in enumerate(starts, 1)}

    def intervals(*_):
        later = 9 if fault == "early" else 10
        finish = max(starts) - 1_000_000_000 if fault == "clock" else handed
        return [dict(pid=20, port=30010, slot=i % 8, task=99 if fault == "changed" and i == 0 else i,
                     start=0 if i < 8 else later, end=10 if i < 8 else 20,
                     startNs=max(starts) if i < 8 else handed, endNs=finish if i < 8 else handed + 1)
                for i in range(16)]

    monkeypatch.setattr(latency.processes, "listener_ownership", lambda *_a, **_kw: "owned")
    monkeypatch.setattr(analytics_sampler, "loaded_workers", lambda *_: {"sample": (30010, 123, 5.0)})
    monkeypatch.setattr(slot_live, "_clock_offset", lambda: 0)
    monkeypatch.setattr(slot_live, "native_intervals", intervals)
    monkeypatch.setattr(latency, "_entries", entries)
    monkeypatch.setattr(latency, "httpx", SimpleNamespace(
        Client=lambda **kw: httpx.Client(transport=httpx.MockTransport(handler), **kw)))
    if fault:
        with pytest.raises(AssertionError, match="同时在途|受控拒绝|正常结束|交接不符|流报告错误|No visible") as error:
            latency.foreground_overflow(gateway, runtime, tmp_path, model="sample", key="hidden")
        evidence = error.value.foreground_evidence
        assert len(evidence["streamSamples"]) == 16
        assert all(word not in json.dumps(evidence) for word in ("hidden", "approved"))
    else:
        result = latency.foreground_overflow(gateway, runtime, tmp_path, model="sample", key="hidden")
        assert result["overflowStatus"] == 429 and len(result["foregroundRequests"]) == 16
        assert result["nativeQueueSample"]["processing"] == result["nativeQueueSample"]["queued"] == 8
        assert len(result["nativeForeground"]) == 16
        assert sorted(t["sampleIndex"] for t in result["foregroundRequests"]) == list(range(16))
        for t in result["foregroundRequests"]:
            sample = result["streamSamples"][t["sampleIndex"]]
            assert sample["firstTokenNs"] == t["firstTokenNs"] and sample["sawDone"] and t["normalFinish"]
        assert result["overflowNs"][0] > max(starts)
        assert all(word not in json.dumps(result) for word in ("hidden", "approved"))


@pytest.mark.parametrize("deferred", ["13", "14.5", "14\nllamacpp:requests_deferred 14", "inf", ""])
def test_native_queue_requires_complete_unambiguous_counts(deferred):
    finished = False

    def handler(request):
        nonlocal finished
        assert request.url.path == "/metrics"
        finished = True
        return httpx.Response(200, text=f"llamacpp:requests_processing 8\nllamacpp:requests_deferred {deferred}\n")

    burst = SimpleNamespace(done=lambda: finished, result=lambda: None)
    row = {}
    with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(AssertionError, match="14 个原生排队"):
            latency._native_queue(client, "sample", row, burst, {(i, i) for i in range(6)}, 16,
                                  latency.time.monotonic() + 2)
    assert len(row["queueProbes"]) == 1 and "nativeQueueSample" not in row


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("foreground,early", [(2, False), (6, False), (6, True), (8, False), (16, False)])
def test_mixed_chat_matches_native_ids_inside_foreground_lifetimes(runtime, tmp_path, monkeypatch, replace,
                                                                  foreground, early):
    from threading import Event
    from tests import materials_installed, slot_live
    from vastarmorai_service_manager import analytics_sampler

    runtime["endpoints"] = {"llama": "http://127.0.0.1:30000", "gateway": "http://127.0.0.1:30001"}
    active = dict(_active(1, mixed=False), purpose="understand")
    active.update(width=6, active=6, requests=[dict(active["requests"][0], request=i + 1, slot=7 - i)
                                               for i in range(6)])
    start, seen, observed = Event(), Event(), Event()
    ended = None
    delay = -100 if early else 1

    def status(_):
        if ended is not None:
            p = dict(wave=2, requests=[dict(request=ended + delay, slot=7, purpose="understand",
                                             submitted=True, accepted=True, acceptedNs=ended + delay + 5)],
                     parallelForeground=0, parallelForegroundWaiting=0, parallelBudget=6)
        elif start.is_set():
            p = dict(active, parallelReasonCode="foreground_suspended", parallelForeground=6,
                     parallelBudget=0, parallelForegroundWaiting=0)
            observed.set()
        else:
            p = active
        return dict(visionStatus="processing", visionProgress=p)

    monkeypatch.setattr(materials_installed, "sync_settings", lambda _: {"settings": {"idleSeconds": 5}})
    monkeypatch.setattr(latency, "_vision_events", lambda *_: [
        latency._VisionEvent(ended + delay + 1, "dispatch", "understand", 2, ended + delay, 7)])
    monkeypatch.setattr(latency, "_vision_handoffs", lambda *_: _handoffs(latency._vision_events()))
    monkeypatch.setattr(latency, "status", status)
    monkeypatch.setattr(latency.processes, "listener_ownership", lambda *_a, **_kw: "owned")
    monkeypatch.setattr(analytics_sampler, "loaded_workers", lambda *_: {"sample": (30010, 123, 5.0)})

    def burst(*_a, **_kw):
        nonlocal ended
        start.set()
        assert seen.wait(2)
        assert _a[-1] == foreground
        if foreground == 6:
            assert _kw["sustain"] and observed.wait(2)
            latency.time.sleep(.01)
            ended = latency.time.monotonic_ns()
            return [dict(t, endNs=ended - 200 if early and t["mainNativeQueue"] else ended)
                    for t in _foreground(0, 6)]
        return [dict(startNs=1, mainForwardNs=2, endNs=2**63, demand=i) for i in range(1, foreground + 1)]

    def response(request):
        if request.url.path == "/models":
            return httpx.Response(200, json={})
        if request.url.path == "/metrics":
            assert foreground in (8, 16)
            assert start.wait(2)
            return httpx.Response(200, text=f"llamacpp:requests_processing 8\n"
                                            f"llamacpp:requests_deferred {foreground - 2}\n")
        assert request.url.path == "/slots"
        if start.is_set():
            seen.set()
        return httpx.Response(200, json=[
            dict(id=i, id_task=10 + i + (10 if replace and i == 2 and seen.is_set() else 0),
                 is_processing=i >= 2 or seen.is_set(), secret="private") for i in range(8)])

    monkeypatch.setattr(latency, "httpx", SimpleNamespace(
        Client=lambda **kw: httpx.Client(transport=httpx.MockTransport(response), **kw)))
    monkeypatch.setattr(latency, "_burst", burst)

    def release(*_a, **kw):
        assert (kw["router_pid"], kw["worker_port"]) == (20, 30010)
        return dict(wave=1, retained=6, completed=6, queued=foreground - 2, offsetNs=0,
                    nativeBackground=[dict(slot=i, task=10 + i, start=0, end=100, startNs=0, endNs=2**63)
                                      for i in range(2, 8)],
                    nativeForeground=[dict(slot=i % 2, task=10 + i if i < 2 else 20 + i,
                                           start=1 + i // 2, end=2 + i // 2, startNs=1, endNs=2**63)
                                      for i in range(foreground)])

    monkeypatch.setattr(latency, "_pressure_release", release)
    args = None, runtime["endpoints"]["gateway"], runtime, tmp_path
    if replace:
        with pytest.raises(ValueError, match="原保留槽"):
            latency.mixed_chat(*args, model="sample", foreground=foreground)
    else:
        result = latency.mixed_chat(*args, model="sample", foreground=foreground)
        slot_live._check_refill(result, foreground)
        assert len(result["foregroundRequests"]) == foreground
        assert (result["workerPort"], result["workerPid"], result["workerStarted"]) == (30010, 123, 5.0)
        assert result["background"] == [[i, i + 10] for i in range(2, 8)] and len(result["busy"]) == 8
        assert "private" not in json.dumps(result)
        if foreground in (8, 16):
            assert result["nativeQueueSample"]["queued"] == result["queued"] == foreground - 2
        if foreground == 6:
            assert result["suspended"]["budget"] == 0 and result["suspended"]["observedNs"] < ended
            assert result["suspended"]["waiting"] == 0 and result["suspended"]["nativeQueued"] == 4
            assert result["recovery"]["beforeIdle"] and (result["recovery"]["acceptedNs"] < ended) == early
            assert [s["state"]["foreground"] for s in result["recoverySamples"]] == [6, 0]


@pytest.mark.parametrize("foreground,fault", [(3, ""), (5, ""), (7, ""), (5, "queued"), (5, "foreign"),
                                               (5, "late"), (5, "incomplete"), (5, "reuse")])
def test_pressure_refill_requires_a_fresh_wave_and_early_recovery(runtime, tmp_path, monkeypatch, foreground, fault):
    from threading import Event

    from tests import materials_installed, slot_live
    from vastarmorai_service_manager import analytics_sampler

    width = 8 - foreground
    runtime["endpoints"] = {"llama": "http://127.0.0.1:30000", "gateway": "http://127.0.0.1:30001"}
    initial_pool = {7 - i for i in range(width)}
    started, sampled = Event(), Event()
    ms = 1_000_000
    now = 25
    native, events = [], []

    def native_task(slot, task, begin, end):
        native.append(dict(pid=20, port=30010, slot=slot, task=task, start=begin * 1000, end=end * 1000,
                           startNs=begin * ms, endNs=end * ms))

    def wave(number, at, until, demand, base):
        rows = [dict(slot=7 - i, request=i + 1, purpose="understand", accepted=True,
                     submitted=True, streaming=True) for i in range(width)]
        for i, lane in enumerate(rows):
            native_task(lane["slot"], base + lane["slot"], at + 2 + 3 * i, until - 1)
        p = dict(wave=number, width=width, active=width, purpose="understand", requests=rows,
                 parallelForeground=demand, parallelForegroundWaiting=0, parallelBudget=width if demand else 6)
        events.extend(_pressure_trace(p, at * ms, duration=(until - at) * ms))
        return p

    initial = wave(1, 0, 60, 0, 100)
    next_base = 100 if fault == "reuse" else 200
    fresh = wave(2, 90, 250, foreground, next_base)
    for slot in range(foreground):
        native_task(slot, 300 + slot, 33, 288)

    def observe(_):
        nonlocal now
        if sampled.is_set():
            now = 6290 if fault == "late" else 320
            lane = dict(slot=7, request=300 * ms, purpose="understand",
                        submitted=True, accepted=True, acceptedNs=310 * ms)
            p = dict(wave=3, active=1, requests=[lane], parallelBudget=6, parallelForeground=0,
                     parallelForegroundWaiting=0)
        elif started.is_set():
            now = 200
            p = fresh
        else:
            p = initial
        return dict(visionStatus="processing", visionProgress=dict(p, unreleased=0))

    def burst(*args, **kw):
        assert kw["sustain"] and args[-1] == foreground
        started.set()
        assert sampled.wait(2)
        traces = _foreground(0, foreground)
        for t in traces:
            # The first-token window includes another background wave, whose
            # tasks must never be counted as foreground admissions.
            t.update(mainPinned=True, mainNativeQueue=False, firstTokenNs=130 * ms, endNs=290 * ms)
        if fault == "queued":
            traces[-1].update(mainPinned=False, mainNativeQueue=True)
        return traces

    def response(request):
        nonlocal now
        if request.url.path == "/models":
            return httpx.Response(200, json={})
        assert request.url.path == "/slots"
        active = started.is_set()
        if active:
            now = 201
            sampled.set()
        rows = []
        for slot in range(8):
            base = 100 if not active else next_base if slot in initial_pool else 300
            if active and slot == 0 and fault == "foreign":
                base += 19
            rows.append(dict(id=slot, id_task=base + slot,
                             is_processing=slot in initial_pool or active and (fault != "incomplete" or slot > 0)))
        return httpx.Response(200, json=rows)

    monkeypatch.setattr(materials_installed, "sync_settings", lambda _: {"settings": {"idleSeconds": 5}})
    monkeypatch.setattr(slot_live, "_clock_offset", lambda: 0)
    monkeypatch.setattr(slot_live, "native_intervals", lambda *_: native)
    events.append(latency._VisionEvent(301 * ms, "dispatch", "understand", 3, 300 * ms, 7))
    monkeypatch.setattr(latency, "_vision_events", lambda *_: events)
    monkeypatch.setattr(latency, "_vision_handoffs", lambda *_: _handoffs(events))
    monkeypatch.setattr(latency, "time", SimpleNamespace(monotonic=latency.time.monotonic,
                                                        sleep=latency.time.sleep, monotonic_ns=lambda: now * ms))
    monkeypatch.setattr(latency, "status", observe)
    monkeypatch.setattr(latency, "_burst", burst)
    monkeypatch.setattr(latency.processes, "listener_ownership", lambda *_a, **_kw: "owned")
    monkeypatch.setattr(analytics_sampler, "loaded_workers", lambda *_: {"sample": (30010, 123, 5.0)})
    monkeypatch.setattr(latency, "httpx", SimpleNamespace(
        Client=lambda **kw: httpx.Client(transport=httpx.MockTransport(response), **kw)))
    args = None, runtime["endpoints"]["gateway"], runtime, tmp_path
    if fault:
        errors = dict(queued="原生排队", foreign="原生任务身份", late="完整空闲周期", incomplete="八个原生忙槽", reuse="复用")
        with pytest.raises((AssertionError, ValueError), match=errors[fault]):
            latency.mixed_chat(*args, model="sample", foreground=foreground, timeout=2)
    else:
        result = latency.mixed_chat(*args, model="sample", foreground=foreground, timeout=2)
        slot_live._check_refill(result, foreground)
        assert result["queued"] == 0 and len(result["busy"]) == 8
        assert result["refillPressure"] == dict(budget=width, foreground=foreground, waiting=0)
        assert result["refill"]["completed"] == result["completed"] == result["backgroundLimit"] == width
        assert result["refill"]["wave"] == 2 and result["wave"] == 1
        assert result["recovery"]["beforeIdle"] and result["recovery"]["wave"] == 3
