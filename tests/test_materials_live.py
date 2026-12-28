"""Exercise the manual installation probes without contacting the website or starting servers."""
from contextlib import asynccontextmanager, contextmanager
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests import materials_latency as latency, materials_live as live


def test_wait_follows_the_requested_id_and_does_not_submit_updates(monkeypatch):
    calls = []

    def request(req):
        assert req.method == "GET"
        calls.append(req.url.path)
        if req.url.path.endswith("/history"):
            return httpx.Response(200, json={"items": [{"id": "task3"}, {"id": "task2"}]})
        if req.url.path.endswith("/settings"):
            return httpx.Response(200, json={"revision": "r", "settings": {"maxRoundMinutes": 120}})
        assert req.url.params["id"] == "task3"
        return httpx.Response(200, json={"id": "task3", "progress": {}, "status": "running" if len(calls) == 3
                                         else "success", "report": {"complete": True}})

    clock = iter([0, 0, 0, 0, 134 * 60])
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=clock.__next__, sleep=lambda _: None))
    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(request)) as client:
        assert live.observe(client, "", wait=True)["status"] == "success"
    assert calls == [live.API + path for path in ("/history", "/settings", "/report", "/report")]


@pytest.mark.parametrize(("settings", "minutes"), [({}, 60), ({"maxRoundMinutes": 5}, 20)])
def test_wait_rejects_wrong_task_and_times_out(monkeypatch, settings, minutes):
    def request(req):
        if req.url.path.endswith("/settings"):
            return httpx.Response(200, json={"revision": "r", "settings": settings})
        return httpx.Response(200, json={"id": "other", "status": "running", "progress": {}})

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(request)) as client:
        with pytest.raises(AssertionError):
            live.observe(client, "task", wait=False)
        with monkeypatch.context() as patch:
            patch.setattr(live, "time", SimpleNamespace(monotonic=iter([0, minutes * 60]).__next__))
            with pytest.raises(TimeoutError, match=f"{minutes} 分钟"):
                live.observe(client, "task", wait=True)


@pytest.mark.parametrize("metrics", [None, {"requests": 32, "peakInFlight": 4}])
def test_stats_keeps_collection_but_omits_content(monkeypatch, tmp_path, capsys, metrics):
    def request(req):
        assert req.method == "GET" and req.url.path == live.API + "/report" and req.url.params["id"] == "task"
        report = {"changes": ["private"], "complete": True}
        if metrics:
            report["collection"] = metrics
        return httpx.Response(200, json={"id": "task", "kind": "update", "status": "success",
                                         "startedAt": "start", "finishedAt": "end", "progress": {}, "report": report})

    monkeypatch.setattr(live.sys, "stdin", io.StringIO("stats task\nquit\n"))
    monkeypatch.setattr(live, "_runtime", lambda *_: (tmp_path, {"runId": "run"}))
    monkeypatch.setattr(latency, "supervisor_peak", lambda _: 1024)
    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(request)) as client:
        live.console(client, "", tmp_path, "secret")
    row = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert row["taskId"] == "task" and "private" not in str(row)
    assert row["collection"] == metrics and row["supervisorRunPeakRssBytes"] == 1024


@pytest.mark.parametrize("exit_reason", [None, KeyboardInterrupt, SystemExit, TimeoutError])
def test_temporary_login_and_isolated_stack_cleanup(exit_reason, tmp_path, monkeypatch, capsys):
    gateway = "http://127.0.0.1:19001"
    runtime = {"runId": "run-test", "endpoints": {"gateway": gateway, "admin": "http://127.0.0.1:19002"}}
    closed = []
    secret = "local-test-password"

    @contextmanager
    def fake_deployment(cli, root, args, snapshot, *, key):
        assert cli == Path("/usr/bin/vastarmorai-cli") and key and not snapshot
        runtime["configPath"] = str(root / "home/config/vastarmorai.json")
        try:
            yield None, gateway, root / "home/data/profile/materials.sqlite3", secret
        finally:
            closed.append(True)

    def inside(client, gateway, db, key, *, model):
        assert model == "Qwen3.8-27B"
        login = db.parents[4] / "browser-login"
        assert login.read_text() == secret
        if os.name != "nt":
            assert login.stat().st_mode & 0o777 == 0o600
        if exit_reason:
            raise exit_reason()

    monkeypatch.setattr(live.installed, "deployment", fake_deployment)
    monkeypatch.setattr(live.state, "read_state", lambda _: runtime)
    monkeypatch.setattr(live, "check_snapshot", lambda *a: {})
    monkeypatch.setattr(live, "console", inside)
    if exit_reason:
        with pytest.raises(exit_reason):
            live.run(SimpleNamespace(package=None, work_root=tmp_path / "build", model="Qwen3.8-27B"))
    else:
        live.run(SimpleNamespace(package=None, work_root=tmp_path / "build", model="Qwen3.8-27B"))
    assert closed == [True]
    assert not list((tmp_path / "build").iterdir())
    assert secret not in capsys.readouterr().out


async def test_query_uses_new_or_previous_conversation_and_validates_tool(monkeypatch, capsys):
    class Chat:
        async def turn(self, messages, trace):
            assert self.model_key == "test-secret"
            messages.append({"content": trace["user"]})
            trace["answer"] = "答案"

    @asynccontextmanager
    async def connect(*args):
        yield Chat()

    monkeypatch.setattr(live.customer_stack, "connect", connect)
    previous = await live.query("http://localhost", "test-secret", "ask", "初次", [])
    new = await live.query("http://localhost", "test-secret", "ask", "另问", previous)
    follow = await live.query("http://localhost", "test-secret", "follow", "追问", previous)
    assert [r["content"] for r in new] == ["另问"]
    assert [r["content"] for r in follow] == ["初次", "追问"] and len(previous) == 1
    assert "test-secret" not in capsys.readouterr().out
    with pytest.raises(ValueError):
        await live.query("http://localhost", "", "tool", "web_open https://example.test", [])


def test_console_redacts_key_and_stops_on_quit(monkeypatch, capsys):
    def fail(*args):
        raise ValueError("key=private-value")

    monkeypatch.setattr(live.sys, "stdin", io.StringIO("status\nquit\nstatus\n"))
    monkeypatch.setattr(live, "check_snapshot", fail)
    live.console(None, "", None, "private-value")
    output = capsys.readouterr().out
    assert "private-value" not in output and output.count("key=[hidden]") == 1


@pytest.mark.parametrize("entered,accepted,phase", [
    (10, False, "dispatch"), (50, True, "prefill"), (95, True, "streaming"),
])
def test_vision_release_must_belong_to_fresh_foreground_preemption(entered, accepted, phase):
    # The worker may produce its first token after the gateway starts serving the foreground.
    row = dict(request=11, slot=7, purpose="validity", accepted=accepted, streaming=phase == "streaming")
    active = dict(width=1, wave=8, requests=[row])
    events = [latency._VisionEvent(t, k, "validity", 8, 11, 7) for t, k in (
        (1, "dispatch"), (37, "prefill"), (94, "streaming"), (154, "cancel"), (408, "released"))]
    trial = latency._measure_wave(active, events, entered, 0, prefill="any")
    assert trial["entryToReleaseNs"] == 408 - entered and trial["lanes"][0]["stage"] == phase
    for wrong in (events[1:], events[:-1], events[:1] + events[-2:], events[:3] + events[2:],
                  events[:1] + [events[2], events[1]] + events[-2:],
                  [*events[:3], events[2]._replace(kind="complete"), *events[3:]]):
        with pytest.raises(AssertionError):
            latency._measure_wave(active, wrong, entered, 0, prefill="any")
    for change in ({"kind": "unreleased"}, {"slot": 6}, {"wave": 9}, {"request": 21}, {"purpose": "align"}):
        with pytest.raises(AssertionError):
            latency._measure_wave(active, [*events[:-1], events[-1]._replace(**change)], entered, 0, prefill="any")
    for entry, prior in ((entered, 1), (0, -1), (154, 0)):
        with pytest.raises(AssertionError):
            latency._measure_wave(active, events, entry, prior, prefill="any")


async def test_each_section_uses_a_fresh_pair_of_questions(monkeypatch, capsys):
    calls = []

    async def probe(gateway, key, command, argument, messages, problems, *, model):
        assert model == "Muse-Glimmer-1.5-30B"
        calls.append((command, argument, messages))
        if command == "follow":
            problems.append({"question": argument, "reason": "没有调用资料工具"})
        return [argument]

    monkeypatch.setattr(live, "query", probe)
    await live.sections("http://localhost", "private", "", model="Muse-Glimmer-1.5-30B")
    expected = []
    for primary, boundary in live.SECTIONS.values():
        expected.extend([("ask", primary, []), ("follow", boundary, [primary])])
    assert calls == expected
    output = capsys.readouterr().out
    assert '"needsReview": true' in output and output.count("没有调用资料工具") == len(live.SECTIONS)
    with pytest.raises(ValueError):
        await live.sections("http://localhost", "private", "未知")


def test_benchmark_runs_one_profile_at_a_time_and_cleans_snapshot(monkeypatch, tmp_path):
    gateway = "http://127.0.0.1:19003"
    runtime = {"runId": "test", "endpoints": {"gateway": gateway, "admin": "http://127.0.0.1:19004"}}
    events = []

    @contextmanager
    def deployment(cli, root, args, snapshot, *, key):
        events.append((root.name, args.hybrid))
        if snapshot:
            assert snapshot.read_bytes() == b"export"
        runtime["configPath"] = str(root / "home/config/vastarmorai.json")
        try:
            yield args, gateway, root / "home/data/profile/materials.sqlite3", "local-login"
        finally:
            events.append((root.name, "closed"))

    async def measure(gateway, db, *, model):
        assert model == "Qwen4-35B-A3B"
        return db.parents[3].name

    monkeypatch.setattr(live.installed, "deployment", deployment)
    monkeypatch.setattr(live.state, "read_state", lambda _: runtime)
    monkeypatch.setattr(live, "check_snapshot", lambda args, _: {"running": False, **live.status(args)})
    monkeypatch.setattr(live, "status", lambda args: {"hybridStatus": "ready" if args.hybrid else "disabled"})
    monkeypatch.setattr(live.sys, "stdin", io.StringIO("benchmark\n"))
    monkeypatch.setattr(live, "save_snapshot", lambda client, db, dest: dest.write_bytes(b"export"))
    monkeypatch.setattr(live.materials_benchmark, "measure", measure)
    monkeypatch.setattr(live.materials_benchmark, "compare", lambda old, new: int((old, new) != ("control", "stack")))
    live.run(SimpleNamespace(package=None, hybrid=True, work_root=tmp_path / "build", model="Qwen4-35B-A3B"))
    assert events == [("stack", True), ("stack", "closed"), ("control", False), ("control", "closed")]
    assert not list((tmp_path / "build").iterdir())


@pytest.mark.parametrize("extra", [300, 300.000001])
def test_vision_p95_requires_twenty_fresh_releases(extra, tmp_path, monkeypatch, capsys):
    start = latency.time.monotonic_ns() + 30_000_000_000
    requests = []
    entries = {}
    events = []

    def request(chat, model):
        assert model == latency.model_presets.DEFAULT
        number = len(requests) - latency.TRIALS - 1
        requests.append(number)
        if number < 0:
            return f"warm{number}", 100
        stamp = start + 100 * number
        entries[str(number)] = (stamp + 10, stamp + 50, 1, 2)
        events.extend(latency._VisionEvent(stamp + t, kind, "validity", number + 1, number + 71, 7)
                      for t, kind in [(0, "dispatch"), (5, "prefill"), (12, "streaming"),
                                      (20, "cancel"), (40, "released")])
        return str(number), 100 + extra

    def state(client):
        count = len(events) // 5
        row = dict(request=count + 71, slot=7, purpose="validity", accepted=True, streaming=False)
        return dict(wave=count + 1, requests=[row], width=1, purpose="validity", cancelled=count, resumed=count)

    def status(_):
        count = len(events) // 5
        return dict(hybridStatus="ready", visionStatus="paused",
                    visionProgress=dict(cancelled=count, resumed=max(0, count - 1), active=0, unreleased=0))

    monkeypatch.setattr(latency, "_request", request)
    monkeypatch.setattr(latency, "status", status)
    monkeypatch.setattr(latency, "_vision_state", state)
    monkeypatch.setattr(latency, "_entries", lambda logs, *, run_id, unique: entries)
    monkeypatch.setattr(latency, "_vision_events", lambda logs, run_id: events)
    if extra > 300:
        with pytest.raises(AssertionError, match="budget"):
            latency.vision_preemption(None, "http://localhost", "secret", tmp_path, run_id="run")
    else:
        latency.vision_preemption(None, "http://localhost", "secret", tmp_path, run_id="run")
    assert len(requests) == 41 and len(events) == 100
    assert "secret" not in capsys.readouterr().out


def test_find_compares_database_to_admin_without_disclosing_restricted_text(tmp_path):
    from tests.materials_exchange import _DOCUMENT, _IMAGE, _KEY
    from vastarmorai_service_manager.materials_sync import catalog
    from vastarmorai_service_manager.materials_sync.repository import Repository

    seed = tmp_path / "seed"
    (seed / _KEY).parent.mkdir(parents=True)
    (seed / _KEY).write_text(_DOCUMENT, encoding="utf-8")
    (seed / "Products/图.png").write_bytes(_IMAGE)
    repo = Repository(tmp_path / "materials.sqlite3")
    repo.initialize(seed)
    repo.restrict_versions({1: {_KEY: "停用"}})

    def handler(request):
        query = request.url.params
        return httpx.Response(200, json=catalog.documents(
            repo.path, q=query["q"], page_size=int(query["pageSize"]),
            version=int(query["version"]), revision=query["revision"]))

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(handler)) as client:
        result = live.find(client, repo.path, "198 mm")
        assert result["matches"] == [{"path": _KEY, "sqliteRestricted": True, "restricted": True, "citable": False}]
        assert "198 mm" not in str(result)
        assert live.find(client, repo.path, "absent")["count"] == 0
