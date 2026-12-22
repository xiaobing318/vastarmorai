"""Offline paired SmartXH probes against simulated admin and streaming responses."""

import io
import json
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
    idle, passed, crawl, result = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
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
    monkeypatch.setattr(latency, "_request", lambda _: ("id", 10))
    with pytest.raises(ValueError):
        latency.crawl_latency(None, "http://localhost", "", runtime, tmp_path, "task")


@pytest.mark.parametrize("worker", [None, "index", "vision"])
def test_no_progress_or_competing_workers_cannot_pass(worker, runtime, tmp_path, monkeypatch):
    statuses = iter(busy(i if worker else 1) for i in range(22))
    monkeypatch.setattr(latency, "status", lambda _: next(statuses))
    monkeypatch.setattr(latency, "_request", lambda _: ("id", 10))
    monkeypatch.setattr(latency, "time", SimpleNamespace(monotonic_ns=iter([10, 20]).__next__))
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
