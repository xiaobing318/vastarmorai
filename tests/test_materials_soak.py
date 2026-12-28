"""Offline checks of sustained-load observations. No services, browser or wall-clock waits."""
from __future__ import annotations

from concurrent.futures import Future
import json
from types import SimpleNamespace

import httpx
import pytest

from tests import materials_soak as soak


def _resources(n=180):
    samples = [dict(at=1000 + i * 5, ramAvailable=4000 + i, volumes=[dict(free=6000, path="/private/path")],
                    gpus=[dict(vramTotal=9000, vramUsed=2000 + i), dict(vramTotal=10000, vramUsed=1000)],
                    models=[dict(role="main", name="model", status="loaded", slots=8, active=1, queued=0,
                                 context=8192, used=211, secret="private-credential"),
                            dict(role="embedding", name="model", status="loaded", slots=2, active=0)])
               for i in range(n)]
    return dict(samples=samples, requests=[{"message": "private-query"}] * 20, intervalSeconds=5,
                stale=False, requestsStale=False, servicesStale=False, services=[{"name": "private-service"}])


def _snapshot(monkeypatch, *, resources=None, settings=None, phase=None, scheduled=(), last=0):
    assert resources is not None
    progress = dict(cancelled=4, resumed=4, active=0, releaseMs=300, unreleased=0,
                    reasoningEffort="high", stage="verify", reason="private-answer")
    current = dict(available=True, documentCount=2, assetCount=1, visionProgress=progress,
                   running=False, nextAt=None, error=None)
    current.update(phase or {})
    monkeypatch.setattr(soak, "_runtime", lambda *_: (None, {"runId": "run"}))
    monkeypatch.setattr(soak, "_scheduled", lambda _: set(scheduled))

    def serve(request):
        assert request.method == "GET"
        path = request.url.path
        if path == soak.API + "/settings":
            return httpx.Response(200, json=dict(revision="revision", settings=settings or {"enabled": False}))
        if path == soak.API + "/status":
            return httpx.Response(200, json=current)
        assert path == soak.API_PATH + "/resources"
        return httpx.Response(200, headers={"Cache-Control": "no-store"}, json=resources)

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(serve)) as client:
        return soak._observe_minute(client, "", None, "model", "run", 30, set(), last)


def test_monitor_collects_only_capacity_and_counts_from_authenticated_reads(monkeypatch, capsys):
    data = _resources()
    assert _snapshot(monkeypatch, resources=data, last=1080) == 1895
    output = capsys.readouterr().out
    assert "private" not in output
    report = json.loads(output)
    assert report["event"] == "soakMinute" and report["outcome"] == "ok"
    assert report["samples"] == 180 and report["requests"] == 20 and report["windowSeconds"] == 895
    assert report["newSamples"] == 163 and report["ramAvailableBytes"] == 4179
    assert report["minimum"] == dict(ramAvailableBytes=4017, vramFreeBytes=6821, volumeFreeBytes=6000)
    assert report["slots"] == 8 and report["active"] == 1 and report["context"] == 8192
    assert report["vision"] == dict(cancelled=4, resumed=4, releaseMs=300, active=0, unreleased=0,
                                    reasoningEffort="high", stage="verify")
    assert report["newScheduledTasks"] == 0 and not report["scheduleEnabled"] and not report["nextScheduled"]


def test_unavailable_headroom_is_explicit_and_low_values_are_observations(monkeypatch, capsys):
    data = _resources(1)
    data["samples"][0].update(ramAvailable=1, gpus=[], volumes=[dict(free=None)])
    _snapshot(monkeypatch, resources=data)
    report = json.loads(capsys.readouterr().out)
    assert report["minimum"] == dict(ramAvailableBytes=1, vramFreeBytes=None, volumeFreeBytes=None)


@pytest.mark.parametrize("fault", [
    "samples", "requests", "clock", "stale", "servicesStale", "requestsStale", "frozen", "unloaded", "gap",
    "enabled", "scheduled", "running", "error", "nextAt", "release", "unreleased",
])
def test_monitor_rejects_incomplete_or_out_of_scope_evidence(monkeypatch, capsys, fault):
    data = _resources(181 if fault == "samples" else 180)
    params = {}
    if fault == "requests":
        data["requests"].append({})
    if fault == "clock":
        data["samples"][1]["at"] = data["samples"][0]["at"]
    if fault in ("stale", "servicesStale", "requestsStale"):
        data[fault] = True
    if fault == "frozen":
        params["last"] = 1895
    if fault == "gap":
        data["samples"][-1]["at"] += 5
    if fault == "unloaded":
        data["samples"][-1]["models"][0]["status"] = "unloaded"
    if fault == "enabled":
        params["settings"] = {"enabled": True}
    if fault == "scheduled":
        params["scheduled"] = {"private-task"}
    if fault in ("running", "error", "nextAt"):
        params["phase"] = {fault: "private-status"}
    if fault in ("release", "unreleased"):
        params["phase"] = {"visionProgress": dict(releaseMs=5000.01 if fault == "release" else 5000,
                                                unreleased=int(fault == "unreleased"))}
    with pytest.raises(AssertionError):
        _snapshot(monkeypatch, resources=data, **params)
    output = capsys.readouterr().out
    assert "private" not in output and json.loads(output)["outcome"] == "failed"


class _Immediate:
    def __init__(self, **kwargs):
        self.future = Future()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def submit(self, func):
        try:
            self.future.set_result(func())
        except Exception as exc:
            self.future.set_exception(exc)
        return self.future


@pytest.mark.parametrize(("minutes", "delay"), [(30, 8), (480, 3), (30, 121)])
def test_observations_follow_the_original_clock_and_missed_minutes_are_fatal(monkeypatch, minutes, delay):
    observed = []
    now = [100]

    def sample(*args):
        observed.append((args[5], now[0]))
        now[0] += delay
        return now[0]

    def wait(delta):
        now[0] += delta
        return False

    monkeypatch.setattr(soak, "ThreadPoolExecutor", _Immediate)
    monkeypatch.setattr(soak, "threading", SimpleNamespace(Event=lambda: SimpleNamespace(wait=wait, set=lambda: None)))
    monkeypatch.setattr(soak, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(soak, "_observe_minute", sample)
    monkeypatch.setattr(soak, "_scheduled", lambda _: set())
    monitor = soak._monitor(None, None, None, "model", "run", minutes)
    if delay > 60:
        with pytest.raises(AssertionError, match="错过整分钟"):
            with monitor as check:
                check()
        return
    with monitor as check:
        check()
        now[0] = 100 + delay + minutes * 60
    assert observed == [(0, 100), *((i, 100 + delay + i * 60) for i in range(1, minutes + 1))]
