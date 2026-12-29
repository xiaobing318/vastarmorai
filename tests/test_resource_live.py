"""The live probe covers stream completion and history independently of its optional browser."""
import asyncio
from dataclasses import replace
from datetime import UTC, datetime
import runpy
import sys
import threading
from types import SimpleNamespace

import httpx
import pytest

from tests import resource_live, resource_live_metrics as metrics


def _lines(task=4, rate=20, start=18, step=3):
    return "".join(
        f"{datetime.fromtimestamp(start + i * step, UTC).isoformat()} INFO role=llama slot print_timing: "
        f"id  0 | task {task} | n_gen = {100 + i * step * rate:6d}, tg =  18.00 t/s, tg_3s = {rate:6.2f} t/s\n"
        for i in range(6))


_STREAM = metrics.Stream(first=15, last=35, completed=36, frames=30, first_ms=100, stream_ms=21100)


def _rows():
    return [(t + .1, dict(liveAt=t, liveStatus="live", liveGenerationTps=20, liveUsed=i * 10,
                          liveActive=1, liveIntervalMs=500,
                          liveGenerationWindowMs=3000))
            for i in range(40) if (t := 15 + i / 2) > 15]


_RUN = SimpleNamespace(event=lambda step, **stats: None)


def test_resource_probe_waits_for_main_model_even_when_embedding_uses_its_name():
    common = {"name": "same", "status": "loaded"}
    report = {"stale": False, "requests": [], "samples": [{"models": [
        {**common, "role": "embedding"}, {**common, "role": "main"},
    ]}]}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, headers={"cache-control": "no-store"}, json=report))
    with httpx.Client(base_url="http://test.invalid", transport=transport) as client:
        _, _, model = resource_live._wait(client, "same", lambda *_: True, timeout=0)
    assert model["role"] == "main"


async def test_api_only_observes_configured_window_in_an_existing_loop_without_a_browser(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    monkeypatch.setattr(resource_live.model_presets, "expected", lambda *a: {"ctx-size": "8192", "parallel": "1"})
    log = tmp_path / "llama.log"
    log.write_text(_lines())

    outer = asyncio.get_running_loop()

    async def observe(*args):
        assert asyncio.get_running_loop() is not outer
        return _STREAM, _rows()

    monkeypatch.setattr(resource_live, "_observe", observe)
    args = SimpleNamespace(model="demo", models_root=tmp_path / "models", llama_install=tmp_path / "llama",
                           api_only=True, history=True, gpus=None)
    events = {}
    run = SimpleNamespace(event=lambda step, **stats: events.update({step: stats}))
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        times = [1] if calls == 1 else [11.5 + i / 2 for i in range(120)]
        model = {"role": "main", "name": args.model, "at": times[-1], "status": "loaded",
                 "context": 8192, "slots": 1, "generationTps": 8}
        sample = {"gpus": [], "volumes": [], "logicalCpus": 1, "models": [model]}
        report = {"samples": [dict(sample, at=t, models=[dict(model, liveAt=t, liveActive=0, liveUsed=0,
                                                             liveGenerationTps=0, livePromptTps=0)]) for t in times],
                  "cursor": str(calls),
                  "windowMinutes": 1, "intervalSeconds": .5, "services": [{}],
                  "requests": [{"route": "llama_completion", "outcome": "complete", "status": 200, "at": 36}],
                  "stale": False, "requestsStale": False, "servicesStale": False}
        return httpx.Response(200, headers={"cache-control": "no-store"}, json=report)

    with httpx.Client(base_url="http://test.invalid", transport=httpx.MockTransport(respond)) as client:
        resource_live._exercise(args, client, "unused", "hidden-password", "private-key", run, log)
    assert events["resources"]["browser"] is False
    assert events["history"]["samples"] == 120 and events["history"]["evicted"]
    assert events["accuracy"] == {"windows": 5, "medianRelativeError": 0}
    assert events["live"]["coverage"] == 1 and events["live"]["firstPositiveMs"] == pytest.approx(600)


@pytest.mark.parametrize("ending", [b"data: [DONE]\n\n", b"", b"data: [DONE]\n\ndata: {}\n\n",
                                    b"data: [DONE]\n\ndata: [DONE]\n\n"])
async def test_resource_probe_requires_done_and_consumes_http_tail(monkeypatch, ending):
    drained = []

    async def stream():
        yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        yield b'data: {"choices":[{"delta":{"content":"","reasoning_content":" "}}]}\n\n'
        yield b'data: {"choices":[{"delta":{"reasoning_content":"test"}}]}\n\n'
        yield b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n'
        yield ending
        drained.append(True)

    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=stream()))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=transport, **kw))
    if ending == b"data: [DONE]\n\n":
        assert (await resource_live._request("http://test.invalid", "sample", "secret", "case")).frames == 2
        assert drained
    else:
        with pytest.raises(AssertionError):
            await resource_live._request("http://test.invalid", "sample", "secret", "case")


async def test_resource_probe_absolute_deadline_also_cancels_a_stuck_tail(monkeypatch):
    closed, budgets = [], []

    async def stream():
        try:
            yield b'data: {"choices":[{"delta":{"reasoning_content":"one"}}]}\n\ndata: [DONE]\n\n'
            await asyncio.Event().wait()
        finally:
            closed.append(True)

    real_client, timeout = httpx.AsyncClient, asyncio.timeout
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=stream()))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=transport, **kw))
    monkeypatch.setattr(asyncio, "timeout", lambda seconds: budgets.append(seconds) or timeout(.05))
    with pytest.raises(TimeoutError):
        await resource_live._request("http://test.invalid", "sample", "secret", "case")
    assert closed == [True] and budgets == [180]


async def test_failed_admin_poll_cancels_the_stream(monkeypatch):
    closed = []

    async def blocked(*args):
        try:
            await asyncio.Event().wait()
        finally:
            closed.append(True)

    monkeypatch.setattr(resource_live, "_request", blocked)
    with httpx.Client(base_url="http://test.invalid",
                      transport=httpx.MockTransport(lambda _: httpx.Response(503))) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await resource_live._observe(client, "cursor", "", "", "", "", 1800)
    assert closed == [True]


async def test_existing_loop_interruption_closes_the_observer_before_thread_exit(monkeypatch):
    started, closed = threading.Event(), threading.Event()
    executor = resource_live.ThreadPoolExecutor

    async def observe():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()

    class Interrupted(executor):
        def submit(self, worker):
            job = super().submit(worker)

            def interrupt():
                assert started.wait(3)
                raise KeyboardInterrupt

            job.result = interrupt
            return job

    monkeypatch.setattr(resource_live, "_observe", observe)
    monkeypatch.setattr(resource_live, "ThreadPoolExecutor", Interrupted)
    with pytest.raises(KeyboardInterrupt):
        resource_live._run_observation()
    assert closed.is_set()


@pytest.mark.parametrize("fault", ["post", "duplicate", "flat", "late", "short", "rate", "legacy"])
def test_steady_observations_require_distinct_live_readings_during_the_stream(fault):
    stream, rows = _STREAM, _rows()
    if fault == "post":
        rows = [(stream.completed, row) for _, row in rows]
    elif fault == "duplicate":
        rows = rows[:30] * 4
    elif fault == "flat":
        rows = [(seen, dict(row, liveUsed=1)) for seen, row in rows]
    elif fault == "late":
        rows = rows[3:]
    elif fault == "short":
        stream = replace(stream, last=stream.stable + 14.99)
    elif fault == "legacy":
        rows = [(seen, {"generationTps": 20}) for seen, _ in rows]
    else:
        for _, row in rows[4:10]:
            row["liveGenerationTps"] = 0
    with pytest.raises(metrics.InsufficientData if fault == "short" else AssertionError):
        metrics.observed(stream, rows, _RUN)


@pytest.mark.parametrize("field", ["liveGenerationTps", "livePromptTps"])
@pytest.mark.parametrize("bad", [None, 200])
def test_release_rejects_missing_values_a_settlement_spike_and_insufficient_idle_time(field, bad):
    idle = [dict(liveAt=36 + i / 2, liveActive=0, liveUsed=0, liveGenerationTps=0, livePromptTps=0, generationTps=200)
            for i in range(11)]
    metrics.released(_STREAM, idle, _RUN)
    with pytest.raises(AssertionError):
        metrics.released(_STREAM, idle[:-1], _RUN)
    idle[7][field] = bad
    with pytest.raises(AssertionError):
        metrics.released(_STREAM, idle, _RUN)


@pytest.mark.parametrize("fault", ["error", "stale", "liveUsed", "liveActive", "liveGenerationTps", "liveIntervalMs"])
def test_missing_readings_reduce_coverage_and_zeroes_are_matched_for_accuracy(fault, tmp_path):
    events = {}
    run = SimpleNamespace(event=lambda step, **stats: events.setdefault(step, []).append(stats))
    rows = _rows()
    if fault in {"error", "stale"}:
        rows[3][1]["liveStatus"] = fault
    else:
        del rows[3][1][fault]
    next(row for _, row in rows if row["liveAt"] == 21)["liveGenerationTps"] = 0
    observed = metrics.observed(_STREAM, rows, run)
    assert events["live"][0]["missing"] == events["live"][0]["zero"] == 1
    assert events["live"][0]["positive"] == 34
    log = tmp_path / "llama.log"
    log.write_text(_lines())
    metrics.accuracy(observed, metrics.timings(log, _STREAM), run)
    assert events["alignment"][0]["relativeError"] == 1


@pytest.mark.parametrize("fault", ["", "other-task", "missing", "wrong-clock", "duration", "shift", "inaccurate"])
def test_alignment_uses_same_task_and_both_actual_window_endpoints(tmp_path, fault):
    log = tmp_path / "llama.log"
    lines = _lines().splitlines(keepends=True)
    if fault == "other-task":
        lines += _lines(task=9).splitlines(keepends=True)
    elif fault == "missing":
        lines.pop(2)
    elif fault == "wrong-clock":
        lines[4] = lines[4].replace("tg_3s =  20.00", "tg_3s =  50.00")
    log.with_suffix(".log.1").write_text("".join(lines[:2]))
    log.write_text("".join(lines[2:]))
    if fault in {"other-task", "missing", "wrong-clock"}:
        with pytest.raises(metrics.InsufficientData):
            metrics.timings(log, _STREAM)
        return
    native = metrics.timings(log, _STREAM)
    assert metrics.steady_rate(_STREAM, native) == 20
    observed = metrics.observed(_STREAM, _rows(), _RUN)
    if not fault:
        metrics.accuracy(observed, native, _RUN)
        return
    for row in observed:
        if fault == "duration":
            row["liveGenerationWindowMs"] = 1300
        elif fault == "shift":
            row["liveAt"] += 18
        else:
            row["liveGenerationTps"] = 24
    with pytest.raises(AssertionError if fault == "inaccurate" else metrics.InsufficientData):
        metrics.accuracy(observed, native, _RUN)


def test_short_stream_retries_once_then_reports_unverified(monkeypatch, tmp_path):
    attempts = []

    async def observe(*args):
        attempts.append(args[-1])
        return replace(_STREAM, last=20), []

    monkeypatch.setattr(resource_live, "_observe", observe)
    monkeypatch.setattr(resource_live, "_wait", lambda *args: ({"cursor": "2"}, None, None))
    with pytest.raises(metrics.InsufficientData):
        resource_live._check_stream(None, "", "m", "key", "", _RUN, tmp_path, {"cursor": "1"})
    assert attempts == [1800, 3600]


@pytest.mark.parametrize("changed", [False, True])
def test_source_pairs_keep_requests_fixed_and_alternate_order(monkeypatch, tmp_path, changed):
    log = tmp_path / "llama.log"
    log.write_text(_lines())
    disabled = tmp_path / "disabled"
    disabled.with_name("installed").touch()
    calls = []

    async def observe(*args):
        calls.append((not disabled.exists(), args[1:]))
        return _STREAM, [(seen, dict(row if not disabled.exists() else {"liveStatus": "waiting"}, status="loaded",
                                     generation="replaced" if changed and len(calls) == 7 else "same"))
                         for seen, row in _rows()]

    monkeypatch.setattr(resource_live, "_observe", observe)
    monkeypatch.setattr(resource_live, "_wait", lambda *args, **kw: ({"cursor": "c"}, None, {"generation": "same"}))
    args = SimpleNamespace(model="same"), None, "", "key", "marker", _RUN, log, disabled
    if changed:
        with pytest.raises(AssertionError, match="代次"):
            resource_live._pairs(*args)
        return
    resource_live._pairs(*args)
    assert [enabled for enabled, _ in calls] == [True, True, False, False, True, True, False]
    assert len({request for _, request in calls}) == 1
    metrics.compare([(97, 100), (50, 100), (100, 100)], _RUN)
    with pytest.raises(AssertionError):
        metrics.compare([(96, 100), (96, 100), (1000, 100)], _RUN)


def test_source_control_is_scoped_to_the_temporary_supervisor(monkeypatch, tmp_path):
    from vastarmorai_service_manager import analytics_sampler

    calls = []

    class Sampler:
        live = SimpleNamespace(configure=calls.append)
        stopping = SimpleNamespace(is_set=lambda: False)

        def resource_models(self):
            return ["untouched"]

    monkeypatch.setattr(analytics_sampler, "UsageSampler", Sampler)
    original = resource_live.model_presets.environment
    with resource_live._source_control(tmp_path) as disabled:
        assert resource_live.model_presets.environment(tmp_path / "profile")["PYTHONPATH"] == str(disabled.parent)
        hook = disabled.with_name("sitecustomize.py")
        monkeypatch.setattr(sys, "argv", ["-m", "_gateway"])
        runpy.run_path(str(hook))
        sampler = Sampler()
        assert sampler.resource_models() == ["untouched"] and not calls
        monkeypatch.setattr(sys, "argv", ["-m", "_supervisor"])
        runpy.run_path(str(hook))
        assert sampler.resource_models() == ["untouched"]
        disabled.touch()
        sampler.resource_models()
        assert calls == [500, None]
    assert resource_live.model_presets.environment is original
