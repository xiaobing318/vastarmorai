"""Live monitoring is optional. No counter, completion or credential crosses a revoked worker boundary."""
import asyncio
from collections import Counter
from datetime import UTC
import os
import time
from types import SimpleNamespace

import httpx
import pytest

from vastarmorai_service_manager import analytics_sampler, processes, resource_live
from vastarmorai_service_manager.resource_live import LiveObserver, Target


def target(number=1, reason=None):
    return Target((8000 + number, number + 1, 5.0), f"generation{number}", 1, reason)


def snapshot(observer, name="model", generation="generation1"):
    row = dict(name=name, generation=generation, status="loaded", role="main")
    with observer.publication([row]):
        return row


@pytest.fixture
def observer(monkeypatch):
    instance = LiveObserver(processes.identity(os.getpid()))
    instance.configure(100)
    monkeypatch.setattr(instance, "alive", lambda _: True)
    return instance


@pytest.mark.parametrize("interval", [100, 500, 3000, 3100, 5000])
def test_period_switch_discards_late_observation_and_restarts_deltas(observer, interval):
    observer.configure(200)
    now = time.monotonic()
    observer.reconcile({"model": target()}, now)
    stream = observer._streams["model"]
    observer.configure(interval)
    with pytest.raises(TimeoutError):
        observer._publish(stream, [{"id": 0, "is_processing": False}], time.time(), now, now + 1)
    row = snapshot(observer)
    assert row["liveStatus"] == "waiting" and row["liveIntervalMs"] == interval and "liveAt" not in row
    current = observer._streams["model"]
    observer.reconcile({"model": target()}, now)
    assert observer._streams["model"] is current
    observer.reconcile({"model": target(2)}, now)
    assert snapshot(observer)["liveStatus"] == "unverified"
    assert not observer._current(current, now + 1)


@pytest.mark.parametrize("reason", ["disabled", "unverified", "sleep", "unsafe"])
def test_restricted_workers_never_compete_for_slots(observer, reason):
    observer.reconcile({"model": target(), "other": target(2, reason)}, time.monotonic())
    assert list(observer._streams) == ["model"]
    assert snapshot(observer)["liveIntervalMs"] == 100
    assert snapshot(observer, "other", "generation2")["liveStatus"] == reason
    observer.revoke("model")
    assert not observer._streams


async def test_slow_models_share_the_budget_and_remain_fair(observer, monkeypatch):
    calls = Counter()
    starts, active = [], set()
    all_sampled = asyncio.Event()
    maximum = 0

    async def request(client, name, valid):
        nonlocal maximum
        assert valid() and name not in active
        active.add(name)
        calls[name] += 1
        starts.append(time.monotonic())
        maximum = max(maximum, len(active))
        try:
            if name != "fast":
                await asyncio.sleep(.42)
            if len(calls) == 3 and min(calls.values()) >= 3:
                all_sampled.set()
            return [{"id": 0, "is_processing": False}], time.time(), time.monotonic()
        finally:
            active.remove(name)

    monkeypatch.setattr(resource_live, "read_slots", request)
    observer.reconcile({"a": target(), "b": target(2), "fast": target(3)}, time.monotonic())
    assert snapshot(observer, "a")["liveIntervalMs"] == 300
    loop = asyncio.create_task(observer.run(None))
    try:
        await asyncio.wait_for(all_sampled.wait(), 5)
        assert maximum == 2 and min(calls.values()) >= 3
        assert all(starts[i + 10] - start >= .99 for i, start in enumerate(starts[:-10]))
        assert snapshot(observer, "fast", "generation3")["liveUsed"] == 0
    finally:
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)
    assert not active


async def test_revocation_cancels_inflight_read_and_rejects_late_eof(observer, monkeypatch):
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def request(client, name, valid):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            assert not valid()
            cancelled.set()
            return [{"id": 0, "is_processing": False}], time.time(), time.monotonic()

    monkeypatch.setattr(resource_live, "read_slots", request)
    observer.reconcile({"model": target()}, time.monotonic())
    loop = asyncio.create_task(observer.run(None))
    try:
        await asyncio.wait_for(started.wait(), 2)
        await asyncio.to_thread(observer.configure, None)
        await asyncio.wait_for(cancelled.wait(), 2)
        assert "liveAt" not in snapshot(observer)
    finally:
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)


@pytest.mark.parametrize("code", [403, 404, 500])
async def test_permission_loss_and_transient_error(observer, monkeypatch, code):
    async def failure(*args):
        raise httpx.HTTPStatusError("private", request=httpx.Request("GET", "http://example.test"),
                                    response=httpx.Response(code))

    monkeypatch.setattr(resource_live, "read_slots", failure)
    now = time.monotonic()
    observer.reconcile({"model": target()}, now)
    stream = observer._streams["model"]
    stream.last_start = now
    await observer._poll(None, stream)
    observer.reconcile({"model": target()}, now)
    row = snapshot(observer)
    assert "private" not in str(row)
    if code == 500:
        assert row["liveStatus"] == "error" and now + .2 <= stream.due <= time.monotonic() + 5
    else:
        assert row["liveStatus"] == "disabled" and not observer._streams
        observer.revoke()
        observer.reconcile({}, now)
        observer.reconcile({"model": target()}, now)
        assert snapshot(observer)["liveStatus"] == "disabled" and not observer._streams
    observer.reconcile({"model": target(2)}, now)
    assert snapshot(observer, generation="generation2")["liveStatus"] == "waiting"


async def test_slot_http_requires_the_router_even_without_a_key(monkeypatch):
    sampler = analytics_sampler.UsageSampler(None, "http://127.0.0.1:9999", processes.identity(os.getpid()), "run")
    calls = []

    def denied(record, local, peer, router_only):
        calls.append(router_only)
        return False

    class Stream:
        closed = False

        def get_extra_info(self, name):
            return "127.0.0.1", 9999 if name == "server_addr" else 1

        async def aclose(self):
            self.closed = True

    monkeypatch.setattr(analytics_sampler, "_owned_connection", denied)
    async with httpx.AsyncClient(base_url=sampler.url) as client:
        def request(path):
            return client.build_request("GET", path, extensions={"live_valid": lambda: True})

        for path in ("/slots", "/slots?model=a&autoload=true", "/models?model=a&autoload=false",
                     "http://localhost:9999/slots?model=a&autoload=false", "/slots?model=a&model=b&autoload=false"):
            with pytest.raises(ValueError):
                await sampler._authorize_slots(request(path))
        req = request("/slots?model=a&autoload=false")
        await sampler._authorize_slots(req)
        stream = Stream()
        with pytest.raises(ValueError, match="ownership"):
            await req.extensions["trace"]("connection.connect_tcp.complete", {"return_value": stream})
        assert stream.closed and calls == [True] * 3


@pytest.mark.parametrize("kind, status", [
    ("model_remove", None), ("models_reload", None), ("status_change", "loading"),
    ("model_status", "unloaded"), ("status_change", "sleeping"),
])
async def test_native_events_immediately_fence_workers(observer, kind, status):
    sampler = analytics_sampler.UsageSampler(None, "http://127.0.0.1:9999", processes.identity(os.getpid()), "run")
    sampler.live = observer
    sampler.wakeup = asyncio.Event()
    now = time.monotonic()
    observer.reconcile({"model": target(), "other": target(2)}, now)
    stream = observer._streams["model"]
    sampler._model_event({"event": kind, "model": "*" if kind == "models_reload" else "model",
                          "data": {"status": status}})
    assert ("other" in observer._streams) == (kind != "models_reload")
    assert not observer._current(stream, now + 1)
    assert snapshot(observer)["liveStatus"] == "unverified"


async def test_observer_close_error_is_independent_of_final_accounting(monkeypatch):
    sampler = analytics_sampler.UsageSampler(None, "http://127.0.0.1:9999", processes.identity(os.getpid()), "run")
    active = asyncio.Event()
    checks = []

    async def observe():
        active.set()
        try:
            await asyncio.Event().wait()
        finally:
            raise OSError("injected close error")

    async def sample(client, *, final=False):
        await active.wait()
        checks.append(final)
        sampler.stopping.set()

    async def events(client):
        await asyncio.Event().wait()

    sampler.store = SimpleNamespace(zone=UTC)
    monkeypatch.setattr(sampler, "_observe_live", observe)
    monkeypatch.setattr(sampler, "_sample", sample)
    monkeypatch.setattr(sampler, "_events", events)
    await asyncio.wait_for(sampler._monitor(), 2)
    assert checks == [False, True]


def test_late_publication_after_stalled_accounting_cannot_survive_deadline(observer, monkeypatch):
    clock = 100
    monkeypatch.setattr(resource_live.resource_models, "monotonic", lambda: clock)
    observer.reconcile({"model": target()}, clock)
    stream = observer._streams["model"]
    clock += 1.01
    with pytest.raises(TimeoutError):
        observer._publish(stream, [{"id": 0, "is_processing": False}], time.time(), 100.1, 101)
    assert "liveAt" not in snapshot(observer)
