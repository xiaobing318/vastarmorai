"""Model admission is driven by native demand, independently from global idle detection."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from vastarmorai_mcp_runtime import activity as business
from vastarmorai_service_manager.materials_sync import activity, slot_policy
from vastarmorai_service_manager.materials_sync.slot_policy import Pressure, background_limit


@pytest.mark.parametrize("slots,expected", [
    (1, [1, 0]), (2, [1, 1, 0]), (4, [3, 3, 2, 1, 0]), (7, [5, 5, 5, 4, 3, 2, 1, 0]),
    (8, [6, 6, 6, 5, 4, 3, 2, 1, 0]), (12, [9] * 4 + list(range(8, -1, -1))),
    (16, [12] * 5 + list(range(11, -1, -1))),
])
def test_scaled_reservations(slots, expected):
    assert [background_limit(slots, n) for n in range(slots + 1)] == expected
    assert background_limit(slots, slots + 1) == 0


def sample(events, at):
    return {"embeddingDemand": events[-1][-1] if events else 0, "embeddingEvents": events, "sampledNs": at}


def test_two_listeners_preserve_short_peaks_and_recover_after_three_samples():
    pressure = Pressure("embedding", 8)
    pressure.observe([sample([], 1), sample([], 2)])
    left = [[1, 5, 1], [2, 7, 2], [3, 11, 1], [4, 14, 0]]
    right = [[1, 9, 1], [2, 10, 0]]
    pressure.observe([sample(left[:2], 8), sample(right, 13)])
    assert pressure.foreground == 2 and pressure.limit == 6
    pressure.observe([sample(left, 15), sample(right, 16)])
    assert pressure.foreground == 0 and pressure.limit == 5 and list(pressure.history) == [(9, 5)]
    for index, expected in enumerate([5, 5, 6], 1):
        at = 15 + index * 250_000_000
        pressure.observe([sample(left, at), sample(right, at)])
        assert pressure.limit == expected


def test_short_request_changes_activity_without_reducing_the_budget():
    pressure = Pressure("embedding", 8)
    pressure.observe([sample([], 1)])
    activity = pressure.activity
    rows = [[1, 2, 1], [2, 3, 0]]
    pressure.observe([sample(rows, 4)])
    assert pressure.activity > activity and pressure.foreground == 0
    assert pressure.limit == 6 and not pressure.history
    activity = pressure.activity
    pressure.observe([sample(rows, 5)])
    assert pressure.activity == activity


def test_repeated_short_peaks_restart_recovery():
    pressure = Pressure("embedding", 8)
    pressure.observe([sample([], 1)])
    rows = []
    for step in range(5):
        at = 250_000_000 * (step + 1)
        for count in (1, 2, 3, 2, 1, 0):
            rows.append([len(rows) + 1, at - 100 + len(rows), count])
        pressure.observe([sample(rows, at)])
        assert pressure.limit == 5 and not pressure.foreground
    assert len(pressure.history) == 1
    for index, expected in enumerate([5, 5, 6], 1):
        pressure.observe([sample(rows, at + 250_000_000 * index)])
        assert pressure.limit == expected


def test_waiting_is_a_subset_not_additional_demand():
    pressure = Pressure("embedding", 8)
    samples = [dict(sample([[1, 2, 1]], 5), embeddingWaiting=1) for _ in range(2)]
    pressure.observe(samples)
    assert pressure.waiting == pressure.foreground == 2 and pressure.limit == 6 and pressure.suspended
    samples[0]["embeddingWaiting"] = 0
    pressure.observe(samples)
    assert pressure.waiting == 1 and pressure.foreground == 2
    samples[0]["embeddingWaiting"] = 2
    with pytest.raises(ValueError):
        pressure.observe(samples)


def test_later_listener_seals_before_its_demand_reaches_the_watermark():
    pressure = Pressure("embedding", 8)
    pressure.observe([sample([], 1), sample([], 2)])
    events = [[1, 5, 1]]
    pressure.observe([sample([], 4), dict(sample(events, 6), embeddingWaiting=1)])
    assert pressure.suspended and pressure.foreground == pressure.waiting == 0
    # Back-to-back polls do not count as spaced observations. A new waiter
    # restarts the entire clear window, even when the budget never changes.
    for step, waiting in ((1, 0), (2, 0), (3, 1), (4, 0), (5, 0), (6, 0)):
        at = 6 + step * 250_000_000
        for _ in range(2):
            pressure.observe([sample([], at), dict(sample(events, at), embeddingWaiting=waiting)])
            assert pressure.foreground == 1 and pressure.waiting == waiting
            assert pressure.suspended == (step != 6)
    assert pressure.limit == 6 and not pressure.history


def test_disjoint_peaks_and_gap():
    pressure = Pressure("embedding", 8)
    pressure.observe([sample([], 1), sample([], 2)])
    left = [[1, 5, 1], [2, 7, 2], [3, 11, 1], [4, 14, 0]]
    pressure.observe([sample(left, 20), sample([[1, 15, 1], [2, 16, 0]], 21)])
    assert pressure.limit == 6 and not pressure.history
    with pytest.raises(ValueError):
        pressure.observe([sample([[6, 21, 2]], 24), sample([], 25)])


def test_same_tick_retains_serial_peak_and_rejects_rewritten_history():
    pressure = Pressure("embedding", 2)
    pressure.observe([sample([], 1)])
    pressure.observe([sample([[1, 2, 1], [2, 2, 2], [3, 2, 1]], 3)])
    assert pressure.foreground == 1 and pressure.limit == 0
    with pytest.raises(ValueError, match="changed"):
        pressure.observe([sample([[3, 2, 0]], 4)])


def peers(monkeypatch):
    gateway = business.BusinessActivity(role="main")
    mcp = business.BusinessActivity(role="embedding")
    targets = (type("Endpoint", (), {"record": staticmethod(dict)})(),
               type("Reader", (), {"database_reader": True})())
    monkeypatch.setattr(activity, "_targets", lambda manager: (1, targets))
    monkeypatch.setattr(activity.processes, "is_alive", lambda process: True)

    async def probe(self, endpoints):
        snapshot = gateway.snapshot()
        return [dict(snapshot, routeGeneration=1, foregroundSlots=list(range(snapshot["mainDemand"])), mainDrain=False,
                     leaseWave=0, backgroundSlots=[]), mcp.snapshot()]

    monkeypatch.setattr(activity.ActivityProbe, "_probe", probe)
    return gateway, mcp


@pytest.fixture
def tick(monkeypatch):
    now = time.monotonic_ns()
    clock = SimpleNamespace(monotonic_ns=lambda: now)
    monkeypatch.setattr(activity, "time", clock)
    monkeypatch.setattr(slot_policy, "time", clock)
    monkeypatch.setattr(business, "monotonic_ns", clock.monotonic_ns)

    def advance(ms=250):
        nonlocal now
        now += ms * 1_000_000

    return advance


async def test_started_phase_keeps_unused_quota_but_a_full_stop_requires_idle(monkeypatch, tick):
    gateway, mcp = peers(monkeypatch)
    probe = activity.ActivityProbe(None)
    probe.bind(SimpleNamespace(parallel=8, set_pressure=lambda *args, **kwargs: None))
    assert await probe.ready(0)
    gateway.enter()
    mcp.enter()
    for _ in range(2):
        gateway.demand(1)
    assert await probe.ready(5) and probe.limit == 6
    for width in range(5, 0, -1):
        gateway.demand(1)
        assert await probe.ready(0) and probe.limit == width
    stamp, _ = gateway.demand(1)
    assert not await probe.ready(0) and probe.limit == 0 and probe.pressure_ns == stamp and not probe.suspended
    for _ in range(8):
        gateway.demand(-1)
    gateway.leave()
    mcp.leave()
    assert not await probe.ready(0)
    tick(4999)
    assert not await probe.ready(0)
    tick(1)
    assert await probe.ready(0) and probe.limit == 6
    await probe.close()


async def test_sixteen_foreground_requests_restart_full_idle_from_last_producer_retirement(monkeypatch, tick):
    gateway, _ = peers(monkeypatch)
    probe = activity.ActivityProbe(None)
    updates = []
    probe.bind(SimpleNamespace(parallel=8, set_pressure=lambda *a, **kw: updates.append((a, kw))))
    read = probe._probe

    async def sample(targets):
        main, mcp = await read(targets)
        demand = main["mainDemand"]
        main.update(foregroundSlots=[0, 1] if demand == 16 else [], mainDrain=bool(demand),
                    mainPending=demand == 1, mainWaiting=0)
        return [main, mcp]

    probe._probe = sample
    probe._reconcile = AsyncMock()
    assert await probe.ready(0)
    gateway.enter()
    for _ in range(16):
        gateway.demand(1)
    assert not await probe.ready(30)
    assert updates[-1] == ((0, 16, 0), dict(suspended=False, activity=probe._pressure.activity))
    # A broken connection can end the last HTTP request while a native
    # producer still occupies a slot. Its retirement is the true idle edge.
    gateway.leave()
    for _ in range(15):
        gateway.demand(-1)
    for delay in (250, 250, 250, 31_000):
        tick(delay)
        assert not await probe.ready(30)
    probe._reconcile.assert_awaited()
    gateway.demand(-1)
    for delay in (250, 250, 250, 29_249):
        tick(delay)
        assert not await probe.ready(30)
    tick(1)
    assert await probe.ready(30) and probe.limit == 6
    await probe.close()


def test_embedding_observes_short_requests_during_a_blocking_batch(monkeypatch):
    gateway, mcp = peers(monkeypatch)
    gate = activity.IdleGate(None)
    try:
        gate.set_parallel(8)
        assert gate.ready(0) and gate.limit == 6
        gateway.enter()
        for _ in range(3):
            stamp, _ = mcp.demand(1)
        for _ in range(3):
            mcp.demand(-1)
        deadline = time.monotonic() + 2
        while not gate.pressure_ns and time.monotonic() < deadline:
            time.sleep(.01)
        assert gate.pressure_history == ((stamp, 5),)
        assert gate.limit == 5 and gate.foreground == 0
        gate.pause()
        assert not gate.ready(0) and not gate.limit
        gate.reset()
        assert not gate.ready(0)
        gateway.leave()
        assert not gate.ready(0) and gate.ready(0)
    finally:
        gate.close()


def test_official_index_handoff_needs_consistent_readers_and_live_samples(monkeypatch):
    peers(monkeypatch)
    original = activity.ActivityProbe._probe
    tokens = ["a" * 64, ""]
    custom = business.BusinessActivity(role="embedding")

    async def observe(self, targets):
        gateway, mcp = await original(self, targets)
        return [gateway, *(dict(mcp, officialIndex=token) for token in tokens), custom.snapshot()]

    targets = (*activity._targets(None)[1], SimpleNamespace(database_reader=True),
               SimpleNamespace(database_reader=False))
    monkeypatch.setattr(activity, "_targets", lambda _: (1, targets))
    monkeypatch.setattr(activity.ActivityProbe, "_probe", observe)
    gate = activity.IdleGate(None)
    try:
        gate.set_parallel(8)
        assert gate.ready(0) and not gate.readers_ready(tokens[0])
        tokens[1] = tokens[0]
        custom.demand(1)
        assert gate.ready(0) and gate.readers_ready(tokens[0])
        assert gate.foreground == 1
        tokens[1] = "b" * 64
        assert gate.ready(0) and not gate.readers_ready(tokens[0])
        gate.reset()
        assert not gate.readers_ready(tokens[0])
    finally:
        gate.close()


def test_embedded_waiter_yields_then_recovers_during_ongoing_business(monkeypatch):
    gateway, mcp = peers(monkeypatch)
    gate = activity.IdleGate(None)
    try:
        gate.set_parallel(8)
        assert gate.ready(0)
        gateway.enter()
        _, ticket = mcp.demand(1, waiting=True)
        assert not gate.ready(30) and gate.suspended and not gate.limit
        assert gate.foreground == gate.waiting == 1
        mcp.submitted([ticket])
        assert not gate.ready(30)
        deadline = time.monotonic() + 3
        while gate.suspended and time.monotonic() < deadline:
            time.sleep(.01)
        assert gate.ready(30) and gate.limit == 6 and not gate.waiting
        assert gateway.active and gate.foreground == 1
    finally:
        gate.close()


def test_lost_native_probe_restarts_continuous_idle_even_without_new_business(monkeypatch, tick):
    peers(monkeypatch)
    gate = activity.IdleGate(None)
    try:
        gate.set_parallel(8)
        assert gate.ready(0)
        gate.pause(unavailable=True)
        assert not gate.limit
        tick()
        assert not gate.ready(30)
        tick(29999)
        assert not gate.ready(30)
        tick(1)
        assert gate.ready(30)
    finally:
        gate.close()


@pytest.mark.parametrize("reason", ["native", "waiting", "unassigned"])
async def test_partial_pressure_seals_only_until_three_confirmations(monkeypatch, reason, tick):
    gateway, _ = peers(monkeypatch)
    probe = activity.ActivityProbe(None)
    updates = []
    probe.bind(SimpleNamespace(parallel=8, set_pressure=lambda *a, **kw: updates.append((a, kw))))
    assert await probe.ready(0)
    read = probe._probe

    blocked = True

    async def queued(targets):
        samples = await read(targets)
        samples[0].update(mainDrain=blocked and reason == "native", leaseWave=probe.wave,
                          mainWaiting=int(blocked and reason == "waiting"))
        if blocked:
            samples[0]["foregroundSlots"].pop()
        return samples

    probe._probe = queued
    probe.wave = time.monotonic_ns()
    for _ in range(3):
        gateway.demand(1)
    assert not await probe.ready(0) and probe.limit == 0 and probe.suspended and probe.shared
    assert probe.native_queue == (reason == "native")
    assert updates[-1] == ((0, 3, int(reason == "waiting")), dict(suspended=True, activity=probe._pressure.activity))
    await probe.release_wave(probe.wave)
    assert not probe.native_queue
    assert not await probe.ready(30) and probe.limit == 0
    blocked = False
    for _ in range(2):
        tick()
        assert not await probe.ready(30) and probe.suspended
    tick()
    assert await probe.ready(30) and probe.limit == 5 and not probe.suspended
    assert updates[-1] == ((5, 3, 0), dict(suspended=False, activity=probe._pressure.activity))
    await probe.close()


async def test_native_queue_report_fences_inflight_authorization(monkeypatch, tick):
    peers(monkeypatch)
    probe = activity.ActivityProbe(None)
    probe.bind(SimpleNamespace(parallel=8, set_pressure=lambda *a, **kw: None))
    assert await probe.ready(0)
    probe.wave = 5
    probe._lease.shared = True

    async def grant(*args):
        probe.defer_wave()
        return 42, 50

    monkeypatch.setattr(probe._lease, "authorize", grant)
    assert not await probe.authorize_wave(5, 7)
    assert probe.suspended and not probe.native_queue
    await probe.release_wave(5)
    for ready in (False, False, True):
        tick()
        assert await probe.ready(30) == ready
    await probe.close()


@pytest.mark.parametrize("fault", ["", "paused", "route", "replaced", "wave"])
async def test_final_grant_rechecks_generation_and_wave_after_await(monkeypatch, fault):
    peers(monkeypatch)
    probe = activity.ActivityProbe(None)
    probe.bind(SimpleNamespace(parallel=8, set_pressure=lambda *a, **kw: None))
    assert await probe.ready(0)
    probe.wave = 5
    probe._lease.shared = True

    async def grant(*args):
        if fault == "paused":
            probe.pause()
        elif fault == "route":
            monkeypatch.setattr(activity, "_targets", lambda m: (2, probe._sampled_targets))
        elif fault == "replaced":
            monkeypatch.setattr(activity, "_targets", lambda m: (1, (object(), object())))
        elif fault == "wave":
            probe.wave += 1
        return 42, 50

    authorize = AsyncMock(side_effect=grant)
    monkeypatch.setattr(probe._lease, "authorize", authorize)
    assert await probe.authorize_wave(4, 7) is None
    assert await probe.authorize_wave(5, 7) == (None if fault else (42, 50))
    authorize.assert_awaited_once_with(1, 5, 7)
    await probe.close()


@pytest.mark.parametrize("command", ["reserve", "authorize", "trim"])
async def test_intervening_lease_snapshot_seals_before_next_poll(monkeypatch, command):
    gateway, _ = peers(monkeypatch)
    probe = activity.ActivityProbe(SimpleNamespace(route_generation=1))
    updates = []
    probe.bind(SimpleNamespace(parallel=8, set_pressure=lambda *a, **kw: updates.append((a, kw))))
    assert await probe.ready(0)
    held = [7, 6]

    async def reply(*, wave, lease=None):
        if lease and "release" in lease:
            held.remove(6)
        snapshot = gateway.snapshot()
        return dict(snapshot, routeGeneration=1, leaseWave=0 if command == "reserve" else wave,
                    mainDrain=command == "trim" and bool(snapshot["mainDemand"]),
                    mainWaiting=int(command != "trim" and bool(snapshot["mainDemand"])),
                    foregroundSlots=[], backgroundSlots=held.copy(), authorizedNs=0)

    probe._peers[probe._sampled_targets[0]] = SimpleNamespace(business_activity=reply, close=AsyncMock())
    if command == "reserve":
        gateway.demand(1)
    slots = await probe.reserve_wave(5, "model", (123, 456, 1.), 8, range(8), 2)
    if command == "reserve":
        assert slots == []
    else:
        assert slots == held
        gateway.demand(1)
        if command == "authorize":
            assert not await probe.authorize_wave(5, 7)
        else:
            assert await probe.trim_wave(5, [6])
            assert probe.native_queue
    assert not probe.limit and probe.suspended
    assert updates[-1] == ((0, 1, int(command != "trim")), dict(suspended=True, activity=probe._pressure.activity))
    await probe.release_wave(5)
    gateway.demand(-1)
    assert not await probe.ready(0) and probe.suspended
    await probe.close()


async def test_only_probe_time_counts_toward_the_wave_deadline(monkeypatch):
    peers(monkeypatch)
    probe = activity.ActivityProbe(None)
    probe.bind(SimpleNamespace(parallel=8, set_pressure=lambda *a, **kw: None))
    async with probe._lock:
        queued = asyncio.create_task(probe.ready_wave())
        await asyncio.sleep(.3)
    assert await queued
    probe._probe = lambda targets: asyncio.sleep(1)
    with pytest.raises(TimeoutError):
        await probe.ready_wave()
    assert not probe.limit and not probe.suspended
    await probe.close()
