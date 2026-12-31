"""Model admission is driven by native demand, independently from global idle detection."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from vastarmorai_mcp_runtime.activity import BusinessActivity
from vastarmorai_service_manager.materials_sync import activity
from vastarmorai_service_manager.materials_sync.slot_policy import Pressure, background_limit


@pytest.mark.parametrize("slots,expected", [
    (1, [1, 0]), (2, [1, 1, 0]), (4, [3, 3, 1, 1, 0]),
    (8, [6, 6, 6, 3, 3, 3, 0, 0, 0]), (12, [9] * 4 + [4] * 5 + [0] * 4),
    (16, [12] * 5 + [6] * 6 + [0] * 6),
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
    assert pressure.foreground == 0 and pressure.limit == 3 and list(pressure.history) == [(9, 3)]
    for index, expected in enumerate([3, 3, 6], 1):
        at = 15 + index * 250_000_000
        pressure.observe([sample(left, at), sample(right, at)])
        assert pressure.limit == expected


def test_repeated_short_peaks_restart_recovery():
    pressure = Pressure("embedding", 8)
    pressure.observe([sample([], 1)])
    rows = []
    for step in range(5):
        at = 250_000_000 * (step + 1)
        for count in (1, 2, 3, 2, 1, 0):
            rows.append([len(rows) + 1, at - 100 + len(rows), count])
        pressure.observe([sample(rows, at)])
        assert pressure.limit == 3 and not pressure.foreground
    assert len(pressure.history) == 1
    for index, expected in enumerate([3, 3, 6], 1):
        pressure.observe([sample(rows, at + 250_000_000 * index)])
        assert pressure.limit == expected


def test_waiting_is_a_subset_not_additional_demand():
    pressure = Pressure("embedding", 8)
    samples = [dict(sample([[1, 2, 1]], 5), embeddingWaiting=1) for _ in range(2)]
    pressure.observe(samples)
    assert pressure.waiting == pressure.foreground == 2 and pressure.limit == 6
    samples[0]["embeddingWaiting"] = 0
    pressure.observe(samples)
    assert pressure.waiting == 1 and pressure.foreground == 2
    samples[0]["embeddingWaiting"] = 2
    with pytest.raises(ValueError):
        pressure.observe(samples)


def test_disjoint_peaks_and_gap():
    pressure = Pressure("embedding", 8)
    pressure.observe([sample([], 1), sample([], 2)])
    left = [[1, 5, 1], [2, 7, 2], [3, 11, 1], [4, 14, 0]]
    pressure.observe([sample(left, 20), sample([[1, 15, 1], [2, 16, 0]], 21)])
    assert pressure.limit == 6 and not pressure.history
    with pytest.raises(ValueError):
        pressure.observe([sample([[6, 21, 2]], 24), sample([], 25)])


def peers(monkeypatch):
    gateway = BusinessActivity(role="main")
    mcp = BusinessActivity(role="embedding")
    targets = (type("Endpoint", (), {"record": staticmethod(dict)})(), object())
    monkeypatch.setattr(activity, "_targets", lambda manager: (1, targets))
    monkeypatch.setattr(activity.processes, "is_alive", lambda process: True)

    async def probe(self, endpoints):
        return [dict(gateway.snapshot(), routeGeneration=1, foregroundSlots=[], mainDrain=False,
                     leaseWave=0, backgroundSlots=[]), mcp.snapshot()]

    monkeypatch.setattr(activity.ActivityProbe, "_probe", probe)
    return gateway, mcp


async def test_started_phase_keeps_unused_quota_but_a_full_stop_requires_idle(monkeypatch):
    gateway, mcp = peers(monkeypatch)
    probe = activity.ActivityProbe(None)
    probe.bind(SimpleNamespace(parallel=8, set_pressure=lambda n, f, waiting=0: None))
    assert await probe.ready(0)
    gateway.enter()
    mcp.enter()
    for _ in range(2):
        gateway.demand(1)
    assert await probe.ready(5) and probe.limit == 6
    gateway.demand(1)
    assert await probe.ready(0) and probe.limit == 3
    for _ in range(3):
        stamp, _ = gateway.demand(1)
    assert not await probe.ready(0) and probe.limit == 0 and probe.pressure_ns == stamp
    for _ in range(6):
        gateway.demand(-1)
    gateway.leave()
    mcp.leave()
    assert not await probe.ready(0)
    assert not await probe.ready(0)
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
        assert gate.pressure_history == ((stamp, 3),)
        assert gate.limit == 3 and gate.foreground == 0
        gate.pause()
        assert not gate.ready(0) and not gate.limit
        gate.reset()
        assert not gate.ready(0)
        gateway.leave()
        assert not gate.ready(0) and gate.ready(0)
    finally:
        gate.close()


async def test_full_native_pool_seals_only_the_current_wave_at_partial_pressure(monkeypatch):
    gateway, _ = peers(monkeypatch)
    probe = activity.ActivityProbe(None)
    probe.bind(SimpleNamespace(parallel=8, set_pressure=lambda n, f, waiting=0: None))
    assert await probe.ready(0)
    read = probe._probe

    native = True

    async def queued(targets):
        samples = await read(targets)
        samples[0].update(mainDrain=native, leaseWave=probe.wave)
        return samples

    probe._probe = queued
    probe.wave = time.monotonic_ns()
    for _ in range(3):
        gateway.demand(1)
    assert not await probe.ready(0) and probe.limit == 3 and probe.native_queue and probe.shared
    await probe.release_wave(probe.wave)
    assert not probe.native_queue
    assert not await probe.ready(5) and probe.limit == 3
    gateway.demand(-1)
    native = False
    assert await probe.ready(5) and probe.limit == 3
    await probe.close()
