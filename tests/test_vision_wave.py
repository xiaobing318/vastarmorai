"""Fixed-wave GPU scheduling with a controllable, in-memory SmartXH transport."""

import asyncio
from functools import partial
import logging
import time
from types import SimpleNamespace

import httpx
import pytest

from tests.fixtures.vision_wave import server
from tests.fixtures.vision_policy import trial
from tests.vision_telemetry import LiveSample
from vastarmorai_service_manager.materials_sync import vision, vision_model as model, vision_wave as wave
from vastarmorai_service_manager.materials_sync.vision import _Pause, _Unreleased
from vastarmorai_service_manager.materials_sync.vision_execution import capture


def _share(trial, foreground=(0, 1)):
    """Model the verified gateway grant with disjoint, potentially non-contiguous foreground leases."""
    server = trial.server
    server.foreground_slots = set(foreground)
    server.rows = {
        slot: dict(id=slot, is_processing=slot in foreground, id_task=100 + slot, n_ctx=32768, n_prompt_tokens=0)
        for slot in range(8)
    }
    server.streaming = [asyncio.Event() for _ in server.rows]
    server.finish = [asyncio.Event() for _ in server.rows]
    for event in server.streaming:
        event.set()
    capacity = trial.vision.capacity
    capacity.testing = True
    capacity.profile = SimpleNamespace(parallel=8, kv_unified=False)
    capacity.limit = capacity.target = 6
    capacity.latest = LiveSample()
    capacity.tiers = {i: dict(vram=[0], foreground=[0], ram=0, cpu=1, tokens=8192) for i in range(2, 7)}
    server.supports_shared = True
    server.native_queue = False
    server.sampled_pressure = 0
    server.limit = 6
    server.pressure_ns = server.wave = 0
    server.pressure_history = ()
    server.reservations, server.returned = [], []
    server.authorized = []

    async def reserve(wave_id, name, worker, total, free, width):
        assert not server.wave and worker == server.worker and total == 8
        if server.reservations:
            return []  # Exercise the later requeue without recycling the mock's one-shot slots.
        server.wave, server.shared = wave_id, True
        slots = sorted(set(free) - server.foreground_slots, reverse=True)[:width]
        server.reservations.append(slots)
        return slots

    async def trim(wave_id, slots):
        assert wave_id == server.wave
        assert not any(server.rows[s]["is_processing"] for s in slots)
        server.returned.append(set(slots))
        return True

    async def authorize(wave_id, slot):
        assert wave_id == server.wave
        assert slot in server.reservations[0] and slot not in server.authorized
        if server.native_queue or not server.limit:
            return None
        server.authorized.append(slot)
        stamp = time.monotonic_ns()
        return stamp, stamp + 1_100_000_000

    async def release(wave_id, *, abandon, invalidate=False):
        if server.wave == wave_id:
            server.abandoned = abandon
            server.invalidated = invalidate
            server.wave, server.shared = 0, False

    async def ready(_):
        server.sampled_pressure = server.pressure_ns
        limit = 0 if server.native_queue else server.limit
        capacity.set_pressure(limit, len(server.foreground_slots))
        return limit > 0

    server.reserve_wave, server.trim_wave, server.release_wave = reserve, trim, release
    server.ready = ready
    server.ready_wave = lambda: server.ready(0)
    server.authorize_wave = authorize
    server.defer_wave = lambda: _pressure(server, 0)
    return server


def _pressure(server, limit):
    server.limit = limit
    server.pressure_ns = time.monotonic_ns()
    server.pressure_history += ((server.pressure_ns, limit),)


async def test_shared_full_wave_survives_both_thresholds_native_queue_and_slot_reuse(trial):
    server = _share(trial, foreground=(3, 6))
    tasks = [trial.submit() for _ in range(6)]
    await server.wait(lambda: len(server.issued) == 6 and all(r["accepted"] for r in server.status()["requests"]))
    assert server.issued == [7, 5, 4, 2, 1, 0]
    assert all(r["is_processing"] for r in server.rows.values())
    server.native_queue = True
    for limit, queued in [(3, 1), (0, 4)]:
        server.deferred = queued
        _pressure(server, limit)
        await server.wait(lambda: server.sampled_pressure == server.pressure_ns)
        assert not server.ended and not server.returned and server.status()["active"] == 6
    server.finish[5].set()
    await server.wait(lambda: server.status()["active"] == 5 and 5 in server.ended)
    # Native allocation after the background stream finished is not a new
    # background lease. It must not trigger cancellation of the other five.
    server.rows[5].update(is_processing=True, id_task=505)
    server.finish[4].set()
    before = len(server.observations)
    await server.wait(lambda: len(server.observations) > before)
    assert server.status()["active"] == 4
    for slot in server.issued:
        server.finish[slot].set()
    assert await asyncio.gather(*tasks) == list("754210")
    assert not server.abandoned and not server.vision.unreleased and not server.wave
    assert not server.returned and not server.status()["cancelled"]
    assert {i for i, row in server.rows.items() if row["is_processing"]} == {3, 5, 6}


async def test_shared_reuse_before_terminal_frame_stops_charging_the_original_prompt(trial, monkeypatch):
    server = _share(trial)
    guard = server.vision.capacity.guard
    reused = asyncio.Event()

    def monitor(rows, costs, slots):
        if rows[7].get("id_task") == 707:
            assert 7 not in slots
            reused.set()
        return guard(rows, costs, slots)

    monkeypatch.setattr(server.vision.capacity, "guard", monitor)
    tasks = [trial.submit() for _ in range(6)]
    await server.wait(lambda: len(server.issued) == 6 and all(r["accepted"] for r in server.status()["requests"]))
    server.native_queue = True
    _pressure(server, 0)
    # The native worker has already reassigned slot 7. Its old SSE response
    # can still be arriving while the new foreground prompt fills the slot.
    server.rows[7].update(id_task=707, n_prompt_tokens=31000)
    server.finish[6].set()
    await server.wait(reused.is_set)
    assert server.status()["active"] == 5 and not server.status()["cancelled"]
    for slot in server.issued:
        server.finish[slot].set()
    assert await asyncio.gather(*tasks) == list("765432")
    assert not server.abandoned and not server.vision.unreleased


@pytest.mark.parametrize("submitted,limit,expected", [(2, 3, 3), (4, 3, 4), (2, 0, 2), (6, 0, 6)])
async def test_shared_reduction_only_seals_unsubmitted_tail_during_prefill(trial, submitted, limit, expected):
    server = _share(trial)
    slot = 8 - submitted
    server.prefill[slot] = asyncio.Event()
    tasks = [trial.submit() for _ in range(6)]
    await server.wait(lambda: len(server.issued) == submitted)
    _pressure(server, limit)
    await server.wait(lambda: server.sampled_pressure == server.pressure_ns)
    assert not server.ended
    assert server.returned == ([set(range(2, 8 - expected))] if expected < 6 else [])
    server.prefill[slot].set()
    await server.wait(lambda: len(server.issued) == expected)
    for event in server.finish:
        event.set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert results[:expected] == list("765432"[:expected])
    assert all(isinstance(result, _Pause) for result in results[expected:])
    assert len(server.issued) == expected and not server.status()["cancelled"]
    assert not server.abandoned and not server.vision.unreleased


async def test_shared_native_allocation_seals_pending_slots_even_in_partial_tier(trial):
    server = _share(trial)
    server.prefill[7] = asyncio.Event()
    tasks = [trial.submit() for _ in range(6)]
    await server.wait(lambda: server.issued == [7])
    server.native_queue = True
    server.rows[6].update(is_processing=True, id_task=606)
    server.deferred = 2
    _pressure(server, 3)
    await server.wait(lambda: server.sampled_pressure == server.pressure_ns)
    before = len(server.observations)
    server.prefill[7].set()
    await server.wait(lambda: len(server.observations) > before)
    server.finish[7].set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert results[0] == "7" and all(isinstance(result, _Pause) for result in results[1:])
    await server.wait(lambda: server.ended == [7])
    assert server.issued == server.ended == [7] and server.rows[6]["is_processing"]
    assert not server.status()["cancelled"] and not server.vision.unreleased


async def test_shared_native_slot_snapshot_can_precede_the_gateway_notification(trial, monkeypatch):
    server = _share(trial)
    snapshot, ready, guard = model.slot_snapshot, server.ready, server.vision.capacity.guard
    charges = []

    async def allocate(client):
        if server.issued:
            server.rows[6].update(is_processing=True, id_task=606, n_prompt_tokens=31000)
        return await snapshot(client)

    async def notify(seconds):
        if server.rows[6]["is_processing"]:
            server.native_queue = True
        return await ready(seconds)

    def monitor(rows, costs, slots):
        if rows[6].get("id_task") == 606:
            charges.append(slots)
        return guard(rows, costs, slots)

    monkeypatch.setattr(model, "slot_snapshot", allocate)
    monkeypatch.setattr(server, "ready", notify)
    monkeypatch.setattr(server.vision.capacity, "guard", monitor)
    tasks = [trial.submit() for _ in range(6)]
    await server.wait(lambda: charges)
    assert charges[0] == [7] and server.native_queue
    server.finish[7].set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert results[0] == "7" and all(isinstance(result, _Pause) for result in results[1:])
    assert server.issued == [7] and not server.status()["cancelled"]


async def test_shared_limit_rechecked_between_lane_creation_and_http_submission(trial, monkeypatch):
    server = _share(trial)
    request = model._request
    blocked = asyncio.Event()

    async def reduce(client, slot, *args, **kwargs):
        if slot == 6:
            _pressure(server, 0)
            blocked.set()
        return await request(client, slot, *args, **kwargs)

    monkeypatch.setattr(model, "_request", reduce)
    tasks = [trial.submit() for _ in range(6)]
    await server.wait(blocked.is_set)
    assert server.issued == [7]
    server.finish[7].set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert results[0] == "7" and all(isinstance(result, _Pause) for result in results[1:])
    assert not server.status()["cancelled"] and not server.vision.unreleased


@pytest.mark.parametrize("change", ["cancel", "policy", "capacity", "pressure"])
async def test_shared_final_grant_rechecks_local_state_after_encoding_and_before_send(trial, monkeypatch, change):
    server = _share(trial)
    encode, authorize = model.json.dumps, server.authorize_wave
    encoded = []

    def record(body, *args, **kwargs):
        value = encode(body, *args, **kwargs)
        if isinstance(body, dict) and "id_slot" in body:
            encoded.append(body["id_slot"])
        return value

    async def intervene(wave_id, slot):
        assert encoded == [slot]
        stamp = await authorize(wave_id, slot)
        if change == "policy":
            trial.change()
        elif change == "capacity":
            monkeypatch.setattr(trial.vision.capacity, "authorized", lambda: False)
        elif change == "pressure":
            _pressure(server, 0)
        else:
            trial.cancelled = True
        return stamp

    monkeypatch.setattr(model.json, "dumps", record)
    server.authorize_wave = intervene
    results = await asyncio.gather(*(trial.submit() for _ in range(6)), return_exceptions=True)
    assert all(isinstance(result, _Pause) for result in results)
    assert encoded == server.authorized == [7]
    assert not server.issued and not server.wave and not server.vision.unreleased


async def test_shared_denial_defers_tail_and_delivers_submitted_siblings(trial):
    server = _share(trial)
    authorize = server.authorize_wave

    async def deny(wave_id, slot):
        if slot == 6:
            return 0
        return await authorize(wave_id, slot)

    server.authorize_wave = deny
    tasks = [trial.submit() for _ in range(6)]
    await server.wait(lambda: server.returned)
    assert server.returned == [{2, 3, 4, 5, 6}]
    assert server.authorized == server.issued == [7]
    assert server.status()["parallelSubmitted"] == 1
    server.finish[7].set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert results[0] == "7" and all(isinstance(item, _Pause) for item in results[1:])
    assert not server.abandoned and not server.vision.unreleased


@pytest.mark.parametrize("fault", ["preflight", "postflight", "stalled"])
async def test_shared_final_admission_and_lease_expiry_preserve_accepted_siblings(trial, monkeypatch, fault):
    server = _share(trial)
    offset = 0
    checks = []
    outbound = trial.vision.outbound

    def admit(rows, costs, slots):
        assert len(rows) == 8 and slots == [7, 6, 5, 4, 3, 2]
        checks.append(len(server.authorized))
        return len(checks) != {"preflight": 3, "postflight": 4, "stalled": 0}[fault]

    def stalled(execution, level, until_ns):
        nonlocal offset
        if len(server.authorized) == 2 and fault == "stalled":
            # A synchronous lock stall cannot be caught by asyncio.timeout.
            offset = 1_100_000_000
        return outbound(execution, level, until_ns)

    monkeypatch.setattr(vision, "time", SimpleNamespace(monotonic_ns=lambda: time.monotonic_ns() + offset))
    monkeypatch.setattr(trial.vision.capacity, "can_submit", admit)
    monkeypatch.setattr(trial.vision, "outbound", stalled)
    tasks = [trial.submit() for _ in range(6)]
    await server.wait(lambda: server.returned)
    assert server.issued == [7]
    assert server.authorized == ([7] if fault == "preflight" else [7, 6])
    assert checks == ([0, 1, 1] if fault == "preflight" else [0, 1, 1, 2])
    assert server.returned == [{2, 3, 4, 5, 6}]
    server.finish[7].set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert results[0] == "7" and all(isinstance(r, _Pause) for r in results[1:])
    assert not server.vision.unreleased
    assert not any("materials-vision outbound " in r.message and " slot=6 " in r.message
                   for r in trial.caplog.records)


@pytest.mark.parametrize("purpose", ["understand", "confirm"])
async def test_expired_lane_cannot_publish_a_reasoning_level_or_confirmation(trial, monkeypatch, purpose):
    server = _share(trial)
    monkeypatch.setattr(vision, "time", SimpleNamespace(monotonic_ns=lambda: time.monotonic_ns() + 1_100_000_000))
    operation = partial(model.complete, prompt="private")
    operation.purpose = purpose
    before = server.vision.reasoning()
    progress = server.status()
    with pytest.raises(_Pause):
        await trial.submit(operation)
    assert server.authorized == [7] and not server.issued
    after = server.vision.reasoning()
    assert after["actualByStage"] == before["actualByStage"] == {}
    assert after.get("confirmation") == before.get("confirmation")
    assert all(server.status()[key] == progress[key] for key in ("reasoningEffort", "stage"))
    assert not server.status()["parallelSubmitted"]
    assert not hasattr(operation, "input_digest")


async def test_partial_return_can_restore_dispatch_without_preempting_submitted_sibling(trial):
    server = _share(trial)
    trim = server.trim_wave

    async def restore(wave_id, slots):
        assert server.limit == 0 and slots == [7]
        confirmed = await trim(wave_id, slots)
        # The return itself supplies the third stable foreground observation.
        _pressure(server, 6)
        return confirmed

    server.trim_wave = restore
    tasks = [trial.submit() for _ in range(2)]
    await server.wait(lambda: len(server.issued) == 2 and all(r["accepted"] for r in server.status()["requests"]))
    _pressure(server, 0)
    await server.wait(lambda: server.sampled_pressure == server.pressure_ns)
    server.finish[7].set()
    await server.wait(lambda: server.returned and server.sampled_pressure == server.pressure_ns)
    assert server.returned == [{7}] and not server.status()["cancelled"]
    assert server.status()["parallelSubmitted"] == 1
    server.finish[6].set()
    assert await asyncio.gather(*tasks) == ["7", "6"]
    assert not server.abandoned and not server.vision.unreleased


@pytest.mark.parametrize("replacement", [False, True])
async def test_post_terminal_resident_failure_is_recoverable(trial, monkeypatch, replacement):
    server = _share(trial)

    async def resident(_):
        if server.issued and not server.status()["requests"]:
            if replacement:
                return 10001, 901, 2345.0
            raise httpx.ReadTimeout("late identity check")
        return server.worker

    monkeypatch.setattr(model, "resident", resident)
    tasks = [trial.submit() for _ in range(6)]
    await server.wait(lambda: len(server.issued) == 6 and all(r["accepted"] for r in server.status()["requests"]))
    for slot in server.issued:
        server.finish[slot].set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert all(isinstance(r, _Pause) for r in results)
    assert server.invalidated and not server.abandoned and not server.vision.unreleased
    assert not server.scheduler.embedding.joint.blocked()
    assert not any("materials-vision delivered " in row.message for row in trial.caplog.records)


@pytest.mark.parametrize("same_task", [True, False])
async def test_shared_terminal_lane_early_return_requires_its_later_idle_task(trial, same_task):
    server = _share(trial)
    tasks = [trial.submit() for _ in range(6)]
    await server.wait(lambda: len(server.issued) == 6 and all(r["accepted"] for r in server.status()["requests"]))
    assert server.status()["parallelSubmitted"] == 6
    before = len(server.observations)
    if not same_task:
        server.rows[7].update(id_task=707)
    server.finish[7].set()
    await server.wait(lambda: server.status()["parallelSubmitted"] == 5 and len(server.observations) > before)
    if same_task:
        await server.wait(lambda: server.returned)
        assert server.returned == [{7}]
        server.foreground_slots.add(7)
        server.rows[7].update(is_processing=True, id_task=707)
    else:
        await asyncio.sleep(.1)
        assert not server.returned
    for slot in server.issued[1:]:
        server.finish[slot].set()
    assert await asyncio.gather(*tasks) == list("765432")
    assert not server.abandoned and not server.vision.unreleased


async def test_shared_wave_rejects_a_busy_slot_without_a_foreground_grant(trial):
    server = _share(trial)
    server.rows[2]["is_processing"] = True
    results = await asyncio.gather(*(trial.submit() for _ in range(6)), return_exceptions=True)
    assert all(isinstance(r, _Pause) for r in results)
    assert not server.issued and not server.wave


@pytest.mark.parametrize("cause", ["stop", "revision", "lease", "resource", "stuck", "worker"])
async def test_shared_native_wait_does_not_disable_hard_stops(trial, monkeypatch, cause):
    server = _share(trial)
    tasks = [trial.submit() for _ in range(6)]
    await server.wait(lambda: len(server.issued) == 6 and all(r["accepted"] for r in server.status()["requests"]))
    server.native_queue = True
    _pressure(server, 0)
    await server.wait(lambda: server.sampled_pressure == server.pressure_ns)
    if cause == "stuck":
        monkeypatch.setattr(wave, "_DRAIN", .35)
        server.stuck = 2
        trial.cancelled = True
    elif cause == "stop":
        server.scheduler.available = False
    elif cause == "revision":
        server.revision = "changed"
    elif cause == "lease":
        server.shared = False
    elif cause == "resource":
        monkeypatch.setattr(server.vision.capacity, "guard", lambda *a, **kw: False)
    else:
        monkeypatch.setattr(model, "alive", lambda _: False)
    results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 2)
    unknown = cause in ("stuck", "worker")
    assert all(isinstance(r, _Unreleased if unknown else _Pause) for r in results)
    assert server.vision.unreleased == server.abandoned == unknown
    assert not server.returned and sorted(server.ended) == list(range(2, 8))
    assert server.rows[0]["is_processing"] and server.rows[1]["is_processing"]


@pytest.mark.parametrize("deferred", [1, 2])
async def test_shared_native_deferral_releases_tail_and_preserves_attributed_work(trial, deferred):
    server = _share(trial)
    server.prefill[7] = asyncio.Event()
    tasks = [trial.submit() for _ in range(6)]
    await server.wait(lambda: server.issued == [7])
    # The gateway has assigned slots zero and one, only zero is awaiting admission.
    server.rows[0]["is_processing"] = False
    server.deferred = deferred
    server.prefill[7].set()
    await server.wait(lambda: server.returned)
    assert server.returned == [{2, 3, 4, 5, 6}]
    assert server.issued == [7] and not server.ended
    server.rows[0].update(is_processing=True, id_task=709)
    server.deferred = 0
    server.finish[7].set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert results[0] == "7" and all(isinstance(r, _Pause) for r in results[1:])
    await server.wait(lambda: server.ended == [7])
    assert server.issued == server.ended == [7] and not server.vision.unreleased


async def test_shared_image_still_requires_output_before_the_next_prefill(trial):
    server = _share(trial)
    server.streaming[7].clear()
    png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (1).to_bytes(4, "big") * 2
    tasks = [trial.submit(partial(model.deep_complete, prompt="fixture", image=png)) for _ in range(6)]
    await server.wait(lambda: server.issued and server.status()["requests"][0]["accepted"])
    await asyncio.sleep(.15)
    assert server.issued == [7] and server.status()["requests"][0]["channel"] == "visual"
    server.streaming[7].set()
    await server.wait(lambda: len(server.issued) == 6)
    for slot in server.issued:
        server.finish[slot].set()
    assert await asyncio.gather(*tasks) == list("765432")


async def test_text_wave_staggers_only_until_prefill_proof_and_returns_in_order(server, caplog):
    caplog.set_level(logging.DEBUG, logger="test-wave")
    server.prefill[2] = asyncio.Event()
    async with server.run(3) as task:
        await server.wait(lambda: len(server.issued) == 2)
        await asyncio.sleep(.12)
        assert server.issued == [3, 2] and not server.status()["streaming"]
        assert server.status()["active"] == 2 and server.status()["width"] == 3
        server.prefill[2].set()
        await server.wait(lambda: len(server.issued) == 3 and all(r["accepted"] for r in server.status()["requests"]))
        rows = server.status()["requests"]
        assert all(r["channel"] == "text" and r["submitted"] and not r["streaming"] for r in rows)
        assert all(0 < r["acceptedNs"] < after["request"] for r, after in zip(rows, rows[1:]))
        server.streaming[3].set()
        server.streaming[2].set()
        server.streaming[1].set()
        await server.wait(lambda: server.status()["active"] == 3 and all(
            row["streaming"] for row in server.status()["requests"]))
        assert server.issued == [3, 2, 1]
        assert [item["purpose"] for item in server.status()["requests"]] == ["understand"] * 3
        server.finish[2].set()
        await server.wait(lambda: server.status()["active"] == 2)
        server.finish[1].set()
        server.finish[3].set()
        assert await task == ["3", "2", "1"]
    assert server.status()["active"] == 0 and server.status()["requests"] == []
    assert "never log this" not in caplog.text and "private" not in caplog.text
    for event in ("dispatch", "prefill", "streaming", "complete"):
        assert caplog.text.count("materials-vision " + event + " ") == 3


@pytest.mark.parametrize("reason", ["busy", "deferred", "duplicate", "budget", "gap", "foreign"])
async def test_no_call_if_initial_slot_or_budget_uncertain(server, reason):
    if reason == "busy":
        server.rows[0]["is_processing"] = True
    if reason == "deferred":
        server.deferred = True
    if reason == "duplicate":
        server.rows[2]["id"] = 1
    if reason == "gap":
        server.rows.pop(2)
    if reason == "foreign":
        server.idle = False

    def guard(rows):
        assert all("prompt" not in item for item in rows.values())
        return reason != "budget"

    async with server.run(guard=guard) as task:
        assert all(isinstance(v, _Pause) for v in await task)
    assert not server.issued and not server.vision.unreleased


@pytest.mark.parametrize("change", ["repository", "index"])
async def test_switch_during_last_activity_probe_blocks_prefill_until_index_catches_up(server, change):
    index = server.scheduler.embedding
    index._indexed(server.revision)
    index._report("ready", 1, 1, "")

    async def switch_after_slot_snapshot(seconds):
        if server.observations:
            if change == "repository":
                server.revision = "new"
            else:
                index._indexed("different")
        return True

    server.ready = switch_after_slot_snapshot
    async with server.run(1) as task:
        result, = await task
    assert isinstance(result, _Pause) and not server.issued and not server.vision.unreleased
    assert not index.vision_allowed(background=True, revision=server.revision)
    del server.ready
    index._indexed(server.revision)
    server.streaming[3].set()
    server.finish[3].set()
    async with server.run(1) as task:
        assert await task == ["3"]
    assert not server.vision.unreleased


@pytest.mark.parametrize("cause", ["foreground", "stop", "switch", "probe", "deferred", "resources"])
async def test_wave_cancels_only_its_streams_and_confirms_all_slots_twice(server, cause):
    for event in server.streaming:
        event.set()
    budget = True
    async with server.run(guard=lambda _: budget) as task:
        await server.wait(lambda: len(server.issued) == 2 and all(
            v["streaming"] and v["accepted"] for v in server.status()["requests"]))
        if cause == "foreground":
            server.rows[0].update(is_processing=True, id_task=145)
            server.idle = False
        if cause == "stop":
            server.allowed = False
        if cause == "switch":
            server.revision = "new"
        if cause == "probe":
            server.block_probe = True
        if cause == "deferred":
            server.deferred = True
        if cause == "resources":
            budget = False
        assert all(isinstance(v, _Pause) for v in await task)
    assert set(server.ended) == {3, 2} and not server.vision.unreleased
    assert server.status()["cancelled"] == 1 and server.status()["active"] == 0
    assert server.observations[-2:] == ([[0], [0]] if cause == "foreground" else [[], []])


@pytest.mark.parametrize("accepted", [False, True])
async def test_early_cancel_requires_prefill_evidence_from_own_stream(server, accepted):
    server.progress = accepted
    async with server.run() as task:
        await server.wait(lambda: server.issued)
        if accepted:
            await server.wait(lambda: server.status()["requests"][0]["accepted"])
        server.idle = False
        result = await task
    assert isinstance(result[0], _Pause if accepted else _Unreleased)
    assert server.vision.unreleased != accepted
    assert server.issued == [3]


async def test_slot_reuse_is_not_mistaken_for_an_idle_observation(server):
    server.streaming[3].set()
    async with server.run() as task:
        await server.wait(lambda: len(server.issued) == 2)
        server.rows[3]["id_task"] += 100
        server.idle = False
        assert all(isinstance(v, _Unreleased) for v in await task)
    assert server.vision.unreleased and server.status()["unreleased"] == 1


async def test_unknown_new_request_still_drains_accepted_siblings_but_prevents_reuse(server):
    server.progress = False
    server.streaming[3].set()
    async with server.run() as task:
        await server.wait(lambda: len(server.issued) == 2)
        server.idle = False
        assert all(isinstance(v, _Unreleased) for v in await task)
    assert server.vision.unreleased and server.observations[-2:] == [[], []]
    assert set(server.ended) == {3, 2}


async def test_one_deadline_even_with_stuck_slot_and_blocked_telemetry(server, monkeypatch):
    monkeypatch.setattr(wave, "_DRAIN", .25)
    server.streaming[3].set()
    server.stuck = 3
    async with server.run() as task:
        await server.wait(lambda: len(server.issued) == 2)
        server.paused_slots = asyncio.Event()
        server.idle = False
        async with asyncio.timeout(.6):
            assert all(isinstance(v, _Unreleased) for v in await task)
    assert server.vision.unreleased and server.status()["unreleased"] == 1


async def test_complete_result_survives_failure_in_another_request(server):
    server.bad = 2
    for event in server.streaming + server.finish:
        event.set()
    async with server.run(3) as task:
        result = await task
    assert result[0] == "3" and isinstance(result[1], model.InvalidImage) and isinstance(result[2], _Pause)
    assert server.issued == [3, 2] and not server.vision.unreleased


async def test_terminal_short_call_with_invalid_fields_does_not_disable_worker(server):
    server.streaming[3].set()
    server.finish[3].set()
    async with server.run(json_object=True) as task:
        result = await task
    assert isinstance(result[0], model.InvalidImage) and isinstance(result[1], _Pause)
    assert server.issued == [3] and not server.vision.unreleased


@pytest.mark.parametrize("cause", ["stale", "unsignalled", "malformed"])
async def test_admission_requires_a_fresh_busy_slot_and_a_matching_stream(server, cause):
    server.rows[3]["id_task"] = 4 if cause == "stale" else 42
    server.progress = cause != "unsignalled"
    if cause == "malformed":
        server.rows[3]["next_token"] = [{"n_decoded": -1}]
    async with server.run() as task:
        if cause != "malformed":
            await server.wait(lambda: server.issued)
            server.idle = False
        answers = await task
    if cause == "malformed":
        assert not server.issued and isinstance(answers[0], _Pause)
    else:
        assert server.issued == [3] and isinstance(answers[0], _Unreleased)


async def test_resource_loss_during_prefill_interrupts_without_waiting_for_content(server):
    safe = True
    async with server.run(guard=lambda _: safe) as task:
        await server.wait(lambda: server.status().get("requests") and server.status()["requests"][0]["accepted"])
        assert not server.status()["streaming"]
        safe = False
        async with asyncio.timeout(.8):
            result = await task
    assert all(isinstance(v, _Pause) for v in result) and not server.vision.unreleased
    assert server.issued == server.ended == [3]


@pytest.mark.parametrize("during_drain", [False, True])
async def test_owner_cancellation_still_drains_submitted_streams(server, during_drain):
    server.streaming[3].set()
    async with server.run() as task:
        await server.wait(lambda: len(server.issued) == 2 and all(v["accepted"] for v in server.status()["requests"]))
        if during_drain:
            server.allowed = False
            await server.wait(lambda: len(server.ended) == 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert server.observations[-2:] == [[], []] and not server.vision.unreleased
    assert set(server.ended) == {3, 2}


async def test_duplicate_and_missing_busy_task_ids_fail_closed(server):
    async with httpx.AsyncClient(transport=httpx.MockTransport(server.respond), base_url="http://local") as client:
        for slot in (2, 3):
            server.rows[slot].update(is_processing=True, id_task=7)
        with pytest.raises(ValueError, match="忙槽"):
            await model.slot_snapshot(client)
        server.rows[2]["id_task"] = 12
        del server.rows[3]["id_task"]
        with pytest.raises(ValueError, match="忙槽"):
            await model.slot_snapshot(client)


async def test_foreground_slot_in_same_snapshot_does_not_hide_our_lane(server, monkeypatch):
    original = model.slot_snapshot

    async def concurrent(client):
        if server.issued:
            # Slot zero precedes the background lane in the actual /slots response.
            server.rows[0].update(is_processing=True, id_task=12345)
        return await original(client)

    monkeypatch.setattr(model, "slot_snapshot", concurrent)
    async with server.run(1) as task:
        result, = await task
    assert isinstance(result, _Pause)
    assert server.issued == server.ended == [3] and not server.vision.unreleased
    assert server.observations[-2:] == [[0], [0]]


async def test_stream_before_blocked_slot_observation_never_grants_ownership(server, caplog):
    caplog.set_level(logging.DEBUG, logger="test-wave")
    server.progress = False
    async with server.run(1) as task:
        await server.wait(lambda: server.issued)
        server.paused_slots = asyncio.Event()
        server.streaming[3].set()
        await server.wait(lambda: server.status()["streaming"])
        assert not server.status()["requests"][0]["accepted"]
        server.idle = False
        await server.wait(lambda: server.ended)
        server.paused_slots.set()
        result, = await task
    assert isinstance(result, _Unreleased) and server.vision.unreleased
    assert "submitted=1 signalled=1 accepted=0 identity=unconfirmed" in caplog.text
    assert "never log this" not in caplog.text and "private" not in caplog.text


async def test_late_http_trailer_never_counts_as_a_quiet_sample():
    class Delayed(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b'[{"id":0,"is_processing":false}]'
            await asyncio.sleep(.5)

        async def aclose(self):
            self.closed = True

    stream = Delayed()

    def respond(request):
        return httpx.Response(200, headers={"transfer-encoding": "chunked"}, stream=stream)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://localhost") as client:
        with pytest.raises(model.SlowTrailer):
            with model.drain_reads():
                await asyncio.wait_for(model.slot_snapshot(client), .3)
        assert stream.closed


async def test_handoff_waits_for_two_idle_rounds_while_final_residency_still_guards_the_worker(server, monkeypatch):
    from vastarmorai_service_manager.gateway_priority import InferenceHandoff

    gate = InferenceHandoff()
    original = model.slot_snapshot
    quiet, checks = 0, []
    enter_second, permit_second, checking, finish = (asyncio.Event() for _ in range(4))

    async def slots(client):
        nonlocal quiet
        if server.ended:
            if quiet:
                enter_second.set()
                await permit_second.wait()
            quiet += 1
        return await original(client)

    async def resident(_):
        if server.ended:
            checking.set()
            await finish.wait()
        return server.worker

    async def release(wave_id):
        if server.wave == wave_id:
            checks.append(quiet)
            server.wave = 0
            gate.observe(-wave_id)

    monkeypatch.setattr(model, "slot_snapshot", slots)
    monkeypatch.setattr(model, "resident", resident)
    monkeypatch.setattr(wave, "ActivityProbe", type(server))
    server.release_wave = release
    async with server.run(1) as task:
        await server.wait(lambda: server.status().get("requests") and server.status()["requests"][0]["accepted"])
        gate.observe(server.wave)
        waiting = asyncio.create_task(gate.before_generation())
        try:
            server.idle = False
            await asyncio.wait_for(enter_second.wait(), 1)
            await asyncio.sleep(.31)
            assert not waiting.done() and not checks
            permit_second.set()
            await asyncio.wait_for(checking.wait(), 1)
            await asyncio.wait_for(waiting, .2)
            assert checks == [2] and not task.done()
            finish.set()
            assert all(isinstance(value, _Pause) for value in await task)
            assert not server.vision.unreleased
        finally:
            permit_second.set()
            finish.set()
            waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)


@pytest.mark.parametrize("failure", ["slots", "resident", "changed", "unknown", "persistent"])
async def test_only_transient_attributed_reads_restart_complete_release_proof(server, monkeypatch, caplog, failure):
    caplog.set_level(logging.DEBUG, logger="test-wave")
    original = model.slot_snapshot
    reads = checks = 0

    async def slots(client):
        nonlocal reads
        if server.ended:
            reads += 1
            if failure == "persistent" or reads == 2 and failure in ("slots", "changed", "unknown"):
                if failure == "unknown":
                    raise ValueError("private")
                raise httpx.ReadError("private")
        return await original(client)

    async def resident(_):
        nonlocal checks
        if server.ended:
            checks += 1
            if checks == 1 and failure == "resident":
                raise httpx.ReadTimeout("private")
            if failure == "changed":
                return 10001, 901, 1235.0
        return server.worker

    monkeypatch.setattr(model, "slot_snapshot", slots)
    monkeypatch.setattr(model, "resident", resident)
    async with server.run(1) as task:
        await server.wait(lambda: server.status().get("requests") and server.status()["requests"][0]["accepted"])
        server.idle = False
        result, = await task
    assert server.issued == server.ended == [3] and "private" not in caplog.text
    assert "remainingMs=" in caplog.text and "request=" in caplog.text
    if failure in ("slots", "resident"):
        assert not server.vision.unreleased and isinstance(result, _Pause)
        assert reads == 4 and checks == (2 if failure == "slots" else 3)
        assert "event=retry" in caplog.text and "resident=confirmed quiet=2" in caplog.text
    else:
        assert server.vision.unreleased and isinstance(result, _Unreleased)
        assert "event=failed" in caplog.text
        assert reads == (3 if failure == "persistent" else 2)
        if failure == "unknown":
            assert "event=retry" not in caplog.text
        if failure == "changed":
            assert "identity=resident-changed" in caplog.text


async def test_unconfirmed_stream_does_not_retry_even_a_read_error(server, monkeypatch, caplog):
    original = model.slot_snapshot
    reads = 0

    async def snapshot(client):
        nonlocal reads
        if server.ended:
            reads += 1
            raise httpx.ReadError("private")
        return await original(client)

    server.progress = False
    monkeypatch.setattr(model, "slot_snapshot", snapshot)
    async with server.run(1) as task:
        await server.wait(lambda: server.issued)
        server.idle = False
        result, = await task
    assert reads == 1 and isinstance(result, _Unreleased) and server.vision.unreleased
    assert "event=failed stage=slots error=ReadError" in caplog.text
    assert "identity=unconfirmed" in caplog.text and "private" not in caplog.text


@pytest.mark.parametrize("field", ["stage", "generation", "effort", "worker", "projection", "revision", "execution"])
async def test_wave_declines_incompatible_admission_before_opening_a_slot(server, field):
    from dataclasses import replace

    server.vision._resident = server.worker
    request = partial(model.deep_complete, prompt="input")
    plan = capture(server.vision, server.revision, request)
    changed = {"generation": 2, "worker": (1, 3, 2.0)}.get(field, "other")
    other = replace(plan, **{field: changed})
    requests = [wave.Request(request, lambda: False, execution=execution) for execution in (plan, other)]
    with pytest.raises(_Pause):
        await wave.run(server.vision, server, None, server.worker, server.revision, requests, lambda _: True)
    assert not server.issued
