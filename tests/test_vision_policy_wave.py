"""A policy change can retire a live wave, but can never establish slot ownership."""

import asyncio
from contextlib import asynccontextmanager
from functools import partial
import logging
import time
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from tests.test_vision_wave import server
from vastarmorai_service_manager import admin_settings
from vastarmorai_service_manager.materials_sync import preview_store, vision_model as model, vision_wave as wave
from vastarmorai_service_manager.materials_sync.public_review import PublicReviewWorker
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary
from vastarmorai_service_manager.materials_sync.vision import _Pause, _Unreleased
from vastarmorai_service_manager.request_gate import Writes


class _Trial:
    def __init__(self, server, caplog):
        self.server, self.vision, self.caplog = server, server.vision, caplog
        self.setting = dict(reasoningEffort="auto", reasoningModel="")
        self.queue = SimpleNamespace(generation=1)
        self.tasks = []
        self.cancelled = False

    def bind(self):
        self.vision._bind(self.server.worker, ("low", "xhigh"))

    def change(self, effort="low"):
        identity = "" if effort == "auto" else self.vision._weights["model"]
        new = dict(reasoningEffort=effort, reasoningModel=identity)
        changed = admin_settings._check_reasoning(self.vision, new, self.setting, new)
        self.setting.update(new)
        if changed:
            self.vision.reasoning_changed()
        return changed

    def submit(self, request=None, *, review=False):
        request = request or partial(model.deep_complete, prompt="private")
        if review:
            job = PublicReviewWorker(self.vision)._wave(self.server, [request], self.queue.generation)
        else:
            job = self.vision.generate(self.server, request, lambda: self.cancelled)
        task = asyncio.create_task(job)
        self.tasks.append(task)
        return task

    def events(self, event, source="policy"):
        return [dict(pair.split("=", 1) for pair in record.message.split()[1:])
                for record in self.caplog.records
                if record.message.startswith(f"materials-vision-{source} event={event} ")]

    async def interrupt(self):
        assert self.change() and not self.vision.current()
        await self.server.wait(lambda: self.events("invalidated"))
        assert not self.server.ended and self.vision.writes.active == 1
        assert self.server.scheduler.embedding._vision_lease is not None


@pytest.fixture
async def trial(server, monkeypatch, caplog):
    """Real leases, request admission and stream parsing, without model or database access."""
    caplog.set_level(logging.DEBUG, logger="test-wave")
    state = _Trial(server, caplog)
    vision = server.vision
    del vision._block_reason
    vision.writes = Writes()
    vision._weights = dict.fromkeys(("model", "text", "visual", "transcription"), "a" * 64)
    vision._alias = "fixture"
    server.scheduler.available = True
    server.scheduler.settings = lambda: state.setting
    server.scheduler.intake = state.queue

    @asynccontextmanager
    async def connection(target):
        assert target == vision.target
        async with httpx.AsyncClient(transport=httpx.MockTransport(server.respond), base_url="http://local",
                                     trust_env=False) as client:
            yield client

    monkeypatch.setattr(model, "connection", connection)
    monkeypatch.setattr(preview_store, "bind_reasoning", lambda *args, **kwargs: "synthetic")
    state.bind()
    try:
        yield state
    finally:
        for task in state.tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*state.tasks, return_exceptions=True)
        if vision.dispatch.runner:
            await asyncio.wait_for(vision.dispatch.runner, 6)
        await server.wait(lambda: sorted(server.ended) == sorted(server.issued))
        assert not vision.dispatch.queue and not vision.writes.active
        assert server.scheduler.embedding._vision_lease is None and not vision.capacity.measurement
        assert all("never log this" not in record.message and "private" not in record.message
                   for record in caplog.get_records("call"))


@pytest.mark.parametrize("stage", ["queued", "dispatched", "invoked", "resolved"])
async def test_epoch_checked_before_dispatch_before_post_and_when_caller_wakes(trial, monkeypatch, stage):
    server, vision = trial.server, trial.vision
    if stage == "dispatched":
        original = wave._Wave.dispatch

        def dispatch(group, rows):
            original(group, rows)
            trial.change()

        monkeypatch.setattr(wave._Wave, "dispatch", dispatch)
    if stage == "resolved":
        original = vision.dispatch.resolve

        def resolve(ticket, value):
            original(ticket, value)
            trial.change()

        monkeypatch.setattr(vision.dispatch, "resolve", resolve)

    async def request(client, slot):
        if stage == "invoked":
            trial.change()
        return await model.deep_complete(client, slot, "private")

    server.streaming[3].set()
    server.finish[3].set()
    task = trial.submit(request)
    if stage == "queued":
        await asyncio.sleep(0)
        assert vision.dispatch.queue
        trial.change()
    with pytest.raises(_Pause):
        await asyncio.wait_for(task, 1)
    assert not vision.current() and not vision.unreleased
    assert server.issued == ([3] if stage == "resolved" else [])


@pytest.mark.parametrize("signal", ["prefill", "decode", "in-flight"])
async def test_only_live_post_signal_sample_allows_policy_pause_and_low_restart(trial, monkeypatch, signal):
    server, vision = trial.server, trial.vision
    server.progress = signal != "decode"
    if signal == "prefill":
        server.prefill[3] = asyncio.Event()
    reading, resume = asyncio.Event(), asyncio.Event()
    original = model.slot_snapshot

    async def rows(client):
        if server.issued and not server.ended and signal == "in-flight":
            reading.set()
            await resume.wait()
        return await original(client)

    monkeypatch.setattr(model, "slot_snapshot", rows)
    task = trial.submit(review=signal != "decode")
    await server.wait(lambda: reading.is_set() if signal == "in-flight" else server.issued)
    await trial.interrupt()
    start, = trial.events("invalidated")
    assert start["submitted"] == start["policyChanged"] == "1" and start["accepted"] == "0"
    assert all(start[key] == "0" for key in ("queueChanged", "callerCancelled", "ticketCancelled", "hardCancel"))
    if signal == "prefill":
        server.prefill[3].set()
    elif signal == "decode":
        server.streaming[3].set()
    else:
        resume.set()
    with pytest.raises(_Pause):
        await asyncio.wait_for(task, 1)
    end, = trial.events("discarded")
    released, = trial.events("confirmed", "drain")
    assert start["purpose"] == ("understand" if signal == "decode" else "public_review")
    assert all(start[key] == released[key] == end[key] for key in ("purpose", "wave", "request", "slot"))
    assert all(start[key] == end[key] for key in ("pauseNs", "lastIdleNs", "deadlineNs"))
    assert 0 < int(start["lastIdleNs"]) <= int(start["pauseNs"]) <= int(start["eventNs"])
    assert int(start["deadlineNs"]) == int(start["lastIdleNs"]) + 5_000_000_000
    assert released["quiet"] == "2" and released["resident"] == "confirmed"
    assert end["resultDiscarded"] == end["accepted"] == "1"
    assert end["normalTerminal"] == end["hardCancel"] == "0" and not trial.events("hard")
    signalled, sent, received, accepted, cancelled = (
        int(end[name]) for name in ("signalNs", "sampleNs", "sampledNs", "acceptedNs", "cancelNs"))
    assert 0 < signalled <= sent <= received <= accepted <= cancelled
    assert cancelled <= int(released["eventNs"]) <= int(end["eventNs"]) < int(start["deadlineNs"])
    if signal == "in-flight":
        assert sent <= int(start["pauseNs"]) <= received
    else:
        assert int(start["pauseNs"]) <= signalled
    assert server.issued == server.ended == [3] and server.observations[-2:] == [[], []]
    assert not vision.unreleased and not vision.current()
    trial.bind()
    assert vision.current() and vision.level == "low"
    server.issued.clear()
    server.ended.clear()
    server.expected_effort = "low"
    server.task_base += len(server.rows)
    server.streaming[3].set()
    new = trial.submit()
    await server.wait(lambda: server.issued and server.status()["requests"][0]["accepted"])
    server.finish[3].set()
    assert await asyncio.wait_for(new, 1) == "3"
    assert server.issued == [3]


@pytest.mark.parametrize("outcome", ["natural", "truncated", "same-effective", "ocr"])
async def test_only_complete_stale_stream_is_discarded_without_ownership(trial, outcome):
    server, vision = trial.server, trial.vision
    server.progress = False

    async def ocr():
        with vision._reserve():
            return await vision.dispatch.ocr(server, server.revision, ["image"])

    if outcome == "ocr":
        task = asyncio.create_task(ocr())
        trial.tasks.append(task)
    else:
        task = trial.submit()
    await server.wait(lambda: server.issued)
    if outcome == "same-effective":
        assert not trial.change("xhigh") and vision.current()
    elif outcome == "ocr":
        assert trial.change()
    else:
        await trial.interrupt()
        server.paused_slots = asyncio.Event()
        if outcome == "truncated":
            server.bad = 3
    server.streaming[3].set()
    server.finish[3].set()
    if outcome == "same-effective":
        assert await task == "3"
        assert not trial.events("invalidated")
    else:
        await server.wait(lambda: server.ended)
        if server.paused_slots:
            server.paused_slots.set()
        with pytest.raises(_Unreleased if outcome == "truncated" else _Pause):
            await task
        end, = trial.events("discarded")
        assert end["normalTerminal"] == str(int(outcome != "truncated"))
        if outcome != "ocr":
            assert end["accepted"] == "0"
    assert vision.unreleased == (outcome == "truncated")


@pytest.mark.parametrize("cause", [
    "queue-only", "queue-with-policy", "queue-after", "caller", "ticket",
    "foreground-with-policy", "foreground-after", "probe-timeout",
    "stop", "maintenance", "publication", "revision", "index", "index-revision", "capacity", "process",
])
async def test_hard_interrupt_does_not_wait_for_slow_ownership_probe(trial, monkeypatch, cause):
    server, vision = trial.server, trial.vision
    original = model.slot_snapshot
    reading = asyncio.Event()

    async def stalled(client):
        if server.issued and not server.ended:
            reading.set()
            await asyncio.Future()
        return await original(client)

    monkeypatch.setattr(model, "slot_snapshot", stalled)
    task = trial.submit()
    await asyncio.wait_for(reading.wait(), 1)
    if cause.endswith("-with-policy"):
        assert trial.change()
    elif cause != "queue-only":
        await trial.interrupt()
    if cause.startswith("queue"):
        trial.queue.generation += 1
    elif cause == "caller":
        trial.cancelled = True
    elif cause == "ticket":
        task.cancel()
    elif cause.startswith("foreground"):
        server.idle = False
    elif cause == "probe-timeout":
        server.block_probe = True
    elif cause == "stop":
        vision._stop.set()
    elif cause == "maintenance":
        vision.writes.draining = True
    elif cause == "publication":
        vision.writes.materials_busy = True
    elif cause == "revision":
        server.revision = "changed"
    elif cause == "index":
        server.scheduler.embedding._report("building", 1, 2, "")
    elif cause == "index-revision":
        server.scheduler.embedding._indexed("old")
        server.scheduler.embedding._report("ready", 1, 1, "")
    elif cause == "capacity":
        monkeypatch.setattr(vision.capacity, "guard", lambda *args: False)
    else:
        monkeypatch.setattr(model, "alive", lambda worker: False)

    # A policy-only window is longer than this bound. Neither it nor the stuck
    # telemetry read may delay a real interrupt or free the owner's lease early.
    with pytest.raises(asyncio.CancelledError if cause == "ticket" else _Unreleased):
        async with asyncio.timeout(1):
            await task
    assert vision.unreleased and server.issued == server.ended == [3]
    if cause == "queue-only":
        assert not trial.events("invalidated")
    stop, = trial.events("hard")
    assert stop["policyChanged"] == str(int(cause != "queue-only"))
    assert stop["accepted"] == "0" and stop["hardCancel"] == "1"
    assert 0 < int(stop["signalNs"]) <= int(stop["sampleNs"]) <= int(stop["cancelNs"])
    assert stop["queueChanged"] == str(int(cause.startswith("queue")))
    assert stop["callerCancelled"] == str(int(cause == "caller"))
    assert stop["ticketCancelled"] == str(int(cause == "ticket"))
    assert stop["foreground"] == str(int(cause.startswith("foreground")))
    if cause == "probe-timeout":
        assert "trigger=activity-timeout" in trial.caplog.text


@pytest.mark.parametrize("failure", ["silent", "late-busy", "stuck"])
async def test_rapid_return_to_auto_cannot_renew_the_original_deadline_or_restore_old_work(
        trial, monkeypatch, failure):
    server, vision = trial.server, trial.vision
    monkeypatch.setattr(wave, "_DRAIN", .85)
    monkeypatch.setattr(wave, "_POLICY_WAIT", .28)
    original = model.slot_snapshot
    draining = []

    async def observe(client):
        if server.ended:
            if failure == "late-busy":
                server.rows[3]["is_processing"] = not draining
            draining.append(server.rows[3]["is_processing"])
            assert vision.writes.active and server.scheduler.embedding._vision_lease is not None
        return await original(client)

    monkeypatch.setattr(model, "slot_snapshot", observe)
    server.progress = False
    if failure == "stuck":
        server.stuck = 3
    task = trial.submit(review=True)
    await server.wait(lambda: server.issued)
    await trial.interrupt()
    assert trial.change("auto") and not vision.current()
    with pytest.raises(_Unreleased):
        await asyncio.wait_for(task, 1.5)
    start, = trial.events("invalidated")
    end, = trial.events("discarded")
    assert start["deadlineNs"] == end["deadlineNs"]
    assert 0 < int(start["pauseNs"]) < int(end["cancelNs"]) < int(end["deadlineNs"])
    assert int(end["deadlineNs"]) - int(start["pauseNs"]) <= wave._DRAIN * 1e9
    assert end["accepted"] == end["signalNs"] == "0" and vision.unreleased
    assert "trigger=policy-timeout" in trial.caplog.text
    drain, = trial.events("start", "drain")
    # Fresh activity polls while waiting must not restore a full drain budget.
    assert 0 < int(drain["remainingMs"]) <= (wave._DRAIN - wave._POLICY_WAIT + .02) * 1000
    if failure == "stuck":
        assert draining and all(draining) and "remainingMs=0" in trial.caplog.text
    else:
        assert draining == ([True, False, False] if failure == "late-busy" else [False, False])
        assert "identity=unconfirmed" in trial.caplog.text
    with pytest.raises(_Pause):
        trial.bind()
    assert not vision.current()


@pytest.mark.parametrize("outcome", [None, EmptyMaterial, MissingSummary])
async def test_policy_retirement_seals_unissued_siblings_and_discards_earlier_outcomes(
        trial, monkeypatch, outcome):
    server, vision = trial.server, trial.vision
    server.rows = {i: dict(id=i, is_processing=False, n_ctx=32768, n_prompt_tokens=0) for i in range(5)}
    server.streaming.append(asyncio.Event())
    server.finish.append(asyncio.Event())
    capacity = vision.capacity
    capacity.testing = True
    capacity.profile = SimpleNamespace(parallel=5, kv_unified=False)
    capacity.limit = capacity.target = 4
    capacity.latest = SimpleNamespace(sampled_ns=time.monotonic_ns(), cpu_free=12,
                                      vram_free=(8 << 30,), ram_free=32 << 30)
    capacity.tiers = {i: dict(vram=[0], foreground=[0], ram=0, cpu=1, tokens=1024) for i in (2, 3, 4)}
    monkeypatch.setattr(capacity, "end", Mock(wraps=capacity.end))

    async def request(client, slot, prompt):
        answer = await model.deep_complete(client, slot, prompt)
        if slot == 4 and outcome:
            raise outcome()
        return answer

    # One terminal sibling, one confirmed, one waiting for its first signal,
    # one not dispatched, and one queued for the next wave.
    server.streaming[4].set()
    server.finish[4].set()
    server.streaming[3].set()
    server.prefill[2] = asyncio.Event()
    tasks = [trial.submit(partial(request, prompt="private")) for _ in range(5)]
    await server.wait(lambda: server.issued == [4, 3, 2])
    assert trial.change()
    await server.wait(lambda: trial.events("invalidated"))
    waiting = [r["slot"] for r in trial.events("invalidated") if r["accepted"] == "0" and r["submitted"] == "1"]
    assert waiting == ["2"]
    server.prefill[2].set()
    results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 1)
    assert all(isinstance(value, _Pause) for value in results)
    assert server.issued == [4, 3, 2] and server.status()["cancelled"] == 1
    capacity.end.assert_called_once_with(False)
    assert not vision.unreleased
    assert server.observations[-2:] == [[], []]
    assert {r["slot"] for r in trial.events("discarded")} == {"4", "3", "2"}


async def test_busy_read_started_before_the_stream_signal_cannot_confirm_ownership(trial, monkeypatch):
    server = trial.server
    server.progress = False
    reading, resume, fresh = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original = model.slot_snapshot

    async def rows(client):
        sample = await original(client)
        if server.issued and not server.ended:
            if reading.is_set():
                fresh.set()
                await asyncio.Future()
            reading.set()
            await resume.wait()
        return sample

    monkeypatch.setattr(model, "slot_snapshot", rows)
    task = trial.submit()
    await server.wait(lambda: server.issued)
    await trial.interrupt()
    await asyncio.wait_for(reading.wait(), 1)
    server.streaming[3].set()
    await server.wait(lambda: server.status()["streaming"])
    resume.set()
    await asyncio.wait_for(fresh.wait(), 1)
    server.idle = False
    with pytest.raises(_Unreleased):
        await asyncio.wait_for(task, 1)
    end, = trial.events("discarded")
    assert end["accepted"] == "0" and trial.vision.unreleased
    assert 0 < int(end["signalNs"]) <= int(end["sampleNs"]) <= int(end["cancelNs"]) <= int(end["sampledNs"])


@pytest.mark.parametrize("case", ["prefill", "decode", "reused", "resident", "worker", "transient", "persistent"])
async def test_already_attributed_policy_change_drains_immediately_with_original_safeguards(trial, monkeypatch, case):
    server, vision = trial.server, trial.vision
    original = model.slot_snapshot
    reads = 0

    async def rows(client):
        nonlocal reads
        if server.ended:
            reads += 1
            if case == "reused":
                server.rows[3]["id_task"] += 1
            if case == "persistent" or case == "transient" and reads <= 2:
                raise httpx.ReadError("private")
        return await original(client)

    async def resident(target):
        return (10001, 902, 1234.1) if case == "resident" and server.ended else server.worker

    monkeypatch.setattr(model, "slot_snapshot", rows)
    monkeypatch.setattr(model, "resident", resident)
    if case == "worker":
        monkeypatch.setattr(model, "alive", lambda worker: not server.ended)
    if case == "decode":
        server.streaming[3].set()
    task = trial.submit()
    await server.wait(lambda: server.issued and server.status()["requests"][0]["accepted"])
    assert trial.change()
    confirmed = case in ("prefill", "decode", "transient")
    with pytest.raises(_Pause if confirmed else _Unreleased):
        await asyncio.wait_for(task, 1)
    start, = trial.events("invalidated")
    end, = trial.events("discarded")
    assert start["accepted"] == "1" and int(start["acceptedNs"]) <= int(start["pauseNs"]) <= int(end["cancelNs"])
    assert server.issued == server.ended == [3] and vision.unreleased != confirmed
    if case in ("transient", "persistent"):
        assert reads == (4 if confirmed else 3)
        assert trial.caplog.text.count("event=retry") == 2
    if confirmed:
        assert server.observations[-2:] == [[], []]


@pytest.mark.parametrize("cause", ["other-slot", "deferred"])
async def test_model_admission_remains_monitored_while_waiting_for_first_signal(trial, cause):
    server = trial.server
    server.progress = False
    task = trial.submit()
    await server.wait(lambda: server.issued)
    await trial.interrupt()
    if cause == "other-slot":
        server.rows[0].update(is_processing=True, id_task=73)
    else:
        server.deferred = True
    with pytest.raises(_Unreleased):
        await asyncio.wait_for(task, 1)
    stop, = trial.events("hard")
    assert stop["accepted"] == stop["signalNs"] == "0"
    assert stop["foreground"] == str(int(cause == "other-slot"))
    assert f"trigger={cause} " in trial.caplog.text
    assert server.issued == [3] and trial.vision.unreleased


async def test_busy_reply_after_confirmation_cutoff_cannot_win_a_race_with_the_timer(trial, monkeypatch):
    server = trial.server
    reading, resume = asyncio.Event(), asyncio.Event()
    original = model.slot_snapshot

    async def rows(client):
        sample = await original(client)
        if server.issued and not server.ended:
            reading.set()
            await resume.wait()
            # Advance only this wave's clock as the pending busy reply returns.
            # The event loop has not yet run the expiry callback.
            offset = int((wave._POLICY_WAIT + .1) * 1e9)

            def now():
                return time.monotonic_ns() + offset

            monkeypatch.setattr(wave, "time", SimpleNamespace(monotonic_ns=now, monotonic=lambda: now() / 1e9))
        return sample

    monkeypatch.setattr(model, "slot_snapshot", rows)
    task = trial.submit(review=True)
    await asyncio.wait_for(reading.wait(), 1)
    await trial.interrupt()
    resume.set()
    with pytest.raises(_Unreleased):
        await asyncio.wait_for(task, 1)
    end, = trial.events("discarded")
    assert int(end["sampleNs"]) <= int(end["pauseNs"]) < int(end["sampledNs"]) <= int(end["cancelNs"])
    assert int(end["sampledNs"]) - int(end["pauseNs"]) > wave._POLICY_WAIT * 1e9
    assert "trigger=policy-timeout" in trial.caplog.text
    assert end["accepted"] == "0" and trial.vision.unreleased
