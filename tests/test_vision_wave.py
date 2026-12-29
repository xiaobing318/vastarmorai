"""Fixed-wave GPU scheduling with a controllable, in-memory SmartXH transport."""

import asyncio
from contextlib import asynccontextmanager
from functools import partial
import json
import logging
from types import SimpleNamespace

import httpx
import pytest

from vastarmorai_service_manager.materials_sync import vision_model as model, vision_wave as wave
from vastarmorai_service_manager.materials_sync.embedding_runtime import EmbeddingRuntime
from vastarmorai_service_manager.materials_sync.vision import VisionRuntime, _Pause, _Unreleased
from vastarmorai_service_manager.materials_sync.vision_execution import capture


def _chunk(delta, finish=None, **extra):
    event = {"choices": [{"delta": delta, "finish_reason": finish}], **extra}
    return ("data: " + json.dumps(event) + "\n\n").encode()


class _Stream(httpx.AsyncByteStream):
    def __init__(self, server, slot):
        self.server = server
        self.slot = slot

    async def __aiter__(self):
        server, slot = self.server, self.slot
        try:
            if server.progress:
                if slot in server.prefill:
                    await server.prefill[slot].wait()
                yield _chunk({"role": "assistant"}, prompt_progress={"total": 200, "processed": 0})
            await server.streaming[slot].wait()
            yield _chunk({"reasoning_content": "never log this"})
            await server.finish[slot].wait()
            yield _chunk({"content": str(slot)}, finish="length" if slot == server.bad else "stop")
            server.rows[slot]["is_processing"] = False
            yield b"data: [DONE]\n\n"
        finally:
            server.ended.append(slot)
            if slot != server.stuck:
                server.rows[slot]["is_processing"] = False


class _Server:
    worker = (10001, 901, 1234.0)

    def __init__(self):
        self.rows = {i: {"id": i, "is_processing": False, "prompt": "private", "n_ctx": 8192} for i in range(4)}
        self.issued = []
        self.bodies = []
        self.prefill = {}
        self.expected_effort = "xhigh"
        self.task_base = 0
        self.ended = []
        self.revision = "current"
        self.streaming = [asyncio.Event() for _ in self.rows]
        self.finish = [asyncio.Event() for _ in self.rows]
        self.idle = self.progress = self.allowed = True
        self.block_probe = self.deferred = False
        self.bad = self.stuck = None
        self.observations = []
        self.paused_slots = None
        self.scheduler = SimpleNamespace(repository=SimpleNamespace(head=lambda: SimpleNamespace(revision=self.revision)),
                                         log=logging.getLogger("test-wave"))
        self.scheduler.embedding = EmbeddingRuntime(False, self.scheduler.log)
        self.vision = VisionRuntime(SimpleNamespace(sampler=object()), self.scheduler)
        self.vision._block_reason = lambda **_: "" if self.allowed and not self.vision.unreleased else "service"
        self.vision.level = "xhigh"

    async def ready(self, seconds):
        if self.block_probe:
            await asyncio.Future()
        return self.idle

    async def respond(self, request):
        assert request.url.params["autoload"] == "false"
        if request.url.path == "/metrics":
            return httpx.Response(200, text=f"llamacpp:requests_deferred {int(self.deferred)}\n")
        if request.url.path == "/slots":
            if self.paused_slots:
                await self.paused_slots.wait()
            self.observations.append([k for k, v in self.rows.items() if v["is_processing"]])
            return httpx.Response(200, json=list(self.rows.values()))
        body = json.loads(request.content)
        assert body["return_progress"]
        self.bodies.append(body)
        assert body["chat_template_kwargs"]["enable_thinking"]
        assert body["reasoning_control"] and body["reasoning_format"] == "auto"
        assert "max_tokens" not in body
        if self.expected_effort:
            assert body["reasoning_effort"] == self.expected_effort
        else:
            assert "reasoning_effort" not in body
        slot = body["id_slot"]
        assert slot not in self.issued
        self.issued.append(slot)
        self.rows[slot].update(is_processing=True, id_task=self.task_base + slot + 1)
        return httpx.Response(200, stream=_Stream(self, slot))

    def status(self):
        return self.vision.snapshot()["visionProgress"]

    async def wait(self, condition):
        async with asyncio.timeout(2):
            while not condition():
                await asyncio.sleep(.005)

    @asynccontextmanager
    async def run(self, count=2, guard=lambda rows: True, *, json_object=False, purpose="understand"):
        self.vision._resident = self.worker
        requests = []
        for index in range(count):
            request = partial(model.deep_complete, prompt=f"private {index}", json_object=json_object)
            request.purpose = purpose
            execution = capture(self.vision, self.revision, request)
            requests.append(wave.Request(request, lambda: False, execution=execution))
        async with httpx.AsyncClient(transport=httpx.MockTransport(self.respond), base_url="http://local") as client:
            task = asyncio.create_task(wave.run(self.vision, self, client, self.worker, self.revision, requests, guard))
            try:
                async with asyncio.timeout(3):
                    yield task
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.fixture
def server(monkeypatch):
    server = _Server()

    async def resident(_):
        return server.worker

    monkeypatch.setattr(model, "resident", resident)
    monkeypatch.setattr(model, "alive", lambda value: value == server.worker)
    return server


async def test_fixed_wave_staggers_prefill_then_uses_distinct_slots_and_returns_in_order(server, caplog):
    caplog.set_level(logging.DEBUG, logger="test-wave")
    async with server.run(3) as task:
        await server.wait(lambda: server.status().get("requests") and server.status()["requests"][0]["accepted"])
        await asyncio.sleep(.12)
        assert server.issued == [3] and not server.status()["streaming"]
        server.streaming[3].set()
        await server.wait(lambda: len(server.issued) == 2)
        assert server.status()["active"] == 2 and server.status()["width"] == 3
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
