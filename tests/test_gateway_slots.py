"""Model slot grants remain disjoint under foreground arrivals and cancellations."""
import asyncio
from hashlib import sha256
import json
import time

import httpx
import pytest
from starlette.requests import Request

from tests.fixtures.gateway import MODEL, MCP_URLS, _request, _root_config, clients
from vastarmorai_service_manager import gateway
from vastarmorai_service_manager.gateway_priority import InferenceHandoff
from vastarmorai_service_manager.materials_sync.slot_leases import WaveLease
from vastarmorai_service_manager.session_live_ipc import ACTIVITY_PATH, LEASE_HEADER, LIVE_KEY_HEADER, WAVE_HEADER


CHAT = {"model": "Test", "messages": [{"role": "user", "content": "hello"}]}
POOL = dict(model=sha256(b"Test").hexdigest(), worker=[9999, 123, 456.0], total=8, free=list(range(8)))
GRANT = dict(POOL, width=6)


def test_final_grant_is_consumed_once_and_never_passes_a_waiter_or_a_sealed_wave():
    gate = InferenceHandoff()
    gate.lease(10, GRANT)
    assert gate.lease(10, {"authorize": 7})["authorizedNs"] > 0
    assert not gate.lease(10, {"authorize": 7})["authorizedNs"]
    assert not gate.lease(10, {"authorize": 0})["authorizedNs"]
    with pytest.raises(ValueError):
        gate.lease(10, {"authorize": True})
    request = Request({"type": "http", "method": "POST", "path": MODEL, "headers": []})
    gate.slots.enter(request)
    assert not gate.lease(10, {"authorize": 6})["authorizedNs"]
    assert gate.slots.chat(request, POOL["model"]) == 0
    assert gate.lease(10, {"authorize": 6})["authorizedNs"] > 0
    gate.lease(10, {"release": [7]})
    assert not gate.lease(10, {"authorize": 7})["authorizedNs"]
    ticket = time.monotonic_ns()
    assert gate.lease(0, dict(POOL, total=7, free=[], verify=ticket))["verifySlot"] == -1
    assert not gate.lease(10, {"authorize": 5})["authorizedNs"]
    gate.lease(0, {"verify": -ticket})
    gate.slots.submitted(request)
    request.state.mainAccepted = True
    gate.slots.leave(request, confirmed=False)
    assert not gate.lease(10, {"authorize": 5})["authorizedNs"]
    for _ in range(2):
        gate.lease(0, {"retired": _retirement(worker=[9999, 456, 789.])})
    assert not gate.slots.snapshot()["mainPending"]
    assert not gate.lease(10, {"authorize": 5})["authorizedNs"]
    gate.observe(-10)
    assert not gate.lease(10, {"authorize": 5})


@pytest.mark.parametrize("expired", [False, True])
async def test_authorization_honors_gateway_deadline_even_after_another_heartbeat(expired):
    handoff = InferenceHandoff()
    handoff.LEASE = .75
    deadline = 0

    class Peer:
        async def business_activity(self, *, wave, lease=None):
            nonlocal deadline
            if not lease:
                handoff.observe(wave)
                return
            reply = handoff.lease(wave, lease)
            if "authorize" in lease:
                if expired:
                    reply["leaseUntilNs"] = time.monotonic_ns()
                deadline = reply["leaseUntilNs"]
                handoff.observe(wave)
            return dict(handoff.slots.snapshot(), routeGeneration=3, **reply)

    grant = WaveLease()
    assert await grant.reserve(Peer(), 3, 17, "Test", POOL["worker"], 8, POOL["free"], 1) == [7]
    result = await grant.authorize(3, 17, 7)
    if expired:
        assert result is None
    else:
        at, until = result
        assert until == deadline and 0 < until - at <= handoff.LEASE * 1e9
    assert not await grant.authorize(3, 17, 7)
    await grant.release(17)


@pytest.mark.parametrize("applied", [True, False])
async def test_lost_return_reconciles_only_against_same_wave_and_never_replays(applied):
    handoff = InferenceHandoff()
    calls = []

    class Peer:
        async def business_activity(self, *, wave, lease=None):
            calls.append(lease)
            if lease and ("release" in lease or "authorize" in lease):
                if applied:
                    handoff.lease(wave, lease)
                raise httpx.ReadTimeout("reply lost")
            if lease:
                handoff.lease(wave, lease)
            else:
                handoff.observe(wave)
            return dict(handoff.slots.snapshot(), routeGeneration=3)

    grant = WaveLease()
    assert await grant.reserve(Peer(), 3, 17, "Test", POOL["worker"], 8, POOL["free"], 6) == [7, 6, 5, 4, 3, 2]
    assert not await grant.authorize(4, 17, 7)
    assert not await grant.trim(4, 17, [7])
    assert not await grant.authorize(3, 17, 7)
    assert not await grant.authorize(3, 17, 7)
    assert await grant.trim(3, 17, [7, 5]) == applied
    assert not await grant.trim(3, 17, [7, 5])
    assert calls[1:] == [{"authorize": 7}, {"release": [7, 5]}, None]
    assert grant.background_slots == set(handoff.slots.snapshot()["backgroundSlots"])
    await grant.release(17)


async def test_slots_and_reader_grants_only_from_current_private_wave(tmp_path):
    app = gateway.create_gateway_app({**_root_config(), "usageDb": str(tmp_path / "usage.sqlite3")},
                                     "http://127.0.0.1:8283", MCP_URLS, live_key="test")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="https://test") as web:
        async def post(wave=0, lease=None, status=200, **headers):
            headers[LIVE_KEY_HEADER] = "test"
            if wave:
                headers[WAVE_HEADER] = str(wave)
            if lease is not None:
                headers[LEASE_HEADER] = json.dumps(lease)
            result = await web.post(ACTIVITY_PATH, headers=headers)
            assert result.status_code == status
            return result.json()

        await post(1, GRANT, 403, Origin="https://test")
        for item in (dict(GRANT, width=True), dict(GRANT, free=[7, 7]), dict(GRANT, worker=None),
                     dict(GRANT, free=[-1]), dict(GRANT, model=""), {"verify": 0}, "invalid"):
            await post(1, item, 400)
        assert not (await post(1, dict(GRANT, free=[1])))["backgroundSlots"]
        assert (await post(2, GRANT))["backgroundSlots"] == [7, 6, 5, 4, 3, 2]
        grant = await post(2, {"authorize": 7})
        assert 0 < grant["leaseUntilNs"] - grant["authorizedNs"] <= InferenceHandoff.LEASE * 1e9
        assert not (await post(2, {"authorize": 7}))["authorizedNs"]
        await post(2, {"release": [0]}, 400)
        ticket = time.monotonic_ns()
        wrong = await post(lease=dict(POOL, worker=[9999, 321, 456.0], verify=ticket))
        assert (wrong["mainDemand"], wrong["verifySlot"]) == (1, -1)
        assert wrong["mainWaiting"] == 1
        granted = await post(lease=dict(POOL, verify=ticket))
        assert (granted["mainDemand"], granted["foregroundSlots"], granted["verifySlot"]) == (1, [0], 0)
        assert granted["mainWaiting"] == 0
        assert (await post(2, {"release": [2, 3, 4]}))["backgroundSlots"] == [7, 6, 5]
        assert (await post(-1))["leaseWave"] == 2
        assert (await post(-2))["leaseWave"] == 0
        assert (await post(2, GRANT))["backgroundSlots"] == []
        assert (await post(3, GRANT))["backgroundSlots"] == [7, 6, 5, 4, 3, 2]
        returned = await post(lease={"verify": -ticket})
        assert [e[2] for e in returned["mainEvents"]] == [1, 0]
        assert (await post(lease=dict(POOL, verify=ticket)))["verifySlot"] == -1
        assert not (await post(lease={"verify": -ticket}))["mainDemand"]


async def test_preflight_returns_unused_slots_before_five_chats_and_a_waiting_reader():
    queue = asyncio.Queue()
    done = [asyncio.Event() for _ in range(8)]

    async def upstream(request):
        slot = json.loads(request.content)["id_slot"]
        queue.put_nowait(slot)
        await done[slot].wait()
        return httpx.Response(200, content=b"ok")

    async with clients(upstream) as (app, web), asyncio.timeout(4), asyncio.TaskGroup() as group:
        gate = app.state.proxy.handoff
        gate.lease(1, GRANT)
        gate.lease(1, {"release": [2, 3, 4]})
        for i in range(5):
            group.create_task(web.post(MODEL, json=CHAT))
        assert [await queue.get() for _ in range(5)] == [0, 1, 2, 3, 4]
        assert gate.slots.snapshot()["mainWaiting"] == 0
        ticket = time.monotonic_ns()
        assert gate.lease(0, dict(POOL, verify=ticket))["verifySlot"] == -1
        assert gate.slots.snapshot()["mainDemand"] == 6
        assert gate.slots.snapshot()["mainWaiting"] == 1
        gate.observe(-1)
        assert gate.lease(0, dict(POOL, verify=ticket))["verifySlot"] == 5
        assert gate.slots.snapshot()["mainWaiting"] == 0
        gate.lease(0, {"verify": -ticket})
        for i in (0, 1, 2):
            done[i].set()
        while gate.slots.snapshot()["mainDemand"] != 2:
            await asyncio.sleep(0)
        gate.lease(2, GRANT)
        state = gate.slots.snapshot()
        assert state["foregroundSlots"] == [3, 4]
        assert state["backgroundSlots"] == [7, 6, 5, 2, 1, 0]
        done[4].set()
        done[3].set()
    assert not gate.slots.snapshot()["mainDemand"]


async def test_six_chat_burst_queues_natively_and_seals_the_wave_after_native_requests_finish():
    queue = asyncio.Queue()
    pinned = [asyncio.Event(), asyncio.Event()]
    native = asyncio.Event()

    async def upstream(request):
        body = json.loads(request.content)
        queue.put_nowait(body)
        await (pinned[body["id_slot"]] if "id_slot" in body else native).wait()
        return httpx.Response(200)

    async with clients(upstream) as (app, web), asyncio.timeout(3), asyncio.TaskGroup() as group:
        gate = app.state.proxy.handoff
        gate.lease(1, GRANT)
        for _ in range(6):
            group.create_task(web.post(MODEL, json=CHAT))
        async with asyncio.timeout(.5):
            bodies = [await queue.get() for _ in range(6)]
            assert bodies.count(CHAT) == 4
            assert [body["id_slot"] for body in bodies if "id_slot" in body] == [0, 1]
        state = gate.slots.snapshot()
        assert state["mainDemand"] == 6 and not state["mainWaiting"]
        assert state["mainDrain"] and state["foregroundSlots"] == [0, 1]
        assert state["backgroundSlots"] == [7, 6, 5, 4, 3, 2]
        native.set()
        pinned[0].set()
        while gate.slots.snapshot()["mainDemand"] != 1:
            await asyncio.sleep(0)
        gate.lease(1, {"release": [2]})
        assert gate.slots.snapshot()["mainDrain"]
        ticket = time.monotonic_ns()
        assert gate.lease(0, dict(POOL, verify=ticket))["verifySlot"] == -1
        assert (await web.post(MODEL, json=CHAT)).status_code == 200
        assert await queue.get() == CHAT
        gate.observe(-1)
        assert not gate.slots.snapshot()["mainDrain"]
        assert gate.lease(0, dict(POOL, verify=ticket))["verifySlot"] == 0
        gate.lease(0, {"verify": -ticket})
        pinned[1].set()
    assert gate.slots.snapshot()["mainDemand"] == 0


def test_native_queue_log_flag_only_for_unpinned_requests_in_active_shared_wave():
    gate = InferenceHandoff()

    def admit():
        request = Request({"type": "http", "method": "POST", "path": MODEL, "headers": []})
        gate.slots.enter(request)
        gate.slots.chat(request, POOL["model"])
        return request

    pure = admit()
    assert pure.state.mainNativeQueue is False
    gate.slots.leave(pure, confirmed=True)
    gate.lease(1, GRANT)
    requests = [admit() for _ in range(4)]
    assert [r.state.mainNativeQueue for r in requests] == [False, False, True, True]
    for request in requests:
        gate.slots.leave(request, confirmed=True)
    gate.observe(-1)
    assert gate.slots.snapshot()["mainDemand"] == 0


@pytest.mark.parametrize("extra", [{"n": 2}, {"n_cmpl": 2}, {"id_slot": 7}, {"model": "other"}, {"prompt": ["a"]}])
async def test_ambiguous_request_is_forwarded_immediately_and_seals_remaining_grants(extra):
    seen = []
    body = CHAT | extra

    def upstream(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200)

    async with clients(upstream) as (app, web), asyncio.timeout(2):
        gate = app.state.proxy.handoff
        gate.lease(1, GRANT)
        async with asyncio.timeout(.5):
            await web.post(MODEL, json=body)
            await web.post(MODEL, json=CHAT)
        assert seen == [body, CHAT]
        assert gate.slots.snapshot()["mainDrain"]
        assert not gate.slots.snapshot()["mainWaiting"]
        gate.observe(-1)
        assert not gate.slots.snapshot()["mainDrain"]
        gate.lease(2, GRANT)
        await web.post(MODEL, json=CHAT)
        assert seen[-1] == CHAT | {"id_slot": 0}


async def test_webui_disconnect_keeps_original_producer_until_eof():
    started = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]
    identities = []

    async def serve(request):
        if request.method != "POST":
            return httpx.Response(204)

        payload = json.loads(request.content)
        idx = len(identities)
        assert payload["tools"] == [{"type": "function"}] and payload["reasoning_control"]
        assert payload["id_slot"] == idx
        identities.append(request.headers["x-conversation-id"])

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"data: first\n\n"
                started[idx].set()
                await release[idx].wait()
                yield b"data: [DONE]\n\n"

        return httpx.Response(200, stream=Stream())

    async with clients(serve) as (app, web), asyncio.timeout(4), asyncio.TaskGroup() as group:
        gate = app.state.proxy.handoff
        gate.lease(1, GRANT)
        body = json.dumps({**CHAT, "stream": True, "max_tokens": -1, "reasoning_control": True,
                           "tools": [{"type": "function"}]}).encode()
        disconnected = asyncio.Event()
        scope = _request(app, "POST").scope
        scope.update(path=MODEL, raw_path=MODEL.encode(), headers=[
            (b"x-conversation-id", b"thread"), (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode())])
        responses = [{"type": "http.request", "body": body}]

        async def receive():
            if responses:
                return responses.pop()
            await started[0].wait()
            disconnected.set()
            return {"type": "http.disconnect"}

        async def send(_):
            assert not disconnected.is_set()

        first = group.create_task(app(scope, receive, send))
        await disconnected.wait()
        await web.get("/v1/stream?conv_id=thread&from=0")
        await web.delete("/v1/stream?conv_id=thread")
        assert gate.slots.snapshot()["mainDemand"] == 1
        group.create_task(web.post(MODEL, content=body, headers={
            "content-type": "application/json", "x-conversation-id": "thread"}))
        await started[1].wait()
        assert gate.slots.snapshot()["foregroundSlots"] == [0, 1]
        release[0].set()
        await first
        assert gate.slots.snapshot()["foregroundSlots"] == [1]
        release[1].set()
    assert [e[2] for e in gate.slots.snapshot()["mainEvents"]] == [1, 2, 1, 0]


def test_expired_grant_cannot_be_revived():
    gate = InferenceHandoff()
    gate.lease(1, GRANT)
    gate.slots._until = 0
    gate.observe(1)
    gate.lease(1, GRANT)
    assert gate.slots.snapshot()["backgroundSlots"] == []
    gate.lease(2, GRANT)
    assert not gate.slots.snapshot()["leaseWave"]
    fresh = time.monotonic_ns()
    gate.lease(fresh, GRANT)
    assert gate.slots.snapshot()["leaseWave"] == fresh


def test_reader_invalidation_needs_a_full_snapshot_even_after_a_sibling_returns():
    gate = InferenceHandoff()
    tickets = [time.monotonic_ns() + i for i in range(4)]
    for slot, ticket in enumerate(tickets[:3]):
        assert gate.lease(0, dict(POOL, verify=ticket))["verifySlot"] == slot
    for invalid in (dict(invalidate=False), dict(invalidate=True, abandon=True)):
        with pytest.raises(ValueError):
            gate.lease(0, dict(invalid, verify=-tickets[0]))
    gate.lease(0, {"verify": -tickets[0], "invalidate": True})
    gate.lease(0, {"verify": -tickets[1]})
    assert not gate.slots.sharing
    assert gate.lease(0, dict(POOL, verify=tickets[3], free=[0]))["verifySlot"] == -1
    assert gate.lease(0, dict(POOL, verify=tickets[3], worker=[9999, 444, 999.]))["verifySlot"] == -1
    assert gate.lease(0, dict(POOL, verify=tickets[3]))["verifySlot"] == -1
    assert gate.lease(0, dict(POOL, verify=tickets[3], sampledNs=time.monotonic_ns()))["verifySlot"] == 0
    assert gate.slots.sharing
    for ticket in tickets[2:]:
        gate.lease(0, {"verify": -ticket})


@pytest.mark.parametrize("source", ["reader", "wave", "reader_expired", "wave_expired"])
async def test_pool_invalidation_fences_late_scans_even_after_recovery(source):
    handoff = InferenceHandoff()

    class Peer:
        async def business_activity(self, *, wave, lease=None):
            result = handoff.lease(wave, lease)
            return dict(handoff.slots.snapshot(), routeGeneration=1, **result)

    lease = WaveLease()
    first = time.monotonic_ns()
    assert await lease.reserve(Peer(), 1, first, "Test", POOL["worker"], 8, POOL["free"], 6)
    ticket = time.monotonic_ns()
    early = time.monotonic_ns()
    if source == "wave":
        await lease.release(first, invalidate=True)
    elif source == "wave_expired":
        handoff.slots._until = 0
    else:
        assert handoff.lease(0, dict(POOL, verify=ticket))["verifySlot"] == 0
        if source == "reader_expired":
            handoff.slots._verified[ticket] = 0
        else:
            handoff.lease(0, {"verify": -ticket, "invalidate": True})
        handoff.observe(-first)
    assert not handoff.slots.snapshot()["leaseWave"] and not handoff.slots.sharing
    handoff.lease(early, GRANT)
    assert not handoff.slots.snapshot()["backgroundSlots"]
    waiting = time.monotonic_ns()
    assert handoff.lease(0, dict(POOL, verify=waiting, sampledNs=early))["verifySlot"] == -1
    assert handoff.lease(0, dict(POOL, verify=waiting, sampledNs=time.monotonic_ns()))["verifySlot"] == 0
    assert handoff.slots.sharing
    late = time.monotonic_ns()
    assert handoff.lease(0, dict(POOL, verify=late, sampledNs=early))["verifySlot"] == -1
    for reader in (late, waiting):
        handoff.lease(0, {"verify": -reader})
    next_wave = time.monotonic_ns()
    handoff.lease(next_wave, GRANT)
    assert handoff.slots.snapshot()["leaseWave"] == next_wave
    assert handoff.lease(next_wave, {"authorize": 7})["authorizedNs"]


@pytest.mark.parametrize("reader", [True, False])
async def test_unconfirmed_release_disables_sharing_without_blocking_native_foreground(reader):
    seen = []

    def upstream(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200)

    async with clients(upstream) as (app, web):
        gate = app.state.proxy.handoff
        gate.lease(1, GRANT)
        if reader:
            ticket = time.monotonic_ns()
            assert gate.lease(0, dict(POOL, verify=ticket))["verifySlot"] == 0
            gate.lease(0, {"verify": -ticket, "abandon": True})
        else:
            gate.lease(1, {"abandon": True})
        gate.lease(2, GRANT)
        assert gate.slots.snapshot()["mainDrain"]
        assert not gate.slots.snapshot()["backgroundSlots"]
        async with asyncio.timeout(.5):
            await web.post(MODEL, json=CHAT)
        assert seen == [CHAT]


async def test_native_chat_blocks_shared_grants_and_seventeenth_request_does_not_count():
    started, release = asyncio.Event(), asyncio.Event()

    async def serve(request):
        started.set()
        await release.wait()
        return httpx.Response(200)

    async with clients(serve) as (app, web), asyncio.timeout(3), asyncio.TaskGroup() as group:
        gate = app.state.proxy.handoff
        chats = [group.create_task(web.post(MODEL, json=CHAT))]
        await started.wait()
        gate.lease(1, GRANT)
        assert not gate.slots.snapshot()["backgroundSlots"]
        chats.extend(group.create_task(web.post(MODEL, json=CHAT)) for _ in range(15))
        while gate.slots.snapshot()["mainDemand"] < 16:
            await asyncio.sleep(0)
        assert (await web.post(MODEL, json=CHAT)).status_code == 429
        assert [e[2] for e in gate.slots.snapshot()["mainEvents"]] == list(range(1, 17))
        assert gate.slots.snapshot()["mainWaiting"] == 0
        release.set()
    assert all(chat.result().status_code == 200 for chat in chats)
    assert not gate.slots.snapshot()["mainDemand"]


def _chunk(identity, final=False):
    item = dict(id=identity, choices=[{"delta": {}, "finish_reason": "stop" if final else None}])
    return b"data: " + json.dumps(item).encode() + b"\n\n" + (b"data: [DONE]\n\n" if final else b"")


class _Broken(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield _chunk("original")
        raise httpx.ReadError("upstream broke while producing")


async def test_replay_reclaims_only_the_original_completion_after_upstream_error():
    replacement = asyncio.Event()
    release = asyncio.Event()
    posts = 0
    sse = {"content-type": "text/event-stream"}

    async def serve(request):
        nonlocal posts
        if request.method == "GET":
            return httpx.Response(200, headers=sse, content=_chunk(request.url.params["from"], True))
        if request.method == "DELETE":
            return httpx.Response(204)
        if request.url.path.endswith("/lookup"):
            return httpx.Response(200, json=[])
        posts += 1
        if posts == 1:
            return httpx.Response(200, headers=sse, stream=_Broken())
        replacement.set()
        await release.wait()
        return httpx.Response(200, headers=sse, content=_chunk("new", True))

    async with clients(serve) as (app, web), asyncio.timeout(4), asyncio.TaskGroup() as group:
        gate = app.state.proxy.handoff
        gate.lease(1, GRANT)
        headers = {"x-conversation-id": "thread"}
        with pytest.raises(RuntimeError):
            await web.post(MODEL, json=CHAT, headers=headers)
        state = gate.slots.snapshot()
        assert state["mainDemand"] == 1 and state["mainPending"] and state["mainDrain"]
        assert state["mainWaiting"] == 0
        assert state["foregroundSlots"] == [0]
        gate.observe(-1)
        await web.delete("/v1/stream?conv_id=thread")
        await web.post("/v1/streams/lookup", json={"conversation_ids": ["thread"]})
        await web.get("/v1/stream?conv_id=other&from=original")
        await web.get("/v1/stream?conv_id=thread&from=new")
        assert gate.slots.snapshot()["mainDemand"] == 1
        group.create_task(web.post(MODEL, json=CHAT, headers=headers))
        await replacement.wait()
        assert gate.slots.snapshot()["mainDemand"] == 2
        for _ in range(2):
            await web.get("/v1/stream?conv_id=thread&from=original")
            assert gate.slots.snapshot()["mainDemand"] == 1
        assert not gate.slots.snapshot()["mainPending"]
        release.set()
    assert [row[2] for row in gate.slots.snapshot()["mainEvents"]] == [1, 2, 1, 0]


@pytest.mark.parametrize("replaced", [False, True])
async def test_interrupted_producer_requires_verified_retirement_before_slot_reuse(replaced):
    async def serve(_):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Broken())

    async with clients(serve) as (app, web):
        gate = app.state.proxy.handoff
        gate.lease(1, GRANT)
        earlier = time.monotonic_ns()
        with pytest.raises(RuntimeError):
            await web.post(MODEL, json=CHAT, headers={"x-conversation-id": "thread"})
        gate.observe(-1)

        def report(slot, **kwargs):
            sample = dict(at=time.monotonic_ns(), model=POOL["model"], worker=POOL["worker"], total=8,
                          rows=[slot, [901, True], *([[-1, False]] * 6)], deferred=False)
            gate.lease(0, {"retired": sample | kwargs})
            return gate.slots.snapshot()["mainDemand"]

        assert report([7, True]) == 1
        assert report([7, False], at=earlier) == 1
        assert report([7, False], model="a"*64) == 1
        assert report([7, False]) == 1
        assert report([7, False], deferred=True) == 1
        assert report([8, False]) == 1
        gate.lease(2, GRANT)
        assert not gate.slots.snapshot()["backgroundSlots"]
        if replaced:
            assert report([17, True], worker=[9999, 789, 1024.]) == 0
        else:
            assert report([7, False]) == 1
            assert report([7, False]) == 0
        gate.lease(3, GRANT)
        assert gate.slots.snapshot()["backgroundSlots"] == [7, 6, 5, 4, 3, 2]


async def test_reconciliation_only_sends_counters_of_one_verified_worker(monkeypatch):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from vastarmorai_service_manager.materials_sync import activity, vision_model

    worker = tuple(POOL["worker"])
    probe = activity.ActivityProbe(None)
    probe._capacity = SimpleNamespace(vision=SimpleNamespace(target=SimpleNamespace(name="Test"),
                                                           _resident=worker, _verified_parallel=2))
    peer = SimpleNamespace(business_activity=AsyncMock())
    probe._peers["gateway"] = peer
    targets = ("gateway",)

    @asynccontextmanager
    async def connection(_):
        response = httpx.Response(200, request=httpx.Request("GET", "http://test/props"), json={"total_slots": 2})
        yield SimpleNamespace(get=AsyncMock(return_value=response))

    monkeypatch.setattr(activity, "_targets", lambda _: (1, targets))
    monkeypatch.setattr(vision_model, "connection", connection)
    monkeypatch.setattr(vision_model, "resident", AsyncMock(side_effect=[worker, (9999, 2, 3.), worker, worker]))
    monkeypatch.setattr(vision_model, "slot_snapshot", AsyncMock(return_value={
        0: {"id_task": 4, "is_processing": True, "prompt": "private"}, 1: {"is_processing": False}}))
    monkeypatch.setattr(vision_model, "deferred", AsyncMock(return_value=False))
    await probe._reconcile(1, targets)
    peer.business_activity.assert_not_awaited()
    await probe._reconcile(1, targets)
    sample = peer.business_activity.await_args.kwargs["lease"]["retired"]
    assert sample["total"] == 2
    assert sample["rows"] == [[4, True], [-1, False]]
    assert sample["worker"] == list(worker)
    assert "private" not in str(sample)
    monkeypatch.setattr(vision_model, "resident", AsyncMock(return_value=worker))
    monkeypatch.setattr(vision_model, "slot_snapshot", AsyncMock(return_value={0: {"is_processing": False}}))
    with pytest.raises(ValueError, match="Incomplete native pool"):
        await probe._reconcile(1, targets)
    peer.business_activity.assert_awaited_once()


def _retirement(**kwargs):
    return dict(at=time.monotonic_ns(), model=POOL["model"], worker=POOL["worker"], total=8,
                rows=[[-1, False] for _ in range(8)], deferred=False) | kwargs


def test_interrupted_native_queue_request_still_counts_after_wave_returns_until_pool_is_quiet():
    gate = InferenceHandoff()
    gate.lease(1, GRANT)
    requests = [Request({"type": "http", "method": "POST", "path": MODEL, "headers": []}) for _ in range(3)]
    for request in requests:
        gate.slots.enter(request)
        gate.slots.chat(request, POOL["model"])
        gate.slots.submitted(request)
        request.state.mainAccepted = True
    assert requests[-1].state.mainNativeQueue
    for i, request in enumerate(requests):
        gate.slots.leave(request, confirmed=i < 2)
    gate.observe(-1)
    for deferred in (False, True, False):
        gate.lease(0, {"retired": _retirement(deferred=deferred)})
        assert gate.slots.snapshot()["mainDemand"] == 1
        assert gate.slots.snapshot()["mainDrain"]
    gate.lease(0, {"retired": _retirement()})
    assert gate.slots.snapshot()["mainDemand"] == 0
    assert not gate.slots.snapshot()["mainDrain"]


async def test_reused_task_id_needs_two_idle_pool_reads_without_native_or_deferred_requests():
    async def serve(_):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Broken())

    async with clients(serve) as (app, web):
        gate = app.state.proxy.handoff
        gate.lease(1, GRANT)
        with pytest.raises(RuntimeError):
            await web.post(MODEL, json=CHAT, headers={"x-conversation-id": "thread"})
        gate.observe(-1)

        def report(task=8, busy=False, **kwargs):
            rows = [[task, busy], *([[-1, False]] * 7)]
            gate.lease(0, {"retired": _retirement(rows=rows, **kwargs)})
            return gate.slots.snapshot()["mainDemand"]

        assert report(7, True) == 1
        assert report() == 1
        native = Request({"type": "http", "method": "POST", "path": MODEL, "headers": []})
        gate.slots.enter(native)
        assert gate.slots.chat(native, None) is None
        gate.slots.submitted(native)
        assert report() == report() == 2
        gate.slots.leave(native, confirmed=True)
        assert report() == 1
        assert report(deferred=True) == 1
        assert report() == 1
        assert report() == 0
        gate.lease(2, GRANT)
        assert gate.slots.snapshot()["leaseWave"] == 2


@pytest.mark.parametrize("total", [129, 270])
async def test_pending_overflow_preserves_demand_and_restores_sharing_after_verified_idle(total):
    gate = InferenceHandoff()
    for n in range(total):
        request = Request({"type": "http", "method": "POST", "path": MODEL,
                           "headers": [(b"x-conversation-id", b"thread")]})
        gate.slots.enter(request)
        assert request.state.mainDemand == n + 1
        gate.slots.chat(request, None)
        gate.slots.submitted(request)
        request.state.mainAccepted = True
        gate.slots.leave(request, confirmed=False)
    assert len(gate.slots._pending) == len(gate.slots._front) == 128
    gate.lease(1, GRANT)
    state = gate.slots.snapshot()
    assert state["mainPending"] and state["mainOverflow"] and state["mainDrain"]
    assert not state["backgroundSlots"] and state["mainDemand"] == total
    gate.lease(0, {"retired": _retirement()})
    assert gate.slots.snapshot()["mainDemand"] == total
    gate.lease(0, {"retired": _retirement()})
    if total > 256:
        assert gate.slots.snapshot()["mainOverflow"]
        gate.lease(0, {"retired": _retirement()})
    state = gate.slots.snapshot()
    assert not state["mainPending"] and not state["mainOverflow"] and not state["mainDrain"]
    assert state["mainDemand"] == 0 and state["mainEvents"][-1][-1] == 0
    gate.lease(2, GRANT)
    assert gate.slots.snapshot()["leaseWave"] == 2


async def test_headers_timeout_waits_for_late_admission_and_two_verified_full_reads(monkeypatch):
    from types import SimpleNamespace
    from vastarmorai_service_manager import gateway_slots

    async def serve(_):
        raise httpx.ReadError("connection lost before HTTP response")

    async with clients(serve) as (app, web):
        gate = app.state.proxy.handoff
        gate.lease(1, GRANT)
        assert (await web.post(MODEL, json=CHAT)).status_code == 502
        gate.observe(-1)
        assert gate.slots.snapshot()["mainPending"]
        for _ in range(2):
            gate.lease(0, {"retired": _retirement()})
        assert gate.slots.snapshot()["mainDemand"] == 1
        for sample in (
            _retirement(rows=[[-1, False]] * 7),
            _retirement(total=7, rows=[[-1, False]] * 7),
            _retirement(total=9, rows=[[-1, False]] * 9),
            _retirement(rows=[[2**53, True]] * 8),
            _retirement(rows=[[5, True]] * 8),
        ):
            with pytest.raises(ValueError):
                gate.lease(0, {"retired": sample})
        # The request reaches the GPU after the first two idle observations.
        rows = [[17, True], *([[-1, False]] * 7)]
        gate.lease(0, {"retired": _retirement(rows=rows)})
        at = time.monotonic_ns() + 2_000_000_000
        clock = SimpleNamespace(monotonic=time.monotonic, monotonic_ns=lambda: at)
        monkeypatch.setattr(gateway_slots, "time", clock)
        rows[0] = [17, False]
        gate.lease(0, {"retired": _retirement(rows=rows, at=at)})
        gate.lease(0, {"retired": _retirement(rows=rows, at=at)})
        assert gate.slots.snapshot()["mainDemand"] == 1
        at += 1
        gate.lease(0, {"retired": _retirement(rows=rows, at=at)})
        assert not gate.slots.snapshot()["mainPending"]
        gate.lease(2, GRANT)
        assert gate.slots.snapshot()["leaseWave"] == 2


async def test_connect_failure_has_no_native_producer():
    async def serve(_):
        raise httpx.ConnectError("not sent")

    async with clients(serve) as (app, web):
        gate = app.state.proxy.handoff
        gate.lease(1, GRANT)
        assert (await web.post(MODEL, json=CHAT)).status_code == 502
        assert not gate.slots.snapshot()["mainDemand"]
        assert not gate.slots.snapshot()["mainPending"]


async def test_ineligible_resumable_body_recovers_on_worker_replacement():
    async def serve(request):
        assert "id_slot" not in json.loads(request.content)
        raise httpx.ReadError("connection lost before HTTP response")

    async with clients(serve) as (app, web), asyncio.timeout(3):
        gate = app.state.proxy.handoff
        gate.lease(1, GRANT)
        task = asyncio.create_task(web.post(MODEL, json=CHAT | {"n": 2}, headers={"x-conversation-id": "thread"}))
        while not gate.slots.snapshot()["mainDrain"]:
            await asyncio.sleep(0)
        gate.observe(-1)
        assert (await task).status_code == 502
        assert gate.slots.snapshot()["mainDemand"] == 1
        gate.lease(0, {"retired": _retirement(worker=[9999, 444, 999.])})
        assert gate.slots.snapshot()["mainDemand"] == 0
        gate.lease(2, GRANT)
        assert gate.slots.snapshot()["leaseWave"] == 2


async def test_browser_cancels_before_headers_keeps_its_pinned_exchange_until_headers():
    posting = asyncio.Event()
    release = asyncio.Event()

    async def serve(request):
        assert json.loads(request.content)["id_slot"] == 0
        posting.set()
        await release.wait()
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Broken())

    async with clients(serve) as (app, web), asyncio.timeout(3):
        gate = app.state.proxy.handoff
        gate.lease(1, GRANT)
        task = asyncio.create_task(web.post(MODEL, json=CHAT))
        await posting.wait()
        task.cancel()
        await asyncio.sleep(.01)
        assert gate.slots.snapshot()["foregroundSlots"] == [0]
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert gate.slots.snapshot()["mainPending"]
        gate.observe(-1)
        for _ in range(2):
            gate.lease(0, {"retired": _retirement()})
        assert gate.slots.snapshot()["mainDemand"] == 0


async def test_unpinned_chat_binds_recovery_to_first_verified_pool():
    async def serve(_):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Broken())

    async with clients(serve) as (app, web):
        gate = app.state.proxy.handoff
        with pytest.raises(RuntimeError):
            await web.post(MODEL, json={"messages": CHAT["messages"]}, headers={"x-conversation-id": "thread"})
        assert gate.slots.snapshot()["mainPending"]
        gate.lease(0, {"retired": _retirement()})
        with pytest.raises(ValueError, match="width changed"):
            gate.lease(0, {"retired": _retirement(total=4, rows=[[-1, False]] * 4)})
        assert gate.slots.snapshot()["mainPending"]
        gate.lease(0, {"retired": _retirement(worker=[9999, 444, 999.])})
        assert not gate.slots.snapshot()["mainDemand"]


async def test_six_background_grants_route_sixteen_chats_to_two_pins_and_native_queue():
    arrived, release = asyncio.Event(), asyncio.Event()
    bodies = []

    async def serve(request):
        bodies.append(json.loads(request.content))
        if len(bodies) == 16:
            arrived.set()
        await release.wait()
        return httpx.Response(200)

    async with clients(serve) as (app, web), asyncio.timeout(3), asyncio.TaskGroup() as group:
        gate = app.state.proxy.handoff
        gate.lease(1, GRANT)
        for slot in range(2, 8):
            assert gate.lease(1, {"authorize": slot})["authorizedNs"]
        chats = [group.create_task(web.post(MODEL, json=CHAT)) for _ in range(16)]
        await arrived.wait()
        assert sorted(body["id_slot"] for body in bodies if "id_slot" in body) == [0, 1]
        assert bodies.count(CHAT) == 14
        state = gate.slots.snapshot()
        # mainWaiting counts tickets before forwarding. Native queue depth
        # comes from the model and must not be added to the 16 admissions.
        assert state["mainDemand"] == 16 and not state["mainWaiting"]
        assert state["mainDrain"] and state["foregroundSlots"] == [0, 1]
        assert state["backgroundSlots"] == [7, 6, 5, 4, 3, 2]
        gate.lease(1, {"release": [7, 6]})
        assert gate.slots.snapshot()["mainDrain"]
        gate.observe(-1)
        gate.lease(2, GRANT)
        assert not gate.slots.snapshot()["backgroundSlots"]
        release.set()
    assert all(chat.result().status_code == 200 for chat in chats)
    assert not gate.slots.snapshot()["mainDemand"]
    gate.lease(3, GRANT)
    assert gate.slots.snapshot()["backgroundSlots"] == [7, 6, 5, 4, 3, 2]
