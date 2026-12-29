"""Only a waiting, unambiguous single chat may use a verified free foreground slot."""

import asyncio
import hashlib
from io import BytesIO
import json

import httpx
import pytest
from starlette.requests import Request

from tests.test_gateway_model import MODEL, clients
from vastarmorai_service_manager.gateway_priority import InferenceHandoff


NAME = "test/云"
DIGEST = hashlib.sha256(NAME.encode()).hexdigest()
CHAT = {"model": NAME, "messages": [{"role": "user", "content": "你好"}]}
WIRE = b" \n" + json.dumps(CHAT, ensure_ascii=False).encode() + b"\r\n"


def _wait(gate, raw=WIRE, *, headers=(), path=MODEL, query=b"", limit=1024 * 1024,
          content_type=b"application/json", method="POST", length=None):
    request = Request({
        "type": "http", "method": method, "path": path, "raw_path": path.encode(), "query_string": query,
        "headers": [(b"content-length", length or str(len(raw)).encode()), (b"content-type", content_type), *headers],
    })
    body = BytesIO()
    body.write(raw)
    return body, asyncio.create_task(gate.before_generation(request, body, limit))


@pytest.mark.parametrize("path", [MODEL, "/chat/completions"])
async def test_single_chat_is_pinned_in_gateway_only_during_verified_handoff(path):
    seen = []

    def upstream(request):
        assert int(request.headers["content-length"]) == len(request.content)
        seen.append(json.loads(request.content))
        return httpx.Response(200, content=b"ok")

    chat = {**CHAT, "stream": True, "temperature": 0, "max_tokens": 73, "n": 1,
            "chat_template_kwargs": {"enable_thinking": False}}
    async with clients(upstream) as (app, web):
        gate = app.state.proxy.handoff
        await web.post(path, json=chat)
        gate.observe(10)
        task = asyncio.create_task(web.post(path, json=chat))
        try:
            async with asyncio.timeout(.5):
                while not gate._waiters:
                    await asyncio.sleep(0)
                assert seen == [chat]
                gate.offer(10, DIGEST)
                assert (await task).status_code == 200
                assert not gate._released.is_set()
        finally:
            gate.observe(-10)
            await task
        await web.post(path, json=chat)
        assert seen == [chat, {**chat, "id_slot": 0}, chat]


async def test_only_matching_ordinary_chat_overlaps_drain_in_gateway(monkeypatch):
    seen = []

    def upstream(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, content=b"ok")

    history = [{"role": "system", "content": "Be brief"}, *CHAT["messages"],
               {"role": "assistant", "content": "Hello"},
               {"role": "user", "content": [{"type": "text", "text": "How are you?"}]}]
    chat = {**CHAT, "messages": history, "stream": False, "temperature": .2, "top_p": .75}
    async with clients(upstream) as (app, web):
        gate = app.state.proxy.handoff
        gate.observe(11)
        original = gate.before_generation
        entered = asyncio.Queue()

        async def wait(*args):
            entered.put_nowait(True)
            await original(*args)

        monkeypatch.setattr(gate, "before_generation", wait)
        async with asyncio.timeout(1), asyncio.TaskGroup() as group:
            tagged = group.create_task(web.post(MODEL, json=CHAT, headers={"x-conversation-id": "session"}))
            tools = group.create_task(web.post(MODEL, json={**CHAT, "tools": []}))
            winner = group.create_task(web.post(MODEL, json=chat,
                                                headers={"content-type": "application/json; charset=UTF-8"}))
            try:
                for _ in range(3):
                    await entered.get()
                gate.offer(11, DIGEST)
                assert (await winner).status_code == 200
                assert not tagged.done() and not tools.done()
                assert seen == [{**chat, "id_slot": 0}]
            finally:
                gate.observe(-11)
        assert len(seen) == 3 and CHAT in seen and {**CHAT, "tools": []} in seen


@pytest.mark.parametrize("cancel", [False, True])
async def test_one_existing_matching_waiter_per_wave_even_if_cancelled(cancel):
    gate = InferenceHandoff()
    gate.observe(3)
    other, mismatch = _wait(gate, json.dumps({**CHAT, "model": NAME.upper()}).encode())
    first, winner = _wait(gate)
    second, sibling = _wait(gate)
    await asyncio.sleep(0)
    gate.offer(3, DIGEST)
    gate.offer(3, DIGEST)
    if cancel:
        winner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await winner
        assert first.getvalue() == WIRE
    else:
        await asyncio.wait_for(winner, .2)
        assert json.loads(first.getvalue()) == {**CHAT, "id_slot": 0}
        assert first.getvalue().replace(b',"id_slot":0', b'') == WIRE
    gate.observe(3)
    gate.offer(3, DIGEST)
    await asyncio.sleep(0)
    assert not sibling.done() and not mismatch.done()
    gate.observe(-3)
    await asyncio.gather(sibling, mismatch)
    assert second.getvalue() == WIRE and json.loads(other.getvalue())["model"] == NAME.upper()
    assert not gate._waiters


async def test_stale_preoffered_switched_and_expired_waves_never_pin():
    gate = InferenceHandoff()
    gate.observe(7)
    gate.offer(7, DIGEST)
    raw, task = _wait(gate)
    await asyncio.sleep(0)
    gate.offer(7, DIGEST)
    await asyncio.sleep(0)
    assert not task.done()
    gate.observe(8)
    await task
    assert raw.getvalue() == WIRE
    raw, task = _wait(gate)
    await asyncio.sleep(0)
    gate.offer(7, DIGEST)
    gate.offer(9, DIGEST)
    gate.offer(8, DIGEST.upper())
    gate.offer(8, DIGEST + ",bad")
    await asyncio.sleep(0)
    assert not task.done()
    gate.offer(8, DIGEST)
    gate.observe(-8)
    await task
    assert raw.getvalue() == WIRE
    gate.observe(9)
    raw, task = _wait(gate)
    await asyncio.sleep(0)
    gate.offer(9, DIGEST)
    gate._until = 0
    await task
    assert raw.getvalue() == WIRE


async def test_no_offer_survives_a_wave_change_or_a_lapsed_lease():
    gate = InferenceHandoff()
    gate.observe(1)
    first, stale = _wait(gate)
    await asyncio.sleep(0)
    gate.offer(1, DIGEST)
    gate.observe(2)
    await stale
    assert first.getvalue() == WIRE
    gate._until = 0
    gate.observe(2)
    second, renewed = _wait(gate)
    await asyncio.sleep(0)
    gate.offer(2, DIGEST)
    gate.observe(-1)
    await asyncio.sleep(0)
    assert not renewed.done()
    gate.observe(-2)
    await renewed
    assert second.getvalue() == WIRE


async def test_no_matching_offer_within_original_timeout_leaves_no_waiter(monkeypatch):
    gate = InferenceHandoff()
    monkeypatch.setattr(gate, "MAX_WAIT", .02)
    gate.observe(4)
    body, task = _wait(gate)
    await asyncio.sleep(0)
    gate.offer(4, "0" * 64)
    gate.offer(4, DIGEST)
    await asyncio.wait_for(task, .5)
    assert body.getvalue() == WIRE and not gate._waiters and not gate._released.is_set()


async def test_ambiguous_requests_wait_for_normal_release_without_rewriting():
    gate = InferenceHandoff()
    invalid = [
        {"id_slot": 0}, {"id_slot": None}, {"n": 2}, {"n": True}, {"n_cmpl": 2}, {"best_of": 2},
        {"prompt": ["a", "b"]}, {"tools": []}, {"tool_choice": "none"}, {"response_format": {}},
        {"chat_template_kwargs": {"enable_thinking": "false"}}, {"reasoning_control": True},
        {"stream": 1}, {"temperature": float("nan")}, {"max_tokens": False},
        {"messages": [CHAT["messages"]]}, {"messages": [{"role": "tool", "content": "text"}]},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]},
    ]
    inputs = [(json.dumps({**CHAT, **fields}).encode(), {}) for fields in invalid]
    inputs.extend((raw, {}) for raw in (
        WIRE.replace(b'"model"', b'"model":"other","mo\\u0064el"'),
        WIRE.replace(b'"role"', b'"role":"tool","role"'),
        WIRE.replace(b'"model"', b'"temperature":1e999,"model"'),
        WIRE.replace("你好".encode(), b"\\ud800"), WIRE + b"{}", b"\xef\xbb\xbf" + WIRE,
        WIRE.decode().encode("utf-16"), WIRE + b" " * 1024 ** 2,
    ))
    inputs.extend((WIRE, {"headers": [pair]}) for pair in (
        (b"content-type", b"application/json"), (b"content-length", b"1"), (b"content-encoding", b"gzip"),
        (b"transfer-encoding", b"chunked"), (b"x-conversation-id", b"history"),
        (b"x-vastarmor-turn", b"t"), (b"x-vastarmor-task", b"a" * 64),
    ))
    inputs.extend((WIRE, options) for options in (
        {"query": b"model=other"}, {"path": "/v1/completions"}, {"method": "PUT"}, {"length": b"1"},
        {"content_type": b"text/plain"}, {"content_type": b"application/json; charset=utf-16"},
        {"content_type": b"application/json,application/json"}, {"limit": len(WIRE) + 1},
    ))
    # Each case gets its own wave. No ineligible request may be hidden behind a winning sibling.
    for wave, (raw, kwargs) in enumerate(inputs, start=1):
        gate.observe(wave)
        body, task = _wait(gate, raw, **kwargs)
        await asyncio.sleep(0)
        gate.offer(wave, DIGEST)
        await asyncio.sleep(0)
        try:
            assert not task.done(), wave
        finally:
            gate.observe(-wave)
            await task
        assert body.getvalue() == raw
