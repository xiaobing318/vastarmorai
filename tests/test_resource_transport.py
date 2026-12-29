"""The live slot reader must finish a bounded response before publishing a sample."""
import asyncio
import json

import httpx
import pytest

from vastarmorai_service_manager import resource_transport as transport


_LIMIT = 256 * 1024


def client_for(handler):
    return httpx.AsyncClient(base_url="http://127.0.0.1:8080", trust_env=False,
                             transport=httpx.MockTransport(handler))


async def chunks(*parts):
    for part in parts:
        yield part


async def test_slot_read_preserves_shape_and_dates_first_nonempty_chunk(monkeypatch):
    rows = [
        {"id": 0, "id_task": 12, "is_processing": True, "n_ctx": 8192, "n_prompt_tokens": 120,
         "n_prompt_tokens_processed": 90, "n_prompt_tokens_cache": 30, "next_token": [{"n_decoded": 5}]},
        {"id": 1, "is_processing": False, "n_ctx": 8192, "n_prompt_tokens": 0},
    ]
    data = json.dumps(rows).encode()
    name = "owner/模型 + A&B"
    clock = [0, 0]
    monkeypatch.setattr(transport, "time", lambda: clock[0])
    monkeypatch.setattr(transport, "monotonic", lambda: clock[1])

    def valid():
        return True

    async def observe(request):
        assert request.extensions["live_valid"] is valid
        assert request.method == "GET" and request.url.path == "/slots"
        assert request.url.params.multi_items() == [("model", name), ("autoload", "false")]
        assert request.headers["accept-encoding"] == "identity"

    async def stream():
        yield b""
        clock[:] = [1234.5, 50.1]
        yield data[:1]
        clock[:] = [1234.7, 50.3]
        yield data[1:]
        clock[:] = [1234.9, 50.5]

    response = httpx.Response(200, content=stream())
    async with client_for(lambda request: response) as client:
        client.event_hooks["request"].append(observe)
        assert await transport.read_slots(client, name, valid) == (rows, 1234.5, 50.1)
        assert response.is_closed and clock == [1234.9, 50.5]


@pytest.mark.parametrize("status", [204, 302, 403, 404, 503])
async def test_non_200_keeps_status_without_redirect_or_body_read(status):
    async def unreadable():
        pytest.fail("Unexpected response body read")
        yield b""

    response = httpx.Response(status, headers={"Location": "/private-data"}, content=unreadable())
    async with client_for(lambda request: response) as client:
        with pytest.raises(httpx.HTTPStatusError) as failure:
            await transport.read_slots(client, "private-data", lambda: True)
        assert failure.value.response.status_code == status and response.is_closed
        assert "private-data" not in str(failure.value)


async def test_limit_is_inclusive_and_enforced_during_streaming():
    async def body():
        yield b"[" + b" " * (_LIMIT - 2)
        yield b"]"
        yield b" "
        pytest.fail("Read beyond the limit")

    allowed = httpx.Response(200, content=b"[]" + b" " * (_LIMIT - 2))
    oversized = httpx.Response(200, content=body())
    replies = iter([allowed, oversized])
    async with client_for(lambda request: next(replies)) as client:
        assert (await transport.read_slots(client, "model", lambda: True))[0] == []
        with pytest.raises(ValueError):
            await transport.read_slots(client, "model", lambda: True)
        assert oversized.is_closed


@pytest.mark.parametrize("headers", [{"Content-Encoding": "gzip"}, {"Content-Encoding": "Identity, br"},
                                     {"Content-Length": str(_LIMIT + 1)}, {"Content-Length": "invalid"}])
async def test_invalid_headers_rejected_before_reading(headers):
    async def body():
        pytest.fail("Rejected headers must not trigger a body read")
        yield b"[]"

    response = httpx.Response(200, headers=headers, content=body())
    async with client_for(lambda request: response) as client:
        with pytest.raises(ValueError):
            await transport.read_slots(client, "model", lambda: True)
        assert response.is_closed


@pytest.mark.parametrize(("headers", "data"), [({}, b""), ({}, b"private-data"), ({}, b"["),
                                              ({"Content-Length": "12"}, b"[]")])
async def test_invalid_or_incomplete_json_does_not_leak_content(headers, data):
    response = httpx.Response(200, headers=headers, content=chunks(data))
    async with client_for(lambda request: response) as client:
        with pytest.raises(ValueError) as failure:
            await transport.read_slots(client, "model", lambda: True)
        assert response.is_closed and "private-data" not in str(failure.value)


async def test_broken_trailer_after_complete_json_is_not_success():
    async def broken():
        yield b"[]"
        raise httpx.RemoteProtocolError("incomplete chunked read")

    response = httpx.Response(200, content=broken())
    async with client_for(lambda request: response) as client:
        with pytest.raises(httpx.RemoteProtocolError):
            await transport.read_slots(client, "model", lambda: True)
        assert response.is_closed


@pytest.mark.parametrize("cancel", [False, True])
async def test_stalled_trailer_obeys_total_deadline_and_cancellation(cancel):
    waiting = asyncio.Event()

    async def slow():
        yield b"[]"
        waiting.set()
        await asyncio.Event().wait()

    response = httpx.Response(200, content=slow())
    async with client_for(lambda request: response) as client, asyncio.timeout(3):
        task = asyncio.create_task(transport.read_slots(client, "model", lambda: True))
        await waiting.wait()
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
            await task
        assert response.is_closed


async def test_expired_generation_cannot_send_or_publish():
    current = False

    async def body():
        nonlocal current
        yield b"[]"
        current = False

    response = httpx.Response(200, content=body())
    async with client_for(lambda request: response) as client:
        with pytest.raises(ValueError):
            await transport.read_slots(client, "model", lambda: current)
        assert not response.is_stream_consumed
        current = True
        with pytest.raises(ValueError):
            await transport.read_slots(client, "model", lambda: current)
        assert response.is_closed
