"""Public model upload, admission and response lifetime, without loading weights."""

import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest

from tests.test_gateway import (
    MCP_URLS, SERVICE_ID, _TrackedStream, _read_http_request, _request, _root_config,
    _set_upstream_client, _write_http_response,
)
from vastarmorai_service_manager import gateway


MODEL = "/v1/chat/completions"
CONTROL = MODEL + "/control"
LOOKUP = "/v1/streams/lookup"
RESUME = "/v1/stream"
MIB = 1024 * 1024


@asynccontextmanager
async def clients(upstream, **settings):
    app = gateway.create_gateway_app(_root_config(**settings), "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as internal:
        _set_upstream_client(app, internal)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://gateway") as browser:
            yield app, browser


def test_default_limits_and_opt_in_relay():
    settings = gateway.parse_gateway_settings(_root_config())
    assert settings.max_model_request_body_bytes == 256 * MIB
    assert settings.max_concurrent_model_requests == 8
    assert settings.model_request_body_timeout_seconds == 120
    assert settings.enable_cors_proxy is False


@pytest.mark.parametrize("field,value", [
    ("maxModelRequestMiB", 1025), ("maxModelRequestMiB", 0),
    ("maxConcurrentModelRequests", 65), ("maxConcurrentModelRequests", True),
    ("modelRequestBodyTimeoutSeconds", 601), ("modelRequestBodyTimeoutSeconds", 0),
    ("enableCorsProxy", 1),
])
def test_generated_settings_cannot_bypass_limits(field, value):
    with pytest.raises(ValueError, match=field):
        gateway.parse_gateway_settings(_root_config(**{field: value}))


async def test_legacy_proxy_flag_cannot_enable_relay():
    raw = {**_root_config(), "uiProxyEnabled": True}
    app = gateway.create_gateway_app(raw, "http://127.0.0.1:8283", MCP_URLS)
    async with app.router.lifespan_context(app):
        assert app.state.proxy.relay_client is None
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://gateway") as web:
            for method, path in [("GET", "/cors-proxy"), ("POST", "/cors-proxy/")]:
                response = await web.request(method, path)
                assert response.status_code == 403
                assert response.json()["error"] == "proxy_disabled"


@pytest.mark.parametrize("delta", [-1, 0, 1])
@pytest.mark.parametrize("headers", [{}, {"content-length": "1"}])
async def test_model_limit_counts_actual_bytes_before_contacting_upstream(delta, headers):
    received = []

    def upstream(request):
        received.append((request.content, request.headers["content-length"]))
        return httpx.Response(200, content=b"ok")

    async def chunks():
        yield b"a" * (MIB - 2)
        yield b"b" * (2 + delta)

    async with clients(upstream, maxModelRequestMiB=1) as (app, web):
        result = await web.post(MODEL, content=chunks(), headers=headers)
        assert result.status_code == (413 if delta == 1 else 200)
        assert received == ([] if delta == 1 else [(b"a" * (MIB - 2) + b"b" * (2 + delta), str(MIB + delta))])
        assert app.state.proxy._model_slots._value == 8


async def test_rejects_excessive_or_invalid_length_before_reading():
    async def unwanted():
        pytest.fail("must not consume the body")
        yield b""

    async with clients(lambda _: pytest.fail("must not forward"), maxModelRequestMiB=1) as (app, web):
        for length, status in [(str(MIB + 1), 413), ("-1", 400), ("not-a-number", 400)]:
            response = await web.post(MODEL, headers={"content-length": length}, content=unwanted())
            assert response.status_code == status
        assert app.state.proxy._model_slots._value == 8


@pytest.mark.parametrize("method,path", [("POST", CONTROL), ("POST", LOOKUP), ("GET", RESUME), ("GET", "/models")])
async def test_auxiliary_paths_use_the_smaller_body_budget(method, path):
    async with clients(lambda _: pytest.fail("must not forward"), maxRequestBodyBytes=32) as (_, web):
        assert (await web.request(method, path, content=b"x" * 33)).status_code == 413


async def test_concurrency_budgets_are_independent_and_apply_before_upload():
    release = asyncio.Event()
    entered = asyncio.Queue()
    held = []

    async def hold_upload():
        entered.put_nowait(True)
        await release.wait()
        yield b"payload"

    async def rejected():
        pytest.fail("read body beyond capacity")
        yield b""

    async with clients(lambda _: httpx.Response(200)) as (_, web):
        try:
            async with asyncio.timeout(5):
                for method, path, count, shared_paths in [
                    ("POST", MODEL, 8, ["/completions", "/v1/embeddings"]),
                    ("POST", CONTROL, 4, [LOOKUP]),
                    ("GET", RESUME, 8, []),
                    ("GET", "/models", 16, []),
                ]:
                    for _ in range(count):
                        held.append(asyncio.create_task(web.request(method, path, content=hold_upload())))
                        await entered.get()
                    for extra in [path, *shared_paths]:
                        result = await web.request(method, extra, content=rejected())
                        assert result.status_code == 429
                        assert result.headers["retry-after"] == "1"
                assert (await web.get("/sw.js")).status_code == 200
                assert (await web.post(f"/{SERVICE_ID}/mcp")).status_code == 200
        finally:
            release.set()
            responses = await asyncio.gather(*held, return_exceptions=True)
        assert all(result.status_code == 200 for result in responses)
        assert (await web.post(MODEL)).status_code == 200


async def test_model_read_deadline_is_total_and_does_not_apply_to_inference():
    calls = 0

    async def upstream(_):
        nonlocal calls
        calls += 1
        await asyncio.sleep(1.05)
        return httpx.Response(200)

    async def slow():
        for _ in range(3):
            yield b"."
            await asyncio.sleep(0.6)

    async with clients(upstream, modelRequestBodyTimeoutSeconds=1, maxConcurrentModelRequests=1) as (_, web):
        assert (await web.post(MODEL, content=slow())).status_code == 408
        assert (await web.post(MODEL)).status_code == 200
        assert calls == 1


@pytest.mark.parametrize("asgi", ["2.0", "2.4"])
@pytest.mark.parametrize("stage", ["upload", "headers", "race", "start", "stream", "closing"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_model_slot_owned_until_response_and_released_once(asgi, stage, cancel):
    blocked, disconnect, never = asyncio.Event(), asyncio.Event(), asyncio.Event()
    class Stream(_TrackedStream):
        async def aclose(self):
            if stage == "closing":
                blocked.set()
                await asyncio.sleep(0.05)
            await super().aclose()

    stream = Stream(None if stage == "closing" else never)
    sent = False
    listening = False
    handed_upstream = False
    stopped = asyncio.Event()

    async def upstream(_):
        nonlocal handed_upstream
        if stage in {"headers", "race"}:
            blocked.set()
            try:
                await (disconnect if stage == "race" else never).wait()
            finally:
                stopped.set()
        handed_upstream = True
        return httpx.Response(200, stream=stream)

    async def receive():
        nonlocal sent, listening
        if not sent:
            sent = True
            if stage == "upload":
                blocked.set()
            return {"type": "http.request", "body": b"x", "more_body": stage == "upload"}
        assert not listening, "only one disconnect listener may own receive"
        listening = True
        try:
            await disconnect.wait()
            return {"type": "http.disconnect"}
        finally:
            listening = False

    async def send(message):
        if message["type"] == "http.response.start" and stage == "start":
            blocked.set()
            await never.wait()
        elif message["type"] == "http.response.body" and stage != "closing":
            blocked.set()

    async with clients(upstream, maxConcurrentModelRequests=1) as (app, web):
        scope = _request(app, "POST").scope
        scope.update(path=MODEL, raw_path=MODEL.encode(), asgi={"version": "3.0", "spec_version": asgi})
        task = asyncio.create_task(app(scope, receive, send))
        try:
            await asyncio.wait_for(blocked.wait(), timeout=2)
            assert (await web.post(MODEL)).status_code == 429
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=2)
            else:
                disconnect.set()
                await asyncio.wait_for(task, timeout=2)
            assert app.state.proxy._model_slots._value == 1
            assert not listening
            assert stream.close_count == int(handed_upstream)
            assert stopped.is_set() == (stage in {"headers", "race"})
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_real_upstream_receives_exact_length_and_buffer_closes_before_headers(monkeypatch):
    buffers = []
    received = asyncio.Future()
    released = asyncio.Event()
    reply = asyncio.Event()

    class Buffer(gateway.BytesIO):
        def __init__(self):
            super().__init__()
            buffers.append(self)

        def close(self):
            super().close()
            released.set()

    async def upstream(reader, writer):
        try:
            received.set_result(await _read_http_request(reader))
            await reply.wait()
            await _write_http_response(writer, "200 OK", "text/plain", b"done")
        finally:
            writer.close()
            await writer.wait_closed()

    monkeypatch.setattr(gateway, "BytesIO", Buffer)
    async with await asyncio.start_server(upstream, "127.0.0.1", 0) as server:
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        app = gateway.create_gateway_app(_root_config(), url, MCP_URLS)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://gateway") as web:
                payload = b"q" * (MIB + 2)
                request = asyncio.create_task(web.post(MODEL, content=payload))
                try:
                    assert await asyncio.wait_for(received, 2) == ("POST", MODEL, payload)
                    await asyncio.wait_for(released.wait(), 2)
                    assert len(buffers) == 1 and buffers[0].closed
                    reply.set()
                    assert (await asyncio.wait_for(request, 2)).content == b"done"
                finally:
                    reply.set()
                    request.cancel()
                    await asyncio.gather(request, return_exceptions=True)
