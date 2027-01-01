"""Public model upload, admission and response lifetime, without loading weights."""

import asyncio
import time

import httpx
import pytest

from tests.fixtures.gateway import (
    MCP_URLS, SERVICE_ID, _TrackedStream, _read_http_request, _request, _root_config, _write_http_response, MODEL,
    RESUME, clients,
)
from vastarmorai_service_manager import gateway
from vastarmorai_service_manager.request_gate import HEARTBEAT_TIMEOUT


CONTROL = MODEL + "/control"
LOOKUP = "/v1/streams/lookup"
MCP = f"/{SERVICE_ID}/mcp"
RELAY = "/cors-proxy?url=https://icons.example/data"
MIB = 1024 * 1024


def test_default_limits_and_opt_in_relay():
    settings = gateway.parse_gateway_settings(_root_config())
    assert settings.max_model_request_body_bytes == 256 * MIB
    assert settings.max_concurrent_model_requests == 16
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
        assert app.state.proxy._model_slots._value == 16


async def test_rejects_excessive_or_invalid_length_before_reading():
    async def unwanted():
        pytest.fail("must not consume the body")
        yield b""

    async with clients(lambda _: pytest.fail("must not forward"), maxModelRequestMiB=1) as (app, web):
        for length, status in [(str(MIB + 1), 413), ("-1", 400), ("not-a-number", 400)]:
            response = await web.post(MODEL, headers={"content-length": length}, content=unwanted())
            assert response.status_code == status
        assert app.state.proxy._model_slots._value == 16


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

    async with clients(lambda _: httpx.Response(200), enableCorsProxy=True) as (app, web):
        try:
            async with asyncio.timeout(5):
                for method, path, count, shared_paths in [
                    ("POST", MODEL, 16, ["/completions", "/v1/embeddings"]),
                    ("POST", CONTROL, 4, [LOOKUP]),
                    ("GET", RESUME, 8, []),
                    ("GET", "/models", 16, []),
                    ("POST", RELAY, 24, []),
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
        assert app.state.proxy._relay_slots._value == 24
        assert (await web.post(MODEL)).status_code == 200


async def test_default_admission_includes_requests_queued_inside_an_eight_slot_model():
    native = asyncio.Semaphore(8)
    release = asyncio.Event()
    forwarded = asyncio.Queue()
    running = set()

    async def upstream(request):
        number = int(request.content)
        forwarded.put_nowait(number)
        async with native:
            running.add(number)
            try:
                await release.wait()
                return httpx.Response(200, json=number)
            finally:
                running.remove(number)

    async with clients(upstream) as (app, web), asyncio.timeout(5), asyncio.TaskGroup() as group:
        def start(number):
            return group.create_task(web.post(MODEL, content=str(number).encode()))

        requests = {i: start(i) for i in range(16)}
        assert {await forwarded.get() for _ in requests} == set(requests)
        assert len(running) == 8
        assert app.state.proxy.main_slots.snapshot()["mainDemand"] == 16
        overflow = await web.post(MODEL, content=b"16")
        assert overflow.status_code == 429 and overflow.headers["retry-after"] == "1"
        assert overflow.json() == {"error": "model_concurrency_limit"} and forwarded.empty()

        # Cancelling one queued caller releases its admission without disturbing
        # the eight streams still waiting for upstream response headers.
        cancelled = requests.pop(next(iter(requests.keys() - running)))
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        requests[17] = start(17)
        assert await forwarded.get() == 17 and len(running) == 8
        release.set()
    assert all(task.result().json() == i for i, task in requests.items())
    assert not running and app.state.proxy._model_slots._value == 16


@pytest.mark.parametrize("cancel", [False, True])
async def test_resumed_generation_blocks_expiry_and_maintenance_until_it_finishes(cancel, monkeypatch):
    release = asyncio.Event()
    entered = asyncio.Event()
    idle = asyncio.Event()

    def upstream(request):
        if request.url.path == RESUME:
            entered.set()
            return httpx.Response(200, stream=_TrackedStream(release))
        if request.url.path == "/mcp":
            idle.set()
            return httpx.Response(200, stream=_TrackedStream(asyncio.Event()))
        return httpx.Response(200)

    async with clients(upstream) as (app, web):
        writes = app.state.writes
        channel = asyncio.create_task(web.get(MCP))
        generation = asyncio.create_task(web.get(RESUME))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            await asyncio.wait_for(idle.wait(), 2)
            assert writes.active == writes.business_snapshot()["active"] == 1
            with monkeypatch.context() as pending:
                pending.setattr(gateway.lifecycle_gate, "maintenance_pending", lambda: True)
                assert (await asyncio.wait_for(web.get(RESUME), 2)).status_code == 503
            writes.tasks["stale"] = time.monotonic() - HEARTBEAT_TIMEOUT - 1
            writes.expire = writes.tasks.clear
            assert not writes.drain()
            assert "stale" in writes.tasks
            for path in (RESUME, RESUME + "/"):
                rejected = await asyncio.wait_for(web.get(path), 2)
                assert rejected.status_code == 503 and rejected.headers["x-vastarmor-gate"] == "maintenance"
            assert (await web.get("/models")).status_code == 200
            if cancel:
                writes.resume()
                generation.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await generation
            else:
                release.set()
                assert (await generation).status_code == 200
            assert writes.active == writes.business_snapshot()["active"] == 0
            assert writes.drain() and not writes.tasks
            assert not channel.done()
            assert (await asyncio.wait_for(web.get(RESUME), 2)).status_code == 503
        finally:
            for task in (generation, channel):
                task.cancel()
            await asyncio.gather(generation, channel, return_exceptions=True)


@pytest.mark.parametrize("result", ["redirect", "denied", "transport_error", "cancel"])
async def test_relay_keeps_slot_through_redirects_and_returns_it_on_every_exit(result):
    started, finish = asyncio.Event(), asyncio.Event()
    stream = _TrackedStream(finish)

    async def upstream(request):
        if request.url.path == "/data":
            if result == "transport_error":
                raise httpx.ReadError("mock outage")
            target = "https://127.0.0.1/" if result == "denied" else "/next"
            return httpx.Response(302, headers={"location": target})
        started.set()
        return httpx.Response(200, stream=stream)

    async with clients(upstream, enableCorsProxy=True) as (app, web):
        slots = app.state.proxy._relay_slots = asyncio.BoundedSemaphore(1)
        task = asyncio.create_task(web.get(RELAY))
        try:
            if result in {"redirect", "cancel"}:
                await asyncio.wait_for(started.wait(), 2)
                assert slots.locked()
                assert (await web.get(RELAY)).status_code == 429
                if result == "cancel":
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                else:
                    finish.set()
                    assert (await task).status_code == 200
                assert stream.close_count == 1
            else:
                assert (await task).status_code == (403 if result == "denied" else 502)
            assert slots._value == 1
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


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
@pytest.mark.parametrize("stage", ["upload", "headers", "race", "start", "stream", "closing", "end"])
@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("path,slot_name", [(MODEL, "_model_slots"), (MCP, "_mcp_slots"), (RELAY, "_relay_slots")])
async def test_proxy_slot_owned_until_response_and_released_once(asgi, stage, cancel, path, slot_name):
    blocked, disconnect, never = asyncio.Event(), asyncio.Event(), asyncio.Event()
    class Stream(_TrackedStream):
        async def aclose(self):
            if stage == "closing":
                blocked.set()
                await asyncio.sleep(0.05)
            await super().aclose()

    stream = Stream(None if stage in {"closing", "end"} else never)
    sent = False
    listening = False
    reads = 0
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
        nonlocal sent, listening, reads
        if not sent:
            sent = True
            if stage == "upload":
                blocked.set()
            return {"type": "http.request", "body": b"x", "more_body": stage == "upload"}
        assert not listening, "only one disconnect listener may own receive"
        reads += 1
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
        elif message["type"] == "http.response.body":
            if stage == "end" and not message.get("more_body"):
                blocked.set()
                await never.wait()
            elif stage == "stream":
                blocked.set()

    settings = dict(maxConcurrentModelRequests=1, maxConcurrentMcpRequests=1, enableCorsProxy=True)
    async with clients(upstream, **settings) as (app, web):
        if path == RELAY:
            app.state.proxy._relay_slots = asyncio.BoundedSemaphore(1)
        route, _, query = path.partition("?")
        scope = _request(app, "POST").scope
        scope.update(path=route, raw_path=route.encode(), query_string=query.encode(),
                     asgi={"version": "3.0", "spec_version": asgi})
        task = asyncio.create_task(app(scope, receive, send))
        try:
            await asyncio.wait_for(blocked.wait(), timeout=2)
            assert getattr(app.state.proxy, slot_name).locked()
            assert (await web.post(path)).status_code == 429
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=2)
            else:
                disconnect.set()
                await asyncio.wait_for(task, timeout=2)
            assert getattr(app.state.proxy, slot_name)._value == 1
            assert app.state.writes.active == app.state.writes.business_snapshot()["active"] == 0
            assert not listening and reads == 1
            assert stream.close_count == int(handed_upstream)
            assert stopped.is_set() == (stage in {"headers", "race"})
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("path", [MCP, RELAY])
async def test_proxy_drops_unsent_error_response_when_its_caller_disconnects(path):
    disconnect = asyncio.Event()
    uploaded = False

    async def upstream(_):
        disconnect.set()
        raise httpx.ReadError("mock outage")

    async def receive():
        nonlocal uploaded
        if not uploaded:
            uploaded = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(_):
        pytest.fail("response was not started when the caller disconnected")

    async with clients(upstream, enableCorsProxy=True) as (app, _):
        route, _, query = path.partition("?")
        scope = _request(app, "POST").scope
        scope.update(path=route, raw_path=route.encode(), query_string=query.encode())
        await asyncio.wait_for(app(scope, receive, send), 2)
        assert disconnect.is_set()
        assert app.state.writes.active == app.state.writes.business_snapshot()["active"] == 0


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


@pytest.mark.parametrize("role", ["system", "user", "tool"])
async def test_smartxh_receives_materials_instructions_even_on_follow_up(role):
    import json
    from vastarmorai_mcp_materials.server import TOOL_CATEGORIES
    from vastarmorai_mcp_materials.support import OFFICIAL_PRIORITY

    tools = [{"type": "function", "function": {"name": name}} for name in TOOL_CATEGORIES]
    initial = [{"role": "system", "content": "简短回答"}] if role == "system" else []
    history = [{"role": "user", "content": "瀚铠官网客服热线是多少？"}]
    if role == "tool":
        history.append({"role": "tool", "content": "只作为正文", "tool_call_id": "xx"})
    payload = {"model": "SmartXH", "messages": initial + history, "tools": tools, "stream": True}

    def upstream(request):
        assert int(request.headers["content-length"]) == len(request.content)
        body = json.loads(request.content)
        if role == "tool":
            assert body["messages"][0]["role"] == "system"
            assert OFFICIAL_PRIORITY in body["messages"][0]["content"]
            assert body["messages"][1:] == history
            assert "reasoning_effort" not in body and "max_tokens" not in body
        else:
            assert body["messages"][1:] == history
            assert body["messages"][0]["role"] == "system"
            prompt = body["messages"][0]["content"]
            assert "本轮条件" in prompt and OFFICIAL_PRIORITY not in prompt
            assert not initial or prompt.startswith("简短回答\n\n")
            assert body["reasoning_effort"] == "low" and body["max_tokens"] == 1024
        assert body["tools"] == tools and body["stream"]
        assert body.get("tool_choice") == (None if role == "tool" else "required")
        assert gateway.grounded_chat(request.content, MIB) is None
        return httpx.Response(200, content=b"ok")

    async with clients(upstream) as (_, web):
        assert (await web.post(MODEL, json=payload)).content == b"ok"


@pytest.mark.parametrize("field", ["n_predict", "max_completion_tokens", "max_tokens"])
@pytest.mark.parametrize("limit", [-1, 0, 32, 4096])
def test_lookup_budget_is_bounded_without_raising_client_limits(field, limit):
    import json
    from vastarmorai_mcp_materials.server import TOOL_CATEGORIES

    tools = [{"type": "function", "function": {"name": name}} for name in TOOL_CATEGORIES]
    history = [{"role": "user", "content": "瀚铠显卡个人送修条件"}]
    request = {"model": "SmartXH", "messages": history, "tools": tools, field: limit}
    for option in ({"chat_template_kwargs": {"enable_thinking": False}},
                   {"chat_template_kwargs": {"reasoning_effort": "high"}},
                   {"reasoning_budget_tokens": 0}, {"thinking_budget_tokens": 12}, {"reasoning_effort": "off"}):
        sent = json.loads(gateway.grounded_chat(json.dumps({**request, **option}).encode(), MIB))
        assert sent[field] == (limit if 0 <= limit <= 1024 else 1024)
        assert (sent.keys() & {"n_predict", "max_completion_tokens", "max_tokens"}) == {field}
        assert sent.get("reasoning_effort") == option.get("reasoning_effort")
        assert all(sent[k] == value for k, value in option.items())
    history.append({"role": "tool", "content": "送修资料"})
    answer = json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))
    assert answer[field] == limit and "reasoning_effort" not in answer


def test_lookup_omits_only_previous_materials_payloads_without_losing_call_context():
    import json
    from vastarmorai_mcp_materials.server import TOOL_CATEGORIES

    tools = [{"type": "function", "function": {"name": name}} for name in TOOL_CATEGORIES]
    calls = [{"id": name, "type": "function", "function": {"name": name, "arguments": '{"query":"说明书"}'}}
             for name in ("get_service_support_info", "another_tool")]
    messages = [
        {"role": "user", "content": "瀚铠显卡怎么拆装？"},
        {"role": "assistant", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "another_tool", "content": "保留其他工具结果"},
        {"role": "tool", "tool_call_id": "get_service_support_info", "content": "整份旧说明书"},
        {"role": "assistant", "content": "见拆装一节"},
        {"role": "user", "content": "这份手册里给出了拆装螺丝的精确扭矩吗？"},
    ]
    request = {"model": "SmartXH", "messages": messages, "tools": tools}
    sent = json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))["messages"][1:]
    assert sent[:3] == messages[:3] and sent[4:] == messages[4:]
    assert "重新查询" in sent[3]["content"] and "旧说明书" not in sent[3]["content"]
    messages.extend([{"role": "assistant", "tool_calls": calls[:1]},
                     {"role": "tool", "tool_call_id": "get_service_support_info", "content": "本轮证据"}])
    assert json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))["messages"][1:] == messages


def test_materials_prompt_preserves_other_client_choices_and_request_limits():
    import json
    from vastarmorai_mcp_materials.server import TOOL_CATEGORIES

    tools = [{"type": "function", "function": {"name": name}} for name in TOOL_CATEGORIES]
    payload = {"model": "SmartXH", "messages": [{"role": "user", "content": "Hi"}], "tools": tools}
    for overrides in ({"model": "other"}, {"tool_choice": "none"}, {"tool_choice": "required"},
                      {"tools": tools[1:]}, {"tools": [None, *tools]}, {"messages": []},
                      {"messages": [{"role": "system", "content": []}]}):
        assert gateway.grounded_chat(json.dumps({**payload, **overrides}).encode(), MIB) is None
    body = json.dumps(payload).encode()
    assert gateway.grounded_chat(body, len(body)) is None
    assert gateway.grounded_chat(body[:-1], MIB) is None


def test_first_official_lookup_excludes_web_then_restores_the_complete_catalog():
    import json
    from vastarmorai_mcp_materials.server import TOOL_CATEGORIES

    tools = [{"type": "function", "function": {"name": name}} for name in TOOL_CATEGORIES]
    web = {"type": "function", "function": {"name": "web_search"}}
    messages = [{"role": "user", "content": "AH-SAMPLE 产品规格和用途"}]
    request = {"model": "SmartXH", "messages": messages, "tools": [web, *tools]}

    def sent():
        return json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))

    assert sent()["tools"] == tools and sent()["tool_choice"] == "required"
    messages.extend([{"role": "assistant", "tool_calls": [tools[0]]}, {"role": "tool", "content": "无证据"}])
    assert sent()["tools"] == request["tools"] and "tool_choice" not in sent()
    assert "不再并行重复检索" in sent()["messages"][0]["content"]
    messages.extend([{"role": "assistant", "content": "未能核实"}, {"role": "user", "content": "之前那款呢？"}])
    assert sent()["tool_choice"] == "required"
    messages[-1]["content"] = [{"type": "text", "text": "瀚铠产品说明书在哪下载？"}]
    assert sent()["tool_choice"] == "required"
    for question in ("瀚铠创作大赛什么时候报名？", "VST3D01 的尺寸是多少？", "报名地点呢？",
                     "它的 FreeBSD 驱动版本呢？", "官方微信最新一篇呢？"):
        messages[-1]["content"] = question
        assert sent()["tool_choice"] == "required"
    for question in ("请帮我把瀚铠这两个字翻译成英文", "帮我创作一首瀚铠主题诗", "微软官网最新驱动",
                     "英伟达官网驱动怎么下载", "这个算式 23+19 等于几", "帮我计算 23+19"):
        messages[-1]["content"] = question
        assert "tool_choice" not in sent()
    messages.extend([{"role": "assistant", "content": "42"}, {"role": "user", "content": "那明天呢？"}])
    assert "tool_choice" not in sent()


def _customer_request(question, *, prior="", tool="get_products_info", **settings):
    from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, TOOL_CATEGORIES

    tools = [{"type": "function", "function": {"name": name}}
             for name in [*TOOL_CATEGORIES, KNOWLEDGE_TOOL, "web_search"]]
    history = []
    if prior:
        calls = [{"id": name, "function": {"name": name, "arguments": "{}"}}
                 for name in ([tool] if isinstance(tool, str) else tool)]
        history = [{"role": "user", "content": prior}, {"role": "assistant", "tool_calls": calls},
            *({"role": "tool", "tool_call_id": call["id"], "content": "历史结果"} for call in calls),
            {"role": "assistant", "content": "已答复"}]
    history.append({"role": "user", "content": question})
    return {"model": "SmartXH", "messages": history, "stream": False, "tools": tools, **settings}


@pytest.mark.parametrize("question", [
    "请问个人申请送保要哪些凭证？", "个人送修先联系谁？", "显卡个人送保的照片格式和大小",
    "工包卡可以申请质保吗", "Radeon RX-7600-XT 外接供电", "ＲＸ６９００ＸＴ 驱动",
    "7800XT 和 7900xtx 哪款显存大", "RX7900XTLP16GB 具体尺寸", "AI PRO R9700 的接口",
    "StarrySky 系列显卡有哪些型号", "超合金显卡有哪些颜色？", "eGPU Dock 电源规格",
])
def test_graphics_and_personal_service_enquiries_request_only_evidence(question):
    import json

    request = _customer_request(question)
    first = json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))
    assert first["tool_choice"] == "required" and first["tools"] == request["tools"][:-2]
    assert first["max_tokens"] == 1024 and first["reasoning_effort"] == "low"
    assert "只输出工具调用" in first["messages"][0]["content"]
    assert first["messages"][-1]["content"] == question
    request["messages"].extend([{"role": "assistant", "tool_calls": [
        {"id": "result", "function": {"name": "get_service_support_info"}}]},
        {"role": "tool", "tool_call_id": "result", "content": "本轮资料"}])
    answer = json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))
    assert answer["tools"] == request["tools"] and answer["messages"][-1]["content"] == "本轮资料"
    assert not {"tool_choice", "max_tokens", "reasoning_effort"}.intersection(answer)


@pytest.mark.parametrize("question", [
    "明天要下雨吗？", "苹果手机怎么送修", "我的快递运费是多少", "家里电视没有信号",
    "星空的颜色", "能帮我探索合金的用途吗", "我坐的是 R1234 次列车", "RTX 4090 是几瓦",
    "英伟达显卡个人送保流程", "华硕 RX 6800 能申请质保吗", "蓝宝石 7800XT 有没有个人送保",
    "给 RX 7900 XT 写一首诗", "把 RX 7600 的规格翻译成英文", "这个算式 23+19 等于几",
    "换个话题，Linux 怎么配置网络", "微软官网的驱动下载地址", "其他品牌的 RX 6700 呢",
    "我问的是技嘉显卡，供电怎么接", "RX 6600 并非瀚铠，能不能申请售后",
])
def test_unrelated_topics_do_not_inherit_a_customer_lookup(question):
    import json

    for prior in ("", "RX 6800 如何安装驱动？"):
        request = _customer_request(question, prior=prior, tool="get_service_support_info")
        sent = json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))
        assert "tool_choice" not in sent and sent["tools"] == request["tools"]


@pytest.mark.parametrize(("prior", "question", "category"), [
    ("RX 7900 XT 电源要求", "650 W，剩余 285 mm，有几厘米余量？", "products"),
    ("RX 6600 XT 规格", "机箱最长支持 220 mm，外接电源 500 瓦", "products"),
    ("RX 7800 XT 能装进小机箱吗", "还剩 28 厘米，放得下吗？", "products"),
    ("RX 6800 XT 尺寸", "那 23 cm 呢？", "products"),
    ("RX 7900 XT 电源要求", "550 瓦够不够？", "products"),
    ("RX 6800 XT 机箱空间", "供电是两个 8 pin 吗？", "products"),
    ("eGPU Dock 有多少接口", "能保两年吗？", "products"),
    ("RX 7600 和 7700 XT 规格比较", "第二个的核心频率呢？", "products"),
    ("RX 6800 驱动", "Ubuntu 24.04 呢？", "service_support"),
    ("RX 6800 驱动下载", "我用 Linux，Windows 版本通用吗？", "service_support"),
    ("个人送保怎么申请", "能帮忙查一下维修进度吗？", "service_support"),
    ("显卡保修几年", "工包呢？", "service_support"),
    ("RX 6800 升级以后花屏", "回滚后还是这样", "service_support"),
])
def test_customer_followups_recheck_the_immediately_preceding_subject(prior, question, category):
    import json

    request = _customer_request(question, prior=prior, tool=f"get_{category}_info")
    sent = json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))
    assert sent["tool_choice"] == "required" and sent["tools"] == request["tools"][:-2]
    assert "历史结果" not in str(sent) and sent["messages"][-1]["content"] == question
    request["messages"][-1:-1] = [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "您好"}]
    sent = json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))
    assert "tool_choice" not in sent


@pytest.mark.parametrize("question", [
    "长方形长 30 厘米，宽 20 厘米，面积是多少？", "把 25 cm 换算成毫米",
    "请问 50 mm 加上 12 厘米是多少", "一条绳子分成 12 cm 和 7 cm 两段，原长多少？",
    "刚才的 280 毫米等于多少厘米", "这个电源 500W 换算成千瓦是多少？",
    "一盏灯 25W，一天用多少度电", "屏幕对角线 80 cm 对应几英寸？",
    "换个话题，测量余量 15 mm 能放下吗", "其他品牌显卡 550 W 足够吗",
])
def test_units_and_standalone_calculations_do_not_extend_a_product_lookup(question):
    import json

    request = _customer_request(question, prior="RX 7600 机箱和电源要求")
    sent = json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))
    assert "tool_choice" not in sent and sent["tools"] == request["tools"]


@pytest.mark.parametrize("prior_tools", [
    ("get_knowledge_info",), ("get_products_info",), ("get_knowledge_info", "get_products_info"),
])
def test_explicit_topic_and_evidence_source_override_prior_tools(prior_tools):
    import json

    def select(text):
        request = _customer_request(text, prior="官网资料与后台实测数据", tool=prior_tools)
        return request, json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))

    for text in ("换个话题，Linux 怎么配置网络", "题外话，如何检查手机的卡是否正常", "刚才的 230 mm 等于多少厘米？"):
        request, sent = select(text)
        assert "tool_choice" not in sent and sent["tools"] == request["tools"]
    for text in ("换个话题，瀚铠 RX 7600 显卡外接供电规格", "RX 7700 XT 的显卡尺寸是多少",
                 "瀚铠显卡的电源要求", "AH-TEST 这张卡需要多大电源"):
        request, sent = select(text)
        assert sent["tool_choice"] == "required" and sent["tools"] == request["tools"][:-2]
    for text in ("换个话题，查询后台资料里的显卡配置", "瀚铠 RX 7600 的性能实测数据"):
        request, sent = select(text)
        assert sent["tool_choice"] == "required" and sent["tools"] == request["tools"][-2:-1]
    if "get_products_info" in prior_tools:
        request, sent = select("这张显卡能装进限长 300 mm 的机箱吗？")
        assert sent["tool_choice"] == "required" and sent["tools"] == request["tools"][:-2]
    if "get_knowledge_info" in prior_tools:
        request, sent = select("双卡和三卡差距大吗？")
        assert sent["tool_choice"] == "required" and sent["tools"] == request["tools"][-2:-1]
    request, sent = select("换个话题，对照瀚铠官网规格和后台资料核对显卡配置")
    assert sent["tools"] == request["tools"][:-2] and sent["tool_choice"] == "required"
    request["messages"].extend([{"role": "assistant", "tool_calls": [
        {"id": "fresh", "function": {"name": "get_products_info"}}]},
        {"role": "tool", "tool_call_id": "fresh", "content": "新官网结果"}])
    supplement = json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))
    assert supplement["tools"] == request["tools"][-2:-1] and supplement["tool_choice"] == "required"
    assert "新官网结果" in str(supplement) and "历史结果" not in str(supplement)


async def test_simultaneous_customer_questions_keep_their_own_lookup_scope():
    import json

    received = {}
    ready = asyncio.Event()

    async def upstream(request):
        body = json.loads(request.content)
        received[body["messages"][-1]["content"]] = body
        if len(received) == 3:
            ready.set()
        await asyncio.wait_for(ready.wait(), 3)
        return httpx.Response(200, content=b"ok")

    board, support, unrelated = "RX 7600 规格", "个人送保如何申请", "Linux 怎么创建用户"
    requests = [_customer_request(board), _customer_request(support), _customer_request(unrelated)]
    async with clients(upstream) as (_, browser):
        await asyncio.gather(*(browser.post(MODEL, json=body) for body in requests))
    assert received[board]["tool_choice"] == received[support]["tool_choice"] == "required"
    assert "tool_choice" not in received[unrelated]
    for override in ({"tools": []}, {"tool_choice": "none"}, {"tool_choice": "required"},
                     {"tool_choice": {"type": "function", "function": {"name": "web_search"}}}):
        assert gateway.grounded_chat(json.dumps({**requests[0], **override}).encode(), MIB) is None


def test_followup_keeps_text_array_system_instructions():
    import json
    from vastarmorai_mcp_materials.server import TOOL_CATEGORIES
    from vastarmorai_mcp_materials.support import OFFICIAL_PRIORITY

    tools = [{"type": "function", "function": {"name": name}} for name in TOOL_CATEGORIES]
    system = {"role": "system", "content": [{"type": "text", "text": "简短回答"}]}
    history = [system, {"role": "user", "content": "查询官网"}]
    request = {"model": "SmartXH", "messages": history, "tools": tools}
    assert json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))["tool_choice"] == "required"
    history.extend([{"role": "assistant", "tool_calls": [tools[0]]}, {"role": "tool", "content": "资料"}])
    reply = gateway.grounded_chat(json.dumps(request).encode(), MIB)
    instructions = json.loads(reply)["messages"][0]["content"]
    assert instructions[:-1] == system["content"] and OFFICIAL_PRIORITY in instructions[-1]["text"]
    assert gateway.grounded_chat(reply, MIB) is None
    history.extend([{"role": "assistant", "content": "答复"}, {"role": "user", "content": "刚才那项呢？"}])
    assert json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))["tool_choice"] == "required"


def test_single_product_miss_avoids_parallel_repeat_during_web_fallback():
    import json
    from vastarmorai_mcp_materials.server import TOOL_CATEGORIES

    tools = [{"type": "function", "function": {"name": name}} for name in [*TOOL_CATEGORIES, "web_search"]]
    call = {"id": "p", "type": "function", "function": {"name": "get_products_info"}}
    history = [{"role": "user", "content": "瀚铠型号规格"}, {"role": "assistant", "tool_calls": [call]}]
    miss = {"status": "no_results", "category": "Products", "results": []}

    def sent(data, ident="p", **overrides):
        result = {"role": "tool", "tool_call_id": ident, "content": data}
        request = {"model": "SmartXH", "messages": [*history, result], "tools": tools, **overrides}
        payload = json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))
        assert payload["tools"] == tools and "tool_choice" not in payload
        return payload.get("parallel_tool_calls")

    assert sent(json.dumps(miss)) is False
    block = {"type": "text", "text": json.dumps(miss)}
    assert sent([block]) is False
    assert sent([block, block]) is None
    assert sent(json.dumps(miss), parallel_tool_calls=True) is True
    assert sent(json.dumps(miss), ident="other") is None
    assert sent("RESPONSE CONTRACT: source_unverified") is None
    for extra in ({"status": "ok"}, {"responseMode": "source_unverified"}, {"clarification": "请给出完整型号"}):
        assert sent(json.dumps({**miss, **extra})) is None


@pytest.mark.parametrize("question", [
    "第二个型号的频率高吗", "后者的显存更大？", "表中第 2 款显卡的接口",
    "第二个的核心频率呢？", "第二个型号呢？", "第一张卡呢？",
])
def test_product_followup_keeps_user_order_in_search_and_answer(question):
    import json

    request = _customer_request(question, prior="RX 7600 和 RX 7800 XT 比较")
    request["messages"][-2]["content"] = "第一个型号有多个版本，第二个没有记录。"
    for complete in (False, True):
        if complete:
            request["messages"].extend([
                {"role": "assistant", "tool_calls": [{"id": "now", "function": {"name": "get_products_info"}}]},
                {"role": "tool", "tool_call_id": "now", "content": "当前结果"},
            ])
        sent = json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))
        assert "用户原问题" in sent["messages"][0]["content"]
        assert "表格为准" in sent["messages"][0]["content"]
        assert ("tool_choice" in sent) != complete
        assert [m["content"] for m in sent["messages"] if m["role"] == "user"] == [
            "RX 7600 和 RX 7800 XT 比较", question,
        ]
    other = _customer_request("换个话题，写一首关于第二个产品的诗", prior="RX 7600 和 RX 7800 XT 比较")
    ordinary = json.loads(gateway.grounded_chat(json.dumps(other).encode(), MIB))
    assert "用户原问题" not in ordinary["messages"][0]["content"]
    assert "tool_choice" not in ordinary
