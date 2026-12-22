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


def test_live_section_followups_and_text_array_system_instructions():
    import json
    from tests.materials_live import SECTIONS
    from vastarmorai_mcp_materials.server import TOOL_CATEGORIES
    from vastarmorai_mcp_materials.support import OFFICIAL_PRIORITY

    tools = [{"type": "function", "function": {"name": name}} for name in TOOL_CATEGORIES]
    system = {"role": "system", "content": [{"type": "text", "text": "简短回答"}]}
    for primary, boundary in SECTIONS.values():
        history = [system, {"role": "user", "content": primary}]
        request = {"model": "SmartXH", "messages": history, "tools": tools}
        assert json.loads(gateway.grounded_chat(json.dumps(request).encode(), MIB))["tool_choice"] == "required"
        history.extend([{"role": "assistant", "tool_calls": [tools[0]]}, {"role": "tool", "content": "资料"}])
        reply = gateway.grounded_chat(json.dumps(request).encode(), MIB)
        instructions = json.loads(reply)["messages"][0]["content"]
        assert instructions[:-1] == system["content"] and OFFICIAL_PRIORITY in instructions[-1]["text"]
        assert gateway.grounded_chat(reply, MIB) is None
        history.extend([{"role": "assistant", "content": "答复"}, {"role": "user", "content": boundary}])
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
