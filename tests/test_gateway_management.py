import asyncio
import os
import sqlite3
import uuid

import httpx
import psutil
import pytest
from starlette.requests import Request

from tests.fixtures.gateway import MCP_URLS, SERVICE_ID, _root_config, _set_upstream_client
from vastarmorai_service_manager.gateway import ADMIN_COOKIE, create_gateway_app
from vastarmorai_service_manager.gateway_generation import GenerationProof, StreamBindings
from vastarmorai_service_manager.state import read_json, write_json
from vastarmorai_service_manager.taskflow import task_summary


async def test_reserved_path_and_cookie_isolation_preserve_unrelated_cookies():
    seen = []

    def upstream(request):
        seen.append(dict(request.headers))
        return httpx.Response(200, headers=[
            ("set-cookie", "theme=dark"), ("set-cookie", ADMIN_COOKIE + "=discard"),
            ("set-cookie", ADMIN_COOKIE + "_31811=discard"), ("set-cookie", ADMIN_COOKIE + "View=ok"),
            ("set-cookie", "language=zh"),
        ])

    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as internal:
        _set_upstream_client(app, internal)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://gateway") as client:
            result = await client.post("/v1/chat/completions", headers={
                "cookie": f"style=compact; {ADMIN_COOKIE}=discard; {ADMIN_COOKIE}_443=discard; {ADMIN_COOKIE}View=ok",
                "x-vastarmor-task": "a" * 64, "x-archive-source": "b" * 64})
            assert result.headers.get_list("set-cookie") == ["theme=dark", ADMIN_COOKIE + "View=ok", "language=zh"]
            assert (await client.get("/metrics")).status_code == 404
            assert (await client.get("/vastarmorai/admin/api/session")).status_code == 404
            assert (await client.get("/vastarmorai/admin/api/logs")).status_code == 404
            assert (await client.get("/vastarmorai/admin/api/logs/gateway/files/0")).status_code == 404
    assert len(seen) == 1 and seen[0]["cookie"] == "style=compact; " + ADMIN_COOKIE + "View=ok"
    assert "x-vastarmor-task" not in seen[0]
    assert "x-archive-source" not in seen[0]


async def test_ui_relay_checks_nondefault_management_port_on_each_hop():
    seen = []
    def remote(request):
        seen.append((request.url.host, request.url.port))
        return httpx.Response(302, headers={"location": "https://127.0.0.1:27431/"})

    raw = {**_root_config(enableCorsProxy=True), "adminPort": 27431}
    app = create_gateway_app(raw, "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(remote)) as upstream:
        _set_upstream_client(app, upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://gateway") as web:
            response = await web.get("/cors-proxy", params={"url": "https://icons.example/icon.png"})
    assert response.status_code == 403
    assert seen == [("icons.example", None)]


async def test_public_relay_can_use_the_same_port_as_the_local_admin():
    seen = []
    def remote(request):
        seen.append(request.url.host)
        return httpx.Response(200, content=b"public")

    raw = {**_root_config(enableCorsProxy=True), "adminPort": 443}
    app = create_gateway_app(raw, "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(remote)) as upstream:
        _set_upstream_client(app, upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://gateway") as web:
            for host in ("127.0.0.1", "localhost", "192.168.2.4", "[::1]"):
                assert (await web.get("/cors-proxy", params={"url": f"https://{host}:443/"})).status_code == 403
            response = await web.get("/cors-proxy", params={"url": "https://cdn.example:443/icon"})
    assert response.content == b"public" and seen == ["cdn.example"]

async def test_ui_relay_only_forwards_public_get_headers_to_a_different_origin():
    seen = []
    def remote(request):
        seen.append(request)
        if request.url.host == "icons.example":
            return httpx.Response(302, headers={"location": "https://cdn.example/icon"})
        return httpx.Response(200, content=b"icon")

    raw = _root_config(enableCorsProxy=True)
    app = create_gateway_app(raw, "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(remote)) as upstream:
        _set_upstream_client(app, upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://gateway") as web:
            response = await web.get("/cors-proxy", params={"url": "https://icons.example/icon"},
                                     headers={"x-llama-server-proxy-header-x-provider-token": "test-value"})
    assert response.content == b"icon"
    assert seen[0].headers["x-provider-token"] == "test-value"
    assert "x-provider-token" not in seen[1].headers

async def test_route_withdrawal_drains_active_stream_before_ack(tmp_path):
    source = tmp_path / "routes.json"
    ack = tmp_path / "ack.json"
    owner = {"pid": os.getpid(), "createTime": psutil.Process().create_time()}
    write_json(source, {"generation": 1, "mcpUrls": MCP_URLS, "mcpOwners": {SERVICE_ID: owner}})
    app = create_gateway_app({**_root_config(), "routeFile": str(source), "routeAckFile": str(ack)},
                             "http://127.0.0.1:8283", MCP_URLS)
    opened = asyncio.Event()
    closed = asyncio.Event()
    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            opened.set()
            yield b"event: message\n"
            await asyncio.Event().wait()
        async def aclose(self):
            closed.set()
    async with app.router.lifespan_context(app):
        assert read_json(ack) == {"generation": 1}
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=Stream()))) as internal:
            _set_upstream_client(app, internal)
            route = f"/{SERVICE_ID}/mcp"
            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}
            async def send(message):
                pass
            scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "path": route,
                     "raw_path": route.encode(), "root_path": "", "scheme": "http", "server": ("gateway", 80),
                     "method": "GET", "query_string": b"", "headers": [], "http_version": "1.1", "app": app}
            stream = asyncio.create_task(app(scope, receive, send))
            await asyncio.wait_for(opened.wait(), 2)
            write_json(source, {"generation": 2, "mcpUrls": {}, "mcpOwners": {}})
            await asyncio.wait_for(stream, 2)
            async with asyncio.timeout(2):
                while read_json(ack) != {"generation": 2}:
                    await asyncio.sleep(0.01)
            assert closed.is_set()
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://gateway") as web:
                assert (await web.get(route)).status_code == 503
                assert (await web.get("/vastarmorai/health")).json()["mcpRoutes"] == []


def test_sse_evidence_requires_a_successful_final_choice_and_complete_marker():
    proof = GenerationProof(sse=True)
    assert not proof.feed(b'data: {"choices":[{"finish_reason":"tool_calls"}]}\n\ndata: [DONE]\n')
    assert proof.observed
    proof = GenerationProof(sse=True)
    assert not proof.feed(b'data: {"choices":[{"finish_reason":"st')
    assert not proof.feed(b'op"}]}\r\n\r\ndata: [DO')
    assert proof.feed(b'NE]\r\n\r\n')
    assert not GenerationProof(sse=True).feed(b'data: [DONE]\n\n')


def test_replay_binding_requires_token_of_latest_post_to_that_stream():
    def request(method, path, token, identity=None):
        headers = [(b"x-vastarmor-task", token.encode())]
        if identity:
            headers.append((b"x-conversation-id", identity.encode()))
        return Request({"type": "http", "method": method, "path": path,
                        "query_string": b"conv_id=thread", "headers": headers})
    bindings = StreamBindings()
    first, second = "a" * 64, "b" * 64
    first_post = request("POST", "/v1/chat/completions", first, "thread")
    assert bindings.token_for(first_post) == first
    assert bindings.token_for(request("GET", "/v1/stream", first)) is None
    bindings.accepted(first_post, first)
    assert bindings.token_for(request("GET", "/v1/stream", first)) == first
    second_post = request("POST", "/v1/chat/completions", second, "thread")
    assert bindings.token_for(second_post) == second
    assert bindings.token_for(request("GET", "/v1/stream", first)) is None
    bindings.accepted(second_post, second)
    assert bindings.token_for(request("GET", "/v1/stream", second)) == second


async def test_replay_requires_latest_accepted_turn_before_first_generation_id(tmp_path):
    app = create_gateway_app({**_root_config(), "usageDb": str(tmp_path / "usage.sqlite3")},
                             "http://127.0.0.1:8283", MCP_URLS)
    sent = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]
    calls = []

    async def upstream(request):
        assert not {"x-vastarmor-task", "x-vastarmor-turn"}.intersection(request.headers)
        calls.append(request.method)
        if request.method == "POST":
            index = calls.count("POST") - 1
            if index == 2:
                return httpx.Response(503)
            sent[index].set()
            await release[index].wait()
        return httpx.Response(200, headers={"content-type": "text/event-stream",
                                            "x-vastarmor-turn": "spoofed"}, content=b": prefill\n\n")

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as internal:
        _set_upstream_client(app, internal)
        origin = "https://chat.example"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=origin,
                                     headers={"origin": origin}) as browser:
            task = {"id": str(uuid.uuid4()), "token": "a" * 64}
            assert (await browser.post("/vastarmorai/tasks/start", json=task)).status_code == 204
            token = {"x-vastarmor-task": task["token"]}
            first, latest = ({**token, "x-vastarmor-turn": byte * 32} for byte in ("b", "c"))
            replay = "/v1/stream?conv_id=thread&from=0"

            async def generate(headers):
                return await browser.post("/v1/chat/completions", headers={
                    **headers, "x-conversation-id": "thread"}, json={"stream": True})

            assert (await generate({**token, "x-vastarmor-turn": "bad"})).status_code == 400
            async with asyncio.timeout(5), asyncio.TaskGroup() as group:
                previous = group.create_task(generate(first))
                await sent[0].wait()
                group.create_task(generate(latest))
                await sent[1].wait()
                release[0].set()
                assert "x-vastarmor-turn" not in (await previous).headers
                assert (await browser.get(replay, headers=latest)).status_code == 425
                assert (await browser.get(replay, headers=first)).status_code == 409
                release[1].set()
            assert (await browser.get(replay, headers=first)).status_code == 409
            assert (await browser.get(replay, headers=token)).status_code == 409
            assert (await browser.get(replay + "&conv_id=other", headers=latest)).status_code == 400
            accepted = await browser.get(replay, headers=latest)
            assert accepted.status_code == 200 and accepted.headers["x-vastarmor-turn"] == "c" * 32
            assert (await generate(first)).status_code == 503
            assert (await browser.get(replay, headers=first)).status_code == 409
            assert calls == ["POST", "POST", "GET", "POST"]


async def test_official_chat_assets_and_real_generations_are_bound_to_one_task(tmp_path, monkeypatch):
    from vastarmorai_service_manager import ui_assets

    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "index.html").write_text("<html><head></head><body>Official</body></html>")
    (assets / "main.js").write_text("/* chat bundle */")
    monkeypatch.setattr(ui_assets, "chat_ui_dir", lambda: assets)
    db = tmp_path / "usage.sqlite3"
    app = create_gateway_app({**_root_config(), "usageDb": str(db)}, "http://127.0.0.1:8283", MCP_URLS)
    count = 0
    def upstream(request):
        nonlocal count
        count += 1
        assert request.url.path == "/v1/chat/completions" and "x-vastarmor-task" not in request.headers
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=b'data: {"choices":[{"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as internal:
        _set_upstream_client(app, internal)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="https://chat.example") as browser:
            html = (await browser.get("/")).text
            assert html.count('id="vastarmorai-bootstrap"') == 1 and "Official" in html
            assert (await browser.get("/main.js")).text == "/* chat bundle */"
            identity = {"id": str(uuid.uuid4()), "token": "c" * 64}
            origin = {"origin": "https://chat.example"}
            assert (await browser.post("/vastarmorai/tasks/start", headers=origin, json=identity)).status_code == 204
            generated = await browser.post("/v1/chat/completions", headers={"X-Vastarmor-Task": identity["token"]},
                                           json={"model":"SmartXH", "stream": True})
            assert generated.status_code == 200 and "[DONE]" in generated.text
            assert (await browser.post("/vastarmorai/tasks/finish", headers=origin,
                        json={**identity, "elapsedMs": 25, "state": "completed"})).status_code == 204
    assert count == 1 and task_summary(db)["completedTasks"] == 1


async def test_task_survives_a_day_waiting_for_tool_approval(tmp_path, monkeypatch):
    from vastarmorai_service_manager import taskflow, ui_assets

    clock = [100_000_000_000]
    monkeypatch.setattr(taskflow, "_now_ms", lambda: clock[0])
    monkeypatch.setattr(ui_assets, "chat_ui_dir", lambda: tmp_path)
    (tmp_path / "index.html").write_text("<html></html>")
    db = tmp_path / "analytics.sqlite3"
    app = create_gateway_app({**_root_config(), "usageDb": str(db)}, "http://127.0.0.1:8283", MCP_URLS)
    states = iter(["tool_calls", "stop"])

    def upstream(request):
        reason = next(states)
        event = f'data: {{"choices":[{{"finish_reason":"{reason}"}}]}}\n\ndata: [DONE]\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=event.encode())

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as internal:
        _set_upstream_client(app, internal)
        origin = "https://chat.example"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=origin,
                                     headers={"origin": origin}) as browser:
            active = {"id": str(uuid.uuid4()), "token": "c"*64}
            headers = {"x-vastarmor-task": active["token"], "x-conversation-id": "user-task"}
            assert (await browser.post("/vastarmorai/tasks/start", json=active)).status_code == 204
            assert (await browser.post("/v1/chat/completions", headers=headers)).status_code == 200
            with sqlite3.connect(db) as conn:
                assert conn.execute("SELECT inference_started, generated FROM webui_tasks").fetchone() == (clock[0], None)
            duration = 25 * 3_600_000
            clock[0] += duration
            other = {"id": str(uuid.uuid4()), "token": "d"*64}
            assert (await browser.post("/vastarmorai/tasks/start", json=other)).status_code == 204
            assert (await browser.post("/v1/chat/completions", headers=headers)).status_code == 200
            assert (await browser.post("/vastarmorai/tasks/finish", json={
                **active, "state": "completed", "elapsedMs": duration})).status_code == 204
    assert task_summary(db) == {"longestTaskMs": duration, "completedTasks": 1, "incompleteTasks": 0}


@pytest.mark.parametrize(("reason", "failures", "expected", "observed", "generated"), [
    ("tool_calls", {0}, [False, False], True, False),
    ("stop", {0}, [False, True], True, True),
    ("stop", {1}, [False, True, True], True, True),
    ("tool_calls", {0, 1}, [False, False], False, False),
])
async def test_generation_evidence_retries_once_after_transient_lock(
    tmp_path, monkeypatch, reason, failures, expected, observed, generated
):
    from vastarmorai_service_manager import taskflow, ui_assets

    db = tmp_path / "analytics.sqlite3"
    monkeypatch.setattr(ui_assets, "chat_ui_dir", lambda: tmp_path)
    (tmp_path / "index.html").write_text("<html></html>")
    app = create_gateway_app({**_root_config(), "usageDb": str(db)}, "http://127.0.0.1:8283", MCP_URLS)
    attempts = []
    original = taskflow.record_generation

    def record(path, token, *, final, writes):
        attempts.append(final)
        if len(attempts) - 1 in failures:
            raise sqlite3.OperationalError("database is locked")
        return original(path, token, final=final, writes=writes)

    monkeypatch.setattr(taskflow, "record_generation", record)

    class Chunks(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(20):
                yield b'data: {"choices":[{"delta":{"content":"word"}}]}\n\n'
            yield f'data: {{"choices":[{{"finish_reason":"{reason}"}}]}}\n\n'.encode()
            yield b'data: [DONE]\n\n'

    transport = httpx.MockTransport(lambda _: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=Chunks()))
    async with httpx.AsyncClient(transport=transport) as upstream:
        _set_upstream_client(app, upstream)
        origin = "https://chat.example"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=origin,
                                     headers={"origin": origin}) as browser:
            active = {"id": str(uuid.uuid4()), "token": "c" * 64}
            assert (await browser.post("/vastarmorai/tasks/start", json=active)).status_code == 204
            reply = await browser.post("/v1/chat/completions", headers={"x-vastarmor-task": active["token"]})
            assert reply.status_code == 200 and "[DONE]" in reply.text
    assert attempts == expected
    with sqlite3.connect(db) as conn:
        assert conn.execute("""SELECT inference_started IS NOT NULL, generated IS NOT NULL
                               FROM webui_tasks""").fetchone() == (observed, generated)
