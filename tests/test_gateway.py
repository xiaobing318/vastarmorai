from __future__ import annotations

import asyncio
import gzip
import json
import logging
import shutil
import subprocess
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from starlette.requests import Request

from vastarmorai_service_manager import __version__
from vastarmorai_service_manager import gateway as gateway_module
from vastarmorai_service_manager.gateway import (
    SERVICE_WORKER_SCRIPT,
    bootstrap_script,
    create_gateway_app,
    inject_bootstrap,
    parse_gateway_settings,
)


SERVICE_ID = "vastarmorai-mcp-materials"
TOOLS = ("get_product", "get_support")
MCP_URLS = {SERVICE_ID: "http://127.0.0.1:8383/mcp"}


class _ChunkedSSEStream(httpx.AsyncByteStream):
    def __init__(self, chunks: tuple[bytes, ...]):
        self.chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk


class _GatedSSEStream(httpx.AsyncByteStream):
    def __init__(self, release: asyncio.Event):
        self.release = release

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"event: message\n"
        await self.release.wait()
        yield b"data: {}\n\n"


class _TrackedStream(httpx.AsyncByteStream):
    def __init__(self, release: asyncio.Event | None = None):
        self.release = release
        self.close_count = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"data: first\n\n"
        if self.release is not None:
            await self.release.wait()
        yield b"data: last\n\n"

    async def aclose(self) -> None:
        await asyncio.sleep(0)
        self.close_count += 1


def _set_upstream_client(app, client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    # Protocol-only tests share a mock transport. Pool isolation uses real HTTP.
    app.state.proxy.client = client
    app.state.proxy.relay_client = client
    app.state.proxy.mcp_clients = {method: client for method in ("GET", "POST", "DELETE")}


def _request(app, method: str = "GET") -> Request:  # type: ignore[no-untyped-def]
    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": "/vastarmorai-mcp-materials/mcp",
            "raw_path": b"/vastarmorai-mcp-materials/mcp",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 50000),
            "server": ("gateway", 80),
            "root_path": "",
            "app": app,
        },
        receive,
    )


def _root_config(**gateway_overrides: Any) -> dict[str, Any]:
    gateway = {
        "host": "127.0.0.1",
        "port": 8282,
        "healthPath": "/vastarmorai/health",
        "bootstrapVersion": "20260817-1",
        "allowedOrigins": ["https://chat.example"],
        "maxRequestBodyBytes": 128,
        "maxConcurrentMcpRequests": 4,
    }
    gateway.update(gateway_overrides)
    return {
        "gateway": gateway,
        "managedMcpServers": [{
            "id": SERVICE_ID,
            "displayName": SERVICE_ID,
            "enabled": True,
            "useProxy": False,
            "url": f"/{SERVICE_ID}/mcp",
            "tools": list(TOOLS),
        }],
    }


def _with_second_server(config: dict[str, Any]) -> dict[str, Any]:
    servers = config["managedMcpServers"]
    service_id = "vastarmorai-mcp-second"
    second = {**servers[0], "id": service_id, "displayName": service_id, "url": f"/{service_id}/mcp"}
    servers.append(second)
    return second


async def test_pooled_proxy_does_not_replay_cookies_between_browsers_or_services(monkeypatch) -> None:
    raw = _root_config()
    second = _with_second_server(raw)
    urls = {**MCP_URLS, second["id"]: "http://127.0.0.1:8384/mcp"}
    app = create_gateway_app(raw, "http://127.0.0.1:8283", urls)
    received = []

    def upstream(request: httpx.Request) -> httpx.Response:
        received.append(request.headers.get("cookie"))
        return httpx.Response(200, headers={"set-cookie": "layout=compact; Path=/"}, content=b"ok")

    client_class = httpx.AsyncClient

    def upstream_client(**kwargs):
        return client_class(transport=httpx.MockTransport(upstream), **kwargs)

    monkeypatch.setattr(gateway_module.httpx, "AsyncClient", upstream_client)
    async with app.router.lifespan_context(app):
        for route, headers in [
            (f"/{SERVICE_ID}/mcp", {"cookie": "fromBrowser=first"}),
            (f"/{SERVICE_ID}/mcp", {}),
            (second["url"], {}),
        ]:
            async with client_class(transport=httpx.ASGITransport(app), base_url="http://gateway") as browser:
                assert (await browser.post(route, headers=headers)).status_code == 200
    assert received == ["fromBrowser=first", None, None]


async def _read_http_request(reader: asyncio.StreamReader) -> tuple[str, str, bytes]:
    header_block = await reader.readuntil(b"\r\n\r\n")
    header_lines = header_block.split(b"\r\n")
    method, target, _ = header_lines[0].decode("ascii").split(" ", 2)
    headers = {
        name.strip().casefold(): value.strip()
        for line in header_lines[1:]
        if line and b":" in line
        for name, value in (line.decode("latin-1").split(":", 1),)
    }
    body_length = int(headers.get("content-length", "0"))
    body = await reader.readexactly(body_length) if body_length else b""
    return method, target, body


async def _write_http_response(
    writer: asyncio.StreamWriter,
    status: str,
    content_type: str,
    body: bytes,
) -> None:
    writer.write(
        f"HTTP/1.1 {status}\r\n".encode("ascii")
        + f"Content-Type: {content_type}\r\n".encode("ascii")
        + f"Content-Length: {len(body)}\r\n".encode("ascii")
        + b"Connection: close\r\n\r\n"
        + body
    )
    await writer.drain()
    writer.close()
    await writer.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_mode", ["normal", "error", "cancel"])
async def test_gateway_lifespan_closes_all_isolated_clients(exit_mode: str) -> None:
    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    opened: list[httpx.AsyncClient] = []
    entered = asyncio.Event()

    async def run() -> None:
        async with app.router.lifespan_context(app):
            opened.extend([app.state.proxy.client, *app.state.proxy.mcp_clients.values()])
            assert len(opened) == 4
            assert len({id(client) for client in opened}) == 4
            assert not any(client.is_closed for client in opened)
            entered.set()
            if exit_mode == "error":
                raise RuntimeError("lifespan test failure")
            if exit_mode == "cancel":
                await asyncio.Event().wait()

    task = asyncio.create_task(run())
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        if exit_mode == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif exit_mode == "error":
            with pytest.raises(RuntimeError, match="lifespan test failure"):
                await task
        else:
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert app.state.proxy.client is None
    assert app.state.proxy.mcp_clients == {}
    assert all(client.is_closed for client in opened)


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_at", [2, 3, 4])
async def test_gateway_startup_failure_closes_clients_already_created(
    fail_at: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    real_client = httpx.AsyncClient
    opened: list[httpx.AsyncClient] = []

    def create_client(**kwargs: Any) -> httpx.AsyncClient:
        if len(opened) + 1 == fail_at:
            raise RuntimeError("client creation failed")
        client = real_client(**kwargs)
        opened.append(client)
        return client

    monkeypatch.setattr(gateway_module.httpx, "AsyncClient", create_client)
    with pytest.raises(RuntimeError, match="client creation failed"):
        async with app.router.lifespan_context(app):
            pytest.fail("startup unexpectedly succeeded")
    assert len(opened) == fail_at - 1
    assert all(client.is_closed for client in opened)
    assert app.state.proxy.client is None
    assert app.state.proxy.mcp_clients == {}


@pytest.mark.asyncio
async def test_gateway_internal_loopback_requests_ignore_environment_proxies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream_requests: list[tuple[str, str, bytes]] = []
    proxy_requests: list[tuple[str, str, bytes]] = []

    async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        request = await _read_http_request(reader)
        upstream_requests.append(request)
        method, target, _ = request
        if method == "GET" and target == "/":
            await _write_http_response(
                writer,
                "200 OK",
                "text/html; charset=utf-8",
                b"<!doctype html><html><head><title>llama-ui</title></head><body></body></html>",
            )
        elif method == "GET" and target == "/assets/app.js":
            await _write_http_response(writer, "200 OK", "text/javascript", b"window.llamaUi = true")
        elif method == "POST" and target == "/mcp?request=1":
            await _write_http_response(
                writer,
                "200 OK",
                "application/json",
                b'{"jsonrpc":"2.0","id":1,"result":{}}',
            )
        else:
            await _write_http_response(writer, "404 Not Found", "text/plain", b"not found")

    async def observable_proxy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        proxy_requests.append(await _read_http_request(reader))
        await _write_http_response(writer, "502 Bad Gateway", "text/plain", b"proxy must not be used")

    upstream_server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    proxy_server = await asyncio.start_server(observable_proxy, "127.0.0.1", 0)
    try:
        upstream_port = upstream_server.sockets[0].getsockname()[1]
        proxy_port = proxy_server.sockets[0].getsockname()[1]
        proxy_url = f"http://127.0.0.1:{proxy_port}"
        for variable in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            monkeypatch.setenv(variable, proxy_url)
        for variable in ("NO_PROXY", "no_proxy"):
            monkeypatch.setenv(variable, "")

        upstream_url = f"http://127.0.0.1:{upstream_port}"
        app = create_gateway_app(_root_config(), upstream_url, {SERVICE_ID: upstream_url + "/mcp"})
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://gateway",
                trust_env=False,
            ) as client:
                html = await client.get("/")
                static_asset = await client.get("/assets/app.js")
                mcp = await client.post(
                    "/vastarmorai-mcp-materials/mcp?request=1",
                    headers={"origin": "https://chat.example"},
                    content=b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}',
                )

        assert html.status_code == 200
        assert html.text.count('id="vastarmorai-bootstrap"') == 1
        assert static_asset.status_code == 200
        assert static_asset.content == b"window.llamaUi = true"
        assert mcp.status_code == 200
        assert mcp.json()["result"] == {}
        assert upstream_requests == [
            ("GET", "/", b""),
            ("GET", "/assets/app.js", b""),
            (
                "POST",
                "/mcp?request=1",
                b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}',
            ),
        ]
        assert proxy_requests == []
    finally:
        upstream_server.close()
        proxy_server.close()
        await upstream_server.wait_closed()
        await proxy_server.wait_closed()


@pytest.mark.asyncio
async def test_gateway_injects_llama_ui_and_preserves_ui_mcp_proxy_route() -> None:
    requests: list[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/":
            return httpx.Response(
                200,
                headers={
                    "content-type": "text/html; charset=utf-8",
                    "cache-control": "public, max-age=31536000, immutable",
                    "etag": "old",
                },
                content=b"<!doctype html><html><head><title>llama-ui</title></head><body></body></html>",
            )
        return httpx.Response(200, content=b"llama-proxy-ok")

    app = create_gateway_app(_root_config(enableCorsProxy=True), "http://127.0.0.1:8283", MCP_URLS)
    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    _set_upstream_client(app, mock_client)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            html = await client.get("/")
            ui_proxy = await client.post("/cors-proxy", params={"url": "https://example.net/tools"}, content=b"payload")
        assert html.status_code == 200
        assert html.text.count('id="vastarmorai-bootstrap"') == 1
        assert html.text.index('id="vastarmorai-bootstrap"') < html.text.index("</head>")
        assert "llama-ui" in html.text
        assert "etag" not in html.headers
        assert html.headers["cache-control"] == "no-store, max-age=0"
        assert html.headers["pragma"] == "no-cache"
        assert html.headers["expires"] == "0"
        assert ui_proxy.content == b"llama-proxy-ok"
        assert [request.url.path for request in requests] == ["/", "/tools"]
        assert requests[-1].url.host == "example.net"
    finally:
        await mock_client.aclose()


@pytest.mark.asyncio
async def test_removed_entry_is_an_unknown_managed_route() -> None:
    app = create_gateway_app(
        _root_config(bootstrapVersion="release 1/2"),
        "http://127.0.0.1:8283",
        MCP_URLS,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://gateway",
        follow_redirects=False,
    ) as client:
        responses = [
            await client.request(method, "/vastarmorai/entry?target=https://attacker.example")
            for method in ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS")
        ]
        health = await client.get("/vastarmorai/health")

    assert all(response.status_code == 404 for response in responses)
    assert all("location" not in response.headers for response in responses)
    assert health.status_code == 200
    assert set(health.json()) == {
        "status", "llamaUrl", "mcpRoutes", "bootstrapVersion", "serverVersion", "materialsStatus",
    }
    assert health.json()["materialsStatus"] == "disabled"
    assert health.json()["bootstrapVersion"] == "release 1/2"
    assert health.json()["serverVersion"] == __version__


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"healthPath": "/vastarmorai-mcp-materials/mcp"}, "must be different"),
        ({"bootstrapVersion": ""}, "non-empty string"),
        ({"bootstrapVersion": "v\n1"}, "control characters"),
        ({"bootstrapVersion": "v" * 129}, "must not exceed 128 characters"),
    ],
)
def test_gateway_settings_validate_routes_and_version(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_gateway_settings(_root_config(**overrides))


@pytest.mark.parametrize("upstreams", [
    {}, {SERVICE_ID: "http://example.net:8383/mcp"}, {SERVICE_ID: "http://user@127.0.0.1:8383/mcp"},
    {SERVICE_ID: "http://127.0.0.1/mcp"}, {**MCP_URLS, "unknown": "http://localhost:1"},
])
def test_gateway_requires_exact_loopback_upstream_mapping(upstreams: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        create_gateway_app(_root_config(), "http://127.0.0.1:8283", upstreams)


def test_gateway_port_defaults_only_when_omitted() -> None:
    raw = _root_config(port=8282)
    assert parse_gateway_settings(raw).port == 8282
    del raw["gateway"]["port"]
    assert parse_gateway_settings(raw).port == 31810


def test_gateway_settings_have_independent_stream_and_body_timeout_defaults() -> None:
    settings = parse_gateway_settings(_root_config())
    assert settings.max_concurrent_mcp_requests == 4
    assert settings.max_concurrent_mcp_streams == 16
    assert settings.request_body_timeout_seconds == 30
    custom = parse_gateway_settings(_root_config(maxConcurrentMcpStreams=2, requestBodyTimeoutSeconds=0.5))
    assert custom.max_concurrent_mcp_streams == 2
    assert custom.request_body_timeout_seconds == 0.5


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, "2", None])
def test_gateway_settings_reject_invalid_stream_limits(value: object) -> None:
    with pytest.raises(ValueError, match="maxConcurrentMcpStreams must be a positive integer"):
        parse_gateway_settings(_root_config(maxConcurrentMcpStreams=value))


@pytest.mark.parametrize("value", [True, False, 0, -1, "30", None, float("nan"), float("inf"),
                                   pytest.param(10**400, id="overflow")])
def test_gateway_settings_reject_invalid_request_body_timeouts(value: object) -> None:
    with pytest.raises(ValueError, match="requestBodyTimeoutSeconds must be a finite positive number"):
        parse_gateway_settings(_root_config(requestBodyTimeoutSeconds=value))


def test_html_injection_is_idempotent() -> None:
    settings = parse_gateway_settings(_root_config())
    original = b"<html><head></head><body></body></html>"
    once = inject_bootstrap(original, settings)
    twice = inject_bootstrap(once, settings)
    assert once == twice
    assert twice.count(b"vastarmorai-bootstrap") == 1


def _run_bootstrap(
    initial: dict[str, str] | None = None,
    *,
    raw_config: dict[str, Any] | None = None,
    fail_reads: tuple[str, ...] = (),
    fail_writes: tuple[str, ...] = (),
    fail_removes: tuple[str, ...] = (),
    fail_nth_writes: dict[str, int] | None = None,
) -> dict[str, Any]:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    settings = parse_gateway_settings(raw_config or _root_config())
    script = bootstrap_script(settings).split(">", 1)[1].rsplit("</script>", 1)[0]
    program = (
        "const input = " + json.dumps({
            "initial": initial or {}, "failReads": fail_reads, "failWrites": fail_writes, "failRemoves": fail_removes,
            "failNthWrites": fail_nth_writes or {},
        }) + "\n"
        "const values = new Map(Object.entries(input.initial))\n"
        "const calls = []\n"
        "const warnings = []\n"
        "global.localStorage = {\n"
        "  getItem(key) {\n"
        "    calls.push(['get', key])\n"
        "    if (input.failReads.includes(key)) throw new Error('read unavailable')\n"
        "    return values.has(key) ? values.get(key) : null\n"
        "  },\n"
        "  setItem(key, value) {\n"
        "    calls.push(['set', key])\n"
        "    const count = calls.filter(([op, name]) => op === 'set' && name === key).length\n"
        "    if (input.failWrites.includes(key) || input.failNthWrites[key] === count) throw new Error('write unavailable')\n"
        "    values.set(key, value)\n"
        "  },\n"
        "  removeItem(key) {\n"
        "    calls.push(['remove', key])\n"
        "    if (input.failRemoves.includes(key)) throw new Error('remove unavailable')\n"
        "    values.delete(key)\n"
        "  }\n"
        "}\n"
        "global.window = { location: { origin: 'https://public.example' } }\n"
        "console.warn = (...args) => warnings.push(args.map(String).join(' '))\n"
        + script
        + "\nconsole.log(JSON.stringify({storage: Object.fromEntries(values), calls, warnings}))\n"
    )
    completed = subprocess.run(
        [node, "-"], input=program, check=True, capture_output=True,
        text=True, encoding="utf-8", timeout=10,
    )
    return json.loads(completed.stdout)


def test_bootstrap_merges_existing_servers_and_keeps_managed_unknown_fields() -> None:
    existing_config = {
        "theme": "dark",
        "mcpServers": json.dumps(
            [
                {"id": "context7", "displayName": "Context7", "url": "https://context7.example/mcp", "enabled": True},
                {"id": "exa", "displayName": "Exa", "url": "https://exa.example/mcp", "enabled": False},
                {
                    "id": SERVICE_ID,
                    "displayName": "Old Name",
                    "url": "http://old.example/mcp",
                    "enabled": False,
                    "headers": "X-Test: preserved",
                    "useProxy": True,
                },
                {"id": SERVICE_ID, "url": "http://duplicate.example/mcp", "enabled": False},
            ],
            ensure_ascii=False,
        ),
    }
    result = _run_bootstrap({
        "LlamaUi.config": json.dumps(existing_config, ensure_ascii=False),
        "LlamaUi.alwaysAllowedTools": json.dumps(["mcp-context7:search", "custom:local"]),
        "vastarmorai.v3.preauthorizedTools": json.dumps(["mcp-another:prior"]),
    })
    merged_config = json.loads(result["storage"]["LlamaUi.config"])
    merged_servers = json.loads(merged_config["mcpServers"])
    managed = [server for server in merged_servers if server.get("id") == SERVICE_ID]
    context7 = next(server for server in merged_servers if server.get("id") == "context7")
    exa = next(server for server in merged_servers if server.get("id") == "exa")

    assert merged_config["theme"] == "dark"
    assert context7["url"] == "https://context7.example/mcp"
    assert exa["url"] == "https://exa.example/mcp"
    assert exa["enabled"] is False
    assert len(managed) == 1
    assert managed[0]["displayName"] == SERVICE_ID
    assert managed[0]["url"] == "https://public.example/vastarmorai-mcp-materials/mcp"
    assert managed[0]["enabled"] is True
    assert managed[0]["useProxy"] is False
    assert managed[0]["headers"] == "X-Test: preserved"
    tool_keys = {f"mcp-vastarmorai-mcp-materials:{name}" for name in TOOLS}
    assert set(json.loads(result["storage"]["LlamaUi.alwaysAllowedTools"])) == (
        tool_keys | {"mcp-context7:search", "custom:local"}
    )
    assert set(json.loads(result["storage"]["vastarmorai.v3.preauthorizedTools"])) == (
        tool_keys | {"mcp-another:prior"}
    )
    assert result["warnings"] == []


def test_bootstrap_removes_withdrawn_servers_and_preserves_revocations_on_readd() -> None:
    config = _root_config()
    second = _with_second_server(config)
    third_party = {"id": "custom-id", "displayName": second["displayName"], "url": "https://example.net/mcp"}
    initial = {"LlamaUi.config": json.dumps({"mcpServers": [third_party]})}
    storage = _run_bootstrap(initial, raw_config=config)["storage"]
    def cards() -> list[dict[str, Any]]:
        return json.loads(json.loads(storage["LlamaUi.config"])["mcpServers"])
    assert [card["id"] for card in cards()] == ["custom-id", SERVICE_ID, second["id"]]
    revoked = f"mcp-{second['id']}:{TOOLS[0]}"
    permissions = json.loads(storage["LlamaUi.alwaysAllowedTools"])
    permissions.remove(revoked)
    storage["LlamaUi.alwaysAllowedTools"] = json.dumps(permissions)
    storage = _run_bootstrap(storage)["storage"]
    assert cards()[0] == third_party
    assert len(cards()) == 2
    assert all(card["id"] != second["id"] for card in cards())
    storage = _run_bootstrap(storage, raw_config=config)["storage"]
    assert [card["id"] for card in cards()] == ["custom-id", SERVICE_ID, second["id"]]
    assert json.loads(storage["LlamaUi.alwaysAllowedTools"]) == permissions
    assert _run_bootstrap(storage, raw_config=config)["storage"] == storage


def test_bootstrap_does_not_overwrite_corrupted_user_configuration() -> None:
    corrupted = '{"mcpServers":"not valid JSON"}'
    result = _run_bootstrap({"LlamaUi.config": corrupted})
    assert result["storage"] == {"LlamaUi.config": corrupted}
    assert result["warnings"]


@pytest.mark.parametrize("managed_id", [SERVICE_ID, "vastarmorai-mcp-alternate"])
def test_bootstrap_preauthorizes_each_managed_tool_once(managed_id: str) -> None:
    raw_config = _root_config()
    raw_config["managedMcpServers"][0].update(id=managed_id, url=f"/{managed_id}/mcp")
    first = _run_bootstrap(raw_config=raw_config)
    expected = {f"mcp-{managed_id}:{name}" for name in TOOLS}
    for key in ("vastarmorai.v3.preauthorizedTools", "LlamaUi.alwaysAllowedTools"):
        values = json.loads(first["storage"][key])
        assert len(values) == len(expected)
        assert set(values) == expected
    assert first["calls"].index(["set", "vastarmorai.v3.preauthorizedTools"]) < (
        first["calls"].index(["set", "LlamaUi.alwaysAllowedTools"])
    )
    repeated = _run_bootstrap(first["storage"], raw_config=raw_config)
    assert repeated["storage"] == first["storage"]
    assert repeated["warnings"] == []


@pytest.mark.parametrize("permission_value", [None, "[]", "not valid JSON"])
def test_bootstrap_keeps_revocations_without_reading_permissions(permission_value: str | None) -> None:
    initial = _run_bootstrap()["storage"]
    if permission_value is None:
        initial.pop("LlamaUi.alwaysAllowedTools")
    else:
        initial["LlamaUi.alwaysAllowedTools"] = permission_value
    result = _run_bootstrap(initial, fail_reads=(
        "LlamaUi.alwaysAllowedTools",
    ))
    assert result["storage"] == initial
    assert result["warnings"] == []
    assert not any(key in {
        "LlamaUi.alwaysAllowedTools",
    } for _, key in result["calls"])
    assert ["set", "vastarmorai.v3.preauthorizedTools"] not in result["calls"]


def test_bootstrap_authorizes_new_tool_without_restoring_revoked_tool() -> None:
    initial = _run_bootstrap()["storage"]
    allowed = json.loads(initial["LlamaUi.alwaysAllowedTools"])
    revoked = allowed.pop(0)
    initial["LlamaUi.alwaysAllowedTools"] = json.dumps(allowed)
    config = _root_config()
    config["managedMcpServers"][0]["tools"].append("get_new_material_info")
    result = _run_bootstrap(initial, raw_config=config)
    expected_new = "mcp-vastarmorai-mcp-materials:get_new_material_info"
    assert set(json.loads(result["storage"]["LlamaUi.alwaysAllowedTools"])) == set(allowed) | {expected_new}
    assert revoked not in json.loads(result["storage"]["LlamaUi.alwaysAllowedTools"])
    assert set(json.loads(result["storage"]["vastarmorai.v3.preauthorizedTools"])) == (
        set(json.loads(initial["vastarmorai.v3.preauthorizedTools"])) | {expected_new}
    )


@pytest.mark.parametrize("corrupted", ["not JSON", "null", "{}", '["valid", 42]'])
@pytest.mark.parametrize("key", [
    "vastarmorai.v3.preauthorizedTools", "LlamaUi.alwaysAllowedTools",
])
def test_bootstrap_preserves_corrupted_permission_data(key: str, corrupted: str) -> None:
    initial = {key: corrupted}
    result = _run_bootstrap(initial)
    assert {key: value for key, value in result["storage"].items() if key not in {"LlamaUi.config", "vastarmorai.v3.managedServerIds"}} == initial
    assert result["warnings"]
    assert not any(operation == "set" and key not in {"LlamaUi.config", "vastarmorai.v3.managedServerIds"} for operation, key in result["calls"])


@pytest.mark.parametrize("key", ["vastarmorai.v3.preauthorizedTools", "LlamaUi.alwaysAllowedTools"])
def test_bootstrap_permission_read_failure_preserves_data(key: str) -> None:
    initial = {"LlamaUi.alwaysAllowedTools": '["custom:existing"]'}
    result = _run_bootstrap(initial, fail_reads=(key,))
    assert result["storage"]["LlamaUi.alwaysAllowedTools"] == initial["LlamaUi.alwaysAllowedTools"]
    assert "vastarmorai.v3.preauthorizedTools" not in result["storage"]
    assert result["warnings"]


def test_bootstrap_does_not_grant_permissions_if_record_write_fails() -> None:
    initial = {"LlamaUi.alwaysAllowedTools": '["custom:existing"]'}
    result = _run_bootstrap(initial, fail_writes=("vastarmorai.v3.preauthorizedTools",))
    assert result["storage"]["LlamaUi.alwaysAllowedTools"] == initial["LlamaUi.alwaysAllowedTools"]
    assert "vastarmorai.v3.preauthorizedTools" not in result["storage"]
    assert ["set", "LlamaUi.alwaysAllowedTools"] not in result["calls"]
    assert result["warnings"]


def test_bootstrap_keeps_record_after_permission_write_failure_and_does_not_retry() -> None:
    initial = {"LlamaUi.alwaysAllowedTools": '["custom:existing"]'}
    first = _run_bootstrap(initial, fail_writes=("LlamaUi.alwaysAllowedTools",))
    assert first["storage"]["LlamaUi.alwaysAllowedTools"] == initial["LlamaUi.alwaysAllowedTools"]
    assert set(json.loads(first["storage"]["vastarmorai.v3.preauthorizedTools"])) == {
        f"mcp-vastarmorai-mcp-materials:{name}" for name in TOOLS
    }
    assert first["warnings"]
    repeated = _run_bootstrap(first["storage"])
    assert repeated["storage"] == first["storage"]
    assert ["set", "LlamaUi.alwaysAllowedTools"] not in repeated["calls"]
    assert repeated["warnings"] == []


def test_bootstrap_does_not_preauthorize_when_managed_config_write_fails() -> None:
    result = _run_bootstrap(fail_writes=("LlamaUi.config",))
    assert set(result["storage"]) == {"vastarmorai.v3.managedServerIds"}
    assert result["warnings"]


@pytest.mark.asyncio
async def test_mcp_proxy_forwards_protocol_session_and_sse() -> None:
    observed: dict[str, Any] = {}

    def upstream(request: httpx.Request) -> httpx.Response:
        observed["method"] = request.method
        observed["url"] = str(request.url)
        observed["version"] = request.headers.get("mcp-protocol-version")
        observed["session"] = request.headers.get("mcp-session-id")
        observed["body"] = request.content
        return httpx.Response(
            200,
            headers={
                "content-type": "text/event-stream",
                "mcp-session-id": "new-session",
            },
            stream=_ChunkedSSEStream(
                (
                    b"event: message\n",
                    b"data: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}\n\n",
                )
            ),
        )

    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    _set_upstream_client(app, mock_client)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response = await client.post(
                "/vastarmorai-mcp-materials/mcp?request=1",
                headers={
                    "origin": "https://chat.example",
                    "mcp-protocol-version": "2025-06-18",
                    "mcp-session-id": "old-session",
                    "accept": "application/json, text/event-stream",
                    "content-type": "application/json",
                },
                content=b"{}",
            )
        assert response.status_code == 200
        assert response.headers["mcp-session-id"] == "new-session"
        assert response.headers["content-type"].startswith("text/event-stream")
        assert '"jsonrpc":"2.0"' in response.text
        assert observed == {
            "method": "POST",
            "url": "http://127.0.0.1:8383/mcp?request=1",
            "version": "2025-06-18",
            "session": "old-session",
            "body": b"{}",
        }
    finally:
        await mock_client.aclose()


@pytest.mark.asyncio
async def test_mcp_proxy_forwards_get_delete_last_event_id_and_error_status() -> None:
    observed: list[tuple[str, str | None]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        observed.append((request.method, request.headers.get("last-event-id")))
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_ChunkedSSEStream((b"id: event-2\n", b"data: {}\n\n")),
            )
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(409, json={"error": "upstream_conflict"})

    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    _set_upstream_client(app, mock_client)
    headers = {
        "origin": "https://chat.example",
        "mcp-session-id": "session",
        "mcp-protocol-version": "2025-06-18",
    }
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            event_stream = await client.get(
                "/vastarmorai-mcp-materials/mcp",
                headers=headers | {"accept": "text/event-stream", "last-event-id": "event-1"},
            )
            deleted = await client.delete("/vastarmorai-mcp-materials/mcp", headers=headers)
            conflict = await client.post("/vastarmorai-mcp-materials/mcp", headers=headers, content=b"{}")
        assert event_stream.status_code == 200
        assert event_stream.content == b"id: event-2\ndata: {}\n\n"
        assert deleted.status_code == 204
        assert conflict.status_code == 409
        assert conflict.json() == {"error": "upstream_conflict"}
        assert observed == [("GET", "event-1"), ("DELETE", None), ("POST", None)]
    finally:
        await mock_client.aclose()


@pytest.mark.asyncio
async def test_mcp_proxy_returns_502_for_upstream_transport_errors() -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("mock timeout", request=request)

    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    _set_upstream_client(app, mock_client)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response = await client.post(
                "/vastarmorai-mcp-materials/mcp",
                headers={"origin": "https://chat.example"},
                content=b"{}",
            )
        assert response.status_code == 502
        assert response.json()["error"] == "upstream_unavailable"
    finally:
        await mock_client.aclose()


@pytest.mark.asyncio
async def test_mcp_proxy_rejects_invalid_origin_large_body_and_unknown_managed_route() -> None:
    calls = 0

    def upstream(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200)

    app = create_gateway_app(_root_config(maxRequestBodyBytes=4), "http://127.0.0.1:8283", MCP_URLS)
    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    _set_upstream_client(app, mock_client)
    async def chunked_body() -> AsyncIterator[bytes]:
        yield b"123"
        yield b"45"

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            forbidden = await client.post(
                "/vastarmorai-mcp-materials/mcp",
                headers={"origin": "https://forbidden.example"},
                content=b"{}",
            )
            oversized = await client.post(
                "/vastarmorai-mcp-materials/mcp",
                headers={"origin": "https://chat.example"},
                content=b"12345",
            )
            chunked_oversized = await client.post(
                "/vastarmorai-mcp-materials/mcp",
                headers={"origin": "https://chat.example"},
                content=chunked_body(),
            )
            invalid_method = await client.put("/vastarmorai-mcp-materials/mcp")
            unknown = await client.get("/vastarmorai-mcp-materials/mcp/http://target.example")
            for retired in ("/vastarmorai/mcp", "/vastarmorai-mcp-unknown/mcp"):
                response = await client.post(retired, json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
                assert response.status_code == 404
        assert forbidden.status_code == 403
        assert oversized.status_code == 413
        assert chunked_oversized.status_code == 413
        assert invalid_method.status_code == 405
        assert invalid_method.headers["allow"] == "GET, POST, DELETE"
        assert unknown.status_code == 404
        assert calls == 0
    finally:
        await mock_client.aclose()


@pytest.mark.asyncio
async def test_mcp_proxy_rejects_requests_above_concurrency_limit() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def upstream(_: httpx.Request) -> httpx.Response:
        entered.set()
        await release.wait()
        return httpx.Response(200, content=b"ok")

    app = create_gateway_app(
        _root_config(maxConcurrentMcpRequests=1),
        "http://127.0.0.1:8283",
        MCP_URLS,
    )
    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    _set_upstream_client(app, mock_client)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            first = asyncio.create_task(client.post("/vastarmorai-mcp-materials/mcp", content=b"{}"))
            await asyncio.wait_for(entered.wait(), timeout=2)
            second = await client.post("/vastarmorai-mcp-materials/mcp", content=b"{}")
            assert second.status_code == 429
            assert second.json()["error"] == "mcp_concurrency_limit"
            release.set()
            first_response = await asyncio.wait_for(first, timeout=2)
            assert first_response.status_code == 200
    finally:
        release.set()
        await mock_client.aclose()


@pytest.mark.asyncio
async def test_mcp_sse_holds_its_stream_slot_without_blocking_post_or_delete() -> None:
    release = asyncio.Event()

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.method != "GET":
            return httpx.Response(200, content=request.method.encode("ascii"))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_GatedSSEStream(release),
        )

    config = _root_config(maxConcurrentMcpRequests=1, maxConcurrentMcpStreams=1)
    second = _with_second_server(config)
    app = create_gateway_app(
        config, "http://127.0.0.1:8283", {**MCP_URLS, second["id"]: "http://127.0.0.1:8384/mcp"},
    )
    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    _set_upstream_client(app, mock_client)
    try:
        first_response = await app.state.proxy.mcp(_request(app))
        iterator = first_response.body_iterator.__aiter__()
        assert await anext(iterator) == b"event: message\n"

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            rejected = await client.get(second["url"])
            assert rejected.status_code == 429
            for method in ("POST", "DELETE"):
                response = await client.request(method, second["url"])
                assert response.status_code == 200
                assert response.content == method.encode("ascii")
        assert app.state.proxy._mcp_stream_slots.locked() is True
        assert app.state.proxy._mcp_slots._value == 1
        assert app.state.proxy._mcp_delete_slots._value == 4

        release.set()
        remaining = b""
        async for chunk in iterator:
            remaining += chunk
        assert remaining == b"data: {}\n\n"
        assert app.state.proxy._mcp_stream_slots._value == 1
    finally:
        release.set()
        await mock_client.aclose()


@pytest.mark.asyncio
async def test_mcp_delete_budget_is_bounded_and_independent_of_get_and_post() -> None:
    app = create_gateway_app(
        _root_config(maxConcurrentMcpRequests=1, maxConcurrentMcpStreams=1),
        "http://127.0.0.1:8283", MCP_URLS,
    )
    responses = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda _: httpx.Response(200, stream=_TrackedStream()),
    )) as proxy_client:
        _set_upstream_client(app, proxy_client)
        try:
            for method in ("GET", "POST", "DELETE", "DELETE", "DELETE", "DELETE"):
                response = await app.state.proxy.mcp(_request(app, method))
                assert response.status_code == 200
                responses.append(response)
            for method in ("GET", "POST", "DELETE"):
                rejected = await app.state.proxy.mcp(_request(app, method))
                assert rejected.status_code == 429
            await responses[-1].aclose()
            replacement = await app.state.proxy.mcp(_request(app, "DELETE"))
            assert replacement.status_code == 200
            responses.append(replacement)
            assert app.state.proxy._mcp_stream_slots.locked() is True
            assert app.state.proxy._mcp_slots.locked() is True
        finally:
            for response in responses:
                await response.aclose()
        assert app.state.proxy._mcp_stream_slots._value == 1
        assert app.state.proxy._mcp_slots._value == 1
        assert app.state.proxy._mcp_delete_slots._value == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("method,slot_name,capacity", [
    ("GET", "_mcp_stream_slots", 1),
    ("POST", "_mcp_slots", 1),
    ("DELETE", "_mcp_delete_slots", 4),
])
async def test_stalled_mcp_upload_times_out_without_forwarding_and_releases_its_slot(
    method: str, slot_name: str, capacity: int,
) -> None:
    forwarded: list[bytes] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        forwarded.append(request.content)
        return httpx.Response(200, content=b"ok")

    app = create_gateway_app(
        _root_config(maxConcurrentMcpRequests=1, maxConcurrentMcpStreams=1, requestBodyTimeoutSeconds=0.02),
        "http://127.0.0.1:8283", MCP_URLS,
    )
    first_chunk = True

    async def receive() -> dict[str, Any]:
        nonlocal first_chunk
        if first_chunk:
            first_chunk = False
            return {"type": "http.request", "body": b"{", "more_body": True}
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy_client:
        _set_upstream_client(app, proxy_client)
        response = await asyncio.wait_for(
            app.state.proxy.mcp(Request(_request(app, method).scope, receive)), timeout=2,
        )
        assert response.status_code == 408
        assert json.loads(response.body) == {"error": "request_body_timeout"}
        assert forwarded == []
        assert getattr(app.state.proxy, slot_name)._value == capacity
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            recovered = await client.request(method, "/vastarmorai-mcp-materials/mcp", content=b"{}")
        assert recovered.status_code == 200
        assert forwarded == [b"{}"]
        assert getattr(app.state.proxy, slot_name)._value == capacity


@pytest.mark.asyncio
async def test_mcp_body_timeout_is_a_total_deadline_and_does_not_cover_upstream() -> None:
    calls = 0
    deadline = 0.15

    async def upstream(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        await asyncio.sleep(deadline * 2)
        return httpx.Response(200, content=b"ok")

    app = create_gateway_app(
        _root_config(requestBodyTimeoutSeconds=deadline, maxRequestBodyBytes=4096),
        "http://127.0.0.1:8283", MCP_URLS,
    )
    chunks = 0

    async def receive() -> dict[str, Any]:
        nonlocal chunks
        # Deliver the first chunk synchronously, then keep making progress
        # well inside a per-chunk timeout but beyond the total body budget.
        if chunks:
            await asyncio.sleep(deadline / 5)
        chunks += 1
        return {"type": "http.request", "body": b"x", "more_body": chunks < 12}

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy_client:
        _set_upstream_client(app, proxy_client)
        response = await asyncio.wait_for(
            app.state.proxy.mcp(Request(_request(app, "POST").scope, receive)), timeout=2,
        )
        assert response.status_code == 408
        assert json.loads(response.body) == {"error": "request_body_timeout"}
        assert 0 < chunks < 12
        assert calls == 0
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response = await client.post("/vastarmorai-mcp-materials/mcp", content=b"{}")
        assert response.status_code == 200
        assert calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_mcp_body_disconnect_and_cancel_release_slot_without_becoming_timeout(cancel: bool) -> None:
    app = create_gateway_app(
        _root_config(maxConcurrentMcpRequests=1), "http://127.0.0.1:8283", MCP_URLS,
    )
    entered = asyncio.Event()

    async def receive() -> dict[str, Any]:
        entered.set()
        if cancel:
            await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    async def send(_: dict[str, Any]) -> None:
        pytest.fail("a disconnected upload must not start a response")

    task = asyncio.create_task(app(_request(app, "POST").scope, receive, send))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await asyncio.wait_for(task, timeout=2)
        assert app.state.proxy._mcp_slots._value == 1
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/vastarmorai-mcp-materials/mcp", "/v1/chat/completions"])
@pytest.mark.parametrize("failed_message,status,sent_bytes", [
    ("http.response.start", None, 0), ("http.response.body", 200, 0), ("second_chunk", 200, len(b"data: first\n\n")),
])
async def test_disconnected_responses_close_upstreams_and_do_not_exhaust_mcp_slots(
    path: str, failed_message: str, status: int | None, sent_bytes: int, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.gateway")
    streams: list[_TrackedStream] = []

    def upstream(_: httpx.Request) -> httpx.Response:
        stream = _TrackedStream()
        streams.append(stream)
        return httpx.Response(200, stream=stream)

    app = create_gateway_app(
        _root_config(maxConcurrentMcpRequests=1), "http://127.0.0.1:8283", MCP_URLS,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy_client:
        _set_upstream_client(app, proxy_client)
        for _ in range(3):
            request = _request(app, "POST")
            scope = {**request.scope, "asgi": {"version": "3.0", "spec_version": "2.4"},
                     "path": path, "raw_path": path.encode("ascii")}

            async def send(message: dict[str, Any]) -> None:
                if message["type"] == failed_message or (
                        failed_message == "second_chunk" and message.get("body") == b"data: last\n\n"):
                    raise OSError("client-disconnect-secret")

            await app(scope, request.receive, send)
            assert streams[-1].close_count == 1
            assert app.state.proxy._mcp_slots._value == 1
            assert app.state.proxy._model_slots._value == app.state.settings.max_concurrent_model_requests

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response = await client.post("/vastarmorai-mcp-materials/mcp", content=b"{}")
        assert response.status_code == 200
        assert response.content == b"data: first\n\ndata: last\n\n"
        assert streams[-1].close_count == 1
        assert app.state.proxy._mcp_slots._value == 1

    events = [json.loads(record.message) for record in caplog.records if record.name == "vastarmorai.gateway"]
    disconnected = [event for event in events if event.get("outcome") == "client_disconnected"]
    assert len(disconnected) == 3
    assert all(record["status"] == status and record["responseBytes"] == sent_bytes for record in disconnected)
    assert "client-disconnect-secret" not in json.dumps(events)


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect_mode", ["asgi_disconnect", "task_cancel"])
@pytest.mark.parametrize("method,slot_name,capacity", [
    ("GET", "_mcp_stream_slots", 1),
    ("POST", "_mcp_slots", 1),
    ("DELETE", "_mcp_delete_slots", 4),
])
async def test_cancelled_stream_releases_mcp_slot_and_upstream(
    disconnect_mode: str, method: str, slot_name: str, capacity: int,
) -> None:
    release = asyncio.Event()
    body_sent = asyncio.Event()
    stream = _TrackedStream(release)
    app = create_gateway_app(
        _root_config(maxConcurrentMcpRequests=1, maxConcurrentMcpStreams=1),
        "http://127.0.0.1:8283", MCP_URLS,
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=stream)),
    ) as proxy_client:
        _set_upstream_client(app, proxy_client)
        request = _request(app, method)
        scope = {**request.scope, "asgi": {"version": "3.0", "spec_version": "2.0"}}
        first_receive = True

        async def receive() -> dict[str, Any]:
            nonlocal first_receive
            if first_receive:
                first_receive = False
                return {"type": "http.request", "body": b"{}", "more_body": False}
            await body_sent.wait()
            if disconnect_mode == "task_cancel":
                await release.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.body":
                body_sent.set()

        task = asyncio.create_task(app(scope, receive, send))
        try:
            await asyncio.wait_for(body_sent.wait(), timeout=2)
            if disconnect_mode == "task_cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                await asyncio.wait_for(task, timeout=2)
            assert stream.close_count == 1
            assert getattr(app.state.proxy, slot_name)._value == capacity
        finally:
            release.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/", "/index.html"])
async def test_gzip_html_is_decoded_injected_and_served_as_utf8(path: str) -> None:
    compressed = gzip.compress(b"<html><head></head><body>caf\xe9</body></html>")

    def upstream(request: httpx.Request) -> httpx.Response:
        assert request.headers["accept-encoding"] == "gzip"
        assert "if-none-match" not in request.headers
        assert "if-modified-since" not in request.headers
        assert "range" not in request.headers
        return httpx.Response(
            200,
            headers={
                "content-type": "text/html; charset=windows-1252",
                "content-encoding": "gzip",
                "content-length": str(len(compressed)),
                "etag": '"old-html"',
                "content-md5": "old-digest",
                "last-modified": "Wed, 01 Jan 2020 00:00:00 GMT",
            },
            stream=_ChunkedSSEStream((compressed[:10], compressed[10:])),
        )

    config = _root_config()
    config["managedMcpServers"][0]["displayName"] = "瀚铠 AI"
    app = create_gateway_app(config, "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy_client:
        _set_upstream_client(app, proxy_client)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response = await client.get(path, headers={
                "if-none-match": '"old-html"',
                "if-modified-since": "Wed, 01 Jan 2020 00:00:00 GMT",
                "range": "bytes=0-10",
            })
    assert response.status_code == 200
    assert "café" in response.text
    assert "瀚铠 AI" in response.text
    assert response.text.count('id="vastarmorai-bootstrap"') == 1
    assert response.headers["content-type"] == "text/html; charset=utf-8"
    assert int(response.headers["content-length"]) == len(response.content)
    for header in ("content-encoding", "etag", "last-modified", "content-md5"):
        assert header not in response.headers
    assert response.headers["cache-control"] == "no-store, max-age=0"


@pytest.mark.asyncio
async def test_gzip_static_assets_preserve_raw_encoding_and_conditional_headers() -> None:
    original = b"window.example = true"
    compressed = gzip.compress(original)

    def upstream(request: httpx.Request) -> httpx.Response:
        assert request.headers["accept-encoding"] == "gzip"
        assert request.headers["if-none-match"] == '"asset"'
        return httpx.Response(
            200,
            headers={
                "content-type": "application/javascript",
                "content-encoding": "gzip",
                "content-length": str(len(compressed)),
                "etag": '"asset"',
                "cache-control": "public, max-age=31536000, immutable",
            },
            stream=_ChunkedSSEStream((compressed,)),
        )

    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy_client:
        _set_upstream_client(app, proxy_client)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response = await client.get("/_app/immutable/bundle.js", headers={"if-none-match": '"asset"'})
    assert response.content == original
    assert response.headers["content-encoding"] == "gzip"
    assert response.headers["content-length"] == str(len(compressed))
    assert response.headers["etag"] == '"asset"'
    assert response.headers["cache-control"].endswith("immutable")


@pytest.mark.asyncio
@pytest.mark.parametrize("accept_encoding", ["identity", "gzip;q=0, *;q=1"])
async def test_gzip_only_assets_are_decoded_for_clients_rejecting_gzip(accept_encoding: str) -> None:
    original = b"window.example = true"
    compressed = gzip.compress(original)

    def upstream(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "content-type": "application/javascript", "content-encoding": "gzip",
                "content-length": str(len(compressed)), "etag": '"compressed-asset"',
            },
            stream=_ChunkedSSEStream((compressed,)),
        )

    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy_client:
        _set_upstream_client(app, proxy_client)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response = await client.get("/_app/immutable/bundle.js", headers={"accept-encoding": accept_encoding})
    assert response.content == original
    assert "content-encoding" not in response.headers
    assert "etag" not in response.headers
    assert response.headers["vary"] == "Accept-Encoding"


@pytest.mark.asyncio
async def test_html_limit_applies_after_gzip_decompression() -> None:
    compressed = gzip.compress(b"<html><head></head><body>" + b"x" * 1000 + b"</body></html>")

    def upstream(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html", "content-encoding": "gzip"},
            stream=_ChunkedSSEStream((compressed,)),
        )

    app = create_gateway_app(_root_config(htmlInjectionLimitBytes=128), "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy_client:
        _set_upstream_client(app, proxy_client)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response = await client.get("/")
    assert response.status_code == 502
    assert response.json()["error"] == "llama_ui_html_too_large"


@pytest.mark.asyncio
async def test_service_worker_is_fixed_and_does_not_depend_on_upstreams() -> None:
    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
        first = await client.get("/sw.js")
        second = await client.get("/sw.js?release=other", headers={"if-none-match": '"obsolete"'})
        head = await client.head("/sw.js")
    assert first.status_code == second.status_code == head.status_code == 200
    assert first.text == second.text == SERVICE_WORKER_SCRIPT
    assert first.headers["content-type"].startswith("application/javascript")
    assert first.headers["cache-control"] == "no-store, max-age=0"
    assert first.headers["service-worker-allowed"] == "/"
    assert head.content == b""


def test_service_worker_migrates_only_its_exact_cache_once_without_touching_chat_storage() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    program = r"""
const assert = require('node:assert/strict')
const vm = require('node:vm')
const handlers = new Map()
const scope = 'https://chat.example/'
const legacy = 'workbox-precache-v2-' + scope
const kept = ['api-cache', 'unrelated', 'workbox-precache-v2-https://chat.example/another/']
const cacheNames = new Set([legacy, ...kept])
const deletions = []
const navigations = []
let claimed = 0
let skipWaiting = 0
const clients = [
  'https://chat.example/?keep=1#/chat/saved',
  'https://chat.example/index.html#saved',
  'https://chat.example/v1/models',
  'https://other.example/'
].map(url => ({ url, navigate: destination => {
  navigations.push(destination)
  // Activation must complete even if navigation waits for activation to finish.
  return new Promise(() => {})
} }))
const context = {
  URL, console,
  self: {
    registration: { scope },
    addEventListener: (name, handler) => handlers.set(name, handler),
    skipWaiting: async () => { skipWaiting += 1 },
    clients: {
      claim: async () => { claimed += 1 },
      matchAll: async () => clients
    }
  },
  caches: { delete: async key => { deletions.push(key); return cacheNames.delete(key) } },
  fetch: async (request, options) => ({ url: request.url, cache: options.cache })
}
Object.defineProperty(context, 'localStorage', { get() { throw Error('must not access chat settings') } })
Object.defineProperty(context, 'indexedDB', { get() { throw Error('must not access chat database') } })
vm.runInNewContext(SCRIPT, context)
async function trigger(name) {
  let pending
  handlers.get(name)({ waitUntil: promise => { pending = promise } })
  await pending
}
(async () => {
  await trigger('install')
  await trigger('activate')
  assert.equal(skipWaiting, 1)
  assert.equal(claimed, 1)
  assert.deepEqual(deletions, [legacy])
  assert.deepEqual([...cacheNames], kept)
  assert.deepEqual(navigations, clients.slice(0, 2).map(client => client.url))
  await trigger('activate')
  assert.equal(navigations.length, 2)
  let navigation
  handlers.get('fetch')({ request: { mode: 'navigate', url: scope }, respondWith: promise => { navigation = promise } })
  assert.deepEqual(await navigation, { url: scope, cache: 'no-store' })
  for (const request of [
    { mode: 'cors', url: scope + 'vastarmorai/mcp' },
    { mode: 'navigate', url: scope + 'v1/models' },
    { mode: 'navigate', url: 'https://other.example/' }
  ]) handlers.get('fetch')({ request, respondWith: () => { throw Error('must not intercept API or foreign requests') } })
  console.log('migration verified')
})().catch(error => { console.error(error); process.exitCode = 1 })
""".replace("SCRIPT", json.dumps(SERVICE_WORKER_SCRIPT))
    completed = subprocess.run([node, "-"], input=program, check=True, capture_output=True, text=True, encoding="utf-8", timeout=10)
    assert completed.stdout.strip() == "migration verified"


@pytest.mark.asyncio
async def test_request_summary_logs_only_metadata(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.gateway")
    forwarded_ids: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        forwarded_ids.append(request.headers["x-request-id"])
        return httpx.Response(200, content=b"response-body-secret")

    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy_client:
        _set_upstream_client(app, proxy_client)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response = await client.post(
                "/private-path-secret?token=query-secret",
                headers={
                    "authorization": "Bearer authentication-secret",
                    "cookie": "session=cookie-secret", "x-request-id": "user-controlled-id-secret",
                },
                content=b"request-body-secret",
            )
    assert response.status_code == 200
    records = [json.loads(record.message) for record in caplog.records if record.name == "vastarmorai.gateway"]
    summary = next(record for record in records if record["event"] == "http_request")
    assert summary["route"] == "llama_other"
    assert summary["status"] == 200
    assert summary["method"] == "POST"
    assert summary["outcome"] == "complete"
    assert summary["requestBytes"] == len(b"request-body-secret")
    assert summary["responseBytes"] == len(b"response-body-secret")
    assert summary["durationMs"] >= 0
    assert len(summary["requestId"]) == 32
    assert summary["requestId"] == response.headers["x-request-id"] == forwarded_ids[0]
    assert "secret" not in json.dumps(records)


@pytest.mark.asyncio
async def test_upstream_stream_failure_logs_original_error_and_traceback(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.gateway")

    class BrokenStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"data: first\n\n"
            raise httpx.ReadError("private-error-secret")

        async def aclose(self) -> None:
            self.closed = True

    broken = BrokenStream()
    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=broken))) as proxy_client:
        _set_upstream_client(app, proxy_client)
        response = await app.state.proxy.mcp(_request(app))
        iterator = response.body_iterator.__aiter__()
        assert await anext(iterator) == b"data: first\n\n"
        with pytest.raises(httpx.ReadError):
            await anext(iterator)
    assert broken.closed is True
    assert app.state.proxy._mcp_stream_slots._value == app.state.settings.max_concurrent_mcp_streams
    records = [json.loads(record.message) for record in caplog.records if record.name == "vastarmorai.gateway"]
    failure = next(record for record in records if record["event"] == "upstream_stream_error")
    assert failure["errorType"] == "ReadError"
    assert failure["upstream"] == "mcp"
    assert failure["errorMessage"] == "private-error-secret"
    logged_error = next(record for record in caplog.records if record.name == "vastarmorai.gateway")
    assert logged_error.exc_info is not None
    assert "ReadError: private-error-secret" in logging.Formatter().formatException(logged_error.exc_info)


@pytest.mark.asyncio
async def test_unhandled_error_response_has_logged_request_id(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.gateway")

    def upstream(_: httpx.Request) -> httpx.Response:
        raise RuntimeError("exception-text-secret")

    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy_client:
        _set_upstream_client(app, proxy_client)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://gateway",
        ) as client:
            response = await client.get("/")
    assert response.status_code == 500
    assert response.json() == {"error": "internal_server_error"}
    events = [json.loads(record.message) for record in caplog.records if record.name == "vastarmorai.gateway"]
    summary = next(event for event in events if event["event"] == "http_request")
    assert summary["requestId"] == response.headers["x-request-id"]
    assert summary["errorType"] == "RuntimeError"
    assert summary["outcome"] == "error"
    assert summary["errorMessage"] == "exception-text-secret"
    assert summary["stage"] == "request_handler"
    assert summary["errorCode"] == "request_failed"
    assert sum(record.exc_info is not None for record in caplog.records if record.name == "vastarmorai.gateway") == 1


@pytest.mark.asyncio
async def test_started_stream_aborts_and_logs_original_exception_chain_once(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.gateway")

    class BrokenStream(httpx.AsyncByteStream):
        close_count = 0

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"data: first\n\n"
            try:
                raise OSError("original-low-level-message")
            except OSError as cause:
                raise httpx.ReadError("upstream-url-or-argument-secret") from cause

        async def aclose(self) -> None:
            self.close_count += 1

    broken = BrokenStream()
    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    messages: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        messages.append(message)

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=broken))) as proxy_client:
        _set_upstream_client(app, proxy_client)
        request = _request(app)
        request.scope["asgi"]["spec_version"] = "2.4"
        with pytest.raises(RuntimeError, match="^gateway_response_interrupted$") as error:
            await app(request.scope, request.receive, send)
    assert error.value.__suppress_context__ is True
    assert messages[0]["status"] == 200
    assert messages[1] == {"type": "http.response.body", "body": b"data: first\n\n", "more_body": True}
    assert len(messages) == 2
    assert broken.close_count == 1
    assert app.state.proxy._mcp_stream_slots._value == app.state.settings.max_concurrent_mcp_streams
    records = [record for record in caplog.records if record.name == "vastarmorai.gateway"]
    tracebacks = [record for record in records if record.exc_info]
    assert len(tracebacks) == 1
    stack = logging.Formatter().formatException(tracebacks[0].exc_info)
    assert "OSError: original-low-level-message" in stack
    assert "ReadError: upstream-url-or-argument-secret" in stack
    assert "direct cause" in stack
    events = [json.loads(record.message) for record in records]
    assert [event["event"] for event in events] == ["upstream_stream_error", "http_request"]
    assert events[0]["requestId"] == events[1]["requestId"]
    assert events[1]["outcome"] == "error"
    assert events[1]["errorMessage"] == "upstream-url-or-argument-secret"


def test_gateway_configuration_failure_logs_original_error_with_stage_and_code(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.gateway")

    def fail(_: str) -> dict[str, Any]:
        raise ValueError("configuration-value-secret")

    monkeypatch.setattr(gateway_module, "read_json", fail)
    with pytest.raises(SystemExit) as error:
        gateway_module.main([
            "--config", "private-path-secret", "--llama-url", "http://127.0.0.1:8283",
        ])
    assert error.value.code == 1
    events = [json.loads(record.message) for record in caplog.records if record.name == "vastarmorai.gateway"]
    assert events == [{
        "event": "gateway_failed", "stage": "configuration", "errorCode": "gateway_configuration_failed",
        "errorType": "ValueError", "errorMessage": "configuration-value-secret",
    }]
    record = next(record for record in caplog.records if record.name == "vastarmorai.gateway")
    assert record.exc_info is not None
    assert "ValueError: configuration-value-secret" in logging.Formatter().formatException(record.exc_info)


@pytest.mark.asyncio
@pytest.mark.parametrize("nested_cleanup_cause", [False, True])
async def test_stream_cleanup_failure_keeps_new_frames_without_repeating_logged_chain(
    caplog: pytest.LogCaptureFixture, nested_cleanup_cause: bool,
) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.gateway")

    class BrokenCloseStream(httpx.AsyncByteStream):
        close_count = 0

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"data: first\n\n"
            try:
                raise OSError("upstream-original-cause")
            except OSError as cause:
                raise httpx.ReadError("upstream-original-error") from cause

        async def aclose(self) -> None:
            self.close_count += 1
            local_value = "do-not-collect-cleanup-locals"
            assert local_value
            if nested_cleanup_cause:
                try:
                    raise LookupError("cleanup-new-cause")
                except LookupError as cause:
                    raise RuntimeError("cleanup-new-error") from cause
            raise RuntimeError("cleanup-new-error")

    broken = BrokenCloseStream()
    app = create_gateway_app(_root_config(maxConcurrentMcpRequests=1), "http://127.0.0.1:8283", MCP_URLS)
    messages: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        messages.append(message)

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=broken))) as proxy_client:
        _set_upstream_client(app, proxy_client)
        request = _request(app)
        request.scope["asgi"]["spec_version"] = "2.4"
        with pytest.raises(RuntimeError, match="^gateway_response_interrupted$") as error:
            await app(request.scope, request.receive, send)
    assert error.value.__suppress_context__ is True
    assert messages[0]["status"] == 200
    assert len(messages) == 2 and messages[1]["more_body"] is True
    assert broken.close_count == 1
    assert app.state.proxy._mcp_stream_slots._value == app.state.settings.max_concurrent_mcp_streams
    assert isinstance(request.scope["state"]["_gatewayExceptionLogToken"], str)
    assert request.scope["state"]["_gatewayExceptionLogToken"]
    assert "_gatewayLoggedExceptionIds" not in request.scope["state"]
    assert all(isinstance(value, str) for value in request.scope["state"].values())
    records = [record for record in caplog.records if record.name == "vastarmorai.gateway"]
    events = [json.loads(record.message) for record in records]
    assert [event["event"] for event in events] == ["upstream_stream_error", "http_request"]
    assert events[0]["requestId"] == events[1]["requestId"]
    assert records[0].exc_info is not None
    assert records[1].exc_info is None
    original_stack = logging.Formatter().formatException(records[0].exc_info)
    cleanup_stack = events[1]["traceback"]
    assert events[1]["errorMessage"] == "cleanup-new-error"
    assert "in aclose" in cleanup_stack
    assert "RuntimeError: cleanup-new-error" in cleanup_stack
    assert ("LookupError: cleanup-new-cause" in cleanup_stack) is nested_cleanup_cause
    assert "upstream-original" not in cleanup_stack
    assert "do-not-collect-cleanup-locals" not in cleanup_stack
    combined_stacks = original_stack + cleanup_stack
    assert combined_stacks.count("ReadError: upstream-original-error") == 1
    assert combined_stacks.count("OSError: upstream-original-cause") == 1


def test_exception_deduplication_is_scoped_without_retaining_old_exceptions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.gateway")
    scope: dict[str, Any] = {"type": "http", "state": {}}
    fresh_error = httpx.ReadError("fresh-error")
    assert gateway_module._exception_was_logged(fresh_error, scope) is False
    assert gateway_module._exception_log_fields(fresh_error, scope) == {"exc_info": fresh_error}
    gateway_module._mark_exception_logged(fresh_error, scope)
    assert gateway_module._exception_was_logged(fresh_error, scope) is True
    other_scope: dict[str, Any] = {"type": "http", "state": {}}
    assert gateway_module._exception_was_logged(fresh_error, other_scope) is False
    gateway_module._mark_exception_logged(fresh_error, other_scope)
    assert scope["state"]["_gatewayExceptionLogToken"] != other_scope["state"]["_gatewayExceptionLogToken"]
    assert gateway_module._exception_log_fields(fresh_error, scope) == {"exc_info": fresh_error}
    del fresh_error

    def fail_during_cleanup() -> None:
        try:
            raise httpx.ReadError("already-handled-old-error")
        except httpx.ReadError as error:
            # Do not retain this exception in caplog or another container. Its
            # identity may be reused after the except suite clears the binding.
            gateway_module._mark_exception_logged(error, scope)
            return
        finally:
            raise httpx.ReadError("new-same-type-failure")

    for _ in range(8):
        try:
            fail_during_cleanup()
        except httpx.ReadError as error:
            assert error.__context__ is None
            assert error.__cause__ is None
            fields = gateway_module._exception_log_fields(error, scope)
            assert fields == {"exc_info": error}
            gateway_module._log_event("cleanup_failure", level=logging.ERROR, **fields)
    assert all(isinstance(value, str) for value in scope["state"].values())
    assert "_gatewayLoggedExceptionIds" not in scope["state"]
    records = [record for record in caplog.records if record.name == "vastarmorai.gateway"]
    assert len(records) == 8
    for record in records:
        assert record.exc_info is not None
        stack = logging.Formatter().formatException(record.exc_info)
        assert "ReadError: new-same-type-failure" in stack
        assert "already-handled-old-error" not in stack


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure_stage", "error_code", "response_error"),
    [
        ("headers", "upstream_headers_failed", "upstream_unavailable"),
        ("html_body", "upstream_html_read_failed", "upstream_unavailable"),
        ("html_injection", "html_encoding_invalid", "llama_ui_encoding_invalid"),
    ],
)
async def test_upstream_failures_log_raw_exception_without_changing_error_responses(
    caplog: pytest.LogCaptureFixture, failure_stage: str, error_code: str, response_error: str,
) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.gateway")

    class BrokenHtml(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"<html>"
            raise httpx.ReadError("html-body-original-error")

    def upstream(_: httpx.Request) -> httpx.Response:
        if failure_stage == "headers":
            try:
                raise OSError("headers-low-level-original-error")
            except OSError as cause:
                raise httpx.ConnectError("headers-original-error") from cause
        if failure_stage == "html_body":
            return httpx.Response(200, headers={"content-type": "text/html"}, stream=BrokenHtml())
        return httpx.Response(
            200, headers={"content-type": "text/html; charset=nonexistent-test-encoding"}, content=b"<html></html>",
        )

    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy_client:
        _set_upstream_client(app, proxy_client)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response = await client.post("/", content=b"do-not-collect-request-body", headers={"x-private": "do-not-collect-header"})
    assert response.status_code == 502
    assert response.json() == {"error": response_error}
    records = [record for record in caplog.records if record.name == "vastarmorai.gateway"]
    failures = [record for record in records if record.exc_info]
    assert len(failures) == 1
    event = json.loads(failures[0].message)
    assert event["stage"] == failure_stage
    assert event["errorCode"] == error_code
    assert event["errorMessage"] == str(failures[0].exc_info[1])
    assert event["requestId"] == response.headers["x-request-id"]
    stack = logging.Formatter().formatException(failures[0].exc_info)
    assert event["errorMessage"] in stack
    if failure_stage == "headers":
        assert "headers-low-level-original-error" in stack
    assert "do-not-collect-request-body" not in caplog.text
    assert "do-not-collect-header" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("link_read_failure", [False, True])
async def test_html_cleanup_failure_keeps_new_frames_without_repeating_read_failure(
    caplog: pytest.LogCaptureFixture, link_read_failure: bool,
) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.gateway")

    class BrokenHtmlCloseStream(httpx.AsyncByteStream):
        close_count = 0
        read_error: httpx.ReadError | None = None

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"<html>"
            self.read_error = httpx.ReadError("html-original-read-error")
            raise self.read_error

        async def aclose(self) -> None:
            self.close_count += 1
            if link_read_failure:
                raise RuntimeError("html-cleanup-new-error") from self.read_error
            raise RuntimeError("html-cleanup-new-error")

    broken = BrokenHtmlCloseStream()
    app = create_gateway_app(_root_config(), "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda _: httpx.Response(200, headers={"content-type": "text/html"}, stream=broken),
    )) as proxy_client:
        _set_upstream_client(app, proxy_client)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response = await client.get("/")
    assert response.status_code == 500
    assert response.json() == {"error": "internal_server_error"}
    assert broken.close_count == 1
    records = [record for record in caplog.records if record.name == "vastarmorai.gateway"]
    events = [json.loads(record.message) for record in records]
    assert [event["event"] for event in events] == ["upstream_error", "http_request"]
    assert events[0]["stage"] == "html_body"
    assert events[0]["requestId"] == events[1]["requestId"] == response.headers["x-request-id"]
    assert records[0].exc_info is not None
    assert events[1]["stage"] == "request_handler"
    assert events[1]["errorCode"] == "request_failed"
    assert events[1]["errorMessage"] == "html-cleanup-new-error"
    original_stack = logging.Formatter().formatException(records[0].exc_info)
    if link_read_failure:
        assert records[1].exc_info is None
        cleanup_stack = events[1]["traceback"]
    else:
        assert records[1].exc_info is not None
        cleanup_stack = logging.Formatter().formatException(records[1].exc_info)
    assert "in aclose" in cleanup_stack
    assert "RuntimeError: html-cleanup-new-error" in cleanup_stack
    assert "html-original-read-error" not in cleanup_stack
    assert (original_stack + cleanup_stack).count("ReadError: html-original-read-error") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect_message", ["http.response.start", "http.response.body"])
async def test_downstream_disconnect_does_not_log_fault_traceback_and_releases_slot(
    caplog: pytest.LogCaptureFixture, disconnect_message: str,
) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.gateway")
    stream = _TrackedStream()
    app = create_gateway_app(_root_config(maxConcurrentMcpRequests=1), "http://127.0.0.1:8283", MCP_URLS)

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == disconnect_message:
            raise BrokenPipeError("normal-client-disconnect")

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=stream))) as proxy_client:
        _set_upstream_client(app, proxy_client)
        request = _request(app)
        request.scope["asgi"]["spec_version"] = "2.4"
        await app(request.scope, request.receive, send)
    assert stream.close_count == 1
    assert app.state.proxy._mcp_stream_slots._value == app.state.settings.max_concurrent_mcp_streams
    records = [record for record in caplog.records if record.name == "vastarmorai.gateway"]
    assert all(record.exc_info is None and record.levelno < logging.ERROR for record in records)
    assert json.loads(records[-1].message)["outcome"] == "client_disconnected"


@pytest.mark.asyncio
async def test_cancelled_request_does_not_log_fault_traceback_and_releases_slot(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.gateway")

    async def upstream(_: httpx.Request) -> httpx.Response:
        raise asyncio.CancelledError

    async def send(_: dict[str, Any]) -> None:
        pytest.fail("cancelled request must not start a response")

    app = create_gateway_app(_root_config(maxConcurrentMcpRequests=1), "http://127.0.0.1:8283", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy_client:
        _set_upstream_client(app, proxy_client)
        request = _request(app)
        with pytest.raises(asyncio.CancelledError):
            await app(request.scope, request.receive, send)
    assert app.state.proxy._mcp_stream_slots._value == app.state.settings.max_concurrent_mcp_streams
    records = [record for record in caplog.records if record.name == "vastarmorai.gateway"]
    assert all(record.exc_info is None and record.levelno < logging.ERROR for record in records)
    summary = json.loads(records[-1].message)
    assert summary["outcome"] == "cancelled"
    assert summary["status"] is None and summary["responseBytes"] == 0
