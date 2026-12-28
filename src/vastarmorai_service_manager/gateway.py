from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import posixpath
import sqlite3
import sys
import threading
import time
import traceback
import uuid
from collections import deque
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from http.cookiejar import CookieJar, DefaultCookiePolicy
from io import BytesIO
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Coroutine
from urllib.parse import quote, urlsplit

import anyio
import httpcore
import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from vastarmorai_mcp_runtime.endpoints import positive_timeout
from vastarmorai_mcp_runtime.paths import bind_home, checked_path, home_lease, paths
from vastarmorai_mcp_websearch.network import WebError, checked_public_url

from . import __version__, lifecycle_gate, state
from .config import gateway_capacity, read_json
from .gateway_generation import GenerationProof, StreamBindings, TASK_HEADER, TURN_HEADER, grounded_chat
from .gateway_relay import PublicRelayTransport
from .gateway_health import MaterialsHealth
from .gateway_priority import InferenceHandoff
from .gateway_routes import LeasedRoutes, RouteRegistry
from .gateway_ui import ChatAssets
from .providers import is_service_id
from .request_gate import Preparation, WriteGate, Writes, resumes_generation
from .session_live_ipc import ACTIVITY_PATH, LIVE_READ_PATH, RECENT_FIELDS, RECENT_LIMIT, RECENT_REQUESTS_PATH


LOGGER = logging.getLogger("vastarmorai.gateway")

# Keep these bytes independent of release/configuration versions. The UI registers
# this URL on every visit, so unregistering here would repeatedly reinstall it.
SERVICE_WORKER_SCRIPT = """'use strict'
self.addEventListener('install', (event) => {
  event.waitUntil(self.skipWaiting())
})
self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const scope = new URL(self.registration.scope)
    const migrated = await caches.delete('workbox-precache-v2-' + scope.href)
    await self.clients.claim()
    if (!migrated) return
    const windows = await self.clients.matchAll({ type: 'window' })
    for (const client of windows) {
      const url = new URL(client.url)
      if (url.origin !== scope.origin) continue
      if (url.pathname !== scope.pathname && url.pathname !== scope.pathname + 'index.html') continue
      // Do not await navigation while activation still blocks functional events.
      client.navigate(client.url).catch(() => {
        console.warn('[vastarmorai] Reload the page to complete the UI cache migration')
      })
    }
  })())
})
self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url)
  const scope = new URL(self.registration.scope)
  if (event.request.mode !== 'navigate' || url.origin !== scope.origin) return
  if (url.pathname !== scope.pathname && url.pathname !== scope.pathname + 'index.html') return
  event.respondWith(fetch(event.request, { cache: 'no-store' }))
})
"""


def _log_event(
    event: str, *, level: int = logging.INFO, exc_info: BaseException | bool | None = None, **fields: Any,
) -> None:
    LOGGER.log(
        level, json.dumps({"event": event, **fields}, ensure_ascii=False, separators=(",", ":")),
        exc_info=exc_info,
    )


def _exception_was_logged(exc: BaseException, scope: Scope) -> bool:
    token = scope.get("state", {}).get("_gatewayExceptionLogToken")
    if not isinstance(token, str) or not token:
        return False
    if getattr(exc, "_vastarmor_gateway_log_token", None) == token:
        return True
    return isinstance(exc, BaseExceptionGroup) and all(
        _exception_was_logged(item, scope) for item in exc.exceptions
    )


def _exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    return chain


def _mark_exception_logged(exc: BaseException, scope: Scope) -> None:
    if LOGGER.isEnabledFor(logging.ERROR):
        state = scope.setdefault("state", {})
        token = state.get("_gatewayExceptionLogToken")
        if not isinstance(token, str) or not token:
            token = uuid.uuid4().hex
            state["_gatewayExceptionLogToken"] = token
        # Object identities may be reused after a handled error is released.
        # Instance markers retain neither the exception nor its traceback in scope.
        for item in _exception_chain(exc):
            item._vastarmor_gateway_log_token = token


def _exception_log_fields(exc: BaseException, scope: Scope) -> dict[str, Any]:
    if _exception_was_logged(exc, scope):
        return {}
    chain = _exception_chain(exc)
    if not any(_exception_was_logged(item, scope) for item in chain[1:]):
        return {"exc_info": exc}
    # Cleanup can raise a new failure whose context is the already logged stream
    # error. Trim only the rendered copy, keeping the new failure's own frames.
    formatted = traceback.TracebackException.from_exception(exc, capture_locals=False)
    current_traceback = formatted
    for current_error in chain:
        attribute = "__cause__" if current_error.__cause__ is not None else "__context__"
        next_error = getattr(current_error, attribute)
        next_traceback = getattr(current_traceback, attribute)
        if next_error is None or next_traceback is None:
            break
        if _exception_was_logged(next_error, scope):
            setattr(current_traceback, attribute, None)
            break
        current_traceback = next_traceback
    return {"traceback": "".join(formatted.format())}


_COMPLETION_PATHS = {"/v1/chat/completions", "/chat/completions", "/v1/completions", "/completion", "/completions"}
_EMBEDDING_PATHS = {"/v1/embeddings", "/embeddings", "/embedding"}


def _request_label(path: str, settings: GatewaySettings) -> str:
    """Log fixed route labels instead of user-controlled paths or query strings."""
    if path in {"/", "/index.html"}:
        return "ui"
    if path == "/sw.js":
        return "service_worker"
    if path == settings.health_path:
        return "gateway_health"
    if path in settings.servers_by_route:
        return "mcp"
    if path in {"/vastarmorai/archive/live", LIVE_READ_PATH, ACTIVITY_PATH}:
        return "session_live"
    if path in {"/vastarmorai/archive/open", "/vastarmorai/archive/chunk", "/vastarmorai/archive/commit"}:
        return "session_archive"
    if path.startswith(("/vastarmorai/", "/vastarmorai-mcp-")):
        return "managed_unknown"
    if path.startswith("/_app/"):
        return "ui_asset"
    if path in _COMPLETION_PATHS:
        return "llama_completion"
    if path in _EMBEDDING_PATHS:
        return "llama_embedding"
    if path in {"/health", "/v1/health", "/models", "/v1/models", "/props", "/slots", "/metrics"}:
        return "llama_status"
    return "llama_other"


def _business_request(scope: Scope, settings: GatewaySettings) -> bool:
    # An open MCP event channel is not an executing tool. A resumed model
    # stream, on the other hand, can remain active for the entire generation.
    if scope["method"] == "GET":
        return resumes_generation(scope)
    path = scope["path"].rstrip("/")
    return scope["method"] == "POST" and (
        path in settings.servers_by_route or path in _COMPLETION_PATHS or path in _EMBEDDING_PATHS or path in {
            "/v1/chat/completions/control", "/infill",
            "/v1/responses", "/responses", "/v1/messages", "/messages",
            "/v1/rerank", "/rerank", "/v1/reranking", "/reranking",
        }
    )


class RequestSummaryMiddleware:
    """Observe streaming ASGI responses without buffering request or response bodies."""

    def __init__(self, app: ASGIApp, settings: GatewaySettings, writes: Writes, recent: deque[dict] | None = None):
        self.app = app
        self.settings = settings
        self.activity = writes.business
        self.recent = recent

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] == RECENT_REQUESTS_PATH:
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        request_id = uuid.uuid4().hex
        scope.setdefault("state", {})["requestId"] = request_id
        status: int | None = None
        request_bytes = 0
        response_bytes = 0
        response_complete = False
        disconnected = False
        cancelled = False
        failure: Exception | None = None
        failure_stage: str | None = None

        async def receive_counted() -> Message:
            nonlocal request_bytes, disconnected
            message = await receive()
            if message["type"] == "http.request":
                request_bytes += len(message.get("body", b""))
            elif message["type"] == "http.disconnect":
                disconnected = True
            return message

        async def send_counted(message: Message) -> None:
            nonlocal status, response_bytes, response_complete, disconnected
            if message["type"] == "http.response.start":
                headers = [(key, value) for key, value in message.get("headers", []) if key.lower() != b"x-request-id"]
                message = {**message, "headers": [*headers, (b"x-request-id", request_id.encode("ascii"))]}
            try:
                await send(message)
            except OSError as exc:
                # ASGI servers report a closed downstream connection as OSError.
                disconnected = True
                raise ClientDisconnect from exc
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["type"] == "http.response.body":
                response_bytes += len(message.get("body", b""))
                response_complete = not message.get("more_body", False)

        entered = self.activity.enter() if _business_request(scope, self.settings) else None
        try:
            await self.app(scope, receive_counted, send_counted)
        except ClientDisconnect:
            disconnected = True
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as exc:
            failure = exc
            failure_stage = "response_stream" if status is not None else "request_handler"
            if status is None:
                response = JSONResponse({"error": "internal_server_error"}, status_code=500)
                await response(scope, receive_counted, send_counted)
                return
            # ASGI cannot change the status after headers. Preserve the server's
            # existing stream-abort contract. The original failure is logged once
            # below or by the upstream iterator, without chaining it a second time.
            raise RuntimeError("gateway_response_interrupted") from None
        finally:
            if entered is not None:
                ended = self.activity.leave()
            method = scope.get("method", "OTHER")
            if method not in {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "CONNECT", "TRACE"}:
                method = "OTHER"
            outcome = "complete" if response_complete else "incomplete"
            if failure is not None:
                outcome = "error"
            elif cancelled:
                outcome = "cancelled"
            elif disconnected and not response_complete:
                outcome = "client_disconnected"
            path = scope.get("path", "")
            fields: dict[str, Any] = {
                "requestId": request_id,
                "route": _request_label(path.rstrip("/") if entered is not None else path, self.settings),
                "method": method,
                "status": status,
                "durationMs": round((time.perf_counter() - started) * 1000, 2),
                "requestBytes": request_bytes,
                "responseBytes": response_bytes,
                "outcome": outcome,
            }
            if entered is not None:
                if self.recent is not None:
                    # Copy only fixed fields before adding log-only identifiers and exception details.
                    self.recent.appendleft({"at": time.time(), **{key: fields[key] for key in RECENT_FIELDS}})
                fields["activityStartNs"], fields["activityStartSequence"] = entered
                fields["activityEndNs"], fields["activityEndSequence"] = ended
            if failure is not None:
                fields["errorType"] = type(failure).__name__
                fields["stage"] = failure_stage
                fields["errorCode"] = "response_interrupted" if failure_stage == "response_stream" else "request_failed"
                # Decoding an archive may raise an exception that quotes a private field.
                if fields["route"] not in {"session_archive", "session_live"}:
                    fields["errorMessage"] = str(failure)
                    fields.update(_exception_log_fields(failure, scope))
            # Per-fragment traffic can otherwise dominate the supervisor's rotating logs.
            if fields["route"] != "session_live" or failure is not None or (status is not None and status >= 500):
                _log_event(
                    "http_request", level=logging.ERROR if failure is not None else logging.INFO,
                    **fields,
                )


HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
MCP_DELETE_CONCURRENCY = 4
ADMIN_COOKIE = "vastarmorai_admin_session"


@dataclass(frozen=True, slots=True)
class ManagedServer:
    id: str
    display_name: str
    route: str
    tools: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GatewaySettings:
    host: str
    port: int
    servers_by_route: dict[str, ManagedServer]
    health_path: str
    bootstrap_version: str
    allowed_origins: tuple[str, ...]
    max_mcp_request_body_bytes: int
    max_concurrent_mcp_requests: int
    max_concurrent_mcp_streams: int
    request_body_timeout_seconds: float
    connect_timeout_seconds: float
    upstream_timeout_seconds: float
    html_injection_limit_bytes: int
    max_model_request_body_bytes: int
    max_concurrent_model_requests: int
    model_request_body_timeout_seconds: int
    enable_cors_proxy: bool


def parse_gateway_settings(raw: dict[str, Any]) -> GatewaySettings:
    gateway = raw.get("gateway")
    if not isinstance(gateway, dict):
        raise ValueError("gateway configuration must be an object")
    managed = raw.get("managedMcpServers")
    if not isinstance(managed, list) or not managed:
        raise ValueError("managedMcpServers must be a nonempty array")
    servers_by_route: dict[str, ManagedServer] = {}
    for item in managed:
        if not isinstance(item, dict):
            raise ValueError("managedMcpServers entries must be objects")
        service_id = item.get("id")
        if not is_service_id(service_id):
            raise ValueError("Invalid managed MCP service id")
        route = f"/{service_id}/mcp"
        if item.get("url") != route or route in servers_by_route:
            raise ValueError(f"Invalid or duplicate managed MCP route: {route}")
        tools = item.get("tools")
        if not isinstance(tools, list) or not all(isinstance(tool, str) and tool for tool in tools):
            raise ValueError("Managed MCP tools must be an array of names")
        servers_by_route[route] = ManagedServer(
            service_id, _nonempty_string(item.get("displayName"), "displayName"), route, tuple(tools),
        )

    host = gateway.get("host", "127.0.0.1")
    port = gateway.get("port", 31810)
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("gateway.host must be a loopback address")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("gateway.port must be an integer between 1 and 65535")

    allowed_origins = gateway.get("allowedOrigins", raw.get("allowedOrigins", []))
    if not isinstance(allowed_origins, list) or not all(isinstance(item, str) for item in allowed_origins):
        raise ValueError("gateway.allowedOrigins must be an array of strings")

    health_path = _route(gateway.get("healthPath", "/vastarmorai/health"))
    if health_path in servers_by_route:
        raise ValueError("Managed MCP routes and gateway.healthPath must be different")

    capacity = gateway_capacity(gateway)
    return GatewaySettings(
        host=host,
        port=port,
        servers_by_route=servers_by_route,
        health_path=health_path,
        bootstrap_version=_bootstrap_version(gateway.get("bootstrapVersion", "v3")),
        allowed_origins=tuple(allowed_origins),
        max_model_request_body_bytes=capacity["maxModelRequestMiB"] * 1024 * 1024,
        max_concurrent_model_requests=capacity["maxConcurrentModelRequests"],
        model_request_body_timeout_seconds=capacity["modelRequestBodyTimeoutSeconds"],
        enable_cors_proxy=capacity["enableCorsProxy"],
        max_mcp_request_body_bytes=_positive_int(
            gateway.get("maxRequestBodyBytes", gateway.get("maxMcpRequestBodyBytes", 4 * 1024 * 1024)),
            "gateway.maxRequestBodyBytes",
        ),
        max_concurrent_mcp_requests=_positive_int(
            gateway.get("maxConcurrentMcpRequests", 16),
            "gateway.maxConcurrentMcpRequests",
        ),
        max_concurrent_mcp_streams=_positive_int(
            gateway.get("maxConcurrentMcpStreams", 16),
            "gateway.maxConcurrentMcpStreams",
        ),
        request_body_timeout_seconds=positive_timeout(
            gateway.get("requestBodyTimeoutSeconds", 30), "gateway.requestBodyTimeoutSeconds"
        ),
        connect_timeout_seconds=positive_timeout(
            gateway.get("connectTimeoutSeconds", 10), "gateway.connectTimeoutSeconds"
        ),
        upstream_timeout_seconds=positive_timeout(
            gateway.get("upstreamTimeoutSeconds", 600), "gateway.upstreamTimeoutSeconds"
        ),
        html_injection_limit_bytes=_positive_int(
            gateway.get("htmlInjectionLimitBytes", 16 * 1024 * 1024),
            "gateway.htmlInjectionLimitBytes",
        ),
    )


async def _disconnected(receive: Receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        await asyncio.sleep(0)


async def _while_connected[T](operation: Coroutine[Any, Any, T], closed: asyncio.Task[None]) -> T:
    """Keep one ASGI reader from completed upload through response delivery."""
    responding = asyncio.create_task(operation)
    handed_off = False
    try:
        done, _ = await asyncio.wait((responding, closed), return_when=asyncio.FIRST_COMPLETED)
        if responding not in done:
            closed.result()
            raise ClientDisconnect
        result = responding.result()
        if closed in done and isinstance(result, Response):
            raise ClientDisconnect
        if isinstance(result, _ProxyStreamingResponse):
            # MCP and relay hand the response to Starlette after receiving headers.
            result.listener = closed
            handed_off = True
        return result
    finally:
        if not handed_off:
            with anyio.CancelScope(shield=True):
                responding.cancel()
                closed.cancel()
                pending, _ = await asyncio.gather(responding, closed, return_exceptions=True)
                # Upstream headers may arrive in the same turn as a disconnect or cancellation.
                if isinstance(pending, _ProxyStreamingResponse):
                    await pending.aclose()


class _ProxyStreamingResponse(StreamingResponse):
    """Own the upstream and optional proxy slot for the entire ASGI response."""

    def __init__(self, content: AsyncIterator[bytes], *, upstream: httpx.Response, **kwargs: Any):
        self.upstream = upstream
        self.release_slot: Callable[[], None] | None = None
        self.listener: asyncio.Task[None] | None = None
        self._sending = False
        self._closed = False
        super().__init__(self._iterate(content), **kwargs)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            with anyio.CancelScope(shield=True):
                if self.listener is not None:
                    self.listener.cancel()
                    await asyncio.gather(self.listener, return_exceptions=True)
                await self.upstream.aclose()
        finally:
            if self.release_slot is not None:
                self.release_slot()
                self.release_slot = None

    async def _iterate(self, content: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
        try:
            async for chunk in content:
                yield chunk
        finally:
            # Direct consumers finish here. ASGI still has the final body to send.
            if not self._sending:
                await self.aclose()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        self._sending = True
        try:
            # Starlette would start another reader on ASGI 2.0 and wait for a
            # failed send on 2.4. Continue watching even an idle upstream.
            listener, self.listener = self.listener, None
            if listener is None:
                await super().__call__(scope, receive, send)
            else:
                await _while_connected(self.stream_response(send), listener)
        finally:
            # This also covers failure sending response.start, before iteration.
            await self.aclose()


async def _upload_chunks(body: BytesIO) -> AsyncIterator[bytes]:
    """Avoid an extra full-size copy in the socket buffer or the retained httpx request."""
    with body:
        body.seek(0)
        while chunk := body.read(256 * 1024):
            yield chunk


class _ProxyStream(httpx.AsyncByteStream):
    """Finish the transport close if cancellation races httpx's automatic EOF close."""

    def __init__(self, stream: httpx.AsyncByteStream):
        self.stream = stream

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self.stream.__aiter__()

    async def aclose(self) -> None:
        # httpx marks the response closed *before* awaiting the transport. A
        # second response.aclose() cannot resume an interrupted transport close.
        if sys.exception() is not None:
            # Explicit cleanup already runs under a shield. Preserve the original
            # stream exception as context if cleanup itself fails.
            await self.stream.aclose()
            return
        closing = asyncio.create_task(self.stream.aclose())
        try:
            await asyncio.shield(closing)
        except asyncio.CancelledError:
            with anyio.CancelScope(shield=True):
                await closing
            raise


@dataclass(slots=True)
class _ModelExchange:
    """One owner for admission, upload, upstream headers and the downstream stream."""

    proxy: GatewayProxy
    request: Request
    target: str

    async def _read(self, body: BytesIO, limit: int, timeout: float) -> Response | None:
        declared = self.request.headers.get("content-length")
        if declared is not None:
            try:
                if not declared.isascii() or not declared.isdecimal():
                    raise ValueError
                if int(declared) > limit:
                    return JSONResponse({"error": "request_too_large"}, status_code=413)
            except ValueError:
                return JSONResponse({"error": "invalid_content_length"}, status_code=400)
        try:
            async with asyncio.timeout(timeout):
                async for chunk in self.request.stream():
                    if body.tell() + len(chunk) > limit:
                        return JSONResponse({"error": "request_too_large"}, status_code=413)
                    body.write(chunk)
        except TimeoutError:
            return JSONResponse({"error": "request_body_timeout"}, status_code=408)
        return None

    async def _respond(self, body: BytesIO, send: Send) -> None:
        if (self.request.method == "POST" and _business_request(self.request.scope, self.proxy.settings)
                and self.proxy.model_budget(self.request) is self.proxy._model_slots):
            # Only an independently verified foreground slot can overlap the background drain.
            await self.proxy.handoff.before_generation(
                self.request, body, self.proxy.settings.max_model_request_body_bytes)
        if (self.request.method == "POST" and self.request.url.path in {"/v1/chat/completions", "/chat/completions"}
                and body.tell() <= 1024 * 1024 and "content-encoding" not in self.request.headers
                and self.request.headers.get("content-type", "").partition(";")[0].strip().lower() == "application/json"):
            limit = self.proxy.settings.max_model_request_body_bytes
            if payload := grounded_chat(body.getvalue(), limit):
                body.seek(0)
                body.write(payload)
                body.truncate()
        response = await self.proxy._forward(self.request, self.target, body=body, inject_html=True)
        if isinstance(response, _ProxyStreamingResponse):
            # The same listener watches headers and the stream, even on ASGI 2.4
            # where StreamingResponse normally waits for the next failing send.
            try:
                await response.stream_response(send)
            finally:
                await response.aclose()
        else:
            await response(self.request.scope, self.request.receive, send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        slots = self.proxy.model_budget(self.request)
        if slots.locked():
            busy = JSONResponse({"error": "model_concurrency_limit"}, status_code=429,
                                headers={"Retry-After": "1"})
            await busy(scope, receive, send)
            return
        settings = self.proxy.settings
        async with slots:
            with BytesIO() as body:
                if slots is self.proxy._model_slots:
                    error = await self._read(body, settings.max_model_request_body_bytes,
                                             settings.model_request_body_timeout_seconds)
                else:
                    error = await self._read(body, settings.max_mcp_request_body_bytes,
                                             settings.request_body_timeout_seconds)
                if error:
                    await error(scope, receive, send)
                    return
                # Start the listener only after consuming the entire ASGI request.
                await _while_connected(self._respond(body, send), asyncio.create_task(_disconnected(receive)))


class GatewayProxy:
    def __init__(self, settings: GatewaySettings, llama_url: str, mcp_urls: dict[str, str], *,
                 dynamic: bool = False):
        self.settings = settings
        self.handoff = InferenceHandoff()
        self.llama_url = _validate_upstream_url(llama_url, "llama-url", allow_path=False)
        if not dynamic and (not isinstance(mcp_urls, dict) or set(mcp_urls) != {s.id for s in settings.servers_by_route.values()}):
            raise ValueError("mcpUrls must contain one upstream for each managed MCP service")
        self.upstream_by_route = self.validate_upstreams(mcp_urls)
        self.usage_db: Path | None = None
        self.writes: Writes | None = None
        self.chat_assets: ChatAssets | None = None
        self.registry: RouteRegistry | None = None
        self.bindings = StreamBindings()
        self.client: httpx.AsyncClient | None = None
        self.relay_client: httpx.AsyncClient | None = None
        self.mcp_clients: dict[str, httpx.AsyncClient] = {}
        self._mcp_slots = asyncio.Semaphore(settings.max_concurrent_mcp_requests)
        self._mcp_stream_slots = asyncio.Semaphore(settings.max_concurrent_mcp_streams)
        # Closing a session must remain possible while its receive stream or
        # tool calls occupy their respective budgets. Keep this path bounded.
        self._mcp_delete_slots = asyncio.Semaphore(MCP_DELETE_CONCURRENCY)
        # Leave room to interrupt and resume a generation even at full load.
        self._model_slots = asyncio.BoundedSemaphore(settings.max_concurrent_model_requests)
        self._control_slots = asyncio.BoundedSemaphore(4)
        self._resume_slots = asyncio.BoundedSemaphore(8)
        self._read_slots = asyncio.BoundedSemaphore(16)
        # Match the public relay's transport pool before buffering any request body.
        self._relay_slots = asyncio.BoundedSemaphore(24)

    def validate_upstreams(self, urls: dict) -> dict[str, str]:
        if not isinstance(urls, dict) or not set(urls) <= {s.id for s in self.settings.servers_by_route.values()}:
            raise ValueError("Invalid MCP upstream service IDs")
        return {route: _validate_upstream_url(urls[server.id], "mcp-url", allow_path=True)
                for route, server in self.settings.servers_by_route.items() if server.id in urls}

    def render_index(self, content: bytes, charset: str = "utf-8") -> bytes:
        return inject_bootstrap(content, self.settings, charset, active_routes=self.upstream_by_route,
                                database_readers=self.registry.database_readers if self.registry else None)

    async def health(self, _: Request) -> JSONResponse:
        material_status = await self.materials.status()
        return JSONResponse(
            {
                "status": "ok",
                "materialsStatus": material_status,
                "llamaUrl": self.llama_url,
                "mcpRoutes": list(self.upstream_by_route),
                "bootstrapVersion": self.settings.bootstrap_version,
                "serverVersion": __version__,
            }
        )

    async def service_worker(self, _: Request) -> Response:
        return Response(
            SERVICE_WORKER_SCRIPT,
            media_type="application/javascript",
            headers={
                "Cache-Control": "no-store, max-age=0",
                "Service-Worker-Allowed": "/",
                "X-Content-Type-Options": "nosniff",
            },
        )

    async def mcp(self, request: Request) -> Response:
        if request.method not in {"GET", "POST", "DELETE"}:
            return JSONResponse({"error": "method_not_allowed"}, status_code=405)
        origin = request.headers.get("origin")
        if origin and self.settings.allowed_origins and origin not in self.settings.allowed_origins:
            return JSONResponse({"error": "origin_not_allowed"}, status_code=403)

        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > self.settings.max_mcp_request_body_bytes:
                    return JSONResponse({"error": "request_too_large"}, status_code=413)
            except ValueError:
                return JSONResponse({"error": "invalid_content_length"}, status_code=400)
        slots = (
            self._mcp_stream_slots if request.method == "GET"
            else self._mcp_delete_slots if request.method == "DELETE"
            else self._mcp_slots
        )

        async def forward(body: bytes) -> Response:
            upstream = self.upstream_by_route.get(request.url.path)
            if upstream is None:
                return JSONResponse({"error": "mcp_service_unavailable"}, status_code=503)
            return await self._forward(request, upstream, body=body, inject_html=False)

        return await self._limited_proxy(request, slots, "mcp_concurrency_limit", forward)

    async def _limited_proxy(
        self, request: Request, slots: asyncio.Semaphore, busy: str,
        forward: Callable[[bytes], Coroutine[Any, Any, Response]],
    ) -> Response:
        if slots.locked():
            return JSONResponse({"error": busy}, status_code=429, headers={"Retry-After": "1"})
        await slots.acquire()
        release_slot = True
        try:
            body = bytearray()
            try:
                async with asyncio.timeout(self.settings.request_body_timeout_seconds):
                    async for chunk in request.stream():
                        if len(body) + len(chunk) > self.settings.max_mcp_request_body_bytes:
                            return JSONResponse({"error": "request_too_large"}, status_code=413)
                        body.extend(chunk)
            except TimeoutError:
                return JSONResponse({"error": "request_body_timeout"}, status_code=408)
            response = await _while_connected(forward(bytes(body)), asyncio.create_task(_disconnected(request.receive)))
            if isinstance(response, _ProxyStreamingResponse):
                response.release_slot = slots.release
                release_slot = False
            return response
        finally:
            if release_slot:
                slots.release()

    def model_budget(self, request: Request) -> asyncio.BoundedSemaphore:
        path = request.scope["path"]
        if request.method == "POST" and path in {"/v1/chat/completions/control", "/v1/streams/lookup"}:
            return self._control_slots
        if resumes_generation(request.scope):
            return self._resume_slots
        if request.method in {"GET", "HEAD", "OPTIONS"}:
            return self._read_slots
        return self._model_slots

    async def llama(self, request: Request) -> ASGIApp:
        path = request.scope["path"]
        if (path.startswith("//") or "\\" in path or
                posixpath.normpath(path).rstrip("/") != path.rstrip("/")):
            return JSONResponse({"error": "invalid_path"}, status_code=400)
        if path.rstrip("/") == "/metrics":
            return JSONResponse({"error": "not_found"}, status_code=404)
        if path.rstrip("/") == "/cors-proxy":
            return await self.relay(request)
        if self.chat_assets is not None:
            served = await self.chat_assets.response(request, self.render_index)
            if served is not None:
                return served
        # Preserve escaped delimiters in the path when constructing the upstream URL.
        target = self.llama_url + quote(path, safe="/:@!$&'()*+,;=-._~")
        return _ModelExchange(self, request, target)

    async def relay(self, request: Request) -> Response:
        """Implement the optional llama UI relay with a destination check on every redirect."""
        if not self.settings.enable_cors_proxy:
            return JSONResponse({"error": "proxy_disabled"}, status_code=403)
        if request.method not in {"GET", "POST"}:
            return JSONResponse({"error": "method_not_allowed"}, status_code=405)
        targets = request.query_params.getlist("url")
        if len(targets) != 1 or self.relay_client is None:
            return JSONResponse({"error": "invalid_target"}, status_code=400)
        return await self._limited_proxy(request, self._relay_slots, "proxy_concurrency_limit",
                                         lambda body: self._relay(request, targets[0], body))

    async def _relay(self, request: Request, target: str, body: bytes) -> Response:
        prefix = "x-llama-server-proxy-header-"
        headers = {name[len(prefix):]: value for name, value in request.headers.items()
                   if name.startswith(prefix) and len(name) > len(prefix)}
        for name in HOP_BY_HOP_HEADERS | {"host", "content-length", TASK_HEADER, TURN_HEADER, "accept-encoding",
                                          "x-vastarmor-live-key", "x-archive-source"}:
            headers.pop(name, None)
        remote_cookies = _safe_cookies([headers.pop("cookie", "")])
        if remote_cookies:
            headers["cookie"] = remote_cookies
        if "content-type" in request.headers:
            headers.setdefault("content-type", request.headers["content-type"])
        try:
            outgoing = self.relay_client.build_request(request.method, checked_public_url(target),
                                                       headers=headers, content=body)
            for _ in range(10):
                url = checked_public_url(str(outgoing.url))
                remote = await self.relay_client.send(outgoing, stream=True, follow_redirects=False)
                if not remote.is_closed:
                    remote.stream = _ProxyStream(remote.stream)
                if remote.next_request is None:
                    # Only the remote tool protocol and representation metadata
                    # belong on this origin. Never apply remote origin-wide policies.
                    response_headers = {key: value for key, value in remote.headers.items() if key in {
                        "content-type", "cache-control", "mcp-session-id", "mcp-protocol-version", "retry-after",
                    }}
                    response_headers["content-security-policy"] = "sandbox; default-src 'none'"
                    response_headers["x-content-type-options"] = "nosniff"
                    response_headers["service-worker-allowed"] = "/cors-proxy/"
                    return _ProxyStreamingResponse(remote.aiter_bytes(), upstream=remote,
                                                   status_code=remote.status_code, headers=response_headers)
                redirect = remote.next_request
                await remote.aclose()
                if (redirect.url.scheme, redirect.url.netloc) != (url.scheme, url.netloc):
                    # Unrecognized API-key headers and POST bodies may also hold
                    # secrets. Cross-origin redirects may carry only a public GET.
                    if redirect.method != "GET" or (url.scheme == "https" and redirect.url.scheme != "https"):
                        return JSONResponse({"error": "target_not_allowed"}, status_code=403)
                    redirect = self.relay_client.build_request("GET", redirect.url, headers={
                        key: value for key, value in redirect.headers.items() if key in {"accept", "accept-language"}
                    })
                outgoing = redirect
        except WebError:
            return JSONResponse({"error": "target_not_allowed"}, status_code=403)
        except (ValueError, httpx.HTTPError, httpx.InvalidURL, httpcore.NetworkError,
                httpcore.ProtocolError, httpcore.TimeoutException, OSError):
            return JSONResponse({"error": "proxy_request_failed"}, status_code=502)
        return JSONResponse({"error": "too_many_redirects"}, status_code=502)

    async def _forward(
        self,
        request: Request,
        target: str,
        *,
        body: bytes | BytesIO,
        inject_html: bool,
    ) -> Response:
        request_id = getattr(request.state, "requestId", None)
        client = self.client if inject_html else self.mcp_clients.get(request.method)
        if client is None:
            return JSONResponse({"error": "gateway_not_ready"}, status_code=503)
        if request.url.query:
            target = target + ("&" if "?" in target else "?") + request.url.query
        headers = _request_headers(request, accept_gzip=inject_html)
        task_token = None
        if inject_html and self.usage_db:
            token = request.headers.get(TASK_HEADER)
            if not self.bindings.valid_turn(request):
                return JSONResponse({"error": "invalid_turn"}, status_code=400)
            if token is not None:
                from .taskflow import generation_allowed
                try:
                    if (len(request.headers.getlist(TASK_HEADER)) != 1 or self.writes is None
                            or not await asyncio.to_thread(generation_allowed, self.usage_db, token, self.writes)):
                        return JSONResponse({"error": "task_inactive"}, status_code=409)
                except (sqlite3.Error, OSError):
                    return JSONResponse({"error": "telemetry_unavailable"}, status_code=503)
            task_token = self.bindings.token_for(request)
            if token is not None and request.url.path == "/v1/stream" and not task_token:
                if self.bindings.pending(request, token):
                    return JSONResponse({"error": "stream_pending"}, status_code=425)
                return JSONResponse({"error": "task_inactive"}, status_code=409)
        content: bytes | AsyncIterator[bytes]
        if isinstance(body, BytesIO) and body.tell():
            headers["content-length"] = str(body.tell())
            content = _upload_chunks(body)
        else:
            content = body if isinstance(body, bytes) else b""
        upstream_request = client.build_request(request.method, target, headers=headers, content=content)
        if not inject_html and self.registry is not None:
            upstream_request.extensions["trace"] = self.registry.connection_trace(request.url.path)
        upstream = None
        try:
            upstream = await client.send(upstream_request, stream=True)
        except httpx.HTTPError as exc:
            _log_event(
                "upstream_error", level=logging.ERROR, exc_info=exc,
                requestId=request_id,
                upstream="llama" if inject_html else "mcp", stage="headers",
                route=_request_label(request.url.path, self.settings), errorType=type(exc).__name__,
                errorCode="upstream_headers_failed", errorMessage=str(exc),
            )
            _mark_exception_logged(exc, request.scope)
            return JSONResponse(
                {"error": "upstream_unavailable"},
                status_code=502,
            )
        finally:
            if upstream is None and task_token and request.method == "POST":
                self.bindings.discard_pending(request, task_token)

        try:
            if not upstream.is_closed:
                upstream.stream = _ProxyStream(upstream.stream)
            return await self._response(request, upstream, inject_html, task_token)
        except BaseException:
            # Response construction can fail before the streaming response takes ownership.
            with anyio.CancelScope(shield=True):
                await upstream.aclose()
            raise
        finally:
            if task_token and request.method == "POST":
                self.bindings.discard_pending(request, task_token)

    async def _response(self, request: Request, upstream: httpx.Response, inject_html: bool,
                        task_token: str | None) -> Response:
        request_id = getattr(request.state, "requestId", None)
        content_type = upstream.headers.get("content-type", "").lower()
        if inject_html and content_type.startswith("text/html") and request.method != "HEAD":
            try:
                content = await _read_limited(upstream, self.settings.html_injection_limit_bytes)
            except httpx.HTTPError as exc:
                _log_event(
                    "upstream_error", level=logging.ERROR, exc_info=exc, upstream="llama", stage="html_body",
                    requestId=request_id,
                    errorType=type(exc).__name__, errorCode="upstream_html_read_failed", errorMessage=str(exc),
                )
                _mark_exception_logged(exc, request.scope)
                return JSONResponse({"error": "upstream_unavailable"}, status_code=502)
            finally:
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
            if content is None:
                _log_event("html_size_limit", level=logging.WARNING, requestId=request_id,
                           stage="html_body", errorCode="html_size_limit")
                return JSONResponse({"error": "llama_ui_html_too_large"}, status_code=502)
            charset = _content_charset(content_type)
            try:
                injected = self.render_index(content, charset)
            except (LookupError, UnicodeError) as exc:
                _log_event("html_encoding_error", level=logging.ERROR, exc_info=exc, requestId=request_id,
                           stage="html_injection", errorCode="html_encoding_invalid", errorType=type(exc).__name__,
                           errorMessage=str(exc))
                _mark_exception_logged(exc, request.scope)
                return JSONResponse({"error": "llama_ui_encoding_invalid"}, status_code=502)
            response_headers = _response_headers(upstream, modified=True)
            # The injected document depends on deployment configuration, so its
            # encoding, validators and cache policy belong to this gateway.
            response_headers["content-type"] = "text/html; charset=utf-8"
            response_headers["cache-control"] = "no-store, max-age=0"
            response_headers["pragma"] = "no-cache"
            response_headers["expires"] = "0"
            _rewrite_location(response_headers, request, self.llama_url, self.upstream_by_route)
            return _with_cookies(Response(
                injected,
                status_code=upstream.status_code,
                headers=response_headers,
                media_type=None,
            ), upstream)

        response_headers = _response_headers(upstream, modified=False)
        content_encoding = upstream.headers.get("content-encoding", "")
        proof = None
        if task_token and upstream.is_success:
            if content_type.startswith("text/event-stream"):
                proof = GenerationProof(sse=True)
                self.bindings.accepted(request, task_token)
                if request.method == "GET" and TURN_HEADER in request.headers:
                    if self.bindings.token_for(request) != task_token:
                        await upstream.aclose()
                        return JSONResponse({"error": "task_inactive"}, status_code=409)
                    response_headers[TURN_HEADER] = request.headers[TURN_HEADER]
            elif content_type.startswith("application/json"):
                proof = GenerationProof(sse=False)
        decode_stream = bool(content_encoding) and not all(
            _accepts_encoding(request.headers.get("accept-encoding", ""), item.strip())
            for item in content_encoding.split(",")
        )
        if proof is not None:
            decode_stream = True
        if content_encoding:
            vary = response_headers.get("vary", "")
            if "accept-encoding" not in {item.strip().casefold() for item in vary.split(",")}:
                response_headers["vary"] = ", ".join(filter(None, (vary, "Accept-Encoding")))
        if upstream.is_stream_consumed or decode_stream:
            # Mock/custom transports may return an already decoded response.
            # Identity-only clients also need decoded bytes even when llama.cpp
            # only has a gzip representation. Drop its representation metadata.
            response_headers.pop("content-encoding", None)
            response_headers.pop("content-length", None)
            if content_encoding:
                for header in ("etag", "content-md5", "digest", "content-range", "accept-ranges"):
                    response_headers.pop(header, None)
        _rewrite_location(response_headers, request, self.llama_url, self.upstream_by_route)

        observed = False
        confirmed = False
        final_seen = False
        retry_on_close = False

        async def persist_evidence() -> None:
            nonlocal observed, confirmed, retry_on_close
            from .taskflow import record_generation
            try:
                identifier = await asyncio.to_thread(
                    record_generation, self.usage_db, task_token, final=final_seen, writes=self.writes)
                if identifier:
                    request.scope.setdefault("state", {})["generationTask"] = identifier
            except (OSError, RuntimeError, ValueError, sqlite3.Error):
                retry_on_close = True
                LOGGER.warning("Failed to record WebUI generation")
                return
            observed = True
            confirmed = final_seen
            retry_on_close = False

        async def collect_evidence(chunk: bytes | None) -> None:
            nonlocal final_seen
            if confirmed:
                return
            final = proof.complete() if chunk is None else proof.feed(chunk)
            if final:
                final_seen = True
            if proof.observed and not retry_on_close and (final_seen or not observed):
                await persist_evidence()

        async def stream() -> AsyncIterator[bytes]:
            try:
                if upstream.is_stream_consumed:
                    if proof is not None:
                        await collect_evidence(upstream.content)
                        await collect_evidence(None)
                    yield upstream.content
                else:
                    chunks = upstream.aiter_bytes() if decode_stream else upstream.aiter_raw()
                    async for chunk in chunks:
                        if proof is not None and not confirmed:
                            await collect_evidence(chunk)
                        yield chunk
                    if proof is not None and not confirmed:
                        await collect_evidence(None)
            except httpx.HTTPError as exc:
                _log_event(
                    "upstream_stream_error", level=logging.ERROR, exc_info=exc,
                    requestId=request_id,
                    upstream="llama" if inject_html else "mcp",
                    route=_request_label(request.url.path, self.settings),
                    stage="response_stream", errorCode="upstream_stream_failed", errorType=type(exc).__name__,
                    errorMessage=str(exc),
                )
                _mark_exception_logged(exc, request.scope)
                raise
            finally:
                if retry_on_close:
                    # Preserve the strongest evidence from this turn. Never retry per token.
                    with anyio.CancelScope(shield=True):
                        await persist_evidence()
                    if retry_on_close:
                        request.scope.setdefault("state", {})["persistenceFailed"] = True
        return _with_cookies(_ProxyStreamingResponse(
            stream(),
            upstream=upstream,
            status_code=upstream.status_code,
            headers=response_headers,
            media_type=None,
        ), upstream)


def create_gateway_app(raw_config: dict[str, Any], llama_url: str, mcp_urls: dict[str, str], *,
                       live_key: str | None = None) -> Starlette:
    settings = parse_gateway_settings(raw_config)
    dynamic = "routeFile" in raw_config
    proxy = GatewayProxy(settings, llama_url, mcp_urls, dynamic=dynamic)
    registry = None
    if dynamic:
        registry = RouteRegistry(Path(raw_config["routeFile"]), Path(raw_config["routeAckFile"]),
                                 proxy.upstream_by_route, proxy.validate_upstreams,
                                 managed=raw_config["managedMcpServers"])
        proxy.registry = registry
    proxy.materials = MaterialsHealth(registry, proxy.upstream_by_route, raw_config["managedMcpServers"])
    directory = Path(raw_config["routeFile"]).parent if dynamic else None
    writes = Writes(directory.name if directory and raw_config.get("usageDb") else "")
    proxy.writes = writes
    webui_endpoints = []
    recent = None
    if raw_config.get("usageDb"):
        from .session_archive import archive_routes
        from .taskflow import activate_run, task_routes
        from .ui_assets import chat_ui_dir
        proxy.usage_db = Path(raw_config["usageDb"])
        if writes.run_id:
            try:
                interrupted = activate_run(proxy.usage_db, writes.run_id)
                if interrupted:
                    _log_event("interrupted_tasks_recovered", runId=writes.run_id, count=interrupted)
            except sqlite3.Error as exc:
                raise RuntimeError("未能核验聊天任务归属，已保留原记录") from exc
        webui_endpoints.extend(task_routes(proxy.usage_db, settings.allowed_origins, writes=writes))
        webui_endpoints.extend(archive_routes(proxy.usage_db.with_name("sessions.sqlite3"),
                                               settings.allowed_origins))
        if live_key:
            from .session_live_routes import gateway_live_routes

            recent = deque(maxlen=RECENT_LIMIT)
            webui_endpoints.extend(gateway_live_routes(proxy.usage_db.with_name("sessions.sqlite3"),
                                                       settings.allowed_origins, live_key,
                                                       run_id=writes.run_id, recent=recent))
        folder = chat_ui_dir()
        if (folder / "index.html").is_file():
            proxy.chat_assets = ChatAssets(folder)
        elif getattr(sys, "frozen", False):
            raise ValueError("Packaged WebUI is missing")

    @asynccontextmanager
    async def lifespan(application: Starlette) -> AsyncIterator[None]:
        timeout = httpx.Timeout(
            connect=settings.connect_timeout_seconds,
            read=settings.upstream_timeout_seconds,
            write=settings.upstream_timeout_seconds,
            pool=settings.connect_timeout_seconds,
        )
        clients = AsyncExitStack()
        # A reverse proxy forwards the incoming Cookie header. Its pooled clients
        # must never remember cookies from one browser or service for another.
        cookies = CookieJar(policy=DefaultCookiePolicy(allowed_domains=[]))
        try:
            proxy.client = await clients.enter_async_context(httpx.AsyncClient(
                timeout=timeout, follow_redirects=False, trust_env=False, cookies=cookies,
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
            ))
            # Separate bounded pools keep long-lived GET or llama responses from
            # consuming connections needed for MCP calls and session deletion.
            for method, limit in (
                ("GET", settings.max_concurrent_mcp_streams),
                ("POST", settings.max_concurrent_mcp_requests),
                ("DELETE", MCP_DELETE_CONCURRENCY),
            ):
                proxy.mcp_clients[method] = await clients.enter_async_context(httpx.AsyncClient(
                    timeout=timeout, follow_redirects=False, trust_env=False, cookies=cookies,
                    limits=httpx.Limits(max_connections=limit, max_keepalive_connections=min(limit, 20)),
                ))
            if settings.enable_cors_proxy:
                proxy.relay_client = await clients.enter_async_context(httpx.AsyncClient(
                    transport=PublicRelayTransport(), timeout=timeout, trust_env=False, cookies=cookies,
                ))
            if registry is not None:
                await clients.enter_async_context(registry.watching())
            clients.push_async_callback(proxy.materials.close)
            if live_key and proxy.usage_db is not None:
                from .session_live_routes import live_reservation_cleanup

                await clients.enter_async_context(live_reservation_cleanup(proxy.usage_db.with_name("sessions.sqlite3")))
            yield
        finally:
            proxy.client = None
            proxy.relay_client = None
            proxy.mcp_clients.clear()
            with anyio.CancelScope(shield=True):
                await clients.aclose()
            application.state.shutdown_complete = True

    async def unknown_managed_route(_: Request) -> JSONResponse:
        return JSONResponse({"error": "not_found"}, status_code=404)

    async def invalid_mcp_method(_: Request) -> JSONResponse:
        return JSONResponse(
            {"error": "method_not_allowed"},
            status_code=405,
            headers={"Allow": "GET, POST, DELETE"},
        )

    routes = [
        Route("/sw.js", proxy.service_worker, methods=["GET"]),
        *webui_endpoints,
        Route(settings.health_path, proxy.health, methods=["GET"]),
    ]
    for route in settings.servers_by_route:
        routes.append(Route(route, proxy.mcp, methods=["GET", "POST", "DELETE"]))
        routes.append(Route(route, invalid_mcp_method, methods=["PUT", "PATCH", "OPTIONS"]))
    methods = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
    routes.extend([
        Route("/vastarmorai/{path:path}", unknown_managed_route, methods=methods),
        Route("/vastarmorai-mcp-{path:path}", unknown_managed_route, methods=methods),
        Route("/{path:path}", proxy.llama, methods=methods),
    ])
    app = Starlette(routes=routes, lifespan=lifespan)
    if registry is not None:
        app.add_middleware(LeasedRoutes, registry=registry, managed=frozenset(settings.servers_by_route))
    app.state.writes = writes
    app.state.shutdown_complete = False
    app.state.directory = directory

    def cancellable(scope: Scope) -> bool:
        # Cancel proxy traffic including prefill and resumed GETs. Archive and task
        # endpoints need to finish their database transactions before we close.
        path = scope["path"]
        return path in settings.servers_by_route or not path.startswith("/vastarmorai/")

    app.add_middleware(WriteGate, writes=writes, stream=cancellable)
    app.add_middleware(RequestSummaryMiddleware, settings=settings, writes=writes, recent=recent)
    app.state.settings = settings
    app.state.proxy = proxy
    return app


def bootstrap_script(settings: GatewaySettings, active_routes=None, *, database_readers=None) -> str:
    managed = []
    knowledge = "get_knowledge_info"
    for server in settings.servers_by_route.values():
        enabled = active_routes is None or server.route in active_routes
        item = {"id": server.id, "displayName": server.display_name, "url": server.route,
                "tools": server.tools, "enabled": enabled}
        if database_readers is not None:
            if not enabled or server.id not in database_readers:
                item["tools"] = tuple(tool for tool in server.tools if tool != knowledge)
            elif knowledge not in server.tools:
                # A capability added by a live edit is not an automatic permission grant.
                item["tools"] = (*server.tools, knowledge)
                item["defaultTools"] = server.tools
        item["preview"] = enabled and knowledge in item["tools"]
        managed.append(item)
    encoded = json.dumps(managed, ensure_ascii=False, separators=(",", ":"))
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return """<script id="vastarmorai-bootstrap">
;(() => {
  const configKey = 'LlamaUi.config'
  const ownersKey = 'vastarmorai.v3.managedServerIds'
  const processedKey = 'vastarmorai.v3.preauthorizedTools'
  const allowedKey = 'LlamaUi.alwaysAllowedTools'
  const readKeys = key => {
    const raw = localStorage.getItem(key)
    const values = raw === null ? [] : JSON.parse(raw)
    if (!Array.isArray(values) || !values.every(value => typeof value === 'string')) {
      throw new Error(key + ' is not a string array')
    }
    return values
  }
  try {
    const rawConfig = localStorage.getItem(configKey)
    const config = rawConfig === null ? {} : JSON.parse(rawConfig)
    if (!config || typeof config !== 'object' || Array.isArray(config)) throw new Error('Invalid UI settings')
    let servers = config.mcpServers ?? []
    if (servers === '') servers = []
    if (typeof servers === 'string') servers = JSON.parse(servers)
    if (!Array.isArray(servers)) throw new Error('mcpServers is not an array')

    const desired = __SERVERS__
    window.__vastarmoraiMaterials = desired
      .filter(server => server.preview)
      .map(({id, url}) => ({id, url: window.location.origin + url}))
    const ids = desired.map(server => server.id)
    const previous = readKeys(ownersKey)
    const owned = new Set([...previous, ...ids])
    const next = servers.filter(server => !owned.has(server?.id))
    for (const {id, displayName, url, enabled} of desired) {
      next.push({...servers.find(server => server?.id === id),
        id, displayName, url: window.location.origin + url, enabled, useProxy: false})
    }
    // Record additions before touching cards, and retire removed IDs only
    // after their cards are gone. Both operations can be retried on refresh.
    if (owned.size !== previous.length) localStorage.setItem(ownersKey, JSON.stringify([...owned]))
    config.mcpServers = JSON.stringify(next)
    const updated = JSON.stringify(config)
    if (rawConfig !== updated) localStorage.setItem(configKey, updated)
    if (owned.size !== ids.length) localStorage.setItem(ownersKey, JSON.stringify(ids))

    const processed = new Set(readKeys(processedKey))
    const keys = desired.flatMap(server =>
      (server.defaultTools ?? server.tools).map(tool => 'mcp-' + server.id + ':' + tool))
    const pending = keys.filter(key => !processed.has(key))
    if (!pending.length) return
    const allowed = new Set(readKeys(allowedKey))
    for (const key of pending) {
      processed.add(key)
      allowed.add(key)
    }
    // A partial write must never reinstate a revoked permission on refresh.
    localStorage.setItem(processedKey, JSON.stringify([...processed]))
    localStorage.setItem(allowedKey, JSON.stringify([...allowed]))
  } catch (error) {
    console.warn('[vastarmorai] Unable to update llama-ui MCP settings', error)
  }
})()
</script>""".replace("__SERVERS__", encoded)


def inject_bootstrap(content: bytes, settings: GatewaySettings, charset: str = "utf-8", *,
                     active_routes=None, database_readers=None) -> bytes:
    text = content.decode(charset, errors="replace")
    if 'id="vastarmorai-bootstrap"' in text or "id='vastarmorai-bootstrap'" in text:
        return text.encode("utf-8")
    script = bootstrap_script(settings, active_routes, database_readers=database_readers)
    lowered = text.casefold()
    position = lowered.find("</head>")
    if position >= 0:
        text = text[:position] + script + "\n" + text[position:]
    else:
        text = script + "\n" + text
    return text.encode("utf-8")


async def _read_limited(response: httpx.Response, limit: int) -> bytes | None:
    content = bytearray()
    async for chunk in response.aiter_bytes():
        content.extend(chunk)
        if len(content) > limit:
            return None
    return bytes(content)


def _request_headers(request: Request, *, accept_gzip: bool = True) -> dict[str, str]:
    excluded = HOP_BY_HOP_HEADERS | {
        "host", "content-length", "accept-encoding", "x-request-id", TASK_HEADER, "x-archive-source", "cookie",
        "x-vastarmor-live-key", TURN_HEADER,
    }
    if accept_gzip and request.url.path in {"/", "/index.html"}:
        excluded |= {"if-none-match", "if-modified-since", "if-range", "range"}
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in excluded
    }
    cookies = _safe_cookies(request.headers.getlist("cookie"))
    if cookies:
        headers["cookie"] = cookies
    # Current llama.cpp embeds gzip-only UI assets. httpx decodes HTML while
    # non-HTML responses retain compressed bytes through aiter_raw().
    headers["accept-encoding"] = "gzip" if accept_gzip else "identity"
    request_id = getattr(request.state, "requestId", None)
    if request_id is not None:
        headers["x-request-id"] = request_id
    return headers


def _safe_cookies(values: list[str]) -> str:
    return "; ".join(part.strip() for header in values for part in header.split(";")
                     if part.strip() and not _is_admin_cookie(part))


def _is_admin_cookie(cookie: str) -> bool:
    name = cookie.partition("=")[0].strip().lower()
    return name == ADMIN_COOKIE or name.startswith(ADMIN_COOKIE + "_")


def _response_headers(response: httpx.Response, *, modified: bool) -> dict[str, str]:
    excluded = HOP_BY_HOP_HEADERS | {"set-cookie", "x-vastarmor-live-key", TURN_HEADER}
    if modified:
        excluded.update(
            {
                "cache-control",
                "content-length",
                "content-encoding",
                "etag",
                "expires",
                "last-modified",
                "pragma",
                "content-md5",
                "digest",
                "content-range",
                "accept-ranges",
            }
        )
    return {key: value for key, value in response.headers.items() if key.lower() not in excluded}


def _with_cookies(response: Response, upstream: httpx.Response) -> Response:
    for value in upstream.headers.get_list("set-cookie"):
        if not _is_admin_cookie(value):
            response.headers.append("set-cookie", value)
    return response


def _accepts_encoding(value: str, encoding: str) -> bool:
    accepted: dict[str, float] = {}
    for item in value.split(","):
        name, *parameters = item.strip().casefold().split(";")
        quality = 1.0
        for parameter in parameters:
            key, separator, weight = parameter.strip().partition("=")
            if key == "q" and separator:
                try:
                    quality = float(weight)
                except ValueError:
                    quality = 0.0
        accepted[name] = quality
    return accepted.get(encoding.casefold(), accepted.get("*", 0.0)) > 0


def _rewrite_location(
    headers: dict[str, str],
    request: Request,
    llama_url: str,
    upstream_by_route: dict[str, str],
) -> None:
    location = headers.get("location")
    if not location:
        return
    public_origin = str(request.base_url).rstrip("/")
    for route, url in upstream_by_route.items():
        if location == url or location.startswith((url + "/", url + "?")):
            headers["location"] = public_origin + route + location[len(url):]
            return
    if location == llama_url or location.startswith((llama_url + "/", llama_url + "?")):
        headers["location"] = public_origin + location[len(llama_url):]



def _content_charset(content_type: str) -> str:
    for item in content_type.split(";")[1:]:
        key, separator, value = item.strip().partition("=")
        if separator and key.casefold() == "charset":
            return value.strip('"\'')
    return "utf-8"


def _route(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("gateway route values must be non-empty strings")
    route = "/" + value.strip().strip("/")
    if "?" in route or "#" in route:
        raise ValueError("gateway routes must not contain a query or fragment")
    return route


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _bootstrap_version(value: Any) -> str:
    version = _nonempty_string(value, "gateway.bootstrapVersion")
    if len(version) > 128:
        raise ValueError("gateway.bootstrapVersion must not exceed 128 characters")
    if any(ord(character) < 32 or ord(character) == 127 for character in version):
        raise ValueError("gateway.bootstrapVersion must not contain control characters")
    return version


def _validate_upstream_url(value: str, name: str, *, allow_path: bool) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a URL")
    parsed = urlsplit(value)
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or not parsed.port:
        raise ValueError(f"{name} must use a loopback host and explicit port")
    if parsed.scheme not in {"http", "https"} or parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{name} must be an HTTP URL without credentials")
    if parsed.query or parsed.fragment:
        raise ValueError(f"{name} must not include a query or fragment")
    if not allow_path and parsed.path not in {"", "/"}:
        raise ValueError(f"{name} must not include a path")
    return value.rstrip("/")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the vastarmorai same-origin llama-ui gateway")
    parser.add_argument("--config", required=True, help="Path to the running gateway configuration with managed upstreams")
    parser.add_argument("--llama-url", required=True, help="Internal llama-server base URL")
    return parser


def read_gateway_config(path: str | Path, *, managed: bool = False) -> dict[str, Any]:
    """Only an enrolled instance may supply writable database and routing paths."""
    config = checked_path(Path(path).expanduser().absolute())
    raw = None if managed else read_json(config)
    if raw is not None and not {"usageDb", "routeFile", "routeAckFile"}.intersection(raw):
        return raw
    directory = state.require_run_directory(config.parent)
    if state.io_directory(config) != directory / "gateway.json":
        raise ValueError(f"Invalid gateway configuration path: {config}")
    if raw is None:
        raw = read_json(config)
    data = state.checked_data_directory(state.io_directory(paths().data) / directory.parent.name)
    expected = {
        "usageDb": data / "analytics.sqlite3",
        "routeFile": directory / "mcp-routes.json",
        "routeAckFile": directory / "mcp-routes.ack.json",
    }
    for field, target in expected.items():
        if raw.get(field) != str(checked_path(target)):
            raise ValueError(f"Invalid gateway path for {field}")
    return raw


def running_gateway(raw: dict[str, Any], llama_url: str) -> Starlette:
    """Consume the supervisor's per-run credential only at a process entry point."""
    return create_gateway_app(raw, llama_url, raw.get("mcpUrls"),
                              live_key=os.environ.pop("VASTARMORAI_SESSION_LIVE_KEY", None))


def serve_gateway(app: Starlette, **options: Any) -> None:
    """Windows TerminateProcess cannot flush streaming requests. Cooperate before exit."""
    directory = getattr(app.state, "directory", None)
    if directory is None:
        uvicorn.run(app, **options)
        return
    server = uvicorn.Server(uvicorn.Config(app, timeout_graceful_shutdown=3, **options))
    finished = threading.Event()
    preparation = Preparation(directory, app.state.writes, directory / "gateway.ready")
    committed = None
    path_error = None

    def watch() -> None:
        nonlocal committed, path_error
        while not finished.wait(0.2):
            try:
                if state.read_json(directory / "gateway.quit") == {"runId": directory.name}:
                    try:
                        interrupted = preparation.writes.finish_stop()
                        committed = {"runId": directory.name, "interruptedTasks": interrupted}
                    except (RuntimeError, OSError, ValueError) as exc:
                        path_error = exc
                    server.should_exit = True
                    return
                command = preparation.approved
                if not command or state.read_json(directory / "gateway.stop") != command:
                    preparation.poll()
                    continue
                # The supervisor owns this decision even if its maintenance helper exited.
                # A reopened gate may have admitted a stream since the original approval.
                failed = directory / "gateway.failed"
                if state.read_json(failed) == command:
                    preparation.approved = None
                    preparation.writes.resume()
                    continue
                try:
                    if not preparation.writes.drain():
                        continue
                    ready = True
                except RuntimeError:
                    ready = False
                with state.LauncherLock(directory.parent, timeout=1):
                    if state.read_json(failed) == command:
                        continue
                    if not ready:
                        state.write_json(failed, command)
                        continue
                    state.write_json(directory / "gateway.accepted", command)
                    committed = command
                    server.should_exit = True
                    return
            except (OSError, RuntimeError, ValueError):
                # Retry transient I/O errors, but never accept a redirected control path.
                try:
                    preparation.check_paths()
                    checked_path(directory.parent / "launcher.lock")
                    for name in ("gateway.stop", "gateway.failed", "gateway.accepted", "gateway.quit"):
                        checked_path(directory / name)
                except ValueError as exc:
                    path_error = exc
                    server.should_exit = True
                    return
                except OSError:
                    continue

    watcher = threading.Thread(target=watch, name="gateway-stop", daemon=True)
    watcher.start()
    try:
        server.run()
        if path_error is not None:
            raise path_error
        if committed and server.started and app.state.shutdown_complete:
            state.write_json(directory / "gateway.closed", committed)
    finally:
        finished.set()
        watcher.join(timeout=1)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("mcp").setLevel(logging.CRITICAL)
    stage = "configuration"
    try:
        from .ui_assets import ui_read_lock

        with bind_home() as user:
            state.check_home(user)
            with lifecycle_gate.runtime_lease(), home_lease(user.home), ui_read_lock():
                raw = read_gateway_config(args.config)
                stage = "application"
                app = running_gateway(raw, args.llama_url)
                settings: GatewaySettings = app.state.settings
                stage = "http_server"
                serve_gateway(app, host=settings.host, port=settings.port, access_log=False)
    except (OSError, RuntimeError, ValueError) as exc:
        _log_event("gateway_failed", level=logging.ERROR, stage=stage, exc_info=exc,
                   errorCode=f"gateway_{stage}_failed", errorType=type(exc).__name__, errorMessage=str(exc))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
