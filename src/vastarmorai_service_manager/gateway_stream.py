"""Own ASGI disconnect notifications, transport closure and stream-slot release."""
from __future__ import annotations

import asyncio
from io import BytesIO
import sys
from typing import Any, AsyncIterator, Callable, Coroutine

import anyio
import httpx
from starlette.requests import ClientDisconnect
from starlette.responses import Response, StreamingResponse
from starlette.types import Receive, Scope, Send


async def disconnected(receive: Receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        await asyncio.sleep(0)


async def while_connected[T](operation: Coroutine[Any, Any, T], closed: asyncio.Task[None]) -> T:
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
        if isinstance(result, ProxyStreamingResponse):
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
                if isinstance(pending, ProxyStreamingResponse):
                    await pending.aclose()


class ProxyStreamingResponse(StreamingResponse):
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
                await while_connected(self.stream_response(send), listener)
        finally:
            # This also covers failure sending response.start, before iteration.
            await self.aclose()


async def upload_chunks(body: BytesIO) -> AsyncIterator[bytes]:
    """Avoid an extra full-size copy in the socket buffer or the retained httpx request."""
    with body:
        body.seek(0)
        while chunk := body.read(256 * 1024):
            yield chunk


class ProxyStream(httpx.AsyncByteStream):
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
