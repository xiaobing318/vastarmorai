"""Streaming adapter for the chat UI's optional external MCP and icon relay."""

import httpcore
import httpx
from vastarmorai_mcp_websearch.network import public_connection_pool


class _ResponseBody(httpx.AsyncByteStream):
    def __init__(self, response: httpcore.Response):
        self.response = response

    async def __aiter__(self):
        async for chunk in self.response.aiter_stream():
            yield chunk

    async def aclose(self) -> None:
        await self.response.aclose()


class PublicRelayTransport(httpx.AsyncBaseTransport):
    def __init__(self):
        self.pool = public_connection_pool(max_connections=24, max_keepalive_connections=8)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self.pool.handle_async_request(httpcore.Request(
            request.method, str(request.url), headers=request.headers.raw,
            content=request.stream, extensions=request.extensions,
        ))
        return httpx.Response(response.status, headers=response.headers, stream=_ResponseBody(response))

    async def aclose(self) -> None:
        await self.pool.aclose()
