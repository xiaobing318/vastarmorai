from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send


class DeletedSessionCleanup:
    """Release SDK 1.29's retained, explicitly terminated session entries."""

    def __init__(self, app: ASGIApp, manager: StreamableHTTPSessionManager) -> None:
        self.app = app
        # The locked SDK skips terminated transports in its runner's finally
        # block. Keep this private-field compatibility boundary in one place.
        self._instances = manager._server_instances
        self._owners = manager._session_owners

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "DELETE":
            await self.app(scope, receive, send)
            return
        session_id = Headers(scope=scope).get("mcp-session-id")
        transport = self._instances.get(session_id) if session_id is not None else None
        try:
            await self.app(scope, receive, send)
        finally:
            # No await separates the identity check and the two removals. SDK
            # validation and stream termination remain entirely SDK-owned.
            if (
                session_id is not None
                and transport is not None
                and transport.is_terminated
                and self._instances.get(session_id) is transport
            ):
                del self._instances[session_id]
                self._owners.pop(session_id, None)
