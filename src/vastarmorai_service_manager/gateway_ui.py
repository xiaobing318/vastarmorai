"""The version-matched chat frontend served from the gateway origin."""

from __future__ import annotations

from pathlib import Path

from starlette.requests import Request
from starlette.responses import Response
from starlette.staticfiles import StaticFiles


class ChatAssets:
    def __init__(self, directory: Path):
        self.index = (directory / "index.html").read_bytes()
        self.static = StaticFiles(directory=directory)
        self.names = {
            "/" + path.relative_to(directory).as_posix()
            for path in directory.rglob("*") if path.is_file()
        }

    async def response(self, request: Request, render_index) -> Response | None:
        if request.method not in {"GET", "HEAD"}:
            return None
        path = request.url.path
        if path in {"/", "/index.html"}:
            return Response(render_index(self.index), media_type="text/html", headers={
                "Cache-Control": "no-store, max-age=0", "Pragma": "no-cache", "Expires": "0",
                "X-Content-Type-Options": "nosniff",
                "Cross-Origin-Embedder-Policy": "require-corp", "Cross-Origin-Opener-Policy": "same-origin",
            })
        if path in self.names:
            return await self.static.get_response(path.lstrip("/"), request.scope)
        if path.startswith("/_app/"):
            return Response(status_code=404)
        return None
