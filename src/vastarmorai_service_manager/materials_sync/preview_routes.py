"""Authenticated supervisor-only presentation channel, independent of browser credentials."""

from __future__ import annotations

import asyncio
from functools import partial
import re

from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from . import knowledge_verify, pixel_access, preview_refs


_PREFIX = "/vastarmorai/internal/knowledge/previews/"


class _Workers:
    """Bound queued requests too. A cancelled waiter does not stop a native decoder."""

    def __init__(self):
        self.slots = asyncio.Semaphore(2)
        self.count = 0

    async def run(self, operation):
        if self.count >= 10:
            raise TimeoutError
        self.count += 1
        try:
            await self.slots.acquire()
        except BaseException:
            self.count -= 1
            raise

        def done(future):
            self.slots.release()
            self.count -= 1
            if future and not future.cancelled():
                future.exception()

        try:
            job = asyncio.get_running_loop().run_in_executor(None, operation)
        except BaseException:
            done(None)
            raise
        job.add_done_callback(done)
        return await asyncio.shield(job)


def _valid(body, reading):
    if reading:
        return (isinstance(body["ref"], str) and re.fullmatch("[0-9a-f]{32}", body["ref"])
                and body["view"] in ("info", "preview", "tile")
                and all(type(body[k]) is int and 0 <= body[k] < 32 for k in ("x", "y"))
                and (body["view"] == "tile" or body["x"] == body["y"] == 0))
    return (isinstance(body["revision"], str) and 0 < len(body["revision"]) <= 128
            and isinstance(body["candidates"], list) and 1 <= len(body["candidates"]) <= 12)


def preview_routes(manager):
    from ..admin import _object
    from ..admin_auth import AdminError

    renderer = preview_refs.Renderer()
    render, registration = _Workers(), _Workers()

    async def handle(request):
        reading = request.url.path == _PREFIX + "read"
        pixels = request.url.path == _PREFIX + "pixels"
        generation = getattr(manager, "route_generation", None)
        try:
            async with asyncio.timeout(5 if reading else 0.250):
                name = await knowledge_verify._authenticate(manager, request)
                if not name:
                    return Response(status_code=403)
                fields = {"ref", "view", "x", "y"} if reading else {"revision", "candidates"}
                if pixels:
                    fields = {"revision"}
                payload = await _object(request, required=fields)
                if pixels:
                    if not isinstance(payload["revision"], str) or not 0 < len(payload["revision"]) <= 128:
                        return Response(status_code=400)
                elif not _valid(payload, reading):
                    return Response(status_code=400)
                scheduler = manager.materials_sync
                intake, vision = scheduler.intake, scheduler.vision
                model = vision.identities.get("visual", "") if vision else ""
                policy = getattr(vision, "preview_generation", None)
                peer = knowledge_verify._reader(manager, name)

                def active():
                    return (manager.materials_sync is scheduler and intake is not None
                            and scheduler.intake is intake and scheduler.vision is vision
                            and knowledge_verify._reader(manager, name) == peer
                            and knowledge_verify._active(manager, name, generation)
                            and getattr(vision, "preview_generation", None) == policy
                            and vision.identities.get("visual", "") == model
                            and (not model or vision.current("public_review")))

                if not active():
                    return Response(status_code=503)
                args = intake, name, model
                if pixels:
                    grants = await registration.run(partial(pixel_access.current, scheduler, payload["revision"]))
                    result = grants.packet()
                elif reading:
                    result = await render.run(partial(renderer.read, *args, **payload))
                else:
                    items = await registration.run(partial(preview_refs.register, *args, **payload))
                    result = {"items": items}
                if not active():
                    return Response(status_code=503)
                if isinstance(result, bytes):
                    if len(result) > 6 * 1024 * 1024 - 4096:
                        return Response(status_code=413)
                    return Response(result, media_type="image/png")
                return JSONResponse(result)
        except AdminError as exc:
            return Response(status_code=exc.status)
        except (ValueError, TypeError, KeyError, IndexError):
            return Response(status_code=410 if reading else 400)
        except Exception as exc:
            # Only the error class may be logged. The opaque reference is private as well.
            manager.materials_sync.log.debug("资料展示暂不可用 (%s)", type(exc).__name__)
            return Response(status_code=503)

    return [Route(_PREFIX + operation, handle, methods=["POST"]) for operation in ("register", "read", "pixels")]
