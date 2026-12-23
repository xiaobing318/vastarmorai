"""Administrative upload, queue, evidence and review endpoints on the authenticated local listener."""

from __future__ import annotations

import asyncio
import hashlib
import re
import sqlite3

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from ..admin import AdminAPI, KNOWLEDGE_UPLOAD, _object
from ..admin_auth import API_PATH, AdminError
from . import catalog, knowledge_store, knowledge_web


_ROOT = API_PATH + "/materials-sync/knowledge/"
_FIELDS = {"create": {"dataset", "revision"}, "url": {"id", "url"}, "commit": {"id"},
           "control": {"id", "action"}, "action": {"id", "action", "revision"}}


def _identifier(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{32}", value):
        raise AdminError(400, "invalid_fields")
    return value


def _preview(repo, query) -> Response:
    """Only PNG and JPEG previews use this endpoint. Downloads use the existing single-use tickets."""
    uid = _identifier(query.get("id"))
    revision = query.get("revision")
    if not revision or query.get("inline") != "1":
        raise AdminError(400, "invalid_fields")
    item = knowledge_store.entry(repo, uid, revision=revision)
    if item["name"].lower().endswith((".png", ".jpg", ".jpeg")):
        data, _ = knowledge_store.original(repo, uid, revision=revision, allow_restricted=True)
        for magic, kind in ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg")):
            if data.startswith(magic):
                return Response(data, media_type=kind)
    raise AdminError(415, "unsupported_preview")


def _read(scheduler, action: str, query) -> Response:
    repo = scheduler.repository
    if action == "status":
        revision = repo.head().revision
        entries = knowledge_store.list_entries(repo)
        for item in entries:
            item["restricted"] = bool(item["restriction"])
        jobs = scheduler.intake.status()
        if repo.head().revision != revision:
            raise catalog.StaleRevision
        result = {"revision": revision, "entries": entries, "jobs": jobs}
        if progress := scheduler.embedding.snapshot().get("knowledgeIndex"):
            result["knowledgeIndex"] = progress
        return JSONResponse(result)
    if action == "original":
        return _preview(repo, query)
    item = knowledge_store.entry(repo, _identifier(query.get("id")))
    item["restricted"] = bool(item["restriction"])
    return JSONResponse({"revision": item["revision"], "entry": item})


def _action(intake, body: dict) -> None:
    action = body["action"]
    review = {}
    if action in ("approve", "reject", "revoke"):
        for field in ("fragment", "fact"):
            value = body.get(field)
            if type(value) is not int or not 0 <= value <= 100_000:
                raise AdminError(400, "invalid_fields")
            review[field] = value
        item = knowledge_store.entry(intake.repository, body["id"], revision=body["revision"])
        try:
            source = item["fragments"][review["fragment"]]
            source["approved" if action == "revoke" else "pending"][review["fact"]]
        except (IndexError, KeyError):
            raise AdminError(400, "invalid_fields") from None
    elif action not in ("withdraw", "reprocess") or "fragment" in body or "fact" in body:
        raise AdminError(400, "invalid_fields")
    intake.enqueue([body["id"]], body["revision"], action, **review)


async def _binary(request: Request) -> bytes:
    payload = bytearray()
    try:
        async with asyncio.timeout(60):
            async for chunk in request.stream():
                if len(chunk) > knowledge_web.MAX_BYTES - len(payload):
                    raise AdminError(413, "request_too_large", "单份资料不能超过 32 MiB")
                payload.extend(chunk)
    except TimeoutError:
        raise AdminError(408, "request_timeout") from None
    return bytes(payload)


async def _write(request: Request, intake, action: str, owner: str) -> dict:
    if action == "upload":
        query = request.query_params
        if len(query.getlist("id")) != 1 or len(query.getlist("name")) != 1:
            raise AdminError(400, "invalid_fields")
        uid = _identifier(query.get("id"))
        await run_in_threadpool(intake.check, uid, owner)
        return await run_in_threadpool(intake.upload, uid, owner, query["name"], await _binary(request))
    body = await _object(request, required=_FIELDS[action], optional=("fragment", "fact") if action == "action" else ())
    if any(not isinstance(body[k], str) for k in _FIELDS[action]):
        raise AdminError(400, "invalid_fields")
    if action == "create":
        return {"id": await run_in_threadpool(intake.create, owner, body["dataset"], body["revision"])}
    uid = _identifier(body["id"])
    if action == "url":
        await run_in_threadpool(intake.check, uid, owner)
        page = await knowledge_web.fetch_page(body["url"])
        return await run_in_threadpool(intake.upload, uid, owner, *page)
    if action == "commit":
        await run_in_threadpool(intake.commit, uid, owner)
    elif action == "control":
        await run_in_threadpool(intake.control, uid, owner, body["action"])
    else:
        await run_in_threadpool(_action, intake, body)
    return {"ok": True}


def routes(api: AdminAPI) -> list[Route]:
    async def handle(request: Request) -> Response:
        session = api.auth.session(request.cookies.get(api.cookie_name))
        if session is None:
            raise AdminError(401, "login_required")
        scheduler = getattr(api.controller, "materials_sync", None)
        if not scheduler or not scheduler.available or not getattr(scheduler, "intake", None):
            raise AdminError(503, "materials_unavailable")
        action = request.url.path.rsplit("/", 1)[1]
        try:
            if request.method in ("GET", "HEAD"):
                return await run_in_threadpool(_read, scheduler, action, request.query_params)
            owner = hashlib.sha256(session.csrf.encode()).hexdigest()
            return JSONResponse(await _write(request, scheduler.intake, action, owner))
        except catalog.StaleRevision:
            raise AdminError(409, "stale_revision", "资料版本已变化，请刷新后重试") from None
        except (UnicodeError, RecursionError):
            raise AdminError(400, "invalid_fields") from None
        except ValueError as exc:
            raise AdminError(400, "invalid_fields", str(exc)) from None
        except (RuntimeError, sqlite3.Error, OSError):
            raise AdminError(503, "materials_unavailable") from None

    return [
        *(Route(_ROOT + key, handle) for key in ("status", "entry", "original")),
        *(Route(_ROOT + key, handle, methods=["POST"]) for key in _FIELDS),
        Route(KNOWLEDGE_UPLOAD, handle, methods=["POST"]),
    ]
