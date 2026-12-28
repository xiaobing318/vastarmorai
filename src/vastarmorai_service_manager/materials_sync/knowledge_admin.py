"""Administrative upload, queue, evidence and review endpoints on the authenticated local listener."""

from __future__ import annotations

import asyncio
from functools import partial
import hashlib
import re
import sqlite3

from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from ..admin import AdminAPI, KNOWLEDGE_UPLOAD, _object
from ..admin_auth import API_PATH, AdminError
from ..request_gate import TaskClosed, while_connected
from . import catalog, knowledge_store, knowledge_transfer, knowledge_web, review_safety
from .admin import _revision
from .downloads import Downloads
from .knowledge_intake import QueueMismatch
from .pipeline.decisions import proof_for_action, single_approval
from .pipeline.worksheet import annotate


_ROOT = API_PATH + "/materials-sync/knowledge/"
_TARGET = {"scope", "dataset", "revision"}
_FIELDS = {"create": {"dataset", "revision"}, "url": {"id", "url"}, "commit": {"id"},
           "waiting-attachments": {"id", "waitId", "revision"},
           "waiting-original": {"id", "waitId", "revision"},
           "official-retry": {"path", "waitId", "revision"},
           "control": {"id", "action"}, "action": {"id", "action", "revision"},
           "cancel-batch": {"batchId", "revision"}, "delete-preview": _TARGET, "delete": _TARGET}
_OPTIONAL = {"waiting-original": ("attachment",),
             "control": ("waitId", "revision"), "create": ("operationId", "mode"),
             "action": ("fragment", "fact", "kind"),
             "cancel-batch": ("action",), "delete-preview": ("id",), "delete": ("id",)}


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
    if action in ("batch", "official-wait", "text-gaps"):
        keys = {"revision", "page", "pageSize"}
        if action == "batch":
            keys.add("batchId")
        if (set(query) - keys
                or any(len(query.getlist(key)) != 1 for key in query)):
            raise AdminError(400, "invalid_fields")
        page, size = query.get("page", "1"), query.get("pageSize", "20")
        if not all(re.fullmatch("[1-9][0-9]{0,5}", v) for v in (page, size)) or int(size) > 100:
            raise AdminError(400, "invalid_fields")
        if action == "text-gaps":
            return JSONResponse(knowledge_store.text_gaps(repo, _revision(query.get("revision")), int(page), int(size)))
        if action == "official-wait":
            from . import official_wait

            return JSONResponse(official_wait.status(scheduler, _revision(query.get("revision")), int(page), int(size)))
        batch = _identifier(query.get("batchId"))
        revision = _identifier(query.get("revision"))
        return JSONResponse(scheduler.intake.batch_detail(batch, revision, int(page), int(size)))
    if action == "status":
        if any(len(query.getlist(key)) > 1 for key in ("revision", "batchId")):
            raise AdminError(400, "invalid_fields")
        batch_id = _identifier(query["batchId"]) if "batchId" in query else None
        revision = repo.head().revision
        result = {"revision": revision, **scheduler.intake.progress_snapshot(batch_id)}
        if query.get("revision") != revision:
            entries = knowledge_store.list_entries(repo)
            for item in entries:
                item["restricted"] = bool(item["restriction"])
            result["entries"] = entries
        if repo.head().revision != revision:
            raise catalog.StaleRevision
        if progress := scheduler.embedding.snapshot().get("knowledgeIndex"):
            result["knowledgeIndex"] = progress
        return JSONResponse(result)
    if action == "original":
        return _preview(repo, query)
    item = knowledge_store.entry(repo, _identifier(query.get("id")))
    if disposition := knowledge_transfer.imported(repo).get(item["stamp"]):
        item["summaryDisposition"] = disposition
    item["restricted"] = bool(item["restriction"])
    # A sibling on the same page or image can veto even a human-approved fact.
    # Annotate only the private response, without changing the sealed copy or its stamp.
    denied = review_safety.frames(item["fragments"])
    denied.update(review_safety.worksheet_holds(item["fragments"], denied, item.get("skipped", ())))
    annotate(item["fragments"])
    for part in item["fragments"]:
        part.pop("frameSafety", None)
        key = review_safety.frame_key(part)
        if key in denied:
            part["frameSafety"] = "blocked" if denied[key] == "blocked" else "unknown"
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
            if action == "approve":
                review["kind"] = body["kind"]
                single_approval(intake.repository, item, **review)
            elif "kind" in body:
                review["kind"] = body["kind"]
                proof_for_action(source, action, review["kind"], review["fact"], item.get("skipLayout", ""))
            elif "proofs" in source:
                raise AdminError(400, "invalid_fields")
            else:
                source["approved" if action == "revoke" else "pending"][review["fact"]]
        except catalog.StaleRevision:
            raise
        except (IndexError, KeyError, ValueError):
            raise AdminError(400, "invalid_fields") from None
    elif action not in ("withdraw", "reprocess") or body.keys() & {"fragment", "fact", "kind"}:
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


async def _write(request: Request, scheduler, action: str, session, downloads: Downloads) -> dict:
    owner = hashlib.sha256(session.csrf.encode()).hexdigest()
    intake = scheduler.intake
    if action == "upload":
        query = request.query_params
        if len(query.getlist("id")) != 1 or len(query.getlist("name")) != 1:
            raise AdminError(400, "invalid_fields")
        uid = _identifier(query.get("id"))
        await run_in_threadpool(intake.check, uid, owner)
        return await run_in_threadpool(intake.upload, uid, owner, query["name"], await _binary(request))
    body = await _object(request, required=_FIELDS[action], optional=_OPTIONAL.get(action, ()))
    if any(not isinstance(body[k], str) for k in body.keys() - {"fragment", "fact"}):
        raise AdminError(400, "invalid_fields")
    if action == "official-retry":
        from . import official_wait

        return await run_in_threadpool(official_wait.retry, scheduler, _revision(body["revision"]),
                                       body["path"], _identifier(body["waitId"]))
    if action in ("waiting-attachments", "waiting-original"):
        uid, wait = _identifier(body["id"]), _identifier(body["waitId"])
        revision = _revision(body["revision"])
        if action == "waiting-attachments":
            return await run_in_threadpool(intake.waiting_attachments, uid, wait, revision)
        options = {"attachment": _identifier(body["attachment"])} if "attachment" in body else {}
        read = partial(intake.waiting_original, uid, wait, revision, **options)
        await run_in_threadpool(read, check_only=True)
        return {"taskId": downloads.start(session, scheduler.repository.path, None, revision=revision, waiting=read)}
    if action == "create":
        if "operationId" in body:
            _identifier(body["operationId"])
        if body.get("mode") not in (None, "new", "append"):
            raise AdminError(400, "invalid_fields")
        return {"id": await run_in_threadpool(intake.create, owner, **body)}
    if action == "cancel-batch":
        _identifier(body["batchId"])
        if body.get("action", "cancel") not in ("cancel", "keep"):
            raise AdminError(400, "invalid_fields")
        return await run_in_threadpool(intake.cancel_batch, body["batchId"], body["revision"],
                                       body.get("action", "cancel"))
    if action in ("delete-preview", "delete"):
        from . import knowledge_removal

        if body["scope"] not in ("entry", "dataset") or ("id" in body) != (body["scope"] == "entry"):
            raise AdminError(400, "invalid_fields")
        if "id" in body:
            _identifier(body["id"])
        try:
            return await run_in_threadpool(knowledge_removal.remove, scheduler, body, preview=action == "delete-preview")
        except knowledge_removal.Conflict as exc:
            raise AdminError(409, "materials_busy", str(exc)) from None
    uid = _identifier(body["id"])
    if action == "url":
        writes = request.app.state.writes
        await run_in_threadpool(intake.check, uid, owner)
        page = await while_connected(request, knowledge_web.fetch_page(body["url"]), writes=writes)

        def stage():
            # Only the network read is cancellable. Drain staging once admitted.
            with writes.condition:
                if writes.stopping:
                    raise TaskClosed
            return intake.upload(uid, owner, *page)

        return await run_in_threadpool(stage)
    if action == "commit":
        return {"ok": True, "batchId": await run_in_threadpool(intake.commit, uid, owner)}
    elif action == "control":
        options = {}
        if "waitId" in body or "revision" in body:
            if body["action"] != "retry":
                raise AdminError(400, "invalid_fields")
            options = {"wait_id": _identifier(body.get("waitId")), "revision": _revision(body.get("revision"))}
        await run_in_threadpool(intake.control, uid, owner, body["action"], **options)
    else:
        await run_in_threadpool(_action, intake, body)
    return {"ok": True}


def routes(api: AdminAPI, downloads: Downloads) -> list[Route]:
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
            result = await _write(request, scheduler, action, session, downloads)
            return JSONResponse(result, status_code=202 if action == "waiting-original" else 200)
        except ClientDisconnect:
            return Response(status_code=204)
        except TaskClosed:
            request.state.taskClosed = True
            return JSONResponse({"error": "stopping"}, status_code=503, headers={"X-Vastarmor-Gate": "stopping"})
        except catalog.StaleRevision:
            raise AdminError(409, "stale_revision", "资料版本已变化，请刷新后重试") from None
        except QueueMismatch as exc:
            raise AdminError(503, "knowledge_queue_mismatch", str(exc)) from None
        except knowledge_web.LocalImageError as exc:
            return JSONResponse({"error": "invalid_fields", "detail": str(exc),
                                 "imageIssue": {"position": exc.position, "reason": exc.reason}}, status_code=400)
        except (UnicodeError, RecursionError):
            raise AdminError(400, "invalid_fields") from None
        except ValueError as exc:
            raise AdminError(400, "invalid_fields", str(exc)) from None
        except (RuntimeError, sqlite3.Error, OSError):
            raise AdminError(503, "materials_unavailable") from None

    return [
        *(Route(_ROOT + key, handle) for key in ("status", "batch", "entry", "original", "official-wait", "text-gaps")),
        *(Route(_ROOT + key, handle, methods=["POST"]) for key in _FIELDS),
        Route(KNOWLEDGE_UPLOAD, handle, methods=["POST"]),
    ]
