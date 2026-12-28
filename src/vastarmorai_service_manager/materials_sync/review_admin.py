"""Authenticated local access to document-level review sheets."""

from hashlib import sha256
import sqlite3

from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from ..admin import _object
from ..admin_auth import API_PATH, AdminError
from . import catalog, review_ledger as ledger, review_sheets as sheets

_BASE = API_PATH + "/materials-sync/review-sheets"


def _integer(value):
    if len(value) > 19 or not value.isascii() or not value.isdecimal() or int(value) >= 2**63:
        raise ValueError
    return int(value)


def _read(scheduler, request):
    args = request.query_params
    sheet = request.path_params.get("sheet")
    preview = request.url.path.endswith("/preview")
    required = {"version", "revision"}
    required.update(("epoch", "snapshot", "itemId") if preview else ("page", "pageSize"))
    if not sheet:
        required.update(("origin", "state"))
    if set(args) != required or any(len(args.getlist(key)) != 1 for key in required):
        raise ValueError
    version, revision = _integer(args["version"]), args["revision"]
    if preview:
        data = sheets.preview(scheduler, sheet, version, revision, _integer(args["epoch"]),
                              args["snapshot"], args["itemId"])
        return Response(data, media_type="image/png", headers={"Content-Disposition": "inline"})
    window = dict(page=_integer(args["page"]), page_size=_integer(args["pageSize"]))
    if sheet:
        return JSONResponse(sheets.detail(scheduler, sheet, version, revision, **window))
    return JSONResponse(sheets.listing(scheduler.repository, args["origin"], version, revision,
                                       args["state"], **window))


def routes(api):
    async def handle(request: Request) -> Response:
        session = api.auth.session(request.cookies.get(api.cookie_name))
        if session is None:
            raise AdminError(401, "login_required")
        owner = sha256(session.csrf.encode()).hexdigest()
        scheduler = getattr(api.controller, "materials_sync", None)
        if not scheduler or not scheduler.available or not getattr(scheduler, "intake", None):
            raise AdminError(503, "materials_unavailable")
        try:
            key = request.path_params.get("operation")
            if request.method in ("GET", "HEAD"):
                if key:
                    return JSONResponse(await run_in_threadpool(ledger.status, scheduler.repository, owner, key))
                return await run_in_threadpool(_read, scheduler, request)
            if key:
                await _object(request, required=set())
                return JSONResponse(await run_in_threadpool(ledger.abort, scheduler.repository, owner, key))
            if request.url.path.endswith("/stage"):
                body = await _object(request, required={"operationId", "sheetId", "version", "revision", "epoch",
                                                        "snapshot", "seq", "last", "items"})
                return JSONResponse(await run_in_threadpool(ledger.stage, scheduler.repository, owner, body))
            body = await _object(request, required={"operationId", "digest"})
            receipt = await run_in_threadpool(ledger.commit, scheduler, owner, body["operationId"], body["digest"])
            if receipt["state"] == "queued":
                scheduler.reviews_ready.set()
            return JSONResponse(receipt, status_code=202 if receipt["state"] in ("queued", "processing") else 200)
        except ClientDisconnect:
            return Response(status_code=204)
        except ledger.Missing:
            raise AdminError(404, "review_missing") from None
        except catalog.StaleRevision:
            raise AdminError(409, "stale_revision", "资料、审核内容或权限已变化，请刷新后重试") from None
        except (ValueError, UnicodeError, RecursionError):
            raise AdminError(400, "invalid_fields", "审核范围、分块或决定不符合要求") from None
        except (RuntimeError, sqlite3.Error, OSError):
            raise AdminError(503, "materials_unavailable") from None

    return [
        Route(_BASE, handle),
        Route(_BASE + "/stage", handle, methods=["POST"]),
        Route(_BASE + "/commit", handle, methods=["POST"]),
        Route(_BASE + "/operations/{operation}", handle),
        Route(_BASE + "/operations/{operation}/abort", handle, methods=["POST"]),
        Route(_BASE + "/{sheet}/preview", handle),
        Route(_BASE + "/{sheet}", handle),
    ]
