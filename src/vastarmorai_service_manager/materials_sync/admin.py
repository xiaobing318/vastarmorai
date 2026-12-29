"""Loopback administration of the shared materials database and scheduler."""

from __future__ import annotations

import re
import sqlite3

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from ..admin import AdminAPI, _object
from ..admin_auth import API_PATH, AdminError, Session
from ..admin_settings import CrawlLimitsConflict, RevisionConflict
from ..request_gate import Writes
from . import catalog
from .downloads import DOWNLOAD_PATH, Downloads
from .limits import crawl_options
from .pipeline.worksheet import annotate


_BASE = API_PATH + "/materials-sync"


def _integer(text: str, maximum: int) -> int:
    if not re.fullmatch("[1-9][0-9]{0,8}", text) or int(text) > maximum:
        raise AdminError(400, "invalid_fields")
    return int(text)


def _version(value: object) -> int:
    if type(value) is not int or not 0 < value < 2**63:
        raise AdminError(400, "invalid_fields")
    return value


def _revision(value: object) -> str:
    if not isinstance(value, str) or not 0 < len(value) <= 128 or "\x00" in value:
        raise AdminError(400, "invalid_fields")
    return value


def _query_selection(request: Request) -> dict:
    query = request.query_params
    if "version" not in query and "revision" not in query:
        return {}  # Older clients always browse the active version.
    if (len(query.getlist("version")) != 1 or len(query.getlist("revision")) != 1
            or not re.fullmatch("[1-9][0-9]{0,18}", query["version"])):
        raise AdminError(400, "invalid_fields")
    return {"version": _version(int(query["version"])), "revision": _revision(query["revision"])}


def _export_selection(body: dict, *, asset: bool) -> dict:
    if "version" not in body and "revision" not in body:
        return {}
    result = {"revision": _revision(body.get("revision"))}
    if "version" in body or asset:
        result["version"] = _version(body.get("version"))
    return result


def _rollback(body: dict) -> dict:
    active = _version(body["version"])
    if "previousVersion" in body and len(body) == 2:
        return {"expected": (active, _version(body["previousVersion"]))}
    if "previousVersion" in body:
        raise AdminError(400, "invalid_fields")
    return {"expected": (active, _version(body.get("targetVersion"))), "revision": _revision(body.get("revision"))}


def _review(body: dict) -> dict:
    ids = body["ids"]
    if (body["action"] not in ("approve", "reject", "revoke") or not isinstance(ids, list)
            or not 1 <= len(ids) <= 50
            or any(not isinstance(i, str) or not i or len(i) > 128 or "\x00" in i for i in ids)
            or len(ids) != len(set(ids))):
        raise AdminError(400, "invalid_fields")
    return {"review": {"version": _version(body["version"]), "revision": _revision(body["revision"]),
                       "action": body["action"], "ids": ids}}


class MaterialsAdmin:
    def __init__(self, api: AdminAPI, writes: Writes):
        self.api = api
        self.downloads = Downloads(writes, api.db.parent)

    def routes(self) -> list[Route]:
        from .knowledge_admin import routes as knowledge_routes
        from .review_admin import routes as review_routes

        return [
            *knowledge_routes(self.api, self.downloads),
            *review_routes(self.api),
            Route(_BASE + "/settings", self.settings, methods=["GET", "PUT"]),
            Route(_BASE + "/official-previews", self.official_previews, methods=["GET", "POST"]),
            Route(_BASE + "/tickets/{identifier}", self.ticket, methods=["GET", "DELETE"]),
            Route(DOWNLOAD_PATH + "{token}", self.download),
            *(Route(_BASE + "/" + action, self.read)
              for action in ("status", "versions", "documents", "document", "history", "report", "reviews")),
            *(Route(_BASE + "/" + action, self.command, methods=["POST"])
              for action in ("check", "update", "rollback", "export", "asset", "review", "supplement", "understand")),
        ]

    def _session(self, request: Request) -> Session:
        session = self.api.auth.session(request.cookies.get(self.api.cookie_name))
        if session is None:
            raise AdminError(401, "login_required")
        return session

    async def ticket(self, request: Request) -> Response:
        identifier = request.path_params["identifier"]
        if request.method == "DELETE":
            await _object(request, required=set())
            self.downloads.cancel(self._session(request), identifier)
            return Response(status_code=204)
        return JSONResponse(await self.downloads.status(self._session(request), identifier))

    async def download(self, request: Request) -> Response:
        return await self.downloads.claim(self._session(request), request)

    async def official_previews(self, request: Request) -> JSONResponse:
        from . import preview_store

        scheduler = getattr(self.api.controller, "materials_sync", None)
        intake = getattr(scheduler, "intake", None)
        if intake is None or not scheduler.available:
            raise AdminError(503, "materials_unavailable")
        try:
            if request.method == "POST":
                body = await _object(request, required={"revision", "key"})
                key = body["key"]
                if request.query_params or not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
                    raise AdminError(400, "invalid_fields")
                await run_in_threadpool(preview_store.disable_official, intake, _revision(body["revision"]), key)
                return JSONResponse({"blocked": True})
            query = request.query_params
            if set(query) != {"revision"} or len(query.getlist("revision")) != 1:
                raise AdminError(400, "invalid_fields")
            revision = _revision(query["revision"])
            items = await run_in_threadpool(preview_store.official_images, intake, revision)
            return JSONResponse({"revision": revision, "items": items})
        except catalog.StaleRevision:
            raise AdminError(409, "stale_revision") from None
        except (OSError, RuntimeError, ValueError, sqlite3.Error):
            raise AdminError(503, "materials_unavailable") from None

    async def settings(self, request: Request) -> JSONResponse:
        write = request.method == "PUT"
        if write:
            body = await _object(request, required={"revision", "settings"})
            if not isinstance(body["revision"], str) or not isinstance(body["settings"], dict):
                raise AdminError(400, "invalid_fields")
        try:
            if write:
                scheduler = getattr(self.api.controller, "materials_sync", None)
                if scheduler is None:
                    result = await run_in_threadpool(self.api.settings.save_materials,
                                                     body["revision"], body["settings"])
                else:
                    result = await run_in_threadpool(scheduler.save_settings, self.api.settings,
                                                     body["revision"], body["settings"])
            else:
                result = await run_in_threadpool(self.api.settings.materials_snapshot)
                if request.query_params.getlist("options") == ["1"]:
                    result["options"] = crawl_options()
        except CrawlLimitsConflict:
            raise AdminError(409, "materials_busy") from None
        except RevisionConflict:
            raise AdminError(409, "stale_revision") from None
        except ValueError:
            if write:
                raise AdminError(400, "invalid_settings") from None
            raise AdminError(503, "settings_unavailable") from None
        except (RuntimeError, OSError, sqlite3.Error):
            if write:
                request.scope.setdefault("state", {})["persistenceFailed"] = True
                raise AdminError(503, "settings_write_failed") from None
            raise AdminError(503, "settings_unavailable") from None
        return JSONResponse(result)

    def read(self, request: Request) -> JSONResponse:
        action = request.url.path.rsplit("/", 1)[1]
        scheduler = getattr(self.api.controller, "materials_sync", None)
        if not scheduler or not scheduler.available:
            if action == "status":
                return JSONResponse({"available": False})
            raise AdminError(503, "materials_unavailable")
        repository = scheduler.repository
        query = request.query_params
        try:
            if action == "status":
                # A finished task must never be paired with a snapshot taken before its commit.
                status = scheduler.status()
                result = {"available": True, **repository.overview(), **status}
                # A cutover can precede the indexer's next poll or race this response.
                # Compare the revision captured with the progress, never a later worker read.
                indexed = result.pop("_indexedRevision", None)
                if result.get("hybridStatus") == "ready" and (not indexed or indexed != result["revision"]):
                    result["hybridStatus"] = "waiting"
                    result["indexProgress"] = {"done": 0, "total": 0, "reason": "等待当前资料版本的索引就绪"}
                if (intake := getattr(scheduler, "intake", None)) is not None:
                    from . import preview_store

                    vision = getattr(scheduler, "vision", None)

                    def binding():
                        if (self.api.controller.materials_sync is not scheduler or not scheduler.available
                                or scheduler.intake is not intake or getattr(scheduler, "vision", None) is not vision
                                or scheduler.repository is not repository or repository.head().revision != result["revision"]):
                            raise catalog.StaleRevision
                        if not vision:
                            return ("",)
                        return vision.preview_binding(status.get("reasoning", {}),
                                                      getattr(intake, "preview_generation", None))

                    try:
                        before = binding()
                        counts = preview_store.stats(intake, before[0])
                        if binding() != before:
                            raise catalog.StaleRevision
                    except catalog.StaleRevision:
                        counts = dict(unavailable=True, pending=0, allowed=0, retry=0, denied=0, refreshing=True)
                    except (OSError, RuntimeError, ValueError, sqlite3.Error):
                        # A private queue error must not hide the library or prevent a withdrawal.
                        counts = dict(unavailable=True, pending=0, allowed=0, retry=0, denied=0)
                    result["publicPreview"] = counts
            elif action == "versions":
                result = catalog.versions(repository.path)
            elif action == "reviews":
                from . import reviews

                result = reviews.listing(repository)
            elif action == "documents":
                section, text = query.get("section", ""), query.get("q", "").strip()
                status, source = query.get("status", ""), query.get("source", "").strip()
                origin = query.get("origin", "")
                if (section not in catalog.SECTIONS or origin not in catalog.ORIGINS
                        or status not in catalog.STATUS_FILTERS
                        or any(len(v) > 512 or "\x00" in v for v in (text, source))
                        or any(len(query.getlist(key)) > 1 for key in ("section", "status", "source", "origin"))):
                    raise AdminError(400, "invalid_fields")
                filters = {k: v for k, v in (("status", status), ("source", source), ("origin", origin)) if v}
                result = repository.documents(section, text, _integer(query.get("page", "1"), 1_000_000),
                                              _integer(query.get("pageSize", "20"), 100),
                                              **filters, **_query_selection(request))
            elif action == "history":
                result = repository.history()
            else:
                key = query.get("path" if action == "document" else "id", "")
                if not 0 < len(key) <= 2048 or "\x00" in key:
                    raise AdminError(400, "invalid_fields")
                if action == "document":
                    result = repository.document(key, **_query_selection(request))
                    if result:
                        source = result.get("source", {})
                        for kind in ("knowledge", "understanding"):
                            if copy := source.get(kind):
                                annotate(copy.get("fragments", []))
                else:
                    result = repository.report(key)
        except catalog.StaleRevision:
            raise AdminError(409, "stale_revision") from None
        except (OSError, RuntimeError, ValueError, sqlite3.Error):
            raise AdminError(503, "materials_unavailable") from None
        if result is None:
            raise AdminError(404, "materials_not_found")
        return JSONResponse(result)

    async def command(self, request: Request) -> JSONResponse:
        action = request.url.path.rsplit("/", 1)[1]
        if action == "rollback":
            body = await _object(request, required={"version"}, optional=("previousVersion", "targetVersion", "revision"))
        elif action == "understand":
            body = await _object(request, required={"revision"})
        elif action == "review":
            body = await _object(request, required={"version", "revision", "ids", "action"})
        elif action in ("asset", "export"):
            fields = {"sha256"} if action == "asset" else set()
            body = await _object(request, required=fields, optional=("version", "revision"))
        else:
            body = await _object(request, required=set())
        scheduler = getattr(self.api.controller, "materials_sync", None)
        if not scheduler or not scheduler.available:
            raise AdminError(503, "materials_unavailable")
        if action == "understand":
            from concurrent.futures import CancelledError
            from .official_understanding import request as backfill

            try:
                await run_in_threadpool(backfill, scheduler, _revision(body["revision"]))
            except catalog.StaleRevision:
                raise AdminError(409, "stale_revision") from None
            except (CancelledError, RuntimeError):
                raise AdminError(409, "materials_busy") from None
            except (OSError, ValueError, sqlite3.Error):
                raise AdminError(503, "materials_unavailable") from None
            return JSONResponse({"accepted": True}, status_code=202)
        if action in ("asset", "export"):
            digest = body.get("sha256")
            if action == "asset" and (not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest)):
                raise AdminError(400, "invalid_fields")
            selection = _export_selection(body, asset=action == "asset")
            path = scheduler.repository.path
            try:
                revision = await run_in_threadpool(catalog.ensure, path, **selection)
            except catalog.StaleRevision:
                raise AdminError(409, "stale_revision") from None
            except (OSError, ValueError, sqlite3.Error):
                raise AdminError(503, "materials_unavailable") from None
            identifier = self.downloads.start(self._session(request), path, digest, revision=revision,
                                              version=selection.get("version"))
        else:
            args = _rollback(body) if action == "rollback" else _review(body) if action == "review" else {}
            try:
                identifier = await run_in_threadpool(scheduler.submit, action, **args)
            except ValueError:
                raise AdminError(409, "stale_revision") from None
            except RuntimeError:
                raise AdminError(409, "materials_busy") from None
            except (OSError, sqlite3.Error):
                raise AdminError(503, "materials_unavailable") from None
        return JSONResponse({"taskId": identifier}, status_code=202)
