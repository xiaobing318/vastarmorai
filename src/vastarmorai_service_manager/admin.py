"""Authenticated loopback control plane for the running supervisor."""
from __future__ import annotations

import asyncio
import hmac
import json
import re
import sqlite3
import time
from contextlib import asynccontextmanager
from functools import cached_property
from pathlib import Path
from typing import Any, Protocol

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from vastarmorai_mcp_websearch import engines

from .admin_auth import API_PATH, COOKIE_NAME, SESSION_SECONDS, AdminAuth, AdminError, Session
from .admin_logs import RunLogs, log_routes
from .providers import is_service_id
from .request_gate import WriteGate, Writes


KNOWLEDGE_UPLOAD = API_PATH + "/materials-sync/knowledge/upload"


class Controller(Protocol):
    def admin_snapshot(self) -> dict[str, dict[str, Any]]: ...
    def resource_snapshot(self, cursor: str | None = None) -> dict: ...
    def resource_settings(self) -> dict: ...
    def save_resource_settings(self, body: dict) -> dict: ...
    def admin_command(self, action: str, service_id: str, payload: dict) -> None: ...


def _error(exc: AdminError) -> JSONResponse:
    body = {"error": exc.code}
    if exc.detail:
        body["detail"] = exc.detail
    headers = {"Retry-After": "60"} if exc.status == 429 else {}
    return JSONResponse(body, status_code=exc.status, headers=headers)


def _single_header(request: Request, name: str) -> str:
    values = request.headers.getlist(name)
    return values[0] if len(values) == 1 else ""


class LocalAccess:
    def __init__(self, app: ASGIApp, *, auth: AdminAuth, port: int, cookie_name: str):
        self.app = app
        self.auth = auth
        self.cookie_name = cookie_name
        self.default_port = port == 80
        suffix = "" if self.default_port else f":{port}"
        self.hosts = {"127.0.0.1" + suffix, "localhost" + suffix}

    def guard(self, request: Request) -> Session | None:
        host = _single_header(request, "host").lower()
        if self.default_port:
            host = host.removesuffix(":80")
        if not request.client or request.client.host != "127.0.0.1" or host not in self.hosts:
            raise AdminError(403, "local_access_only")
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = _single_header(request, "origin").lower()
            if self.default_port:
                origin = origin.removesuffix(":80")
            if origin != "http://" + host:
                raise AdminError(403, "invalid_origin")
            content_type = _single_header(request, "content-type").split(";", 1)[0].strip().lower()
            if request.method == "POST" and request.url.path == KNOWLEDGE_UPLOAD:
                if content_type != "application/octet-stream":
                    raise AdminError(415, "binary_required")
            elif content_type != "application/json":
                raise AdminError(415, "json_required")
        path = request.url.path
        if not path.startswith(API_PATH + "/") or (request.method, path) in {
            ("GET", API_PATH + "/session"), ("POST", API_PATH + "/login"),
            ("GET", API_PATH + "/setup"), ("POST", API_PATH + "/setup"),
            ("POST", API_PATH + "/setup/renew"),
        }:
            return
        session = self.auth.session(request.cookies.get(self.cookie_name))
        if session is None:
            raise AdminError(401, "login_required")
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            csrf = _single_header(request, "x-csrf-token")
            if not csrf.isascii() or not hmac.compare_digest(csrf, session.csrf):
                raise AdminError(403, "invalid_csrf")
        return session

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        owner = None

        async def send_safe(message: Message) -> None:
            # A worker may have finished after logout or a password change.
            # Check the original session again when handing off headers and body.
            if owner is not None and not owner.active:
                if message["type"] == "http.response.start":
                    raise AdminError(401, "login_required")
                raise ClientDisconnect
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).extend([
                    (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"content-security-policy", b"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"),
                ])
            await send(message)

        try:
            session = self.guard(request)
            if request.method in {"GET", "HEAD"} and request.url.path.startswith(API_PATH + "/materials-sync/"):
                owner = session
            await self.app(scope, receive, send_safe)
        except AdminError as exc:
            if owner is not None and not owner.active:
                exc = AdminError(401, "login_required")
            owner = None
            await _error(exc)(scope, receive, send_safe)


async def _object(request: Request, *, required: set[str], optional: tuple[str, ...] = ()) -> dict:
    raw = bytearray()
    try:
        async with asyncio.timeout(10):
            async for part in request.stream():
                if len(part) > 32 * 1024 - len(raw):
                    raise AdminError(413, "request_too_large")
                raw.extend(part)
        body = json.loads(raw)
    except (UnicodeError, ValueError, RecursionError):
        raise AdminError(400, "invalid_json") from None
    except TimeoutError:
        raise AdminError(408, "request_timeout") from None
    if not isinstance(body, dict) or not required <= body.keys() <= required.union(optional):
        raise AdminError(400, "invalid_fields")
    return body


def _end_session(cookie_name: str) -> JSONResponse:
    response = JSONResponse({"authenticated": False})
    response.delete_cookie(cookie_name, path=API_PATH, httponly=True, samesite="strict")
    return response


class AdminAPI:
    def __init__(self, controller: Controller, config_path: Path, directory: Path, port: int,
                 run_directory: Path | None = None, *, effective_gateway: dict | None = None,
                 live_peer=None):
        from .admin_settings import AdminSettings

        self.controller = controller
        self.live_peer = live_peer
        # A saved edit must not change the values displayed for the running gateway.
        self.effective_gateway = dict(effective_gateway or {})
        self.auth = AdminAuth(directory, run_directory=run_directory)
        # Cookies share a host across ports. Reserve a distinct name for each listener.
        self.cookie_name = f"{COOKIE_NAME}_{port}"
        self.settings = AdminSettings(config_path)
        self.db = directory / "analytics.sqlite3"

    @cached_property
    def usage(self):
        from .analytics import UsageStore

        return UsageStore(self.db)

    def usage_report(self, year: int | None) -> dict:
        from .taskflow import task_summary

        return {**self.usage.report(year), **task_summary(self.db)}

    async def session(self, request: Request) -> Response:
        session = self.auth.session(request.cookies.get(self.cookie_name))
        if session:
            return JSONResponse({"authenticated": True, "csrfToken": session.csrf})
        return JSONResponse({"authenticated": False})

    def setup_status(self, _: Request) -> Response:
        return JSONResponse(self.auth.setup_status())

    async def renew_setup(self, request: Request) -> Response:
        await _object(request, required=set())
        return JSONResponse(await run_in_threadpool(self.auth.renew_setup))

    async def setup(self, request: Request) -> Response:
        body = await _object(request, required={"code", "password"})
        try:
            await run_in_threadpool(self.auth.setup, body["code"], body["password"])
        except (OSError, ValueError):
            raise AdminError(503, "credential_write_failed") from None
        return _end_session(self.cookie_name)

    async def login(self, request: Request) -> Response:
        body = await _object(request, required={"password"})
        token, session = await run_in_threadpool(self.auth.login, body["password"])
        response = JSONResponse({"authenticated": True, "csrfToken": session.csrf})
        response.set_cookie(self.cookie_name, token, max_age=SESSION_SECONDS, path=API_PATH,
                            httponly=True, samesite="strict")
        return response

    async def logout(self, request: Request) -> Response:
        await _object(request, required=set())
        self.auth.logout(request.cookies.get(self.cookie_name))
        return _end_session(self.cookie_name)

    async def password(self, request: Request) -> Response:
        body = await _object(request, required={"currentPassword", "newPassword"})
        try:
            await run_in_threadpool(self.auth.change_password, request.cookies[self.cookie_name],
                                    body["currentPassword"], body["newPassword"])
        except (OSError, ValueError):
            raise AdminError(503, "credential_write_failed") from None
        return _end_session(self.cookie_name)

    async def gateway_settings(self, request: Request) -> Response:
        from .admin_settings import RevisionConflict

        write = request.method == "PUT"
        if write:
            body = await _object(request, required={"revision", "settings"})
            if not isinstance(body["revision"], str) or not isinstance(body["settings"], dict):
                raise AdminError(400, "invalid_fields")
        try:
            if write:
                result = await run_in_threadpool(
                    self.settings.save_gateway, self.effective_gateway, body["revision"], body["settings"],
                )
            else:
                result = await run_in_threadpool(self.settings.gateway_snapshot, self.effective_gateway)
        except RevisionConflict:
            raise AdminError(409, "stale_revision") from None
        except ValueError:
            if write:
                raise AdminError(400, "invalid_settings") from None
            raise AdminError(503, "settings_unavailable") from None
        except (RuntimeError, OSError):
            if write:
                request.scope.setdefault("state", {})["persistenceFailed"] = True
                raise AdminError(503, "settings_write_failed") from None
            raise AdminError(503, "settings_unavailable") from None
        return JSONResponse(result)

    async def services(self, _: Request) -> Response:
        try:
            snapshot = await run_in_threadpool(self.settings.snapshot)
        except (ValueError, OSError, RuntimeError):
            raise AdminError(503, "settings_unavailable") from None
        states = await run_in_threadpool(self.controller.admin_snapshot)
        sampled_at = time.time()
        configured = {service["id"]: service for service in snapshot["instances"]}
        rows = []
        for service_id in dict.fromkeys([*configured, *states]):
            current = states.get(service_id, {})
            desired = configured.get(service_id)
            if desired is None or (current and desired["type"] != current["type"]):
                # Keep the old provider's settings alongside its running process.
                service = {field: current[field] for field in ("type", "preferredPort", "settings")}
                service.update(id=service_id, enabled=desired["enabled"] if desired else False)
                if desired is None:
                    configuration_status = "removed"
                else:
                    service["configuredType"] = desired["type"]
                    configuration_status = "typeChanged"
            else:
                service = desired
                configuration_status = "current" if service_id in states else "pendingRestart"
            rows.append({**service, "configurationStatus": configuration_status,
                         "restarts": current.get("restarts", 0),
                         "status": current.get("status", "stopped"),
                         "port": current.get("port"), "lastAction": current.get("lastAction", ""),
                         "effectiveSettings": current.get("effectiveSettings"), "error": current.get("error")})
        return JSONResponse({
            "snapshotAt": sampled_at,
            "materialsStatus": await self.live_peer.materials_status() if self.live_peer else "unknown",
            "revision": snapshot["revision"], "configuredKeys": snapshot["configuredKeys"], "services": rows,
            "autoEngineCatalog": [{key: item[key] for key in ("id", "label", "scope")}
                                  for item in engines.ENGINE_CATALOG.values()],
            "defaultAutoEngineOrder": list(engines.DEFAULT_AUTO_ORDER),
        })

    async def resources(self, request: Request) -> Response:
        # Never turn a browser refresh into a probe of the model or gateway.
        query = request.query_params
        cursor = query.get("cursor", "")
        if query and (len(query.multi_items()) != 1 or not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,128}", cursor)):
            raise AdminError(400, "invalid_fields")

        def report() -> JSONResponse:
            read = self.controller.resource_snapshot
            return JSONResponse(read(cursor) if cursor else read())

        try:
            return await run_in_threadpool(report)
        except (RuntimeError, ValueError, OSError):
            raise AdminError(503, "resources_unavailable") from None

    async def resource_settings(self, request: Request) -> Response:
        from .admin_settings import RevisionConflict
        from .resource_settings import ResourceSettingsUnavailable

        if request.query_params:
            raise AdminError(400, "invalid_fields")
        write = request.method == "PUT"
        try:
            if write:
                body = await _object(request, required={"revision", "settings"})
                result = await run_in_threadpool(self.controller.save_resource_settings, body)
            else:
                result = await run_in_threadpool(self.controller.resource_settings)
        except RevisionConflict:
            raise AdminError(409, "stale_revision") from None
        except ResourceSettingsUnavailable:
            raise AdminError(503, "settings_unavailable") from None
        except ValueError:
            raise AdminError(400, "invalid_settings") from None
        except (OSError, RuntimeError):
            if write:
                request.scope.setdefault("state", {})["persistenceFailed"] = True
                raise AdminError(503, "settings_write_failed") from None
            raise AdminError(503, "settings_unavailable") from None
        return JSONResponse(result)

    async def analytics(self, request: Request) -> Response:
        text = request.query_params.get("year")
        if text is not None and (not text.isascii() or not text.isdigit() or len(text) > 4 or int(text) < 1):
            raise AdminError(400, "invalid_year")
        try:
            report = await run_in_threadpool(self.usage_report, int(text) if text else None)
        except (sqlite3.Error, OSError, ValueError):
            raise AdminError(503, "analytics_unavailable") from None
        return JSONResponse(report)

    async def command(self, request: Request) -> Response:
        from .admin_settings import RevisionConflict

        service_id = request.path_params["service_id"]
        action = request.path_params.get("action", "settings")
        if not is_service_id(service_id):
            raise AdminError(404, "unknown_service")
        if action == "settings" and request.method == "PUT":
            payload = await _object(request, required={"revision", "settings"}, optional=("key",))
            if (not isinstance(payload["settings"], dict) or not isinstance(payload["revision"], str)
                    or not isinstance(payload.get("key", ""), str)):
                raise AdminError(400, "invalid_fields")
        elif action in {"start", "stop", "restart"} and request.method == "POST":
            payload = await _object(request, required=set())
        else:
            raise AdminError(404, "unknown_action")
        try:
            await run_in_threadpool(self.controller.admin_command, action, service_id, payload)
        except RevisionConflict:
            raise AdminError(409, "stale_revision") from None
        except KeyError:
            raise AdminError(404, "unknown_service") from None
        except ValueError as exc:
            raise AdminError(400, "invalid_settings", str(exc)) from None
        except (RuntimeError, OSError, TimeoutError) as exc:
            request.scope.setdefault("state", {})["persistenceFailed"] = True
            raise AdminError(409, "operation_failed", str(exc)) from None
        return JSONResponse({"ok": True})


def create_admin_app(controller: Controller, config_path: Path, state_directory: Path,
                     port: int, static_directory: Path | None = None, *, logs: RunLogs | None = None,
                     live_peer=None, run_directory: Path | None = None,
                     effective_gateway: dict | None = None) -> Starlette:
    from .materials_sync.admin import MaterialsAdmin
    from .materials_sync.knowledge_verify import select_route, verification_route
    from .materials_sync.preview_routes import preview_routes
    from .session_admin import session_routes
    from .session_live_routes import admin_live_routes

    if static_directory is None:
        from .ui_assets import admin_ui_dir

        static_directory = admin_ui_dir()
    api = AdminAPI(controller, config_path, state_directory, port, run_directory,
                   effective_gateway=effective_gateway, live_peer=live_peer)
    writes = Writes(run_directory.name if run_directory else "")
    materials = MaterialsAdmin(api, writes)
    routes = [
        Route(API_PATH + "/session", api.session),
        Route(API_PATH + "/setup", api.setup_status),
        Route(API_PATH + "/setup", api.setup, methods=["POST"]),
        Route(API_PATH + "/setup/renew", api.renew_setup, methods=["POST"]),
        Route(API_PATH + "/login", api.login, methods=["POST"]),
        Route(API_PATH + "/logout", api.logout, methods=["POST"]),
        Route(API_PATH + "/password", api.password, methods=["POST"]),
        Route(API_PATH + "/gateway-settings", api.gateway_settings, methods=["GET", "PUT"]),
        Route(API_PATH + "/services", api.services),
        Route(API_PATH + "/resources", api.resources),
        Route(API_PATH + "/resource-settings", api.resource_settings, methods=["GET", "PUT"]),
        Route(API_PATH + "/analytics", api.analytics),
        *materials.routes(),
        verification_route(controller),
        select_route(controller),
        *preview_routes(controller),
        *(log_routes(logs) if logs is not None else ()),
        *admin_live_routes(state_directory / "sessions.sqlite3", live_peer, api.auth, api.cookie_name),
        *session_routes(state_directory / "sessions.sqlite3"),
        Route(API_PATH + "/services/{service_id}/settings", api.command, methods=["PUT"]),
        Route(API_PATH + "/services/{service_id}/{action}", api.command, methods=["POST"]),
        Mount("/", StaticFiles(directory=static_directory, html=True, check_dir=False)),
    ]
    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            api.auth.close()
            await materials.downloads.close()
            if live_peer is not None:
                await live_peer.close()

    app = Starlette(routes=routes, lifespan=lifespan, middleware=[
        Middleware(LocalAccess, auth=api.auth, port=port, cookie_name=api.cookie_name),
        Middleware(WriteGate, writes=writes),
    ])
    app.state.writes = writes
    return app
