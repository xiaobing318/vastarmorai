"""Same-origin live producers and the authenticated admin view of a gateway run."""
from __future__ import annotations

import asyncio
import hmac
import json
import math
import re
import sqlite3
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic

from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import Response
from starlette.routing import Route

from .admin_auth import API_PATH, AdminError
from .request_gate import while_connected
from .session_archive import (
    LIVE_LEASE_REFRESH, MAX_SAFE_INT, ArchiveError, _json, archive_request_source, expire_live_reservations,
    live_archive_states, lookup_live_archive, published_message_hashes, reserve_live_archive, touch_live_archive,
)
from .session_live_hub import LiveHub, validate_start
from .session_live_fence import LiveRemovalFence
from .session_live_ipc import (
    ACTIVITY_PATH, LEASE_HEADER, LIVE_KEY_HEADER, LIVE_READ_PATH, RECENT_REQUESTS_PATH, SPARE_HEADER, WAVE_HEADER,
)


_ARCHIVE_ID = re.compile(r"[0-9a-f]{32}")
_SOURCE_PATH = "/vastarmorai/archive/live"
_MAX_WAIT = 2.0


def _reply(data: dict, status: int = 200) -> Response:
    # WebUI offsets refer to UTF-16 code units; a fragment can end with a high surrogate.
    raw = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")
    return Response(raw, media_type="application/json", status_code=status,
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


async def _read_json(request: Request, limit: int) -> dict:
    body = bytearray()
    async with asyncio.timeout(10):
        async for chunk in request.stream():
            if len(chunk) > limit - len(body):
                raise ArchiveError(413, "live_request_too_large")
            body.extend(chunk)
    try:
        return _json(body)
    except ArchiveError:
        raise ArchiveError(400, "invalid_live_request") from None


def _identifier(value, limit=256) -> bool:
    return (isinstance(value, str) and 0 < len(value) <= limit and "\0" not in value
            and not any(0xd800 <= ord(c) <= 0xdfff for c in value))


def _read_query(archive_id, message, cursor, wait, body_only=False) -> dict:
    if archive_id is not None and (not isinstance(archive_id, str) or not _ARCHIVE_ID.fullmatch(archive_id)):
        raise AdminError(404, "session_not_found")
    if (type(body_only) is not bool or body_only and message is None
            or message is not None and (not archive_id or not _identifier(message))
            or cursor is not None and not _identifier(cursor, 4096)):
        raise AdminError(400, "invalid_live_query")
    try:
        timeout = float(wait)
        if isinstance(wait, bool) or not math.isfinite(timeout) or not 0 <= timeout <= _MAX_WAIT:
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        raise AdminError(400, "invalid_live_query") from None
    return {"archiveId": archive_id, "messageId": message, "cursor": cursor, "wait": timeout, "bodyOnly": body_only}


async def _visible_result(path: Path, archive_id: str | None, result: dict) -> dict:
    """A long poll can start before an administrator deletes an active conversation."""
    if archive_id is not None:
        states = await run_in_threadpool(live_archive_states, path, [archive_id])
        state = states.get(archive_id)
        if state is None or (result.get("epoch") is not None and result["epoch"] != state[0]):
            raise AdminError(404, "session_not_found")
    else:
        rows = result["sessions"]
        if rows:
            states = await run_in_threadpool(live_archive_states, path, [row["id"] for row in rows])
            result = {**result, "sessions": [row for row in rows if row["id"] in states
                                             and states[row["id"]][0] == row["epoch"]]}
    return result


@asynccontextmanager
async def live_reservation_cleanup(path: Path):
    async def sweep():
        while True:
            try:
                await run_in_threadpool(expire_live_reservations, path)
            except (ArchiveError, sqlite3.Error, OSError):
                pass  # An unavailable archive must not interrupt model serving.
            await asyncio.sleep(60)

    task = asyncio.create_task(sweep())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def gateway_live_routes(path: Path, origins, secret: str, *, run_id: str = "",
                        recent: deque[dict] | None = None) -> list[Route]:
    hub = LiveHub(run_id=run_id)
    withdrawals = LiveRemovalFence()
    allowed = frozenset(origins)
    writers = asyncio.Semaphore(12)
    readers = asyncio.Semaphore(64)
    admitted = deque()
    checked_leases = OrderedDict()

    def remember_lease(archive_id, now):
        # Record only verified IDs. Eviction simply makes the next frame check SQLite.
        while checked_leases and (len(checked_leases) >= 256 or next(iter(checked_leases.values())) <= now):
            checked_leases.popitem(last=False)
        checked_leases[archive_id] = now + LIVE_LEASE_REFRESH / 2
        checked_leases.move_to_end(archive_id)

    async def confirm(archive_id: str, epoch: int, message_ids: list[str]) -> dict[str, str]:
        if not message_ids:
            return {}
        published = await run_in_threadpool(published_message_hashes, path, archive_id, epoch, message_ids)
        hub.confirm(archive_id, published)
        return published

    async def touch(archive_id, source, conv, epoch):
        try:
            await run_in_threadpool(touch_live_archive, path, source, conv, epoch, archive_id)
        except ArchiveError as exc:
            # A different source cannot evict the authenticated writer's buffer.
            if exc.status == 410 and hub.matches(archive_id, source, conv, epoch):
                hub.forget(archive_id)
                checked_leases.pop(archive_id, None)
            raise

    async def publish(request: Request) -> Response:
        try:
            source = archive_request_source(request, allowed)
            now = monotonic()
            while admitted and now - admitted[0] >= 1:
                admitted.popleft()
            if writers.locked() or len(admitted) >= 1024:
                raise ArchiveError(429, "live_busy")
            admitted.append(now)
            async with writers:
                frame = await _read_json(request, 2 * 1024 * 1024)
                conv, epoch, archive_id = frame.get("convId"), frame.get("epoch"), frame.get("archiveId")
                if (not _identifier(conv) or type(epoch) is not int or not 1 <= epoch <= MAX_SAFE_INT
                        or archive_id is not None and
                        (not isinstance(archive_id, str) or not _ARCHIVE_ID.fullmatch(archive_id))):
                    raise ArchiveError(400, "invalid_live_request")
                op = frame.get("op")
                if run_id and frame.get("run", run_id) != run_id:
                    raise ArchiveError(410, "live_generation_withdrawn")
                if op == "start":
                    validate_start(frame)
                    scope = (source, conv, epoch, frame["messageId"])
                    with withdrawals.starting(scope, frame["generation"]) as claim:
                        if claim.withdrawn_by is not None and archive_id is None:
                            raise ArchiveError(410, "live_generation_withdrawn")
                        if archive_id is None:
                            archive_id = await run_in_threadpool(reserve_live_archive, path, source, conv, epoch)
                        else:
                            await touch(archive_id, source, conv, epoch)
                        remember_lease(archive_id, now)
                        if claim.withdrawn_by is not None:
                            # The discovery of the canonical ID must not publish even one stale preview frame.
                            removal = {**frame, "generation": claim.withdrawn_by, "op": "remove", "seq": 0}
                            return _reply(hub.publish(archive_id, source, conv, epoch, removal))
                elif op not in ("patch", "reset", "ping", "finish", "interrupt", "remove", "gap"):
                    raise ArchiveError(400, "invalid_live_request")
                elif op == "remove" and archive_id is None:
                    # Native deletion can outlive its producer. Resolve only an existing incarnation.
                    generation, message = frame.get("generation"), frame.get("messageId")
                    if (not _identifier(message) or type(generation) is not int or not 1 <= generation <= MAX_SAFE_INT
                            or type(frame.get("seq")) is not int or frame["seq"] != 0):
                        raise ArchiveError(400, "invalid_live_request")
                    cancelled = frame.get("run", hub.run) == hub.run and withdrawals.withdraw(
                        (source, conv, epoch, message), generation)
                    archive_id = await run_in_threadpool(lookup_live_archive, path, source, conv, epoch)
                    if archive_id is None:
                        raise ArchiveError(410, "live_generation_withdrawn" if cancelled else "archive_deleted")
                elif archive_id is None:
                    raise ArchiveError(400, "invalid_live_request")
                elif checked_leases.get(archive_id, 0) <= now or not hub.matches(archive_id, source, conv, epoch):
                    await touch(archive_id, source, conv, epoch)
                    remember_lease(archive_id, now)
                result = hub.publish(archive_id, source, conv, epoch, frame)
                message = frame["messageId"]
                if (op in {"ping", "finish"} and not result["superseded"] and not result["resetRequired"]
                        and not result["archived"] and hub.current_final(archive_id, message, frame["generation"])):
                    published = await confirm(archive_id, epoch, [message])
                    # The same message may have acquired a different writer while SQLite was read.
                    final = hub.current_final(archive_id, message, frame["generation"])
                    if final and message in published and hub.matches(archive_id, source, conv, epoch):
                        result["publishedSha"] = published[message]
                        result["archived"] = published[message] == final
                return _reply(result)
        except (ArchiveError, AdminError) as exc:
            return _reply({"error": exc.code}, exc.status)
        except (TimeoutError, ClientDisconnect):
            return _reply({"error": "live_request_interrupted"}, 408)
        except (sqlite3.Error, OSError):
            return _reply({"error": "live_unavailable"}, 503)

    def authorized_peer(request: Request) -> bool:
        keys = request.headers.getlist(LIVE_KEY_HEADER)
        return bool(request.client and request.client.host in {"127.0.0.1", "::1"}
                    and len(keys) == 1 and keys[0].isascii() and hmac.compare_digest(keys[0], secret)
                    and not any(k in request.headers for k in ("origin", "sec-fetch-site", "forwarded"))
                    and not any(k.startswith("x-forwarded-") for k in request.headers))

    async def activity(request: Request) -> Response:
        if not authorized_peer(request):
            return _reply({"error": "live_private"}, 403)
        state = request.app.state
        registry = state.proxy.registry
        if state.writes.draining or state.writes.closed:
            return _reply({"error": "maintenance"}, 503)
        grant = {}
        if request.method == "POST":
            waves = request.headers.getlist(WAVE_HEADER)
            leases = request.headers.getlist(LEASE_HEADER)
            spare = request.headers.getlist(SPARE_HEADER)
            if (not leases and not waves or len(waves) > 1
                    or waves and not re.fullmatch("-?[1-9][0-9]{0,18}", waves[0])
                    or request.headers.get("content-length") != "0" or "transfer-encoding" in request.headers):
                return _reply({"error": "invalid_wave"}, 400)
            if leases:
                if len(leases) != 1 or spare or len(leases[0]) > 32768:
                    return _reply({"error": "invalid_lease"}, 400)
                try:
                    grant = state.proxy.handoff.lease(int(waves[0]) if waves else 0, json.loads(leases[0]))
                except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                    return _reply({"error": "invalid_lease"}, 400)
            elif spare:
                if len(spare) != 1 or not re.fullmatch("[a-f0-9]{64}", spare[0]) or int(waves[0]) <= 0:
                    return _reply({"error": "invalid_wave"}, 400)
                state.proxy.handoff.offer(int(waves[0]), spare[0])
            else:
                state.proxy.handoff.observe(int(waves[0]))
        return _reply({**state.proxy.main_slots.snapshot(), **state.writes.business_snapshot(), **grant,
                       "routeGeneration": registry.generation if registry else 0})

    async def recent_requests(request: Request) -> Response:
        # The supervisor makes a direct GET to a numeric loopback address. Refuse
        # proxy, browser, cookie and body headers even if a tunnel terminates locally.
        headers = request.headers
        allowed_headers = {"host", "accept", "accept-encoding", "connection", "user-agent", LIVE_KEY_HEADER.lower()}
        if (not authorized_peer(request) or any(key not in allowed_headers for key in headers)
                or len(headers.getlist("host")) != 1
                or not re.fullmatch(r"(?:127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", headers["host"])):
            return _reply({"error": "live_private"}, 403)
        if request.method != "GET" or request.scope.get("query_string"):
            return _reply({"error": "invalid_live_request"}, 400)
        writes = request.app.state.writes
        if writes.draining or writes.closed:
            return _reply({"error": "maintenance"}, 503)
        return _reply({"requests": list(recent)})

    async def read(request: Request) -> Response:
        try:
            if not authorized_peer(request):
                raise ArchiveError(403, "live_private")
            if readers.locked():
                raise ArchiveError(429, "live_busy")
            async with readers:
                data = await _read_json(request, 8192)
                if set(data) - {"bodyOnly"} != {"archiveId", "messageId", "cursor", "wait"}:
                    raise AdminError(400, "invalid_live_query")
                query = _read_query(data["archiveId"], data["messageId"], data["cursor"], data["wait"],
                                    data.get("bodyOnly", False))
                archive_id = query["archiveId"]
                epoch = hub.epoch(archive_id) if archive_id is not None else None
                if epoch is not None:
                    await confirm(archive_id, epoch, hub.read_finals(archive_id, query["messageId"],
                                                                     include_session=not query["bodyOnly"]))
                result = await while_connected(request, hub.read(archive_id, query["messageId"], query["cursor"],
                                                                 wait=query["wait"], body_only=query["bodyOnly"]))
                if epoch is not None:
                    result = {**result, "epoch": epoch}
                return _reply(result)
        except (ArchiveError, AdminError) as exc:
            return _reply({"error": exc.code}, exc.status)
        except (TimeoutError, ClientDisconnect):
            return _reply({"error": "live_request_interrupted"}, 408)
        except (sqlite3.Error, OSError):
            return _reply({"error": "live_unavailable"}, 503)

    routes = [
        Route(_SOURCE_PATH, publish, methods=["POST"]), Route(LIVE_READ_PATH, read, methods=["POST"]),
        Route(ACTIVITY_PATH, activity, methods=["GET", "POST"]),
    ]
    if recent is not None:
        routes.append(Route(RECENT_REQUESTS_PATH, recent_requests, methods=["GET"]))
    return routes


def admin_live_routes(path: Path, peer, auth, cookie_name: str) -> list[Route]:
    readers = asyncio.Semaphore(64)

    async def live(request: Request) -> Response:
        try:
            params = request.query_params
            if (not set(params).issubset({"message", "cursor", "wait", "bodyOnly"})
                    or len(params.multi_items()) != len(params) or params.get("bodyOnly", "0") not in {"0", "1"}):
                raise AdminError(400, "invalid_live_query")
            archive_id = request.path_params.get("session_id")
            query = _read_query(archive_id, params.get("message"), params.get("cursor"),
                                params.get("wait", _MAX_WAIT), params.get("bodyOnly") == "1")
            if peer is None:
                raise AdminError(503, "live_unavailable")
            if readers.locked():
                raise AdminError(429, "live_busy")
            async with readers:
                result = await while_connected(request, peer.read(query))
                result = await _visible_result(path, archive_id, result)
                if auth.session(request.cookies.get(cookie_name)) is None:
                    raise AdminError(401, "login_required")
                return _reply(result)
        except ArchiveError as exc:
            raise AdminError(exc.status, exc.code) from None
        except ClientDisconnect:
            return Response(status_code=204)
        except (OSError, sqlite3.Error):
            raise AdminError(503, "live_unavailable") from None

    return [Route(API_PATH + "/sessions/live", live), Route(API_PATH + "/sessions/{session_id}/live", live)]
