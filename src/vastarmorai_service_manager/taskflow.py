"""Record the lifetime of one user intent in the supported, same-origin chat UI."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sqlite3
import time
import uuid
from collections.abc import Collection
from contextlib import closing
from pathlib import Path

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .request_gate import Writes
from .state import checked_database


_TOKEN = re.compile(r"[0-9a-f]{64}")
_MINUTE = 60_000
_DAY = 24 * 60 * _MINUTE


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def _database_path(path: Path) -> Path:
    try:
        return checked_database(path)
    except (ValueError, OSError) as exc:
        raise sqlite3.OperationalError("Task database unavailable") from exc


def _initialize(path: Path) -> None:
    _database_path(path).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with closing(sqlite3.connect(_database_path(path))) as db, db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS webui_tasks (
                id TEXT PRIMARY KEY,
                token_hash BLOB NOT NULL UNIQUE,
                started INTEGER NOT NULL,
                inference_started INTEGER,
                generated INTEGER,
                ended INTEGER,
                elapsed INTEGER,
                state TEXT NOT NULL DEFAULT 'running'
            );
            CREATE INDEX IF NOT EXISTS webui_task_age ON webui_tasks(started);
            CREATE INDEX IF NOT EXISTS webui_task_duration ON webui_tasks(state, elapsed);
            CREATE INDEX IF NOT EXISTS webui_task_pending ON webui_tasks(state, started, ended)
                WHERE state IN ('running','finishing');
            CREATE TABLE IF NOT EXISTS webui_task_maintenance (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), last_cleanup INTEGER NOT NULL
            );
        """)
        # A pre-release database may already contain completed tasks. Serialize the
        # column migration with the other process that opens this store (admin/gateway).
        if "inference_started" not in {row[1] for row in db.execute("PRAGMA table_info(webui_tasks)")}:
            db.execute("BEGIN IMMEDIATE")
            if "inference_started" not in {row[1] for row in db.execute("PRAGMA table_info(webui_tasks)")}:
                db.execute("ALTER TABLE webui_tasks ADD COLUMN inference_started INTEGER")
                db.execute("UPDATE webui_tasks SET inference_started=generated WHERE generated IS NOT NULL")
                db.execute("DROP INDEX IF EXISTS webui_task_unverified")
        db.execute("""CREATE INDEX IF NOT EXISTS webui_task_unobserved ON webui_tasks(started)
                      WHERE inference_started IS NULL""")


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("ascii")).digest()


def record_generation(usage_db: Path, token: str, *, final: bool = True) -> str | None:
    """Record evidence from a real model response. Only a final stop can verify completion."""
    if not isinstance(token, str) or not _TOKEN.fullmatch(token):
        return
    now = _now_ms()
    with closing(sqlite3.connect(_database_path(usage_db), timeout=1)) as db, db:
        if not final:
            result = db.execute("""UPDATE webui_tasks SET inference_started=? WHERE token_hash=?
                                  AND inference_started IS NULL AND state IN ('running','finishing')
                                  RETURNING id""", (now, _digest(token))).fetchone()
        else:
            # The browser may finish while the gateway is finalizing the upstream response.
            result = db.execute("""
                UPDATE webui_tasks SET inference_started=coalesce(inference_started, ?), generated = ?,
                    state = CASE WHEN state = 'finishing' AND abs(ended - ?) <= 10000
                                 THEN 'completed' ELSE state END
                WHERE token_hash = ? AND state IN ('running', 'finishing')
                RETURNING id
            """, (now, now, now, _digest(token))).fetchone()
        return result[0] if result else None


def _expire_tasks(path: Path, writes: Writes) -> None:
    """A queued finish or heartbeat cancels expiry. Retire leases only after commit."""
    try:
        with closing(sqlite3.connect(_database_path(path), timeout=1)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            with writes.task_commit:
                stale = writes.stale_tasks()
                if not stale:
                    return
                now = _now_ms()
                db.executemany("""UPDATE webui_tasks SET state='incomplete', ended=?, elapsed=max(0, ?-started)
                                  WHERE id=? AND state='running'""", ((now, now, key) for key in stale))
                db.commit()
                with writes.condition:
                    for key in stale:
                        writes.tasks.pop(key, None)
                    writes.condition.notify_all()
    except sqlite3.Error as exc:
        raise RuntimeError("失联任务尚未完成持久化") from exc


def _store(path: Path, data: dict, starting: bool, writes: Writes | None = None,
           heartbeat: bool = False) -> int:
    now = _now_ms()
    identifier, digest = data["id"], _digest(data["token"])
    with closing(sqlite3.connect(_database_path(path), timeout=1)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if heartbeat:
            if not db.execute("""SELECT 1 FROM webui_tasks
                                 WHERE id=? AND token_hash=? AND state='running'""",
                              (identifier, digest)).fetchone():
                return 404
            if writes:
                writes.commit_task(identifier, True, db.commit)
            return 204
        if starting:
            match = db.execute("SELECT token_hash FROM webui_tasks WHERE id=?", (identifier,)).fetchone()
            if match:
                return 204 if digest == match[0] else 409
            # Bound anonymous starts even when the caller never runs a model.
            if db.execute("SELECT COUNT(*) FROM webui_tasks WHERE started>=?", (now - _MINUTE,)).fetchone()[0] >= 240:
                return 429
            cleanup = db.execute("""INSERT INTO webui_task_maintenance VALUES(1,?)
                ON CONFLICT(singleton) DO UPDATE SET last_cleanup=excluded.last_cleanup
                WHERE last_cleanup<=? OR last_cleanup>?""", (now, now - _MINUTE, now))
            removed = ()
            if cleanup.rowcount:
                # Tool approvals may stay pending indefinitely after the first visible model turn.
                removed = tuple(row[0] for row in db.execute(
                    "DELETE FROM webui_tasks WHERE inference_started IS NULL AND started<? RETURNING id",
                    (now - _DAY,),
                ))
                db.execute("""UPDATE webui_tasks SET state='incomplete'
                    WHERE state='finishing' AND ended<?""", (now - 10_000,))
            if db.execute("SELECT COUNT(*) FROM webui_tasks WHERE inference_started IS NULL").fetchone()[0] >= 4096:
                status = 429
            else:
                try:
                    db.execute("INSERT INTO webui_tasks(id,token_hash,started) VALUES(?,?,?)",
                               (identifier, digest, now))
                    status = 204
                except sqlite3.IntegrityError:
                    status = 409
            if writes:
                writes.commit_task(identifier if status == 204 else None, True, db.commit, removed)
            return status
        row = db.execute("SELECT started,generated,state FROM webui_tasks WHERE id=? AND token_hash=?",
                         (identifier, digest)).fetchone()
        if not row:
            return 404
        started, generated, previous = row
        if previous != "running":
            return 204
        duration = now - started
        status = data["state"]
        if status == "completed":
            # Server timestamps establish the interval. A large disagreement
            # after a reload, suspended clock or late delivery is inconclusive.
            tolerance = min(30_000, 5_000 + max(0, duration) // 1000)
            if duration < 0 or abs(duration - data["elapsedMs"]) > tolerance:
                status = "incomplete"
            elif generated is None or abs(now - generated) > 30_000:
                status = "finishing"
        db.execute("UPDATE webui_tasks SET state=?,ended=?,elapsed=? WHERE id=?",
                   (status, now, max(0, duration), identifier))
        if writes:
            writes.commit_task(identifier, False, db.commit)
        return 204


def task_summary(usage_db: Path) -> dict:
    _initialize(usage_db)
    with closing(sqlite3.connect(_database_path(usage_db), timeout=1)) as db:
        row = db.execute("""
            SELECT MAX(CASE WHEN state='completed' THEN elapsed END),
                   COUNT(CASE WHEN state='completed' THEN 1 END),
                   COUNT(CASE WHEN state IN ('cancelled','failed','incomplete','finishing') THEN 1 END)
            FROM webui_tasks
        """).fetchone()
    return {"longestTaskMs": row[0], "completedTasks": row[1], "incompleteTasks": row[2]}


def _valid(data: object, starting: bool) -> bool:
    fields = {"id", "token"} if starting else {"id", "token", "state", "elapsedMs"}
    if not isinstance(data, dict) or set(data) != fields:
        return False
    if not isinstance(data["token"], str) or not _TOKEN.fullmatch(data["token"]):
        return False
    try:
        identifier = uuid.UUID(data["id"]) if isinstance(data["id"], str) else None
    except ValueError:
        return False
    if not identifier or identifier.version != 4 or str(identifier) != data["id"]:
        return False
    return starting or (
        isinstance(data["state"], str) and data["state"] in {"completed", "cancelled", "failed", "incomplete"}
        and type(data["elapsedMs"]) is int and 0 <= data["elapsedMs"] <= 2**53 - 1
    )


def task_routes(usage_db: Path, origins: Collection[str], *, writes: Writes | None = None) -> list[Route]:
    """Task capabilities are accepted only from the configured chat origins."""
    if writes:
        writes.expire = lambda: _expire_tasks(usage_db, writes)
    allowed = frozenset(origins)
    # Telemetry storage can be temporarily unavailable during startup. Retry
    # on an actual task without preventing the chat gateway from listening.
    ready = False
    initialization = asyncio.Lock()

    async def handle(request: Request) -> Response:
        nonlocal ready
        if request.headers.get("origin") not in allowed:
            return Response(status_code=403)
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return Response(status_code=415)
        starting = request.url.path.endswith("/start")
        heartbeat = request.url.path.endswith("/heartbeat")
        try:
            content = bytearray()
            async with asyncio.timeout(5):
                async for chunk in request.stream():
                    if len(content) + len(chunk) > 1024:
                        return Response(status_code=413)
                    content.extend(chunk)
            data = json.loads(content)
        except (ValueError, RecursionError):
            return Response(status_code=400)
        except TimeoutError:
            return Response(status_code=408)
        if not _valid(data, starting or heartbeat):
            return Response(status_code=400)
        try:
            if not ready:
                async with initialization:
                    if not ready:
                        await run_in_threadpool(_initialize, usage_db)
                        ready = True
            status = await run_in_threadpool(_store, usage_db, data, starting, writes, heartbeat)
        except (sqlite3.Error, OSError):
            return JSONResponse({"error": "telemetry_unavailable"}, status_code=503)
        return Response(status_code=status, headers={"Cache-Control": "no-store"})

    return [Route("/vastarmorai/tasks/" + operation, handle, methods=["POST"])
            for operation in ("start", "heartbeat", "finish")]
