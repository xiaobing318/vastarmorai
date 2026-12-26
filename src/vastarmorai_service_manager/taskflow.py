"""Record the lifetime of one user intent in the supported, same-origin chat UI."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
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
from vastarmorai_mcp_runtime.paths import ordinary_path

from . import processes
from .request_gate import TaskClosed, Writes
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
                run_id TEXT NOT NULL DEFAULT '',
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
            CREATE TABLE IF NOT EXISTS webui_task_run (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                run_id TEXT NOT NULL, owner TEXT NOT NULL, closed INTEGER NOT NULL DEFAULT 0
            );
        """)
        # A pre-release database may already contain completed tasks. Serialize the
        # column migration with the other process that opens this store (admin/gateway).
        if not {"inference_started", "run_id"} <= {row[1] for row in db.execute("PRAGMA table_info(webui_tasks)")}:
            db.execute("BEGIN IMMEDIATE")
            names = {row[1] for row in db.execute("PRAGMA table_info(webui_tasks)")}
            if "inference_started" not in names:
                db.execute("ALTER TABLE webui_tasks ADD COLUMN inference_started INTEGER")
                db.execute("UPDATE webui_tasks SET inference_started=generated WHERE generated IS NOT NULL")
                db.execute("DROP INDEX IF EXISTS webui_task_unverified")
            if "run_id" not in names:
                db.execute("ALTER TABLE webui_tasks ADD COLUMN run_id TEXT NOT NULL DEFAULT ''")
        db.execute("""CREATE INDEX IF NOT EXISTS webui_task_unobserved ON webui_tasks(started)
                      WHERE inference_started IS NULL""")
        db.execute("""CREATE INDEX IF NOT EXISTS webui_task_abandoned ON webui_tasks(started)
                      WHERE inference_started IS NULL AND state='running'""")


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("ascii")).digest()


def _receipt(run_id: str, identifier: str, digest: bytes) -> str:
    """A read-only status receipt can follow the local message without its write capability."""
    return hmac.digest(digest, f"status/{run_id}/{identifier}".encode("ascii"), "sha256").hex()


def _interrupt(db: sqlite3.Connection, run_id: str) -> int:
    now = _now_ms()
    return db.execute("""
        UPDATE webui_tasks SET state='incomplete', ended=coalesce(ended,?),
            elapsed=coalesce(elapsed,max(0,?-started))
        WHERE run_id=? AND state IN ('running','finishing')
    """, (now, now, run_id)).rowcount


def _retire(db: sqlite3.Connection, run_id: str, owner: str) -> int:
    previous = json.loads(owner)
    if (not re.fullmatch("[a-f0-9]{32}", run_id) or not isinstance(previous, dict)
            or previous.get("name") != "gateway" or processes.identity_state(previous) != "dead"):
        raise RuntimeError("无法确认上次聊天网关已经退出，已保留任务记录")
    return _interrupt(db, run_id)


def retire_dead_run(path: Path, run_id: str) -> int:
    """Seal a killed gateway's tasks without touching an earlier or newer gateway."""
    try:
        path = _database_path(path)
        if not path.exists():
            return 0
        uri = ordinary_path(path).as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='webui_task_run'").fetchone():
                return 0
            row = db.execute("SELECT owner FROM webui_task_run WHERE singleton=1 AND run_id=? AND closed=0",
                             (run_id,)).fetchone()
            if not row:
                return 0
            interrupted = _retire(db, run_id, row[0])
            db.execute("UPDATE webui_task_run SET closed=1 WHERE singleton=1")
            return interrupted
    except sqlite3.Error as exc:
        raise RuntimeError("未能保存遗留聊天任务的中断状态") from exc


def activate_run(path: Path, run_id: str) -> int:
    """Claim this database before accepting HTTP. A different run ID alone proves no death."""
    if not re.fullmatch("[0-9a-f]{32}", run_id):
        raise ValueError("无效网关运行号")
    owner = processes.identity(os.getpid(), "gateway")
    _initialize(path)
    with closing(sqlite3.connect(_database_path(path))) as db, db:
        db.execute("BEGIN IMMEDIATE")
        prior = db.execute("SELECT run_id,owner FROM webui_task_run WHERE singleton=1").fetchone()
        interrupted = 0
        if prior:
            if prior[0] == run_id:
                raise RuntimeError("不能重复使用上次聊天网关的运行号")
            interrupted = _retire(db, *prior)
        db.execute("INSERT OR REPLACE INTO webui_task_run(singleton,run_id,owner) VALUES(1,?,?)",
                   (run_id, json.dumps(owner)))
        return interrupted


def _owns(db: sqlite3.Connection, run_id: str) -> bool:
    row = db.execute("SELECT run_id,closed FROM webui_task_run WHERE singleton=1").fetchone()
    return row == (run_id, 0) if row else not run_id


def _close_run(path: Path, writes: Writes) -> int:
    try:
        with closing(sqlite3.connect(_database_path(path), timeout=1)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            with writes.task_commit:
                if not _owns(db, writes.run_id):
                    raise RuntimeError("聊天任务运行归属已变化")
                interrupted = _interrupt(db, writes.run_id)
                db.execute("UPDATE webui_task_run SET closed=1 WHERE singleton=1")
                db.commit()
                with writes.condition:
                    writes.tasks.clear()
                    writes.condition.notify_all()
                return interrupted
    except sqlite3.Error as exc:
        raise RuntimeError("未能保存聊天任务中断状态") from exc


def _status(path: Path, data: dict, writes: Writes | None) -> dict | None:
    run_id = writes.run_id if writes else ""
    with closing(sqlite3.connect(_database_path(path), timeout=1)) as db:
        db.execute("BEGIN")
        row = db.execute("SELECT run_id,state,token_hash FROM webui_tasks WHERE id=?", (data["id"],)).fetchone()
        if not row:
            return None
        owner, status, digest = row
        if "token" in data:
            if not hmac.compare_digest(digest, _digest(data["token"])):
                return None
        elif data["runId"] != owner or not hmac.compare_digest(data["receipt"], _receipt(owner, data["id"], digest)):
            return None
        return {"state": status, "runId": owner, "current": owner == run_id and _owns(db, run_id)}


def generation_allowed(path: Path, token: str, writes: Writes) -> bool:
    if not _TOKEN.fullmatch(token) or writes.stopping:
        return False
    with closing(sqlite3.connect(_database_path(path), timeout=1)) as db:
        db.execute("BEGIN")
        return _owns(db, writes.run_id) and bool(db.execute(
            "SELECT 1 FROM webui_tasks WHERE token_hash=? AND run_id=? AND state='running'",
            (_digest(token), writes.run_id)).fetchone())


def record_generation(usage_db: Path, token: str, *, final: bool = True, writes: Writes | None = None) -> str | None:
    """Record evidence from a real model response. Only a final stop can verify completion."""
    if not isinstance(token, str) or not _TOKEN.fullmatch(token):
        return
    run_id = writes.run_id if writes else ""
    with closing(sqlite3.connect(_database_path(usage_db), timeout=1)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if not _owns(db, run_id) or writes and not writes.allows_task(False):
            return None
        now = _now_ms()
        if not final:
            result = db.execute("""UPDATE webui_tasks SET inference_started=? WHERE token_hash=?
                                  AND run_id=? AND inference_started IS NULL AND state IN ('running','finishing')
                                  RETURNING id""", (now, _digest(token), run_id)).fetchone()
        else:
            # The browser may finish while the gateway is finalizing the upstream response.
            result = db.execute("""
                UPDATE webui_tasks SET inference_started=coalesce(inference_started, ?), generated = ?,
                    state = CASE WHEN state = 'finishing' AND abs(ended - ?) <= 10000
                                 THEN 'completed' ELSE state END
                WHERE token_hash = ? AND run_id = ? AND state IN ('running', 'finishing')
                RETURNING id
            """, (now, now, now, _digest(token), run_id)).fetchone()
        return result[0] if result else None


def _expire_tasks(path: Path, writes: Writes) -> None:
    """A queued finish or heartbeat cancels expiry. Retire leases only after commit."""
    try:
        with closing(sqlite3.connect(_database_path(path), timeout=1)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            with writes.task_commit:
                if not _owns(db, writes.run_id):
                    raise RuntimeError("聊天任务运行归属已变化")
                stale = writes.stale_tasks()
                if not stale:
                    return
                now = _now_ms()
                db.executemany("""UPDATE webui_tasks SET state='incomplete', ended=?, elapsed=max(0, ?-started)
                                  WHERE id=? AND run_id=? AND state='running'""",
                               ((now, now, key, writes.run_id) for key in stale))
                db.commit()
                with writes.condition:
                    for key in stale:
                        writes.tasks.pop(key, None)
                    writes.condition.notify_all()
    except sqlite3.Error as exc:
        raise RuntimeError("失联任务尚未完成持久化") from exc


def _store(path: Path, data: dict, starting: bool, writes: Writes | None = None,
           heartbeat: bool = False) -> int:
    run_id = writes.run_id if writes else ""
    identifier, digest = data["id"], _digest(data["token"])
    with closing(sqlite3.connect(_database_path(path), timeout=1)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if writes and writes.stopping and not writes.allows_task(starting or heartbeat):
            return 503
        if not _owns(db, run_id):
            return 409 if starting else 404
        now = _now_ms()
        if heartbeat:
            if not db.execute("""SELECT 1 FROM webui_tasks
                                 WHERE id=? AND token_hash=? AND run_id=? AND state='running'""",
                              (identifier, digest, run_id)).fetchone():
                return 404
            if writes:
                writes.commit_task(identifier, True, db.commit)
            return 204
        if starting:
            match = db.execute("SELECT token_hash,run_id,state FROM webui_tasks WHERE id=?", (identifier,)).fetchone()
            if match:
                return 204 if match == (digest, run_id, "running") else 409
            # Bound anonymous starts even when the caller never runs a model.
            if db.execute("SELECT COUNT(*) FROM webui_tasks WHERE started>=?", (now - _MINUTE,)).fetchone()[0] >= 240:
                return 429
            cleanup = db.execute("""INSERT INTO webui_task_maintenance VALUES(1,?)
                ON CONFLICT(singleton) DO UPDATE SET last_cleanup=excluded.last_cleanup
                WHERE last_cleanup<=? OR last_cleanup>?""", (now, now - _MINUTE, now))
            removed = ()
            if cleanup.rowcount:
                # Expire abandoned starts only. An interrupted prefill has no inference
                # timestamp either, but its terminal receipt must still reject replays.
                removed = tuple(row[0] for row in db.execute(
                    """DELETE FROM webui_tasks WHERE inference_started IS NULL AND state='running'
                       AND run_id=? AND started<? RETURNING id""",
                    (run_id, now - _DAY),
                ))
                db.execute("""UPDATE webui_tasks SET state='incomplete'
                    WHERE run_id=? AND state='finishing' AND ended<?""", (run_id, now - 10_000))
            unobserved = db.execute("""SELECT COUNT(*) FROM webui_tasks
                                     WHERE inference_started IS NULL AND started>=?""", (now - _DAY,))
            if unobserved.fetchone()[0] >= 4096:
                status = 429
            else:
                try:
                    db.execute("INSERT INTO webui_tasks(id,token_hash,started,run_id) VALUES(?,?,?,?)",
                               (identifier, digest, now, run_id))
                    status = 204
                except sqlite3.IntegrityError:
                    status = 409
            if writes:
                writes.commit_task(identifier if status == 204 else None, True, db.commit, removed)
            return status
        row = db.execute("SELECT started,generated,state FROM webui_tasks WHERE id=? AND token_hash=? AND run_id=?",
                         (identifier, digest, run_id)).fetchone()
        if not row:
            return 404
        started, generated, previous = row
        if previous != "running":
            return 204
        duration = now - started
        status = data["state"]
        if writes and writes.stopping and status == "failed":
            status = "incomplete"
        if status == "completed":
            # Server timestamps establish the interval. A large disagreement
            # after a reload, suspended clock or late delivery is inconclusive.
            tolerance = min(30_000, 5_000 + max(0, duration) // 1000)
            if duration < 0 or abs(duration - data["elapsedMs"]) > tolerance:
                status = "incomplete"
            elif generated is None or abs(now - generated) > 30_000:
                status = "finishing"
        db.execute("UPDATE webui_tasks SET state=?,ended=?,elapsed=? WHERE id=? AND run_id=?",
                   (status, now, max(0, duration), identifier, run_id))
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
        writes.interrupt = lambda: _close_run(usage_db, writes)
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
        checking = request.url.path.endswith("/status")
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
        receipt = (checking and isinstance(data, dict) and set(data) == {"id", "runId", "receipt"}
                   and isinstance(data["runId"], str) and re.fullmatch("[a-f0-9]{32}", data["runId"]))
        fields = {"id": data["id"], "token": data["receipt"]} if receipt else data
        if not _valid(fields, starting or heartbeat or checking):
            return Response(status_code=400)
        headers = {"Cache-Control": "no-store"}
        try:
            if not ready:
                async with initialization:
                    if not ready:
                        await run_in_threadpool(_initialize, usage_db)
                        ready = True
            if checking:
                result = await run_in_threadpool(_status, usage_db, data, writes)
                if not result:
                    return Response(status_code=404, headers=headers)
                return JSONResponse(result, headers=headers)
            status = await run_in_threadpool(_store, usage_db, data, starting, writes, heartbeat)
        except TaskClosed:
            status = 503
        except (sqlite3.Error, OSError):
            return JSONResponse({"error": "telemetry_unavailable"}, status_code=503)
        if status == 503:
            request.state.taskClosed = True
            headers["X-Vastarmor-Gate"] = "stopping"
            return JSONResponse({"error": "stopping"}, status_code=503, headers=headers)
        if writes and writes.run_id and status == 204:
            headers["X-Vastarmor-Run"] = writes.run_id
            if starting:
                headers["X-Vastarmor-Receipt"] = _receipt(writes.run_id, data["id"], _digest(data["token"]))
        return Response(status_code=status, headers=headers)

    return [Route("/vastarmorai/tasks/" + operation, handle, methods=["POST"])
            for operation in ("start", "heartbeat", "finish", "status")]
