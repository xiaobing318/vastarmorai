"""Wait for the active profile's own worker to finish before requesting a normal stop."""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time

from vastarmorai_mcp_materials import database
from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path

from .. import lifecycle_gate, processes, state
from . import ownership


REQUEST = "materials-import-stop.json"
_BUSY = "资料任务、批次、候选版本或回执尚未完成落库，请先在原实例处理"
_CHANGED = "资料库或运行实例已变化，请重新检查后再导入"
_LEASE_NS = 30_000_000_000


class _WebsiteSettlement(RuntimeError):
    """Only a running instance may finish an already verified queue settlement."""


def running(config: Path) -> dict | None:
    current = state.read_state(state.state_dir(config))
    if current is None:
        return None
    if (current.get("configPath") != str(config) or current.get("status") not in ("running", "degraded")
            or not re.fullmatch("[0-9a-f]{32}", str(current.get("runId")))
            or not isinstance(current.get("processes"), dict)
            or not processes.is_alive(current.get("supervisor"))):
        raise RuntimeError(_CHANGED)
    return current


def stopped(config: Path, run_id: str | None = None) -> None:
    from ..supervisor import live_records

    root = state.state_dir(config)
    if (state.read_state(root) is not None or checked_path(root / "stop-request.json").exists()
            or lifecycle_gate.maintenance_pending()):
        raise RuntimeError("服务尚未停止或正在维护，暂时无法导入")
    last = state.read_json(root / "last-run.json")
    if run_id and (not last or last.get("runId") != run_id or last.get("status") != "stopped"):
        raise RuntimeError("无法核对原运行实例的正常停机记录")
    if last is not None:
        try:
            if (last.get("configPath") == str(config) and not last.get("cleanupError")
                    and last.get("status") in ("stopped", "failed") and last.get("supervisor")
                    and isinstance(last.get("processes"), dict) and not live_records(last)):
                return
        except (TypeError, AttributeError, KeyError):
            pass
        raise RuntimeError("无法确认原实例和子进程已停止且完成落库")


@contextmanager
def queue_reader(queue: Path, uid: str):
    """Use the same read-only, owner-checked snapshot for preflight and final reconciliation."""
    from .knowledge_intake import _owner, check_format

    owner = _owner(queue, uid)
    uri = ordinary_path(queue).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=.2)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        check_format(db)
        if db.execute("SELECT * FROM owner").fetchall() != [owner] or _owner(queue, uid) != owner:
            raise ValueError("无法核实录入队列归属")
        yield db
        if _owner(queue, uid) != owner:
            raise ValueError("无法核实录入队列归属")


def _publication(db, uid, prior=None):
    """Compare sealed publication state across the independent queue read."""
    from . import repository

    head = database.read_head(db)
    if head.uuid != uid:
        raise RuntimeError(_CHANGED)
    try:
        unsettled = any(json.loads(row[0]) for row in db.execute(
            "SELECT content FROM maintenance WHERE name IN "
            "('localKnowledgeReceipts','localKnowledgeReviewTransfers','missingDraft','unconfirmed')"))
        current = head, repository.website_receipts(db), unsettled
        if prior and current != prior:
            repository.knowledge_state(db)
            raise _WebsiteSettlement(_BUSY)
        return current
    except ValueError as exc:
        raise RuntimeError(_BUSY) from exc


def _queue_busy(path: Path, prior) -> bool:
    from . import website_drafts
    from .knowledge_intake import _queue

    uid = prior[0].uuid
    queue = _queue(path, uid)
    if not queue.exists():
        if checked_path(queue.with_suffix(".preview.json")).exists() or queue.with_name(queue.name + "-journal").exists():
            raise ValueError("缺少与预览限制匹配的原队列")
        return False
    with queue_reader(queue, uid) as db:
        jobs = {row[0] for row in db.execute("SELECT DISTINCT status FROM jobs")}
        batches = {row[0] for row in db.execute("SELECT DISTINCT status FROM batches")}
        if (jobs - {"completed", "cancelled", "queued", "running"}
                or batches - {"completed", "cancelled", "kept", "open", "cancelling"}):
            raise RuntimeError("录入存在暂存、暂停、失败或冲突，请先在原实例处理")
        if jobs & {"queued", "running"} or "cancelling" in batches:
            return True
        if "open" in batches or db.execute(
                "SELECT 1 FROM job_intents UNION ALL SELECT 1 FROM batch_intents LIMIT 1").fetchone():
            raise RuntimeError(_BUSY)
        try:
            snapshot = website_drafts.read(db)
        except ValueError as exc:
            raise RuntimeError(_BUSY) from exc
    if snapshot.active or snapshot.trials or snapshot.settled:
        with database.reader(path, timeout=.2) as db:
            _, proofs, _ = _publication(db, uid, prior)
            try:
                pending = website_drafts.busy(db, snapshot, proofs)
            except ValueError as exc:
                raise RuntimeError(_BUSY) from exc
            if snapshot.settled or snapshot.activated:
                raise _WebsiteSettlement(_BUSY)
            return pending
    return False


def busy(path: Path, uid: str | None) -> bool:
    """Read both durable sides. Never open Intake._db or repair a candidate on a preflight."""
    if not uid:
        if path.exists() or ownership.registration(path) is not None:
            raise RuntimeError(_CHANGED)
        return False
    with database.reader(path, timeout=.2) as db:
        prior = _publication(db, uid)
        tasks = {row[0] for row in db.execute(
            "SELECT DISTINCT status FROM tasks WHERE status='running' OR finished IS NULL")}
        if tasks - {"running"}:
            raise RuntimeError("资料任务缺少结束记录，请先在原实例处理")
        states = {row[0] for row in db.execute(
            "SELECT DISTINCT state FROM review_operations WHERE state NOT IN ('done','aborted','expired')")}
        if states - {"queued", "processing"}:
            raise RuntimeError("审核存在未提交、失败或冲突，请先处理")
    queue = _queue_busy(path, prior)
    if tasks or states or queue:
        return True
    head, website, unsettled = prior
    if head.pending is not None or unsettled or website:
        with database.reader(path, timeout=.2) as db:
            _publication(db, uid, prior)
        raise RuntimeError(_BUSY)
    return False


def pending_import_stop(manager) -> dict | None:
    """A valid import lease can be waiting for existing writes before admission closes."""
    entry = state.read_json(manager.directory / REQUEST)
    if (not entry or entry.get("error") or entry.get("runId") != manager.run_id
            or not re.fullmatch("[0-9a-f]{32}", str(entry.get("token")))
            or type(entry.get("expires")) is not int or entry["expires"] < time.monotonic_ns()
            or not processes.is_alive(entry.get("owner"))):
        return None
    return entry


def poll_import_stop(manager) -> None:
    """Only the supervisor may close admission, after existing workers have released their slots."""
    request = manager.directory / REQUEST
    if not manager.preparation or not request.exists():
        return
    writes = manager.preparation.writes
    try:
        with state.LauncherLock(manager.root, timeout=0):
            entry = pending_import_stop(manager)
            if not entry or manager.preparation.request or lifecycle_gate.maintenance_pending():
                return
            with writes.condition:
                if writes.failed or writes.closed or writes.draining:
                    return
                waiting = writes.active or writes.materials_busy or writes.preparing_export or not manager.commands.empty()
                if not waiting:
                    # Block fresh materials writes but leave chat lease finishes to the normal shutdown.
                    writes.draining = True
            if waiting:
                # The caller may renew its short lease while an admitted export or upload is finishing.
                if not entry.get("waiting"):
                    state.write_json(request, {**entry, "waiting": True})
                return
            # Do not hold the admission condition while opening SQLite.
            submitted = False
            try:
                path = state.data_dir(manager.config.path) / "materials.sqlite3"
                if busy(path, entry.get("uuid")):
                    raise RuntimeError(_BUSY)
                if path.exists():
                    marker = ownership.registration(path)
                    if (not marker or not ownership.registered(path, marker) or marker["uuid"] != entry.get("uuid")
                            or [marker["device"], marker["inode"]] != entry.get("identity")):
                        raise RuntimeError(_CHANGED)
                if lifecycle_gate.maintenance_pending():
                    return
                state.request_stop(manager.root, manager.run_id)
                submitted = True
            except (OSError, ValueError, RuntimeError, sqlite3.Error):
                state.write_json(request, {**entry, "error": _BUSY})
            finally:
                if not submitted:
                    writes.resume()
    except (OSError, ValueError, RuntimeError, OverflowError):
        # Contention, a malformed request or an unreachable caller must not stop the stack.
        return


def _request_stop(plan, current, check_cancelled) -> None:
    root = state.state_dir(plan.config)
    path = checked_path(root / plan.run_id / REQUEST)
    entry = {"runId": plan.run_id, "uuid": plan.target_uuid, "token": secrets.token_hex(16),
             "identity": list(plan.identity),
             "owner": processes.identity(os.getpid(), "materials-import"),
             "expires": time.monotonic_ns() + _LEASE_NS}
    with state.LauncherLock(root):
        active = running(plan.config)
        if (not active or active["runId"] != plan.run_id or lifecycle_gate.maintenance_pending()
                or state.read_json(root / "stop-request.json") is not None):
            raise RuntimeError(_CHANGED)
        previous = state.read_json(path)
        if (previous and processes.identity_state(previous.get("owner")) != "dead"
                and (type(previous.get("expires")) is not int or previous["expires"] >= time.monotonic_ns())):
            raise RuntimeError("已有另一个导入正在申请停机")
        check_cancelled()
        state.write_json(path, entry)
    grace = 90 + 20 * len(current["processes"])
    deadline = time.monotonic() + grace
    try:
        while time.monotonic() < deadline:
            latest = state.read_state(root)
            if not latest:
                if processes.identity_state(current["supervisor"]) == "dead":
                    return
            elif latest["runId"] != plan.run_id or latest.get("cleanupError"):
                raise RuntimeError(_CHANGED)
            elif latest["status"] in ("running", "degraded") and not state.stop_requested(root, plan.run_id):
                reply = state.read_json(path)
                if not reply and state.read_state(root) != latest:
                    continue
                check_cancelled()
                remaining = entry["expires"] - time.monotonic_ns()
                if (reply not in (entry, {**entry, "waiting": True}) or remaining <= 0
                        or lifecycle_gate.maintenance_pending()):
                    raise RuntimeError(_BUSY)
                if reply.get("waiting") and remaining < _LEASE_NS // 2:
                    with state.LauncherLock(root):
                        if state.read_json(path) == reply and not state.stop_requested(root, plan.run_id):
                            entry["expires"] = time.monotonic_ns() + _LEASE_NS
                            state.write_json(path, entry)
                            deadline = time.monotonic() + grace
            time.sleep(.15)
        raise RuntimeError("等待原运行实例正常停机超时，未替换资料库")
    finally:
        with state.LauncherLock(root):
            saved = state.read_json(path)
            if saved and saved.get("token") == entry["token"]:
                checked_path(path).unlink()


def wait(plan, progress, check_cancelled):
    if not plan.run_id:
        return
    progress("正在等待原实例资料任务完成并落库…")
    settlement_retries = 3
    while True:
        check_cancelled()
        current = running(plan.config)
        if not current or current["runId"] != plan.run_id or lifecycle_gate.maintenance_pending():
            raise RuntimeError(_CHANGED)
        try:
            if not busy(plan.target, plan.target_uuid):
                break
        except _WebsiteSettlement:
            if not settlement_retries:
                raise
            settlement_retries -= 1
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
        time.sleep(.5)
    check_cancelled()
    progress("正在申请原实例正常停机…")
    _request_stop(plan, current, check_cancelled)
