"""Batch membership and final cutover arbitration in the profile's private queue."""

from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import contextmanager
import json
import secrets
import time

from ..admin_auth import AdminError


SCHEMA = """
CREATE TABLE IF NOT EXISTS abandoned(
    owner TEXT, id TEXT, expires REAL NOT NULL, PRIMARY KEY(owner,id)
) STRICT;
CREATE TABLE IF NOT EXISTS batches(
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, dataset TEXT NOT NULL, status TEXT NOT NULL,
    revision TEXT NOT NULL, total INTEGER NOT NULL, updated REAL NOT NULL, message TEXT NOT NULL DEFAULT ''
) STRICT;
CREATE TABLE IF NOT EXISTS batch_manifest(
    batch TEXT REFERENCES batches(id) ON DELETE CASCADE, entry TEXT, name TEXT NOT NULL,
    old_stamp TEXT NOT NULL, snapshot_hash TEXT, expected TEXT, epoch INTEGER,
    PRIMARY KEY(batch,entry)
) STRICT;
CREATE TABLE IF NOT EXISTS batch_outcomes(
    batch TEXT, entry TEXT, outcome TEXT NOT NULL CHECK(outcome IN ('ready','partial','skipped','retained')),
    PRIMARY KEY(batch,entry),
    FOREIGN KEY(batch,entry) REFERENCES batch_manifest(batch,entry) ON DELETE CASCADE
) STRICT;
CREATE TABLE IF NOT EXISTS batch_evidence(
    batch TEXT PRIMARY KEY REFERENCES batches(id) ON DELETE CASCADE, record TEXT NOT NULL
) STRICT;
CREATE TABLE IF NOT EXISTS batch_decisions(
    batch TEXT PRIMARY KEY REFERENCES batches(id) ON DELETE CASCADE,
    action TEXT, revision TEXT, done INTEGER NOT NULL,
    issue TEXT NOT NULL DEFAULT '', conflicts TEXT NOT NULL DEFAULT '{}'
) STRICT;
CREATE TABLE IF NOT EXISTS batch_jobs(
    job TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    batch TEXT NOT NULL REFERENCES batches(id) ON DELETE CASCADE
) STRICT;
CREATE INDEX IF NOT EXISTS batch_members ON batch_jobs(batch);
CREATE TABLE IF NOT EXISTS batch_items(
    batch TEXT REFERENCES batches(id) ON DELETE CASCADE, entry TEXT, expected TEXT, snapshot TEXT,
    PRIMARY KEY(batch,entry)
) STRICT;
CREATE TABLE IF NOT EXISTS batch_assets(
    batch TEXT, entry TEXT, position INTEGER, data BLOB NOT NULL,
    PRIMARY KEY(batch,entry,position),
    FOREIGN KEY(batch,entry) REFERENCES batch_items(batch,entry) ON DELETE CASCADE
) STRICT;
CREATE TABLE IF NOT EXISTS batch_frames(
    batch TEXT, entry TEXT, location TEXT, digest TEXT NOT NULL, data BLOB NOT NULL,
    PRIMARY KEY(batch,entry,location),
    FOREIGN KEY(batch,entry) REFERENCES batch_items(batch,entry) ON DELETE CASCADE
) STRICT;
CREATE TABLE IF NOT EXISTS job_intents(
    receipt TEXT PRIMARY KEY, job TEXT NOT NULL UNIQUE REFERENCES jobs(id)
) STRICT;
CREATE TABLE IF NOT EXISTS batch_intents(
    receipt TEXT PRIMARY KEY, batch TEXT NOT NULL UNIQUE REFERENCES batches(id), job TEXT, writes TEXT NOT NULL
) STRICT;
"""

_OPEN = "('open','cancelling','conflict')"


def start(db, draft) -> None:
    uid = draft["id"]
    db.execute("INSERT INTO batches(id,owner,dataset,status,revision,total,updated) VALUES(?,?,?,?,?,?,?)",
               (uid, draft["owner"], draft["dataset"], "open" if draft["total"] else "completed",
                secrets.token_hex(16), draft["total"], time.time()))
    db.execute("INSERT INTO batch_jobs VALUES(?,?)", (uid, uid))
    db.execute("INSERT INTO batch_manifest(batch,entry,name,old_stamp) "
               "SELECT job,json_extract(item,'$.id'),json_extract(item,'$.name'),json_extract(item,'$.expectedStamp') "
               "FROM pieces WHERE job=? AND changed=1", (uid,))
    # JSON null means a new entry. SQL NULL is an uncaptured replacement, never safe to remove.
    db.execute("INSERT INTO batch_items(batch,entry,snapshot) SELECT job,json_extract(item,'$.id'),"
               "CASE WHEN json_extract(item,'$.expected')='' THEN 'null' END "
               "FROM pieces WHERE job=? AND changed=1", (uid,))


# Each unfinished member belongs to one outstanding job. Splits move its share,
# and settling a receipt queues any follow-up reading in the same transaction.
# A job cursor can reach its end before publication and must not count here.
_PROGRESS = """max(0, b.total-coalesce((
    SELECT sum(j.total) FROM jobs j JOIN batch_jobs bj ON j.id=bj.job
    WHERE bj.batch=b.id AND j.status<>'completed'),0))"""


def transition(db, batch: str, status: str, message: str = "", *,
               issue: str = "", conflicts: dict[str, str] | None = None) -> None:
    if status != "completed":
        # Freeze the progress before jobs are cancelled and eventually rotated out.
        db.execute("INSERT INTO batch_decisions(batch,done,issue,conflicts) "
                   f"SELECT id,{_PROGRESS},?,? FROM batches b WHERE id=? "
                   "ON CONFLICT(batch) DO UPDATE SET issue=excluded.issue,conflicts=excluded.conflicts",
                   (issue, json.dumps(conflicts or {}), batch))

    db.execute("UPDATE batches SET status=?,revision=?,updated=?,message=? WHERE id=?",
               (status, secrets.token_hex(16), time.time(), message[:512], batch))


def close_completed(db, batch: str) -> None:
    if not db.execute("SELECT 1 FROM batch_jobs JOIN jobs ON job=id "
                      "WHERE batch=? AND status<>'completed'", (batch,)).fetchone():
        transition(db, batch, "completed")


def record_outcomes(db, batch: str | None, job: str, writes: dict | None = None) -> bool:
    """Record settled members before cleanup. Return whether the job kept any original."""
    if not batch:
        return bool(db.execute("SELECT 1 FROM pieces WHERE job=? AND json_extract(checkpoint,'$.state')='retained'",
                               (job,)).fetchone())
    if writes:
        # Only settled receipts prove a publication. A pending original still needs a reading.
        db.executemany("INSERT INTO batch_outcomes VALUES(?,?,?)",
                       ((batch, uid, item["state"]) for uid, item in writes.items()
                        if item.get("state") in ("ready", "partial", "skipped")))
        if db.execute("SELECT 1 FROM jobs WHERE id=? AND total=?", (job, len(writes))).fetchone():
            return False
    # Only inspect the checkpoints of unwritten replacements. Their missing stamp alone proves nothing.
    return bool(db.execute("""
        INSERT INTO batch_outcomes
        SELECT batch,entry,'retained' FROM pieces JOIN batch_manifest
        ON entry=CASE WHEN json_valid(item) THEN json_extract(item,'$.id') END
        WHERE job=? AND batch=? AND changed=1
        AND CASE WHEN old_stamp<>'' AND expected IS NULL THEN
            CASE WHEN json_valid(checkpoint) THEN json_extract(checkpoint,'$.state') END
        END='retained'
        """, (job, batch)).rowcount)


def urgent(db) -> bool:
    return bool(db.execute("SELECT 1 FROM jobs WHERE status IN ('queued','running') "
                           "AND action IN ('withdraw','revoke','reject') LIMIT 1").fetchone())


def blocks_review(db, safety_owner=None) -> bool:
    """Compensation runs before sheets, but must never preempt itself as an urgent job."""
    if safety_owner is None:
        return urgent(db) or bool(db.execute("SELECT 1 FROM batches WHERE status='cancelling' LIMIT 1").fetchone())
    # A manual safety hold incorporates pending refusals on its own sealed pair.
    # Whole-entry removal still takes priority over rewriting that pair.
    return bool(safety_owner and db.execute(
        "SELECT 1 FROM jobs JOIN pieces ON job=id WHERE status IN ('queued','running') "
        "AND action='withdraw' AND json_extract(item,'$.id')=? "
        "UNION ALL SELECT 1 FROM batches JOIN batch_manifest ON batch=id "
        "WHERE status='cancelling' AND entry=? LIMIT 1", (safety_owner, safety_owner)).fetchone())


def sweep(db) -> None:
    db.execute("DELETE FROM abandoned WHERE expires<?", (time.time(),))
    # An inactive sibling may be the only remaining link to the original draft.
    db.execute("DELETE FROM jobs WHERE id IN (SELECT id FROM jobs WHERE status IN ('completed','cancelled') "
               "AND coalesce(json_extract(args,'$.cancelled'),'{}')='{}' "
               f"AND id NOT IN (SELECT job FROM batch_jobs JOIN batches ON batch=id WHERE status IN {_OPEN}) "
               "AND id NOT IN (SELECT job FROM pieces) ORDER BY updated DESC LIMIT -1 OFFSET 100)")
    db.execute("DELETE FROM batches WHERE id IN (SELECT id FROM batches "
               f"WHERE status NOT IN {_OPEN} AND id NOT IN (SELECT batch FROM batch_items) "
               "AND id NOT IN (SELECT batch FROM batch_jobs) ORDER BY updated DESC LIMIT -1 OFFSET 100)")


class BatchQueue:
    """The batch gate never spans inference, HTTP, preload or copying original bytes."""

    def batch_status(self, batch_id: str | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        with self._db() as db:
            return self._batches(db, batch_id)

    @staticmethod
    def _batches(db, batch_id: str | None) -> list[dict]:
        result = [dict(row) for row in db.execute(
            "SELECT id,dataset,status,revision,total,message,"
            "CASE WHEN status='completed' THEN total "
            f"ELSE coalesce((SELECT done FROM batch_decisions WHERE batch=b.id),{_PROGRESS}) END AS done, "
            "count(*) FILTER (WHERE outcome='ready') AS understood, "
            "count(*) FILTER (WHERE outcome='partial') AS partial, "
            "count(*) FILTER (WHERE outcome='skipped') AS skipped, "
            "count(*) FILTER (WHERE outcome='retained') AS retained "
            "FROM batches b LEFT JOIN batch_outcomes o ON o.batch=b.id "
            f"WHERE (? IS NULL AND (status IN {_OPEN} OR id IN ("
            f"SELECT id FROM batches WHERE status NOT IN {_OPEN} ORDER BY updated DESC LIMIT 100))) OR id=? "
            "GROUP BY b.id ORDER BY updated DESC", (batch_id, batch_id))]
        if result and batch_id:
            last = db.execute("SELECT action,revision FROM batch_decisions WHERE batch=?", (batch_id,)).fetchone()
            if last and last["action"]:
                result[0].update(lastAction=last["action"], lastRevision=last["revision"])
        return result

    def batch_detail(self, batch: str, revision: str, page: int, size: int) -> dict:
        """Read the small retained manifest and the last conflict report in one snapshot."""
        if not self.path.exists():
            raise AdminError(404, "invalid_batch")
        with self._db() as db:
            db.execute("BEGIN")
            rows = self._batches(db, batch)
            if not rows:
                raise AdminError(404, "invalid_batch")
            summary = rows[0]
            if summary["revision"] != revision:
                raise AdminError(409, "invalid_batch", "批次状态已变化，请刷新后重试")
            report = db.execute("SELECT issue,conflicts FROM batch_decisions WHERE batch=?", (batch,)).fetchone()
            issue, conflicts = (report[0], json.loads(report[1])) if report else ("", {})
            total, added, published = db.execute(
                "SELECT count(*),count(*) FILTER (WHERE old_stamp=''),count(expected) "
                "FROM batch_manifest WHERE batch=?", (batch,)).fetchone()
            if total != summary["total"]:
                issue = "integrity"
            items = []
            for uid, name, previous, active, outcome in db.execute(
                    "SELECT entry,name,old_stamp,expected IS NOT NULL,coalesce(outcome,'') "
                    "FROM batch_manifest LEFT JOIN batch_outcomes USING(batch,entry) WHERE batch=? "
                    "ORDER BY entry LIMIT ? OFFSET ?", (batch, size, (page - 1) * size)):
                # Never surface a submitted URL's query or fragment in a confirmation.
                label = name.partition("?")[0].partition("#")[0] if name.startswith("https://") else name
                items.append({"id": uid, "name": label, "change": "replace" if previous else "new",
                              "published": bool(active), "outcome": outcome, "reason": conflicts.get(uid, "")})
            return {"batch": summary, "page": page, "pageSize": size, "total": total, "added": added,
                    "replaced": total - added, "published": published, "issue": issue,
                    "conflicts": len(conflicts), "items": items}

    def cancel_batch(self, batchId: str, revision: str, action: str = "cancel") -> dict:
        from . import knowledge_retained, knowledge_undo

        if action not in ("cancel", "keep"):
            raise ValueError("不支持的整批操作")
        prior = knowledge_retained.before_cancel(self, batch=batchId)
        with self._batch_gate:
            # A switch can win the race while the worker is still returning
            # from the supervisor. Settle its receipt before accepting a cancel.
            knowledge_undo.settle(self, batch=batchId)
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT status,revision FROM batches WHERE id=?", (batchId,)).fetchone()
                if row and db.execute("SELECT 1 FROM batch_decisions WHERE batch=? AND revision=? AND action=?",
                                      (batchId, revision, action)).fetchone():
                    return {"ok": True, "batch": self._batches(db, batchId)[0], "replayed": True}
                if (not row or row["revision"] != revision or row["status"] not in ("open", "conflict")
                        or action == "keep" and row["status"] != "conflict"):
                    raise AdminError(409, "invalid_batch", "批次状态已变化，请刷新后重试")
                knowledge_retained.store(db, prior)
                try:
                    published = action != "keep" and knowledge_undo.published(db, batchId)
                except knowledge_undo.Incomplete as exc:
                    transition(db, batchId, "conflict", str(exc), issue=exc.issue)
                else:
                    status = "kept" if action == "keep" else "cancelling" if published else "cancelled"
                    transition(db, batchId, status)
                db.execute("UPDATE batch_decisions SET revision=?,action=? WHERE batch=?",
                           (revision, action, batchId))
                result = {"ok": True, "batch": self._batches(db, batchId)[0], "replayed": False}
                members = db.execute("SELECT b.job,j.status FROM batch_jobs b LEFT JOIN jobs j ON j.id=b.job "
                                     "WHERE b.batch=?", (batchId,)).fetchall()
                # Retiring a rejected batch with no claim or publication changes no live input.
                # Cancelling a different wave between POST and its first slot sample would
                # make that wave's ownership unprovable and stop all subsequent background work.
                failed_only = bool(members) and all(state == "failed" and uid not in self._running
                                                    for uid, state in members)
                db.execute("UPDATE jobs SET status='cancelled',args='{}',message='',updated=? "
                           "WHERE id IN (SELECT job FROM batch_jobs WHERE batch=?) AND status<>'completed'",
                           (time.time(), batchId))
            for uid, _ in members:
                self._running.pop(uid, None)
            if result["batch"]["status"] == "cancelling":
                self.urgent_generation += 1
            if not failed_only or result["batch"]["status"] != "cancelled":
                self.generation += 1
        self.cleanup_batches()
        return result

    @contextmanager
    def guard_removal(self, dataset: str, ids: set[str], *, entire: bool):
        from .knowledge_removal import Conflict

        with self._batch_gate:
            with self._db() as db:
                params = dataset, entire, "[]" if entire else json.dumps(sorted(ids))
                # Cancelled jobs no longer protect a batch in conflict. Use both independent
                # member lists and protect the whole dataset if neither proves the scope.
                hit = db.execute(f"""
                    SELECT 1 FROM batches b WHERE dataset=? AND status IN {_OPEN}
                    AND (? OR (
                        SELECT count(*)<>b.total OR b.total<=0 OR
                               max(length(entry)<>32 OR entry GLOB '*[^0-9a-f]*' OR
                                   entry IN (SELECT value FROM json_each(?)))
                        FROM (SELECT entry FROM batch_manifest WHERE batch=b.id
                              UNION SELECT entry FROM batch_items WHERE batch=b.id)
                    )) LIMIT 1""", params).fetchone()
                if hit or db.execute(
                    "SELECT 1 FROM jobs LEFT JOIN pieces ON job=id WHERE dataset=? "
                    "AND status NOT IN ('completed','cancelled') "
                    "AND (? OR json_extract(item,'$.id') IN (SELECT value FROM json_each(?))) "
                    "AND (status<>'draft' OR updated>?) LIMIT 1",
                    (*params, self._draft_cutoff())).fetchone():
                    raise Conflict("该资料仍有未结束的录入或处理任务，请先完成或撤销")
            yield None

    @contextmanager
    def activation(self, batch, receipt, job, cancelled):
        """Run on the supervisor thread with the configuration already locked."""
        with self._batch_gate:
            if cancelled():
                raise CancelledError
            staged = self.repository.head()
            with self._db() as db:
                if (job and self._claim(db, job) is None) or (not job and urgent(db)):
                    raise CancelledError
                status = "open" if job else "cancelling"
                if not db.execute("SELECT 1 FROM batch_intents JOIN batches ON batch=id "
                                  "WHERE receipt=? AND batch=? AND status=?", (receipt, batch, status)).fetchone():
                    raise CancelledError
                if staged.pending is None or not db.execute(
                        "UPDATE batch_intents SET writes=json_set(writes,'$.result',?,'$.operation',?) "
                        "WHERE receipt=? AND json_extract(writes,'$.revision')=?",
                        (staged.pending, staged.operation, receipt, staged.revision)).rowcount:
                    raise CancelledError
            yield receipt

    def cleanup_batches(self) -> None:
        """Remove a bounded amount per transaction. A restart resumes the same cleanup."""
        while True:
            with self._db() as db:
                deleted = db.execute(
                    "DELETE FROM pieces WHERE rowid IN (SELECT p.rowid FROM pieces p JOIN jobs j ON p.job=j.id "
                    "WHERE j.status IN ('completed','cancelled') LIMIT 1)")
                if not deleted.rowcount:
                    deleted = db.execute(
                        "DELETE FROM batch_items WHERE rowid IN (SELECT i.rowid FROM batch_items i "
                        f"JOIN batches b ON i.batch=b.id WHERE b.status NOT IN {_OPEN} "
                        "AND i.batch NOT IN (SELECT batch FROM batch_intents) LIMIT 1)")
                    if not deleted.rowcount:
                        return
