"""Private intents for standalone readings, reviews and pre-batch upload jobs."""

from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
import json
import secrets
import time

from vastarmorai_mcp_materials import database

from . import catalog, knowledge_store, knowledge_summary, knowledge_transfer, review_safety
from .schema import encode


def legacy_published(repository, job) -> bool:
    """Recognize a cutover made by an old writer without rewriting a sealed edition."""
    with database.reader(repository.path) as db:
        if database.read_head(db).revision == job["baseRevision"]:
            return False
        legacy = sha256((job["id"] + job["baseRevision"]).encode()).hexdigest()
        return bool(db.execute(
            "SELECT 1 FROM documents JOIN publication ON version=active WHERE section='Knowledge' "
            "AND json_extract(source,'$.knowledge.publicationReceipt')=? LIMIT 1", (legacy,),
        ).fetchone())


def prepare(intake, job, sources, revision, cancelled):
    receipt = secrets.token_hex(16)
    with intake._db() as db:
        if intake._claim(db, job) is None:
            raise CancelledError
        db.execute("INSERT INTO job_intents(receipt,job) VALUES(?,?)", (receipt, job["id"]))
    intake._recover_batches = True
    review = None
    if job["action"] in ("approve", "reject", "revoke"):
        review = knowledge_transfer.Review(receipt, revision, {
            path: source["knowledge"]["stamp"] for path, source in sources.items()})
    return partial(_activation, intake, job, receipt, cancelled, review)


@contextmanager
def _activation(intake, job, receipt, cancelled, review):
    """Confirm the claim after both reader acknowledgements and release SQLite before switching."""
    with intake._batch_gate:
        if cancelled():
            raise CancelledError
        with intake._db() as db:
            if intake._claim(db, job) is None or not db.execute(
                "SELECT 1 FROM job_intents WHERE receipt=? AND job=?", (receipt, job["id"]),
            ).fetchone():
                raise CancelledError
        yield review or receipt


def settle(db, receipts, activated, completed) -> None:
    """Only the sole worker can retire unactivated intents after publication has stopped."""
    for receipt, uid in db.execute("SELECT receipt,job FROM job_intents").fetchall():
        if receipt in receipts:
            if receipt in activated or not db.execute(
                "UPDATE jobs SET status='completed',message='',args='{}',done=total,updated=? "
                "WHERE id=? AND id NOT IN (SELECT job FROM batch_jobs)", (time.time(), uid),
            ).rowcount:
                raise ValueError("录入发布回执与任务归属不符")
            activated.add(receipt)
            completed.add(uid)
        db.execute("DELETE FROM job_intents WHERE receipt=?", (receipt,))


def reviews(reader, head, rollback):
    """Only renew tickets whose entire approved chain reaches an unrestricted current pair."""
    moves = knowledge_transfer._read(reader, knowledge_transfer.REVIEWS)
    if not moves:
        return {}, {}
    paths = [knowledge_store._path(entry) for entry, _, _ in moves.values()]
    current = dict(reader.execute(
        "SELECT json_extract(source,'$.knowledge.id'),json_extract(source,'$.knowledge.stamp') "
        "FROM documents WHERE version=? AND path IN (SELECT value FROM json_each(?)) "
        "AND section='Knowledge' AND restriction=''", (head.active, encode(paths))))
    eligible = {}
    # A veto can rewrite a previous edition in place just before the review publishes.
    for before, (entry, after, epoch) in reversed(moves.items()):
        if rollback < epoch <= head.epoch and (current.get(entry) == after or (entry, after) in eligible):
            eligible[entry, before] = current[entry]
    return moves, eligible


def _renew(db, uid, args, eligible, head, rollback):
    try:
        _, item = knowledge_summary._waiting(db, uid, args["summaryWait"]["id"])
        entry = item["id"]
        if not (stamp := eligible.get((entry, item["expectedStamp"]))):
            return
        origin, edition, epoch = item["baseRevision"].split(":")
        if (origin != head.uuid or not 0 < int(edition) <= head.active
                or not rollback <= int(epoch) <= head.epoch):
            return
    except (catalog.StaleRevision, ValueError):
        return
    item.update(baseRevision=head.revision, expectedStamp=stamp)
    args["missing"][entry]["binding"] = knowledge_summary._binding(item)
    args["summaryWait"]["id"] = secrets.token_hex(16)
    checkpoint = review_safety.retry_checkpoint(db, uid, stamp=stamp)
    db.execute("UPDATE pieces SET item=?,checkpoint=? WHERE job=? AND changed=1", (encode(item), checkpoint, uid))
    db.execute("UPDATE jobs SET baseRevision=?,args=?,updated=? WHERE id=?",
               (head.revision, encode(args), time.time(), uid))


def settle_reviews(db, moves, eligible, head, rollback):
    db.executemany("INSERT OR IGNORE INTO summary_outcomes SELECT entry,?,result FROM summary_outcomes "
                   "WHERE entry=? AND stamp=?",
                   ((after, entry, before) for before, (entry, after, _) in moves.items()))
    # A review changes the edition stamp without changing the bytes or authorizing new reads.
    db.executemany("INSERT OR IGNORE INTO deferred_positions SELECT entry,?,gaps FROM deferred_positions "
                   "WHERE entry=? AND stamp=?",
                   ((after, entry, before) for before, (entry, after, _) in moves.items()))
    if eligible:
        for uid, args in db.execute(
            "SELECT id,args FROM jobs WHERE status='failed' AND action IN ('enrich','reprocess') "
            "AND json_extract(args,'$.summaryWait.entryId') IN (SELECT value FROM json_each(?)) "
            "AND id NOT IN (SELECT job FROM batch_jobs)", (encode([entry for entry, _ in eligible]),)
        ).fetchall():
            _renew(db, uid, json.loads(args), eligible, head, rollback)
