"""Recoverable two-database publication and compensating versions for unfinished imports."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import CancelledError
from functools import partial
import json
import secrets
import shutil
import sqlite3
import time

from vastarmorai_mcp_materials import database, manual_frames

from . import catalog, knowledge_batch as batches, knowledge_receipt, knowledge_store as store
from .schema import encode, fingerprint


class Incomplete(ValueError):
    issue = "integrity"

    def __init__(self):
        super().__init__("批次发布记录或撤销快照不完整，请保留当前结果")


class Rollback(ValueError):
    issue = "rollback"

    def __init__(self):
        super().__init__("批次跨越了资料版本回退，请核对当前资料")


class Changed(ValueError):
    issue = "items"

    def __init__(self, conflicts):
        super().__init__("本批已发布的资料已被修改、撤下或删除，已暂停整批处理")
        self.conflicts = conflicts


def published(db, batch):
    """Check the independent member list even on the apparent zero-publication path."""
    total, = db.execute("SELECT total FROM batches WHERE id=?", (batch,)).fetchone()
    if (db.execute("SELECT 1 FROM batch_evidence WHERE batch=?", (batch,)).fetchone()
            or db.execute("SELECT count(*) FROM batch_items WHERE batch=?", (batch,)).fetchone()[0] != total):
        raise Incomplete
    rows = db.execute(
        "SELECT m.entry,m.expected,m.epoch FROM batch_manifest m JOIN batch_items i USING(batch,entry) "
        "WHERE batch=? AND i.expected IS m.expected AND (m.expected IS NULL)=(m.epoch IS NULL) "
        "AND ((m.old_stamp='' AND i.snapshot='null' AND m.snapshot_hash IS NULL) OR "
        "(m.old_stamp<>'' AND ((i.snapshot IS NULL AND m.snapshot_hash IS NULL AND m.expected IS NULL) OR "
        "(m.snapshot_hash IS NOT NULL AND substr(i.snapshot,1,1)='{'))))", (batch,)).fetchall()
    if len(rows) != total:
        raise Incomplete
    return {uid: (stamp, epoch) for uid, stamp, epoch in rows if stamp is not None}


def freeze(db, batch, exc):
    batches.transition(db, batch, "conflict", str(exc), issue=exc.issue, conflicts=getattr(exc, "conflicts", None))
    db.execute("UPDATE jobs SET status='paused',args=json_remove(args,'$.claim') "
               "WHERE id IN (SELECT job FROM batch_jobs WHERE batch=?) AND status IN ('queued','running','failed')", (batch,))


def _intent(batch, job, revision, entries):
    return encode({"batch": batch, "job": job, "revision": revision, "entries": entries,
                   "digest": fingerprint(encode([batch, job, revision, entries]).encode())})


class Originals(Mapping):
    """Read just one old original at a time, including its ordered related assets."""

    def __init__(self, intake, batch, expected):
        self.intake = intake
        self.batch = batch
        self.expected = expected

    def verify_head(self, db, head):
        from .repository import knowledge_state

        _, _, rollback = knowledge_state(db)
        if head.uuid != self.intake.uid:
            raise Incomplete
        if any(epoch <= rollback or epoch > head.epoch for _, epoch in self.expected.values()):
            raise Rollback

    def destinations(self, head, sources, restrictions):
        entries = {}
        for uid in self.expected:
            path = store._path(uid)
            entries[uid] = ([sources[path]["knowledge"]["stamp"], restrictions[path]]
                            if path in sources else None)
        with self.intake._db() as db:
            db.execute("UPDATE batch_intents SET writes=? WHERE batch=? AND job IS NULL",
                       (_intent(self.batch, None, head.revision, entries), self.batch))

    def __len__(self):
        return len(self.expected)

    def __iter__(self):
        return iter(self.expected)

    def _png(self, identifier, location, digest):
        with self.intake._db() as db:
            row = db.execute("SELECT data FROM batch_frames WHERE batch=? AND entry=? AND location=? "
                             "AND digest=? AND length(data) BETWEEN 1 AND 16777216",
                             (self.batch, identifier, location, digest)).fetchone()
        if not row or fingerprint(row[0]) != digest:
            raise Incomplete
        return row[0]

    def __getitem__(self, identifier):
        if identifier not in self.expected:
            raise KeyError(identifier)
        with self.intake._db() as db:
            db.execute("BEGIN")
            row = db.execute(
                "SELECT i.snapshot,m.old_stamp,m.snapshot_hash,m.name,b.dataset FROM batch_manifest m "
                "JOIN batch_items i USING(batch,entry) JOIN batches b ON b.id=m.batch WHERE batch=? AND entry=?",
                (self.batch, identifier)).fetchone()
            if not row or row["snapshot"] is None:
                raise Incomplete
            assets = db.execute("SELECT position,data FROM batch_assets WHERE batch=? AND entry=? "
                                "ORDER BY position", (self.batch, identifier)).fetchall()
            frames = {}
            for location, sha, data in db.execute(
                "SELECT location,digest,CASE WHEN length(data) BETWEEN 1 AND 16777216 THEN data END "
                "FROM batch_frames WHERE batch=? AND entry=?", (self.batch, identifier),
            ):
                if not data or fingerprint(data) != sha:
                    raise Incomplete
                frames[location] = sha
        snapshot, old_stamp, digest, name, dataset = row
        if not old_stamp:
            if snapshot != "null" or assets or frames or digest is not None:
                raise Incomplete
            return None
        if fingerprint(snapshot.encode()) != digest:
            raise Incomplete
        try:
            item = json.loads(snapshot)
            source = {k: v for k, v in item.items() if k not in ("restriction", "revision", "version")}
            attachments = item["relatedDigests"]
            if (item["id"] != identifier or item["dataset"] != dataset or item["name"] != name
                    or not isinstance(item["restriction"], str) or item["stamp"] != old_stamp
                    or database.pair_stamp(source) != old_stamp or dict(manual_frames.references(item)) != frames
                    or [(i, fingerprint(blob)) for i, blob in assets]
                        != list(enumerate([item["digest"], *(a["digest"] for a in attachments)]))):
                raise Incomplete
            if frames:
                from .knowledge_frames import Reader

                item["_frames"] = Reader(item["frameSet"], partial(self._png, identifier))
            return {**item, "data": assets[0][1],
                    "related": {a["name"]: blob for a, (_, blob) in zip(attachments, assets[1:])}}
        except (KeyError, TypeError, AttributeError, ValueError, RecursionError) as exc:
            raise Incomplete from exc


def _save_once(intake, job, item, revision, cancelled=None):
    batch = job["batchId"]
    identifier = item["id"]
    with intake._db() as db:
        if db.execute("SELECT 1 FROM batch_items WHERE batch=? AND entry=? AND snapshot IS NOT NULL",
                      (batch, identifier)).fetchone():
            return
    old = store.entry(intake.repository, identifier, revision=revision)
    if old["stamp"] != item["expectedStamp"]:
        raise catalog.StaleRevision("资料已变化，请重新确认替换目标")
    data, related = store.original(intake.repository, identifier, revision=revision, allow_restricted=True)
    path = store._path(identifier)
    refs = manual_frames.references(old)
    # Take the source snapshot before the queue lock. The complete undo set must commit
    # together, even when the publication immediately retires its only old edition.
    with database.reader(intake.repository.path) as source:
        _, version = catalog.selection(source, None, revision)
        manual_frames.check(source, version, path, old)
        size = len(data) + sum(map(len, related.values()))
        if refs:
            from . import knowledge_frames

            def load(location, digest):
                row = source.execute("SELECT data FROM blobs WHERE sha256=? AND length(data) BETWEEN 1 AND 16777216",
                                     (digest,)).fetchone()
                if not row:
                    raise Incomplete
                return row[0]

            reader = knowledge_frames.Reader(old["frameSet"], load)
            size += source.execute(
                "SELECT sum(length(data)) FROM manual_frames JOIN blobs ON sha256=digest "
                "WHERE version=? AND path=?", (version, path)).fetchone()[0]
        if shutil.disk_usage(intake.path.parent).free < size:
            raise OSError("没有足够空间保存撤销快照")
        snapshot = encode(old)
        with intake._db() as db:
            if intake._claim(db, job) is None:
                raise CancelledError
            if not db.execute("UPDATE batch_items SET snapshot=? WHERE batch=? AND entry=? AND snapshot IS NULL",
                              (snapshot, batch, identifier)).rowcount:
                return
            db.execute("UPDATE batch_manifest SET snapshot_hash=? WHERE batch=? AND entry=?",
                       (fingerprint(snapshot.encode()), batch, identifier))
            db.executemany("INSERT INTO batch_assets VALUES(?,?,?,?)",
                           ((batch, identifier, i, blob) for i, blob in enumerate([data, *related.values()])))
            for location, digest in refs:
                if cancelled and cancelled():
                    raise CancelledError
                db.execute("INSERT INTO batch_frames VALUES(?,?,?,?,?)",
                           (batch, identifier, location, digest, reader.png(location)))


def _pause(intake, job, exc):
    with intake._db() as db:
        if intake._claim(db, job) is None:
            raise CancelledError from exc
        freeze(db, job["batchId"], exc)
    intake._running.pop(job["id"], None)


def check_history(intake, job, revision):
    """A skipped member must not let its siblings publish across a later human decision."""
    from .knowledge_removal import inspect_members

    batch = job["batchId"]
    try:
        with intake._db() as db:
            members = published(db, batch)
        if not members:
            return
        with database.reader(intake.repository.path) as db:
            head, _ = catalog.selection(db, None, revision)
            expected = {uid: stamp for uid, (stamp, _) in members.items()}
            _, conflicts = inspect_members(db, head, expected, Originals(intake, batch, members))
            if conflicts:
                raise Changed(conflicts)
    except (Incomplete, Rollback, Changed) as exc:
        _pause(intake, job, exc)
        raise


def prepare(intake, job, sources, revision, cancelled):
    """Check the same parent revision used to stage the candidate, including after a long model call."""
    check_history(intake, job, revision)
    try:
        return _prepare(intake, job, sources, revision, cancelled)
    except Incomplete as exc:
        _pause(intake, job, exc)
        raise


def _prepare(intake, job, sources, revision, cancelled):
    batch = job["batchId"]
    writes = {}
    targets = {item["id"]: item for item in job["items"]}
    for source in sources.values():
        if cancelled():
            raise CancelledError
        item = source["knowledge"]
        uid = item["id"]
        if job["action"] == "import" and targets[uid]["expected"]:
            _save_once(intake, job, targets[uid], revision, cancelled)
        if job["action"] == "import":
            old = Originals(intake, batch, targets)[uid]
            if bool(old) != bool(targets[uid]["expected"]) or old and old["stamp"] != targets[uid]["expectedStamp"]:
                raise Incomplete
        fields = ("id", "dataset", "name", "digest", "stamp", "state", "hasVisual")
        writes[uid] = {**{k: item[k] for k in fields if k in item}, "fragments": len(item["fragments"])}
    receipt = secrets.token_hex(16)
    with intake._db() as db:
        if intake._claim(db, job) is None:
            raise CancelledError
        published(db, batch)
        if db.execute("SELECT count(*) FROM batch_items WHERE batch=? AND snapshot IS NOT NULL "
                      "AND entry IN (SELECT value FROM json_each(?))", (batch, encode(list(writes)))).fetchone()[0] != len(writes):
            raise Incomplete
        db.execute("INSERT INTO batch_intents VALUES(?,?,?,?)",
                   (receipt, batch, job["id"], _intent(batch, job["id"], revision, writes)))
    intake._recover_batches = True
    return partial(intake.activation, batch, receipt, job, cancelled)


def _apply(intake, db, intent, revision):
    batch, uid = intent["batch"], intent["job"]
    if uid is None:
        batches.transition(db, batch, "cancelled")
        return
    writes = json.loads(intent["writes"])["entries"]
    epoch = int(revision.rsplit(":", 1)[1])
    db.executemany("UPDATE batch_manifest SET expected=?,epoch=? WHERE batch=? AND entry=?",
                   ((item["stamp"], epoch, batch, key) for key, item in writes.items()))
    if db.executemany("UPDATE batch_items SET expected=? WHERE batch=? AND entry=?",
                      ((item["stamp"], batch, key) for key, item in writes.items())).rowcount != len(writes):
        raise ValueError("撤销快照与已发布内容不一致")
    batches.record_outcomes(db, batch, uid, writes)
    pending = [item for item in writes.values() if item.get("state") == "pending"]
    if pending:
        intake._enqueue(db, pending, revision, "enrich", {}, batch=batch)
    db.execute("UPDATE jobs SET status='completed',message='',args='{}',done=total,updated=? WHERE id=?",
               (time.time(), uid))
    batches.close_completed(db, batch)


def _validate_receipt(db, intake, intent, members, version, head, rollback):
    """The original result can be pruned. Compare its bound effects against one current read view."""
    try:
        record = json.loads(intent["writes"])
        uuid, parent, epoch = record["revision"].split(":")
        activated = int(epoch) + 1
        if (uuid != intake.uid or uuid != head.uuid or record["batch"] != intent["batch"]
                or record["job"] != intent["job"] or record["result"] != version
                or not int(parent) < version or not 0 < record["operation"] <= head.operation
                or activated > head.epoch):
            raise Incomplete
        if activated <= rollback or any(epoch <= rollback for _, epoch in members.values()):
            raise Rollback
        entries = record["entries"]
        binding = [intent["batch"], intent["job"], record["revision"], entries]
        if version > head.active or record["digest"] != fingerprint(encode(binding).encode()):
            raise Incomplete
        if intent["job"] is None:
            if entries.keys() != members.keys():
                raise Incomplete
            expected = entries
        else:
            expected = {}
            for uid, item in entries.items():
                if item["id"] != uid:
                    raise Incomplete
                expected[uid] = [item["stamp"], ""]
        current = {uid: [stamp, restriction] for uid, stamp, restriction in db.execute(
            "SELECT identity,json_extract(source,'$.knowledge.stamp'),restriction "
            "FROM documents JOIN identities USING(version,path) WHERE version=? AND section='Knowledge' "
            "AND identity IN (SELECT value FROM json_each(?))", (head.active, encode(list(expected))))}
        if not entries or any(current.get(uid) != value for uid, value in expected.items()):
            raise Incomplete
        # Only this operation's own writes prove its effect. Historic members may
        # have changed independently after the switch and before private settlement.
        history = {uid: stamp for uid, (stamp, _) in members.items() if uid not in entries}
        conflicts = {}
        if history:
            from .knowledge_removal import inspect_members

            _, conflicts = inspect_members(db, head, history)
        return f"{uuid}:{version}:{activated}", conflicts
    except Rollback:
        raise
    except (KeyError, TypeError, AttributeError, ValueError, RecursionError) as exc:
        raise Incomplete from exc


def settle(intake, *, batch=None) -> bool:
    """Caller owns the batch gate. Only a worker restart/next step can retire unactivated intents."""
    if batch is not None:
        with intake._db() as db:
            if not db.execute("SELECT 1 FROM batch_intents WHERE batch=? AND job IS NOT NULL", (batch,)).fetchone():
                return False
    from .repository import knowledge_state

    with intake._db() as db:
        requests = db.execute("SELECT * FROM batch_intents WHERE ? IS NULL OR batch=?", (batch, batch)).fetchall()
        members = {}
        for intent in requests:
            try:
                members[intent["receipt"]] = published(db, intent["batch"])
            except Incomplete:
                pass
    checked = {}
    with database.reader(intake.repository.path) as reader:
        receipts, head, rollback = knowledge_state(reader)
        if batch is None:
            moves, eligible = knowledge_receipt.reviews(reader, head, rollback)
        for intent in requests:
            receipt = intent["receipt"]
            if receipt in receipts:
                try:
                    if receipt not in members:
                        raise Incomplete
                    checked[receipt] = _validate_receipt(reader, intake, intent, members[receipt],
                                                         receipts[receipt], head, rollback)
                except (Incomplete, Rollback) as exc:
                    checked[receipt] = exc
    activated = set()
    completed = set()
    with intake._db() as db:
        db.execute("BEGIN IMMEDIATE")
        for intent in requests:
            receipt = intent["receipt"]
            if receipt in receipts:
                result = checked[receipt]
                if isinstance(result, ValueError):
                    freeze(db, intent["batch"], result)
                    db.execute("INSERT INTO batch_evidence VALUES(?,?)",
                               (intent["batch"], encode([receipt, receipts[receipt], intent["writes"]])))
                else:
                    revision, conflicts = result
                    _apply(intake, db, intent, revision)
                    if conflicts:
                        freeze(db, intent["batch"], Changed(conflicts))
                activated.add(receipt)
                completed.add(intent["job"])
            elif batch is not None:
                # An active preload can still be cancelled. Keep its intent until
                # the worker acknowledges that no activation can follow.
                continue
            db.execute("DELETE FROM batch_intents WHERE receipt=?", (receipt,))
        if batch is None:
            knowledge_receipt.settle(db, receipts, activated, completed)
            knowledge_receipt.settle_reviews(db, moves, eligible, head, rollback)
    for uid in completed:
        intake._running.pop(uid, None)
    if activated:
        intake.generation += 1
    # Keep main receipts until the queue commit above is durable. A crash
    # here leaves only orphan receipts, retired on the next worker step.
    obsolete = activated if batch is not None else set(receipts)
    if batch is None and moves:
        intake.repository.clear_reviews(moves)
    if obsolete:
        intake.repository.clear_receipts(obsolete)
    return bool(activated)


def recover(intake) -> bool:
    if not intake._recover_batches or not intake.path.exists():
        return False
    with intake._batch_gate:
        changed = settle(intake)
    intake.cleanup_batches()
    intake._recover_batches = False
    return changed


def compensate(worker) -> bool:
    """The worker owns publication scheduling. A cancel request only records intent."""
    from . import knowledge_removal

    intake = worker.queue
    if not intake.path.exists():
        return False
    with intake._db() as db:
        row = db.execute("SELECT id FROM batches WHERE status='cancelling' ORDER BY updated LIMIT 1").fetchone()
        if not row or batches.urgent(db):
            return False
        batch = row[0]
        try:
            members = published(db, batch)
            if not members:
                raise Incomplete
        except Incomplete as exc:
            freeze(db, batch, exc)
            return True
        expected = {uid: stamp for uid, (stamp, _) in members.items()}

    def cancelled():
        writes = worker.vision.writes
        return not worker.scheduler.available or worker.vision._stop.is_set() or writes.draining or writes.closed

    with worker.scheduler.knowledge_work(publish=True):
        receipt = secrets.token_hex(16)
        with intake._db() as db:
            db.execute("INSERT INTO batch_intents VALUES(?,?,NULL,'{}')", (receipt, batch))
        intake._recover_batches = True
        try:
            knowledge_removal.restore(worker.repository, worker.scheduler.publisher, Originals(intake, batch, members),
                                      expected, cancelled, activation=partial(intake.activation, batch, receipt, None,
                                                                             cancelled), intake=intake)
        except (knowledge_removal.Conflict, RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
            if recover(intake):
                return True
            reason = str(exc) if isinstance(exc, (knowledge_removal.Conflict, ValueError)) else "补偿发布失败"
            with intake._db() as db:
                batches.transition(db, batch, "conflict", reason or "撤销目标已变化",
                                   issue=getattr(exc, "issue", "publish"), conflicts=getattr(exc, "conflicts", None))
            intake.generation += 1
            return True
        if not recover(intake):
            raise RuntimeError("未收到整批撤销的切版回执")
    return True
