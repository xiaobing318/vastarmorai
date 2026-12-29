"""Private, append-only review receipts. Chunks are independent of intake batch retention."""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
import json
import re
import time
import unicodedata

from vastarmorai_mcp_materials import database

from . import catalog, knowledge_transfer, review_sheets as sheets
from .schema import encode, writer

_OP = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
_SHA = re.compile("[0-9a-f]{64}")
_TARGET = ("sheetId", "version", "revision", "epoch", "snapshot")
_INVALID = "审核决定、分块内容或顺序无效"
_CHANGED = "审核单已变化或操作号已被使用"
_ACTIVE = ("staging", "staged", "queued", "processing")
_STALE_SECONDS = 3600


class Missing(LookupError):
    """Do not reveal whether another session owns this operation."""


@dataclass(frozen=True, slots=True)
class Cutover:
    operation: str
    digest: str
    revision: str
    transition: knowledge_transfer.Transition | None = None


@dataclass(slots=True)
class Operation:
    id: str
    owner: str
    library: str
    sheet: str
    version: int
    revision: str
    epoch: int
    snapshot: str
    state: str
    changed: int
    digest: str
    receipt: str

    def result(self, db):
        info = json.loads(self.receipt)
        info.update(operationId=self.id, sheetId=self.sheet, state=self.state)
        if self.digest:
            info["digest"] = self.digest
        if self.state in ("staging", "staged"):
            info["seq"] = db.execute("SELECT max(seq) FROM review_chunks WHERE operation=?", (self.id,)).fetchone()[0]
        return info

    def bound(self, head):
        if ((head.uuid, head.active, head.revision, head.epoch) != (self.library, self.version, self.revision, self.epoch)
                or head.pending is not None):
            raise catalog.StaleRevision(_CHANGED)


def _require(condition):
    if not condition:
        raise ValueError(_INVALID)


def _operation(db, key, owner=None):
    _require(isinstance(key, str) and _OP.fullmatch(key))
    row = db.execute("SELECT * FROM review_operations WHERE id=?", (key,)).fetchone()
    if not row or owner is not None and owner != row[1]:
        raise Missing
    return Operation(*row)


def _terminal(db, key, state, receipt):
    db.execute("UPDATE review_operations SET state=?,changed=?,receipt=? WHERE id=?",
               (state, int(time.time()), encode(receipt), key))
    # Keep sequence numbers and content digests for exact retries, never keep
    # the administrator's private guidance in a published receipt.
    db.execute("UPDATE review_chunks SET body='' WHERE operation=?", (key,))


def recover(db):
    """The previous process had different sessions, leases and model identities."""
    head = database.read_head(db)
    for key, status in db.execute("SELECT id,state FROM review_operations WHERE state IN "
                                  "('staging','staged','processing','failed')").fetchall():
        if status == "processing":
            # Taking a refusal and writing its veto are separate transactions.
            # Both publishers advance the epoch in the veto transaction itself.
            op = _operation(db, key)
            if op.revision == head.revision:
                op.bound(head)
                details = _counts(_contents(db, op))
                _require(op.receipt == encode(details))
                if details["original"]:
                    # Preserve priority over later commits. The worker revalidates
                    # the entire manifest, policy and original before any change.
                    db.execute("UPDATE review_operations SET state='queued',changed=min(changed,coalesce(("
                               "SELECT min(changed)-1 FROM review_operations WHERE state='queued'),changed)) "
                               "WHERE id=?", (key,))
                    continue
            _terminal(db, key, "aborted", {"message": "上次审核中断，已生效的限制仍然保留"})
        else:
            _terminal(db, key, "expired", {})


def _stale(db):
    return db.execute("SELECT id FROM review_operations WHERE changed<? "
                      "AND state IN ('staging','staged','failed') ORDER BY changed LIMIT 128",
                      (int(time.time()) - _STALE_SECONDS,))


def _expire(db):
    for key, in _stale(db).fetchall():
        _terminal(db, key, "expired", {})


def sweep(repository):
    """Recheck under the writer lock and leave idle databases read-only."""
    with database.reader(repository.path) as db:
        if not _stale(db).fetchone():
            return
    with writer(repository.path) as db:
        _expire(db)


def _validate_items(items):
    _require(isinstance(items, list) and 1 <= len(items) <= 50)
    seen = set()
    for row in items:
        _require(isinstance(row, dict) and isinstance(key := row.get("itemId"), str)
                 and 0 < len(key) <= 128 and key not in seen and key.isprintable())
        seen.add(key)
        choice = row.get("choice")
        _require(choice in ("accept", "original", "guide"))
        if choice != "guide":
            _require(row.keys() == {"itemId", "choice"})
            continue
        guide = row.get("guide")
        _require(row.keys() == {"itemId", "choice", "guide"} and isinstance(guide, str)
                 and 0 < len(guide) <= 1000 and guide.strip()
                 and all(c in "\n\t" or unicodedata.category(c) not in ("Cf", "Cc", "Cs") for c in guide))


def _header(body):
    _require(isinstance(body, dict) and body.keys() == {*_TARGET, "operationId", "seq", "last", "items"})
    sheets.origin(body["sheetId"])
    _require(isinstance(body["operationId"], str) and _OP.fullmatch(body["operationId"])
             and type(body["version"]) is int and 1 <= body["version"] < 2**63
             and isinstance(body["revision"], str) and 0 < len(body["revision"]) <= 128 and body["revision"].isascii()
             and type(body["epoch"]) is int and 0 <= body["epoch"] < 2**63
             and isinstance(body["snapshot"], str) and _SHA.fullmatch(body["snapshot"])
             and type(body["seq"]) is int and 0 <= body["seq"] < 65536 and type(body["last"]) is bool)
    _validate_items(body["items"])
    _require(len(encode(body).encode()) <= 32768)
    return tuple(body[k] for k in _TARGET)


def _manifest(op, rows):
    return sheets.digest([op.library, op.owner, op.id, op.sheet, op.version, op.revision,
                          op.epoch, op.snapshot, rows])


def _parts(db, op):
    return db.execute("SELECT seq,final,digest FROM review_chunks WHERE operation=? ORDER BY seq",
                      (op.id,)).fetchall()


def _replay(db, key, owner, target, seq, chunk):
    op = _operation(db, key, owner)
    if (op.sheet, op.version, op.revision, op.epoch, op.snapshot) != target:
        raise catalog.StaleRevision(_CHANGED)
    old = db.execute("SELECT digest FROM review_chunks WHERE operation=? AND seq=?", (key, seq)).fetchone()
    if old:
        if old[0] != chunk:
            raise catalog.StaleRevision(_CHANGED)
        return {**op.result(db), "seq": seq}
    return None


def stage(scheduler, owner, body):
    target = _header(body)
    key, seq, final = body["operationId"], body["seq"], body["last"]
    chunk = sheets.digest([seq, final, body["items"]])
    repository = scheduler.repository
    # A response may have been lost after publication. An exact replay still
    # receives its receipt even though the original sheet is no longer current.
    with database.reader(repository.path) as db:
        if db.execute("SELECT 1 FROM review_operations WHERE id=?", (key,)).fetchone():
            if result := _replay(db, key, owner, target, seq, chunk):
                return result
        else:
            _require(seq == 0)
    _, rows = sheets.checked(scheduler, *target)
    _permitted(rows, body["items"])
    limit = sum(bool(public["choices"]) for public, _ in rows.values())
    return _store(repository, owner, body, target, chunk, limit)


def _store(repository, owner, body, target, chunk, limit):
    key, seq, final = body["operationId"], body["seq"], body["last"]
    with writer(repository.path) as db:
        _expire(db)
        head = database.read_head(db)
        if not db.execute("SELECT 1 FROM review_operations WHERE id=?", (key,)).fetchone():
            _require(seq == 0)
            db.execute("INSERT INTO review_operations(id,owner,library,sheet,version,revision,epoch,snapshot,"
                       "state,changed) VALUES(?,?,?,?,?,?,?,?,'staging',?)",
                       (key, owner, head.uuid, *target, int(time.time())))
        if result := _replay(db, key, owner, target, seq, chunk):
            return result
        op = _operation(db, key, owner)
        op.bound(head)
        if op.state != "staging":
            raise catalog.StaleRevision(_CHANGED)
        last, count, size = db.execute(
            "SELECT max(seq),coalesce(sum(json_array_length(body)),0),coalesce(sum(length(CAST(body AS BLOB))),0) "
            "FROM review_chunks WHERE operation=?", (key,)).fetchone()
        _require(seq == (0 if last is None else last + 1))
        encoded = encode(body["items"])
        # Budget for a 128-character ID, 1,000 guide characters in UTF-8 and JSON framing.
        _require(count + len(body["items"]) + int(not final) <= limit and size + len(encoded.encode()) <= limit * 4608)
        keys = {row["itemId"] for row in body["items"]}
        prior = db.execute("SELECT json_extract(i.value,'$.itemId') FROM review_chunks, json_each(body) AS i "
                           "WHERE operation=?", (key,))
        _require(all(item not in keys for item, in prior))
        db.execute("INSERT INTO review_chunks VALUES(?,?,?,?,?)", (key, seq, final, chunk, encoded))
        stamp = _manifest(op, _parts(db, op)) if final else ""
        db.execute("UPDATE review_operations SET changed=?,state=?,digest=? WHERE id=?",
                   (int(time.time()), "staged" if final else "staging", stamp, key))
        return _operation(db, key).result(db)


def _contents(db, op):
    parts = _parts(db, op)
    _require(parts and _manifest(op, parts) == op.digest)
    items = {}
    for i, (seq, final, stamp, raw) in enumerate(db.execute(
            "SELECT seq,final,digest,body FROM review_chunks WHERE operation=? ORDER BY seq", (op.id,))):
        _require(seq == i and final == int(i == len(parts) - 1))
        chunk = json.loads(raw)
        _validate_items(chunk)
        _require(sheets.digest([seq, bool(final), chunk]) == stamp)
        for row in chunk:
            key = row["itemId"]
            _require(key not in items)
            items[key] = row
    return items


def _permitted(current, items):
    for row in items:
        key = row["itemId"]
        if key not in current or row["choice"] not in current[key][0]["choices"]:
            raise catalog.StaleRevision("审核位置、权限或独立复核结果已变化")


def validate(scheduler, op, items):
    _, current = sheets.checked(scheduler, op.sheet, op.version, op.revision, op.epoch, op.snapshot)
    _permitted(current, items.values())


def check_publication(db, revision):
    """Called before reserving a candidate or advancing a revision in place.

    The veto itself moves the epoch, so its own subsequent publication is eligible.
    """
    if db.execute(
        "SELECT 1 FROM review_operations WHERE state IN ('queued','processing') AND revision=? "
        "AND (json_type(receipt,'$.original') IS NOT 'integer' OR json_extract(receipt,'$.original')<>0) "
        "LIMIT 1", (revision,),
    ).fetchone():
        raise catalog.StaleRevision("有待执行的拒绝操作，请刷新后重新核对")


def check_approval(repository, revision):
    with database.reader(repository.path) as db:
        if database.read_head(db).revision != revision:
            raise catalog.StaleRevision(_CHANGED)
        check_publication(db, revision)


def _counts(items):
    counts = Counter(row["choice"] for row in items.values())
    return dict(accepted=counts["accept"], original=counts["original"], guided=counts["guide"])


def commit(scheduler, owner, key, stamp):
    _require(isinstance(stamp, str) and _SHA.fullmatch(stamp))
    path = scheduler.repository.path
    with database.reader(path) as db:
        op = _operation(db, key, owner)
        if op.digest != stamp:
            raise catalog.StaleRevision(_CHANGED)
        if op.state != "staged":
            return op.result(db)
        op.bound(database.read_head(db))
        items = _contents(db, op)
    validate(scheduler, op, items)
    # Do not hold a writer or the review cache lock while reading private originals.
    details = _counts(items)
    intake = getattr(scheduler, "intake", None)
    # Order a validated refusal against both the first veto write and final activation.
    interrupted = None
    with intake._batch_gate if intake and details["original"] else nullcontext():
        with writer(path) as db:
            _expire(db)
            latest = _operation(db, key, owner)
            if latest.digest != stamp:
                raise catalog.StaleRevision(_CHANGED)
            if latest.state == "staged":
                latest.bound(database.read_head(db))
                if details["original"]:
                    # Keep an earlier refusal on the same revision first. Once its veto
                    # advances the revision, even its remaining model work must yield.
                    interrupted = db.execute(
                        "SELECT id FROM review_operations WHERE state='processing' AND "
                        "(revision<>? OR json_extract(receipt,'$.original')=0)", (latest.revision,)).fetchone()
                # Use the existing queue index as a logical clock for commits in the same
                # second. Row IDs follow staging order, which may be the reverse of submission.
                db.execute("UPDATE review_operations SET changed=max(?,coalesce(("
                           "SELECT max(changed)+1 FROM review_operations WHERE state='queued'),0)),"
                           "state='queued',receipt=? WHERE id=?", (int(time.time()), encode(details), key))
            result = _operation(db, key).result(db)
        if interrupted:
            scheduler.interrupted_review = interrupted[0]
        return result


def status(repository, owner, key):
    with database.reader(repository.path) as db:
        return _operation(db, key, owner).result(db)


def abort(repository, owner, key):
    with writer(repository.path) as db:
        op = _operation(db, key, owner)
        if op.state in ("staging", "staged", "failed"):
            _terminal(db, key, "aborted", {})
        elif op.state not in ("expired", "aborted"):
            raise catalog.StaleRevision("审核已提交，不能丢弃")
        return _operation(db, key).result(db)


def take(repository):
    with writer(repository.path) as db:
        found = db.execute("SELECT id FROM review_operations WHERE state='queued' "
                           "ORDER BY json_extract(receipt,'$.original')>0 DESC,changed,rowid LIMIT 1").fetchone()
        if found:
            db.execute("UPDATE review_operations SET state='processing',changed=? WHERE id=?",
                       (int(time.time()), found[0]))
            return _operation(db, found[0])


def read(repository, op):
    with database.reader(repository.path) as db:
        op.bound(database.read_head(db))
        return _contents(db, op)


def retire(repository, revision):
    """A committed veto invalidates its baseline even if the same sheet waits on a model."""
    with writer(repository.path) as db:
        pending = db.execute("SELECT id FROM review_operations WHERE state='queued' AND revision=?",
                             (revision,)).fetchall()
        for key, in pending:
            _terminal(db, key, "failed", {"message": _CHANGED})


def fail(repository, op, message):
    with writer(repository.path) as db:
        if _operation(db, op.id).state == "processing":
            _terminal(db, op.id, "failed", {"message": message})


def finish(db, marker: Cutover, previous):
    """Called by Repository.activate inside the same transaction as the new version pointer."""
    op = _operation(db, marker.operation)
    head = database.read_head(db)
    if (marker.revision != previous.revision or head.uuid != op.library or op.version != previous.active
            or op.state != "processing" or marker.digest != op.digest):
        raise catalog.StaleRevision(_CHANGED)
    if sheets.origin(op.sheet) == "manual":
        if marker.transition is None or sheets._target("manual", marker.transition.entry) != op.sheet:
            raise catalog.StaleRevision(_CHANGED)
        knowledge_transfer.reviewed(db, previous, head.active, marker.transition)
    elif marker.transition is not None:
        raise catalog.StaleRevision(_CHANGED)
    result = json.loads(op.receipt)
    result.update(version=head.active, revision=head.revision)
    _terminal(db, op.id, "done", result)
