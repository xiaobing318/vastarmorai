"""Portable, non-authorizing dispositions for previously published manual originals."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import json
import re
import sqlite3

from vastarmorai_mcp_materials import database, manual_frames
from vastarmorai_mcp_runtime.paths import ordinary_path

from . import knowledge_retained
from .schema import encode


RECORD = "manualSummaryDisposition"
REVIEWS = "localKnowledgeReviewTransfers"


def initialize(db):
    """Only called while building a fresh private queue."""
    db.execute(knowledge_retained.SCHEMA)
    db.execute("CREATE TABLE deferred_positions(entry TEXT, stamp TEXT, gaps TEXT NOT NULL,"
               "PRIMARY KEY(entry,stamp)) STRICT")
    db.execute("CREATE TABLE summary_outcomes(entry TEXT,stamp TEXT,result TEXT NOT NULL,"
               "PRIMARY KEY(entry,stamp)) STRICT")


def _checked(records):
    if not isinstance(records, dict) or any(not re.fullmatch("[0-9a-f]{64}", key)
                                            or result not in ("waiting", "retained")
                                            for key, result in records.items()):
        raise ValueError("迁入资料理解状态无效")
    return records


@dataclass(frozen=True)
class Review:
    key: str
    revision: str
    # A review has no new original. Its candidate must match the staged source exactly.
    stamps: dict[str, str]


@dataclass(frozen=True, slots=True)
class Transition:
    """One sheet changes the interpretation, never the underlying original."""
    entry: str
    before: str
    after: str


def reviewed(db, current, version, review: Review | Transition):
    if isinstance(review, Transition):
        from .knowledge_store import _path

        stamps = {_path(review.entry): review.after}
    else:
        if current.revision != review.revision:
            raise ValueError("审核资料版本已变化")
        stamps = review.stamps
    moves = {}
    for path, stamp in stamps.items():
        rows = db.execute(
            "SELECT source FROM documents WHERE version IN (?,?) AND path=? AND section='Knowledge' "
            "ORDER BY version", (current.active, version, path)).fetchall()
        if len(rows) != 2:
            raise ValueError("审核原件缺失")
        previous, staged = (json.loads(source)["knowledge"] for source, in rows)
        if isinstance(review, Transition) and (previous["id"], previous["stamp"]) != (review.entry, review.before):
            raise ValueError("审核原件印记已变化")
        fields = ("id", "dataset", "name", "digest", "relatedDigests")
        if (staged["stamp"] != stamp or any(previous[k] != staged[k] for k in fields)
                or manual_frames.seal(previous) != manual_frames.seal(staged)):
            raise ValueError("审核资料原件或附件已变化")
        moves[previous["stamp"]] = (previous["id"], stamp)
    remember(db, moves, current.epoch + 1)


def remember(db, moves, epoch):
    """Seal the exact transitions alongside the veto or the final activation, even at retention one."""
    from .repository import _update_observations

    if not moves:
        return
    _update_observations(db, REVIEWS, {before: [uid, after, epoch] for before, (uid, after) in moves.items()})
    inherited = _checked(_read(db, RECORD))
    _update_observations(db, RECORD, {after: inherited[before] for before, (_, after) in moves.items()
                                      if before in inherited})


def _read(db, key):
    row = db.execute("SELECT content FROM maintenance WHERE name=?", (key,)).fetchone()
    return json.loads(row[0]) if row else {}


def _project(path, uid, moves, scope, retained=None, *, all_originals=False):
    # An export can straddle both commits. Old outcomes are never removed by settlement.
    pending = {}
    rows = _local(path, uid, retained, pending, all_originals=all_originals)
    local = {(entry, stamp): result for entry, stamp, result in rows if stamp in moves or scope.get(stamp) == entry}
    # The queue snapshot has closed before any historical originals are read.
    for original, key, verdict in knowledge_retained.recover(path, pending):
        if all_originals or original in retained:
            knowledge_retained._merge(retained.setdefault(original, {}), key, verdict)
    for before, (entry, after, _) in moves.items():
        if (entry, before) in local:
            local.setdefault((entry, after), local[entry, before])
    return {stamp: result for (entry, stamp), result in local.items() if scope.get(stamp) == entry}


def imported(repository):
    with database.reader(repository.path) as db:
        moves = _read(db, REVIEWS)
        records = _checked(_read(db, RECORD))
        if not moves:
            return records
        uid = database.read_head(db).uuid
    scope = {after: entry for entry, after, _ in moves.values()}
    records.update(_project(repository.path, uid, moves, scope))
    return records


def _local(path, uid, retained, pending, *, all_originals=False):
    from .knowledge_intake import QueueMismatch, _owner, _queue, check_format

    queue = _queue(path, uid)
    if not queue.exists():
        return
    identity = _owner(queue, uid)
    uri = ordinary_path(queue).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        check_format(db)
        if db.execute("SELECT * FROM owner").fetchall() != [identity] or _owner(queue, uid) != identity:
            raise QueueMismatch()
        if retained is not None:
            knowledge_retained.collect(db, retained, all_originals=all_originals)
            pending.update(knowledge_retained.drafts(db))
        yield from db.execute("SELECT entry,stamp,result FROM summary_outcomes")


def transfer(copy, path, uid, inherited, moves, safety="{}", *, stamps: dict[str, tuple[str, str]]):
    """Settle against original stamps first, then bind outcomes to the projected editions."""
    target = set(copy.execute(
        "SELECT json_extract(source,'$.knowledge.id'),json_extract(source,'$.knowledge.stamp') "
        "FROM documents WHERE section='Knowledge'"))
    if set(stamps.values()) != target:
        raise ValueError("迁出原件与审核状态不匹配")
    scope = {before: entry for before, (entry, _) in stamps.items()}
    if not scope:
        return
    records = {stamp: value for stamp, value in _checked(json.loads(inherited)).items() if stamp in scope}
    retained = knowledge_retained.scope(copy, safety)
    records.update(_project(path, uid, json.loads(moves), scope, retained))
    limited = {key: group for key, group in retained.items() if group}
    if limited:
        copy.execute("INSERT INTO maintenance VALUES(?,?)", (knowledge_retained.RECORD, encode(limited)))
    if records:
        projected = {}
        for before, value in _checked(records).items():
            _, stamp = stamps[before]
            # Two editions may differ only in private fields. A waiting
            # original must stay suspended even when both project identically.
            if projected.get(stamp) != "waiting":
                projected[stamp] = value
        copy.execute("INSERT INTO maintenance VALUES(?,?)", (RECORD, encode(_checked(projected))))


def validate(db: sqlite3.Connection) -> None:
    """Accept only non-authorizing dispositions tied to pairs in these exported editions."""
    for name, raw in db.execute("SELECT name,content FROM maintenance WHERE name IN (?,?,?)",
                                (RECORD, REVIEWS, knowledge_retained.RECORD)):
        if name == REVIEWS:
            raise ValueError("迁入包中含有本机审核过渡记录")
        rows = json.loads(raw)
        if not rows or encode(rows) != raw:
            raise ValueError("迁入资料的审核状态不规范")
        if name == RECORD:
            pending = set(_checked(rows))
            for stamp, in db.execute("SELECT json_extract(source,'$.knowledge.stamp') FROM documents "
                                     "WHERE section='Knowledge'"):
                pending.discard(stamp)
            if pending:
                raise ValueError("迁入资料的理解状态未绑定到已发布原件")
        else:
            scope = knowledge_retained.scope(db, raw)
            if rows != {owner: limits for owner, limits in scope.items() if limits}:
                raise ValueError("迁入资料的安全记录未绑定到已发布原件")
