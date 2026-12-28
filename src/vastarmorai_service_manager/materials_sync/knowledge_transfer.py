"""Portable, non-authorizing dispositions for previously published manual originals."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import json
import re
import sqlite3

from vastarmorai_mcp_materials import database
from vastarmorai_mcp_runtime.paths import ordinary_path

from . import knowledge_retained
from .schema import encode


RECORD = "manualSummaryDisposition"
REVIEWS = "localKnowledgeReviewTransfers"
_LEGACY_WAITS = """
    SELECT json_extract(item,'$.id'),json_extract(item,'$.expectedStamp'),'waiting'
    FROM jobs JOIN pieces ON job=id WHERE status='failed' AND action IN ('enrich','reprocess')
    AND changed=1 AND json_extract(item,'$.id')=json_extract(args,'$.summaryWait.entryId')
"""


def _initialize_positions(db):
    """Capture pre-upgrade gaps before review settlement or cleanup can retire their drafts."""
    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='deferred_positions'").fetchone():
        return
    db.execute("CREATE TABLE deferred_positions(entry TEXT, stamp TEXT, gaps TEXT NOT NULL,"
               "PRIMARY KEY(entry,stamp)) STRICT")
    from . import knowledge_projection

    # Piece order survives retries and splits. Job timestamps also change on pause or resume.
    rows = db.execute("""
        SELECT item,checkpoint FROM pieces JOIN jobs ON job=id
        WHERE changed=1 AND checkpoint IS NOT NULL AND action='enrich'
        AND status IN ('queued','running','paused','failed')
        AND job NOT IN (SELECT job FROM batch_jobs)
        AND NOT coalesce(json_extract(args,'$.retryReading'),0)
        AND NOT coalesce(json_extract(args,'$.replacement'),0)
        ORDER BY pieces.rowid
    """)
    pending = {}
    for raw, saved in rows:
        item, draft = json.loads(raw), json.loads(saved)
        # The pair stamp binds the ordered assets. Restoration rechecks the extracted layout.
        if (not item.get("expectedStamp") or not item.get("digest") or item.get("expected") != item["digest"]
                or draft.get("binding") != knowledge_projection.binding(item)
                or not re.fullmatch("[0-9a-f]{64}", draft.get("skipLayout") or "")):
            continue
        key = item["id"], item["expectedStamp"]
        if positions := knowledge_projection.merge_positions(pending.get(key), draft):
            pending[key] = positions
        else:
            pending.pop(key, None)
    db.executemany("INSERT INTO deferred_positions VALUES(?,?,?)",
                   ((*key, encode(gaps)) for key, gaps in pending.items()))


def initialize(db):
    """Upgrade older queues once. Unfinished readings and private replacements have no disposition."""
    db.execute(knowledge_retained.SCHEMA)
    _initialize_positions(db)
    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='summary_outcomes'").fetchone():
        return
    db.execute("CREATE TABLE summary_outcomes(entry TEXT,stamp TEXT,result TEXT NOT NULL,"
               "PRIMARY KEY(entry,stamp)) STRICT")
    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='retained_summaries'").fetchone():
        db.execute("INSERT INTO summary_outcomes SELECT entry,stamp,'retained' FROM retained_summaries")
    db.execute("INSERT OR REPLACE INTO summary_outcomes " + _LEGACY_WAITS)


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


def reviewed(db, current, version, review: Review):
    if current.revision != review.revision:
        raise ValueError("审核资料版本已变化")
    moves = {}
    for path, stamp in review.stamps.items():
        rows = db.execute(
            "SELECT source FROM documents WHERE version IN (?,?) AND path=? AND section='Knowledge' "
            "ORDER BY version", (current.active, version, path)).fetchall()
        if len(rows) != 2:
            raise ValueError("审核原件缺失")
        previous, staged = (json.loads(source)["knowledge"] for source, in rows)
        fields = ("id", "dataset", "name", "digest", "relatedDigests")
        if staged["stamp"] != stamp or any(previous[k] != staged[k] for k in fields):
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


def _project(path, uid, moves, scope, retained=None):
    # An export can straddle both commits. Old outcomes are never removed by settlement.
    pending = {}
    local = {(entry, stamp): result for entry, stamp, result in _local(path, uid, retained, pending)
             if stamp in moves or scope.get(stamp) == entry}
    # The queue snapshot has closed before any historical originals are read.
    for original, key, verdict in knowledge_retained.recover(path, pending):
        if original in retained:
            knowledge_retained._merge(retained[original], key, verdict)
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


def _local(path, uid, retained, pending):
    from .knowledge_intake import QueueMismatch, _owner, _queue

    queue = _queue(path, uid)
    if not queue.exists():
        return
    identity = _owner(queue, uid)
    uri = ordinary_path(queue).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        if db.execute("SELECT * FROM owner").fetchall() != [identity] or _owner(queue, uid) != identity:
            raise QueueMismatch()
        if retained is not None:
            knowledge_retained.collect(db, retained)
            pending.update(knowledge_retained.drafts(db))
        if db.execute("SELECT 1 FROM sqlite_schema WHERE name='summary_outcomes'").fetchone():
            yield from db.execute("SELECT entry,stamp,result FROM summary_outcomes")
        else:
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name='retained_summaries'").fetchone():
                yield from db.execute("SELECT entry,stamp,'retained' FROM retained_summaries")
            yield from db.execute(_LEGACY_WAITS)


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
