"""Receive same-origin WebUI archives and publish verified revisions in SQLite."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import math
import re
import shutil
import secrets
import sqlite3
import time
import uuid
from collections import deque
from collections.abc import Collection, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import quote

from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .state import checked_database


CHUNK = 256 * 1024
SCHEMA_VERSION = 3
ARCHIVE_APPLICATION_ID = 0x56415349  # VASI, the SQLite file identifier for the session archive.
TITLE_PREVIEW_LENGTH = 2048
NODE_PREVIEW_LENGTH = 120
LABEL_SEGMENT_LENGTH = 4096
# ECMAScript WhiteSpace and LineTerminator, as used by the UI's String.trim().
_JS_TRIM = r"\t-\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_TITLE_CONTENT = re.compile(rf"[^{_JS_TRIM}](?:.*[^{_JS_TRIM}])?", re.DOTALL)
_TITLE_WORD = re.compile(r"[^ \t\n\r\f]+")
MAX_SAFE_INT = (1 << 53) - 1
# Leave room for the other columns below SQLite's one-billion-byte row limit.
# Large messages retain their full wire BLOB while the parser elides inline media.
MAX_RECORD = 950_000_000
MAX_JSON_RECORD = 128 * 1024 * 1024
COMPACT_MESSAGE_THRESHOLD = 8 * 1024 * 1024
MAX_MANIFEST = 32 * 1024 * 1024
STAGE_TTL = 24 * 60 * 60
LIVE_RESERVATION_TTL = 15 * 60
LIVE_LEASE_REFRESH = 60
SOURCE_LIVE_RESERVATIONS = 32
TOTAL_LIVE_RESERVATIONS = 256
SOURCE_TRANSFER_LIMIT = 2 * 1024**3
TOTAL_TRANSFER_LIMIT = 4 * 1024**3
MIN_DISK_FREE = 64 * 1024**2
MAX_MANIFEST_ITEMS = 120_000
HEX = re.compile(r"[0-9a-f]{64}")
SCHEMA = """
CREATE TABLE archives (
    id TEXT PRIMARY KEY, source TEXT NOT NULL, conv_id TEXT NOT NULL,
    epoch INTEGER NOT NULL DEFAULT 1, deleted INTEGER NOT NULL DEFAULT 0,
    revision INTEGER NOT NULL DEFAULT 0, header BLOB, name TEXT NOT NULL DEFAULT '',
    activity INTEGER NOT NULL DEFAULT 0, received INTEGER NOT NULL DEFAULT 0,
    manifest_digest TEXT, action_hash TEXT, resume_key BLOB, curr_node TEXT, coverage TEXT,
    UNIQUE(source, conv_id)
);
CREATE INDEX archive_order ON archives(activity DESC, id) WHERE revision>0 AND deleted=0;
CREATE INDEX archive_live_leases ON archives(source,received) WHERE deleted=0 AND revision=0 AND received>0;
CREATE TABLE archive_clicks (
    archive_id TEXT NOT NULL REFERENCES archives(id) ON UPDATE CASCADE ON DELETE CASCADE,
    action_hash TEXT NOT NULL, epoch INTEGER NOT NULL, issued INTEGER NOT NULL,
    PRIMARY KEY(archive_id,action_hash)
);
CREATE INDEX archive_click_age ON archive_clicks(archive_id,issued DESC);
CREATE TABLE archive_catalog(singleton INTEGER PRIMARY KEY, revision INTEGER NOT NULL);
INSERT INTO archive_catalog VALUES(1,0);
CREATE TABLE archive_payloads (
    id INTEGER PRIMARY KEY, archive_id TEXT NOT NULL REFERENCES archives(id) ON DELETE CASCADE,
    sha256 TEXT NOT NULL, size INTEGER NOT NULL, data BLOB NOT NULL, UNIQUE(archive_id, sha256)
);
CREATE TABLE archive_tree_nodes (
    payload_id INTEGER PRIMARY KEY REFERENCES archive_payloads(id) ON DELETE CASCADE,
    parent TEXT, kind TEXT, preview TEXT NOT NULL, label_truncated INTEGER NOT NULL, tool_key TEXT
);
CREATE TABLE archive_tree_labels (
    payload_id INTEGER NOT NULL REFERENCES archive_tree_nodes(payload_id) ON DELETE CASCADE,
    segment INTEGER NOT NULL, text TEXT NOT NULL, PRIMARY KEY(payload_id,segment)
) WITHOUT ROWID;
CREATE TABLE archive_tree_calls (
    payload_id INTEGER NOT NULL REFERENCES archive_tree_nodes(payload_id) ON DELETE CASCADE,
    archive_id TEXT NOT NULL, ordinal INTEGER NOT NULL, call_key TEXT NOT NULL, PRIMARY KEY(payload_id,ordinal)
) WITHOUT ROWID;
CREATE INDEX archive_call_key ON archive_tree_calls(archive_id,call_key,payload_id);
CREATE TABLE archive_message_rows (
    archive_id TEXT NOT NULL REFERENCES archives(id) ON DELETE CASCADE, id TEXT NOT NULL,
    timestamp INTEGER NOT NULL, role TEXT NOT NULL, model TEXT, is_question INTEGER NOT NULL,
    payload_id INTEGER NOT NULL REFERENCES archive_payloads(id), view BLOB, PRIMARY KEY(archive_id,id)
);
CREATE INDEX archive_message_order ON archive_message_rows(archive_id,timestamp,id);
CREATE INDEX archive_question_count ON archive_message_rows(archive_id,is_question);
CREATE INDEX archive_message_model ON archive_message_rows(archive_id,model);
CREATE INDEX archive_message_payload ON archive_message_rows(payload_id);
CREATE VIEW archive_messages AS SELECT m.*, p.data FROM archive_message_rows m JOIN archive_payloads p ON p.id=m.payload_id;
CREATE TABLE archive_original_rows (
    archive_id TEXT NOT NULL REFERENCES archives(id) ON DELETE CASCADE,
    key TEXT NOT NULL, message_id TEXT NOT NULL, idx INTEGER NOT NULL, name TEXT NOT NULL,
    mime TEXT NOT NULL, payload_id INTEGER NOT NULL REFERENCES archive_payloads(id),
    PRIMARY KEY(archive_id,message_id,idx)
);
CREATE INDEX archive_original_key ON archive_original_rows(archive_id,key);
CREATE INDEX archive_original_payload ON archive_original_rows(payload_id);
CREATE VIEW archive_originals AS SELECT o.*,p.id AS rowid,p.sha256,p.size,p.data
    FROM archive_original_rows o JOIN archive_payloads p ON p.id=o.payload_id;
CREATE TABLE archive_batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT, archive_id TEXT NOT NULL REFERENCES archives(id) ON DELETE CASCADE,
    revision INTEGER NOT NULL, touched INTEGER NOT NULL, bytes INTEGER NOT NULL DEFAULT 0,
    file_count INTEGER NOT NULL DEFAULT 0, UNIQUE(archive_id,revision)
);
CREATE INDEX archive_stage_age ON archive_batches(touched);
CREATE TABLE archive_files (
    id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id INTEGER NOT NULL REFERENCES archive_batches(id) ON DELETE CASCADE,
    key TEXT NOT NULL, sha256 TEXT NOT NULL, total INTEGER NOT NULL, received INTEGER NOT NULL DEFAULT 0,
    bytes INTEGER NOT NULL DEFAULT 0, payload_id INTEGER REFERENCES archive_payloads(id),
    title TEXT, stamp INTEGER, role TEXT, model TEXT, question INTEGER, view BLOB,
    curr_node TEXT, coverage TEXT, UNIQUE(batch_id,key)
);
CREATE INDEX archive_staged_payload ON archive_files(payload_id);
CREATE TABLE archive_chunks (
    file_id INTEGER NOT NULL REFERENCES archive_files(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,data BLOB NOT NULL, PRIMARY KEY(file_id,idx)
) WITHOUT ROWID;
"""


class ArchiveError(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status = status
        self.code = code


class UnsupportedArchiveSchema(ArchiveError):
    def __init__(self):
        super().__init__(409, "archive_format_unsupported")


def _invalid() -> ArchiveError:
    return ArchiveError(400, "invalid_archive")


def _archive_format(db):
    # Read both header values and the empty-schema check in the same snapshot.
    # Concurrent first opens can observe either the new file or the complete store.
    version, owner, empty = db.execute("""
        SELECT user_version,application_id,
               CASE WHEN user_version=0 AND application_id=0
                    THEN NOT EXISTS(SELECT 1 FROM sqlite_schema) ELSE 0 END
        FROM pragma_user_version, pragma_application_id
    """).fetchone()
    if version == SCHEMA_VERSION and owner == ARCHIVE_APPLICATION_ID:
        return "current"
    return "empty" if empty else "unsupported"


def is_current_archive(db: sqlite3.Connection) -> bool:
    """Identify a published archive on a read-only connection, including downloads."""
    return _archive_format(db) == "current"


def _ensure_schema(db):
    # Enabling WAL on separate connections can fail immediately with SQLITE_BUSY,
    # even with a busy_timeout. Retry initialization after releasing every read/write
    # transaction, so the process that won the lock can commit the complete schema.
    deadline = time.monotonic() + 3
    while True:
        try:
            state = _archive_format(db)
            if state == "current":
                return
            if state != "empty":
                raise UnsupportedArchiveSchema()
            db.execute("PRAGMA journal_mode=WAL").fetchone()
            with _write(db):
                state = _archive_format(db)
                if state == "current":
                    return
                if state != "empty":
                    raise UnsupportedArchiveSchema()
                for statement in SCHEMA.split(";"):
                    if statement.strip():
                        db.execute(statement)
                db.execute(f"PRAGMA application_id={ARCHIVE_APPLICATION_ID}")
                db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            return
        except sqlite3.DatabaseError as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 0xff
            if code in (sqlite3.SQLITE_NOTADB, sqlite3.SQLITE_FORMAT):
                raise UnsupportedArchiveSchema() from exc
            if code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or time.monotonic() >= deadline:
                raise
            time.sleep(0.02)


def _checked_archive_path(path: Path) -> Path:
    """Report a rejected archive or SQLite sidecar like a failed database open."""
    try:
        return checked_database(path)
    except ValueError as exc:
        raise sqlite3.OperationalError(str(exc)) from exc


def existing_archive_path(path: Path) -> Path | None:
    """Distinguish an absent archive from a rejected path before probing for a file."""
    path = _checked_archive_path(path)
    return path if path.is_file() else None


@contextmanager
def open_db(path: Path) -> Iterator[sqlite3.Connection]:
    path = _checked_archive_path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with _connect_archive(path) as db:
        yield db


@contextmanager
def _connect_archive(path: Path) -> Iterator[sqlite3.Connection]:
    """Open a path already validated by open_db or existing_archive_path."""
    with closing(sqlite3.connect(path, timeout=3, isolation_level=None)) as db:
        db.row_factory = sqlite3.Row
        # Closing the last writable connection also checkpoints a pre-existing WAL.
        # Defer this side effect until the file has been identified as our archive.
        option = sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE
        previous = db.getconfig(option)
        db.setconfig(option, True)
        db.execute("PRAGMA foreign_keys=ON")
        _ensure_schema(db)
        db.setconfig(option, previous)
        yield db


@contextmanager
def _write(db):
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.commit()
    except BaseException:
        db.rollback()
        raise


def _integer(value, maximum=MAX_SAFE_INT, minimum=0):
    if type(value) is not int or not minimum <= value <= maximum:
        raise _invalid()
    return value


def _string(value, maximum=256, *, empty=False):
    if not isinstance(value, str) or len(value) > maximum or (not empty and not value) or "\0" in value:
        raise _invalid()
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _invalid() from exc
    return value


def _digest(value):
    if not isinstance(value, str) or HEX.fullmatch(value) is None:
        raise _invalid()
    return value


def _key(value):
    value = _string(value, 270)
    if value not in ("header", "manifest"):
        kind, separator, identifier = value.partition(":")
        if not separator or kind not in ("message", "original"):
            raise _invalid()
        _string(identifier)
    return value


def _json(raw):
    def finite_number(text):
        number = float(text)
        if not math.isfinite(number):
            raise ValueError("Non-finite JSON number")
        return number

    try:
        value = json.loads(raw, parse_float=finite_number, parse_constant=finite_number)
    except (ValueError, RecursionError, UnicodeError) as exc:
        raise _invalid() from exc
    if not isinstance(value, dict):
        raise _invalid()
    return value


def _now():
    return int(time.time())


def _find(db, source, conv):
    return db.execute(
        "SELECT id,epoch,deleted,revision,received,activity,manifest_digest,action_hash,resume_key FROM archives "
        "WHERE source=? AND conv_id=?",
        (source, conv),
    ).fetchone()


def _admit_live_reservation(db, source, identifier, now):
    # A redeemed deletion keeps its incarnation even if the writer disappears.
    # Only an active lease or in-progress upload occupies a live writer's slot.
    used, source_used = db.execute("""
        SELECT count(*),coalesce(sum(source=?),0) FROM archives
        WHERE deleted=0 AND revision=0 AND received>0 AND id<>?
          AND (received>=? OR EXISTS(SELECT 1 FROM archive_batches b WHERE b.archive_id=archives.id))
    """, (source, identifier, (now - LIVE_RESERVATION_TTL) * 1000)).fetchone()
    if used >= TOTAL_LIVE_RESERVATIONS or source_used >= SOURCE_LIVE_RESERVATIONS:
        raise ArchiveError(429, "live_reservations_full")


def _renew_live_lease(db, source, row, now):
    if row["revision"] or row["received"] > (now - LIVE_LEASE_REFRESH) * 1000:
        return
    if row["received"] < (now - LIVE_RESERVATION_TTL) * 1000:
        _admit_live_reservation(db, source, row["id"], now)
    db.execute("UPDATE archives SET received=? WHERE id=?", (now * 1000, row["id"]))


def reserve_live_archive(path: Path, source: str, conv: str, epoch: int) -> str:
    """Give a sent WebUI message the ID that its first published archive will use."""
    _digest(source)
    _string(conv)
    _integer(epoch, minimum=1)
    now = _now()
    with open_db(path) as db, _write(db):
        row = _find(db, source, conv)
        _check_epoch(row, epoch)
        if row and (row["revision"] or row["received"]):
            _renew_live_lease(db, source, row, now)
            return row["id"]

        _expire_live(db, now)
        _admit_live_reservation(db, source, row["id"] if row else "", now)
        if row:
            # An upload or an explicitly redeemed deletion already created the ID.
            db.execute("UPDATE archives SET received=? WHERE id=?", (now * 1000, row["id"]))
            return row["id"]
        identifier = uuid.uuid4().hex
        db.execute("INSERT INTO archives(id,source,conv_id,received) VALUES(?,?,?,?)",
                   (identifier, source, conv, now * 1000))
        return identifier


def readonly_archive_uri(path: Path) -> str:
    """Keep extended Windows and UNC prefixes in the SQLite filename, outside the URI authority."""
    return "file:" + quote(str(path.absolute()), safe="") + "?mode=ro"


def lookup_live_archive(path: Path, source: str, conv: str, epoch: int) -> str | None:
    """Resolve a native removal after a page reload without creating a new archive or lease."""
    archive = existing_archive_path(path)
    if archive is None:
        return None
    with closing(sqlite3.connect(readonly_archive_uri(archive), uri=True)) as db:
        db.row_factory = sqlite3.Row
        state = _archive_format(db)
        if state == "empty":
            return None
        if state != "current":
            raise UnsupportedArchiveSchema()
        row = db.execute("SELECT id,epoch,deleted FROM archives WHERE source=? AND conv_id=?", (source, conv)).fetchone()
        if row is None:
            return None
        _check_epoch(row, epoch)
        return row["id"]


def touch_live_archive(path: Path, source: str, conv: str, epoch: int, archive_id: str) -> bool:
    """Validate the incarnation; persist a lease heartbeat at most once per minute."""
    now = _now()
    with open_db(path) as db:
        def current():
            row = db.execute(
                "SELECT id,revision,received FROM archives WHERE id=? AND source=? AND conv_id=? AND epoch=? AND deleted=0",
                (archive_id, source, conv, epoch),
            ).fetchone()
            if row is None or not (row["revision"] or row["received"]):
                raise ArchiveError(410, "archive_deleted")
            return row

        row = current()
        threshold = (now - LIVE_LEASE_REFRESH) * 1000
        if not row["revision"] and row["received"] <= threshold:
            with _write(db):
                _renew_live_lease(db, source, current(), now)
        return True


def live_archive_states(path: Path, ids: list[str]) -> dict[str, tuple[int, int]]:
    """Recheck the archive identities at delivery time, including unpublished live IDs."""
    archive = existing_archive_path(path) if ids else None
    if archive is None:
        return {}
    with _connect_archive(archive) as db:
        rows = db.execute("""
            SELECT id,epoch,revision FROM archives WHERE id IN (SELECT value FROM json_each(?))
            AND deleted=0 AND (revision>0 OR received>0)
        """, (json.dumps(ids),))
        return {row["id"]: (row["epoch"], row["revision"]) for row in rows}


def published_message_hashes(path: Path, archive_id: str, epoch: int, message_ids: list[str]) -> dict[str, str]:
    """Read the digest of the currently published wire message, without opening its payload."""
    archive = existing_archive_path(path) if message_ids else None
    if archive is None:
        return {}
    with _connect_archive(archive) as db:
        rows = db.execute("""
            SELECT m.id,p.sha256 FROM archives a JOIN archive_message_rows m ON m.archive_id=a.id
            JOIN archive_payloads p ON p.id=m.payload_id
            WHERE a.id=? AND a.epoch=? AND a.deleted=0 AND a.revision>0
              AND m.id IN (SELECT value FROM json_each(?))
        """, (archive_id, epoch, json.dumps(message_ids)))
        return {row["id"]: row["sha256"] for row in rows}


def _expire_live(db, now):
    return db.execute("""
        DELETE FROM archives WHERE deleted=0 AND revision=0 AND received>0 AND epoch=1 AND received<?
        AND NOT EXISTS(SELECT 1 FROM archive_batches b WHERE b.archive_id=archives.id)
    """, ((now - LIVE_RESERVATION_TTL) * 1000,)).rowcount


def expire_live_reservations(path: Path) -> int:
    """Retire abandoned transfers even when there are no new uploads."""
    archive = existing_archive_path(path)
    if archive is None:
        return 0
    with _connect_archive(archive) as db:
        with _write(db):
            now = _now()
            _expire(db, now, limit=16)
            return _expire_live(db, now)


def _check_epoch(row, epoch):
    if (row is None and epoch != 1) or (row and (row["deleted"] or row["epoch"] != epoch)):
        raise ArchiveError(410, "archive_deleted")


def _state(row):
    if row is None:
        return {"epoch": 1, "revision": 0, "deleted": False}
    return {"epoch": row["epoch"], "revision": row["revision"], "deleted": bool(row["deleted"])}


def _challenge(row, source, conv, action):
    # The key belongs to one deletion, survives gateway restarts, and rotates on
    # the next admin removal. A long model queue does not consume its lifetime.
    scope = json.dumps([source, conv, row["epoch"], action], separators=(",", ":")).encode()
    return hmac.digest(row["resume_key"], scope, "sha256").hex()


def _observation(row, source, conv):
    # This token identifies a particular deletion even after restoring a database
    # whose numeric epoch counter happens to match. It cannot redeem a click.
    scope = json.dumps(["observed-deletion", source, conv, row["id"], row["epoch"]], separators=(",", ":"))
    return hmac.digest(row["resume_key"], scope.encode(), "sha256").hex()


def _remember_click(db, archive_id, action, epoch):
    db.execute(
        "INSERT INTO archive_clicks VALUES(?,?,?,?)",
        (archive_id, action, epoch, time.time_ns()),
    )
    # Keep a bounded receipt cache for response-loss recovery. Previously
    # delivered signed proofs remain valid even if their receipt is evicted.
    db.execute(
        """DELETE FROM archive_clicks WHERE rowid IN (
            SELECT rowid FROM archive_clicks WHERE archive_id=? ORDER BY issued DESC LIMIT -1 OFFSET 256
        )""",
        (archive_id,),
    )


def _click(db, source, conv, action, *, recover, observation=None):
    row = _find(db, source, conv)
    result = _state(row)
    if not row or not row["deleted"] or action == row["action_hash"]:
        return result
    prior = db.execute(
        "SELECT epoch FROM archive_clicks WHERE archive_id=? AND action_hash=?", (row["id"], action)
    ).fetchone()
    if observation is not None and not hmac.compare_digest(observation, _observation(row, source, conv)):
        if not prior:
            # This click already belonged to a different deletion before its first
            # packet arrived. A later retry cannot substitute the latest observation.
            _remember_click(db, row["id"], action, 0)
        return result
    if prior and prior[0] != row["epoch"]:
        return result
    if not prior:
        if recover and observation is None:
            return result
        _remember_click(db, row["id"], action, row["epoch"])
    result["challenge"] = _challenge(row, source, conv, action)
    return result


def _open(db, source, conv, data):
    fields = set(data) - {"convId"}
    if not fields:
        row = _find(db, source, conv)
        result = _state(row)
        if row and row["deleted"]:
            result["observation"] = _observation(row, source, conv)
        return result
    registration = fields - {"observation"}
    if registration in ({"intentId"}, {"recoverIntentId"}):
        field = "intentId" if "intentId" in fields else "recoverIntentId"
        action = hashlib.sha256(_string(data[field]).encode()).hexdigest()
        observation = _digest(data["observation"]) if "observation" in fields else None
        with _write(db):
            return _click(
                db, source, conv, action, recover=field == "recoverIntentId", observation=observation
            )
    if fields != {"challenge", "actionId"}:
        raise _invalid()
    challenge = _string(data["challenge"], 90)
    action = hashlib.sha256(_string(data["actionId"]).encode()).hexdigest()
    with _write(db):
        row = _find(db, source, conv)
        if (
            not row
            or not row["resume_key"]
            or not hmac.compare_digest(challenge.encode(), _challenge(row, source, conv, action).encode())
        ):
            raise ArchiveError(410, "archive_deleted")
        if not row["deleted"]:
            return _state(row)
        db.execute(
            "UPDATE archives SET id=?,deleted=0,action_hash=? WHERE id=?",
            (uuid.uuid4().hex, action, row["id"]),
        )
        return {"epoch": row["epoch"], "revision": 0, "deleted": False}


def _collect(db, archive_id):
    db.execute(
        """DELETE FROM archive_payloads AS p WHERE archive_id=?
        AND NOT EXISTS(SELECT 1 FROM archive_message_rows WHERE payload_id=p.id)
        AND NOT EXISTS(SELECT 1 FROM archive_original_rows WHERE payload_id=p.id)
        AND NOT EXISTS(SELECT 1 FROM archive_files WHERE payload_id=p.id)""",
        (archive_id,),
    )


def delete_archives(db, ids: list[str]) -> int:
    """Delete explicit published or live incarnations inside the administrator's transaction."""
    if not db.in_transaction:
        raise RuntimeError("Archive deletion requires a transaction")
    count = 0
    catalog_changed = False
    for identifier in dict.fromkeys(ids):
        row = db.execute("SELECT revision FROM archives WHERE id=? AND deleted=0 AND (revision>0 OR received>0)",
                         (identifier,)).fetchone()
        if row is None:
            continue
        db.execute(
            """UPDATE archives SET deleted=1,epoch=epoch+1,revision=0,
            header=NULL,name='',activity=0,received=0,manifest_digest=NULL,resume_key=?,curr_node=NULL,coverage=NULL
            WHERE id=?""",
            (secrets.token_bytes(32), identifier),
        )
        for table in (
            "archive_batches",
            "archive_message_rows",
            "archive_original_rows",
            "archive_payloads",
        ):
            db.execute(f"DELETE FROM {table} WHERE archive_id=?", (identifier,))
        count += 1
        catalog_changed |= row["revision"] > 0
    if catalog_changed:
        db.execute("UPDATE archive_catalog SET revision=revision+1 WHERE singleton=1")
    return count


def _expire(db, now, *, limit=-1):
    old = db.execute(
        "SELECT DISTINCT archive_id FROM archive_batches WHERE touched<? LIMIT ?", (now - STAGE_TTL, limit)
    ).fetchall()
    for row in old:
        db.execute("DELETE FROM archive_batches WHERE archive_id=? AND touched<?", (row[0], now - STAGE_TTL))
        _collect(db, row[0])
        db.execute(
            "DELETE FROM archives WHERE id=? AND epoch=1 AND revision=0 AND deleted=0 "
            "AND (received=0 OR received<?) AND NOT EXISTS(SELECT 1 FROM archive_batches WHERE archive_id=?)",
            (row[0], (now - LIVE_RESERVATION_TTL) * 1000, row[0]),
        )


def _reserve_transfer(db, source, batch_id, total):
    """Admit a whole transfer, so concurrent partial files cannot block each other's last chunk."""
    count = db.execute("SELECT file_count FROM archive_batches WHERE id=?", (batch_id,)).fetchone()[0]
    # A multipart manifest is one additional file beyond the entries it describes.
    if count >= MAX_MANIFEST_ITEMS + 1:
        raise ArchiveError(413, "archive_manifest_too_large")
    allocated = db.execute(
        """SELECT coalesce(sum(f.total),0),coalesce(sum(CASE WHEN a.source=? THEN f.total END),0)
           FROM archive_files f JOIN archive_batches b ON b.id=f.batch_id
           JOIN archives a ON a.id=b.archive_id WHERE f.payload_id IS NULL""",
        (source,),
    ).fetchone()
    if (
        (allocated[0] + total) * CHUNK > TOTAL_TRANSFER_LIMIT
        or (allocated[1] + total) * CHUNK > SOURCE_TRANSFER_LIMIT
    ):
        raise ArchiveError(429, "archive_staging_full")
    # Unpublished verified objects can legitimately be larger than the transfer window.
    # Leave space for the incoming chunks, the verified SQLite BLOB and WAL writes.
    database = db.execute("PRAGMA database_list").fetchone()["file"]
    if shutil.disk_usage(database).free < MIN_DISK_FREE + total * CHUNK * 3:
        raise ArchiveError(507, "archive_disk_full")


def _drop_invalid_file(db, file):
    db.execute("DELETE FROM archive_files WHERE id=?", (file["id"],))
    db.execute(
        "UPDATE archive_batches SET bytes=bytes-?,file_count=file_count-1 WHERE id=?",
        (file["bytes"] + file["received"] * 256, file["batch_id"]),
    )


def _chunk(db, source, conv, data):
    if set(data) != {"convId", "epoch", "revision", "key", "index", "total", "sha256", "data"}:
        raise _invalid()
    epoch, revision = _integer(data["epoch"], minimum=1), _integer(data["revision"], minimum=1)
    key, digest = _key(data["key"]), _digest(data["sha256"])
    limit = MAX_MANIFEST if key == "manifest" else MAX_JSON_RECORD if key == "header" else MAX_RECORD
    total = _integer(data["total"], minimum=1)
    if total > (limit + CHUNK - 1) // CHUNK:
        raise ArchiveError(413, "archive_item_too_large")
    index = _integer(data["index"], total - 1)
    if not isinstance(data["data"], str) or len(data["data"]) > (CHUNK + 2) // 3 * 4:
        raise ArchiveError(413, "archive_chunk_too_large")
    try:
        raw = base64.b64decode(data["data"], validate=True)
    except (ValueError, binascii.Error) as exc:
        raise _invalid() from exc
    if len(raw) > CHUNK or (index != total - 1 and len(raw) != CHUNK) or (total > 1 and not raw):
        raise _invalid()
    if index * CHUNK + len(raw) > limit:
        raise ArchiveError(413, "archive_item_too_large")
    now = _now()
    with _write(db):
        _expire(db, now)
        row = _find(db, source, conv)
        _check_epoch(row, epoch)
        if row and row["revision"] > revision:
            raise ArchiveError(409, "stale_revision")
        if row and row["revision"] == revision:
            return {"ok": True, "revision": revision}
        if row is None:
            identifier = uuid.uuid4().hex
            db.execute("INSERT INTO archives(id,source,conv_id) VALUES(?,?,?)", (identifier, source, conv))
        else:
            identifier = row["id"]
        # The WebUI's revision is cumulative from its last server ACK. When an edit
        # supersedes a scan, reclaim its incomplete copy before applying upload quotas.
        batch = db.execute(
            "SELECT id,revision FROM archive_batches WHERE archive_id=? ORDER BY revision DESC LIMIT 1",
            (identifier,),
        ).fetchone()
        if batch and batch["revision"] > revision:
            raise ArchiveError(409, "stale_revision")
        if batch and batch["revision"] < revision:
            db.execute("DELETE FROM archive_batches WHERE archive_id=? AND revision<?", (identifier, revision))
            _collect(db, identifier)
            batch = None
        if not batch:
            active = db.execute(
                """SELECT count(*),coalesce(sum(a.source=?),0) FROM archive_batches AS b
                   JOIN archives AS a ON a.id=b.archive_id""",
                (source,),
            ).fetchone()
            if active[0] >= 256 or active[1] >= 32:
                raise ArchiveError(429, "archive_busy")
            batch_id = db.execute(
                "INSERT INTO archive_batches(archive_id,revision,touched) VALUES(?,?,?)",
                (identifier, revision, now),
            ).lastrowid
        else:
            batch_id = batch[0]
        file = db.execute(
            "SELECT id,total,sha256,payload_id,received,bytes FROM archive_files WHERE batch_id=? AND key=?",
            (batch_id, key),
        ).fetchone()
        existing = None
        if file:
            if file["total"] != total or file["sha256"] != digest:
                raise ArchiveError(409, "archive_chunk_conflict")
            if file["payload_id"] is not None:
                with db.blobopen("archive_payloads", "data", file["payload_id"], readonly=True) as blob:
                    blob.seek(index * CHUNK)
                    if blob.read(CHUNK) != raw:
                        raise ArchiveError(409, "archive_chunk_conflict")
                return {"ok": True}
            existing = db.execute(
                "SELECT data FROM archive_chunks WHERE file_id=? AND idx=?", (file["id"], index)
            ).fetchone()
            if existing:
                if existing[0] != raw:
                    raise ArchiveError(409, "archive_chunk_conflict")
            file_id = file["id"]
        else:
            _reserve_transfer(db, source, batch_id, total)
            file_id = db.execute(
                "INSERT INTO archive_files(batch_id,key,sha256,total) VALUES(?,?,?,?)",
                (batch_id, key, digest, total),
            ).lastrowid
            db.execute("UPDATE archive_batches SET file_count=file_count+1 WHERE id=?", (batch_id,))
        if existing:
            received, size = file["received"], file["bytes"]
        else:
            db.execute("INSERT INTO archive_chunks VALUES(?,?,?)", (file_id, index, raw))
            db.execute(
                "UPDATE archive_batches SET touched=?,bytes=bytes+? WHERE id=?", (now, len(raw) + 256, batch_id)
            )
            received, size = db.execute(
                "UPDATE archive_files SET bytes=bytes+?,received=received+1 WHERE id=? RETURNING received,bytes",
                (len(raw), file_id),
            ).fetchone()
    if received == total:
        try:
            _seal(db, identifier, revision, conv, (key, digest, size))
        except ArchiveError as exc:
            # A concurrent commit may have already retired this staging row. An
            # invalid completed JSON record must release its admission for a retry.
            with _write(db):
                current = _find(db, source, conv)
                _check_epoch(current, epoch)
                if current and current["revision"] == revision:
                    return {"ok": True, "revision": revision}
                if exc.status in (400, 413):
                    invalid = _file(db, identifier, revision, key)
                    if invalid and invalid["id"] == file_id and invalid["payload_id"] is None:
                        _drop_invalid_file(db, invalid)
            raise
    return {"ok": True}


def _item(value):
    if not isinstance(value, dict) or set(value) != {"key", "sha256", "size"}:
        raise _invalid()
    size = _integer(value["size"])
    if size > MAX_RECORD:
        raise ArchiveError(413, "archive_item_too_large")
    return _key(value["key"]), _digest(value["sha256"]), size


def _file(db, archive, revision, key):
    return db.execute(
        """SELECT f.* FROM archive_files f JOIN archive_batches b ON b.id=f.batch_id
        WHERE b.archive_id=? AND b.revision=? AND f.key=?""",
        (archive, revision, key),
    ).fetchone()


def _parts(db, file_id):
    for row in db.execute("SELECT data FROM archive_chunks WHERE file_id=? ORDER BY idx", (file_id,)):
        yield row[0]


def title_index(name: str) -> str:
    if len(name) < TITLE_PREVIEW_LENGTH:
        return name
    # Use the untrimmed string's offsets. Even large Unicode padding does not
    # require copying the title, and nonbreaking spaces inside it stay intact.
    content = _TITLE_CONTENT.search(name)
    if content is None:
        return ""
    # Normalize only the bounded index. Slice each match before copying so an
    # archive with a very long first word does not allocate another full title.
    words = []
    size = 0
    for word in _TITLE_WORD.finditer(name, *content.span()):
        if words:
            size += 1
        start, end = word.span()
        length = min(end - start, TITLE_PREVIEW_LENGTH + 1 - size)
        words.append(name[start:start + length])
        size += length
        if size > TITLE_PREVIEW_LENGTH:
            break
    preview = " ".join(words)[:TITLE_PREVIEW_LENGTH]
    # The old index never exceeded 2048 code points. A final flag in the new
    # 2049-character representation distinguishes exact fits from omitted text.
    if len(preview) == TITLE_PREVIEW_LENGTH:
        preview += "1" if size > TITLE_PREVIEW_LENGTH else "0"
    # A JSON string can contain a lone surrogate beyond its validated index.
    # SQLite TEXT must be UTF-8. Its complete escaped value stays in the header.
    return re.sub(r"[\ud800-\udfff]", "\ufffd", preview)


def _reference(value, maximum=256):
    # Malformed optional references cannot identify an archived message.
    if (isinstance(value, str) and 0 < len(value) <= maximum
            and "\0" not in value and not re.search(r"[\ud800-\udfff]", value)):
        return value
    return None


def _call_key(value):
    if isinstance(value, str) and value:
        return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()
    return None


def _tree_fields(message):
    label = message.get("content")
    if label is None:
        label = ""
    elif not isinstance(label, str):
        label = json.dumps(label, ensure_ascii=False, separators=(",", ":"))
    calls = message.get("toolCalls")
    if isinstance(calls, str):
        try:
            calls = json.loads(calls)
        except (ValueError, RecursionError):
            calls = None
    keys = []
    if isinstance(calls, list):
        for call in calls:
            # Match the reader's call list, which includes JSON objects/arrays only.
            if isinstance(call, (dict, list)):
                keys.append(_call_key(call.get("id")) if isinstance(call, dict) else None)
    return (
        _reference(message.get("parent")), _reference(message.get("type"), 64),
        label, _call_key(message.get("toolCallId")), keys,
    )


def _index_tree_node(db, archive, payload, fields):
    parent, kind, label, tool_key, calls = fields
    # SQLite TEXT cannot represent unpaired UTF-16 units. The raw wire export keeps them.
    def safe_segment(part):
        return re.sub(r"[\ud800-\udfff]", "\ufffd", part)

    truncated = len(label) > NODE_PREVIEW_LENGTH
    inserted = db.execute(
        """INSERT INTO archive_tree_nodes(payload_id,parent,kind,preview,label_truncated,tool_key)
           VALUES(?,?,?,?,?,?) ON CONFLICT(payload_id) DO NOTHING""",
        (payload, parent, kind, safe_segment(label[:NODE_PREVIEW_LENGTH]), truncated, tool_key),
    ).rowcount
    if not inserted:
        return
    if truncated:
        db.executemany(
            "INSERT INTO archive_tree_labels(payload_id,segment,text) VALUES(?,?,?)",
            ((payload, i // LABEL_SEGMENT_LENGTH, safe_segment(label[i:i + LABEL_SEGMENT_LENGTH]))
             for i in range(0, len(label), LABEL_SEGMENT_LENGTH)),
        )
    db.executemany(
        "INSERT INTO archive_tree_calls(payload_id,archive_id,ordinal,call_key) VALUES(?,?,?,?)",
        ((payload, archive, index, key) for index, key in enumerate(calls) if key is not None),
    )


def _fields(key, conv, obj, media=None):
    if key == "manifest" or key.startswith("original:"):
        return (None,) * 6
    if key == "header":
        if obj.get("id") != conv:
            raise _invalid()
        name = obj.get("name", "")
        # The full, unmodified name is in the header. Keep a bounded display/index value.
        if not isinstance(name, str):
            raise _invalid()
        _string(name[:TITLE_PREVIEW_LENGTH], TITLE_PREVIEW_LENGTH, empty=True)
        return (
            title_index(name),
            _integer(obj.get("lastModified", 0)),
            None,
            None,
            None,
            None,
        )
    if obj.get("id") != key[8:] or obj.get("convId") != conv:
        raise _invalid()
    stamp = _integer(obj.get("timestamp"))
    role = _string(obj.get("role"), 64)
    model = obj.get("model")
    if model is not None:
        model = _string(model, 2048, empty=True)
    from .session_admin import message_view

    question = int(role == "user" and obj.get("type") != "root" and not obj.get("isSynthetic"))
    return None, stamp, role, model, question, message_view(obj, media)


def _seal(db, archive, revision, conv, item):
    """Verify one immutable upload in a read snapshot before creating its final BLOB."""
    key, expected, size = item
    db.execute("BEGIN")
    try:
        file = _file(db, archive, revision, key)
        if (
            not file
            or file["sha256"] != expected
            or file["bytes"] != size
            or file["received"] != file["total"]
        ):
            raise ArchiveError(409, "missing_archive_item")
        if file["payload_id"] is not None:
            return
        media = None
        if key.startswith("message:") and size >= COMPACT_MESSAGE_THRESHOLD:
            from .session_large_record import read_large_message

            valid, obj, media = read_large_message(_parts(db, file["id"]), expected, MAX_JSON_RECORD, _json)
        else:
            digest = hashlib.sha256()
            raw = bytearray() if key == "header" or key.startswith("message:") else None
            for part in _parts(db, file["id"]):
                digest.update(part)
                if raw is not None:
                    raw.extend(part)
            valid = digest.hexdigest() == expected
            obj = _json(raw) if valid and raw is not None else None
        fields = _fields(key, conv, obj, media) if valid else None
        tree = _tree_fields(obj) if valid and key.startswith("message:") else None
        current_node = _reference(obj.get("currNode")) if valid and key == "header" else None
        coverage = None
        if valid and key == "header" and obj.get("vastarmorArchiveCoverage") == "available-records":
            coverage = "available-records"
    finally:
        db.rollback()
    with _write(db):
        current = _file(db, archive, revision, key)
        if not current or current["id"] != file["id"]:
            raise ArchiveError(409, "missing_archive_item")
        if current["payload_id"] is not None:
            return
        if not valid:
            _drop_invalid_file(db, file)
        else:
            cached = db.execute(
                "SELECT id FROM archive_payloads WHERE archive_id=? AND sha256=?", (archive, expected)
            ).fetchone()
            if cached:
                payload = cached[0]
            else:
                payload = db.execute(
                    "INSERT INTO archive_payloads(archive_id,sha256,size,data) VALUES(?,?,?,zeroblob(?))",
                    (archive, expected, size, size),
                ).lastrowid
                if size:
                    with db.blobopen("archive_payloads", "data", payload) as destination:
                        for part in _parts(db, file["id"]):
                            destination.write(part)
            if tree is not None:
                _index_tree_node(db, archive, payload, tree)
            db.execute(
                """UPDATE archive_files SET payload_id=?,title=?,stamp=?,role=?,model=?,question=?,view=?,curr_node=?,coverage=?
                WHERE id=?""",
                (payload, *fields, current_node, coverage, file["id"]),
            )
            db.execute("DELETE FROM archive_chunks WHERE file_id=?", (file["id"],))
            db.execute(
                "UPDATE archive_batches SET bytes=bytes-? WHERE id=?",
                (file["bytes"] + file["received"] * 256, file["batch_id"]),
            )
    if not valid:
        raise ArchiveError(409, "archive_digest_mismatch")


def _manifest(value):
    items, originals = value.get("items"), value.get("originals")
    if not isinstance(items, list) or not isinstance(originals, list) or not items:
        raise _invalid()
    if len(items) > MAX_MANIFEST_ITEMS or len(originals) > MAX_MANIFEST_ITEMS:
        raise ArchiveError(413, "archive_manifest_too_large")
    parsed = [_item(entry) for entry in items]
    keys = {item[0] for item in parsed}
    if len(keys) != len(parsed) or "manifest" in keys:
        raise _invalid()
    links, slots, original_keys = [], set(), set()
    for link in originals:
        if not isinstance(link, dict) or set(link) != {"key", "messageId", "index", "name", "mime"}:
            raise _invalid()
        key = _key(link["key"])
        message = _string(link["messageId"])
        index = _integer(link["index"], 1_000_000)
        if not key.startswith("original:") or (message, index) in slots:
            raise _invalid()
        slots.add((message, index))
        original_keys.add(key)
        links.append(
            (
                key,
                message,
                index,
                _string(link["name"], 4096, empty=True),
                _string(link["mime"], 512, empty=True),
            )
        )
    if any(k.startswith("original:") and k not in original_keys for k in keys):
        raise _invalid()
    return parsed, links


def _revision(row, epoch, revision, base, baseline, tag):
    _check_epoch(row, epoch)
    if not row:
        raise ArchiveError(409, "missing_archive_item")
    current = row["revision"]
    if current == revision and row["manifest_digest"] == tag:
        return True
    if current >= revision or (base is not None and base != current):
        raise ArchiveError(409, "stale_revision")
    if not baseline and (current == 0 or (base is None and revision != current + 1)):
        raise ArchiveError(409, "stale_revision")
    return False


def _publish(db, archive, revision, items, links):
    # Resolve original references before deleting an edited message's previous mappings.
    originals = {}
    for key in {link[0] for link in links}:
        current = _file(db, archive, revision, key) if key in items else None
        payload = current["payload_id"] if current else None
        if payload is None:
            old = db.execute(
                "SELECT payload_id FROM archive_original_rows WHERE archive_id=? AND key=? LIMIT 1",
                (archive, key),
            ).fetchone()
            if not old:
                raise ArchiveError(409, "missing_archive_item")
            payload = old[0]
        originals[key] = payload
    for key in items:
        file = _file(db, archive, revision, key)
        if not file or file["payload_id"] is None:
            raise ArchiveError(409, "missing_archive_item")
        if key == "header":
            db.execute(
                """UPDATE archives SET header=(SELECT data FROM archive_payloads WHERE id=?),
                       name=?, activity=max(activity,?),curr_node=?,coverage=? WHERE id=?""",
                (file["payload_id"], file["title"], file["stamp"], file["curr_node"], file["coverage"], archive),
            )
        elif key.startswith("message:"):
            db.execute(
                """INSERT INTO archive_message_rows VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(archive_id,id) DO UPDATE SET timestamp=excluded.timestamp,role=excluded.role,
                model=excluded.model,is_question=excluded.is_question,payload_id=excluded.payload_id,view=excluded.view""",
                (
                    archive,
                    key[8:],
                    file["stamp"],
                    file["role"],
                    file["model"],
                    file["question"],
                    file["payload_id"],
                    file["view"],
                ),
            )
            db.execute(
                "DELETE FROM archive_original_rows WHERE archive_id=? AND message_id=?", (archive, key[8:])
            )
    for key, message, index, name, mime in links:
        if not db.execute(
            "SELECT 1 FROM archive_message_rows WHERE archive_id=? AND id=?", (archive, message)
        ).fetchone():
            raise ArchiveError(409, "missing_archive_item")
        db.execute(
            """INSERT INTO archive_original_rows VALUES(?,?,?,?,?,?,?)
            ON CONFLICT(archive_id,message_id,idx) DO UPDATE SET key=excluded.key,name=excluded.name,
            mime=excluded.mime,payload_id=excluded.payload_id""",
            (archive, key, message, index, name, mime, originals[key]),
        )


def _commit(db, source, conv, data):
    baseline = data.get("baseline")
    epoch, revision = _integer(data.get("epoch"), minimum=1), _integer(data.get("revision"), minimum=1)
    if type(baseline) is not bool:
        raise _invalid()
    base = _integer(data["baseRevision"]) if "baseRevision" in data else None
    allowed = {"convId", "epoch", "revision", "baseline", "baseRevision"}
    if "manifest" in data:
        if set(data) - allowed != {"manifest"} or not isinstance(data["manifest"], dict):
            raise _invalid()
        ref = _item({**data["manifest"], "key": "manifest"})
        if ref[2] > MAX_MANIFEST:
            raise ArchiveError(413, "archive_manifest_too_large")
        tag = ref[1]
    else:
        if set(data) - allowed != {"items", "originals"}:
            raise _invalid()
        ref = None
        tag = hashlib.sha256(
            json.dumps([data["items"], data["originals"]], separators=(",", ":"), sort_keys=True).encode()
        ).hexdigest()
    row = _find(db, source, conv)
    if _revision(row, epoch, revision, base, baseline, tag):
        return {"ok": True, "revision": revision}
    archive = row["id"]
    try:
        if ref:
            _seal(db, archive, revision, conv, ref)
            raw = db.execute(
                """SELECT p.data FROM archive_payloads p JOIN archive_files f ON p.id=f.payload_id
                JOIN archive_batches b ON b.id=f.batch_id WHERE b.archive_id=? AND b.revision=? AND f.key='manifest'""",
                (archive, revision),
            ).fetchone()
            if not raw:
                raise ArchiveError(409, "missing_archive_item")
            data = _json(raw[0])
        items, links = _manifest(data)
        keys = {item[0] for item in items}
        if baseline and "header" not in keys:
            raise _invalid()
        for item in items:
            _seal(db, archive, revision, conv, item)
        with _write(db):
            previous = _find(db, source, conv)
            if not _revision(previous, epoch, revision, base, baseline, tag):
                _publish(db, archive, revision, keys, links)
                db.execute(
                    """UPDATE archives SET revision=?,manifest_digest=?,received=?,
                    activity=max(activity,coalesce((SELECT max(timestamp) FROM archive_message_rows WHERE archive_id=?),0))
                    WHERE id=?""",
                    (revision, tag, time.time_ns() // 1_000_000, archive, archive),
                )
                db.execute(
                    "DELETE FROM archive_batches WHERE archive_id=? AND revision<=?", (archive, revision)
                )
                _collect(db, archive)
                # A list cursor describes membership and order. In-place content
                # updates still advance the session revision used by detail pages.
                db.execute(
                    """UPDATE archive_catalog SET revision=revision+1 WHERE singleton=1
                       AND (?=0 OR ? != (SELECT activity FROM archives WHERE id=?))""",
                    (previous["revision"], previous["activity"], archive),
                )
    except ArchiveError:
        # A concurrent identical commit may have retired the staging rows during verification.
        if not _revision(_find(db, source, conv), epoch, revision, base, baseline, tag):
            raise
    return {"ok": True, "revision": revision}


def archive_request_source(request: Request, allowed_origins: Collection[str]) -> str:
    origin = request.headers.getlist("origin")
    fetch_site = request.headers.getlist("sec-fetch-site")
    if len(origin) != 1 or origin[0] not in allowed_origins or (fetch_site and fetch_site != ["same-origin"]):
        raise ArchiveError(403, "invalid_origin")
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise ArchiveError(415, "json_required")
    credentials = request.headers.getlist("x-archive-source")
    if len(credentials) != 1 or not HEX.fullmatch(credentials[0]):
        raise ArchiveError(403, "invalid_archive_source")
    return hashlib.sha256(credentials[0].encode("ascii")).hexdigest()


def archive_routes(path: Path, origins: Collection[str]) -> list[Route]:
    allowed = frozenset(origins)
    capacity = asyncio.Semaphore(8)
    recent: deque[float] = deque()

    def operation(name, source, body):
        data = _json(body)
        conv = _string(data.get("convId"))
        with open_db(path) as db:
            if name == "open":
                return _open(db, source, conv, data)
            if name == "chunk":
                return _chunk(db, source, conv, data)
            return _commit(db, source, conv, data)

    async def handle(request: Request):
        headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
        try:
            source = archive_request_source(request, allowed)
            now = time.monotonic()
            while recent and now - recent[0] >= 60:
                recent.popleft()
            if len(recent) >= 6000 or capacity.locked():
                raise ArchiveError(429, "archive_busy")
            recent.append(now)
            async with capacity:
                name = request.url.path.rsplit("/", 1)[1]
                limit = {"open": 4096, "chunk": CHUNK * 4 // 3 + 8192, "commit": 8 * 1024 * 1024}[name]
                body = bytearray()
                async with asyncio.timeout(15):
                    async for part in request.stream():
                        if len(part) > limit - len(body):
                            raise ArchiveError(413, "archive_request_too_large")
                        body.extend(part)
                result = await run_in_threadpool(operation, name, source, body)
            return JSONResponse(result, headers=headers)
        except ArchiveError as exc:
            return JSONResponse({"error": exc.code}, status_code=exc.status, headers=headers)
        except (TimeoutError, ClientDisconnect):
            return JSONResponse({"error": "archive_request_interrupted"}, status_code=408, headers=headers)
        except (sqlite3.Error, OSError):
            return JSONResponse({"error": "archive_unavailable"}, status_code=503, headers=headers)

    return [
        Route("/vastarmorai/archive/" + name, handle, methods=["POST"])
        for name in ("open", "chunk", "commit")
    ]
