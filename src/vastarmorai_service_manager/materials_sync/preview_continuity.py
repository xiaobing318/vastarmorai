"""Bind the local veto history to a separate, durable proof before releasing SQLite's writer."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3

from vastarmorai_mcp_runtime.paths import checked_path

from .. import state
from .catalog import StaleRevision


class Unavailable(StaleRevision):
    def __init__(self):
        super().__init__("无法核验画面审核历史，请恢复匹配的导入队列和审核登记")


_HISTORY = {
    "owner": ("uuid", "device", "inode"),
    "preview_rejections": ("key", "digest"),
    "preview_rejection_sync": ("id", "ready"),
    "preview_revocations": ("key",),
    "preview_disabled": ("digest",),
}
_TABLES = (_HISTORY.keys() - {"owner"}) | {"preview_reviews", "preview_refs"}
_POLICY = ("id", "barrier", "generation", "model", "effort", "levels")
_BATCH = 4096


def path(queue: Path) -> Path:
    return checked_path(queue.with_suffix(".preview.json"))


def _proof(db) -> dict:
    # Connection-local only. Older rowid tables need random page reads
    # when walking the key index. The cache grows on demand up to 8 MiB.
    db.execute("PRAGMA main.cache_size=-8192")
    # Retain the v1 byte stream, including the final newline in every
    # nonempty table. Batch by primary key to bound aggregation memory
    # and recheck every row in this transaction, even for cached images.
    digest = sha256()
    # Old queues keep their exact v1 proof until the first generation is
    # recorded. From then on, losing that row or table fails verification.
    history = _HISTORY
    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='preview_policy'").fetchone():
        history = {**history, "preview_policy": (*_POLICY, "managed")}
    for table, fields in history.items():
        columns = db.execute(f"PRAGMA main.table_xinfo({table})").fetchall()
        # Verify the exact earlier layout before any migration in the writer.
        if table == "preview_policy" and len(columns) == len(_POLICY):
            fields = _POLICY
        key = fields[0]
        # Keyset pagination requires a unique, non-null first column.
        # Intake has already verified exactly one owner row.
        if (tuple(col[1] for col in columns) != fields or table != "owner" and (
                [col[1] for col in columns if col[5]] != [key]
                or not columns[0][3] and columns[0][2] != "INTEGER")):
            raise Unavailable()
        digest.update(table.encode())
        statement = (f"SELECT CAST(group_concat(json_array({','.join(fields)}), char(10)) AS BLOB), "
                     f"max({key}), count(*) FROM (SELECT * FROM {table} {{}} ORDER BY {key} LIMIT ?)")
        query, params = statement.format(""), (_BATCH,)
        while True:
            block, last, count = db.execute(query, params).fetchone()
            if not count:
                break
            # Normal history contains ASCII identifiers and integers.
            # Older, non-ASCII cache keys used Python's escaped JSON.
            if not block.isascii() or b"\x7f" in block:
                block = b"\n".join(json.dumps(json.loads(row), separators=(",", ":")).encode()
                                   for row in block.split(b"\n"))
            digest.update(block)
            digest.update(b"\n")
            if count < _BATCH:
                break
            query, params = statement.format(f"WHERE {key} > ?"), (last, _BATCH)
    return {"format": "vastarmorai-preview-v1", "history": digest.hexdigest()}


def verify(db, queue: Path) -> dict | None:
    """Only a pre-preview database with no external proof may be initialized."""
    try:
        marker = path(queue)
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        try:
            info = marker.stat()
        except FileNotFoundError:
            if not tables.intersection(_TABLES | {"preview_policy"}):
                return None
            raise
        if (tables >= _TABLES and info.st_size <= 512 and info.st_nlink == 1
                and (os.name == "nt" or (info.st_uid == os.getuid() and not info.st_mode & 0o077))):
            prior = state.read_json(marker)
            if prior == _proof(db):
                return prior
    except (OSError, ValueError, TypeError, RecursionError):
        pass
    raise Unavailable()


@contextmanager
def transaction(db, queue: Path, *, update: bool):
    # Serialize distinct Intake objects through the existing queue file.
    # No cache lock or repository writer may be requested under this lock.
    db.execute("BEGIN IMMEDIATE")
    prior = verify(db, queue)
    before = db.total_changes
    yield prior is None
    if prior and (not update or before == db.total_changes):
        return
    updated = _proof(db)
    if prior == updated:
        return
    # A crash between the replacements leaves a mismatch, never an
    # unregistered SQLite commit that can later be rolled back silently.
    marker = path(queue)
    state.write_json(marker, updated)
    try:
        db.commit()
    except sqlite3.Error:
        # A busy COMMIT leaves this writer holding the reservation. Undo
        # only our own marker, then the caller rolls the transaction back.
        if db.in_transaction and state.read_json(marker) == updated:
            if prior is None:
                marker.unlink()
            else:
                state.write_json(marker, prior)
        raise
