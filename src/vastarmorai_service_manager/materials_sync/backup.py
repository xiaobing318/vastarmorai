"""Create private, single-use copies without streaming from a live SQLite transaction."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
import mimetypes
import os
import sqlite3
import time
from uuid import uuid4

from vastarmorai_mcp_materials import database
from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path

from . import export_history, export_projection, knowledge_retained, knowledge_transfer, portable, veto
from .catalog import confirmed, ensure, selection
from .repository import _MAINTENANCE, _seal, _seed_digest, _validate
from .export_evidence import scoped_records
from .schema import SCHEMA


_SUFFIX = {
    "image/jpeg": ".jpg", "image/png": ".png", "image/gif": ".gif", "image/webp": ".webp",
    "image/bmp": ".bmp", "image/x-icon": ".ico", "image/svg+xml": ".svg.bin",
    "image/avif": ".avif", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/pdf": ".pdf", "application/zip": ".zip", "text/html": ".html.bin",
    "text/plain": ".txt", "text/markdown": ".md", "text/csv": ".csv",
}


@contextmanager
def _new_file(target: Path) -> Iterator[None]:
    checked_path(target)
    target.touch(mode=0o600, exist_ok=False)
    created = target.lstat()
    try:
        yield
        if not os.path.samestat(created, checked_path(target).lstat()):
            raise ValueError("资料导出文件已被替换")
    except BaseException:
        if target.exists() and os.path.samestat(created, checked_path(target).lstat()):
            target.unlink()
        raise


def _maintenance(source: sqlite3.Connection, copy: sqlite3.Connection, *, single: bool) -> tuple[str, str, str]:
    allowed = (*_MAINTENANCE, "reviewed", "missing", "columnOrigins", "withdrawn",
               knowledge_transfer.RECORD, knowledge_transfer.REVIEWS, knowledge_retained.RECORD)
    rows = dict(source.execute(
        "SELECT name,content FROM maintenance WHERE name IN (" + ",".join("?" for _ in allowed) + ")", allowed,
    ))
    inherited = (rows.pop(knowledge_transfer.RECORD, "{}"), rows.pop(knowledge_transfer.REVIEWS, "{}"),
                 rows.pop(knowledge_retained.RECORD, "{}"))
    if single:
        rows = scoped_records(copy, rows)
    copy.executemany("INSERT INTO maintenance VALUES(?,?)", rows.items())
    return inherited


def _metadata(source: sqlite3.Connection, copy: sqlite3.Connection, version: int | None,
              stamps: dict[str, tuple[str, str]]) -> tuple[str, str, str]:
    """Verify the live seals before projecting only the exported evidence and published decisions."""
    _validate(source, full=False)
    denials = veto.project(source, version)

    def transfer(table: str, clause: str, params: tuple = ()) -> None:
        rows = source.execute(f"SELECT * FROM {table} WHERE {clause}", params)
        fields = ",".join("?" for _ in rows.description)
        copy.executemany(f"INSERT INTO {table} VALUES({fields})", rows)

    where = "confirmed=1 AND (? IS NULL OR id=?)"
    bounds = (version, version)
    transfer("versions", where, bounds)
    documents = source.execute(f"SELECT * FROM documents WHERE version IN (SELECT id FROM versions WHERE {where})",
                               bounds)
    copy.executemany("INSERT INTO documents VALUES(?,?,?,?,?,?,?,?,?,?)",
                     (export_projection.document(source, row, stamps) for row in documents))
    for name in ("identities", "assets", "links", "source_pages", "manual_frames"):
        transfer(name, f"version IN (SELECT id FROM versions WHERE {where})", bounds)
    inherited = _maintenance(source, copy, single=version is not None)
    veto.write(copy, denials)
    for (edition,) in copy.execute("SELECT id FROM versions").fetchall():
        _seal(copy, edition)
    if version is None:
        export_history.transfer(source, copy)
    # Never reuse a number already issued by the source, even after rolling back.
    high_water = source.execute("SELECT seq FROM sqlite_sequence WHERE name='versions'").fetchone()
    if high_water:
        copy.execute("UPDATE sqlite_sequence SET seq=max(seq,?) WHERE name='versions'", high_water)
    return inherited


def _publication(copy: sqlite3.Connection, head: database.Head, version: int | None) -> None:
    active, previous = (head.active, head.previous) if version is None else (version, None)
    copy.execute(
        "INSERT INTO publication(id,uuid,active,previous,epoch,seed_digest) VALUES(1,?,?,?,?,?)",
        (uuid4().hex, active, previous, head.epoch, _seed_digest(copy)),
    )


def _filename(copy: sqlite3.Connection, *, complete: bool) -> str:
    latest = next(iter(confirmed(copy).values()))
    prefix = "materials-all" if complete else "materials"
    return f"{prefix}-{latest.name}.sqlite3"


def export_database(db: Path, target: Path, cancelled: Callable[[], bool] | None = None, *,
                    version: int | None = None, revision: str | None = None) -> str:
    """Rebuild an empty database. Never copy unused pages or hold a read lock for all the blobs."""
    deadline = time.monotonic() + 300

    def progress() -> None:
        if time.monotonic() >= deadline or cancelled and cancelled():
            raise InterruptedError("资料导出已取消或超时")

    progress()
    database.checked_file(target)
    if target.with_name(target.name + "-journal").exists():
        raise ValueError("导出路径已有恢复日志")
    with _new_file(target), closing(sqlite3.connect(target)) as copy:
        copy.execute("PRAGMA trusted_schema=OFF")
        copy.execute("PRAGMA foreign_keys=ON")
        copy.execute("PRAGMA synchronous=EXTRA")
        copy.execute(f"PRAGMA application_id={database.APPLICATION_ID}")
        copy.execute(f"PRAGMA user_version={database.FORMAT}")
        copy.executescript(SCHEMA)
        with copy:
            copy.execute("BEGIN")
            copy.execute("PRAGMA defer_foreign_keys=ON")
            with database.reader(db) as source:
                head, _ = selection(source, version, revision)
                progress()
                stamps = {}
                inherited = _metadata(source, copy, version, stamps)
            # No source transaction while reading the private queue. Only published
            # dispositions bound to the exported editions participate in the new seal.
            knowledge_transfer.transfer(copy, db, head.uuid, *inherited, stamps=stamps)
            _publication(copy, head, version)
            portable.seal(copy, complete=version is None)
            # Originals and HTML have immutable content addresses. Copy only
            # referenced bytes, one bounded read at a time, then check all hashes.
            uri = ordinary_path(database.checked_file(db)).as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, autocommit=True)) as blobs:
                blobs.execute("PRAGMA trusted_schema=OFF")
                for digest, in copy.execute("SELECT digest FROM assets UNION SELECT digest FROM source_pages "
                                            "UNION SELECT digest FROM manual_frames"):
                    progress()
                    row = blobs.execute("SELECT data FROM blobs WHERE sha256=? AND length(data)<=33554432",
                                        (digest,)).fetchone()
                    if not row:
                        raise ValueError("资料原件缺失或超出大小限制")
                    copy.execute("INSERT INTO blobs VALUES(?,?)", (digest, row[0]))
        database.check_format(copy)
        copy.set_progress_handler(lambda: int(bool(cancelled and cancelled()) or time.monotonic() >= deadline), 5000)
        try:
            portable.validate_export(copy)
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode == sqlite3.SQLITE_INTERRUPT:
                raise InterruptedError("资料导出已取消或超时") from error
            raise
        ensure(db, version=version, revision=head.revision)
        progress()
        return _filename(copy, complete=version is None)


def export_asset(db: Path, digest: str, target: Path, *,
                 version: int | None = None, revision: str | None = None) -> str:
    """Read at most one bounded original before opening the download."""
    with database.reader(db) as source:
        _, selected = selection(source, version, revision)
        row = source.execute(
            "SELECT data,json_extract(metadata,'$.mime') FROM assets JOIN blobs ON digest=sha256 "
            "WHERE version=? AND digest=? AND length(data)<=33554432 LIMIT 1", (selected, digest),
        ).fetchone()
    if not row or sha256(row[0]).hexdigest() != digest:
        raise ValueError("资料附件不存在或校验失败")
    with _new_file(target):
        target.write_bytes(row[0])
    return digest + _SUFFIX.get(row[1], ".bin")


def export_waiting(read: Callable, target: Path) -> str:
    """Use the same restricted suffixes for private replacements as for published originals."""
    name, data = read()
    mime = "text/html" if name.startswith("https://") else mimetypes.guess_type(name)[0]
    with _new_file(target):
        target.write_bytes(data)
    return sha256(data).hexdigest() + _SUFFIX.get(mime, ".bin")
