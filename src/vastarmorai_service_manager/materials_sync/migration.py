"""Recoverable, same-volume upgrade of the manager's original materials database."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from hashlib import file_digest, sha256
from io import FileIO
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sqlite3
from uuid import uuid4

from vastarmorai_mcp_materials import database
from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path

from .. import state
from . import ownership, repository
from .backup import _new_file


_LOG = logging.getLogger(__name__)

# This is the exact DDL shipped with v1. Never attach or query unknown schema objects.
_V1 = """
CREATE TABLE versions(
    id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT NOT NULL, digest TEXT NOT NULL DEFAULT ''
) STRICT;
CREATE TABLE publication(
    id INTEGER PRIMARY KEY CHECK(id=1), uuid TEXT NOT NULL,
    active INTEGER NOT NULL REFERENCES versions, previous INTEGER REFERENCES versions,
    pending INTEGER REFERENCES versions, epoch INTEGER NOT NULL CHECK(epoch>=0), seed_digest TEXT NOT NULL,
    CHECK(active IS NOT previous AND active IS NOT pending)
) STRICT;
CREATE TABLE documents(
    version INTEGER NOT NULL REFERENCES versions ON DELETE CASCADE,
    path TEXT NOT NULL, raw TEXT NOT NULL, source TEXT NOT NULL, restriction TEXT NOT NULL,
    section TEXT NOT NULL, title TEXT NOT NULL, url TEXT NOT NULL, status TEXT NOT NULL, verified TEXT NOT NULL,
    PRIMARY KEY(version,path)
) STRICT;
CREATE TABLE blobs(sha256 TEXT PRIMARY KEY, data BLOB NOT NULL) STRICT;
CREATE TABLE assets(
    version INTEGER NOT NULL REFERENCES versions ON DELETE CASCADE, url TEXT NOT NULL,
    digest TEXT NOT NULL REFERENCES blobs, metadata TEXT NOT NULL, PRIMARY KEY(version,url)
) STRICT;
CREATE INDEX asset_digest ON assets(digest);
CREATE TABLE links(
    version INTEGER NOT NULL, path TEXT NOT NULL, position INTEGER NOT NULL, url TEXT NOT NULL,
    PRIMARY KEY(version,path,position),
    FOREIGN KEY(version,path) REFERENCES documents ON DELETE CASCADE,
    FOREIGN KEY(version,url) REFERENCES assets ON DELETE CASCADE
) STRICT;
CREATE INDEX linked_asset ON links(version,url);
CREATE TABLE maintenance(name TEXT PRIMARY KEY, content TEXT NOT NULL) STRICT;
CREATE TABLE tasks(
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, started TEXT NOT NULL, finished TEXT,
    status TEXT NOT NULL, progress TEXT NOT NULL, report TEXT NOT NULL
) STRICT;
CREATE UNIQUE INDEX one_task ON tasks(status) WHERE status='running';
CREATE TABLE vectors(
    model TEXT NOT NULL, digest TEXT NOT NULL, value BLOB NOT NULL, PRIMARY KEY(model,digest)
) STRICT;
"""


def _validate_v1(db: sqlite3.Connection) -> tuple[str, int, int | None]:
    schema = "SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name"
    with closing(sqlite3.connect(":memory:")) as expected:
        expected.executescript(_V1)
        if db.execute(schema).fetchall() != expected.execute(schema).fetchall():
            raise ValueError("旧资料库结构不匹配")
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("旧资料库外键检查失败")
    head = db.execute("SELECT uuid,active,previous,pending,seed_digest FROM publication WHERE id=1").fetchone()
    if not head or not re.fullmatch("[0-9a-f]{32}", head[0]):
        raise ValueError("旧资料库缺少有效的发布记录")
    uid, active, previous, pending, seed = head
    if seed != repository._seed_digest(db):
        raise ValueError("旧资料库人工核验记录摘要不匹配")
    last_id = db.execute("SELECT seq FROM sqlite_sequence WHERE name='versions'").fetchall()
    if len(last_id) != 1 or type(last_id[0][0]) is not int:
        raise ValueError("旧资料库版本序号异常")
    for version, created, digest in db.execute("SELECT id,created,digest FROM versions"):
        if not 0 < version <= last_id[0][0] or datetime.fromisoformat(created).tzinfo is None:
            raise ValueError("旧资料库版本序号或时间异常")
        if repository._version_digest(db, version, legacy=True) != digest:
            raise ValueError(f"旧资料版本 {version} 内容摘要不匹配")
    repository._validate_content(db, full=True)
    for progress, report in db.execute("SELECT progress,report FROM tasks"):
        if not all(isinstance(json.loads(value), dict) for value in (progress, report)):
            raise ValueError("旧资料库任务记录损坏")
    # The v1 provisional switch temporarily replaced the head. Reconstruct only
    # the confirmed pair, including the case where the operation was a rollback.
    row = db.execute("SELECT content FROM maintenance WHERE name='unconfirmed'").fetchone()
    if row:
        marker = json.loads(row[0])
        if (pending is not None or previous is None or not isinstance(marker, dict)
                or set(marker) != {"version", "parent", "previous"}
                or type(marker["version"]) is not int or type(marker["parent"]) is not int
                or (marker["version"], marker["parent"]) != (active, previous)
                or marker["previous"] is not None and type(marker["previous"]) is not int):
            raise ValueError("旧资料库待确认记录与活动版本不符")
        active, previous = previous, marker["previous"]
    stored = {r[0] for r in db.execute("SELECT DISTINCT version FROM documents")}
    if previous == active or not {v for v in (active, previous, pending) if v is not None} <= stored:
        raise ValueError("旧资料库缺少对应版本的文档")
    # Vector shape errors are harmless only after validating the physical DB,
    # the evidence, every attachment, and all relational constraints.
    invalid = db.execute(
        "SELECT 1 FROM vectors WHERE length(model) NOT BETWEEN 1 AND 128 OR length(digest)<>64 "
        "OR digest GLOB '*[^0-9a-f]*' OR length(value)<>3072 LIMIT 1"
    ).fetchone()
    if invalid:
        _LOG.warning("旧资料库的嵌入索引格式异常，已忽略，启用混合检索后会重新构建")
    return uid, active, previous


def _convert(source: sqlite3.Connection, target: Path, active: int, previous: int | None) -> None:
    """Copy only confirmed data. A fresh file keeps discarded vector bytes out of free pages."""
    uri = ordinary_path(database.checked_file(target)).as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA foreign_keys=ON")
        # This file is disposable until verified. No orphan rollback journal on a hard stop.
        db.execute("PRAGMA journal_mode=MEMORY")
        db.execute(f"PRAGMA application_id={database.APPLICATION_ID}")
        db.execute(f"PRAGMA user_version={database.FORMAT}")
        db.executescript(repository._SCHEMA)
        with db:
            pair = (active, previous)
            db.executemany("INSERT INTO versions(id,created) VALUES(?,?)",
                           source.execute("SELECT id,created FROM versions WHERE id IN (?,?)", pair))
            # IDs of discarded candidates must not be reused on the target.
            last_id, = source.execute("SELECT seq FROM sqlite_sequence WHERE name='versions'").fetchone()
            db.execute("UPDATE sqlite_sequence SET seq=max(seq,?) WHERE name='versions'", (last_id,))
            db.executemany("INSERT INTO maintenance VALUES(?,?)", source.execute(
                "SELECT * FROM maintenance WHERE name NOT IN ('unconfirmed','missingDraft')"))
            db.executemany("INSERT INTO tasks VALUES(?,?,?,?,?,?,?)", source.execute("SELECT * FROM tasks ORDER BY rowid"))
            db.execute("UPDATE tasks SET status='interrupted',finished=? WHERE status='running'", (repository._now(),))
            db.executemany("INSERT INTO blobs VALUES(?,?)", source.execute(
                "SELECT sha256,data FROM blobs WHERE sha256 IN (SELECT digest FROM assets WHERE version IN (?,?))", pair))
            for table in ("documents", "assets", "links"):
                rows = source.execute(f"SELECT * FROM {table} WHERE version IN (?,?)", pair)
                placeholders = ",".join("?" for _ in rows.description)
                db.executemany(f"INSERT INTO {table} VALUES({placeholders})", rows)
            uid, epoch, seed = source.execute("SELECT uuid,epoch,seed_digest FROM publication").fetchone()
            db.execute("INSERT INTO publication(id,uuid,active,previous,epoch,seed_digest) VALUES(1,?,?,?,?,?)",
                       (uid, active, previous, epoch, seed))
            parent = None
            for version, digest in source.execute("SELECT id,digest FROM versions WHERE id IN (?,?) ORDER BY id", pair):
                if repository._version_digest(db, version, legacy=True) != digest:
                    raise ValueError(f"转换后的资料版本 {version} 与旧库不一致")
                repository._index_evidence(db, version, parent)
                repository._seal(db, version)
                parent = version
            repository._enforce_reviews(db)
            repository._normalize_missing(db)
    with database.reader(target) as db:
        repository._validate(db, full=True)


def _sync_parent(path: Path) -> None:
    if os.name != "nt":
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _digest(path: Path) -> str:
    with checked_path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _files(path: Path, nonce: str) -> tuple[Path, Path]:
    if not isinstance(nonce, str) or not re.fullmatch("[0-9a-f]{32}", nonce):
        raise ValueError("资料库转换记录标识无效")
    backup = path.with_suffix(f".v1-{nonce}.sqlite3")
    target = path.with_name(f".{path.stem}.v2-{nonce}.sqlite3")
    for item in (backup, target):
        database.checked_file(item)
        if item.with_name(item.name + "-journal").exists():
            raise ValueError("资料转换文件存在外部恢复日志")
    return backup, target


def _prepare(path: Path, stream: FileIO, source: sqlite3.Connection) -> dict:
    uid, active, previous = _validate_v1(source)
    if shutil.disk_usage(path.parent).free < 2 * os.fstat(stream.fileno()).st_size + 16 * 1024**2:
        raise OSError("资料库迁移空间不足，请为备份和新库预留两份原库大小和 16 MiB 空间")
    nonce = uuid4().hex
    backup, target = _files(path, nonce)
    journal = path.with_suffix(".migration.json")
    with _new_file(backup), _new_file(target):
        record = {"phase": "copying", "nonce": nonce, "uuid": uid, "source": ownership.identity(path),
                  "backup": ownership.identity(backup), "target": ownership.identity(target)}
        state.write_json(journal, record)
        _sync_parent(path)
    original = sha256()
    stream.seek(0)
    with backup.open("r+b") as output:
        if (ownership.identity(backup) != record["backup"]
                or not os.path.samestat(os.fstat(output.fileno()), backup.stat())):
            raise ValueError("备份文件已被替换")
        while block := stream.read(1024**2):
            output.write(block)
            original.update(block)
        output.flush()
        os.fsync(output.fileno())
    if ownership.identity(target) != record["target"] or target.stat().st_size:
        raise ValueError("资料库转换文件已变化，已保留")
    _convert(source, target, active, previous)
    with target.open("r+b") as output:
        os.fsync(output.fileno())
    record.update(phase="ready", sourceHash=original.hexdigest(), targetHash=_digest(target))
    state.write_json(journal, record)
    _sync_parent(path)
    return record


def _resume(path: Path, record: dict, *, recovered: bool) -> bool:
    """Recover either side of os.replace without overwriting an unrelated file."""
    journal = path.with_suffix(".migration.json")
    backup, target = _files(path, record.get("nonce"))
    if record.get("phase") == "copying" and ownership.identity(path) == record.get("source"):
        # The original remains authoritative until a validated v2 is durable.
        for item, key in ((target, "target"), (backup, "backup")):
            if item.exists():
                if ownership.identity(item) != record.get(key):
                    raise ValueError("资料库转换文件归属不明，已保留")
                item.unlink()
        journal.unlink()
        _sync_parent(path)
        return False
    if (record.get("phase") != "ready" or ownership.identity(backup) != record.get("backup")
            or _digest(backup) != record.get("sourceHash")):
        raise ValueError("资料库迁移阶段或备份异常，已保留文件")
    installed = ownership.identity(path) == record.get("target")
    if not installed and (ownership.identity(path) != record.get("source") or _digest(path) != record["sourceHash"]):
        raise ValueError("转换期间旧资料库已变化，已保留文件")
    current = path if installed else target
    if ownership.identity(current) != record.get("target") or _digest(current) != record.get("targetHash"):
        raise ValueError("转换后的资料库已变化，已保留文件")
    marker = ownership.registration(path) or {}
    with database.reader(current) as db:
        uid = repository._validate(db, full=True) if recovered else database.read_head(db).uuid
        if uid != record.get("uuid"):
            raise ValueError("转换后的资料库标识不匹配")
        slot = repository._local_slot(db, marker)
    owned = marker.get("uuid") == uid and marker.get("owned") and (
        {k: marker[k] for k in ("device", "inode")} in (record["source"], record["target"]))
    if not installed:
        if (ownership.identity(path) != record["source"] or ownership.identity(target) != record["target"]
                or path.with_name(path.name + "-journal").exists()):
            raise ValueError("转换期间资料库已变化，已保留文件")
        os.replace(target, path)
        _sync_parent(path)
    state.write_json(path.with_suffix(".registration.json"),
                     {**ownership.identity(path), "uuid": uid, "owned": bool(owned), "lastSlot": slot})
    _sync_parent(path)
    journal.unlink()
    _sync_parent(path)
    _LOG.info("资料库已转换为格式 2，原库备份位于 %s", backup)
    return True


def upgrade(path: Path) -> None:
    """Called under the supervisor's startup lock, before starting any readers."""
    path = database.checked_file(path)
    journal = path.with_name(path.name + "-journal")
    marker = ownership.registration(path)
    if journal.exists() and not (marker and ownership.registered(path, marker)):
        raise ValueError("迁入资料库必须来自正常停服或在线导出的单文件")
    phase = state.read_json(path.with_suffix(".migration.json"))
    if phase is not None and _resume(path, phase, recovered=True):
        return
    # Inspect the header before SQLite can create WAL sidecars. The raw handle
    # must not cache pages that a registered hot rollback is about to restore.
    with path.open("rb", buffering=0) as stream:
        header = stream.read(20)
        if not header.startswith(b"SQLite format 3\x00") or header[18:20] != b"\x01\x01":
            raise ValueError("迁入资料库必须为 SQLite DELETE 日志格式")
        uri = ordinary_path(path).as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            # SQLite performs hot rollback only on a previously registered file.
            db.execute("BEGIN EXCLUSIVE")
            db.execute("PRAGMA query_only=ON")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == database.FORMAT:
                database.check_format(db)
                return
            if (version != 1 or db.execute("PRAGMA application_id").fetchone()[0] != database.APPLICATION_ID
                    or db.execute("PRAGMA journal_mode").fetchone()[0] != "delete"):
                raise ValueError("无法识别资料库或资料库版本不兼容")
            info = os.fstat(stream.fileno())
            if (not os.path.samestat(info, path.stat())
                    or (os.name != "nt" and info.st_uid != os.getuid())):
                raise ValueError("准备迁移时资料库被替换，已保留文件")
            ready = _prepare(path, stream, db)
    _resume(path, ready, recovered=False)
