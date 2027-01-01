"""Private, resumable staging for local uploads. Publication owns the only searchable copy."""

from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import closing, contextmanager, suppress
from functools import cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import sqlite3
import threading
import time
import unicodedata

from vastarmorai_mcp_materials import database, manual_frames
from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path

from ..admin_auth import AdminError
from . import (
    catalog, knowledge_batch, knowledge_retained, knowledge_store, knowledge_summary, knowledge_transfer, ownership,
    review_safety, vector_cache,
)
from .knowledge_files import MANUAL_SUFFIXES
from .knowledge_store import name_key
from .knowledge_web import MAX_BYTES, local_images
from .summary_policy import MissingSummary


_MAX_BATCH = 512 * 1024 * 1024
_MAX_COUNT = 512
_EXPIRY = 30 * 60
_ACTIONS = {"import", "enrich", "reprocess", "withdraw", "approve", "reject", "revoke"}
_URGENT = {"withdraw", "revoke", "reject"}
_APPLICATION = 0x56414951  # VAIQ
_FORMAT = 3
_SCHEMA = f"""
PRAGMA application_id={_APPLICATION};
PRAGMA user_version={_FORMAT};
CREATE TABLE owner(uuid TEXT, device TEXT, inode TEXT) STRICT;
CREATE TABLE jobs(
    id TEXT PRIMARY KEY, action TEXT NOT NULL, dataset TEXT NOT NULL, baseRevision TEXT NOT NULL,
    status TEXT NOT NULL, owner TEXT NOT NULL, updated REAL NOT NULL, args TEXT NOT NULL,
    total INTEGER NOT NULL DEFAULT 0, size INTEGER NOT NULL DEFAULT 0,
    done INTEGER NOT NULL DEFAULT 0, message TEXT NOT NULL DEFAULT ''
) STRICT;
CREATE TABLE pieces(
    job TEXT REFERENCES jobs(id) ON DELETE CASCADE, name TEXT NOT NULL, item TEXT NOT NULL,
    data BLOB, checkpoint TEXT, changed INTEGER NOT NULL, frame_set TEXT, PRIMARY KEY(job,name)
) STRICT;
CREATE TABLE piece_frames(
    job TEXT, name TEXT, location TEXT, digest TEXT NOT NULL, data BLOB NOT NULL,
    FOREIGN KEY(job,name) REFERENCES pieces(job,name) ON UPDATE CASCADE ON DELETE CASCADE,
    PRIMARY KEY(job,name,location)
) STRICT;
CREATE TABLE images(
    job TEXT, name TEXT, source TEXT, data BLOB NOT NULL,
    FOREIGN KEY(job,name) REFERENCES pieces(job,name) ON UPDATE CASCADE ON DELETE CASCADE,
    PRIMARY KEY(job,name,source)
) STRICT;
"""


class QueueMismatch(ValueError):
    """A private queue belongs to one database and one original file."""

    def __init__(self):
        super().__init__("导入队列与当前资料库不匹配，无法确认队列文件身份。请停服核对原库和配套的原队列文件。")


def _objects(db):
    return dict(db.execute("SELECT name,sql FROM sqlite_schema WHERE sql IS NOT NULL"))


@cache
def _required():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(_SCHEMA + knowledge_batch.SCHEMA)
        knowledge_transfer.initialize(db)
        return _objects(db)


def _version(db):
    if (db.execute("PRAGMA application_id").fetchone()[0] != _APPLICATION
            or db.execute("PRAGMA user_version").fetchone()[0] != _FORMAT):
        raise QueueMismatch()


def check_format(db):
    """Never patch a legacy or incomplete queue. Optional preview tables may coexist."""
    _version(db)
    if db.execute("PRAGMA journal_mode").fetchone()[0] != "delete" or not _required().items() <= _objects(db).items():
        raise QueueMismatch()


def _queue(database_path: Path, uid: str) -> Path:
    if not re.fullmatch("[0-9a-f]{32}", uid):
        raise ValueError("资料库标识无效")
    return database.checked_file(database_path.with_name(f"knowledge-intake-{uid}.sqlite3"))


def _owner(path: Path, uid: str) -> tuple[str, str, str]:
    info = path.stat()
    if not info.st_ino or info.st_nlink != 1 or (os.name != "nt" and (
            info.st_uid != os.getuid() or info.st_mode & 0o077)):
        raise ValueError("无法核验导入队列文件归属或权限")
    return uid, str(info.st_dev), str(info.st_ino)


def _create_queue(path: Path, uid: str) -> tuple[str, str, str] | None:
    """Publish an empty, committed queue by the very inode recorded in its owner row."""
    staged = checked_path(path.with_name(f".{path.name}.stage-{secrets.token_hex(16)}"))
    created = None
    try:
        with open(staged, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
            created = os.fstat(stream.fileno())
            identity = _owner(staged, uid)
            # No SQLite journal or partially initialized schema can appear at the final path.
            with closing(sqlite3.connect(":memory:")) as db, db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("PRAGMA auto_vacuum=FULL")
                db.executescript("BEGIN IMMEDIATE;" + _SCHEMA + knowledge_batch.SCHEMA)
                db.execute("INSERT INTO owner VALUES(?,?,?)", identity)
                knowledge_transfer.initialize(db)
                db.commit()
                stream.write(db.serialize())
            stream.flush()
            os.fsync(stream.fileno())
        if not os.path.samestat(created, checked_path(staged).lstat()) or _owner(staged, uid) != identity:
            raise QueueMismatch()
        path = database.checked_file(path)
        if path.with_name(path.name + "-journal").exists() and not path.exists():
            raise QueueMismatch()
        try:
            vector_cache._publish(staged, path)
        except FileExistsError:
            return None  # Verify the winner on a non-creating connection.
        vector_cache._sync_parent(path)
        return identity
    finally:
        with suppress(FileNotFoundError):
            if created and os.path.samestat(created, checked_path(staged).lstat()):
                staged.unlink()


def owned_files(database_path: Path) -> set[Path]:
    """Never purge a replaced database, an unmatched profile or a pending transaction."""
    try:
        uid = (ownership.registration(database_path) or {})["uuid"]
        path = _queue(database_path, uid)
        if path.exists() and not path.with_name(path.name + "-journal").exists():
            with closing(sqlite3.connect(ordinary_path(path).as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("PRAGMA trusted_schema=OFF")
                check_format(db)
                if db.execute("SELECT * FROM owner").fetchall() == [_owner(path, uid)]:
                    from . import preview_continuity
                    if preview_continuity.verify(db, path):
                        return {path, preview_continuity.path(path)}
                    return {path}
    except (KeyError, ValueError, OSError, sqlite3.Error):
        pass
    return set()


def _label(value: str, *, dataset: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError("名称格式不正确")
    name = unicodedata.normalize("NFC", value.strip() if dataset else value)
    parts = name.split("/")
    if (not 0 < len(name) <= (128 if dataset else 1024) or dataset and len(parts) != 1
            or any(part in ("", ".", "..") or not part.strip() or len(part) > 255 for part in parts)
            or any(c == "\\" or c == ":" and not dataset or unicodedata.category(c) in ("Cc", "Cs")
                   for c in name)):
        raise ValueError("资料集名称或文件相对路径无效")
    if not dataset and PurePosixPath(name).suffix.lower() not in MANUAL_SUFFIXES:
        raise ValueError("暂不支持该文件格式")
    return name


def _encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _item(dataset: str, name: str, digest: str, revision: str, old: dict) -> dict:
    # A rollback to before the first import must not split one item's withdrawal history.
    identifier = old.get("id") or _digest(_encode(["manual", dataset, name_key(name)]).encode())[:32]
    return {"id": identifier, "dataset": dataset, "name": name,
            "digest": digest, "expected": old.get("digest", ""), "expectedStamp": old.get("stamp", ""),
            "baseRevision": revision}


class Intake(knowledge_batch.BatchQueue):
    """One worker per profile. No network, model requests or publication while the queue is locked."""

    def __init__(self, repository):
        self.repository = repository
        self._lock = threading.Lock()
        self._batch_gate = threading.Lock()
        self._recover_batches = True
        self._schema_identity = None
        self.preview_lock = threading.Lock()
        self.preview_view = None
        self._running = {}
        self._publishing = set()
        self._sweep_at = 0.0
        self.generation = 0
        self.urgent_generation = 0
        self.additions = 0
        self.uid = repository.head().uuid
        self.path = _queue(repository.path, self.uid)

    @contextmanager
    def _db(self, *, timeout: float = 5.0):
        with self._lock:
            path = _queue(self.repository.path, self.uid)
            created = None if path.exists() else _create_queue(path, self.uid)
            identity = _owner(database.checked_file(path), self.uid)
            if created and created != identity:
                raise QueueMismatch()
            uri = ordinary_path(path).as_uri()
            if not created and (not self._schema_identity or identity != self._schema_identity[0]):
                # Only inspect the fixed format markers. A normal reader cannot open a hot
                # rollback journal, and SQLite must not recover an old queue on our behalf.
                with closing(sqlite3.connect(uri + "?mode=ro&immutable=1", uri=True)) as probe:
                    _version(probe)
            with closing(sqlite3.connect(uri + "?mode=rw", uri=True, timeout=timeout)) as db, db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("PRAGMA secure_delete=ON")
                schema = identity, db.execute("PRAGMA schema_version").fetchone()[0]
                if schema != self._schema_identity:
                    check_format(db)
                else:
                    _version(db)
                if (not db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='owner'").fetchone()
                        or db.execute("SELECT * FROM owner").fetchall() != [identity]
                        or _owner(database.checked_file(path), self.uid) != identity):
                    raise QueueMismatch()
                self._schema_identity = schema
                db.row_factory = sqlite3.Row
                yield db

    @staticmethod
    def _draft_cutoff() -> float:
        return time.time() - _EXPIRY

    def _discard(self, uid: str, owner: str) -> None:
        # A zero timestamp is a durable tombstone. It never becomes a visible
        # job, even after a crash between two pieces of the same draft.
        while True:
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                if not db.execute("SELECT 1 FROM jobs WHERE id=? AND owner=? AND status='draft' AND updated=0",
                                  (uid, owner)).fetchone():
                    return
                if not db.execute("DELETE FROM pieces WHERE rowid=(SELECT rowid FROM pieces WHERE job=? LIMIT 1)",
                                  (uid,)).rowcount:
                    db.execute("DELETE FROM jobs WHERE id=?", (uid,))
                    return

    def _sweep(self) -> None:
        if time.monotonic() < self._sweep_at:
            return
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE jobs SET updated=0 WHERE status='draft' AND updated<?", (self._draft_cutoff(),))
            stale = db.execute("SELECT id,owner FROM jobs WHERE status='draft' AND updated=0").fetchall()
            db.executemany("INSERT OR IGNORE INTO abandoned VALUES(?,?,?)",
                           ((owner, uid, time.time() + _EXPIRY) for uid, owner in stale))
            knowledge_batch.sweep(db)
        self._sweep_at = time.monotonic() + 30
        for uid, owner in stale:
            self._discard(uid, owner)

    def _entries(self, revision: str) -> list[dict]:
        entries = knowledge_store.list_entries(self.repository)
        head = self.repository.head()
        if (head.uuid != self.uid or revision != head.revision or
                any(entry["revision"] != revision for entry in entries)):
            raise catalog.StaleRevision("资料版本已变化，请刷新后重试")
        return entries

    def create(self, owner: str, dataset: str, revision: str, *, operationId: str | None = None,
               mode: str | None = None) -> str:
        dataset = _label(dataset, dataset=True)
        if mode not in (None, "new", "append") or operationId is not None and (
                not isinstance(operationId, str) or not re.fullmatch("[0-9a-f]{32}", operationId)):
            raise ValueError("录入方式或操作标识无效")
        uid = operationId or secrets.token_hex(16)
        self._sweep()
        fields = ("id", "name", "digest", "relatedDigests", "restriction", "stamp")
        prior = {name_key(e["name"]): {k: e[k] for k in fields}
                 for e in self._entries(revision) if e["dataset"] == dataset}
        knowledge_store.bind_restrictions(self.repository, revision, prior)
        with self._batch_gate:
            if self.repository.head().revision != revision:
                raise catalog.StaleRevision
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM abandoned WHERE owner=? AND id=? AND expires>?",
                              (owner, uid, time.time())).fetchone():
                    raise AdminError(409, "invalid_upload", "本次录入已取消")
                if db.execute("SELECT 1 FROM jobs WHERE id=?", (uid,)).fetchone():
                    draft = self._draft(db, uid, owner)
                    if draft["dataset"] != dataset or draft["baseRevision"] != revision:
                        raise AdminError(409, "invalid_upload", "操作标识已用于其他资料")
                    return uid
                if db.execute("SELECT 1 FROM batches WHERE id=?", (uid,)).fetchone():
                    raise AdminError(409, "invalid_upload", "本次录入已提交")
                if mode == "new" and (prior or db.execute(
                        "SELECT 1 FROM jobs WHERE dataset=? AND action='import' AND status NOT IN ('completed','cancelled') "
                        "AND (status<>'draft' OR updated>?)", (dataset, self._draft_cutoff())).fetchone()):
                    raise AdminError(409, "dataset_exists", "已有同名资料集，请选择追加资料")
                if mode == "append" and not prior:
                    raise AdminError(409, "dataset_missing", "资料集已变化，请重新选择")
                db.execute("INSERT INTO jobs(id,action,dataset,baseRevision,status,owner,updated,args) "
                           "VALUES(?,'import',?,?,'draft',?,?,?)",
                           (uid, dataset, revision, owner, time.time(), _encode(prior)))
        return uid

    @staticmethod
    def _draft(db, uid: str, owner: str):
        draft = db.execute("SELECT * FROM jobs WHERE id=? AND owner=? AND status='draft' AND updated>?",
                           (uid, owner, Intake._draft_cutoff())).fetchone()
        if draft is None:
            raise AdminError(409, "invalid_upload", "上传会话无效或已过期，请重新选择资料")
        return draft

    def check(self, uid: str, owner: str) -> None:
        with self._db() as db:
            self._draft(db, uid, owner)

    def upload(self, uid: str, owner: str, name: str, data: bytes, web: dict[str, bytes] | None = None,
               warnings: list[str] | None = None) -> dict:
        if not 0 < len(data) <= MAX_BYTES:
            raise ValueError("文件为空或超过 32 MiB")
        if web is None:
            name = _label(name)
        key = name_key(name)
        digest = _digest(data)
        with self._db() as db:
            draft = self._draft(db, uid, owner)
            old = json.loads(draft["args"]).get(key, {})
            if old and old["name"] != name:
                raise ValueError("目标与已有文件仅大小写不同，请明确选择替换目标")
            if db.execute("SELECT 1 FROM pieces WHERE job=? AND name=?", (uid, key)).fetchone():
                raise ValueError("本批次中已包含同名资料")
            if db.execute("SELECT count(*) FROM pieces WHERE job=?", (uid,)).fetchone()[0] >= _MAX_COUNT:
                raise ValueError("单批次最多 512 份资料")

            def lookup(path):
                found = db.execute("SELECT data FROM pieces WHERE job=? AND name=?", (uid, name_key(path))).fetchone()
                return found[0] if found else None

            if web is None and key.endswith((".htm", ".html")):
                related, warnings = local_images(name, data, lookup)
            else:
                related = web or {}
            size = len(data) + sum(map(len, related.values()))
            if size > MAX_BYTES:
                raise ValueError("一份原件及其关联图不能超过 32 MiB")
            if draft["size"] + size > _MAX_BATCH:
                raise ValueError("单批次资料总大小超过 512 MiB")
            links = {src: _digest(image) for src, image in related.items()}
            before = {e["name"]: e["digest"] for e in old.get("relatedDigests", [])}
            same = not old.get("restriction") and digest == old.get("digest") and before == links
            item = _item(draft["dataset"], name, digest, draft["baseRevision"], old)
            if old.get("restriction"):
                if not old.get("restrictionGuard"):
                    raise catalog.StaleRevision("受限资料的撤下记录需重新确认，请重新创建录入")
                item["restrictionGuard"] = old["restrictionGuard"]
            item["relatedDigests"] = [{"name": src, "digest": digest} for src, digest in links.items()]
            db.execute("INSERT INTO pieces(job,name,item,data,changed) VALUES(?,?,?,?,?)",
                       (uid, key, _encode(item), data, not same))
            if not same:
                db.executemany("INSERT INTO images VALUES(?,?,?,?)",
                               ((uid, key, src, image) for src, image in related.items()))
            db.execute("UPDATE jobs SET size=size+?,total=total+?,updated=? WHERE id=?",
                       (size, not same, time.time(), uid))
        return {"name": name, "size": size, "warnings": warnings or [],
                **({"restricted": True} if old.get("restriction") else {}),
                "change": "same" if same else "replace" if old else "new"}

    @staticmethod
    def _split(db, job, names: list[str], *, replacement: bool, error: str = "", policy: str = "",
               progress: dict | None = None) -> None:
        """Move originals, related images and checkpoints atomically. Keep the parent cursor intact."""
        child = secrets.token_hex(16)
        now = time.time()
        uid = job["id"]
        args = _encode({"replacement": replacement, "policy": policy, **(progress or {})})
        db.execute("INSERT INTO jobs(id,action,dataset,baseRevision,status,owner,updated,args,total,message) "
                   "VALUES(?,?,?,?,?,'',?,?,?,?)",
                   (child, job["action"], job["dataset"], job["baseRevision"], "failed" if error else "queued",
                    now, args, len(names), error or "等待理解成功后替换原件"))
        db.execute("INSERT INTO batch_jobs SELECT ?,batch FROM batch_jobs WHERE job=?", (child, uid))
        keys = [(child, uid, name_key(name)) for name in names]
        if db.executemany("UPDATE pieces SET job=? WHERE job=? AND name=?", keys).rowcount != len(keys):
            raise ValueError("待处理的资料已变化")
        db.execute("UPDATE jobs SET total=total-?,updated=? WHERE id=?", (len(names), now, uid))

    def commit(self, uid: str, owner: str) -> str:
        with self._batch_gate, self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM batches WHERE id=? AND owner=?", (uid, owner)).fetchone():
                return uid
            draft = self._draft(db, uid, owner)
            if not draft["size"]:
                raise ValueError("尚未选择任何可导入资料")
            knowledge_summary.check_duplicate(db, (json.loads(raw) for raw, in db.execute(
                "SELECT item FROM pieces WHERE job=? AND changed=1", (uid,))))
            knowledge_batch.start(db, draft)
            replacements = [row[0] for row in db.execute(
                "SELECT name FROM pieces WHERE job=? AND changed=1 AND json_extract(item,'$.expected')<>''", (uid,))]
            mixed = 0 < len(replacements) < draft["total"]
            if mixed:
                # New material can be read while the model is busy preparing replacements.
                self._split(db, draft, replacements, replacement=True)
            args = _encode({"replacement": True}) if replacements and not mixed else "{}"
            db.execute("UPDATE jobs SET updated=?,owner='',args=?,status=?,message=? WHERE id=?",
                       (time.time(), args, "queued" if draft["total"] else "completed",
                        "" if draft["total"] else "全部资料未变化", uid))
            # A new original requests a turn without invalidating any existing claim.
            # Replacements, including the split half of a mixed batch, still interrupt.
            if replacements:
                self.generation += 1
            elif draft["total"]:
                self.additions += 1
        if not draft["total"]:
            self.cleanup_batches()
        return uid

    def enqueue(self, item_ids: list[str], revision: str, action: str = "enrich", **review: int | str) -> str:
        if not item_ids or len(item_ids) > _MAX_COUNT or action not in _ACTIONS - {"import"}:
            raise ValueError("无效的资料任务")
        entries = {e["id"]: e for e in self._entries(revision)}
        if any(uid not in entries or entries[uid]["restriction"] for uid in item_ids):
            raise ValueError("条目不存在或已受限")
        with self._batch_gate:
            if action == "approve":
                from . import review_ledger

                review_ledger.check_approval(self.repository, revision)
            elif self.repository.head().revision != revision:
                raise catalog.StaleRevision
            with self._db() as db:
                uid = self._enqueue(db, [entries[uid] for uid in item_ids], revision, action, review)
                if action in _URGENT:
                    self._preempt(db)
                self.generation += 1
        return uid

    @staticmethod
    def _enqueue(db, entries, revision, action, review, *, batch=None):
        items = [_item(e["dataset"], e["name"], e["digest"], revision, e) for e in entries]
        if len({e["dataset"] for e in items}) != 1 or len({e["id"] for e in items}) != len(items):
            raise ValueError("必须选择同一资料集的不同条目")
        if not batch and action in ("enrich", "reprocess"):
            knowledge_summary.check_duplicate(db, items)
        args = dict(review)
        if len(items) > 1 and action in ("enrich", "reprocess"):
            args["costs"] = {e["id"]: [e.get("hasVisual", False), e["fragments"]] for e in entries}
        uid = secrets.token_hex(16)
        db.execute("INSERT INTO jobs(id,action,dataset,baseRevision,status,owner,updated,args,total) "
                   "VALUES(?,?,?,?,'queued','',?,?,?)",
                   (uid, action, items[0]["dataset"], revision, time.time(), _encode(args), len(items)))
        db.executemany("INSERT INTO pieces(job,name,item,changed) VALUES(?,?,?,1)",
                       ((uid, name_key(item["name"]), _encode(item)) for item in items))
        if batch:
            db.execute("INSERT INTO batch_jobs VALUES(?,?)", (uid, batch))
        return uid

    def _preempt(self, db) -> None:
        # Invalidate running requests. The persistent cursor is resumed after the safety operation.
        self.urgent_generation += 1
        for row in db.execute("SELECT id FROM jobs WHERE status='running' "
                              "AND action IN ('enrich','reprocess','import','approve')"):
            self._running.pop(row[0], None)
        db.execute("UPDATE jobs SET args=json_remove(args,'$.claim') WHERE status='running' "
                   "AND action IN ('enrich','reprocess','import','approve')")

    def urgent(self, *, decisions_only: bool = False) -> bool:
        if not self.path.exists():
            return False
        with self._db() as db:
            return knowledge_batch.urgent(db) if decisions_only else knowledge_batch.blocks_review(db)

    @contextmanager
    def revision_cutover(self):
        """Order rollback and official approvals against admitted restrictions.

        Close the queue before switching the pointer. Ordinary batches, including
        compensation, retain their own rollback checks.
        """
        with self._batch_gate:
            if self.urgent(decisions_only=True):
                raise CancelledError
            yield

    @contextmanager
    def review_cutover(self, *, safety_owner=None):
        """Order a sheet write against urgent admission. Close queue SQLite before switching."""
        with self._batch_gate:
            # An imported edition can contain manual entries before its first local job.
            # Give any durable stamp transfers a queue to reconcile on the next turn,
            # even when rereading the sheet later fails or the process restarts.
            with self._db() as db:
                if knowledge_batch.blocks_review(db, safety_owner):
                    raise CancelledError
            self._recover_batches = True
            yield

    def status(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self._db() as db:
            return self._jobs(db)

    def progress_snapshot(self, batch_id: str | None) -> dict:
        """A cancellation or split must not separate the job list from its batch state."""
        if not self.path.exists():
            return {"jobs": [], "batches": []}
        with self._db() as db:
            db.execute("BEGIN")
            return {"jobs": self._jobs(db), "batches": self._batches(db, batch_id)}

    @staticmethod
    def _jobs(db) -> list[dict]:
        jobs = []
        for row in db.execute(
            "SELECT id,action,dataset,status,total,done,message,batch AS batchId,"
            "CASE WHEN status='failed' THEN json_extract(args,'$.summaryWait') END AS summaryWait "
            "FROM jobs LEFT JOIN batch_jobs ON job=id WHERE status<>'draft' "
            "ORDER BY status NOT IN ('queued','running','paused','failed'),updated DESC"
        ):
            job = dict(row)
            if wait := job.pop("summaryWait"):
                job["summaryWait"] = json.loads(wait)
            jobs.append(job)
        return jobs

    def active_ids(self, entries: list[dict] | None = None, policies: dict[str, str] | None = None) -> set[str]:
        """Respect paused, failed and deliberately cancelled model work during automatic discovery."""
        stamps = {row["id"]: row["stamp"] for row in entries or ()}
        imported = knowledge_transfer.imported(self.repository) if stamps else {}
        held = {uid for uid, stamp in stamps.items() if stamp in imported}
        if not self.path.exists():
            return held
        with self._db() as db:
            active = {uid for uid, stamp in db.execute(
                "SELECT entry,expected FROM batch_items JOIN batches ON batch=id "
                "WHERE (status IN ('conflict','cancelling') OR (status='open' AND ?)) AND expected IS NOT NULL",
                (policies is not None,))
                if stamps.get(uid, stamp) == stamp}
            # Receipt or snapshot conflicts can leave the saved stamp absent or untrusted.
            # Freeze the independent member IDs, never all automatic work in their dataset.
            active.update(uid for uid, in db.execute(
                "SELECT entry FROM batch_manifest JOIN batches ON batch=id WHERE status='conflict'"))
            active.update(held)
            active.update(uid for uid, stamp in db.execute("SELECT entry,stamp FROM summary_outcomes")
                          if stamps.get(uid) == stamp)
            retries = set()
            for uid, stamp, status, policy, batch, job in db.execute(
                "SELECT json_extract(item,'$.id'),json_extract(item,'$.expectedStamp'),status,"
                "CASE WHEN done=total THEN json_extract(checkpoint,'$.processor') ELSE json_extract(args,'$.policy') END,"
                "batch,pieces.job FROM pieces JOIN jobs ON pieces.job=id LEFT JOIN batch_jobs USING(job) "
                "WHERE action IN ('enrich','reprocess') AND status NOT IN ('cancelled','completed')",
            ):
                if status != "failed" or (stamps.get(uid, stamp) == stamp
                                          and (not policy or not policies or policies.get(uid) == policy)):
                    active.add(uid)
                elif batch and stamps.get(uid) == stamp:
                    # Retry the original claim on a new execution policy, never orphan a split batch.
                    active.add(uid)
                    retries.add(job)
            if retries:
                db.executemany("UPDATE jobs SET status='queued',message='',updated=?,"
                               "args=json_remove(args,'$.policy','$.retries') WHERE id=? AND status='failed'",
                               ((time.time(), uid) for uid in retries))
                self.generation += 1
            for row in db.execute("SELECT args FROM jobs WHERE status='cancelled'"):
                active.update(uid for uid, stamp in json.loads(row[0]).get("cancelled", {}).items()
                              if stamps.get(uid, stamp) == stamp)
            return active

    def waiting_original(self, uid, wait_id, revision, *, check_only=False, attachment=None):
        return knowledge_summary.original(self, uid, wait_id, revision, check_only, attachment=attachment)

    def waiting_attachments(self, uid, wait_id, revision):
        return knowledge_summary.original(self, uid, wait_id, revision, False, listing=True)

    def control(self, uid: str, owner: str, action: str, *, wait_id=None, revision=None) -> None:
        if wait_id is not None or revision is not None:
            if action != "retry":
                raise ValueError("只有待理解任务可指定重试轮次")
            self.waiting_original(uid, wait_id, revision)
        with self._batch_gate:
            if revision is not None and revision != self.repository.head().revision:
                raise catalog.StaleRevision("资料版本已变化")
            self._control(uid, owner, action, wait_id)
        if action == "cancel":
            self._discard(uid, owner)

    def _control(self, uid: str, owner: str, action: str, wait_id=None) -> None:
        targets = {"pause": ("paused", {"running", "queued"}), "resume": ("queued", {"paused"}),
                   "retry": ("queued", {"failed"}), "cancel": ("cancelled", {"running", "queued", "paused", "failed"})}
        if action not in targets:
            raise ValueError("不支持的任务操作")
        target, allowed = targets[action]
        prior = knowledge_retained.before_cancel(self, job=uid) if action == "cancel" else ()
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            if uid in self._publishing or db.execute("SELECT 1 FROM job_intents WHERE job=?", (uid,)).fetchone():
                raise AdminError(409, "materials_busy", "资料正在发布，无法暂停或取消")
            row = db.execute("SELECT status,action,owner FROM jobs WHERE id=?", (uid,)).fetchone()
            if action == "cancel" and (not row or row["status"] == "draft"):
                if row:
                    if row["owner"] != owner:
                        raise AdminError(409, "invalid_upload", "上传会话无效或已过期")
                    db.execute("UPDATE jobs SET updated=0 WHERE id=?", (uid,))
                elif db.execute("SELECT 1 FROM batches WHERE id=?", (uid,)).fetchone():
                    raise AdminError(409, "invalid_job", "请使用整批撤销")
                db.execute("INSERT OR REPLACE INTO abandoned VALUES(?,?,?)", (owner, uid, time.time() + _EXPIRY))
                return
            batch = db.execute("SELECT status FROM batch_jobs JOIN batches ON batch=id WHERE job=?", (uid,)).fetchone()
            if batch and (action == "cancel" or batch["status"] != "open"):
                raise AdminError(409, "invalid_batch", "请使用整批撤销")
            if not row or row["status"] not in allowed:
                raise AdminError(409, "invalid_job", "任务状态已变化，请刷新后重试")
            if target == "cancelled":
                knowledge_retained.store(db, prior)
                cancelled = dict(db.execute(
                    "SELECT json_extract(item,'$.id'),json_extract(item,'$.expectedStamp') "
                    "FROM pieces JOIN jobs ON job=id WHERE id=? AND action IN ('enrich','reprocess')", (uid,)))
                db.execute("UPDATE jobs SET args=? WHERE id=?", (_encode({"cancelled": cancelled}), uid))
                db.execute("DELETE FROM pieces WHERE job=?", (uid,))
            elif action == "retry":
                if wait_id is not None:
                    knowledge_summary._waiting(db, uid, wait_id)
                    # Only an authenticated retry of this single original can open a new budget.
                    db.execute("UPDATE jobs SET args=json_set(json_remove(args,'$.summaryWait','$.missing'),"
                               "'$.retryReading',1) WHERE id=?", (uid,))
                    checkpoint = review_safety.retry_checkpoint(db, uid)
                    db.execute("UPDATE pieces SET checkpoint=? WHERE job=? AND changed=1", (checkpoint, uid))
                elif db.execute("SELECT 1 FROM jobs WHERE id=? AND json_extract(args,'$.summaryWait') IS NOT NULL",
                                (uid,)).fetchone():
                    raise catalog.StaleRevision("请明确选择待理解任务后重试")
                db.execute("UPDATE jobs SET args=json_remove(args,'$.policy','$.retries') "
                           "WHERE id=?", (uid,))
            db.execute("UPDATE jobs SET updated=?,status=?,message='' WHERE id=?", (time.time(), target, uid))
            self._running.pop(uid, None)
            if target == "queued" and row["action"] in _URGENT:
                self._preempt(db)
            self.generation += 1

    def next_job(self, *, defer_inference: bool = False, cooling=()) -> dict | None:
        """During rotation, handle safety actions first and finish fully staged work."""
        if not self.path.exists():
            return None
        self._sweep()
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT jobs.*,batch AS batchId FROM jobs LEFT JOIN batch_jobs ON job=id "
                             "WHERE status IN ('queued','running') "
                             "AND (action<>'enrich' OR id NOT IN (SELECT value FROM json_each(?))) "
                             "AND (NOT ? OR action IN ('withdraw','revoke','reject') OR "
                             "(status='running' AND action IN ('import','enrich','reprocess') "
                             "AND done=total AND done>0)) ORDER BY CASE "
                             "WHEN action IN ('withdraw','revoke','reject') THEN 0 "
                             "WHEN action='enrich' THEN 3 "
                             "WHEN action='reprocess' OR json_extract(args,'$.replacement') THEN 2 "
                             "ELSE 1 END, jobs.rowid LIMIT 1", (_encode(list(cooling)), defer_inference)).fetchone()
            return self._take(db, row) if row else None

    @staticmethod
    def _items(db, uid):
        return [json.loads(item[0]) for item in db.execute(
            "SELECT item FROM pieces WHERE job=? AND changed=1 ORDER BY rowid", (uid,))]

    def _take(self, db, row, items=None):
        uid = row["id"]
        if items is None:
            items = self._items(db, uid)
        args = json.loads(row["args"])
        token = self._running.setdefault(uid, secrets.token_hex(16))
        if row["status"] == "queued" or args.get("claim") != token:
            # A restarted supervisor takes a new lease, retaining durable work including gaps.
            args["claim"] = token
            args.setdefault("ready", [item["id"] for item in items[:row["done"]]])
            db.execute("UPDATE jobs SET status='running',updated=?,args=? WHERE id=?",
                       (time.time(), _encode(args), uid))
        return {**{k: row[k] for k in ("id", "action", "dataset", "baseRevision", "done", "batchId")},
                "token": token, "items": items, **args}

    def cancelled(self, job: dict) -> bool:
        return self._running.get(job["id"]) != job["token"]

    def _claim(self, db, job: dict) -> dict | None:
        if self.cancelled(job):
            return None
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT args FROM jobs WHERE id=? AND status='running' AND json_extract(args,'$.claim')=?",
                         (job["id"], job["token"])).fetchone()
        if not row or (job.get("action") == "approve" and knowledge_batch.blocks_review(db)):
            self._running.pop(job["id"], None)
            return None
        return json.loads(row[0])

    @contextmanager
    def publishing(self, job: dict):
        """Serialize the last cancellation decision only, not the publication itself."""
        uid = job["id"]
        with self._db() as db:
            if self._claim(db, job) is None:
                raise CancelledError
            self._publishing.add(uid)
            # A veto can already have updated the source before an intent is written.
            if job["action"] in ("reject", "revoke"):
                self._recover_batches = True
        try:
            yield
        finally:
            with self._lock:
                self._publishing.discard(uid)

    def staged(self, uid, item):
        key = name_key(item["name"])
        with self._db() as db:
            row = db.execute("SELECT data FROM pieces WHERE job=? AND name=?", (uid, key)).fetchone()
            if not row or _digest(row[0]) != item["digest"]:
                raise ValueError("导入暂存原件缺失或已变化")
            data = row[0]
            related = dict(db.execute("SELECT source,data FROM images WHERE job=? AND name=?", (uid, key)))
            manifest = item.get("relatedDigests", ())
            expected = {x["name"]: x["digest"] for x in manifest}
            if len(expected) != len(manifest) or {k: _digest(v) for k, v in related.items()} != expected:
                raise ValueError("导入暂存关联图缺失或已变化")
        return data, {src: related[src] for src in expected}

    def _published(self, item):
        row = knowledge_store.entry(self.repository, item["id"])
        if row["restriction"] or row["stamp"] != item["expectedStamp"] or row["digest"] != item["digest"]:
            raise catalog.StaleRevision("资料已撤下或变化，请重新选择")
        return row

    def bound(self, job: dict, i: int) -> dict:
        """Add the rendering identity to a checkpoint comparison without fetching originals."""
        from . import knowledge_frame_queue

        item = job["items"][i]
        if not manual_frames.required(item):
            return item
        manifest = knowledge_frame_queue.read(self, job, i)
        if manifest is None:
            if job["action"] == "import":
                return item
            manifest = self._published(item).get("frameSet")
            knowledge_frame_queue.bind(self, job, i, manifest)
        return {**item, "frameSet": manifest}

    def load(self, job: dict, i: int) -> dict:
        item = job["items"][i]
        uid = job["id"]
        if self.cancelled(job):
            raise ValueError("任务已暂停或取消")
        if job["action"] == "import":
            data, related = self.staged(uid, item)
        else:
            row = self._published(item)
            data, related = knowledge_store.original(self.repository, item["id"], revision=row["revision"])
            if _digest(data) != item["digest"]:
                raise ValueError("原件已变化，请重新选择")
        loaded = {**item, "data": data, "related": related}
        if manual_frames.required(item):
            from . import knowledge_frame_queue, knowledge_frames

            if job["action"] == "import":
                reader = knowledge_frames.queued(self, job, i, loaded)
            else:
                reader = knowledge_frames.open_reader(self.repository, row)
                knowledge_frame_queue.bind(self, job, i, reader.manifest)
            if reader is not None:
                loaded.update(frameSet=reader.manifest, _frames=reader)
        return loaded

    @staticmethod
    def _waiting(job: dict, width: int) -> list[int]:
        """Always take the oldest hole, then nearby costs."""
        first = job["done"]
        if width <= 0 or first == len(job["items"]):
            return []
        if width == 1 or first + 1 == len(job["items"]):
            return [first]
        items, ready = job["items"], set(job["ready"])
        costs = job.get("costs", {})

        def cost(i):
            item = items[i]
            return costs.get(item["id"], [PurePosixPath(item["name"]).suffix.lower(), 1])

        kind, count = cost(first)
        waiting = [i for i in range(first, len(items)) if items[i]["id"] not in ready]
        waiting.sort(key=lambda i: (cost(i)[0] != kind, abs(cost(i)[1] - count)))
        return waiting[:width]

    def window(self, job: dict, width: int) -> list[int]:
        """Bound original bytes before decoding, including attached images."""
        window = self._waiting(job, width)
        if len(window) < 2:
            return window
        items = job["items"]
        budget = 2 * MAX_BYTES
        if job["action"] == "import":
            with self._db() as db:
                sizes = dict(db.execute(
                    "SELECT name,length(data)+coalesce((SELECT sum(length(data)) FROM images "
                    "WHERE images.job=pieces.job AND images.name=pieces.name),0) FROM pieces WHERE job=?",
                    (job["id"],)))
            for pos, i in enumerate(window):
                budget -= sizes.get(name_key(items[i]["name"]), MAX_BYTES)
                if budget < 0:
                    return window[:max(pos, 1)]
        elif job["action"] in ("enrich", "reprocess"):
            return window[:self._budget([items[i]["id"] for i in window])]
        return window

    def _budget(self, ids: list[str]) -> int:
        # Release the queue before querying the catalogue. A stale sibling must
        # be checked by its own claim, never charged to the oldest original.
        try:
            groups = knowledge_store.batches(self.repository, ids, self.repository.head().revision,
                                              max_bytes=2 * MAX_BYTES)
        except catalog.StaleRevision:
            return 1
        return len(groups[0])

    def readings(self, job: dict, width: int, cooling) -> list[tuple[dict, int]]:
        """Fill spare lanes only with independent enrichments. Never share a publication claim."""
        if job["action"] != "enrich" or job.get("retryReading") or job.get("replacement"):
            return [(job, i) for i in self.window(job, width)]
        selected = [(job, i) for i in self._waiting(job, width)]
        candidates = {}
        if 0 < len(selected) < width:
            owners = {item["id"] for item in job["items"]}
            batches = {job.get("batchId")}
            with self._db() as db:
                if self._claim(db, job) is None:
                    raise CancelledError
                rows = db.execute(
                    "SELECT jobs.*,batch AS batchId FROM jobs LEFT JOIN batch_jobs ON job=id "
                    "WHERE status IN ('queued','running') AND action='enrich' AND done<total "
                    "AND jobs.rowid>(SELECT rowid FROM jobs WHERE id=?) "
                    "AND id NOT IN (SELECT value FROM json_each(?)) ORDER BY jobs.rowid LIMIT ?",
                    (job["id"], _encode(list(cooling)), width - len(selected))).fetchall()
                for row in rows:
                    args = json.loads(row["args"])
                    if args.get("retryReading") or args.get("replacement"):
                        break
                    items = self._items(db, row["id"])
                    ids = {item["id"] for item in items}
                    if owners & ids or row["batchId"] and row["batchId"] in batches:
                        break
                    owners.update(ids)
                    batches.add(row["batchId"])
                    # Keep extra candidates queued until the shared byte budget
                    # is checked outside this transaction.
                    candidates[row["id"]] = row
                    peer = dict(id=row["id"], done=row["done"], items=items,
                                ready=args.get("ready", ()), costs=args.get("costs", {}))
                    selected.extend((peer, i) for i in self._waiting(peer, width - len(selected)))
                    if len(selected) == width:
                        break
        if len(selected) < 2:
            return selected
        selected = selected[:self._budget([owner["items"][i]["id"] for owner, i in selected])]
        peers = {owner["id"]: owner for owner, _ in selected if owner is not job}
        if peers:
            with self._db() as db:
                if self._claim(db, job) is None:
                    raise CancelledError
                current = {r["id"]: r for r in db.execute(
                    "SELECT jobs.*,batch AS batchId FROM jobs LEFT JOIN batch_jobs ON job=id "
                    "WHERE id IN (SELECT value FROM json_each(?))", (_encode(list(peers)),))}
                if any(current.get(uid) != candidates[uid] for uid in peers):
                    raise CancelledError
                for uid, peer in peers.items():
                    peer.update(self._take(db, current[uid], peer["items"]))
        return selected

    @staticmethod
    def _progress(db, job, args, message, removed=()):
        """Advance only the contiguous prefix in the snapshot that owns the claim."""
        ready = set(args["ready"])
        done = 0
        for item in job["items"]:
            if item["id"] in removed:
                continue
            if item["id"] not in ready:
                break
            done += 1
        db.execute("UPDATE jobs SET done=?,message=?,updated=?,args=? WHERE id=?",
                   (done, message[:512], time.time(), _encode(args), job["id"]))

    def save(self, job: dict, i: int, value: dict, *, complete: str = "", holds=(), positions=None) -> None:
        """Commit the source checkpoint, position decisions, frame holds and cursor together."""
        checkpoint = _encode(value)
        gaps = _encode(positions) if positions else None
        item = job["items"][i]
        published = None
        if complete and value.get("state") == "retained" and value.get("skipLayout"):
            # Read the issued pair before entering the queue transaction. A failed
            # replacement can only bind a hold if these are the very same bytes.
            current = knowledge_store.entry(self.repository, item["id"])
            if job["action"] == "import":
                if knowledge_retained.same(item, current):
                    published = current
            elif current["stamp"] == item["expectedStamp"]:
                published = current
        with self._db() as db:
            args = self._claim(db, job)
            if args is None or item["id"] in args["ready"]:
                return
            changed = db.execute("UPDATE pieces SET checkpoint=? WHERE job=? AND name=? AND item=? AND changed=1",
                                 (checkpoint, job["id"], name_key(item["name"]), _encode(item)))
            if not changed.rowcount:
                raise CancelledError
            if positions is not None:
                # A null update (no reading) keeps old progress. An empty snapshot clears resolved gaps.
                key = item["id"], item["expectedStamp"]
                if gaps:
                    db.execute("INSERT INTO deferred_positions VALUES(?,?,?) ON CONFLICT(entry,stamp) "
                               "DO UPDATE SET gaps=excluded.gaps WHERE gaps<>excluded.gaps", (*key, gaps))
                else:
                    db.execute("DELETE FROM deferred_positions WHERE entry=? AND stamp=?", key)
            if holds:
                knowledge_retained.store(db, holds)
            if complete:
                knowledge_retained.remember(db, published, value)
                if value.get("state") == "retained" and job["action"] != "import":
                    db.execute("INSERT OR REPLACE INTO summary_outcomes VALUES(?,?,'retained')",
                               (item["id"], item["expectedStamp"]))
                args["ready"].append(item["id"])
                args.get("retries", {}).pop(item["id"], None)
                self._progress(db, job, args, complete)

    def positions(self, item):
        with self._db() as db:
            row = db.execute("SELECT gaps FROM deferred_positions WHERE entry=? AND stamp=?",
                             (item["id"], item["expectedStamp"])).fetchone()
        return json.loads(row[0]) if row else None

    def read(self, job: dict, i: int) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT checkpoint FROM pieces WHERE job=? AND name=?",
                             (job["id"], name_key(job["items"][i]["name"]))).fetchone()
            return json.loads(row[0]) if row and row[0] else None

    def progress(self, job: dict, done: int, message: str = "") -> None:
        """Update the previous serial worker's visible cursor."""
        with self._db() as db:
            args = self._claim(db, job)
            if args is not None:
                args["ready"] = [item["id"] for item in job["items"][:done]]
                self._progress(db, job, args, message)

    def reopen(self, job: dict, stale: set[str]) -> None:
        """Reopen stale items together, retaining independently completed siblings."""
        with self._db() as db:
            args = self._claim(db, job)
            if args is None:
                raise CancelledError
            args["ready"] = [uid for uid in args["ready"] if uid not in stale]
            args.get("retries", {}).pop("publish", None)
            args.pop("claim")
            self._progress(db, job, args, "处理策略或资料已变化，重新核对")
            self._running.pop(job["id"], None)

    def failure(self, job: dict, error: str, policy: str = "") -> int:
        return self.failures(job, [(job["done"], error, policy)])

    def failures(self, job: dict, errors: list[tuple[int, str | MissingSummary, str]]) -> int:
        """Record one drained wave by stable item, then detach quarantined items and close gaps."""
        uid = job["id"]
        removed = set()
        delay = 0
        with self._db() as db:
            args = self._claim(db, job)
            if args is None:
                return 0
            retries = args.setdefault("retries", {})
            for index, error, policy in errors:
                item = job["items"][index] if index < len(job["items"]) else None
                key = item["id"] if item else "publish"
                if key in args["ready"] or key in removed:
                    continue
                if isinstance(error, MissingSummary):
                    count = knowledge_summary.record(args, item, error)
                    if count:
                        delay = max(delay, 2 ** count)
                        continue
                    if job["action"] != "import":
                        # Keep the original edition on hold even if a later manual retry
                        # succeeds and that old edition is exported or selected again.
                        db.execute("INSERT OR REPLACE INTO summary_outcomes VALUES(?,?,'waiting')",
                                   (key, item["expectedStamp"]))
                    error = "同一画面隔离后无可用内容，等待人工核查" if error.terminal else "三次未取得有效摘要，等待人工核查"
                    policy = ""
                elif policy:
                    old_policy, count = retries.get(key, ("", 0))
                    count = count + 1 if old_policy == policy else 1
                    retries[key] = [policy, count]
                    if count < 3:
                        delay = max(delay, 2 ** count)
                        continue
                retries.pop(key, None)
                if (item and job["action"] in ("import", "enrich", "reprocess")
                        and len(job["items"]) - len(removed) > 1):
                    progress = {}
                    if previous := args.get("missing", {}).pop(key, None):
                        progress["missing"] = {key: previous}
                    if "summaryWait" in args:
                        progress["summaryWait"] = args.pop("summaryWait")
                    label = progress.get("summaryWait", {}).get("name", item["name"])
                    self._split(db, job, [item["name"]], replacement=job["action"] == "import" and bool(item["expected"]),
                                error=f"{label[:160]} · {error[:340]}", policy=policy, progress=progress)
                    removed.add(key)
                    args.get("costs", {}).pop(key, None)
                else:
                    args.pop("claim")
                    args["policy"] = policy
                    db.execute("UPDATE jobs SET status='failed',message=?,updated=?,args=? WHERE id=?",
                               (error[:512], time.time(), _encode(args), uid))
                    db.commit()
                    self._running.pop(uid, None)
                    self.generation += 1
                    return 0
            if removed:
                args.pop("claim", None)
            self._progress(db, job, args, "模型处理暂未完成，将自动重试" if delay else "已隔离失败条目", removed)
            if removed:
                # Keep the same claim on rollback so the pending charge can retry.
                # After commit, stale indices must never name different siblings.
                db.commit()
                self._running.pop(uid, None)
                self.generation += 1
        return delay

    def finish(self, job: dict, error: str = "") -> None:
        uid = job["id"]
        with self._db() as db:
            if self._claim(db, job) is None:
                return
            message = error[:512]
            if not error:
                if knowledge_batch.record_outcomes(db, job.get("batchId"), uid):
                    message = "模型未发现有效信息，已跳过并保留原资料"
                db.execute("UPDATE jobs SET args='{}' WHERE id=?", (uid,))
                db.execute("DELETE FROM pieces WHERE job=?", (uid,))
            db.execute("UPDATE jobs SET status=?,message=?,updated=?,done=CASE WHEN ? THEN done ELSE total END "
                       "WHERE id=?", ("failed" if error else "completed", message, time.time(), bool(error), uid))
            if not error and job.get("batchId"):
                knowledge_batch.close_completed(db, job["batchId"])
            self._running.pop(uid, None)
            self.generation += 1
        if not error and job.get("batchId"):
            self.cleanup_batches()
