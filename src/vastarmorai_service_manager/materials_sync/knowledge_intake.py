"""Private, resumable staging for local uploads. Publication owns the only searchable copy."""

from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import closing, contextmanager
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

from vastarmorai_mcp_materials import database
from vastarmorai_mcp_runtime.paths import ordinary_path

from ..admin_auth import AdminError
from . import catalog, knowledge_store, ownership
from .knowledge_files import SUPPORTED_SUFFIXES
from .knowledge_store import name_key
from .knowledge_web import MAX_BYTES, local_images


_MAX_BATCH = 512 * 1024 * 1024
_MAX_COUNT = 512
_EXPIRY = 30 * 60
_ACTIONS = {"import", "enrich", "reprocess", "withdraw", "approve", "reject", "revoke"}
_URGENT = {"withdraw", "revoke", "reject"}
_SCHEMA = """
CREATE TABLE owner(uuid TEXT, device TEXT, inode TEXT) STRICT;
CREATE TABLE jobs(
    id TEXT PRIMARY KEY, action TEXT NOT NULL, dataset TEXT NOT NULL, baseRevision TEXT NOT NULL,
    status TEXT NOT NULL, owner TEXT NOT NULL, updated REAL NOT NULL, args TEXT NOT NULL,
    total INTEGER NOT NULL DEFAULT 0, size INTEGER NOT NULL DEFAULT 0,
    done INTEGER NOT NULL DEFAULT 0, message TEXT NOT NULL DEFAULT ''
) STRICT;
CREATE TABLE pieces(
    job TEXT REFERENCES jobs(id) ON DELETE CASCADE, name TEXT NOT NULL, item TEXT NOT NULL,
    data BLOB, checkpoint TEXT, changed INTEGER NOT NULL, PRIMARY KEY(job,name)
) STRICT;
CREATE TABLE images(
    job TEXT, name TEXT, source TEXT, data BLOB NOT NULL,
    FOREIGN KEY(job,name) REFERENCES pieces(job,name) ON DELETE CASCADE,
    PRIMARY KEY(job,name,source)
) STRICT;
"""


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


def owned_files(database_path: Path) -> set[Path]:
    """Never purge a replaced database, an unmatched profile or a pending transaction."""
    try:
        uid = (ownership.registration(database_path) or {})["uuid"]
        path = _queue(database_path, uid)
        if path.exists() and not path.with_name(path.name + "-journal").exists():
            with closing(sqlite3.connect(ordinary_path(path).as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("PRAGMA trusted_schema=OFF")
                if db.execute("SELECT * FROM owner").fetchall() == [_owner(path, uid)]:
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
    if not dataset and PurePosixPath(name).suffix.lower() not in SUPPORTED_SUFFIXES:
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


class Intake:
    """One worker per profile. No network, model requests or publication while the queue is locked."""

    def __init__(self, repository):
        self.repository = repository
        self._lock = threading.Lock()
        self._running = {}
        self._publishing = set()
        self._sweep_at = 0.0
        self.generation = 0
        self.uid = repository.head().uuid
        self.path = _queue(repository.path, self.uid)

    @contextmanager
    def _db(self):
        with self._lock:
            path = _queue(self.repository.path, self.uid)
            new = not path.exists()
            if new:
                with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)):
                    pass
            identity = _owner(path, self.uid)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("PRAGMA secure_delete=ON")
                if new:
                    db.execute("PRAGMA auto_vacuum=FULL")
                    db.executescript("BEGIN IMMEDIATE;" + _SCHEMA)
                    db.execute("INSERT INTO owner VALUES(?,?,?)", identity)
                    # A rejected first request must not roll back the queue's schema.
                    db.commit()
                if db.execute("SELECT * FROM owner").fetchall() != [identity]:
                    raise ValueError("导入队列与当前资料库不匹配")
                db.row_factory = sqlite3.Row
                yield db

    def _sweep(self, db) -> None:
        if time.monotonic() < self._sweep_at:
            return
        db.execute("DELETE FROM jobs WHERE status='draft' AND updated<?", (time.time() - _EXPIRY,))
        db.execute("DELETE FROM jobs WHERE id IN (SELECT id FROM jobs WHERE status IN ('completed','cancelled') "
                   "ORDER BY updated DESC LIMIT -1 OFFSET 100)")
        self._sweep_at = time.monotonic() + 30

    def _entries(self, revision: str) -> list[dict]:
        entries = knowledge_store.list_entries(self.repository)
        head = self.repository.head()
        if (head.uuid != self.uid or revision != head.revision or
                any(entry["revision"] != revision for entry in entries)):
            raise catalog.StaleRevision("资料版本已变化，请刷新后重试")
        return entries

    def create(self, owner: str, dataset: str, revision: str) -> str:
        dataset = _label(dataset, dataset=True)
        fields = ("id", "name", "digest", "relatedDigests", "restriction", "stamp")
        prior = {name_key(e["name"]): {k: e[k] for k in fields}
                 for e in self._entries(revision) if e["dataset"] == dataset}
        uid = secrets.token_hex(16)
        with self._db() as db:
            self._sweep(db)
            db.execute("INSERT INTO jobs(id,action,dataset,baseRevision,status,owner,updated,args) "
                       "VALUES(?,'import',?,?,'draft',?,?,?)",
                       (uid, dataset, revision, owner, time.time(), _encode(prior)))
        return uid

    @staticmethod
    def _draft(db, uid: str, owner: str):
        draft = db.execute("SELECT * FROM jobs WHERE id=? AND owner=? AND status='draft' AND updated>?",
                           (uid, owner, time.time() - _EXPIRY)).fetchone()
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
            db.execute("INSERT INTO pieces(job,name,item,data,changed) VALUES(?,?,?,?,?)",
                       (uid, key, _encode(item), data, not same))
            if not same:
                db.executemany("INSERT INTO images VALUES(?,?,?,?)",
                               ((uid, key, src, image) for src, image in related.items()))
            db.execute("UPDATE jobs SET size=size+?,total=total+?,updated=? WHERE id=?",
                       (size, not same, time.time(), uid))
        return {"name": name, "size": size, "warnings": warnings or [],
                "change": "same" if same else "replace" if old else "new"}

    @staticmethod
    def _split(db, job, names: list[str], *, replacement: bool, error: str = "") -> None:
        """Move originals, related images and checkpoints atomically. Keep the parent cursor intact."""
        child = secrets.token_hex(16)
        now = time.time()
        uid = job["id"]
        args = _encode({"replacement": True}) if replacement else "{}"
        db.execute("INSERT INTO jobs(id,action,dataset,baseRevision,status,owner,updated,args,total,message) "
                   "VALUES(?,?,?,?,?,'',?,?,?,?)",
                   (child, job["action"], job["dataset"], job["baseRevision"], "failed" if error else "queued",
                    now, args, len(names), error or "等待理解成功后替换原件"))
        db.execute("PRAGMA defer_foreign_keys=ON")
        keys = [(child, uid, name_key(name)) for name in names]
        db.executemany("UPDATE images SET job=? WHERE job=? AND name=?", keys)
        if db.executemany("UPDATE pieces SET job=? WHERE job=? AND name=?", keys).rowcount != len(keys):
            raise ValueError("待处理的资料已变化")
        db.execute("UPDATE jobs SET total=total-?,updated=? WHERE id=?", (len(names), now, uid))

    def commit(self, uid: str, owner: str) -> None:
        with self._db() as db:
            draft = self._draft(db, uid, owner)
            if not draft["size"]:
                raise ValueError("尚未选择任何可导入资料")
            replacements = [row[0] for row in db.execute(
                "SELECT name FROM pieces WHERE job=? AND changed=1 AND json_extract(item,'$.expected')<>''", (uid,))]
            mixed = 0 < len(replacements) < draft["total"]
            if mixed:
                # New material can be read while the model is busy preparing replacements.
                self._split(db, draft, replacements, replacement=True)
            if not draft["total"]:
                db.execute("DELETE FROM pieces WHERE job=?", (uid,))
            args = _encode({"replacement": True}) if replacements and not mixed else "{}"
            db.execute("UPDATE jobs SET updated=?,owner='',args=?,status=?,message=? WHERE id=?",
                       (time.time(), args, "queued" if draft["total"] else "completed",
                        "" if draft["total"] else "全部资料未变化", uid))
            self.generation += 1

    def enqueue(self, item_ids: list[str], revision: str, action: str = "enrich", **review: int) -> str:
        if not item_ids or len(item_ids) > _MAX_COUNT or action not in _ACTIONS - {"import"}:
            raise ValueError("无效的资料任务")
        entries = {e["id"]: e for e in self._entries(revision)}
        items = []
        for identifier in item_ids:
            entry = entries.get(identifier)
            if not entry or entry["restriction"]:
                raise ValueError("条目不存在或已受限")
            items.append(_item(entry["dataset"], entry["name"], entry["digest"], revision, entry))
        datasets = {item["dataset"] for item in items}
        if len(datasets) != 1 or len(set(item_ids)) != len(items):
            raise ValueError("必须选择同一资料集的不同条目")
        uid = secrets.token_hex(16)
        with self._db() as db:
            db.execute("INSERT INTO jobs(id,action,dataset,baseRevision,status,owner,updated,args,total) "
                       "VALUES(?,?,?,?,'queued','',?,?,?)",
                       (uid, action, items[0]["dataset"], revision, time.time(), _encode(review), len(items)))
            db.executemany("INSERT INTO pieces(job,name,item,changed) VALUES(?,?,?,1)",
                           ((uid, name_key(item["name"]), _encode(item)) for item in items))
            if action in _URGENT:
                self._preempt(db)
            self.generation += 1
        return uid

    def _preempt(self, db) -> None:
        # Invalidate running requests. The persistent cursor is resumed after the safety operation.
        for row in db.execute("SELECT id FROM jobs WHERE status='running' "
                              "AND action IN ('enrich','reprocess','import')"):
            self._running.pop(row[0], None)

    def status(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self._db() as db:
            return [dict(row) for row in db.execute(
                "SELECT id,action,dataset,status,total,done,message FROM jobs WHERE status<>'draft' "
                "ORDER BY status NOT IN ('queued','running','paused','failed'),updated DESC")]

    def active_ids(self, entries: list[dict] | None = None) -> set[str]:
        """Respect paused, failed and deliberately cancelled model work during automatic discovery."""
        if not self.path.exists():
            return set()
        stamps = {row["id"]: row["stamp"] for row in entries or ()}
        with self._db() as db:
            active = set()
            for uid, stamp, status in db.execute(
                "SELECT json_extract(item,'$.id'),json_extract(item,'$.expectedStamp'),status "
                "FROM pieces JOIN jobs ON job=id WHERE action IN ('enrich','reprocess')",
            ):
                if status != "failed" or stamps.get(uid, stamp) == stamp:
                    active.add(uid)
            for row in db.execute("SELECT args FROM jobs WHERE status='cancelled'"):
                active.update(uid for uid, stamp in json.loads(row[0]).get("cancelled", {}).items()
                              if stamps.get(uid, stamp) == stamp)
            return active

    def control(self, uid: str, owner: str, action: str) -> None:
        targets = {"pause": ("paused", {"running", "queued"}), "resume": ("queued", {"paused"}),
                   "retry": ("queued", {"failed"}), "cancel": ("cancelled", {"running", "queued", "paused", "failed"})}
        if action not in targets:
            raise ValueError("不支持的任务操作")
        target, allowed = targets[action]
        with self._db() as db:
            if uid in self._publishing:
                raise AdminError(409, "materials_busy", "资料正在发布，无法暂停或取消")
            row = db.execute("SELECT status,action FROM jobs WHERE id=?", (uid,)).fetchone()
            if row and row["status"] == "draft" and action == "cancel":
                self._draft(db, uid, owner)
                db.execute("DELETE FROM jobs WHERE id=?", (uid,))
                return
            if not row or row["status"] not in allowed:
                raise AdminError(409, "invalid_job", "任务状态已变化，请刷新后重试")
            if target == "cancelled":
                cancelled = dict(db.execute(
                    "SELECT json_extract(item,'$.id'),json_extract(item,'$.expectedStamp') "
                    "FROM pieces JOIN jobs ON job=id WHERE id=? AND action IN ('enrich','reprocess')", (uid,)))
                db.execute("UPDATE jobs SET args=? WHERE id=?", (_encode({"cancelled": cancelled}), uid))
                db.execute("DELETE FROM pieces WHERE job=?", (uid,))
            db.execute("UPDATE jobs SET updated=?,status=?,message='' WHERE id=?", (time.time(), target, uid))
            self._running.pop(uid, None)
            if target == "queued" and row["action"] in _URGENT:
                self._preempt(db)
            self.generation += 1

    def next_job(self) -> dict | None:
        if not self.path.exists():
            return None
        with self._db() as db:
            self._sweep(db)
            row = db.execute("SELECT * FROM jobs WHERE status IN ('queued','running') ORDER BY CASE "
                             "WHEN action IN ('withdraw','revoke','reject') THEN 0 "
                             "WHEN action='enrich' THEN 3 "
                             "WHEN action='reprocess' OR json_extract(args,'$.replacement') THEN 2 "
                             "ELSE 1 END, rowid LIMIT 1").fetchone()
            if not row:
                return None
            uid = row["id"]
            if row["status"] == "queued":
                db.execute("UPDATE jobs SET status='running',updated=? WHERE id=?", (time.time(), uid))
            items = [json.loads(item[0]) for item in db.execute(
                "SELECT item FROM pieces WHERE job=? AND changed=1 ORDER BY rowid", (uid,))]
            token = self._running.setdefault(uid, secrets.token_hex(16))
            return {**{k: row[k] for k in ("id", "action", "dataset", "baseRevision", "done")},
                    "token": token, "items": items, **json.loads(row["args"])}

    def cancelled(self, job: dict) -> bool:
        return self._running.get(job["id"]) != job["token"]

    @contextmanager
    def publishing(self, job: dict):
        """Serialize the last cancellation decision only, not the publication itself."""
        uid = job["id"]
        with self._lock:
            if self.cancelled(job):
                raise CancelledError
            self._publishing.add(uid)
        try:
            yield
        finally:
            with self._lock:
                self._publishing.discard(uid)

    def load(self, job: dict, i: int) -> dict:
        item = job["items"][i]
        uid, key = job["id"], name_key(item["name"])
        if self.cancelled(job):
            raise ValueError("任务已暂停或取消")
        if job["action"] == "import":
            with self._db() as db:
                row = db.execute("SELECT data FROM pieces WHERE job=? AND name=?", (uid, key)).fetchone()
                if not row or _digest(row[0]) != item["digest"]:
                    raise ValueError("导入暂存原件缺失或已变化")
                data = row[0]
                related = dict(db.execute("SELECT source,data FROM images WHERE job=? AND name=?", (uid, key)))
        else:
            row = knowledge_store.entry(self.repository, item["id"])
            if row["restriction"] or row["stamp"] != item["expectedStamp"]:
                raise catalog.StaleRevision("资料已撤下或变化，请重新选择")
            data, related = knowledge_store.original(self.repository, item["id"], revision=row["revision"])
            if _digest(data) != item["digest"]:
                raise ValueError("原件已变化，请重新选择")
        return {**item, "data": data, "related": related}

    def save(self, job: dict, i: int, value: dict) -> None:
        checkpoint = _encode(value)
        with self._db() as db:
            if not self.cancelled(job):
                db.execute("UPDATE pieces SET checkpoint=? WHERE job=? AND name=?",
                           (checkpoint, job["id"], name_key(job["items"][i]["name"])))

    def read(self, job: dict, i: int) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT checkpoint FROM pieces WHERE job=? AND name=?",
                             (job["id"], name_key(job["items"][i]["name"]))).fetchone()
            return json.loads(row[0]) if row and row[0] else None

    def progress(self, job: dict, done: int, message: str = "") -> None:
        with self._db() as db:
            if not self.cancelled(job):
                db.execute("UPDATE jobs SET done=?,message=?,updated=? WHERE id=?",
                           (done, message[:512], time.time(), job["id"]))

    def isolate_failure(self, job: dict, error: str) -> None:
        """Move the failing item and its checkpoint together, leaving the next item at the same cursor."""
        item = job["items"][job["done"]]
        with self._db() as db:
            if self.cancelled(job):
                return
            self._split(db, job, [item["name"]], replacement=job["action"] == "import" and bool(item["expected"]),
                        error=f"{item['name'][:160]} · {error[:340]}")
            self.generation += 1

    def finish(self, job: dict, error: str = "") -> None:
        uid = job["id"]
        with self._db() as db:
            if self.cancelled(job):
                return
            if not error:
                db.execute("DELETE FROM pieces WHERE job=?", (uid,))
            db.execute("UPDATE jobs SET status=?,message=?,updated=?,done=CASE WHEN ? THEN done ELSE total END "
                       "WHERE id=?", ("failed" if error else "completed", error[:512], time.time(), bool(error), uid))
            self._running.pop(uid, None)
            self.generation += 1
