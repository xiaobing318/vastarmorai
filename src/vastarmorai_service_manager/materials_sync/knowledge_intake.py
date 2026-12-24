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
        self.preview_lock = threading.Lock()
        self.preview_view = None
        self._running = {}
        self._publishing = set()
        self._sweep_at = 0.0
        self.generation = 0
        self.uid = repository.head().uuid
        self.path = _queue(repository.path, self.uid)

    @contextmanager
    def _db(self, *, timeout: float = 5.0):
        with self._lock:
            path = _queue(self.repository.path, self.uid)
            new = not path.exists()
            if new:
                with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)):
                    pass
            identity = _owner(path, self.uid)
            with closing(sqlite3.connect(path, timeout=timeout)) as db, db:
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
        # Cancelling a read is a decision about a specific copy. Do not lose
        # that decision when the UI history of unrelated jobs rolls over.
        db.execute("DELETE FROM jobs WHERE id IN (SELECT id FROM jobs WHERE status IN ('completed','cancelled') "
                   "AND coalesce(json_extract(args,'$.cancelled'),'{}')='{}' "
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
            item["relatedDigests"] = [{"name": src, "digest": digest} for src, digest in links.items()]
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
    def _split(db, job, names: list[str], *, replacement: bool, error: str = "", policy: str = "") -> None:
        """Move originals, related images and checkpoints atomically. Keep the parent cursor intact."""
        child = secrets.token_hex(16)
        now = time.time()
        uid = job["id"]
        args = _encode({"replacement": replacement, "policy": policy})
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
        args = dict(review)
        if len(items) > 1 and action in ("enrich", "reprocess"):
            args["costs"] = {uid: [entries[uid].get("hasVisual", False), entries[uid]["fragments"]]
                             for uid in item_ids}
        uid = secrets.token_hex(16)
        with self._db() as db:
            db.execute("INSERT INTO jobs(id,action,dataset,baseRevision,status,owner,updated,args,total) "
                       "VALUES(?,?,?,?,'queued','',?,?,?)",
                       (uid, action, items[0]["dataset"], revision, time.time(), _encode(args), len(items)))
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
        db.execute("UPDATE jobs SET args=json_remove(args,'$.claim') WHERE status='running' "
                   "AND action IN ('enrich','reprocess','import')")

    def status(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self._db() as db:
            return [dict(row) for row in db.execute(
                "SELECT id,action,dataset,status,total,done,message FROM jobs WHERE status<>'draft' "
                "ORDER BY status NOT IN ('queued','running','paused','failed'),updated DESC")]

    def active_ids(self, entries: list[dict] | None = None, policies: dict[str, str] | None = None) -> set[str]:
        """Respect paused, failed and deliberately cancelled model work during automatic discovery."""
        if not self.path.exists():
            return set()
        stamps = {row["id"]: row["stamp"] for row in entries or ()}
        with self._db() as db:
            active = set()
            for uid, stamp, status, policy in db.execute(
                "SELECT json_extract(item,'$.id'),json_extract(item,'$.expectedStamp'),status,"
                "CASE WHEN done=total THEN json_extract(checkpoint,'$.processor') ELSE json_extract(args,'$.policy') END "
                "FROM pieces JOIN jobs ON job=id WHERE action IN ('enrich','reprocess')",
            ):
                if status != "failed" or (stamps.get(uid, stamp) == stamp
                                          and (not policy or not policies or policies.get(uid) == policy)):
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
            elif action == "retry":
                db.execute("UPDATE jobs SET args=json_remove(args,'$.attempt','$.attempts','$.policy','$.retries') "
                           "WHERE id=?", (uid,))
            db.execute("UPDATE jobs SET updated=?,status=?,message='' WHERE id=?", (time.time(), target, uid))
            self._running.pop(uid, None)
            if target == "queued" and row["action"] in _URGENT:
                self._preempt(db)
            self.generation += 1

    def next_job(self, *, urgent_only: bool = False) -> dict | None:
        if not self.path.exists():
            return None
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._sweep(db)
            row = db.execute("SELECT * FROM jobs WHERE status IN ('queued','running') "
                             "AND (NOT ? OR action IN ('withdraw','revoke','reject')) ORDER BY CASE "
                             "WHEN action IN ('withdraw','revoke','reject') THEN 0 "
                             "WHEN action='enrich' THEN 3 "
                             "WHEN action='reprocess' OR json_extract(args,'$.replacement') THEN 2 "
                             "ELSE 1 END, rowid LIMIT 1", (urgent_only,)).fetchone()
            if not row:
                return None
            uid = row["id"]
            items = [json.loads(item[0]) for item in db.execute(
                "SELECT item FROM pieces WHERE job=? AND changed=1 ORDER BY rowid", (uid,))]
            args = json.loads(row["args"])
            token = self._running.setdefault(uid, secrets.token_hex(16))
            if row["status"] == "queued" or args.get("claim") != token:
                # Upgrade a serial cursor in place. A restarted supervisor takes a
                # new lease, preserving all earlier durable work including gaps.
                args["claim"] = token
                args.setdefault("ready", [item["id"] for item in items[:row["done"]]])
                if args.get("attempt"):
                    args["retries"] = {args.pop("attempt"): [args.pop("policy", ""), args.pop("attempts", 0)]}
                db.execute("UPDATE jobs SET status='running',updated=?,args=? WHERE id=?",
                           (time.time(), _encode(args), uid))
            return {**{k: row[k] for k in ("id", "action", "dataset", "baseRevision", "done")},
                    "token": token, "items": items, **args}

    def cancelled(self, job: dict) -> bool:
        return self._running.get(job["id"]) != job["token"]

    def _claim(self, db, job: dict) -> dict | None:
        if self.cancelled(job):
            return None
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT args FROM jobs WHERE id=? AND status='running' AND json_extract(args,'$.claim')=?",
                         (job["id"], job["token"])).fetchone()
        if not row:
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
                expected = {x["name"]: x["digest"] for x in item.get("relatedDigests", ())}
                if {k: _digest(v) for k, v in related.items()} != expected:
                    raise ValueError("导入暂存关联图缺失或已变化")
        else:
            row = knowledge_store.entry(self.repository, item["id"])
            if row["restriction"] or row["stamp"] != item["expectedStamp"]:
                raise catalog.StaleRevision("资料已撤下或变化，请重新选择")
            data, related = knowledge_store.original(self.repository, item["id"], revision=row["revision"])
            if _digest(data) != item["digest"]:
                raise ValueError("原件已变化，请重新选择")
        return {**item, "data": data, "related": related}

    def window(self, job: dict, width: int) -> list[int]:
        """Always take the oldest hole, then nearby costs. Bound original bytes before decoding."""
        first = job["done"]
        if width <= 1 or first + 1 == len(job["items"]):
            return [first]
        items, ready = job["items"], set(job["ready"])
        costs = job.get("costs", {})

        def cost(i):
            item = items[i]
            return costs.get(item["id"], [PurePosixPath(item["name"]).suffix.lower(), 1])

        kind, count = cost(first)
        waiting = [i for i in range(first, len(items)) if items[i]["id"] not in ready]
        waiting.sort(key=lambda i: (cost(i)[0] != kind, abs(cost(i)[1] - count)))
        window = waiting[:width]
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
            try:
                groups = knowledge_store.batches(self.repository, [items[i]["id"] for i in window],
                                                  self.repository.head().revision, max_bytes=budget)
            except catalog.StaleRevision:
                # Revalidate the oldest piece individually, never charge a sibling for a stale source.
                return [first]
            return window[:len(groups[0])]
        return window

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

    def save(self, job: dict, i: int, value: dict, *, complete: str = "") -> None:
        """One transaction binds the checkpoint to its original and advances the visible cursor."""
        checkpoint = _encode(value)
        item = job["items"][i]
        with self._db() as db:
            args = self._claim(db, job)
            if args is None or item["id"] in args["ready"]:
                return
            changed = db.execute("UPDATE pieces SET checkpoint=? WHERE job=? AND name=? AND item=? AND changed=1",
                                 (checkpoint, job["id"], name_key(item["name"]), _encode(item)))
            if not changed.rowcount:
                raise CancelledError
            if complete:
                args["ready"].append(item["id"])
                args.get("retries", {}).pop(item["id"], None)
                self._progress(db, job, args, complete)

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

    def failures(self, job: dict, errors: list[tuple[int, str, str]]) -> int:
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
                if policy:
                    old_policy, count = retries.get(key, ("", 0))
                    count = count + 1 if old_policy == policy else 1
                    retries[key] = [policy, count]
                    if count < 3:
                        delay = max(delay, 2 ** count)
                        continue
                retries.pop(key, None)
                if (item and job["action"] in ("import", "enrich", "reprocess")
                        and len(job["items"]) - len(removed) > 1):
                    self._split(db, job, [item["name"]], replacement=job["action"] == "import" and bool(item["expected"]),
                                error=f"{item['name'][:160]} · {error[:340]}", policy=policy)
                    removed.add(key)
                    args.get("costs", {}).pop(key, None)
                else:
                    args.pop("claim")
                    args["policy"] = policy
                    db.execute("UPDATE jobs SET status='failed',message=?,updated=?,args=? WHERE id=?",
                               (error[:512], time.time(), _encode(args), uid))
                    self._running.pop(uid, None)
                    self.generation += 1
                    return 0
            if removed:
                # A stale index in this wave must never name a different sibling.
                self._running.pop(uid, None)
                args.pop("claim", None)
                self.generation += 1
            self._progress(db, job, args, "模型处理暂未完成，将自动重试" if delay else "已隔离失败条目", removed)
        return delay

    def finish(self, job: dict, error: str = "") -> None:
        uid = job["id"]
        with self._db() as db:
            if self._claim(db, job) is None:
                return
            if not error:
                db.execute("UPDATE jobs SET args='{}' WHERE id=?", (uid,))
                db.execute("DELETE FROM pieces WHERE job=?", (uid,))
            db.execute("UPDATE jobs SET status=?,message=?,updated=?,done=CASE WHEN ? THEN done ELSE total END "
                       "WHERE id=?", ("failed" if error else "completed", error[:512], time.time(), bool(error), uid))
            self._running.pop(uid, None)
            self.generation += 1
