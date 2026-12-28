"""Retry budgets follow official evidence, independently of execution checkpoints."""

from __future__ import annotations

import json
import re
import secrets

from vastarmorai_mcp_materials import database, official_copies

from . import catalog, knowledge_files, reviews_cache
from .summary_policy import MAX_ATTEMPTS, EmptyMaterial


def identities(path, raw, source, links):
    available = official_copies.available(source, links)
    # The copy binding canonicalizes dictionaries. The reader also depends on attachment order.
    binding = official_copies.binding(path, raw, source, available)
    return reviews_cache.key(binding, list(available.items())), binding


def origin(path, raw, source, links):
    return identities(path, raw, source, links)[0]


def layout_key(binding):
    return official_copies.layout_key(binding, knowledge_files.TABLE_READER, knowledge_files._MAX_TEXT)


def failure_stamp(execution, binding, base, source):
    """The worker and stopped import must agree which attempt owns a pause."""
    return reviews_cache.key(execution, binding, base, source.get("reviewedFacts", []), source.get("conflicts", []))


def has_website(db, version):
    """Distinguish a seeded library from one with actual website reads."""
    return bool(db.execute(
        "SELECT 1 FROM documents WHERE version=? AND section!='Knowledge' "
        "AND (json_extract(source,'$.understanding') IS NOT NULL OR "
        "json_extract(source,'$.htmlSha256') IS NOT NULL) LIMIT 1", (version,),
    ).fetchone())


def disposition(source, binding):
    row = source.get("summaryDisposition")
    if (isinstance(row, dict) and row.get("binding") == binding and row.get("state") in ("waiting", "skipped")
            and type(row.get("attempts")) is int and 1 <= row["attempts"] <= MAX_ATTEMPTS
            and isinstance(row.get("location"), str) and isinstance(row.get("id"), str)
            and re.fullmatch("[a-f0-9]{32}", row["id"])):
        return row
    return None


def _create(db):
    db.execute("CREATE TABLE IF NOT EXISTS official_attempts("
               "binding TEXT PRIMARY KEY,base TEXT NOT NULL,id TEXT NOT NULL,state TEXT NOT NULL,"
               "attempts INTEGER NOT NULL,location TEXT NOT NULL) STRICT")


def registered(db):
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='official_attempts'").fetchone():
        return {}
    return {row["binding"]: dict(row) for row in db.execute("SELECT * FROM official_attempts")}


def trials(queue):
    with queue._db() as db:
        return registered(db)


def _current(db, binding):
    row = db.execute("SELECT * FROM official_attempts WHERE binding=?", (binding,)).fetchone()
    return dict(row) if row else None


def _write(db, row):
    db.execute("INSERT OR REPLACE INTO official_attempts VALUES(:binding,:base,:id,:state,:attempts,:location)", row)


def _trial(binding, base=""):
    return dict(binding=binding, base=base, id=secrets.token_hex(16), state="open", attempts=0, location="")


def charge(queue, binding, previous, error, count):
    """Settle a whole round once. A superseded worker cannot charge the administrator's new round."""
    with queue._db() as db:
        db.execute("BEGIN IMMEDIATE")
        _create(db)
        if _current(db, binding) != previous:
            raise catalog.StaleRevision("官网理解轮次已变化")
        row = dict(previous) if previous else _trial(binding)
        if row["state"] != "open" or not 1 <= count <= MAX_ATTEMPTS:
            raise catalog.StaleRevision("官网理解已暂停")
        row["attempts"] += 1
        if isinstance(error, EmptyMaterial):
            row.update(state="skipped", attempts=count, location=(error.skipped or [""])[0])
        elif error.terminal:
            row.update(state="isolated", attempts=count, location=error.location)
        else:
            row.update(location=error.location)
            # While open, the counter identifies completed passes. A newly missing
            # position may still have retries after another one has exhausted its own.
            if count == MAX_ATTEMPTS:
                row.update(state="waiting", attempts=count)
        _write(db, row)
        return row


def outcome(row):
    """Keep the reason across a failed cutover while using the established public waiting state."""
    marker = {k: v for k, v in row.items() if k != "base"}
    if marker["state"] == "isolated":
        marker.update(state="waiting", reason="isolated")
    return marker


_RETIRE = "DELETE FROM official_attempts WHERE binding=? AND id=?"


def retire(queue, path, record, trial):
    """A rollback removed the authorization. Park its holds before any new model call."""
    from . import official_understanding

    identities = record["origin"], record["binding"]
    with queue._db() as db:
        if not db.execute(_RETIRE, (record["origin"], trial["id"])).rowcount:
            raise catalog.StaleRevision("官网理解轮次已变化")
        official_understanding.park_saved(db, path, identities, "", reset=True)


def settle(queue, successful, *, published=()):
    """Only retire the round whose usable copy has actually been activated."""
    if successful or published:
        with queue._db() as db:
            db.execute("BEGIN IMMEDIATE")
            if successful:
                db.executemany(_RETIRE, successful)
            if published:
                db.executemany(
                    "DELETE FROM official_drafts WHERE path=? AND json_valid(data) "
                    "AND json_extract(data,'$._origin')=? AND json_extract(data,'$.executionProcessor')=? "
                    "AND json_extract(data,'$._stamp')=?", published)


def authorized(row, marker, rollback):
    # A rollback to the same evidence must not replay an earlier manual retry.
    return bool(row and marker and row["base"] == reviews_cache.key(marker["id"], rollback))


def _wait_id(revision, row):
    return reviews_cache.key(revision, row["binding"], row["id"])[:32]


def status(scheduler, revision, page=1, size=20):
    if type(page) is not int or page < 1 or type(size) is not int or not 1 <= size <= 100:
        raise ValueError("官网待处理分页无效")
    rollback = scheduler.repository.maintenance("lastRollback").get("epoch", 0)
    current = trials(scheduler.intake)
    items = []
    with catalog._view(scheduler.repository.path, revision=revision) as (db, head, version, eligibility):
        if head.pending is not None:
            raise catalog.StaleRevision("官网资料正在切版")
        rows = db.execute(
            "SELECT path,title,raw,url,source FROM documents WHERE version=? AND restriction='' "
            "AND section<>'Knowledge' AND json_type(source,'$.summaryDisposition')='object' ORDER BY path",
            (version,),
        )
        for path, name, raw, url, encoded in rows:
            source = json.loads(encoded)
            links = database.link_digests(db, version, path)
            if (not official_copies.eligible(url, source) or eligibility.get(path) != "verified"
                    and not official_copies.reviewable(official_copies.page(raw)[0], source, links)):
                continue
            binding = origin(path, raw, source, links)
            marker = disposition(source, binding)
            if marker and not authorized(current.get(binding), marker, rollback):
                items.append(dict(path=path, name=name, location=marker["location"], attempts=marker["attempts"],
                                  id=_wait_id(revision, marker), skipped=marker["state"] == "skipped"))
                if marker.get("reason") == "isolated":
                    items[-1]["reason"] = "isolated"
    items.sort(key=lambda item: item["skipped"])
    return dict(count=sum(not item["skipped"] for item in items), total=len(items), page=page, pageSize=size,
                items=items[(page - 1) * size:page * size])


def retry(scheduler, revision, path, wait_id):
    from . import official_store, official_understanding

    if not scheduler.vision or not scheduler.intake:
        raise RuntimeError("未启用资料处理服务")
    if not isinstance(path, str) or not isinstance(wait_id, str) or not path or not wait_id:
        raise ValueError("官网待处理条目无效")
    queue = scheduler.intake
    with scheduler.knowledge_work(publish=True):
        record = official_store.read(scheduler.repository, path, revision)
        binding = record["origin"]
        marker = disposition(record["source"], binding)
        if not marker or wait_id != _wait_id(revision, marker):
            raise catalog.StaleRevision("官网待处理资料已变化")
        rollback = scheduler.repository.maintenance("lastRollback").get("epoch", 0)
        with queue._db() as db:
            db.execute("BEGIN IMMEDIATE")
            _create(db)
            if authorized(_current(db, binding), marker, rollback):
                raise catalog.StaleRevision("该轮官网理解已重新启动")
            base = reviews_cache.key(marker["id"], rollback)
            _write(db, _trial(binding, base))
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name='official_drafts'").fetchone():
                official_understanding.park_saved(db, path, (binding, record["binding"]), base, reset=True)
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name='official_failures'").fetchone():
                db.execute("DELETE FROM official_failures WHERE path=?", (path,))
        if not scheduler.vision.backfill.is_set():
            queue.official_retry_only = True
        scheduler.vision.backfill.set()
    return {"ok": True}
