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


def failure_rows(db, *, initialize=False):
    """The first read can fail before there is any draft naming the execution."""
    if initialize:
        db.execute("CREATE TABLE IF NOT EXISTS official_failures("
                   "path TEXT PRIMARY KEY,stamp TEXT NOT NULL,attempts INTEGER NOT NULL,execution TEXT NOT NULL) STRICT")
    return db.execute("SELECT path,stamp,attempts,execution FROM official_failures")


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
    if not queue.path.exists():
        return {}
    with queue._db() as db:
        return registered(db)


def recover_trials(queue) -> dict:
    """Return only rounds still open after checking both stores, even when the queue is missing."""
    current = trials(queue)
    recover(queue, current)
    return current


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
        if previous and previous["base"] and binding in _publishing(db):
            raise catalog.StaleRevision("官网发布回执待核实，请保留原库")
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


def _copy_digest(db, path, version, draft, confirmed):
    """Check the exact staged edition, never a similar copy in the serving snapshot."""
    row = db.execute(
        "SELECT d.raw,d.source FROM documents d JOIN versions v ON d.version=v.id "
        "WHERE v.id=? AND v.confirmed=? AND d.path=? AND d.section<>'Knowledge'",
        (version, confirmed, path),
    ).fetchone()
    if not row:
        return None
    raw, encoded = row
    source = json.loads(encoded)
    links = database.link_digests(db, version, path)
    if identities(path, raw, source, links) != (draft.get("_origin"), draft.get("binding")):
        return None
    copy = official_copies.current(path, raw, source, links, private=True)
    if not copy or copy.get("executionProcessor") != draft.get("executionProcessor"):
        return None
    return reviews_cache.key(copy)


def _receipt(uid, path, draft, trial, version, digest, confirmed):
    proof = reviews_cache.key(uid, path, trial["id"], version, digest, confirmed, draft)
    return dict(version=version, copy=digest, confirmed=confirmed, proof=proof)


def remember(queue, retries, version, confirmed):
    """Bind the open retry to the candidate, then record activation before retention can prune it."""
    from . import official_understanding as worker

    updates, proofs = [], set()
    with queue._db() as db, database.reader(queue.repository.path) as library:
        head = database.read_head(library)
        if head.uuid != queue.uid or (head.active if confirmed else head.pending) != version:
            raise catalog.StaleRevision("官网候选版本已变化")
        for path, (trial, execution, stamp) in retries.items():
            row = db.execute("SELECT CAST(data AS BLOB) FROM official_drafts WHERE path=?", (path,)).fetchone()
            draft = worker._restore(row[0]) if row else {}
            if (draft.get("_origin") != trial["binding"] or draft.get("_round") != trial["base"]
                    or draft.get("executionProcessor") != execution or draft.get("_stamp") != stamp
                    or _current(db, trial["binding"]) != trial):
                raise catalog.StaleRevision("官网理解轮次已变化")
            previous = draft.pop("_cutover", None)
            if not confirmed and previous is not None:
                raise catalog.StaleRevision("官网发布回执待核实，请保留原库")
            digest = _copy_digest(library, path, version, draft, confirmed)
            if not digest or confirmed and previous != _receipt(queue.uid, path, draft, trial, version, digest, False):
                raise catalog.StaleRevision("官网理解副本已变化")
            receipt = _receipt(queue.uid, path, draft, trial, version, digest, confirmed)
            draft["_cutover"] = receipt
            proofs.add(receipt["proof"])
            updates.append((path, trial, row[0], worker._checkpoint(draft)))
    # Never hold a queue writer across the library write. The candidate is still
    # unconfirmed, and publication cannot start until both preparations commit.
    if not confirmed:
        queue.repository.reserve_website(queue.uid, version, proofs)
    with queue._db() as db:
        db.execute("BEGIN IMMEDIATE")
        for path, trial, original, replacement in updates:
            if _current(db, trial["binding"]) != trial or not db.execute(
                    "UPDATE official_drafts SET data=? WHERE path=? AND CAST(data AS BLOB)=?",
                    (replacement, path, original)).rowcount:
                raise catalog.StaleRevision("官网理解轮次已变化")


_CUTOVER = """instr(data, '"_cutover"')>0 AND json_valid(data) AND json_type(data,'$._cutover') IS NOT NULL"""


def cutovers(db):
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='official_drafts'").fetchone():
        return {}
    return dict(db.execute(f"SELECT path,CAST(data AS BLOB) FROM official_drafts WHERE {_CUTOVER}"))


def _publishing(db):
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='official_drafts'").fetchone():
        return set()
    return {origin for origin, in db.execute(
        f"SELECT json_extract(data,'$._origin') FROM official_drafts WHERE {_CUTOVER}")}


def require_writable(db, path):
    if db.execute(f"SELECT 1 FROM official_drafts WHERE path=? AND {_CUTOVER}", (path,)).fetchone():
        raise catalog.StaleRevision("官网发布回执待核实，请保留原库")


def resolution(library, uid, path, draft, trial, proofs):
    """The private proof binds this attempt. Only the activation transaction can promote its reservation."""
    head = database.read_head(library)
    receipt = draft.pop("_cutover", None)
    if (head.uuid != uid or not isinstance(receipt, dict) or not trial or not trial["base"]
            or trial["state"] != "open" or draft.get("_origin") != trial["binding"]
            or draft.get("_round") != trial["base"]):
        return "unknown", None
    version, digest, confirmed = receipt.get("version"), receipt.get("copy"), receipt.get("confirmed")
    if (type(version) is not int or version <= 0 or not digest or type(confirmed) is not bool
            or receipt != _receipt(uid, path, draft, trial, version, digest, confirmed)):
        return "unknown", None
    key = _receipt(uid, path, draft, trial, version, digest, False)["proof"]
    saved = proofs.get(key)
    row = library.execute("SELECT confirmed FROM versions WHERE id=?", (version,)).fetchone()
    if saved == version:
        if row and _copy_digest(library, path, version, draft, True) != digest:
            return "unknown", None
        return "activated", key
    if saved == -version and not confirmed:
        if not row and head.pending != version:
            return "discarded", key
        if row and not row[0] and head.pending == version:
            return "pending", key
    return "unknown", None


def settled(db, uid, current):
    """An acknowledgement outlives the queue commit until the library has removed this exact proof."""
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='official_settled'").fetchone():
        return {}
    result = {}
    for key, version, origin, attempt, stamp in db.execute(
            "SELECT proof,version,binding,id,stamp FROM official_settled"):
        if (not re.fullmatch("[0-9a-f]{64}", key) or version <= 0
                or current.get(origin, {}).get("id") == attempt
                or stamp != reviews_cache.key(uid, key, version, origin, attempt)):
            raise ValueError("官网结清回执摘要不匹配")
        result[key] = version
    return result


def _acknowledge(db, uid, key, version, trial):
    db.execute("CREATE TABLE IF NOT EXISTS official_settled("
               "proof TEXT PRIMARY KEY,version INTEGER NOT NULL,binding TEXT NOT NULL,"
               "id TEXT NOT NULL,stamp TEXT NOT NULL) STRICT")
    values = (key, version, trial["binding"], trial["id"])
    db.execute("INSERT INTO official_settled VALUES(?,?,?,?,?)", (*values, reviews_cache.key(uid, *values)))


def _forget(queue, acknowledgements):
    from . import repository

    with queue._db() as db, database.reader(queue.repository.path) as library:
        db.execute("BEGIN IMMEDIATE")
        if database.read_head(library).uuid != queue.uid:
            raise catalog.StaleRevision("官网资料库已变化")
        proofs = repository.website_receipts(library)
        if not proofs:
            # Empty receipt maps need the same integrity check before dropping the last private evidence.
            repository.knowledge_state(library)
        current = settled(db, queue.uid, registered(db))
        db.executemany("DELETE FROM official_settled WHERE proof=? AND version=?", (
            (key, value) for key, value in acknowledgements.items() if key not in proofs and current.get(key) == value))


def recover(queue, trials):
    """Reconcile exact local activation receipts without trusting the currently served edition."""
    from . import official_understanding as worker, repository

    if not queue.path.exists():
        # Opening Intake here would manufacture an empty replacement queue.
        with database.reader(queue.repository.path) as library:
            if database.read_head(library).uuid != queue.uid or repository.website_receipts(library):
                raise catalog.StaleRevision("官网发布回执待核实，请保留原库")
        return
    retired, release = [], {}
    with queue._db() as db, database.reader(queue.repository.path) as library:
        db.execute("BEGIN IMMEDIATE")
        head = database.read_head(library)
        if head.uuid != queue.uid:
            raise catalog.StaleRevision("官网资料库已变化")
        proofs = repository.website_receipts(library)
        current = registered(db)
        acknowledgements = settled(db, queue.uid, current)
        if not proofs and not trials and not acknowledgements:
            return
        for key, version in acknowledgements.items():
            if key in proofs:
                if proofs[key] != version:
                    raise catalog.StaleRevision("官网结清回执与发布记录不匹配")
                release[key] = version
        unmatched = {key for key, value in proofs.items() if value > 0} - acknowledgements.keys()
        orphaned = {key: value for key, value in proofs.items() if value < 0}
        unprotected = {key for key, row in current.items() if row["base"] and row["state"] == "open"}
        unknown = 0
        for path, data in cutovers(db).items():
            draft = worker._restore(data)
            origin = draft.get("_origin")
            trial = current.get(origin) if isinstance(origin, str) else None
            result, key = resolution(library, queue.uid, path, draft, trial, proofs)
            if trial:
                unprotected.discard(origin)
            if result == "unknown":
                unknown += 1
                continue
            unmatched.discard(key)
            orphaned.pop(key, None)
            if trial != trials.get(origin):
                continue
            if result == "activated":
                _acknowledge(db, queue.uid, key, proofs[key], trial)
                acknowledgements[key] = release[key] = proofs[key]
                db.execute(_RETIRE, (origin, trial["id"]))
                db.execute("DELETE FROM official_drafts WHERE path=?", (path,))
                retired.append(origin)
            elif result == "discarded":
                db.execute("UPDATE official_drafts SET data=? WHERE path=?", (worker._checkpoint(draft), path))
                release[key] = proofs[key]
        # A conflicting checkpoint still fences its path. A missing one cannot stop
        # ordinary backfill or a rollback from retiring the open authorization.
        if unmatched and (unprotected or len(unmatched) > unknown):
            raise catalog.StaleRevision("官网发布回执待核实，请保留原库")
        if not unknown:
            # A crash can precede the private write. Only a discarded reservation
            # without a surviving checkpoint can be released in that case.
            for key, value in orphaned.items():
                if (-value != head.pending and not library.execute(
                        "SELECT 1 FROM versions WHERE id=?", (-value,)).fetchone()):
                    release[key] = value
    for origin in retired:
        del trials[origin]
    if release:
        queue.repository.clear_website(queue.uid, release)
    if acknowledgements:
        _forget(queue, acknowledgements)


def retire(queue, path, record, trial):
    """A rollback removed the authorization. Park its holds before any new model call."""
    from . import official_understanding

    identities = record["origin"], record["binding"]
    with queue._db() as db:
        if not db.execute(_RETIRE, (record["origin"], trial["id"])).rowcount:
            raise catalog.StaleRevision("官网理解轮次已变化")
        official_understanding.park_saved(db, path, identities, "", reset=True)


def park_owned(db, path, identities, trial, *, reset=False):
    """A late result must not compact another source or a newly authorized round."""
    from . import official_understanding

    origin, binding = identities
    base = trial["base"] if trial else ""
    row = db.execute("SELECT CAST(data AS BLOB) FROM official_drafts WHERE path=?", (path,)).fetchone()
    if not row:
        return
    draft = official_understanding._restore(row[0])
    if (draft.get("_origin"), draft.get("binding"), draft.get("_round")) != (origin, binding, base):
        return
    exists = db.execute("SELECT 1 FROM sqlite_schema WHERE name='official_attempts'").fetchone()
    if (_current(db, origin) if exists else None) == trial:
        official_understanding.park_saved(db, path, identities, base, reset=reset)


def settle(queue, successful, *, published=(), paused=()):
    """Only retire the round whose usable copy has actually been activated."""
    if successful or published or paused:
        if successful:
            requested = set(successful)
            recover(queue, {key: trial for key, trial in trials(queue).items() if (key, trial["id"]) in requested})
        with queue._db() as db:
            db.execute("BEGIN IMMEDIATE")
            if successful:
                publishing = _publishing(db)
                db.executemany(_RETIRE + " AND base=''", (item for item in successful if item[0] not in publishing))
            for path, identities, trial in paused:
                park_owned(db, path, identities, trial)
            if published:
                # The same processor and review stamp can recur after rollback. A newer
                # authorization now owns its checkpoint even if the old copy was accepted.
                if db.execute("SELECT 1 FROM sqlite_schema WHERE name='official_attempts'").fetchone():
                    published = [row for row in published if not _current(db, row[1])]
                db.executemany(
                    "DELETE FROM official_drafts WHERE path=? AND json_valid(data) "
                    "AND json_type(data,'$._cutover') IS NULL "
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
        recover_trials(queue)
        rollback = scheduler.repository.maintenance("lastRollback").get("epoch", 0)
        with queue._db() as db:
            db.execute("BEGIN IMMEDIATE")
            _create(db)
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name='official_drafts'").fetchone():
                require_writable(db, path)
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
