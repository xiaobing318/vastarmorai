"""Persist a pass cursor for a bound source and the actual attempts for its unresolved position."""

from __future__ import annotations

import json
import secrets

from ..admin_auth import AdminError
from . import catalog, knowledge_store
from .schema import encode, fingerprint
from .summary_policy import MAX_ATTEMPTS, MissingSummary


def _binding(item):
    # Includes the expected publication stamp, ordered attachments and original digest.
    return fingerprint(encode(item).encode())


def attempt(args, item):
    previous = args.get("missing", {}).get(item["id"])
    if previous is None:
        return 1
    # Earlier jobs used the same field for the whole pass and its first gap.
    cursor = previous.get("round", previous["attempts"])
    if (previous["binding"] != _binding(item) or type(cursor) is not int or cursor < 1
            or not 0 < previous["attempts"] < MAX_ATTEMPTS):
        raise catalog.StaleRevision("待理解资料或处理轮次已变化")
    return cursor + 1


def record(args, item, error: MissingSummary) -> int:
    """Return the gap's backoff exponent, or zero when this original must wait."""
    cursor = attempt(args, item)
    count = error.attempts
    if type(count) is not int or not 1 <= count <= MAX_ATTEMPTS:
        raise catalog.StaleRevision("待理解位置尝试次数无效")
    saved = {"attempts": count, "binding": _binding(item)}
    args.setdefault("missing", {})[item["id"]] = saved
    if count < MAX_ATTEMPTS and not error.terminal:
        saved["round"] = cursor
        return count
    name = item["name"]
    if name.startswith("https://"):
        name = name.partition("?")[0].partition("#")[0]
    wait = {"id": secrets.token_hex(16), "entryId": item["id"], "digest": item["digest"],
            "name": name, "location": error.location[:512], "attempts": count}
    if item.get("relatedDigests"):
        wait["web"] = True
    if error.terminal:
        wait["reason"] = "isolated"
    args["summaryWait"] = wait
    return 0


def check_duplicate(db, items):
    """An existing reading owns this original's retry budget until it settles."""
    targets = {i["id"]: i for i in items if i.get("expectedStamp")}
    if not targets:
        return
    ids = encode(list(targets))
    # A pending activation can already expose its original, before settlement
    # enqueues the reading in the same batch.
    if db.execute("SELECT 1 FROM batch_intents JOIN batch_manifest USING(batch) "
                  "WHERE entry IN (SELECT value FROM json_each(?)) LIMIT 1", (ids,)).fetchone():
        raise AdminError(409, "materials_busy", "资料正在发布，请稍后重试")
    for raw, waiting in db.execute(
        "SELECT item,json_extract(args,'$.summaryWait.id') FROM jobs JOIN pieces ON job=id "
        "WHERE action IN ('enrich','reprocess','import') AND changed=1 "
        "AND (status IN ('queued','running','paused') "
        "OR (status='failed' AND json_extract(args,'$.summaryWait.id') IS NOT NULL)) "
        "AND json_extract(item,'$.id') IN (SELECT value FROM json_each(?))", (ids,)
    ):
        old = json.loads(raw)
        item = targets.get(old["id"])
        if (item and old["digest"] == item["digest"] and old["expectedStamp"] == item["expectedStamp"]
                and old.get("relatedDigests", []) == item.get("relatedDigests", [])):
            if waiting:
                raise AdminError(409, "summary_wait", "资料正在等待人工核查，请在原任务上重试")
            raise AdminError(409, "materials_busy", "相同原件正在处理，请查看原任务")


def _waiting(db, uid, wait_id):
    rows = db.execute(
        "SELECT action,item,args FROM jobs JOIN pieces ON job=id WHERE id=? AND status='failed' "
        "AND changed=1 AND json_extract(args,'$.summaryWait.id')=? AND json_extract(args,'$.claim') IS NULL"
        " AND NOT EXISTS (SELECT 1 FROM batch_jobs bj JOIN batches b ON b.id=bj.batch "
        "WHERE bj.job=jobs.id AND b.status!='open') LIMIT 2",
        (uid, wait_id)).fetchall()
    if len(rows) != 1:
        raise catalog.StaleRevision("待理解任务已变化，请刷新后重试")
    row, = rows
    item, args = json.loads(row["item"]), json.loads(row["args"])
    wait = args["summaryWait"]
    count = wait["attempts"]
    if (item["id"] != wait["entryId"] or item["digest"] != wait["digest"]
            or type(count) is not int or not 1 <= count <= MAX_ATTEMPTS
            or count != MAX_ATTEMPTS and wait.get("reason") != "isolated"
            or args["missing"].get(item["id"]) != {"binding": _binding(item), "attempts": count}):
        raise catalog.StaleRevision("待理解资料已变化")
    return row["action"], item


def _illustrations(data, related, item, scope, selected):
    from .assets import _mime
    from .knowledge_files import html_image_sources

    # Fetch order prioritizes required images. The reader numbers unique sources in DOM order.
    actual = [{"name": src, "digest": fingerprint(blob)} for src, blob in related.items()]
    if actual != item["relatedDigests"]:
        raise catalog.StaleRevision("待理解插图已变化")
    sources = [src for src in html_image_sources(data) if src in related] if related else []
    if len(sources) != len(related):
        raise catalog.StaleRevision("待理解插图与原件不匹配")
    items = []
    binding = _binding(item)
    for position, src in enumerate(sources, 1):
        token = fingerprint(encode([*scope, binding, position, src]).encode())[:32]
        if selected == token:
            blob = related[src]
            return "image." + _mime("", blob).split("/")[1], blob
        items.append({"position": position, "attachment": token})
    if selected is not None:
        raise catalog.StaleRevision("待理解插图已变化")
    return {"items": items}


def original(queue, uid, wait_id, revision, check_only, *, attachment=None, listing=False):
    if not wait_id or not revision:
        raise catalog.StaleRevision("请选择待理解任务")
    with queue._db() as db:
        action, item = _waiting(db, uid, wait_id)
    if knowledge_store.rebase(queue.repository, item, replacement=action == "import") != revision:
        raise catalog.StaleRevision("资料版本已变化")
    if check_only and attachment is None:
        return
    if action == "import":
        data, related = queue.staged(uid, item)
    else:
        data, related = knowledge_store.original(queue.repository, item["id"], revision=revision)
    if fingerprint(data) != item["digest"]:
        raise ValueError("待理解原件摘要不匹配")
    result = item["name"], data
    if listing or attachment is not None:
        bound = item
        if action != "import":
            published = knowledge_store.entry(queue.repository, item["id"], revision=revision)
            bound = {**item, "relatedDigests": published["relatedDigests"]}
        result = _illustrations(data, related, bound, (queue.uid, uid, wait_id, revision), attachment)
    with queue._db() as db:
        if _waiting(db, uid, wait_id) != (action, item):
            raise catalog.StaleRevision("待理解资料已变化")
    catalog.ensure(queue.repository.path, revision=revision)
    return None if check_only else result
