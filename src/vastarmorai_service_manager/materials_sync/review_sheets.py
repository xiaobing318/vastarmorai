"""Bound, paginated administrator views of one document and its evidence."""

from __future__ import annotations

from hashlib import sha256
import json
import re
from threading import BoundedSemaphore

from . import catalog, review_manual, review_official

_SOURCES = {"manual": review_manual, "official": review_official}
_VIEW = re.compile(r"(manual|official)-[0-9a-f]{64}")
_PREVIEWS = BoundedSemaphore(2)
_STALE = "资料、证据或审核策略已变化，请重新核对"


def digest(value) -> str:
    body = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return sha256(body.encode()).hexdigest()


def origin(sheet: str) -> str:
    if not isinstance(sheet, str) or not (match := _VIEW.fullmatch(sheet)):
        raise ValueError("审核单标识无效")
    return match[1]


def processor(sheet):
    return _SOURCES[origin(sheet)]


def policy(vision) -> str:
    if vision is None:
        return ""
    return digest([vision.identities.copy(), dict(vision.execution or {}), dict(vision._stage_epoch)])


def _head(repository, version, revision):
    head = repository.head()
    if head.active != version or head.revision != revision or head.pending is not None:
        raise catalog.StaleRevision(_STALE)
    return head


def _target(origin, document):
    return f"{origin}-{digest(document)}"


def _public(row):
    state = row.get("state", row["status"])
    if state == "blocked":
        state = "restricted"
    choices = list(row["choices"])
    if state == "restricted":
        choices = ["guide"] if "guide" in choices and (row.get("proof") or {}).get("decision") != "conflict" else []
    result = {key: row[key] for key in ("itemId", "text", "location", "sourceLocation", "basis",
                                        "scope", "condition", "reason") if row.get(key) is not None}
    original = {key: value for key, value in row.get("original", {}).items()
                if key in ("text", "visual", "sha256", "name", "records")}
    index = row.get("previewIndex")
    if type(index) is int and index >= 0 and original.get("visual"):
        original["preview"] = True
    result.update(state=state, choices=choices, original=original)
    return result


def _summary(channel, sheet, row):
    key = "entryId" if channel == "manual" else "path"
    return {"origin": channel, "sheetId": sheet, key: row["document"],
            "title": row.get("title") or row["document"],
            "counts": dict(pending=0, automatic=0, restricted=0)}


def _window(rows, page, page_size):
    if type(page) is not int or type(page_size) is not int or page < 1 or not 1 <= page_size <= 50:
        raise ValueError("审核分页无效")
    start = (page - 1) * page_size
    return dict(total=len(rows), items=rows[start:start + page_size])


def listing(repository, channel, version, revision, state="pending", page=1, page_size=20):
    if channel not in _SOURCES or state not in ("pending", "restricted", "all"):
        raise ValueError("审核范围无效")
    head = _head(repository, version, revision)
    grouped = {}
    for row in _SOURCES[channel].rows(repository):
        key = _target(channel, row["document"])
        if key not in grouped:
            grouped[key] = _summary(channel, key, row)
        counts = grouped[key]["counts"]
        status = row.get("state", row["status"])
        if status in counts or status == "blocked":
            counts["restricted" if status == "blocked" else status] += 1
    _head(repository, version, revision)
    rows = [r for r in grouped.values() if state == "all" or r["counts"][state]]
    rows.sort(key=lambda r: (-r["counts"]["pending"], r["title"], r["sheetId"]))
    return dict(version=version, revision=revision, epoch=head.epoch, **_window(rows, page, page_size))


def _document(scheduler, sheet, version, revision):
    repository, channel = scheduler.repository, origin(sheet)
    head = _head(repository, version, revision)
    model, config = repository.vision_model, policy(scheduler.vision)
    rows = {}
    summary = None
    for row in _SOURCES[channel].rows(repository):
        if _target(channel, row["document"]) != sheet:
            continue
        key = row["itemId"]
        if key in rows:
            raise ValueError("审核证据标识重复")
        if not summary:
            summary = _summary(channel, sheet, row)
        public = _public(row)
        if public["state"] in summary["counts"]:
            summary["counts"][public["state"]] += 1
        rows[key] = (public, row.get("previewIndex"))
    _head(repository, version, revision)
    if not summary or model != repository.vision_model or config != policy(scheduler.vision):
        raise catalog.StaleRevision(_STALE)
    stamp = digest([head.uuid, revision, head.epoch, model, config, summary, list(rows.values())])
    return {**summary, "version": version, "revision": revision, "epoch": head.epoch, "snapshot": stamp}, rows


def detail(scheduler, sheet, version, revision, page=1, page_size=20):
    summary, rows = _document(scheduler, sheet, version, revision)
    return {**summary, **_window([row for row, _ in rows.values()], page, page_size)}


def checked(scheduler, sheet, version, revision, epoch, snapshot):
    summary, rows = _document(scheduler, sheet, version, revision)
    if summary["snapshot"] != snapshot or summary["epoch"] != epoch:
        raise catalog.StaleRevision(_STALE)
    return summary, rows


def preview(scheduler, sheet, version, revision, epoch, snapshot, item):
    if not _PREVIEWS.acquire(blocking=False):
        raise RuntimeError("原件预览繁忙")
    try:
        summary, rows = checked(scheduler, sheet, version, revision, epoch, snapshot)
        if item not in rows or not rows[item][0]["original"].get("preview"):
            raise ValueError("该位置不能预览")
        owner = summary.get("entryId") or summary["path"]
        data = processor(sheet).preview(scheduler.repository, revision, owner, rows[item][1])
        _head(scheduler.repository, version, revision)
        return data
    finally:
        _PREVIEWS.release()
