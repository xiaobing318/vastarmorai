"""Review scoped original evidence and publish one ordinary materials candidate per batch."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import CancelledError
from datetime import datetime
import json
import logging
import re
import sqlite3
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from vastarmorai_mcp_materials import database, official_copies
from vastarmorai_mcp_materials.materials import parse_document

from . import catalog, reviews_cache as cache, xlsx
from .verification import Rendered

if TYPE_CHECKING:
    from .repository import Repository


_ACTIONS = {"approve": ("pending", "approved"), "reject": ("pending", "rejected"), "revoke": ("approved", "revoked")}
_IMAGE_ONLY = "原件尚未完成正文核验，仅提供来源。"


def _append(base: Rendered, source: dict, records: list[dict]) -> Rendered:
    """Render only the fact itself with its scope and a traceable source."""
    if records:
        source["reviewedFacts"] = records
    approved = [row for row in records if row["status"] == "approved"]
    metadata = base.metadata.copy()
    product = metadata.get("page_type") == "product_detail"
    if product:
        invalid = _labels(source.get("retiredFields", ()), [r for r in records if r["status"] == "revoked"])
        if invalid:
            metadata["revoked_fields"] = invalid
        else:
            metadata.pop("revoked_fields", None)
    if not approved:
        return base if metadata == base.metadata else _rendered(metadata, base.body)
    if product:
        metadata["reviewed_fields"] = [
            json.dumps({**_scope(row), "text": row["text"]}, ensure_ascii=False)
            for row in approved
        ]
    if base.restricted:
        if not source.get("reviewableManual"):
            raise ValueError("受限资料不可通过原件审核解除限制")
        fields = ("source_status", "transcription_status", "coverage_notes", "verified_at")
        source["reviewBase"] = {key: metadata[key] for key in fields}
        metadata.update(source_status="body_verified", transcription_status="verified",
                        coverage_notes="仅核验下列原件摘录，未核验的部分不可引用。",
                        verified_at=max(row["date"] for row in approved))
    body = base.body + _section(approved)
    return _rendered(metadata, body)


def _scope(row: dict) -> dict:
    return {key: row[key] for key in ("scope", "condition") if row.get(key)}


def _labels(previous, rows: list[dict]) -> list[str]:
    labels = dict.fromkeys(previous)
    for row in rows:
        match = re.match(r"([^：:|\n]{1,40})[：:]", row["text"])
        if match:
            labels[json.dumps({**_scope(row), "label": match[1].strip()}, ensure_ascii=False)] = None
    return list(labels)


def _section(records: list[dict]) -> str:
    rows = []
    for row in records:
        if row["status"] != "approved":
            continue
        condition = f"适用条件【{row['condition']}】 " if row.get("condition") else ""
        rows.append(f"- {row['scope']}（{row['locator']}，{row['date']} 核验） "
                    f"{condition}{row['text']} [官网原件]({row['url']})")
    return "\n\n## 官网原件核验摘录\n\n" + "\n".join(rows) if rows else ""


def _rendered(metadata: dict, body: str) -> Rendered:
    header = "\n".join(f"{name} = {json.dumps(value, ensure_ascii=False, default=str)}"
                       for name, value in metadata.items())
    raw = f"+++\n{header}\n+++\n\n{body}\n"
    return Rendered(raw, body, metadata["source_status"] != "body_verified", metadata)


def _base(doc, source: dict, records: list[dict]) -> Rendered:
    suffix = _section(records)
    if not doc.body.endswith(suffix):
        raise ValueError("已发布的核验摘录与来源记录不一致")
    metadata = {**doc.metadata, **source.pop("reviewBase", {})}
    metadata.pop("reviewed_fields", None)
    return _rendered(metadata, doc.body.removesuffix(suffix))


def prune_understanding(path: str, raw: str, source: dict, links: dict[str, str]) -> str:
    """Remove stale approved excerpts even on an attachment-only or model-only update."""
    records = source.get("reviewedFacts", ())
    if not any(row["method"] == "understanding" for row in records):
        return raw
    doc = parse_document(path, raw)
    valid = {row["id"] for row in cache.understanding_rows(path, doc.title, raw, source, links)
             if not row.get("error")}
    removed = [row for row in records if row["method"] == "understanding" and row["id"] not in valid]
    if not removed:
        return raw
    base = _base(doc, source, source.pop("reviewedFacts"))
    if doc.metadata.get("page_type") == "product_detail":
        source["retiredFields"] = _labels(source.get("retiredFields", ()), removed)
    return _append(base, source, [row for row in records if row not in removed]).raw


def merge(repository: Repository, path: str, rendered: Rendered, prior: dict, source: dict,
          available: dict[str, dict], *, check: bool = False) -> Rendered:
    """Carry a confirmed fact across recrawls only under the original binding."""
    if rendered.restricted:
        if not ((rendered.metadata.get("page_type") in ("user_manual", "news_article") and
                 rendered.metadata.get("coverage_notes") == _IMAGE_ONLY)
                or ((source.get("identityKey") or "").startswith("wechat:") and source.get("reviewableManual"))):
            return rendered
        source["reviewableManual"] = True
    originals = {item["input"]: item for item in cache.inputs(path, rendered.metadata["title"], source, available)}
    if prior.get("understanding"):
        links = {url: info["sha256"] for url, info in available.items()}
        proposal = {**source, "understanding": prior["understanding"]}
        # A PDF-only manual is source-only again until its unchanged approved excerpts are restored.
        if current := official_copies.current(path, rendered.raw, proposal, links, private=rendered.restricted):
            source["understanding"] = current
            for row in cache.understanding_rows(path, rendered.metadata["title"], rendered.raw, source, links):
                if not row.get("error"):
                    originals[row["input"]] = row
    if not check:
        tables = [item for item in originals.values() if item["method"] == "xlsx"]
        cache.prepare_tables(repository.path, tables, source.get("facts", {}))
    if prior.get("identityKey") == source.get("identityKey") and rendered.metadata.get("page_type") == "product_detail":
        removed = [row for row in prior.get("reviewedFacts", ()) if row["input"] not in originals]
        if names := _labels(prior.get("retiredFields", ()), removed):
            source["retiredFields"] = names
    if not prior.get("reviewedFacts"):
        return _append(rendered, source, [])
    revoked = repository.maintenance("revokedReviews")
    records = []
    for row in prior["reviewedFacts"]:
        if row["input"] in originals:
            records.append({**row, "status": "revoked"} if row["claim"] in revoked else row)
    return _append(rendered, source, records)


def stats(db: sqlite3.Connection) -> dict:
    head = database.read_head(db)
    with cache.lock:
        slot = cache.local(db, head)
        queue = cache.collect(db, head, slot, slot.data.get("model", ""))
        counts = queue.counts
        waiting = len(queue.images) - queue.cursor
        return {**{status: counts[status] for status in ("pending", "approved", "rejected", "revoked")},
                "queued": waiting, "done": queue.total - waiting, "total": queue.total,
                "failed": counts["failed"] + int(bool(slot.data.get("error")))}


def listing(repository: Repository) -> dict:
    with cache.reading(repository.path) as (db, head):
        queue = cache.collect(db, head, cache.local(db, head), repository.vision_model)
        private = {"model", "input", "claim", "owner"}
        items = [{k: v for k, v in row.items() if k not in private} for row in queue.items.values()]
        if not repository.vision_model:
            for row in items:
                if row["status"] == "pending" and row["method"] == "vision":
                    row.setdefault("error", "请等待本机视觉模型就绪后核验。")
        return {"version": head.active, "revision": head.revision, "items": items}


def next_image(repository: Repository, model: str) -> dict | None:
    """Return one immutable raster to the visual worker, releasing the DB before inference."""
    if not model or model != repository.vision_model:
        return None
    with database.reader(repository.path) as db:
        head = database.read_head(db)
        if head.pending is not None:
            return None
        with cache.lock:
            slot = cache.local(db, head)
            if slot.data.get("error"):
                raise ValueError(slot.data["error"])
            queue = cache.collect(db, head, slot, model)
            item = queue.peek()
            if not item:
                slot.flush()
                return None
            done = queue.total - len(queue.images) + queue.cursor
        return {**item, "id": cache.key(item["input"], model), "version": head.active, "revision": head.revision,
                "data": cache.original(db, item["sha256"]), "done": done, "total": queue.total}


def submit_image(repository: Repository, item: dict, model: str, text: str, *, error: str = "") -> None:
    """Drop stale results if the model, epoch, original or active edition changed during inference."""
    if not model or model != repository.vision_model:
        return
    with cache.reading(repository.path) as (db, head):
        if head.pending is not None or head.revision != item["revision"]:
            return
        slot = cache.local(db, head)
        queue = cache.collect(db, head, slot, model)
        current = queue.peek()
        if not current or item["id"] != cache.key(current["input"], model) or item["version"] != head.active:
            return
        if len(text) > 4096 or any(ord(c) < 32 and c not in "\t\n\r" for c in text):
            error = "识别内容过长或包含控制字符，需人工核验原件。"
        cache.complete(db, slot, queue, {**current, "id": item["id"], "version": head.active}, text, error)


def flush(repository: Repository) -> None:
    """At most one partial batch of unapproved work is repeated after a hard interruption."""
    try:
        with cache.reading(repository.path) as (db, head):
            cache.local(db, head).flush()
    except (ValueError, OSError, sqlite3.Error):
        logging.getLogger(__name__).warning("本地识别缓存未能保存，后续将重新识别未核准的原件")


def automatic(repository: Repository) -> dict | None:
    if not repository.vision_model:
        return None
    view = listing(repository)
    ids = [row["id"] for row in view["items"] if row["status"] == "pending" and row.get("matched")
           and not row.get("error")]
    if ids:
        return {"version": view["version"], "revision": view["revision"], "ids": ids[:50], "action": "approve"}
    return None


def _select(db: sqlite3.Connection, head: database.Head, model: str, *,
            version: int, revision: str, ids: list[str], action: str) -> list:
    if (type(version) is not int or not isinstance(revision, str) or not isinstance(ids, list)
            or not 1 <= len(ids) <= 50 or not all(isinstance(key, str) for key in ids)
            or len(set(ids)) != len(ids) or not isinstance(action, str) or action not in _ACTIONS):
        raise ValueError("审核请求无效")
    if head.active != version or head.revision != revision or head.pending is not None:
        raise catalog.StaleRevision("资料版本已变化，请刷新后重试")
    items = cache.collect(db, head, cache.local(db, head), model, fresh=True).items
    before, after = _ACTIONS[action]
    result = []
    for identifier in ids:
        row = items.get(identifier)
        if not row or row["status"] not in (before, after):
            raise catalog.StaleRevision("原件或核验状态已变化")
        if row["status"] == after:
            continue
        if action == "approve" and (row.get("error") or not row["text"]
                                    or row["method"] == "vision" and row["model"] != model):
            raise ValueError("当前原件、模型或佐证不符合确认条件")
        result.append(row)
    if action == "revoke" and result:
        # One claim may have several URLs or worksheet locators. A revocation
        # applies to every occurrence under the same owner, bytes and scope.
        claims = {row["claim"] for row in result}
        result = [row for row in items.values() if row["status"] == "approved" and row["claim"] in claims]
    return result


def validate(repository: Repository, **request) -> None:
    with cache.reading(repository.path) as (db, head):
        _select(db, head, repository.vision_model, **request)


def apply(repository: Repository, *, version: int, revision: str, ids: list[str], action: str,
          cancelled: Callable[[], bool] = lambda: False) -> dict:
    """Accept identifiers only. The client never supplies text, scope, source or model."""
    report = {"candidate": None, "complete": True, "errors": [], "changes": [], "counts": {"records": 0}}
    changes, sources, grouped = {}, {}, defaultdict(list)
    date = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    with cache.reading(repository.path) as (db, head):
        selected = _select(db, head, repository.vision_model, version=version, revision=revision, ids=ids, action=action)
        if cancelled():
            raise CancelledError
        if not selected:
            return report
        report["counts"]["records"] = len(selected)
        if action == "reject":
            slot = cache.local(db, head)
            slot.data["rejected"].update({row["id"]: date for row in selected})
            slot.queue = None
            slot.save(flush=True)
            return report
        for row in selected:
            grouped[row["path"]].append(row)
        for path, rows in grouped.items():
            raw, value = db.execute("SELECT raw,source FROM documents WHERE version=? AND path=?",
                                    (version, path)).fetchone()
            source = json.loads(value)
            doc = parse_document(path, raw)
            facts = {fact["id"]: fact for fact in source.pop("reviewedFacts", ())}
            base = _base(doc, source, list(facts.values()))
            for row in rows:
                if action == "approve":
                    facts[row["id"]] = {**row, "status": "approved", "date": date}
                else:
                    facts[row["id"]].update(status="revoked", revokedAt=date)
            changes[path] = _append(base, source, list(facts.values())).raw
            sources[path] = source
            report["changes"].append({"path": path, "kind": "changed", "source": doc.source_url,
                                      "detail": "核准官网原件摘录" if action == "approve" else "撤销官网原件摘录"})
    if action == "approve":
        checked = set()
        sheet_ids = {}
        for row in selected:
            if cancelled():
                raise CancelledError
            # Re-read and parse the archived table instead of trusting the
            # disposable candidate cache as the authority on a cell or SKU.
            sheet = (row["method"] == "understanding" and row["owner"].startswith("product_detail:")
                     and urlsplit(row["url"]).path.lower().endswith(".xlsx"))
            if row["method"] == "xlsx" or sheet:
                token = (row["path"], row["url"], row["sha256"])
                if token not in sheet_ids:
                    with database.reader(repository.path) as db:
                        data = cache.original(db, row["sha256"])
                    fields = xlsx.candidates(data, sources[row["path"]]["facts"])
                    sheet_ids[token] = [field for field in fields if field["status"] == "pending"]
                # An interpretation must not bypass SKU or variant checks. A qualified column
                # remains reviewable through its original worksheet candidate.
                expected = "claim" if sheet else "id"
                if not any(cache.candidate(row, field)[expected] == row[expected] for field in sheet_ids[token]):
                    raise ValueError("参数表中的字段、定位或适用型号已变化")
            elif row["sha256"] not in checked:
                if not repository.has_blob(row["sha256"]):
                    raise ValueError("核验原件缺失或内容已变化")
                checked.add(row["sha256"])
            if row["method"] == "vision" and row["model"] != repository.vision_model:
                raise catalog.StaleRevision("视觉模型已变化，请重新识别")
    else:
        revision = repository.revoke_reviews(revision, {row["claim"]: row["owner"] for row in selected})
    if cancelled():
        raise CancelledError
    report["candidate"] = repository.stage(version, changes, sources=sources, expected_revision=revision)
    return report
