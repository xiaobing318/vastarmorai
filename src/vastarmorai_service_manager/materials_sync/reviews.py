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

from . import catalog, evidence_review, reviews_cache as cache, xlsx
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
            records.append({**row, "status": "revoked"} if any(k in revoked for k in cache.veto_claims(row)) else row)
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
    items = _images(repository, model, 1, reserve=False)
    return items[0] if items else None


def next_images(repository: Repository, model: str, limit: int) -> list[dict]:
    """Reserve an ordered prefix. Always release the window in the caller's finally block."""
    return _images(repository, model, limit, reserve=True)


def release_images(repository: Repository, items: list[dict]) -> None:
    """Abandon unfinished work without reopening a potentially replaced database."""
    if items and (window := items[0].get("_window")) and window.path == repository.path:
        window.close()


def _images(repository: Repository, model: str, limit: int, *, reserve: bool) -> list[dict]:
    if not model or model != repository.vision_model or type(limit) is not int or limit <= 0:
        return []
    with database.reader(repository.path) as db:
        head = database.read_head(db)
        if head.pending is not None:
            return []
        with cache.lock:
            slot = cache.local(db, head)
            if slot.data.get("error"):
                raise ValueError(slot.data["error"])
            window = slot.window
            if window and not window.closed and (window.revision, window.model) == (head.revision, model):
                return []
            queue = cache.collect(db, head, slot, model)
            start = queue.cursor
            if not queue.peek():
                slot.flush()
                return []
            done = queue.total - len(queue.images) + start
            window = slot.window = cache.ImageWindow(repository.path, head.revision, model) if reserve else None

        # Load detached bytes outside the cache lock. Check the remaining budget
        # before materializing another BLOB, including repeated bytes for distinct owners.
        items = []
        remaining = cache.MAX_ORIGINAL_BYTES
        try:
            for item in queue.images[start:start + limit]:
                identifier = cache.key(item["input"], model)
                if window and identifier in window.keys:
                    break
                if items and not db.execute("SELECT 1 FROM blobs WHERE sha256=? AND length(data)<=?",
                                            (item["sha256"], remaining)).fetchone():
                    break
                try:
                    data = cache.original(db, item["sha256"])
                except ValueError:
                    # Let the valid prefix finish. A bad original still fails at the head.
                    if items:
                        break
                    raise
                remaining -= len(data)
                entry = {**item, "id": identifier, "version": head.active, "revision": head.revision,
                         "data": data, "done": done + len(items), "total": queue.total}
                if window:
                    window.keys.add(identifier)
                    entry["_window"] = window
                items.append(entry)
            return items
        except BaseException:
            if window:
                window.close()
            raise


def submit_image(repository: Repository, item: dict, model: str, text: str, *, error: str = "") -> None:
    """Drop stale results if the model, epoch, original or active edition changed during inference."""
    if not model or model != repository.vision_model:
        return
    window = item.get("_window")
    if window and cache.fingerprint(item["data"]) != item["sha256"]:
        return
    with cache.reading(repository.path) as (db, head):
        if head.pending is not None or head.revision != item["revision"]:
            return
        slot = cache.local(db, head)
        if window:
            if window is not slot.window or window.closed or item["id"] not in window.keys:
                return
        elif slot.window and not slot.window.closed:
            return
        queue = cache.collect(db, head, slot, model)
        current = queue.peek()
        if (not current or item["id"] != cache.key(current["input"], model) or item["version"] != head.active
                or any(item.get(k) != v for k, v in current.items())):
            return
        if len(text) > 4096 or any(ord(c) < 32 and c not in "\t\n\r" for c in text):
            error = "识别内容过长或包含控制字符，需人工核验原件。"
        cache.complete(db, slot, queue, {**current, "id": item["id"], "version": head.active}, text, error)
        if window:
            window.keys.remove(item["id"])
            window.closed = not window.keys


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
    slot = cache.local(db, head)
    if slot.data.get("error") and action != "revoke":
        raise ValueError(slot.data["error"])
    items = cache.collect(db, head, slot, model, fresh=True).items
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
        claims = {k for row in result for k in cache.veto_claims(row)}
        result = [row for row in items.values()
                  if row["status"] == "approved" and not claims.isdisjoint(cache.veto_claims(row))]
    return result


def validate(repository: Repository, **request) -> None:
    with cache.reading(repository.path) as (db, head):
        _select(db, head, repository.vision_model, **request)


def _original_checker(repository: Repository):
    """Validate each immutable attachment once per publication, including SKU and variant rules."""
    checked = set()
    sheets = {}

    def check(row: dict, source: dict) -> None:
        sheet = (row["method"] == "understanding" and row["owner"].startswith("product_detail:")
                 and urlsplit(row["url"]).path.lower().endswith(".xlsx"))
        if row["method"] == "xlsx" or sheet:
            token = (row["path"], row["url"], row["sha256"])
            if token not in sheets:
                with database.reader(repository.path) as db:
                    data = cache.original(db, row["sha256"])
                fields = xlsx.candidates(data, source.get("facts", {}))
                sheets[token] = [field for field in fields if field["status"] == "pending"]
            # A model excerpt must not bypass a qualified worksheet column.
            expected = "claim" if sheet else "id"
            if not any(cache.candidate(row, field)[expected] == row[expected] for field in sheets[token]):
                raise ValueError("参数表中的字段、定位或适用型号已变化")
        elif row["sha256"] not in checked:
            if not repository.has_blob(row["sha256"]):
                raise ValueError("核验原件缺失或内容已变化")
            checked.add(row["sha256"])
        if row["method"] == "vision" and row["model"] != repository.vision_model:
            raise catalog.StaleRevision("视觉模型已变化，请重新识别")

    return check


def location(part: dict) -> tuple:
    return tuple(part.get(k) for k in ("url", "sha256", "name", "location", "text", "visual"))


def review_context(db, head, path: str, title: str, raw: str, source: dict, links: dict) -> dict:
    """Bind previous proposals and manual decisions only to the same original and fragment."""
    prior = official_copies.current(path, raw, source, links, private=True)
    reviewed = source.get("reviewedFacts", [])
    decisions = {row["id"]: row for row in reviewed if row["method"] == "understanding"
                 and row["status"] == "approved" and not row.get("automatic")}
    manual, pending = {}, defaultdict(list)
    for part, text, row in cache.proposals(path, title, raw, source, links):
        if not isinstance(part.get("text"), str) or type(part.get("visual")) is not bool:
            continue
        pending[location(part)].append(text)
        if row["id"] in decisions and not row.get("error"):
            manual[location(part), text, row["claim"]] = decisions[row["id"]]["date"]
    with cache.lock:
        data = cache.local(db, head).data
        if data.get("error"):
            # An unreadable rejection list is not a decision on any proposal.
            # Keep the published edition and retry the document as a whole.
            raise ValueError(data["error"])
        blocked = set(data["rejected"])
    return {"prior": pending,
            "reviewed": reviewed, "manual": manual, "blocked": blocked | set(cache.revoked(db)),
            "stamp": cache.key(prior, reviewed, source.get("conflicts", []))}


def proposals(record: dict, copy: dict):
    """Check provenance at selection and again under the scheduler publication gate."""
    source = {**record["source"], "understanding": copy}
    rows = cache.proposals(record["path"], record["title"], record["raw"], source, record["links"])
    for part, text, row in rows:
        reason = row.get("error")
        if not source.get("fingerprint"):
            reason = "官网来源缺少可核验的指纹"
        if row["id"] in record["blocked"] or not cache.veto_claims(row).isdisjoint(record["blocked"]):
            reason = "该条证据已被拒绝或撤销"
        date = record["manual"].get((location(part), text, row["claim"]))
        yield part, text, row, reason, date


def _conflicting(copy, candidates, verified, records):
    """Compare pages together, including retained OCR and table decisions for the same original."""
    def identity(row):
        return tuple(row.get(key, "") for key in ("owner", "sha256", "scope", "condition"))

    eligible = [(text, row) for _, text, row, reason, date in candidates
                if not reason and (date or row["id"] in verified)]
    evidence = [p["text"] for p in copy["fragments"] if p.get("text")]
    checked = [text for text, _ in eligible]
    disputed = evidence_review.conflicts([*evidence, *checked], checked)
    blocked = {row["id"] for text, row in eligible if text in disputed}
    # Older OCR and spreadsheet decisions have a narrower scope than page text.
    # An unrelated candidate in a second attachment cannot change that scope.
    retained, grouped = defaultdict(list), defaultdict(list)
    for row in records:
        if row["status"] == "approved":
            retained[identity(row)].append(row["text"])
    for text, row in eligible:
        if identity(row) in retained:
            grouped[identity(row)].append((text, row["id"]))
    for binding, rows in grouped.items():
        claims = [text for text, _ in rows]
        disputed = evidence_review.conflicts([*retained[binding], *claims], claims)
        blocked.update(identifier for text, identifier in rows if text in disputed)
    return blocked


def render_copy(repository, record, copy, verified, cancelled):
    """Rebuild approvals from local proof IDs and retained manual decisions, never display flags."""
    source = record["source"]
    prior = record["reviewed"]
    records = [row for row in prior if row["method"] != "understanding"]
    check = _original_checker(repository)
    today = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    seen = set()
    for part in copy["fragments"]:
        part.pop("automatic", None)
    # A proof for one page cannot overrule a contrary reading on another
    # page. Include manual decisions in the comparison but never replace them.
    candidates = list(proposals(record, copy))
    conflicts = _conflicting(copy, candidates, verified, records)
    for part, text, row, reason, date in candidates:
        if cancelled():
            raise CancelledError
        if not reason and not date and row["id"] in conflicts:
            reason = "同一资料的其他原文或复核结果存在冲突"
        if not reason and (date or row["id"] in verified):
            try:
                check(row, source)
            except ValueError as exc:
                reason = str(exc)
        if reason:
            part.setdefault("deferred", {})[text] = reason
        elif date or row["id"] in verified:
            part.get("deferred", {}).pop(text, None)
            row.pop("deferred", None)
            if not date:
                part.setdefault("automatic", []).append(text)
                member = f"压缩包内的 {part['name']}。" if urlsplit(row["url"]).path.lower().endswith(".zip") else ""
                row.update(automatic=True, basis=member + "独立复核与原件一致。")
            if row["id"] not in seen:
                records.append({**row, "status": "approved", "date": date or today})
                seen.add(row["id"])
    if records == prior:
        if prior:
            source["reviewedFacts"] = prior
        return record["raw"]
    doc = parse_document(record["path"], record["raw"])
    base = _base(doc, source, prior)
    if doc.metadata.get("page_type") == "product_detail":
        kept = {row["claim"] for row in records}
        removed = [row for row in prior if row["claim"] not in kept]
        if removed:
            source["retiredFields"] = _labels(source.get("retiredFields", ()), removed)
    return _append(base, source, records).raw


def _withdrawn(db: sqlite3.Connection, selected: list[dict]) -> tuple[dict[str, str], list[dict]]:
    """Bind old labels to exact historical proof keys before protecting rollback versions."""
    claims = {k: row["owner"] for row in selected for k in cache.veto_claims(row)}
    origins = cache.revocation_origins(db, claims)
    known = {row["id"] for row in origins}
    origins.extend(dict(row, originalLocation="") for row in selected if row["id"] not in known)
    claims.update({row["claim"]: row["owner"] for row in origins})
    return claims, origins


def apply(repository: Repository, *, version: int, revision: str, ids: list[str], action: str,
          cancelled: Callable[[], bool] = lambda: False) -> dict:
    """Accept identifiers only. The client never supplies text, scope, source or model."""
    report = {"candidate": None, "complete": True, "errors": [], "changes": [], "counts": {"records": 0}}
    changes, sources, grouped = {}, {}, defaultdict(list)
    date = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    if action in ("reject", "revoke"):
        from .knowledge_intake import Intake
        from . import preview_store
        # A separate intake uses its own lock. Capture its library identity
        # before taking the shared cache lock, then commit the veto under it.
        intake = Intake(repository)
    with cache.reading(repository.path) as (db, head):
        selected = _select(db, head, repository.vision_model, version=version, revision=revision, ids=ids, action=action)
        if cancelled():
            raise CancelledError
        if not selected:
            return report
        report["counts"]["records"] = len(selected)
        if action == "reject":
            slot = cache.local(db, head)
            # Record intent before replacing the cache. A partial write cannot
            # silently restore previously denied pixels after a restart.
            preview_store.remember_rejections(intake, selected)
            # The candidate ID changes with the processor. The claim also binds
            # the owner, original bytes, scope, condition and normalized text.
            slot.data["rejected"].update({k: date for row in selected for k in (row["id"], *cache.veto_claims(row))})
            slot.queue = None
            slot.save(flush=True)
            persisted = cache._read(db, head)
            if persisted.get("error") or not slot.data["rejected"].keys() <= persisted["rejected"].keys():
                slot.stamp = ()
                raise ValueError("拒绝记录尚未完整保存，请重新核验")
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
                    row.pop("deferred", None)
                    facts[row["id"]] = {**row, "status": "approved", "date": date}
                else:
                    facts[row["id"]].update(status="revoked", revokedAt=date)
            changes[path] = _append(base, source, list(facts.values())).raw
            sources[path] = source
            report["changes"].append({"path": path, "kind": "changed", "source": doc.source_url,
                                      "detail": "核准官网原件摘录" if action == "approve" else "撤销官网原件摘录"})
        if action == "revoke":
            withdrawn, origins = _withdrawn(db, selected)
            preview_store.remember_revocations(intake, origins)
    if action == "approve":
        check = _original_checker(repository)
        for row in selected:
            if cancelled():
                raise CancelledError
            check(row, sources[row["path"]])
    else:
        revision = repository.revoke_reviews(revision, withdrawn)
    if cancelled():
        raise CancelledError
    report["candidate"] = repository.stage(version, changes, sources=sources, expected_revision=revision)
    return report
