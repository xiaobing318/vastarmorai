"""Review scoped original evidence and publish one ordinary materials candidate per batch."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import CancelledError
from contextlib import closing, contextmanager
from datetime import datetime
import json
import logging
from pathlib import PurePosixPath
import re
import sqlite3
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from vastarmorai_mcp_materials import database, evidence_projection, official_copies
from vastarmorai_mcp_materials.materials import parse_document

from . import catalog, evidence_review, review_overlap, review_safety, reviews_cache as cache, veto, xlsx
from .knowledge_files import iter_fragments
from .knowledge_images import IMAGE_TYPES
from .pipeline import official_evidence
from .pipeline.official_evidence import attachment_candidates, attachment_rows, worksheet_evidence
from .verification import Rendered

if TYPE_CHECKING:
    from .repository import Repository


_ACTIONS = {"approve": ("pending", "approved"), "reject": ("pending", "rejected"), "revoke": ("approved", "revoked")}
_IMAGE_ONLY = "原件尚未完成正文核验，仅提供来源。"


def _append(base: Rendered, source: dict, records: list[dict]) -> Rendered:
    """Render only the fact itself with its scope and a traceable source."""
    if records:
        source["reviewedFacts"] = records
    approved = [row for row in records if row["status"] == "approved" and row.get("kind", "fact") == "fact"]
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
        if row.get("kind", "fact") != "fact":
            continue
        match = re.match(r"([^：:|\n]{1,40})[：:]", row["text"])
        if match:
            labels[json.dumps({**_scope(row), "label": match[1].strip()}, ensure_ascii=False)] = None
    return list(labels)


def _section(records: list[dict]) -> str:
    rows = []
    for row in records:
        if row["status"] != "approved" or row.get("kind", "fact") != "fact":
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
    valid = {row["id"]: row for row in cache.understanding_rows(path, doc.title, raw, source, links)}
    removed = [row for row in records if row["method"] == "understanding" and not _retained(row, valid.get(row["id"]))]
    if not removed:
        return raw
    return remove_excerpts(doc, source, removed)


def remove_excerpts(doc, source, removed) -> str:
    """Rebuild only the verified excerpt section, retaining unrelated approvals and original prose."""
    records = source.pop("reviewedFacts")
    base = _base(doc, source, records)
    if doc.metadata.get("page_type") == "product_detail":
        source["retiredFields"] = _labels(source.get("retiredFields", ()), removed)
    return _append(base, source, [row for row in records if row not in removed]).raw


def _retained(row: dict, candidate: dict | None) -> bool:
    if not candidate or candidate.get("error"):
        return False
    if row["status"] == "revoked":
        return True
    if row["method"] != "understanding":
        return not row.get("automatic")
    if row["id"] != candidate["id"]:
        return False
    proof = candidate.get("proof")
    if row.get("automatic"):
        return bool(proof and "manual" not in proof and proof == row.get("proof") and evidence_projection.supported(proof))
    return "proof" not in row or bool(proof and proof == row["proof"] and proof.get("manual") == "approved")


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
    readings = {}
    if prior.get("understanding"):
        links = {url: info["sha256"] for url, info in available.items()}
        proposal = {**source, "understanding": prior["understanding"]}
        # A PDF-only manual is source-only again until its unchanged approved excerpts are restored.
        if current := official_copies.current(path, rendered.raw, proposal, links, private=rendered.restricted):
            source["understanding"] = current
            for row in cache.understanding_rows(path, rendered.metadata["title"], rendered.raw, source, links):
                if not row.get("error"):
                    originals[row["input"]] = row
                    readings[row["id"]] = row
    if not check:
        tables = [item for item in originals.values() if item["method"] == "xlsx"]
        cache.prepare_tables(repository.path, tables, source.get("facts", {}))
    if prior.get("identityKey") == source.get("identityKey") and rendered.metadata.get("page_type") == "product_detail":
        removed = [row for row in prior.get("reviewedFacts", ()) if row["input"] not in originals]
        if names := _labels(prior.get("retiredFields", ()), removed):
            source["retiredFields"] = names
    if not prior.get("reviewedFacts"):
        return _append(rendered, source, [])
    with database.reader(repository.path) as db:
        limits = veto.index(db)
        limits.revoked.update(cache.revoked(db))
    records = []
    for row in prior["reviewedFacts"]:
        candidate = readings.get(row["id"]) if row["method"] == "understanding" else originals.get(row["input"])
        if _retained(row, candidate) or official_copies.retained_transcript(
                path, source, row, available.get(row.get("url"), {}).get("sha256")):
            if not limits.opinion(row, source=prior):
                records.append({**row, "status": "revoked"} if veto.denied(row, prior, limits) else row)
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
                "unverifiedCount": counts["unverified"],
                "cacheUnavailable": bool(slot.data.get("error")),
                "failed": counts["failed"] + int(bool(slot.data.get("error")))}


_reviewed = cache.reviewed


@contextmanager
def _view(repository, approving):
    # Eligibility may open new SQLite readers. Resolve it before acquiring the
    # recognition cache lock. A refusal or withdrawal does not depend on it.
    if approving:
        with catalog._view(repository.path) as (db, head, _, eligibility), cache.lock:
            yield db, head, eligibility
    else:
        with cache.reading(repository.path) as (db, head):
            yield db, head, None


def _approval_errors(db, head, eligibility, items, selected, failure):
    """The legacy endpoint can accept only occurrences selectable on their current sheet."""
    from . import review_official

    errors, groups = {}, defaultdict(list)
    for row in selected:
        if row["status"] != "pending":
            continue
        if row.get("error") or failure:
            errors[row["id"]] = row.get("error") or failure
        elif not _reviewed(row):
            errors[row["id"]] = "请等待后台模型完成独立复核。如处理已结束，请重新理解原件。"
        else:
            groups[row["path"]].append(row)
    for path, rows in groups.items():
        page = review_official._page(db, head.active, path, eligibility, items)
        for row in rows:
            result = review_official._decision(row, page, failure)
            if "accept" not in result["choices"]:
                errors[row["id"]] = result.get("reason") or "当前原件、模型或佐证不符合确认条件"
    return errors


def listing(repository: Repository) -> dict:
    with _view(repository, True) as (db, head, eligibility):
        slot = cache.local(db, head)
        queue = cache.collect(db, head, slot, repository.vision_model)
        errors = _approval_errors(db, head, eligibility, queue.items, queue.items.values(), slot.data.get("error"))
        private = {"model", "input", "claim", "owner", "_viewpoint", "_issue"}
        items = [{k: v for k, v in row.items() if k not in private} for row in queue.items.values()]
        for row in items:
            if row["status"] != "pending":
                continue
            if not repository.vision_model and row["method"] == "vision":
                row.setdefault("error", "请等待本机视觉模型就绪后核验。")
            elif row["id"] in errors:
                row["error"] = errors[row["id"]]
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


def _select(db: sqlite3.Connection, head: database.Head, model: str, *,
            version: int, revision: str, ids: list[str], action: str, eligibility=None) -> list:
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
        # A failed private-cache flush may be retried against the new safety epoch.
        if row["status"] == after and (action != "reject" or identifier in slot.data["rejected"]):
            continue
        result.append(row)
    if action == "approve" and _approval_errors(db, head, eligibility, items, result, slot.data.get("error")):
        raise ValueError("当前原件、模型或佐证不符合确认条件")
    if action == "revoke" and result:
        # One claim may have several URLs or worksheet locators. A revocation
        # applies to every occurrence under the same owner, bytes and scope.
        claims = {k for row in result for k in cache.veto_claims(row)}
        result = [row for row in items.values()
                  if row["status"] == "approved" and not claims.isdisjoint(cache.veto_claims(row))]
    return result


def validate(repository: Repository, **request) -> None:
    from . import review_ledger

    approving = request.get("action") == "approve"
    with _view(repository, approving) as (db, head, eligibility):
        selected = _select(db, head, repository.vision_model, eligibility=eligibility, **request)
    if approving and selected:
        review_ledger.check_approval(repository, head.revision)


def _original_checker(repository: Repository):
    """Validate each immutable attachment once per publication, including SKU and variant rules."""
    checked = set()
    sheets = {}
    entries = {}

    def check(row: dict, source: dict, part: dict | None = None) -> None:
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
            fields = ("locator", "scope", "condition", "fieldIndex")
            if not any(all(row.get(k) == field[k] for k in fields)
                       and row["text"] == " ".join(field["text"].split()) for field in sheets[token]):
                raise ValueError("参数表中的字段、定位或适用型号已变化")
        elif part is not None and (row["kind"] == "record" or row.get("row")):
            token = location(part), row["kind"]
            if token not in entries:
                with database.reader(repository.path) as db:
                    data = cache.original(db, row["sha256"])
                entries[token] = official_evidence.original_entries(data, part, row["kind"])
            original = entries[token]
            index = row["index"]
            if not 0 <= index < len(original) or not original[index].items() <= row["proof"].items():
                raise ValueError("原生记录或表格行与归档原件不符")
        elif row["sha256"] not in checked:
            if not repository.has_blob(row["sha256"]):
                raise ValueError("核验原件缺失或内容已变化")
            checked.add(row["sha256"])
        if row["method"] == "vision" and row["model"] != repository.vision_model:
            raise catalog.StaleRevision("视觉模型已变化，请重新识别")

    return check


def location(part: dict) -> tuple:
    return tuple(part.get(k) for k in ("url", "sha256", "name", "location", "text", "visual"))


def review_context(db, head, path: str, title: str, raw: str, source: dict, links: dict, model: str) -> dict:
    """Bind previous proposals and manual decisions only to the same original and fragment."""
    prior = official_copies.current(path, raw, source, links, private=True)
    reviewed = source.get("reviewedFacts", [])
    decisions = {row["id"]: row for row in reviewed if row["method"] == "understanding"
                 and row["status"] == "approved" and not row.get("automatic")}
    manual, observations, pending, previous = {}, {}, defaultdict(list), {}
    for part, text, row in cache.proposals(path, title, raw, source, links):
        if not isinstance(part.get("text"), str) or type(part.get("visual")) is not bool:
            continue
        if row["kind"] == "fact":
            pending[location(part)].append(text)
        previous[row["id"]] = row
        if row["id"] in decisions and _retained(decisions[row["id"]], row):
            manual[location(part), text, row["claim"]] = decisions[row["id"]]["date"]
            if row["kind"] == "observation":
                observations[location(part)] = evidence_projection.values(part, "observation")
    revoked = cache.revoked(db)
    denials = veto.index(db)
    withdrawn = cache.withdrawn_readings(db, path, source.get("identityKey"), revoked)
    with cache.lock:
        slot = cache.local(db, head)
        data = slot.data
        if data.get("error"):
            # An unreadable rejection list is not a decision on any proposal.
            # Keep the published edition and retry the document as a whole.
            raise ValueError(data["error"])
        blocked = set(data["rejected"])
        readings = cache.rejection_proofs(slot, path, previous, withdrawn, revoked)
        attachments = [row for row in cache.collect(db, head, slot, model).attachments.get(path, ())
                       if row["method"] == "xlsx" or model and row["model"] == model]
    return {"prior": pending, "deniedReadings": readings, "manualObservations": observations,
            "reviewed": reviewed, "manual": manual, "blocked": blocked | set(revoked) | denials.rejected,
            "denials": denials,
            "attachments": attachments, "supplement": official_evidence.supplement(prior, attachments),
            "stamp": cache.key(prior, reviewed, source.get("conflicts", []))}


def proposals(record: dict, copy: dict, *, native: bool = False):
    """Check provenance at selection and again under the scheduler publication gate."""
    source = {**record["source"], "understanding": copy, "reviewedFacts": record.get("reviewed", ())}
    rows = cache.proposals(record["path"], record["title"], record["raw"], source, record["links"], native=native)
    for part, text, row in rows:
        reason = row.get("error")
        if not source.get("fingerprint"):
            reason = "官网来源缺少可核验的指纹"
        if (row["id"] in record["blocked"] or not cache.prior_claims(row).isdisjoint(record["blocked"])
                or record.get("denials") and record["denials"].opinion(row, part)):
            reason = "该条证据已被拒绝或撤销"
        date = record["manual"].get((location(part), text, row["claim"]))
        if not reason and not date:
            key = row["url"], row["sha256"], row["locator"]
            prior = record.get("deniedReadings", {}).get(key, ())
            if (any(review_overlap.same_reading_overlap(text, old)
                    for old in cache.confirmed_at(row, part, copy["binding"], prior))
                    or record.get("denials") and record["denials"].overlaps_official(row, part)):
                reason = review_overlap.REASON
        yield part, text, row, reason, date


def _attachment(part):
    url = part.get("url", "")
    member = part.get("name") if urlsplit(url).path.lower().endswith(".zip") else ""
    return url, part.get("sha256"), member


def _omitted_text(copy):
    """Image members have no separate literal page to recover from the original."""
    omitted = defaultdict(set)
    for gap in copy.get("skipped", ()):
        key = _attachment(gap)
        url, _, member = key
        if not member and PurePosixPath(urlsplit(url).path).suffix.lower() not in IMAGE_TYPES:
            omitted[key].add(gap["location"])
    return omitted


def _page_evidence(copy):
    evidence = defaultdict(list)
    for part in copy["fragments"]:
        if part.get("text"):
            evidence[_attachment(part)].append(part["text"])
        if part.get("_counter"):
            evidence[_attachment(part)].extend(part["_counter"])
    return evidence


def omitted_conflicts(repository, record, copy, verified, cancelled):
    """Use locally extractable text from omitted positions only to veto machine approvals."""
    omitted, proposed = _omitted_text(copy), defaultdict(list)
    evidence = _page_evidence(copy)
    for part, text, row, reason, manual in proposals(record, copy):
        key = _attachment(part)
        if key in omitted and not reason:
            if manual:
                evidence[key].append(text)
            elif row["id"] in verified:
                proposed[key].append((text, row["id"]))
    blocked = set()
    for key, rows in proposed.items():
        url, digest, _ = key
        path = PurePosixPath(urlsplit(url).path)
        if cancelled():
            raise CancelledError
        with database.reader(repository.path) as db:
            data = cache.original(db, digest)
        remaining = omitted[key]
        claims = [text for text, _ in rows]
        # The decoder limits a file to 512 fragments of 4096 characters each.
        # Release this single attachment before visiting the next one.
        passages = []
        with closing(iter_fragments(path.name, data, outline=True, outline_text=True, cancelled=cancelled)) as pages:
            for page in pages:
                if page["location"] in remaining:
                    remaining.remove(page["location"])
                    passages.append(page["text"])
                    if not remaining:
                        break
        del data
        if remaining:
            raise catalog.StaleRevision("缺少待核对的官网原件位置")
        # Only this pass sees the complete set of possible field boundaries.
        disputed = evidence_review.conflicts([*claims, *passages], claims, retained=evidence[key])
        blocked.update(identifier for text, identifier in rows if text in disputed)
    return blocked


def _conflicting(copy, candidates, verified, records):
    """Compare pages together, including retained OCR and table decisions for the same original."""
    def identity(row):
        return tuple(row.get(key, "") for key in ("owner", "sha256", "scope", "condition"))

    eligible = []
    evidence, proposed = _page_evidence(copy), defaultdict(list)
    omitted = _omitted_text(copy)
    for part, text, row, reason, date in candidates:
        if not reason and (date or row["id"] in verified):
            eligible.append((text, row))
            proposed[_attachment(part)].append((text, row["id"]))
    blocked = set()
    for attachment, rows in proposed.items():
        checked = [text for text, _ in rows]
        disputed = evidence_review.conflicts([*evidence[attachment], *checked], checked,
                                             grouped=attachment not in omitted)
        blocked.update(identifier for text, identifier in rows if text in disputed)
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
        disputed = evidence_review.conflicts([*retained[binding], *claims], claims, grouped=False)
        blocked.update(identifier for text, identifier in rows if text in disputed)
    return blocked


def render_copy(repository, record, copy, verified, cancelled, *, vetoes=()):
    """Require the numbered independent proof as well as any worker checkpoint."""
    from . import review_official

    source = record["source"]
    prior = record["reviewed"]
    records = [row for row in prior if row["method"] != "understanding"
               and (not row.get("automatic") or row["status"] == "revoked")]
    check = _original_checker(repository)
    today = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    seen = set()
    if record.get("denials") and record["denials"].unsafe:
        record["denials"].seal_unsafe(copy)
    review_safety.apply(copy["fragments"])
    for part in copy["fragments"]:
        part.pop("automatic", None)
        # Keep the original indices when a later reading omitted a human-reviewed scene.
        previous = record.get("manualObservations", {}).get(location(part))
        if (previous and not review_safety.held(part) and not part.get("records")
                and not evidence_projection.values(part, "observation")):
            part["observationCandidates"] = previous.copy()
    # A proof for one page cannot overrule a contrary reading on another
    # page. Include manual decisions in the comparison but never replace them.
    candidates = list(proposals(record, copy))
    native = list(proposals(record, copy, native=True))
    previous = {row["id"]: row for row in prior if row.get("automatic")}
    supported = set()
    for part, _, row, reason, date in (*candidates, *native):
        proof = row.get("proof")
        if (not reason and not date and proof and "manual" not in proof and part.get("safety") == "allowed"
                and evidence_projection.supported(proof)
                and (row["id"] in verified or row["kind"] != "fact"
                     or previous.get(row["id"], {}).get("proof") == proof)):
            supported.add(row["id"])
    conflicts = _conflicting(copy, candidates, supported, records)
    for part in copy["fragments"]:
        part.pop("_counter", None)
    conflicts.update(vetoes)
    for part, text, row, reason, date in (*candidates, *native):
        if cancelled():
            raise CancelledError
        if not reason and not date and review_safety.held(part):
            reason = review_safety.REASON
        if not reason and not date and row["id"] in conflicts:
            reason = "同一资料的其他原文或复核结果存在冲突"
        if not reason and (date or row["id"] in verified or row["id"] in supported):
            try:
                check(row, source)
            except ValueError as exc:
                reason = str(exc)
        pending = not reason and not date and row["id"] not in supported
        if pending:
            reason = row.get("deferred") or "尚无与本条原件对应的独立复核确认证明"
        if reason:
            if record.get("denials") and record["denials"].opinion(row, part):
                withhold_opinion(part, row, copy["binding"])
                continue
            if row["kind"] == "fact":
                part.setdefault("deferred", {})[text] = reason
            if proof := row.get("proof"):
                # A located but uncertain assessment is private until a human
                # confirms it. Preserve the choice only in the absence of a veto.
                if not ((pending or reason == review_overlap.REASON) and row["id"] not in conflicts
                        and part.get("safety") == "allowed" and proof["decision"] == "uncertain"
                        and not proof.get("manual") and review_official._witness(part, row)):
                    proof["withheld"] = True
                proof.pop("manual", None)
        else:
            if row["kind"] == "fact":
                part.get("deferred", {}).pop(text, None)
            row.pop("deferred", None)
            if date:
                row.update(manual="approved", proof=official_evidence.decide(part, copy["binding"], row, "approved"))
            else:
                if row["kind"] == "fact":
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


def withhold_opinion(part, row, binding):
    """Keep the numbered private proposal while removing its authority and published observations."""
    decision = row.get("proof")
    if decision is None:
        decision = evidence_projection.manual(part, binding, row["kind"], row["index"], "rejected")
        part.setdefault("proofs", []).append(decision)
    decision.pop("manual", None)
    decision.update(opinionOnly=True, withheld=True)
    if row["kind"] == "fact":
        part.get("deferred", {}).pop(row["text"], None)
        for field in ("automatic", "facts", "approved"):
            if row["text"] in part.get(field, ()):
                part[field].remove(row["text"])
    elif row["kind"] == "observation":
        project_observations(part, binding)


def project_observations(part, binding):
    values = part.setdefault("observationCandidates", part.get("observations", []).copy())
    confirmed = evidence_projection.approved(part, binding, "observation")
    if confirmed:
        part["observations"] = [values[i] for i in sorted(confirmed)]
    else:
        part.pop("observations", None)
        part.pop("observationModel", None)
    refused = {index for index, proof in evidence_projection.decisions(part, binding, "observation").items()
               if evidence_projection.opinion_only(proof)}
    if any(value and index not in confirmed and index not in refused for index, value in enumerate(values)):
        part["unconfirmedObservations"] = True
    else:
        part.pop("unconfirmedObservations", None)


def _withdrawn(db: sqlite3.Connection, selected: list[dict]) -> tuple[dict[str, str], list[dict]]:
    """Bind old labels to exact historical proof keys before protecting rollback versions."""
    claims = {k: row["owner"] for row in selected for k in cache.veto_claims(row)}
    origins = cache.revocation_origins(db, claims)
    known = {row["id"] for row in origins}
    origins.extend(dict(row, originalLocation="") for row in selected if row["id"] not in known)
    claims.update({row["claim"]: row["owner"] for row in origins})
    return claims, origins


def _rejected(db, version, selected):
    """An archived member is identified by the same proposal used for the decision."""
    members = {}
    for row in selected:
        if row["method"] != "understanding" or not urlsplit(row["url"]).path.lower().endswith(".zip"):
            yield row
            continue
        path = row["path"]
        if path not in members:
            title, raw, source = db.execute("SELECT title,raw,source FROM documents WHERE version=? AND path=?",
                                            (version, path)).fetchone()
            links = database.link_digests(db, version, path)
            members[path] = {r["id"]: part["name"] for part, _, r in
                             cache.proposals(path, title, raw, json.loads(source), links)}
        yield dict(row, member=members[path][row["id"]])


def apply(repository: Repository, *, version: int, revision: str, ids: list[str], action: str,
          cancelled: Callable[[], bool] = lambda: False) -> dict:
    """Accept identifiers only. The client never supplies text, scope, source or model."""
    report = {"candidate": None, "complete": True, "errors": [], "changes": [], "counts": {"records": 0}}
    changes, sources, copies, grouped = {}, {}, {}, defaultdict(list)
    approvals = []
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
            if action == "reject":
                origins = list(_rejected(db, version, selected))
                preview_store.remember_rejections(intake, selected)
            else:
                _, origins = _withdrawn(db, selected)
                preview_store.remember_revocations(intake, origins)
        # Never upgrade a shared reader or hold the private cache lock while acquiring the writer.
        # A later cache, rendering, preload or activation failure cannot undo this commit.
        revision = veto.record_official(repository, revision, origins, revoke=action == "revoke")
    with _view(repository, action == "approve") as (db, head, eligibility):
        if action not in ("reject", "revoke"):
            selected = _select(db, head, repository.vision_model, version=version, revision=revision, ids=ids,
                               action=action, eligibility=eligibility)
        elif head.revision != revision or head.pending is not None:
            raise catalog.StaleRevision("资料已变化，已保存拒绝或撤销限制")
        if cancelled():
            raise CancelledError
        if not selected:
            return report
        report["counts"]["records"] = len(selected)
        if action == "reject":
            slot = cache.local(db, head)
            # The candidate ID changes with the processor. The claim also binds
            # the owner, original bytes, scope, condition and normalized text.
            slot.data["rejected"].update({k: date for row in selected for k in (row["id"], *cache.veto_claims(row))})
            cache.remember_rejected(slot, selected)
            slot.queue = None
            slot.save(flush=True)
            persisted = cache._read(db, head)
            if (persisted.get("error") or not slot.data["rejected"].keys() <= persisted["rejected"].keys()
                    or slot.data.get("rejectedReadings") != persisted.get("rejectedReadings")):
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
            located = {}
            if any(row["method"] == "understanding" for row in rows):
                links = database.link_digests(db, version, path)
                located = {item["id"]: (part, text, item) for part, text, item in
                           cache.proposals(path, doc.title, raw, source, links)}
                copies[path] = source["understanding"]
            facts = {fact["id"]: fact for fact in source.pop("reviewedFacts", ())}
            base = _base(doc, source, list(facts.values()))
            for selected_row in rows:
                row = dict(selected_row, manual="approved" if action == "approve" else "rejected")
                part = None
                if row["method"] == "understanding":
                    if row["id"] not in located:
                        raise catalog.StaleRevision("核验的原件位置已变化")
                    part, text, item = located[row["id"]]
                    row["proof"] = official_evidence.decide(part, copies[path]["binding"], item, row["manual"])
                    if row["kind"] == "fact":
                        part.get("deferred", {}).pop(text, None)
                        if text in part.get("automatic", ()):
                            part["automatic"].remove(text)
                if action == "approve":
                    approvals.append((row, part))
                    row.pop("deferred", None)
                    facts[row["id"]] = {**row, "status": "approved", "date": date}
                else:
                    facts[row["id"]].update(row, status="revoked", revokedAt=date)
            changes[path] = _append(base, source, list(facts.values())).raw
            sources[path] = source
            report["changes"].append({"path": path, "kind": "changed", "source": doc.source_url,
                                      "detail": "核准官网原件摘录" if action == "approve" else "撤销官网原件摘录"})
    if action == "approve":
        from . import review_ledger

        review_ledger.check_approval(repository, revision)
        check = _original_checker(repository)
        for row, part in approvals:
            if cancelled():
                raise CancelledError
            check(row, sources[row["path"]], part)
    if cancelled():
        raise CancelledError
    report["candidate"] = repository.stage(version, changes, sources=sources, expected_revision=revision,
                                             understandings=copies)
    return report
