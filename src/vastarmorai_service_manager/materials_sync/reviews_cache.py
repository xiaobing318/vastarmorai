"""Private recognition results. Only an approved claim may enter a published document."""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
import json
from pathlib import Path
import re
import sqlite3
from threading import RLock
from urllib.parse import urlsplit

from vastarmorai_mcp_materials import database, evidence_projection, official_copies, vector_store
from vastarmorai_mcp_materials.evidence import _requested_specs
from vastarmorai_mcp_materials.fragment_scope import blocked_frames, frame_key, optional_charts
from vastarmorai_mcp_materials.knowledge_metrics import veto_key, visual_key
from vastarmorai_mcp_materials.terms import _MODEL_FIELD_LABELS, _identities, _normalise, _search_text
from vastarmorai_mcp_runtime.paths import checked_path

from .. import state
from . import review_safety, xlsx
from .pipeline import official_evidence
from .schema import encode, fingerprint


# A single supervisor owns the cache. The visual worker and review queue can
# finish concurrently. Keep the read-modify-replace interval serialized.
lock = RLock()
MAX_ORIGINAL_BYTES = 32 << 20


@contextmanager
def reading(path: Path) -> Iterator[tuple[sqlite3.Connection, database.Head]]:
    """Acquire SQLite's shared lock first, as the status reader does.

    A writer waiting to commit in DELETE mode blocks new readers. Holding
    the cache lock while opening SQLite would trap earlier status readers.
    """
    with database.reader(path) as db:
        head = database.read_head(db)
        with lock:
            yield db, head


def _path(db: sqlite3.Connection, head: database.Head) -> Path:
    profile = Path(db.execute("PRAGMA database_list").fetchone()[2])
    return vector_store.cache_path(profile).with_name(f"materials-reviews-{head.uuid}.json")


def _read(db: sqlite3.Connection, head: database.Head) -> dict:
    try:
        data = state.read_json(_path(db, head))
    except (OSError, ValueError):
        data = {}
    if data is None:
        # Mark a freshly built cache throughout its lifetime. It cannot
        # stand in for lost rejection records from before preview support.
        return {"cache": "materials-reviews", "uuid": head.uuid, "generated": True,
                "images": {}, "tables": {}, "rejected": {}}
    if (data.get("uuid") != head.uuid or data.get("cache") != "materials-reviews"
            or any(not isinstance(data.get(k), dict) for k in ("images", "tables", "rejected"))):
        # Protect unrelated files. Versioned confirmations and revocations
        # remain readable even when the private cache is no longer usable.
        return {"images": {}, "tables": {}, "rejected": {}, "error": "原件识别缓存缺少对应的资料库标记"}
    return data


def reviewed(row: dict) -> bool:
    """Count only located assessments. Acceptance still checks the original and its witness."""
    proof = row.get("proof") or {}
    return (row["method"] == "understanding" and proof.get("stage") == "verify"
            and type(proof.get("evidence")) is int and proof["evidence"] >= 0
            and bool(proof.get("evidenceDigest")) and not proof.get("withheld"))


@dataclass
class Queue:
    revision: str
    model: str
    items: dict[str, dict]
    images: tuple[dict, ...]
    total: int
    counts: Counter
    cursor: int = 0
    attachments: dict[str, list[dict]] = field(default_factory=dict)
    linked: set[tuple] = field(default_factory=set)
    by_path: dict[str, list[str]] = field(default_factory=dict)
    banned: set[str] = field(default_factory=set)

    def peek(self) -> dict | None:
        return self.images[self.cursor] if self.cursor < len(self.images) else None

    def add(self, row: dict) -> None:
        if row["id"] not in self.items:
            position = row["path"], row["url"], row["text"], row["claim"]
            if row["method"] == "understanding":
                if row["locator"] == "图片 总览" or "fieldIndex" in row:
                    self.linked.add(position)
            elif row["status"] == "pending" and not row.get("error"):
                self.attachments.setdefault(row["path"], []).append(row)
                if position in self.linked:
                    return
            self.items[row["id"]] = row
            self.by_path.setdefault(row["path"], []).append(row["id"])
            if row.get("error") or row["status"] == "rejected" and not row.get("opinionOnly"):
                self.banned.add(row["sha256"])
            self.counts[row["status"]] += 1
            if row["status"] == "pending" and not reviewed(row):
                self.counts["unverified"] += 1
            if row.get("error"):
                self.counts["failed"] += 1


def _stamp(path: Path) -> tuple | None:
    try:
        info = checked_path(path).stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(eq=False)
class ImageWindow:
    """One in-memory reservation. A retry gets a new identity even for identical keys."""
    path: Path
    revision: str
    model: str
    keys: set[str] = field(default_factory=set)
    closed: bool = False

    def close(self) -> None:
        with lock:
            self.closed = True
            self.keys.clear()


@dataclass
class Local:
    path: Path
    stamp: tuple | None
    data: dict
    dirty: int = 0
    queue: Queue | None = None
    window: ImageWindow | None = None

    @property
    def generation(self):
        # Bind saved and unflushed edits without making an unchanged file stale on cache eviction.
        return self.stamp, self.dirty

    def save(self, *, flush: bool = False) -> None:
        if self.data.get("error"):
            raise ValueError(self.data["error"])
        self.dirty += 1
        if flush or self.dirty >= 20:
            self.flush()

    def flush(self) -> None:
        if not self.dirty or self.stamp != _stamp(self.path):
            return
        # Bound obsolete model and source generations. Permanent withdrawals
        # live in the database and never depend on this disposable cache.
        limit = max(4096, self.queue.total * 2 if self.queue else 0)
        for name, cap in (("images", limit), ("tables", 1024)):
            values = self.data[name]
            if len(values) > cap:
                self.data[name] = dict(list(values.items())[-cap:])
        state.write_json(self.path, self.data)
        self.stamp = _stamp(self.path)
        self.dirty = 0


# One supervisor per configuration. Keep a bounded number of private views
# and invalidate on external file replacement, removal, or database migration.
_profiles: OrderedDict[Path, Local] = OrderedDict()


def local(db: sqlite3.Connection, head: database.Head) -> Local:
    path = _path(db, head)
    stamp = _stamp(path)
    slot = _profiles.get(path)
    if slot is None or slot.stamp != stamp:
        slot = _profiles[path] = Local(path, stamp, _read(db, head))
        if len(_profiles) > 4:
            _, old = _profiles.popitem(last=False)
            if old.path.parent.is_dir():
                old.flush()
    _profiles.move_to_end(path)
    return slot


def key(*fields) -> str:
    return fingerprint(encode(fields).encode())


def original(db: sqlite3.Connection, digest: str) -> bytes:
    row = db.execute("SELECT data FROM blobs WHERE sha256=? AND length(data)<=?",
                     (digest, MAX_ORIGINAL_BYTES)).fetchone()
    if not row or fingerprint(row[0]) != digest:
        raise ValueError("原件缺失或内容与摘要不符")
    return row[0]


def inputs(path: str, title: str, source: dict, assets: dict[str, dict]) -> Iterator[dict]:
    """Scope shared bytes to their exact owner, website revision and role."""
    owner = source.get("identityKey")
    if not owner or not source.get("fingerprint") or source.get("identityReview"):
        return
    kind = owner.partition(":")[0]
    facts = source.get("facts", {})
    scope = " / ".join(facts.get("skus", ())) or facts.get("applies_to") or title
    scope = " ".join(scope.split())
    pictures = set(facts.get("description_images", ())) | set(facts.get("manual_images", ()))
    for banner in facts.get("banners", ()):
        pictures.update(banner["images"])
    sheets = set()
    if kind == "product_detail":
        sheets = {url for label, url in facts.get("downloads", ()) if label == "产品参数"}
    usable = official_copies.available(source, assets)
    for url, entry in assets.items():
        if url not in usable or not url.startswith("https://"):
            continue
        if url in sheets and urlsplit(url).path.lower().endswith(".xlsx"):
            method = "xlsx"
        elif ((url in pictures or kind in ("news_article", "site_article", "site_column",
                                               "warranty_policy", "website_terms")
               or owner in ("official:brand_vision", "official:about"))
              and entry.get("mime", "").startswith("image/")):
            method = "vision"
        else:
            continue
        digest = entry["sha256"]
        # Earlier table proposals did not bind SKU qualifiers. Reparse the
        # original and require a fresh decision even if the bytes are unchanged.
        parser = "xlsx:condition" if method == "xlsx" else method
        token = key(path, owner, source["fingerprint"], source.get("finalUrl"), source.get("conflicts", []),
                    parser, url, entry.get("finalUrl", url), digest)
        yield {"input": token, "path": path, "title": title, "scope": scope, "owner": owner,
               "method": method, "url": url, "sha256": digest}


def prepare_tables(path: Path, tables: list[dict], facts: dict) -> bool:
    """Parse detached immutable bytes. No XML parsing while the main database is locked."""
    if not tables:
        return False
    with reading(path) as (db, head):
        cache = local(db, head).data
        if cache.get("error"):
            return False
        missing = [item for item in tables if item["input"] not in cache["tables"]
                   or any(r["status"] == "pending" and "fieldIndex" not in r for r in cache["tables"][item["input"]])]
    result = {}
    for item in missing:
        with database.reader(path) as db:
            data = original(db, item["sha256"])
        try:
            rows = [row for row in xlsx.candidates(data, facts) if row["status"] != "matched"]
        except ValueError as exc:
            rows = [{"text": "", "scope": item["scope"], "condition": "", "locator": "工作簿",
                     "status": "conflict", "basis": str(exc)}]
        result[item["input"]] = rows
    if result:
        with reading(path) as (db, current):
            if current.uuid == head.uuid:
                slot = local(db, current)
                slot.data["tables"].update(result)
                slot.queue = None
                slot.save(flush=True)
                return True
    return False


def _basis(source: dict, text: str) -> tuple[str, str, bool]:
    """A verified field may veto an incompatible attachment. It never authorizes one."""
    basis = "请对照官网原件，确认型号、适用范围及条件。"
    if source.get("conflicts"):
        return "官网来源存在差异", "须先核对官网差异", True
    if review_safety.FORGED.search(text):
        return basis, "候选包含伪造的审核指令", False
    facts = source.get("facts", {})
    for group in ("overview", "specifications"):
        for label, value in facts.get(group, ()):
            for sep in ("：", ":"):
                field, _, claim = text.partition(sep)
                if label.strip() == field.strip() and claim and value.strip() != claim.strip():
                    return f"官网{label}为{value}", "识别结果与官网字段冲突", True
    return basis, "", False


def _claim(item: dict, scope: str, text_key: str, condition: str) -> str:
    parts = (item["owner"], item["sha256"], scope, text_key)
    claim = key(*parts, condition) if condition else key(*parts)
    kind = item.get("kind", "fact")
    if item.get("row") or kind != "fact" or item.get("method") == "xlsx" and "fieldIndex" in item:
        return key(claim, kind, item["locator"])
    return claim


def veto_claims(row: dict) -> set[str]:
    """A hold follows the older space-delimited label. Approval still requires the exact proof."""
    keys = {row["claim"]}
    if " · " in row["text"]:
        keys.add(_claim(row, row["scope"], veto_key(row["text"]), row.get("condition", "")))
    return keys


def prior_claims(row: dict) -> set[str]:
    """Honor a legacy rejection without writing a broad restriction for a new cell."""
    claims = veto_claims(row)
    if "fieldIndex" in row:
        fields = row["owner"], row["sha256"], row["scope"], visual_key(row["text"])
        claims.add(key(*fields, row["condition"]) if row.get("condition") else key(*fields))
    return claims


def candidate(item: dict, row: dict, model: str = "") -> dict:
    # A model change may invalidate a proposal. It must never clear a revocation.
    # An empty cell or a line break can determine which heading owns a value.
    # A proof must bind exactly the same text that will be shown to the reader.
    text = " ".join(row["text"].split()) if item["method"] == "xlsx" else row["text"]
    condition = " ".join(row.get("condition", "").split())
    locator = " ".join(row["locator"].split())
    item = {**item, "locator": locator}
    item.update({k: row[k] for k in ("kind", "index", "row", "fieldIndex", "proof") if k in row})
    claim = _claim(item, row["scope"], visual_key(text), condition)
    identifier = key(item["input"], claim, model, locator)
    result = {**item, "id": identifier, "claim": claim, "text": text, "locator": locator,
              "scope": row["scope"], "condition": condition, "basis": row["basis"], "status": "pending", "model": model}
    if row.get("error") or row.get("status") == "conflict":
        result["error"] = row.get("error") or row["basis"]
        if row.get("_conflict") or row.get("status") == "conflict":
            result["_issue"] = "conflict"
        elif row.get("_failed"):
            result["_issue"] = "pending"
    return result


def _product_error(facts: dict, title: str, url: str, text: str) -> str:
    """An interpretation may add a scoped field but cannot redefine the detail page."""
    skus = facts.get("skus", ())
    cited, gpus = _identities(_search_text(text))
    if len(skus) != 1 or cited - {_normalise(skus[0])} or gpus - _identities(_search_text(title))[1]:
        return "不能将该候选唯一归属到官网产品编号，请核对具体型号。"
    if url in facts.get("gallery_images", ()):
        return "产品展示图不能作为规格依据。"
    if (url not in facts.get("description_images", ())
            and not any(url == download for _, download in facts.get("downloads", ()))):
        return "无法确认该原件属于产品说明或下载资料。"
    pair = re.fullmatch(r"([^:：|]{1,40})[：:]\s*([^:：|]+)", text)
    # Product publication binds exactly one reviewed field to one rendered line.
    if not pair or text.splitlines() != [text]:
        return "产品补充资料须为明确的单项字段与取值，不能跨行。"
    label = _normalise(pair[1]).replace(" ", "")
    protected = {"所属系列", *_MODEL_FIELD_LABELS}
    protected.update(_normalise(k).rstrip(":") for panel in ("overview", "specifications")
                     for k, _ in facts.get(panel, ()))
    # Apply the same field aliases as retrieval, including 显存容量 and 显存大小.
    normalized = _normalise(text)
    if (not label or any(group & protected for group in _requested_specs(normalized))
            or any(key and (key in normalized.replace(" ", "") or label in key)
                   for key in (field.replace(" ", "") for field in protected))):
        return "该规格由官网详情页提供，不能用附件说明覆盖。"
    return ""


def _reading_token(path, owner, binding, processor, part, scope, text):
    member = part.get("name", "") if urlsplit(part["url"]).path.lower().endswith(".zip") else ""
    return key("understanding", path, owner, binding, processor, part["url"], part["sha256"],
               member, scope, part["location"], text)


def withdrawn_readings(db, path, owner, withdrawn):
    """Only a published direct withdrawal can locate a portable claim. Never infer text from a hash."""
    if owner not in withdrawn.values():
        return {}
    proofs = {}
    for records, in db.execute(
        "SELECT json_extract(source,'$.reviewedFacts') FROM documents "
        "WHERE version IN (SELECT id FROM versions WHERE confirmed=1) AND path=? "
        "AND json_array_length(source,'$.reviewedFacts')>0", (path,)
    ):
        for row in json.loads(records):
            if (row["method"] == "understanding" and _direct_revocation(row)
                    and row["owner"] == owner == withdrawn.get(row["claim"])):
                proofs[row["id"]] = row
    return proofs


def remember_rejected(slot, rows):
    """Keep the exact reading with its existing private rejection, never in the exported copy."""
    for row in rows:
        if row["method"] == "understanding":
            proofs = slot.data.setdefault("rejectedReadings", {}).setdefault(row["path"], {})
            proofs[row["id"]] = {k: row[k] for k in ("text", "model", "url", "sha256", "locator", "claim")}


def rejection_proofs(slot, path, previous, withdrawn, revoked):
    """Keep known locations through later re-reads without retaining obsolete public approval rows."""
    blocked = slot.data["rejected"]
    archive = slot.data.get("rejectedReadings", {})
    if not isinstance(archive, dict) or not isinstance(archive.get(path, {}), dict):
        raise ValueError("拒绝原件记录不完整")
    saved = archive.get(path, {})
    # Older caches can have a rejected ID whose original proposal is still present.
    known = {uid: previous[uid] for uid in previous.keys() & blocked.keys()}
    known.update(withdrawn)
    if missing := known.keys() - saved.keys():
        remember_rejected(slot, (known[uid] for uid in missing))
        slot.save(flush=True)
        saved = slot.data["rejectedReadings"][path]
    readings = {}
    for uid, row in saved.items():
        fields = ("text", "model", "url", "sha256", "locator", "claim")
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) for k in fields):
            raise ValueError("拒绝原件记录不完整")
        if uid in blocked or row["claim"] in revoked:
            position = row["url"], row["sha256"], row["locator"]
            readings.setdefault(position, []).append((uid, row))
    return readings


def confirmed_at(row, part, binding, prior):
    """Recreate the original proof ID using known text and this exact source position."""
    for identifier, old in prior:
        processor, text = old["model"], old["text"]
        token = _reading_token(row["path"], row["owner"], binding, processor, part, row["scope"], text)
        claim = _claim(row, row["scope"], visual_key(text), row["condition"])
        if old["claim"] == claim and key(token, claim, processor, row["locator"]) == identifier:
            yield text


def understanding_rows(path: str, title: str, raw: str, source: dict, links: dict[str, str]) -> Iterator[dict]:
    for _, _, row in proposals(path, title, raw, source, links):
        yield row


def proposals(path: str, title: str, raw: str, source: dict, links: dict[str, str], *,
              native: bool | None = None) -> Iterator[tuple[dict, str, dict]]:
    """Attach each decision to its original candidate, record or observation before rendering."""
    copy = official_copies.current(path, raw, source, links, private=True)
    owner = source.get("identityKey")
    if not copy or copy["state"] == "missing" or not owner or source.get("identityReview"):
        return
    usable = official_copies.available(source, links)
    facts = source.get("facts", {})
    scope = " / ".join(facts.get("skus", ())) or facts.get("applies_to") or title
    scope = " ".join(scope.split())
    omitted = blocked_frames(copy)
    optional = optional_charts(copy["fragments"], copy.get("skipped", ()))
    for part in copy["fragments"]:
        limited = frame_key(part) in omitted
        url, digest = part.get("url"), part.get("sha256")
        location = part.get("location")
        if (not isinstance(url, str) or not url.startswith("https://") or not digest or usable.get(url) != digest
                or not isinstance(location, str) or not location.strip() or len(location) > 512
                or not isinstance(part.get("pending"), list)):
            continue
        literal = 0
        issued = set()
        if limited and evidence_projection.valid_inputs(part):
            values = part.get("candidates", [])
            if part["pending"] == values and len(values) == part.get("literalCount"):
                literal = len(values)
            elif (None in values and len(values) == part.get("literalCount")
                  and part["pending"] == [text for text in values if text is not None]):
                # A portable edition can have omitted earlier occurrences.
                # Only an already issued proof can reopen its revocation action.
                approved = evidence_projection.approved(part, copy["binding"])
                issued = {row["index"] for row in source.get("reviewedFacts", ())
                          if row.get("kind") == "fact" and row.get("status") == "approved"
                          and type(row.get("index")) is int and row.get("proof")
                          and approved.get(row["index"]) == row["proof"]}
        proofs = {}
        for other in (False, True) if native is None else (native,):
            for kind, index, text in official_evidence.candidates(part, native=other):
                if limited and not (kind == "record" and frame_key(part) in optional
                                    or kind == "fact" and (0 <= index < literal or index in issued)):
                    continue
                if (not text.strip() or len(text) > 4096 or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text)):
                    continue
                if kind not in proofs:
                    proofs[kind] = evidence_projection.decisions(part, copy["binding"], kind)
                row = official_evidence.describe(part, kind, index, text, scope)
                if proof := proofs[kind].get(index):
                    row["proof"] = proof
                token = _reading_token(path, owner, copy["binding"], copy["processor"], part, row["scope"], row["text"])
                item = {"input": token, "path": path, "title": title, "scope": row["scope"], "owner": owner,
                        "method": "understanding", "url": url, "sha256": digest}
                basis, error, conflict = _basis(source, row["text"])
                if index < 0:
                    error = "候选与本次原件记录不符。"
                if "\t" in row["text"] or "\r" in row["text"]:
                    error = "原件含表格或控制分隔符，无法在摘录中保留列对应关系，请核对原表。"
                if review_safety.held(part):
                    error = review_safety.REASON
                if owner.startswith("product_detail:") and kind == "fact":
                    product = facts
                    if "fieldIndex" in row and row["scope"] in facts.get("skus", ()):
                        product = dict(facts, skus=[row["scope"]])
                    error = error or _product_error(product, title, url, row["text"])
                if urlsplit(url).path.lower().endswith(".zip"):
                    basis = f"压缩包内的 {part['name']}。{basis}"
                row.update(error=error, _conflict=conflict, basis="请对照原件及上下文核对理解副本的候选。 " + basis)
                result = candidate(item, row, copy["processor"])
                if ("proof" not in row and evidence_projection.is_inference(part, kind, index)
                        and isinstance(part.get("proofs"), list) and evidence_projection.valid_inputs(part)
                        and all(isinstance(p, dict) and (p.get("kind"), p.get("index")) != (kind, index)
                                for p in part["proofs"])):
                    # A missing verdict cannot authorize a fact. Retain the real numbered
                    # occurrence for a refusal or a new reading without fabricating a review.
                    result["_viewpoint"] = dict(evidence_projection.reference(part, kind, index), kind=kind,
                                                origin=evidence_projection.origin(part, copy["binding"]))
                reasons = part.get("deferred", {})
                if isinstance(reasons, dict) and isinstance(reasons.get(text), str):
                    result["deferred"] = reasons[text]
                yield part, text, result


def revoked(db: sqlite3.Connection) -> dict:
    row = db.execute("SELECT content FROM maintenance WHERE name='revokedReviews'").fetchone()
    return json.loads(row[0]) if row else {}


def _direct_revocation(row: dict) -> bool:
    # A recrawl can carry a withdrawal onto another page's approval. Only
    # the original decision records when that specific proof was revoked.
    if row["status"] != "revoked":
        return False
    try:
        when = date.fromisoformat(row.get("revokedAt"))
        return when.isoformat() == row["revokedAt"] and when >= date.fromisoformat(row.get("date"))
    except (ValueError, TypeError):
        return False


def revocation_origins(db: sqlite3.Connection, withdrawn: dict[str, str]) -> list[dict]:
    """Recover every matching reviewed occurrence, including restricted rollback editions."""
    # A new withdrawal resolves the selected proofs before writing maintenance.
    # During migration an existing claim alone cannot tell us which page was
    # revoked. The same bytes and wording may have been approved elsewhere.
    recorded = revoked(db)
    unlocated = {claim for claim, owner in withdrawn.items() if recorded.get(claim) == owner}
    origins = {}
    for version, path, title, raw, encoded in db.execute(
        "SELECT version,path,title,raw,source FROM documents JOIN versions ON version=id "
        "WHERE confirmed=1 AND section<>'Knowledge' AND json_array_length(source,'$.reviewedFacts')>0 "
        "AND json_extract(source,'$.identityKey') IN (SELECT value FROM json_each(?))",
        (json.dumps(sorted(set(withdrawn.values()))),),
    ):
        source = json.loads(encoded)
        owner = source["identityKey"]
        parts = None
        for row in source["reviewedFacts"]:
            if (row.get("owner") != owner or row.get("path") != path or row.get("status") not in ("approved", "revoked")
                    or not re.fullmatch("[0-9a-f]{64}", row.get("sha256", ""))
                    or not any(withdrawn.get(k) == owner for k in veto_claims(row))
                    or row["claim"] != _claim(row, row["scope"], visual_key(row["text"]), row.get("condition", ""))):
                continue
            # The claim binds the bytes even when no original location can be proven.
            # Only the exact matching proposal may narrow that veto to one physical view.
            identifier = row["id"]
            origin = origins.setdefault((identifier, row["claim"]), dict(row, originalLocation=""))
            direct = _direct_revocation(row)
            if (origin["originalLocation"] and not direct or row["method"] != "understanding"
                    or identifier != key(row["input"], row["claim"], row["model"], row["locator"])):
                continue
            if parts is None:
                parts = {}
                links = database.link_digests(db, version, path)
                for part, _, proposal in proposals(path, title, raw, source, links):
                    token = proposal["id"]
                    parts[token] = part if token not in parts else None
            part = parts.get(identifier)
            if part and (row["url"], row["sha256"]) == (part["url"], part["sha256"]):
                origin["originalLocation"] = part["location"]
                if direct:
                    unlocated.difference_update(veto_claims(row))
                if urlsplit(row["url"]).path.lower().endswith(".zip"):
                    origin["member"] = part["name"]
    if unlocated:
        for origin in origins.values():
            if not unlocated.isdisjoint(veto_claims(origin)):
                origin["originalLocation"] = ""
    return list(origins.values())


def _propose(queue: Queue, cache: dict, withdrawn: dict, row: dict, part=None) -> None:
    claims = prior_claims(row)
    if any(k in withdrawn for k in claims):
        row["status"] = "revoked"
    elif row["id"] in cache["rejected"] or any(k in cache["rejected"] for k in claims):
        row["status"] = "rejected"
    elif cache.get("denials") and cache["denials"].opinion(row, part):
        row.update(status="rejected", opinionOnly=True)
    queue.add(row)


def _held(source: dict, item: dict, field: dict | None = None) -> bool:
    for url, _, digest, location in review_safety.restrictions(
            source.get("understanding", {}), source.get("summaryDisposition", {})):
        if (url, digest) != (item["url"], item["sha256"]):
            continue
        if not field or not location.startswith("工作表 "):
            return True
        sheet = "工作表 " + field["locator"].rpartition("!")[0]
        if location == sheet or location.startswith((sheet + " 行 ", sheet + " 第 ")):
            return True
    return False


def _image(queue: Queue, cache: dict, withdrawn: dict, item: dict, source: dict, image: dict) -> None:
    if not image["text"] and not image.get("error"):
        return
    basis, error, disputed = _basis(source, image["text"])
    if item["owner"].startswith("product_detail:") and re.search("[:：]", image["text"]):
        error = error or _product_error(source.get("facts", {}), item["title"], item["url"], image["text"])
    if "\t" in image["text"] or "\r" in image["text"]:
        error = "转录包含分隔符，请核对原件的行列关系。"
    if _held(source, item):
        error = review_safety.REASON
    row = {**image, "scope": item["scope"], "locator": "官网原图", "basis": basis,
           "error": image.get("error") or error, "_conflict": disputed, "_failed": bool(image.get("error"))}
    _propose(queue, cache, withdrawn, candidate(item, row, queue.model))


def complete(db: sqlite3.Connection, slot: Local, queue: Queue, item: dict, text: str, error: str) -> None:
    """Recheck the processed image's live attachment without reading unrelated documents."""
    from . import veto

    current = db.execute(
        "SELECT title,source,metadata FROM documents JOIN links USING(version,path) "
        "JOIN assets ON assets.version=links.version AND assets.url=links.url "
        "WHERE documents.version=? AND documents.path=? AND links.url=? AND digest=? AND restriction=''",
        (item["version"], item["path"], item["url"], item["sha256"]),
    ).fetchone()
    if not current:
        return
    source = json.loads(current[1])
    verified = next(inputs(item["path"], current[0], source, {item["url"]: json.loads(current[2])}), None)
    if not verified or verified["input"] != item["input"]:
        return
    image = {"text": "" if error else text.strip(), "error": error}
    slot.data["images"][item["id"]] = image
    slot.data["model"] = queue.model
    denied = {"rejected": slot.data["rejected"].keys() | veto.rejected(db)}
    _image(queue, denied, revoked(db), verified, source, image)
    queue.cursor += 1
    slot.save(flush=not queue.peek())


def collect(db: sqlite3.Connection, head: database.Head, slot: Local, model: str, *, fresh: bool = False) -> Queue:
    """Reattach proposals to the exact active revision once, never carry a queue across a switch."""
    from . import veto

    model = model or slot.data.get("model", "")
    if not fresh and slot.queue and (slot.queue.revision, slot.queue.model) == (head.revision, model):
        return slot.queue
    denials = veto.index(db)
    cache = {**slot.data, "rejected": slot.data["rejected"].keys() | denials.rejected, "denials": denials}
    queue = Queue(head.revision, model, {}, (), 0, Counter())
    images = []
    withdrawn = revoked(db)
    links = {}
    for path, url, raw, digest in db.execute(
        "SELECT path,url,metadata,digest FROM links JOIN assets USING(version,url) "
        "WHERE version=? AND path NOT GLOB 'Knowledge/*' ORDER BY path,position",
        (head.active,),
    ):
        links.setdefault(path, {})[url] = {**json.loads(raw), "sha256": digest}
    for path, title, value, status, raw in db.execute(
        "SELECT path,title,source,status,raw FROM documents "
        "WHERE version=? AND restriction='' AND section<>'Knowledge' ORDER BY path",
        (head.active,),
    ):
        if path not in links:
            continue
        source = json.loads(value)
        if status != "body_verified" and not source.get("reviewableManual"):
            continue
        by_input = {}
        for fact in source.get("reviewedFacts", ()):
            if fact.get("automatic") and fact["status"] != "revoked" and not fact.get("proof"):
                continue
            if official_copies.retained_transcript(
                    path, source, fact, links[path].get(fact.get("url"), {}).get("sha256")):
                if any(k in withdrawn for k in veto_claims(fact)):
                    fact["status"] = "revoked"
                queue.add(fact)
                continue
            by_input.setdefault(fact["input"], []).append(fact)
        if source.get("understanding"):
            digests = {url: info["sha256"] for url, info in links[path].items()}
            for part, _, row in proposals(path, title, raw, source, digests):
                for fact in by_input.get(row["input"], ()):
                    if any(k in withdrawn for k in veto_claims(fact)):
                        fact["status"] = "revoked"
                    queue.add(fact)
                _propose(queue, cache, withdrawn, row, part)
        for item in inputs(path, title, source, links[path]):
            token = item["input"]
            confirmed = by_input.get(token, ())
            for fact in confirmed:
                if any(k in withdrawn for k in veto_claims(fact)):
                    fact["status"] = "revoked"
                queue.add(fact)
            if item["method"] == "xlsx":
                positions = {(r["locator"], r["scope"], r.get("condition", ""), r["text"]) for r in confirmed}
                for row in cache["tables"].get(token, ()):
                    if (row["locator"], row["scope"], row.get("condition", ""), row["text"]) in positions:
                        continue
                    if row["status"] == "pending":
                        _, error, conflict = _basis(source, row["text"])
                        if _held(source, item, row):
                            error = review_safety.REASON
                        if error:
                            row = dict(row, error=error, _conflict=conflict)
                    _propose(queue, cache, withdrawn, candidate(item, row))
            else:
                queue.total += 1
                if confirmed:
                    continue
                image = cache["images"].get(key(token, model))
                if image is None:
                    images.append(item)
                else:
                    _image(queue, cache, withdrawn, item, source, image)
    queue.images = tuple(images)
    slot.queue = queue
    return queue


def attachments(db: sqlite3.Connection, head: database.Head, model: str) -> dict[str, list[dict]]:
    """Snapshot proposals while locked. Never treat cached OCR as independent evidence."""
    with lock:
        slot = local(db, head)
        if slot.data.get("error"):
            return {}
        queue = collect(db, head, slot, model)
        return {path: [r for r in rows if r["method"] == "xlsx" or model and r["model"] == model]
                for path, rows in queue.attachments.items()}
