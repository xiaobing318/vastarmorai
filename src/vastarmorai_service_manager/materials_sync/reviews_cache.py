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

from vastarmorai_mcp_materials import database, official_copies, vector_store
from vastarmorai_mcp_materials.evidence import _requested_specs
from vastarmorai_mcp_materials.knowledge_metrics import veto_key, visual_key
from vastarmorai_mcp_materials.terms import _MODEL_FIELD_LABELS, _identities, _normalise, _search_text
from vastarmorai_mcp_runtime.paths import checked_path

from .. import state
from . import xlsx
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


@dataclass
class Queue:
    revision: str
    model: str
    items: dict[str, dict]
    images: tuple[dict, ...]
    total: int
    counts: Counter
    cursor: int = 0

    def peek(self) -> dict | None:
        return self.images[self.cursor] if self.cursor < len(self.images) else None

    def add(self, row: dict) -> None:
        if row["id"] not in self.items:
            self.items[row["id"]] = row
            self.counts[row["status"]] += 1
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
    blocked = set(source.get("pageAssets", ())) | set(source.get("withdrawn", ()))
    for url, entry in assets.items():
        if url in blocked or not url.startswith("https://"):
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


def prepare_tables(path: Path, tables: list[dict], facts: dict) -> None:
    """Parse detached immutable bytes. No XML parsing while the main database is locked."""
    if not tables:
        return
    with reading(path) as (db, head):
        cache = local(db, head).data
        if cache.get("error"):
            return
        missing = [item for item in tables if item["input"] not in cache["tables"]]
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
                slot.save()


def vision_basis(source: dict, text: str) -> tuple[str, bool, str]:
    """Only a complete matching statement or labelled field can independently confirm an image."""
    if not text:
        return "", False, ""
    if source.get("conflicts"):
        return "官网来源存在差异", False, "须先核对官网差异"
    facts = source.get("facts", {})
    exact = False
    for group in ("overview", "specifications"):
        for label, value in facts.get(group, ()):
            for sep in ("：", ":"):
                field, _, claim = text.partition(sep)
                if label.strip() == field.strip() and claim:
                    if value.strip() != claim.strip():
                        return f"官网{label}为{value}", False, "识别结果与官网字段冲突"
                    exact = True
    if exact or (len(text) >= 5 and text in source.get("officialText", "").splitlines()):
        return "与该资料官网正文中的完整表述一致", True, ""
    return "请逐字对照官网原件，确认型号、适用范围及条件。", False, ""


def _claim(item: dict, scope: str, text_key: str, condition: str) -> str:
    parts = (item["owner"], item["sha256"], scope, text_key)
    return key(*parts, condition) if condition else key(*parts)


def veto_claims(row: dict) -> set[str]:
    """A hold follows the older space-delimited label. Approval still requires the exact proof."""
    keys = {row["claim"]}
    if " · " in row["text"]:
        keys.add(_claim(row, row["scope"], veto_key(row["text"]), row.get("condition", "")))
    return keys


def candidate(item: dict, row: dict, model: str = "") -> dict:
    # A model change may invalidate a proposal. It must never clear a revocation.
    # An empty cell or a line break can determine which heading owns a value.
    # A proof must bind exactly the same text that will be shown to the reader.
    text = row["text"] if item["method"] == "understanding" else " ".join(row["text"].split())
    condition = " ".join(row.get("condition", "").split())
    claim = _claim(item, row["scope"], visual_key(text), condition)
    locator = " ".join(row["locator"].split())
    identifier = key(item["input"], claim, model, locator)
    result = {**item, "id": identifier, "claim": claim, "text": text, "locator": locator,
              "scope": row["scope"], "condition": condition, "basis": row["basis"], "status": "pending", "model": model}
    if row.get("error") or row.get("status") == "conflict":
        result["error"] = row.get("error") or row["basis"]
    if row.get("matched"):
        result["matched"] = True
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
    if not pair:
        return "产品补充资料须为明确的单项字段与取值。"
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


def understanding_rows(path: str, title: str, raw: str, source: dict, links: dict[str, str]) -> Iterator[dict]:
    for _, _, row in proposals(path, title, raw, source, links):
        yield row


def proposals(path: str, title: str, raw: str, source: dict, links: dict[str, str]) -> Iterator[tuple[dict, str, dict]]:
    """Only explicit, located proposals on the current page's own archived attachments."""
    copy = official_copies.current(path, raw, source, links, private=True)
    owner = source.get("identityKey")
    if not copy or copy["state"] == "missing" or not owner or source.get("identityReview"):
        return
    usable = official_copies.available(source, links)
    facts = source.get("facts", {})
    scope = " / ".join(facts.get("skus", ())) or facts.get("applies_to") or title
    scope = " ".join(scope.split())
    for part in copy["fragments"]:
        url, digest = part.get("url"), part.get("sha256")
        location = part.get("location")
        if (not isinstance(url, str) or not url.startswith("https://") or not digest or usable.get(url) != digest
                or not isinstance(location, str) or not location.strip() or len(location) > 512
                or not isinstance(part.get("pending"), list)):
            continue
        for original_text in part["pending"]:
            text = original_text
            if (not isinstance(text, str) or not text.strip() or len(text) > 600
                    or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text)):
                continue
            member = part.get("name", "") if urlsplit(url).path.lower().endswith(".zip") else ""
            token = key("understanding", path, owner, copy["binding"], copy["processor"],
                        url, digest, member, scope, location, text)
            item = {"input": token, "path": path, "title": title, "scope": scope, "owner": owner,
                    "method": "understanding", "url": url, "sha256": digest}
            # Never promote the model's reading by matching its own summary or a prior transcript.
            basis, _, error = vision_basis(source, text)
            if "\t" in text or "\r" in text:
                # Plain Markdown excerpts cannot unambiguously render empty table cells.
                error = "原件含表格或控制分隔符，无法在摘录中保留列对应关系，请核对原表。"
            if owner.startswith("product_detail:"):
                error = error or _product_error(facts, title, url, text)
            if member:
                basis = f"压缩包内的 {member}。{basis}"
            row = {"text": text, "scope": scope, "locator": location, "error": error,
                   "basis": "请对照原件及上下文核对理解副本的候选。 " + basis}
            result = candidate(item, row, copy["processor"])
            reason = part.get("deferred", {})
            if isinstance(reason, dict) and isinstance(reason.get(original_text), str):
                result["deferred"] = reason[original_text]
            yield part, original_text, result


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


def _propose(queue: Queue, cache: dict, withdrawn: dict, row: dict) -> None:
    claims = veto_claims(row)
    if any(k in withdrawn for k in claims):
        row["status"] = "revoked"
    elif row["id"] in cache["rejected"] or any(k in cache["rejected"] for k in claims):
        row["status"] = "rejected"
    queue.add(row)


def _image(queue: Queue, cache: dict, withdrawn: dict, item: dict, source: dict, image: dict) -> None:
    if not image["text"] and not image.get("error"):
        return
    basis, matched, conflict = vision_basis(source, image["text"])
    row = {**image, "scope": item["scope"], "locator": "官网原图", "basis": basis,
           "matched": matched, "error": image.get("error") or conflict}
    _propose(queue, cache, withdrawn, candidate(item, row, queue.model))


def complete(db: sqlite3.Connection, slot: Local, queue: Queue, item: dict, text: str, error: str) -> None:
    """Recheck the processed image's live attachment without reading unrelated documents."""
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
    _image(queue, slot.data, revoked(db), verified, source, image)
    queue.cursor += 1
    slot.save(flush=not queue.peek())


def collect(db: sqlite3.Connection, head: database.Head, slot: Local, model: str, *, fresh: bool = False) -> Queue:
    """Reattach proposals to the exact active revision once, never carry a queue across a switch."""
    model = model or slot.data.get("model", "")
    if not fresh and slot.queue and (slot.queue.revision, slot.queue.model) == (head.revision, model):
        return slot.queue
    cache = slot.data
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
            by_input.setdefault(fact["input"], []).append(fact)
        if source.get("understanding"):
            digests = {url: info["sha256"] for url, info in links[path].items()}
            for row in understanding_rows(path, title, raw, source, digests):
                for fact in by_input.get(row["input"], ()):
                    if any(k in withdrawn for k in veto_claims(fact)):
                        fact["status"] = "revoked"
                    queue.add(fact)
                _propose(queue, cache, withdrawn, row)
        for item in inputs(path, title, source, links[path]):
            token = item["input"]
            confirmed = by_input.get(token, ())
            for fact in confirmed:
                if any(k in withdrawn for k in veto_claims(fact)):
                    fact["status"] = "revoked"
                queue.add(fact)
            if item["method"] == "xlsx":
                for row in cache["tables"].get(token, ()):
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
