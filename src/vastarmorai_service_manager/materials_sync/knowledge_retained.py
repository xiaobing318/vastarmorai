"""Non-authorizing frame decisions bound to verified, published manual originals."""

from __future__ import annotations

import json
import re

from vastarmorai_mcp_materials import database, evidence_projection as proof, manual_frames
from vastarmorai_mcp_materials.fragment_scope import frame_key

from . import catalog, knowledge_decisions, review_safety
from .pipeline import markdown_history
from .schema import encode, fingerprint


RECORD = "manualRetainedSafety"
SCHEMA = """CREATE TABLE IF NOT EXISTS retained_safety(
    original TEXT, frame TEXT, verdict TEXT NOT NULL CHECK(verdict IN ('unknown','blocked')),
    PRIMARY KEY(original,frame)) STRICT"""
_DIGEST = re.compile("[0-9a-f]{64}")


def _original(item):
    # The edition stamp changes on review and compensation. Neither changes these bytes.
    attachments = [[r["name"], r["digest"]] for r in item.get("relatedDigests", ())]
    return fingerprint(encode([item["id"], item["dataset"], item["name"], item["digest"], attachments]).encode())


def same(item, published):
    return (item["expectedStamp"] == published["stamp"]
            and all(item.get(key) == published[key] for key in ("id", "dataset", "name", "digest"))
            and item.get("relatedDigests", []) == published["relatedDigests"])


def _frame(layout, key):
    return fingerprint(encode([layout, *key]).encode())


def _outline(item, load_original):
    """Reopen only the source order and roles, without interpreting or granting any pixels."""
    from .knowledge_files import iter_fragments
    from .knowledge_frames import Reader
    from .knowledge_projection import layout_id

    def read(digest):
        data = load_original(digest)
        if fingerprint(data) != digest:
            raise ValueError("录入原件或附件摘要不符")
        return data

    data = read(item["digest"])
    related = {a["name"]: read(a["digest"]) for a in item["relatedDigests"]}
    frames = None
    if manual_frames.references(item):
        frames = Reader(item["frameSet"], lambda _, digest: read(digest))
    outline = list(iter_fragments(item["name"], data, related, outline=True, outline_text=True,
                                  manual=True, frames=frames))
    return layout_id(item["digest"], item["relatedDigests"], outline, frames), outline


def original_only(item):
    return (item.get("state") in ("pending", "skipped") and not item["fragments"] and not item.get("skipLayout")
            and not item.get("skipped") and not item.get("skipDetails"))


def sites(item, *, load_original, reopen=False, positions=None):
    """Relate each frame hash to one physical location on the same ordered original."""
    layout = item.get("skipLayout")
    if not layout:
        if not reopen or not original_only(item):
            return {}
        layout, outline = _outline(item, load_original)
        item = dict(item, fragments=outline, skipLayout=layout)
    sealed = {}
    if positions is None:
        positions = knowledge_decisions._sealed_positions(item, load_original=load_original)
    for frame, position in positions:
        if sealed.setdefault(frame, position) != position:
            raise ValueError("原件画面位置不唯一")
    frames = {frame_key(p) for p in (*item["fragments"], *item.get("skipDetails", ()))}
    result = {}
    for frame in frames:
        token = _frame(layout, frame)
        # Plain text and unsealed fragments require an exact layout match.
        site = proof.digest(["sealed", sealed[frame]]) if frame in sealed else token
        result[frame] = token, site
    if len({site for _, site in result.values()}) != len(result):
        raise ValueError("原件画面位置不唯一")
    return result


def store(db, rows):
    db.executemany("INSERT INTO retained_safety VALUES(?,?,?) ON CONFLICT(original,frame) DO UPDATE "
                   "SET verdict=excluded.verdict WHERE verdict='unknown'", rows)


def remember(db, published, result):
    if not published or not (layout := result.get("skipLayout")):
        return
    # A retained edition has no new text to publish. Only the actual holds survive cleanup.
    original = _original(published)
    store(db, ((original, _frame(layout, key), verdict)
               for key, verdict in review_safety.restrictions(result).items()))


class Capture:
    """One verified source per reading. Only new decisions cross each checkpoint boundary."""

    def __init__(self, published, item):
        self.changes = {}
        self.published = published
        if published:
            links = [{"name": name, "digest": fingerprint(data)} for name, data in item["related"].items()]
            if (not same({**item, "relatedDigests": links}, published)
                    or fingerprint(item["data"]) != published["digest"]):
                raise catalog.StaleRevision("原件或附件已变化")
            self.original = _original(published)

    def observe(self, source, verdict):
        if self.published and verdict in ("blocked", "unknown"):
            key = frame_key(source)
            if self.changes.get(key) != "blocked":
                self.changes[key] = verdict

    def flush(self, repository, layout):
        if not self.changes:
            return ()
        # Never take a publication reader while holding the private queue.
        if repository.head().revision != self.published["revision"]:
            from .knowledge_store import entry

            current = entry(repository, self.published["id"])
            if (current["stamp"], current["restriction"]) != (
                    self.published["stamp"], self.published["restriction"]):
                raise catalog.StaleRevision("原件或审核状态已变化")
            self.published = current
        rows = [(self.original, _frame(layout, key), value) for key, value in self.changes.items()]
        self.changes.clear()
        return rows


def _merge(rows, key, verdict):
    if not _DIGEST.fullmatch(key) or verdict not in ("unknown", "blocked"):
        raise ValueError("保旧资料的安全记录无效")
    if rows.get(key) != "blocked":
        rows[key] = verdict


def _checked(rows):
    if not isinstance(rows, dict):
        raise ValueError("保旧资料的安全记录无效")
    result = {}
    for key, verdict in rows.items():
        _merge(result, key, verdict)
    return result


class _History(dict):
    """One revision for both the layout-bound and the durable physical restrictions."""

    def __init__(self, db):
        from . import veto

        records = veto._read(db, RECORD)
        if not isinstance(records, dict):
            raise ValueError("保旧资料的安全记录无效")
        super().__init__(records)
        self.revision = database.read_head(db).revision
        self.safety = veto.index(db).safety


class PhysicalLimits(dict):
    """Resolve physical denials against this reading's own verified outline."""

    def __init__(self, rows, original, physical):
        super().__init__(rows)
        self.original = original
        self.physical = physical

    def bind(self, item, load_original=None, *, checkpoint=False):
        from . import veto

        if _original(item) != self.original:
            raise ValueError("安全限制与录入原件不符")
        locations = sites(item, load_original=load_original)
        holds, missing = veto.safety_holds(item, self.physical, locations, load_original)
        if missing:
            if checkpoint:
                # A compact outline omits the text needed to distinguish slide XML passages.
                return False
            raise ValueError("资料安全限制无法对应到原件位置")
        for key, verdict in holds.items():
            _merge(self, locations[key][0], verdict)
        return True


def history(repository, owners):
    """Look up the target bytes even when an intervening replacement is serving."""
    with database.reader(repository.path) as db:
        records = _History(db)
        for item in knowledge_decisions.confirmed(db, owners, denials=True):
            if not item.get("skipLayout") or not (decisions := review_safety.restrictions(item)):
                continue
            original = _original(item)
            limited = records[original] = _checked(records.get(original, {}))
            for key, verdict in decisions.items():
                _merge(limited, _frame(item["skipLayout"], key), verdict)
    return records


def read(queue, published, history=None):
    if not published:
        return {}
    original = _original(published)
    if history is None:
        with database.reader(queue.repository.path) as db:
            history = _History(db)
    if not isinstance(history, dict):
        raise ValueError("保旧资料的安全记录无效")
    limits = _checked(history.get(original, {}))
    with queue._db() as db:
        for key, verdict in db.execute("SELECT frame,verdict FROM retained_safety WHERE original=?", (original,)):
            _merge(limits, key, verdict)
    if physical := getattr(history, "safety", {}).get(original):
        if "frameSet" in published:
            return PhysicalLimits(limits, original, physical)
        # Unsealed locations already use the layout-specific token.
        for token, verdict in physical.items():
            _merge(limits, token, verdict)
    return limits


def evidence(limits, layout, parts):
    if not limits or not layout:
        return {}
    frames = {}
    for part in parts:
        key = frame_key(part)
        if verdict := limits.get(_frame(layout, key)):
            frames[key] = verdict
    return {"_holds": review_safety.pack(frames)}


def covered(published, draft, limits):
    """An automatic refresh can retire only if the serving copy covers every frame hold."""
    pending = review_safety.restrictions(draft or {})
    if not (pending or limits):
        return True
    layout = published.get("skipLayout")
    if not layout or (pending and draft.get("skipLayout") != layout):
        return False
    issued = {_frame(layout, key): verdict for key, verdict in review_safety.restrictions(published).items()}
    return (all(issued.get(key) in ("blocked", value) for key, value in limits.items())
            and all(issued.get(_frame(layout, key)) in ("blocked", value) for key, value in pending.items()))


def seal(queue, published, item, history=None):
    """Check again after a restart, including a previously completed private draft."""
    if not published:
        return
    layout = item.get("skipLayout")
    parts = [*item["fragments"], *item.get("skipDetails", ())]
    limits = read(queue, published, history)
    if isinstance(limits, PhysicalLimits):
        source = knowledge_decisions.PublishedSafety(queue.repository.path)
        limits.bind(dict(published, skipLayout=layout, fragments=item["fragments"],
                         skipped=item.get("skipped", ()), skipDetails=item.get("skipDetails", ())),
                    source.loader(published, published.get("data")))
    saved = evidence(limits, layout, parts)
    if (layout and markdown_history.applicable(published)
            and (limits or published.get("skipLayout", layout) != layout)):
        data = published.get("data") or markdown_history.read(published, queue.repository.path)
        other = markdown_history.restrictions(published, layout, data, [published], limits)
        saved.setdefault("_holds", []).extend(other.get("_holds", ()))
    if published.get("skipLayout") == layout:
        saved.update(published)
    review_safety.seal(item, saved, manual=True)


def scope(copy, raw):
    records = json.loads(raw)
    if not isinstance(records, dict):
        raise ValueError("保旧资料的安全记录无效")
    retained = {}
    for uid, dataset, name, digest, links in copy.execute(
        "SELECT DISTINCT identity,json_extract(source,'$.knowledge.dataset'),json_extract(source,'$.knowledge.name'),"
        "json_extract(source,'$.knowledge.digest'),json_extract(source,'$.knowledge.relatedDigests') "
        "FROM documents JOIN identities USING(version,path) WHERE section='Knowledge'"
    ):
        original = _original(dict(id=uid, dataset=dataset, name=name, digest=digest, relatedDigests=json.loads(links)))
        if original not in retained:
            retained[original] = _checked(records.get(original, {}))
    return retained


def collect(db, retained, *, all_originals=False):
    """Only stopped replacement consumes the whole queue. Exports stay scoped to their editions."""
    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='retained_safety'").fetchone():
        for original, key, verdict in db.execute("SELECT original,frame,verdict FROM retained_safety"):
            if all_originals or original in retained:
                _merge(retained.setdefault(original, {}), key, verdict)


def drafts(db, *, job=None, batch=None):
    """Extract only verifiable restriction candidates from pre-upgrade checkpoints."""
    from .knowledge_projection import binding as _binding

    query = """SELECT action,item,checkpoint,frame_set FROM pieces JOIN jobs ON jobs.id=pieces.job
               WHERE changed=1 AND action IN ('enrich','reprocess','import')
               AND status IN ('running','queued','paused','failed') AND checkpoint IS NOT NULL
               AND (instr(checkpoint,'"blocked"') OR instr(checkpoint,'"unknown"'))"""
    args = ()
    if job is not None:
        query += " AND job=?"
        args = (job,)
    elif batch is not None:
        query += " AND job IN (SELECT job FROM batch_jobs WHERE batch=?)"
        args = (batch,)
    rows = {}
    for action, raw, saved, manifest in db.execute(query, args):
        item, draft = json.loads(raw), json.loads(saved)
        if manifest is not None:
            item["frameSet"] = json.loads(manifest)
        layout = draft.get("skipLayout")
        if (not layout or item.get("expected") != item.get("digest")
                or not item.get("expectedStamp") or draft.get("binding") != _binding(item)):
            continue
        if limits := review_safety.restrictions(draft):
            rows.setdefault(item["id"], []).append((item, action, layout, limits))
    return rows


def _positions(db, issued, layout):
    # A sealed layout includes ordered assets, all positions, text, visual and table roles.
    if issued.get("skipLayout") == layout:
        return ({frame_key(part) for part in issued["fragments"]} |
                {frame_key({"location": label}) for label in issued.get("skipped", ())})
    # Pending first editions may not yet have a layout. Rebuild once, without
    # borrowing any private interpretation or holding the queue transaction.
    from .knowledge_files import iter_fragments
    from .knowledge_frames import for_pair
    from .knowledge_projection import layout_id
    from .reviews_cache import original

    data = original(db, issued["digest"])
    assets = {a["name"]: original(db, a["digest"]) for a in issued["relatedDigests"]}
    frames = for_pair(db, issued)
    outline = list(iter_fragments(issued["name"], data, assets, outline=True, outline_text=True,
                                  manual=True, frames=frames))
    if layout_id(issued["digest"], issued["relatedDigests"], outline, frames) != layout:
        if not markdown_history.applicable(issued):
            return set()
        old, outline = markdown_history.edition(issued, data, legacy=True)
        if old != layout:
            return set()
    return {frame_key(part) for part in outline}


def recover(path, rows):
    if not rows:
        return
    checked = set()
    with database.reader(path) as db:
        for issued in knowledge_decisions.confirmed(db, rows):
            if issued["stamp"] in checked:
                continue
            checked.add(issued["stamp"])
            for item, action, layout, limits in rows.get(issued["id"], ()):
                if action != "import":
                    item = dict(item, relatedDigests=issued["relatedDigests"])
                if not same(item, issued):
                    continue
                original = _original(issued)
                for key in _positions(db, issued, layout) & limits.keys():
                    yield original, _frame(layout, key), limits[key]


def before_cancel(queue, **selection):
    with queue._db() as db:
        pending = drafts(db, **selection)
    return list(recover(queue.repository.path, pending))
