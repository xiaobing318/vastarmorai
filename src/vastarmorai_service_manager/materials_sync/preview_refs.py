"""Rebuild public excerpts from approved evidence, never from client-provided content."""

from __future__ import annotations

from dataclasses import dataclass
import json
import secrets
import threading
import time

from vastarmorai_mcp_materials import knowledge, knowledge_metrics, knowledge_previews, official_previews, preview_observations

from . import preview_policy, preview_raster, preview_store as store
from .catalog import StaleRevision


_CAPTIONS = {"image": "相关图片", "pdf": "相关页面", "table": "相关表格", "text": "正文摘录"}
_MAX_REFS = 10_000


@dataclass(frozen=True)
class Evidence:
    candidate: dict
    frame: store.Frame | None
    info: dict
    identity: str
    statement: str = ""
    context: str = ""

    def allowed(self, db):
        return self.frame is None or self.frame.allowed(db)


def _record_caption(row):
    # Put the workload first so narrow cards distinguish measurements of the same preset.
    parts = [row["split"]] if row["split"] else []
    parts.extend(f"{label} {row[key]}" for label, key in (("输入", "pp"), ("生成", "tg")) if row[key])
    parts.extend((f"{row['gpu']} ×{row['cards']}", f"并发 {row['concurrency']}",
                  knowledge_metrics.METRICS[row["metric"]][0], row["model"]))
    return " ".join(parts)


def _caption(snapshot, candidate, values, manual):
    if "text" in values:
        return values["text"]
    if "columns" in values:
        return " · ".join(filter(None, values["columns"]))
    if not manual:
        return official_previews.caption(snapshot, candidate)
    entry = snapshot.knowledge[candidate["owner"]]
    part = entry["fragments"][candidate["index"]]
    proof = candidate["proof"]
    if proof.get("excerpt"):
        return _CAPTIONS[candidate["kind"]]
    if "fact" in proof:
        return part["facts"][proof["fact"]]
    rows = (part["records"][i] for i in proof["records"])
    return " · ".join(dict.fromkeys(_record_caption(row) for row in rows))


def _resolve(state, candidate):
    if not isinstance(candidate, dict) or set(candidate) != {"owner", "index", "kind", "proof"}:
        return None
    owner, i, kind = candidate["owner"], candidate["index"], candidate["kind"]
    if (not isinstance(owner, str) or type(i) is not int or i < -1 or not isinstance(kind, str)
            or kind not in _CAPTIONS or not isinstance(candidate["proof"], dict) or (owner, i) in state.exclusions):
        return None
    manual = owner in state.snapshot.knowledge
    observed = "visual" in candidate["proof"]
    statement = ""
    if observed:
        if (kind != "image" or i < 0 or not manual and state.rejected is None):
            return None
        statement = preview_observations.resolve(state.snapshot, candidate)
        if not statement or len(statement) > 800 or not knowledge._public(statement):
            return None
        caption = statement.partition("。")[0]
        entry = (state.snapshot.knowledge if manual else state.snapshot.official)[owner]
        part = entry["fragments"][i]
        if part.get("observationModel") not in state.models:
            return None
        values = {}
    elif manual:
        values = knowledge_previews.resolve(state.snapshot.knowledge, candidate, exclusions=state.exclusions)
    elif state.rejected is not None:
        values = official_previews.resolve(state.snapshot, candidate)
    else:
        return None
    if values is None:
        return None
    if not observed:
        caption = " ".join(_caption(state.snapshot, candidate, values, manual).split())
    facts = []
    if not observed and kind == "image" and "records" not in candidate["proof"]:
        if manual:
            facts = knowledge_previews.picture_lines(state.snapshot.knowledge[owner], candidate, state.exclusions)
        else:
            facts = official_previews.context(state.snapshot, candidate)
        if not facts:
            return None
    if len(caption) > 96 or not knowledge._public(caption):
        caption = _CAPTIONS[kind]
    info = {"kind": kind, "source": "knowledge" if manual else "official", "caption": caption, **values}
    frame = None
    if kind in ("image", "pdf"):
        frame = state.frames.get((owner, i))
        if not state.model or not frame or frame.key in state.blocked:
            return None
        if frame.label.startswith("PDF 第 "):
            if kind != "pdf":
                return None
            info["page"] = int(frame.label.split()[2])
        elif kind == "pdf":
            return None
    if len(store.encode(info).encode()) > 256 * 1024:
        return None
    if frame and kind == "image" and not observed and "records" not in candidate["proof"]:
        # A text hit on a mixed picture must not bypass the query-time choice.
        # Resolve the illustration's own overview, even for a fact in a crop.
        entry = (state.snapshot.knowledge if manual else state.snapshot.official)[owner]
        part = entry["fragments"][frame.index]
        if part.get("observations"):
            if part.get("observationModel") not in state.models:
                return None
            lines = preview_observations.observations(part)
            proof = preview_observations._candidate(owner, frame.index, entry, part, list(range(len(lines))))
            statement = preview_observations.resolve(state.snapshot, proof)
            if not statement or not knowledge._public(statement):
                return None
    context = statement
    if facts and (statement or not all(map(knowledge_metrics.is_reading, facts))):
        # Do not cut a qualifying clause to fit the private comparison budget.
        # Shorter claims get priority so a long heading cannot starve a matching detail.
        for line in sorted(dict.fromkeys(facts), key=len):
            combined = line + ("。" + context if context else "")
            if len(combined) <= 800 and knowledge._public(combined):
                context = combined
        if not context:
            return None
    # A rollback can restore identical bytes and positions. Require a fresh reference for this activation.
    identity = store.fingerprint([state.revision, candidate, frame and frame.key, info, statement, context])
    return Evidence(candidate, frame, info, identity, statement, context)


def invalidate(intake, owners):
    """Retire every instance's manual references before activating a removal."""
    targets = tuple(set(owners))
    if not targets:
        return
    if any(not isinstance(owner, str) or len(owner) != 32 for owner in targets):
        raise ValueError("录入资料标识无效")
    with store.connection(intake, update=True) as db:
        preview_policy.invalidate_refs(db)
        # One pass regardless of upload and SQLite variable limits.
        db.execute("DELETE FROM preview_refs WHERE json_extract(candidate,'$.owner') "
                   "IN (SELECT value FROM json_each(?))", (store.encode(targets),))


def _issue(db, instance, item):
    ref = secrets.token_hex(16)
    saved = db.execute(
        "INSERT INTO preview_refs(instance,ref,identity,candidate,touched) VALUES(?,?,?,?,?) "
        "ON CONFLICT(instance,identity) DO UPDATE SET touched=excluded.touched RETURNING ref",
        (instance, ref, item.identity, store.encode(item.candidate), time.time_ns()),
    ).fetchone()
    return {"ref": saved[0], **{k: v for k, v in item.info.items() if k in ("kind", "source", "caption", "page")}}


def register(intake, instance, model, revision, candidates):
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 12:
        return []
    state = store.view(intake, revision, model)
    resolved = [(i, item) for i, c in enumerate(candidates) if (item := _resolve(state, c))]
    if not resolved:
        return []
    issued, seen, covered = [], set(), set()
    with store.connection(intake) as db:
        if not state.current(db):
            return []
        for index, item in resolved:
            unit = item.frame.key if item.frame else item.identity
            coverage = set(item.candidate["proof"].get("coverage", ()))
            if unit in seen or coverage and coverage <= covered or not item.allowed(db):
                continue
            heading = _issue(db, instance, item)
            if item.frame:
                heading["frame"] = item.frame.key
            if coverage:
                heading["projection"] = index
            if item.context:
                # Private, batch-relative association. Removed before the public tool result.
                heading["observation"] = index
                heading["statement"] = item.statement
            issued.append((heading, item))
            seen.add(unit)
            covered.update(coverage)
        if issued:
            db.execute("DELETE FROM preview_refs WHERE rowid IN (SELECT rowid FROM preview_refs WHERE instance=? "
                       "ORDER BY touched DESC LIMIT -1 OFFSET ?)", (instance, _MAX_REFS))
    if not issued or store.view(intake, revision, model) is not state:
        return []
    with store.connection(intake) as db:
        if not state.current(db):
            return []
        return [heading for heading, item in issued if item.allowed(db)]


def _lookup(intake, instance, model, ref, revision, *, touch=False):
    state = store.view(intake, revision, model)
    with store.connection(intake) as db:
        item = _entry(db, state, instance, ref)
        if touch:
            now = time.time_ns()
            db.execute("UPDATE preview_refs SET touched=? WHERE instance=? AND ref=? AND touched<?",
                       (now, instance, ref, now - 60_000_000_000))
        return item


def _entry(db, state, instance, ref):
    if not state.current(db):
        raise StaleRevision("资料引用已失效")
    row = db.execute("SELECT identity,candidate FROM preview_refs WHERE instance=? AND ref=?",
                     (instance, ref)).fetchone()
    if row:
        candidate = json.loads(row["candidate"])
        if not state.model and candidate["kind"] in ("image", "pdf"):
            raise RuntimeError("等待视觉模型就绪")
        item = _resolve(state, candidate)
        if item and item.identity == row["identity"] and item.allowed(db):
            return item
    raise StaleRevision("资料引用已失效")


def statements(intake, instance: str, model: str, revision: str, refs: list[str]) -> list[str]:
    """Keep model indices stable. A missing or revoked reference invalidates the batch."""
    if not model or not 1 <= len(refs) <= 12 or len(set(refs)) != len(refs):
        raise ValueError("图片引用无效")
    state = store.view(intake, revision, model)
    with store.connection(intake) as db:
        lines = []
        for ref in refs:
            item = _entry(db, state, instance, ref)
            lines.append(item.context)
    if not all(lines) or store.view(intake, revision, model) is not state:
        raise ValueError("图片描述已变化")
    return lines


class Renderer:
    """Keep just one immutable decoded frame. Recheck even on cache hits."""

    def __init__(self):
        self._lock = threading.Lock()
        self._canvas = None

    def _image(self, intake, revision, frame):
        key = intake.uid, revision, frame.key
        with self._lock:
            if self._canvas is None or self._canvas[0] != key:
                self._canvas = None
                image = preview_raster.load(intake.repository, revision, frame.owner, frame.index)
                self._canvas = key, image
            return self._canvas[1]

    def read(self, intake, instance, model, ref, view, x, y):
        revision = intake.repository.head().revision
        item = _lookup(intake, instance, model, ref, revision)
        if item.frame:
            image = self._image(intake, revision, item.frame)
            if view == "info":
                result = dict(item.info, width=image.width(), height=image.height(), tileSize=preview_raster.EDGE)
            elif view == "preview":
                result = preview_raster.overview(image)
            elif view == "tile":
                result = preview_raster.tile(image, x, y)
            else:
                raise ValueError("画面请求无效")
        elif view == "info":
            result = item.info
        else:
            raise ValueError("摘录没有原图")
        if _lookup(intake, instance, model, ref, revision, touch=True).identity != item.identity:
            raise StaleRevision("资料已变化")
        return result
