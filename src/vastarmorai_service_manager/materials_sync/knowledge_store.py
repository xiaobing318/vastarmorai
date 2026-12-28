"""录入资料的原件、副本与发布修订。仅在已取得资料写入权限后归并候选。"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError
from copy import deepcopy
from functools import lru_cache
import json
import mimetypes
from pathlib import Path
import re
import sqlite3
from time import time_ns
from typing import TYPE_CHECKING
import unicodedata

from vastarmorai_mcp_materials import database, evidence_projection, manual_frames
from vastarmorai_mcp_materials.knowledge_metrics import veto_key, visual_key

from .. import state
from . import catalog, knowledge_decisions, knowledge_transfer, originals, ownership, review_overlap, review_safety
from .pipeline import markdown_history
from .pipeline.worksheet import source_location
from .schema import encode, fingerprint, writer

if TYPE_CHECKING:
    from .publisher import Publisher
    from .repository import Repository


_RESTRICTED = "录入资料已撤下"
_AUX = {"data", "related", "expected", "expectedStamp", "baseRevision", "version", "revision", "restriction", "binding",
        "relatedDigests", "stamp", "revoke", "publishedAt", "restrictionGuard", "publicationReceipt", "_frames"}
_STALE = "资料版本、原件或核准状态已变化，请重新核对"
_SUMMARY = ("id", "name", "dataset", "model", "digest", "stamp", "relatedDigests", "publishedAt",
            "state", "processor", "executionProcessor", "reasoningEffort", "hasVisual", "overview", "skipped")


def _path(identifier: str) -> str:
    if not isinstance(identifier, str) or not re.fullmatch("[0-9a-f]{32}", identifier):
        raise ValueError("录入资料标识无效")
    return f"Knowledge/{identifier}.md"


def name_key(name: str) -> str:
    return name if name.startswith("https://") else unicodedata.normalize("NFC", name).casefold()


def _hash(value: object) -> str:
    return fingerprint(encode(value).encode())


def _claim(item: dict, location: str, fact: str) -> str:
    return _hash([item["id"], item["digest"], location, visual_key(fact)])


def _claims(item: dict, location: str, fact: str) -> set[str]:
    """Keep the exact historical key alongside the legacy label when reading and writing holds."""
    keys = {_claim(item, location, fact)}
    if " · " in fact:
        keys.add(_claim(item, location, veto_key(fact)))
    return keys


_PREVIEW_INDEX = _hash(["preview", "index-v1"])
_UNKNOWN_ORIGIN = _hash(["preview", "unknown-origin"])
HOLD_RECORD = "localKnowledgeHolds"


def _index_stamp(holds: dict[str, int]) -> int:
    # Bind the complete local set. A mismatched restriction cannot be silently dropped on import.
    return int(_hash(sorted((key, value) for key, value in holds.items() if key != _PREVIEW_INDEX)), 16) + 1


def _indexed(holds: dict[str, int]) -> bool:
    return not holds or holds.get(_PREVIEW_INDEX) == _index_stamp(holds)


def _saved_holds(db: sqlite3.Connection) -> dict[str, int]:
    row = db.execute("SELECT content FROM maintenance WHERE name=?", (HOLD_RECORD,)).fetchone()
    if not row:
        return {}
    saved = json.loads(row[0])
    if (not isinstance(saved, dict) or _PREVIEW_INDEX not in saved
            or any(not re.fullmatch("[0-9a-f]{64}", k) or type(v) is not int or v <= 0 for k, v in saved.items())
            or not _indexed(saved)):
        raise ValueError("本机画面撤销记录不完整")
    return saved


def local_holds(db: sqlite3.Connection, marker: dict) -> dict[str, int]:
    """Either the database or its registration may have been restored from an older snapshot."""
    registered = marker.get("knowledgeHolds", {})
    saved = _saved_holds(db)
    if not saved:
        return registered.copy()
    if saved == registered:
        return saved
    additions = {key: value for key, value in registered.items()
                 if key != _PREVIEW_INDEX and value > saved.get(key, 0)}
    if additions:
        saved.update(additions)
        if _indexed(registered):
            saved[_PREVIEW_INDEX] = _index_stamp(saved)
        # An older writer may have added unindexed facts. Keep the stale stamp
        # until all confirmed editions have been examined by apply_holds.
    return saved


def preview_holds(path: Path, uid: str) -> frozenset[str]:
    """Read local vetoes even when restoring a revision that never contained the rejected fact."""
    with database.reader(path) as db:
        marker = ownership.registration(path)
        if (not marker or marker["uuid"] != uid or database.read_head(db).uuid != uid
                or not ownership.registered(path, marker)):
            raise ValueError("无法核验资料库的画面撤销记录")
        holds = local_holds(db, marker)
    return frozenset(holds) if _indexed(holds) else frozenset({_UNKNOWN_ORIGIN})


def preview_hold(digest: str, scope: str | None) -> str:
    return _hash(["preview", digest, scope])


def preview_keys(digest: str, scope: str) -> set[str]:
    """An empty scope vetoes the entire asset. None records that at least one part was vetoed."""
    keys = {preview_hold(digest, scope)}
    if scope:
        keys.add(preview_hold(digest, None))
    return keys


def preview_scope_unknown(holds: frozenset[str]) -> bool:
    """A local revocation could not be tied to its original bytes."""
    return _UNKNOWN_ORIGIN in holds


def preview_blocked(holds: frozenset[str], digest: str, scope: str) -> bool:
    """When an alias cannot identify a page or frame, any veto on the asset applies."""
    return bool(holds) and (preview_scope_unknown(holds) or preview_hold(digest, "") in holds
                            or preview_hold(digest, scope or None) in holds)


def _preview_veto(item: dict, label: str) -> set[str]:
    from .preview_raster import veto_scope

    keys = preview_keys(item["digest"], veto_scope(label))
    # HTML image ordinals do not reliably identify the original attachment after a re-read.
    for asset in item["relatedDigests"]:
        keys.update(preview_keys(asset["digest"], ""))
    return keys


def _source(item: dict) -> dict:
    item["stamp"] = database.pair_stamp(item)
    return {"sourceKind": "manual", "knowledge": item}


def _status(item: dict) -> str:
    view = database.serving_pair(item)
    return ("body_verified" if any(f.get("facts") or f.get("records") for f in view["fragments"])
            else "unavailable")


def _fragment(part: dict) -> bool:
    if (not isinstance(part, dict) or not isinstance(part.get("location"), str)
            or not isinstance(part.get("records", []), list) or not evidence_projection.valid_inputs(part)):
        return False
    if ("safety" in part and part["safety"] not in ("allowed", "blocked", "unknown")
            or review_safety.held(part) and (part.get("automatic") or part.get("observations"))):
        return False
    for key in ("facts", "approved", "pending", "rejected", "automatic"):
        values = part.get(key, [])
        if not isinstance(values, list) or not all(isinstance(t, str) and t for t in values):
            return False
    facts = set(part.get("facts", ()))
    pending = set(part.get("pending", ()))
    deferred = part.get("deferred", {})
    return (not (facts | pending).intersection(part.get("rejected", ()))
            and set(part.get("automatic", ())) <= set(part.get("approved", ())) <= facts
            and isinstance(deferred, dict) and deferred.keys() <= pending
            and all(isinstance(reason, str) and reason.strip() for reason in deferred.values()))


def _skip_details(item: dict, skipped: list[str]) -> bool:
    # Historical pairs can lack reasons. Never infer a reason from the position alone.
    if "skipLayout" in item and not re.fullmatch("[a-f0-9]{64}", item["skipLayout"]):
        return False
    details = item.get("skipDetails", [])
    if not isinstance(details, list):
        return False
    remaining = set(skipped)
    if len(remaining) != len(skipped):
        return False
    for entry in details:
        if (not isinstance(entry, dict) or set(entry) - {"safety"} != {"location", "reason", "attempts"}
                or "safety" in entry and entry["safety"] not in ("blocked", "unknown")
                or entry["location"] not in remaining
                or entry["reason"] not in ("empty", "missing", "unsupported", "detail")
                or type(entry["attempts"]) is not int
                or entry["attempts"] < (0 if entry["reason"] == "unsupported" else 1)):
            return False
        remaining.remove(entry["location"])
    return True


def _parts(item: dict) -> bool:
    parts = item["fragments"]
    if not isinstance(parts, list):
        return False
    skipped = item.get("skipped", [])
    if not isinstance(skipped, list) or not all(isinstance(label, str) and label for label in skipped):
        return False
    if not _skip_details(item, skipped):
        return False
    if not parts:
        # The first issue binds only the original bytes. No caller may attach
        # an overview or evidence to a document without a single accepted part.
        return (item.get("state") in ("pending", "skipped") and item["model"] == ""
                and item.get("overview") == "" and type(item.get("hasVisual")) is bool
                and item.keys() <= {*_SUMMARY, "fragments", "skipDetails", "skipLayout", "reviewVetoes",
                                    "reviewPositions", "frameSet"})
    if item.get("state") == "skipped" or not all(_fragment(part) for part in parts):
        return False
    for part in parts:
        if "owner" in part and part["owner"] != item["id"]:
            return False
        if "proofs" not in part:
            continue
        if not isinstance(part["proofs"], list):
            return False
        count = sum(len(evidence_projection.decisions(part, item.get("skipLayout"), kind))
                    for kind in ("fact", "record", "observation"))
        if count != len(part["proofs"]):
            return False
    return not set(skipped).intersection(part["location"] for part in parts)


def fields(path: str, raw: str, source: dict) -> tuple:
    """Manual logical paths are never accepted as aliases for a public HTTP document."""
    item = source.get("knowledge")
    try:
        valid = (set(source) == {"knowledge", "sourceKind"} and source.get("sourceKind") == "manual"
                 and isinstance(item, dict) and path == _path(item["id"])
                 and all(isinstance(item[k], str) and item[k].strip() and "\0" not in item[k]
                         for k in ("name", "dataset"))
                 and isinstance(item["model"], str) and type(item["publishedAt"]) is int and item["publishedAt"] > 0
                 and _parts(item) and knowledge_decisions.valid(item)
                 and re.fullmatch("[a-f0-9]{64}", item["digest"])
                 and isinstance(item["relatedDigests"], list)
                 and all(isinstance(r["name"], str) and r["name"] and re.fullmatch("[a-f0-9]{64}", r["digest"])
                         for r in item["relatedDigests"])
                 and len({r["name"] for r in item["relatedDigests"]}) == len(item["relatedDigests"])
                 and item["stamp"] == database.pair_stamp(item) and database.pair_raw(item) == raw)
    except (KeyError, TypeError, AttributeError):
        valid = False
    if not valid:
        raise ValueError("录入原件与理解副本不匹配")
    return "Knowledge", item["name"], "knowledge:" + item["id"], _status(item), "unknown"


def validate_links(db: sqlite3.Connection, version: int | None = None) -> None:
    """Require the exact ordered assets declared by a pair, without reading any original."""
    selected = " AND version=?" if version is not None else ""
    args = (version,) if version is not None else ()
    expected = {}
    seen = set()
    for v, path, source, identity in db.execute(
        "SELECT version,path,source,identity FROM documents JOIN identities USING(version,path) "
        "WHERE section='Knowledge'" + selected, args,
    ):
        item = json.loads(source)["knowledge"]
        key = v, item["dataset"], name_key(item["name"])
        if key in seen or item["id"] != identity:
            raise ValueError("录入资料归属重复或不匹配")
        seen.add(key)
        for index, record in enumerate([item, *item["relatedDigests"]]):
            expected[v, path, index] = (f"knowledge:{identity}:{index}", record["digest"])
    for v, path, index, url, digest in db.execute(
        "SELECT version,path,position,url,digest FROM links JOIN assets USING(version,url) "
        "WHERE (path GLOB 'Knowledge/*' OR url GLOB 'knowledge:*')" + selected, args,
    ):
        if expected.pop((v, path, index), None) != (url, digest):
            raise ValueError("录入原件与资料归属不匹配")
    if expected:
        raise ValueError("录入资料缺少对应原件")


def _entry(db: sqlite3.Connection, head: database.Head, identifier: str) -> dict:
    row = db.execute("SELECT source,restriction FROM documents WHERE version=? AND path=?",
                     (head.active, _path(identifier))).fetchone()
    if not row:
        raise ValueError("当前版本中没有该条资料")
    return {**json.loads(row[0])["knowledge"], "restriction": row[1], "revision": head.revision, "version": head.active}


def entry(repository: Repository, id: str, *, revision: str | None = None) -> dict:
    with database.reader(repository.path) as db:
        head, _ = catalog.selection(db, None, revision)
        return _entry(db, head, id)


def _pending_count(part, original):
    if "proofs" not in part:
        return (len(part.get("candidates", part.get("pending", ()))) + len(part.get("records", ()))
                + len(evidence_projection.values(part, "observation")))
    total = 0
    for kind in ("fact", "record", "observation"):
        decisions = evidence_projection.decisions(part, original, kind)
        total += sum(value is not None for value in evidence_projection.values(part, kind)) - sum(
            p.get("manual") == "rejected" or evidence_projection.supported(p)
            or evidence_projection.opinion_only(p) for p in decisions.values())
    return total


def _unverified_count(part):
    """Count candidates without a bound decision separately from reviewable proposals."""
    facts = sum(value is not None for value in part.get("candidates", ()))
    if "proofs" not in part:
        facts = max(0, facts - len(part.get("pending", ())))
    observations = sum(v is not None for v in evidence_projection.values(part, "observation"))
    return facts + len(part.get("records", ())) + observations - len(part.get("proofs", ()))


@lru_cache(maxsize=2)
def _summaries(path: Path, revision: str) -> list[dict]:
    """Repeated progress polls need only compact summaries from one confirmed revision."""
    with database.reader(path) as db:
        head, _ = catalog.selection(db, None, revision)
        result = []
        for source, restriction in db.execute(
            "SELECT source,restriction FROM documents WHERE version=? AND section='Knowledge' ORDER BY title,path",
            (head.active,),
        ):
            item = json.loads(source)["knowledge"]
            parts = item["fragments"]
            result.append({**{k: item[k] for k in _SUMMARY if k in item}, "restriction": restriction, "revision": head.revision,
                           "version": head.active, "fragments": len(parts),
                           "unreviewedTextCount": sum(len(f.get("unreviewedText", ())) for f in parts),
                           "unverifiedCount": sum(_unverified_count(f) for f in parts),
                           "pending": sum(_pending_count(f, item.get("skipLayout")) for f in parts)})
    return result


def list_entries(repository: Repository) -> list[dict]:
    return deepcopy(_summaries(repository.path, repository.head().revision))


@lru_cache(maxsize=2)
def _text_gaps(path: Path, revision: str):
    """Index only source coordinates for this revision. Never return text in the queue."""
    with database.reader(path) as db:
        head, _ = catalog.selection(db, None, revision)
        rows = db.execute("""
            SELECT d.section='Knowledge', d.path, d.title, json_extract(d.source,'$.knowledge.dataset'),
                   json_extract(d.source,'$.knowledge.name'), f.key, json_extract(f.value,'$.name'),
                   json_extract(f.value,'$.location'), json_extract(f.value,'$.unreviewedText'),
                   CASE WHEN json_extract(f.value,'$.location') LIKE '工作表 % 行 %–%'
                        THEN f.value END
            FROM documents AS d, json_each(d.source, CASE WHEN d.section='Knowledge'
                THEN '$.knowledge.fragments' ELSE '$.understanding.fragments' END) AS f
            WHERE d.version=? AND instr(d.source,'"unreviewedText"')
                AND json_array_length(f.value,'$.unreviewedText')>0
            ORDER BY d.path, f.key
        """, (head.active,))
        gaps = []
        counts = {"official": 0, "manual": 0}
        for manual, key, title, dataset, name, index, member, location, spans, sheet in rows:
            source = "manual" if manual else "official"
            ranges = json.loads(spans)
            label = source_location(json.loads(sheet)) if sheet else location or ""
            for start, end in ranges:
                gaps.append(dict(source=source, path=key, title=name or title, dataset=dataset or "",
                                 fragment=index, member=member or "", location=label, start=start, end=end))
                counts[source] += 1
        return gaps, counts


def text_gaps(repository: Repository, revision: str, page: int, size: int) -> dict:
    if page < 1 or not 1 <= size <= 100:
        raise ValueError("无效的分页参数")
    gaps, counts = _text_gaps(repository.path, revision)
    catalog.ensure(repository.path, revision=revision)
    start = (page - 1) * size
    return dict(revision=revision, page=page, pageSize=size, total=len(gaps), **counts,
                items=[row.copy() for row in gaps[start:start + size]])


def batches(repository: Repository, ids: list[str], revision: str, *,
            max_count: int = 512, max_bytes: int = 512 * 1024 * 1024) -> list[list[str]]:
    """Count each referenced original and related image without materializing BLOBs."""
    with database.reader(repository.path) as db:
        _, version = catalog.selection(db, None, revision)
        totals = dict(db.execute(
            "SELECT path,sum(length(data)) FROM links JOIN assets USING(version,url) "
            "JOIN blobs ON sha256=digest JOIN documents USING(version,path) "
            "WHERE version=? AND section='Knowledge' AND restriction='' AND path IN (SELECT value FROM json_each(?)) "
            "GROUP BY path", (version, encode([_path(uid) for uid in ids])),
        ))
    groups, batch, size = [], [], 0
    for identifier in ids:
        weight = totals.get(_path(identifier))
        if not weight:
            raise catalog.StaleRevision(_STALE)
        if weight > max_bytes or max_count < 1:
            raise ValueError("录入原件及其关联资料超过单批次限制")
        if batch and (len(batch) == max_count or size + weight > max_bytes):
            groups.append(batch)
            batch, size = [], 0
        batch.append(identifier)
        size += weight
    if batch:
        groups.append(batch)
    return groups


def original(repository: Repository, id: str, *, revision: str | None = None,
             allow_restricted: bool = False) -> tuple[bytes, dict[str, bytes]]:
    from .reviews_cache import original as read_blob

    item = entry(repository, id, revision=revision)
    if item["restriction"] and not allow_restricted:
        raise ValueError("录入资料已受限")

    def read(digest: str) -> bytes:
        with database.reader(repository.path) as db:
            catalog.selection(db, None, item["revision"])
            return read_blob(db, digest)

    data = read(item["digest"])
    related = {a["name"]: read(a["digest"]) for a in item["relatedDigests"]}
    catalog.ensure(repository.path, revision=item["revision"])
    return data, related


def _remove(item: dict, holds: dict[str, int] | set[str], evidence=None, data=None) -> bool:
    """Apply exact vetoes before checking the remaining machine approvals for overlap."""
    from .knowledge_retained import _original

    denied = evidence.denials if evidence else None
    if denied:
        denied = denied.bind(item)
    origin = _original(item) if denied and denied.manual else None
    if origin:
        holds = denied.scoped(origin, holds)
    changed = knowledge_decisions.restore(item, evidence) if evidence is not None else False
    if evidence is not None:
        changed |= evidence.safety.apply(item, data)
        if denied and denied.safety and (extra := denied.missing_safety(item, evidence.safety.loader(item, data))):
            review_safety.seal(item, extra, manual=True)
            changed = True
    changed |= knowledge_decisions.apply_positions(item, holds, evidence)
    document = markdown_history.applicable(item)
    overlaps = {}
    if document:
        overlaps, restored = knowledge_decisions.markdown_vetoes(item, holds, evidence, data)
        changed |= restored
    for part in item["fragments"]:
        related = overlaps.get(part["location"])
        table = document and (related or "|" in part.get("text", ""))
        rejected_keys = {veto_key(value) for value in part.get("rejected", ())}
        if not holds and not rejected_keys and not (table and item.get("reviewPositions")):
            continue
        for fact in dict.fromkeys((*part.get("facts", ()), *part.get("pending", ()))):
            claim = veto_key(fact)
            if claim not in rejected_keys and not any(
                    key in holds for key in _claims(item, part["location"], fact)):
                continue
            for field in ("approved", "automatic", "pending", "facts"):
                if field in part:
                    part[field] = [value for value in part[field] if value != fact]
            part.get("deferred", {}).pop(fact, None)
            if claim not in rejected_keys:
                part.setdefault("rejected", []).append(fact)
                rejected_keys.add(claim)
            changed = True
        if table:
            from .pipeline import markdown
            from .pipeline.decisions import project_facts

            reasons = dict(part.get("deferred", {}))
            if markdown.retain_vetoes(part, reasons, related):
                project_facts(part, item.get("skipLayout"), reasons)
                changed = True
        # A retained edition can already contain the rejection with no new exact hit.
        automatic = len(part.get("automatic", ()))
        portable = {fact for fact in part.get("automatic", ())
                    if origin and denied.overlaps(origin, part["location"], fact)}
        review_overlap.defer(part, portable)
        if len(part.get("automatic", ())) != automatic:
            # A portable comparison has no rejected text to replay in project_facts.
            # A withheld machine proof may still receive a fresh, independent human decision.
            for index, decision in evidence_projection.decisions(part, item.get("skipLayout")).items():
                if not decision.get("manual") and part["candidates"][index] in portable:
                    decision["withheld"] = True
            changed = True
    if denied and denied.opinions:
        from . import review_manual

        changed |= review_manual.suppress(item, denied)
    return changed


def check_safety(db, sources):
    """A staged pair must already include the applicable constraints before readers preload it."""
    from . import veto

    incoming = {path: source["knowledge"] for path, source in sources.items() if path.startswith("Knowledge/")}
    if not incoming:
        return
    denials = veto.index(db)
    limits = knowledge_decisions.PublishedSafety(Path(db.execute("PRAGMA database_list").fetchone()[2]), db=db)
    if denials.bindings or denials.safety:
        # A rollback or a single-edition import can make an older, already
        # restricted rendering active. Re-reading those *same* sealed pixels
        # still goes through veto.check. A replacement must prove its mapping.
        active = database.read_head(db).active
        for path, item in incoming.items():
            row = db.execute("SELECT source FROM documents WHERE version=? AND path=? AND restriction=''",
                             (active, path)).fetchone()
            prior = json.loads(row[0])["knowledge"] if row else None
            retained = knowledge_decisions.same(item, prior) and item.get("frameSet") == prior.get("frameSet")
            denials.bind(item, strict=not retained)
            if denials.missing_safety(item, limits.load_original, strict=not retained):
                raise ValueError("录入候选缺少同一原件已发布的安全限制")
    for source, in db.execute(
        f"""SELECT source FROM versions CROSS JOIN documents ON documents.version=versions.id
            WHERE confirmed=1 AND section='Knowledge' AND path IN (SELECT value FROM json_each(?))
            AND {knowledge_decisions.SAFETY_FILTER}""", (json.dumps(list(incoming)),),
    ):
        limits.add(json.loads(source)["knowledge"])
    if limits and any(limits.missing(item) for item in incoming.values()):
        raise ValueError("录入候选缺少同一原件已发布的安全限制")


def _rewrite(db, version, path, item, restriction, moves):
    stamp = item["stamp"]
    source = _source(item)
    raw = database.pair_raw(item)
    _, _, _, status, _ = fields(path, raw, source)
    if stamp != item["stamp"]:
        moves[stamp] = (item["id"], item["stamp"])
    db.execute("UPDATE documents SET restriction=?,source=?,raw=?,status=? WHERE version=? AND path=?",
               (restriction, encode(source), raw, status, version, path))


def propagate_safety(db, version, parent):
    """Bind changed safety decisions while the parent and original are still available."""
    from . import veto
    from .repository import _update_observations

    limits = knowledge_decisions.PublishedSafety(Path(db.execute("PRAGMA database_list").fetchone()[2]), db=db)
    paths = []
    records = {}
    for path, source in db.execute(
        f"""SELECT path,source FROM documents AS d WHERE version=? AND section='Knowledge'
            AND {knowledge_decisions.SAFETY_FILTER}
            AND source IS NOT (SELECT p.source FROM documents AS p WHERE p.version=? AND p.path=d.path)""",
        (version, parent),
    ):
        if limits.add(json.loads(source)["knowledge"], records=records):
            paths.append(path)
    if paths:
        _update_observations(db, veto.RECORD, records)
        return limits, paths


def seal_retained_safety(db, version, limits, paths):
    """Apply the same decisions only to editions surviving the retention limit."""
    from .repository import _check_version, _seal

    selected = json.dumps(paths)
    moves = {}
    for historical in catalog.confirmed(db):
        if historical == version:
            continue
        dirty = False
        for path, source, restriction in db.execute(
            """SELECT path,source,restriction FROM documents WHERE version=? AND section='Knowledge'
               AND path IN (SELECT value FROM json_each(?))""", (historical, selected),
        ).fetchall():
            item = json.loads(source)["knowledge"]
            if not limits.apply(item):
                continue
            if not dirty:
                _check_version(db, historical)
            _rewrite(db, historical, path, item, restriction, moves)
            dirty = True
        if dirty:
            _seal(db, historical)
    knowledge_transfer.remember(db, moves, database.read_head(db).epoch)


def apply_holds(db: sqlite3.Connection, holds: dict[str, int], *, recover_previews: bool = False,
                decisions=()) -> None:
    """A local revocation predating a restore must also apply to the imported, older evidence."""
    from .repository import _check_version, _seal

    evidence = knowledge_decisions.history(db, decisions, holds=holds)
    changed = False
    moves = {}
    unmapped = set()
    if recover_previews and not _indexed(holds):
        # An old writer can renew the same owner key after replacing the source.
        saved = _saved_holds(db)
        unmapped = {key for key, stamp in holds.items() if key != _PREVIEW_INDEX and stamp > saved.get(key, 0)}
    previews = set()
    for version in catalog.confirmed(db):
        dirty = False
        for path, source, restriction in db.execute(
            "SELECT path,source,restriction FROM documents WHERE version=? AND section='Knowledge'", (version,),
        ).fetchall():
            item = json.loads(source)["knowledge"]
            key = _hash(item["id"])
            block = not restriction and holds.get(key, 0) >= item["publishedAt"]
            removed = _remove(item, holds, evidence)
            if recover_previews:
                if restriction or block:
                    previews.update(_preview_veto(item, ""))
                # A restored database can predate the registration. Legacy owner keys have no
                # digest, and legacy HTML claims bind the page but omit its linked images.
                linked = (item["relatedDigests"] or item["name"].startswith("https://")
                          or item["name"].lower().endswith((".htm", ".html")))
                for label, keys in item.get("reviewPositions", {}).items():
                    previews.update(_preview_veto(item, label))
                    unmapped.difference_update(keys)
                for part in knowledge_decisions.rows(item):
                    previews.update(_preview_veto(item, part["location"]))
                    if unmapped and not linked:
                        for fact in part["rejected"]:
                            unmapped.difference_update(_claims(item, part["location"], fact))
            if not block and not removed:
                continue
            if not dirty:
                _check_version(db, version)
            _rewrite(db, version, path, item, _RESTRICTED if block else restriction, moves)
            dirty = True
        if dirty:
            _seal(db, version)
            changed = True
    if changed:
        db.execute("UPDATE publication SET epoch=epoch+1")
        knowledge_transfer.remember(db, moves, database.read_head(db).epoch)
    if recover_previews:
        # Only claims bound to self-contained originals can narrow an unindexed legacy veto.
        if unmapped - previews:
            previews.add(_UNKNOWN_ORIGIN)
        now = time_ns()
        for key in previews:
            holds.setdefault(key, now)
        if holds:
            holds[_PREVIEW_INDEX] = _index_stamp(holds)


def _record(repository: Repository, revision: str, keys: set[str], *, decisions=(), denials=()) -> str:
    from . import veto
    from .repository import _local_state, _update_observations

    with writer(repository.path) as db:
        head, _ = catalog.selection(db, None, revision)
        if head.pending is not None:
            raise catalog.StaleRevision(_STALE)
        marker = _local_state(repository.path, db)
        holds = marker["knowledgeHolds"] = local_holds(db, marker)
        if not _indexed(holds):
            apply_holds(db, holds, recover_previews=True)
        # A clock correction must not leave a previously stored edition eligible.
        latest, = db.execute(
            "SELECT coalesce(max(json_extract(source,'$.knowledge.publishedAt')),0) FROM documents "
            "WHERE section='Knowledge'"
        ).fetchone()
        # The same owner can have different originals and attachments in retained editions.
        # Collect all affected bytes before publishing either copy of the vetoes.
        before = db.total_changes
        previews = veto.remember_manual(db, decisions, keys)
        added = db.total_changes != before
        # A renewed veto must invalidate a replacement preview even if the clock moved backwards.
        recorded = max(time_ns(), latest)
        for key in keys | previews:
            holds[key] = max(recorded, holds.get(key, 0) + 1)
        holds[_PREVIEW_INDEX] = _index_stamp(holds)
        apply_holds(db, holds, recover_previews=True, decisions=decisions)
        if added and database.read_head(db).epoch == head.epoch:
            # The first hold still invalidates tickets when no public fact had to be rewritten.
            db.execute("UPDATE publication SET epoch=epoch+1")
        _update_observations(db, HOLD_RECORD, holds)
        if denials:
            from . import knowledge_receipt

            knowledge_receipt.confirm_denials(db, head, denials)
        # Write the local safety record before the commit. A restart can replay it after an interruption.
        state.write_json(repository.path.with_suffix(".registration.json"), marker)
        return database.read_head(db).revision


def withdraw(repository: Repository, publisher: Publisher, id: str, revision: str,
             cancelled: Callable[[], bool]) -> dict:
    """Restriction, like an official withdrawal, must be effective even after rollback."""
    if cancelled():
        raise CancelledError
    item = entry(repository, id, revision=revision)
    keys = {_hash(id), *_preview_veto(item, "")}
    return {"revision": _record(repository, revision, keys), "withdrawn": 1}


def _restriction_guard(item: dict, holds: dict[str, int]) -> str | None:
    if item["restriction"]:
        return _hash([item["id"], item["restriction"], holds.get(_hash(item["id"]), 0)])
    return None


def bind_restrictions(repository: Repository, revision: str, prior: dict[str, dict]) -> None:
    """Freeze the local withdrawal behind each restricted replacement offered by the draft."""
    restricted = [item for item in prior.values() if item["restriction"]]
    if restricted:
        with database.reader(repository.path) as db:
            catalog.selection(db, None, revision)
            holds = local_holds(db, ownership.registration(repository.path) or {})
        for item in restricted:
            item["restrictionGuard"] = _restriction_guard(item, holds)


def _check_base(item: dict, current: dict | None, head: database.Head, rollback: int, *,
                replacement_holds: dict[str, int] | None = None) -> None:
    try:
        uid, version, epoch = item["baseRevision"].split(":")
        valid = uid == head.uuid and 0 < int(version) <= head.active and rollback <= int(epoch) <= head.epoch
    except (ValueError, KeyError, AttributeError):
        valid = False
    if replacement_holds is not None:
        if (not current or item.get("expectedStamp") != current["stamp"]
                or (item["id"], item["dataset"], item["name"]) != (current["id"], current["dataset"], current["name"])
                or item.get("restrictionGuard") != _restriction_guard(current, replacement_holds)):
            raise catalog.StaleRevision(_STALE)
    if (not valid or head.pending is not None or item.get("expected") != (current["digest"] if current else "")
            or current and item.get("expectedStamp", current["stamp"]) != current["stamp"]
            or current and item["baseRevision"] != head.revision
            and (current["restriction"] and replacement_holds is None or not item.get("expectedStamp"))):
        raise catalog.StaleRevision(_STALE)


def _check_original(item: dict, current: dict | None) -> None:
    if (not current or current["restriction"] or item.get("expectedStamp") != current["stamp"]
            or item["digest"] != current["digest"] or item["dataset"] != current["dataset"]
            or item["name"] != current["name"]):
        raise catalog.StaleRevision(_STALE)


def rebase(repository: Repository, item: dict, *, replacement: bool = False) -> str:
    """An unrelated cutover may advance the revision without changing this exact pair."""
    with database.reader(repository.path) as db:
        head = database.read_head(db)
        current = _entry(db, head, item["id"])
        row = db.execute("SELECT json_extract(content,'$.epoch') FROM maintenance WHERE name='lastRollback'").fetchone()
        holds = None
        if replacement:
            holds = local_holds(db, ownership.registration(repository.path) or {}) if current["restriction"] else {}
        _check_base(item, current, head, row[0] if row else 0, replacement_holds=holds)
        if not replacement:
            _check_original(item, current)
        return head.revision


def _check_withdrawals(repository: Repository, items: list[dict], version: int) -> None:
    # A renewed veto on an already withdrawn original need not advance the
    # revision. Once staged, _record cannot change a hold until the cutover.
    guards = {item["id"]: item["restrictionGuard"] for item in items if "restrictionGuard" in item}
    if guards:
        with database.reader(repository.path) as db:
            head = database.read_head(db)
            holds = local_holds(db, ownership.registration(repository.path) or {})
            if head.pending != version or any(
                _restriction_guard(_entry(db, head, uid), holds) != guard for uid, guard in guards.items()
            ):
                raise catalog.StaleRevision(_STALE)


def _attachments(item: dict, request: dict, assets: dict, blobs: dict) -> list[str]:
    urls = []
    item["relatedDigests"] = []
    related = request.get("related", {})
    for position, (name, data) in enumerate([(item["name"], request["data"]), *related.items()]):
        blob = originals.Blob(data)
        if not data or not position and blob.digest != item["digest"]:
            raise ValueError("录入原件摘要不符")
        blobs[blob.digest] = blob
        url = f"knowledge:{item['id']}:{position}"
        urls.append(url)
        mime = "text/html" if name.startswith("https://") and not position else mimetypes.guess_type(name)[0]
        assets[url] = {"sha256": blob.digest, "size": len(data), "mime": mime or "application/octet-stream"}
        if position:
            item["relatedDigests"].append({"name": name, "digest": blob.digest})
    return urls


def publish(repository: Repository, publisher: Publisher, items: list[dict], cancelled: Callable[[], bool],
            *, task: str | None = None, intent: Callable | None = None, expected_revision: str | None = None) -> dict:
    """Rebase unrelated updates, commit withdrawals first, then use the normal two-stage cutover."""
    if cancelled():
        raise CancelledError
    with database.reader(repository.path) as db:
        head = database.read_head(db)
        if expected_revision is not None and (head.revision != expected_revision or head.pending is not None):
            raise catalog.StaleRevision(_STALE)
        holds = local_holds(db, ownership.registration(repository.path) or {})
        # A replacement or deletion can separate two readings of the same original.
        # Pin retained denials to the same revision that stage checks before preload.
        evidence = knowledge_decisions.history(db, owners=(item["id"] for item in items))
        # The public list deliberately omits rendering metadata. Pin the exact
        # original frames to the same read transaction as the review evidence.
        frames = {item["id"]: _entry(db, head, item["id"]).get("frameSet") for item in items
                  if "data" not in item and manual_frames.required(item)}
    rollback = repository.maintenance("lastRollback").get("epoch", 0)
    active = {row["id"]: row for row in list_entries(repository)}
    names = {(row["dataset"], name_key(row["name"])): row["id"] for row in active.values()}
    changes, sources, assets, links = {}, {}, {}, {}
    revocations = set()
    decisions = []
    originals_by_digest = {}
    for request in items:
        if cancelled():
            raise CancelledError
        identifier = request["id"]
        path = _path(identifier)
        current = active.get(identifier)
        replacing = "data" in request and ("restrictionGuard" in request or intent is not None and current is not None)
        _check_base(request, current, head, rollback, replacement_holds=holds if replacing else None)
        if path in changes or current and (request["dataset"], request["name"]) != (current["dataset"], current["name"]):
            raise ValueError("同一条录入资料不能重复提交或改变归属")
        if names.setdefault((request["dataset"], name_key(request["name"])), identifier) != identifier:
            raise catalog.StaleRevision("该资料集已包含同名条目，请重新预览")
        item = {k: v for k, v in request.items() if k not in _AUX}
        item["publishedAt"] = max(time_ns(), holds.get(_hash(identifier), 0) + 1)
        if "data" in request:
            links[path] = _attachments(item, request, assets, originals_by_digest)
        else:
            # A re-read or review only replaces the interpretation. Stage inherits the original links.
            _check_original(request, current)
            item["relatedDigests"] = current["relatedDigests"]
            stored = frames.get(identifier)
            if item.get("frameSet", stored) != stored:
                raise catalog.StaleRevision("资料画面封存已变化")
            if stored is not None:
                item["frameSet"] = stored
        # Keep only decisions proven by the sealed original. A replacement can release an
        # entire-item withdrawal without cancelling independent decisions about that same view.
        item.pop("reviewVetoes", None)
        item.pop("reviewPositions", None)
        if ("data" in request and current and item["digest"] == current["digest"]
                and item["relatedDigests"] == current["relatedDigests"]):
            previous = entry(repository, identifier, revision=head.revision)
            prior = previous if knowledge_decisions.same(item, previous) else markdown_history.restrictions(
                item, item.get("skipLayout"), request["data"], [previous])
            if prior:
                item["fragments"] = deepcopy(item["fragments"])
                if "skipDetails" in item:
                    item["skipDetails"] = deepcopy(item["skipDetails"])
                review_safety.seal(item, prior, manual=True)
        for row in request.get("revoke", ()):
            if not current or current["digest"] != item["digest"]:
                raise catalog.StaleRevision(_STALE)
            if "kind" in row:
                revocations.update(knowledge_decisions.revoke_keys(item, row))
            else:
                revocations.update(_claims(item, row["location"], row["fact"]))
            revocations.update(_preview_veto(current, row["location"]))
        if request.get("revoke"):
            decisions.append(item)
        if (holds or revocations or evidence.owners or evidence.positions or evidence.safety or evidence.denials.manual
                or evidence.denials.opinions or evidence.denials.safety
                or any(knowledge_decisions.rows(item))
                or any(map(review_safety.held, item["fragments"]))):
            if item["fragments"] is request["fragments"]:
                item["fragments"] = deepcopy(item["fragments"])
            if "skipDetails" in item and item["skipDetails"] is request.get("skipDetails"):
                item["skipDetails"] = deepcopy(item["skipDetails"])
            review_safety.apply(item["fragments"], manual=True)
            _remove(item, holds.keys() | revocations, evidence, request.get("data"))
        sources[path] = _source(item)
        changes[path] = database.pair_raw(item)
        fields(path, changes[path], sources[path])
    if not changes:
        return {"revision": head.revision, "counts": {"records": 0}}
    revision = head.revision
    if revocations:
        revision = _record(repository, revision, revocations, decisions=decisions)
    targets = publisher.capture()
    guard = {"activation": intent(sources, revision, cancelled)} if intent else {}
    version = None
    report = {"complete": True, "counts": {"records": len(changes)}}
    try:
        originals.put_blobs(repository.path, originals_by_digest.values(), cancelled)
        for request in items:
            if request.get("_frames") is not None:
                from . import knowledge_frames

                knowledge_frames.put(repository.path, request, cancelled)
        if cancelled():
            raise CancelledError
        version = repository.stage(head.active, changes, sources=sources, links=links, assets=assets,
                                   expected_revision=revision)
        _check_withdrawals(repository, items, version)
        publisher.publish(targets, head.active, version, cancelled, task=task, report=report, **guard)
    except BaseException:
        if version is not None:
            repository.discard(version)
        raise
    finally:
        originals.prune_blobs(repository.path)
    return {**report, "revision": repository.head().revision}
