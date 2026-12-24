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

from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.knowledge_metrics import veto_key, visual_key

from .. import state
from . import catalog, originals, ownership
from .schema import encode, fingerprint, writer

if TYPE_CHECKING:
    from .publisher import Publisher
    from .repository import Repository


_RESTRICTED = "录入资料已撤下"
_AUX = {"data", "related", "expected", "expectedStamp", "baseRevision", "version", "revision", "restriction", "binding",
        "relatedDigests", "stamp", "revoke", "publishedAt"}
_STALE = "资料版本、原件或核准状态已变化，请重新核对"
_SUMMARY = ("id", "name", "dataset", "model", "digest", "stamp", "relatedDigests", "publishedAt",
            "state", "processor", "hasVisual", "overview")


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
    # The v2 registration accepts positive integers only. Bind the complete local set so
    # a later older writer cannot silently add an unmapped fact under an existing marker.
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
    from .preview_raster import location

    keys = preview_keys(item["digest"], location(label))
    # HTML image ordinals do not reliably identify the original attachment after a re-read.
    for asset in item["relatedDigests"]:
        keys.update(preview_keys(asset["digest"], ""))
    return keys


def _source(item: dict) -> dict:
    item["stamp"] = database.pair_stamp(item)
    return {"sourceKind": "manual", "knowledge": item}


def _status(item: dict) -> str:
    return ("body_verified" if any(f.get("facts") or f.get("records") for f in item["fragments"])
            else "unavailable")


def _fragment(part: dict) -> bool:
    if (not isinstance(part, dict) or not isinstance(part.get("location"), str)
            or not isinstance(part.get("records", []), list)):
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


def fields(path: str, raw: str, source: dict) -> tuple:
    """Manual logical paths are never accepted as aliases for a public HTTP document."""
    item = source.get("knowledge")
    try:
        valid = (set(source) == {"knowledge", "sourceKind"} and source.get("sourceKind") == "manual"
                 and isinstance(item, dict) and path == _path(item["id"])
                 and all(isinstance(item[k], str) and item[k].strip() and "\0" not in item[k]
                         for k in ("name", "dataset"))
                 and isinstance(item["model"], str) and type(item["publishedAt"]) is int and item["publishedAt"] > 0
                 and isinstance(item["fragments"], list) and bool(item["fragments"])
                 and all(_fragment(f) for f in item["fragments"])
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
                           "pending": sum(len(f.get("pending", ())) for f in parts)})
    return result


def list_entries(repository: Repository) -> list[dict]:
    return deepcopy(_summaries(repository.path, repository.head().revision))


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


def _remove(item: dict, holds: dict[str, int] | set[str]) -> bool:
    """Reprocessing an identical source cannot grant the same rejected fact again."""
    if not holds:
        return False
    changed = False
    for part in item["fragments"]:
        for fact in dict.fromkeys((*part.get("facts", ()), *part.get("pending", ()))):
            if not any(key in holds for key in _claims(item, part["location"], fact)):
                continue
            for field in ("approved", "automatic", "pending", "facts"):
                if field in part:
                    part[field] = [value for value in part[field] if value != fact]
            part.get("deferred", {}).pop(fact, None)
            rejected = part.setdefault("rejected", [])
            if fact not in rejected:
                rejected.append(fact)
            changed = True
    return changed


def apply_holds(db: sqlite3.Connection, holds: dict[str, int], *, recover_previews: bool = False) -> None:
    """A local revocation predating a restore must also apply to the imported, older evidence."""
    from .repository import _check_version, _seal

    changed = False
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
            removed = _remove(item, holds)
            if recover_previews:
                if restriction or block:
                    previews.update(_preview_veto(item, ""))
                # A restored database can predate the registration. Legacy owner keys have no
                # digest, and legacy HTML claims bind the page but omit its linked images.
                linked = (item["relatedDigests"] or item["name"].startswith("https://")
                          or item["name"].lower().endswith((".htm", ".html")))
                for part in item["fragments"]:
                    if part.get("rejected"):
                        previews.update(_preview_veto(item, part["location"]))
                        if unmapped and not linked:
                            for fact in part["rejected"]:
                                unmapped.difference_update(_claims(item, part["location"], fact))
            if not block and not removed:
                continue
            if not dirty:
                _check_version(db, version)
            db.execute("UPDATE documents SET restriction=?,source=?,raw=?,status=? WHERE version=? AND path=?",
                       (_RESTRICTED if block else restriction, encode(_source(item)), database.pair_raw(item), _status(item),
                        version, path))
            dirty = True
        if dirty:
            _seal(db, version)
            changed = True
    if changed:
        db.execute("UPDATE publication SET epoch=epoch+1")
    if recover_previews:
        # Only claims bound to self-contained originals can narrow an unindexed legacy veto.
        if unmapped - previews:
            previews.add(_UNKNOWN_ORIGIN)
        now = time_ns()
        for key in previews:
            holds.setdefault(key, now)
        if holds:
            holds[_PREVIEW_INDEX] = _index_stamp(holds)


def _record(repository: Repository, revision: str, keys: set[str]) -> str:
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
        holds.update(dict.fromkeys(keys, max(time_ns(), latest)))
        holds[_PREVIEW_INDEX] = _index_stamp(holds)
        # The same owner can have different originals and attachments in retained editions.
        # Collect all affected bytes before publishing either copy of the vetoes.
        apply_holds(db, holds, recover_previews=True)
        _update_observations(db, HOLD_RECORD, holds)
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


def _check_base(item: dict, current: dict | None, head: database.Head, rollback: int) -> None:
    try:
        uid, version, epoch = item["baseRevision"].split(":")
        valid = uid == head.uuid and 0 < int(version) <= head.active and rollback <= int(epoch) <= head.epoch
    except (ValueError, KeyError, AttributeError):
        valid = False
    if (not valid or head.pending is not None or item.get("expected") != (current["digest"] if current else "")
            or current and item.get("expectedStamp", current["stamp"]) != current["stamp"]
            or current and item["baseRevision"] != head.revision
            and (current["restriction"] or not item.get("expectedStamp"))):
        raise catalog.StaleRevision(_STALE)


def _check_original(item: dict, current: dict | None) -> None:
    if (not current or current["restriction"] or item.get("expectedStamp") != current["stamp"]
            or item["digest"] != current["digest"] or item["dataset"] != current["dataset"]
            or item["name"] != current["name"]):
        raise catalog.StaleRevision(_STALE)


def rebase(repository: Repository, item: dict) -> str:
    """An unrelated cutover may advance the revision without changing this exact pair."""
    with database.reader(repository.path) as db:
        head = database.read_head(db)
        current = _entry(db, head, item["id"])
        row = db.execute("SELECT json_extract(content,'$.epoch') FROM maintenance WHERE name='lastRollback'").fetchone()
        _check_base(item, current, head, row[0] if row else 0)
        _check_original(item, current)
        return head.revision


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
            *, task: str | None = None) -> dict:
    """Rebase unrelated updates, commit withdrawals first, then use the normal two-stage cutover."""
    if cancelled():
        raise CancelledError
    with database.reader(repository.path) as db:
        head = database.read_head(db)
        holds = local_holds(db, ownership.registration(repository.path) or {})
    rollback = repository.maintenance("lastRollback").get("epoch", 0)
    active = {row["id"]: row for row in list_entries(repository)}
    names = {(row["dataset"], name_key(row["name"])): row["id"] for row in active.values()}
    changes, sources, assets, links = {}, {}, {}, {}
    revocations = set()
    originals_by_digest = {}
    for request in items:
        if cancelled():
            raise CancelledError
        identifier = request["id"]
        path = _path(identifier)
        current = active.get(identifier)
        _check_base(request, current, head, rollback)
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
        for row in request.get("revoke", ()):
            if not current or current["digest"] != item["digest"]:
                raise catalog.StaleRevision(_STALE)
            revocations.update(_claims(item, row["location"], row["fact"]))
            revocations.update(_preview_veto(current, row["location"]))
        if holds or revocations:
            item["fragments"] = deepcopy(item["fragments"])
            _remove(item, holds.keys() | revocations)
        sources[path] = _source(item)
        changes[path] = database.pair_raw(item)
        fields(path, changes[path], sources[path])
    if not changes:
        return {"revision": head.revision, "counts": {"records": 0}}
    targets = publisher.capture()
    revision = head.revision
    if revocations:
        revision = _record(repository, revision, revocations)
    version = None
    report = {"complete": True, "counts": {"records": len(changes)}}
    try:
        originals.put_blobs(repository.path, originals_by_digest.values(), cancelled)
        if cancelled():
            raise CancelledError
        version = repository.stage(head.active, changes, sources=sources, links=links, assets=assets,
                                   expected_revision=revision)
        publisher.publish(targets, head.active, version, cancelled, task=task, report=report)
    except BaseException:
        if version is not None:
            repository.discard(version)
        raise
    finally:
        originals.prune_blobs(repository.path)
    return {**report, "revision": repository.head().revision}
