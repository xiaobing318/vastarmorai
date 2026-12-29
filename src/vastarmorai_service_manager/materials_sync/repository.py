"""Exclusive manager writes and short administrative reads for the materials store."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import mimetypes
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import sqlite3
from tempfile import TemporaryDirectory
from time import monotonic
import tomllib
from typing import TYPE_CHECKING
from uuid import uuid4

from vastarmorai_mcp_materials import database, official_copies
from vastarmorai_mcp_materials.materials import CATEGORY_DIRECTORIES, MaterialDocument, parse_document
from vastarmorai_mcp_runtime.paths import checked_path

from .. import state
from . import catalog, evidence, knowledge_decisions, knowledge_frames, knowledge_store, knowledge_transfer
from . import originals, ownership
from .column_inventory import origin_key
from .evidence import index_evidence as _index_evidence
from .ownership import is_owned as is_owned
from .schema import SCHEMA as _SCHEMA, encode as _json, fingerprint as _digest, writer as _writer

if TYPE_CHECKING:
    from . import review_ledger


_MAINTENANCE = ("source-manifest", "source-conflicts", "manual-downloads", "parameter-source-differences")
RECEIPTS = "localKnowledgeReceipts"
WEBSITE_RECEIPTS = "localWebsiteReceipts"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _seed_digest(db: sqlite3.Connection) -> str:
    rows = db.execute("SELECT name,content FROM maintenance "
                      "WHERE name NOT IN ('unconfirmed','missingDraft') ORDER BY name")
    return _digest(_json(rows.fetchall()).encode())


def _version_digest(db: sqlite3.Connection, version: int) -> str:
    """Hash ordered, unambiguous evidence records independently of SQLite page layout."""
    digest = sha256(str(version).encode())
    queries = (
        "SELECT path,raw,source,restriction FROM documents WHERE version=? ORDER BY path",
        "SELECT url,digest,metadata FROM assets WHERE version=? ORDER BY url",
        "SELECT path,position,url FROM links WHERE version=? ORDER BY path,position",
        "SELECT created,confirmed FROM versions WHERE id=?",
        "SELECT path,identity,alias,review FROM identities WHERE version=? ORDER BY path",
        "SELECT path,digest FROM source_pages WHERE version=? ORDER BY path",
        "SELECT path,location,digest FROM manual_frames WHERE version=? ORDER BY path,location",
    )
    for query in queries:
        digest.update(b"\0")
        for row in db.execute(query, (version,)):
            digest.update(_json(row).encode())
    return digest.hexdigest()


def _seal(db: sqlite3.Connection, version: int) -> None:
    db.execute("UPDATE versions SET digest=? WHERE id=?", (_version_digest(db, version), version))


def _check_version(db: sqlite3.Connection, version: int) -> None:
    row = db.execute("SELECT digest FROM versions WHERE id=?", (version,)).fetchone()
    if not row or _version_digest(db, version) != row[0]:
        raise ValueError("资料版本内容摘要不匹配")


def _check_revocations(db: sqlite3.Connection, version: int) -> None:
    """A historical document may retain an old transcript only under an active restriction."""
    from . import veto

    veto.check(db, version)
    row = db.execute("SELECT content FROM maintenance WHERE name='revokedReviews'").fetchone()
    if not row:
        return
    withdrawn = json.loads(row[0])
    for records, in db.execute(
        "SELECT json_extract(source,'$.reviewedFacts') FROM documents WHERE version=? AND restriction='' "
        "AND json_array_length(source,'$.reviewedFacts')>0", (version,),
    ):
        if any(item["status"] == "approved" and item["claim"] in withdrawn for item in json.loads(records)):
            raise ValueError("资料仍引用已撤销的核准事实")


def _enforce_reviews(db: sqlite3.Connection) -> None:
    """Keep identity flags, MCP restrictions and historical seals in one transaction."""
    changed = False
    for version, paths in evidence.identity_conflicts(db).items():
        _check_version(db, version)
        if evidence.restrict_conflicts(db, version, paths):
            _seal(db, version)
            if db.execute("SELECT confirmed FROM versions WHERE id=?", (version,)).fetchone()[0]:
                changed = True
    if changed:
        db.execute("UPDATE publication SET epoch=epoch+1")


def _fields(path: str, document: MaterialDocument) -> tuple:
    parts = PurePosixPath(path)
    if (parts.is_absolute() or ".." in parts.parts or parts.as_posix() != path or "\\" in path or ":" in path
            or "\x00" in path or parts.suffix.lower() != ".md"):
        raise ValueError("资料逻辑路径无效")
    metadata = document.metadata
    if metadata.get("section") != document.category or not document.source_url.startswith(("https://", "http://")):
        raise ValueError(f"资料分类或来源无效：{path}")
    return (document.category, document.title, document.source_url, metadata.get("source_status", "unavailable"),
            str(metadata.get("verified_at", "unknown")))


def _validate(db: sqlite3.Connection, *, full: bool) -> str:
    """Reject foreign schema objects before querying imported application tables."""
    schema = "SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name"
    with closing(sqlite3.connect(":memory:")) as expected:
        expected.executescript(_SCHEMA)
        if db.execute(schema).fetchall() != expected.execute(schema).fetchall():
            raise ValueError("资料库结构不匹配")
    head = database.read_head(db)
    uid = head.uuid
    if len(uid) != 32 or any(c not in "0123456789abcdef" for c in uid):
        raise ValueError("资料库标识无效")
    stored = {r[0] for r in db.execute("SELECT DISTINCT version FROM documents")}
    versions = dict(db.execute("SELECT id,confirmed FROM versions"))
    if set(versions) != stored or not versions.get(head.active) or (
            head.previous is not None and not versions.get(head.previous)):
        raise ValueError("资料版本缺少文档或尚未发布")
    if any(v <= 0 or (not confirmed and v != head.pending) for v, confirmed in versions.items()):
        raise ValueError("资料候选版本状态不一致")
    if db.execute("SELECT seed_digest FROM publication").fetchone()[0] != _seed_digest(db):
        raise ValueError("人工核验记录摘要不匹配")
    from . import veto

    _receipts(db)
    website_receipts(db)
    veto.validate(db)
    for version in versions:
        _check_version(db, version)
        _check_revocations(db, version)
    sequence = db.execute("SELECT seq FROM sqlite_sequence WHERE name='versions'").fetchall()
    if len(sequence) != 1 or type(sequence[0][0]) is not int or sequence[0][0] < max(versions):
        raise ValueError("资料版本序号异常")
    catalog.confirmed(db)
    for progress, report in db.execute("SELECT progress,report FROM tasks"):
        if not all(isinstance(json.loads(value), dict) for value in (progress, report)):
            raise ValueError("资料任务记录损坏")
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("资料库外键检查失败")
    if db.execute("SELECT 1 FROM documents LEFT JOIN identities USING(version,path) "
                  "WHERE identity IS NULL LIMIT 1").fetchone():
        raise ValueError("资料缺少身份映射")
    if db.execute("SELECT 1 FROM source_pages JOIN documents USING(version,path) "
                  "WHERE json_extract(source,'$.htmlSha256') IS NOT digest LIMIT 1").fetchone():
        raise ValueError("资料原始网页引用不一致")
    _validate_content(db, full=full)
    knowledge_store.validate_links(db)
    knowledge_frames.validate(db, full=full)
    return uid


def _validate_content(db: sqlite3.Connection, *, full: bool) -> None:
    for path, raw, source, *fields in db.execute(
            "SELECT path,raw,source,section,title,url,status,verified FROM documents"):
        metadata = json.loads(source)
        if not isinstance(metadata, dict):
            raise ValueError("资料来源记录无效")
        if path.startswith("Knowledge/") or metadata.get("sourceKind") == "manual":
            expected = knowledge_store.fields(path, raw, metadata)
        else:
            expected = _fields(path, parse_document(path, raw))
        if tuple(fields) != expected:
            raise ValueError(f"资料索引或来源记录损坏：{path}")
    for digest, metadata in db.execute("SELECT digest,metadata FROM assets"):
        record = json.loads(metadata)
        if not isinstance(record, dict) or record.get("sha256") != digest:
            raise ValueError("资料附件引用不一致")
    if full:
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("资料库完整性检查失败")
        if db.execute("SELECT 1 FROM blobs WHERE length(data)>33554432").fetchone():
            raise ValueError("资料附件超过单文件大小限制")
        for digest, content in db.execute("SELECT sha256,data FROM blobs"):
            if _digest(content) != digest:
                raise ValueError("资料附件校验失败")


def _files(root: Path) -> Iterator[tuple[str, Path]]:
    for path in sorted(checked_path(root).rglob("*")):
        if checked_path(path).is_file():
            yield path.relative_to(root).as_posix(), path


def _seed(db: sqlite3.Connection, root: Path, local: Path | None) -> None:
    seed = dict(_files(root))
    facts: dict[str, list] = {}
    for name in _MAINTENANCE:
        path = seed.get(f"_maintenance/{name}.json")
        if path:
            text = path.read_text(encoding="utf-8-sig")
            data = json.loads(text)
            db.execute("INSERT INTO maintenance VALUES(?,?)", (name, text))
            if name == "source-manifest":
                for group in ("products", "drivers", "news"):
                    for item in data.get(group, []):
                        facts.setdefault(item["document_path"], []).append(item)
    if local is not None and local.is_dir() and local != root:
        installed = dict(_files(local))
        changes = [key for key in sorted(seed.keys() | installed.keys())
                   if key not in seed or key not in installed or seed[key].read_bytes() != installed[key].read_bytes()]
        if changes:
            db.execute("INSERT INTO maintenance VALUES('localChanges',?)", (_json(changes),))
    db.execute("INSERT INTO versions(id,created) VALUES(1,?)", (_now(),))
    links = []
    reviewed = {}
    for key, path in seed.items():
        if key.partition("/")[0] not in CATEGORY_DIRECTORIES or path.suffix.lower() != ".md":
            continue
        raw = path.read_text(encoding="utf-8-sig")
        source = {"seed": facts[key]} if key in facts else {}
        document = parse_document(key, raw)
        db.execute("INSERT INTO documents VALUES(1,?,?,?,'',?,?,?,?,?)", (key, raw, _json(source), *_fields(key, document)))
        reviewed[key] = raw
        for position, item in enumerate(document.metadata.get("asset_urls", [])):
            if item.startswith(("http://", "https://")):
                continue
            asset = posixpath.normpath(posixpath.join(posixpath.dirname(key), item))
            if asset not in seed or PurePosixPath(asset).suffix.lower() not in (
                    ".xlsx", ".jpg", ".jpeg", ".png", ".gif", ".webp", ".avif"):
                raise ValueError(f"资料缺少关联原件：{asset}")
            links.append((key, position, asset))
    db.execute("INSERT INTO maintenance VALUES('reviewed',?)", (_json(reviewed),))
    for asset in sorted({link[2] for link in links}):
        data = seed[asset].read_bytes()
        digest = _digest(data)
        metadata = {"sha256": digest, "size": len(data),
                    "mime": mimetypes.guess_type(asset)[0] or "application/octet-stream"}
        db.execute("INSERT OR IGNORE INTO blobs VALUES(?,?)", (digest, data))
        db.execute("INSERT INTO assets VALUES(1,?,?,?)", (asset, digest, _json(metadata)))
    db.executemany("INSERT INTO links VALUES(1,?,?,?)", links)
    db.execute("INSERT INTO publication VALUES(1,?,1,NULL,NULL,0,?,0)", (uuid4().hex, _seed_digest(db)))
    _index_evidence(db, 1)
    _seal(db, 1)
    _enforce_reviews(db)


def _create(path: Path, root: Path, local: Path | None) -> None:
    with TemporaryDirectory(dir=path.parent, prefix=".materials-") as directory:
        staged = Path(directory) / path.name
        staged.touch(mode=0o600, exist_ok=False)
        with closing(sqlite3.connect(staged)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA journal_mode=DELETE")
            db.execute("PRAGMA synchronous=EXTRA")
            db.execute(f"PRAGMA application_id={database.APPLICATION_ID}")
            db.execute(f"PRAGMA user_version={database.FORMAT}")
            db.executescript(_SCHEMA)
            with db:
                _seed(db, root, local)
            _validate(db, full=True)
        # Atomic, no-clobber publication on the same volume.
        os.link(staged, database.checked_file(path))
        staged.unlink()


def _require_parent(db: sqlite3.Connection, parent: int, expected_revision: str | None = None) -> database.Head:
    current = database.read_head(db)
    if expected_revision is not None and current.revision != expected_revision:
        raise catalog.StaleRevision("资料已变化，请重新核对原件")
    if current.active != parent:
        raise RuntimeError("资料库版本已变化")
    return current


def _receipts(db: sqlite3.Connection) -> dict[str, int]:
    row = db.execute("SELECT content FROM maintenance WHERE name=?", (RECEIPTS,)).fetchone()
    saved = json.loads(row[0]) if row else {}
    if not isinstance(saved, dict) or any(
        not re.fullmatch("[0-9a-f]{32}", key) or type(value) is not int or value < 1 for key, value in saved.items()
    ):
        raise ValueError("录入发布回执不完整")
    return saved


def website_receipts(db: sqlite3.Connection) -> dict[str, int]:
    """Negative version numbers are staged only. Positive entries committed with the pointer."""
    row = db.execute("SELECT content FROM maintenance WHERE name=?", (WEBSITE_RECEIPTS,)).fetchone()
    if not row:
        return {}
    saved = json.loads(row[0])
    if (not isinstance(saved, dict) or any(not re.fullmatch("[0-9a-f]{64}", key)
                                          or type(value) is not int or not value for key, value in saved.items())
            or saved and db.execute("SELECT seed_digest FROM publication").fetchone()[0] != _seed_digest(db)):
        raise ValueError("官网发布回执摘要不匹配")
    return saved


def knowledge_state(db: sqlite3.Connection) -> tuple[dict[str, int], database.Head, int]:
    """Read sealed acknowledgements and the rollback boundary in the same snapshot."""
    if db.execute("SELECT seed_digest FROM publication").fetchone()[0] != _seed_digest(db):
        raise ValueError("录入发布回执摘要不匹配")
    row = db.execute("SELECT json_extract(content,'$.epoch') FROM maintenance WHERE name='lastRollback'").fetchone()
    return _receipts(db), database.read_head(db), row[0] if row else 0


def _update_observations(db: sqlite3.Connection, name: str, changes: dict[str, int | bool | str | list]) -> None:
    """Checks survive a document rollback. Only a fresh observation can clear one."""
    if not changes:
        return
    row = db.execute("SELECT content FROM maintenance WHERE name=?", (name,)).fetchone()
    current = json.loads(row[0]) if row else {}
    for key, observation in changes.items():
        if observation:
            current[key] = observation
        else:
            current.pop(key, None)
    value = _json(current)
    if row and row[0] == value or not row and not current:
        return
    if db.execute("SELECT seed_digest FROM publication").fetchone()[0] != _seed_digest(db):
        raise ValueError("人工核验记录摘要不匹配")
    db.execute("INSERT OR REPLACE INTO maintenance VALUES(?,?)", (name, value))
    db.execute("UPDATE publication SET seed_digest=?", (_seed_digest(db),))


def _missing_observations(db: sqlite3.Connection) -> dict[str, int]:
    row = db.execute("SELECT content FROM maintenance WHERE name='missing'").fetchone()
    counts = json.loads(row[0]) if row else {}
    if not isinstance(counts, dict) or any(type(n) is not int or n not in (1, 2) for n in counts.values()):
        raise ValueError("资料下架观察记录损坏")
    return counts


def _normalize_missing(db: sqlite3.Connection) -> None:
    """Upgrade unique legacy paths once and retire observations with no retained identity."""
    old = _missing_observations(db)
    if not old:
        return
    retained = set()
    mapping = {}
    for path, identity, alias, review in db.execute(
        "SELECT path,identity,alias,review FROM identities JOIN versions ON id=version WHERE confirmed=1",
    ):
        retained.add(identity)
        if path not in old:
            continue
        if not alias or review or mapping.get(path, identity) != identity:
            mapping[path] = None
        else:
            mapping[path] = identity
    changes = {key: 0 for key in old if key not in retained}
    for path, identity in mapping.items():
        if identity and identity not in old:
            # A moved document may be known by several old paths. Do not add their strikes.
            changes[identity] = min(changes.get(identity, 2), old[path])
    _update_observations(db, "missing", changes)


def _resolve_missing(db: sqlite3.Connection, changes: dict[str, int]) -> dict[str, int]:
    """Resolve compatibility inputs against the parent, before switching the active revision."""
    resolved = {}
    for key, count in changes.items():
        if type(count) is not int or count < 0:
            raise ValueError("下架计数无效")
        if key.endswith(".md"):
            row = db.execute("SELECT identity FROM identities JOIN publication ON active=version WHERE path=?",
                             (key,)).fetchone()
        else:
            row = db.execute("SELECT identity FROM identities JOIN versions ON id=version "
                             "WHERE identity=? AND confirmed=1 LIMIT 1", (key,)).fetchone()
        if not row:
            raise ValueError("下架观察缺少对应的资料身份")
        resolved[row[0]] = min(count, 2)
    return resolved


def _membership_fields(raw: str) -> tuple[set[str], set[str], dict, str]:
    # Read archived front matter directly. A reader may add the original publisher URL
    # to a share card or omit the body of a metadata-only video.
    header, marker, body = raw.replace("\r\n", "\n").removeprefix("+++\n").partition("\n+++\n")
    if not marker:
        raise ValueError("微信资料缺少来源信息")
    fields = tomllib.loads(header)
    categories = fields.pop("wechat_categories", [fields.get("section")])
    links = fields.pop("related_urls", [])
    if (not fields.get("source_url", "").startswith("https://mp.weixin.qq.com/")
            or not isinstance(categories, list) or not categories or not isinstance(links, list)
            or not all(isinstance(value, str) for value in categories + links)):
        raise ValueError("微信资料归属无效")
    return set(categories), set(links), fields, body.strip()


def _limit_memberships(db: sqlite3.Connection, updates: dict[int, dict[str, tuple[str, str]]]) -> None:
    """Narrow retained WeChat routes without changing any archived text or adding a route."""
    if database.read_head(db).pending is not None:
        raise catalog.StaleRevision("资料版本正在切换，请重新核对专辑归属")
    for version, changes in updates.items():
        _check_version(db, version)
        for path, (before, after) in changes.items():
            old_groups, old_urls, old_fields, old_body = _membership_fields(before)
            groups, urls, fields, body = _membership_fields(after)
            if fields != old_fields or body != old_body or not groups <= old_groups or not urls <= old_urls:
                raise ValueError("仅允许移除已解绑的微信入口和所属栏目")
            changed = db.execute("UPDATE documents SET raw=? WHERE version=? AND path=? AND raw=?",
                                 (after, version, path, before))
            if changed.rowcount != 1:
                raise catalog.StaleRevision("资料已变化，请重新核对专辑归属")
        _seal(db, version)


def _restrict_versions(db: sqlite3.Connection, reasons: dict[int, dict[str, str]],
                       withdrawn: dict[str, bool]) -> None:
    """Commit one observation and all affected versions under a single safety epoch."""
    for version, items in reasons.items():
        if items:
            if not all(items.values()):
                raise ValueError("限制资料需要提供原因")
            _check_version(db, version)
    if any(not key or type(value) is not bool for key, value in withdrawn.items()):
        raise ValueError("原件核验状态无效")
    _update_observations(db, "withdrawn", withdrawn)
    for version, items in reasons.items():
        if not items:
            continue
        changed = db.executemany("UPDATE documents SET restriction=? WHERE path=? AND restriction<>? AND version=?",
                                 ((reason, path, reason, version) for path, reason in items.items()))
        if changed.rowcount:
            _seal(db, version)
    if db.total_changes:
        db.execute("UPDATE publication SET epoch=epoch+1")


def _revoke_reviews(db: sqlite3.Connection, withdrawn: dict[str, str]) -> None:
    """Restrict dependents in the same transaction as the verified negative decision."""
    from . import veto

    limits = veto.index(db)
    limits.revoked.update(withdrawn)
    restrictions = veto.restrictions(db, limits)
    _update_observations(db, "revokedReviews", withdrawn)
    _restrict_versions(db, restrictions, {})


def _defer_missing(db: sqlite3.Connection, changes: dict[str, int] | None, candidate: int | None = None) -> None:
    if not changes:
        return
    changes = _resolve_missing(db, changes)
    if candidate is None:
        task = db.execute("SELECT id FROM tasks WHERE status='running'").fetchone()
        if task is None:
            _update_observations(db, "missing", changes)
            return
        owner = {"task": task[0]}
    else:
        owner = {"candidate": candidate}
    db.execute("INSERT INTO maintenance VALUES('missingDraft',?)", (_json({**owner, "changes": changes}),))


def _finish_missing(db: sqlite3.Connection, *, candidate: int | None = None, task: str | None = None) -> None:
    row = db.execute("DELETE FROM maintenance WHERE name='missingDraft' RETURNING content").fetchone()
    if row:
        draft = json.loads(row[0])
        if ((candidate is not None and draft.get("candidate") == candidate)
                or (task is not None and draft.get("task") == task)):
            _update_observations(db, "missing", draft["changes"])


def _recover_activation(db: sqlite3.Connection) -> None:
    """An interrupted preparation never moves the last confirmed pointer."""
    db.execute("UPDATE publication SET pending=NULL WHERE pending IS NOT NULL")
    db.execute("DELETE FROM versions WHERE confirmed=0")


def _remember_columns(db: sqlite3.Connection, version: int) -> None:
    """Keep directory requirements across rollback, retention and scoped export."""
    observed = {}
    for url, kind, map_only in db.execute(
        "SELECT url,json_extract(source,'$.facts.column_kind'),json_extract(source,'$.facts.sitemap_only') "
        "FROM documents WHERE version=? AND path GLOB '*/Columns/*.md'", (version,)
    ):
        if kind == "article":
            observed[origin_key("article", url)] = True
        if kind and not map_only:
            observed[origin_key("menu", url)] = True
    _update_observations(db, "columnOrigins", observed)


def _retain(db: sqlite3.Connection, editions: dict[int, catalog.Edition], limit: int) -> list[int]:
    """新活动版和上一活动版优先，其余按创建时间从新到旧保留。"""
    head = database.read_head(db)
    ordered = sorted(editions, key=lambda v: v not in (head.active, head.previous))
    removed = ordered[limit:]
    if removed:
        # 在删除创建时间前，给旧版程序留下的历史报告补齐可查证的名称。
        for task, raw in db.execute("SELECT id,report FROM tasks WHERE status<>'running'").fetchall():
            report = json.loads(raw)
            fields = len(report)
            catalog.name_report(report, editions)
            if len(report) != fields:
                db.execute("UPDATE tasks SET report=? WHERE id=?", (_json(report), task))
        db.executemany("DELETE FROM versions WHERE id=?", ((v,) for v in removed))
    return removed


def _backfill_pages(db: sqlite3.Connection) -> None:
    for version in evidence.missing_pages(db):
        _check_version(db, version)
        evidence.attach_pages(db, version)
        _seal(db, version)


def _observed_date(source: dict) -> str:
    return database.attempt_date(source.get("checkedAt"), source.get("lastAttemptAt"))


def _update_sources(db: sqlite3.Connection, version: int, sources: dict[str, dict], changed: dict,
                    *, refresh: bool = False) -> bool:
    """Advance only successful, verified checks. Keep the prior date through a network outage."""
    needs_reload = False
    for path, source in sources.items():
        if path.startswith("Knowledge/"):
            if path not in changed or refresh:
                raise ValueError("录入资料需随原件发布")
            db.execute("UPDATE documents SET source=? WHERE version=? AND path=?", (_json(source), version, path))
            db.execute("DELETE FROM manual_frames WHERE version=? AND path=?", (version, path))
            knowledge_frames.stage(db, version, path, source["knowledge"])
            continue
        if source.get("sourceKind") == "manual":
            raise ValueError("录入资料的路径与来源不符")
        row = db.execute("SELECT source,status,restriction FROM documents WHERE version=? AND path=?",
                         (version, path)).fetchone()
        if not row:
            continue
        previous = json.loads(row[0])
        result = dict(source)
        if "summaryDisposition" in previous and path not in changed:
            # A date-only refresh cannot reopen a completed or suspended analysis.
            result.setdefault("summaryDisposition", previous["summaryDisposition"])
        result.pop("understanding", None)
        if "understanding" in previous:
            # Checked again after changing raw text and attachment links in this transaction.
            result["understanding"] = previous["understanding"]
        if path not in changed and previous.get("reviewedFacts"):
            # Rechecking a date or archiving a missing original cannot edit
            # a transcript. Only a candidate can replace the paired raw text.
            result = {**previous, **result}
            for key in ("reviewedFacts", "reviewBase"):
                if key in previous:
                    result[key] = previous[key]
            for key in ("warning", "missingAssets", "missing", "bodyCheckedAt"):
                if key not in source:
                    result.pop(key, None)
        if refresh and previous.get("identityReview"):
            result["identityReview"] = True
        if refresh and previous.get("htmlSha256"):
            for key in ("htmlSha256", "url", "finalUrl", "locator", "capturedAt"):
                if key in previous:
                    result[key] = previous[key]
        elif result.get("htmlSha256") and result.get("checkedAt"):
            result.setdefault("capturedAt", result["checkedAt"])
        result.pop("verifiedDate", None)
        if row[1] == "body_verified" and not row[2]:
            checked = source.get("checkedAt")
            # A dated album warning can coexist with a successful article fetch.
            # Never promote a directory observation, an attempted fetch or a missing original.
            body_checked = (source.get("wechatIdentity") and not source.get("missingAssets")
                            and checked == source.get("bodyCheckedAt") == source.get("lastAttemptAt"))
            if checked and (not source.get("warning") or body_checked):
                result["verifiedDate"] = datetime.fromisoformat(checked).date().isoformat()
            elif path not in changed and previous.get("verifiedDate"):
                result["verifiedDate"] = previous["verifiedDate"]
        if result != previous:
            needs_reload |= any(previous.get(k) != result.get(k) for k in ("warning", "verifiedDate"))
            needs_reload |= _observed_date(previous) != _observed_date(result)
            db.execute("UPDATE documents SET source=? WHERE version=? AND path=?", (_json(result), version, path))
    return needs_reload


def _sync_copies(db: sqlite3.Connection, version: int, paths: set[str], assets: dict,
                 copies: dict[str, dict] | None = None) -> bool:
    """Bind after all attachments have been resolved, including those shared between pages."""
    copies = copies or {}
    paths.update(copies)
    if assets:
        paths.update(path for path, url in db.execute(
            "SELECT path,url FROM links WHERE version=? AND path NOT GLOB 'Knowledge/*'", (version,)
        ) if url in assets)
    changed = False
    for path in paths:
        if path.startswith("Knowledge/") and path not in copies:
            continue
        row = db.execute(
            "SELECT raw,source,restriction FROM documents WHERE version=? AND path=? AND section<>'Knowledge'",
            (version, path),
        ).fetchone()
        if not row:
            if path in copies:
                raise catalog.StaleRevision("待发布的官网资料已变化")
            continue
        raw, encoded, restriction = row
        source = json.loads(encoded)
        reviewed = any(r.get("method") == "understanding" for r in source.get("reviewedFacts", ()))
        if not reviewed and path not in copies and "understanding" not in source:
            continue
        links = database.link_digests(db, version, path)
        if path in copies:
            source["understanding"] = copies[path]
        if not official_copies.current(path, raw, source, links, private=True):
            if path in copies:
                raise catalog.StaleRevision("官网理解副本与当前原件不匹配")
            source.pop("understanding", None)
        if restriction and path in copies:
            raise catalog.StaleRevision("官网资料已限制使用")
        if reviewed:
            from .reviews import prune_understanding

            raw = prune_understanding(path, raw, source, links)
        updated = _json(source)
        if updated != encoded or raw != row[0]:
            fields = _fields(path, parse_document(path, raw))
            db.execute("UPDATE documents SET raw=?,source=?,section=?,title=?,url=?,status=?,verified=? "
                       "WHERE version=? AND path=?", (raw, updated, *fields, version, path))
            changed = True
    return changed


def _local_slot(db: sqlite3.Connection, marker: dict) -> str | None:
    # The JSON reservation is written before COMMIT. It only counts if SQLite
    # also persisted the matching job, even after a power loss or disk-full error.
    pending = marker.get("reservation")
    if (pending and marker["uuid"] == db.execute("SELECT uuid FROM publication").fetchone()[0]
            and db.execute("SELECT 1 FROM tasks WHERE id=?", (pending["task"],)).fetchone()):
        return pending["slot"]
    return marker.get("lastSlot")


def _local_state(path: Path, db: sqlite3.Connection) -> dict:
    marker = ownership.registration(path)
    if not marker or not ownership.registered(path, marker) or marker["uuid"] != database.read_head(db).uuid:
        raise ValueError("资料库登记已发生变化")
    marker["lastSlot"] = _local_slot(db, marker)
    marker.pop("reservation", None)
    return marker


class Repository:
    def __init__(self, path: Path):
        self.path = path.absolute()
        self.vision_model = ""

    def initialize(self, seed_root: Path, local_root: Path | None = None) -> None:
        """Called once by the owning supervisor, before exposing APIs or starting readers."""
        path = database.checked_file(self.path)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        registration = path.with_suffix(".registration.json")
        marker = ownership.registration(path)
        from .migration import check_current

        check_current(path)
        created = not path.exists()
        if created:
            if marker is not None:
                raise ValueError("已登记的资料库丢失或仍有恢复日志，请先还原数据库")
            _create(path, state.io_directory(seed_root.absolute()),
                    state.io_directory(local_root.absolute()) if local_root is not None else None)
        with database.reader(path) as db:
            uid = _validate(db, full=not created)
            if db.execute("SELECT 1 FROM transfer_manifest").fetchone():
                raise ValueError("这是资料库导出文件，请在桌面启动页或通过 --ImportMaterials 停服导入")
            validated_head = database.read_head(db)
            running = db.execute("SELECT id FROM tasks WHERE status='running'").fetchone()
        with _writer(path) as db:
            # The same writer lease protects _record and the scheduler's reservations.
            # Re-read after acquiring it so startup cannot overwrite a concurrent veto.
            current = database.read_head(db)
            if current.uuid != uid:
                raise ValueError("资料库登记已发生变化")
            # A concurrent restriction can advance the epoch. Only abandon candidates
            # and tasks that were present when this instance inspected the database.
            active_task = db.execute("SELECT id FROM tasks WHERE status='running'").fetchone()
            if (current.pending is not None and current != validated_head
                    or active_task is not None and active_task != running):
                raise ValueError("启动检查期间出现新的资料任务或候选版本")
            marker = ownership.registration(path) or {}
            registered = marker.get("uuid") == uid and ownership.registered(path, marker)
            slot = _local_slot(db, marker)
            _recover_activation(db)
            from .review_ledger import recover as recover_reviews

            recover_reviews(db)
            holds = knowledge_store.local_holds(db, marker)
            if holds or (not created and db.execute(
                f"""SELECT 1 FROM documents WHERE section='Knowledge'
                    AND (restriction<>'' OR instr(source,'"rejected"')>0
                         OR {knowledge_decisions.SAFETY_FILTER}) LIMIT 1"""
            ).fetchone()):
                knowledge_store.apply_holds(db, holds, recover_previews=True)
            _finish_missing(db)
            _enforce_reviews(db)
            _normalize_missing(db)
            db.execute("UPDATE tasks SET status='interrupted',finished=? WHERE status='running'", (_now(),))
            owned = created or bool(registered and marker.get("owned") is True)
            registered_data = {**ownership.identity(path), "uuid": uid, "owned": owned, "lastSlot": slot}
            if holds:
                _update_observations(db, knowledge_store.HOLD_RECORD, holds)
                registered_data["knowledgeHolds"] = holds
            state.write_json(registration, registered_data)
        originals.prune_blobs(self.path)

    def head(self) -> database.Head:
        return database.head(self.path)

    def confirmed_versions(self) -> tuple[int, ...]:
        with database.reader(self.path) as db:
            return tuple(catalog.confirmed(db))

    def identities(self, version: int | None = None) -> dict[str, str]:
        with database.reader(self.path) as db:
            target = version if version is not None else database.read_head(db).active
            return dict(db.execute("SELECT path,identity FROM identities WHERE version=?", (target,)))

    def snapshot(self, version: int | None = None) -> database.Snapshot:
        return database.snapshot(self.path, version)

    def sources(self, version: int | None = None) -> dict[str, dict]:
        with database.reader(self.path) as db:
            return {path: json.loads(value) for path, value in
                    db.execute("SELECT path,source FROM documents WHERE version=?", (version or database.read_head(db).active,))}

    def maintenance(self, name: str) -> dict:
        with database.reader(self.path) as db:
            row = db.execute("SELECT content FROM maintenance WHERE name=?", (name.removesuffix(".json"),)).fetchone()
            return json.loads(row[0]) if row else {}

    def knowledge_receipts(self) -> dict[str, int]:
        """Read only sealed local acknowledgements, including those for pruned versions."""
        with database.reader(self.path) as db:
            return knowledge_state(db)[0]

    def clear_receipts(self, ids: set[str]) -> None:
        if ids:
            with _writer(self.path) as db:
                _update_observations(db, RECEIPTS, dict.fromkeys(ids, False))

    def reserve_website(self, uid: str, version: int, proofs: set[str]) -> None:
        with _writer(self.path) as db:
            head = database.read_head(db)
            if (head.uuid != uid or head.pending != version or not db.execute(
                    "SELECT 1 FROM versions WHERE id=? AND confirmed=0", (version,)).fetchone()
                    or proofs.intersection(website_receipts(db))):
                raise catalog.StaleRevision("官网候选版本已变化")
            _update_observations(db, WEBSITE_RECEIPTS, dict.fromkeys(proofs, -version))

    def clear_website(self, uid: str, proofs: dict[str, int]) -> None:
        if proofs:
            with _writer(self.path) as db:
                head = database.read_head(db)
                if head.uuid != uid:
                    raise catalog.StaleRevision("官网资料库已变化")
                saved = website_receipts(db)
                _update_observations(db, WEBSITE_RECEIPTS, {
                    key: False for key, value in proofs.items()
                    if saved.get(key) == value and head.pending != abs(value)})

    def clear_reviews(self, moves: dict) -> None:
        with _writer(self.path) as db:
            current = knowledge_transfer._read(db, knowledge_transfer.REVIEWS)
            _update_observations(db, knowledge_transfer.REVIEWS, {
                stamp: False for stamp, move in moves.items() if current.get(stamp) == move})

    def missing_by_identity(self) -> dict[str, int]:
        with database.reader(self.path) as db:
            return _missing_observations(db)

    def missing(self) -> dict[str, int]:
        """Expose path labels for the current view without conflating identities across versions."""
        with database.reader(self.path) as db:
            counts = _missing_observations(db)
            rows = db.execute("SELECT path,identity FROM identities JOIN publication ON active=version")
            return {path: counts[identity] for path, identity in rows if identity in counts}

    def set_missing(self, changes: dict[str, int]) -> None:
        with _writer(self.path) as db:
            _update_observations(db, "missing", _resolve_missing(db, changes))

    def assets(self, version: int | None = None) -> dict[str, dict]:
        return originals.assets(self.path, version)

    def links(self, version: int | None = None) -> dict[str, list[str]]:
        return originals.links(self.path, version)

    def has_blob(self, sha256: str) -> bool:
        return originals.has_blob(self.path, sha256)

    def put_blob(self, data: bytes | originals.Blob) -> str:
        return originals.put_blob(self.path, data)

    def restrict(self, reasons: dict[str, str], *, version: int | None = None) -> None:
        if not reasons:
            return
        with _writer(self.path) as db:
            versions = [version] if version is not None else [row[0] for row in db.execute("SELECT id FROM versions")]
            _restrict_versions(db, {target: reasons for target in versions}, {})

    def restrict_versions(self, reasons: dict[int, dict[str, str]], *, withdrawn: dict[str, bool] | None = None,
                          memberships: dict[int, dict[str, tuple[str, str]]] | None = None) -> None:
        if not any(reasons.values()) and not withdrawn and not memberships:
            return
        with _writer(self.path) as db:
            if memberships:
                _limit_memberships(db, memberships)
            _restrict_versions(db, reasons, withdrawn or {})

    def withdrawn(self) -> set[str]:
        return set(self.maintenance("withdrawn"))

    def revoke_reviews(self, revision: str, withdrawn: dict[str, str]) -> str:
        """Block an exact scoped claim before publishing its replacement."""
        with _writer(self.path) as db:
            head = database.read_head(db)
            if head.revision != revision or head.pending is not None:
                raise catalog.StaleRevision("资料已变化，请重新核对原件")
            _revoke_reviews(db, withdrawn)
            return database.read_head(db).revision

    def refresh(self, parent: int, *, sources: dict[str, dict], assets: dict[str, dict],
                links: dict[str, list[str]] | None = None, missing: dict[str, int] | None = None) -> None:
        """Refresh check timestamps, warnings and missing originals, retaining the previous revision."""
        with _writer(self.path) as db:
            current = _require_parent(db, parent)
            if current.pending is not None:
                raise RuntimeError("已有待发布的资料版本")
            _check_version(db, parent)
            # The same warning count can move from a picture package to a parameter workbook.
            parameters = database.parameter_receipts(db, parent)
            reload = _update_sources(db, parent, sources, {}, refresh=True)
            originals.update_assets(db, parent, assets, links or {}, supplement=True)
            if (_sync_copies(db, parent, sources.keys() | (links or {}).keys(), assets) or reload
                    or parameters != database.parameter_receipts(db, parent)):
                from .review_ledger import check_publication

                check_publication(db, current.revision)
                db.execute("UPDATE publication SET epoch=epoch+1")
            _check_revocations(db, parent)
            _seal(db, parent)
            _backfill_pages(db)
            _defer_missing(db, missing)

    def stage(self, parent: int, changes: dict[str, str | None], *, sources: dict[str, dict] | None = None,
              assets: dict[str, dict] | None = None, links: dict[str, list[str]] | None = None,
              missing: dict[str, int] | None = None, expected_revision: str | None = None,
              understandings: dict[str, dict] | None = None) -> int:
        return self._stage(parent, changes, sources=sources, assets=assets, links=links, missing=missing,
                           expected_revision=expected_revision, understandings=understandings)

    def stage_removal(self, parent: int, changes: dict[str, str | None], *, expected_revision: str,
                      datasets: dict[str, str], restrictions: dict[str, str], sources: dict[str, dict],
                      assets: dict[str, dict], links: dict[str, list[str]]) -> int:
        """Delete or restore existing manual pairs in a pinned candidate only."""
        restored = {path for path, raw in changes.items() if raw is not None}
        if (not changes or not expected_revision or datasets.keys() != changes.keys()
                or sources.keys() != restored or links.keys() != restored or restrictions.keys() != restored
                or any(not path.startswith("Knowledge/") for path in changes)
                or any(not url.startswith("knowledge:") for url in assets)
                or {url for values in links.values() for url in values} != assets.keys()):
            raise ValueError("删除或恢复范围无效")
        return self._stage(parent, changes, sources=sources, assets=assets, links=links, missing=None,
                           expected_revision=expected_revision, understandings=None, removals=datasets,
                           restrictions=restrictions)

    def _stage(self, parent: int, changes: dict[str, str | None], *, sources: dict[str, dict] | None,
               assets: dict[str, dict] | None, links: dict[str, list[str]] | None, missing: dict[str, int] | None,
               expected_revision: str | None, understandings: dict[str, dict] | None,
               removals: dict[str, str] | None = None, restrictions: dict[str, str] | None = None) -> int:
        from . import veto
        from .review_ledger import check_publication

        fields = {path: (knowledge_store.fields(path, raw, (sources or {}).get(path, {}))
                         if path.startswith("Knowledge/") else _fields(path, parse_document(path, raw)))
                  for path, raw in changes.items() if raw is not None}
        with _writer(self.path) as db:
            current = _require_parent(db, parent, expected_revision)
            if current.pending is not None:
                raise RuntimeError("已有待发布的资料版本")
            # Commit checks the inverse condition (no pending candidate) in its
            # own writer transaction. No process lock is needed during preload.
            check_publication(db, current.revision)
            _check_version(db, parent)
            if removals is not None:
                owners = dict(db.execute(
                    "SELECT path,json_extract(source,'$.knowledge.dataset') FROM documents "
                    "WHERE version=? AND path IN (SELECT value FROM json_each(?)) AND section='Knowledge'",
                    (parent, _json(list(removals))),
                ))
                if any(not name or owners.get(path) != name
                       or path in sources and sources[path]["knowledge"]["dataset"] != name
                       for path, name in removals.items()):
                    raise catalog.StaleRevision("录入资料归属已变化")
            version = db.execute("INSERT INTO versions(created,confirmed) VALUES('',0) RETURNING id").fetchone()[0]
            db.execute("INSERT INTO documents SELECT ?,path,raw,source,restriction,section,title,url,status,verified "
                       "FROM documents WHERE version=?", (version, parent))
            db.execute("INSERT INTO assets SELECT ?,url,digest,metadata FROM assets WHERE version=?", (version, parent))
            db.execute("INSERT INTO links SELECT ?,path,position,url FROM links WHERE version=?", (version, parent))
            db.execute("INSERT INTO manual_frames SELECT ?,path,location,digest FROM manual_frames WHERE version=?",
                       (version, parent))
            for path, raw in changes.items():
                if raw is None:
                    if path.startswith("Knowledge/") and removals is None:
                        raise ValueError("录入资料须通过专用入口删除或撤下")
                    db.execute("DELETE FROM documents WHERE version=? AND path=?", (version, path))
                    continue
                db.execute("INSERT INTO documents VALUES(?,?,?,'{}','',?,?,?,?,?) "
                           "ON CONFLICT(version,path) DO UPDATE SET raw=excluded.raw,restriction='',"
                           "section=excluded.section,title=excluded.title,url=excluded.url,"
                           "status=excluded.status,verified=excluded.verified", (version, path, raw, *fields[path]))
            if restrictions:
                db.executemany("UPDATE documents SET restriction=? WHERE version=? AND path=?",
                               ((reason, version, path) for path, reason in restrictions.items()))
            _update_sources(db, version, sources or {}, changes)
            knowledge_store.check_safety(db, sources or {})
            originals.update_assets(db, version, assets or {}, links or {}, supplement=False)
            _sync_copies(db, version, changes.keys() | (sources or {}).keys() | (links or {}).keys(),
                         assets or {}, understandings)
            veto.website_safety(db, version, parent, candidate=True)
            _check_revocations(db, version)
            if not db.execute("SELECT 1 FROM documents WHERE version=?", (version,)).fetchone():
                raise ValueError("不能发布空资料库")
            _index_evidence(db, version, parent)
            knowledge_store.validate_links(db, version)
            knowledge_frames.validate(db, version)
            _seal(db, version)
            _enforce_reviews(db)
            _defer_missing(db, missing, version)
            db.execute("UPDATE publication SET pending=?,operation=operation+1", (version,))
        return version

    def prepare_rollback(self, target: int | None = None) -> int:
        from .review_ledger import check_publication

        with _writer(self.path) as db:
            current = database.read_head(db)
            if target is None:
                target = current.previous
            if (type(target) is not int or current.pending is not None or target == current.active
                    or not db.execute("SELECT 1 FROM versions WHERE id=? AND confirmed=1", (target,)).fetchone()):
                raise RuntimeError("没有可回退的版本或已有待发布的版本")
            check_publication(db, current.revision)
            _check_version(db, target)
            _check_revocations(db, target)
            db.execute("UPDATE publication SET pending=?,operation=operation+1", (target,))
            return target

    def activate(self, version: int, parent: int, *, generation: int | None = None,
                 expected_epoch: int | None = None, max_versions: int = 3,
                 task: str | None = None, report: dict | None = None,
                 receipt: str | knowledge_transfer.Review | review_ledger.Cutover | None = None) -> None:
        """Publish once. Pointer, task outcome, retention and observations commit together."""
        started = monotonic()
        if type(max_versions) is not int or not 1 <= max_versions <= 10:
            raise ValueError("资料版本保留数量必须为 1 至 10")
        with _writer(self.path) as db:
            current = _require_parent(db, parent)
            if (current.pending != version or generation is not None and current.operation != generation
                    or expected_epoch is not None and current.epoch != expected_epoch):
                raise RuntimeError("候选版本已变化")
            _check_version(db, version)
            _check_revocations(db, version)
            fresh = db.execute("UPDATE versions SET confirmed=1,created=? WHERE id=? AND confirmed=0",
                               (_now(), version)).rowcount
            if fresh:
                _update_observations(db, WEBSITE_RECEIPTS, {
                    key: version for key, candidate in website_receipts(db).items() if candidate == -version})
                _seal(db, version)
                _remember_columns(db, version)
            else:
                _update_observations(db, "lastRollback", {"epoch": current.epoch + 1})
            previous = None if fresh and max_versions == 1 else parent
            db.execute("UPDATE publication SET active=pending,previous=?,pending=NULL,epoch=epoch+1", (previous,))
            from . import review_ledger, veto

            cutover = receipt if isinstance(receipt, review_ledger.Cutover) else None
            if cutover is not None:
                if not fresh:
                    raise ValueError("审核单不能用于历史回退")
                # Compare both sealed originals before retention can remove the parent.
                review_ledger.finish(db, cutover, current)
                receipt = None
            if isinstance(receipt, knowledge_transfer.Review):
                knowledge_transfer.reviewed(db, current, version, receipt)
                receipt = receipt.key
            if receipt is not None:
                if (not fresh or not isinstance(receipt, str) or not re.fullmatch("[0-9a-f]{32}", receipt)
                        or receipt in _receipts(db)):
                    raise ValueError("录入发布回执无效或已存在")
                _update_observations(db, RECEIPTS, {receipt: version})
            editions = catalog.confirmed(db)
            safety = knowledge_store.propagate_safety(db, version, parent) if fresh else None
            website = veto.website_safety(db, version, parent, candidate=False) if fresh else None
            removed = _retain(db, editions, max_versions) if fresh else []
            if safety and previous is not None:
                knowledge_store.seal_retained_safety(db, version, *safety)
            if website and previous is not None:
                veto.seal_website_history(db, version, website)
            summary = {**(report or {}), "published": version, "version": version, "versionName": editions[version].name,
                       "prunedVersions": removed, "prunedVersionNames": [editions[v].name for v in removed]}
            if fresh:
                _backfill_pages(db)
            _finish_missing(db, candidate=version if summary.get("complete", True) else None)
            if summary["prunedVersions"]:
                _normalize_missing(db)
            if "collection" in summary:
                summary["collection"]["durationMs"]["publish"] = round((monotonic() - started) * 1000)
            if task is not None:
                if not db.execute("UPDATE tasks SET finished=?,status='success',report=? "
                                  "WHERE id=? AND status='running'", (_now(), _json(summary), task)).rowcount:
                    raise RuntimeError("任务不存在或已结束")
        if report is not None:
            report.update(summary)

    def discard(self, version: int) -> None:
        with _writer(self.path) as db:
            if db.execute("UPDATE publication SET pending=NULL WHERE pending=?", (version,)).rowcount:
                _finish_missing(db)
                db.execute("DELETE FROM versions WHERE id=? AND confirmed=0", (version,))

    def rollback(self, target: int | None = None) -> int:
        """Local convenience for offline maintenance without supervised readers."""
        parent = self.head().active
        version = self.prepare_rollback(target)
        try:
            self.activate(version, parent)
        except BaseException:
            self.discard(version)
            raise
        return version

    def start(self, task_id: str, kind: str, slot: str | None = None) -> None:
        with _writer(self.path) as db:
            if database.read_head(db).pending is not None:
                raise RuntimeError("已有待发布的资料版本")
            if db.execute("SELECT 1 FROM tasks WHERE status='running'").fetchone():
                raise RuntimeError("更新任务正在运行")
            marker = _local_state(self.path, db)
            if slot is not None and (marker["lastSlot"] or "") >= slot:
                raise RuntimeError("本时段已执行过更新任务")
            db.execute("INSERT INTO tasks VALUES(?,?,?,NULL,'running','{}','{}')", (task_id, kind, _now()))
            if slot is not None:
                marker["reservation"] = {"slot": slot, "task": task_id}
                state.write_json(self.path.with_suffix(".registration.json"), marker)

    def progress(self, task_id: str, progress: dict) -> None:
        with _writer(self.path) as db:
            db.execute("UPDATE tasks SET progress=? WHERE id=? AND status='running'", (_json(progress), task_id))

    def finish(self, task_id: str, status: str, report: dict) -> dict | None:
        """Retire only the active task's draft. Return a durable publication if already committed."""
        if status not in ("success", "failed", "cancelled", "interrupted"):
            raise ValueError("更新结果无效")
        with _writer(self.path) as db:
            row = db.execute("SELECT status,report FROM tasks WHERE id=?", (task_id,)).fetchone()
            if not row or row[0] != "running" and not (row[0] == "success" and json.loads(row[1]).get("published")):
                raise RuntimeError("任务不存在或已结束")
            if (ownership.registration(self.path) or {}).get("reservation"):
                state.write_json(self.path.with_suffix(".registration.json"), _local_state(self.path, db))
            if row[0] == "running":
                _recover_activation(db)
                _finish_missing(db, task=task_id if status == "success" and report.get("complete", True) else None)
                db.execute("UPDATE tasks SET finished=?,status=?,report=? WHERE id=? AND status='running'",
                           (_now(), status, _json(report), task_id))
            db.execute("DELETE FROM tasks WHERE rowid NOT IN (SELECT rowid FROM tasks ORDER BY rowid DESC LIMIT 30)")
        originals.prune_blobs(self.path)
        return json.loads(row[1]) if row[0] == "success" else None

    def last_slot(self) -> str | None:
        with database.reader(self.path) as db:
            return _local_slot(db, ownership.registration(self.path) or {})

    def advance_slot(self, slot: str) -> None:
        """A hot schedule edit only affects future slots, even across a restart."""
        with _writer(self.path) as db:
            marker = _local_state(self.path, db)
            if slot > (marker["lastSlot"] or ""):
                marker["lastSlot"] = slot
                state.write_json(self.path.with_suffix(".registration.json"), marker)

    def overview(self) -> dict:
        return catalog.overview(self.path)

    def documents(self, section: str = "", q: str = "", page: int = 1, page_size: int = 25, *,
                  version: int | None = None, revision: str | None = None, status: str = "", source: str = "",
                  origin: str = "") -> dict:
        return catalog.documents(self.path, section, q, page, page_size, version=version, revision=revision,
                                 status=status, source=source, origin=origin)

    def document(self, path: str, *, version: int | None = None, revision: str | None = None) -> dict | None:
        return catalog.document(self.path, path, version=version, revision=revision)

    def history(self) -> dict:
        return catalog.history(self.path)

    def report(self, id: str) -> dict | None:
        return catalog.report(self.path, id)
