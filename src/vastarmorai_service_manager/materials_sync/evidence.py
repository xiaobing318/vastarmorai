"""Stable document identities and content-addressed original pages."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import sqlite3
from urllib.parse import urlsplit
from uuid import uuid4

from vastarmorai_mcp_materials.materials import parse_document
from vastarmorai_mcp_materials.wechat import identity as wechat_identity

from . import comparison
from .adapters.contracts import business_key
from .schema import encode


def _alias(path: str, raw: str, source: dict) -> str:
    explicit = source.get("identityKey")
    if isinstance(explicit, str) and explicit:
        return explicit
    document = parse_document(path, raw)
    try:
        return business_key(path, document.metadata, document.body, source.get("facts")) or ""
    except (ValueError, KeyError, TypeError):
        # A legacy record may predate the current adapter. Preserve its own identity.
        return ""


def _wechat_alias(path: str, raw: str | None, url: str) -> str:
    """A publisher share can store the original article as its display URL."""
    if not raw or "mp.weixin.qq.com/" not in raw:
        return ""
    try:
        origin = url if urlsplit(url).hostname == "mp.weixin.qq.com" else parse_document(path, raw).metadata["source_url"]
        key = wechat_identity(origin)
    except (ValueError, KeyError):
        return ""
    return "wechat:" + key if key.count("|") == 3 else ""


def index_evidence(db: sqlite3.Connection, version: int, parent: int | None = None) -> None:
    """Resolve only unambiguous business keys. Paths can preserve, but never merge, old records."""
    history = defaultdict(set)
    previous = {}
    for old, path, identity, alias, url, raw in db.execute(
        "SELECT version,path,identity,alias,url,CASE WHEN alias='' THEN raw END "
        "FROM identities JOIN versions ON id=version JOIN documents USING(version,path) WHERE confirmed=1",
    ):
        if not alias:
            alias = _wechat_alias(path, raw, url)
        if alias:
            history[alias].add(identity)
        if old == parent:
            previous[path] = (identity, alias, url, raw)

    records = {}
    counts = Counter()
    for path, raw, value, url in db.execute("SELECT path,raw,source,url FROM documents WHERE version=?", (version,)):
        source = json.loads(value)
        if path.startswith("Knowledge/"):
            owner = source["knowledge"]["id"]
            records[path] = "knowledge:" + owner, False, owner
            continue
        official = urlsplit(url).hostname in {"www.vastarmor.com", "www.vastarmor.com.cn"}
        key = _alias(path, raw, source) if official else _wechat_alias(path, raw, url)
        stored = source.get("wechatIdentity")
        review = (bool(source.get("identityReview")) or (official and not key)
                  or bool(stored and key != f"wechat:{stored}"))
        identity = None
        if path in previous:
            old_id, old_key, old_url, old_raw = previous[path]
            # Keyless manual material retains its prior identity only for the same
            # source. An unresolved official row requires an exact evidence match.
            if key == old_key and (key or (url == old_url and (not review or raw == old_raw))):
                identity = old_id
        records[path] = key, review, identity
        counts[key] += 1

    rows = []
    for path, (key, review, identity) in records.items():
        if key and (counts[key] > 1 or len(history[key]) > 1):
            review = True
        if not identity and key and not review and history[key]:
            identity, = history[key]
        rows.append((version, path, identity or uuid4().hex, key, int(review)))
    db.executemany("INSERT INTO identities VALUES(?,?,?,?,?)", rows)
    attach_pages(db, version)


def identity_conflicts(db: sqlite3.Connection) -> dict[int, set[str]]:
    """Also catch ambiguity inherited through a different branch of retained history."""
    affected = defaultdict(set)
    for version, path in db.execute(
        "SELECT version,path FROM identities WHERE alias IN ("
        "SELECT alias FROM identities WHERE alias<>'' GROUP BY alias "
        "HAVING max(review)=1 OR count(DISTINCT identity)>1)",
    ):
        affected[version].add(path)
    return affected


def restrict_conflicts(db: sqlite3.Connection, version: int, paths: set[str]) -> bool:
    """Restrict unresolved records and their citations before either can be indexed."""
    start = db.total_changes
    sources = {}
    endpoints = {}
    for path, value, url in db.execute("SELECT path,source,url FROM documents WHERE version=?", (version,)):
        source = json.loads(value)
        sources[path] = source
        endpoints[path] = comparison.with_endpoint(source, url)
    dependents = comparison.dependents(endpoints)
    reasons = {path: "官网条目的业务身份无法唯一确认，等待人工核验" for path in paths}
    for dependent in comparison.affected_paths(dependents, paths) - paths:
        reasons[dependent] = "关联的官网资料身份不明确，等待人工核验"
    for path in paths:
        source = sources[path]
        if source.get("identityReview") is not True:
            source["identityReview"] = True
            db.execute("UPDATE documents SET source=? WHERE version=? AND path=?", (encode(source), version, path))
    db.executemany("UPDATE identities SET review=1 WHERE version=? AND path=? AND review=0",
                   ((version, path) for path in paths))
    # A managed changed_unverified document is already withheld. Preserve any
    # earlier, more specific withdrawal reason rather than replacing it.
    db.executemany("UPDATE documents SET restriction=? WHERE version=? AND path=? "
                   "AND restriction='' AND status<>'changed_unverified'",
                   ((reason, version, path) for path, reason in reasons.items()))
    return db.total_changes != start


def attach_pages(db: sqlite3.Connection, version: int) -> None:
    """A digest alone is not an archive. Require the exact matching response bytes."""
    db.execute(
        "INSERT INTO source_pages(version,path,digest) "
        "SELECT version,path,sha256 FROM documents JOIN blobs ON sha256=json_extract(source,'$.htmlSha256') "
        "WHERE version=? ON CONFLICT(version,path) DO NOTHING", (version,),
    )


def missing_pages(db: sqlite3.Connection) -> list[int]:
    """Find retained revisions whose historical digest can now be substantiated."""
    return [row[0] for row in db.execute(
        "SELECT DISTINCT version FROM documents JOIN versions ON id=version "
        "JOIN blobs ON sha256=json_extract(source,'$.htmlSha256') LEFT JOIN source_pages USING(version,path) "
        "WHERE confirmed=1 AND source_pages.digest IS NULL",
    )]
