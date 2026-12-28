"""Bounded administrative views of confirmed materials revisions."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache, wraps
import json
from pathlib import Path
import sqlite3
from threading import Lock
from zoneinfo import ZoneInfo

from vastarmorai_mcp_materials import database, database_index
from vastarmorai_mcp_materials.documents import split_front_matter
from vastarmorai_mcp_materials.materials import CATEGORY_DIRECTORIES, parse_document

from . import coverage


_SUMMARY = ("path,title,section,CASE WHEN section='Knowledge' THEN '' ELSE url END,status,"
            "coalesce(json_extract(source,'$.verifiedDate'),verified),"
            f"{coverage.WARNING},restriction,{coverage.CONFLICT}")
_SUMMARY_KEYS = ("path", "title", "section", "sourceUrl", "sourceStatus", "verifiedAt", "warning")
_TASK_KEYS = ("id", "kind", "status", "startedAt", "finishedAt", "progress", "report")
_TASK_FIELDS = "id,kind,status,started,finished,progress,report"
_ELIGIBILITY_FILTERS = {"restricted": "restricted", "citable": "verified", "metadata_only": "metadata_only",
                        "unverified": "unverified"}
SECTIONS = frozenset(("", *CATEGORY_DIRECTORIES, "Knowledge"))
ORIGINS = frozenset(("", "official", "manual"))
STATUS_FILTERS = frozenset(("", "body_verified", "changed_unverified", "unavailable", "metadata_unchanged",
                            "partial", "conflict", *_ELIGIBILITY_FILTERS))


class StaleRevision(ValueError):
    """The requested version or the safety state has changed."""


@dataclass(frozen=True)
class Edition:
    created: str
    name: str


def confirmed(db: sqlite3.Connection) -> dict[int, Edition]:
    """按真实时刻排序，保留原始时间串。显示名只精确到秒，不能用于排序或选择。"""
    rows = []
    for version, created in db.execute("SELECT id,created FROM versions WHERE confirmed=1"):
        instant = datetime.fromisoformat(created)
        if instant.tzinfo is None:
            raise ValueError("资料版本缺少时区")
        try:
            local = instant.astimezone(ZoneInfo("Asia/Shanghai"))
        except OverflowError as exc:
            raise ValueError("资料版本时间超出范围") from exc
        rows.append((instant, version, Edition(created, f"{local.year:04d}-{local:%m-%d-%H-%M-%S}")))
    if not rows:
        raise ValueError("资料库缺少已发布版本")
    return {version: edition for _, version, edition in sorted(rows, reverse=True)}


def _pointers(head: database.Head, editions: dict[int, Edition]) -> dict:
    latest = next(iter(editions))
    return {"version": head.active, "versionName": editions[head.active].name,
            "latestVersion": latest, "latestVersionName": editions[latest].name, "revision": head.revision}


def selection(db: sqlite3.Connection, version: int | None, revision: str | None) -> tuple[database.Head, int]:
    """Check and use a version in the same read transaction, including on legacy active reads."""
    head = database.read_head(db)
    selected = head.active if version is None else version
    if (revision is not None and revision != head.revision
            or not db.execute("SELECT 1 FROM versions WHERE confirmed=1 AND id=?", (selected,)).fetchone()):
        raise StaleRevision("资料版本已变化，请刷新后再试")
    return head, selected


def ensure(path: Path, *, version: int | None = None, revision: str | None = None) -> str:
    """Pin the current revision for older clients that did not send one."""
    with database.reader(path) as db:
        head, _ = selection(db, version, revision)
        return head.revision


@dataclass(slots=True)
class _Eligibility:
    lock: Lock = field(default_factory=Lock)
    states: dict[str, str] | None = None


_eligibility_cache_lock = Lock()


@lru_cache(maxsize=16)
def _eligibility_entry(path: Path, version: int, revision: str) -> _Eligibility:
    """Cache only path states, never document bodies. A withdrawal also changes the revision."""
    return _Eligibility()


def _eligibility(path: Path, version: int, revision: str) -> dict[str, str]:
    # lru_cache alone permits duplicate work on concurrent misses. Never hold
    # the cache lock during a scan or make a withdrawal wait for an older scan.
    with _eligibility_cache_lock:
        entry = _eligibility_entry(path, version, revision)
    with entry.lock:
        if entry.states is None:
            # The previous reader may have lost this revision while we waited.
            ensure(path, version=version, revision=revision)
            entry.states = _read_eligibility(path, version, revision)
        return entry.states


def _read_eligibility(path: Path, version: int, revision: str) -> dict[str, str]:
    try:
        snapshot = database.snapshot(path, version)
    except ValueError:
        if database.head(path).revision != revision:
            raise StaleRevision("资料版本已变化，请刷新后再试") from None
        raise
    if snapshot.head.revision != revision:
        raise StaleRevision("资料版本已变化，请刷新后再试")
    states = database_index.evidence_statuses(snapshot)
    # A sealed pair can contain legacy pending text or facts withheld from the serving view.
    eligible = {f"Knowledge/{owner}.md" for owner, item in snapshot.knowledge.items()
                if any(part.get("facts") or part.get("records") for part in item["fragments"])}
    with database.reader(path) as db:
        selection(db, version, revision)
        for key, status, restriction in db.execute(
                "SELECT path,status,restriction FROM documents WHERE version=? AND section='Knowledge'", (version,)):
            verified = status == "body_verified" and key in eligible
            states[key] = "restricted" if restriction else "verified" if verified else "unverified"
    return states


@contextmanager
def _view(path: Path, version: int | None = None, revision: str | None = None
          ) -> Iterator[tuple[sqlite3.Connection, database.Head, int, dict[str, str]]]:
    # 先释放 SQLite 读锁再解析正文和依赖，最后复核所读修订，避免长时间阻塞发布。
    with database.reader(path) as db:
        head, selected = selection(db, version, revision)
    eligibility = _eligibility(path, selected, head.revision)
    with database.reader(path) as db:
        head, _ = selection(db, selected, head.revision)
        yield db, head, selected, eligibility


def _summary(row: tuple, eligibility: dict[str, str]) -> dict:
    state = eligibility[row[0]]
    return {**dict(zip(_SUMMARY_KEYS, row)), "restricted": state == "restricted",
            "citable": state == "verified", "conflict": bool(row[8]), "metadataOnly": state == "metadata_only",
            "partial": bool(row[6])}


def _current(read: Callable[[Path], dict]) -> Callable[[Path], dict]:
    """Retry one unpinned poll if a publication raced the MCP eligibility calculation."""
    @wraps(read)
    def current(path: Path) -> dict:
        try:
            return read(path)
        except StaleRevision:
            return read(path)

    return current


def name_report(report: dict, editions: dict[int, Edition]) -> None:
    """旧报告可能只存了序号，已无法查证的创建时间留空。"""
    def name(version: int) -> str | None:
        return editions[version].name if type(version) is int and version in editions else None

    if "published" in report or "version" in report:
        report.setdefault("versionName", name(report.get("published", report.get("version"))))
    if isinstance(report.get("prunedVersions"), list) and "prunedVersionNames" not in report:
        report["prunedVersionNames"] = [name(v) for v in report["prunedVersions"]]


def _task(row: tuple, editions: dict[int, Edition], *, compact: bool = False) -> dict:
    result = dict(zip(_TASK_KEYS, row, strict=True))
    result["progress"] = json.loads(result["progress"])
    report = json.loads(result["report"])
    name_report(report, editions)
    if compact:
        external = report.get("external")
        report = {k: v for k, v in report.items() if k in (
            "counts", "complete", "error", "published", "version", "versionName", "prunedVersions",
            "prunedVersionNames", "pendingReviewCount")}
        # 主站发布成功时外链仍可能受限。只保留已有统计，缺失字段不补零。
        if isinstance(external, dict):
            report["external"] = {k: v for k, v in external.items() if k in (
                "complete", "pending", "blocked", "articles", "verified")}
    result["report"] = report
    return result


def history(path: Path) -> dict:
    with database.reader(path) as db:
        editions = confirmed(db)
        rows = db.execute(f"SELECT {_TASK_FIELDS} FROM tasks ORDER BY rowid DESC LIMIT 30")
        return {"items": [_task(row, editions, compact=True) for row in rows]}


def report(path: Path, id: str) -> dict | None:
    with database.reader(path) as db:
        row = db.execute(f"SELECT {_TASK_FIELDS} FROM tasks WHERE id=?", (id,)).fetchone()
        return _task(row, confirmed(db)) if row else None


def _stats(db: sqlite3.Connection, version: int, eligibility: dict[str, str]) -> dict:
    rows = db.execute(
        "SELECT section,count(*),sum(status='body_verified') "
        "FROM documents WHERE version=? GROUP BY section", (version,),
    ).fetchall()
    count, size = db.execute(
        "SELECT count(*),coalesce(sum(length(data)),0) FROM blobs "
        "WHERE sha256 IN (SELECT digest FROM assets WHERE version=?)", (version,),
    ).fetchone()
    return {"sections": {row[0]: row[1] for row in rows}, "documentCount": sum(row[1] for row in rows),
            "verifiedCount": sum(row[2] for row in rows),
            "restrictedCount": sum(state == "restricted" for state in eligibility.values()),
            "citableCount": sum(state == "verified" for state in eligibility.values()),
            "assetCount": count, "assetBytes": size}


@_current
def versions(path: Path) -> dict:
    with database.reader(path) as db:
        head = database.read_head(db)
        editions = confirmed(db)
    states = {version: _eligibility(path, version, head.revision) for version in editions}
    with database.reader(path) as db:
        selection(db, head.active, head.revision)
        items = [{"version": version, "versionName": edition.name, "createdAt": edition.created,
                  **_stats(db, version, states[version])} for version, edition in editions.items()]
        return {**_pointers(head, editions), "items": items}


def _recent(db: sqlite3.Connection) -> dict:
    """Report independent attempt, successful main-site update and external clocks."""
    result = dict.fromkeys(("lastCheckedAt", "lastCompleteUpdateAt", "lastSupplementAt", "lastCoverageAt",
                            "lastCoverageKind", "lastCoverageComplete", "lastCoverage", "pendingReviewCount",
                            "external", "discovery"))
    rows = db.execute(
        "SELECT id,kind,status,finished FROM tasks WHERE finished IS NOT NULL "
        "AND kind IN ('check','update','scheduled','supplement') ORDER BY rowid DESC LIMIT 30"
    )
    for task, kind, status, finished in sorted(rows, key=lambda row: datetime.fromisoformat(row[3]), reverse=True):
        if kind == "supplement":
            result["lastSupplementAt"] = result["lastSupplementAt"] or finished
        else:
            result["lastCheckedAt"] = result["lastCheckedAt"] or finished
        if kind == "check" or status not in ("success", "failed"):
            continue
        # A crawl with no publishable changes can fail while still reporting real coverage gaps.
        main_known = result["lastCompleteUpdateAt"] and result["lastCoverageAt"]
        if result["external"] is not None and (kind == "supplement" or main_known):
            continue
        value, = db.execute(
            "SELECT json_extract(report,'$.complete','$.coverage','$.discovery','$.pendingReviewCount','$.external') "
            "FROM tasks WHERE id=?", (task,),
        ).fetchone()
        complete, summary, discovery, pending, external = json.loads(value)
        if isinstance(external, dict) and result["external"] is None:
            result["external"] = external
        if kind == "supplement":
            continue
        if status == "success" and complete is True and not result["lastCompleteUpdateAt"]:
            result["lastCompleteUpdateAt"] = finished
        if isinstance(summary, dict) and result["lastCoverage"] is None:
            result.update(lastCoverageAt=finished, lastCoverageKind=kind, lastCoverage=summary,
                          discovery=discovery, pendingReviewCount=pending,
                          lastCoverageComplete=complete if isinstance(complete, bool) else None)
    return result


@_current
def overview(path: Path) -> dict:
    from . import reviews

    with _view(path) as (db, head, _, eligibility):
        editions = confirmed(db)
        running = db.execute(f"SELECT {_TASK_FIELDS} FROM tasks WHERE status='running'").fetchone()
        local = db.execute("SELECT content FROM maintenance WHERE name='localChanges'").fetchone()
        return {**_pointers(head, editions), "previousVersion": head.previous,
                **_stats(db, head.active, eligibility), **coverage.published(db, head.active, eligibility),
                **_recent(db), "reviewCounts": reviews.stats(db),
                "running": _task(running, editions) if running else None, "localChanges": json.loads(local[0]) if local else []}


def _body(raw: str) -> str:
    return split_front_matter(raw)[1].strip()


def documents(path: Path, section: str = "", q: str = "", page: int = 1, page_size: int = 25, *,
              version: int | None = None, revision: str | None = None, status: str = "", source: str = "",
              origin: str = "") -> dict:
    if (page < 1 or not 1 <= page_size <= 100 or section not in SECTIONS or origin not in ORIGINS
            or status not in STATUS_FILTERS):
        raise ValueError("无效的资料分类或分页参数")
    with _view(path, version, revision) as (db, head, selected, eligibility):
        where = "FROM documents WHERE version=? AND (?='' OR section=?)"
        args = (selected, section, section)
        columns = _SUMMARY
        if origin:
            where += " AND section='Knowledge'" if origin == "manual" else " AND section<>'Knowledge'"
        if q:
            # Reject obvious misses in SQL before splitting the visible body from its private header.
            db.create_function("document_body", 1, _body, deterministic=True)
            where += (" AND (instr(lower(title),lower(?))>0 OR "
                      "(instr(lower(raw),lower(?))>0 AND instr(lower(document_body(raw)),lower(?))>0))")
            args += (q, q, q)
        if origin == "manual":
            # A manual URL is an internal identifier, not the source shown to administrators.
            columns += ",json_extract(source,'$.knowledge.dataset'),json_extract(source,'$.knowledge.state')"
            if source:
                where += " AND instr(lower(json_extract(source,'$.knowledge.dataset')),lower(?))>0"
                args += (source,)
        elif source:
            where += " AND instr(lower(url),lower(?))>0"
            args += (source,)
        if status in _ELIGIBILITY_FILTERS:
            db.create_function("eligibility", 1, eligibility.get)
            where += " AND eligibility(path)=?"
            args += (_ELIGIBILITY_FILTERS[status],)
        elif status == "conflict":
            where += " AND " + coverage.CONFLICT
        elif status == "partial":
            where += f" AND {coverage.WARNING}<>''"
        elif status:
            where += " AND status=?"
            args += (status,)
        total = db.execute("SELECT count(*) " + where, args).fetchone()[0]
        rows = db.execute(f"SELECT {columns} {where} ORDER BY path LIMIT ? OFFSET ?",
                          (*args, page_size, (page - 1) * page_size))
        items = []
        for row in rows:
            item = _summary(row, eligibility)
            if origin == "manual":
                item["dataset"], item["analysisState"] = row[-2:]
            items.append(item)
        return {"version": selected, "revision": head.revision, "items": items, "total": total,
                "page": page, "pageSize": page_size}


def document(db_path: Path, path: str, *, version: int | None = None, revision: str | None = None) -> dict | None:
    with _view(db_path, version, revision) as (db, head, selected, eligibility):
        args = (selected, path)
        row = db.execute(f"SELECT {_SUMMARY},raw,source FROM documents WHERE version=? AND path=?", args).fetchone()
        if not row:
            return None
        identity = db.execute("SELECT identity,review FROM identities WHERE version=? AND path=?", args).fetchone()
        if not identity:
            raise ValueError("资料缺少身份映射")
        archived = db.execute("SELECT 1 FROM source_pages WHERE version=? AND path=?", args).fetchone()
        assets = [{"url": url, "sha256": digest, "mime": mime or "application/octet-stream", "size": size}
                  for url, digest, mime, size in db.execute(
                      "SELECT url,digest,json_extract(metadata,'$.mime'),length(data) FROM links "
                      "JOIN assets USING(version,url) JOIN blobs ON sha256=digest "
                      "WHERE version=? AND path=? ORDER BY position", args)]
    raw = row[9]
    source = json.loads(row[10])
    if source.get("sourceKind") == "manual":
        metadata = {"section": "Knowledge", "source_kind": "manual", "dataset": source["knowledge"]["dataset"]}
    else:
        parsed = parse_document(path, raw)
        metadata = json.loads(json.dumps(parsed.metadata, default=lambda value: value.isoformat()))
    if source.get("verifiedDate"):
        metadata.update(verified_at=source["verifiedDate"], last_checked_at=source["verifiedDate"])
    result = _summary(row, eligibility)
    reason = row[7] or ("当前资料或关联证据已受限" if result["restricted"] else "")
    return {**result, "version": selected, "revision": head.revision, "restriction": reason,
            "identity": identity[0], "identityReview": bool(identity[1]),
            "htmlArchive": "stored" if archived else "digest" if source.get("htmlSha256") else "none",
            "body": _body(raw), "metadata": metadata, "source": source, "assets": assets}
