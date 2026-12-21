"""Bounded administrative views of confirmed materials revisions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.materials import CATEGORY_DIRECTORIES, parse_document


_SUMMARY = ("path,title,section,url,status,coalesce(json_extract(source,'$.verifiedDate'),verified),"
            "coalesce(json_extract(source,'$.warning'),''),restriction")
_SUMMARY_KEYS = ("path", "title", "section", "sourceUrl", "sourceStatus", "verifiedAt", "warning")
_TASK_KEYS = ("id", "kind", "status", "startedAt", "finishedAt", "progress", "report")
_TASK_FIELDS = "id,kind,status,started,finished,progress,report"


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


def _summary(row: tuple) -> dict:
    return {**dict(zip(_SUMMARY_KEYS, row)), "restricted": bool(row[7]) or row[4] == "changed_unverified"}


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
        report = {k: v for k, v in report.items() if k in (
            "counts", "complete", "error", "published", "version", "versionName", "prunedVersions", "prunedVersionNames")}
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


def _stats(db: sqlite3.Connection, version: int) -> dict:
    rows = db.execute(
        "SELECT section,count(*),sum(status='body_verified'),sum(restriction<>'' OR status='changed_unverified') "
        "FROM documents WHERE version=? GROUP BY section", (version,),
    ).fetchall()
    count, size = db.execute(
        "SELECT count(*),coalesce(sum(length(data)),0) FROM blobs "
        "WHERE sha256 IN (SELECT digest FROM assets WHERE version=?)", (version,),
    ).fetchone()
    return {"sections": {row[0]: row[1] for row in rows}, "documentCount": sum(row[1] for row in rows),
            "verifiedCount": sum(row[2] for row in rows), "restrictedCount": sum(row[3] for row in rows),
            "assetCount": count, "assetBytes": size}


def versions(path: Path) -> dict:
    with database.reader(path) as db:
        head = database.read_head(db)
        editions = confirmed(db)
        items = [{"version": version, "versionName": edition.name, "createdAt": edition.created, **_stats(db, version)}
                 for version, edition in editions.items()]
        return {**_pointers(head, editions), "items": items}


def overview(path: Path) -> dict:
    with database.reader(path) as db:
        head = database.read_head(db)
        editions = confirmed(db)
        checked = db.execute("SELECT max(finished) FROM tasks WHERE kind IN ('check','update','scheduled')").fetchone()[0]
        running = db.execute(f"SELECT {_TASK_FIELDS} FROM tasks WHERE status='running'").fetchone()
        local = db.execute("SELECT content FROM maintenance WHERE name='localChanges'").fetchone()
        return {**_pointers(head, editions), "previousVersion": head.previous,
                **_stats(db, head.active), "lastCheckedAt": checked,
                "running": _task(running, editions) if running else None, "localChanges": json.loads(local[0]) if local else []}


def documents(path: Path, section: str = "", q: str = "", page: int = 1, page_size: int = 25, *,
              version: int | None = None, revision: str | None = None) -> dict:
    if page < 1 or not 1 <= page_size <= 100 or section and section not in CATEGORY_DIRECTORIES:
        raise ValueError("无效的资料分类或分页参数")
    with database.reader(path) as db:
        head, selected = selection(db, version, revision)
        where = "FROM documents WHERE version=? AND (?='' OR section=?) AND (?='' OR instr(lower(raw),lower(?))>0)"
        args = (selected, section, section, q, q)
        total = db.execute("SELECT count(*) " + where, args).fetchone()[0]
        rows = db.execute(f"SELECT {_SUMMARY} {where} ORDER BY path LIMIT ? OFFSET ?",
                          (*args, page_size, (page - 1) * page_size))
        return {"version": selected, "revision": head.revision, "items": [_summary(row) for row in rows],
                "total": total, "page": page, "pageSize": page_size}


def document(db_path: Path, path: str, *, version: int | None = None, revision: str | None = None) -> dict | None:
    with database.reader(db_path) as db:
        head, selected = selection(db, version, revision)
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
    parsed = parse_document(path, row[8])
    metadata = json.loads(json.dumps(parsed.metadata, default=lambda value: value.isoformat()))
    source = json.loads(row[9])
    if source.get("verifiedDate"):
        metadata.update(verified_at=source["verifiedDate"], last_checked_at=source["verifiedDate"])
    return {**_summary(row), "version": selected, "revision": head.revision, "restriction": row[7],
            "identity": identity[0], "identityReview": bool(identity[1]),
            "htmlArchive": "stored" if archived else "digest" if source.get("htmlSha256") else "none",
            "body": row[8].split("+++", 2)[-1].strip(), "metadata": metadata, "source": source, "assets": assets}
