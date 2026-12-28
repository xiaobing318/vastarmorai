"""Validate exports read-only, then localize a verified, private staging copy."""

from dataclasses import dataclass
from hashlib import file_digest, sha256 as digest
import json
import os
from pathlib import Path, PurePosixPath
import sqlite3
import stat
from uuid import uuid4

from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.materials import CATEGORY_DIRECTORIES, parse_document

from .. import __version__
from . import export_check, export_history, knowledge_retained, knowledge_transfer, ownership, veto
from .repository import _MAINTENANCE, _missing_observations, _validate
from .schema import encode, writer

_SHARED = {*_MAINTENANCE, "reviewed", "missing", "columnOrigins", "withdrawn", veto.RECORD, "revokedReviews",
           knowledge_retained.RECORD, knowledge_transfer.RECORD}
_ASSET = {"sha256", "size", "mime", "finalUrl", "etag", "lastModified", "hashedAt", "checkedAt"}
_INVALID = "请使用本版本导出的完整资料库文件"
_AUDIT = {
    "manual-downloads": dict(counts=dict, items=list, resources=list),
    "source-manifest": dict(scope=dict, counts=dict, products=list, drivers=list, wechat=dict, news=list,
                            wallpapers=list, dealers=list, shops=list, sources=list, image_evidence=dict,
                            parameter_attachments=dict),
    "parameter-source-differences": dict(matching_rule=str, summary=dict, products=list),
    "source-conflicts": dict(items=list),
}


@dataclass(frozen=True, slots=True)
class Transfer:
    uuid: str
    active: int
    versions: tuple[int, ...]
    complete: bool
    sha256: str
    size: int


def _manifest(db: sqlite3.Connection, kind: str) -> str:
    """Cover selection, high water mark, history and all content seals, including a single-edition full export."""
    hasher = digest(encode([database.FORMAT, __version__, kind]).encode())
    for query in (
        "SELECT * FROM publication ORDER BY id",
        "SELECT * FROM sqlite_sequence ORDER BY name",
        "SELECT * FROM versions ORDER BY id",
        "SELECT * FROM tasks ORDER BY id",
    ):
        hasher.update(b"\0")
        for row in db.execute(query):
            hasher.update(encode(row).encode())
    return hasher.hexdigest()


def seal(db: sqlite3.Connection, *, complete: bool) -> None:
    kind = "all" if complete else "single"
    db.execute("INSERT INTO transfer_manifest(id,kind,producer,digest) VALUES(1,?,?,?)",
               (kind, __version__, _manifest(db, kind)))


def _assets(db: sqlite3.Connection) -> None:
    # Each asset can have several public names. Its bytes are copied exactly once.
    if db.execute("SELECT 1 FROM assets a WHERE NOT EXISTS "
                  "(SELECT 1 FROM links WHERE version=a.version AND url=a.url) LIMIT 1").fetchone():
        raise ValueError("导出资料包含未关联文档的原件")
    if db.execute("SELECT sha256 FROM blobs EXCEPT SELECT digest FROM assets "
                  "EXCEPT SELECT digest FROM source_pages EXCEPT SELECT digest FROM manual_frames LIMIT 1").fetchone():
        raise ValueError("导出资料包含未引用的原件或画面")
    for data, size in db.execute("SELECT metadata,length(data) FROM assets JOIN blobs ON sha256=digest"):
        row = json.loads(data)
        if (encode(row) != data or row.keys() - _ASSET
                or "size" in row and (type(row["size"]) is not int or row["size"] != size)
                or any(not isinstance(v, str) and v is not None for k, v in row.items() if k != "size")):
            raise ValueError("原件元数据或长度不一致")


def _unique(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("维护记录包含重复字段")
    return value


def _baseline(db: sqlite3.Connection) -> None:
    # Historical seed text can outlive the last edition that still has its path.
    # A seed is always a document. A nested object is never a private note slot.
    _missing_observations(db)
    for name, text in db.execute("SELECT name,content FROM maintenance"):
        if name not in {*_MAINTENANCE, "reviewed", "withdrawn", "columnOrigins"}:
            continue
        values = json.loads(text, object_pairs_hook=_unique)
        if not isinstance(values, dict):
            raise ValueError("资料来源维护记录无效")
        if name in _AUDIT:
            fields = dict(schema_version=int, checked_at=str, **_AUDIT[name])
            if values.keys() != fields.keys() or any(type(values[key]) is not kind for key, kind in fields.items()):
                raise ValueError("资料清单或核验记录结构错误")
        elif name in ("withdrawn", "columnOrigins"):
            if any(not key or value is not True for key, value in values.items()):
                raise ValueError("原件核验状态无效")
        elif name == "reviewed":
            for key, raw in values.items():
                path = PurePosixPath(key)
                if (not isinstance(raw, str) or not path.parts or path.parts[0] not in CATEGORY_DIRECTORIES
                        or path.as_posix() != key or "\\" in key or path.suffix.lower() != ".md"):
                    raise ValueError("资料原文基线无效")
                parse_document(key, raw)


def validate_export(db: sqlite3.Connection) -> bool:
    """Only published, closed references are portable. No queue, grant or local receipt follows the copy."""
    database.check_format(db)
    _validate(db, full=True)
    head = database.read_head(db)
    rows = db.execute("SELECT kind,producer,digest FROM transfer_manifest").fetchall()
    if (not rows or len(rows) != 1 or head.pending is not None or head.operation != 0
            or db.execute("SELECT 1 FROM review_operations LIMIT 1").fetchone()
            or set(k for k, in db.execute("SELECT name FROM maintenance")) - _SHARED
            or db.execute("SELECT name FROM sqlite_sequence").fetchall() != [("versions",)]):
        raise ValueError(_INVALID)
    kind, producer, stamp = rows[0]
    if producer != __version__:
        raise ValueError(f"导出程序版本与当前版本不一致，请使用 vastarmorai {__version__} 导出的资料库文件")
    if kind not in ("single", "all") or _manifest(db, kind) != stamp:
        raise ValueError("资料库导出范围、版本或任务摘要不匹配")
    if kind == "single" and (head.previous is not None or db.execute("SELECT 1 FROM tasks LIMIT 1").fetchone()
                             or db.execute("SELECT id FROM versions").fetchall() != [(head.active,)]):
        raise ValueError("单版本导出范围不一致")
    _assets(db)
    _baseline(db)
    export_history.validate(db)
    veto.validate(db, portable=True)
    export_check.validate(db)
    return kind == "all"


def _identity(path: Path) -> tuple:
    checked = database.checked_file(path)
    info = checked.stat()
    if not stat.S_ISREG(info.st_mode) or checked.with_name(checked.name + "-journal").exists():
        raise ValueError("请选择不含恢复日志的独立资料库导出文件")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def inspect_file(source: Path) -> Transfer:
    """Do not attach, recover, upgrade or create any side files next to an input."""
    from .migration import _check_header, _reject_legacy_files

    source = source.absolute()
    before = _identity(source)
    _reject_legacy_files(source)
    _check_header(source, source.stat())
    with database.reader(source) as db:
        complete = validate_export(db)
        head = database.read_head(db)
        versions = tuple(v for v, in db.execute("SELECT id FROM versions ORDER BY id"))
        with source.open("rb") as stream:
            info = os.fstat(stream.fileno())
            if (info.st_dev, info.st_ino) != before[:2]:
                raise ValueError("选择的资料库文件已被替换")
            value = file_digest(stream, "sha256").hexdigest()
    if before != _identity(source):
        raise ValueError("校验过程中资料库发生变化")
    return Transfer(head.uuid, head.active, versions, complete, value, before[2])


def _limits(path: Path) -> dict:
    with database.reader(path) as db:
        uid = _validate(db, full=True)
        marker = ownership.registration(path) or {}
        if (marker.get("uuid") != uid or not ownership.registered(path, marker)
                or database.read_head(db).pending is not None
                or db.execute("SELECT 1 FROM transfer_manifest").fetchone()
                or db.execute("SELECT 1 FROM tasks WHERE status='running'").fetchone()
                or db.execute("SELECT 1 FROM review_operations WHERE state NOT IN ('done','aborted','expired')").fetchone()):
            raise ValueError("目标资料库未登记或仍有未完成任务")
        return veto.project(db, target=True)


def prepare_import(staged: Path, target: Path | None, *, sha256: str) -> str:
    """Only the stopped import coordinator may pass an exclusively owned, same-volume copy here."""
    if staged.stat().st_nlink != 1 or target is not None and staged.samefile(target):
        raise ValueError("资料库暂存文件必须独立")
    metadata = inspect_file(staged)
    if metadata.sha256 != sha256:
        raise ValueError("资料库暂存摘要与预检不一致")
    limits = _limits(target) if target is not None else None
    uid = uuid4().hex
    with writer(staged) as db:
        if database.read_head(db).uuid != metadata.uuid:
            raise ValueError("暂存资料库标识已变化")
        db.execute("DELETE FROM transfer_manifest")
        if limits:
            veto.reconcile(db, limits)
        db.execute("UPDATE publication SET uuid=?,epoch=epoch+1,operation=0", (uid,))
        _validate(db, full=True)
    return uid
