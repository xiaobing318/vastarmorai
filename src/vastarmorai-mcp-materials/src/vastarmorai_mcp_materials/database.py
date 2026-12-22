"""Read-only, revision-consistent views of the manager's portable materials database."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import sqlite3

from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path


APPLICATION_ID = 0x56414D53  # VAMS
FORMAT = 2


@dataclass(frozen=True, slots=True)
class Head:
    active: int
    previous: int | None
    pending: int | None
    epoch: int
    uuid: str = ""
    operation: int = 0

    @property
    def revision(self) -> str:
        """New on every confirmed cutover or safety change, including A → B → A."""
        return f"{self.uuid}:{self.active}:{self.epoch}"


@dataclass(frozen=True, slots=True)
class Snapshot:
    head: Head
    version: int
    documents: dict[str, str]
    restrictions: dict[str, str]
    warnings: dict[str, str]
    checked_at: dict[str, str] = field(default_factory=dict)
    attempted_at: dict[str, str] = field(default_factory=dict)


def attempt_date(checked: object, last_attempt: object) -> str:
    """A failed visit can advance the attempt date only."""
    dates = []
    for value in (checked, last_attempt):
        if isinstance(value, str):
            try:
                dates.append(datetime.fromisoformat(value).date().isoformat())
            except ValueError:
                continue
    return max(dates, default="")


def checked_file(path: Path) -> Path:
    path = checked_path(path.absolute())
    for suffix in ("-journal", "-shm", "-wal"):
        sidecar = checked_path(path.with_name(path.name + suffix))
        if suffix != "-journal" and sidecar.exists():
            raise ValueError("资料库不能包含 WAL 或共享内存文件")
    return path


def check_format(db: sqlite3.Connection) -> None:
    if (db.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID
            or db.execute("PRAGMA user_version").fetchone()[0] != FORMAT
            or db.execute("PRAGMA journal_mode").fetchone()[0] != "delete"):
        raise ValueError("无法识别资料库或资料库版本不兼容")


@contextmanager
def reader(path: Path, *, timeout: float = 2.0) -> Iterator[sqlite3.Connection]:
    uri = ordinary_path(checked_file(path)).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=timeout)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        check_format(db)
        yield db


def read_head(db: sqlite3.Connection) -> Head:
    row = db.execute("SELECT active,previous,pending,epoch,uuid,operation FROM publication WHERE id=1").fetchone()
    if row is None:
        raise ValueError("资料库缺少发布记录")
    return Head(*row)


def head(path: Path) -> Head:
    with reader(path, timeout=0.18) as db:
        return read_head(db)


def snapshot(path: Path, version: int | None = None) -> Snapshot:
    """Read metadata and text in one short transaction. Never open a BLOB here."""
    documents, restrictions, warnings, checked_at, attempted_at = {}, {}, {}, {}, {}
    with reader(path) as db:
        current = read_head(db)
        if version is None:
            version = current.active
        if version != current.pending and not db.execute(
            "SELECT 1 FROM versions WHERE id=? AND confirmed=1", (version,),
        ).fetchone():
            raise ValueError("资料版本不再可用")
        rows = db.execute(
            "SELECT path,raw,restriction,json_extract(source,'$.warning'),json_extract(source,'$.verifiedDate'),"
            "json_extract(source,'$.checkedAt'),json_extract(source,'$.lastAttemptAt'),"
            "json_extract(source,'$.albumFingerprint'),json_extract(source,'$.fingerprint') "
            "FROM documents WHERE version=? ORDER BY path", (version,),
        )
        for key, raw, restriction, warning, verified_date, checked, last_attempt, roster, visible in rows:
            documents[key] = raw
            if restriction:
                restrictions[key] = restriction
            if warning:
                warnings[key] = str(warning)
            elif roster and roster != visible:
                # Format 2 exports can predate explicit warnings for filtered album members.
                warnings[key] = "微信专辑目录不完整，无法确认最新一篇。"
            if verified_date and not restriction:
                checked_at[key] = verified_date
            if attempted := attempt_date(checked, last_attempt):
                attempted_at[key] = attempted
    if not documents:
        raise ValueError("资料库缺少文档")
    return Snapshot(current, version, documents, restrictions, warnings, checked_at, attempted_at)
