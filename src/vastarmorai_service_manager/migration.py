"""在写入前核验当前用户的数据库、管理员凭据和搜索密钥。"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from functools import cache
from pathlib import Path

from .admin_auth import Credential
from .config import read_json
from .installation import check_link

CREDENTIAL = "admin-auth.json"
DATABASES = ("analytics.sqlite3", "sessions.sqlite3")
TASKS = {
    "webui_tasks": {"id", "token_hash", "run_id", "started", "inference_started", "generated", "ended",
                    "elapsed", "state"},
    "webui_task_run": {"singleton", "run_id", "owner", "closed"},
    "webui_task_maintenance": {"singleton", "last_cleanup"},
}


def _columns(db: sqlite3.Connection) -> dict[str, set[str]]:
    tables = db.execute("SELECT name FROM sqlite_schema WHERE type IN ('table','view') AND name NOT GLOB 'sqlite_*'")
    return {name: {row[0] for row in db.execute("SELECT name FROM pragma_table_info(?)", (name,))}
            for (name,) in tables}


@cache
def _baseline(session: bool) -> dict[str, set[str]]:
    from . import analytics, session_archive

    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(session_archive.SCHEMA if session else analytics._SCHEMA)
        return _columns(db)


def _analytics_format(db: sqlite3.Connection, columns: dict[str, set[str]], *, upgrade=False) -> bool:
    version, owner, fresh = db.execute("""
        SELECT user_version, application_id,
               schema_version=0 AND page_count<=1 AND NOT EXISTS(SELECT 1 FROM sqlite_schema)
        FROM pragma_user_version, pragma_application_id, pragma_schema_version, pragma_page_count
    """).fetchone()
    if version or owner or db.execute("SELECT 1 FROM sqlite_schema WHERE type IN ('view','trigger')").fetchone():
        return False
    if fresh:
        # A rolled-back first write leaves zero bytes or just the WAL header page.
        return True
    usage = _baseline(False)
    if upgrade:
        # Existing in-process repairs are narrower than accepting arbitrary partial schemas.
        # Keep installation checks strict, including the gateway ownership columns.
        if "usage_cursor" in columns:
            columns["usage_cursor"].add("read_from")
        if "usage_model_day" in columns:
            columns["usage_model_day"].add("observed")
        if usage.keys() - {"usage_config"} <= columns.keys():
            columns.setdefault("usage_config", usage["usage_config"])
        if "webui_tasks" in columns and not {"inference_started", "run_id"} <= columns["webui_tasks"]:
            columns["webui_tasks"].update(("inference_started", "run_id"))
            for name, fields in TASKS.items():
                columns.setdefault(name, fields)
    return columns in (usage, TASKS, usage | TASKS)


def begin_analytics(db: sqlite3.Connection, schema: str) -> None:
    """Keep identification, DDL, column migrations and initial data under one writer lock."""
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("BEGIN IMMEDIATE")
    if not _analytics_format(db, _columns(db), upgrade=True):
        raise sqlite3.DatabaseError("不支持的统计数据库版本或表结构")
    # Both constant schemas contain only CREATE TABLE / INDEX. executescript()
    # would implicitly commit the transaction holding the validation snapshot.
    for statement in schema.split(";"):
        if statement.strip():
            db.execute(statement)


def _verify(db: sqlite3.Connection, name: str, *, full: bool) -> None:
    from .session_archive import is_current_archive

    db.execute("PRAGMA trusted_schema=OFF")
    columns = _columns(db)
    if name == "sessions.sqlite3":
        valid = is_current_archive(db) and columns == _baseline(True)
    else:
        valid = _analytics_format(db, columns)
    if not valid or db.execute("SELECT 1 FROM sqlite_schema WHERE type='trigger'").fetchone():
        raise ValueError(f"不支持的数据库版本或表结构：{name}")
    if full and (db.execute("PRAGMA quick_check").fetchone() != ("ok",)
                 or db.execute("PRAGMA foreign_key_check").fetchone()):
        raise ValueError(f"数据库完整性检查失败：{name}")


def _readonly(path: Path) -> sqlite3.Connection:
    from .session_archive import readonly_archive_uri

    return sqlite3.connect(readonly_archive_uri(path), uri=True, timeout=5)


def validate_data(directory: Path, *, full: bool = False) -> None:
    """Check identifiers and table shapes before opening existing data for writes."""
    check_link(directory)
    credential = directory / CREDENTIAL
    check_link(credential)
    if credential.exists():
        try:
            Credential.parse(read_json(credential))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"管理员凭据损坏或版本不兼容，请恢复备份：{credential}") from None
    for name in DATABASES:
        path = directory / name
        for suffix in ("", "-wal", "-shm", "-journal"):
            check_link(directory / (name + suffix))
        if not path.exists():
            if any((directory / (name + suffix)).exists() for suffix in ("-wal", "-shm", "-journal")):
                raise ValueError(f"数据库缺失但仍存在关联文件：{path}")
            continue
        try:
            with closing(_readonly(path)) as db:
                db.execute("BEGIN")
                _verify(db, name, full=full)
        except sqlite3.Error as exc:
            raise ValueError(f"数据库无法读取：{path}") from exc


def validate_keys(path: Path) -> None:
    check_link(path)
    if not path.exists():
        return
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("搜索密钥文件必须是独立的常规文件")
    raw = read_json(path)
    if not isinstance(raw.get("keys"), dict):
        raise ValueError("搜索密钥文件格式不兼容")
