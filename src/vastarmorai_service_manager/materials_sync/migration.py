"""Check the native SQLite header before SQLite can change an existing file."""
from __future__ import annotations

from contextlib import closing
import os
from pathlib import Path
import sqlite3
import stat

from vastarmorai_mcp_materials import database
from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path

from . import ownership


def _reject_legacy_files(path: Path) -> None:
    """An unfinished older migration, including a broken link, is never ours to resume."""
    marker = os.path.normcase(path.with_suffix(".migration.json").name)
    stem = os.path.normcase(path.stem)
    staging = (f".{marker}.", f"{stem}.v1-", f".{stem}.v2-")
    try:
        with os.scandir(path.parent) as entries:
            for entry in entries:
                name = os.path.normcase(entry.name)
                if name == marker or name.startswith(staging):
                    raise ValueError(f"发现旧版资料库迁移文件，已保留原文件：{entry.name}")
    except FileNotFoundError:
        return


def _check_header(path: Path, identity: os.stat_result) -> None:
    with checked_path(path).open("rb", buffering=0) as stream:
        if not os.path.samestat(identity, os.fstat(stream.fileno())):
            raise ValueError("核对期间资料库已被替换")
        header = stream.read(100)
    if len(header) != 100 or header[:16] != b"SQLite format 3\x00" or header[18:20] != b"\x01\x01":
        raise ValueError("资料库必须为 SQLite DELETE 日志格式")
    if (int.from_bytes(header[60:64], "big") != database.FORMAT
            or int.from_bytes(header[68:72], "big") != database.APPLICATION_ID):
        raise ValueError(f"无法识别资料库，仅支持资料库格式 {database.FORMAT}，已保留原文件")


def check_current(path: Path) -> None:
    """Called under the startup lock. Only SQLite may replay a registered local journal."""
    path = database.checked_file(path)
    _reject_legacy_files(path)
    journal = path.with_name(path.name + "-journal")
    try:
        identity = path.lstat()
    except FileNotFoundError:
        if journal.exists() or ownership.registration(path) is not None:
            raise ValueError("已登记的资料库丢失或仍有恢复日志，请先还原数据库")
        return
    _check_header(path, identity)
    if not os.path.samestat(identity, database.checked_file(path).lstat()):
        raise ValueError("核对期间资料库已被替换")
    try:
        pending = journal.lstat()
    except FileNotFoundError:
        return
    marker = ownership.registration(path)
    if not marker or not ownership.registered(path, marker) or not stat.S_ISREG(pending.st_mode):
        raise ValueError("未登记的资料库不能带有恢复日志，请使用同版单文件导出")
    if (not os.path.samestat(identity, database.checked_file(path).lstat())
            or not os.path.samestat(pending, checked_path(journal).lstat())):
        raise ValueError("资料库或恢复日志已被替换")
    with closing(sqlite3.connect(ordinary_path(path).as_uri() + "?mode=rw", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN EXCLUSIVE")
        db.execute("PRAGMA query_only=ON")
        database.check_format(db)
