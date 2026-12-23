"""Check database registration without importing the indexing or service stack."""

from pathlib import Path
import re
import sqlite3

from vastarmorai_mcp_materials import database

from .. import state


def registration(path: Path) -> dict | None:
    marker = state.read_json(path.with_suffix(".registration.json"))
    if marker is not None and not (
            set(marker) - {"lastSlot", "reservation", "knowledgeHolds"} == {"uuid", "device", "inode", "owned"}
            and isinstance(marker.get("knowledgeHolds", {}), dict)
            and all(re.fullmatch("[0-9a-f]{64}", k) and type(v) is int and v > 0
                    for k, v in marker.get("knowledgeHolds", {}).items())
            and (marker.get("lastSlot") is None or isinstance(marker["lastSlot"], str))
            and ("reservation" not in marker or (
                isinstance(marker["reservation"], dict) and set(marker["reservation"]) == {"task", "slot"}
                and all(isinstance(v, str) and v for v in marker["reservation"].values())))
            and type(marker["owned"]) is bool
            and type(marker["device"]) is int and type(marker["inode"]) is int
            and isinstance(marker["uuid"], str) and re.fullmatch("[0-9a-f]{32}", marker["uuid"])):
        raise ValueError("资料库登记内容无效，已保留原文件")
    return marker


def identity(path: Path) -> dict:
    info = database.checked_file(path).stat()
    return {"device": info.st_dev, "inode": info.st_ino}


def registered(path: Path, marker: dict) -> bool:
    info = identity(path)
    return bool(info["inode"]) and all(marker.get(k) == v for k, v in info.items())


def is_owned(path: Path) -> bool:
    """Only a database created here and still registered may be purged."""
    try:
        marker = registration(path) or {}
        if marker.get("owned") is not True or not registered(path, marker):
            return False
        with database.reader(path) as db:
            return db.execute("SELECT uuid FROM publication WHERE id=1").fetchone() == (marker.get("uuid"),)
    except (ValueError, OSError, sqlite3.Error):
        return False
