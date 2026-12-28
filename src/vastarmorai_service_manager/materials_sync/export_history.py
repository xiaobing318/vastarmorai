"""Portable, completed job summaries. Never transfer local requests or diagnostics."""

from datetime import datetime
import json
import re
import sqlite3
from uuid import uuid4

from .schema import encode

_KINDS = {"check", "update", "scheduled", "review", "rollback", "supplement", "other"}
_FINISHED = {"success", "failed", "cancelled", "interrupted"}


def _number(value: object) -> bool:
    return type(value) is int and 0 <= value < 2**63


def _name(value: object) -> bool:
    return value is None or isinstance(value, str) and bool(re.fullmatch(r"[0-9]{4}(?:-[0-9]{2}){5}", value))


def _timestamp(raw: str) -> str:
    if not re.fullmatch(r"[0-9T:.+\-Z]+", raw) or len(raw) > 40 or datetime.fromisoformat(raw).tzinfo is None:
        raise ValueError("资料任务时间无效")
    return raw


def summary(value: dict) -> dict:
    report = {k: value[k] for k in ("published", "version", "pendingReviewCount") if _number(value.get(k))}
    if type(value.get("complete")) is bool:
        report["complete"] = value["complete"]
    if "versionName" in value and _name(value["versionName"]):
        report["versionName"] = value["versionName"]
    pruned = value.get("prunedVersions")
    if isinstance(pruned, list) and all(map(_number, pruned)):
        report["prunedVersions"] = pruned
        names = value.get("prunedVersionNames")
        if isinstance(names, list) and len(names) == len(pruned) and all(map(_name, names)):
            report["prunedVersionNames"] = names
    for key, allowed in (("counts", ("pages", "records", "assets", "bytes", "requests")),
                         ("external", ("pending", "blocked", "articles", "verified"))):
        if isinstance(group := value.get(key), dict):
            fields = {k: group[k] for k in allowed if _number(group.get(k))}
            if key == "external" and type(group.get("complete")) is bool:
                fields["complete"] = group["complete"]
            if fields:
                report[key] = fields
    return report


def transfer(source: sqlite3.Connection, copy: sqlite3.Connection) -> None:
    rows = source.execute("SELECT kind,started,finished,status,report FROM tasks "
                          "WHERE finished IS NOT NULL ORDER BY rowid")
    for kind, started, finished, status, raw in rows:
        if status in _FINISHED:
            copy.execute("INSERT INTO tasks VALUES(?,?,?,?,?,'{}',?)",
                         (uuid4().hex, kind if kind in _KINDS else "other", _timestamp(started),
                          _timestamp(finished), status, encode(summary(json.loads(raw)))))


def validate(db: sqlite3.Connection) -> None:
    for ident, kind, started, finished, status, progress, raw in db.execute("SELECT * FROM tasks"):
        if (not re.fullmatch("[0-9a-f]{32}", ident) or kind not in _KINDS or not finished
                or status not in _FINISHED or progress != "{}" or raw != encode(summary(json.loads(raw)))):
            raise ValueError("导入库只能包含已结束任务的脱敏记录")
        _timestamp(started)
        _timestamp(finished)
