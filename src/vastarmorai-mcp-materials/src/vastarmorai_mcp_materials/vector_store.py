"""Shared identity and read-only validation for the disposable semantic index."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import TYPE_CHECKING

from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path

from . import database, retrieval

if TYPE_CHECKING:
    from .materials import MaterialDocument

APPLICATION_ID = 0x56415643  # VAVC
FORMAT = 1
FILENAME = "materials-vectors.sqlite3"
type Stamp = tuple[int, int, int, int, int]


def cache_path(path: Path) -> Path:
    """Keep a managed cache under the same home. Isolated stores stay isolated."""
    profile = path.absolute().parent
    if profile.parent.name == "data":
        return profile.parent.parent / "cache" / profile.name / FILENAME
    return profile / "cache" / FILENAME


def registration(path: Path) -> dict:
    with checked_path(path).open("rb") as stream:
        raw = stream.read(1025)
    data = json.loads(raw) if len(raw) <= 1024 else None
    if not (isinstance(data, dict) and set(data) - {"stage"} == {"cache", "device", "inode"}
            and ("stage" not in data or valid_generation(data["stage"]))
            and data["cache"] == FILENAME and type(data["device"]) is int
            and type(data["inode"]) is int and data["inode"] > 0):
        raise ValueError("向量缓存登记无效")
    return data


def stamp(path: Path) -> Stamp:
    info = database.checked_file(path).stat()
    marker = registration(path.with_suffix(".registration.json"))
    if (info.st_dev, info.st_ino) != (marker["device"], marker["inode"]):
        raise ValueError("向量缓存文件已被替换")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True, slots=True)
class Manifest:
    revision: str
    model: str
    digest: str
    prompts: dict[str, str]
    documents: dict[str, tuple[str, ...]]

    @property
    def identity(self) -> tuple[str, str, str, int]:
        return self.revision, self.model, self.digest, len(self.prompts)


def manifest(revision: str, documents: Iterable[MaterialDocument], digest: str) -> Manifest:
    prompts, entries = {}, {}
    for document in documents:
        pairs = tuple(retrieval.document_keys(document))
        if pairs:
            entries[document.relative_path] = tuple(key for key, _ in pairs)
            prompts.update(pairs)
    # Bind each ordered list of passages to its source. Identical prompts still
    # share one embedding across documents, path changes and revisions.
    data = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return Manifest(revision, retrieval.model_key(digest), hashlib.sha256(data).hexdigest(), prompts, entries)


def valid_generation(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{32}", value) is not None


def check_format(db: sqlite3.Connection) -> None:
    if (db.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID
            or db.execute("PRAGMA user_version").fetchone()[0] != FORMAT
            or db.execute("PRAGMA journal_mode").fetchone()[0] != "delete"):
        raise ValueError("无法识别向量缓存格式")


def checksum(model: str, key: str, value: bytes) -> bytes:
    return hashlib.sha256(model.encode() + key.encode() + value).digest()


def checked_chunk(model: str, key: str, value: bytes, fingerprint: bytes) -> retrieval.Vector:
    if (not isinstance(value, bytes) or len(value) != retrieval.BINARY_VECTOR.size
            or checksum(model, key, value) != fingerprint):
        raise ValueError("向量摘要不匹配")
    return retrieval.checked_vector(retrieval.BINARY_VECTOR.unpack(value))


def checked_rows(db: sqlite3.Connection, target: Manifest) -> dict[str, retrieval.Vector]:
    rows = {}
    for key, value, fingerprint in db.execute("SELECT digest,value,checksum FROM vectors"):
        if key not in target.prompts:
            raise ValueError("向量缓存包含过期内容")
        rows[key] = checked_chunk(target.model, key, value, fingerprint)
    if rows.keys() != target.prompts.keys():
        raise ValueError("向量缓存不完整")
    return rows


def load(path: Path, target: Manifest) -> Mapping[str, tuple[retrieval.Vector, ...]]:
    """Only the lifespan worker loads a whole, ready, revision-matched index."""
    uri = ordinary_path(database.checked_file(path)).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.05)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        check_format(db)
        row = db.execute("SELECT generation,revision,model,manifest,total,ready FROM metadata WHERE id=1").fetchone()
        if not row or not valid_generation(row[0]) or row[1:] != (*target.identity, 1):
            return {}
        rows = checked_rows(db, target)
    return {path: tuple(rows[key] for key in keys) for path, keys in target.documents.items()}
