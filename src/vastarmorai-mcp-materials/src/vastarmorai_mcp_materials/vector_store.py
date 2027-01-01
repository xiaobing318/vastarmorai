"""Shared identity and read-only validation for the disposable semantic index."""
from __future__ import annotations

from array import array
from collections.abc import Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
from typing import TYPE_CHECKING

from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path

from . import database, retrieval
from .config import EmbeddingSettings, validate_dimensions

if TYPE_CHECKING:
    from .materials import MaterialDocument

APPLICATION_ID = 0x56415643  # VAVC
FORMAT = 1
FILENAME = "materials-vectors.sqlite3"
type Stamp = tuple[int, int, int, int, int]


def ready_token(revision: str, model: str, stamp: Stamp) -> str:
    """Match a loaded official index without exposing the database or file identity."""
    return hashlib.sha256(json.dumps([revision, model, stamp]).encode()).hexdigest()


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
    dimensions: int
    prompts: dict[str, str]
    documents: dict[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        validate_dimensions(self.dimensions)

    @property
    def identity(self) -> tuple[str, str, str, int]:
        return self.revision, self.model, self.digest, len(self.prompts)


def manifest(revision: str, documents: Iterable[MaterialDocument], settings: EmbeddingSettings) -> Manifest:
    model = retrieval.model_key(settings)
    prompts, entries = {}, {}
    for document in documents:
        pairs = tuple(retrieval.document_keys(document, settings))
        if pairs:
            entries[document.relative_path] = tuple(key for key, _ in pairs)
            prompts.update(pairs)
    # Bind each ordered list of passages to its source. Identical prompts still
    # share one embedding across documents, path changes and revisions.
    data = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return Manifest(revision, model, hashlib.sha256(data).hexdigest(), settings.dimensions, prompts, entries)


def valid_generation(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{32}", value) is not None


def check_format(db: sqlite3.Connection) -> None:
    if (db.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID
            or db.execute("PRAGMA user_version").fetchone()[0] != FORMAT
            or db.execute("PRAGMA journal_mode").fetchone()[0] != "delete"):
        raise ValueError("无法识别向量缓存格式")


def checksum(model: str, key: str, value: bytes) -> bytes:
    return hashlib.sha256(model.encode() + key.encode() + value).digest()


def _unit(vector: retrieval.Vector) -> bool:
    return abs(math.hypot(*vector) - 1) <= retrieval.UNIT_TOLERANCE


def encode(vector: retrieval.Vector, dimensions: int) -> bytes:
    validate_dimensions(dimensions)
    # The client already normalized the response before reducing it to float32.
    # A second normalization can round components differently on cache reload.
    if not (isinstance(vector, array) and vector.typecode == "f" and len(vector) == dimensions and _unit(vector)):
        vector = retrieval.checked_vector(vector, dimensions)
    if sys.byteorder == "little":
        return vector.tobytes()
    copy = vector[:]
    copy.byteswap()
    return copy.tobytes()


def checked_chunk(target: Manifest, key: str, value: bytes, fingerprint: bytes) -> retrieval.Vector:
    if (not isinstance(value, bytes) or len(value) != 4 * target.dimensions
            or checksum(target.model, key, value) != fingerprint):
        raise ValueError("向量摘要不匹配")
    vector = array("f", value)
    if sys.byteorder != "little":
        vector.byteswap()
    if not _unit(vector):
        raise ValueError("缓存向量未归一化")
    return vector


def check_rows(db: sqlite3.Connection, target: Manifest, *,
               vectors: dict[str, retrieval.Vector] | None = None) -> None:
    """Validate every expected digest once. Only the reader keeps decoded vectors."""
    missing = set(target.prompts)
    for key, value, fingerprint in db.execute("SELECT digest,value,checksum FROM vectors"):
        if key not in missing:
            raise ValueError("向量缓存包含过期内容")
        missing.remove(key)
        vector = checked_chunk(target, key, value, fingerprint)
        if vectors is not None:
            vectors[key] = vector
    if missing:
        raise ValueError("向量缓存不完整")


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
        rows = {}
        check_rows(db, target, vectors=rows)
    return {path: tuple(rows[key] for key in keys) for path, keys in target.documents.items()}
