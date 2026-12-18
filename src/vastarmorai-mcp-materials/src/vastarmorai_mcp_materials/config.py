from __future__ import annotations

import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from vastarmorai_mcp_runtime.paths import checked_path
from vastarmorai_mcp_runtime.runtime import ServerSettings


@dataclass(frozen=True, slots=True)
class EmbeddingSettings:
    port: int
    digest: str
    pid: int
    started: float

    def __post_init__(self) -> None:
        if (type(self.port) is not int or not 0 < self.port < 65536
                or not isinstance(self.digest, str) or not re.fullmatch("[0-9a-f]{64}", self.digest)
                or type(self.pid) is not int or self.pid <= 0
                or type(self.started) not in (float, int) or self.started <= 0 or not math.isfinite(self.started)):
            raise ValueError("Invalid managed embedding service identity")


@dataclass(frozen=True, slots=True)
class MaterialSettings:
    root: Path
    default_limit: int
    max_limit: int
    per_result_character_limit: int
    total_character_limit: int
    database: Path | None = None
    embedding: EmbeddingSettings | None = None
    embedding_state: Path | None = None


def current_embedding(settings: MaterialSettings) -> EmbeddingSettings | None:
    """Resolve each supervised generation independently of MCP startup or restart."""
    if settings.embedding_state is None:
        return settings.embedding
    try:
        with checked_path(settings.embedding_state).open("rb") as stream:
            raw = stream.read(1025)
        if len(raw) > 1024:
            return None
        identity = json.loads(raw)
        if identity:
            return EmbeddingSettings(**identity)
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        pass  # A revoked or unreadable descriptor disables only semantic expansion.
    return None


@dataclass(frozen=True, slots=True)
class AppConfig:
    path: Path
    protocol_version: str
    server: ServerSettings
    materials: MaterialSettings


def material_io_path(path: Path) -> Path:
    """Use extended Windows paths while walking even a short root's long descendants."""
    if os.name != "nt":
        return path
    absolute = os.path.abspath(path)
    if absolute.startswith(("\\\\?\\", "\\\\.\\")):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise ValueError(f"Configuration file does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Configuration root must be an object: {path}")
    return value


def _validate_json(instance: dict[str, Any], schema_path: Path) -> None:
    schema = _read_json(schema_path)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(instance), key=lambda item: list(item.path))
    if errors:
        details = " | ".join(error.message for error in errors)
        raise ValueError(f"Configuration does not match {schema_path.name}: {details}")


def load_server_config(
    path: str | Path, *, database: Path | None = None, embedding: EmbeddingSettings | None = None,
    embedding_state: Path | None = None,
) -> AppConfig:
    config_path = Path(path).resolve()
    raw = _read_json(config_path)
    schema_name = "vastarmorai-mcp-materials.schema.json"
    schema_path = config_path.with_name(schema_name)
    if not schema_path.is_file():
        if getattr(sys, "frozen", False):
            schema_path = Path(sys._MEIPASS) / schema_name
        else:
            schema_path = Path(__file__).with_name(schema_name)
            if not schema_path.is_file():
                schema_path = Path(__file__).resolve().parents[2] / schema_name
    _validate_json(raw, schema_path)

    server = ServerSettings.from_config(raw["server"])
    materials = raw["materials"]
    if materials["defaultLimit"] > materials["maxLimit"]:
        raise ValueError("materials.defaultLimit must not exceed materials.maxLimit")

    root_value = Path(materials["root"])
    if not root_value.is_absolute():
        root_value = config_path.parent / root_value
    material_root = root_value.resolve()
    if database is None and not material_io_path(material_root).is_dir():
        raise ValueError(f"Materials root does not exist or is not a directory: {material_root}")

    return AppConfig(
        path=config_path,
        protocol_version=raw["protocolVersion"],
        server=server,
        materials=MaterialSettings(
            root=material_root,
            default_limit=int(materials["defaultLimit"]),
            max_limit=int(materials["maxLimit"]),
            per_result_character_limit=int(materials["perResultCharacterLimit"]),
            total_character_limit=int(materials["totalCharacterLimit"]),
            database=database,
            embedding=embedding,
            embedding_state=embedding_state,
        ),
    )
