from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vastarmorai_mcp_runtime.runtime import ServerSettings

from jsonschema import Draft202012Validator


@dataclass(frozen=True, slots=True)
class MaterialSettings:
    root: Path
    default_limit: int
    max_limit: int
    per_result_character_limit: int
    total_character_limit: int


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


def load_server_config(path: str | Path) -> AppConfig:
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
    if not material_io_path(material_root).is_dir():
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
        ),
    )
