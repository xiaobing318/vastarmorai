from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from jsonschema import Draft202012Validator
from vastarmorai_mcp_runtime.paths import paths
from vastarmorai_mcp_runtime.runtime import ServerSettings

from . import engines


@dataclass(frozen=True, slots=True)
class WebConfig:
    server: ServerSettings
    protocol_version: str
    provider: str
    references_file: Path | None = None
    auto_engine_order: tuple[str, ...] = engines.DEFAULT_AUTO_ORDER


def load_config(path: Path) -> WebConfig:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    schema_name = "vastarmorai-mcp-websearch.schema.json"
    resource = files(__package__).joinpath(schema_name)
    if not resource.is_file():
        root = Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]
        resource = root / schema_name
    validator = Draft202012Validator(json.loads(resource.read_text(encoding="utf-8")))
    error = next(validator.iter_errors(raw), None)
    if error:
        raise ValueError(f"Invalid websearch configuration at {error.json_path} ({error.validator})")
    server = ServerSettings.from_config(raw["server"])
    settings = raw["websearch"]
    references_file = settings.get("referencesFile")
    order = engines.DEFAULT_AUTO_ORDER
    if "autoEngineOrder" in settings:
        engines.validate_auto_engine_order(settings["autoEngineOrder"])
        order = tuple(settings["autoEngineOrder"])
    return WebConfig(
        server,
        raw["protocolVersion"], settings.get("provider", "auto"),
        path.absolute().parent / references_file if references_file is not None else None,
        order,
    )


def valid_provider_key(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 8192 and all("!" <= c <= "~" for c in value)


def installation_key_file() -> Path:
    # Frozen MCP processes share the current user's keys with the desktop and supervisor.
    root = paths().config if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[4]
    return root / "vastarmorai-secrets.json"


def selected_key(provider: str) -> str | None:
    if provider == "auto":
        return None
    try:
        data = json.loads(installation_key_file().read_text(encoding="utf-8-sig"))
        keys = data.get("keys") if isinstance(data, dict) else None
        key = keys.get(provider) if isinstance(keys, dict) else None
        if valid_provider_key(key):
            return key
    except (OSError, UnicodeError, ValueError):
        pass
    return None
