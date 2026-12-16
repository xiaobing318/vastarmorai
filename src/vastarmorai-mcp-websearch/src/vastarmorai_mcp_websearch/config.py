from __future__ import annotations

import json
import os
import stat
import sys
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from jsonschema import Draft202012Validator
from vastarmorai_mcp_runtime.paths import checked_path, paths
from vastarmorai_mcp_runtime.runtime import ServerSettings

from . import engines


@dataclass(frozen=True, slots=True)
class WebConfig:
    server: ServerSettings
    protocol_version: str
    provider: str
    references_file: Path | None = None
    auto_engine_order: tuple[str, ...] = engines.DEFAULT_AUTO_ORDER
    fallback_to_free: bool = True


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
        order, settings.get("fallbackToFree", True),
    )


def valid_provider_key(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 8192 and all("!" <= c <= "~" for c in value)


def installation_key_file() -> Path:
    return checked_path(paths().config / "vastarmorai-secrets.json")


def selected_key(provider: str) -> str | None:
    """Only an absent file or an unusable individual key permits anonymous fallback."""
    if provider == "auto":
        return None
    path = installation_key_file()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        return None
    with os.fdopen(descriptor, "r", encoding="utf-8-sig") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Unsafe search key file")
        data = json.load(stream)
        if not os.path.samestat(info, checked_path(path).lstat()):
            raise ValueError("Search key file changed during read")
    if not isinstance(data, dict) or not isinstance(data.get("keys"), dict):
        raise ValueError("Invalid search key file")
    key = data["keys"].get(provider)
    return key if valid_provider_key(key) else None
