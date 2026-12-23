"""Python MCP implementations bundled with the launcher."""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def is_service_id(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) <= 64
        and re.fullmatch(r"vastarmorai-mcp-[a-z0-9]+(?:-[a-z0-9]+)*", value) is not None
    )


@dataclass(frozen=True, slots=True)
class ServiceProvider:
    run: Callable[[list[str]], None]
    tools: Callable[[], Iterable[str]]
    validate_settings: Callable[[dict[str, Any]], None]
    child_settings: Callable[[dict[str, Any], Callable[[str], Path], bool], dict[str, Any]]


def _run_materials(argv: list[str]) -> None:
    from vastarmorai_mcp_materials.cli import main

    main(argv, managed=True)


def _materials_tools() -> Iterable[str]:
    from vastarmorai_mcp_materials.server import TOOL_CATEGORIES

    return TOOL_CATEGORIES.keys()


def _validate_materials(settings: dict[str, Any]) -> None:
    if settings["defaultLimit"] > settings["maxLimit"]:
        raise ValueError("settings.defaultLimit must not exceed settings.maxLimit")


def _materials_child_settings(
    settings: dict[str, Any], resolve: Callable[[str], Path], validate_files: bool,
) -> dict[str, Any]:
    from vastarmorai_mcp_materials.config import material_io_path

    root = resolve(settings["root"])
    if validate_files and not material_io_path(root).is_dir():
        raise ValueError(f"Missing materials.root directory: {root}")
    return {"materials": {**settings, "root": str(root)}}


def _run_websearch(argv: list[str]) -> None:
    from vastarmorai_mcp_websearch.cli import main

    main(argv, managed=True)


def _websearch_tools() -> Iterable[str]:
    from vastarmorai_mcp_websearch import TOOL_NAMES

    return TOOL_NAMES


def _validate_websearch(settings: dict[str, Any]) -> None:
    if "autoEngineOrder" in settings:
        from vastarmorai_mcp_websearch.engines import validate_auto_engine_order

        validate_auto_engine_order(settings["autoEngineOrder"])


def _websearch_child_settings(
    settings: dict[str, Any], resolve: Callable[[str], Path], validate_files: bool,
) -> dict[str, Any]:
    child = {"provider": settings.get("provider", "auto")}
    if "fallbackToFree" in settings:
        child["fallbackToFree"] = settings["fallbackToFree"]
    if "autoEngineOrder" in settings:
        child["autoEngineOrder"] = list(settings["autoEngineOrder"])
    if "referencesFile" in settings:
        child["referencesFile"] = str(resolve(settings["referencesFile"]))
    return {"websearch": child}


PROVIDERS = {
    "websearch": ServiceProvider(_run_websearch, _websearch_tools, _validate_websearch, _websearch_child_settings),
    "materials": ServiceProvider(_run_materials, _materials_tools, _validate_materials, _materials_child_settings),
}


def get_provider(service_type: str) -> ServiceProvider:
    try:
        return PROVIDERS[service_type]
    except KeyError:
        raise ValueError("Unsupported MCP service type") from None


def instance_tools(path: Path, service: dict) -> list[str]:
    tools = list(get_provider(service["type"]).tools())
    if service["type"] == "materials":
        from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL
        from .materials_sync.runtime import is_builtin

        if is_builtin(path, service):
            tools.append(KNOWLEDGE_TOOL)
    return tools


def run_service(service_type: str, argv: list[str]) -> None:
    get_provider(service_type).run(argv)
