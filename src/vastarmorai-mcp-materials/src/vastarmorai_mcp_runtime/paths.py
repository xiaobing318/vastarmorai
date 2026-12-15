"""User directories shared by the desktop, CLI and bundled MCP processes."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class UserPaths:
    config: Path
    data: Path
    state: Path
    cache: Path


def paths() -> UserPaths:
    """Resolve user-owned roots without creating directories or following product links."""
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", ""))
        if not base.is_absolute():
            base = Path.home() / "AppData" / "Local"
        root = base / "vastarmorai"
        return UserPaths(root / "config", root / "data", root / "state", root / "cache")

    def xdg(name: str, fallback: str) -> Path:
        value = Path(os.environ.get(f"XDG_{name}_HOME", ""))
        # The XDG specification requires ignoring relative paths, including "~".
        return (value if value.is_absolute() else Path.home() / fallback) / "vastarmorai"

    return UserPaths(xdg("CONFIG", ".config"), xdg("DATA", ".local/share"),
                     xdg("STATE", ".local/state"), xdg("CACHE", ".cache"))
