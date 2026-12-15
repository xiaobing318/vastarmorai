from __future__ import annotations

import tomllib
from importlib.metadata import version as distribution_version
from pathlib import Path
from types import SimpleNamespace

import pytest

from vastarmorai_mcp_materials import __version__
from vastarmorai_mcp_materials.server import _set_server_version


def test_project_distribution_and_runtime_versions_match() -> None:
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with pyproject_path.open("rb") as pyproject_file:
        project_version = tomllib.load(pyproject_file)["project"]["version"]

    assert distribution_version("vastarmorai-mcp-materials") == project_version
    assert __version__ == project_version


def test_fastmcp_version_is_verified_through_initialization_options() -> None:
    class CompatibleLowLevelServer:
        version: str | None = None

        def create_initialization_options(self) -> SimpleNamespace:
            return SimpleNamespace(server_version=self.version)

    low_level_server = CompatibleLowLevelServer()
    fastmcp = SimpleNamespace(_mcp_server=low_level_server)

    _set_server_version(fastmcp)  # type: ignore[arg-type]

    assert low_level_server.version == __version__


def test_fastmcp_version_incompatibility_fails_explicitly() -> None:
    fastmcp = SimpleNamespace(_mcp_server=SimpleNamespace())

    with pytest.raises(RuntimeError, match="incompatible with vastarmorai version reporting"):
        _set_server_version(fastmcp)  # type: ignore[arg-type]


def test_fastmcp_version_mismatch_fails_explicitly() -> None:
    low_level_server = SimpleNamespace(
        create_initialization_options=lambda: SimpleNamespace(
            server_version="not-the-project-version"
        )
    )
    fastmcp = SimpleNamespace(_mcp_server=low_level_server)

    with pytest.raises(RuntimeError, match="incompatible with vastarmorai version reporting"):
        _set_server_version(fastmcp)  # type: ignore[arg-type]
