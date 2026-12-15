from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from vastarmorai_mcp_materials import __version__
from vastarmorai_mcp_materials.cli import _runtime_payload, main

from .helpers import make_config


def test_cli_version_does_not_require_config(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"vastarmorai-mcp-materials {__version__}"


def test_runtime_payload_exposes_server_version() -> None:
    with TemporaryDirectory(prefix="vastarmor-version-runtime-") as temporary:
        config = make_config(Path(temporary))
        payload = _runtime_payload(config, 8390, "version-test-instance")

    assert payload["serverVersion"] == __version__
