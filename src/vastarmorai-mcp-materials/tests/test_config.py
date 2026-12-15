from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from vastarmorai_mcp_materials.config import load_server_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_repository_configuration_matches_schema() -> None:
    config = load_server_config(PROJECT_ROOT / "vastarmorai-mcp-materials.json")
    assert config.protocol_version == "2025-06-18"
    assert config.server.preferred_port == 31813
    assert {"http://127.0.0.1:31810", "http://localhost:31810"} <= set(config.server.allowed_origins)
    assert config.server.session_idle_timeout_seconds == 1800
    assert config.materials.max_limit == 10


def test_standalone_bom_and_normalized_origins(tmp_path: Path) -> None:
    raw = json.loads((PROJECT_ROOT / "vastarmorai-mcp-materials.json").read_text(encoding="utf-8"))
    raw["materials"]["root"] = "."
    raw["server"].update(
        mcpPath="/tools/mcp/", healthPath="/ready/",
        allowedOrigins=["https://例子.测试:443/", "http://[2001:DB8:0::1]:8080"],
    )
    path = tmp_path / "standalone.json"
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8-sig")
    server = load_server_config(path).server
    assert (server.mcp_path, server.health_path) == ("/tools/mcp", "/ready")
    assert server.allowed_origins == ("https://xn--fsqu00a.xn--0zwm56d", "http://[2001:db8::1]:8080")


@pytest.mark.parametrize("change", [
    {"allowedOrigins": ["https://chat.example:*"]}, {"allowedOrigins": ["null"]},
    {"allowedOrigins": ["https://chat.example", "https://CHAT.example:443/"]},
    {"mcpPath": "/{name:path}"}, {"healthPath": "/{x:bogus}"}, {"healthPath": "/mcp/"},
])
def test_standalone_rejects_invalid_endpoints(tmp_path: Path, change: dict) -> None:
    raw = json.loads((PROJECT_ROOT / "vastarmorai-mcp-materials.json").read_text(encoding="utf-8"))
    raw["materials"]["root"] = "."
    raw["server"].update(change)
    path = tmp_path / "standalone.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_server_config(path)


def test_configuration_rejects_default_limit_above_maximum() -> None:
    with TemporaryDirectory(prefix="vastarmor-config-") as temporary:
        directory = Path(temporary)
        source = json.loads((PROJECT_ROOT / "vastarmorai-mcp-materials.json").read_text(encoding="utf-8"))
        source["materials"]["defaultLimit"] = 11
        (directory / "vastarmorai-mcp-materials.json").write_text(json.dumps(source), encoding="utf-8")
        (directory / "vastarmorai-mcp-materials.schema.json").write_bytes(
            (PROJECT_ROOT / "vastarmorai-mcp-materials.schema.json").read_bytes()
        )
        with pytest.raises(ValueError, match="defaultLimit"):
            load_server_config(directory / "vastarmorai-mcp-materials.json")


def test_configuration_rejects_missing_material_root() -> None:
    with TemporaryDirectory(prefix="vastarmor-config-") as temporary:
        directory = Path(temporary)
        source = json.loads((PROJECT_ROOT / "vastarmorai-mcp-materials.json").read_text(encoding="utf-8"))
        source["materials"]["root"] = "missing-materials"
        (directory / "vastarmorai-mcp-materials.json").write_text(json.dumps(source), encoding="utf-8")
        (directory / "vastarmorai-mcp-materials.schema.json").write_bytes(
            (PROJECT_ROOT / "vastarmorai-mcp-materials.schema.json").read_bytes()
        )
        with pytest.raises(ValueError, match="Materials root"):
            load_server_config(directory / "vastarmorai-mcp-materials.json")


def test_integer_valued_decimals_work_as_ports_limits_and_slice_indices(tmp_path: Path) -> None:
    raw = json.loads((PROJECT_ROOT / "vastarmorai-mcp-materials.json").read_text(encoding="utf-8"))
    raw["server"].update(preferredPort=8383.0, portSearchLimit=2.0)
    for key in ("defaultLimit", "maxLimit", "perResultCharacterLimit", "totalCharacterLimit"):
        raw["materials"][key] = float(raw["materials"][key])
    raw["materials"]["root"] = str(tmp_path)
    path = tmp_path / "standalone.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_server_config(path)
    assert type(config.server.preferred_port) is int
    assert list(range(config.server.port_search_limit)) == [0, 1]
    for value in (
        config.materials.default_limit, config.materials.max_limit,
        config.materials.per_result_character_limit, config.materials.total_character_limit,
    ):
        assert type(value) is int
    raw["materials"]["defaultLimit"] = 1.5
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="integer"):
        load_server_config(path)


@pytest.mark.parametrize("timeout", [None, 45.5])
def test_session_idle_timeout_default_and_override(tmp_path: Path, timeout: float | None) -> None:
    source = json.loads((PROJECT_ROOT / "vastarmorai-mcp-materials.json").read_text(encoding="utf-8"))
    source["materials"]["root"] = str(tmp_path)
    if timeout is None:
        source["server"].pop("sessionIdleTimeoutSeconds", None)
    else:
        source["server"]["sessionIdleTimeoutSeconds"] = timeout
    config_path = tmp_path / "vastarmorai-mcp-materials.json"
    config_path.write_text(json.dumps(source), encoding="utf-8")
    config = load_server_config(config_path)
    assert config.server.session_idle_timeout_seconds == (1800 if timeout is None else timeout)


@pytest.mark.parametrize("timeout", [0, -1, True, "30", float("inf"), float("nan"), pytest.param(10**400, id="overflow")])
def test_session_idle_timeout_rejects_invalid_values(tmp_path: Path, timeout: object) -> None:
    source = json.loads((PROJECT_ROOT / "vastarmorai-mcp-materials.json").read_text(encoding="utf-8"))
    source["materials"]["root"] = str(tmp_path)
    source["server"]["sessionIdleTimeoutSeconds"] = timeout
    config_path = tmp_path / "vastarmorai-mcp-materials.json"
    config_path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ValueError):
        load_server_config(config_path)
