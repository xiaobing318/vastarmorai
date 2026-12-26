"""Validated deployment configuration and lossless model-path translation."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from vastarmorai_mcp_materials.config import validate_embedding_options
from vastarmorai_mcp_runtime.paths import checked_path, paths
from vastarmorai_mcp_runtime.endpoints import http_origin, positive_timeout

from .deployment_paths import CONFIGURATION_VERSION, resolve_path
from .materials_sync import reasoning_policy
from .preset import render_preset
from .providers import get_provider, instance_tools, is_service_id


MANAGED_ARGUMENTS = frozenset({
    "--host", "--port", "--models-dir", "--models-preset",
    "--model", "-m", "--model-url", "-mu", "--hf-repo", "-hf", "-hfr",
    "--docker-repo", "-dr",
    "--api-prefix", "--path", "--ui", "--webui", "--no-webui", "--no-ui",
})
_AGENT_FLAGS = frozenset({"--agent", "--no-agent", "-ag", "-no-ag"})
_LEGACY_PROXY_FLAGS = frozenset({
    "--ui-mcp-proxy", "--webui-mcp-proxy", "--no-ui-mcp-proxy", "--no-webui-mcp-proxy",
})
GATEWAY_CAPACITY_FIELDS = (
    "maxModelRequestMiB", "maxConcurrentModelRequests", "modelRequestBodyTimeoutSeconds", "enableCorsProxy",
)


def _schema_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "vastarmorai.schema.json"
    packaged = Path(__file__).with_name("vastarmorai.schema.json")
    if packaged.is_file():
        return packaged
    return Path(__file__).resolve().parents[2] / "vastarmorai.schema.json"


def read_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read configuration {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration must be an object: {path}")
    return raw


@cache
def _capacity_schema() -> dict[str, dict]:
    """Share the shipped defaults and bounds between the gateway and the editor."""
    fields = read_json(_schema_path())["properties"]["gateway"]["properties"]
    return {key: fields[key] for key in GATEWAY_CAPACITY_FIELDS}


def gateway_capacity(gateway: dict) -> dict[str, int | bool]:
    if not isinstance(gateway, dict):
        raise ValueError("gateway must be an object")
    result = {}
    for key, field in _capacity_schema().items():
        value = gateway.get(key, field["default"])
        if type(value) is not type(field["default"]) or not Draft202012Validator(field).is_valid(value):
            raise ValueError(f"Invalid gateway.{key}")
        result[key] = value
    return result


def gateway_ranges() -> dict[str, dict[str, int]]:
    return {
        key: {"minimum": field["minimum"], "maximum": field["maximum"]}
        for key, field in _capacity_schema().items() if field["type"] == "integer"
    }


def _argument_flag(argument: str) -> str:
    flag = argument.partition("=")[0]
    return flag.replace("_", "-") if flag.startswith("--") else flag


def has_legacy_proxy_flags(arguments: list[str]) -> bool:
    return any(_argument_flag(argument) in _LEGACY_PROXY_FLAGS for argument in arguments)


def child_settings(path: Path, service: dict[str, Any], *, validate_files: bool) -> dict[str, Any]:
    if validate_files and service["type"] == "materials":
        from .materials_sync.runtime import is_builtin
        from .state import data_dir

        # After migration the supervisor validates the database itself. A local
        # copy of the seed Markdown is unnecessary for the managed reader.
        if is_builtin(path, service) and (data_dir(path) / "materials.sqlite3").is_file():
            validate_files = False
    return get_provider(service["type"]).child_settings(
        service["settings"], lambda value: resolve_path(value, path.parent), validate_files,
    )


@dataclass(frozen=True, slots=True)
class LauncherConfig:
    path: Path
    raw: dict[str, Any]
    executable: Path
    models_root: Path
    preset: Path
    embedding_preset: Path
    log_dir: Path
    origins: tuple[str, ...]

    def gateway_config(self) -> dict[str, Any]:
        return _gateway_settings(self.path, self.raw, self.origins)

    def mcp_config(self, service: dict[str, Any], *, validate_files: bool = False) -> dict[str, Any]:
        settings = child_settings(self.path, service, validate_files=validate_files)
        return {
            **settings,
            "protocolVersion": "2025-06-18",
            "server": {
                "name": service["id"],
                "preferredPort": service["preferredPort"],
                "portSearchLimit": service["portSearchLimit"],
                "sessionIdleTimeoutSeconds": service["sessionIdleTimeoutSeconds"],
                "host": "127.0.0.1",
                "mcpPath": "/mcp",
                "healthPath": "/health",
                "allowedOrigins": list(self.origins),
            },
        }

    def llama_argv(self, port: int, preset_path: Path) -> list[str]:
        extra = [
            argument for argument in self.raw["llamaServer"]["arguments"]
            if argument != "--metrics" and _argument_flag(argument) not in _LEGACY_PROXY_FLAGS
        ]
        if self.raw.get("gateway", {}).get("enableCorsProxy") is True:
            extra.append("--ui-mcp-proxy")
        return [
            str(self.executable),
            "--models-preset", str(preset_path),
            "--host", "127.0.0.1", "--port", str(port),
            "--ui", "--metrics", *extra,
        ]

    def render_preset(self, *, validate_files: bool = True) -> str:
        """Replace only path values, preserving comments, case and model tuning."""
        return render_preset(self.preset, self.models_root, validate_files=validate_files)


def preset_config(document: dict) -> dict:
    """Drop only the retired V5 scan paths, without changing other user settings."""
    result = document
    if document.get("configurationVersion") == CONFIGURATION_VERSION:
        for name in ("llamaServer", "embeddingServer"):
            section = document.get(name)
            if isinstance(section, dict) and "modelsDirectory" in section:
                result = {**result, name: {k: v for k, v in section.items() if k != "modelsDirectory"}}
    return result


def validate_configuration(path: str | Path) -> dict[str, Any]:
    """Validate configuration syntax without resolving deployment paths."""
    config_path = Path(path).expanduser().resolve()
    return validate_configuration_data(preset_config(read_json(config_path)))


def normalize_origin(value: str) -> str:
    return http_origin(value, "publicUrl")


def _copy_json_value(value: Any) -> Any:
    """Copy a JSON tree, using Python integers for whole numbers such as 2.0."""
    if isinstance(value, dict):
        return {key: _copy_json_value(member) for key, member in value.items()}
    if isinstance(value, list):
        return [_copy_json_value(member) for member in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def startup_timeout(config: dict[str, Any]) -> float:
    """One total budget shared by the launcher and all supervisor retry attempts."""
    settings = config["startup"]
    for field in ("mcpReadyTimeoutSeconds", "llamaReadyTimeoutSeconds", "gatewayReadyTimeoutSeconds"):
        positive_timeout(settings[field], f"startup.{field}")
    return positive_timeout(
        settings["mcpReadyTimeoutSeconds"] * 2 * len(config["mcpServers"])
        + settings["llamaReadyTimeoutSeconds"]
        + settings["gatewayReadyTimeoutSeconds"] * 2 + 30,
        "startup timeout budget",
    )


def validate_configuration_data(raw: Any) -> dict[str, Any]:
    """Validate schema and semantics without requiring deployment files to exist."""
    raw = _copy_json_value(raw)
    if isinstance(raw, dict) and raw.get("configurationVersion") != CONFIGURATION_VERSION:
        raise ValueError(f"Unsupported configurationVersion (expected {CONFIGURATION_VERSION})")
    schema = read_json(_schema_path())
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(raw), key=lambda item: str(list(item.path)))
    if errors:
        # Validation errors can contain raw user values. Report paths and rules only.
        details = ", ".join(
            f"{'.'.join(map(str, error.path)) or '<root>'} ({error.validator})" for error in errors
        )
        raise ValueError(f"Configuration does not match vastarmorai.schema.json: {details}")
    embedding = raw["embeddingServer"]
    try:
        validate_embedding_options(
            embedding["queryTemplate"], embedding["documentTemplate"],
            embedding["minSimilarity"], embedding["inputBytes"],
        )
    except ValueError as exc:
        raise ValueError(f"embeddingServer.{exc}") from exc
    schedule = raw.setdefault("materialsSync", {})
    for key, field in schema["properties"]["materialsSync"]["properties"].items():
        schedule.setdefault(key, field["default"])
    if reasoning_policy.has_manual(schedule) != bool(schedule["reasoningModel"]):
        raise ValueError("materialsSync.reasoningModel must be present only for manual effort selections")
    admin = raw.setdefault("admin", {})
    admin.setdefault("host", "127.0.0.1")
    admin.setdefault("port", 31811)
    if raw["gateway"]["port"] == admin["port"]:
        raise ValueError(f"gateway.port and admin.port conflict on fixed port {admin['port']}")
    raw["publicUrl"] = normalize_origin(raw["publicUrl"]) + "/"
    seen_ids = set()
    for index, service in enumerate(raw["mcpServers"]):
        service_id = service["id"]
        if not is_service_id(service_id) or service_id in seen_ids:
            raise ValueError(f"mcpServers.{index}.id must be valid and unique")
        seen_ids.add(service_id)
        service.setdefault("enabled", True)
        timeout = service.setdefault("sessionIdleTimeoutSeconds", 1800)
        positive_timeout(timeout, f"mcpServers.{index}.sessionIdleTimeoutSeconds")
        try:
            get_provider(service["type"]).validate_settings(service["settings"])
        except ValueError as exc:
            raise ValueError(f"mcpServers.{index}: {exc}") from exc
    positive_timeout(raw["gateway"].setdefault("requestBodyTimeoutSeconds", 30), "gateway.requestBodyTimeoutSeconds")
    positive_timeout(raw["gateway"]["upstreamTimeoutSeconds"], "gateway.upstreamTimeoutSeconds")
    startup_timeout(raw)  # Reject an unrepresentable total before restart stops the current instance.
    raw["gateway"].setdefault("maxConcurrentMcpStreams", 16)
    raw["gateway"].update(gateway_capacity(raw["gateway"]))
    llama = raw["llamaServer"]
    for argument in llama["arguments"]:
        flag = _argument_flag(argument)
        if flag in _AGENT_FLAGS:
            raise ValueError(
                f"llamaServer.arguments: {flag} conflicts with gateway.enableCorsProxy. "
                "Use --tools to select server tools separately."
            )
        if flag in MANAGED_ARGUMENTS or argument == "--":
            raise ValueError(f"llamaServer.arguments contains a managed/incompatible option: {flag}")
        if "\x00" in argument:
            raise ValueError("llamaServer.arguments must not contain NUL")
    return raw


def gateway_configuration(path: str | Path) -> dict[str, Any]:
    """Load gateway-only settings without requiring llama or model files."""
    raw = validate_configuration(path)
    return _gateway_settings(Path(path).expanduser().resolve(), raw, _allowed_origins(raw))


def _gateway_settings(path: Path, raw: dict[str, Any], origins: tuple[str, ...]) -> dict[str, Any]:
    return {
        "gateway": {**raw["gateway"], "allowedOrigins": list(origins)},
        "managedMcpServers": [
            {
                "id": service["id"], "type": service["type"], "displayName": service["id"],
                "url": f"/{service['id']}/mcp", "enabled": service["enabled"], "useProxy": False,
                "tools": instance_tools(path, service),
            }
            for service in raw["mcpServers"]
        ],
    }


def _allowed_origins(raw: dict[str, Any]) -> tuple[str, ...]:
    port = raw["gateway"]["port"]
    return tuple(dict.fromkeys(normalize_origin(value) for value in (
        raw["publicUrl"], f"http://127.0.0.1:{port}", f"http://localhost:{port}",
    )))


def load_config(path: str | Path, *, validate_files: bool = True, validate_mcp_files: bool = True) -> LauncherConfig:
    config_path = Path(path).expanduser().resolve()
    raw = validate_configuration(config_path)
    llama = raw["llamaServer"]
    embedding = raw["embeddingServer"]
    base = config_path.parent
    install_directory = resolve_path(llama["installDirectory"], base)
    executable = install_directory / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server")
    models_root = resolve_path(llama["modelsRoot"], base)
    config = LauncherConfig(
        path=config_path,
        raw=raw,
        executable=executable,
        models_root=models_root,
        preset=resolve_path(llama["modelsPreset"], base),
        # Availability is checked separately so a missing embedding model only disables semantic search.
        embedding_preset=resolve_path(embedding["modelsPreset"], base),
        log_dir=checked_path(paths().state / "logs"),
        origins=_allowed_origins(raw),
    )
    for service in raw["mcpServers"]:
        if not validate_mcp_files or not service["enabled"]:
            continue
        try:
            config.mcp_config(service, validate_files=validate_files)
        except ValueError as exc:
            raise ValueError(f"{service['id']}: {exc}") from exc
    if validate_files:
        for target, label in ((executable, "llama-server"), (config.preset, "models preset")):
            if not target.is_file():
                raise ValueError(f"Missing {label} file: {target}")
        if os.name != "nt" and not os.access(executable, os.X_OK):
            raise ValueError(f"llama-server is not executable: {executable}")
        if not models_root.is_dir():
            raise ValueError(f"Missing modelsRoot directory: {models_root}")
        config.render_preset()
    return config
