"""Validated deployment configuration and lossless model-path translation."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from jsonschema import Draft202012Validator
from vastarmorai_mcp_runtime.endpoints import http_origin, positive_timeout

from .preset import render_preset
from .providers import get_provider, is_service_id


MANAGED_ARGUMENTS = frozenset({
    "--host", "--port", "--models-dir", "--models-preset",
    "--model", "-m", "--model-url", "-mu", "--hf-repo", "-hf", "-hfr",
    "--docker-repo", "-dr",
    "--api-prefix", "--path", "--ui", "--webui", "--no-webui", "--no-ui",
})


def _schema_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "vastarmorai.schema.json"
    packaged = Path(__file__).with_name("vastarmorai.schema.json")
    if packaged.is_file():
        return packaged
    return Path(__file__).resolve().parents[2] / "vastarmorai.schema.json"


def resolve_path(value: str, base: Path) -> Path:
    windows_path = PureWindowsPath(value)
    if windows_path.drive and not windows_path.root:
        raise ValueError(f"Drive-relative paths are not supported: {value}")
    # Do not silently interpret a Windows drive path as a relative POSIX path.
    if os.name != "nt" and windows_path.is_absolute():
        raise ValueError(f"Windows path is not valid on this platform: {value}")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def read_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read configuration {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration must be an object: {path}")
    return raw


@dataclass(frozen=True, slots=True)
class LauncherConfig:
    path: Path
    raw: dict[str, Any]
    executable: Path
    models_root: Path
    models_dir: Path
    preset: Path
    log_dir: Path
    origins: tuple[str, ...]

    def gateway_config(self) -> dict[str, Any]:
        return _gateway_settings(self.raw, self.origins)

    def mcp_config(self, service: dict[str, Any], *, validate_files: bool = False) -> dict[str, Any]:
        provider = get_provider(service["type"])
        settings = provider.child_settings(
            service["settings"], lambda value: resolve_path(value, self.path.parent), validate_files,
        )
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
        extra = [argument for argument in self.raw["llamaServer"]["arguments"] if argument != "--metrics"]
        return [
            str(self.executable),
            "--models-dir", str(self.models_dir),
            "--models-preset", str(preset_path),
            "--host", "127.0.0.1", "--port", str(port),
            "--ui", "--metrics", *extra,
        ]

    def render_preset(self, *, validate_files: bool = True) -> str:
        """Replace only path values, preserving comments, case and model tuning."""
        return render_preset(self.preset, self.models_root, validate_files=validate_files)


def validate_configuration(path: str | Path) -> dict[str, Any]:
    """Validate configuration syntax without resolving deployment paths."""
    config_path = Path(path).expanduser().resolve()
    return validate_configuration_data(read_json(config_path))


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
    if isinstance(raw, dict) and raw.get("configurationVersion") != 4:
        raise ValueError("Unsupported configurationVersion (expected 4)")
    schema = read_json(_schema_path())
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(raw), key=lambda item: str(list(item.path)))
    if errors:
        # Validation errors can contain raw user values. Report paths and rules only.
        details = ", ".join(
            f"{'.'.join(map(str, error.path)) or '<root>'} ({error.validator})" for error in errors
        )
        raise ValueError(f"Configuration does not match vastarmorai.schema.json: {details}")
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
    llama = raw["llamaServer"]
    for argument in llama["arguments"]:
        flag = argument.split("=", 1)[0]
        if flag.startswith("--"):
            flag = flag.replace("_", "-")
        if flag in MANAGED_ARGUMENTS or argument == "--":
            raise ValueError(f"llamaServer.arguments contains a managed/incompatible option: {flag}")
        if "\x00" in argument:
            raise ValueError("llamaServer.arguments must not contain NUL")
    return raw


def gateway_configuration(path: str | Path) -> dict[str, Any]:
    """Load gateway-only settings without requiring llama or model files."""
    raw = validate_configuration(path)
    return _gateway_settings(raw, _allowed_origins(raw))


def _gateway_settings(raw: dict[str, Any], origins: tuple[str, ...]) -> dict[str, Any]:
    proxy_flags = {
        "--ui-mcp-proxy": True, "--webui-mcp-proxy": True,
        "--no-ui-mcp-proxy": False, "--no-webui-mcp-proxy": False,
    }
    ui_proxy = False
    for argument in raw["llamaServer"]["arguments"]:
        flag = argument.replace("_", "-")
        if flag in proxy_flags:
            ui_proxy = proxy_flags[flag]
    return {
        "uiProxyEnabled": ui_proxy,
        "gateway": {**raw["gateway"], "allowedOrigins": list(origins)},
        "managedMcpServers": [
            {
                "id": service["id"], "displayName": service["id"],
                "url": f"/{service['id']}/mcp", "enabled": service["enabled"], "useProxy": False,
                "tools": list(get_provider(service["type"]).tools()),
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
    base = config_path.parent
    install_directory = resolve_path(llama["installDirectory"], base)
    executable = install_directory / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server")
    models_root = resolve_path(llama["modelsRoot"], base)
    log_directory = raw["logging"]["directory"]
    # Windows resolution can strip a trailing dot or reinterpret a component containing a colon.
    if os.name == "nt" and os.path.isreserved(log_directory):
        raise ValueError("Invalid Windows path in logging.directory")
    config = LauncherConfig(
        path=config_path,
        raw=raw,
        executable=executable,
        models_root=models_root,
        models_dir=resolve_path(llama["modelsDirectory"], models_root),
        preset=resolve_path(llama["modelsPreset"], base),
        log_dir=resolve_path(log_directory, base),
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
        for target, label in (
            (models_root, "modelsRoot"), (config.models_dir, "modelsDirectory"),
        ):
            if not target.is_dir():
                raise ValueError(f"Missing {label} directory: {target}")
        config.render_preset()
    return config
