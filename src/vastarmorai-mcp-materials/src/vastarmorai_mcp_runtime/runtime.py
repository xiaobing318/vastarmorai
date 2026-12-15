from __future__ import annotations

import json
import os
import socket
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .endpoints import http_origin, positive_timeout, static_route


@dataclass(frozen=True, slots=True)
class ServerSettings:
    name: str
    host: str
    preferred_port: int
    port_search_limit: int
    mcp_path: str
    health_path: str
    allowed_origins: tuple[str, ...]
    session_idle_timeout_seconds: float = 1800

    @classmethod
    def from_config(cls, server: dict[str, Any]) -> ServerSettings:
        """Apply the same semantics after either MCP configuration schema has validated."""
        idle = positive_timeout(server.get("sessionIdleTimeoutSeconds", 1800), "server.sessionIdleTimeoutSeconds")
        mcp_path = static_route(server["mcpPath"], "server.mcpPath")
        health_path = static_route(server["healthPath"], "server.healthPath")
        if mcp_path == health_path:
            raise ValueError("server.mcpPath and server.healthPath must be different")
        origins = tuple(http_origin(value, "server.allowedOrigins") for value in server["allowedOrigins"])
        if len(set(origins)) != len(origins):
            raise ValueError("server.allowedOrigins must contain distinct origins")
        return cls(
            name=server["name"], host=server["host"], preferred_port=int(server["preferredPort"]),
            port_search_limit=int(server["portSearchLimit"]), mcp_path=mcp_path, health_path=health_path,
            allowed_origins=origins, session_idle_timeout_seconds=idle,
        )


class RuntimeConfig(Protocol):
    @property
    def protocol_version(self) -> str: ...

    @property
    def server(self) -> ServerSettings: ...


def reserve_server_socket(config: RuntimeConfig) -> tuple[socket.socket, int]:
    host = config.server.host
    family = socket.AF_INET6 if host == "::1" else socket.AF_INET
    last_error: OSError | None = None
    for offset in range(config.server.port_search_limit):
        port = config.server.preferred_port + offset
        if port > 65535:
            break
        candidate = socket.socket(family, socket.SOCK_STREAM)
        try:
            if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                candidate.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            elif os.name != "nt":
                candidate.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            candidate.bind((host, port))
            candidate.listen(2048)
            candidate.setblocking(False)
            return candidate, port
        except OSError as exc:
            last_error = exc
            candidate.close()
    message = (
        f"No free MCP port in {config.server.preferred_port}.."
        f"{min(65535, config.server.preferred_port + config.server.port_search_limit - 1)}"
    )
    raise RuntimeError(message) from last_error


def runtime_payload(config: RuntimeConfig, port: int, instance_id: str, version: str) -> dict[str, Any]:
    display_host = "[::1]" if config.server.host == "::1" else config.server.host
    base_url = f"http://{display_host}:{port}"
    return {
        "instanceId": instance_id,
        "serviceId": config.server.name,
        "pid": os.getpid(),
        "host": config.server.host,
        "port": port,
        "url": base_url + config.server.mcp_path,
        "healthUrl": base_url + config.server.health_path,
        "serverVersion": version,
        "protocolVersion": config.protocol_version,
    }


def write_runtime(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def remove_owned_runtime(path: Path | None, instance_id: str) -> None:
    if path is None:
        return
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, dict) and value.get("instanceId") == instance_id:
            path.unlink(missing_ok=True)
    except (OSError, ValueError, RecursionError):
        # An unreadable or malformed record cannot prove ownership at shutdown.
        return
