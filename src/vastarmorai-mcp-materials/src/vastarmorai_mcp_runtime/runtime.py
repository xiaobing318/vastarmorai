from __future__ import annotations

import json
import os
import socket
import stat
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .endpoints import http_origin, positive_timeout, static_route
from .paths import bind_home, check_home, checked_path, home_lease, ordinary_path, paths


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
        # asyncio enables TCP_NODELAY only for sockets with an explicit TCP
        # protocol. Avoid delayed ACKs between headers and short probe bodies.
        candidate = socket.socket(family, socket.SOCK_STREAM, socket.IPPROTO_TCP)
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


@contextmanager
def server_lease(*, managed: bool) -> Iterator[None]:
    if managed:
        yield  # The launcher owns the lease for the entire private role.
        return
    with bind_home() as user:
        if getattr(sys, "frozen", False):
            check_home(user, Path(sys.executable).resolve().parent / "defaults")
        else:
            package = Path(__file__).resolve().parents[2]
            if package.name == "vastarmorai-mcp-materials" and package.parent.name == "src":
                check_home(user, package.parent.parent)
        with home_lease(user.home):
            yield


def discovery_path(value: Path | str | None, *, managed: bool) -> Path | None:
    """The private launcher validates its own run directory before dispatch."""
    if value is None:
        return None
    path = Path(value).expanduser().absolute()
    if not managed:
        directory = paths().state / "standalone"
        candidate, root = ordinary_path(path), ordinary_path(directory)
        if ".." in candidate.parts or root not in candidate.parents:
            raise ValueError(f"--runtime-file must be inside {directory}")
        path = directory / candidate.relative_to(root)
    checked_path(path)
    if path.exists():
        raise FileExistsError(f"MCP runtime file already exists: {path}")
    return path


def _same_record(path: Path, identity: os.stat_result, *, max_links: int = 1) -> bool:
    checked_path(path if max_links == 1 else path.parent)
    info = path.lstat()
    return stat.S_ISREG(info.st_mode) and info.st_nlink <= max_links and os.path.samestat(info, identity)


def write_runtime(path: Path, payload: dict[str, Any]) -> os.stat_result:
    """Publish a complete record atomically without replacing another process's file."""
    checked_path(path.parent).mkdir(parents=True, exist_ok=True, mode=0o700)
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=checked_path(path.parent), suffix=".tmp", delete=False,
    )
    temporary = Path(stream.name)
    identity = None
    try:
        with stream:
            identity = os.fstat(stream.fileno())
            if not _same_record(temporary, identity):
                raise ValueError("MCP temporary runtime file changed")
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        if not _same_record(temporary, identity):
            raise ValueError("MCP temporary runtime file changed")
        if os.name == "nt":
            # Windows rename fails if the target already exists.
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
        return identity
    finally:
        # A successful POSIX link leaves both names until we retire the temporary one.
        try:
            if identity is not None and _same_record(temporary, identity, max_links=2 if os.name != "nt" else 1):
                temporary.unlink(missing_ok=True)
        except (FileNotFoundError, ValueError):
            pass


def published_runtime_path(path: Path) -> Path | None:
    """Defer reading while POSIX publication still has its temporary second name."""
    checked_path(path.parent)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if os.name != "nt" and stat.S_ISREG(info.st_mode) and info.st_nlink == 2:
        return None
    return checked_path(path)


def remove_owned_runtime(path: Path | None, instance_id: str, identity: os.stat_result | None = None) -> None:
    if path is None:
        return
    try:
        info = checked_path(path).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return
        if identity is not None and not os.path.samestat(info, identity):
            return
        value = json.loads(path.read_text(encoding="utf-8"))
        if (isinstance(value, dict) and value.get("instanceId") == instance_id
                and _same_record(path, info)):
            path.unlink(missing_ok=True)
    except (OSError, ValueError, RecursionError):
        # An unreadable or malformed record cannot prove ownership at shutdown.
        return
