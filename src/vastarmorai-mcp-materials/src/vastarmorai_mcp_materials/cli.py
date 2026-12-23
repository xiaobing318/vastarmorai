from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import socket
import sys
import uuid
from pathlib import Path
from typing import Any

import uvicorn

from vastarmorai_mcp_runtime.runtime import (
    discovery_path, remove_owned_runtime as _remove_owned_runtime, reserve_server_socket, runtime_payload,
    server_lease, write_runtime as _write_runtime,
)

from . import __version__
from .config import AppConfig, load_server_config
from .server import _McpPropagationError, _log_event, _log_exception, create_mcp


class _McpServiceError(_McpPropagationError):
    def __init__(self, stage: str, error_type: str):
        self.stage = stage
        self.error_type = error_type
        super().__init__(f"mcp_{stage}_failed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the VASTARMOR knowledge MCP Server")
    parser.add_argument(
        "--version",
        action="version",
        version=f"vastarmorai-mcp-materials {__version__}",
    )
    parser.add_argument("--config", required=True, help="Path to vastarmorai-mcp-materials.json")
    parser.add_argument("--runtime-file", help="Optional discovery JSON under VASTARMORAI_HOME/state/standalone")
    parser.add_argument("--materials-database", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--materials-embedding-state", type=Path, help=argparse.SUPPRESS)
    return parser


def _runtime_payload(config: AppConfig, port: int, instance_id: str) -> dict[str, Any]:
    return runtime_payload(config, port, instance_id, __version__)


async def _serve(config: AppConfig, runtime_file: Path | None) -> None:
    sock: socket.socket | None = None
    port = config.server.preferred_port
    instance_id = uuid.uuid4().hex
    server: uvicorn.Server | None = None
    task: asyncio.Task[None] | None = None
    published = None
    stage = "reserve_port"
    try:
        sock, port = reserve_server_socket(config)
        payload = _runtime_payload(config, port, instance_id)
        stage = "application"
        mcp, _ = create_mcp(config)
        app = mcp.streamable_http_app()
        uvicorn_config = uvicorn.Config(
            app,
            host=config.server.host,
            port=port,
            log_level="info",
            access_log=False,
        )
        server = uvicorn.Server(uvicorn_config)
        stage = "http_start"
        task = asyncio.create_task(server.serve(sockets=[sock]))
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("MCP Server stopped before startup completed")
            await asyncio.sleep(0.02)
        if runtime_file is not None:
            stage = "runtime_discovery"
            published = _write_runtime(runtime_file, payload)
        _log_event("mcp_started", pid=os.getpid(), port=port, serverVersion=__version__)
        print(json.dumps(payload, ensure_ascii=False), flush=True)
        stage = "http_serve"
        await task
    except Exception as exc:
        raise _McpServiceError(stage, type(exc).__name__) from exc
    finally:
        try:
            if task is not None and not task.done():
                assert server is not None
                server.should_exit = True
                await task
        finally:
            if sock is not None:
                sock.close()
            if published is not None:
                _remove_owned_runtime(runtime_file, instance_id, published)
            if sock is not None:
                _log_event("mcp_stopped", pid=os.getpid(), port=port)


def main(argv: list[str] | None = None, *, managed: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("mcp").setLevel(logging.CRITICAL)
    args = build_parser().parse_args(argv)
    stage = "configuration"
    try:
        with server_lease(managed=managed):
            if args.materials_database is not None:
                if not managed:
                    raise ValueError("The materials database requires a managed instance")
                from . import knowledge_verify

                knowledge_verify.initialize()
                config = load_server_config(args.config, database=args.materials_database,
                                            embedding_state=args.materials_embedding_state)
            else:
                config = load_server_config(args.config)
            stage = "runtime_path"
            runtime_file = discovery_path(args.runtime_file, managed=managed)
            stage = "service"
            asyncio.run(_serve(config, runtime_file))
    except KeyboardInterrupt:
        return
    except Exception as exc:
        if isinstance(exc, _McpServiceError):
            stage = exc.stage
        original = exc.__cause__ if isinstance(exc, _McpServiceError) and exc.__cause__ else exc
        _log_exception("mcp_failed", exc, stage=stage,
                       errorCode=f"mcp_{stage}_failed",
                       errorType=exc.error_type if isinstance(exc, _McpServiceError) else type(exc).__name__,
                       errorMessage=str(original))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
