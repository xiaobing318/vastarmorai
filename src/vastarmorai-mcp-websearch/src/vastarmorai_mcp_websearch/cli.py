from __future__ import annotations

import argparse
import asyncio
import json
import logging
import uuid
from pathlib import Path

import uvicorn
from vastarmorai_mcp_runtime.runtime import (
    discovery_path, remove_owned_runtime, reserve_server_socket, runtime_payload, server_lease, write_runtime,
)

from . import __version__
from .config import WebConfig, load_config
from .server import create_app


async def serve(config: WebConfig, runtime_file: Path | None) -> None:
    app = create_app(config)
    instance = uuid.uuid4().hex
    sock, port = reserve_server_socket(config)
    with sock:
        payload = runtime_payload(config, port, instance, __version__)
        server = uvicorn.Server(uvicorn.Config(
            app, host=config.server.host, port=port, access_log=False, log_level="info",
        ))
        published = None
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Web search MCP stopped before becoming ready")
                await asyncio.sleep(0.02)
            if runtime_file is not None:
                published = write_runtime(runtime_file, payload)
            print(json.dumps(payload, ensure_ascii=False), flush=True)
            await task
        finally:
            try:
                if not task.done():
                    server.should_exit = True
                    await task
            finally:
                if published is not None:
                    remove_owned_runtime(runtime_file, instance, published)


def main(argv: list[str] | None = None, *, managed: bool = False) -> None:
    parser = argparse.ArgumentParser(description="Run the VASTARMOR public web search MCP service")
    parser.add_argument("--version", action="version", version=f"vastarmorai-mcp-websearch {__version__}")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--runtime-file", type=Path, help="Optional discovery JSON under VASTARMORAI_HOME/state/standalone")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger("mcp").setLevel(logging.CRITICAL)
    try:
        with server_lease(managed=managed):
            runtime_file = discovery_path(args.runtime_file, managed=managed)
            asyncio.run(serve(load_config(args.config), runtime_file))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
