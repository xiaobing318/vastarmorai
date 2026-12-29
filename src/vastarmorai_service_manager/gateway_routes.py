"""Publish the supervisor's verified MCP endpoints only after retiring old requests."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import httpx
import psutil
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from vastarmorai_mcp_runtime.paths import checked_path

from . import state
from .providers import is_service_id


_ACCEPT_TIMEOUT = 1.0


def _accepted_by_owner(owner: tuple[int, float], server: tuple, client: tuple) -> bool:
    """Only a live, matching process with no accepted socket yet may retry."""
    pid, created = owner
    try:
        proc = psutil.Process(pid)
        if abs(proc.create_time() - created) < 0.001:
            found = any(
                conn.laddr == server[:2] and conn.raddr == client[:2]
                and conn.status == psutil.CONN_ESTABLISHED
                for conn in proc.net_connections("tcp")
            )
            if proc.is_running():
                return found
    except (psutil.Error, OSError):
        pass
    raise httpx.ConnectError("MCP process identity could not be verified")


class RouteRegistry:
    def __init__(self, source: Path, acknowledgement: Path, upstreams: dict[str, str],
                 validate: Callable[[dict], dict[str, str]], *, managed: list[dict] | None = None):
        self.source = source
        self.acknowledgement = acknowledgement
        self.upstreams = upstreams
        self.validate = validate
        self.generation = -1
        self.active: dict[str, set[asyncio.Task]] = {}
        self.owners: dict[str, tuple[int, float]] = {}
        self.expected_materials: tuple[str, ...] | None = None
        self.database_readers: frozenset[str] = frozenset()
        # Topology is fixed at launch. Enabled flags can change on every publication.
        self.material_ids = None
        if managed and all("type" in item for item in managed):
            self.material_ids = frozenset(item["id"] for item in managed if item["type"] == "materials")

    def lease(self, route: str, task: asyncio.Task) -> None:
        active = self.active.setdefault(route, set())
        active.add(task)
        task.add_done_callback(active.discard)

    def _read_snapshot(self) -> dict | None:
        snapshot = state.read_json(self.source)
        if snapshot and snapshot.get("generation") != self.generation:
            checked_path(self.acknowledgement)
        return snapshot

    def _acknowledge(self, generation: int) -> None:
        state.write_json(self.acknowledgement, {"generation": generation})

    async def update(self) -> None:
        snapshot = await asyncio.to_thread(self._read_snapshot)
        if not isinstance(snapshot, dict) or type(snapshot.get("generation")) is not int:
            raise ValueError("Invalid gateway route snapshot")
        generation = snapshot["generation"]
        if generation == self.generation:
            return
        if generation < self.generation or generation < 0:
            raise ValueError("Gateway route generation regressed")
        next_routes = self.validate(snapshot.get("mcpUrls"))
        expected = snapshot.get("expectedMaterials", [])
        if (not isinstance(expected, list) or not all(map(is_service_id, expected))
                or len(set(expected)) != len(expected)):
            raise ValueError("Invalid expected Materials service IDs")
        if self.material_ids is not None and (
            "expectedMaterials" not in snapshot or not self.material_ids.issuperset(expected)
        ):
            raise ValueError("Missing or unknown expected Materials service IDs")
        readers = snapshot.get("databaseReaders", [])
        if not isinstance(readers, list) or not all(map(is_service_id, readers)):
            raise ValueError("Invalid Materials database readers")
        next_readers = frozenset(readers)
        if (len(next_readers) != len(readers) or (next_readers and self.material_ids is None)
                or not next_readers <= set(expected).intersection(snapshot["mcpUrls"])):
            raise ValueError("Invalid Materials database readers")
        owners = snapshot.get("mcpOwners")
        if not isinstance(owners, dict) or set(owners) != set(snapshot["mcpUrls"]):
            raise ValueError("Missing MCP listener identities")
        next_owners = {}
        for service_id, owner in owners.items():
            if (not isinstance(owner, dict) or type(owner.get("pid")) is not int or owner["pid"] <= 0
                    or type(owner.get("createTime")) not in (int, float)
                    or not math.isfinite(owner["createTime"])):
                raise ValueError("Invalid MCP listener identity")
            next_owners[f"/{service_id}/mcp"] = (owner["pid"], owner["createTime"])
        previous_routes = self.upstreams.copy()
        changed = {f"/{name}/mcp" for name in self.database_readers ^ next_readers}
        withdrawing = [route for route, url in self.upstreams.items()
                       if route in changed or next_routes.get(route) != url
                       or self.owners.get(route) != next_owners.get(route)]
        draining: list[asyncio.Task] = []
        for route in withdrawing:
            del self.upstreams[route]
            draining.extend(self.active.get(route, ()))
        for task in draining:
            task.cancel("MCP endpoint withdrawn")
        if draining:
            await asyncio.gather(*draining, return_exceptions=True)
        try:
            await asyncio.to_thread(self._acknowledge, generation)
        except (OSError, ValueError):
            # Keep the last acknowledged routing table until publication can be retried.
            self.upstreams.clear()
            self.upstreams.update(previous_routes)
            raise
        # Admit requests only once the acknowledgement succeeds. Publish the route and
        # its verified owner together without yielding to another request.
        self.upstreams.update(next_routes)
        self.owners = next_owners
        self.database_readers = next_readers
        self.expected_materials = tuple(expected) if "expectedMaterials" in snapshot else None
        self.generation = generation

    @asynccontextmanager
    async def watching(self):
        await self.update()

        async def poll() -> None:
            last_error = None
            while True:
                await asyncio.sleep(0.1)
                try:
                    await self.update()
                    last_error = None
                except (OSError, ValueError) as exc:
                    if type(exc) != last_error:
                        logging.getLogger("vastarmorai.gateway").error("Cannot apply MCP route snapshot: %s", exc)
                    last_error = type(exc)

        watcher = asyncio.create_task(poll())
        try:
            yield
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)

    def connection_trace(self, route: str):
        owner = self.owners[route]
        connect_deadline = None

        async def accepted(server: tuple, client: tuple) -> bool:
            # A busy MCP may accept well after the TCP handshake. Only poll the
            # original socket, before HTTP headers or a body can be sent.
            loop = asyncio.get_running_loop()
            deadline = loop.time() + _ACCEPT_TIMEOUT
            if connect_deadline is not None:
                deadline = min(deadline, connect_deadline)
            delay = 0.02
            try:
                async with asyncio.timeout_at(deadline):
                    while loop.time() < deadline and self.owners.get(route) == owner:
                        if await asyncio.to_thread(_accepted_by_owner, owner, server, client):
                            return loop.time() < deadline and self.owners.get(route) == owner
                        await asyncio.sleep(delay)
                        delay = min(delay * 2, 0.1)
            except TimeoutError:
                pass
            return False

        async def trace(event: str, info: dict[str, Any]) -> None:
            nonlocal connect_deadline
            if event == "connection.connect_tcp.started":
                timeout = info.get("timeout")
                connect_deadline = None if timeout is None else asyncio.get_running_loop().time() + timeout
                return
            if event != "connection.connect_tcp.complete":
                return
            stream = info["return_value"]
            try:
                server = stream.get_extra_info("server_addr")
                client = stream.get_extra_info("client_addr")
                if not server or not client or not await accepted(server, client):
                    raise httpx.ConnectError("MCP connection owner could not be verified")
            except BaseException:
                with anyio.CancelScope(shield=True):
                    await stream.aclose()
                raise

        return trace


class LeasedRoutes:
    """Keep ownership until the entire downstream response (including SSE) is closed."""

    def __init__(self, app: ASGIApp, registry: RouteRegistry, managed: frozenset[str]):
        self.app = app
        self.registry = registry
        self.managed = managed

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        route = scope.get("path")
        if scope["type"] != "http" or route not in self.managed:
            await self.app(scope, receive, send)
            return
        offline = JSONResponse({"error": "mcp_service_unavailable"}, status_code=503)
        if route not in self.registry.upstreams:
            await offline(scope, receive, send)
            return
        started = False

        async def observe(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        task = asyncio.create_task(self.app(scope, receive, observe))
        self.registry.lease(route, task)
        try:
            await task
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            if started:
                # An active downstream stream cannot change status retroactively.
                raise ClientDisconnect from None
            await offline(scope, receive, send)
