"""Bounded Materials health checks tied to the supervisor's current route generation."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable

import httpx

from .gateway_routes import RouteRegistry

PROBE_SECONDS = 1.0
CACHE_SECONDS = 5.0
MAX_REPLY_BYTES = 64 * 1024

# Include unavailable routes and listener identities so a cached success cannot
# survive withdrawal, an owner change on the same port or a service restart.
type _Target = tuple[str, str | None, tuple[int, float] | None]
type _Snapshot = tuple[int, tuple[_Target, ...]]


async def read_health(client: httpx.AsyncClient, url: httpx.URL, trace: Callable | None, *,
                      headers: dict[str, str] | None = None, method: str = "GET") -> dict:
    request = httpx.Request(
        method, url, headers={"Accept-Encoding": "identity", **(headers or {})},
        extensions={"trace": trace} if trace else {},
    )
    response = await client.send(request, stream=True)
    try:
        if response.status_code != 200 or response.headers.get("content-encoding", "identity") != "identity":
            return {}
        body = bytearray()
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > MAX_REPLY_BYTES:
                return {}
            body.extend(chunk)
        data = json.loads(body)
        return data if isinstance(data, dict) else {}
    finally:
        await response.aclose()


class MaterialsHealth:
    def __init__(self, registry: RouteRegistry | None, upstreams: dict[str, str], managed: list[dict]):
        self.registry = registry
        self.upstreams = upstreams
        # Standalone gateway configurations predating the type field still list the tools.
        self.configured = tuple(
            item["id"] for item in managed if item.get("enabled", True)
            and (item.get("type") == "materials"
                 or ("type" not in item and "get_service_support_info" in item["tools"]))
        )
        self._flights: dict[_Snapshot, asyncio.Task[str]] = {}
        self._cache: tuple[_Snapshot, float, str] | None = None

    def _snapshot(self) -> _Snapshot:
        registry = self.registry
        expected = self.configured
        if registry is not None and registry.expected_materials is not None:
            expected = registry.expected_materials
        routes = (f"/{name}/mcp" for name in expected)
        targets = tuple((route, self.upstreams.get(route), registry.owners.get(route) if registry else None)
                        for route in routes)
        return registry.generation if registry else 0, targets

    async def status(self) -> str:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + PROBE_SECONDS
        first = snapshot = self._snapshot()
        while snapshot[1]:
            if self._cache and self._cache[0] == snapshot and self._cache[1] > loop.time():
                return self._cache[2]
            if loop.time() >= deadline:
                return "unavailable"
            flight = self._flights.get(snapshot)
            if flight is None:
                end = deadline if snapshot == first else loop.time() + PROBE_SECONDS
                flight = asyncio.create_task(self._refresh(snapshot, end))
                self._flights[snapshot] = flight
            # A newer generation has its own probe budget. The original caller
            # may use its results only within the time left on this request.
            if snapshot != first:
                done, _ = await asyncio.wait([flight], timeout=max(0, deadline - loop.time()))
                if not done:
                    return "unavailable"
            # A disconnected caller must not cancel other callers' shared probe.
            result = await asyncio.shield(flight)
            current = self._snapshot()
            if current == snapshot:
                return result
            snapshot = current
        return "disabled"

    async def _refresh(self, snapshot: _Snapshot, deadline: float) -> str:
        try:
            targets = snapshot[1]
            if not any(url for _, url, _ in targets):
                statuses = []
            else:
                statuses = await self._probe_all(snapshot, deadline)
            result = "unavailable"
            if "ok" in statuses or "degraded" in statuses:
                result = "ok" if statuses.count("ok") == len(targets) else "degraded"
            if self._snapshot() == snapshot:
                self._cache = snapshot, asyncio.get_running_loop().time() + CACHE_SECONDS, result
            return result
        finally:
            self._flights.pop(snapshot, None)

    async def _probe_all(self, snapshot: _Snapshot, deadline: float) -> list[str]:
        # A fresh connection per probe triggers the owner check before any HTTP
        # bytes are sent, even if a port is reused by the next service generation.
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False,
                                     limits=httpx.Limits(max_keepalive_connections=0)) as client:
            if self._snapshot() != snapshot:
                return []
            tasks = []
            for route, url, owner in snapshot[1]:
                if not url or (self.registry and not owner):
                    continue
                trace = self.registry.connection_trace(route) if self.registry else None
                task = asyncio.create_task(self._probe(client, url, trace))
                if self.registry:
                    self.registry.lease(route, task)
                tasks.append(task)
            if not tasks:
                return []
            try:
                done, _ = await asyncio.wait(tasks, timeout=max(0, deadline - asyncio.get_running_loop().time()))
                return [task.result() for task in done if not task.cancelled()]
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    async def _probe(client: httpx.AsyncClient, url: str, trace: Callable | None) -> str:
        try:
            data = await read_health(client, httpx.URL(url).copy_with(path="/health"), trace)
        except (httpx.HTTPError, httpx.InvalidURL, httpx.StreamError, OSError, ValueError, RecursionError):
            return "unavailable"
        status = data.get("status")
        count, errors = data.get("documentCount"), data.get("materialErrors")
        if (status not in ("ok", "degraded") or type(count) is not int or count <= 0
                or type(errors) is not int or errors < 0):
            return "unavailable"
        return "degraded" if errors else status

    async def close(self) -> None:
        flights = tuple(self._flights.values())
        for flight in flights:
            flight.cancel()
        await asyncio.gather(*flights, return_exceptions=True)
        self._flights.clear()
        self._cache = None
