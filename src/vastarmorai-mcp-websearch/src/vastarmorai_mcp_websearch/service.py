"""State shared by one service process and isolated by MCP session lifespan."""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Iterator

from . import pages
from .network import WebError
from .payload import fit_payload, payload_size
from .search import LocalSearchError, SearchEngine, normalize_search

CACHE_TTL = 1800
MAX_ENTRIES = 1024
MAX_BYTES = 32 * 1024 * 1024
CAPACITY = 5
CacheKey = tuple[object, str, str]


@dataclass(slots=True)
class CacheEntry:
    expires: float
    size: int
    value: Any


@dataclass(slots=True)
class PendingSearch:
    task: asyncio.Task[dict]
    waiters: int = 0


class WebService:
    """All mutations run on the ASGI event loop. A cache key always includes its owner."""

    def __init__(self, provider: str, key: str | None | Callable[[str], str | None],
                 auto_engine_order: tuple[str, ...] | None = None):
        self.provider = provider
        self._read_key = key if callable(key) else lambda _: key
        self.engine = SearchEngine(auto_engine_order)
        self.entries: OrderedDict[CacheKey, CacheEntry] = OrderedDict()
        self.cache_bytes = 0
        self.pending: dict[CacheKey, PendingSearch] = {}
        self.active_calls = 0
        self.upstream = 0
        self.dependency: dict = {"state": "unknown", "last_checked": None,
                                "last_outcome": None, "last_provider": None, "result_count": None}

    def _remove(self, key: CacheKey) -> None:
        self.cache_bytes -= self.entries.pop(key).size

    def _store(self, key: CacheKey, value: Any, size: int, ttl: int) -> None:
        size += len(key[2].encode("utf-8")) + 128
        if key in self.entries:
            self._remove(key)
        if not ttl or size > MAX_BYTES:
            return
        while self.entries and (len(self.entries) >= MAX_ENTRIES or self.cache_bytes + size > MAX_BYTES):
            self._remove(next(iter(self.entries)))
        self.entries[key] = CacheEntry(time.monotonic() + ttl, size, value)
        self.cache_bytes += size

    def _cached(self, key: CacheKey) -> Any:
        entry = self.entries.get(key)
        if entry is None:
            return None
        if entry.expires <= time.monotonic():
            self._remove(key)
            return None
        self.entries.move_to_end(key)
        return entry.value

    def close_session(self, owner: object) -> None:
        for key in list(self.entries):
            if key[0] is owner:
                self._remove(key)
        for key in list(self.pending):
            if key[0] is owner:
                self.pending.pop(key).task.cancel()

    @contextmanager
    def _upstream_slot(self) -> Iterator[None]:
        if self.upstream >= CAPACITY:
            raise WebError("busy", "Service capacity is exhausted.", True)
        self.upstream += 1
        try:
            yield
        finally:
            self.upstream -= 1

    def _checked(self, state: str, outcome: str, provider: str | None = None, count: int | None = None) -> None:
        self.dependency = {
            "state": state,
            "last_checked": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "last_outcome": outcome, "last_provider": provider, "result_count": count,
        }

    def status(self, *, provider_ready: bool | None = None) -> dict:
        if provider_ready is None:
            provider_ready = (bool(self.engine.auto_engine_order) if self.provider == "auto"
                              else bool(self._read_key(self.provider)))
        readiness_reason = "ready" if provider_ready else (
            "no_qualified_engine" if self.provider == "auto" else "missing_key"
        )
        return {
            "contract_version": 1, "service": "ready", "provider": self.dependency.copy(),
            "capacity": CAPACITY, "active_calls": self.active_calls, "active_upstream": self.upstream,
            "search_waiters": sum(job.waiters for job in self.pending.values()),
            "queued_search_requests": self.engine.queued_requests, "active_search_requests": self.engine.active_requests,
            "engine_states": {name: state.copy() for name, state in self.engine.engine_states.items()},
            "settings": {
                "search_enabled": True, "open_enabled": True, "search_without_asking": True,
                "provider": self.provider, "provider_ready": provider_ready,
                "readiness_reason": readiness_reason,
                "auto_engine_order": list(self.engine.auto_engine_order),
                "revision": 1,
            },
        }

    async def _fetch_search(self, cache_key: CacheKey, args: dict, credential: str | None) -> dict:
        with self._upstream_slot():
            try:
                value = await self.engine.search(args, self.provider, credential)
            except TimeoutError:
                self._checked("unavailable", "timeout")
                raise WebError("timeout", "The search deadline expired.", True) from None
            except WebError as error:
                if error.code not in {"invalid_argument", "busy"} and not isinstance(error, LocalSearchError):
                    self._checked("unavailable", error.code, self.provider if self.provider != "auto" else None)
                raise
        state = "available" if value["status"] == "ok" or value["results"] else "unavailable"
        ttl = CACHE_TTL
        if not value["results"]:
            ttl = 0
        elif value["status"] == "partial":
            ttl = min(30, ttl)
        value["cache"] = {"hit": False, "ttl_seconds": ttl}
        fit_payload(value)
        self._checked(state, value["status"], value["provider"], len(value["results"]))
        self._store(cache_key, value, payload_size(value), ttl)
        return value

    async def _search(self, owner: object, arguments: dict) -> dict:
        args = normalize_search(arguments)
        credential = None
        if self.provider != "auto":
            credential = await asyncio.to_thread(self._read_key, self.provider)
            if not credential:
                raise WebError("provider_not_configured", "The selected search provider requires a key.")
        key = (owner, "search", json.dumps([self.provider, args], ensure_ascii=False, sort_keys=True))
        cached = self._cached(key)
        if cached is not None:
            return {**cached, "cache": {**cached["cache"], "hit": True}}
        job = self.pending.get(key)
        if job is None:
            job = PendingSearch(asyncio.create_task(self._fetch_search(key, args, credential)))
            self.pending[key] = job
        job.waiters += 1
        try:
            return await asyncio.shield(job.task)
        finally:
            job.waiters -= 1
            if not job.waiters:
                if self.pending.get(key) is job:
                    del self.pending[key]
                if not job.task.done():
                    job.task.cancel()
                elif not job.task.cancelled():
                    # Consume a finished worker's exception even if the last waiter was cancelled.
                    job.task.exception()

    def _page(self, owner: object, page_id: str) -> pages.Snapshot:
        value = self._cached((owner, "page", page_id))
        if value is None:
            raise WebError("page_unavailable", "Page is unavailable. Open its URL again.")
        return value

    async def _open(self, owner: object, arguments: dict) -> dict:
        hit = "page_id" in arguments
        if hit == ("url" in arguments):
            raise WebError("invalid_argument", "Provide exactly one of url and page_id.")
        if hit:
            page_id = arguments["page_id"]
            page = self._page(owner, page_id)
        else:
            with self._upstream_slot():
                try:
                    async with asyncio.timeout(20):
                        page = await pages.open_page(arguments["url"])
                except TimeoutError:
                    raise WebError("timeout", "The page deadline expired.", True) from None
            page_id = uuid.uuid4().hex
            self._store((owner, "page", page_id), page, page.size_bytes, CACHE_TTL)
        return page.read(
            page_id, arguments.get("start_line", 1), arguments.get("max_lines", 200),
            cache={"hit": hit, "ttl_seconds": CACHE_TTL},
        )

    async def call(self, owner: object, name: str, arguments: dict) -> dict:
        if name == "web_search_status":
            ready = (bool(self.engine.auto_engine_order) if self.provider == "auto"
                     else bool(await asyncio.to_thread(self._read_key, self.provider)))
            return self.status(provider_ready=ready)
        if self.active_calls >= CAPACITY:
            raise WebError("busy", "Service capacity is exhausted.", True)
        self.active_calls += 1
        try:
            if name == "web_search":
                return await self._search(owner, arguments)
            if name == "web_open":
                return await self._open(owner, arguments)
            if name == "web_find":
                page_id = arguments["page_id"]
                return self._page(owner, page_id).find(
                    page_id, arguments["pattern"], arguments.get("case_sensitive", False),
                    arguments.get("start_line", 1), arguments.get("max_matches", 20),
                )
            raise ValueError("Unknown tool")
        finally:
            self.active_calls -= 1
