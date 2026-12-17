"""State shared by one service process and isolated by MCP session lifespan."""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Iterator

from . import pages, paid, search
from .config import valid_provider_key
from .network import WebError
from .payload import fit_payload, payload_size
from .search import LocalSearchError, SearchEngine, normalize_search

CACHE_TTL = 1800
MAX_ENTRIES = 1024
MAX_BYTES = 32 * 1024 * 1024
CAPACITY = 5
KEY_TIMEOUT = 1.0
CacheKey = tuple[object, str, str]


@dataclass(slots=True)
class CacheEntry:
    expires: float
    size: int
    value: Any


@dataclass(slots=True)
class PendingSearch:
    task: asyncio.Task[dict]
    sequence: int
    waiters: int = 0
    response: dict | None = None


@dataclass(slots=True)
class PendingKey:
    task: asyncio.Task[str | None]
    deadline: float
    waiters: int = 0


class WebService:
    """All mutations run on the ASGI event loop. A cache key always includes its owner."""

    def __init__(self, provider: str, key: str | None | Callable[[str], str | None],
                 auto_engine_order: tuple[str, ...] | None = None, *, fallback_to_free: bool = True):
        self.provider = provider
        self._read_key = key if callable(key) else lambda _: key
        self._reading: PendingKey | None = None
        self._key_ready = valid_provider_key(key)
        self._key_error = False
        self._key_digest: bytes | None = None
        self._generation = 0
        self._issued = self._observed = 0
        self.engine = SearchEngine(auto_engine_order, fallback_to_free=fallback_to_free)
        self.entries: OrderedDict[CacheKey, CacheEntry] = OrderedDict()
        self.cache_bytes = 0
        self.pending: dict[CacheKey, PendingSearch] = {}
        self._owners: dict[asyncio.Task, object] = {}
        self._retiring: set[asyncio.Task] = set()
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
        # Requests can be waiting on the shared key reader before they have a cache key.
        for task, session in self._owners.items():
            if session is owner:
                task.cancel()
        for key in list(self.entries):
            if key[0] is owner:
                self._remove(key)
        for key in list(self.pending):
            if key[0] is owner:
                self._discard_search(key)

    def _retired(self, task: asyncio.Task) -> None:
        self._retiring.discard(task)
        if not task.cancelled():
            task.exception()

    def _discard_search(self, key: CacheKey) -> None:
        task = self.pending.pop(key).task
        if task.done():
            self._retired(task)
        else:
            # Cancellation can be delayed by transport cleanup. The worker owns
            # the upstream slot until it exits, even after all callers leave.
            self._retiring.add(task)
            task.add_done_callback(self._retired)
            task.cancel()

    @contextmanager
    def _upstream_slot(self) -> Iterator[None]:
        if self.upstream >= CAPACITY:
            raise WebError("busy", "Service capacity is exhausted.", True)
        self.upstream += 1
        try:
            yield
        finally:
            transport = self.engine.closing_transport()
            if transport is None or transport.done():
                self.upstream -= 1
            else:
                transport.add_done_callback(self._release_slot)

    def _release_slot(self, _task: asyncio.Task) -> None:
        self.upstream -= 1

    def _read_finished(self, task: asyncio.Task) -> None:
        if not task.cancelled():
            task.exception()  # A cancelled caller may have left the worker running.
        if self._reading and self._reading.task is task and not self._reading.waiters:
            self._reading = None

    async def _credential(self, started_at: float) -> str | None:
        # A timed out thread cannot be cancelled. Keep its slot until it actually
        # completes, and never reuse its abandoned result on the next request.
        loop = asyncio.get_running_loop()
        try:
            read = self._reading
            if read is None:
                task = asyncio.create_task(asyncio.to_thread(self._read_key, self.provider))
                read = self._reading = PendingKey(task, started_at + KEY_TIMEOUT)
                task.add_done_callback(self._read_finished)
            elif not read.waiters or read.deadline <= loop.time():
                raise TimeoutError
            read.waiters += 1
            try:
                async with asyncio.timeout_at(read.deadline):
                    value = await asyncio.shield(read.task)
                if loop.time() >= read.deadline:
                    raise TimeoutError
            finally:
                read.waiters -= 1
                if not read.waiters and read.task.done():
                    self._reading = None
        except (OSError, ValueError, RuntimeError):
            self._key_error = True
            raise WebError("key_file_error", "Cannot safely read the search key file.", True) from None
        self._key_error = False
        self._key_ready = valid_provider_key(value)
        key = value if self._key_ready else None
        digest = hashlib.sha256(key.encode("ascii")).digest() if key else None
        if digest != self._key_digest:
            self._key_digest = digest
            self._generation += 1
            self._observed = self._issued
            self.engine.set_generation(self._generation)
        return key

    def _checked(self, sequence: int, state: str, outcome: str,
                 provider: str | None = None, count: int | None = None) -> None:
        if sequence <= self._observed:
            return
        self._observed = sequence
        self.dependency = {
            "state": state,
            "last_checked": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "last_outcome": outcome, "last_provider": provider, "result_count": count,
        }

    def status(self) -> dict:
        if self.provider == "auto":
            readiness_reason = "ready" if self.engine.auto_engine_order else "no_qualified_engine"
        elif self._key_error:
            readiness_reason = "key_file_error"
        else:
            readiness_reason = "ready" if self._key_ready else "missing_key"
        return {
            "contract_version": 1, "service": "ready", "provider": self.dependency.copy(),
            "primary": self.engine.primary_status(),
            "capacity": CAPACITY, "active_calls": self.active_calls, "active_upstream": self.upstream,
            "search_waiters": sum(job.waiters for job in self.pending.values()),
            "queued_search_requests": self.engine.queued_requests, "active_search_requests": self.engine.active_requests,
            "engine_states": {name: state.copy() for name, state in self.engine.engine_states.items()},
            "settings": {
                "search_enabled": True, "open_enabled": True, "search_without_asking": True,
                "provider": self.provider, "provider_ready": readiness_reason == "ready",
                "fallback_to_free": self.engine.fallback_to_free,
                "readiness_reason": readiness_reason,
                "auto_engine_order": list(self.engine.auto_engine_order),
                "revision": 1,
            },
        }

    async def _fetch_search(self, args: dict, credential: str | None, generation: int, started_at: float) -> dict:
        with self._upstream_slot():
            try:
                return await self.engine.search(args, self.provider, credential,
                                                generation=generation, started_at=started_at)
            except TimeoutError:
                raise WebError("timeout", "The search deadline expired.", True) from None

    def _record_search(self, cache_key: CacheKey, sequence: int, generation: int, value: dict, deadline: float) -> dict:
        # Only an attached caller with time remaining may commit a worker's result.
        state = "available" if value["status"] == "ok" or value["results"] else "unavailable"
        ttl = CACHE_TTL
        fallback = self.provider != "auto" and value["provider"] != self.provider
        if fallback or not value["results"] or generation != self._generation:
            ttl = 0
        elif value["status"] == "partial":
            ttl = min(30, ttl)
        value["cache"] = {"hit": False, "ttl_seconds": ttl}
        fit_payload(value)
        size = payload_size(value) if ttl else 0
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError
        self._checked(sequence, state, value["status"], value["provider"], len(value["results"]))
        if ttl:
            self._store(cache_key, value, size, ttl)
        return value

    async def _search(self, owner: object, arguments: dict, started_at: float, deadline: float) -> dict:
        loop = asyncio.get_running_loop()
        args = normalize_search(arguments)
        if loop.time() >= deadline:
            raise TimeoutError
        credential = None
        if self.provider == "auto":
            self.engine.eligible_free_engines(args, direct=True)
        else:
            paid.validate_query(self.provider, args)
            credential = await self._credential(started_at)
        generation = self._generation
        key = (owner, "search", json.dumps([self.provider, generation, args], ensure_ascii=False, sort_keys=True))
        if loop.time() >= deadline:
            raise TimeoutError
        cached = self._cached(key)
        if cached is not None:
            return {**cached, "cache": {**cached["cache"], "hit": True}}
        job = self.pending.get(key)
        if job is None:
            self._issued += 1
            worker = self._fetch_search(args, credential, generation, started_at)
            job = PendingSearch(asyncio.create_task(worker), self._issued)
            self.pending[key] = job
        job.waiters += 1
        try:
            try:
                value = await asyncio.shield(job.task)
            except WebError as error:
                if loop.time() >= deadline:
                    raise TimeoutError from None
                if error.code not in {"invalid_argument", "busy"} and not isinstance(error, LocalSearchError):
                    unknown = self.provider == "auto" or getattr(error, "fallback_failed", False)
                    self._checked(job.sequence, "unavailable", error.code, None if unknown else self.provider)
                raise
            if loop.time() >= deadline:
                raise TimeoutError
            if job.response is None:
                job.response = self._record_search(key, job.sequence, generation, value, deadline)
            return job.response
        finally:
            job.waiters -= 1
            if not job.waiters and self.pending.get(key) is job:
                self._discard_search(key)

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

    async def call(self, owner: object, name: str, arguments: dict, *, started_at: float | None = None) -> dict:
        if started_at is None:
            started_at = asyncio.get_running_loop().time()
        status = name == "web_search_status"
        if not status:
            if self.active_calls >= CAPACITY:
                raise WebError("busy", "Service capacity is exhausted.", True)
            self.active_calls += 1
        caller = asyncio.current_task()
        self._owners[caller] = owner
        try:
            if status:
                if self.provider != "auto":
                    try:
                        await self._credential(started_at)
                    except WebError:
                        pass  # The local readiness reason conveys the failure.
                return self.status()
            if name == "web_search":
                deadline = started_at + search._DEADLINE
                try:
                    async with asyncio.timeout_at(deadline):
                        return await self._search(owner, arguments, started_at, deadline)
                except TimeoutError:
                    raise WebError("timeout", "The search deadline expired.", True) from None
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
            del self._owners[caller]
            if not status:
                self.active_calls -= 1
