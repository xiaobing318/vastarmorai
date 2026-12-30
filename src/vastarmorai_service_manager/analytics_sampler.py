"""Read llama.cpp router metrics without loading models or blocking inference."""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import os
import sqlite3
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, time as day_time, timedelta
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx
import psutil

from . import processes, resource_capability, resource_models
from .resource_live import EmbeddingTarget, LiveObserver, Target
from .supervisor_shutdown import remaining

if TYPE_CHECKING:
    from .analytics import UsageStore
    from .materials_sync.embedding_runtime import EmbeddingRuntime


_LOG = logging.getLogger(__name__)
_METRICS = (
    "llamacpp:prompt_tokens_total",
    "llamacpp:prompt_tokens_cached_total",
    "llamacpp:tokens_predicted_total",
)
_INTERVAL = 5.0
_SAMPLE_BUDGET = 4.0


def _auth_sources(args: list[str] | tuple[str, ...]) -> list[tuple[str, str]]:
    sources = []
    options = iter(args)
    for arg in options:
        flag = arg.replace("_", "-")
        if flag in ("--api-key", "--api-key-file"):
            sources.append((flag, next(options, "")))
    for flag, variable in (("--api-key", "LLAMA_API_KEY"), ("--api-key-file", "LLAMA_ARG_API_KEY_FILE")):
        if value := os.environ.get(variable):
            sources.append((flag, value))
    return sources


def _native_key(sources: list[tuple[str, str]], cwd: Path) -> bytes | None:
    # llama.cpp appends both environment and CLI keys to its accepted-key list.
    # One usable key suffices. Keep its file path relative to the child process.
    def usable(key: bytes) -> bool:
        return bool(key) and key == key.strip() and all(c >= 32 and c != 127 for c in key)

    for flag, value in sources:
        if flag == "--api-key":
            try:
                for item in next(csv.reader([value])):
                    key = item.encode("utf-8")
                    if usable(key):
                        return key
            except (ValueError, csv.Error):
                continue
        else:
            try:
                with (cwd / value).open("rb") as stream:
                    for line in stream:
                        key = line.removesuffix(b"\n")
                        if os.name == "nt":
                            key = key.removesuffix(b"\r")
                        if not key.startswith(b"#") and usable(key):
                            return key
            except (OSError, ValueError):
                continue
    return None


def _owned_connection(router: dict, local: tuple, peer: tuple, router_only: bool = False) -> bool:
    # Verify the established TCP four-tuple, rather than trusting a previously
    # probed listening port that another process could acquire before connect.
    if not processes.is_alive(router):
        return False
    root = psutil.Process(router["pid"])
    kind = "tcp6" if ":" in peer[0] else "tcp4"
    # Most private peers own the accepted socket themselves. On Linux the
    # per-process lookup avoids inspecting every process's file descriptors.
    if sys.platform == "linux":
        for conn in root.net_connections(kind=kind):
            if conn.status == psutil.CONN_ESTABLISHED and conn.laddr == peer and conn.raddr == local:
                return root.is_running() and processes.is_alive(router)
        if router_only:
            return False
    peers = {root.pid: root}
    if not router_only:
        peers.update((proc.pid, proc) for proc in root.children(recursive=True))
    for conn in psutil.net_connections(kind=kind):
        if (conn.status == psutil.CONN_ESTABLISHED and conn.laddr == peer
                and conn.raddr == local and conn.pid in peers):
            return peers[conn.pid].is_running()
    return False


def _counters(text: str, names: tuple[str, ...]) -> tuple[dict[str, int], dict[str, int]]:
    values = {}
    rounding = {}
    for line in text.splitlines():
        fields = line.split()
        if not fields or fields[0] not in names:
            continue
        if len(fields) != 2 or fields[0] in values:
            raise ValueError("invalid llama counter")
        try:
            value = Decimal(fields[1])
        except InvalidOperation as exc:
            raise ValueError("invalid llama counter") from exc
        if not value.is_finite() or not 0 <= value < 2**63 or value != value.to_integral_value():
            raise ValueError("invalid llama counter")
        # build 11786 writes doubles with std::ostream's six significant digits.
        # Preserve the observed lower bound when a large counter is rounded up.
        width = 0
        if "e" in fields[1].lower() and value >= 1_000_000:
            exponent = value.adjusted()
            upper_quantum = Decimal(10) ** (exponent - 5)
            upper = min(2**63 - 1, int((value + upper_quantum / 2).to_integral_value(ROUND_FLOOR)))
            if value == Decimal(10) ** exponent:
                exponent -= 1  # values just below a power of ten have a finer quantum
            quantum = Decimal(10) ** (exponent - 5)
            value = max(Decimal(1_000_000), (value - quantum / 2).to_integral_value(ROUND_CEILING))
            width = upper - int(value)
        values[fields[0]] = int(value)
        rounding[fields[0]] = width
    return values, rounding


def _input_count(text: str) -> int | None:
    values, rounding = _counters(text, _METRICS[:1])
    if _METRICS[0] not in values:
        raise ValueError("missing llama input counter")
    return None if rounding[_METRICS[0]] else values[_METRICS[0]]


def _counts(text: str) -> tuple[tuple[int, int | None, int], tuple[int, int, int]]:
    values, rounding = _counters(text, _METRICS)
    if _METRICS[0] not in values or _METRICS[2] not in values:
        raise ValueError("incomplete llama metrics")
    return ((values[_METRICS[0]], values.get(_METRICS[1]), values[_METRICS[2]]),
            (rounding[_METRICS[0]], rounding.get(_METRICS[1], 0), rounding[_METRICS[2]]))


def _model_statuses(payload: object) -> dict[str, dict]:
    """Router model IDs are canonical; aliases must not create a second series."""
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("invalid llama model list")
    statuses = {}
    for item in payload["data"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("invalid llama model")
        status = item.get("status")
        if not isinstance(status, dict) or not isinstance(status.get("value"), str):
            raise ValueError("missing llama worker status")
        statuses[item["id"]] = status
    return statuses


def _model_ports(statuses: dict[str, dict], *, sleeping: bool = True) -> dict[str, int | None]:
    ports: dict[str, int | None] = {}
    for name, status in statuses.items():
        if status["value"] != "loaded" and not (sleeping and status["value"] == "sleeping"):
            continue
        args = status.get("args")
        port = None
        if isinstance(args, list) and "--port" in args:
            index = args.index("--port") + 1
            if index < len(args) and isinstance(args[index], str) and args[index].isascii() and args[index].isdigit():
                value = int(args[index])
                if 0 < value <= 65535:
                    port = value
        ports[name] = port
    return ports


def _listeners(router: dict, *, private: bool = False) -> dict[int, tuple[int, float]]:
    """Only accept a loopback listener owned by the verified llama process tree."""
    if not processes.is_alive(router):
        raise ValueError("llama process identity changed")
    root = psutil.Process(router["pid"])
    workers = [root, *root.children(recursive=True)]
    members = {worker.pid: worker for worker in workers}
    by_port: dict[int, set[int | None]] = {}
    for connection in psutil.net_connections(kind="tcp" if private else "tcp4"):
        if (private and connection.status == psutil.CONN_LISTEN
                and connection.pid in members and connection.laddr.ip != "127.0.0.1"):
            raise ValueError("嵌入服务必须仅监听本机回环地址")
        if connection.status == psutil.CONN_LISTEN and connection.laddr.ip in ("127.0.0.1", "0.0.0.0"):
            by_port.setdefault(connection.laddr.port, set()).add(connection.pid)
    owned = {}
    for port, pids in by_port.items():
        if len(pids) == 1:
            pid = next(iter(pids))
            worker = members.get(pid)
            if worker is not None and worker.is_running():
                owned[port] = (worker.pid, worker.create_time())
    return owned


def loaded_workers(router: dict, port: int, payload: dict, *, private: bool = False) -> dict[str, tuple[int, int, float]]:
    """Use only resident workers with a verified listener distinct from the router."""
    ports = _model_ports(_model_statuses(payload), sleeping=False)
    listeners = _listeners(router, private=private)
    if listeners.get(port) != (router["pid"], router["createTime"]):
        raise ValueError("模型路由器监听进程已更改")
    workers = {}
    for name, worker_port in ports.items():
        identity = listeners.get(worker_port)
        if identity is None or identity[0] == router["pid"]:
            raise ValueError("无法确认模型子进程归属")
        workers[name] = (worker_port, *identity)
    return workers


class UsageSampler:
    """One bounded sampling loop and a cancellable SSE subscription per launcher run."""

    def __init__(self, store: UsageStore | Path, llama_url: str, llama_process_record: dict, run_id: str):
        self.path = store if isinstance(store, Path) else None
        self.store = None if isinstance(store, Path) else store
        self.url = llama_url
        self.router = {key: llama_process_record[key] for key in ("pid", "createTime", "executablePath")}
        self.router_port = urlsplit(llama_url).port
        self.run_id = run_id
        self.stopping = threading.Event()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.wakeup: asyncio.Event | None = None
        self.gaps: set[str] = set()
        self.previous: dict[str, str] = {}
        self._resources = resource_models.ResourceModels()
        self.live = LiveObserver(self.router)
        self._embedding: Callable[[], EmbeddingRuntime | None] | None = None
        self._embedding_checked: tuple[str, resource_models.Worker, str | None] | None = None
        self._allow_live = False
        self._checked: dict[str, tuple[resource_models.Worker, str | None]] = {}
        self._streaming = False
        self._resource_changes: set[str] = set()
        self.reopen = False
        self._auth_sources: list[tuple[str, str]] = []
        self._llama_cwd: Path | None = None
        self._bearer: bytes | None = None
        self.thread = threading.Thread(target=self._run, name="llama-usage", daemon=True)

    @classmethod
    def for_path(cls, path: Path, llama_url: str, llama_process_record: dict, run_id: str, *,
                 llama_args: list[str] | tuple[str, ...] = (), llama_cwd: Path | None = None,
                 allow_live: bool = False, embedding: Callable[[], EmbeddingRuntime | None] | None = None) -> UsageSampler:
        """Defer all database I/O until the supervisor has started this thread."""
        sampler = cls(Path(path), llama_url, llama_process_record, run_id)
        sampler._allow_live = allow_live
        sampler._embedding = embedding
        if llama_cwd is not None:
            sampler._llama_cwd = llama_cwd
            sampler._auth_sources = _auth_sources(llama_args)
        return sampler

    def start(self) -> None:
        self.thread.start()

    def resource_models(self) -> list[dict]:
        return self._resources.snapshot()

    def observe_slots(self, name: str, worker: tuple[int, int, float], rows: dict[int, dict]) -> None:
        """An optional observation must never affect admission, retries or inference."""
        try:
            self._resources.observe_slots(name, worker, rows)
        except Exception:
            pass

    def stop(self, deadline: float | None = None) -> None:
        self.stopping.set()
        self.live.configure(None)
        if self.loop is not None and self.wakeup is not None:
            try:
                self.loop.call_soon_threadsafe(self.wakeup.set)
            except RuntimeError:
                pass  # event loop has already stopped
        if self.thread.ident is not None:
            self.thread.join(timeout=remaining(deadline, 2 * _SAMPLE_BUDGET + 6))
            if self.thread.is_alive():
                raise RuntimeError("Token 统计采集器未能按时停止")

    def confirm_stopped(self) -> None:
        if self.reopen:
            raise RuntimeError("Token 统计数据尚未完成持久化")
        if self.store is not None and self.stopping.is_set() and not self.thread.is_alive():
            self.store.confirm_stopped(time.time(), self.router["createTime"])

    def _run(self) -> None:
        from .analytics import UsageStore

        while not self.stopping.is_set():
            try:
                if self._llama_cwd is not None and self._bearer is None:
                    self._bearer = _native_key(self._auth_sources, self._llama_cwd)
                if self.path is not None:
                    self.store = UsageStore(self.path)
                self.store.begin(when=time.time(), managed_since=self.router["createTime"])
                self.reopen = False
                asyncio.run(self._monitor())
            except (OSError, sqlite3.Error, ValueError, KeyError):
                self.reopen = True
                _LOG.exception("Could not initialize the Token sampler")
            except Exception:
                self.reopen = True
                _LOG.exception("Token sampler stopped")
                break
            if self.stopping.is_set():
                break
            self.gaps.add("")
            self.stopping.wait(_INTERVAL)

    async def _monitor(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.wakeup = asyncio.Event()
        async with httpx.AsyncClient(base_url=self.url, timeout=2.0, trust_env=False, follow_redirects=False,
                                     event_hooks={"request": [self._authorize]} if self._bearer else {}) as client:
            events = asyncio.create_task(self._events(client))
            observer = asyncio.create_task(self._observe_live())
            private = asyncio.create_task(self._observe_embedding())
            try:
                while not self.stopping.is_set():
                    self.wakeup.clear()
                    started = self.loop.time()
                    await self._sample(client)
                    if self.reopen:
                        break
                    now = datetime.now(self.store.zone)
                    midnight = datetime.combine(now.date() + timedelta(days=1), day_time(), now.tzinfo)
                    if self.stopping.is_set():
                        break
                    timeout = min(max(0, started + _INTERVAL - self.loop.time()),
                                  (midnight - now).total_seconds())
                    try:
                        await asyncio.wait_for(self.wakeup.wait(), timeout)
                    except TimeoutError:
                        pass
            finally:
                self.live.revoke()
                self.live.embedding(None, resource_models.monotonic())
                observer.cancel()
                events.cancel()
                private.cancel()
                await asyncio.gather(events, observer, private, return_exceptions=True)
                if not self.reopen:
                    await self._sample(client, final=True)

    async def _observe_embedding(self) -> None:
        # Main model events can wake _sample at arbitrary times. Never let
        # those events increase the private metrics rate or revoke its slots.
        while self._embedding and not self.stopping.is_set():
            start = resource_models.monotonic()
            try:
                await self._sample_embedding()
            except Exception:
                # A broken monitor must not interrupt either model or usage accounting.
                self.live.embedding(None, start)
            await asyncio.sleep(max(0, start + _INTERVAL - resource_models.monotonic()))

    async def _sample_embedding(self) -> None:
        runtime = self._embedding() if self._embedding else None
        identity = runtime.resource_target() if runtime else None
        row = runtime.resource_model() if identity else None
        if (not row or row["status"] != "loaded" or row["generation"] != identity[0]
                or row["name"] != identity[1].model or not row.get("slots")):
            self.live.embedding(None, resource_models.monotonic())
            return
        generation, settings, worker = identity

        def current() -> bool:
            return (not self.stopping.is_set() and self._embedding() is runtime
                    and runtime.resource_target() == identity)

        target = EmbeddingTarget(worker, generation, row["slots"], None, settings, current)
        if not self._embedding_checked or self._embedding_checked[:2] != (generation, worker):
            check = resource_capability.background_check(lambda: self._restriction(worker, target))
            try:
                async with asyncio.timeout(1):
                    reason = await asyncio.wrap_future(check)
            except TimeoutError:
                reason = "unverified"
            self._embedding_checked = generation, worker, reason
        target = replace(target, restriction=self._embedding_checked[2])
        if not target.alive():
            self.live.embedding(None, resource_models.monotonic())
            return
        self.live.embedding(target, resource_models.monotonic())
        try:
            from vastarmorai_mcp_materials.embedding_client import request_metrics

            text = await asyncio.to_thread(request_metrics, settings)
            at, stamp = time.time(), resource_models.monotonic()
            count = _input_count(text)
            if not target.alive():
                self.live.embedding(None, stamp)
                return
            self.live.metrics(target, text, count, at, stamp)
        except Exception:
            # A missing metrics interval breaks the cumulative baseline but
            # does not invalidate independently observed slot occupancy.
            self.live.metrics(target, None, None, time.time(), resource_models.monotonic())

    async def _observe_live(self) -> None:
        # A separate connection pool prevents a slow slot response from starving accounting.
        async with httpx.AsyncClient(base_url=self.url, trust_env=False, follow_redirects=False,
                                     limits=httpx.Limits(max_connections=2),
                                     event_hooks={"request": [self._authorize_slots]}) as client:
            await self.live.run(client)

    async def _authorize_slots(self, request: httpx.Request) -> None:
        url = request.url
        valid = request.extensions.get("live_valid")
        if (url.scheme != "http" or url.host != "127.0.0.1" or (url.port or 80) != self.router_port
                or url.userinfo or url.path != "/slots" or request.method != "GET"
                or len(url.params.multi_items()) != 2 or url.params.get("autoload") != "false"
                or not url.params.get("model") or not valid or not valid()):
            raise ValueError("Unexpected slot request")

        async def verify(event, info):
            await self._verify_peer(event, info, router_only=True)
            if event == "http11.send_request_headers.started" and not valid():
                raise ValueError("Slot observation expired")

        request.extensions["trace"] = verify
        if self._bearer:
            request.headers.update([(b"Authorization", b"Bearer " + self._bearer)])

    async def _authorize(self, request: httpx.Request) -> None:
        url = request.url
        # HTTPX normalizes an explicit HTTP port 80 to None.
        port = 80 if url.port is None else url.port
        if (url.scheme != "http" or url.host != "127.0.0.1" or port != self.router_port
                or url.path not in ("/models", "/metrics", "/models/sse") or request.method != "GET"):
            raise ValueError("Unexpected destination for managed metrics")
        request.extensions["trace"] = self._verify_peer
        if self._bearer:
            request.headers.update([(b"Authorization", b"Bearer " + self._bearer)])

    async def _verify_peer(self, event: str, info: dict, router_only: bool = False) -> None:
        # httpcore calls this after TCP connect and before writing any HTTP
        # headers. A keep-alive connection retains the already verified peer.
        if event != "connection.connect_tcp.complete":
            return
        stream = info["return_value"]
        try:
            local = stream.get_extra_info("client_addr")
            peer = stream.get_extra_info("server_addr")
            if not peer or peer != ("127.0.0.1", self.router_port) or not local:
                raise ValueError("Unexpected managed metrics peer")
            for _ in range(3):
                if await asyncio.to_thread(_owned_connection, self.router, local, peer, router_only):
                    return
                await asyncio.sleep(0.01)  # allow the native listener to accept
            raise ValueError("Managed metrics peer ownership not confirmed")
        except BaseException:
            await stream.aclose()
            raise

    async def _events(self, client: httpx.AsyncClient) -> None:
        while not self.stopping.is_set():
            try:
                async with client.stream("GET", "/models/sse", timeout=httpx.Timeout(2, read=None)) as response:
                    response.raise_for_status()
                    if "text/event-stream" not in response.headers.get("content-type", ""):
                        raise ValueError("unsupported llama model events")
                    self._streaming = True
                    self.wakeup.set()  # reconcile on connection and reconnection
                    async for line in response.aiter_lines():
                        if line.startswith("data:"):
                            self._model_event(json.loads(line[5:]))
            except (httpx.HTTPError, ValueError, psutil.Error, OSError):
                pass
            finally:
                self._streaming = False
                self.live.revoke()
            self.gaps.add("")
            self.wakeup.set()
            await asyncio.sleep(_INTERVAL)

    def _model_event(self, event: object) -> None:
        if not isinstance(event, dict):
            return
        kind = event.get("event")
        model = event.get("model")
        if not isinstance(model, str) or kind not in ("model_status", "status_change", "model_remove", "models_reload"):
            return
        data = event.get("data")
        status = data.get("status") if isinstance(data, dict) else None
        if kind == "model_remove" or status == "unloaded":
            self.gaps.add(model)
        # A worker can briefly sleep and wake under the same PID between the
        # two model listings. Its counters still count, but its gauges may be cached.
        if kind == "models_reload":
            self._resource_changes.add("")
            self.live.revoke()
        elif kind == "model_remove" or status in ("loading", "sleeping", "unloaded"):
            self._resource_changes.add(model)
            self.live.revoke(model)
        if not isinstance(data, dict) or "progress" not in data:
            self.wakeup.set()

    def _restriction(self, worker: resource_models.Worker, private: EmbeddingTarget | None = None) -> str | None:
        # Native workers may override their environment. Retain only the decision.
        try:
            root = psutil.Process(private.settings.pid if private else self.router["pid"])
            child = psutil.Process(worker[1])
            if not (private.alive() if private else self.live.alive(worker)):
                return "unverified"
            router_env, worker_env = root.environ(), child.environ()
            if resource_capability.external_config(router_env) or resource_capability.external_config(worker_env):
                return "unverified"
            return resource_capability.restriction(root.cmdline(), child.cmdline(), router_env, worker_env)
        except (psutil.Error, OSError, ValueError):
            return "unverified"

    async def _eligibility(self, name: str, worker: resource_models.Worker, args: object) -> str | None:
        if not self._allow_live:
            return "unverified"
        prior = self._checked.get(name)
        if not prior or prior[0] != worker:
            # The child reads config.ini once at startup. Never grant an old process
            # permission merely because a later check no longer finds that file.
            check = resource_capability.background_check(lambda: self._restriction(worker))
            reason = await asyncio.wrap_future(check)
            self._checked[name] = worker, reason
        else:
            reason = prior[1]
        return reason or resource_capability.restriction((), args, {}, {})

    async def _reconcile_live(self, stamp, initial, confirmed, observations) -> None:
        targets = {}
        if self._streaming:
            for row in self._resources.snapshot():
                name = row["name"]
                if row["status"] != "loaded":
                    continue
                worker = observations[name][0]
                args = confirmed[name].get("args")
                # A passive reading can supply a display count even for automatic parallelism.
                slots = resource_capability.option(args, ("--parallel", "-np"))
                if not slots or slots != row["slots"] or args != initial[name].get("args"):
                    continue
                reason = await self._eligibility(name, worker, args)
                targets[name] = Target(worker, row["generation"], slots, reason)
        # Events may arrive during listener or environment verification.
        if not self._streaming or "" in self._resource_changes:
            targets.clear()
        for name in self._resource_changes:
            targets.pop(name, None)
        self.live.reconcile(targets, stamp)

    async def loaded_models(self) -> dict[str, tuple[int, int, float]] | None:
        """Read fresh residency for placement. None means preloading is still in progress."""
        async with asyncio.timeout(_SAMPLE_BUDGET), httpx.AsyncClient(
            base_url=self.url, timeout=2, trust_env=False, event_hooks={"request": [self._authorize]},
        ) as client:
            response = await client.get("/models")
            response.raise_for_status()
            payload = response.json()
            # Foreground document verification shares the admin event loop.
            workers = await asyncio.to_thread(loaded_workers, self.router, self.router_port, payload)
            if any(item["status"]["value"] == "loading" for item in payload["data"]):
                return None
            return workers

    async def _models(self, client: httpx.AsyncClient) -> dict[str, dict]:
        response = await client.get("/models")
        response.raise_for_status()
        return _model_statuses(response.json())

    async def _read_model(self, client: httpx.AsyncClient, name: str):
        try:
            read_from = time.time()
            response = await client.get("/metrics", params={"model": name, "autoload": "false"})
            read_until = time.time()
            stamp = resource_models.monotonic()
            response.raise_for_status()
            counts, rounding = _counts(response.text)
            return counts, rounding, read_from, read_until, stamp, response.text
        except (ValueError, httpx.HTTPError):
            return None

    async def _sample(self, client: httpx.AsyncClient, *, final: bool = False) -> None:
        from .analytics import SampleBatch, WorkerReading

        gaps, self.gaps = self.gaps, set()
        changes, self._resource_changes = self._resource_changes, set()
        workers = {}
        ports = {}
        statuses = {}
        confirmed = {}
        observations = {}
        healthy = True
        try:
            async with asyncio.timeout(_SAMPLE_BUDGET):
                before = await asyncio.to_thread(_listeners, self.router)
                if self.router_port not in before:
                    raise ValueError("llama router listener changed")
                statuses = await self._models(client)
                ports = _model_ports(statuses)
                names = [name for name, port in ports.items() if port in before and port != self.router_port]
                readings = await asyncio.gather(*(self._read_model(client, name) for name in names))
                # Check the mapping and ownership again. A router may evict and
                # reload the same canonical name on a different port mid-scrape.
                confirmed = await self._models(client) if names else statuses
                verified = _model_ports(confirmed) if names else ports
                after = await asyncio.to_thread(_listeners, self.router) if names else before
                if after.get(self.router_port) != before[self.router_port]:
                    raise ValueError("llama router listener changed")
                if before[self.router_port] != (self.router["pid"], self.router["createTime"]):
                    confirmed = {}  # Do not expose model metadata from a child on the router port.
                for name, reading in zip(names, readings, strict=True):
                    port = ports[name]
                    if reading is None or verified.get(name) != port or before[port] != after.get(port):
                        continue
                    pid, born_at = before[port]
                    generation = f"{self.run_id}:{pid}:{born_at}"
                    counts, rounding, read_from, read_until, stamp, text = reading
                    workers[name] = WorkerReading(generation, born_at, counts, rounding, read_from, read_until)
                    if (pid != self.router["pid"] and "" not in self._resource_changes
                            and name not in self._resource_changes):
                        observations[name] = ((port, pid, born_at), stamp, text)
                gaps.update(ports.keys() - workers.keys())
                for name, generation in self.previous.items():
                    if name not in workers or workers[name].generation != generation:
                        gaps.add(name)
                self.previous = {name: item.generation for name, item in workers.items()}
        except (OSError, ValueError, TimeoutError, httpx.HTTPError, psutil.Error):
            gaps.add("")
            healthy = False
        gaps.update(self.gaps)  # the event stream can report a lost worker during a scrape
        observed = bool(workers) or (healthy and not ports and not gaps)
        stamp = resource_models.monotonic()
        sample = SampleBatch(time.time(), workers, tuple(sorted(gaps)), healthy, final, observed)
        try:
            self.store.submit(sample)
        except (OSError, sqlite3.Error):
            self.gaps.update(gaps)
            self.gaps.add("")
            self.reopen = True
            _LOG.exception("Could not persist llama Token counters")
        # Parse optional gauges only after accounting. Never persist raw metrics or arguments.
        try:
            self._resources.update(sample, stamp, statuses, confirmed, observations, changes)
        except Exception:
            self._resources.clear()
        if not final and not self.reopen and not self.stopping.is_set():
            try:
                async with asyncio.timeout(1):
                    await self._reconcile_live(stamp, statuses, confirmed, observations)
            except Exception:
                # In particular, never launch more probes behind a stalled filesystem check.
                self._allow_live = False
                self.live.revoke()
