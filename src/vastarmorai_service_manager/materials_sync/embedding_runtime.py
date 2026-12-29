"""One private, restartable embedding router per managed profile, subordinate to chat."""

from __future__ import annotations

import asyncio
import http.client
import logging
import os
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import psutil
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.embedding_client import probe_embeddings, router_request
from vastarmorai_mcp_runtime.paths import checked_path

from .. import lifecycle_gate, processes, state
from ..analytics_sampler import loaded_workers
from ..supervisor_shutdown import remaining

if TYPE_CHECKING:
    from ..config import LauncherConfig
    from ..request_gate import Writes
    from ..supervisor import Supervisor
    from .activity import IdleGate
    from .embedding_model import Preset
    from .scheduler import Scheduler


@contextmanager
def private_router(config: LauncherConfig, preset: Preset, port: int, directory: Path,
                   device: str | None) -> Iterator[tuple[list[str], Path, Path]]:
    """Keep the key file and managed preset scoped to one router generation."""
    from .embedding_model import server_args

    generation = secrets.token_hex(8)
    cache = checked_path(directory / f"embedding-cache-{generation}")
    ini = checked_path(directory / "materials-embedding.ini")
    key = checked_path(directory / f"materials-embedding-{generation}.key")
    with ExitStack() as stack:
        cache.mkdir(mode=0o700)

        @stack.callback
        def remove_cache() -> None:
            with suppress(OSError):
                cache.rmdir()  # Preserve any unexpected files.

        with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="ascii") as stream:
            stack.callback(key.unlink, missing_ok=True)
            stream.write(secrets.token_hex(32))
        stack.callback(ini.unlink, missing_ok=True)
        argv = server_args(config, preset, port, ini, device)
        yield [*argv, "--api-key-file", str(key)], key, cache


def _status(port: int, path: str, *, browser: bool = False) -> int:
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)) as connection:
        headers = {"Origin": f"http://127.0.0.1:{port}"} if browser else {}
        connection.request("GET", path, headers=headers)
        with connection.getresponse() as response:
            return response.status


def _resident(child: processes.ManagedProcess, settings: EmbeddingSettings) -> tuple[int, int, float] | None:
    listing = router_request(settings, "GET", "/models")
    workers = loaded_workers(child.record, settings.port, listing, private=True)
    if workers.keys() - {settings.model}:
        raise RuntimeError("嵌入服务加载了其他模型")
    for item in listing["data"]:
        if item["id"] == settings.model:
            if item["status"].get("failed"):
                raise RuntimeError("嵌入模型加载失败")
            return workers.get(settings.model)
    raise RuntimeError("嵌入服务未识别指定预设")


def _wait_ready(child: processes.ManagedProcess, settings: EmbeddingSettings,
                stop: threading.Event, timeout: float) -> tuple[int, int, float]:
    deadline = time.monotonic() + timeout
    record = {key: child.record[key] for key in ("name", "pid", "createTime", "executablePath")}
    while not stop.is_set() and time.monotonic() < deadline:
        if child.process.poll() is not None:
            raise RuntimeError("嵌入服务提前退出")
        owner = processes.listener_ownership("127.0.0.1", settings.port, record, expected_pid=settings.pid)
        if owner == "foreign":
            raise RuntimeError("嵌入服务端口被占用")
        try:
            if owner == "owned" and _status(settings.port, "/health") == 200:
                worker = _resident(child, settings)
                if worker:
                    # llama.cpp strips the router key from native children. Their
                    # browser guard and loopback-only bind must both be active.
                    if (_status(settings.port, "/models") != 401
                            or _status(worker[0], "/health", browser=True) != 403):
                        raise RuntimeError("嵌入服务访问限制未生效")
                    return worker
        except (OSError, http.client.HTTPException):
            pass
        stop.wait(0.25)
    raise TimeoutError("嵌入服务启动超时")


class _HealthMonitor:
    """Watch the exact model generation, including while indexing is paused."""

    def __init__(self, child: processes.ManagedProcess, settings: EmbeddingSettings,
                 worker: tuple[int, int, float], gate: IdleGate,
                 background: Callable[[], None] | None = None, *, verified: Callable[[], None] | None = None):
        self.child = child
        self.settings = settings
        self.worker = worker
        self.gate = gate
        self.background = background
        self.verified = verified
        self._next = time.monotonic() + 5
        self._failures = 0

    def __call__(self) -> None:
        if self.background is not None:
            self.background()
        now = time.monotonic()
        if now < self._next:
            return
        self._next = now + 5
        try:
            if _resident(self.child, self.settings) != self.worker:
                raise RuntimeError("嵌入模型进程已更改")
            self._failures = 0
            if self.verified is not None:
                self.verified()
        except (OSError, http.client.HTTPException) as exc:
            # Saturated foreground traffic may delay a probe.
            self._failures = self._failures + 1 if self.gate.ready(1) else 0
            if self._failures >= 3:
                raise RuntimeError("嵌入服务连续三次健康检查失败") from exc


def _owner() -> object:
    # The async verification route can have several callers on the same thread.
    try:
        return asyncio.current_task() or threading.current_thread()
    except RuntimeError:  # Synchronous index worker.
        return threading.current_thread()


class EmbeddingRuntime:
    def __init__(self, enabled: bool, log: logging.Logger):
        self.log = log
        self.enabled = enabled
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()
        self._vision_lease: tuple[object, bool] | None = None
        self._knowledge_owner: object | None = None
        self._retiring = False
        self._knowledge = {}
        self._knowledge_waiting = 0.0
        self._indexed_revision = None
        self._image_retry = 0.0
        self._resource_limits: dict[str, int] = {}
        self._resource_generation = secrets.token_hex(6)
        self._placement("", "", 0, "")
        self._report("waiting" if enabled else "disabled", 0, 0, "等待资料服务启动" if enabled else "")

    def _placement(self, model: str, device: str, dimensions: int, reason: str, digest: str = "",
                   *, limits: dict[str, int] | None = None) -> None:
        with self._lock:
            if not digest:
                self._resource_limits = dict(limits or {})
                if limits is not None:
                    # The resource database can outlive a supervisor run.
                    self._resource_generation = secrets.token_hex(6)
            self._resource_at, self._resource_stamp = time.time(), time.monotonic()
            self._details = {"embeddingModel": model, "embeddingDevice": device,
                             "embeddingDimensions": dimensions, "embeddingReason": reason}
            self._digest = digest

    def _verified(self) -> None:
        # A long indexing batch or a deferred health check must not renew the observation.
        with self._lock:
            if self._digest and not self._retiring:
                self._resource_at, self._resource_stamp = time.time(), time.monotonic()

    def capacity_identity(self) -> list[str | int]:
        """Bind calibration to the probed worker, including projector and preset options."""
        with self._lock:
            if self._retiring or self._stop.is_set():
                return ["", "", 0, ""]
            return [self._details["embeddingDevice"], self._details["embeddingModel"],
                    self._details["embeddingDimensions"], self._digest]

    def _report(self, status: str, done: int, total: int, reason: str) -> None:
        with self._lock:
            self._index_pending = status not in ("disabled", "ready", "unavailable")
            self.status = status
            self.progress = {"done": done, "total": total, "reason": reason}

    def snapshot(self) -> dict:
        with self._lock:
            return {"hybridStatus": self.status, "indexProgress": dict(self.progress),
                    "_indexedRevision": self._indexed_revision,
                    "knowledgeIndex": dict(self._knowledge) or None, **self._details}

    def resource_model(self) -> dict | None:
        """Use the embedding worker's verified placement, without scraping its private router."""
        with self._lock:
            if not self.enabled or self._stop.is_set():
                return None
            name = self._details["embeddingModel"] or "Embedding"
            if self._retiring or time.monotonic() - self._resource_stamp > 15:
                status = "unavailable"
            elif self._digest:
                status = "loaded"
            elif self.status == "starting":
                status = "loading"
            else:
                status = "unavailable"
            return {"name": name, "at": self._resource_at, "statusAt": self._resource_at,
                    "status": status, "generation": self._resource_generation, **self._resource_limits}

    def _knowledge_progress(self, value: dict) -> None:
        with self._lock:
            self._knowledge = value

    def launch(self, manager: Supervisor) -> None:
        self._manager = manager

    def arguments(self) -> list[str]:
        return ["--materials-hybrid"] if self.enabled and not self._stop.is_set() else []

    def start(self, scheduler: Scheduler, writes: Writes) -> None:
        if not self.enabled or self._worker is not None:
            return
        self._scheduler = scheduler
        self._writes = writes
        self._worker = threading.Thread(target=self._run, name="materials-embeddings", daemon=True)
        self._worker.start()

    def _allowed(self) -> bool:
        writes = self._writes
        return (not self._stop.is_set() and self._scheduler.available
                and not (writes.draining or writes.closed)
                and not lifecycle_gate.maintenance_pending())

    def _business_idle(self, gate: IdleGate) -> bool:
        return (self._allowed() and not self._writes.materials_busy
                and gate.ready(self._scheduler.settings().get("idleSeconds", 30))
                and self._allowed() and not self._writes.materials_busy)

    def _parallelism(self, preset: Preset, limit: int | None = None) -> int:
        # Preserve a slot for foreground queries. A single-slot preset can
        # still make progress while idle. The supervisor supplies a snapshot.
        vision = getattr(self._scheduler, "vision", None)
        available = max(1, int(preset.options["parallel"]) - 1)
        if limit is not None:
            available = min(available, limit)
        if available <= 1:
            return max(0, available)
        select = getattr(vision, "embedding_width", None)
        if callable(select):
            # Calibration may admit 1 and 3 but not 2. Pass the real cap
            # before selecting a tier, never truncate the selected tier.
            width = select(available)
            return width if type(width) is int and 1 <= width <= available else 1
        width = getattr(vision, "embedding_parallelism", 1)
        return max(1, min(width, available)) if type(width) is int else 1

    def _overlap(self) -> bool:
        # Caller holds _lock. Only an already probed CPU embedding process
        # can co-exist with a calibrated background GPU wave.
        vision = getattr(getattr(self, "_scheduler", None), "vision", None)
        return (self._details["embeddingDevice"] == "CPU" and self._details["embeddingDimensions"] > 0
                and self.status in ("waiting", "building", "paused", "ready")
                and getattr(vision, "allow_embedding_overlap", False) is True)

    def _index_allowed(self) -> bool:
        return self._vision_lease is None or (self._vision_lease[1] and self._overlap())

    def _idle(self, gate: IdleGate) -> bool:
        if not self._business_idle(gate):
            return False
        # Signal the active vision stream before the first chunk of a new index.
        with self._lock:
            self._index_pending = True
            return self._index_allowed()

    def _indexed(self, revision: str) -> None:
        with self._lock:
            self._indexed_revision = revision

    def vision_allowed(self, *, reserve: bool = False, background: bool = False, revision: str | None = None) -> bool:
        with self._lock:
            if self._stop.is_set() or self._retiring:
                return False
            overlap = background and self._overlap()
            if (not overlap and background and revision is not None and self.status == "ready"
                    and self._indexed_revision != revision):
                return False
            if not overlap and (self._index_pending or self._knowledge_owner is not None):
                return False
            if reserve:
                if self._vision_lease is not None or not overlap and self._knowledge_waiting > time.monotonic():
                    return False
                self._vision_lease = (_owner(), background)
            return True

    def release_vision(self) -> None:
        with self._lock:
            if self._vision_lease is not None and self._vision_lease[0] is _owner():
                self._vision_lease = None

    def _await_vision_release(self) -> bool:
        # During a retry, a visual turn might have started while the previous
        # generation was unavailable. Loading and probing are never calibrated
        # to overlap. The "starting" state already blocks additional turns.
        while self._allowed():
            with self._lock:
                if self._vision_lease is None:
                    return True
            self._stop.wait(0.05)
        return False

    def _advance_knowledge(self, index, gate: IdleGate) -> None:
        if self.status != "ready" or not self._allowed() or not index.due() or not self._business_idle(gate):
            return
        with self._lock:
            if self._knowledge_owner is not None or self._retiring:
                return
            if not self._index_allowed():
                # Let an in-flight request finish. Reserve one turn between
                # consecutive vision requests, expiring it if activity resumes.
                self._knowledge_waiting = time.monotonic() + 0.75
                return
            self._knowledge_waiting = 0.0
            self._knowledge_owner = owner = _owner()

        def idle() -> bool:
            if not self._business_idle(gate):
                return False
            with self._lock:
                return self._knowledge_owner is owner and self._index_allowed()

        try:
            index.advance(idle)
        except Exception:
            # An interrupted transport may still have a live accelerator
            # request. Fence the managed generation before yielding its lease.
            if self._worker is threading.current_thread():
                with self._lock:
                    self._retiring = True
            raise
        finally:
            with self._lock:
                if self._knowledge_owner is owner:
                    self._knowledge_owner = None

    def command(self, payload: dict) -> processes.ManagedProcess | None:
        """Serialize all child ownership changes on the supervisor command queue."""
        manager = self._manager
        if not payload:
            manager.release_child("embedding")
            manager.persist(force=True)
            return None
        if not self._allowed():
            return None
        child = manager.spawn("embedding", payload["argv"], manager.config.executable.parent,
                              embedding_cache=payload["cache"])
        child.record["port"] = payload["port"]
        manager.persist(force=True)
        return child

    def _run(self) -> None:
        from .activity import IdleGate

        gate = IdleGate(self._manager)
        delay = 2
        try:
            while not self._stop.is_set():
                started = time.monotonic()
                try:
                    if not self._allowed():
                        self._stop.wait(0.5)
                        continue
                    self._generation(gate)
                except Exception as exc:
                    if self._stop.is_set():
                        return
                    if time.monotonic() - started >= 120:
                        delay = 2
                    if isinstance(exc, FileNotFoundError):
                        reason = "缺少嵌入预设、目录或模型文件"
                    elif isinstance(exc, ValueError):
                        reason = "嵌入预设、模型或探测结果无效"
                    elif isinstance(exc, TimeoutError) or isinstance(exc.__cause__, TimeoutError):
                        reason = "嵌入服务超时"
                    else:
                        reason = "嵌入服务不可用"
                    self.log.warning("使用常规检索，%s，%s 秒后重试：%s", reason, delay, exc)
                    self._placement(self._details["embeddingModel"], "", 0, reason)
                    self._report("unavailable", self.progress["done"], self.progress["total"],
                                 f"{reason}，稍后自动重试")
                    self._stop.wait(delay)
                    delay = min(120, delay * 2)
        finally:
            gate.close()

    def _device(self, preset: Preset) -> tuple[str | None, str]:
        from .embedding_model import choose_device

        config = self._manager.config
        if config.raw["embeddingServer"]["device"] == "cpu":
            return None, "已指定 CPU"
        self._report("starting", 0, 0, "等待主模型加载")
        deadline = time.monotonic() + config.raw["startup"]["llamaReadyTimeoutSeconds"]
        try:
            while self._allowed() and time.monotonic() < deadline:
                workers = asyncio.run(self._manager.sampler.loaded_models())
                if workers is None:
                    self._stop.wait(0.5)
                    continue
                if not workers:
                    break
                self._report("starting", 0, 0, "正在评估剩余显存")
                device = choose_device(config, preset, self._stop.is_set)
                if not device:
                    return None, "无法确认有足够的可用显存，改用 CPU"
                if self._allowed() and asyncio.run(self._manager.sampler.loaded_models()) == workers:
                    return device, ""
                break
        except (OSError, ValueError, RuntimeError, psutil.Error, httpx.HTTPError) as exc:
            self.log.warning("无法确认主模型或显存状态，改用 CPU (%s)", type(exc).__name__)
        return None, "无法确认主模型已稳定加载，改用 CPU"

    def _generation(self, gate: IdleGate) -> None:
        from .embedding_model import fingerprint, read_preset
        from .knowledge_embeddings import ImageInferenceFailed

        config = self._manager.config
        self._report("starting", 0, 0, "正在校验嵌入预设和模型文件")
        preset = read_preset(config)
        self._placement(preset.name, "", 0, "")
        digest = fingerprint(config, preset, self._stop.is_set, True)
        device, reason = self._device(preset)
        if device:
            try:
                self._serve(gate, preset, digest, device, reason)
                return
            except ImageInferenceFailed:
                # A busy image decoding pass is not a GPU placement failure.
                raise
            except Exception as exc:
                if self._stop.is_set():
                    return
                self.log.warning("嵌入服务在 %s 上运行失败，已回收，改用 CPU：%s", device, exc)
                reason = "GPU 加载、探测或运行失败，改用 CPU"
                # A previously resident worker can fail long after its files were read.
                preset = read_preset(config)
                digest = fingerprint(config, preset, self._stop.is_set, True)
        self._serve(gate, preset, digest, None, reason)

    def _serve(self, gate: IdleGate, preset: Preset, digest: str | tuple[str, str],
               device: str | None, reason: str) -> None:
        from ..supervisor import reserve_listener
        from .embeddings import run_index
        from . import pixel_access
        from .knowledge_embeddings import ImageInferenceFailed, KnowledgeIndex

        if not self._allowed():
            return
        manager = self._manager
        config = manager.config
        options = config.raw["embeddingServer"]
        full, text = (digest, None) if isinstance(digest, str) else digest
        limits = {field: int(preset.options[key]) for field, key in
                  (("slots", "parallel"), ("context", "ctx-size")) if key in preset.options}
        self._placement(preset.name, device or "CPU", 0, reason, limits=limits)
        self._report("starting", 0, 0, "正在加载嵌入模型")
        if not self._await_vision_release():
            return
        descriptor = manager.directory / "materials-embedding.json"
        with reserve_listener("127.0.0.1", 0, "嵌入服务") as sock:
            port = sock.getsockname()[1]
        with private_router(config, preset, port, manager.directory, device) as (argv, key, cache):
            child = None
            try:
                child = manager.admin_command("_embedding", "", {"argv": argv, "port": port, "cache": cache})
                if child is None:
                    return
                settings = EmbeddingSettings(
                    port, full, child.record["pid"], child.record["createTime"], preset.name, str(key),
                    text_digest=text,
                    query_template=options["queryTemplate"], document_template=options["documentTemplate"],
                    min_similarity=options["minSimilarity"],
                    input_bytes=min(options["inputBytes"], preset.input_bytes_limit),
                )
                self.log.debug("materials-index loading monotonic_ns=%d pid=%d", time.monotonic_ns(), settings.pid)
                worker = _wait_ready(child, settings, self._stop, config.raw["startup"]["llamaReadyTimeoutSeconds"])
                settings = probe_embeddings(settings)
                if _resident(child, settings) != worker:
                    raise RuntimeError("探测期间嵌入模型进程已更改")
                if self._stop.is_set():
                    return
                self.log.debug("materials-index loaded monotonic_ns=%d pid=%d", time.monotonic_ns(), settings.pid)
                self._placement(preset.name, device or "CPU", settings.dimensions, reason, full)
                state.write_json(descriptor, {k: v for k, v in asdict(settings).items() if v is not None})

                def cancelled() -> bool:
                    return self._stop.is_set() or child.process.poll() is not None

                def parallelism(limit: int | None = None) -> int:
                    return self._parallelism(preset, limit)

                knowledge = KnowledgeIndex(self._scheduler.repository, settings, self._writes, cancelled,
                                           self._knowledge_progress, image_retry=self._image_retry,
                                           permits=lambda revision: pixel_access.current(self._scheduler, revision),
                                           parallelism=parallelism, log=self.log)
                monitor = _HealthMonitor(child, settings, worker, gate, lambda: self._advance_knowledge(knowledge, gate),
                                         verified=self._verified)
                run_index(self._scheduler.repository.path, settings, cancelled, self._writes,
                          self._report, lambda: self._idle(gate), log=self.log,
                          monitor=monitor, parallelism=parallelism, indexed_revision=self._indexed)
                if not self._stop.is_set():
                    raise RuntimeError("嵌入服务已退出")
            except ImageInferenceFailed:
                self._image_retry = time.monotonic() + 120
                raise
            finally:
                # Revoke before retiring even after a timeout or a partial spawn.
                with self._lock:
                    self._retiring = True
                try:
                    if descriptor.exists():
                        state.write_json(descriptor, {})
                finally:
                    if child is not None:
                        self._report("unavailable", self.progress["done"], self.progress["total"],
                                     "正在回收嵌入进程")
                    self._retire(child)
                    with self._lock:
                        self._digest = ""
                        self._resource_limits = {}
                        self._retiring = False

    def _retire(self, child: processes.ManagedProcess | None) -> None:
        # Maintenance may temporarily reject commands. Keep this generation
        # fenced until retirement succeeds or shutdown assumes ownership.
        warned = False
        while not self._stop.is_set():
            try:
                self._manager.admin_command("_embedding", "", {})
                if child is not None:
                    self.log.debug("materials-index retired monotonic_ns=%d pid=%d",
                                   time.monotonic_ns(), child.record["pid"])
                return
            except Exception as exc:
                if not warned:
                    warned = True
                    self.log.warning("嵌入进程仍待回收：%s", exc)
                    self._report("unavailable", 0, 0, "等候确认嵌入进程已停止")
                self._stop.wait(2)

    def begin_stop(self) -> None:
        self._stop.set()

    def stop(self, deadline: float | None = None) -> None:
        self.begin_stop()
        if self._worker:
            self._worker.join(timeout=remaining(deadline, 15))
            if self._worker.is_alive():
                raise RuntimeError("资料索引线程未停止")
            self._placement("", "", 0, "嵌入服务已停止")
            self._report("unavailable", 0, 0, "嵌入服务已停止")
