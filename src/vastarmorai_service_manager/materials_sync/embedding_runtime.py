"""One private, restartable embedding router per managed profile, subordinate to chat."""

from __future__ import annotations

import asyncio
import hashlib
import http.client
import json
import logging
import os
import secrets
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import psutil
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.embedding_client import observe_cancelled, probe_embeddings, request_slots, router_request
from vastarmorai_mcp_runtime.paths import checked_path

from .. import lifecycle_gate, model_cpu, processes, state
from ..analytics_sampler import loaded_workers
from ..resource_slots import index_slots
from ..supervisor_shutdown import remaining
from .embedding_capacity import EmbeddingCapacity
from .joint_capacity import JointCapacity

if TYPE_CHECKING:
    from ..config import LauncherConfig
    from ..request_gate import Writes
    from ..supervisor import Supervisor
    from .activity import IdleGate
    from .embedding_model import Preset
    from .embedding_placement import Placement
    from .scheduler import Scheduler


_HEALTH_INTERVAL = 5


@contextmanager
def private_router(config: LauncherConfig, preset: Preset, port: int, directory: Path,
                   device: Placement | None) -> Iterator[tuple[list[str], Path, Path]]:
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


def _check_slots(child: processes.ManagedProcess, settings: EmbeddingSettings,
                 worker: tuple[int, int, float]) -> None:
    """Bracket two complete, private post-warmup observations with worker identity checks."""
    if _resident(child, settings) != worker:
        raise RuntimeError("探测期间嵌入模型进程已更改")
    for _ in range(2):
        rows = index_slots(request_slots(settings, timeout=1))
        if (len(rows) != settings.parallel or rows.keys() != set(range(len(rows)))
                or any(row["is_processing"] for row in rows.values())):
            raise ValueError("预热后未确认嵌入模型的完整空闲槽位")
        if _resident(child, settings) != worker:
            raise RuntimeError("核对槽位期间嵌入模型进程已更改")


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


class _MainChanged(RuntimeError):
    """A previous allocation no longer describes the resident chat process."""


class _HealthMonitor:
    """Watch the exact model generation, including while indexing is paused."""

    def __init__(self, child: processes.ManagedProcess, settings: EmbeddingSettings,
                 worker: tuple[int, int, float], gate: IdleGate,
                 *, verified: Callable[[], None] | None = None):
        self.child = child
        self.settings = settings
        self.worker = worker
        self.gate = gate
        self.failure: Exception | None = None
        self.verified = verified
        self._next = time.monotonic() + _HEALTH_INTERVAL
        self._failures = 0

    @contextmanager
    def watch(self, stop: threading.Event) -> Iterator[None]:
        # Indexing can take many minutes. Health checks own a separate IdleGate
        # because the gate's event loop must stay on a single thread.
        done = threading.Event()

        def run() -> None:
            try:
                while not done.wait(max(0, self._next - time.monotonic())) and not stop.is_set():
                    self()
            except Exception as exc:
                self.failure = exc
            finally:
                self.gate.close()

        thread = threading.Thread(target=run, name="embedding-health", daemon=True)
        thread.start()
        try:
            yield
        except CancelledError:
            if self.failure is None:
                raise
        finally:
            done.set()
            thread.join()
        if self.failure is not None:
            raise self.failure

    def __call__(self) -> None:
        now = time.monotonic()
        if now < self._next:
            return
        self._next = now + _HEALTH_INTERVAL
        try:
            if _resident(self.child, self.settings) != self.worker:
                raise RuntimeError("嵌入模型进程已更改")
            if self.verified is not None:
                self.verified()
            self._failures = 0
        except (OSError, http.client.HTTPException, httpx.TimeoutException) as exc:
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
        self.joint = JointCapacity()
        self._vision_lease: object | None = None
        self._vision_revision: str | None = None
        self._batch_revision: str | None = None
        self._capacity: EmbeddingCapacity | None = None
        self._knowledge_owner: object | None = None
        self._retiring = False
        self._knowledge = {}
        self._knowledge_waiting = self._vision_waiting = 0.0
        self._defer_batch = False
        self._indexed_revision = None
        self._image_retry = 0.0
        self._target: tuple[EmbeddingSettings, tuple[int, int, float]] | None = None
        self._main_workers: dict[str, tuple[int, int, float]] = {}
        self._resource_limits: dict[str, int] = {}
        self._resource_generation = secrets.token_hex(6)
        self._placement("", "", 0, "")
        self._report("waiting" if enabled else "disabled", 0, 0, "等待资料服务启动" if enabled else "")

    def _placement(self, model: str, device: str, dimensions: int, reason: str, digest: str = "",
                   *, limits: dict[str, int] | None = None) -> None:
        with self._lock:
            if not digest:
                self._target = None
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
            self.status = status
            self.progress = {"done": done, "total": total, "reason": reason}

    def snapshot(self) -> dict:
        with self._lock:
            snapshot = {"hybridStatus": self.status, "indexProgress": dict(self.progress),
                        "_indexedRevision": self._indexed_revision,
                        "knowledgeIndex": dict(self._knowledge) or None, **self._details}
            capacity = self._capacity
        if self.enabled:
            snapshot["jointProgress"] = self.joint.snapshot()
        if capacity:
            snapshot["embeddingProgress"] = capacity.snapshot()
        return snapshot

    def resource_target(self) -> tuple[str, EmbeddingSettings, tuple[int, int, float]] | None:
        """Private sampler input. Never include the router capability in the public snapshot."""
        with self._lock:
            if (not self._target or not self._digest or self._retiring or self._stop.is_set()
                    or time.monotonic() - self._resource_stamp > 15):
                return None
            return self._resource_generation, *self._target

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
        idle = (self._allowed() and not self._writes.materials_busy
                and gate.ready(self._scheduler.settings().get("idleSeconds", 30))
                and self._allowed() and not self._writes.materials_busy)
        if not idle:
            self.joint.withdraw("embedding")
        return idle

    def _pin_batch(self, revision: str | None) -> None:
        with self._lock:
            self._batch_revision = revision
            self._defer_batch = bool(revision and self._vision_waiting > time.monotonic())
            self.joint.pin("embedding", revision)

    def _index_turn(self) -> bool:
        # Preparation and checking for an idle model need no compute credit.
        # The two capacity controllers make the actual reservation atomically.
        if self._retiring or self._defer_batch or self.joint.blocked():
            return False
        if self._vision_lease is None:
            return True
        if self._vision_revision and (not self._batch_revision or self._batch_revision == self._vision_revision):
            return True
        self._knowledge_waiting = time.monotonic() + 0.75
        return False

    def _idle(self, gate: IdleGate) -> bool:
        if not self._business_idle(gate):
            return False
        with self._lock:
            return self._index_turn()

    def _indexed(self, revision: str) -> None:
        with self._lock:
            self._indexed_revision = revision

    def vision_allowed(self, *, reserve: bool = False, background: bool = False, revision: str | None = None) -> bool:
        with self._lock:
            if (self._stop.is_set() or self._retiring or self.joint.blocked() or self.status == "starting"
                    or self.status == "waiting" and not self._digest):
                return False
            if background and revision is not None:
                if self.status == "ready" and self._indexed_revision != revision:
                    return False
                if self._vision_revision and self._vision_revision != revision:
                    return False
            if reserve:
                shared = revision if background else None
                if self._vision_lease is not None or self._knowledge_waiting > time.monotonic():
                    return False
                if ((self._knowledge_owner is not None and not shared)
                        or self._batch_revision and self._batch_revision != shared):
                    # Give a waiting exclusive model probe a gap even if the
                    # index can immediately start its next batch.
                    self._vision_waiting = time.monotonic() + 1.25
                    return False
                self._vision_waiting = 0.0
                self._vision_lease = _owner()
                self._vision_revision = shared
                self.joint.pin("vision", shared)
            return True

    def release_vision(self) -> None:
        with self._lock:
            if self._vision_lease is _owner():
                self._vision_lease = None
                self._vision_revision = None
                self.joint.pin("vision", None)

    def _await_vision_release(self, *, retiring=False) -> bool:
        # During a retry, a visual turn might have started while the previous
        # generation was unavailable. Loading and probing are never calibrated
        # to overlap. The "starting" state already blocks additional turns.
        while self._allowed():
            with self._lock:
                if self._vision_lease is None and (retiring or not self.joint.blocked()):
                    return True
            self._stop.wait(0.05)
        return False

    def _advance_knowledge(self, index, gate: IdleGate, revision: str | None = None) -> bool:
        if self.status not in ("ready", "building", "paused") or not self._allowed():
            return False
        if not index.due():
            if self.status == "ready":
                self.joint.withdraw("embedding")
                gate.pause()
            return False
        if not self._business_idle(gate):
            return False
        with self._lock:
            if self._knowledge_owner is not None or not self._index_turn():
                return False
            self._knowledge_waiting = 0.0
            self._knowledge_owner = owner = _owner()

        def idle() -> bool:
            if not self._business_idle(gate):
                return False
            with self._lock:
                return self._knowledge_owner is owner and self._index_turn()

        try:
            return index.advance(idle, batch_revision=self._pin_batch, expected_revision=revision)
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
        # The supervisor queue can delay the launch well beyond the fit probe.
        payload["before_spawn"]()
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

    def _device(self, preset: Preset, previous: Placement | None = None) -> tuple[Placement | None, str]:
        from .embedding_placement import choose_device

        config = self._manager.config
        if config.raw["embeddingServer"]["device"] == "cpu":
            return None, "已指定 CPU"
        if not self._manager._allow_live:
            return None, "无法确认主模型启动时的隐式配置，改用 CPU"
        self._report("starting", 0, 0, "等待主模型加载")
        deadline = time.monotonic() + config.raw["startup"]["llamaReadyTimeoutSeconds"]
        try:
            while self._allowed() and time.monotonic() < deadline:
                workers = asyncio.run(self._manager.sampler.loaded_models())
                if workers is None:
                    self._stop.wait(0.5)
                    continue
                if not workers or previous and workers != self._main_workers:
                    break
                self._report("starting", 0, 0, "正在评估剩余显存")
                device = choose_device(
                    config, preset, lambda: not self._allowed(), main_preset=self._manager.directory / "models.ini",
                    workers=workers, previous=previous,
                )
                if not device:
                    return None, "无法确认有足够的可用显存，改用 CPU"
                if self._allowed() and asyncio.run(self._manager.sampler.loaded_models()) == workers:
                    self._main_workers = workers
                    return device, "" if previous is None else "显存余量不足，已减少 GPU 负载"
                break
        except ValueError as exc:
            self.log.warning("嵌入设备估算失败，改用 CPU：%s", exc)
            return None, f"显存估算失败，改用 CPU（{str(exc)[:160]}）"
        except (OSError, RuntimeError, psutil.Error, httpx.HTTPError, subprocess.SubprocessError) as exc:
            self.log.warning("无法确认主模型或显存状态，改用 CPU (%s)", type(exc).__name__)
            return None, f"主模型或显存探测失败，改用 CPU（{type(exc).__name__}）"
        return None, "无法确认主模型已稳定加载，改用 CPU"

    def _generation(self, gate: IdleGate) -> None:
        from .embedding_model import WeightsChanged, fingerprint, read_preset
        from .embedding_placement import LowMargin
        from .knowledge_embeddings import ImageInferenceFailed

        config = self._manager.config
        self._report("starting", 0, 0, "正在校验嵌入预设和模型文件")
        preset = read_preset(config)
        self._placement(preset.name, "", 0, "")
        verify_files = preset.watch_files()
        digest = fingerprint(config, preset, self._stop.is_set, True)
        device, reason = self._device(preset)
        for attempt in range(2):
            if device is None or not self._allowed():
                break
            try:
                verify_files()
                self._serve(gate, preset, digest, device, reason, verify_files)
                return
            except (ImageInferenceFailed, WeightsChanged):
                # Neither a changed file nor an image decoding failure is a GPU fault.
                raise
            except Exception as exc:
                if not self._allowed():
                    return
                self.log.warning("嵌入服务在 %s 上运行失败，已回收：%s", device.label, exc)
                if isinstance(exc, LowMargin) and not attempt:
                    verify_files()
                    device, reason = self._device(preset, previous=device)
                    continue
                reason = ("显存余量不足" if isinstance(exc, LowMargin) else
                          "主模型进程已更改" if isinstance(exc, _MainChanged) else
                          f"GPU 加载、探测或运行失败（{type(exc).__name__}）") + "，改用 CPU"
                # The files may have changed since the original worker was loaded.
                preset = read_preset(config)
                verify_files = preset.watch_files()
                digest = fingerprint(config, preset, self._stop.is_set, True)
                break
        verify_files()
        self._serve(gate, preset, digest, None, reason, verify_files)

    def _serve(self, gate: IdleGate, preset: Preset, digest: str | tuple[str, str],
               device: Placement | None, reason: str, verify_files: Callable[[], None]) -> None:
        from ..resource_capability import allow_at_launch
        from ..supervisor import reserve_listener
        from .activity import IdleGate
        from .embedding_placement import check_launch
        from .embeddings import run_index
        from . import pixel_access
        from .knowledge_embeddings import ImageInferenceFailed, ImageServiceFailed, KnowledgeIndex

        if not self._allowed():
            return
        manager = self._manager
        config = manager.config
        label = device.label if device else "CPU"
        limits = {field: int(preset.options[key]) for field, key in
                  (("slots", "parallel"), ("context", "ctx-size")) if key in preset.options}
        self._placement(preset.name, label, 0, reason, limits=limits)
        self._report("starting", 0, 0, "正在加载嵌入模型")
        if not self._await_vision_release():
            return

        def check_main() -> None:
            if device and asyncio.run(manager.sampler.loaded_models()) != self._main_workers:
                raise _MainChanged("主模型进程已更改")

        def before_spawn() -> None:
            check_main()
            verify_files()
            if device:
                check_launch(device)

        def check_loaded(stage: str) -> None:
            if not self._allowed():
                raise CancelledError
            verify_files()
            if device:
                # The worker's allocations are already reflected in free VRAM.
                device.check_margin(stage)
            if not self._allowed():
                raise CancelledError

        def before_warmup() -> None:
            # Defer a new workload while a foreground request is active. The
            # configured idle delay is for indexing, not initial availability.
            while self._allowed():
                idle = not self._writes.materials_busy and gate.ready(0)
                check_main()
                # A foreground request can arrive during the router round trip.
                if idle and (not device or gate.ready(0)):
                    check_loaded("预热前")
                    if not self._writes.materials_busy:
                        return
                self._stop.wait(0.25)
            raise CancelledError

        descriptor = manager.directory / "materials-embedding.json"
        with reserve_listener("127.0.0.1", 0, "嵌入服务") as sock:
            port = sock.getsockname()[1]
        with private_router(config, preset, port, manager.directory, device) as (argv, key, cache):
            child = None
            revoked = False
            try:
                observe = allow_at_launch(os.environ)
                child = manager.admin_command("_embedding", "", {
                    "argv": argv, "port": port, "cache": cache, "before_spawn": before_spawn,
                })
                if child is None:
                    return
                settings = preset.settings(port, digest, child.record["pid"], child.record["createTime"], key)
                self.log.debug("materials-index loading monotonic_ns=%d pid=%d", time.monotonic_ns(), settings.pid)
                worker = _wait_ready(child, settings, self._stop, config.raw["startup"]["llamaReadyTimeoutSeconds"])
                with observe_cancelled(lambda: not self._allowed()):
                    check_main()
                    check_loaded("加载后")
                    settings = probe_embeddings(settings, warmup=True, before_warmup=before_warmup)
                    check_main()
                    check_loaded("预热后")
                    _check_slots(child, settings, worker)
                    verify_files()
                    if not self._allowed():
                        raise CancelledError
                self.log.debug("materials-index loaded monotonic_ns=%d pid=%d", time.monotonic_ns(), settings.pid)
                # Calibration also depends on execution policy. Vector identity does not.
                execution = [settings.digest, preset.options, preset.profile,
                             [device.ini_options(), device.pci, device.totals, device.targets, device.fingerprint]
                             if device else None]
                if cpu := model_cpu.binding(manager):
                    execution.append(cpu)
                binding = hashlib.sha256(json.dumps(execution, sort_keys=True).encode()).hexdigest()
                settings = replace(settings, worker_port=worker[0], worker_pid=worker[1], worker_started=worker[2])
                capacity = EmbeddingCapacity(config.path, binding, device, preset, settings, worker, gate,
                                             self.log, joint=self.joint, cpus=model_cpu.assigned(manager, "embedding"))
                self.log.debug("materials-embedding-capacity pid=%d binding=%s", settings.pid, binding)
                self._placement(preset.name, label, settings.dimensions, reason, binding)
                state.write_json(descriptor, {k: v for k, v in asdict(settings).items() if v is not None})

                with self._lock:
                    self._target = (settings, worker) if observe else None

                def verify() -> None:
                    capacity.verify()
                    check_main()
                    self._verified()

                health = _HealthMonitor(child, settings, worker, IdleGate(manager), verified=verify)

                def cancelled() -> bool:
                    return self._stop.is_set() or health.failure is not None or child.process.poll() is not None

                knowledge = KnowledgeIndex(self._scheduler.repository, settings, self._writes, cancelled,
                                           self._knowledge_progress, image_retry=self._image_retry,
                                           permits=lambda revision: pixel_access.current(self._scheduler, revision),
                                           parallelism=capacity, log=self.log)
                with capacity.watch(), health.watch(self._stop):
                    with self._lock:
                        self._capacity = capacity
                    try:
                        run_index(self._scheduler.repository.path, settings, cancelled, self._writes,
                                  self._report, lambda: self._idle(gate), log=self.log,
                                  monitor=lambda revision: self._advance_knowledge(knowledge, gate, revision),
                                  readers_ready=gate.readers_ready,
                                  parallelism=capacity, indexed_revision=self._indexed,
                                  batch_revision=self._pin_batch)
                    finally:
                        # Fence consumers before waiting for a pending health probe.
                        self._revoke(descriptor)
                        revoked = True
                if not self._stop.is_set():
                    raise RuntimeError("嵌入服务已退出")
            except CancelledError:
                if self._allowed():
                    raise
            except (ImageInferenceFailed, ImageServiceFailed) as exc:
                # A failed GPU transport may be retried on CPU immediately. A
                # saturated worker or an already CPU-only failure must cool down.
                if device is None or isinstance(exc, ImageInferenceFailed):
                    self._image_retry = time.monotonic() + 120
                raise
            finally:
                # Revoke before retiring even after a timeout or a partial spawn.
                try:
                    if not revoked:
                        self._revoke(descriptor)
                finally:
                    if child is not None:
                        self._report("unavailable", self.progress["done"], self.progress["total"],
                                     "正在回收嵌入进程")
                    self._await_vision_release(retiring=True)
                    self._retire(child)
                    with self._lock:
                        self._digest = ""
                        self._resource_limits = {}
                        self._retiring = False

    def _revoke(self, descriptor: Path) -> None:
        with self._lock:
            self._retiring = True
            self._target = None
            self._capacity = None
            self._batch_revision = None
            self.joint.pin("embedding", None)
            self.joint.clear("embedding")
        if descriptor.exists():
            state.write_json(descriptor, {})

    def _retire(self, child: processes.ManagedProcess | None) -> None:
        # Maintenance may temporarily reject commands. Keep this generation
        # fenced until retirement succeeds or shutdown assumes ownership.
        warned = False
        while not self._stop.is_set():
            try:
                self._manager.admin_command("_embedding", "", {})
                self.joint.retired("embedding")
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
        self.joint.withdraw("embedding")

    def stop(self, deadline: float | None = None) -> None:
        self.begin_stop()
        if self._worker:
            self._worker.join(timeout=remaining(deadline, 15))
            if self._worker.is_alive():
                raise RuntimeError("资料索引线程未停止")
            self._placement("", "", 0, "嵌入服务已停止")
            self._report("unavailable", 0, 0, "嵌入服务已停止")
