"""Low-priority vision queue. Only the review publisher can make text searchable."""

from __future__ import annotations

import asyncio
from concurrent.futures import CancelledError
from contextlib import contextmanager
from hashlib import sha256
import threading
import time
from typing import TYPE_CHECKING

from .. import lifecycle_gate
from . import vision_model as model
from .activity import ActivityProbe
from .catalog import StaleRevision

if TYPE_CHECKING:
    from ..request_gate import Writes
    from ..supervisor import Supervisor
    from .scheduler import Scheduler


class _Pause(Exception):
    """Do not mark a preempted original as processed."""


class _Unreleased(Exception):
    """No further automatic inference is safe during this run."""


class VisionRuntime:
    def __init__(self, manager: Supervisor, scheduler: Scheduler):
        self.manager = manager
        self.scheduler = scheduler
        self.repository = scheduler.repository
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()
        self._status = "waiting"
        self._progress = dict(done=0, total=0, reason="等待资料服务启动", cancelled=0,
                              releaseMs=0, unreleased=0, resumed=0)
        self._resume = False
        self._batch = 0
        self._review_task: str | None = None
        self._review_revision = ""
        self._retry_delay = 0
        self._retry_at = 0.0

    def start(self, writes: Writes) -> None:
        if self._worker is not None or self._stop.is_set():
            return
        self.writes = writes
        self._worker = threading.Thread(target=self._run, name="materials-vision", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop.set()
        if self._worker:
            from . import reviews

            if self._worker.is_alive():
                self._worker.join(timeout=15)
                if self._worker.is_alive():
                    raise RuntimeError("资料视觉识别线程未停止")
            reviews.flush(self.repository)
            self._worker = None
        self.repository.vision_model = ""

    def snapshot(self) -> dict:
        with self._lock:
            return {"visionStatus": self._status, "visionProgress": dict(self._progress)}

    def _report(self, status: str, reason: str = "", **updates) -> None:
        with self._lock:
            self._status = status
            self._progress.update(reason=reason, **updates)

    def _trace(self, event: str) -> None:
        self.scheduler.log.debug("materials-vision %s monotonic_ns=%d", event, time.monotonic_ns())

    def _allowed(self) -> bool:
        writes = self.writes
        return (not self._stop.is_set() and self.scheduler.available
                and not (writes.draining or writes.closed or writes.materials_busy)
                and self.scheduler.embedding.vision_allowed()
                and not lifecycle_gate.maintenance_pending())

    @contextmanager
    def _reserve(self):
        # A drain waits for stream cancellation and the short private cache
        # transaction. The update slot stays free so a switch can preempt us.
        with self.writes.condition:
            if not self._allowed() or not self.scheduler.embedding.vision_allowed(reserve=True):
                raise _Pause
            self.writes.active += 1
        try:
            yield
        finally:
            self.scheduler.embedding.release_vision()
            with self.writes.condition:
                self.writes.active -= 1
                self.writes.condition.notify_all()

    async def _stream(self, probe: ActivityProbe, client, image: str, slot: int, revision: str) -> str:
        if self._resume:
            self._resume = False
            self._report("processing", resumed=self._progress["resumed"] + 1)
        else:
            self._report("processing")
        self._trace("dispatch")
        task = asyncio.create_task(model.transcribe(client, image, slot))
        try:
            async with asyncio.timeout(60):
                check_version = time.monotonic() + 0.25
                while not task.done():
                    done, _ = await asyncio.wait([task], timeout=0.05)
                    if done:
                        break
                    if not self._allowed() or not await probe.ready(0):
                        raise _Pause
                    # A fast switch may start and finish between activity probes.
                    if time.monotonic() >= check_version:
                        if self.repository.head().revision != revision:
                            raise _Pause
                        check_version = time.monotonic() + 0.25
                text = task.result()
        except BaseException as failure:
            started = time.monotonic_ns()
            self._trace("cancel")
            self._report("paused", "等待推理槽释放", cancelled=self._progress["cancelled"] + 1)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            try:
                await model.released(client, slot)
            except Exception as exc:
                self._trace("unreleased")
                self._report("unavailable", "未能确认视觉推理槽释放，已停止自动识别", unreleased=1)
                raise _Unreleased from exc
            self._trace("released")
            self._resume = True
            self._report("paused", "等待恢复识别", releaseMs=round((time.monotonic_ns() - started) / 1e6, 2))
            if isinstance(failure, TimeoutError):
                # The model accepted this input but did not finish it within
                # its budget. Keep it for review and let the queue advance.
                raise model.InvalidImage from failure
            raise
        self._trace("complete")
        return text

    async def _infer(self, probe: ActivityProbe, item: dict) -> str:
        if sha256(item["data"]).hexdigest() != item["sha256"]:
            raise ValueError("原件摘要不一致")
        image = model.raster(item["data"])
        sampler = self.manager.sampler
        worker = await model.resident(sampler)
        if not worker:
            raise RuntimeError("SmartXH 未就绪")
        async with model.connection(sampler) as client:
            states = await model.slots(client)
            if (any(states.values()) or not await probe.ready(0) or not self._allowed()
                    or self.repository.head().revision != item["revision"]):
                raise _Pause
            # Explicitly use a free slot so cancellation can verify that slot.
            text = await self._stream(probe, client, image, max(states), item["revision"])
        if await model.resident(sampler) != worker:
            raise _Pause
        return text

    def _review_busy(self, revision: str) -> bool:
        """A task ID acknowledges admission. Only the stored outcome confirms publication."""
        if self._review_task is not None:
            task = self.repository.report(self._review_task)
            status = task["status"] if task else "missing"
            if status == "running":
                self._report("waiting", "等待自动核准任务完成")
                return True
            self._review_task = None
            if status == "success":
                self._retry_delay = 0
            elif revision == self._review_revision:
                # A retry must re-select eligible candidates. A manual rejection
                # may have changed the private queue without changing revision.
                self._retry_delay = min(300, max(5, self._retry_delay * 2))
                self._retry_at = time.monotonic() + self._retry_delay
                self.scheduler.log.warning("自动核准未完成 (%s)，%d 秒后重新核验", status, self._retry_delay)
        if revision != self._review_revision:
            self._retry_delay = 0
        if self._retry_delay and time.monotonic() < self._retry_at:
            self._report("waiting", "自动核准未完成，稍后重新核验")
            return True
        return False

    async def _step(self, probe: ActivityProbe) -> bool:
        """Return false only if neither the image queue nor the review publisher needs another check."""
        from . import reviews

        repository = self.repository
        with self._reserve():
            item = reviews.next_image(repository, repository.vision_model)
            if item:
                self._report("waiting", "准备核验图片", done=item["done"], total=item["total"])
                text, error = "", ""
                try:
                    text = await self._infer(probe, item)
                except model.InvalidImage:
                    error = "图片格式、尺寸或转录内容不符合自动核验要求，请查看原件"
                if not self._allowed() or repository.head().revision != item["revision"]:
                    raise _Pause
                reviews.submit_image(repository, item, repository.vision_model, text, error=error)
                self._report("waiting", "等待下一张图片", done=item["done"] + 1)
                self._batch += 1
            if not item or self._batch >= 20 or self._retry_delay:
                request = reviews.automatic(repository)
                if request:
                    if not await probe.ready(0) or not self._allowed():
                        raise _Pause
                    self._review_task = self.scheduler.submit("review", review=request)
                    self._review_revision = request["revision"]
                    self._report("waiting", "等待自动核准任务完成")
                else:
                    self._retry_delay = 0
                self._batch = 0
            if not item and self._review_task is None:
                self._report("ready")
            return bool(item) or self._review_task is not None

    async def _loop(self, probe: ActivityProbe) -> None:
        finished = None
        while not self._stop.is_set():
            try:
                if not self._allowed():
                    raise _Pause
                revision = self.repository.head().revision
                if self._review_busy(revision):
                    await asyncio.sleep(0.5)
                    continue
                if finished == revision:
                    self._report("ready")
                    await asyncio.sleep(1)
                    continue
                if not await probe.ready(self.scheduler.settings().get("idleSeconds", 30)):
                    raise _Pause
                if not self.repository.vision_model:
                    self._report("waiting", "校验 SmartXH 模型与视觉投影")
                    try:
                        self.repository.vision_model = model.fingerprint(
                            self.manager.directory / "models.ini", self._stop.is_set,
                        )
                    except (OSError, ValueError):
                        reason = "当前运行预设缺少可用的 SmartXH 模型或视觉投影，请核对后重启服务"
                        self._report("unavailable", reason)
                        self.scheduler.log.warning(reason)
                        return
                    continue  # Recheck foreground activity after hashing the weights.
                if not await self._step(probe):
                    finished = revision
            except (_Pause, StaleRevision):
                self._report("paused", "等待业务空闲、索引或资料任务完成")
                await asyncio.sleep(0.5)
            except _Unreleased:
                self.scheduler.log.warning("未能确认视觉推理槽释放，已停止自动识别")
                return
            except (CancelledError, ImportError, FileNotFoundError):
                raise
            except Exception as exc:
                # Never include model payloads, original data or request headers.
                reason = f"视觉服务暂不可用，稍后重试 ({type(exc).__name__})"
                self._report("unavailable", reason)
                self.scheduler.log.warning(reason)
                self._stop.wait(30)

    def _run(self) -> None:
        async def run() -> None:
            probe = ActivityProbe(self.manager)
            try:
                await self._loop(probe)
            finally:
                await probe.close()

        try:
            asyncio.run(run())
        except CancelledError:
            pass
        except Exception as exc:
            reason = f"视觉识别不可用，请核对模型、投影和图片解码组件 ({type(exc).__name__})"
            self._report("unavailable", reason)
            self.scheduler.log.warning(reason)
