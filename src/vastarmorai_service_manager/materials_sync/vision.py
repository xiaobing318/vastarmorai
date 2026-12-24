"""Idle SmartXH worker shared by document understanding and official transcription."""

from __future__ import annotations

import asyncio
from concurrent.futures import CancelledError
from contextlib import contextmanager
from hashlib import sha256
import threading
import time
from typing import TYPE_CHECKING

import httpx
import psutil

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
        from .vision_capacity import Capacity
        from .vision_dispatch import Dispatcher

        self.manager = manager
        self.scheduler = scheduler
        self.repository = scheduler.repository
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()
        self._status = "waiting"
        self._progress = dict(done=0, total=0, reason="等待资料服务启动", cancelled=0,
                              releaseMs=0, unreleased=0, resumed=0, purpose="", streaming=False,
                              reasoningEffort="")
        self._resume = False
        self._batch = 0
        self._review_task: str | None = None
        self._review_revision = ""
        self._retry_delay = 0
        self._retry_at = 0.0
        self.unreleased = False
        self.identities: dict[str, str] = {}
        self._resident: tuple[int, int, float] | None = None
        self._weights_worker: tuple[int, int, float] | None = None
        self._weights: dict[str, str] = {}
        self._ocr_turn = False
        self._level = ""
        self._dispatches = 0
        self.backfill = threading.Event()
        self.dispatch = Dispatcher(self)
        self.capacity = Capacity(self)
        self.capacity.publish()

    @property
    def parallelism(self):
        return self.capacity.width()

    @property
    def embedding_parallelism(self):
        return self.capacity.index_grant()[0]

    def embedding_width(self, limit: int) -> int:
        return self.capacity.index_grant(limit)[0]

    @property
    def allow_embedding_overlap(self):
        return self.capacity.index_grant()[1]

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
                self._worker.join(timeout=35)
                if self._worker.is_alive():
                    raise RuntimeError("资料视觉识别线程未停止")
            reviews.flush(self.repository)
            self._worker = None
        self.repository.vision_model = ""

    def snapshot(self) -> dict:
        with self._lock:
            progress = dict(self._progress)
            if progress["parallelTarget"] > 1 and self.capacity.stale():
                progress.update(parallelTarget=1, parallelReason="资源遥测已过期，使用单路")
            return {"visionStatus": self._status, "visionProgress": progress}

    def _report(self, status: str, reason: str = "", **updates) -> None:
        with self._lock:
            self._status = status
            self._progress.update(reason=reason, **updates)

    def _allowed(self) -> bool:
        writes = self.writes
        return (not self.unreleased and not self._stop.is_set() and self.scheduler.available
                and not (writes.draining or writes.closed or writes.materials_busy)
                and self.scheduler.embedding.vision_allowed(background=True)
                and not lifecycle_gate.maintenance_pending())

    @contextmanager
    def _reserve(self):
        # A drain waits for stream cancellation and the short private cache
        # transaction. The update slot stays free so a switch can preempt us.
        with self.writes.condition:
            if not self._allowed() or not self.scheduler.embedding.vision_allowed(reserve=True, background=True):
                raise _Pause
            self.writes.active += 1
        try:
            yield
        finally:
            self.scheduler.embedding.release_vision()
            with self.writes.condition:
                self.writes.active -= 1
                self.writes.condition.notify_all()

    async def generate(self, probe, request, cancelled):
        """Run only on the same worker that supplied the current processing fingerprint."""
        queue = self.scheduler.intake
        generation = queue.generation

        def interrupted():
            return generation != queue.generation or cancelled()

        return await self.dispatch.submit(probe, request, interrupted)

    def current(self) -> bool:
        return self._resident is not None and model.alive(self._resident)

    async def prepare(self, probe: ActivityProbe) -> dict[str, str]:
        """Probe a resident worker only while idle. Detection failures never select a lower level."""
        from .knowledge_understand import fingerprints

        sampler = self.manager.sampler
        idle = self.scheduler.settings().get("idleSeconds", 30)
        if not await probe.ready(idle):
            raise _Pause
        try:
            with self._reserve():
                worker = await model.resident(sampler)
                if worker and worker == self._resident:
                    return self.identities
                await self.capacity.close()
                self._resident = None
                self.identities = {}
                self._report("waiting", "等待 SmartXH 就绪", reasoningEffort="")
                if not worker:
                    raise _Pause
                # Capabilities can be temporarily unavailable. Keep the expensive
                # local shard verification and the independent OCR cache usable.
                if worker != self._weights_worker:
                    self.repository.vision_model = ""
                    self._report("waiting", "校验 SmartXH 模型与视觉投影")
                    self._weights = fingerprints(self.manager.directory / "models.ini", self._stop.is_set)
                    self._weights_worker = worker
                    self.repository.vision_model = self._weights["transcription"]
                if not self._allowed() or not await probe.ready(idle):
                    raise _Pause
                async with model.connection(sampler) as client:
                    if any((await model.slots(client)).values()):
                        raise _Pause
                    level = await model.effort(client)
                if (await model.resident(sampler) != worker or not self._allowed()
                        or not await probe.ready(idle)):
                    raise _Pause
        except (OSError, httpx.HTTPError, psutil.Error, ValueError, RuntimeError, RecursionError) as exc:
            self._ocr_turn = bool(self.repository.vision_model)
            raise _Pause(f"等待重新核验 SmartXH 模型能力 ({type(exc).__name__})") from None
        identities = self._weights.copy()
        for key in ("text", "visual"):
            if identities[key]:
                identities[key] = sha256((identities[key] + ":reasoning:" + level).encode()).hexdigest()
        self.identities = identities
        self._ocr_turn = False
        self._level = level
        self._resident = worker
        if getattr(getattr(self.manager, "config", None), "path", None) is not None:
            await self.capacity.start()
        self._report("waiting", reasoningEffort=level or "webui-max")
        self.scheduler.log.debug("materials-vision reasoning=%s", level or "webui-max")
        return self.identities

    async def _infer(self, probe: ActivityProbe, item: dict) -> str:
        if sha256(item["data"]).hexdigest() != item["sha256"]:
            raise ValueError("原件摘要不一致")
        image = model.raster(item["data"])
        result, = await self.dispatch.ocr(probe, item["revision"], [image])
        if isinstance(result, BaseException):
            raise result
        if not isinstance(result, str):
            raise ValueError("图片转录结果无效")
        return result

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
            if self.parallelism > 1 and self.current():
                from . import vision_ocr

                item = await vision_ocr.batch(self, probe)
            else:
                identity = repository.vision_model
                item = reviews.next_image(repository, identity)
                if item:
                    self._report("waiting", "准备核验图片", done=item["done"], total=item["total"])
                    text, error = "", ""
                    try:
                        text = await self._infer(probe, item)
                    except model.ContextOverflow as exc:
                        error = str(exc)
                    except model.InvalidImage:
                        error = "图片格式、尺寸或转录内容不符合自动核验要求，请查看原件"
                    if (not self._allowed() or repository.vision_model != identity
                            or repository.head().revision != item["revision"]):
                        raise _Pause
                    reviews.submit_image(repository, item, identity, text, error=error)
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
        from .knowledge_worker import KnowledgeWorker
        from .official_understanding import OfficialWorker
        from .public_review import PublicReviewWorker

        knowledge = KnowledgeWorker(self) if getattr(self.scheduler, "intake", None) else None
        official = OfficialWorker(self) if knowledge else None
        public = PublicReviewWorker(self) if knowledge else None
        public_turn = True
        official_turn = True
        rotate = False
        finished = None
        while not self._stop.is_set():
            try:
                # Offer one turn to the other queues after each generated document.
                # Plain imports and urgent safety decisions never wait for model readiness.
                urgent_only, rotate = rotate or self._ocr_turn, False
                if knowledge and self.scheduler.available:
                    before = self._dispatches
                    if await knowledge.step(probe, urgent_only=urgent_only):
                        rotate = before != self._dispatches
                        continue
                if not self._allowed():
                    raise _Pause
                revision = self.repository.head().revision
                if self._review_busy(revision):
                    await asyncio.sleep(0.5)
                    continue
                if self._ocr_turn:
                    self._ocr_turn = False
                    if await probe.ready(self.scheduler.settings().get("idleSeconds", 30)):
                        await self._step(probe)
                    continue
                if knowledge and not self.current():
                    await self.prepare(probe)
                    continue  # Rescan with the newly resolved model identity.
                # Private decisions can change without a publication. Check the
                # review queue even when OCR and understanding finished earlier.
                if public and self.backfill.is_set():
                    public.invalidate()
                elif public and public_turn:
                    # A paused large frame can need more context than the next
                    # transcription. Give the other queues a turn on pause too.
                    public_turn = False
                    if await public.step(probe, revision):
                        continue
                public_turn = True
                if finished == (revision, self._resident) and not self.backfill.is_set():
                    if urgent_only:
                        continue
                    self._report("ready")
                    await asyncio.sleep(1)
                    continue
                if not await probe.ready(self.scheduler.settings().get("idleSeconds", 30)):
                    raise _Pause
                # Alternate the original transcription queue and document understanding.
                # A long legacy image backlog must not starve a newly updated page.
                if official and (official_turn or not self.repository.vision_model or self.backfill.is_set()):
                    if await official.step(probe):
                        official_turn = False
                        continue
                if not self.repository.vision_model:
                    self._report("unavailable", "当前预设未配置视觉投影，仍可处理文字")
                    await asyncio.sleep(1)
                    continue
                official_turn = True
                if not await self._step(probe):
                    if official and (official.paths or official.batch or official.revision != revision):
                        continue
                    finished = (revision, self._resident)
            except (_Pause, StaleRevision) as exc:
                if not self.unreleased:
                    reason = str(exc) if isinstance(exc, _Pause) else ""
                    self._report("paused", reason or "等待业务空闲、索引或资料任务完成")
                await asyncio.sleep(0.5)
            except _Unreleased:
                self.scheduler.log.warning("未能确认视觉推理槽释放，已停止自动识别")
            except CancelledError:
                if self._stop.is_set():
                    return
                await asyncio.sleep(0.5)
            except Exception as exc:
                # Never include model payloads, original data or request headers.
                reason = f"视觉服务暂不可用，稍后重试 ({type(exc).__name__})"
                self._report("unavailable", reason)
                self.scheduler.log.warning(reason)
                self._stop.wait(1 if knowledge else 30)

    def _run(self) -> None:
        async def run() -> None:
            probe = ActivityProbe(self.manager)
            try:
                await self._loop(probe)
            finally:
                if self.dispatch.runner:
                    await asyncio.gather(self.dispatch.runner, return_exceptions=True)
                await self.capacity.close()
                await probe.close()

        try:
            asyncio.run(run())
        except CancelledError:
            pass
        except Exception as exc:
            reason = f"视觉识别不可用，请核对模型、投影和图片解码组件 ({type(exc).__name__})"
            self._report("unavailable", reason)
            self.scheduler.log.warning(reason)
