"""Idle model worker shared by document understanding and official transcription."""

from __future__ import annotations

import asyncio
from concurrent.futures import CancelledError
from contextlib import contextmanager, nullcontext
import threading
import time
from typing import TYPE_CHECKING

import httpx
import psutil
from vastarmorai_mcp_runtime.paths import checked_path

from .. import lifecycle_gate
from ..supervisor_shutdown import remaining
from . import reasoning_policy, vision_model as model
from .activity import ActivityProbe
from .catalog import StaleRevision
from .vision_execution import Execution, capture, digest

if TYPE_CHECKING:
    from ..request_gate import Writes
    from ..supervisor import Supervisor
    from .scheduler import Scheduler


class _Pause(Exception):
    """Do not mark a preempted original as processed."""


class _Unreleased(Exception):
    """No further automatic inference is safe during this run."""


UNRELEASED_REASON = "无法确认后台推理槽归属或释放，自动识别已暂停。请停止服务后重新启动"


def mark_unreleased(vision, embedding):
    """Seal both pools if a foreground or background producer could still be running."""
    if ledger := getattr(embedding, "joint", None):
        ledger.quarantine("vision")
    vision.unreleased = True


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
                              releaseMs=0, unreleased=0, resumed=0, purpose="", streaming=False, parallelActive=0,
                              reasoningEffort="", stage="")
        self._resume = False
        self._batch = 0
        self.unreleased = False
        self.identities: dict[str, str] = {}
        self.execution: dict[str, str] = {}
        self.levels: tuple[str, ...] = ()
        self._resident: tuple[int, int, float] | None = None
        self._weights_worker: tuple[int, int, float] | None = None
        self._weights: dict[str, str] = {}
        self.context = 0
        self.level = ""
        self._inputs: dict[str, str] = {}
        self._effective: dict[str, str] = {}
        config = getattr(getattr(manager, "config", None), "raw", {})
        self._saved = reasoning_policy.saved(config["materialsSync"]) if "materialsSync" in config else {}
        self._actual: dict[str, str] = {}
        self._confirmation: dict[str, str] | None = None
        self._stage_epoch = dict.fromkeys((*reasoning_policy.FIELDS, "confirm"), 0)
        self.preview_generation: str | None = None
        self._policy_epoch = self._bound_epoch = 0
        self._notice = ""
        self._alias = ""
        if getattr(manager, "directory", None):
            try:
                self._alias = self._read_name()
            except (OSError, ValueError):
                pass  # Report a missing or ambiguous preset on the worker, without blocking startup.
        self._dispatches = 0
        self.backfill = threading.Event()
        self.ocr_changed = threading.Event()
        self.dispatch = Dispatcher(self)
        self.capacity = Capacity(self, joint=getattr(scheduler.embedding, "joint", None))
        self.capacity.publish()

    @property
    def parallelism(self):
        return self.capacity.width()

    def scheduling(self) -> tuple[str, dict]:
        """Read the last published state without touching a model or starting a new probe."""
        with self._lock:
            if not self._resident or self._stop.is_set():
                return "", {}
            return self._alias, self._progress_locked()

    def start(self, writes: Writes) -> None:
        if self._worker is not None or self._stop.is_set():
            return
        self.writes = writes
        self._worker = threading.Thread(target=self._run, name="materials-vision", daemon=True)
        self._worker.start()

    def begin_stop(self) -> None:
        self._stop.set()
        if self.capacity.joint:
            self.capacity.joint.withdraw("vision")

    def stop(self, deadline: float | None = None) -> None:
        self.begin_stop()
        if self._worker:
            if self._worker.is_alive():
                self._worker.join(timeout=remaining(deadline))
                if self._worker.is_alive():
                    raise RuntimeError("资料视觉识别线程未停止")
            self._worker = None
        self.repository.vision_model = ""

    def _progress_locked(self):
        progress = dict(self._progress)
        if self.unreleased:
            # Reader verification can fail outside a background wave. Keep the
            # live request list while preventing later reports from hiding the fence.
            progress.update(reasonCode="unreleased", reason=UNRELEASED_REASON, unreleased=1,
                            parallelTarget=0, parallelBudget=0, recalibrate="", **self.capacity.reason(""))
            return progress
        if progress["parallelTarget"] > 1 and self.capacity.stale():
            progress.update(parallelTarget=1, **self.capacity.reason("telemetry_stale"))
        elif progress.get("purpose") and progress["parallelTarget"] > 1:
            requests = progress.get("requests")
            channel = requests[0].get("channel") if requests else None
            width = self.capacity.width(progress["purpose"], channel=channel)
            if width < progress["parallelTarget"]:
                progress.update(parallelTarget=width, **self.capacity.reason("stage_limit"))
        return progress

    def snapshot(self) -> dict:
        with self._lock:
            progress = self._progress_locked()
            reasoning = self._reasoning_locked()
            if not reasoning["ready"]:
                progress["recalibrate"] = ""
            if progress.get("reasonCode") == "no_projection":
                # A worker may disappear between the last report and this snapshot.
                if (self._status == "unavailable" and reasoning["ready"] and reasoning["identity"]
                        and self.identities.get("text") and self.identities.get("visual") == ""
                        and self.scheduler.available and not self.unreleased and not progress["unreleased"]
                        and progress["purpose"] != "public_review"):
                    progress["reason"] = "当前预设未配置视觉投影，仍可处理文字"
                else:
                    progress.pop("reasonCode")
            status = "unavailable" if progress["unreleased"] else self._status
            return {"visionStatus": status, "visionProgress": progress, "reasoning": reasoning}

    def _read_name(self) -> str:
        preset = checked_path(self.manager.directory / "models.ini")
        return model.preset_name(preset.read_text(encoding="utf-8-sig"))

    @property
    def target(self) -> model.Target:
        return model.Target(self.manager.sampler, self._alias)

    def reasoning(self) -> dict:
        with self._lock:
            return self._reasoning_locked()

    def _reasoning_locked(self) -> dict:
        ready = self.current()
        return dict(ready=ready, model=self._alias, identity=self._weights.get("model", "") if ready else "",
                    levels=list(self.levels) if ready else [], effective=self.level if ready else "",
                    savedByStage=dict(self._saved), effectiveByStage=dict(self._effective) if ready else {},
                    actualByStage=dict(self._actual), confirmation=self._confirmation and dict(self._confirmation),
                    multimodal=ready and bool(self.identities.get("visual")), notice=self._notice,
                    reason="" if ready else self._progress["reason"] or "等待重新核验模型能力")

    def preview_binding(self, reported: dict, generation: str | None) -> tuple:
        """Bracket statistics with short observations of the worker behind the reported status."""
        with self._lock:
            visual = self.identities.get("visual", "")
            if visual:
                if (not reported.get("ready") or not reported.get("identity") or self.preview_generation != generation
                        or self._reasoning_locked() != reported):
                    raise StaleRevision("视觉模型尚未核验")
                if not generation:
                    raise RuntimeError("请核验本机画面审核记录")
            elif reported.get("multimodal"):
                raise StaleRevision("视觉模型已变化")
            return visual, self._resident, self._stage_epoch["public_review"], generation

    def live_levels(self) -> tuple[str, ...] | None:
        """Compare equivalent edits while the previous policy is being drained."""
        with self._lock:
            if self._resident is not None and not self._stop.is_set() and model.alive(self._resident):
                return self.levels
            return None

    def validate_reasoning(self, identity: str, effort: str) -> None:
        state = self.reasoning()
        if (not self.scheduler.available or not state["ready"] or not identity
                or identity != state["identity"] or effort not in state["levels"]):
            raise ValueError("模型或推理档位已变化，请刷新后再保存")

    def reasoning_changed(self, changed: frozenset[str] | None = None, *, settings: dict | None = None) -> None:
        """Retire only affected lanes. Rebinding still waits for the owner to drain."""
        with self._lock:
            if settings is not None:
                self._saved = reasoning_policy.saved(settings)
            changed = self._stage_epoch.keys() if changed is None else changed
            if not changed:
                return
            self._policy_epoch += 1
            for stage in changed:
                self._stage_epoch[stage] = self._policy_epoch
                self._actual.pop(stage, None)
            self._notice = ""
            if "understand" in changed:
                self._progress["reasoningEffort"] = ""
            if not self.unreleased:
                self._progress.pop("reasonCode", None)
                self._progress["reason"] = "等待应用新的推理强度"

    def effort(self, purpose: str) -> str:
        stage = reasoning_policy.stage(purpose)
        if stage == "confirm":
            return self.levels[-1] if self.levels else ""
        return self._effective.get(stage, self.level)

    def execution_for(self, purpose: str) -> dict[str, str]:
        return reasoning_policy.execution(self._inputs, self.effort(purpose), purpose=purpose)

    def outbound(self, execution: Execution, actual: str, until_ns: int) -> int | None:
        """Commit the wire level only after the final generation and lease checks."""
        with self._lock:
            if self.superseded(execution) or actual != (execution.effort or "webui-max"):
                raise _Pause
            sent = time.monotonic_ns()
            if until_ns and sent >= until_ns:
                return None
            self._progress.update(reasoningEffort=actual, stage=execution.stage)
            if execution.stage == "confirm":
                self._confirmation = dict(effort=actual, reason=execution.reason or "使用最高档复查原件是否有有效信息")
            else:
                self._actual[execution.stage] = actual
            return sent

    def superseded(self, execution: Execution) -> bool:
        return (execution.generation != self._stage_epoch[execution.stage]
                or execution.generation > self._bound_epoch
                or execution.worker != self._resident or execution.model != self._weights.get("model", "")
                or execution.projection != self.identities.get("visual", "")
                or execution.effort != self.effort(execution.purpose)
                or execution.execution != self.execution_for(execution.purpose).get(execution.channel, "")
                or execution.calibration != self.capacity.binding(execution.purpose, execution.channel))

    def _report(self, status: str, reason: str = "", *, reason_code: str = "", **updates) -> None:
        with self._lock:
            self._status = status
            self._progress.pop("reasonCode", None)
            if reason_code:
                self._progress["reasonCode"] = reason_code
            if "active" in updates:
                self._progress["parallelActive"] = updates["active"]
            if status == "ready" and self.capacity.joint:
                self.capacity.joint.withdraw("vision")
            if updates.get("requests") == []:
                self._progress["parallelSubmitted"] = 0
            self._progress.update(reason=reason, **updates)

    def _allowed(self) -> bool:
        return not self._block_reason()

    def _block_reason(self, *, ongoing_review=False, ongoing_wave=False) -> str:
        writes = self.writes
        if self.unreleased:
            return "unreleased"
        if self._stop.is_set() or not self.scheduler.available:
            return "service"
        if writes.draining or writes.closed or lifecycle_gate.maintenance_pending():
            return "maintenance"
        # A read-only snapshot serializes with publication but cannot invalidate
        # an admitted wave. Interrupting its first prefill can lose slot ownership.
        with writes.condition:
            if writes.materials_busy and not (writes.preparing_export and (ongoing_wave or ongoing_review)):
                if not getattr(self.scheduler, "registering_backfill", False):
                    return "publication"
                if not ongoing_review:
                    return "backfill"
        if not self.scheduler.embedding.vision_allowed(background=True):
            return "index"
        return ""

    @contextmanager
    def _reserve(self, *, revision=None):
        # A drain waits for stream cancellation and the short private cache
        # transaction. The update slot stays free so a switch can preempt us.
        with self.writes.condition:
            if not self._allowed() or not self.scheduler.embedding.vision_allowed(
                    reserve=True, background=True, revision=None if self.capacity.testing else revision):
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
        execution = capture(self, self.repository.head().revision, request)
        if (self.superseded(execution) or not self.current(execution.purpose)
                or self.identities and execution.channel != "text" and not execution.projection):
            raise _Pause
        return await self.dispatch.submit(
            probe, request, cancelled, execution=execution, policy_changed=lambda: self.superseded(execution),
            queue_changed=lambda: generation != queue.generation)

    def current(self, purpose: str | None = None) -> bool:
        epoch = self._policy_epoch if purpose is None else self._stage_epoch[reasoning_policy.stage(purpose)]
        return (self._bound_epoch >= epoch and self._resident is not None
                and not self._stop.is_set() and model.alive(self._resident))

    def _check_preference(self, settings: dict) -> None:
        """Catch profile edits made outside the admin process without polling during generation."""
        if self._resident is None or self._policy_epoch != self._bound_epoch:
            with self._lock:
                if self._resident is None and self._policy_epoch == self._bound_epoch:
                    self._saved = reasoning_policy.saved(settings)
            return
        effective = reasoning_policy.effective(settings, self.levels)
        stale = reasoning_policy.invalid(settings, self._weights.get("model", ""), self.levels)
        changed = frozenset(k for k, v in effective.items()
                            if v != self.effort(k) or reasoning_policy.FIELDS[k] in stale)
        if changed or self._saved != reasoning_policy.saved(settings):
            self.reasoning_changed(changed, settings=settings)

    def _bind(self, worker, levels: tuple[str, ...], context: int = 0) -> None:
        """Commit a fresh selection and its preview generation under the settings lock."""
        from . import preview_continuity, preview_store

        store = getattr(self.manager, "store", None)
        settings = self.scheduler.settings()
        saved = settings.get("reasoningModel", "")
        identity = self._weights["model"]
        notice = ""
        if stale := reasoning_policy.invalid(settings, identity, levels):
            notice = ("已切换模型，推理强度恢复自动" if saved != identity else "模型已不支持原档位，失效档位恢复自动")
            if store is None or not store.reset_reasoning(
                    saved, stale, current=lambda: model.alive(worker) and self._allowed()):
                raise _Pause("推理设置已变化，等待重新读取")
        with store._locked() if store is not None else nullcontext():
            settings = self.scheduler.settings()
            if reasoning_policy.invalid(settings, identity, levels):
                raise _Pause("推理设置已变化，等待重新读取")
            if not model.alive(worker) or not self._allowed():
                raise _Pause
            effective = reasoning_policy.effective(settings, levels)
            identities = {k: self._weights[k] for k in ("text", "visual", "transcription")}
            preset = self._weights.get("preset", "")
            inputs = {k: digest("materials-v2", identity, preset, str(context), self._weights.get(k + "Execution", v))
                      if v else "" for k, v in identities.items()}
            preview = None
            if queue := getattr(self.scheduler, "intake", None):
                level = effective["public_review"]
                execution = reasoning_policy.execution(inputs, level, purpose="public_review")
                try:
                    preview = preview_store.bind_reasoning(queue, identities["visual"], level, levels,
                                                           managed=identity, execution=execution["visual"])
                except preview_continuity.Unavailable:
                    self.scheduler.log.warning("公开预览不可用，请修复审核记录并重启服务")
                queue.preview_generation = preview
            with self._lock:
                if self._inputs != inputs or self.levels != levels:
                    self._actual.clear()
                    self._confirmation = None
                self.preview_generation = preview
                self._saved = reasoning_policy.saved(settings)
                self._effective = effective
                self.identities, self._inputs = identities, inputs
                self.level, self.levels = effective["understand"], levels
                self.context = context
                self.execution = self.execution_for("understand")
                self._notice = notice or self._notice
                self._bound_epoch = self._policy_epoch
                self._resident = worker
                self._progress.update(reasoningEffort=self.level or "webui-max", stage="understand")

    async def prepare(self, probe: ActivityProbe) -> dict[str, str]:
        """Probe a resident worker only while idle. A failed probe never downgrades a preference."""
        from ..preset import PRESET_LINE
        from .knowledge_understand import fingerprints
        from .vision_calibration import MAX_WIDTH

        settings = self.scheduler.settings()
        self._check_preference(settings)
        idle = settings.get("idleSeconds", 30)
        if not await probe.ready(idle):
            raise _Pause
        try:
            # Reusing a confirmed binding needs only a read of the preset and
            # the router's existing worker. Do not interrupt each index batch
            # for a capability probe that will immediately return cached data.
            if (self.scheduler.embedding.enabled and not self.capacity.testing
                    and self.current() and not self.capacity.changed()):
                with self._reserve(revision=self.repository.head().revision):
                    preset = checked_path(self.manager.directory / "models.ini")
                    stamp = digest(preset.read_text(encoding="utf-8-sig"))
                    if (stamp == self._weights_preset and await model.resident(self.target) == self._resident
                            and self.current() and not self.capacity.changed()):
                        return self.identities
            # Loading, rebinding and inspecting capabilities still run alone.
            with self._reserve():
                preset = checked_path(self.manager.directory / "models.ini")
                text = preset.read_text(encoding="utf-8-sig")
                alias = model.preset_name(text)
                stamp = digest(text)
                if alias != self._alias:
                    with self._lock:
                        self._resident = self._weights_worker = None
                        self._alias = alias
                    self.repository.vision_model = ""
                target = self.target
                worker = await model.resident(target)
                if worker and worker == self._weights_worker and stamp != self._weights_preset:
                    raise ValueError("运行预设已变化，请重启模型服务")
                if worker and worker == self._resident and self.current() and not self.capacity.changed():
                    return self.identities
                with self._lock:
                    if worker != self._weights_worker:
                        self._actual.clear()
                        self._confirmation = None
                    self._resident = None
                    for field in ("candidates", "compatible", "preparedWidth", "width", "parallelSubmitted"):
                        self._progress.pop(field, None)
                    self._verified_parallel = 1
                    self.identities = {}
                    self.execution = {}
                if isinstance(probe, ActivityProbe):
                    probe.pause()
                await self.capacity.close()
                # A drained preview wave can retain its purpose and counts until the next binding.
                self._report("waiting", "等待驻留模型就绪", reasoningEffort="", purpose="", done=0, total=0)
                if not worker:
                    raise _Pause("等待驻留模型就绪")
                # Establish native slot identity even on machines without supported GPU telemetry.
                values = []
                section = False
                for line in text.splitlines():
                    line = line.partition("#")[0].partition(";")[0].strip()
                    if line == f"[{alias}]":
                        section = True
                    elif section and (entry := PRESET_LINE.fullmatch(line)):
                        if entry[1] in ("parallel", "np", "LLAMA_ARG_N_PARALLEL"):
                            values.append(entry[3])
                if len(values) != 1 or not values[0].isascii() or not values[0].isdecimal():
                    raise ValueError("模型预设槽数无效或重复")
                parallel = int(values[0])
                if not 1 <= parallel <= MAX_WIDTH:
                    raise ValueError("模型预设槽数越界")
                # A policy edit does not require hashing the same resident model again.
                if worker != self._weights_worker:
                    self.repository.vision_model = ""
                    self._report("waiting", "校验模型与视觉投影")
                    self._weights = fingerprints(preset, self._stop.is_set)
                    self._weights_preset = stamp
                    self._weights_worker = worker
                    self.repository.vision_model = self._weights["transcription"]
                if not self._allowed() or not await probe.ready(idle):
                    raise _Pause
                async with model.connection(target) as client:
                    levels = await model.capabilities(client, bool(self._weights["visual"]), parallel)
                    for _ in range(2):
                        rows = await model.slot_snapshot(client)
                        if rows.keys() != set(range(parallel)):
                            raise ValueError("模型槽位集合与运行预设不匹配")
                        if any(row["is_processing"] for row in rows.values()):
                            raise _Pause
                    context = min(row.get("n_ctx", 0) for row in rows.values())
                if (await model.resident(target) != worker or not self._allowed()
                        or not await probe.ready(idle)):
                    raise _Pause
                if checked_path(preset).read_text(encoding="utf-8-sig") != text:
                    self._weights_worker = None
                    raise _Pause("运行预设已变化，请重启模型服务")
                self._bind(worker, levels, context)
                self._verified_parallel = parallel
                model.observe_slots(self, worker, rows)
        except (OSError, httpx.HTTPError, psutil.Error, ValueError, RuntimeError, RecursionError) as exc:
            with self._lock:
                self._resident = None
                self._verified_parallel = 1
                self._progress["reasoningEffort"] = ""
            await self.capacity.close()
            raise _Pause(f"等待重新核验驻留模型、预设与推理能力 ({type(exc).__name__})") from None
        if getattr(getattr(self.manager, "config", None), "path", None) is not None:
            await self.capacity.start()
            if self.capacity.parallel != parallel:
                with self._lock:
                    self._resident = None
                    for field in ("candidates", "compatible", "preparedWidth", "width", "parallelSubmitted"):
                        self._progress.pop(field, None)
                    self._verified_parallel = 1
                await self.capacity.close()
                raise _Pause("等待重新核验模型槽数")
        if not self.current():
            raise _Pause
        self._report("waiting")
        self.scheduler.log.debug("materials-vision reasoning=%s", self.level or "webui-max")
        return self.identities

    async def _infer(self, probe: ActivityProbe, item: dict) -> str:
        from .vision_ocr import decode

        image = decode(item)
        result, = await self.dispatch.ocr(probe, item["revision"], [image], positions=[item.get("id", item["sha256"])])
        if isinstance(result, BaseException):
            raise result
        if not isinstance(result, str):
            raise ValueError("图片转录结果无效")
        return result

    async def _step(self, probe: ActivityProbe) -> bool:
        """OCR contributes private candidates. Only independent review can publish them."""
        from . import reviews, vision_ocr

        repository = self.repository
        with self._reserve(revision=repository.head().revision):
            if not self.current("ocr"):
                raise _Pause
            width = self.capacity.width("ocr")
            if not width:
                raise _Pause
            if width > 1:
                item = await vision_ocr.batch(self, probe)
            else:
                identity = repository.vision_model
                item = reviews.next_image(repository, identity)
                if item:
                    self._report("waiting", "准备核验图片", done=item["done"], total=item["total"])
                    text, error = "", ""
                    try:
                        text = await self._infer(probe, item)
                    except model.InvalidImage as exc:
                        error = vision_ocr.error_message(exc)
                    if (self._block_reason(ongoing_wave=True) or not self.current("ocr")
                            or repository.vision_model != identity or repository.head().revision != item["revision"]):
                        raise _Pause
                    reviews.submit_image(repository, item, identity, text, error=error)
                    self._report("waiting", "等待下一张图片", done=item["done"] + 1)
                    self._batch += 1
            if (not item or self._batch >= 20) and self._batch:
                reviews.flush(repository)
                self.ocr_changed.set()
                self._batch = 0
            if not item:
                self._report("ready")
            return bool(item)

    async def _loop(self, probe: ActivityProbe) -> None:
        from .knowledge_intake import QueueMismatch
        from .knowledge_worker import KnowledgeWorker
        from .official_understanding import OfficialWorker
        from .public_review import PublicReviewWorker
        from .review_worker import Worker as SheetWorker

        knowledge = KnowledgeWorker(self) if getattr(self.scheduler, "intake", None) else None
        sheets = SheetWorker(self) if knowledge and hasattr(self.scheduler, "reviews_ready") else None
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
                defer_inference, rotate = rotate, False
                if knowledge and self.scheduler.available:
                    if sheets and sheets.urgent():
                        # Finish the safety decision before a sheet can pause on model readiness.
                        rotate = defer_inference
                        if not await knowledge.step(probe, defer_inference=True):
                            raise _Pause
                        continue
                    self._check_preference(self.scheduler.settings())
                    if sheets and await sheets.step(probe):
                        continue
                    before = self._dispatches
                    if await knowledge.step(probe, defer_inference=defer_inference):
                        # Publishing a finished batch takes no generation turn.
                        # Other queues still go before the next manual reading.
                        rotate = defer_inference or before != self._dispatches
                        continue
                if not self._allowed():
                    raise _Pause
                revision = self.repository.head().revision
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
                if official and self.ocr_changed.is_set():
                    # Rescan for new private candidates without reopening exhausted manual-only jobs.
                    self.ocr_changed.clear()
                    official.revision = ""
                    official_turn = True
                    finished = None
                if finished == (revision, self._resident, self._bound_epoch) and not self.backfill.is_set():
                    if defer_inference or public and public.pending:
                        continue
                    self._report("ready")
                    if isinstance(probe, ActivityProbe):
                        probe.pause()
                        await probe.ready(self.scheduler.settings().get("idleSeconds", 30))
                        probe.pause()
                    await asyncio.sleep(1)
                    continue
                # A new backfill can consume its event and still have unpublished work on this revision.
                finished = None
                if not await probe.ready(self.scheduler.settings().get("idleSeconds", 30)):
                    raise _Pause
                # Alternate the original transcription queue and document understanding.
                # A long legacy image backlog must not starve a newly updated page.
                if official and (official_turn or not self.repository.vision_model or self.backfill.is_set()):
                    if await official.step(probe, interleave=defer_inference):
                        official_turn = False
                        continue
                if not self.repository.vision_model:
                    self._report("unavailable", reason_code="no_projection")
                    await asyncio.sleep(1)
                    continue
                official_turn = True
                if not await self._step(probe):
                    if official and (official.paths or official.batch or official.revision != revision):
                        continue
                    finished = (revision, self._resident, self._bound_epoch)
            except (_Pause, StaleRevision) as exc:
                if isinstance(probe, ActivityProbe) and not self._allowed():
                    if self.capacity.joint:
                        self.capacity.joint.withdraw("vision")
                    probe.pause()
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
            except QueueMismatch as exc:
                # The model cannot repair a mismatched local file. Keep the stop path interruptible.
                self._report("unavailable", str(exc))
                self.scheduler.log.warning(str(exc))
                self._stop.wait(30)
            except Exception as exc:
                # Never include model payloads, original data or request headers.
                reason = f"视觉服务暂不可用，稍后重试 ({type(exc).__name__})"
                self._report("unavailable", reason)
                self.scheduler.log.warning(reason)
                self._stop.wait(1 if knowledge else 30)

    def _run(self) -> None:
        async def run() -> None:
            probe = ActivityProbe(self.manager)
            probe.bind(self.capacity)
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
        finally:
            # Include the cache lock and final disk write in the worker's join budget.
            from . import reviews

            reviews.flush(self.repository)
