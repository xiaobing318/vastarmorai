"""Single-flight daily checks and supervised publication for one deployment."""

from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from time import monotonic
from collections.abc import Callable
from concurrent.futures import CancelledError
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from .. import lifecycle_gate, state
from ..supervisor_shutdown import drain_deadline, remaining
from .embedding_runtime import EmbeddingRuntime
from .limits import CrawlLimits

if TYPE_CHECKING:
    from ..admin_settings import AdminSettings
    from ..request_gate import Writes
    from .publisher import Publisher
    from .knowledge_intake import Intake
    from .repository import Repository
    from .vision import VisionRuntime


def daily_slots(now: datetime, daily_at: str) -> tuple[datetime, datetime]:
    local = now.astimezone(ZoneInfo("Asia/Shanghai"))
    hour, minute = map(int, daily_at.split(":"))
    last = local.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if last > local:
        last -= timedelta(days=1)
    return last, last + timedelta(days=1)


_FORMAT = "vastarmorai-materials-activation-v1"


def _activation(config: Path) -> tuple[Path, dict[str, str]]:
    path = state.data_dir(config) / "materials.activation.json"
    marker = state.read_json(path)
    if marker is None:
        return path, {}
    if marker.get("format") != _FORMAT:
        raise ValueError("无法确认资料自动更新记录的归属，已保留原文件")
    slots = {}
    records = [marker, marker["previous"]] if "previous" in marker else [marker]
    for record in records:
        if (not isinstance(record, dict) or not isinstance(record.get("dailyAt"), str)
                or not isinstance(record.get("skipThrough"), str)):
            raise ValueError("资料自动更新的启用记录无效")
        daily_at = record["dailyAt"]
        boundary = datetime.fromisoformat(record["skipThrough"])
        if boundary.tzinfo is None or daily_slots(boundary, daily_at)[0] != boundary or daily_at in slots:
            raise ValueError("资料自动更新的启用时间无效")
        slots[daily_at] = boundary.astimezone(ZoneInfo("Asia/Shanghai")).isoformat()
    return path, slots


def save_activation(config: Path, daily_at: str, now: datetime | None = None, *,
                    previous_at: str | None = None) -> None:
    """Stage a boundary without advancing the currently running schedule."""
    last, _ = daily_slots(now or datetime.now().astimezone(), daily_at)
    path, slots = _activation(config)
    marker: dict = {"format": _FORMAT, "dailyAt": daily_at, "skipThrough": last.isoformat()}
    # Until the configuration is replaced, the old boundary must survive both a
    # failed write and a process exit. Keep only the entry for that active time.
    if previous_at and previous_at != daily_at and previous_at in slots:
        marker["previous"] = {"dailyAt": previous_at, "skipThrough": slots[previous_at]}
    state.write_json(path, marker)


def activation_slot(config: Path, settings: dict) -> str | None:
    return _activation(config)[1].get(settings["dailyAt"]) if settings["enabled"] else None


class Scheduler:
    def __init__(self, repository: Repository, publisher: Publisher, settings: Callable[[], dict],
                 logger: logging.Logger, *, hybrid: bool = False):
        self.repository = repository
        self.publisher = publisher
        self.settings = settings
        self.log = logger
        self.embedding = EmbeddingRuntime(hybrid, logger)
        self.vision: VisionRuntime | None = None
        self.intake: Intake | None = None
        self._stop = threading.Event()
        self.reviews_ready = threading.Event()
        self.reviews_ready.set()
        self.interrupted_review: str | None = None
        self._lock = threading.Lock()
        self._timer = threading.Thread(target=self._loop, name="materials-schedule", daemon=True)
        self._worker: threading.Thread | None = None
        self._writes: Writes | None = None
        self.registering_backfill = False
        self._running: str | None = None
        self._action: str | None = None
        self._progress: dict = {}
        self._error: str | None = None
        self._next: str | None = None
        self._scheduled = False
        self._cancel_timer = threading.Event()
        self._schedule: tuple[bool, str] | None = None
        self._last = repository.last_slot()
        self._available = threading.Event()

    def start(self, writes: Writes) -> None:
        self._writes = writes
        self.embedding.start(self, writes)
        if self.vision:
            self.vision.start(writes)
        self._timer.start()

    def set_available(self, available: bool) -> None:
        if available:
            self._available.set()
        else:
            self._available.clear()

    @property
    def available(self) -> bool:
        return self._available.is_set() and not self._stop.is_set()

    def status(self) -> dict:
        index = self.embedding.snapshot()
        vision = self.vision.snapshot() if self.vision else {}
        with self._lock:
            return {"running": bool(self._running), "taskId": self._running, "action": self._action,
                    "progress": dict(self._progress), "nextAt": self._next, "error": self._error,
                    **index, **vision}

    @property
    def scheduled_task_cancelled(self) -> bool:
        # The supervisor reads this under the settings lock. Never acquire the
        # admission lock here because save_settings takes them in the opposite order.
        return self._scheduled and self._cancel_timer.is_set()

    def _cancelled(self) -> bool:
        return (not self.available or not self._writes or self._writes.draining or self._writes.closed
                or self.scheduled_task_cancelled)

    def begin_stop(self) -> None:
        self._stop.set()
        if self.vision:
            self.vision.begin_stop()
        self.embedding.begin_stop()

    def stop(self, deadline: float | None = None) -> None:
        if deadline is None:
            deadline = drain_deadline()
        self.begin_stop()
        failures = []
        for runtime in (self.vision, self.embedding):
            if runtime is None:
                continue
            try:
                runtime.stop(deadline)
            except Exception as exc:
                failures.append(str(exc))
        # An accepted submit can still be in repository.start while holding this lock.
        if not self._lock.acquire(timeout=remaining(deadline)):
            raise RuntimeError("，".join([*failures, "资料任务接纳未结束"]))
        try:
            worker = self._worker
        finally:
            self._lock.release()
        for thread in (self._timer, worker):
            if thread and thread.is_alive():
                thread.join(timeout=remaining(deadline))
                if thread.is_alive():
                    failures.append(f"资料更新任务未完成清理（{thread.name}）")
        if failures:
            raise RuntimeError("，".join(failures))

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick(datetime.now().astimezone())
            except Exception as exc:
                with self._lock:
                    if self._error != str(exc):
                        self.log.warning("资料调度失败：%s", exc)
                    self._error = str(exc)
            self._stop.wait(2)

    def tick(self, now: datetime) -> None:
        if self._writes is None or self._writes.draining or lifecycle_gate.maintenance_pending():
            return
        with self._lock:
            settings = self.settings()
            schedule = settings["enabled"], settings["dailyAt"]
            last, upcoming = daily_slots(now, schedule[1])
            slot = last.isoformat()
            changed = self._schedule is not None and self._schedule != schedule
            if changed and self._scheduled and not schedule[0]:
                self._cancel_timer.set()
            # Apply only the boundary of the configuration actually read. A save
            # just before the deadline may first be observed just after it.
            boundary = settings.get("skipThrough") or (slot if changed else None)
            if schedule[0] and boundary and boundary > (self._last or ""):
                with self._writes.condition:
                    if self._writes.draining or self._writes.closed or self._stop.is_set():
                        return
                    self._writes.active += 1
                try:
                    self.repository.advance_slot(boundary)
                    self._last = boundary
                finally:
                    self._release()
            self._schedule = schedule
            self._next = upcoming.isoformat() if schedule[0] else None
            if (not schedule[0] or not self.available or self._running or self._writes.materials_busy
                    or (self._last is not None and self._last >= slot)):
                return
            self._submit("update", slot, None, limits=CrawlLimits.from_settings(settings))
            self._last = slot

    def save_settings(self, store: AdminSettings, revision: str, settings: dict) -> dict:
        # Hold admission until the atomic replace so new tasks use the saved limits.
        with self._lock:
            result = store.save_materials(revision, settings, busy=self._running is not None, vision=self.vision)
            if self._scheduled and not result["settings"]["enabled"]:
                self._cancel_timer.set()
            return result

    def submit(self, action: str, *, expected: tuple[int, int] | None = None, revision: str | None = None,
               review: dict | None = None) -> str:
        if action not in ("check", "update", "rollback", "review", "supplement") or (
                (action == "review") != (review is not None)):
            raise ValueError("资料操作无效")
        with self._lock:
            return self._submit(action, None, expected, revision, review=review,
                                limits=CrawlLimits.from_settings(self.settings()))

    def _submit(self, action: str, slot: str | None, expected: tuple[int, int] | None,
                revision: str | None = None, *, limits: CrawlLimits, review: dict | None = None) -> str:
        writes = self._writes
        if self._running or writes is None:
            raise RuntimeError("资料库忙或尚未就绪")
        target = None
        if review is not None:
            from . import reviews

            review = {**review, "ids": list(review["ids"])}
            reviews.validate(self.repository, **review)
        if action == "rollback":
            head = self.repository.head()
            if (head.pending is not None or not isinstance(expected, tuple) or len(expected) != 2
                    or any(type(value) is not int for value in expected)
                    or expected[0] != head.active or expected[1] == head.active):
                raise ValueError("资料版本已变化，请刷新后再试")
            target = expected[1]
            if revision is None:
                # The old two-id API only permits the immediately previous version.
                if target != head.previous:
                    raise ValueError("资料版本已变化，请刷新后再试")
                revision = head.revision
            elif revision != head.revision or target not in self.repository.confirmed_versions():
                raise ValueError("资料版本已变化，请刷新后再试")
        with writes.condition:
            if self._cancelled() or lifecycle_gate.maintenance_pending():
                raise RuntimeError("内置资料服务不可用或正在停止")
            if writes.materials_busy:
                raise RuntimeError("资料库正准备导出")
            # Reserve admission before acknowledging the request. The maintenance
            # verifier may only run after the worker has persisted its final report.
            writes.active += 1
            writes.materials_busy = True
        task = uuid.uuid4().hex
        started = False
        try:
            self.repository.start(task, "scheduled" if slot is not None else action, slot)
            started = True
            self._scheduled = slot is not None
            self._cancel_timer.clear()
            self._running, self._action, self._progress, self._error = task, action, {}, None
            self._worker = threading.Thread(target=self._execute, args=(task, action, target, revision, limits, review),
                                            name="materials-update", daemon=True)
            self._worker.start()
        except BaseException:
            self._running = self._action = None
            self._scheduled = False
            try:
                if started:
                    self.repository.finish(task, "failed", {"errors": ["无法启动资料任务"]})
            finally:
                self._release(task=True)
            raise
        return task

    def _release(self, *, task: bool = False) -> None:
        with self._writes.condition:
            if task:
                self._writes.materials_busy = False
                self.registering_backfill = False
            self._writes.active -= 1
            self._writes.condition.notify_all()

    @contextmanager
    def knowledge_work(self, *, publish: bool = False, backfill: bool = False):
        """Private backfill registration excludes writers without changing the serving version."""
        publish = publish or backfill
        writes = self._writes
        if writes is None:
            raise CancelledError
        with writes.condition:
            if (not self.available or writes.draining or writes.closed or lifecycle_gate.maintenance_pending()
                    or publish and writes.materials_busy):
                raise CancelledError
            writes.active += 1
            if publish:
                self.registering_backfill = backfill
                writes.materials_busy = True
        try:
            yield
        finally:
            self._release(task=publish)

    def _execute(self, task: str, action: str, target: int | None, revision: str | None, limits: CrawlLimits,
                 review: dict | None = None) -> None:
        result, report = "failed", {}
        error = None
        persisted: dict = {}
        last_write = 0.0

        def flush() -> None:
            nonlocal persisted, last_write
            if self._progress != persisted:
                self.repository.progress(task, self._progress)
                persisted = self._progress
                last_write = monotonic()

        def progress(value: dict) -> None:
            if self._cancelled():
                raise CancelledError
            with self._lock:
                self._progress = dict(value)
            if value.get("phase") != persisted.get("phase") or monotonic() - last_write >= 1:
                flush()

        try:
            from . import engine

            # A missing reader must not prevent a verified denial from becoming effective.
            # A rejection with no replacement version needs no reader reservation.
            negative = action == "review" and review is not None and review["action"] in ("reject", "revoke")
            targets = None if negative else self.publisher.capture()
            head = self.repository.head()
            if (not negative and not targets.readers) or self._cancelled():
                raise CancelledError
            if action == "rollback":
                if target is None or revision != head.revision:
                    raise RuntimeError("资料版本已变化")
                if self.intake and self.intake.urgent(decisions_only=True):
                    raise CancelledError
                report = {"candidate": self.repository.prepare_rollback(target), "complete": True}
            elif action == "review" and review is not None:
                from . import reviews

                progress({"phase": "review", "done": 0, "total": len(review["ids"])})
                report = reviews.apply(self.repository, **review, cancelled=self._cancelled)
                progress({"phase": "review", "done": len(review["ids"]), "total": len(review["ids"])})
                flush()
            else:
                def refresh(parent: int, **data) -> None:
                    if self._cancelled():
                        raise CancelledError
                    if action not in ("update", "supplement") or parent != head.active:
                        raise RuntimeError("资料检查不能提交新状态")
                    self.publisher.refresh(targets, parent, **data)

                try:
                    report = engine.run(self.repository, check=action == "check", supplement=action == "supplement",
                                        cancelled=self._cancelled,
                                        progress=progress, refresh=refresh, limits=limits)
                finally:
                    # Activation seals the report, so persist the last sample before publishing.
                    flush()
            if self._cancelled():
                raise CancelledError
            version = report.get("candidate")
            if version is not None:
                if action == "check":
                    raise RuntimeError("仅检查任务不得发布候选资料")
                if negative:
                    targets = self.publisher.capture()
                    if not targets.readers or self._cancelled():
                        raise CancelledError
                guard = {}
                if action == "rollback" and self.intake:
                    guard["activation"] = self.intake.revision_cutover
                elif review is not None and review["action"] == "approve" and self.intake:
                    from . import review_ledger

                    @contextmanager
                    def approval():
                        # Serialize the final pointer change with a sheet refusal,
                        # leaving both preload rounds free of the intake lock.
                        with self.intake.revision_cutover():
                            review_ledger.check_approval(self.repository, review["revision"])
                            yield

                    guard["activation"] = approval
                self.publisher.publish(targets, head.active, version, self._cancelled, task=task, report=report, **guard)
            if version is not None or report.get("complete"):
                result = "success"
            if not report.get("complete"):
                error = ("已发布核验通过的部分资料，请查看未完成项目" if version is not None
                         else "本轮官网检查未完成，请查看更新报告")
        except CancelledError:
            result = "interrupted" if self._stop.is_set() or self._writes.stopping else "cancelled"
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            self.log.exception("资料任务执行异常，正在核对发布状态：%s", task)
            report.setdefault("errors", []).append(error)
            if self._stop.is_set() or self._writes.stopping:
                result = "interrupted"
        finally:
            try:
                # The task may already have committed despite a lost supervisor response.
                # A detached read of pending here could refer to a subsequent rollback.
                committed = self.repository.finish(task, result, report)
                if isinstance(committed, dict) and result != "success":
                    result, report, error = "success", committed, None
                    self.log.info("已确认资料任务发布成功：%s", task)
                if result == "success" and action in ("update", "supplement") and self.intake and self.vision:
                    try:
                        from .official_understanding import enable

                        enable(self, self.repository.head().epoch)
                        self.vision.backfill.set()
                    except (OSError, ValueError, sqlite3.Error):
                        self.log.warning("已保留核验结果，官网理解任务需重新补建")
                if result == "success" and action in ("update", "supplement") and report.get("external"):
                    # The cursor is private and expendable. A failed save repeats the same work next time.
                    try:
                        from . import external

                        external.committed(self.repository, report)
                    except (OSError, ValueError, RuntimeError) as exc:
                        self.log.warning("外链进度未保存，下轮将重新核验。%s", exc)
            except Exception as exc:
                error = f"资料任务状态保存失败：{exc}"
                self.log.exception(error)
                with self._writes.condition:
                    self._writes.failed = True
            finally:
                with self._lock:
                    self._running = self._action = None
                    self._scheduled = False
                    self._error = error
                self._release(task=True)
