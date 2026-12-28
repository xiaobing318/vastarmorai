"""Serialize submitted document reviews with the existing background vision worker."""

from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import contextmanager, nullcontext
from functools import partial
import time

from . import catalog, review_guidance as guidance, review_ledger as ledger, review_sheets as sheets
from .vision import _Pause, _Unreleased


class Worker:
    """A single active sheet, with no write transaction held while a model is running."""

    def __init__(self, vision):
        self.vision = vision
        self.scheduler = vision.scheduler
        self.repository = self.scheduler.repository
        self.ready = self.scheduler.reviews_ready
        self._next_sweep = 0.
        self.intake = getattr(self.scheduler, "intake", None)
        self._clear_generation = None
        self.current = None
        self._reset()

    def _reset(self):
        self.current = self.plan = self.processor = None
        self.resident = None
        self.guides = {}
        self.verified = {}
        self.attempts = 0
        self.next_attempt = 0

    def urgent(self):
        """Check persistent work after restart or a new admission. Never poll SQLite in a model callback."""
        if self.intake is not None:
            issued = self.intake.urgent_generation
            if issued != self._clear_generation:
                with self.scheduler.knowledge_work():
                    if self.intake.urgent():
                        return True
                self._clear_generation = issued
        return False

    def _interrupted(self):
        return self.current is not None and self.current.id == getattr(self.scheduler, "interrupted_review", None)

    def _cancelled(self):
        return (self.scheduler._cancelled() or self.vision._stop.is_set()
                or self._interrupted()
                or self.intake is not None and self._clear_generation != self.intake.urgent_generation)

    def _cutover(self, *, safety_owner=None):
        return self.intake.review_cutover(safety_owner=safety_owner) if self.intake is not None else nullcontext()

    def _check(self, *, restricting=False):
        if not restricting and self._cancelled():
            raise CancelledError
        if (self.repository.head().revision != self.plan.revision
                or self.policy != sheets.policy(self.vision)
                or self.resident is not None and (self.resident != self.vision._resident
                                                    or not restricting and not self.vision.current())):
            raise catalog.StaleRevision("审核单的证据或推理策略已变化")

    def _begin(self):
        op = self.current
        self.processor = sheets.processor(op.sheet)
        self.policy = sheets.policy(self.vision)
        items = ledger.read(self.repository, op)
        ledger.validate(self.scheduler, op, items)
        self.guides = {k: row["guide"] for k, row in items.items() if row["choice"] == "guide"}
        decisions = {k: row["choice"] for k, row in items.items()}
        # Only a refusal can rewrite an existing stamp before the final publication.
        guard = self._cutover() if "original" in decisions.values() else nullcontext()
        with guard:
            revision, self.plan = self.processor.begin(self.repository, version=op.version, revision=op.revision,
                                                       decisions=decisions, cancelled=self._cancelled)
        if revision != self.plan.revision or self.plan.positions.keys() != self.guides.keys():
            raise catalog.StaleRevision("审核位置不匹配")
        if revision != op.revision:
            ledger.retire(self.repository, op.revision)
        for key, position in self.plan.positions.items():
            position["guideRevision"] = sheets.digest([op.id, op.digest, key, self.guides[key], revision,
                                                       position, self.policy])
        self._check()

    @contextmanager
    def _receipt(self, transition=None):
        # The supervisor enters this guard after both preloads and before
        # opening the write transaction. No private operation body crosses it.
        with self._cutover():
            self._check()
            yield ledger.Cutover(self.current.id, self.current.digest, self.plan.revision, transition)

    def _publish(self):
        self._check()
        scheduler, repo, publisher = self.scheduler, self.repository, self.scheduler.publisher
        kwargs = dict(plan=self.plan, guided=self.verified, cancelled=self._cancelled)
        if sheets.origin(self.current.sheet) == "manual":
            def intent(sources, *_):
                return partial(self._receipt, self.processor.transition(self.plan, sources))

            self.processor.finish(repo, publisher, **kwargs, intent=intent)
        else:
            targets = publisher.capture()
            result = self.processor.finish(repo, **kwargs)
            candidate = result.get("candidate")
            if candidate is None:
                from .schema import writer
                from vastarmorai_mcp_materials import database

                with self._receipt() as marker, writer(repo.path) as db:
                    ledger.finish(db, marker, database.read_head(db))
            else:
                try:
                    publisher.publish(targets, self.plan.version, candidate, self._cancelled, task=None,
                                      report=result, activation=self._receipt)
                except BaseException:
                    repo.discard(candidate)
                    raise
        if ledger.status(repo, self.current.owner, self.current.id)["state"] != "done":
            raise RuntimeError("审核发布没有回执")
        if getattr(scheduler, "vision", None):
            self.vision.ocr_changed.set()

    async def _infer(self, probe, key):
        self._check()
        if not self.vision.current():
            await self.vision.prepare(probe)
            self._check()
        self.resident = self.vision._resident

        def interrupted():
            if self.policy != sheets.policy(self.vision) or self.resident != self.vision._resident:
                raise catalog.StaleRevision("审核单的模型或推理策略已变化")
            return self._cancelled()

        read = partial(self.processor.fragment, self.repository, self.plan, key)
        try:
            proposal = await guidance.generate(self.vision, probe, read, self.guides[key],
                                               self.plan.positions[key], interrupted)
        except guidance.Unsafe as exc:
            # This read already owns a lifecycle lease. A stop request must not
            # interrupt a safety hold whose same-revision write is still valid.
            owner = self.plan.document if sheets.origin(self.current.sheet) == "manual" else ""
            with self._cutover(safety_owner=owner):
                self._check(restricting=True)
                options = {"intake": self.intake} if owner else {}
                self.processor.unsafe(self.repository, self.plan, key, exc.verdict, **options)
            raise
        self._check()
        guidance.check(self.plan.positions[key], proposal)
        self.verified[key] = proposal
        self.attempts = 0

    def _fail(self, message):
        ledger.fail(self.repository, self.current, message)
        self._reset()

    async def step(self, probe) -> bool:
        """Never let a paused inference spend retries or a delayed retry prevent unrelated work."""
        if time.monotonic() >= self._next_sweep:
            self._next_sweep = time.monotonic() + 60
            with self.scheduler.knowledge_work():
                ledger.sweep(self.repository)
        if not self.current and not self.ready.is_set():
            return False
        if self.urgent():
            return False
        if self._interrupted():
            with self.scheduler.knowledge_work():
                self._fail("已优先受理拒绝操作，请刷新资料后重新核对。已生效的限制仍然保留")
        if time.monotonic() < self.next_attempt:
            return False
        try:
            if self.plan is None:
                with self.scheduler.knowledge_work(publish=True):
                    if not self.current:
                        self.ready.clear()
                        self.current = ledger.take(self.repository)
                        if not self.current:
                            return False
                        self.ready.set()
                    self._begin()
            else:
                # A completed withdrawal retires a paused sheet even with no model available.
                self._check()
            todo = next((key for key in self.guides if key not in self.verified), None)
            if todo is not None:
                if not self.vision._allowed():
                    raise _Pause
                with self.scheduler.knowledge_work():
                    await self._infer(probe, todo)
                if len(self.guides) != len(self.verified):
                    return True
            with self.scheduler.knowledge_work(publish=True):
                self._publish()
            self._reset()
        except (CancelledError, _Pause, _Unreleased):
            raise
        except guidance.Retry:
            if self._cancelled():
                raise CancelledError from None
            if self.attempts < 3:
                self.next_attempt = time.monotonic() + (1, 5, 30)[self.attempts]
                self.attempts += 1
            else:
                self._fail("重新理解连续失败，请稍后重新核对。已生效的限制仍然保留")
        except guidance.Unconfirmed:
            self._fail("原件或独立复核不支持新的理解，已隔离本次建议。已生效的限制仍然保留")
        except catalog.StaleRevision:
            self._fail("审核资料、证据、权限或模型已变化，请重新核对。已生效的限制仍然保留")
        except Exception as exc:
            if not self.current:
                self.ready.set()
                raise
            self.scheduler.log.warning("资料审核未能完成 (%s)", type(exc).__name__)
            self._fail("审核没有完成，请核对原件后重试。已生效的限制仍然保留")
        return True
