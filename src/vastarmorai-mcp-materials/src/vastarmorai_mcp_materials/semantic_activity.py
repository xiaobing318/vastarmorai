"""Per-tool evidence and model demand for managed foreground searches."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import http.client
import time

from vastarmorai_mcp_runtime.activity import BusinessActivity

from . import embedding_client
from .config import EmbeddingSettings
from .query_batch import QueryBatches
from .records import _SemanticBudget
from .retrieval import Vector


@dataclass
class _Trace:
    activity: BusinessActivity
    batches: QueryBatches | None
    budget: _SemanticBudget | None
    calls: list[dict] = field(default_factory=list)
    scored: int = 0
    matches: set[str | tuple[str, int]] = field(default_factory=set)
    returned: int = 0

    def report(self, results: Iterable[dict] = ()) -> dict:
        # A successful HTTP response can still be discarded after scoring.
        if not self.calls:
            status = "skipped"
        elif any(call["status"] == "timeout" for call in self.calls):
            status = "timeout"
        elif self.scored and all("scoredNs" in call for call in self.calls):
            status = "scored"
        else:
            status = "fallback"
        # Document paths and private fragment identities stay inside this tool call.
        website = sum(1 for row in results if row.get("content") and row.get("relativePath") in self.matches)
        return dict(status=status, calls=self.calls, scored=self.scored, matches=len(self.matches),
                    returnedMatches=website + self.returned)


_current: ContextVar[_Trace | None] = ContextVar("semantic_activity", default=None)


@contextmanager
def capture(activity: BusinessActivity, batches: QueryBatches | None = None, *,
            budget: _SemanticBudget | None = None) -> Iterator[_Trace]:
    # AnyIO copies this context into the search worker, never into index construction.
    trace = _Trace(activity, batches, budget)
    with _current.set(trace):
        yield trace


def returned_fragment(owner: str, index: int) -> None:
    if (trace := _current.get()) and (owner, index) in trace.matches:
        trace.returned += 1


def ranked_fragments_current() -> bool:
    """Keep manual rank fusion inside the same window as the lookup and pixel checks."""
    trace = _current.get()
    if not trace or not trace.calls or not trace.budget or not trace.budget.model:
        return True
    try:
        embedding_client.check_generation(trace.budget.model)
        if trace.batches:
            trace.batches.check_current(trace.budget.model)
        now = time.monotonic_ns()
        if now < trace.calls[-1]["deadlineNs"]:
            for call in trace.calls:
                call["scoredNs"] = now
            return True
        trace.calls[-1]["status"] = "timeout"
    except (OSError, ValueError):
        trace.calls[-1]["status"] = "failed"
    trace.scored = 0
    trace.matches.clear()
    for call in trace.calls:
        call.pop("scoredNs", None)
    return False


class SemanticAttempt:
    """One ranked scope, including a possible second query within its original deadline."""

    def __init__(self, budget: _SemanticBudget | float):
        self._trace = _current.get()
        if self._trace and self._trace.budget is not None:
            budget = self._trace.budget
        self.budget = budget if isinstance(budget, _SemanticBudget) else _SemanticBudget(float("inf"), outer=budget)
        if self._trace:
            self._trace.budget = self.budget
        self._calls: list[dict] = []

    def _resolve(self, settings: EmbeddingSettings) -> None:
        """Choose one deadline before entering a batch. Never retry a failed probe."""
        budget = self.budget
        if budget.model is not None:
            if budget.model != settings:
                raise ConnectionError("查询期间嵌入模型已更换")
            return
        budget.model = settings
        if settings.worker_pid is None:
            return
        budget.probe_start_ns = time.monotonic_ns()
        until = min(budget.probe_start_ns + 50_000_000, budget.original_deadline_ns)
        try:
            pressure = embedding_client.resident_pressure(settings, until / 1_000_000_000)
        except embedding_client.GenerationChanged:
            raise
        except (OSError, http.client.HTTPException, ValueError, OverflowError):
            return
        finally:
            budget.probe_end_ns = time.monotonic_ns()
        if budget.probe_end_ns < until:
            budget.pressure = pressure

    def _record_probe(self, call: dict, shared: bool) -> None:
        # A retried scope may outlive the first attempt's trace. Retain the original evidence.
        budget = self.budget
        start, end = budget.probe_start_ns, budget.probe_end_ns
        processing, deferred = budget.pressure or (None, None)
        result = "unknown" if budget.pressure is None else ("busy" if processing or deferred else "idle")
        call.update(probeStartNs=start, probeEndNs=end, processing=processing, deferred=deferred,
                    probeResult=result, probeStatus="shared" if shared else result,
                    probeNs=0 if shared or start is None else end - start,
                    originalDeadlineNs=budget.original_deadline_ns)

    def request(self, send: Callable, settings: EmbeddingSettings, prompt: str) -> Vector:
        def infer():
            remaining = self.budget.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("向量评分超时")
            vector, = send(settings, [prompt], timeout=remaining)
            return vector

        if self._trace is None:
            return infer()

        activity = self._trace.activity
        shared = self.budget.model is not None
        call = dict(pid=settings.pid, started=settings.started, status="failed", batchSize=1, batchRow=0,
                    workerPid=settings.worker_pid, workerStarted=settings.worker_started, workerPort=settings.worker_port,
                    budgetStartNs=round(self.budget.start * 1_000_000_000),
                    deadlineNs=self.budget.deadline_ns)

        def observe(event: str) -> None:
            call[event + "Ns"] = time.monotonic_ns()
            if event == "sent":
                activity.submitted((call["demandSequence"],))

        self._trace.calls.append(call)
        self._calls.append(call)
        if time.monotonic() >= self.budget.deadline:
            self._record_probe(call, shared)
            call["status"] = "timeout"
            raise TimeoutError("向量评分超时")
        # Count from admission through native queueing and response validation.
        call["enteredNs"], call["demandSequence"] = activity.demand(1, waiting=True)
        try:
            self._resolve(settings)
            deadline = self.budget.deadline
            call["deadlineNs"] = call["physicalDeadlineNs"] = self.budget.deadline_ns
            call["batchId"] = call["demandSequence"]
            if time.monotonic() >= deadline:
                raise TimeoutError("向量评分超时")
            vector = None
            if batches := self._trace.batches:
                vector = batches.join(settings, send, prompt, deadline, activity, call)
            if vector is None:
                if batches:
                    batches.check_current(settings)
                with embedding_client.observe_request(observe):
                    vector = infer()
            embedding_client.check_generation(settings)
            if time.monotonic() >= deadline:
                raise TimeoutError("向量评分超时")
            call["status"] = "ok"
            return vector
        except TimeoutError:
            call["status"] = "timeout"
            raise
        finally:
            call["endedNs"], _ = activity.demand(-1, ticket=call["demandSequence"])
            self._record_probe(call, shared)

    def accept(self, scored: int, matches: Iterable[str | tuple[str, int]]) -> None:
        if self._trace and self._calls:
            embedding_client.check_generation(self.budget.model)
            now = time.monotonic_ns()
            if now >= self._calls[-1]["deadlineNs"]:
                raise TimeoutError("向量评分超时")
            self._trace.scored += scored
            self._trace.matches.update(matches)
            for call in self._calls:
                call["scoredNs"] = now

    def discard(self) -> None:
        if self._calls and time.monotonic() >= self.budget.deadline:
            self._calls[-1]["status"] = "timeout"
