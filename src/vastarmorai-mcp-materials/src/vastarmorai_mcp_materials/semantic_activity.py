"""Per-tool evidence and model demand for managed foreground searches."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import time

from vastarmorai_mcp_runtime.activity import BusinessActivity

from . import embedding_client
from .config import EmbeddingSettings
from .query_batch import QueryBatches
from .retrieval import Vector


@dataclass
class _Trace:
    activity: BusinessActivity
    batches: QueryBatches | None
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
def capture(activity: BusinessActivity, batches: QueryBatches | None = None) -> Iterator[_Trace]:
    # AnyIO copies this context into the search worker, never into index construction.
    trace = _Trace(activity, batches)
    with _current.set(trace):
        yield trace


def returned_fragment(owner: str, index: int) -> None:
    if (trace := _current.get()) and (owner, index) in trace.matches:
        trace.returned += 1


class SemanticAttempt:
    """One ranked scope, including a possible second query within its original deadline."""

    def __init__(self, deadline: float):
        self._deadline = deadline
        self._trace = _current.get()
        self._calls: list[dict] = []

    def request(self, send: Callable, settings: EmbeddingSettings, prompt: str) -> Vector:
        def infer():
            remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("向量评分超时")
            vector, = send(settings, [prompt], timeout=remaining)
            return vector

        if self._trace is None:
            return infer()

        activity = self._trace.activity
        call = dict(pid=settings.pid, started=settings.started, status="failed", batchSize=1, batchRow=0,
                    deadlineNs=int(self._deadline * 1_000_000_000))

        def observe(event: str) -> None:
            call[event + "Ns"] = time.monotonic_ns()
            if event == "sent":
                activity.submitted((call["demandSequence"],))

        self._trace.calls.append(call)
        self._calls.append(call)
        if time.monotonic() >= self._deadline:
            call["status"] = "timeout"
            raise TimeoutError("向量评分超时")
        # Count from admission through native queueing and response validation.
        call["enteredNs"], call["demandSequence"] = activity.demand(1, waiting=True)
        try:
            vector = None
            if batches := self._trace.batches:
                vector = batches.join(settings, send, prompt, self._deadline, activity, call)
            if vector is None:
                with embedding_client.observe_request(observe):
                    vector = infer()
            call["status"] = "ok"
            return vector
        except TimeoutError:
            call["status"] = "timeout"
            raise
        finally:
            call["endedNs"], _ = activity.demand(-1, ticket=call["demandSequence"])

    def accept(self, scored: int, matches: Iterable[str | tuple[str, int]]) -> None:
        if self._trace and self._calls:
            self._trace.scored += scored
            self._trace.matches.update(matches)
            now = time.monotonic_ns()
            for call in self._calls:
                call["scoredNs"] = now

    def discard(self) -> None:
        if self._calls and time.monotonic() >= self._deadline:
            self._calls[-1]["status"] = "timeout"
