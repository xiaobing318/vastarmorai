"""Coalesce overlapping managed vector lookups without sharing search results."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Event, Lock
import time

from vastarmorai_mcp_runtime.activity import BusinessActivity

from . import embedding_client
from .config import SPECIAL_TOKEN_RESERVE, EmbeddingSettings, MaterialSettings, current_embedding
from .retrieval import Vector

_WINDOW = 0.018


@dataclass
class _Batch:
    model: EmbeddingSettings
    send: Callable
    activity: BusinessActivity
    close_at: float
    deadline_ns: int
    latest_deadline: float
    tokens: int = 0
    prompts: list[str] = field(default_factory=list)
    tickets: list[int] = field(default_factory=list)
    transport: dict[str, int] = field(default_factory=dict)
    sealed: Event = field(default_factory=Event)
    done: Event = field(default_factory=Event)
    vectors: list[Vector] | None = None
    timed_out: bool = False

    @property
    def deadline(self) -> float:
        return self.deadline_ns / 1_000_000_000

    def observe(self, event: str) -> None:
        self.transport[event + "Ns"] = time.monotonic_ns()
        if event == "sent":
            self.activity.submitted(self.tickets)

    def record(self, call: dict, position: int, *, complete: bool = True) -> None:
        call.update(batchSize=len(self.prompts), batchRow=position, physicalDeadlineNs=self.deadline_ns)
        if complete:
            call.update(self.transport)


class QueryBatches:
    """One short collection window per MCP instance. The first caller owns the HTTP request."""

    def __init__(self, materials: MaterialSettings):
        self._materials = materials
        self._lock = Lock()
        self._pending: _Batch | None = None

    def check_current(self, model: EmbeddingSettings) -> None:
        if current_embedding(self._materials) != model:
            raise ValueError("嵌入模型已更换")

    def join(self, model: EmbeddingSettings, send: Callable, prompt: str, deadline: float,
             activity: BusinessActivity, call: dict) -> Vector | None:
        # A single search never waits for potential future traffic. Unconfirmed models
        # and requests already near their deadlines retain the individual path.
        active = activity.active
        if (active < 2 or self._materials.embedding_state is None or not model.dimensions
                or not model.parallel or not model.query_batch_tokens):
            return None
        limit = min(active, embedding_client.text_batch_limit(model))
        size = len(prompt.encode())
        tokens = size + SPECIAL_TOKEN_RESERVE
        if limit < 2 or not 0 < size <= model.input_bytes or tokens > model.query_batch_tokens:
            return None

        with self._lock:
            now = time.monotonic()
            if deadline - now < 2 * _WINDOW:
                return None
            batch = self._pending
            # Bound the full spread so successive earlier arrivals cannot pull a
            # long-budget query down to a nearly exhausted peer's deadline.
            if batch and (now >= batch.close_at or model != batch.model or batch.send is not send
                          or batch.activity is not activity
                          or deadline > batch.deadline + _WINDOW or batch.latest_deadline > deadline + _WINDOW
                          or batch.tokens + tokens > model.query_batch_tokens):
                batch.sealed.set()
                batch = None
            if batch is None:
                batch = self._pending = _Batch(model, send, activity, now + _WINDOW, call["deadlineNs"], deadline)
            position = len(batch.prompts)
            batch.prompts.append(prompt)
            batch.tickets.append(call["demandSequence"])
            call["batchId"] = batch.tickets[0]
            batch.tokens += tokens
            batch.deadline_ns = min(batch.deadline_ns, call["deadlineNs"])
            batch.latest_deadline = max(batch.latest_deadline, deadline)
            if len(batch.prompts) >= limit:
                self._pending = None
                batch.sealed.set()

        if position == 0:
            try:
                batch.sealed.wait(max(0, batch.close_at - time.monotonic()))
                with self._lock:
                    if self._pending is batch:
                        self._pending = None
                # Revalidate after waiting. Never hold the queue lock during I/O.
                self.check_current(model)
                with embedding_client.observe_request(batch.observe):
                    remaining = batch.deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("合并查询已过期")
                    vectors = send(model, batch.prompts, timeout=remaining)
                # The client has already validated the index and dimension of every row.
                if time.monotonic() >= batch.deadline:
                    raise TimeoutError("合并查询已过期")
                if len(vectors) != len(batch.prompts):
                    raise ValueError("嵌入查询响应数量无效")
                batch.vectors = vectors
            except TimeoutError:
                batch.timed_out = True
                raise
            finally:
                batch.record(call, position)
                batch.done.set()
        elif not batch.done.wait(max(0, deadline - time.monotonic())):
            with self._lock:
                batch.record(call, position, complete=False)
            raise TimeoutError("等待合并查询超时")
        else:
            # Never mutate another caller's log, especially after a timeout.
            batch.record(call, position)
        if batch.timed_out or time.monotonic() >= deadline:
            raise TimeoutError("合并查询已过期")
        if batch.vectors is None:
            raise ValueError("嵌入查询未完成")
        return batch.vectors[position]
