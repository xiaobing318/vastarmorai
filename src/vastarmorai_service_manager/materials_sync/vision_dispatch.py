"""Coalesce ready, independent work without refilling a running wave."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import time

import httpx

from . import knowledge_understand as understand
from . import vision_model as model
from . import vision_wave as wave
from .vision import _Pause, _Unreleased


def _cost(request):
    """Template allowance plus UTF-8 text and conservative vision patch counts."""
    if request.image:
        return 8192
    fields = getattr(request.generate, "keywords", {})
    if not fields:
        return 2**31  # Reject unknown shapes when the multi-slot context capacity is known.
    cost = 4096
    images = [fields.get("image")]
    for key in ("prompt", "context"):
        cost += len(fields.get(key, "").encode())
    if "fragments" in fields:
        cost += len(understand.synthesis_prompt(fields["fragments"])[0].encode())
    for name in ("overview", "detail", "fragment"):
        fragment = fields.get(name) or {}
        cost += len(fragment.get("text", "")[:4096].encode())
        images.append(fragment.get("image"))
    for image in images:
        if image:
            pixels = int.from_bytes(image[16:20]) * int.from_bytes(image[20:24])
            cost += max(4096, pixels // 256 + 1024)
    return cost


@dataclass(slots=True)
class _Ticket:
    request: wave.Request
    result: asyncio.Future
    cost: int
    revision: str


class Dispatcher:
    def __init__(self, vision):
        self.vision = vision
        self.queue = []
        self.runner = None
        self.arrived = asyncio.Event()
        self.reserved = 0

    def waiting(self):
        with self.vision._lock:
            self.vision._progress["waiting"] = max(0, len(self.queue) - self.reserved)

    async def submit(self, probe, generate, cancelled):
        if getattr(generate, "func", None) is understand.synthesize:
            prompt, local = understand.synthesis_prompt(generate.keywords["fragments"])
            if not prompt:
                if cancelled():
                    raise _Pause
                return local
        result = asyncio.get_running_loop().create_future()
        request = wave.Request(generate, lambda: result.cancelled() or cancelled())
        self.queue.append(_Ticket(request, result, _cost(request), self.vision.repository.head().revision))
        self.waiting()
        self.arrived.set()
        if not self.runner or self.runner.done():
            self.runner = asyncio.create_task(self.drain(probe))
        try:
            return await result
        except asyncio.CancelledError:
            # A cancelled owner cannot start publishing or reuse the business
            # activity probe until this wave has actually finished draining.
            await asyncio.shield(self.runner)
            raise

    @staticmethod
    def resolve(ticket, value):
        if not ticket.result.done():
            if isinstance(value, BaseException):
                ticket.result.set_exception(value)
            else:
                ticket.result.set_result(value)

    async def drain(self, probe):
        try:
            while self.queue:
                # One decoder may be preparing several pages. Use the oldest
                # item as anchor every time, then prefer peers of similar cost.
                deadline = time.monotonic() + .35
                while len(self.queue) < self.vision.capacity.width():
                    self.arrived.clear()
                    try:
                        await asyncio.wait_for(self.arrived.wait(), max(0, deadline - time.monotonic()))
                    except TimeoutError:
                        break
                first = self.queue[0]
                batch = sorted((t for t in self.queue if t.revision == first.revision),
                               key=lambda t: abs(t.cost - first.cost))[:self.vision.capacity.width()]
                with self.vision._reserve():
                    answers = await self.execute(probe, first.revision, [t.request for t in batch],
                                                 [t.cost for t in batch])
                for ticket, value in zip(batch, answers):
                    self.queue.remove(ticket)
                    self.resolve(ticket, value)
                self.waiting()
                if any(isinstance(v, BaseException) for v in answers):
                    break
        except _Unreleased:
            pass
        except (OSError, RuntimeError, httpx.HTTPError, ValueError, _Pause) as exc:
            if not isinstance(exc, _Pause):
                self.vision.scheduler.log.warning("等待重新核验推理批次 (%s)", type(exc).__name__)
        finally:
            for ticket in self.queue:
                self.resolve(ticket, _Unreleased() if self.vision.unreleased else _Pause())
            self.queue.clear()
            self.waiting()

    async def execute(self, probe, revision, requests, costs):
        vision = self.vision
        # After publication, an old ready flag can precede the index worker's
        # next poll. Yield the lease before submitting any unacknowledged prefill.
        if not vision.scheduler.embedding.vision_allowed(background=True, revision=revision):
            raise _Pause
        sampler, capacity = vision.manager.sampler, vision.capacity
        worker = await model.resident(sampler)
        expected = vision._resident
        if requests[0].generate is None:
            expected = vision._weights_worker or expected or worker
        if (not worker or worker != expected or vision.repository.head().revision != revision
                or not vision._allowed() or any(r.cancelled() for r in requests)):
            raise _Pause
        width = 0
        success = False
        try:
            async with model.connection(sampler) as client:
                rows = await model.slot_snapshot(client)
                if any(row["is_processing"] for row in rows.values()) or not await probe.ready(0):
                    raise _Pause
                width = capacity.begin(rows, costs)
                if not width:
                    if capacity.exceeds_empty_pool(rows, costs[0]):
                        # Only charge the original that cannot fit. A busy pool
                        # is a transient pause and never consumes a retry.
                        return [model.ContextOverflow("片段输入和前台预留超过模型上下文容量")]
                    raise _Pause
                self.reserved = width
                self.waiting()
                results = await wave.run(vision, probe, client, worker, revision, requests[:width],
                                         lambda snapshot: capacity.guard(snapshot, costs[:width]))
            if (vision.unreleased or await model.resident(sampler) != worker
                    or vision.repository.head().revision != revision or not vision._allowed()
                    or any(r.cancelled() for r in requests[:width])):
                raise _Unreleased if vision.unreleased else _Pause
            success = all(not isinstance(r, BaseException) for r in results)
            return results
        finally:
            self.reserved = 0
            if width:
                capacity.end(success)

    async def ocr(self, probe, revision, images):
        requests = [wave.Request(None, lambda: False, image) for image in images]
        results = await self.execute(probe, revision, requests, list(map(_cost, requests)))
        return results + [_Pause() for _ in range(len(requests) - len(results))]
