"""Coalesce ready, independent work without refilling a running wave."""
from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import time

import httpx

from . import knowledge_understand as understand
from . import vision_model as model
from . import vision_wave as wave
from .summary_policy import EmptyMaterial, MissingSummary
from .vision import _Pause, _Unreleased
from .vision_execution import capture


def _completed(result):
    """A confirmed skip or missing summary only affects its own position."""
    return not isinstance(result, BaseException) or isinstance(result, (EmptyMaterial, MissingSummary))


def _cost(request):
    """Template allowance plus UTF-8 text and conservative vision patch counts."""
    if request.image:
        prefix = "data:image/png;base64,"
        if request.image.startswith(prefix):
            header = base64.b64decode(request.image[len(prefix):len(prefix) + 32], validate=True)
            pixels = int.from_bytes(header[16:20]) * int.from_bytes(header[20:24])
            return 4096 + max(4096, pixels // 256 + 1024)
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
        if isinstance(fragment, bytes):
            images.append(fragment)
        else:
            text = fragment.get("text", "")
            cost += len((text if getattr(request.generate, "purpose", "") == "validity" else text[:4096]).encode())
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


def _new_batch(queue):
    additions = getattr(queue, "additions", 0)
    return lambda: getattr(queue, "additions", 0) != additions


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

    async def submit(self, probe, generate, cancelled, *, execution, policy_changed, queue_changed):
        added = _new_batch(self.vision.scheduler.intake)
        if getattr(generate, "func", None) is understand.synthesize:
            prompt, local = understand.synthesis_prompt(generate.keywords["fragments"])
            if not prompt:
                if cancelled() or queue_changed() or added() or policy_changed():
                    raise _Pause
                return local
        result = asyncio.get_running_loop().create_future()

        def interrupted():
            return result.cancelled() or queue_changed() or added() or cancelled() or policy_changed()

        def expired():
            return (interrupted() or self.vision.repository.head().revision != execution.revision
                    or not self.vision.current(execution.purpose) or not execution.matches(generate))

        request = wave.Request(generate, interrupted, policy_changed=policy_changed, queue_changed=queue_changed,
                               batch_added=added,
                               ticket_cancelled=result.cancelled, caller_cancelled=cancelled, execution=execution)
        self.queue.append(_Ticket(request, result, _cost(request)))
        self.waiting()
        self.arrived.set()
        if not self.runner or self.runner.done():
            self.runner = asyncio.create_task(self.drain(probe))
        try:
            value = await result
        except asyncio.CancelledError:
            # A cancelled owner cannot start publishing or reuse the business
            # activity probe until this wave has actually finished draining.
            await asyncio.shield(self.runner)
            raise
        except (_Pause, _Unreleased):
            raise
        except Exception:
            if expired():
                raise _Pause from None
            raise
        # The consumer may wake after a policy change, even after a successful wave.
        if expired():
            raise _Pause
        return value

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
                for ticket in tuple(self.queue):
                    if ticket.request.policy_changed():
                        self.queue.remove(ticket)
                        self.resolve(ticket, _Pause())
                if not self.queue:
                    break
                first = self.queue[0]
                execution = first.request.execution
                capacity = self.vision.capacity
                deadline = time.monotonic() + .35
                while len(self.queue) < capacity.width(execution.purpose) and not first.request.cancelled():
                    self.arrived.clear()
                    try:
                        await asyncio.wait_for(self.arrived.wait(), max(0, deadline - time.monotonic()))
                    except TimeoutError:
                        break
                batch = sorted((t for t in self.queue if t.request.execution.batch() == execution.batch()),
                               key=lambda t: abs(t.cost - first.cost))[:capacity.width(execution.purpose)]
                try:
                    with self.vision._reserve():
                        answers = await self.execute(probe, execution.revision, [t.request for t in batch],
                                                     [t.cost for t in batch])
                except _Pause:
                    if first.request.policy_changed() and self.vision._allowed():
                        continue
                    raise
                for ticket, value in zip(batch, answers):
                    self.queue.remove(ticket)
                    self.resolve(ticket, value)
                self.waiting()
                if not all(map(_completed, answers)):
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
        target, capacity = vision.target, vision.capacity
        worker = await model.resident(target)
        execution = requests[0].execution
        if (any(r.execution.batch() != execution.batch() for r in requests)
                or execution.revision != revision or not worker or worker != vision._resident
                or vision.repository.head().revision != revision
                or not vision._allowed() or any(r.cancelled() or not r.execution.matches(r.generate, r.image)
                                                for r in requests)):
            raise _Pause
        width = 0
        success = False
        try:
            async with model.connection(target) as client:
                rows = await model.slot_snapshot(client)
                model.observe_slots(vision, worker, rows)
                if any(row["is_processing"] for row in rows.values()) or not await probe.ready(0):
                    raise _Pause
                width = capacity.begin(rows, costs, purpose=execution.purpose)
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
            review = execution.purpose == "public_review"
            if (vision.unreleased or await model.resident(target) != worker
                    or vision.repository.head().revision != revision
                    or vision._block_reason(ongoing_review=review, ongoing_wave=True)
                    or any(r.cancelled() for r in requests[:width])):
                raise _Unreleased if vision.unreleased else _Pause
            success = all(map(_completed, results))
            return results
        finally:
            self.reserved = 0
            if width:
                capacity.end(success)

    async def ocr(self, probe, revision, images, *, positions=None):
        vision = self.vision
        queue = getattr(vision.scheduler, "intake", None)
        generation = getattr(queue, "generation", None)
        added = _new_batch(queue)

        def changed():
            return queue is not None and queue.generation != generation

        def request(image, position):
            execution = capture(vision, revision, None, image, position=position)

            def stale():
                return vision.superseded(execution)

            return wave.Request(None, lambda: changed() or added() or stale(), image, policy_changed=stale,
                                batch_added=added,
                                queue_changed=changed, caller_cancelled=lambda: False, execution=execution)

        if not images:
            return []
        if positions is None:
            positions = [None] * len(images)
        requests = [request(image, position) for image, position in zip(images, positions, strict=True)]
        results = await self.execute(probe, revision, requests, list(map(_cost, requests)))
        return results + [_Pause() for _ in range(len(requests) - len(results))]
