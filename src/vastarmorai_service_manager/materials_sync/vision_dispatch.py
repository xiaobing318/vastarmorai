"""Coalesce ready, independent work without refilling a running wave."""
from __future__ import annotations

import asyncio
import base64
from contextvars import ContextVar
from dataclasses import dataclass
import time

import httpx

from . import knowledge_understand as understand
from . import vision_model as model
from . import vision_wave as wave
from .summary_policy import EmptyMaterial, MissingSummary
from .vision import _Pause, _Unreleased
from .vision_execution import capture


@dataclass(slots=True)
class _Producers:
    """Leaves of one preparation window, including readers awaiting a result."""
    count: int = 0
    arrived: asyncio.Event | None = None


_producers = ContextVar("_producers", default=None)


def producer_tasks(operations):
    """A reader awaiting its own page tasks cannot supply another request."""
    parent = _producers.get()
    group = parent or _Producers()
    with _producers.set(group):
        tasks = [asyncio.create_task(operation) for operation in operations]
    remaining = len(tasks)
    if not remaining:
        return tasks
    group.count += remaining - int(parent is not None)

    def finished(_):
        nonlocal remaining
        remaining -= 1
        # When the last child ends the parent can prepare its next stage.
        if remaining or parent is None:
            group.count -= 1
            if group.arrived:
                group.arrived.set()

    for task in tasks:
        task.add_done_callback(finished)
    return tasks


def preparation_width(width):
    # Single-lane fallback also covers unknown resource capacity.
    return width * 2 if width > 1 else width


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
    producers: _Producers | None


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

    def selection(self, purpose, count, compatible, width, reason, wait=0):
        with self.vision._lock:
            self.vision._progress.update(candidates=count, compatible=compatible, preparedWidth=width)
        self.vision.scheduler.log.debug(
            "materials-vision selection monotonic_ns=%d purpose=%s candidates=%d compatible=%d "
            "preparedWidth=%d selected=%d waitMs=%.2f reason=%s",
            time.monotonic_ns(), purpose, count, compatible, width, min(compatible, width), wait * 1000, reason)

    def delivered(self, request):
        # A normal stream completion can still be invalidated before its caller resumes.
        if identity := request.receipt.identity:
            self.vision.scheduler.log.debug(
                "materials-vision delivered monotonic_ns=%d purpose=%s wave=%d request=%d slot=%d",
                time.monotonic_ns(), request.execution.purpose, *identity)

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
        self.queue.append(_Ticket(request, result, _cost(request), _producers.get()))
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
        except Exception as exc:
            if expired():
                raise _Pause from None
            if _completed(exc):
                self.delivered(request)
            raise
        # The consumer may wake after a policy change, even after a successful wave.
        if expired():
            raise _Pause
        self.delivered(request)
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
                start = time.monotonic()
                deadline = start + .35
                key = execution.batch()

                def compatible():
                    return [t for t in self.queue if t.request.execution.batch() == key]

                def target():
                    return capacity.width(execution.purpose, channel=execution.channel)

                group = first.producers
                reason = "width"
                while len(compatible()) < target() and not first.request.cancelled():
                    if group:
                        # Include incompatible tickets. Their readers cannot
                        # prepare another stage until this queue makes progress.
                        if sum(t.producers is group for t in self.queue) >= group.count:
                            reason = "ready"
                            break
                        group.arrived = self.arrived
                    self.arrived.clear()
                    try:
                        await asyncio.wait_for(self.arrived.wait(), max(0, deadline - time.monotonic()))
                    except TimeoutError:
                        reason = "deadline"
                        break
                peers, width = compatible(), target()
                self.selection(execution.purpose, len(self.queue), len(peers), width,
                               reason if width else "paused", time.monotonic() - start)
                batch = sorted(peers, key=lambda t: abs(t.cost - first.cost))[:width]
                if not batch:
                    raise _Pause
                try:
                    with self.vision._reserve(revision=execution.revision):
                        answers = await self.execute(probe, execution.revision, [t.request for t in batch],
                                                     [t.cost for t in batch])
                except _Pause:
                    if first.request.policy_changed() and self.vision._allowed():
                        continue
                    raise
                for ticket, value in zip(batch, answers):
                    if isinstance(value, wave.Deferred):
                        # Leave the ticket in its original queue position. Raising
                        # _Pause here would also cancel the owner's surviving work.
                        continue
                    self.queue.remove(ticket)
                    self.resolve(ticket, value)
                self.waiting()
                settled = [v for v in answers if not isinstance(v, wave.Deferred)]
                # Deliver completed work before pausing the unsubmitted tail.
                if not settled or not all(map(_completed, settled)) or getattr(probe, "native_queue", False) is True:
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
        if not requests or not vision.scheduler.embedding.vision_allowed(background=True, revision=revision):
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
        deferred = False
        lease = None
        verified = False
        wave_id = 0
        try:
            async with model.connection(target) as client:
                sampled_ns = time.monotonic_ns()
                rows = await model.slot_snapshot(client)
                if len(rows) != getattr(vision, "_verified_parallel", len(rows)):
                    raise _Pause
                model.observe_slots(vision, worker, rows)
                if not await probe.ready(0) or getattr(probe, "native_queue", False) is True:
                    raise _Pause
                busy = {slot for slot, row in rows.items() if row["is_processing"]}
                available = sorted(rows.keys() - busy, reverse=True)
                candidate = min(len(available), len(costs),
                                capacity.width(execution.purpose, channel=execution.channel))
                if not candidate:
                    raise _Pause
                if getattr(probe, "supports_shared", False) is True:
                    wave_id = sampled_ns
                    slots = await probe.reserve_wave(wave_id, target.name, worker, len(rows), available, candidate)
                    if (not slots or getattr(probe, "native_queue", False) is True
                            or len(slots) > candidate or len(set(slots)) != len(slots)
                            or not set(slots).issubset(available) or not busy <= probe.foreground_slots):
                        raise _Pause
                    available = slots
                elif busy:
                    raise _Pause
                width = capacity.begin(rows, costs[:len(available)], purpose=execution.purpose,
                                       channel=execution.channel, slots=available)
                if not width:
                    if (capacity.width(execution.purpose, channel=execution.channel)
                            and capacity.exceeds_empty_pool(rows, costs[0])):
                        # Only charge the original that cannot fit. A busy pool
                        # is a transient pause and never consumes a retry.
                        return [model.ContextOverflow("片段输入和前台预留超过模型上下文容量")]
                    raise _Pause
                self.reserved = width
                self.waiting()
                if wave_id:
                    if width < len(available) and not await probe.trim_wave(wave_id, available[width:]):
                        raise _Pause
                    lease = wave.Lease(wave_id, available[:width], set(rows))

                    def remaining(snapshot, check):
                        # A returned slot may already have been reused by the
                        # foreground. Only charge held slots for our growth.
                        kept = [(s, c) for s, c in zip(lease.slots, costs) if s in lease.held]
                        return check(snapshot, [c for _, c in kept], slots=[s for s, _ in kept])

                    lease.admission = lambda snapshot: remaining(snapshot, capacity.can_submit)

                def guard(snapshot):
                    if not lease:
                        return capacity.guard(snapshot, costs[:width])
                    return not lease.held or remaining(snapshot, capacity.guard)

                results = await wave.run(vision, probe, client, worker, revision, requests[:width], guard,
                                         **({"lease": lease} if lease else {}))
            review = execution.purpose == "public_review"
            verified = not vision.unreleased and await model.resident(target) == worker
            if (not verified or capacity.changed()
                    or vision.repository.head().revision != revision
                    or vision._block_reason(ongoing_review=review, ongoing_wave=True)
                    or any(r.cancelled() for r in requests[:width])):
                raise _Unreleased if vision.unreleased else _Pause
            success = all(map(_completed, results))
            deferred = not success and all(_completed(r) or isinstance(r, wave.Deferred) for r in results)
            return results
        finally:
            self.reserved = 0
            try:
                if width:
                    if lease and lease.failure:
                        capacity.end(False, failure=True)
                    elif deferred:
                        capacity.end(False, deferred=True)
                    else:
                        capacity.end(success)
            finally:
                if wave_id:
                    # A failed final identity check invalidates the free list.
                    # Only an unresolved producer permanently blocks both pools.
                    await probe.release_wave(wave_id, abandon=vision.unreleased,
                                             invalidate=lease is not None and not verified and not vision.unreleased)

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
        self.selection("ocr", len(requests), len(requests),
                       vision.capacity.width("ocr", channel="transcription"), "ready")
        results = await self.execute(probe, revision, requests, list(map(_cost, requests)))
        for item, result in zip(requests, results):
            if _completed(result):
                self.delivered(item)
        return results + [_Pause() for _ in range(len(requests) - len(results))]
