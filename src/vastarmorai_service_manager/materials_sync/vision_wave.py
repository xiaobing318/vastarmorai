"""Dispatch a fixed group on distinct private slots, with one foreground monitor and drain."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
import time

import httpx

from . import vision_model as model
from .activity import ActivityProbe
from .summary_policy import EmptyMaterial, MissingSummary
from .vision import UNRELEASED_REASON, _Pause, _Unreleased, mark_unreleased
from .vision_execution import Execution


_DRAIN = 5.0
_POLL = 0.05
_POLICY_WAIT = 2.0


class _Superseded(Exception):
    """This lane never submitted. A sibling may still need to establish ownership."""


class Deferred(_Pause):
    """Retry this ticket in a later wave, after its original reservation has ended."""


@dataclass(slots=True)
class Lease:
    """Ordered slots for this fixed group. Shrinking it must never reassign an input."""
    wave: int
    slots: list[int]
    pool: set[int]
    held: set[int] = field(init=False)
    failure: bool = False
    admission: Callable[[dict], bool] | None = None

    def __post_init__(self):
        self.held = set(self.slots)


@dataclass(slots=True)
class Receipt:
    """Carry only the outbound identity through the dispatcher's final checks."""
    identity: tuple[int, int, int] | None = None


@dataclass(frozen=True, slots=True)
class Request:
    generate: Callable | None
    cancelled: Callable[[], bool]
    image: str = ""
    policy_changed: Callable[[], bool] | None = None
    queue_changed: Callable[[], bool] | None = None
    ticket_cancelled: Callable[[], bool] | None = None
    caller_cancelled: Callable[[], bool] | None = None
    execution: Execution | None = None
    batch_added: Callable[[], bool] | None = None
    receipt: Receipt = field(default_factory=Receipt, compare=False)


@dataclass(slots=True)
class _Lane:
    index: int
    slot: int
    execution: Execution
    request: int
    previous: int | None
    input_digest: str = ""
    task: asyncio.Task | None = None
    observed: int | None = None
    authorized_ns: int = 0
    until_ns: int = 0
    submitted_ns: int = 0
    submitted: bool = False
    signalled: bool = False
    streaming: bool = False
    complete: bool = False
    terminal: bool = False
    signal_ns: int = 0
    sample_ns: int = 0
    sampled_ns: int = 0
    samples: int = 0
    accepted_ns: int = 0
    late_busy: bool = False
    changed_idle: bool = False

    @property
    def purpose(self):
        return self.execution.purpose

    @property
    def accepted(self):
        return bool(self.accepted_ns)

    def observe(self, row: dict, cancelling: bool, admit_ns: int) -> None:
        # An SSE completion ID is unrelated to the server's numeric task ID.
        # Only use this nonce to detect reuse of a previously observed slot.
        current = row.get("id_task")
        if self.observed is not None and self.observed != current:
            raise _Unreleased
        if not row["is_processing"] and self.observed is None and current != self.previous:
            # An idle slot may expose task_prev. A later busy task cannot prove it was ours.
            self.changed_idle = True
        if row["is_processing"]:
            if current is None or current == self.previous or self.changed_idle:
                raise _Unreleased
            self.observed = current
            if cancelling:
                self.late_busy = not self.accepted
            elif (self.signalled and self.submitted and self.sampled_ns and self.task and not self.task.done()
                  and not self.accepted):
                now = time.monotonic_ns()
                if not admit_ns or now < admit_ns:
                    self.accepted_ns = now


class _Wave:
    def __init__(self, vision, probe, client, worker, revision, requests, guard, lease=None):
        self.vision, self.probe, self.client = vision, probe, client
        self.worker, self.revision, self.guard = worker, revision, guard
        self.requests = requests
        self.results = [_Pause() for _ in requests]
        self.lease = lease
        self.wave = lease.wave if lease else time.monotonic_ns()
        self.last_idle = time.monotonic()
        self.lanes: dict[int, _Lane] = {}
        self.sealed = False
        self.returns: set[int] = set()
        self.returned: set[int] = set()
        self.slots = lease.slots if lease else []
        self.latest = {}
        self.changed = asyncio.Event()
        self.ready = asyncio.Event()
        self.failed = asyncio.Event()
        self.uncertain = ""
        self.trigger = ""
        self.cancel_ns = 0
        self.phase = "cancel"
        self.quiet = 0
        self.release_reads = self.first_quiet_ns = self.both_quiet_ns = 0
        self.residency = "unchecked"
        self.queue = "unchecked"
        self.managed = any(r.policy_changed is not None for r in requests)
        self.invalidated = False
        self.policy_changed = self.batch_added = False
        self.pause_ns = self.idle_ns = self.deadline_ns = 0
        self.confirm_until = 0.0
        self.policy_timer = None
        self.policy_stop = asyncio.Event()
        self.queue_changed = self.caller_cancelled = self.ticket_cancelled = False
        self.foreground = self.hard_cancel = False
        self.admit_ns = 0

    def trace(self, lane, event):
        stamp = lane.authorized_ns if event == "authorized" else time.monotonic_ns()
        if event == "submitted":
            stamp = lane.submitted_ns
        self.vision.scheduler.log.debug(
            "materials-vision %s monotonic_ns=%d purpose=%s wave=%d request=%d slot=%d elapsedMs=%.2f "
            "channel=%s acceptedNs=%d pressureNs=%d authorizedNs=%d submittedNs=%d nativeTask=%d "
            "workerPid=%d workerStarted=%s",
            event, stamp, lane.purpose, self.wave, lane.request, lane.slot,
            (stamp - lane.request) / 1e6, lane.execution.channel, lane.accepted_ns,
            self.probe.pressure_ns if self.lease and self.probe.pressure_ns >= self.wave else 0,
            lane.authorized_ns, lane.submitted_ns, lane.observed if lane.observed is not None else -1,
            self.worker[1], self.worker[2],
        )

    def status(self):
        active = [dict(request=i.request, slot=i.slot, purpose=i.purpose, streaming=i.streaming, accepted=i.accepted,
                       channel=i.execution.channel, submitted=i.submitted, acceptedNs=i.accepted_ns,
                       stage=i.execution.stage, generation=i.execution.generation,
                       effort=i.execution.effort or "webui-max", input=i.input_digest,
                       execution=i.execution.execution, position=i.execution.position,
                       revision=i.execution.revision, calibration=i.execution.calibration)
                  for i in self.lanes.values() if not i.complete]
        resumed = self.vision._progress["resumed"] + int(self.vision._resume)
        self.vision._resume = False
        self.vision._report("processing" if active else "waiting", resumed=resumed, wave=self.wave,
                            width=len(self.requests), active=len(active), requests=active,
                            parallelSubmitted=sum(i["submitted"] for i in active),
                            purpose=active[0]["purpose"] if active else "",
                            streaming=any(i["streaming"] for i in active))

    async def invoke(self, lane, item):
        finished = False

        def defer():
            lane.submitted = False
            self.sealed = True
            self.limit_dispatch()
            raise _Superseded

        def admitted():
            return (self.vision.capacity.authorized()
                    and (not self.lease.admission or self.lease.admission(self.latest)))

        async def authorize():
            if (lane.authorized_ns or not self.check_gate() or not self.permitted(lane.slot)
                    or not lane.execution.matches(item.generate, item.image)):
                raise _Superseded
            if not admitted():
                defer()
            grant = await self.probe.authorize_wave(self.wave, lane.slot)
            if not grant:
                defer()
            lane.authorized_ns, lane.until_ns = grant
            self.trace(lane, "authorized")
            # No yield between these final checks and handing the encoded
            # body to HTTPX. A lost grant is never retried in this wave.
            if (self.cancel_ns or asyncio.current_task().cancelling() or not model.alive(self.worker)
                    or not admitted() or time.monotonic_ns() >= lane.until_ns):
                defer()

        def update(event):
            nonlocal finished
            if event in ("submitted", "rejected", "finished"):
                if event == "submitted" and (self.lease or item.policy_changed):
                    if (not self.check_gate() or not self.permitted(lane.slot)
                            or not self.lease and not lane.execution.matches(item.generate, item.image)):
                        raise _Superseded
                lane.submitted = event == "submitted"
                finished = lane.terminal = event == "finished"
                if self.lease and event != "submitted":
                    self.lease.held.discard(lane.slot)
                return
            lane.signal_ns = lane.signal_ns or time.monotonic_ns()
            lane.signalled = True
            if event == "streaming":
                lane.streaming = True
            self.changed.set()
            self.trace(lane, event)
            self.status()

        def outbound(level, wire_digest):
            execution = lane.execution
            submitted = time.monotonic_ns()
            try:
                sent = self.vision.outbound(execution, level, lane.until_ns)
            except _Pause:
                lane.submitted = False
                self.check_gate()
                raise _Superseded from None
            if sent is None:
                defer()
            lane.input_digest = wire_digest
            if item.generate is not None and hasattr(item.generate, "keywords"):
                item.generate.effort = execution.effort
                item.generate.input_digest = wire_digest
                item.generate.execution = execution.execution
            lane.submitted_ns = submitted
            item.receipt.identity = (self.wave, lane.request, lane.slot)
            asyncio.get_running_loop().call_soon(log_send, level, wire_digest, sent)

        def log_send(level, wire_digest, sent):
            execution = lane.execution
            # Keep the status lock and logging outside the handoff window.
            if lane.submitted and not lane.complete and not self.cancel_ns:
                self.status()
            self.trace(lane, "submitted")
            self.vision.scheduler.log.debug(
                "materials-vision outbound model=%s purpose=%s reasoning=%s monotonic_ns=%d "
                "wave=%d request=%d slot=%d field=%s stage=%s generation=%d revision=%s input=%s execution=%s "
                "position=%s calibration=%s", self.vision.target.name, lane.purpose, level, sent,
                self.wave, lane.request, lane.slot, "present" if execution.effort else "omitted",
                execution.stage, execution.generation, execution.revision, wire_digest, execution.execution,
                execution.position, execution.calibration,
            )

        try:
            if (self.lease or item.policy_changed) and (not self.check_gate() or not self.permitted(lane.slot)):
                raise _Superseded
            with model.reasoning(lane.execution, lambda: update("streaming"), observe=update, outbound=outbound,
                                 authorize=authorize if self.lease else None):
                if item.generate is not None:
                    try:
                        result = await item.generate(self.client, lane.slot)
                    except (EmptyMaterial, MissingSummary) as outcome:
                        # Only a normally terminated stream can settle an input without stopping siblings.
                        if not finished:
                            raise model.InvalidImage("未确认模型完整响应") from None
                        result = outcome
                else:
                    result = await model.transcribe(self.client, item.image, lane.slot)
        except _Superseded:
            lane.complete = True
            if self.lease:
                self.trace(lane, "released")
                self.status()
        except asyncio.CancelledError:
            self.failed.set()
            raise
        except Exception as exc:
            if self.lease and isinstance(exc, (TimeoutError, httpx.HTTPError, OSError)):
                self.lease.failure = True
            if isinstance(exc, TimeoutError):
                exc = ValueError("模型未持续返回有效推理或正文") if item.generate else model.InvalidImage()
            self.results[lane.index] = exc
            self.failed.set()
        else:
            self.results[lane.index] = result
            lane.complete = True
            self.trace(lane, "complete")
            self.status()
        finally:
            if self.lease and lane.complete:
                self.lease.held.discard(lane.slot)
            self.changed.set()

    def limit_dispatch(self):
        """Seal excess reservations without interrupting any submitted stream."""
        if not self.probe.shared or self.probe.wave != self.wave:
            self.pause("lease")
        # Once unpinned traffic is admitted, this wave's original snapshot
        # can no longer identify a free slot for another background request.
        limit = 0 if self.sealed or self.probe.native_queue else self.probe.limit
        held = self.lease.held
        if len(held) <= limit:
            return
        for index in reversed(range(len(self.slots))):
            slot = self.slots[index]
            lane = self.lanes.get(slot)
            if slot not in held or lane and (lane.submitted or lane.terminal):
                continue
            held.remove(slot)
            self.returns.add(slot)
            self.results[index] = Deferred()
            self.changed.set()
            if len(held) <= limit:
                break

    async def return_slots(self):
        """Coalesce unused reservations and independently proven idle lanes."""
        if not self.returns or self.probe.native_queue:
            return
        slots, self.returns = sorted(self.returns), set()
        self.returned.update(slots)
        if not await self.probe.trim_wave(self.wave, slots):
            self.sealed = True
            self.limit_dispatch()
            return
        for slot in slots:
            if lane := self.lanes.get(slot):
                self.trace(lane, "returned")

    def permitted(self, slot):
        if not self.lease:
            return True
        self.limit_dispatch()
        return slot in self.lease.held

    def dispatch(self, rows):
        if not self.check_gate():
            return
        index = len(self.lanes)
        item = self.requests[index]
        slot = self.slots[index]
        if not self.permitted(slot) or rows[slot]["is_processing"]:
            return
        lane = _Lane(index, slot, item.execution, time.monotonic_ns(), rows[slot].get("id_task"))
        self.lanes[slot] = lane
        self.vision._dispatches += 1
        self.trace(lane, "dispatch")
        self.status()
        lane.task = asyncio.create_task(self.invoke(lane, item))

    def policy_log(self, event):
        for lane in self.lanes.values():
            self.vision.scheduler.log.debug(
                "materials-vision-policy event=%s wave=%d request=%d slot=%d eventNs=%d submitted=%d accepted=%d "
                "policyChanged=%d queueChanged=%d callerCancelled=%d ticketCancelled=%d hardCancel=%d "
                "deadlineNs=%d resultDiscarded=%d normalTerminal=%d signalNs=%d sampleNs=%d sampledNs=%d "
                "acceptedNs=%d pauseNs=%d cancelNs=%d foreground=%d lastIdleNs=%d purpose=%s batchAdded=%d "
                "admissionDeadlineNs=%d",
                event, self.wave, lane.request, lane.slot, time.monotonic_ns(), lane.submitted, lane.accepted,
                self.policy_changed, self.queue_changed, self.caller_cancelled, self.ticket_cancelled, self.hard_cancel,
                self.deadline_ns, event == "discarded", lane.terminal and lane.complete,
                lane.signal_ns, lane.sample_ns, lane.sampled_ns, lane.accepted_ns, self.pause_ns, self.cancel_ns,
                self.foreground, self.idle_ns, lane.purpose, self.batch_added, self.admit_ns)

    def pause(self, reason):
        if self.lease and reason == "capacity":
            self.lease.failure = True
        self.trigger = self.trigger or reason
        self.foreground |= reason in ("activity", "other-slot")
        self.hard_cancel = True
        raise _Pause

    def expire_policy(self):
        self.trigger = self.trigger or "policy-timeout"
        self.policy_stop.set()

    def unconfirmed(self):
        return any(lane.submitted and not lane.accepted and not lane.complete and lane.task and not lane.task.done()
                   for lane in self.lanes.values())

    def check_gate(self, *, ongoing=False):
        # Another monitor can already have stopped the wave while a revision
        # read was pending. Seal both dispatch and POST before run() wakes up.
        if self.hard_cancel and not ongoing:
            return False
        # Registering a private backfill cannot invalidate a running public review.
        # New dispatches and all real publications still use the full exclusion gate.
        review = ongoing and bool(self.lanes) and all(i.purpose == "public_review" for i in self.lanes.values())
        reason = self.vision._block_reason(ongoing_review=review, ongoing_wave=bool(self.lanes))
        if self.managed and not reason and not self.vision.scheduler.embedding.vision_allowed(
                background=True, revision=self.revision):
            reason = "index-revision"
        # A policy change must never short-circuit observation of an independent stop.
        self.queue_changed |= any(r.queue_changed and r.queue_changed() for r in self.requests)
        self.ticket_cancelled |= any(r.ticket_cancelled and r.ticket_cancelled() for r in self.requests)
        self.caller_cancelled |= any((r.caller_cancelled or r.cancelled)() for r in self.requests)
        hard = bool(reason or self.queue_changed or self.ticket_cancelled or self.caller_cancelled)
        # Yield to pure additions like a settings change. Never grant this
        # grace to a revoked claim, a replacement or a foreground request.
        self.batch_added |= any(r.batch_added and r.batch_added() for r in self.requests)
        self.policy_changed |= any(r.policy_changed and r.policy_changed() for r in self.requests)
        if self.admit_ns and (self.policy_changed or self.batch_added or time.monotonic_ns() >= self.admit_ns):
            self.pause("activity")
        if not self.invalidated and (self.policy_changed or self.batch_added):
            self.invalidated = True
            self.hard_cancel |= hard
            self.pause_ns = time.monotonic_ns()
            # Freeze the original deadline and reserve time for the shared drain.
            self.idle_ns = int(self.last_idle * 1e9)
            self.deadline_ns = self.idle_ns + int(_DRAIN * 1e9)
            self.confirm_until = min(time.monotonic() + _POLICY_WAIT, self.deadline_ns / 1e9 - min(1.0, _DRAIN / 4))
            self.policy_log("invalidated")
            self.changed.set()
            if not hard and self.unconfirmed():
                self.policy_timer = asyncio.get_running_loop().call_later(
                    max(0, self.confirm_until - time.monotonic()), self.expire_policy)
        if hard:
            self.pause(reason or "request")
        if self.invalidated:
            if not self.unconfirmed():
                self.policy_stop.set()
            elif time.monotonic() >= self.confirm_until:
                # A slow telemetry reply can resume before the timer callback runs.
                self.expire_policy()
                raise _Pause
        return not self.invalidated

    async def preempt(self):
        # A foreground request can arrive between the private POST and its
        # first progress event. The gateway continues serving it independently.
        # Only finish proving ownership of one already submitted, live stream.
        if (self.managed and len(self.requests) == 1 and self.unconfirmed() and not self.invalidated
                and getattr(self.probe, "business_observed", False) is True):
            self.foreground = self.hard_cancel = True
            self.trigger = "activity"
            self.pause_ns = time.monotonic_ns()
            self.idle_ns = int(self.last_idle * 1e9)
            self.deadline_ns = self.idle_ns + int(_DRAIN * 1e9)
            # A cold foreground prefill can delay the first signal even on a
            # different slot. Reserve half the original window for the drain.
            self.admit_ns = (self.idle_ns + self.deadline_ns) // 2
            self.policy_log("admission")
            # Earlier idle replies can leave the sampler waiting for another
            # stream event. Recheck the live lane within the original window.
            self.changed.set()
            while self.unconfirmed():
                self.check_gate(ongoing=True)
                await asyncio.sleep(min(_POLL, (self.admit_ns - time.monotonic_ns()) / 1e9))
        self.pause("activity")

    async def activity(self):
        # Keep business probes independent of potentially slow model telemetry.
        while True:
            start = time.monotonic()
            self.check_gate(ongoing=True)
            try:
                if self.lease:
                    await self.probe.ready_wave()
                else:
                    async with asyncio.timeout(0.25):
                        idle = await self.probe.ready(0)
            except TimeoutError:
                self.pause("activity-timeout")
            if self.lease:
                self.limit_dispatch()
                await self.return_slots()
                # A partial return can complete a recovery interval or
                # encounter new demand. Only the current lease is authoritative.
                self.limit_dispatch()
            elif not idle:
                await self.preempt()
            self.last_idle = start
            self.ready.set()
            await asyncio.sleep(max(0, start + _POLL - time.monotonic()))

    async def check_identity(self):
        async with asyncio.timeout(0.5):
            if not model.alive(self.worker):
                self.uncertain = "process-changed"
                raise _Unreleased
            if (await asyncio.to_thread(self.vision.repository.head)).revision != self.revision:
                self.pause("revision")

    async def identity(self):
        while True:
            start = time.monotonic()
            # During a large prefill even /slots can stall. Recheck fresh device
            # telemetry against the last verified KV snapshot independently.
            if self.latest and not self.guard(self.latest):
                self.pause("capacity")
            await self.check_identity()
            await asyncio.sleep(max(0, start + 0.25 - time.monotonic()))

    async def snapshot(self):
        # Start the read after the stream signal. Never credit a read returning after cancellation.
        waiting = [lane for lane in self.lanes.values() if lane.signalled and not lane.complete and not lane.accepted]
        for lane in waiting:
            lane.sample_ns, lane.sampled_ns = time.monotonic_ns(), 0
            lane.samples += 1
        foreground = set(self.probe.foreground_slots) if self.lease else set()
        in_flight = {slot: lane.observed for slot, lane in self.lanes.items() if not lane.complete}
        # The idle read must start *after* the normal terminal frame. A
        # short stream that never proved its native task keeps its reservation.
        finished = [lane for lane in self.lanes.values()
                    if self.lease and lane.terminal and lane.complete and lane.accepted
                    and lane.slot not in self.returned and lane.slot not in self.returns]
        try:
            rows = await model.slot_snapshot(self.client)
        except ValueError:
            self.uncertain = "invalid-slots"
            raise
        finally:
            for lane in waiting:
                lane.sampled_ns = time.monotonic_ns()
        if self.cancel_ns:
            self.pause("cancel")
        if self.lanes and self.managed:
            self.check_gate(ongoing=True)
        if not self.slots:
            if len(rows) < len(self.requests) or any(r["is_processing"] for r in rows.values()):
                self.pause("occupied")
            self.slots = sorted(rows, reverse=True)
        if rows.keys() != (self.lease.pool if self.lease else set(self.slots)):
            self.uncertain = "slot-set-changed"
            raise _Unreleased
        model.observe_slots(self.vision, self.worker, rows)
        # A queued native request can reuse a just-finished slot before the
        # stream's final frame reaches us. Refresh the lease before attributing
        # a changed task ID, and never credit an automatically allocated slot.
        if self.lease and not self.probe.native_queue and any(
                not lane.complete and lane.observed is not None and lane.observed != rows[slot].get("id_task")
                for slot, lane in self.lanes.items()):
            self.ready.clear()
            await self.ready.wait()
        for lane in self.lanes.values():
            if lane.complete or self.lease and lane.terminal:
                continue
            if self.lease and self.probe.native_queue:
                if lane.accepted and lane.observed != rows[lane.slot].get("id_task"):
                    self.lease.held.discard(lane.slot)
                continue
            accepted = lane.accepted
            self.observe(lane, rows)
            if not accepted and lane.accepted:
                self.status()
        if self.admit_ns and not self.unconfirmed():
            self.pause("activity")
        extra = {slot for slot, row in rows.items() if row["is_processing"]
                 and (slot not in self.lanes or self.lanes[slot].complete)}
        if self.lease:
            # A terminal SSE can arrive while /slots is still returning
            # a sample of that same, previously attributed task.
            extra = {s for s in extra if s not in in_flight or in_flight[s] != rows[s].get("id_task")}
            # A foreground lease can have started since the previous poll.
            # Never infer its ownership merely from an occupied native slot.
            extra -= foreground | self.probe.foreground_slots
            if extra and not self.probe.native_queue:
                self.ready.clear()
                await self.ready.wait()
                extra -= self.probe.foreground_slots
            # A foreground prompt can already occupy an unused reservation.
            # Remove that reservation before charging the live context pool.
            self.limit_dispatch()
            if finished and not self.probe.native_queue:
                await self.confirm_resident()
                for lane in finished:
                    row = rows[lane.slot]
                    if not row["is_processing"] and row.get("id_task") == lane.observed:
                        self.returns.add(lane.slot)
        if not self.guard(rows):
            self.pause("capacity")
        if extra and not (self.lease and self.probe.native_queue):
            self.pause("other-slot")
        self.latest = rows
        if self.invalidated and not self.unconfirmed():
            self.policy_stop.set()
        return rows

    def observe(self, lane, rows):
        try:
            lane.observe(rows[lane.slot], bool(self.cancel_ns), self.admit_ns)
        except _Unreleased:
            self.uncertain = "slot-reused"
            raise

    async def sample(self):
        async with asyncio.timeout(3):
            await self.confirm_resident()
            waiting = await model.deferred_count(self.client) if self.lease else await model.deferred(self.client)
            self.queue = "deferred" if waiting else "clear"
            if waiting:
                if not self.lease:
                    self.pause("deferred")
                # The native queue can outlive a gateway wait, including
                # for pinned slots. Seal this wave's tail without cancelling
                # its independently attributed streams or counting demand twice.
                self.probe.defer_wave()
                self.sealed = True
                self.limit_dispatch()
                self.queue = "foreground"
            return await self.snapshot()

    async def schedule(self):
        while True:
            self.changed.clear()
            active = [lane for lane in self.lanes.values() if not lane.complete]
            remaining = (len(self.lanes) < len(self.requests)
                         and (not self.lease or self.slots[len(self.lanes)] in self.lease.held))
            if not active and not remaining:
                if self.managed:
                    self.check_gate(ongoing=True)
                return
            # A busy slot alone can be a foreground task. A prefill event
            # alone cannot tell us whether the intended slot is still ours.
            if self.invalidated:
                if not self.unconfirmed():
                    return
                await self.sample()
                if not self.unconfirmed():
                    return
                try:
                    await asyncio.wait_for(self.changed.wait(), _POLL)
                except TimeoutError:
                    pass
                continue
            if any(lane.signalled and not lane.accepted for lane in active):
                # A stale idle sample can race the first prefill. Retry promptly only
                # while that stream is live, never hold cancellation for telemetry.
                async with asyncio.timeout(3):
                    await self.snapshot()
            # A text prefill can overlap the next one only after this stream's
            # own signal and a subsequent busy-slot proof. Images still wait
            # for output to avoid stacking expensive visual encoding work.
            if all(lane.accepted and (lane.streaming or remaining and lane.signalled
                                      and lane.execution.channel == "text") for lane in active):
                rows = await self.sample()
                if (remaining and self.queue == "clear"
                        and all(lane.complete or rows[lane.slot]["is_processing"] for lane in active)):
                    self.ready.clear()
                    await self.ready.wait()
                    # A publication may start and finish during the activity probe.
                    # Check the original and its index again for every new slot.
                    await self.check_identity()
                    if self.failed.is_set() or not model.alive(self.worker):
                        self.pause("worker")
                    if not self.vision.scheduler.embedding.vision_allowed(background=True, revision=self.revision):
                        self.pause("index-revision")
                    if not self.guard(rows):
                        self.pause("capacity")
                    self.dispatch(rows)
            if self.failed.is_set():
                self.pause("stream")
            early = any(i.signalled and not i.accepted
                        and (i.samples < 3 or self.admit_ns) for i in active)
            interval = .25 if self.queue == "foreground" else 1
            try:
                await asyncio.wait_for(self.changed.wait(), _POLL if early else interval)
            except TimeoutError:
                pass

    def diagnostic(self, targets, deadline, event, error="none"):
        log = self.vision.scheduler.log
        write = log.warning if event in ("retry", "failed") else log.debug
        for lane in targets:
            write("materials-vision-drain event=%s stage=%s error=%s wave=%d request=%d slot=%d "
                  "submitted=%d signalled=%d accepted=%d identity=%s resident=%s quiet=%d remainingMs=%d "
                  "trigger=%s purpose=%s streaming=%d signalNs=%d sampleNs=%d sampledNs=%d samples=%d "
                  "acceptedNs=%d cancelNs=%d lateBusy=%d lastQueue=%s "
                  "releaseReads=%d firstQuietNs=%d bothQuietNs=%d eventNs=%d",
                  event, self.phase, error, self.wave, lane.request, lane.slot,
                  lane.submitted, lane.signalled, lane.accepted, self.uncertain or "unchanged",
                  self.residency, self.quiet, max(0, int((deadline - time.monotonic()) * 1000)),
                  self.trigger, lane.purpose, lane.streaming, lane.signal_ns, lane.sample_ns, lane.sampled_ns,
                  lane.samples, lane.accepted_ns, self.cancel_ns, lane.late_busy, self.queue,
                  self.release_reads, self.first_quiet_ns, self.both_quiet_ns, time.monotonic_ns())

    async def confirm_resident(self):
        self.residency = "checking"
        try:
            resident = await model.resident(self.vision.target)
        except ValueError:
            self.uncertain = "invalid-resident"
            raise
        if resident != self.worker:
            self.uncertain = "resident-changed"
            self.residency = "changed"
            raise _Unreleased
        self.residency = "confirmed"

    def spare_available(self, targets, rows):
        """Only slot zero is reserved for a single waiting chat. Every busy task must be ours."""
        return (not self.lease and self.trigger == "activity" and not self.uncertain and not self.invalidated
                and isinstance(self.probe, ActivityProbe) and getattr(self.probe, "business_observed", False)
                and self.probe.wave == self.wave and 0 not in self.lanes and 0 in rows
                and not rows[0]["is_processing"] and self.vision.target.name
                and self.client.params.get("model") == self.vision.target.name
                and all(lane.accepted and lane.observed is not None for lane in targets)
                and all(i in self.lanes and not self.lanes[i].complete for i, row in rows.items()
                        if row["is_processing"]))

    async def released(self, targets, deadline):
        # Only an already attributed task can survive a transient read failure.
        # Recheck its process before restarting the two-sample release proof.
        retries = 0
        stalled = 0
        spare_reads = 0
        offered = False
        while True:
            try:
                if retries:
                    self.phase = "resident"
                    await self.confirm_resident()
                self.phase = "slots"
                while self.quiet < 2:
                    # The stream is already closed. Read promptly, then confirm
                    # idle again on a separate server round before reusing slots.
                    await asyncio.sleep(.01)
                    if stalled < 2 and all(lane.accepted for lane in targets):
                        try:
                            with model.drain_reads():
                                rows = await model.slot_snapshot(self.client)
                        except model.SlowTrailer:
                            if self.uncertain or not model.alive(self.worker):
                                raise _Unreleased from None
                            # Drop the connection and both observations. The
                            # next authenticated round must start from zero.
                            self.quiet = 0
                            spare_reads = 0
                            stalled += 1
                            self.diagnostic(targets, deadline, "retry", "SlowTrailer")
                            continue
                    else:
                        rows = await model.slot_snapshot(self.client)
                    self.release_reads += 1
                    if rows.keys() != (self.lease.pool if self.lease else set(self.slots)):
                        self.uncertain = "slot-set-changed"
                        raise _Unreleased
                    if not model.alive(self.worker):
                        self.uncertain = "process-changed"
                        raise _Unreleased
                    model.observe_slots(self.vision, self.worker, rows)
                    for lane in targets:
                        self.observe(lane, rows)
                    # Other slots may already be processing foreground work.
                    busy = any(rows[lane.slot]["is_processing"] for lane in targets)
                    self.quiet = 0 if busy else self.quiet + 1
                    if not offered:
                        spare_reads = spare_reads + 1 if busy and self.spare_available(targets, rows) else 0
                        if spare_reads == 2:
                            # This permits one request on a disjoint slot. It cannot release
                            # any background reservation or replace its final identity check.
                            offered = True
                            try:
                                async with asyncio.timeout(.15):
                                    await self.confirm_resident()
                            except (TimeoutError, httpx.TimeoutException):
                                # A missed handoff must not consume the five-second drain.
                                continue
                            if model.alive(self.worker):
                                self.vision.scheduler.log.debug(
                                    "materials-vision-spare wave=%d slot=0 eventNs=%d", self.wave, time.monotonic_ns())
                                await self.probe.offer_wave(self.wave, self.vision.target.name)
                    if self.quiet == 1:
                        self.first_quiet_ns = time.monotonic_ns()
                self.both_quiet_ns = time.monotonic_ns()
                # Allow foreground work once both slot observations agree.
                # Keep the background reservation until worker identity has
                # been confirmed independently. Failure still suspends it.
                if not self.lease and isinstance(self.probe, ActivityProbe) and not self.uncertain:
                    await self.probe.release_wave(self.wave)
                self.phase = "resident"
                await self.confirm_resident()
                return
            except (httpx.ReadTimeout, httpx.ReadError) as exc:
                if self.uncertain or retries >= 2 or not all(lane.accepted for lane in targets):
                    raise
                self.diagnostic(targets, deadline, "retry", type(exc).__name__)
                self.quiet = 0
                spare_reads = 0
                retries += 1
                await asyncio.sleep(_POLL)

    def cancel(self):
        # Freeze ownership before yielding. Late busy samples are diagnostic only.
        self.cancel_ns = time.monotonic_ns()
        if self.policy_timer:
            self.policy_timer.cancel()
        self.hard_cancel |= bool(self.failed.is_set() or self.uncertain or self.trigger == "monitor")
        if self.hard_cancel and self.managed:
            self.policy_log("hard")
        if self.invalidated and not self.hard_cancel:
            self.trigger = self.trigger or ("policy" if self.policy_changed else "batch-added")
        self.trigger = self.trigger or self.uncertain or ("stream" if self.failed.is_set() else "owner")
        targets = [lane for lane in self.lanes.values() if not lane.complete]
        for lane in targets:
            if lane.submitted and not lane.accepted:
                self.uncertain = self.uncertain or "unconfirmed"
            self.trace(lane, "cancel")
            lane.task.cancel()
        return targets

    async def drain(self, monitors, targets):
        if not targets:
            await asyncio.gather(*monitors, return_exceptions=True)
            return
        vision = self.vision
        vision._report("paused", "等待后台推理槽释放", cancelled=vision._progress["cancelled"] + 1, streaming=False)
        try:
            # All cancellations and all release checks share this one absolute deadline.
            deadline = self.last_idle + _DRAIN
            if self.invalidated:
                deadline = min(deadline, self.deadline_ns / 1e9)
            async with asyncio.timeout(max(0, deadline - time.monotonic())):
                await asyncio.gather(*monitors, *(i.task for i in targets), return_exceptions=True)
                if self.lease:
                    # Preparation or an interrupted authorization can never
                    # establish ownership of a native task.
                    for lane in targets:
                        if not lane.submitted_ns:
                            self.trace(lane, "released")
                    targets = [lane for lane in targets if lane.submitted_ns]
                    if not targets:
                        vision._report("paused", "等待恢复识别", active=0, parallelSubmitted=0, requests=[])
                        return
                # Still drain confirmed siblings even if one admission was unconfirmed.
                self.residency = "unchecked"
                self.diagnostic(targets, deadline, "start")
                await self.released(targets, deadline)
                if self.uncertain or time.monotonic() >= deadline:
                    raise _Unreleased
        except Exception as exc:
            self.diagnostic(targets, deadline, "failed", type(exc).__name__)
            mark_unreleased(vision, vision.scheduler.embedding)
            for lane in targets:
                self.trace(lane, "unreleased")
                if isinstance(self.results[lane.index], _Pause):
                    self.results[lane.index] = _Unreleased()
            vision._report("unavailable", UNRELEASED_REASON,
                           reason_code="unreleased", unreleased=1, active=0, parallelSubmitted=0, requests=[])
            return
        self.diagnostic(targets, deadline, "confirmed")
        for lane in targets:
            self.trace(lane, "released")
        vision._resume = True
        vision._report("paused", "等待恢复识别", active=0, parallelSubmitted=0, requests=[],
                       releaseMs=round((time.monotonic() - self.last_idle) * 1000, 2))


async def run(vision, probe, client, worker, revision, requests: list[Request], guard, *, lease: Lease | None = None):
    """Caller owns one reservation and one authenticated connection for this entire wave."""
    if not requests:
        return []
    expected = requests[0].execution
    if (expected is None or expected.worker != worker or expected.revision != revision
            or any(not r.execution or r.execution.batch() != expected.batch() for r in requests)):
        raise _Pause
    wave = _Wave(vision, probe, client, worker, revision, requests, guard, lease)
    if not lease and isinstance(probe, ActivityProbe):
        probe.wave = wave.wave
    monitors = [asyncio.create_task(job) for job in (
        wave.activity(), wave.identity(), wave.schedule(), wave.failed.wait(), wave.policy_stop.wait())]
    try:
        done, _ = await asyncio.wait(monitors, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except asyncio.CancelledError:
        wave.hard_cancel = True
        raise
    except _Unreleased:
        wave.uncertain = wave.uncertain or "unconfirmed"
    except _Pause:
        pass
    except Exception as exc:
        wave.trigger = wave.trigger or "monitor"
        vision.scheduler.log.warning("后台推理批次已暂停 (%s)", type(exc).__name__)
    finally:
        targets = wave.cancel()
        for task in monitors:
            task.cancel()
        # An owner can be cancelled while another monitor is already draining.
        # Keep its reservation until the single release check has terminated.
        drain = asyncio.create_task(wave.drain(monitors, targets))
        try:
            await asyncio.shield(drain)
        except asyncio.CancelledError:
            await drain
            raise
        finally:
            if not lease and isinstance(probe, ActivityProbe):
                await probe.release_wave(wave.wave)
    if wave.invalidated or wave.admit_ns:
        wave.policy_log("discarded")
        return [_Unreleased() if vision.unreleased else _Pause() for _ in requests]
    return wave.results
