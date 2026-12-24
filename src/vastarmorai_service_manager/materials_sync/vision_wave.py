"""Dispatch a fixed group on distinct private slots, with one foreground monitor and drain."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
import time

import httpx

from . import vision_model as model
from .vision import _Pause, _Unreleased


_DRAIN = 5.0
_POLL = 0.05


@dataclass(frozen=True, slots=True)
class Request:
    generate: Callable | None
    cancelled: Callable[[], bool]
    image: str = ""


@dataclass(slots=True)
class _Lane:
    index: int
    slot: int
    purpose: str
    request: int
    previous: int | None
    task: asyncio.Task | None = None
    observed: int | None = None
    submitted: bool = False
    signalled: bool = False
    streaming: bool = False
    complete: bool = False

    @property
    def accepted(self):
        return self.signalled and self.observed is not None

    def observe(self, row: dict) -> None:
        # An SSE completion ID is unrelated to the server's numeric task ID.
        # Only use this nonce to detect reuse of a previously observed slot.
        current = row.get("id_task")
        if self.observed is not None and self.observed != current:
            raise _Unreleased
        if row["is_processing"]:
            if current is None or current == self.previous:
                raise _Unreleased
            self.observed = current


class _Wave:
    def __init__(self, vision, probe, client, worker, revision, requests, guard):
        self.vision, self.probe, self.client = vision, probe, client
        self.worker, self.revision, self.guard = worker, revision, guard
        self.requests = requests
        self.results = [_Pause() for _ in requests]
        self.wave = time.monotonic_ns()
        self.last_idle = time.monotonic()
        self.lanes: dict[int, _Lane] = {}
        self.slots = []
        self.latest = {}
        self.changed = asyncio.Event()
        self.ready = asyncio.Event()
        self.failed = asyncio.Event()
        self.uncertain = False

    def trace(self, lane, event):
        self.vision.scheduler.log.debug(
            "materials-vision %s monotonic_ns=%d purpose=%s wave=%d request=%d slot=%d",
            event, time.monotonic_ns(), lane.purpose, self.wave, lane.request, lane.slot,
        )

    def status(self):
        active = [dict(request=i.request, slot=i.slot, purpose=i.purpose, streaming=i.streaming, accepted=i.accepted)
                  for i in self.lanes.values() if not i.complete]
        resumed = self.vision._progress["resumed"] + int(self.vision._resume)
        self.vision._resume = False
        self.vision._report("processing" if active else "waiting", resumed=resumed, wave=self.wave,
                            width=len(self.requests), active=len(active), requests=active,
                            purpose=active[0]["purpose"] if active else "",
                            streaming=any(i["streaming"] for i in active))

    async def invoke(self, lane, item):
        def update(event):
            if event in ("submitted", "rejected", "finished"):
                lane.submitted = event == "submitted"
                return
            lane.signalled = True
            if event == "streaming":
                lane.streaming = True
            self.changed.set()
            self.trace(lane, event)
            self.status()

        try:
            with model.reasoning(self.vision._level, lambda: update("streaming"), observe=update):
                if item.generate is not None:
                    result = await item.generate(self.client, lane.slot)
                else:
                    async with asyncio.timeout(60):
                        result = await model.transcribe(self.client, item.image, lane.slot)
        except asyncio.CancelledError:
            self.failed.set()
            raise
        except Exception as exc:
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
            self.changed.set()

    def dispatch(self, rows):
        index = len(self.lanes)
        item = self.requests[index]
        slot = self.slots[index]
        purpose = getattr(item.generate, "purpose", "")
        if purpose not in ("verify", "public_review"):
            purpose = "understand"
        lane = _Lane(index, slot, purpose if item.generate else "ocr", time.monotonic_ns(), rows[slot].get("id_task"))
        self.lanes[slot] = lane
        self.vision._dispatches += 1
        self.trace(lane, "dispatch")
        self.status()
        lane.task = asyncio.create_task(self.invoke(lane, item))

    def allowed(self):
        return self.vision._allowed() and not any(r.cancelled() for r in self.requests)

    async def activity(self):
        # Keep business probes independent of potentially slow model telemetry.
        while True:
            start = time.monotonic()
            async with asyncio.timeout(0.25):
                if not self.allowed() or not await self.probe.ready(0):
                    raise _Pause
            self.last_idle = start
            self.ready.set()
            await asyncio.sleep(max(0, start + _POLL - time.monotonic()))

    async def check_identity(self):
        async with asyncio.timeout(0.5):
            if (not model.alive(self.worker)
                    or (await asyncio.to_thread(self.vision.repository.head)).revision != self.revision):
                raise _Pause

    async def identity(self):
        while True:
            start = time.monotonic()
            # During a large prefill even /slots can stall. Recheck fresh device
            # telemetry against the last verified KV snapshot independently.
            if self.latest and not self.guard(self.latest):
                raise _Pause
            await self.check_identity()
            await asyncio.sleep(max(0, start + 0.25 - time.monotonic()))

    async def snapshot(self):
        rows = await model.slot_snapshot(self.client)
        if not self.slots:
            if len(rows) < len(self.requests) or any(r["is_processing"] for r in rows.values()):
                raise _Pause
            self.slots = sorted(rows, reverse=True)
        if rows.keys() != set(self.slots) or not self.guard(rows):
            raise _Pause
        self.latest = rows
        for slot, row in rows.items():
            lane = self.lanes.get(slot)
            if lane and not lane.complete:
                accepted = lane.accepted
                lane.observe(row)
                if not accepted and lane.accepted:
                    self.status()
            elif row["is_processing"]:
                raise _Pause
        return rows

    async def sample(self):
        async with asyncio.timeout(3):
            if (await model.resident(self.vision.manager.sampler) != self.worker
                    or await model.deferred(self.client)):
                raise _Pause
            return await self.snapshot()

    async def schedule(self):
        while True:
            self.changed.clear()
            active = [lane for lane in self.lanes.values() if not lane.complete]
            remaining = len(self.lanes) < len(self.requests)
            if not active and not remaining:
                return
            # A busy slot alone can be a foreground task. A prefill event
            # alone cannot tell us whether the intended slot is still ours.
            if any(lane.signalled and not lane.accepted for lane in active):
                try:
                    async with asyncio.timeout(3):
                        await self.snapshot()
                except httpx.ReadTimeout:
                    continue
            # Never issue a second prefill until the previous stream has returned
            # real output. Successful short calls may already have released their slot.
            if all(lane.streaming and lane.accepted for lane in active):
                rows = await self.sample()
                if remaining and all(lane.complete or rows[lane.slot]["is_processing"] for lane in active):
                    self.ready.clear()
                    await self.ready.wait()
                    # A publication may start and finish during the activity probe.
                    # Check the original and its index again for every new slot.
                    await self.check_identity()
                    if (not self.allowed() or self.failed.is_set() or not model.alive(self.worker)
                            or not self.vision.scheduler.embedding.vision_allowed(background=True,
                                                                                revision=self.revision)
                            or not self.guard(rows)):
                        raise _Pause
                    self.dispatch(rows)
            if self.failed.is_set():
                raise _Pause
            try:
                await asyncio.wait_for(self.changed.wait(), 1)
            except TimeoutError:
                pass

    async def released(self, targets):
        quiet = 0
        while quiet < 2:
            await asyncio.sleep(_POLL)
            try:
                rows = await model.slot_snapshot(self.client)
            except httpx.ReadTimeout:
                quiet = 0
                continue
            if rows.keys() != set(self.slots) or not model.alive(self.worker):
                raise _Unreleased
            for lane in targets:
                lane.observe(rows[lane.slot])
            # Other slots may already be processing foreground work.
            quiet = quiet + 1 if not any(rows[lane.slot]["is_processing"] for lane in targets) else 0
        if await model.resident(self.vision.manager.sampler) != self.worker:
            raise _Unreleased

    async def drain(self, monitors):
        targets = [lane for lane in self.lanes.values() if not lane.complete]
        for lane in targets:
            self.trace(lane, "cancel")
            lane.task.cancel()
        if not targets:
            await asyncio.gather(*monitors, return_exceptions=True)
            return
        vision = self.vision
        vision._report("paused", "等待后台推理槽释放", cancelled=vision._progress["cancelled"] + 1, streaming=False)
        try:
            # All cancellations and all release checks share this one absolute deadline.
            deadline = self.last_idle + _DRAIN
            async with asyncio.timeout(max(0, deadline - time.monotonic())):
                await asyncio.gather(*monitors, *(i.task for i in targets), return_exceptions=True)
                # Still drain confirmed siblings. An idle snapshot cannot
                # prove the removal of an unacknowledged queued request.
                uncertain = self.uncertain or any(i.submitted and not i.accepted for i in targets)
                await self.released(targets)
                if uncertain or time.monotonic() >= deadline:
                    raise _Unreleased
        except Exception:
            vision.unreleased = True
            for lane in targets:
                self.trace(lane, "unreleased")
                if isinstance(self.results[lane.index], _Pause):
                    self.results[lane.index] = _Unreleased()
            vision._report("unavailable", "无法确认所有后台推理槽已释放，已停止自动识别",
                           unreleased=1, active=0, requests=[])
            return
        for lane in targets:
            self.trace(lane, "released")
        vision._resume = True
        vision._report("paused", "等待恢复识别", active=0, requests=[],
                       releaseMs=round((time.monotonic() - self.last_idle) * 1000, 2))


async def run(vision, probe, client, worker, revision, requests: list[Request], guard):
    """Caller owns one reservation and one authenticated connection for this entire wave."""
    if not requests:
        return []
    wave = _Wave(vision, probe, client, worker, revision, requests, guard)
    monitors = [asyncio.create_task(job) for job in (wave.activity(), wave.identity(), wave.schedule(), wave.failed.wait())]
    try:
        done, _ = await asyncio.wait(monitors, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except _Unreleased:
        wave.uncertain = True
    except _Pause:
        pass
    except Exception as exc:
        vision.scheduler.log.warning("后台推理批次已暂停 (%s)", type(exc).__name__)
    finally:
        for task in monitors:
            task.cancel()
        # An owner can be cancelled while another monitor is already draining.
        # Keep its reservation until the single release check has terminated.
        drain = asyncio.create_task(wave.drain(monitors))
        try:
            await asyncio.shield(drain)
        except asyncio.CancelledError:
            await drain
            raise
    return wave.results
