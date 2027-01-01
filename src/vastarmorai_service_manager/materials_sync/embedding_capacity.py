"""Generation-local admission for the managed embedding indexer."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
import http.client
import logging
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING

from vastarmorai_mcp_materials import embedding_client
from vastarmorai_mcp_materials.config import SPECIAL_TOKEN_RESERVE

from . import vision_calibration, vision_model, vision_resources as resources
from .slot_policy import EMBEDDING_RELEASE_NS, background_limit

if TYPE_CHECKING:
    from .activity import IdleGate
    from .embedding_placement import Placement

_MIB = 1024 * 1024
_STALE = 1_000_000_000
_NATIVE_TICK = 250_000_000
# On full withdrawal, aim to reserve half of the shorter 250 ms search budget for scoring and inference.
_QUERY_GUARD = 125_000_000


class _Pause(Exception):
    """No new submission. Keep the cursor and the current model generation."""


class Deferred(_Pause):
    """A prepared request had to yield immediately before writing to its socket."""


@dataclass
class _Channel:
    calibrated: int | None
    target: int = 1
    qualified: int = 1
    completed: int = 0
    stable: int = 0
    slow_limit: int | None = None
    protecting: bool = False
    fast: int = 0
    worker_cpu: float = 0.0
    measured: bool = False
    decision: tuple | None = None
    cost: resources.PeakCost = field(default_factory=lambda: resources.PeakCost(shared_pool=True))

    @property
    def guarded(self):
        return self.protecting or self.slow_limit is not None

    def reset(self, target=1, *, keep_qualified=False):
        if not keep_qualified:
            self.qualified = 1
        self.target = target
        self.stable = self.completed = self.fast = 0


def _profile(device: Placement | None, options: dict) -> resources.Profile:
    return resources.Profile(
        "", "", "", device.devices if device else (), device.pci if device else (),
        device.totals if device else (), int(options["ctx-size"]), int(options["parallel"]),
        options["kv-unified"] == "true", card_fingerprint=device.fingerprint if device else "",
        reserve=tuple(mib * _MIB for mib in device.targets) if device else (),
    )


class EmbeddingCapacity:
    """One sequential batch owner, one sampler and concurrent image senders."""

    def __init__(self, config: Path, binding: str, device, preset, settings, worker, gate: IdleGate, log, *,
                 joint=None, cpus=()):
        self.cpus = cpus
        self.profile = _profile(device, preset.options)
        if (settings.worker_port, settings.worker_pid, settings.worker_started) != worker:
            raise ValueError("嵌入模型进程与受管配置不符")
        self.settings = settings
        self.gate, self.worker, self.log = gate, worker, log
        self.joint = joint
        self._grant = None
        self.maximum = background_limit(self.profile.parallel, 0)
        # The preset and the warmup probe already bound each input to the
        # worker's actual context. Reserve a full microbatch for a rendered image.
        self.text_tokens = settings.input_bytes + SPECIAL_TOKEN_RESERVE
        self.context = min(self.profile.ctx_size, settings.query_batch_tokens or self.profile.ctx_size)
        self.image_tokens = min(self.context, int(preset.options["batch-size"]))
        self.channels = {kind: _Channel(vision_calibration.embedding_limit(config, binding, kind))
                         for kind in ("text", "image")}
        self.kind = "text"
        self.lock = threading.Lock()
        self.latest = None
        self._accounted = 0.0
        self._activity = 0
        self._pool_channel = None
        self.active = self.batch = self.submitted = self.succeeded = self._deferred = 0
        self.measurement = None
        self.interval = None
        self._recent = deque(maxlen=128)
        self._last_pressure = 0
        self._identity_lost = False
        self._shared = False
        self._native_tick = None
        self._native_clear = 0
        self._uncertain = False

    def _invalidate(self):
        with self.lock:
            self._identity_lost = True
            if self.joint:
                self.joint.clear("embedding")

    @contextmanager
    def watch(self):
        sampler = resources.Sampler(self.profile, worker=self.worker, cpus=self.cpus)
        done = threading.Event()

        def poll():
            while not done.is_set():
                try:
                    sample = sampler.sample()
                except resources.DeviceChanged:
                    self._invalidate()
                    return
                except (OSError, ValueError, AttributeError):
                    sample = None
                self.refresh(sample)
                done.wait(.25)

        self.gate.set_parallel(self.profile.parallel)
        thread = threading.Thread(target=poll, name="embedding-capacity", daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()
            if self.joint:
                self.joint.clear("embedding")
            self.gate.reset()

    def _check_activity(self):
        if self.interval is not None and (self.gate.foreground or self._activity != getattr(self.gate, "activity", 0)):
            self._shared = True
            if self.measurement:
                self.measurement.account_pool(None, False)
            if self.joint:
                self.joint.foreground("embedding")

    def _pool_accounted(self, channel):
        if self.measurement and not self._shared and channel is self._pool_channel:
            return self.measurement.pool_accounted
        return 0.0

    def _safe(self, channel, sample):
        # The native pool and model pages are shared. Evaluate the whole batch
        # instead of multiplying that fixed worker footprint by its row count.
        accounted = self._accounted if not self.gate.foreground else 0.0
        pool_accounted = self._pool_accounted(channel)
        lower, upper = 0, channel.target + 1
        while lower < upper:
            width = (lower + upper + 1) // 2
            cost = channel.cost.batch_estimate(width, len(self.profile.pci))
            idle = width == 1 and not self.gate.foreground
            if (resources.cpu_room(sample, cost["cpu"], idle_singleton=idle, accounted=accounted,
                                   pool_accounted=pool_accounted)
                    and sample.ram_free >= cost["ram"] + 2048 * _MIB
                    and all(free >= need + max(reserve, 512 * _MIB) for free, reserve, need in
                            zip(sample.vram_free, self.profile.reserve, cost["vram"], strict=True))):
                lower = width
            else:
                upper = width - 1
        return lower

    def verify(self):
        """Fence the generation before re-evaluating a changed device map."""
        with self.lock:
            if self._identity_lost:
                raise RuntimeError("嵌入设备身份已变化")

    def refresh(self, sample: resources.Sample | None) -> None:
        with self.lock:
            self._check_activity()
            if self.measurement:
                self.measurement.account_pool(sample, self.active and not self._shared and not self.gate.foreground)
            if self.joint:
                self.joint.refresh("embedding", self.profile, self.worker, sample,
                                   pool_accounted=self.measurement.pool_accounted if self.measurement else 0)
            # Never advance the pressure cursor past an unfinished request.
            if self.interval is None:
                self._releases()
            if sample is None or self.latest and sample.sampled_ns - self.latest.sampled_ns >= _STALE:
                self.measurement = None
                for channel in self.channels.values():
                    channel.reset()
            # A saturated prefill already appears in the host counters. Credit
            # only this worker's share over an observed background interval.
            self._accounted = 0.0
            if (sample and self.latest and sample.sampled_ns - self.latest.sampled_ns < _STALE
                    and not self.gate.foreground and not getattr(self, "_shared", False)
                    and (self.active or self._recent and any(end > self.latest.sampled_ns
                                                            for _, end, _ in self._recent[-1][1]))):
                self._accounted = sample.worker_cores
            self.latest = sample
            if sample is None:
                return
            if self.active and self.measurement:
                self.measurement.observe_worker(sample)
                self._shared |= bool(self.gate.foreground)
            for channel in self.channels.values():
                safe = self._safe(channel, sample)
                # A sample spanning the previous prefill cannot establish a
                # lower idle ceiling. Wait for a clean observation to resume
                # learning. Admission still uses the current, uncredited room.
                if (sample.pool_cores and self._accounted and not self._shared
                        and safe <= channel.target and not channel.guarded):
                    channel.stable = min(2, channel.stable)
                    continue
                # No batch can be issued while the gate is closed. In that
                # interval a busy peer must not erase a proven index width.
                # _available still checks live headroom on every admission.
                if self.interval is None and self.gate.limit and channel.target > 1 and safe < channel.target:
                    channel.reset(max(1, channel.target // 2), keep_qualified=True)
                channel.stable = min(3, channel.stable + 1) if safe > channel.target else 0
                if not channel.stable:
                    channel.fast = 0
                if self.interval is None:
                    self._advance(channel)

    def _advance(self, channel):
        ceiling = min(self.maximum, channel.calibrated or self.maximum)
        # A busy peer can temporarily consume most of the host CPU. Restore
        # previously completed widths one stable step at a time, even if no
        # batch was able to run during the pressure interval.
        earned = (channel.fast >= 3 if channel.guarded else
                  channel.completed >= channel.target or channel.target < channel.qualified)
        if not earned or channel.stable != 3 or not self.latest or time.monotonic_ns() - self.latest.sampled_ns >= _STALE:
            return
        if channel.target < min(ceiling, self.gate.limit):
            channel.reset(channel.target + 1, keep_qualified=True)
            if channel.slow_limit is not None:
                channel.slow_limit = channel.target
        if channel.target == ceiling:
            channel.slow_limit = None
            channel.protecting = False

    def _available(self) -> tuple[int, int, str, str]:
        self._check_activity()
        channel = self.channels[self.kind]
        budget = self.gate.limit
        if self._identity_lost:
            return budget, 0, "identity_lost", "嵌入设备身份已变化"
        if not budget:
            if getattr(self.gate, "suspended", False) is True:
                return 0, 0, "foreground_suspended", "暂停新发，等待前台排队消退和槽位归属稳定"
            return 0, 0, "foreground_pressure" if self.gate.foreground else "waiting_idle", "等待前台空闲"
        target = min(self.maximum, budget, channel.target)
        bound = self.joint.limit("embedding") if self.joint else None
        if bound == 0:
            return budget, 0, "joint_capacity", "双模型联合资源准入限制"
        room = self.maximum
        if self.profile.kv_unified:
            # Do not borrow the current front-end requests' input budget.
            tokens = self.image_tokens if self.kind == "image" else self.text_tokens
            room = (self.context - self.gate.foreground * self.text_tokens) // tokens
            if room <= 0:
                return budget, 0, "context_wait", "嵌入上下文余量不足"
        if not self.latest or time.monotonic_ns() - self.latest.sampled_ns >= _STALE:
            return budget, min(1, target), "telemetry_stale", "等待有效资源采样"
        # _safe is a whole-batch ceiling. The final send check already counts
        # the earlier images in this wave, including any still in flight.
        safe = self._safe(channel, self.latest)
        if bound is not None and bound < min(room, target, safe):
            return budget, bound, "joint_capacity", "双模型联合资源准入限制"
        if safe < min(room, target):
            return budget, safe, "resource_pressure", "嵌入资源余量不足"
        if room < target:
            return budget, room, "context_wait", "嵌入上下文余量不足"
        if budget < self.maximum:
            return budget, target, "foreground_pressure", "为前台检索让出槽位"
        if channel.guarded:
            return budget, target, "release_slow", "让槽用时较长，已缩小批次以优先保障前台检索"
        if channel.calibrated == target:
            return budget, target, "ready", "已达到校准上限"
        return budget, target, "automatic", "根据嵌入任务与资源余量自动调整"

    def snapshot(self):
        with self.lock:
            budget, target, code, reason = self._available()
            if self._native_tick is not None and budget and not self._identity_lost:
                target, code, reason = 0, "foreground_suspended", "等待嵌入模型的原生队列清空"
            return dict(parallelForeground=self.gate.foreground, parallelBudget=budget,
                        parallelForegroundWaiting=getattr(self.gate, "waiting", 0),
                        parallelTarget=target, parallelActive=self.active, parallelLimit=self.maximum,
                        parallelBatch=self.batch, parallelReasonCode=code, parallelReason=reason)

    def __call__(self, limit: int | None = None, *, image: bool = False) -> int:
        notice = None
        with self.lock:
            self.kind = "image" if image else "text"
            budget, eligible, reason, _ = self._available()
            if self.log.isEnabledFor(logging.DEBUG):
                channel, sample = self.channels[self.kind], self.latest
                safe = self._safe(channel, sample) if sample else 0
                decision = (budget, eligible, reason, channel.target, safe, round(channel.cost.cpu))
                if channel.decision != decision:
                    channel.decision = decision
                    cards = len(self.profile.pci)
                    notice = (self.kind, reason, budget, channel.target, eligible, safe, channel.completed,
                              channel.stable, channel.fast, sample.sampled_ns if sample else 0,
                              sample.cpu_free if sample else None, sample.cpu_cores if sample else None, self._accounted,
                              channel.worker_cpu, channel.cost.batch_estimate(channel.target, cards)["cpu"],
                              channel.cost.batch_estimate(channel.target + 1, cards)["cpu"],
                              sample.ram_free if sample else None, sample.vram_free if sample else None,
                              sample.pool_cores if sample and sample.pool_cores else None,
                              sample.pool_free if sample and sample.pool_cores else None, self._pool_accounted(channel))
        if notice:
            self.log.debug("materials-index-capacity kind=%s reason=%s budget=%d target=%d eligible=%d safe=%d "
                           "completed=%d stable=%d fast=%d sampleNs=%d cpuFree=%s cores=%s charged=%.2f workerCpu=%.2f "
                           "targetCpu=%.2f nextCpu=%.2f ramFree=%s vramFree=%s poolCores=%s poolFree=%s "
                           "poolAccounted=%.2f", *notice)
        return min(self.maximum if limit is None else limit, eligible)

    def _releases(self):
        # The activity monitor may learn about a short peak after HTTP completion.
        # Replay actual accepted intervals, including all rows of an array request.
        for stamp, limit in self.gate.pressure_history:
            if stamp <= self._last_pressure:
                continue
            self._last_pressure = stamp
            for kind, rows in self._recent:
                # Count requests admitted in the observation gap as well as
                # those already running when the threshold was crossed.
                changes = []
                for start, end, weight in rows:
                    if max(stamp, start) < end:
                        changes.extend(((max(stamp, start), weight), (end, -weight)))
                active = width = released = 0
                for moment, delta in sorted(changes):
                    if active > limit >= active + delta:
                        released = moment
                    active += delta
                    width = max(width, active)
                if not released:
                    continue
                duration = released - stamp
                if duration > EMBEDDING_RELEASE_NS:
                    channel = self.channels[kind]
                    channel.slow_limit = min(channel.slow_limit or self.maximum, max(1, width // 2))
                    channel.reset(min(channel.target, channel.slow_limit))
                elif limit == 0 and duration >= _QUERY_GUARD:
                    # An image may finish between sampling and crossing the threshold.
                    # Reduce the issued batch, not just its last outstanding request.
                    channel = self.channels[kind]
                    issued = sum(weight for _, _, weight in rows)
                    channel.reset(min(channel.target, max(1, issued // 2)))
                    channel.protecting = True
                self.log.debug("materials-index release kind=%s pressure_ns=%d release_ns=%d count=%d limit=%d "
                               "issued=%d target=%d", kind, stamp, released, width, limit,
                               sum(weight for _, _, weight in rows), self.channels[kind].target)

    def _credit(self, channel, count):
        if channel.guarded:
            # Each step back up needs three consecutive full, fast batches.
            first = min(start for start, _, _ in self.interval)
            last = max(end for _, end, _ in self.interval)
            fast = (count == channel.target and last - first < _QUERY_GUARD
                    and self.latest and time.monotonic_ns() - self.latest.sampled_ns < _STALE)
            channel.fast = min(3, channel.fast + 1) if fast else 0
        else:
            channel.completed += count
            if count == channel.target:
                channel.qualified = max(channel.qualified, count)
        self._advance(channel)

    def _check_native(self):
        """One owner probes before reserving a batch, with no sampler or ledger lock held."""
        if not self.gate.limit:
            raise _Pause
        start = time.monotonic_ns()
        foreground = self.gate.foreground
        try:
            active, queued = embedding_client.resident_pressure(self.settings, time.monotonic() + .25)
        except embedding_client.GenerationChanged:
            self._invalidate()
            active = queued = None
        except (OSError, http.client.HTTPException, ValueError):
            active = queued = None
        at = time.monotonic_ns()
        if self.log.isEnabledFor(logging.DEBUG):
            self.log.debug("materials-index native probeNs=%d processing=%s deferred=%s", at - start, active, queued)
        if active is None or active + queued >= self.profile.parallel:
            # Failed or saturated native observations need a new global idle interval.
            self.gate.pause(unavailable=True)
            with self.lock:
                self._native_tick = None
            raise _Pause
        # A caller may time out while llama-server is still draining its input.
        # No background batch is outstanding here, so only known foreground
        # rows can explain active native slots.
        with self.lock:
            if queued or active > min(foreground, self.gate.foreground) or not self.gate.limit:
                self._native_tick, self._native_clear = at, 0
                raise _Pause
            if self._native_tick is not None:
                if at - self._native_tick >= _NATIVE_TICK:
                    self._native_tick = at
                    self._native_clear += 1
                if self._native_clear < 3:
                    raise _Pause
                self._native_tick = None

    @contextmanager
    def wave(self, count):
        self._check_native()
        with self.lock:
            self._releases()
            if self.interval is not None or not 0 < count <= self._available()[1]:
                raise _Pause
            channel = self.channels[self.kind]
            fresh = self.latest and time.monotonic_ns() - self.latest.sampled_ns < _STALE
            if self.joint:
                cards = len(self.profile.pci)
                tier = None
                if fresh and channel.measured:
                    tier = dict(channel.cost.batch_estimate(count, cards), foreground=[256 * _MIB] * cards)
                self._grant = self.joint.reserve("embedding", count, tier)
                if self._grant is None:
                    raise _Pause
            self.batch, self.submitted, self.succeeded = count, 0, 0
            self._deferred = 0
            self.interval = []
            self._activity = getattr(self.gate, "activity", 0)
            self._pool_channel = channel
            self.measurement = resources.WorkerPeak(self.latest) if fresh else None
            self._shared = bool(self.gate.foreground)
            self._uncertain = False
        finished = withdrawn = False
        try:
            yield
            if not vision_model.alive(self.worker):
                self._invalidate()
                raise _Pause
            finished = True
        except BaseException as exc:
            withdrawn = isinstance(exc, Deferred)
            with self.lock:
                if not isinstance(exc, _Pause):
                    self._uncertain = True
                    channel.reset(max(1, channel.target // 2))
            raise
        finally:
            with self.lock:
                self._check_activity()
                stale = self._identity_lost
                success = finished and self.succeeded == count and not stale
                if self._grant is not None:
                    if self.submitted and (self.active or self._uncertain or stale):
                        self.joint.quarantine("embedding")
                    # A rejected array propagates Deferred. Individual image
                    # senders can instead return it alongside valid siblings.
                    deferred = (self._deferred and (finished or withdrawn) and not stale
                                and not self._uncertain and not self.active
                                and self.succeeded == self.submitted == count - self._deferred)
                    self._shared |= self.joint.release(self._grant, None if deferred else success)
                    stale |= self._grant.revoked
                    self._grant = None
                measured = self.measurement
                channel.worker_cpu = measured.cpu if measured else 0.0
                if (success and measured and measured.sample.worker and measured.previous.worker
                        and measured.previous is not measured.sample
                        and not self._shared and not self.gate.foreground and not stale):
                    channel.cost.observe(self.submitted, measured.vram, measured.ram, measured.cpu)
                    channel.measured = True
                if success and not stale and self._available()[1] == channel.target:
                    self._credit(channel, count)
                else:
                    channel.fast = 0
                self._recent.append((self.kind, self.interval))
                self.interval = None
                self._pool_channel = None
                self._releases()
                self.measurement = None
        if stale:
            raise _Pause

    @contextmanager
    def request(self, weight: int):
        started = None
        succeeded = False

        def submit():
            nonlocal started
            # The HTTP client has just checked the router and resident generation.
            with self.lock:
                # A batch has a fixed upper bound. A late sender cannot reuse a
                # sibling's released slot when the foreground has just arrived.
                if (started is not None or self.interval is None or weight <= 0
                        or self.submitted + weight > self.batch):
                    raise Deferred
                if self.submitted + weight > self.gate.limit:
                    self._deferred += weight
                    raise Deferred
                if (self.submitted + weight > self._available()[1]
                        or self.joint and (self._grant is None or not self.joint.valid(self._grant))):
                    raise Deferred
                started = time.monotonic_ns()
                self.submitted += weight
                self.active += weight

        rejected = False
        try:
            with embedding_client.observe_admission(submit):
                yield
            succeeded = True
        except embedding_client.EmbeddingHTTPError as exc:
            rejected = exc.status in (400, 413, 415, 422)
            raise
        finally:
            if started is not None:
                with self.lock:
                    self.active -= weight
                    if succeeded:
                        self.succeeded += weight
                    elif not rejected:
                        self._uncertain = True
                    self.interval.append((started, time.monotonic_ns(), weight))
