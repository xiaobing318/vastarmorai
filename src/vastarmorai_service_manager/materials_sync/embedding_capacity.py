"""Generation-local admission for the managed embedding indexer."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING

from vastarmorai_mcp_materials.config import SPECIAL_TOKEN_RESERVE
from vastarmorai_mcp_materials.embedding_client import observe_admission

from . import vision_calibration, vision_model, vision_resources as resources
from .slot_policy import EMBEDDING_RELEASE_NS, background_limit

if TYPE_CHECKING:
    from .activity import IdleGate
    from .embedding_placement import Placement

_MIB = 1024 * 1024
_STALE = 1_000_000_000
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
    completed: int = 0
    stable: int = 0
    slow_limit: int | None = None
    protecting: bool = False
    cost: resources.PeakCost = field(default_factory=resources.PeakCost)

    def reset(self, target=1):
        self.target = target
        self.stable = self.completed = 0


def _profile(device: Placement | None, options: dict) -> resources.Profile:
    return resources.Profile(
        "", "", "", device.devices if device else (), device.pci if device else (),
        device.totals if device else (), int(options["ctx-size"]), int(options["parallel"]),
        options["kv-unified"] == "true", card_fingerprint=device.fingerprint if device else "",
        reserve=tuple(mib * _MIB for mib in device.targets) if device else (),
    )


class EmbeddingCapacity:
    """One sequential batch owner, one sampler and concurrent image senders."""

    def __init__(self, config: Path, binding: str, device, preset, settings, worker, gate: IdleGate, log):
        self.profile = _profile(device, preset.options)
        self.gate, self.worker, self.log = gate, worker, log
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
        self.active = self.batch = self.submitted = self.succeeded = 0
        self.base = None
        self.interval = None
        self._recent = deque(maxlen=128)
        self._last_pressure = 0
        self._identity_lost = False

    @contextmanager
    def watch(self):
        sampler = resources.Sampler(self.profile)
        done = threading.Event()

        def poll():
            while not done.is_set():
                try:
                    sample = sampler.sample()
                except resources.DeviceChanged:
                    with self.lock:
                        self._identity_lost = True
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
            self.gate.reset()

    def _safe(self, channel, sample):
        cost = channel.cost.estimate(1, len(self.profile.pci))
        slots = min(int((sample.cpu_free - 1) / cost["cpu"]),
                    (sample.ram_free - 2048 * _MIB) // cost["ram"])
        for free, reserve, per_lane in zip(sample.vram_free, self.profile.reserve, cost["vram"], strict=True):
            slots = min(slots, (free - max(reserve, 512 * _MIB)) // per_lane)
        return max(0, slots)

    def verify(self):
        """Fence the generation before re-evaluating a changed device map."""
        with self.lock:
            if self._identity_lost:
                raise RuntimeError("嵌入设备身份已变化")

    def refresh(self, sample: resources.Sample | None) -> None:
        with self.lock:
            # Never advance the pressure cursor past an unfinished request.
            if self.interval is None:
                self._releases()
            if sample is None or self.latest and sample.sampled_ns - self.latest.sampled_ns >= _STALE:
                for channel in self.channels.values():
                    channel.reset()
            self.latest = sample
            if sample is None:
                return
            if self.active and self.base:
                self.channels[self.kind].cost.observe(
                    self.submitted,
                    [a - b for a, b in zip(self.base.vram_free, sample.vram_free, strict=True)],
                    self.base.ram_free - sample.ram_free, self.base.cpu_free - sample.cpu_free,
                )
            for channel in self.channels.values():
                safe = self._safe(channel, sample)
                if self.interval is None and channel.target > 1 and safe < channel.target:
                    channel.reset(max(1, channel.target // 2))
                channel.stable = min(3, channel.stable + 1) if safe > channel.target else 0
                if self.interval is None:
                    self._advance(channel)

    def _advance(self, channel):
        ceiling = min(self.maximum, self.gate.limit, channel.calibrated or self.maximum,
                      channel.slow_limit or self.maximum)
        if (channel.stable == 3 and channel.completed >= channel.target and channel.target < ceiling
                and self.latest and time.monotonic_ns() - self.latest.sampled_ns < _STALE):
            channel.reset(channel.target + 1)

    def _available(self) -> tuple[int, int, str, str]:
        channel = self.channels[self.kind]
        budget = self.gate.limit
        if self._identity_lost:
            return budget, 0, "identity_lost", "嵌入设备身份已变化"
        if not budget:
            return 0, 0, "foreground_pressure" if self.gate.foreground else "waiting_idle", "等待前台空闲"
        target = min(self.maximum, budget, channel.target)
        room = self.maximum
        if self.profile.kv_unified:
            # Do not borrow the current front-end requests' input budget.
            tokens = self.image_tokens if self.kind == "image" else self.text_tokens
            room = (self.context - self.gate.foreground * self.text_tokens) // tokens
            if room <= 0:
                return budget, 0, "context_wait", "嵌入上下文余量不足"
        if not self.latest or time.monotonic_ns() - self.latest.sampled_ns >= _STALE:
            return budget, min(1, target), "telemetry_stale", "等待有效资源采样"
        safe = self._safe(channel, self.latest) + self.active
        if safe < min(room, target):
            return budget, safe, "resource_pressure", "嵌入资源余量不足"
        if room < target:
            return budget, room, "context_wait", "嵌入上下文余量不足"
        if budget < self.maximum:
            return budget, target, "foreground_pressure", "为前台检索让出槽位"
        if channel.slow_limit is not None or channel.protecting:
            return budget, target, "release_slow", "让槽用时较长，已缩小批次以优先保障前台检索"
        if channel.calibrated == target:
            return budget, target, "ready", "已达到校准上限"
        return budget, target, "automatic", "根据嵌入任务与资源余量自动调整"

    def snapshot(self):
        with self.lock:
            budget, target, code, reason = self._available()
            return dict(parallelForeground=self.gate.foreground, parallelBudget=budget,
                        parallelForegroundWaiting=getattr(self.gate, "waiting", 0),
                        parallelTarget=target, parallelActive=self.active, parallelLimit=self.maximum,
                        parallelBatch=self.batch, parallelReasonCode=code, parallelReason=reason)

    def __call__(self, limit: int | None = None, *, image: bool = False) -> int:
        with self.lock:
            self.kind = "image" if image else "text"
            return min(self.maximum if limit is None else limit, self._available()[1])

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

    @contextmanager
    def wave(self, count):
        with self.lock:
            self._releases()
            if not 0 < count <= self._available()[1]:
                raise _Pause
            self.batch, self.submitted, self.succeeded = count, 0, 0
            self.interval = []
            self.base = self.latest
        try:
            yield
        except BaseException as exc:
            with self.lock:
                channel = self.channels[self.kind]
                if not isinstance(exc, _Pause):
                    channel.reset(max(1, channel.target // 2))
            raise
        else:
            with self.lock:
                channel = self.channels[self.kind]
                if self.succeeded == count and self._available()[1] == channel.target:
                    if channel.protecting:
                        # A short tail cannot demonstrate that a full batch is quick enough.
                        first = min(start for start, _, _ in self.interval)
                        last = max(end for _, end, _ in self.interval)
                        channel.protecting = count != channel.target or last - first >= _QUERY_GUARD
                    if not channel.protecting:
                        channel.completed += count
                        self._advance(channel)
        finally:
            with self.lock:
                self._recent.append((self.kind, self.interval))
                self.interval = None
                self._releases()
                self.base = None

    @contextmanager
    def request(self, weight: int):
        started = None
        succeeded = False

        def submit():
            nonlocal started
            if not vision_model.alive(self.worker):
                raise Deferred
            with self.lock:
                # A batch has a fixed upper bound. A late sender cannot reuse a
                # sibling's released slot when the foreground has just arrived.
                if self.submitted + weight > self._available()[1]:
                    raise Deferred
                started = time.monotonic_ns()
                self.submitted += weight
                self.active += weight

        try:
            with observe_admission(submit):
                yield
            succeeded = True
        finally:
            if started is not None:
                with self.lock:
                    self.active -= weight
                    if succeeded:
                        self.succeeded += weight
                    self.interval.append((started, time.monotonic_ns(), weight))
