"""Verified, uncached activity probes for background model workers."""
from __future__ import annotations

import asyncio
import time
import threading
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

import httpx
import psutil

from .. import processes
from ..admin_auth import AdminError
from ..session_live_ipc import LivePeer
from .slot_policy import Pressure
from .slot_leases import IPC_ERRORS, WaveLease

if TYPE_CHECKING:
    from ..supervisor import Supervisor


@dataclass(frozen=True, slots=True)
class _Endpoint:
    name: str
    host: str
    port: int
    pid: int
    created: float
    executable: str

    def record(self) -> dict:
        return {"pid": self.pid, "createTime": self.created, "executablePath": self.executable}


def _targets(manager: Supervisor) -> tuple[int, tuple[_Endpoint, ...]]:
    generation = manager.route_generation
    gateway = manager.config.raw["gateway"]
    record = manager.runtime["processes"]["gateway"]
    targets = [_Endpoint("gateway", gateway["host"], gateway["port"],
                         record["pid"], record["createTime"], record["executablePath"])]
    readers = manager.database_readers.copy()
    expected = set(manager.expected_materials())
    if (not readers or not expected.issuperset(readers) or not manager._live_key
            or manager.runtime["status"] != "running"):
        raise ValueError("Materials activity unavailable")
    for name in sorted(expected):
        info = manager.instance_states[name]
        if (info["status"] != "running"
                or manager.runtime["endpoints"].get(name) != f"http://127.0.0.1:{info['port']}/mcp"):
            raise ValueError("Materials listener not ready")
        # On Windows the verified MCP listener can be a child of its launcher.
        owner = manager.mcp_owners[name]
        pid = owner["pid"]
        launcher = manager.runtime["processes"][name]
        identity = processes.identity(pid)
        if (identity["createTime"] != owner["createTime"]
                or launcher["pid"] == pid and identity["executablePath"] != launcher["executablePath"]):
            raise ValueError("Materials listener changed")
        targets.append(_Endpoint(name, "127.0.0.1", info["port"], pid, identity["createTime"],
                                 identity["executablePath"]))
    return generation, tuple(targets)


class ActivityProbe:
    """One verified connection pool per worker, never shared with the admin UI."""

    def __init__(self, manager: Supervisor):
        self._manager = manager
        self._peers: dict[_Endpoint, LivePeer] = {}
        self._sequences: tuple[int, ...] | None = None
        self._sampled_targets: tuple[_Endpoint, ...] = ()
        self.business_observed = False
        self._last_unknown = 0
        self._lock = asyncio.Lock()
        self._lease = WaveLease()
        self._pressure = None
        self._capacity = None
        self._running = False
        self._idle_seconds = 0
        self._drain_ns = 0
        self.limit = 0
        self.supports_shared = False

    def bind(self, capacity) -> None:
        self._capacity = capacity
        self.supports_shared = True
        self._pressure = Pressure("main", capacity.parallel)

    def pause(self) -> None:
        self._running = False

    @property
    def native_queue(self) -> bool:
        """The gateway may now forward requests without an explicit slot."""
        return bool(self.wave and self._drain_ns)

    @property
    def foreground_slots(self):
        return self._lease.foreground_slots

    @property
    def pressure_history(self):
        return tuple(self._pressure.history) if self._pressure else ()

    @property
    def pressure_ns(self):
        if self._drain_ns:
            return self._drain_ns
        if self._pressure and self._pressure.history:
            return self._pressure.history[-1][0]
        return 0

    @property
    def shared(self):
        return self._lease.shared

    @property
    def wave(self):
        return self._lease.wave

    @wave.setter
    def wave(self, value):
        self._lease.wave = value

    async def reserve_wave(self, wave, name, worker, total, idle_slots, width):
        async with self._lock:
            if not self._running or not self.limit or not self._sampled_targets:
                return []
            try:
                generation, targets = _targets(self._manager)
                if targets != self._sampled_targets or generation != self._sequences[0]:
                    return []
                return await self._lease.reserve(self._peers[targets[0]], generation, wave, name, worker,
                                                 total, idle_slots, min(self.limit, width))
            except IPC_ERRORS:
                return []

    async def trim_wave(self, wave, slots):
        async with self._lock:
            return await self._lease.trim(self._manager.route_generation, wave, slots)

    async def offer_wave(self, wave: int, name: str) -> None:
        """The existing lease and its eventual release are independent of this optional notification."""
        if not self.business_observed or not wave or wave != self.wave or not self._sampled_targets:
            return
        if peer := self._peers.get(self._sampled_targets[0]):
            try:
                async with asyncio.timeout(.06):
                    await peer.business_activity(wave=wave, spare=sha256(name.encode()).hexdigest())
            except (AdminError, ValueError, OSError, RuntimeError, psutil.Error, httpx.HTTPError):
                pass

    async def release_wave(self, wave: int, *, abandon=False) -> None:
        """Notify only the last verified gateway after the cancellation proof finishes."""
        async with self._lock:
            if not self._lease.peer and self._sampled_targets:
                self._lease.peer = self._peers.get(self._sampled_targets[0])
            await self._lease.release(wave, abandon=abandon)
            if not self.wave:
                self._drain_ns = 0

    async def _probe(self, targets: tuple[_Endpoint, ...]) -> list[dict | BaseException]:
        for obsolete in self._peers.keys() - set(targets):
            await self._peers.pop(obsolete).close()
        for endpoint in targets:
            if endpoint not in self._peers:
                self._peers[endpoint] = LivePeer(
                    endpoint.host, endpoint.port, endpoint.record(),
                    self._manager._live_key if endpoint is targets[0] else "",
                )
        async with asyncio.timeout(1):
            # Complete or cancel the entire round before another dispatch can start.
            return await asyncio.gather(self._peers[targets[0]].business_activity(wave=self.wave),
                                        *(self._peers[t].business_activity() for t in targets[1:]),
                                        return_exceptions=True)

    async def ready(self, seconds: int) -> bool:
        async with self._lock:
            return await self._ready(seconds)

    async def _reconcile(self, generation, targets) -> None:
        """Supply fresh native evidence after an interrupted foreground stream."""
        from . import vision_model as model

        vision = self._capacity.vision
        target = vision.target
        async with asyncio.timeout(1.5):
            worker = await model.resident(target)
            if not worker:
                return
            async with model.connection(target) as client:
                # A contiguous prefix of /slots is not proof that the tail
                # was idle. Check the worker's independent count and binding.
                props = (await client.get("/props", params={"autoload": "false"})).raise_for_status().json()
                total = props.get("total_slots")
                if (type(total) is not int or not 1 <= total <= 4096
                        or props.get("model_alias", target.name) != target.name
                        or vision._resident == worker and total != vision._verified_parallel):
                    raise ValueError("Native pool identity changed")
                at = time.monotonic_ns()
                slots = await model.slot_snapshot(client)
                if slots.keys() != set(range(total)):
                    raise ValueError("Incomplete native pool")
                deferred = await model.deferred(client)
            if await model.resident(target) != worker or (generation, targets) != _targets(self._manager):
                return
            rows = [[slots[i].get("id_task", -1), slots[i]["is_processing"]] for i in range(len(slots))]
            sample = dict(worker=list(worker), model=sha256(target.name.encode()).hexdigest(), total=total,
                          at=at, rows=rows, deferred=deferred)
            await self._peers[targets[0]].business_activity(lease={"retired": sample})

    async def _ready(self, seconds: int) -> bool:
        self.business_observed = False
        try:
            generation, targets = _targets(self._manager)
            start = time.monotonic_ns()
            samples = await self._probe(targets)
            if ((generation, targets) != _targets(self._manager)
                    or not processes.is_alive(targets[0].record())):
                raise ValueError("Activity peer changed")
            now = time.monotonic_ns()
            if now - start > 1_000_000_000 or len(samples) != len(targets):
                raise ValueError("Activity probe expired")
            active, last, sequences = 0, self._last_unknown, []
            for index, sample in enumerate(samples):
                if not isinstance(sample, dict) or any(
                    type(sample.get(key)) is not int or sample[key] < 0
                    for key in ("active", "sequence", "lastActivityNs", "sampledNs")
                ):
                    raise ValueError("Invalid activity reply")
                # All participants use the same machine's monotonic clock.
                if (not start <= sample["sampledNs"] <= now
                        or not 0 < sample["lastActivityNs"] <= sample["sampledNs"]):
                    raise ValueError("Stale activity reply")
                if not index and (type(sample.get("routeGeneration")) is not int
                                  or sample["routeGeneration"] != generation):
                    raise ValueError("Gateway route generation changed")
                active += sample["active"]
                last = max(last, sample["lastActivityNs"])
                sequences.append(sample["sequence"])
            previous = self._sequences
            self._sequences = (generation, *sequences)
            # Distinguish a verified foreground arrival from a failed probe,
            # a replaced peer or the idle period after a completed request.
            self.business_observed = bool(
                self._sampled_targets == targets and previous and previous[0] == generation
                and all(old <= new for old, new in zip(previous[1:], sequences, strict=True))
                and (active or previous != self._sequences)
            )
            replaced = bool(previous and (previous[0] != generation or self._sampled_targets != targets))
            self._sampled_targets = targets
            if replaced:
                raise ValueError("Activity listeners changed")
            if not self._pressure:
                return not active and previous in (None, self._sequences) and start - last >= seconds * 10**9
            if seconds:
                self._idle_seconds = seconds
            if self._capacity and self._capacity.parallel != self._pressure.slots:
                self._pressure = Pressure("main", self._capacity.parallel)
            pressure = self._pressure
            pressure.observe(samples[:1] if self._capacity else samples[1:])
            if self._capacity:
                self._lease.observe(samples[0])
                if not self.wave and samples[0].get("mainPending"):
                    # Keep this round paused. A subsequent activity snapshot
                    # must confirm the gateway retired the original producer.
                    await self._reconcile(generation, targets)
            if not self._running and not self.wave:
                idle = (not active and not pressure.foreground and previous in (None, self._sequences)
                        and start - last >= self._idle_seconds * 10**9)
                if idle:
                    pressure.idle()
                    self._running = True
            drain = self._capacity and samples[0]["mainDrain"]
            if drain:
                self._drain_ns = self._drain_ns or start
            else:
                self._drain_ns = 0
            # Unpinned foreground jobs seal this wave. Once the native queue
            # clears a partial pressure tier can continue on a fresh snapshot.
            if not pressure.limit or drain and not self.wave and samples[0].get("mainPending"):
                self._running = False
                self._last_unknown = max(self._last_unknown, self.pressure_ns)
            self.limit = pressure.limit if self._running else 0
            if self._capacity:
                self._capacity.set_pressure(self.limit, pressure.foreground, pressure.waiting)
            return bool(self.limit and not drain)
        except IPC_ERRORS:
            self._last_unknown = time.monotonic_ns()
            self._running = False
            self.limit = 0
            self._lease.shared = False
            if self._pressure:
                previous_pressure = self._pressure
                self._pressure = Pressure(previous_pressure.role, previous_pressure.slots)
                self._pressure.history.extend(previous_pressure.history)
            if self._capacity:
                self._capacity.set_pressure(0, 0)
            return False

    async def close(self) -> None:
        for peer in self._peers.values():
            await peer.close()
        self._peers.clear()


class IdleGate:
    """Keep observing foreground demand while the synchronous indexer is inside an HTTP call."""

    def __init__(self, manager: Supervisor):
        self._runner = asyncio.Runner()
        self._probe = ActivityProbe(manager)
        self._thread = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._condition = threading.Condition()
        self._sample = 0
        self._seconds = 0
        self._pause = False
        self._active = False
        self._state = (0, 0, (), 0)

    @property
    def limit(self):
        return self._state[0] if time.monotonic_ns() - self._sample < 10**9 else 0

    @property
    def foreground(self):
        return self._state[1]

    @property
    def waiting(self):
        return self._state[3]

    @property
    def pressure_history(self):
        return self._state[2]

    @property
    def pressure_ns(self):
        history = self.pressure_history
        return history[-1][0] if history else 0

    @property
    def pressure_limit(self):
        history = self.pressure_history
        return history[-1][1] if history else 0

    def set_parallel(self, slots: int) -> None:
        if self._thread:
            self.reset()
        self._probe._pressure = Pressure("embedding", slots)
        self._stop.clear()
        self._thread = threading.Thread(target=self._watch, name="materials-index-pressure", daemon=True)
        self._thread.start()

    def _watch(self):
        try:
            while not self._stop.is_set():
                self._wake.wait(.05 if self._active else .25)
                with self._condition:
                    requested = self._wake.is_set()
                    self._wake.clear()
                    if self._stop.is_set():
                        break
                    observe_only = not requested and not self._active
                    if self._pause or observe_only:
                        self._probe.pause()
                        self._pause = False
                    seconds = self._seconds
                start = time.monotonic_ns()
                self._runner.run(self._probe.ready(seconds))
                with self._condition:
                    pressure = self._probe._pressure
                    if observe_only:
                        self._probe.pause()
                    limit = 0 if self._pause or observe_only else self._probe.limit
                    self._state = (limit, pressure.foreground, tuple(pressure.history), pressure.waiting)
                    self._active = bool(limit)
                    self._sample = start
                    self._condition.notify_all()
        finally:
            with self._condition:
                self._stop.set()
                self._condition.notify_all()

    def ready(self, seconds: int) -> bool:
        if not self._thread:
            return self._runner.run(self._probe.ready(seconds))
        with self._condition:
            self._seconds = seconds
            before = time.monotonic_ns()
            self._wake.set()
            self._condition.wait_for(lambda: self._sample >= before or self._stop.is_set(), 1)
            return self._sample >= before and not self._stop.is_set() and bool(self.limit)

    def pause(self):
        with self._condition:
            self._active = False
            self._pause = True
            self._state = (0, self.foreground, self.pressure_history, self.waiting)

    def reset(self):
        if self._thread:
            self._stop.set()
            self._wake.set()
            self._thread.join()
            self._thread = None
        self._probe.pause()
        self._probe._pressure = None
        self._state = (0, 0, (), 0)
        self._sample = self._seconds = 0
        self._pause = self._active = False

    def close(self) -> None:
        self.reset()
        try:
            self._runner.run(self._probe.close())
        finally:
            self._runner.close()
