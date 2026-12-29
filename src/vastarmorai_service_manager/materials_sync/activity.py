"""Verified, uncached activity probes for background model workers."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

import httpx
import psutil

from .. import processes
from ..admin_auth import AdminError
from ..session_live_ipc import LivePeer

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
        self.wave = 0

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

    async def release_wave(self, wave: int) -> None:
        """Notify only the last verified gateway after the cancellation proof finishes."""
        if not wave or self.wave != wave:
            return
        self.wave = 0
        peer = self._peers.get(self._sampled_targets[0]) if self._sampled_targets else None
        if peer:
            try:
                async with asyncio.timeout(.2):
                    await peer.business_activity(wave=-wave)
            except (AdminError, ValueError, OSError, RuntimeError, psutil.Error, httpx.HTTPError):
                # The gateway always expires the short lease independently.
                pass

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
            self._sampled_targets = targets
            # A complete short call can fall between samples. Never dispatch on
            # the very observation that detects it, even after a slow model load.
            return (not active and previous in (None, self._sequences)
                    and start - last >= seconds * 1_000_000_000)
        except (AdminError, KeyError, TypeError, ValueError, OSError, RuntimeError, psutil.Error, httpx.HTTPError):
            self._last_unknown = time.monotonic_ns()
            return False

    async def close(self) -> None:
        for peer in self._peers.values():
            await peer.close()
        self._peers.clear()


class IdleGate:
    """The synchronous indexer owns its probe's event loop."""

    def __init__(self, manager: Supervisor):
        self._runner = asyncio.Runner()
        self._probe = ActivityProbe(manager)

    def ready(self, seconds: int) -> bool:
        return self._runner.run(self._probe.ready(seconds))

    def close(self) -> None:
        try:
            self._runner.run(self._probe.close())
        finally:
            self._runner.close()
