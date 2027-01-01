"""Run-scoped, authenticated model slot coordination with the gateway."""

from __future__ import annotations

import asyncio
from hashlib import sha256
import time

import httpx
import psutil

from ..admin_auth import AdminError

IPC_ERRORS = (AdminError, KeyError, AttributeError, TypeError, ValueError, OSError,
              RuntimeError, psutil.Error, httpx.HTTPError)


def pool(name, worker, total, free):
    return dict(model=sha256(name.encode()).hexdigest(), worker=list(worker), total=total, free=list(free))


class WaveLease:
    """All exchanges run under the activity probe's lock in a single worker loop."""

    def __init__(self, on_snapshot=None):
        self._on_snapshot = on_snapshot
        self.wave = 0
        self.peer = None
        self._generation = None
        self.shared = False
        self.foreground_slots = set()
        self.background_slots = set()
        self._requested = set()
        self._returning = set()

    def observe(self, reply):
        self.foreground_slots = set(reply["foregroundSlots"])
        self.shared = bool(self.wave and self.wave == reply["leaseWave"])
        if not self.wave:
            return
        reported = set(reply["backgroundSlots"])
        if self.shared and self._returning and reported == self.background_slots - self._returning:
            self.background_slots = reported
            self._returning.clear()
        if (not self.shared or reported != self.background_slots
                or self.foreground_slots.intersection(self.background_slots)):
            raise ValueError("Background lease changed")

    async def exchange(self, peer, generation, lease):
        # Reserve time for one read after an interrupted partial return
        # without consuming the gateway's entire heartbeat interval.
        async with asyncio.timeout(.25 if not lease or "release" in lease else .5):
            result = await peer.business_activity(wave=self.wave if lease else 0, lease=lease)
            if result["routeGeneration"] != generation:
                raise ValueError("Gateway lease generation changed")
            # A denied reservation can itself carry the first queue signal.
            if self._on_snapshot:
                self._on_snapshot(result)
            if result["leaseWave"] != self.wave:
                raise ValueError("Gateway wave changed")
            return result

    async def reserve(self, peer, generation, wave, name, worker, total, free, width):
        if self.wave or not wave or not width or not free:
            return []
        self.wave, self.peer, self._generation = wave, peer, generation
        try:
            result = await self.exchange(peer, generation, dict(pool(name, worker, total, free), width=width))
            slots = result["backgroundSlots"]
            self.background_slots = set(slots)
            if (not result["mainDrain"] and 0 < len(slots) <= width and len(self.background_slots) == len(slots)
                    and self.background_slots.issubset(free)):
                self.observe(result)
                return slots
        except IPC_ERRORS:
            pass
        await self.release(wave)
        return []

    async def authorize(self, generation, wave, slot) -> tuple[int, int] | None:
        """Consume the right to ask once, even if the gateway reply is lost."""
        if (not self.shared or self.wave != wave or generation != self._generation
                or self._returning or slot in self._requested or slot not in self.background_slots):
            return None
        self._requested.add(slot)
        start = time.monotonic_ns()
        try:
            result = await self.exchange(self.peer, generation, {"authorize": slot})
            self.observe(result)
            at, until = result["authorizedNs"], result["leaseUntilNs"]
            if (type(at) is int and type(until) is int and start <= at <= time.monotonic_ns() < until
                    and not result["mainDrain"] and not result["mainWaiting"]):
                return at, until
        except IPC_ERRORS:
            pass
        return None

    async def trim(self, generation, wave, slots):
        if (not self.shared or self.wave != wave or generation != self._generation
                or self._returning or not set(slots).issubset(self.background_slots)):
            return False
        self._returning = set(slots)
        try:
            try:
                result = await self.exchange(self.peer, generation, {"release": slots})
            except IPC_ERRORS:
                # The gateway might already have assigned these slots to
                # foreground work. Reconcile on the same wave, never resend.
                result = await self.exchange(self.peer, generation, None)
            self.observe(result)
            return not self._returning
        except IPC_ERRORS:
            return False

    async def release(self, wave, *, abandon=False, invalidate=False):
        if not wave or self.wave != wave:
            return
        peer, self.peer = self.peer, None
        self._generation = None
        self.wave = 0
        self.shared = False
        self.background_slots.clear()
        self._requested.clear()
        self._returning.clear()
        if peer:
            try:
                async with asyncio.timeout(.2):
                    if abandon:
                        await peer.business_activity(wave=wave, lease={"abandon": True})
                    elif invalidate:
                        await peer.business_activity(wave=wave, lease={"invalidate": True})
                    else:
                        await peer.business_activity(wave=-wave)
            except IPC_ERRORS:
                # Unreachable gateways expire their own lease.
                pass


class ReaderLease:
    """One foreground generation, including time spent waiting for a slot."""

    def __init__(self, manager, generation):
        self.manager = manager
        self.generation = generation
        self.ticket = time.monotonic_ns()
        self.peer = None

    async def acquire(self, worker, name, slots, sampled_ns):
        from .activity import _targets
        from ..session_live_ipc import LivePeer

        generation, targets = _targets(self.manager)
        if generation != self.generation:
            raise ValueError("Reader generation changed")
        endpoint = targets[0]
        if not self.peer:
            self.peer = LivePeer(endpoint.host, endpoint.port, endpoint.record(), self.manager._live_key)
        free = [slot for slot, used in slots.items() if not used]
        result = await self.peer.business_activity(
            lease=dict(pool(name, worker, len(slots), free), verify=self.ticket, sampledNs=sampled_ns))
        if result["routeGeneration"] != generation or (generation, targets) != _targets(self.manager):
            raise ValueError("Reader peer changed")
        slot = result["verifySlot"]
        if type(slot) is not int or slot != -1 and slot not in free:
            raise ValueError("Invalid reader slot")
        return slot

    async def close(self, *, abandon=False, invalidate=False):
        if self.peer:
            try:
                async with asyncio.timeout(.3):
                    lease = {"verify": -self.ticket}
                    if abandon:
                        lease["abandon"] = True
                    elif invalidate:
                        lease["invalidate"] = True
                    await self.peer.business_activity(lease=lease)
            except IPC_ERRORS:
                pass
            finally:
                await self.peer.close()
