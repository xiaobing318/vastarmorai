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

    def __init__(self):
        self.wave = 0
        self.peer = None
        self.shared = False
        self.foreground_slots = set()
        self.background_slots = set()

    def observe(self, reply):
        self.foreground_slots = set(reply["foregroundSlots"])
        self.shared = bool(self.wave and self.wave == reply["leaseWave"])
        if self.wave and (not self.shared or set(reply["backgroundSlots"]) != self.background_slots
                          or self.foreground_slots.intersection(self.background_slots)):
            raise ValueError("Background lease changed")

    async def exchange(self, peer, generation, lease):
        async with asyncio.timeout(.5):
            result = await peer.business_activity(wave=self.wave, lease=lease)
            if result["routeGeneration"] != generation or result["leaseWave"] != self.wave:
                raise ValueError("Gateway lease generation changed")
            return result

    async def reserve(self, peer, generation, wave, name, worker, total, free, width):
        if self.wave or not wave or not width or not free:
            return []
        self.wave, self.peer = wave, peer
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

    async def trim(self, generation, wave, slots):
        if not self.shared or self.wave != wave or not set(slots).issubset(self.background_slots):
            return False
        try:
            result = await self.exchange(self.peer, generation, {"release": slots})
            self.background_slots.difference_update(slots)
            self.observe(result)
            return True
        except IPC_ERRORS:
            self.shared = False
            return False

    async def release(self, wave, *, abandon=False):
        if not wave or self.wave != wave:
            return
        peer, self.peer = self.peer, None
        self.wave = 0
        self.shared = False
        self.background_slots.clear()
        if peer:
            try:
                async with asyncio.timeout(.2):
                    if abandon:
                        await peer.business_activity(wave=wave, lease={"abandon": True})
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

    async def acquire(self, worker, name, slots):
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
            lease=dict(pool(name, worker, len(slots), free), verify=self.ticket))
        if result["routeGeneration"] != generation or (generation, targets) != _targets(self.manager):
            raise ValueError("Reader peer changed")
        slot = result["verifySlot"]
        if type(slot) is not int or slot != -1 and slot not in free:
            raise ValueError("Invalid reader slot")
        return slot

    async def close(self, *, abandon=False):
        if self.peer:
            try:
                async with asyncio.timeout(.3):
                    lease = {"verify": -self.ticket}
                    if abandon:
                        lease["abandon"] = True
                    await self.peer.business_activity(lease=lease)
            except IPC_ERRORS:
                pass
            finally:
                await self.peer.close()
