"""Bound the handoff from a verified background inference wave to foreground requests."""

import asyncio
import time


class InferenceHandoff:
    """A single worker renews one lease. Only the gateway event loop accesses it."""

    # A stalled worker cannot put foreground callers behind a whole generation.
    # Cover an entire activity tick and both slot snapshots on the local router.
    MAX_WAIT = .265
    LEASE = .35

    def __init__(self) -> None:
        self._wave = 0
        self._until = 0.0
        self._released = asyncio.Event()
        self._released.set()

    def observe(self, value: int) -> None:
        """Wave IDs use this machine's monotonic clock. A negative ID ends only that wave."""
        if value < 0:
            if -value == self._wave:
                self._released.set()
            return
        if value < self._wave or value == self._wave and self._released.is_set():
            return
        if value != self._wave:
            self._released.set()
            self._released = asyncio.Event()
            self._wave = value
        self._until = time.monotonic() + self.LEASE

    async def before_generation(self) -> None:
        event = self._released
        if event.is_set():
            return
        delay = min(self.MAX_WAIT, self._until - time.monotonic())
        if delay > 0:
            try:
                async with asyncio.timeout(delay):
                    await event.wait()
            except TimeoutError:
                pass
