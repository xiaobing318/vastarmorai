"""Fence a native WebUI withdrawal while the first live archive ID is being reserved."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic

from .session_archive import ArchiveError


type SourceMessage = tuple[str, str, int, str]


@dataclass(eq=False, slots=True)
class _Start:
    generation: int
    withdrawn_by: int | None


class LiveRemovalFence:
    """All operations run on the gateway event loop; the route bounds concurrent starts."""

    def __init__(self, *, capacity: int = 2048, ttl: float = 300, clock: Callable[[], float] = monotonic):
        self._capacity = capacity
        self._ttl = ttl
        self._clock = clock
        self._withdrawals: OrderedDict[SourceMessage, tuple[int, float]] = OrderedDict()
        self._pending: dict[SourceMessage, set[_Start]] = {}

    def _expire(self, now: float) -> None:
        while self._withdrawals and next(iter(self._withdrawals.values()))[1] <= now:
            self._withdrawals.popitem(last=False)

    @contextmanager
    def starting(self, key: SourceMessage, generation: int) -> Iterator[_Start]:
        self._expire(self._clock())
        withdrawal = self._withdrawals.get(key)
        claim = _Start(generation, withdrawal[0] if withdrawal and generation <= withdrawal[0] else None)
        active = self._pending.setdefault(key, set())
        active.add(claim)
        try:
            yield claim
        finally:
            active.remove(claim)
            if not active:
                del self._pending[key]

    def withdraw(self, key: SourceMessage, generation: int) -> bool:
        """Record a withdrawal or return an explicit capacity failure to the producer."""
        now = self._clock()
        self._expire(now)
        previous = self._withdrawals.get(key)
        if previous is None and len(self._withdrawals) >= self._capacity:
            raise ArchiveError(429, "live_capacity")
        newest = max(previous[0], generation) if previous else generation
        self._withdrawals[key] = (newest, now + self._ttl)
        self._withdrawals.move_to_end(key)
        matched = False
        for claim in self._pending.get(key, ()):
            if claim.generation <= generation:
                # Keep this fact on the admitted operation until its DB call actually finishes.
                claim.withdrawn_by = max(claim.withdrawn_by or 0, generation)
                matched = True
        return matched
