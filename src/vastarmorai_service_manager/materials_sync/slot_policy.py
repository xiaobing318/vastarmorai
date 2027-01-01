"""Admission policy shared by the two independent background model workers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time


EMBEDDING_RELEASE_NS = 500_000_000
_INTERVAL_NS = 250_000_000


def background_limit(slots: int, foreground: int) -> int:
    """Reserve at least a quarter of a multi-slot pool for foreground demand."""
    if slots <= 1:
        return int(slots == 1 and not foreground)
    return max(0, slots - max((slots + 3) // 4, foreground))


@dataclass(frozen=True, slots=True)
class _Cursor:
    sequence: int
    count: int


class Pressure:
    """Replay actual overlapping demand through a common observation time on this host."""

    def __init__(self, role: str, slots: int):
        self.role = role
        self.slots = slots
        self.foreground = 0
        self.waiting = 0
        self.activity = 0
        self.limit = background_limit(slots, 0)
        self.suspended = False
        self._clear = self._clear_tick = 0
        self.history: deque[tuple[int, int]] = deque(maxlen=128)
        self._cursors: list[_Cursor] = []
        self._stable = 0
        self._tick = 0
        self._watermark = 0

    def _events(self, sample, until, previous):
        count = sample[self.role + "Demand"]
        rows = sample[self.role + "Events"]
        if (type(count) is not int or count < 0 or not isinstance(rows, list) or len(rows) > 128
                or any(not isinstance(row, list) or len(row) != 3
                       or any(type(n) is not int or n < 0 for n in row)
                       or not row[0] or not 0 < row[1] <= sample["sampledNs"] for row in rows)):
            raise ValueError("Invalid model demand")
        if not rows:
            if count or previous and previous.sequence:
                raise ValueError("Missing model activity")
            return _Cursor(0, 0), []
        if (rows[0][0] == 1 and rows[0][2] != 1) or rows[-1][2] != count or any(
            seq != last + 1 or stamp < at or abs(active - before) != 1
            for (last, at, before), (seq, stamp, active) in zip(rows, rows[1:])
        ):
            raise ValueError("Inconsistent model activity")
        if previous is None:
            # On first contact reconstruct the count at the common watermark.
            # Ignore past peaks since this worker has not admitted background work yet.
            for seq, stamp, active in reversed(rows):
                if stamp <= until:
                    return _Cursor(seq, active), []
            if rows[0][0] != 1:
                raise ValueError("Missing initial model activity")
            return _Cursor(0, 0), []
        if rows[0][0] > previous.sequence + 1 or rows[-1][0] < previous.sequence:
            raise ValueError("Model activity gap")
        if rows[0][0] <= previous.sequence and rows[previous.sequence - rows[0][0]][2] != previous.count:
            raise ValueError("Model activity changed")
        cursor, events = previous, []
        for seq, stamp, active in rows:
            if seq <= previous.sequence:
                continue
            if stamp > until:
                break
            delta = active - cursor.count
            if abs(delta) != 1 or stamp < self._watermark:
                raise ValueError("Out of order model activity")
            events.append((stamp, delta))
            cursor = _Cursor(seq, active)
        return cursor, events

    def suspend(self, stamp: int) -> None:
        """Restart the clear interval without discarding the measured budget."""
        self.suspended = True
        self._clear = 0
        self._clear_tick = max(self._clear_tick, stamp)

    def observe(self, samples: list[dict], *, blocked: bool = False) -> None:
        until = min(sample["sampledNs"] for sample in samples)
        if until < self._watermark or self._cursors and len(samples) != len(self._cursors):
            raise ValueError("Model listeners changed")
        events, cursors = [], []
        waiting = 0
        for i, sample in enumerate(samples):
            cursor, changes = self._events(sample, until, self._cursors[i] if self._cursors else None)
            cursors.append(cursor)
            events.extend(changes)
            queued = sample.get(self.role + "Waiting", 0)
            if type(queued) is not int or not 0 <= queued <= sample[self.role + "Demand"]:
                raise ValueError("Invalid foreground wait count")
            # The gauge can lead the common watermark. Seal new admissions
            # immediately, but report only waiters included in the replay.
            blocked |= bool(queued)
            waiting += min(cursor.count, queued)
        self._cursors = cursors
        self.waiting = waiting
        self._watermark = until
        # Even a request that fits the reserved slots can distort CPU samples.
        if events or blocked:
            self.activity += 1
        if blocked:
            self.suspend(max(sample["sampledNs"] for sample in samples))
        elif self.suspended and until - self._clear_tick >= _INTERVAL_NS:
            self._clear_tick = until
            self._clear += 1
            self.suspended = self._clear < 3
        # Equal timestamps can occur on coarse clocks. Keep each listener's
        # sequence order so a short admission cannot sort after its release.
        for stamp, delta in sorted(events, key=lambda event: event[0]):
            self.foreground += delta
            self._reduce(stamp)
        self.foreground = sum(cursor.count for cursor in cursors)
        self._reduce(until)
        target = background_limit(self.slots, self.foreground)
        if target <= self.limit:
            self._stable = 0
        elif until - self._tick >= _INTERVAL_NS:
            self._tick = until
            self._stable += 1
            if self._stable == 3:
                self.limit = target
                self._stable = 0

    def _reduce(self, stamp: int) -> None:
        limit = background_limit(self.slots, self.foreground)
        if limit < self.limit:
            self.history.append((stamp, limit))
            self.limit = limit
        # A short return to the current pressure tier can fit between two
        # samples. A recovery needs three new stable intervals after it.
        if limit <= self.limit:
            self._stable = 0
            self._tick = stamp

    def idle(self) -> None:
        """A fully paused worker must pass the global idle gate again."""
        self.limit = background_limit(self.slots, self.foreground)
        self._stable = 0
        self._tick = time.monotonic_ns()
