"""Local business work, including requests shorter than the time between probes."""
from __future__ import annotations

from threading import Lock
from time import monotonic_ns


class BusinessActivity:
    def __init__(self) -> None:
        self._lock = Lock()
        self._active = self._sequence = 0
        self._last = monotonic_ns()

    def enter(self) -> tuple[int, int]:
        with self._lock:
            self._active += 1
            self._sequence += 1
            self._last = monotonic_ns()
            return self._last, self._sequence

    def leave(self) -> tuple[int, int]:
        with self._lock:
            self._active -= 1
            self._sequence += 1
            self._last = monotonic_ns()
            return self._last, self._sequence

    def touch(self) -> None:
        """A WebUI lease was committed by the telemetry writer."""
        with self._lock:
            self._sequence += 1
            self._last = monotonic_ns()

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "active": self._active, "sequence": self._sequence,
                "lastActivityNs": self._last, "sampledNs": monotonic_ns(),
            }
