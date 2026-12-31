"""Local business work, including requests shorter than the time between probes."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from threading import Lock
from time import monotonic_ns
from typing import Literal


class BusinessActivity:
    def __init__(self, *, role: Literal["main", "embedding"] | None = None) -> None:
        self._lock = Lock()
        self._active = self._sequence = 0
        self._last = monotonic_ns()
        self._role = role
        self._demand = self._serial = 0
        self._events: deque[tuple[int, int, int]] = deque(maxlen=128)
        self._waiting: set[int] = set()

    def demand(self, delta: int, *, waiting: bool = False, ticket: int | None = None) -> tuple[int, int]:
        """Record model demand separately from longer tool or HTTP lifetimes."""
        with self._lock:
            if (not self._role or type(delta) is not int or delta not in (-1, 1) or self._demand + delta < 0
                    or waiting and (delta != 1 or self._role != "embedding")
                    or ticket is not None and (delta != -1 or self._role != "embedding")):
                raise ValueError("Invalid model demand transition")
            self._serial += 1
            self._demand += delta
            if waiting:
                self._waiting.add(self._serial)
            if ticket is not None:
                self._waiting.discard(ticket)
            now = monotonic_ns()
            self._events.append((self._serial, now, self._demand))
            return now, self._serial

    def submitted(self, tickets: Iterable[int]) -> None:
        """One native HTTP send advances every row in the batch together."""
        with self._lock:
            self._waiting.difference_update(tickets)

    @property
    def active(self) -> int:
        with self._lock:
            return self._active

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

    def snapshot(self) -> dict:
        with self._lock:
            result = {
                "active": self._active, "sequence": self._sequence,
                "lastActivityNs": self._last, "sampledNs": monotonic_ns(),
            }
            if self._role:
                result[self._role + "Demand"] = self._demand
                result[self._role + "Events"] = [list(event) for event in self._events]
            if self._role == "embedding":
                result["embeddingWaiting"] = len(self._waiting)
            return result
