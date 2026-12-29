"""Deterministic telemetry for dispatch tests that run without a sampler."""

import time


class LiveSample:
    """Represent a continuously refreshed snapshot while fixtures build real SQLite data."""

    cpu_free = 12
    vram_free = (8 << 30,)
    ram_free = 32 << 30

    @property
    def sampled_ns(self):
        return time.monotonic_ns()
