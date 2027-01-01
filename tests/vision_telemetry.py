"""Deterministic telemetry for dispatch tests that run without a sampler."""

import time

from vastarmorai_service_manager.materials_sync.vision_resources import Sample


class LiveSample:
    """Represent a continuously refreshed snapshot while fixtures build real SQLite data."""

    cpu_cores = cpu_free = 12
    pool_cores = pool_free = worker_cores = 0
    worker = None
    pool_room = Sample.pool_room
    vram_free = (8 << 30,)
    ram_free = 32 << 30

    @property
    def sampled_ns(self):
        return time.monotonic_ns()
