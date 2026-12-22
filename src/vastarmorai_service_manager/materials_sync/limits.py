"""Immutable settings shared by every stage of one materials crawl."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Literal


_FIELDS = {
    "requestsPerSecond": ("requests_per_second", 1, 8),
    "maxInFlight": ("max_in_flight", 1, 24),
    "parserThreads": ("parser_threads", 1, 32),
    "networkRetries": ("network_retries", 0, 5),
    "maxRoundMinutes": ("max_round_minutes", 5, 180),
    "maxRequests": ("max_requests", 100, 10000),
}


@dataclass(frozen=True, slots=True)
class CrawlLimits:
    """Omitted fields retain the original V5 crawl limits."""

    requests_per_second: int = 2
    max_in_flight: int = 4
    parser_threads: int | Literal["auto"] = 2
    network_retries: int = 2
    max_round_minutes: int = 45
    max_requests: int = 2000

    def __post_init__(self) -> None:
        for key, (name, minimum, maximum) in _FIELDS.items():
            value = getattr(self, name)
            if key == "parserThreads" and type(value) is str and value == "auto":
                continue
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"Invalid materialsSync.{key}")

    @classmethod
    def from_settings(cls, settings: dict) -> CrawlLimits:
        if not isinstance(settings, dict):
            raise ValueError("Invalid materialsSync configuration")
        return cls(**{name: settings[key] for key, (name, _, _) in _FIELDS.items() if key in settings})

    def as_dict(self) -> dict[str, int | str]:
        return {key: getattr(self, name) for key, (name, _, _) in _FIELDS.items()}

    @property
    def effective_threads(self) -> int:
        if self.parser_threads == "auto":
            return max(1, min(32, (os.process_cpu_count() or 1) // 2))
        return self.parser_threads


def crawl_options() -> dict:
    balanced = CrawlLimits(requests_per_second=4, max_in_flight=8, parser_threads="auto",
                           network_retries=3, max_round_minutes=120, max_requests=6000)
    return {
        "ranges": {key: {"minimum": minimum, "maximum": maximum}
                   for key, (_, minimum, maximum) in _FIELDS.items()},
        "presets": {
            "conservative": CrawlLimits().as_dict(),
            "balanced": balanced.as_dict(),
            "performance": replace(balanced, requests_per_second=8, max_in_flight=24).as_dict(),
        },
        "autoThreads": balanced.effective_threads,
    }
