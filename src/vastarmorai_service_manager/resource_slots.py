"""Validate llama.cpp slot observations and derive private, per-worker counter deltas."""
from __future__ import annotations

from collections import deque

from .resource_models import live_max_age


_LIMIT = 2**53
_COUNTERS = ("id_task", "n_ctx", "n_prompt_tokens", "n_prompt_tokens_processed", "n_prompt_tokens_cache")


def index_slots(items: object) -> dict[int, dict]:
    """Lightweight state validation shared with the scheduler's idle check."""
    if not isinstance(items, list) or not items:
        raise ValueError("缺少模型槽位信息")
    states = {}
    for item in items:
        if (not isinstance(item, dict) or type(item.get("id")) is not int or item["id"] < 0
                or item["id"] in states or type(item.get("is_processing")) is not bool):
            raise ValueError("模型槽位信息无效")
        states[item["id"]] = item
    return states


def slot_counters(rows: dict[int, dict], *, live: bool = False) -> dict[int, dict]:
    """Discard prompts, generated text and settings before any observation can be retained."""
    if rows.keys() != set(range(len(rows))):
        raise ValueError("模型槽位编号不连续")
    result = {}
    busy = set()
    for i, row in rows.items():
        entry = {"id": i, "is_processing": row["is_processing"]}
        for key in _COUNTERS:
            if key in row:
                value = row[key]
                if type(value) is not int or value < 0 or live and value >= _LIMIT:
                    raise ValueError("模型槽位计数无效")
                entry[key] = value
        if entry["is_processing"]:
            if "id_task" not in entry or entry["id_task"] in busy:
                raise ValueError("模型忙槽身份无效")
            busy.add(entry["id_task"])
        if "next_token" in row:
            data = row["next_token"]
            if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
                raise ValueError("模型解码计数无效")
            # The scheduler still requires a complete decode record when present.
            if not live or "n_decoded" in data[0]:
                decoded = data[0].get("n_decoded")
                if type(decoded) is not int or decoded < 0 or live and decoded >= _LIMIT:
                    raise ValueError("模型解码计数无效")
                entry["next_token"] = [{"n_decoded": decoded}]
        result[i] = entry
    return result


def _total(values) -> int:
    result = sum(values)
    if result >= _LIMIT:
        raise ValueError("模型槽位计数合计超限")
    return result


class _Window:
    """A single span for all lanes of one metric. Per-lane decreases invalidate the span."""

    def __init__(self):
        self._previous: dict[int, int] = {}
        self._points: deque[tuple[float, int]] = deque(maxlen=64)

    def update(self, now: float, counters: dict[int, int | None], reset: bool, adjacent: bool):
        if reset or not counters or any(value is None or value < self._previous.get(i, 0)
                                       for i, value in counters.items()):
            self._points.clear()
        if None in counters.values():
            self._previous = {}
            return None, None
        self._previous = counters
        total = _total(counters.values())
        # Do not interpolate at the boundary. Keep the preceding point for slow polling.
        while len(self._points) > 1 and (adjacent or now - self._points[0][0] > 3):
            self._points.popleft()
        self._points.append((now, total))
        if not counters:
            return 0, None
        if len(self._points) == 1:
            return None, None
        start, baseline = self._points[0]
        elapsed = now - start
        rate = (total - baseline) / elapsed
        if not 0 <= rate < _LIMIT:
            raise ValueError("模型槽位速率超限")
        return rate, elapsed * 1000


class SlotTracker:
    """One observer owns this tracker for one worker generation and one target period."""

    def __init__(self, slots: int, interval_ms: int, *, embedding: bool = False):
        if (type(slots) is not int or not 0 < slots < _LIMIT
                or type(interval_ms) is not int or not 100 <= interval_ms < _LIMIT):
            raise ValueError("模型槽位数或采样间隔无效")
        self._embedding = embedding
        self._slots = slots
        self._interval = interval_ms
        self._age = live_max_age(interval_ms)
        self._reset()

    def _reset(self) -> None:
        self._tasks: dict[int, int] = {}
        self._at = self._now = None
        self._prompt = _Window()
        self._decoded = _Window()

    def observe(self, rows: object, at: float, now: float) -> dict:
        try:
            if (type(at) not in (int, float) or not 0 <= at <= 253402300799
                    or type(now) not in (int, float) or not 0 <= now < _LIMIT
                    or not isinstance(rows, list) or len(rows) != self._slots):
                raise ValueError("模型槽位采样不完整")
            return self._observe(slot_counters(index_slots(rows), live=True), at, now)
        except ValueError:
            self._reset()
            raise

    def _observe(self, slots: dict[int, dict], at: float, now: float) -> dict:
        active = {i: row for i, row in slots.items() if row["is_processing"]}
        tasks = {i: row["id_task"] for i, row in active.items()}
        # A released lane can hide a final burst. Never attribute it to a surviving task.
        reset = (self._now is None or not 0 < now - self._now <= self._age
                 or not 0 <= at - self._at <= self._age or not self._tasks.items() <= tasks.items())
        adjacent = self._interval > 3000
        prompt, prompt_ms = self._prompt.update(
            now, {i: row.get("n_prompt_tokens_processed") for i, row in active.items()}, reset, adjacent)
        if self._embedding and active and prompt == 0:
            # An encoder can complete all work between two reads or report the
            # same busy counters while a batch is computing. Neither proves idle.
            prompt = prompt_ms = None
        # prompt.tokens already includes generation written to the logical buffer.
        used = [row.get("n_prompt_tokens") for row in active.values()]
        cached = [row["n_prompt_tokens"] for row in slots.values()
                  if not row["is_processing"] and "n_prompt_tokens" in row]
        self._tasks, self._at, self._now = tasks, at, now
        usage = _total(used) if None not in used else None
        result = {
            "liveAt": at, "liveIntervalMs": self._interval, "liveActive": len(active), "liveUsed": usage,
            "idleCached": _total(cached) if cached or len(active) == self._slots else None,
            "idleReportedSlots": len(cached), "livePromptTps": prompt, "livePromptWindowMs": prompt_ms,
        }
        partial = usage is None or prompt is None
        if not self._embedding:
            decoded, decoded_ms = self._decoded.update(
                now, {i: row.get("next_token", [{}])[0].get("n_decoded") for i, row in active.items()}, reset, adjacent)
            result.update(liveGenerationTps=decoded, liveGenerationWindowMs=decoded_ms)
            partial |= decoded is None
        result["liveStatus"] = "partial" if partial else "live"
        return result
