"""Cross-check opt-in live resource observations against independent, same-task llama timings."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import ceil
from pathlib import Path
import re
from statistics import median


class InsufficientData(RuntimeError):
    """The probe may retry one longer stream before reporting an unverified result."""


@dataclass(frozen=True)
class Stream:
    first: float
    last: float
    completed: float
    frames: int
    first_ms: float
    stream_ms: float

    @property
    def stable(self) -> float:
        # Do not charge the first two seconds of decoder warmup to steady-state coverage.
        return self.first + 2


@dataclass(frozen=True)
class Timing:
    at: float
    tokens: int
    rate: float


_TG = re.compile(r"\bid\s+(\d+)\s*\|\s*task\s+(\d+)\s*\|\s*n_gen\s*=\s*(\d+),"
                 r"\s*tg\s*=\s*[\d.]+ t/s,\s*tg_3s\s*=\s*([\d.]+) t/s")


def timings(log: Path, stream: Stream) -> list[Timing]:
    """Log timestamps use the supervisor's wall clock, like liveAt. Reject ambiguous runs."""
    groups = {}
    for path in (*log.parent.glob(log.name + ".[0-9]*"), log):
        with path.open(encoding="utf-8", errors="replace") as source:
            for line in source:
                if not (match := _TG.search(line)):
                    continue
                stamp = datetime.fromisoformat(line.split(maxsplit=1)[0])
                if stamp.tzinfo is None:
                    raise InsufficientData("llama 日志时间缺少时区")
                at = stamp.timestamp()
                if stream.first <= at <= stream.last:
                    groups.setdefault((match[1], match[2]), []).append(Timing(at, int(match[3]), float(match[4])))
    if len(groups) != 1:
        raise InsufficientData("流内无法唯一确认 llama 槽位及任务")
    rows = sorted(next(iter(groups.values())), key=lambda row: row.at)
    if len(rows) < 4:
        raise InsufficientData("llama 日志不足三个有起止点的完整窗口")
    for left, right in zip(rows, rows[1:]):
        # tg_3s uses the actual time since the previous print. A skipped line, clock jump
        # or delayed log capture cannot safely establish the endpoints of that window.
        duration = right.at - left.at
        # At two print periods even an unchanged rate cannot rule out a missing intermediate record.
        if (right.tokens <= left.tokens or right.rate <= 0 or not 2.8 <= duration < 6
                or abs((right.tokens - left.tokens) / right.rate - duration) > .2):
            raise InsufficientData("llama 日志序列与实际生成间隔不一致")
    return rows


def steady_rate(stream: Stream, native: list[Timing]) -> float:
    rows = [row for row in native if stream.stable <= row.at <= stream.last]
    if stream.last - stream.stable < 15 or len(rows) < 4:
        raise InsufficientData("稳定生成不足 15 秒或有效日志窗口不足三个")
    return (rows[-1].tokens - rows[0].tokens) / (rows[-1].at - rows[0].at)


def observed(stream: Stream, samples: list[tuple[float, dict]], run) -> list[dict]:
    """Only use samples read during generation. Duplicate host snapshots cannot improve coverage."""
    duration = stream.last - stream.stable
    if duration < 15:
        raise InsufficientData("稳定生成不足 15 秒")
    unique = {}
    for seen, row in samples:
        at = row.get("liveAt")
        if (row.get("liveStatus") in ("live", "partial") and row.get("liveIntervalMs") == 500
                and at is not None and stream.first <= at <= seen <= stream.last and seen - at <= 1.5):
            unique.setdefault(at, (seen, row))
    valid = [(seen, row) for seen, row in sorted(unique.values(), key=lambda pair: pair[1]["liveAt"])
             if row.get("liveActive") == 1 and row.get("liveGenerationTps") is not None
             and (row.get("liveGenerationWindowMs") or 0) > 0 and row.get("liveUsed") is not None]
    first = min((seen for seen, row in valid if row["liveGenerationTps"] > 0), default=stream.last) - stream.first
    stable = [row for _, row in valid if row["liveAt"] >= stream.stable]
    positive = sum(row["liveGenerationTps"] > 0 for row in stable)
    expected = ceil(duration / .5)
    coverage = min(1.0, positive / expected)
    used = [row["liveUsed"] for row in stable]
    growth = len({b for a, b in zip(used, used[1:]) if b > a})
    run.event("live", stableSeconds=duration, firstPositiveMs=first * 1000, scheduled=expected,
              positive=positive, zero=len(stable) - positive, missing=max(0, expected - len(stable)),
              coverage=coverage, growth=growth)
    assert first <= 2, "流内首个可见正速率超过 2 秒"
    assert coverage >= .90, "去重并计入漏拍后，稳定段正速率覆盖率不足 90%"
    assert growth >= 3, "未确认三次独立的上下文增长"
    return stable


def accuracy(rows: list[dict], native: list[Timing], run) -> None:
    errors = []
    for left, right in zip(native, native[1:]):
        # Select on timing alone, never on how closely a rate agrees. Both ends must
        # line up to within one default sample interval, plus 50 ms of clock jitter.
        best, candidate = float("inf"), None
        for row in rows:
            end = row["liveAt"]
            start = end - (row["liveGenerationWindowMs"] or 0) / 1000
            delta = max(abs(start - left.at), abs(end - right.at))
            if delta < best:
                best, candidate = delta, row
        if best <= .55:
            rate = candidate["liveGenerationTps"]
            errors.append(abs(rate - right.rate) / right.rate)
            run.event("alignment", start=left.at, end=right.at, tokens=right.tokens - left.tokens,
                      nativeTps=right.rate, liveAt=candidate["liveAt"], liveTps=rate,
                      windowMs=candidate["liveGenerationWindowMs"], relativeError=errors[-1])
    if len(errors) < 3:
        raise InsufficientData("与 llama 实际生成窗口对齐的速率不足三组")
    error = median(errors)
    run.event("accuracy", windows=len(errors), medianRelativeError=error)
    assert error <= .15, "实时吞吐与 llama 窗口的中位相对误差超过 15%"


def released(stream: Stream, rows: list[dict], run) -> None:
    """Observe at least one complete legacy settlement interval beyond the first idle sample."""
    after = [row for row in rows if (row.get("liveAt") or 0) >= stream.completed]
    idle = sorted({row["liveAt"] for row in after if row.get("liveActive") == 0})
    assert len(idle) >= 10 and idle[-1] - idle[0] >= 5, "释放后未覆盖一个完整的结算周期"
    assert all(row.get("liveActive") == row.get("liveUsed") == 0
               and row.get("liveGenerationTps") == row.get("livePromptTps") == 0
               for row in after if row["liveAt"] >= idle[0]), "释放后实时读数出现结算尖峰"
    run.event("released", idleSeconds=idle[-1] - idle[0], idleObservations=len(idle))


def compare(pairs: list[tuple[float, float]], run) -> None:
    assert len(pairs) == 3 and all(on > 0 and off > 0 for on, off in pairs)
    drop = median((off - on) / off for on, off in pairs)
    run.event("comparison", pairs=len(pairs), medianDrop=drop)
    assert drop <= .03, "三对交替观测的稳态吞吐下降中位数超过 3%"
