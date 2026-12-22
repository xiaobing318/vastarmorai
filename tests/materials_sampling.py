"""在本机用正式采集器对照官网固定样本。仅输出 JSON 行，不保存正文或原件。

.venv/bin/python -B -m tests.materials_sampling --groups A,D,E,F,G --rounds 3
.venv/bin/python -B -m tests.materials_sampling --groups A --gif-only --rounds 1

所有时间以秒计。各次 HTTP 的阶段时间从获准发请求起算，firstByte 是首个非空正文块。
maxChunkGap 是相邻非空正文块的最大到达间隔，少于两块时省略。出错时另记末块到结束的间隔。
单项 seconds 包含排队、退避和重试，整组 seconds 包含所有样本的并发等待。
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import asynccontextmanager
from contextvars import ContextVar
import json
from statistics import median
from time import monotonic
from unittest.mock import patch

import anyio
import httpcore

from vastarmorai_service_manager.materials_sync import assets, engine
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.fetcher import BudgetExceeded, Fetcher
from vastarmorai_service_manager.materials_sync.limits import CrawlLimits


GROUPS = {"A": CrawlLimits(2, 4, 2, 2, 45, 2000), **{
    name: CrawlLimits(rate, window, "auto", 3, 120, 6000)
    for name, rate, window in (("C", 3, 8), ("D", 4, 8), ("E", 4, 12), ("F", 6, 16), ("G", 8, 24))
}}
# 固定种子和 _maintenance/source-manifest.json 中的路径，统一走采集器的主站白名单。
PAGES = ("/", "/vga/", "/Alloy/product39.html", "/download/", "/news/", "/news/News11.html",
         "/Manual/", "/policy/", "/wallpaper/")
ORIGINALS = (
    "/static/upload/file/20260115/1768467845905940.xlsx",
    "/static/upload/image/20260115/1768467774188014.jpg",
    "/static/upload/image/20230816/1692169794259990.png",
)
GIFS = (
    "/static/upload/image/20250428/1745814969113292.gif",
    "/static/upload/image/20250415/1744704894902484.gif",
    "/static/upload/image/20250401/1743487506921722.gif",
)
STAGES = {
    "connection.connect_tcp.started": "tcpStart", "connection.connect_tcp.complete": "tcpConnected",
    "connection.start_tls.complete": "tlsReady", "http11.send_request_headers.complete": "sent",
}


def show(event: str, **fields) -> None:
    print(json.dumps({"event": event, **fields}, ensure_ascii=False), flush=True)


def verify_asset(url: str, body: bytes) -> tuple[str, str]:
    return assets._mime(url, body), assets.Blob(body).digest


class Probe(Fetcher):
    """让 Fetcher 负责所有发送和重试。只在该连接池的流边界计时。"""

    def __init__(self, group: str, number: int):
        super().__init__(cancelled=lambda: False, limits=GROUPS[group])
        self.parsers = anyio.CapacityLimiter(self.limits.effective_threads)
        self.context = {"group": group, "round": number}
        self.current = ContextVar("sample")
        self.send = self.pool.stream
        self.pending: dict[int, anyio.CancelScope] = {}
        self.stopped = ""

    def stop(self, reason: str) -> None:
        # 已经发送的单项交给采集器按原规则退避和重试，取消尚在等待首次发送的单项。
        if not self.stopped:
            self.stopped = reason
            for scope in self.pending.values():
                scope.cancel()
            show("stop", **self.context, reason=reason)

    async def _request(self, url, headers, limit, *, attempt=None):
        row = self.current.get()
        entry = {"url": url, "retry": bool(attempt and attempt.retry), "bytes": 0}
        row["attempts"].append(entry)
        try:
            return await super()._request(url, headers, limit, attempt=attempt)
        except Exception as exc:
            # 在正式 fail_after 之外记录 TimeoutError，保留单次总时限与读超时的区别。
            entry["error"] = type(exc).__name__
            raise
        finally:
            if "offset" not in entry:
                # 被预算或取消拦在发送之前的等待不算一次 HTTP 请求。
                row["attempts"].pop()
            if "contentLength" in entry:
                entry["remainingBytes"] = max(0, entry["contentLength"] - entry["bytes"])
            if "seconds" in entry and "error" in entry:
                if "lastByte" in entry:
                    entry["waitAfterLastByte"] = entry["seconds"] - entry["lastByte"]
                show("attemptError", **self.context, path=row["path"], attempt=len(row["attempts"]), **entry)

    @asynccontextmanager
    async def stream(self, method, url, *, extensions, **kwargs):
        row = self.current.get()
        self.pending.pop(row["index"], None)
        entry = row["attempts"][-1]
        start = monotonic()
        entry["offset"] = start - self.started_at

        async def trace(event, info):
            if event in STAGES:
                entry[STAGES[event]] = monotonic() - start

        try:
            async with self.send(method, url, extensions={**extensions, "trace": trace}, **kwargs) as remote:
                entry.update(headers=monotonic() - start, status=remote.status)
                if remote.status in (403, 429, 503):
                    self.stop(f"HTTP {remote.status}")
                for key, value in remote.headers:
                    if key.lower() == b"content-length" and len(value) <= 12 and value.isdigit():
                        entry["contentLength"] = int(value)

                async def body():
                    notice = 10
                    async for chunk in remote.aiter_stream():
                        if chunk:
                            elapsed = monotonic() - start
                            if "lastByte" in entry:
                                gap = elapsed - entry["lastByte"]
                                entry["maxChunkGap"] = max(entry.get("maxChunkGap", 0), gap)
                            entry.setdefault("firstByte", elapsed)
                            entry["lastByte"] = elapsed
                            entry["bytes"] += len(chunk)
                            if elapsed >= notice:
                                show("progress", **self.context, path=row["path"], attempt=len(row["attempts"]),
                                     seconds=elapsed, received=entry["bytes"], total=entry.get("contentLength"))
                                notice = elapsed + 10
                        yield chunk

                yield httpcore.Response(remote.status, headers=remote.headers, content=body())
        finally:
            entry["seconds"] = monotonic() - start

    async def sample(self, index: int, phase: str, path: str) -> dict | None:
        row = dict(index=index, phase=phase, path=path, attempts=[])
        start = monotonic()
        with self.current.set(row), anyio.CancelScope() as scope:
            self.pending[index] = scope
            try:
                response = await self.get(ORIGIN + path, asset=phase == "asset")
                row.update(status=response.status, bytes=len(response.body))
                if response.status == 200:
                    if not response.body:
                        raise ValueError("响应正文为空")
                    if phase == "asset":
                        row["mime"], row["sha256"] = await anyio.to_thread.run_sync(
                            verify_asset, ORIGIN + path, response.body, limiter=self.parsers)
                    else:
                        if response.url != ORIGIN + path:
                            raise ValueError("官网页面重定向至其他地址")
                        _, blob = await anyio.to_thread.run_sync(
                            engine._parse, response.url, response.body, limiter=self.parsers)
                        row["sha256"] = blob.digest
            except ValueError as exc:
                row["error"] = str(exc)
                if isinstance(exc, BudgetExceeded):
                    self.stop("budget")
            finally:
                self.pending.pop(index, None)
        if scope.cancelled_caught:
            return None
        row["seconds"] = monotonic() - start
        show("sample", **self.context, **row)
        return row


def page_times(rows: list[dict]) -> dict:
    result = {}
    for phase in ("first", "repeat"):
        timings = [row["attempts"][-1] for row in rows if row["phase"] == phase and "sha256" in row]
        first_bytes = [t["firstByte"] for t in timings if "firstByte" in t]
        result[phase] = {"n": len(first_bytes), "medianFirstByte": median(first_bytes) if first_bytes else None,
                         "medianHeaders": median(t["headers"] for t in timings) if timings else None}
    return result


async def measure(group: str, number: int, gif_only: bool) -> tuple[dict, list[dict]]:
    plan = [("asset", path) for path in GIFS]
    if not gif_only:
        plan = ([("first", path) for path in PAGES] + plan + [("asset", path) for path in ORIGINALS]
                + [("repeat", path) for path in PAGES])
    queue = iter(enumerate(plan, 1))
    ready = {path: anyio.Event() for path in PAGES}
    rows = []
    probe = Probe(group, number)
    show("start", **probe.context, limits=probe.limits.as_dict(), samples=len(plan))

    async def worker():
        for index, (phase, path) in queue:
            if probe.stopped:
                return
            if phase == "repeat":
                await ready[path].wait()
                if probe.stopped:
                    return
            if row := await probe.sample(index, phase, path):
                rows.append(row)
            if phase == "first":
                ready[path].set()

    start = monotonic()
    with patch.object(probe.pool, "stream", probe.stream):
        async with probe, anyio.create_task_group() as tasks:
            for _ in range(min(probe.limits.max_in_flight, len(plan))):
                tasks.start_soon(worker)
    seconds = monotonic() - start
    statuses = Counter(a.get("status") for row in rows for a in row["attempts"])
    http_success = sum(row.get("status") == 200 for row in rows)
    success = sum("sha256" in row for row in rows)
    result = dict(**probe.context, **probe.stats, seconds=seconds, requests=probe.requests, bytes=probe.bytes,
                  httpSuccess=http_success, success=success, planned=len(plan), http429=statuses[429], http503=statuses[503],
                  stopped=probe.stopped, complete=success == len(plan) and not probe.stopped, pages=page_times(rows))
    show("round", **result)
    if not probe.stopped and probe.next_start > monotonic():
        await anyio.sleep(probe.next_start - monotonic())
    return result, rows


async def run(groups: list[str], rounds: int, gif_only: bool) -> int:
    runs = {g: [] for g in groups}
    records = {g: [] for g in groups}
    for number in range(1, rounds + 1):
        offset = (number - 1) % len(groups)
        for group in groups[offset:] + groups[:offset]:
            result, rows = await measure(group, number, gif_only)
            runs[group].append(result)
            records[group].extend(rows)
            if result["stopped"]:
                break
        if result["stopped"]:
            break
    passed = True
    for group, results in runs.items():
        times = [r["seconds"] for r in results if r["complete"]]
        passed &= len(times) == rounds
        show("summary", group=group, rounds=len(results), completeRounds=len(times),
             medianSeconds=median(times) if times else None, pages=page_times(records[group]),
             peakInFlight=max((r["peakInFlight"] for r in results), default=0),
             **{key: sum(r[key] for r in results) for key in
                ("httpSuccess", "success", "planned", "requests", "bytes", "retries", "timeouts", "http429", "http503")})
    return int(not passed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", default="A,D,E,F,G", help="可选 A,C,D,E,F,G，用逗号分隔")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--gif-only", action="store_true", help="只测三个慢 GIF")
    args = parser.parse_args()
    groups = [g.strip().upper() for g in args.groups.split(",")]
    if not all(g in GROUPS for g in groups) or len(set(groups)) != len(groups) or args.rounds < 1:
        parser.error("组名必须有效且不重复，轮数必须为正数")
    return anyio.run(run, groups, args.rounds, args.gif_only)


if __name__ == "__main__":
    raise SystemExit(main())
