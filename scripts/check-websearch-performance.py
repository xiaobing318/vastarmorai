"""Measure long-query ranking, status and cancellation locally with simulated DeepSeek responses."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from contextvars import ContextVar
from dataclasses import asdict
from unittest.mock import patch

from vastarmorai_mcp_websearch import paid, search
from vastarmorai_mcp_websearch.network import Response
from vastarmorai_mcp_websearch.serp import Candidate
from vastarmorai_mcp_websearch.service import WebService


ROUNDS = 20
QUERY = " ".join(f"Python 3.{i}" for i in range(750))
SNIPPET = " ".join(f"Python 3.{i}" for i in range(60))
ROWS = [Candidate(f"https://example.org/{i}", "Python", SNIPPET) for i in range(100)]
ARGS = {"query": QUERY, "limit": 10}
KEY = "offline-fixture-key"
RESPONSE = Response(paid.ENDPOINTS["deepseek"], 200, {}, json.dumps({"results": list(map(asdict, ROWS))}).encode())


def check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def p95(samples: list[float]) -> float:
    check(len(samples) == ROUNDS, "Missing samples")
    return sorted(samples)[math.ceil(0.95 * ROUNDS) - 1]


def ranking_ms() -> float:
    args = search.normalize_search(ARGS)
    samples = []
    for i in range(ROUNDS + 1):
        start = time.perf_counter()
        rows, matched, comparison = search._ranked(ROWS, "deepseek", args)
        elapsed = time.perf_counter() - start
        check(len(rows) == 10 and comparison and not matched, "Unexpected comparison result")
        if i:  # Exclude the warm-up.
            samples.append(1000 * elapsed)
    return p95(samples)


async def sample(cancel: bool) -> float:
    loop = asyncio.get_running_loop()
    web = WebService("deepseek", KEY)
    owners = [object() for _ in range(5)]
    owner = ContextVar("owner")
    victim = owners[-1] if cancel else None
    expected = set(owners) - {victim}
    arrived, ranked = set(), set()
    ready, scheduled = loop.create_future(), loop.create_future()
    release, parked = asyncio.Event(), asyncio.Event()
    transport_cancelled = asyncio.Event()
    rank = search._ranked

    async def request(session):
        owner.set(session)
        return await web.call(session, "web_search", ARGS)

    async def fetch(url, **options):
        check(url == RESPONSE.url and json.loads(options["body"])["query"] == QUERY, "Unexpected request")
        session = owner.get()
        check(session not in arrived, "Repeated request")
        arrived.add(session)
        if len(arrived) == 5:
            ready.set_result(None)
        if session is victim:
            try:
                await parked.wait()
            except asyncio.CancelledError:
                transport_cancelled.set()
                raise
        else:
            await release.wait()
        return RESPONSE

    def tracked_rank(candidates, provider, args):
        session = owner.get()
        check(session in expected and session not in ranked and len(candidates) == 100, "Invalid ranking sample")
        ranked.add(session)
        if not scheduled.done():
            # Wake the probe at the start of synchronous ranking so its delay includes event-loop stalls.
            scheduled.set_result(loop.time())
        return rank(candidates, provider, args)

    async def unexpected(*args, **kwargs):
        raise RuntimeError("Unexpected free request")

    async def drain():
        # The caller can exit before its worker and transport finish cancellation.
        while web.upstream or web._retiring or web.engine._closing:
            await asyncio.sleep(0.001)

    with (patch.object(paid, "fetch", fetch), patch.object(search, "fetch", unexpected),
          patch.object(search, "_ranked", tracked_rank)):
        tasks = [asyncio.create_task(request(session)) for session in owners]
        try:
            async with asyncio.timeout(20):
                async with asyncio.timeout(5):
                    done, _ = await asyncio.wait([ready, *tasks], return_when=asyncio.FIRST_COMPLETED)
                    for task in done - {ready}:
                        error = None if task.cancelled() else task.exception()
                        reason = getattr(error, "code", type(error).__name__ if error else "early exit")
                        raise RuntimeError(f"Search exited before all five arrived ({reason})")
                release.set()
                start = await scheduled
                if cancel:
                    check(tasks[-1].cancel(), "Target already finished")
                    result, = await asyncio.gather(tasks[-1], return_exceptions=True)
                    check(isinstance(result, asyncio.CancelledError), "Caller did not receive cancellation")
                    await drain()
                    check(transport_cancelled.is_set(), "Transport did not receive cancellation")
                else:
                    status = await web.call(object(), "web_search_status", {})
                    check(status["settings"]["provider_ready"], "Status unavailable")
                elapsed = loop.time() - start
                results = await asyncio.gather(*(tasks[:-1] if cancel else tasks))
                check(ranked == expected, "Missing ranking calls")
                for result in results:
                    check(result["status"] == "partial" and len(result["results"]) == 10
                          and result["provider"] == "deepseek" and not result["cache"]["hit"],
                          "Unexpected search result")
                check({key[0] for key in web.entries} == expected, "Unexpected cache write")
                return elapsed * 1000
        finally:
            async with asyncio.timeout(5):
                for task in tasks:
                    task.cancel()
                release.set()
                parked.set()
                for session in owners:
                    web.close_session(session)
                await asyncio.gather(*tasks, return_exceptions=True)
                await drain()
                check(not (web.active_calls or web.engine.active_requests or web.pending or web.entries
                           or web.cache_bytes or web._owners), "Service state leaked")


async def run(baseline: float) -> bool:
    measured = ranking_ms()
    limit = min(200, baseline / 2)
    print(f"Ranking P95 {measured:.2f} ms (limit {limit:.2f} ms)", flush=True)
    passed = measured <= limit
    for cancel, name in [(False, "Status"), (True, "Cancellation and cleanup")]:
        latency = p95([await sample(cancel) for _ in range(ROUNDS)])
        print(f"{name} P95 {latency:.2f} ms (limit 750 ms)", flush=True)
        passed &= latency <= 750
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ms", type=float, default=536, help="Same-machine ranking P95 before optimization")
    baseline = parser.parse_args().baseline_ms
    if not math.isfinite(baseline) or baseline <= 0:
        parser.error("Baseline must be finite and positive")
    raise SystemExit(int(not asyncio.run(run(baseline))))
