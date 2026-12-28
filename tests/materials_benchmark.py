"""Measure the complete MCP path on the same export with and without a ready index."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time

from tests import customer_stack, model_presets
from tests.retrieval_benchmark import Case, questions, synchronized_cases
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.server import TOOL_CATEGORIES


@dataclass(frozen=True)
class Sample:
    case: Case
    holdout: bool
    rank: int | None
    returned: frozenset[str]
    ms: float


@dataclass(frozen=True)
class Measurement:
    corpus: str
    samples: tuple[Sample, ...]

    @property
    def p95(self) -> float:
        return sorted(s.ms for s in self.samples)[math.ceil(.95 * len(self.samples)) - 1]


def _corpus(snapshot: database.Snapshot) -> str:
    # Exports have independent instance UUIDs. Compare the materialized evidence itself.
    data = [snapshot.version, snapshot.documents, snapshot.restrictions, snapshot.checked_at]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


async def measure(gateway: str, db: Path, *, model: str = model_presets.DEFAULT) -> Measurement:
    before = database.snapshot(db)
    main = questions()
    cases = main + questions(holdout=True)
    if any("htmlSha256" in source for source, in _sources(db, before.version)):
        cases = synchronized_cases(cases)
    # The four withdrawal simulations require deliberately removing published
    # documents. Do that in the separate corpus benchmark, never in a live service.
    group = [(case, i >= len(main)) for i, case in enumerate(cases) if case.group != "withdrawn"]
    tools = {category: name for name, category in TOOL_CATEGORIES.items()}

    async def worker(batch: list[tuple[Case, bool]], barrier: asyncio.Barrier) -> list[Sample]:
        async with customer_stack.connect(gateway, model) as chat:
            async def request(case: Case, holdout: bool) -> Sample:
                start = time.perf_counter()
                result = await chat.session.call_tool(tools[case.category], {"query": case.query, "limit": 5})
                delay = (time.perf_counter() - start) * 1000
                if result.isError:
                    raise ValueError(f"Failed MCP query: {case.query}")
                rows = result.structuredContent["results"]
                rank = next((i for i, row in enumerate(rows, 1)
                             if row["relativePath"] == case.path and case.evidence != "-"
                             and case.supports(row["content"])), None)
                returned = frozenset(row["relativePath"] for row in rows if row["content"])
                return Sample(case, holdout, rank, returned, delay)

            await request(*batch[0])
            await barrier.wait()
            return [await request(*args) for args in batch]

    barrier = asyncio.Barrier(4)
    async with asyncio.TaskGroup() as pool:
        jobs = [pool.create_task(worker(group[i::4], barrier)) for i in range(4)]
    if database.head(db).revision != before.head.revision:
        raise RuntimeError("The corpus changed during MCP benchmarking")
    return Measurement(_corpus(before), tuple(row for job in jobs for row in job.result()))


def _sources(db: Path, version: int) -> list[tuple[str]]:
    with database.reader(db) as connection:
        return connection.execute("SELECT source FROM documents WHERE version=?", (version,)).fetchall()


def compare(before: Measurement, after: Measurement) -> int:
    if before.corpus != after.corpus:
        raise ValueError("MCP measurements used different evidence")
    gains = {"main": [0, 0, 0], "holdout": [0, 0, 0]}
    exact = negative = 0
    failures = []
    for old, new in zip(before.samples, after.samples, strict=True):
        if (old.case, old.holdout) != (new.case, new.holdout):
            raise ValueError("Mismatched MCP benchmark questions")
        case = new.case
        if case.evidence == "-":
            negative += 1
            if case.path in new.returned or new.returned - old.returned:
                failures.append(case.query)
        elif case.group == "natural":
            counts = gains["holdout" if new.holdout else "main"]
            counts[0] += int(old.rank is not None)
            counts[1] += int(new.rank is not None)
            counts[2] += 1
        else:
            exact += 1
            if new.rank is None or new.rank > (old.rank or 5):
                failures.append(case.query)
    if (gains["main"][2], gains["holdout"][2], exact, negative) != (60, 20, 45, 21):
        raise ValueError("Incomplete installed MCP benchmark")
    success = (not failures and after.p95 - before.p95 <= 300
               and all((new - old) * 20 >= n for old, new, n in gains.values()))
    print("Installed MCP benchmark", json.dumps({
        "naturalLexicalHybridTotal": gains, "exact": exact, "negative": negative,
        "lexicalP95ms": round(before.p95, 2), "hybridP95ms": round(after.p95, 2),
        "regressions": failures, "passed": success,
    }, ensure_ascii=False), flush=True)
    return int(not success)
