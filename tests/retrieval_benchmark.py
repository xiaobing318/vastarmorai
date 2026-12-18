"""Reproducible comparison on the bundled Chinese corpus with no external requests.

python -B -m tests.retrieval_benchmark --llama-install DIR --models-root DIR
The comparison needs both models. Pass --model F16 or --model Q8_0 for one.
Use --database FILE for a separately annotated, synchronized export.
One JSON record per query, then a gate summary. No index is persisted.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import httpx

from tests.embedding_models import probe
from tests.frozen_smoke import PROJECT
from vastarmorai_mcp_materials import database, materials, retrieval
from vastarmorai_mcp_materials.database_index import build_snapshot


@dataclass(frozen=True)
class Case:
    group: str
    query: str
    path: str
    evidence: str

    @property
    def category(self) -> str:
        return self.path.split("/")[0]

    def supports(self, content: str) -> bool:
        if self.group == "driver":
            return any(all(t in line for t in self.evidence.split("|")) for line in content.splitlines())
        return all(t in content for t in self.evidence.split("|"))


def questions(*, holdout: bool = False) -> list[Case]:
    filename = "retrieval_holdout.tsv" if holdout else "retrieval_cases.tsv"
    with Path(__file__).with_name(filename).open(encoding="utf-8", newline="") as stream:
        return [Case(**row) for row in csv.DictReader(stream, delimiter="\t")]


def synchronized_cases(cases: list[Case]) -> list[Case]:
    """Pin revised wording without weakening ground truth for the bundled corpus."""
    changes = {}
    with Path(__file__).with_name("retrieval_synchronized.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["path"], row["original"]
            if key in changes or not row["synchronized"] or row["synchronized"] == "-":
                raise ValueError(f"Invalid synchronized evidence for {key}")
            changes[key] = row["synchronized"]
    if extra := changes.keys() - {(case.path, case.evidence) for case in cases}:
        raise ValueError(f"Unmatched evidence annotations: {extra}")
    return [replace(case, evidence=changes.get((case.path, case.evidence), case.evidence)) for case in cases]


class Corpus(materials.MaterialIndex):
    """Pin one immutable snapshot so file scans do not skew latency."""

    def __init__(self, withdrawn: set[str], snapshot=None):
        super().__init__(materials.MaterialSettings(PROJECT / "src/vastarmorai-materials", 5, 10, 6000, 24000))
        if snapshot is None:
            snapshot = super()._current_snapshot()
        if snapshot.errors:
            raise ValueError(snapshot.errors)
        self.rerank = None
        self.pinned = replace(snapshot, documents=tuple(
            doc for doc in snapshot.documents if doc.relative_path not in withdrawn
        ))

    def _current_snapshot(self):
        return self.pinned

    def _rank_single(self, snapshot, candidates, scope):
        hits = super()._rank_single(snapshot, candidates, scope)
        if self.rerank and retrieval.can_expand(scope, hits):
            return self.rerank(candidates, scope, hits)
        return hits


def embed(client: httpx.Client, model: str, prompt: str) -> retrieval.Vector:
    reply = client.post("/v1/embeddings", json={"model": model, "input": prompt}).raise_for_status().json()
    if not 0 < reply["usage"]["prompt_tokens"] <= 2048:
        raise ValueError("Token limit violated")
    return retrieval.checked_vector(reply["data"][0]["embedding"])


def evidence_rank(case: Case, docs: dict, vectors: retrieval.Vectors, query: retrieval.Vector) -> dict:
    """The service retrieves whole documents. Also measure the best chunk alone."""
    doc = docs[case.path]
    scores = retrieval.vector_scores(query, (
        path for path, candidate in docs.items() if candidate.category == case.category
    ), vectors)
    rank = sorted(scores, key=scores.get, reverse=True).index(case.path) + 1
    similarities = [math.sumprod(query, chunk) for chunk in vectors[case.path]]
    best = similarities.index(max(similarities))
    prompt = list(retrieval.document_keys(doc))[best][1]
    passage = prompt.removeprefix(f"title: {doc.title} | text: ")
    grounded = materials._evidence_status(doc.metadata) == "verified" and case.supports(doc.content_body or doc.body)
    return dict(vectorRank=rank, documentEvidence=grounded, winningChunk=best + 1, chunkEvidence=case.supports(passage))


def evaluate(client: httpx.Client, model: str, pid: int, *, snapshot=None) -> dict:
    cases = questions() + questions(holdout=True)
    if snapshot is not None:
        cases = synchronized_cases(cases)
    corpus = Corpus(set(), snapshot)
    filtered = Corpus({case.path for case in cases if case.group == "withdrawn"}, corpus.pinned)
    docs = {doc.relative_path: doc for doc in corpus.pinned.documents}
    missing = [case.query for case in cases if case.evidence != "-" and (
        case.path not in docs or not case.supports(docs[case.path].content_body or docs[case.path].body)
        or materials._evidence_status(docs[case.path].metadata) != "verified"
    )]
    if missing:
        raise ValueError(f"Review the following missing or unverified evidence before scoring: {missing}")
    chunks = [(doc.relative_path, prompt) for doc in corpus.pinned.documents
              for _, prompt in retrieval.document_keys(doc)]
    vectors = defaultdict(list)
    print(json.dumps({"pid": pid, "model": model, "chunks": len(chunks)}), flush=True)
    with ThreadPoolExecutor(4) as pool:
        for (path, _), vector in zip(chunks, pool.map(lambda item: embed(client, model, item[1]), chunks), strict=True):
            vectors[path].append(vector)
    if len(set(v for values in vectors.values() for v in values)) < 2:
        raise ValueError("Collapsed vectors")

    def index(case: Case) -> Corpus:
        return filtered if case.group == "withdrawn" else corpus

    def vector_result(case: Case):
        if case.evidence == "-":
            return {"vectorRank": None}
        return evidence_rank(case, docs, vectors, embed(client, model, retrieval.query_prompt(case.query)))

    with ThreadPoolExecutor(4) as pool:
        pure = list(pool.map(vector_result, cases))

    def request(case: Case):
        start = time.perf_counter()
        rows = index(case).search(case.category, case.query)["results"]
        latency = (time.perf_counter() - start) * 1000
        paths = [row["relativePath"] for row in rows if row["content"]]
        if case.evidence == "-":
            return paths, latency
        rank = next((i for i, row in enumerate(rows, 1)
                     if row["relativePath"] == case.path and case.supports(row["content"])), None)
        return rank, latency

    def hybrid(candidates, query, hits):
        vector = embed(client, model, retrieval.query_prompt(query.text))
        scores = retrieval.vector_scores(vector, (d.relative_path for d in candidates), vectors)
        return retrieval.hybrid_hits(candidates, query, hits, scores)

    def run():
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(request, cases[:4]))
            results, delays = zip(*pool.map(request, cases))
        return results, round(sorted(delays)[math.ceil(0.95 * len(delays)) - 1], 2)

    lexical, before = run()
    corpus.rerank = filtered.rerank = hybrid
    mixed, after = run()
    rows = []
    for case, raw, old, new in zip(cases, pure, lexical, mixed, strict=True):
        rows.append(dict(group=case.group, query=case.query, path=case.path,
                         **raw, lexical=old, hybrid=new))
    return {"rows": rows, "lexicalP95ms": before, "hybridP95ms": after}


def vector_hit(row: dict) -> bool:
    return row["vectorRank"] <= 5 and row["documentEvidence"]


def compare_models(before: list[dict], after: list[dict]) -> dict:
    """Gate each corpus separately. A gain elsewhere cannot cover a lost exact answer."""
    counts = defaultdict(lambda: [0, 0])
    regressions, changes = [], []
    for old, new in zip(before, after, strict=True):
        if any(old[key] != new[key] for key in ("query", "path", "group", "lexical")):
            raise ValueError("Mismatched questions or baseline")
        if old["vectorRank"] is None:
            if set(new["hybrid"]) - set(old["hybrid"]):
                regressions.append(new["query"])
            continue
        group = old["group"]
        counts[group][0] += vector_hit(old)
        counts[group][1] += vector_hit(new)
        if not old["documentEvidence"] or not new["documentEvidence"]:
            regressions.append(new["query"])
        elif group != "natural" and vector_hit(old) and not vector_hit(new):
            regressions.append(new["query"])
        if old["vectorRank"] != new["vectorRank"]:
            changes.append((old["query"], old["vectorRank"], new["vectorRank"]))
    passed = not regressions and all(f16 >= q8 for q8, f16 in counts.values())
    return dict(pureVectorPass=passed, top5ByGroup=dict(counts), regressions=regressions, rankChanges=changes)


def report(model: str, results: dict) -> dict:
    rows = results["rows"]
    positives = [row for row in rows if row["vectorRank"] is not None]
    natural = [row for row in rows if row["group"] == "natural"]
    gains = sum(bool(row["hybrid"]) - bool(row["lexical"]) for row in natural)
    regressions = []
    for row in rows:
        print(json.dumps({"model": model, **row}, ensure_ascii=False))
        if row["vectorRank"] is None:
            if row["path"] in row["hybrid"] or set(row["hybrid"]) - set(row["lexical"]):
                regressions.append(row["query"])
        elif not row["documentEvidence"] or (row["group"] != "natural" and (
            not row["hybrid"] or row["hybrid"] > (row["lexical"] or 5)
        )):
            regressions.append(row["query"])
    summary = dict(model=model, positives=len(positives), top5=sum(map(vector_hit, positives)),
                   winningChunkTop5=sum(vector_hit(row) and row["chunkEvidence"] for row in positives),
                   natural=len(natural), baseline=sum(bool(row["lexical"]) for row in natural),
                   hybrid=sum(bool(row["hybrid"]) for row in natural),
                   gainPercentagePoints=round(gains * 100 / len(natural), 2), regressions=regressions,
                   lexicalP95ms=results["lexicalP95ms"], hybridP95ms=results["hybridP95ms"],
                   hybridPass=gains >= len(natural) / 20 and not regressions
                   and results["hybridP95ms"] - results["lexicalP95ms"] <= 300)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-install", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, required=True)
    parser.add_argument("--model", choices=["F16", "Q8_0"])
    parser.add_argument("--database", type=Path, help="Synchronized materials.sqlite3 export, read-only")
    args = parser.parse_args()
    server = args.llama_install.resolve() / "bin/llama-server"
    snapshot = None
    if args.database:
        source = database.snapshot(args.database.resolve(strict=True))
        snapshot = build_snapshot(source)
        print(json.dumps({"version": source.version, "epoch": source.head.epoch, "documents": len(source.documents)}))
    runs = []
    failures = []
    for quant in [args.model] if args.model else ["Q8_0", "F16"]:
        result = probe(server, args.models_root.resolve(), PROJECT / "configure/embeddinggemma-2.ini", 1,
                       quant == "F16", callback=partial(evaluate, snapshot=snapshot), baseline_q8=quant == "Q8_0")
        split = len(questions())
        runs.append(result["rows"])
        for label, rows in ((quant, runs[-1][:split]), (quant + "/holdout", runs[-1][split:])):
            if not report(label, {**result, "rows": rows})["hybridPass"]:
                failures.append(label)
    if len(runs) == 2:
        for label, part in [("main", slice(None, split)), ("holdout", slice(split, None))]:
            check = compare_models(runs[0][part], runs[1][part])
            print(json.dumps({"set": label, **check}, ensure_ascii=False))
            if not check["pureVectorPass"]:
                failures.append(f"model comparison {label}")
    if failures:
        raise SystemExit(f"Failed retrieval gates: {', '.join(failures)}")


if __name__ == "__main__":
    main()
