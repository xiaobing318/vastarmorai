"""Reproducible comparison on the bundled Chinese corpus with no external requests.

python -B -m tests.retrieval_benchmark --llama-install DIR --models-root DIR
The comparison needs both models. Pass --model F16 or --model Q8_0 for one.
Alternatively use --config FILE for one run with a configured embedding model.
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
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from tests.embedding_models import benchmark_model
from tests.frozen_smoke import PROJECT
from vastarmorai_mcp_materials import database, materials, retrieval, vector_store
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_mcp_materials.embedding_client import request_embeddings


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


def embed(settings: EmbeddingSettings, prompt: str, *, timeout: float = 2.0) -> retrieval.Vector:
    vector, = request_embeddings(settings, [prompt], timeout=timeout)
    return vector


def _query_prompt(query: str, settings: EmbeddingSettings) -> str | None:
    # Only the formatter's input limit is recoverable. Invalid model replies must still fail.
    try:
        return retrieval.query_prompt(query, settings)
    except ValueError:
        return None


def evidence_rank(case: Case, docs: dict, vectors: retrieval.Vectors, query: retrieval.Vector,
                  settings: EmbeddingSettings | None = None) -> dict:
    """The service retrieves whole documents. Also measure the best chunk alone."""
    doc = docs[case.path]
    scores = retrieval.vector_scores(query, (
        path for path, candidate in docs.items() if candidate.category == case.category
    ), vectors)
    rank = sorted(scores, key=scores.get, reverse=True).index(case.path) + 1
    similarities = [math.sumprod(query, chunk) for chunk in vectors[case.path]]
    best = similarities.index(max(similarities))
    prompt = list(retrieval.document_keys(doc, settings))[best][1]
    prefix, suffix, _ = retrieval.document_frame(doc.title, settings)
    passage = prompt.removeprefix(prefix).removesuffix(suffix)
    grounded = materials._evidence_status(doc.metadata) == "verified" and case.supports(doc.content_body or doc.body)
    return dict(vectorRank=rank, documentEvidence=grounded, winningChunk=best + 1, chunkEvidence=case.supports(passage))


def _document_vectors(settings: EmbeddingSettings, target: vector_store.Manifest) -> retrieval.Vectors:
    """Embed each unique input once, retaining the original passage order for evidence ranking."""
    with ThreadPoolExecutor(4) as pool:
        values = pool.map(partial(embed, settings), target.prompts.values(), buffersize=8)
        by_key = dict(zip(target.prompts, values, strict=True))
    first = next(iter(by_key.values()), None)
    if not any(vector != first for vector in by_key.values()):
        raise ValueError("Collapsed vectors")
    return {path: tuple(by_key[key] for key in keys) for path, keys in target.documents.items()}


def evaluate(settings: EmbeddingSettings, *, snapshot=None) -> dict:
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
    target = vector_store.manifest("benchmark", corpus.pinned.documents, settings)
    print(json.dumps({"pid": settings.pid, "model": settings.model, "dimensions": settings.dimensions,
                      "inputBytes": settings.input_bytes, "chunks": sum(map(len, target.documents.values())),
                      "uniquePrompts": len(target.prompts)}), flush=True)
    vectors = _document_vectors(settings, target)
    del target

    def index(case: Case) -> Corpus:
        return filtered if case.group == "withdrawn" else corpus

    def vector_result(case: Case):
        if case.evidence == "-":
            return {"vectorRank": None}
        prompt = _query_prompt(case.query, settings)
        if prompt is None:
            return {"vectorRank": None, "vectorOverBudget": True}
        vector = embed(settings, prompt)
        return evidence_rank(case, docs, vectors, vector, settings)

    with ThreadPoolExecutor(4) as pool:
        pure = list(pool.map(vector_result, cases))

    # The managed search formats the normalized scope, which may have a different
    # byte length from the original question used in the pure vector test.
    over_budget = ContextVar("hybrid_over_budget")

    def request(case: Case):
        over_budget.set(False)
        start = time.perf_counter()
        rows = index(case).search(case.category, case.query)["results"]
        latency = (time.perf_counter() - start) * 1000
        paths = [row["relativePath"] for row in rows if row["content"]]
        if case.evidence == "-":
            return paths, latency, over_budget.get()
        rank = next((i for i, row in enumerate(rows, 1)
                     if row["relativePath"] == case.path and case.supports(row["content"])), None)
        return rank, latency, over_budget.get()

    def hybrid(candidates, query, hits):
        deadline = query.semantic_deadline

        def score(paths):
            prompt = _query_prompt(query.text, settings)
            if prompt is None:
                over_budget.set(True)
                return {}
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                raise TimeoutError
            vector = embed(settings, prompt, timeout=timeout)
            return retrieval.vector_scores(vector, paths, vectors, deadline=deadline)

        try:
            mixed = retrieval.hybrid_hits(candidates, query, hits, score, settings.min_similarity, deadline=deadline)
            return mixed if time.monotonic() <= deadline else hits
        except TimeoutError:
            return hits

    def run():
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(request, cases[:4]))
            results, delays, fallbacks = zip(*pool.map(request, cases))
        return results, round(sorted(delays)[math.ceil(0.95 * len(delays)) - 1], 2), fallbacks

    lexical, before, _ = run()
    corpus.rerank = filtered.rerank = hybrid
    mixed, after, fallbacks = run()
    rows = []
    for case, raw, old, new, fallback in zip(cases, pure, lexical, mixed, fallbacks, strict=True):
        rows.append(dict(group=case.group, query=case.query, path=case.path,
                         **raw, lexical=old, hybrid=new, hybridOverBudget=fallback))
    return {"rows": rows, "lexicalP95ms": before, "hybridP95ms": after}


def vector_hit(row: dict) -> bool:
    return row["vectorRank"] is not None and row["vectorRank"] <= 5 and row["documentEvidence"]


def _negative(row: dict) -> bool:
    return row["vectorRank"] is None and not row.get("vectorOverBudget")


def compare_models(before: list[dict], after: list[dict]) -> dict:
    """Gate each corpus separately. A gain elsewhere cannot cover a lost exact answer."""
    counts = defaultdict(lambda: [0, 0])
    regressions, changes, unscored, fallbacks = [], [], [], []
    for old, new in zip(before, after, strict=True):
        if (_negative(old) != _negative(new)
                or any(old[key] != new[key] for key in ("query", "path", "group", "lexical"))):
            raise ValueError("Mismatched questions or baseline")
        if old.get("hybridOverBudget") or new.get("hybridOverBudget"):
            fallbacks.append(old["query"])
        if _negative(old):
            if set(new["hybrid"]) - set(old["hybrid"]):
                regressions.append(new["query"])
            continue
        group = old["group"]
        counts[group][0] += vector_hit(old)
        counts[group][1] += vector_hit(new)
        if old["vectorRank"] is None or new["vectorRank"] is None:
            unscored.append(old["query"])
            continue
        if not old["documentEvidence"] or not new["documentEvidence"]:
            regressions.append(new["query"])
        elif group != "natural" and vector_hit(old) and not vector_hit(new):
            regressions.append(new["query"])
        if old["vectorRank"] != new["vectorRank"]:
            changes.append((old["query"], old["vectorRank"], new["vectorRank"]))
    passed = not (regressions or unscored or fallbacks) and all(f16 >= q8 for q8, f16 in counts.values())
    return dict(pureVectorPass=passed, top5ByGroup=dict(counts), regressions=regressions, rankChanges=changes,
                vectorUnscored=unscored, hybridOverBudget=fallbacks)


def report(model: str, results: dict) -> dict:
    rows = results["rows"]
    positives = [row for row in rows if not _negative(row)]
    unscored = [row["query"] for row in positives if row["vectorRank"] is None]
    fallbacks = [row["query"] for row in rows if row.get("hybridOverBudget")]
    natural = [row for row in rows if row["group"] == "natural"]
    gains = sum(bool(row["hybrid"]) - bool(row["lexical"]) for row in natural)
    regressions = []
    for row in rows:
        print(json.dumps({"model": model, **row}, ensure_ascii=False))
        if _negative(row):
            if row["path"] in row["hybrid"] or set(row["hybrid"]) - set(row["lexical"]):
                regressions.append(row["query"])
        elif (row["vectorRank"] is not None and not row["documentEvidence"]) or (row["group"] != "natural" and (
            not row["hybrid"] or row["hybrid"] > (row["lexical"] or 5)
        )):
            regressions.append(row["query"])
    summary = dict(model=model, positives=len(positives), negatives=len(rows) - len(positives),
                   vectorScored=len(positives) - len(unscored), vectorUnscored=unscored, hybridOverBudget=fallbacks,
                   top5=sum(map(vector_hit, positives)),
                   winningChunkTop5=sum(vector_hit(row) and row["chunkEvidence"] for row in positives),
                   natural=len(natural), baseline=sum(bool(row["lexical"]) for row in natural),
                   hybrid=sum(bool(row["hybrid"]) for row in natural),
                   gainPercentagePoints=round(gains * 100 / len(natural), 2), regressions=regressions,
                   lexicalP95ms=results["lexicalP95ms"], hybridP95ms=results["hybridP95ms"],
                   hybridPass=gains >= len(natural) / 20 and not (regressions or unscored or fallbacks)
                   and results["hybridP95ms"] - results["lexicalP95ms"] <= 300)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--llama-install", type=Path)
    parser.add_argument("--models-root", type=Path)
    parser.add_argument("--model", choices=["F16", "Q8_0"])
    parser.add_argument("--database", type=Path, help="Synchronized materials.sqlite3 export, read-only")
    args = parser.parse_args()
    if args.config:
        if args.llama_install or args.models_root or args.model:
            parser.error("Use --config independently of --llama-install, --models-root and --model")
        models = [None]
    else:
        if not args.llama_install or not args.models_root:
            parser.error("Provide --config or both --llama-install and --models-root")
        models = [args.model] if args.model else ["Q8_0", "F16"]
    snapshot = None
    if args.database:
        source = database.snapshot(args.database.resolve(strict=True))
        snapshot = build_snapshot(source)
        print(json.dumps({"version": source.version, "epoch": source.head.epoch, "documents": len(source.documents)}))
    runs = []
    failures = []
    for quant in models:
        result = benchmark_model(args.config or PROJECT / "vastarmorai.json", partial(evaluate, snapshot=snapshot),
                                 install=args.llama_install, models=args.models_root, quant=quant)
        quant = quant or "configured"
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
