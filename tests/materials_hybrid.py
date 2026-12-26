"""Contrast two real readers on the same publication while its private catalog is missing."""

from __future__ import annotations

import asyncio
from pathlib import Path
import time

import httpx

from tests import customer_stack, materials_installed as installed, materials_latency, pixel_permissions
from tests import preview_protocol, preview_samples
from tests.materials_live import show
from vastarmorai_mcp_materials import database, knowledge_vectors, retrieval, vector_store
from vastarmorai_mcp_materials.embedding_client import request_embeddings


async def _hits(gateway: str, head: database.Head, model: str) -> list[set[str]]:
    return await asyncio.gather(*(installed.probe_search(gateway, head=head, model=model, reader=reader)
                                  for reader in (installed._PRIMARY, installed._SECOND)))


def _measure(gateway, window, model, *, missing=False) -> list[set[str]]:
    target = window.target
    assert database.head(window.db) == target.head and window.cache.exists() != missing
    scores = asyncio.run(_hits(gateway, target.head, model))
    assert database.head(window.db) == target.head and window.cache.exists() != missing
    return scores


def _index_scores(gateway, window, model, expected=None):
    deadline = time.monotonic() + 10
    previous = None
    while True:
        results = _measure(gateway, window, model)
        if results[0] and results[0] == results[1] == previous and (expected is None or results[0] >= expected[0]):
            return results
        previous = results[0]
        if time.monotonic() >= deadline:
            raise AssertionError("两个内置资料实例未恢复同一版本的全部命中")
        time.sleep(.25)


def image_recall(db, head, settings, plan):
    """Rank only persisted, authorized image chunks with fresh queries to the live embedder."""
    snapshot = database.snapshot(db)
    permits = pixel_permissions.current(db, head.revision)
    assert snapshot.head == head and settings.vision and settings.min_similarity >= .7
    public, private = ([owner for owner, row in snapshot.knowledge.items() if row["name"] == name]
                       for name in ("baseline.png", "staff.png"))
    assert len(public) == len(private) == 1
    expected = (public[0], 0)
    assert permits.key(head.revision, public[0], snapshot.knowledge[public[0]], 0)
    assert not permits.key(head.revision, private[0], snapshot.knowledge[private[0]], 0)
    assert expected in plan.images.values() and not any(owner in private for owner, _ in plan.images.values())
    path = knowledge_vectors.cache_path(db)
    stamp = vector_store.stamp(path)
    indexed = vector_store.load(path, plan.target)
    assert indexed.keys() == plan.target.documents.keys()
    images = {}
    for row, stored in indexed.items():
        for digest, chunk in zip(plan.target.documents[row], stored, strict=True):
            if digest in plan.images:
                assert plan.target.prompts[digest] == ""
                images[digest] = (chunk,)
    assert images.keys() == plan.images.keys()
    prompts = (preview_samples.EXACT,
               "R8301 Qwen7-9B Q5_K Native batch median tokens/s bar chart GPU x 1 and GPU x 2 "
               "PP 512 TG 128 CTX 8192 Concurrency 4")
    hits = 0
    for ordinal, query in enumerate(prompts, 1):
        vector, = request_embeddings(settings, [retrieval.query_prompt(query, settings)], timeout=5)
        assert len(vector) == settings.dimensions
        scores = retrieval.vector_scores(vector, images, images)
        best = max(scores.values())
        winners = {plan.images[k] for k, score in scores.items() if score == best}
        target = max(score for k, score in scores.items() if plan.images[k] == expected)
        hit = winners == {expected} and target >= settings.min_similarity
        hits += hit
        show({"imageQuery": ordinal, "imageVectors": len(images), "minSimilarity": settings.min_similarity,
              "targetScore": target, "bestScore": best, "top1": hit, "privateImageExcluded": True})
    assert (database.head(db) == head and vector_store.stamp(path) == stamp
            and permits == pixel_permissions.current(db, head.revision)), "图向量测量期间版本、索引或授权已改变"
    assert hits, "图像通道未在原始相似度门槛下首位召回正例"


async def _check_peer(gateway, model, head, visuals, held):
    positive, _, negative, *_ = preview_samples.cases()
    async with customer_stack.connect(gateway, model, reader=installed._SECOND) as peer:
        assert await preview_protocol.check(peer.session, positive, visuals, head)
        assert await preview_protocol.check(peer.session, negative, visuals, head, held=held) is None


def verify(client, gateway: str, db: Path, model: str, key: str, visuals: dict, held: bool) -> None:
    window = installed.rebuild_target(client, gateway, db)
    settings = window.target.settings
    assert settings.vision and settings.dimensions and settings.model == "embeddinggemma-2"
    prompt = retrieval.query_prompt(next(iter(installed.PROBES)), settings)
    with httpx.Client(base_url=f"http://127.0.0.1:{settings.port}", timeout=5, trust_env=False) as probe:
        payload = {"model": settings.model, "input": prompt}
        assert probe.post("/v1/embeddings", json=payload).status_code in (401, 403)
    vector, = request_embeddings(settings, [prompt], timeout=5)
    assert len(vector) == settings.dimensions
    image_recall(db, window.target.head, settings, window.target.knowledge)
    asyncio.run(_check_peer(gateway, model, window.target.head, visuals, held))
    before = _index_scores(gateway, window, model)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    with httpx.Client(base_url=gateway, headers=headers, trust_env=False, timeout=60) as chat:
        materials_latency._request(chat, model)
    # The foreground request gives the two clients one idle interval before re-indexing.
    window.remove()
    lexical = _measure(gateway, window, model, missing=True)
    assert lexical[0] == lexical[1], "两个实例的无索引检索不一致"
    ready = installed._index_ready(client, gateway, db)
    window.verify(ready)
    restored = _index_scores(gateway, window, model, before)
    window.verify(ready)
    image_recall(db, window.target.head, settings, window.target.knowledge)
    show({"embedding": settings.model, "dimensions": settings.dimensions, "readers": len(before),
          "version": window.target.head.active, "catalogRebuilt": True,
          "retrieval": [{"ordinal": i, "before": q in before[0], "missing": q in lexical[0],
                         "rebuilt": q in restored[0]} for i, q in enumerate(installed.PROBES, 1)]})
    assert before[0] > lexical[0] and restored[0] >= before[0], "同一资料版本未证明混合检索带来额外命中"
