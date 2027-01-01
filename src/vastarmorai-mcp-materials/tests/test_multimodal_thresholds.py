"""Exercise modality selection through the real isolated knowledge cache and frame grants."""

from dataclasses import replace
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests import pixel_permissions
from tests.fixtures.manual_vectors import settings, repository, _publish, _worker, _official, _png
from vastarmorai_mcp_materials import embedding_client, knowledge, knowledge_vectors as vectors, pixel_access, retrieval
from vastarmorai_mcp_materials import records, semantic_activity
from vastarmorai_mcp_runtime.activity import BusinessActivity


def _build(repository, settings):
    worker = _worker(repository, settings, [])
    for _ in range(8):
        if not worker.due():
            return
        worker.advance(lambda: True)
    pytest.fail("索引没有完成")


def test_hot_cache_reuses_vectors_but_checks_thresholds_and_permissions_on_each_query(
        settings, repository, monkeypatch):
    _publish(repository, _png(120), counts=(15,))
    path = _official(repository, _png(160), archive=False)
    snapshot = repository.snapshot()
    revision = snapshot.head.revision
    owner, = snapshot.knowledge
    service = replace(settings.embedding, min_similarity=0.73, image_min_similarity=0.52)
    config = replace(settings, embedding=service)
    grants = pixel_permissions.fixture(repository, revision)
    monkeypatch.setattr(pixel_access, "fetch", lambda *_: grants)
    result = retrieval.checked_vector([3, 4, 0])
    query = retrieval.checked_vector([1, 0, 0])
    text = Mock(return_value=[result])
    image = Mock(return_value=result)
    monkeypatch.setattr(embedding_client, "request_embeddings", text)
    monkeypatch.setattr(embedding_client, "request_image", image)

    _build(repository, config)
    assert image.call_count == 2 and text.call_count == 2
    text.return_value = [query]

    def rank(active, *, channels=vectors.CHANNELS, query_text="散热"):
        return vectors.score(active, revision, query_text, snapshot.knowledge, channels=channels)

    def website(active):
        return vectors.official_scores(active, revision, query, [path], snapshot.official, time.monotonic() + 2)

    assert website(config) == {path: pytest.approx(0.6)}
    assert rank(config) == {(owner, 1): pytest.approx(0.6)}
    assert not rank(config, channels=["copy", "original"])
    # The cached identities remain valid when only the thresholds or timeout change.
    strict = replace(config, embedding=replace(service, image_min_similarity=None, background_timeout_seconds=5))
    assert not website(strict) and not rank(strict)
    assert rank(config) and website(config)
    # A changed image frame must invalidate both image sources while reusing all text.
    changed = replace(config, embedding=replace(service, image_template="Start{image}End"))
    assert not rank(changed) and not website(changed)
    assert rank(replace(changed, embedding=replace(changed.embedding, min_similarity=0.55)))
    text.reset_mock()
    _build(repository, changed)
    assert image.call_count == 4 and not text.called
    assert rank(changed) and website(changed)
    # Revoke grants during the query. Below-threshold text must not rescue a withdrawn picture.
    def revoke(*_args, **_kwargs):
        nonlocal grants
        grants = pixel_access.NONE
        return [query]

    text.side_effect = revoke
    assert not rank(changed) and not website(changed)
    assert rank(replace(changed, embedding=replace(changed.embedding, min_similarity=0.55)))


def test_zero_similarity_survives_fact_ranking_only_for_qualified_views(settings, repository, monkeypatch):
    _publish(repository, _png(120), counts=(15,))
    snapshot = repository.snapshot()
    owner, = snapshot.knowledge
    grants = pixel_permissions.fixture(repository, snapshot.head.revision)
    monkeypatch.setattr(pixel_access, "fetch", lambda *_: grants)
    text = Mock(return_value=[retrieval.checked_vector([1, 0, 0])])
    monkeypatch.setattr(embedding_client, "request_embeddings", text)
    monkeypatch.setattr(embedding_client, "request_image", Mock(return_value=retrieval.checked_vector([0, 1, 0])))
    _build(repository, settings)
    query = "如何冷却"

    def search(vector, text_min, image_min):
        text.return_value = [retrieval.checked_vector(vector)]
        model = replace(settings.embedding, min_similarity=text_min, image_min_similarity=image_min)
        return knowledge.search(replace(settings, embedding=model), snapshot.head, snapshot.knowledge, query, 3)["results"]

    assert not knowledge._rank(snapshot.knowledge, query, {})
    assert not knowledge._rank(snapshot.knowledge, query, {(owner, 1): -0.1})
    assert not search([-1, -1, 0], 0, 0)
    assert not search([0, -1, 0], 0.73, 0)
    assert search([0, -1, 0], 0, 0.52)
    assert not search([-1, 0, 0], 0, 0.52)
    assert search([-1, 0, 0], 0.73, 0)
    grants = pixel_access.NONE
    assert not search([-1, 0, 0], 0.73, 0)
    assert search([0, -1, 0], 0, 0.52)


def test_language_hint_needs_two_distinct_individually_qualified_views(settings, repository):
    _publish(repository, b"placeholder", counts=(15,))
    snapshot = repository.snapshot()
    owner, = snapshot.knowledge
    revision = snapshot.head.revision
    permits = pixel_permissions.fixture(repository, revision)
    model = replace(settings.embedding, min_similarity=0.73, image_min_similarity=0.52)
    channels = ("original", "image")
    plan = vectors.plan(revision, snapshot.knowledge, model, channels, permits=permits)
    picture, = plan.images
    text, = plan.owners.keys() - plan.images.keys()

    def check(text_score, image_score, active=model):
        values = {text: text_score, picture: image_score}
        return vectors._corroborated(snapshot.knowledge, plan.owners, values, active, channels,
                                     time.monotonic() + 1, permits)

    assert check(0.73, 0.52) == {(owner, 1): 0.73}
    assert not check(0.72, 0.60)
    assert not check(0.90, 0.51)
    assert not check(0.85, 0.80, replace(model, image_min_similarity=0.81))


@pytest.mark.parametrize("busy,late_rank", [(False, False), (True, False), (True, True)])
def test_manual_query_demand_counts_only_embedding_and_shares_hint_budget(settings, repository, monkeypatch,
                                                                         busy, late_rank):
    _publish(repository, _png(120), counts=(15,))
    snapshot = repository.snapshot()
    grants = pixel_permissions.fixture(repository, snapshot.head.revision)
    monkeypatch.setattr(pixel_access, "fetch", lambda *_: grants)
    vector = retrieval.checked_vector([1, 0, 0])
    monkeypatch.setattr(embedding_client, "request_embeddings", lambda *a, **kw: [vector])
    monkeypatch.setattr(embedding_client, "request_image", lambda *a, **kw: vector)
    activity = BusinessActivity(role="embedding")
    with semantic_activity.capture(activity) as trace:
        _build(repository, settings)
    assert not trace.calls and not activity.snapshot()["embeddingEvents"]
    budgets = []
    probe = Mock(return_value=(1, 0))
    now = time.monotonic()
    if busy:
        model = replace(settings.embedding, worker_port=5679, worker_pid=9998, worker_started=settings.embedding.started + 1)
        settings = replace(settings, embedding=model)
        clock = SimpleNamespace(monotonic=lambda: now, monotonic_ns=lambda: int(now * 1e9))
        monkeypatch.setattr(records, "monotonic", clock.monotonic)
        for module in (retrieval, vectors, semantic_activity):
            monkeypatch.setattr(module, "time", clock)
        monkeypatch.setattr(embedding_client, "check_generation", lambda _: None)
        monkeypatch.setattr(embedding_client, "resident_pressure", probe)

    def embed(_settings, prompts, *, timeout):
        nonlocal now
        assert activity.snapshot()["embeddingDemand"] == 1
        budgets.append(timeout)
        now += .5
        return [retrieval.checked_vector([-1, 0, 0]) if len(budgets) == 1 else vector]

    monkeypatch.setattr(embedding_client, "request_embeddings", embed)
    rank = knowledge._rank

    def slow_rank(*args):
        nonlocal now
        now += 1.01
        return rank(*args)

    if late_rank:
        monkeypatch.setattr(knowledge, "_rank", slow_rank)
    with semantic_activity.capture(activity) as trace:
        result = knowledge.search(settings, snapshot.head, snapshot.knowledge, "What cools the enclosure?", 3)
    if busy:
        assert budgets == pytest.approx([2, 1.5]) and probe.call_count == 1
        assert [call["probeStatus"] for call in trace.calls] == ["busy", "shared"]
    else:
        assert len(budgets) == 2 and 0 < budgets[1] < budgets[0] <= 0.45
    assert [event[2] for event in activity.snapshot()["embeddingEvents"]] == [1, 0, 1, 0]
    report = trace.report(result["results"])
    if late_rank:
        assert report["status"] == "timeout" and not report["scored"] and not report["returnedMatches"]
        return
    assert report["status"] == "scored" and report["matches"] == report["returnedMatches"] == 1
    assert len(report["calls"]) == 2
