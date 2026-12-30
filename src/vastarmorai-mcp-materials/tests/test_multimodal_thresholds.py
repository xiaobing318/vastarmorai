"""Exercise modality selection through the real isolated knowledge cache and frame grants."""

from dataclasses import replace
import time
from unittest.mock import Mock

import pytest

from tests import pixel_permissions
from tests.fixtures.manual_vectors import settings, repository, _publish, _worker, _official, _png
from vastarmorai_mcp_materials import embedding_client, knowledge, knowledge_vectors as vectors, pixel_access, retrieval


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

    def build(active):
        worker = _worker(repository, active, [])
        for _ in range(8):
            if not worker.due():
                return
            worker.advance(lambda: True)
        pytest.fail("索引没有完成")

    build(config)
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
    build(changed)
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
    worker = _worker(repository, settings, [])
    worker.advance(lambda: True)
    assert not worker.due()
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
