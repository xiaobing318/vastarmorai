"""A private review governs both original replay and live vector scoring."""

from functools import partial
from types import SimpleNamespace
import time
from unittest.mock import Mock

import anyio
import pytest

from tests import pixel_permissions
from tests.fixtures.manual_vectors import _official, _png, _publish, repository, settings
from tests.fixtures.manual_verification import channel, manager
from vastarmorai_mcp_materials import embedding_client, knowledge_vectors as vectors, pixel_access, retrieval
from vastarmorai_service_manager.materials_sync import (
    knowledge_embeddings, pixel_access as service, preview_store,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.request_gate import Writes


def _bind(scheduler, effort="high"):
    queue = scheduler.intake
    queue.preview_generation = preview_store.bind_reasoning(queue, "model", effort, managed="resident")
    scheduler.vision.preview_generation = queue.preview_generation


def _scheduler(repository):
    vision = SimpleNamespace(unreleased=False, identities={"visual": "model"}, _resident=(1, 2, 3.0),
                             current=lambda purpose: purpose == "public_review")
    scheduler = SimpleNamespace(repository=repository, available=True, intake=Intake(repository), vision=vision)
    _bind(scheduler)
    return scheduler


def _approve(scheduler, owner):
    revision, queue = scheduler.repository.head().revision, scheduler.intake
    target, = [t for t in preview_store.targets(queue, revision, "model") if t["owner"] == owner]
    preview_store.save_review(queue, revision, "model", target, target["cursor"] + 1, "allowed")


def _index(scheduler, settings, monkeypatch):
    query = retrieval.checked_vector([1., 0., 0.])
    monkeypatch.setattr(embedding_client, "request_embeddings", lambda s, prompts, **kw: [query] * len(prompts))
    image = Mock(return_value=query)
    monkeypatch.setattr(embedding_client, "request_image", image)
    index = knowledge_embeddings.KnowledgeIndex(
        scheduler.repository, settings.embedding, Writes(), lambda: False, lambda status: None,
        permits=partial(service.current, scheduler),
    )
    return index, image


def _run(index):
    index._check_after = 0
    for _ in range(8):
        if not index.due():
            return
        index.advance(lambda: True)
    pytest.fail("索引未完成")


async def test_actual_reader_channel_only_ranks_the_approved_owner_and_generation(
        settings, repository, monkeypatch, channel, manager):
    _publish(repository, _png(128))
    source = repository.snapshot()
    revision = source.head.revision
    first, second = sorted(source.knowledge)
    scheduler = manager.materials_sync
    state = _scheduler(repository)
    scheduler.repository, scheduler.intake, scheduler.vision = repository, state.intake, state.vision
    index, image = _index(scheduler, settings, monkeypatch)

    async def rank(*channels):
        return await anyio.to_thread.run_sync(partial(vectors.score, settings, revision, "测试",
                                                     source.knowledge, channels=channels))

    _run(index)
    assert not image.called and not await rank("image") and await rank("original")
    assert not vectors.plan(revision, source.knowledge, settings.embedding).images
    _approve(scheduler, first)
    grants = service.current(scheduler, revision)
    assert grants.frames and grants == pixel_permissions.current(repository.path, revision)
    assert not grants.key(revision, second, source.knowledge[first], 1)
    assert not grants.key("old", first, source.knowledge[first], 1)
    assert not grants.key(revision, first, source.knowledge[first], 0)
    assert not grants.key(revision, first, {**source.knowledge[first], "digest": "0" * 64}, 1)
    _run(index)
    assert image.call_count == 1
    assert await rank("image") == {(first, 1): 1.0}
    assert not vectors.score(settings, revision, "测试", source.knowledge, channels=["image"])

    preview_store.invalidate_reasoning(scheduler.intake)
    assert not await rank("image") and await rank("original")
    _bind(scheduler, "low")
    _bind(scheduler)
    assert not await rank("image")
    _approve(scheduler, first)
    assert service.current(scheduler, revision).generation != grants.generation
    assert not await rank("image")
    _run(index)
    assert image.call_count == 2 and await rank("image") == {(first, 1): 1.0}
    scheduler.vision.current = lambda _: False
    assert not await rank("image") and await rank("original")


@pytest.mark.parametrize("during", ["decode", "response"])
def test_permission_retired_during_image_work_blocks_dispatch_or_storage(settings, repository, monkeypatch, during):
    _publish(repository, _png(160), counts=(1,))
    scheduler = _scheduler(repository)
    owner, = repository.snapshot().knowledge
    _approve(scheduler, owner)
    index, image = _index(scheduler, settings, monkeypatch)
    original = knowledge_embeddings._view
    put = Mock(wraps=knowledge_embeddings.vector_cache.put)
    monkeypatch.setattr(knowledge_embeddings.vector_cache, "put", put)

    def decode(*args):
        png = original(*args)
        if during == "decode":
            preview_store.invalidate_reasoning(scheduler.intake)
        return png

    def response(*args, **kwargs):
        preview_store.invalidate_reasoning(scheduler.intake)
        return image.return_value

    monkeypatch.setattr(knowledge_embeddings, "_view", decode)
    image.side_effect = response
    _run(index)
    assert image.call_count == int(during == "response")
    assert index.progress["imageDone"] == index.progress["imageTotal"] == 0
    put.assert_not_called()
    assert index.progress["textDone"] == index.progress["textTotal"] > 0


def test_official_veto_retires_cached_vectors_immediately(settings, repository, monkeypatch):
    owner = _official(repository, _png(120), archive=True)
    source = repository.snapshot()
    scheduler = _scheduler(repository)
    revision = source.head.revision
    index, image = _index(scheduler, settings, monkeypatch)
    monkeypatch.setattr(pixel_access, "fetch", lambda rev, _: service.current(scheduler, rev))

    def rank():
        return vectors.official_scores(settings, revision, image.return_value, [owner], source.official,
                                       time.monotonic() + 2)

    _run(index)
    assert not image.called and not rank()
    _approve(scheduler, owner)
    _run(index)
    assert image.call_count == 1 and rank() == {owner: 1}
    key, = preview_store.official_images(scheduler.intake, revision)
    preview_store.disable_official(scheduler.intake, revision, key["key"])
    assert not rank()
    _run(index)
    assert image.call_count == 1


def test_late_policy_change_drops_only_image_scores_and_leaves_the_queue_untouched(
        settings, repository, monkeypatch):
    _publish(repository, _png(120), counts=(1,))
    scheduler = _scheduler(repository)
    source = repository.snapshot()
    revision = source.head.revision
    owner, = source.knowledge
    _approve(scheduler, owner)
    index, image = _index(scheduler, settings, monkeypatch)
    text_vector = retrieval.checked_vector([0., 1., 0.])
    monkeypatch.setattr(embedding_client, "request_embeddings", lambda s, p, **kw: [text_vector] * len(p))
    _run(index)
    assert image.call_count == 1
    queue = scheduler.intake.path
    before = queue.stat()
    monkeypatch.setattr(pixel_access, "fetch", lambda rev, _: service.current(scheduler, rev))
    assert pixel_permissions.current(repository.path, revision) == index._access
    assert queue.stat().st_mtime_ns == before.st_mtime_ns

    def score(*channels):
        return vectors.score(settings, revision, "核读", source.knowledge, channels=channels)

    monkeypatch.setattr(embedding_client, "request_embeddings", lambda *_a, **_kw: [image.return_value])
    assert score("original", "image") == {(owner, 1): 1}

    def retire(*args, **kwargs):
        preview_store.invalidate_reasoning(scheduler.intake)
        return [image.return_value]

    monkeypatch.setattr(embedding_client, "request_embeddings", retire)
    assert not score("original", "image")
    monkeypatch.setattr(embedding_client, "request_embeddings", lambda *_a, **_kw: [text_vector])
    assert score("original", "image") == {(owner, 1): 1}
