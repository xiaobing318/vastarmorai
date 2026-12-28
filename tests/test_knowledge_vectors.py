"""Independent knowledge channels and generation fences, using a real isolated materials database."""
from __future__ import annotations

import base64
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from tests import pixel_permissions
from tests.evidence_fixtures import reviewed
from tests.test_knowledge_search import _record
from vastarmorai_mcp_materials import (
    database, embedding_client as client, knowledge_vectors as vectors, official_copies, retrieval,
)
from vastarmorai_mcp_materials.config import EmbeddingSettings, MaterialSettings, current_embedding
from vastarmorai_service_manager.materials_sync import embedding_model, embeddings, knowledge_embeddings, knowledge_store
from vastarmorai_service_manager.materials_sync.knowledge_images import png_bytes
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.request_gate import Writes


@pytest.fixture
def settings(tmp_path):
    service = EmbeddingSettings(12345, "1" * 64, 100, 1.0, "local",
                                str(tmp_path / "materials-embedding-1234567812345678.key"), dimensions=3, vision=True)
    return MaterialSettings(tmp_path, 3, 12, 2000, 6000, tmp_path / "materials.sqlite3", service)


def _png(width: int) -> bytes:
    gui = pytest.importorskip("PySide6.QtGui")
    image = gui.QImage(width, 40, gui.QImage.Format.Format_RGB32)
    image.fill(0xff334455)
    return png_bytes(image)


@pytest.fixture
def repository(settings):
    root = settings.root / "seed"
    doc = root / "AboutVASTARMOR/brand.md"
    doc.parent.mkdir(parents=True)
    doc.write_text('''+++
section = "AboutVASTARMOR"
title = "品牌愿景"
page_type = "brand_vision"
source_url = "https://www.vastarmor.com.cn/brand/"
verified_at = "2026-12-17"
source_status = "body_verified"
transcription_status = "not_required"
+++
# 品牌愿景

技术研发在上海和深圳。''', encoding="utf-8")
    repository = Repository(settings.database)
    repository.initialize(root)
    return repository


def _publish(repository, data: bytes, *, visual=True, counts=(15, 17)):
    entries = []
    for i, count in enumerate(counts):
        item = {"id": str(i) * 32, "name": f"sample{i}.png", "dataset": "test", "model": "reader",
                "digest": sha256(data).hexdigest(), "data": data, "expected": "",
                "baseRevision": repository.head().revision, "fragments": [
                    {"location": "未审核", "text": "", "visual": True, "facts": [], "summary": "猜测"},
                    {"location": "图片 总览", "text": f"散热目标 {count}", "visual": visual,
                     "facts": [f"散热目标 {count}", f"风扇 {count}"], "literalCount": 1, "summary": "背景摘要"},
                ]}
        entries.append(reviewed(item))

    def publish(targets, parent, version, cancelled, **kwargs):
        repository.activate(version, parent)

    knowledge_store.publish(repository, SimpleNamespace(capture=lambda: None, publish=publish), entries, lambda: False)


def _worker(repository, settings, report, *, visual=True, parallelism=None):
    return knowledge_embeddings.KnowledgeIndex(
        repository, replace(settings.embedding, vision=visual), Writes(), lambda: False, report.append,
        parallelism=parallelism, permits=lambda revision: pixel_permissions.fixture(repository, revision),
    )


@pytest.mark.parametrize("width", [120, client.IMAGE_EDGE + 150])
def test_index_shares_the_decoder_guard_then_releases_it_before_inference(
        settings, repository, monkeypatch, width):
    from vastarmorai_service_manager.materials_sync import knowledge_images

    gui = pytest.importorskip("PySide6.QtGui")
    _publish(repository, _png(width), counts=(1,))
    decode = gui.QImage.fromData
    vector = retrieval.checked_vector([1, 0, 0])
    seen = []

    def guarded(*args):
        # Check before entering Qt so a regression fails without deadlocking pytest.
        assert knowledge_images._RASTER.locked()
        seen.append("decode")
        return decode(*args)

    def send(_settings, png, **_):
        assert not knowledge_images._RASTER.locked()
        assert decode(png).width() == min(width, client.IMAGE_EDGE)
        seen.append("send")
        return vector

    monkeypatch.setattr(gui.QImage, "fromData", staticmethod(guarded))
    monkeypatch.setattr(client, "request_embeddings", lambda _, prompts, **kw: [vector] * len(prompts))
    monkeypatch.setattr(client, "request_image", send)
    worker = _worker(repository, settings, [])
    for _ in range(3):
        if worker.due():
            worker.advance(lambda: True)
    assert seen == ["decode", "send"]


def test_parallel_image_results_keep_source_order_and_one_writer(settings, repository, monkeypatch):
    _publish(repository, b"unused")
    events = []
    worker = _worker(repository, settings, events, parallelism=lambda: 2)
    first, second = retrieval.checked_vector([1, 0, 0]), retrieval.checked_vector([0, 1, 0])
    owner = threading.current_thread()
    prepared, finished, stored, batches = [], [], [], []
    second_ready = threading.Event()
    rendezvous = threading.Barrier(2, timeout=3)

    def text(service, prompts, *, timeout):
        assert 0 < timeout <= 1.95
        batches.append(prompts)
        return [first] * len(prompts)

    def view(repo, revision, item, index, official, permissions):
        assert threading.current_thread() is owner
        prepared.append(item["id"])
        return item["id"].encode()

    def image(service, png, *, timeout):
        assert threading.current_thread() is not owner and not worker.writes.active
        assert 0 < timeout <= 1.95
        rendezvous.wait()
        if png.decode() == prepared[0]:
            assert second_ready.wait(3)
            finished.append(png.decode())
            return first
        finished.append(png.decode())
        second_ready.set()
        return second

    put = knowledge_embeddings.vector_cache.put

    def write(path, target, generation, key, value):
        assert threading.current_thread() is owner and worker.writes.active == 1
        if key in worker.images:
            stored.append((worker.images[key][0], value))
        put(path, target, generation, key, value)

    monkeypatch.setattr(client, "request_embeddings", text)
    monkeypatch.setattr(client, "request_image", image)
    monkeypatch.setattr(knowledge_embeddings, "_view", view)
    monkeypatch.setattr(knowledge_embeddings.vector_cache, "put", write)
    for _ in range(4):
        if worker.due():
            worker.advance(lambda: True)
    assert [len(batch) for batch in batches] == [2, 2]
    assert finished == prepared[::-1]
    assert stored == [(prepared[0], first), (prepared[1], second)]
    assert not worker.due() and events[-1]["imageDone"] == 2 and events[-1]["textDone"] == 4


@pytest.mark.parametrize("result", ["timeout", "reject", "stale"])
def test_two_image_wave_retires_transport_or_isolates_rejection(settings, repository, monkeypatch, result):
    _publish(repository, b"unused")
    events = []
    query = retrieval.checked_vector([1, 0, 0])
    text = Mock(side_effect=lambda s, prompts, **kw: [query] * len(prompts))
    worker = _worker(repository, settings, events, parallelism=lambda: 2)
    rendezvous = threading.Barrier(2, timeout=3)
    finished = threading.Event()

    def image(service, png, *, timeout):
        rendezvous.wait()
        if png.startswith(b"0"):
            if result == "timeout":
                raise TimeoutError
            if result == "reject":
                raise ValueError("unavailable")
            repository.restrict({"AboutVASTARMOR/brand.md": "已变更"})
        finished.set()
        return query

    monkeypatch.setattr(client, "request_embeddings", text)
    monkeypatch.setattr(client, "request_image", image)
    monkeypatch.setattr(knowledge_embeddings, "_view", lambda repo, revision, item, *_: item["id"].encode())

    def run():
        for _ in range(4):
            worker.advance(lambda: True)
            if finished.is_set():
                break

    if result == "timeout":
        with pytest.raises(knowledge_embeddings.ImageInferenceFailed):
            run()
    else:
        run()
    assert finished.is_set() and worker.writes.active == 0
    assert events[-1]["imageDone"] == (1 if result == "reject" else 0)
    if result == "stale":
        assert worker.due() and worker.revision != repository.head().revision
    if result == "reject":
        assert not worker.due() and len(worker.pending) == 1
    recovered = _worker(repository, settings, events, parallelism=lambda: 2)
    image_retry = Mock(return_value=query)
    monkeypatch.setattr(client, "request_image", image_retry)
    recovered.advance(lambda: True)
    assert text.call_count == 2
    assert image_retry.call_count == (1 if result == "reject" else 2)
    assert not recovered.due() and events[-1]["imageDone"] == 2


@pytest.mark.parametrize("blocked", [False, True])
def test_image_preparation_rechecks_activity_and_width_before_dispatch(settings, repository, monkeypatch, blocked):
    _publish(repository, b"unused")
    events, prepared = [], []
    query = retrieval.checked_vector([1, 0, 0])
    image = Mock(return_value=query)
    worker = _worker(repository, settings, events, parallelism=lambda: 1 if len(prepared) == 2 else 2)
    monkeypatch.setattr(client, "request_embeddings", lambda s, prompts, **kw: [query] * len(prompts))
    monkeypatch.setattr(client, "request_image", image)

    def render(*args):
        prepared.append(args[2]["id"])
        return b"png"

    monkeypatch.setattr(knowledge_embeddings, "_view", render)
    for _ in range(4):
        worker.advance(lambda: not blocked or not prepared)
        if prepared:
            break
    assert len(prepared) == (1 if blocked else 2)
    assert image.call_count == events[-1]["imageDone"] == (0 if blocked else 1)
    assert worker.due()


@pytest.mark.parametrize("size,bad,expected", [
    (2, None, [1, 1]), (3, 0, [1, 1]), (3, 1, [1, 1]), (3, 2, [1, 1]),
    (3, None, [3]), (4, None, [3, 1]),
])
def test_sparse_widths_recheck_text_tail_and_decoded_images(settings, repository, monkeypatch, size, bad, expected):
    _publish(repository, b"unused", counts=range(15, 15 + size))
    worker = _worker(repository, settings, [], parallelism=lambda limit: 3 if limit >= 3 else 1)
    vector = retrieval.checked_vector([1, 0, 0])
    text, waves, prepared = [], [], []

    def view(repo, revision, item, *args):
        png = item["id"].encode()
        if png not in prepared:
            prepared.append(png)
        if prepared.index(png) == bad:
            raise ValueError
        return png

    def embed_text(_, prompts, **kwargs):
        text.append(len(prompts))
        return [vector] * len(prompts)

    def embed_images(images):
        waves.append(images)
        return [vector] * len(images)

    monkeypatch.setattr(client, "request_embeddings", embed_text)
    monkeypatch.setattr(knowledge_embeddings, "_view", view)
    monkeypatch.setattr(worker, "_infer_images", embed_images)
    for _ in range(10):
        if not worker.due():
            break
        worker.advance(lambda: True)
    assert text == [3] * (2 * size // 3) + [1] * (2 * size % 3)
    assert list(map(len, waves)) == expected
    assert [p for wave in waves for p in wave] == [p for i, p in enumerate(prepared) if i != bad]
    assert worker.progress["imageDone"] == sum(expected) and not worker.pending


def test_projector_fingerprint_preserves_legacy_identity_and_reads_each_weight_once(settings, monkeypatch):
    weight, projection = settings.root / "model.gguf", settings.root / "projection.gguf"
    weight.write_bytes(b"GGUFmodel")
    projection.write_bytes(b"GGUFprojection")
    config = SimpleNamespace(raw={"embeddingServer": {"queryTemplate": "{query}", "documentTemplate": "{text}",
                                                      "inputBytes": 1000}})
    base = embedding_model.Preset("local", (weight,), (), {}, 1000)
    projected = replace(base, projection_files=(projection,))
    legacy = ["local", {}, [sha256(weight.read_bytes()).hexdigest()], [], "{query}", "{text}", 1000]
    expected = sha256(json.dumps(legacy, separators=(",", ":")).encode()).hexdigest()
    assert embedding_model.fingerprint(config, base, lambda: False) == expected
    assert embedding_model.fingerprint(config, base, lambda: False, include_text=True) == expected
    previous = embedding_model.fingerprint(config, projected, lambda: False)
    read = Mock(wraps=embedding_model._file_digest)
    monkeypatch.setattr(embedding_model, "_file_digest", read)

    def fingerprints():
        return embedding_model.fingerprint(config, projected, lambda: False, include_text=True)

    assert fingerprints() == (previous, expected)
    assert [call.args[0] for call in read.call_args_list] == [weight, projection]
    projection.write_bytes(b"GGUFupdated projection")
    full, text = fingerprints()
    assert full != previous and text == expected
    weight.write_bytes(b"GGUFupdated model")
    replaced, revised = fingerprints()
    assert replaced != full and revised != text


def test_legacy_and_split_model_descriptors(settings):
    path = settings.root / "embedding.json"
    config = replace(settings, embedding_state=path)
    legacy = asdict(settings.embedding)
    legacy.pop("text_digest")
    legacy.pop("vision")
    path.write_text(json.dumps(legacy))
    assert current_embedding(config) == replace(settings.embedding, vision=False)
    projected = replace(settings.embedding, text_digest="2" * 64)
    path.write_text(json.dumps(asdict(projected)))
    assert current_embedding(config) == projected
    for invalid in ("", "x" * 64, 42, True):
        path.write_text(json.dumps({**legacy, "text_digest": invalid}))
        assert current_embedding(config) is None


def _official(repository, png, *, archive):
    path = "AboutVASTARMOR/brand.md"
    data, name, mime = png, "chart.png", "image/png"
    if archive:
        name, mime = "images/chart.png", "application/zip"
        stream = BytesIO()
        with ZipFile(stream, "w") as package:
            package.writestr("images/other.png", _png(32))
            package.writestr(name, data)
        data = stream.getvalue()
    url = "https://www.vastarmor.com.cn/" + ("product.zip" if archive else name)
    digest = repository.put_blob(data)
    snapshot = repository.snapshot()
    binding = official_copies.binding(path, snapshot.documents[path], repository.sources()[path], {url: digest})
    copy = {"binding": binding, "processor": "reader", "state": "partial", "overview": "测试图",
            "fragments": [{"visual": True, "location": "图片 总览", "sha256": digest, "url": url, "name": name,
                           "text": "", "summary": "未公开资料", "observationModel": "viewer",
                           "observations": ["架子上有一把扳手"]}]}
    reviewed(copy, official=True)
    parent = snapshot.head.active
    version = repository.stage(parent, {}, assets={url: {"sha256": digest, "size": len(data), "mime": mime}},
                               links={path: [url]}, understandings={path: copy})
    repository.activate(version, parent)
    return path


@pytest.mark.parametrize("archive", [False, True])
def test_website_view_reranks_only_filtered_paths(settings, repository, monkeypatch, archive):
    pixel_permissions.peer(monkeypatch, repository)
    png = _png(240)
    path = _official(repository, png, archive=archive)
    snapshot = repository.snapshot()
    official = snapshot.official
    revision = snapshot.head.revision
    fragment, = official[path]["fragments"]
    query = retrieval.checked_vector([1, 0, 0])
    image = Mock(return_value=query)
    monkeypatch.setattr(client, "request_embeddings", Mock(side_effect=AssertionError))
    monkeypatch.setattr(client, "request_image", image)
    events = []
    worker = _worker(repository, settings, events)
    worker.advance(lambda: True)
    assert not worker.due() and image.call_count == 1
    assert events[-1]["officialImageDone"] == events[-1]["officialImageTotal"] == 1
    assert events[-1]["imageTotal"] == 0
    assert image.call_args.args[1] == knowledge_embeddings._official_view(repository, revision, path, fragment)
    assert int.from_bytes(image.call_args.args[1][16:20]) == 240

    def rank(allowed, *, config=settings, entries=official, deadline=None, vector=query):
        return vectors.official_scores(config, revision, vector, allowed, entries,
                                       time.monotonic() + 1 if deadline is None else deadline)

    assert rank([path]) == {path: 1}
    assert not rank(["AboutVASTARMOR/other.md"])
    assert not rank([path], vector=retrieval.checked_vector([0, 1, 0]))
    assert not rank([path], deadline=0.0)
    assert not rank([path], config=replace(settings, embedding=replace(settings.embedding, vision=False)))
    assert not rank([path], entries={path: {**official[path], "state": "missing"}})
    assert not rank([path], entries={path: {**official[path], "fragments": [{**fragment, "name": "other.png"}]}})
    with pytest.raises(ValueError):
        knowledge_embeddings._official_view(repository, revision, path, {**fragment, "sha256": "0" * 64})
    repository.restrict({path: "已撤下"})
    assert not rank([path])
    assert not repository.snapshot().official
    assert worker.due()
    worker.advance(lambda: True)
    assert not worker.due() and image.call_count == 1


def test_private_and_public_image_views_are_separate_even_for_identical_originals(settings, repository):
    png = _png(120)
    path = _official(repository, png, archive=False)
    snapshot = repository.snapshot()
    fragment, = snapshot.official[path]["fragments"]
    manual = {"name": fragment["name"], "digest": fragment["sha256"],
              "fragments": [{**fragment, "facts": ["已核准"]}]}
    entries = {"a" * 32: reviewed(manual)}
    permits = pixel_permissions.allowed(snapshot.head.revision, entries, snapshot.official)
    plan = vectors.plan(snapshot.head.revision, entries, settings.embedding, ["image"],
                        official=snapshot.official, permits=permits)
    assert len(plan.images) == 2
    assert set(plan.images.values()) == {("a" * 32, 0), (path, 0)}
    assert all(not prompt for prompt in plan.target.prompts.values())


def test_shared_cache_preserves_manual_vectors_when_public_attachment_changes(settings, repository, monkeypatch):
    pixel_permissions.peer(monkeypatch, repository)
    png = _png(128)
    _publish(repository, png)
    path = _official(repository, png, archive=False)
    events = []
    worker = _worker(repository, settings, events)
    query = retrieval.checked_vector([1, 0, 0])
    image = Mock(return_value=query)
    monkeypatch.setattr(client, "request_embeddings", Mock(return_value=[query]))
    monkeypatch.setattr(client, "request_image", image)
    for _ in range(12):
        if not worker.due():
            break
        worker.advance(lambda: True)
    assert image.call_count == 3
    assert events[-1]["officialImageDone"] == 1 and events[-1]["imageDone"] == 2
    previous = repository.snapshot()
    url, = repository.links()[path]
    replacement = _png(196)
    digest = repository.put_blob(replacement)
    parent = previous.head.active
    asset = {"sha256": digest, "size": len(replacement), "mime": "image/png"}
    version = repository.stage(parent, {}, assets={url: asset})
    repository.activate(version, parent)
    current = repository.snapshot()
    assert not current.official
    worker.advance(lambda: True)
    assert not worker.due() and image.call_count == 3
    assert not vectors.official_scores(settings, current.head.revision, query, [path], previous.official,
                                       time.monotonic() + 1)
    scores = vectors.score(settings, current.head.revision, "测试", current.knowledge, channels=["image"])
    assert scores == {(identity, 1): 1 for identity in current.knowledge}


def test_replacing_only_projector_rebuilds_public_and_manual_images_but_reuses_text(settings, repository, monkeypatch):
    pixel_permissions.peer(monkeypatch, repository)
    png = _png(160)
    _publish(repository, png)
    path = _official(repository, png, archive=False)
    snapshot = repository.snapshot()
    revision = snapshot.head.revision
    original = replace(settings, embedding=replace(settings.embedding, text_digest="2" * 64))
    renewed = replace(settings, embedding=replace(original.embedding, digest="3" * 64))
    assert retrieval.model_key(original.embedding) == retrieval.model_key(renewed.embedding)
    assert retrieval.model_key(renewed.embedding) == retrieval.model_key(replace(settings.embedding, digest="2" * 64))
    query = retrieval.checked_vector([1, 0, 0])
    text, image = Mock(return_value=[query]), Mock(return_value=query)
    monkeypatch.setattr(client, "request_embeddings", text)
    monkeypatch.setattr(client, "request_image", image)

    def build(config):
        worker = _worker(repository, config, [])
        for _ in range(12):
            if not worker.due():
                return
            worker.advance(lambda: True)
        pytest.fail("向量构建未结束")

    def pictures(config):
        return (vectors.score(config, revision, "图表", snapshot.knowledge, channels=["image"]),
                vectors.official_scores(config, revision, query, [path], snapshot.official, time.monotonic() + 1))

    build(original)
    assert (text.call_count, image.call_count) == (4, 3)
    assert all(pictures(original))
    assert pictures(renewed) == ({}, {})
    assert vectors.score(renewed, revision, "图表", snapshot.knowledge, channels=["original", "copy"])
    text.reset_mock()
    build(renewed)
    assert not text.called and image.call_count == 6
    assert all(pictures(renewed))


def test_cached_digests_keep_current_candidate_scope_and_enforce_bounds(settings, repository, monkeypatch):
    _publish(repository, b"test", visual=False)
    source = repository.snapshot()
    revision = source.head.revision
    first, other = sorted(source.knowledge)
    both = source.knowledge
    one = {first: both[first]}
    monkeypatch.setattr(client, "request_embeddings", Mock(return_value=[retrieval.checked_vector([1, 0, 0])]))
    _worker(repository, settings, []).advance(lambda: True)
    cache = vectors._EntryKeys(4)
    monkeypatch.setattr(vectors, "_entry_keys", cache)
    inputs = Mock(wraps=vectors._inputs)
    monkeypatch.setattr(vectors, "_inputs", inputs)
    assert vectors.score(settings, revision, "散热", both) == {(first, 1): 1, (other, 1): 1}
    assert inputs.call_count == 4 and cache.count == 4
    assert vectors.score(settings, revision, "风扇", one) == {(first, 1): 1}
    assert inputs.call_count == 4
    assert "风扇" not in repr(cache.entries) and "散热" not in repr(cache.entries)
    assert vectors.score(settings, revision, "测试", one, channels=["copy"]) == {(first, 1): 1}
    assert inputs.call_count == 6 and cache.count <= 4
    assert vectors.score(settings, revision, "再查询", {other: both[other]}) == {(other, 1): 1}
    assert inputs.call_count == 8
    changed = deepcopy(both[first])
    changed["dataset"] = "new"
    changed["stamp"] = database.pair_stamp(changed)
    assert vectors.score(settings, revision, "测试", {first: changed}) == {(first, 1): 1}
    assert inputs.call_count == 10
    changed.pop("stamp")
    for _ in range(2):
        assert vectors.score(settings, revision, "测试", {first: changed}) == {(first, 1): 1}
    assert inputs.call_count == 14
    assert not vectors.score(settings, revision, "测试", {first: {**changed, "stamp": "f" * 64}})
    assert inputs.call_count == 14 and cache.count <= 4
    knowledge_store.withdraw(repository, None, first, revision, lambda: False)
    assert not vectors.score(settings, revision, "测试", both)


def test_image_payload_owns_its_budget_and_checks_the_reply(monkeypatch, settings):
    png = _png(client.IMAGE_EDGE)
    service = replace(settings.embedding, input_bytes=128)
    send = Mock(return_value={"data": [{"embedding": [1, 0, 0]}]})
    monkeypatch.setattr(client, "_request", send)
    assert len(png) > service.input_bytes
    assert client.request_image(service, png) == retrieval.checked_vector([1, 0, 0])
    _, method, path, payload, *_ = send.call_args.args
    assert (method, path) == ("POST", "/v1/embeddings")
    assert payload == {"model": service.model, "input": {"content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
    ]}}
    for invalid in (b"", b"filename.png", _png(client.IMAGE_EDGE + 1), png + b"x" * client.IMAGE_BYTES):
        with pytest.raises(ValueError):
            client.request_image(service, invalid)
    assert send.call_count == 1
    send.return_value = {"data": [{"embedding": [1, 0]}]}
    with pytest.raises(ValueError):
        client.request_image(service, png)


def test_each_channel_scores_only_eligible_fragments_and_obeys_withdrawal(settings, repository, monkeypatch):
    pixel_permissions.peer(monkeypatch, repository)
    _publish(repository, _png(1200))
    source = repository.snapshot()
    revision, items = source.head.revision, source.knowledge
    wanted, other = sorted(items)
    first = retrieval.checked_vector([1., 0., 0.])
    second = retrieval.checked_vector([0., 1., 0.])

    def request(service, method, path, payload, deadline, limit):
        assert not worker.writes.active
        prompt = payload["input"]
        if isinstance(prompt, dict):
            # A 1200-pixel input must have been converted to a bounded view.
            prompt = "image"
        return {"data": [{"embedding": list(second if "17" in prompt else first)}]}

    monkeypatch.setattr(client, "_request", request)
    events = []
    worker = _worker(repository, settings, events)
    assert worker.due()
    for _ in range(20):
        if not worker.due():
            break
        previous = events[-1]["imageDone"] if events else 0
        worker.advance(lambda: True)
        assert events[-1]["imageDone"] - previous <= 1
    assert not worker.due()
    assert events[-1] == {"revision": revision, "textDone": 4, "textTotal": 4,
                          "imageDone": 2, "imageTotal": 2, "reason": ""}
    no_words = "如何冷却"
    for channel in ("original", "copy"):
        assert vectors.score(settings, revision, no_words, items, channels=[channel]) == {(wanted, 1): 1}
        assert not vectors.score(settings, revision, no_words, {other: items[other]}, channels=[channel])
    # Both example originals contain the same pixels. A hard filter must still
    # prevent a match against the excluded owner, even with identical bytes.
    assert vectors.score(settings, revision, no_words, {wanted: items[wanted]}, channels=["image"]) == {(wanted, 1): 1}
    assert not vectors.score(replace(settings, embedding=None), revision, no_words, items)
    assert not vectors.score(replace(settings, embedding=replace(settings.embedding, digest="a" * 64)),
                             revision, no_words, items)
    knowledge_store.withdraw(repository, None, wanted, revision, lambda: False)
    assert not vectors.score(settings, revision, no_words, items)
    assert worker.due()
    worker.advance(lambda: True)
    current = repository.snapshot()
    assert wanted not in current.knowledge and events[-1]["imageDone"] == 1
    assert vectors.score(settings, current.head.revision, no_words, current.knowledge) == {(other, 1): 1}


def test_partial_cache_survives_interruption_and_unsupported_image(settings, repository, monkeypatch):
    _publish(repository, b"unused")
    events = []
    worker = _worker(repository, settings, events)
    embed = Mock(return_value=[retrieval.checked_vector([1, 0, 0])])
    monkeypatch.setattr(client, "request_embeddings", embed)
    monkeypatch.setattr(knowledge_embeddings, "_view", lambda *_: b"test")
    denied = Mock(side_effect=ValueError("unavailable"))
    monkeypatch.setattr(client, "request_image", denied)
    worker.advance(lambda: embed.call_count == 0)
    assert embed.call_count == 1 and not denied.called
    worker = _worker(repository, settings, events)
    worker.advance(lambda: True)
    assert embed.call_count == 4 and denied.called and events[-1]["reason"]
    source = repository.snapshot()
    assert vectors.score(settings, source.head.revision, "同义问题", source.knowledge)
    assert not vectors.score(settings, source.head.revision, "同义问题", source.knowledge, channels=["image"])
    text_only = _worker(repository, settings, events, visual=False)
    text_only.advance(lambda: True)
    assert not text_only.due() and denied.call_count == 1 and events[-1]["textDone"] == 4


def test_revoke_during_query_and_retire_on_timeout(settings, repository, monkeypatch):
    _publish(repository, b"unused", visual=False)
    events = []
    worker = _worker(repository, settings, events)
    message = Mock(side_effect=TimeoutError)
    monkeypatch.setattr(client, "request_embeddings", message)
    with pytest.raises(embeddings.InferenceFailed):
        worker.advance(lambda: True)
    message.side_effect = None
    message.return_value = [retrieval.checked_vector([0, 1, 0])]
    worker.advance(lambda: True)
    source = repository.snapshot()

    def concurrent(*args, **kwargs):
        knowledge_store.withdraw(repository, None, "0" * 32, source.head.revision, lambda: False)
        return message.return_value

    monkeypatch.setattr(client, "request_embeddings", concurrent)
    assert not vectors.score(settings, source.head.revision, "目标", source.knowledge)


@pytest.mark.parametrize("capabilities,expected", [
    ({"vision": True}, True), ({"vision": 1}, False), ({"audio": True}, False), (None, False),
])
def test_vision_capability_comes_from_the_resident_model(settings, capabilities, expected, monkeypatch):
    response = {"data": [{"embedding": [1, 0, 0]}]}
    send = Mock(side_effect=[{"modalities": capabilities}, response, response])
    monkeypatch.setattr(client, "_request", send)
    assert client.probe_embeddings(settings.embedding).vision is expected


def test_chart_index_contains_compact_axis_labels_without_claiming_measurements(settings):
    row = {"channel": "batched", "metric": "total_tps", "gpu": "R9700", "cards": 2, "model": "Example",
           "quantization": "Q6_K", "mode": "native", "split": "", "category": "", "median": 9.8765,
           "pp": 512, "tg": 128, "ctx": 98304, "concurrency": 8}
    row = {**_record(2, row["median"]), **row}
    entry = {"fragments": [{"location": "图片 总览", "records": [row] * 500, "summary": "生成的说明", "visual": True}]}
    target = vectors.plan("rev", {"chart": reviewed(entry)}, settings.embedding, ["original"]).target
    prompt, = target.prompts.values()
    assert prompt.count("R9700") == 1 and "批量总吞吐量" in prompt and "tokens/s" in prompt
    assert "9.8765" not in prompt and "生成的说明" not in prompt
    assert "输入512 生成128 上下文98304 并发8" in prompt
    entry["fragments"][0]["records"] = [{**row, "pp": 2048, "concurrency": n} for n in (8, 1, 4, 2)]
    other = vectors.plan("rev", {"chart": reviewed(entry)}, settings.embedding, ["original"]).target
    assert not target.prompts.keys() & other.prompts.keys()
    assert "输入2048 生成128 上下文98304 并发1、2、4、8" in next(iter(other.prompts.values()))
    entry["fragments"][0]["records"] = [{**row, "pp": n * 512} for n in range(1, 101)]
    small = replace(settings.embedding, input_bytes=160)
    chunks = vectors.plan("rev", {"chart": reviewed(entry)}, small, ["original"]).target.prompts.values()
    assert len(chunks) > 1 and all(len(item.encode()) <= 160 for item in chunks)
    assert all(f"输入{n * 512} " in "\n".join(chunks) for n in range(1, 101))


def test_chart_copy_excludes_summary_and_retains_actual_axis_combinations_without_measurements(settings):
    first = {"channel": "batched", "metric": "total_tps", "gpu": "A100", "cards": 2, "model": "Orchid",
             "quantization": "Q8", "mode": "native", "split": "", "category": "", "pp": 320, "tg": 64,
             "ctx": 8192, "concurrency": 4, "median": 123.45, "minimum": 98.7, "maximum": 456.78}
    first = {**_record(), **first}
    second = {**first, "gpu": "B200", "cards": 3, "model": "Maple", "channel": "fixed", "metric": "latency_s",
              "pp": 640, "tg": 128, "ctx": 16384, "concurrency": 8}
    rows = [second, first, {**first, "concurrency": 2}, first]
    fragment = {"location": "图片 总览", "records": rows, "summary": "按配置比较", "text": "仅原文可见", "facts": []}
    entry = {"fragments": [fragment]}

    def prompts(channel, embedding=settings.embedding):
        return vectors.plan("v", {"chart": reviewed(entry)}, embedding, [channel]).target.prompts

    copies = prompts("copy")
    assert copies.keys().isdisjoint(prompts("original"))
    detail, = copies.values()
    assert "按配置比较" not in detail and "仅原文可见" not in detail
    assert detail.count("A100") == detail.count("B200") == 1
    assert "A100 2卡 Orchid Q8 原生 批量总吞吐量 tokens/s 输入320 生成64 上下文8192 并发2、4" in detail
    assert "B200 3卡 Maple Q8 原生 固定负载 延迟 秒 输入640 生成128 上下文16384 并发8" in detail
    assert not any(n in detail for n in ("123.45", "98.7", "456.78"))
    fragment["records"] = [{**r, "median": 111.11} for r in reversed(rows)]
    assert copies == prompts("copy")
    fragment["records"] = [{**first, "pp": n * 16} for n in range(1, 65)]
    small = replace(settings.embedding, input_bytes=256)
    chunks = list(prompts("copy", small).values())
    assert len(chunks) > 2 and all(len(s.encode()) <= 256 and "按配置比较" not in s for s in chunks)
    assert all(f"输入{n * 16} " in "\n".join(chunks) for n in range(1, 65))
    fragment["summary"] = ""
    assert prompts("copy")


def test_timed_out_image_releases_router_before_retry_and_keeps_completed_rows(settings, repository, monkeypatch):
    _publish(repository, b"unused")
    events = []
    worker = _worker(repository, settings, events)
    embed = Mock(return_value=[retrieval.checked_vector([1, 0, 0])])
    image = Mock(side_effect=TimeoutError)
    monkeypatch.setattr(client, "request_embeddings", embed)
    monkeypatch.setattr(client, "request_image", image)
    monkeypatch.setattr(knowledge_embeddings, "_view", lambda *_: b"png")
    with pytest.raises(knowledge_embeddings.ImageInferenceFailed):
        worker.advance(lambda: True)
    assert image.call_count == 1
    restarted = knowledge_embeddings.KnowledgeIndex(repository, settings.embedding, Writes(), lambda: False,
                                                    events.append, image_retry=float("inf"), permits=worker._permits)
    restarted.advance(lambda: True)
    assert image.call_count == 1 and events[-1]["textDone"] == 4
    source = repository.snapshot()
    assert vectors.score(settings, source.head.revision, "冷却", source.knowledge)
    assert not restarted.due()
    knowledge_store.withdraw(repository, None, "1" * 32, source.head.revision, lambda: False)
    assert restarted.due()


def test_knowledge_cache_uninstall_requires_matching_file_registration(settings, repository, monkeypatch):
    from vastarmorai_service_manager import maintenance_data

    _publish(repository, b"unused", visual=False)
    worker = _worker(repository, settings, [])
    monkeypatch.setattr(client, "request_embeddings", Mock(return_value=[retrieval.checked_vector([1, 0, 0])]))
    worker.advance(lambda: True)
    path = vectors.cache_path(repository.path)
    marker = path.with_suffix(".registration.json")
    assert maintenance_data._vector_cache_files(path.parent) == {path, marker}
    copy = path.with_suffix(".copy")
    copy.write_bytes(path.read_bytes())
    copy.replace(path)
    assert not maintenance_data._vector_cache_files(path.parent)


def test_one_background_turn_between_vision_requests_with_unconditional_release():
    from vastarmorai_service_manager.materials_sync.embedding_runtime import EmbeddingRuntime

    engine, index, gate = EmbeddingRuntime(True, Mock()), Mock(), Mock()
    engine._writes = Writes()
    engine._scheduler = SimpleNamespace(available=True, settings=lambda: {"idleSeconds": 30})
    engine._report("building", 1, 2, "")
    engine._advance_knowledge(index, gate)
    index.advance.assert_not_called()
    engine._report("ready", 2, 2, "")
    assert engine.vision_allowed(reserve=True)
    engine._advance_knowledge(index, gate)
    index.advance.assert_not_called()
    engine.release_vision()
    assert not engine.vision_allowed(reserve=True)
    index.advance.side_effect = knowledge_embeddings.ImageInferenceFailed("timeout")
    with pytest.raises(knowledge_embeddings.ImageInferenceFailed):
        engine._advance_knowledge(index, gate)
    assert engine.vision_allowed(reserve=True)
    engine.release_vision()
    gate.ready.return_value = False
    engine._advance_knowledge(index, gate)
    assert index.advance.call_count == 1


def test_language_hint_requires_two_independent_views_of_the_same_fragment(settings, monkeypatch):
    model = settings.embedding
    query = "What cools the enclosure?"
    assert query in vectors.language_prompt(query, model)
    assert not vectors.language_prompt("中文 mixed question here", model)
    assert not vectors.language_prompt("R9700 GPU", model)
    assert not vectors.language_prompt("many English words " * 2048, model)
    inputs = {"original": ["a", "b"], "copy": ["a", "c"], "image": ["d"]}
    monkeypatch.setattr(vectors, "_inputs", lambda item, i, settings, channels, blocked, permit:
                        ((key, "") for key in inputs[channels[0]]))
    owner = ("item", 0)
    owners = {key: [owner] for key in "abcd"}
    deadline = time.monotonic() + 2

    def check(values):
        return vectors._corroborated({"item": {"fragments": [{"location": "正文"}]}}, owners, values,
                                     model, vectors.CHANNELS, deadline, vectors.pixel_access.NONE)

    assert not check({"a": 1.0, "c": 0.1})
    assert check({"a": 0.82, "d": 0.9}) == {owner: 0.9}
    assert check({"b": 0.87, "c": 0.85}) == {owner: 0.87}
    assert not check({"b": 0.9, "c": 0.5})
