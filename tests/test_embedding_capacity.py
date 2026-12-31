"""The indexer's own model, workload and foreground demand determine its grant."""
from contextlib import ExitStack
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.fixtures.manual_vectors import _publish, _worker, repository, settings
from vastarmorai_mcp_materials import embedding_client, retrieval
from vastarmorai_service_manager.materials_sync import embedding_capacity as policy, embeddings, knowledge_embeddings
from vastarmorai_service_manager.materials_sync.slot_policy import background_limit
from vastarmorai_service_manager.request_gate import Writes


@pytest.fixture
def clock(monkeypatch):
    clock = Mock(return_value=4_000_000_000)
    monkeypatch.setattr(policy, "time", SimpleNamespace(monotonic_ns=clock))
    monkeypatch.setattr(policy.vision_model, "alive", lambda worker: True)
    return clock


@pytest.fixture
def capacity(tmp_path, clock):
    def create(slots=8, *, context=32768, probed=None):
        gate = SimpleNamespace(limit=background_limit(slots, 0), foreground=0, pressure_history=())
        options = {"parallel": str(slots), "kv-unified": "true", "ctx-size": str(context), "batch-size": "2048"}
        return policy.EmbeddingCapacity(
            tmp_path / "config.json", "a" * 64, None, SimpleNamespace(options=options),
            SimpleNamespace(input_bytes=2000, query_batch_tokens=probed), (12345, 456, 1.0), gate, Mock(),
        )

    return create


def sample(cap, clock, *, ticks=1, ram=64 << 30):
    for _ in range(ticks):
        clock.return_value += 250_000_000
        cap.refresh(policy.resources.Sample(clock(), (), ram, 32, 31))


def complete(cap, width):
    with cap.wave(width), cap.request(width):
        embedding_client._ADMISSION.get()()
        assert cap.snapshot()["parallelActive"] == width
    assert cap.snapshot()["parallelActive"] == 0


@pytest.mark.parametrize("slots,ceiling", [(1, 1), (2, 1), (4, 3), (8, 6), (16, 12)])
def test_independent_cold_ramp_requires_stable_samples_and_success(capacity, clock, slots, ceiling):
    cap = capacity(slots)
    assert cap() == 1
    for current in range(1, ceiling):
        complete(cap, current)
        sample(cap, clock, ticks=2)
        assert cap() == current
        sample(cap, clock)
        assert cap() == current + 1
    sample(cap, clock, ticks=4)
    complete(cap, ceiling)
    assert cap() == ceiling
    assert cap(image=True) == 1
    assert cap() == ceiling
    cap.gate.limit = 0
    assert cap(1) == cap(1, image=True) == 0
    with pytest.raises(policy._Pause):
        with cap.wave(1):
            pytest.fail("zero grant admitted a singleton")


def test_short_batches_accumulate_and_manual_limits_are_channel_specific(capacity, clock, monkeypatch):
    monkeypatch.setattr(policy.vision_calibration, "embedding_limit",
                        lambda path, key, channel: {"text": 3, "image": 1}[channel])
    cap = capacity()
    for expected in [2, 2, 3, 3, 3, 3]:
        sample(cap, clock, ticks=3)
        complete(cap, 1)
        assert cap() == expected
    assert cap(image=True) == 1
    sample(cap, clock, ticks=3)
    complete(cap, 1)
    assert cap(image=True) == 1
    assert cap() == 3


@pytest.mark.parametrize("context,probed", [(4050, None), (32768, 4050)])
def test_stale_pressure_and_distinct_context_budgets(capacity, clock, context, probed):
    cap = capacity(context=context, probed=probed)
    sample(cap, clock, ticks=3)
    cap.channels["image"].target = cap.channels["text"].target = 6
    assert cap() == 2 and cap(image=True) == 1
    cap.gate.foreground = 2
    assert cap() == cap(image=True) == 0
    cap.gate.foreground = 0
    clock.return_value += 1_000_000_000
    assert cap() == 1
    sample(cap, clock)
    assert cap.channels["text"].target == 1
    sample(cap, clock, ram=2 << 30)
    assert cap() == 0


@pytest.mark.parametrize("mode", ["zero", "shrink", "dead"])
def test_lost_grant_before_socket_write_is_a_pause(capacity, clock, monkeypatch, mode):
    cap = capacity()
    sample(cap, clock, ticks=3)
    cap.channels["text"].target = 6
    sent = []

    def submit(*args, **kwargs):
        if mode == "dead":
            monkeypatch.setattr(policy.vision_model, "alive", lambda worker: False)
        else:
            cap.gate.limit = 3 if mode == "shrink" else 0
        embedding_client._ADMISSION.get()()
        sent.append(True)

    settings = SimpleNamespace(pid=500, background_timeout_seconds=5)
    with pytest.raises(policy._Pause):
        embeddings._text_batch(settings, ["a"] * 6, submit, cap, lambda: False, Mock())
    assert not sent and cap.active == 0
    assert cap.channels["text"].target == 6


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("duration", [300_000_000, 500_000_000, 500_000_001])
def test_excess_release_accounts_for_late_events_and_slow_drains(capacity, clock, late, duration):
    cap = capacity()
    sample(cap, clock, ticks=3)
    cap.channels["text"].target = 6
    with cap.wave(6), cap.request(6):
        embedding_client._ADMISSION.get()()
        start = clock()
        if not late:
            cap.gate.pressure_history = ((start, 3),)
            cap.gate.limit = 3
        sample(cap, clock)
        assert not cap.log.debug.called
        clock.return_value = start + duration
    if late:
        cap.gate.pressure_history = ((start, 3),)
        sample(cap, clock)
    cap.log.debug.assert_called_once()
    assert cap.log.debug.call_args.args[2:6] == (start, start + duration, 6, 3)
    cap.gate.limit = 6
    assert cap() == (3 if duration > 500_000_000 else 6)


def test_only_excess_images_count_and_unsubmitted_images_yield(capacity, clock):
    cap = capacity()
    sample(cap, clock, ticks=3)
    cap.channels["image"].target = 6
    assert cap(image=True) == 6
    with cap.wave(6), ExitStack() as retained:
        for _ in range(3):
            retained.enter_context(cap.request(1))
            embedding_client._ADMISSION.get()()
        with cap.request(1):
            embedding_client._ADMISSION.get()()
            start = clock()
            cap.gate.pressure_history = ((start, 3),)
            cap.gate.limit = 3
            sample(cap, clock)
        with pytest.raises(policy.Deferred):
            with cap.request(1):
                embedding_client._ADMISSION.get()()
        assert cap.active == 3
        cap.gate.pressure_history += ((clock(), 0),)
        cap.gate.limit = 0
        sample(cap, clock)
    assert [call.args[2:6] for call in cap.log.debug.call_args_list] == [
        (start, start + 250_000_000, 4, 3),
        (start + 250_000_000, start + 500_000_000, 3, 0),
    ]
    assert cap.channels["image"].slow_limit is None
    assert cap.channels["image"].protecting and cap.channels["image"].target == 2


@pytest.mark.parametrize("kind", ["text", "image"])
@pytest.mark.parametrize("duration,guarded", [(124_999_999, False), (125_000_000, True), (160_000_000, True)])
def test_full_pressure_reserves_time_for_scoring_even_when_reported_late(capacity, clock, kind, duration, guarded):
    cap = capacity()
    sample(cap, clock, ticks=3)
    channel = cap.channels[kind]
    channel.target = 6
    image = kind == "image"
    assert cap(image=image) == 6
    with cap.wave(6), ExitStack() as requests:
        for _ in range(6 if image else 1):
            requests.enter_context(cap.request(1 if image else 6))
            embedding_client._ADMISSION.get()()
        start = clock()
        clock.return_value += duration
    cap(image=not image)
    cap.gate.pressure_history = ((start, 0),)
    cap.gate.limit = 0
    sample(cap, clock)
    assert cap(image=image) == 0
    cap.gate.limit = 6
    assert cap(image=image) == (3 if guarded else 6)
    assert channel.protecting is guarded and channel.slow_limit is None
    assert not cap.channels["text" if image else "image"].protecting
    assert (cap.snapshot()["parallelReasonCode"] == "release_slow") is guarded


def test_full_pressure_needs_a_fast_full_batch_before_recovery(capacity, clock):
    cap = capacity()
    sample(cap, clock, ticks=3)
    channel = cap.channels["text"]
    channel.target = 6
    with cap.wave(6), cap.request(6):
        embedding_client._ADMISSION.get()()
        cap.gate.pressure_history = ((clock(), 0),)
        clock.return_value += 160_000_000
    assert cap() == 3
    sample(cap, clock, ticks=3)
    complete(cap, 1)
    assert cap() == 3 and channel.protecting
    with cap.wave(3), cap.request(3):
        embedding_client._ADMISSION.get()()
        clock.return_value += 125_000_000
    assert cap() == 3 and channel.protecting
    complete(cap, 3)
    assert cap() == 4 and not channel.protecting
    sample(cap, clock, ticks=3)
    assert cap() == 4


def test_hard_drain_limit_survives_a_fast_batch(capacity, clock):
    cap = capacity()
    sample(cap, clock, ticks=3)
    channel = cap.channels["text"]
    channel.target = 6
    with cap.wave(6), cap.request(6):
        embedding_client._ADMISSION.get()()
        cap.gate.pressure_history = ((clock(), 0),)
        clock.return_value += 500_000_001
    assert cap() == channel.slow_limit == 3
    sample(cap, clock, ticks=3)
    complete(cap, 3)
    assert cap() == 3


def test_resource_backoff_and_model_failure(capacity, clock):
    cap = capacity()
    sample(cap, clock, ticks=3)
    cap.channels["text"].target = 6
    with pytest.raises(TimeoutError), cap.wave(6):
        raise TimeoutError
    assert cap() == 3
    sample(cap, clock, ram=(2 << 30) + (512 << 20))
    assert cap() == 1
    cap._identity_lost = True
    assert cap() == 0


@pytest.mark.parametrize("width", [lambda: 0, lambda limit: 0])
def test_zero_never_turns_into_an_automatic_singleton(width):
    with pytest.raises(policy._Pause):
        embeddings._width(width, 1)
    with pytest.raises(policy._Pause):
        embeddings._width(width, 9, image=True)


def test_official_tail_waits_for_admission_without_skipping_the_last_key(
        capacity, settings, repository, monkeypatch):
    cap = capacity()
    submitted = []

    def deny(settings, prompts, **kwargs):
        cap.gate.limit = 0
        embedding_client._ADMISSION.get()()
        pytest.fail("request sent after a zero grant")

    def send(settings, prompts, **kwargs):
        embedding_client._ADMISSION.get()()
        submitted.extend(prompts)
        return [retrieval.checked_vector([1, 0, 0])]

    def refresh():
        return embeddings._refresh(repository, settings.embedding, lambda: False, Writes(), Mock(), lambda: True,
                                   parallelism=cap)

    monkeypatch.setattr(embeddings, "request_embeddings", deny)
    with pytest.raises(policy._Pause):
        refresh()
    assert cap.active == 0
    cap.gate.limit = 6
    monkeypatch.setattr(embeddings, "request_embeddings", send)
    refresh()
    refresh()
    assert len(submitted) == 1


def test_late_image_sender_yields_without_losing_a_completed_sibling(
        capacity, clock, settings, repository, monkeypatch):
    cap = capacity()
    sample(cap, clock, ticks=3)
    cap.channels["image"].target = 2
    _publish(repository, b"unused")
    index = _worker(repository, settings, [], parallelism=cap)
    vector = retrieval.checked_vector([1, 0, 0])
    images = []
    first = threading.Event()

    def send(settings, png, **kwargs):
        if png.startswith(b"0") and not index.progress["imageDone"]:
            assert first.wait(3)
            cap.gate.limit = 0
        embedding_client._ADMISSION.get()()
        images.append(png)
        first.set()
        return vector

    monkeypatch.setattr(embedding_client, "request_embeddings", lambda _, prompts, **kw: [vector] * len(prompts))
    monkeypatch.setattr(embedding_client, "request_image", send)
    monkeypatch.setattr(knowledge_embeddings, "_view", lambda repo, revision, item, *a: item["id"].encode())
    for _ in range(4):
        index.advance(lambda: True)
        if first.is_set():
            break
    assert index.progress["imageDone"] == 1 and len(index.pending) == 1 and index.retry == 0
    cap.gate.limit = 6
    index.advance(lambda: True)
    assert index.progress["imageDone"] == 2 and len(set(images)) == len(images) == 2


@pytest.mark.parametrize("reject_all", [True, False])
def test_rejected_fast_images_cannot_unlock_protected_channel(
        capacity, clock, settings, repository, monkeypatch, reject_all):
    cap = capacity()
    channel = cap.channels["image"]
    channel.target = 2
    channel.protecting = True
    sample(cap, clock, ticks=3)
    _publish(repository, b"unused")
    index = _worker(repository, settings, [], parallelism=cap)
    vector = retrieval.checked_vector([1, 0, 0])

    def send(settings, png, **kwargs):
        embedding_client._ADMISSION.get()()
        if reject_all or png.startswith(b"0"):
            raise embedding_client.EmbeddingHTTPError(422)
        return vector

    monkeypatch.setattr(embedding_client, "request_embeddings", lambda _, prompts, **kw: [vector] * len(prompts))
    monkeypatch.setattr(embedding_client, "request_image", send)
    monkeypatch.setattr(knowledge_embeddings, "_view", lambda repo, revision, item, *a: item["id"].encode())
    for _ in range(4):
        index.advance(lambda: True)
        if index.retry:
            break
    assert cap.active == 0 and cap.submitted == 2
    assert cap.succeeded == index.progress["imageDone"] == (0 if reject_all else 1)
    assert len(index.pending) == 2 - cap.succeeded and index.retry
    assert channel.protecting and channel.target == 2 and channel.completed == 0


@pytest.mark.parametrize("mode", ["success", "rejected", "pressure"])
def test_managed_image_array_uses_one_grant_and_preserves_cursor(
        capacity, clock, settings, repository, monkeypatch, mode):
    from dataclasses import replace

    cap = capacity()
    sample(cap, clock, ticks=3)
    cap.channels["image"].target = 2
    _publish(repository, b"unused")
    index = _worker(repository, settings, [], parallelism=cap)
    index.settings = replace(index.settings, parallel=8)
    vector = retrieval.checked_vector([1, 0, 0])
    arrays, singles = [], []

    def batch(settings, images, **kwargs):
        arrays.append(images)
        if len(arrays) == 1 and mode == "pressure":
            cap.gate.limit = 0
        embedding_client._ADMISSION.get()()
        assert cap.active == cap.submitted == 2
        if mode == "rejected":
            raise embedding_client.EmbeddingHTTPError(422)
        return [vector] * len(images)

    def single(settings, png, **kwargs):
        embedding_client._ADMISSION.get()()
        singles.append(png)
        return vector

    monkeypatch.setattr(embedding_client, "request_embeddings", lambda _, prompts, **kw: [vector] * len(prompts))
    monkeypatch.setattr(embedding_client, "request_images", batch)
    monkeypatch.setattr(embedding_client, "request_image", single)
    monkeypatch.setattr(knowledge_embeddings, "_view", lambda repo, revision, item, *a: item["id"].encode())
    for _ in range(4):
        index.advance(lambda: True)
        if arrays:
            break
    assert len(arrays) == 1 and not singles and not cap.active
    if mode != "success":
        assert not index.progress["imageDone"] and len(index.pending) == 2 and not cap.succeeded
        cap.gate.limit = 6
        index.advance(lambda: True)
    assert index.progress["imageDone"] == 2 and not index.pending
    if mode == "rejected":
        assert len(arrays) == 1 and sorted(singles) == sorted(arrays[0])
    elif mode == "pressure":
        assert arrays[0] == arrays[1] and not singles
