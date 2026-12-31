"""Concurrent foreground lookups keep independent identities, deadlines and output rows."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import threading
import time

import pytest

from vastarmorai_mcp_materials import embedding_client, query_batch, retrieval, semantic_activity
from vastarmorai_mcp_materials.config import EmbeddingSettings, MaterialSettings
from vastarmorai_mcp_runtime.activity import BusinessActivity


@pytest.fixture
def service(tmp_path):
    key = tmp_path / "materials-embedding-0123456789abcdef.key"
    model = EmbeddingSettings(1234, "d" * 64, 456, 1.0, "example", str(key),
                              dimensions=2, parallel=8, query_batch_tokens=2048)
    path = tmp_path / "materials-embedding.json"
    path.write_text(json.dumps(asdict(model)), encoding="utf-8")
    return model, MaterialSettings(tmp_path, 5, 10, 100, 1000, embedding_state=path)


def _queries(model, materials, count, send, *, activity=None, deadlines=None):
    barrier = threading.Barrier(count, timeout=3)
    activity = activity or BusinessActivity(role="embedding")
    batches = query_batch.QueryBatches(materials)

    def request(i):
        activity.enter()
        try:
            with semantic_activity.capture(activity, batches) as trace:
                barrier.wait()
                attempt = semantic_activity.SemanticAttempt(deadlines[i] if deadlines else time.monotonic() + 2)
                try:
                    vector = attempt.request(send, model, str(i))
                except (TimeoutError, ValueError):
                    attempt.discard()
                    vector = None
                else:
                    attempt.accept(1, ["path"])
                return vector, trace.report()
        finally:
            activity.leave()

    with ThreadPoolExecutor(count) as pool:
        results = list(pool.map(request, range(count)))
    assert not batches._pending and not activity.snapshot()["embeddingDemand"]
    assert not activity.snapshot()["embeddingWaiting"]
    return results


@pytest.mark.parametrize("count", [6, 8])
def test_concurrent_queries_share_transport_not_vectors(service, monkeypatch, count):
    model, settings = service
    submissions = []
    activity = BusinessActivity(role="embedding")
    # Allow slow CI thread scheduling while keeping the first caller's absolute deadline.
    monkeypatch.setattr(query_batch, "_WINDOW", .2)

    def send(settings, prompts, *, timeout):
        assert 0 < timeout <= 2
        submissions.append(prompts)
        sample = activity.snapshot()
        assert sample["embeddingDemand"] == sample["embeddingWaiting"] == count
        embedding_client._REQUEST_OBSERVER.get()("sent")
        sample = activity.snapshot()
        assert sample["embeddingDemand"] == count and not sample["embeddingWaiting"]
        embedding_client._REQUEST_OBSERVER.get()("headers")
        return [retrieval.checked_vector([int(p) + 1, 1]) for p in prompts]

    rows = _queries(model, settings, count, send, activity=activity)
    prompts, = submissions
    assert len(prompts) == count
    stamps = set()
    for i, (vector, report) in enumerate(rows):
        assert vector == retrieval.checked_vector([i + 1, 1])
        call, = report["calls"]
        assert report["status"] == "scored"
        assert call["batchSize"] == count and prompts[call["batchRow"]] == str(i)
        assert call["scoredNs"] < call["deadlineNs"] <= call["enteredNs"] + 2_000_000_000
        stamps.add((call["sentNs"], call["headersNs"]))
        assert call["enteredNs"] <= call["sentNs"] <= call["headersNs"] <= call["endedNs"] <= call["scoredNs"]
    assert len(stamps) == 1


def test_short_budget_cannot_timeout_a_longer_query(service):
    model, settings = service
    activity = BusinessActivity(role="embedding")
    now = time.monotonic()

    def send(service, prompts, *, timeout):
        assert len(prompts) == 1
        embedding_client._REQUEST_OBSERVER.get()("sent")
        if prompts == ["0"]:
            assert 0 < timeout <= 1
            raise TimeoutError
        assert 1 < timeout <= 3
        return [retrieval.checked_vector([1, 1])]

    short, long = _queries(model, settings, 2, send, activity=activity, deadlines=[now + 1, now + 3])
    assert short[0] is None and short[1]["status"] == "timeout"
    assert long[0] is not None and long[1]["status"] == "scored"
    snapshot = activity.snapshot()
    assert len(snapshot["embeddingEvents"]) == 4
    assert snapshot["embeddingDemand"] == snapshot["embeddingWaiting"] == 0


def test_deadline_skew_is_bounded_across_every_row(service):
    model, settings = service
    end = time.monotonic() + 2
    deadlines = [end - i * query_batch._WINDOW * 0.75 for i in range(8)]

    def send(service, prompts, *, timeout):
        row_deadlines = [deadlines[int(prompt)] for prompt in prompts]
        assert max(row_deadlines) - min(row_deadlines) <= query_batch._WINDOW
        return [retrieval.checked_vector([1, 1]) for _ in prompts]

    assert all(row[0] for row in _queries(model, settings, 8, send, deadlines=deadlines))


@pytest.mark.parametrize("changes,cap", [({"parallel": 2}, 2), ({"query_batch_tokens": 11}, 2),
                                         ({"query_batch_tokens": None}, 1), ({"parallel": None}, 1)])
def test_query_batch_respects_slots_and_context(service, changes, cap):
    model, settings = service
    model = replace(model, **changes)
    settings.embedding_state.write_text(json.dumps(asdict(model)), encoding="utf-8")

    def send(service, prompts, *, timeout):
        assert len(prompts) <= cap
        return [retrieval.checked_vector([1, 1]) for _ in prompts]

    assert all(row[0] for row in _queries(model, settings, 8, send))


@pytest.mark.parametrize("failure", ["generation", "timeout", "truncated"])
def test_invalid_query_batch_falls_back_and_releases_all(service, monkeypatch, failure):
    model, settings = service
    monkeypatch.setattr(query_batch, "_WINDOW", .2)
    if failure == "generation":
        settings.embedding_state.write_text(json.dumps(asdict(replace(model, pid=457))), encoding="utf-8")

    def send(service, prompts, *, timeout):
        assert failure != "generation"
        if failure == "timeout":
            raise TimeoutError
        return [retrieval.checked_vector([1, 1])]

    results = _queries(model, settings, 2, send)
    assert all(row is None and report["status"] == ("timeout" if failure == "timeout" else "fallback")
               for row, report in results)


def test_single_or_late_query_skips_batch_window(service):
    model, settings = service
    batches = query_batch.QueryBatches(settings)
    activity = BusinessActivity(role="embedding")
    activity.enter()
    assert batches.join(model, None, "one", time.monotonic() + 1, activity, {}) is None
    activity.enter()
    assert batches.join(model, None, "late", time.monotonic() + .01, activity, {}) is None
    assert batches.join(model, None, "large" * 1000, time.monotonic() + 1, activity, {}) is None
    assert not batches._pending


def test_individual_send_only_releases_its_own_waiter(service):
    model, settings = service
    activity = BusinessActivity(role="embedding")
    _, other = activity.demand(1, waiting=True)

    def send(model, prompts, *, timeout):
        assert activity.snapshot()["embeddingWaiting"] == 2
        embedding_client._REQUEST_OBSERVER.get()("sent")
        sample = activity.snapshot()
        assert sample["embeddingWaiting"] == 1 and sample["embeddingDemand"] == 2
        raise TimeoutError

    with semantic_activity.capture(activity), pytest.raises(TimeoutError):
        semantic_activity.SemanticAttempt(time.monotonic() + 1).request(send, model, "query")
    sample = activity.snapshot()
    assert sample["embeddingDemand"] == sample["embeddingWaiting"] == 1
    activity.demand(-1, ticket=other)
    assert activity.snapshot()["embeddingWaiting"] == 0
