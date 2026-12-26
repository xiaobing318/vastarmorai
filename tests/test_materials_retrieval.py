from __future__ import annotations

from collections import Counter
from contextlib import closing
import math
import sqlite3
import struct
import time
import weakref
from threading import Event, Thread
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests import retrieval_benchmark
from tests.retrieval_benchmark import (
    Case, Corpus, compare_models, evidence_rank, questions, report, synchronized_cases, vector_hit,
)
from vastarmorai_mcp_materials import materials, retrieval, vector_store
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_service_manager.materials_sync import embeddings, vector_cache
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.request_gate import Writes

SETTINGS = EmbeddingSettings(12345, "a" * 64, 123, 1.0, "example", str(
    Path(__file__).with_name("materials-embedding-0123456789abcdef.key")), 3)
VECTOR = retrieval.checked_vector([1, 0, 0])
SECOND = retrieval.checked_vector([0, 1, 0])
FIRST, OTHER = "AboutVASTARMOR/brand.md", "AboutVASTARMOR/company.md"


@pytest.fixture
def repository():
    with TemporaryDirectory() as work:
        root = Path(work)
        for path, title, kind, route in (
            (FIRST, "品牌愿景", "brand_vision", "brand"),
            (OTHER, "公司介绍", "about", "about"),
        ):
            file = root / "seed" / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(f'''+++
section = "AboutVASTARMOR"
title = "{title}"
page_type = "{kind}"
source_url = "https://www.vastarmor.com.cn/{route}/"
verified_at = "2026-12-17"
source_status = "body_verified"
transcription_status = "not_required"
+++
# {title}

技术研发在上海和深圳。''', encoding="utf-8")
        store = Repository(root / "materials.sqlite3")
        store.initialize(root / "seed")
        yield store


def test_questions_are_distinct_and_grounded_in_verified_content():
    cases = questions() + questions(holdout=True)
    assert len(cases) == len(set(case.query for case in cases)) == 150
    assert Counter(case.group for case in questions()) == {
        "natural": 60, "driver": 15, "exact": 25, "conflict": 5, "withdrawn": 4, "unverified": 4, "absent": 7,
    }
    docs = {d.relative_path: d for d in Corpus(set()).pinned.documents}
    for case in cases:
        if case.group == "absent":
            assert case.path in materials.CATEGORY_DIRECTORIES
            continue
        doc = docs[case.path]
        if case.group == "unverified":
            assert not list(retrieval.document_keys(doc))
        else:
            assert materials._evidence_status(doc.metadata) == "verified"
            if case.group != "withdrawn":
                assert case.supports(doc.content_body or doc.body)


def test_synchronized_annotations_preserve_the_original_benchmark():
    original = questions() + questions(holdout=True)
    updated = synchronized_cases(original)
    changes = []
    for before, after in zip(original, updated, strict=True):
        assert before == replace(after, evidence=before.evidence)
        if before != after:
            assert "-" not in (before.evidence, after.evidence)
            changes.append(before.evidence.replace(" ", "") == after.evidence.replace(" ", ""))
    assert Counter(changes) == {True: 5, False: 3}
    assert original == questions() + questions(holdout=True)
    with pytest.raises(ValueError, match="Unmatched evidence"):
        synchronized_cases(questions())


def test_prompts_respect_multibyte_budget_and_do_not_split_characters():
    title = "瀚铠"
    prefix = f"title: {title} | text: "
    text = "显卡🎮" * 5000
    prompts = list(retrieval.document_prompts(title, text + "\nhttps://example.com/a.jpg"))
    assert list(retrieval.document_prompts(title, text, SETTINGS)) == prompts
    assert all(len(p.encode()) <= retrieval.INPUT_BYTES and p.startswith(prefix) for p in prompts)
    assert "".join(p.removeprefix(prefix) for p in prompts) == text
    assert retrieval.query_prompt("换卡") == "task: search result | query: 换卡"
    with pytest.raises(ValueError):
        retrieval.query_prompt(text)
    with pytest.raises(ValueError):
        list(retrieval.document_prompts(text, "x"))


@pytest.mark.parametrize("limit,template,frame", [
    (4, "{title}{text}", ("", "", 4)),
    (5, "{text}{title}", ("", "A", 4)),
    (14, "《{title}》{text}", ("《A卡》", "", 4)),
    (21, "{text}《{title}》", ("", "《A卡》", 11)),
    (64, "{text}", ("", "", 64)),
    (128, "{title}{text}" + "文" * 40, ("A卡", "文" * 40, 4)),
])
def test_tiny_effective_budget_preserves_multibyte_text(limit, template, frame):
    settings = replace(SETTINGS, input_bytes=limit, document_template=template, query_template="{query}")
    title, body = "A卡🎮" * 50, "🎮中a bc" * 23
    assert retrieval.document_frame(title, settings) == frame
    prefix, suffix, _ = frame
    prompts = list(retrieval.document_prompts(title, body, settings))
    assert all(len(p.encode()) <= limit and p.startswith(prefix) and p.endswith(suffix) for p in prompts)
    assert "".join(p.removeprefix(prefix).removesuffix(suffix) for p in prompts) == body


@pytest.mark.parametrize("value", [
    (float("nan"),), (float("inf"),), (float("-inf"),), (True,), ("1",), (0,), (), (1,) * 16385,
    (10**400,), (1, None), ([1],), None, b"123", {1: 2},
])
def test_invalid_vectors(value):
    with pytest.raises(ValueError):
        retrieval.checked_vector(value)


@pytest.mark.parametrize("value", [(4,), (3, 4), (1e308,) * 4, (5e-324,) * 2, (1,) * 16384])
def test_arbitrary_vector_width_and_normalization(value):
    vector = retrieval.checked_vector(value)
    assert len(vector) == len(value) and vector.itemsize == 4
    assert math.hypot(*vector) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        retrieval.checked_vector(value, len(value) + 1)


def test_prompt_options_and_index_identity():
    settings = replace(SETTINGS, query_template="【{query}】", document_template="{text}《{title}》", input_bytes=128)
    assert retrieval.query_prompt("换卡", settings) == "【换卡】"
    title = "{text}"
    prompts = list(retrieval.document_prompts(title, "显卡🎮" * 500, settings))
    assert all(len(p.encode()) <= 128 and p.endswith("《{text}》") for p in prompts)
    assert "".join(p.removesuffix("《{text}》") for p in prompts) == "显卡🎮" * 500
    for change in (dict(model="example2"), dict(dimensions=8), dict(digest="b"*64),
                   dict(query_template="{query}"), dict(document_template="{text}"), dict(input_bytes=129)):
        assert retrieval.model_key(settings) != retrieval.model_key(replace(settings, **change))
    assert retrieval.model_key(settings) == retrieval.model_key(replace(settings, pid=333, min_similarity=0.9))
    with pytest.raises(ValueError):
        retrieval.model_key(replace(settings, dimensions=None))


def test_vector_scoring_budget_includes_last_chunk(monkeypatch):
    clock = iter((2.0, 2.26))
    monkeypatch.setattr(retrieval, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    with pytest.raises(TimeoutError):
        retrieval.vector_scores(VECTOR, [FIRST], {FIRST: (VECTOR,)}, deadline=2.25)


def test_fusion_preserves_identity_and_filters_weak_or_unrelated_scores(repository):
    candidates = build_snapshot(repository.snapshot()).documents
    scores = retrieval.vector_scores(VECTOR, ["a", "b"], {"a": [SECOND, VECTOR], "b": [SECOND]})
    assert scores == {"a": 1.0, "b": 0.0}
    assert retrieval.fuse(["a", "a", "b"], ["b", "c"]) == ["b", "a", "c"]
    q = materials._prepare_query("你们在哪些城市搞技术开发？")
    hits = retrieval.hybrid_hits(candidates, q, [], {FIRST: 0.7, OTHER: 0.699})
    assert [hit.document.relative_path for hit in hits] == [FIRST]
    assert not retrieval.hybrid_hits(candidates, q, [], {FIRST: 0.7}, 0.8)
    assert not retrieval.hybrid_hits(candidates, q, [], {}, 0)
    assert not retrieval.hybrid_hits(candidates, q, [], {FIRST: math.inf, OTHER: math.nan}, 0)
    with pytest.raises(TimeoutError):
        retrieval.hybrid_hits(candidates, q, [], scores, deadline=time.monotonic() - 1)
    tied = {FIRST: 0.8, OTHER: 0.8}
    expected = sorted(doc.title for doc in candidates)
    for ordered in (candidates, candidates[::-1]):
        assert [h.document.title for h in retrieval.hybrid_hits(ordered, q, [], tied)] == expected
    for text in ("24.3.1 技术", "保险", "Windows 11 技术支持", "AH-TEST 技术", "RX 9070 XT 技术"):
        assert not retrieval.hybrid_hits(candidates, materials._prepare_query(text), [], {FIRST: 0.99})


def test_scoped_and_restricted_corpus_queries_never_request_semantic_expansion():
    cases = questions() + questions(holdout=True)
    corpus = Corpus({case.path for case in cases if case.group == "withdrawn"})
    corpus.rerank = Mock(side_effect=AssertionError("unexpected semantic expansion"))
    for case in cases:
        if case.group in {"exact", "driver", "unverified", "withdrawn"}:
            corpus.search(case.category, case.query)
    corpus.rerank.assert_not_called()


def _target(repository, settings=SETTINGS):
    source = repository.snapshot()
    return vector_store.manifest(source.head.revision, build_snapshot(source).documents, settings)


def _refresh(repository, *, writes=None, cancelled=lambda: False, idle=lambda: True, settings=SETTINGS):
    return embeddings._refresh(repository, settings, cancelled, writes or Writes(), Mock(), idle)


def test_text_index_uses_calibrated_batches_and_rechecks_width(repository, monkeypatch):
    settings = replace(SETTINGS, input_bytes=4, query_template="{query}", document_template="{text}")
    target = _target(repository, settings)
    expected = list(target.prompts.values())
    calls = []

    def send(service, prompts, *, timeout):
        assert 0 < timeout <= 1.975
        calls.append(prompts)
        return [VECTOR] * len(prompts)

    monkeypatch.setattr(embeddings, "request_embeddings", send)
    embeddings._refresh(repository, settings, lambda: False, Writes(), Mock(), lambda: True,
                        parallelism=lambda: 1 if len(calls) == 1 else 2)
    assert [len(batch) for batch in calls[:3]] == [2, 1, 2]
    assert [text for batch in calls for text in batch] == expected
    assert vector_store.load(vector_store.cache_path(repository.path), target)


def test_missing_text_batch_row_never_marks_cache_ready(repository, monkeypatch):
    monkeypatch.setattr(embeddings, "request_embeddings", Mock(return_value=[VECTOR]))
    with pytest.raises(embeddings.InferenceFailed):
        embeddings._refresh(repository, SETTINGS, lambda: False, Writes(), Mock(), lambda: True,
                            parallelism=lambda: 2)
    assert not vector_store.load(vector_store.cache_path(repository.path), _target(repository))


def test_two_remaining_texts_do_not_imply_an_approved_pair(repository, monkeypatch):
    target = _target(repository)
    assert len(target.prompts) == 2
    send = Mock(side_effect=lambda _, prompts, **kwargs: [VECTOR] * len(prompts))
    monkeypatch.setattr(embeddings, "request_embeddings", send)
    embeddings._refresh(repository, SETTINGS, lambda: False, Writes(), Mock(), lambda: True,
                        parallelism=lambda limit: 3 if limit >= 3 else 1)
    assert [call.args[1] for call in send.call_args_list] == [[p] for p in target.prompts.values()]
    assert vector_store.load(vector_store.cache_path(repository.path), target)


def test_long_title_does_not_block_index_or_change_document_title(repository, monkeypatch):
    title = "显卡🎮" * 40
    raw = repository.snapshot().documents[FIRST].replace("品牌愿景", title)
    repository.activate(repository.stage(1, {FIRST: raw}), 1)
    settings = replace(SETTINGS, input_bytes=128)
    snapshot = build_snapshot(repository.snapshot())
    target = vector_store.manifest(repository.head().revision, snapshot.documents, settings)
    assert set(target.documents) == {FIRST, OTHER}
    assert next(doc.title for doc in snapshot.documents if doc.relative_path == FIRST) == title
    prefix = "title: " + "显卡🎮" * 5 + "显卡 | text: "
    assert all(target.prompts[key].startswith(prefix) for key in target.documents[FIRST])
    generate = Mock(return_value=[VECTOR])
    monkeypatch.setattr(embeddings, "request_embeddings", generate)
    _refresh(repository, settings=settings)
    assert generate.call_count == len(target.prompts)
    assert set(vector_store.load(vector_store.cache_path(repository.path), target)) == {FIRST, OTHER}


def test_incremental_index_and_safety_restrictions(repository, monkeypatch):
    generate = Mock(return_value=[VECTOR])
    monkeypatch.setattr(embeddings, "request_embeddings", generate)
    writes = Writes()
    cache = vector_store.cache_path(repository.path)
    assert _refresh(repository, writes=writes)[0] == repository.head().revision
    assert generate.call_count == 2
    assert vector_store.load(cache, _target(repository)) == {FIRST: (VECTOR,), OTHER: (VECTOR,)}
    assert not vector_store.load(cache, _target(repository, replace(SETTINGS, digest="b" * 64)))
    _refresh(repository)
    assert generate.call_count == 2
    version = repository.stage(1, {FIRST: repository.snapshot().documents[FIRST] + "\n新资料"})
    repository.activate(version, 1)
    assert not vector_store.load(cache, _target(repository))
    _refresh(repository)
    assert generate.call_count == 3
    repository.restrict({FIRST: "来源待核验"})
    _refresh(repository)
    assert generate.call_count == 3
    with closing(sqlite3.connect(cache)) as db:
        assert db.execute("SELECT count(*) FROM vectors").fetchone() == (1,)
    assert vector_store.load(cache, _target(repository)) == {OTHER: (VECTOR,)}
    assert writes.active == 0
    with closing(sqlite3.connect(repository.path)) as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE name='vectors'").fetchone() is None


def test_cancel_and_maintenance_during_generation_do_not_publish(repository, monkeypatch):
    writes = Writes()
    with pytest.raises(embeddings._Pause):
        _refresh(repository, cancelled=lambda: True)

    def drain(*args, **kwargs):
        assert writes.drain()
        return [VECTOR]

    monkeypatch.setattr(embeddings, "request_embeddings", drain)
    with pytest.raises(embeddings._Pause):
        _refresh(repository, writes=writes)
    assert not vector_store.load(vector_store.cache_path(repository.path), _target(repository))
    assert writes.active == 0


def test_stale_restriction_during_indexing_blocks_commit(repository, monkeypatch):
    writes = Writes()

    def restrict(*args, **kwargs):
        repository.restrict({FIRST: "刚刚下架"})
        return [VECTOR]

    monkeypatch.setattr(embeddings, "request_embeddings", restrict)
    with pytest.raises(embeddings._Pause):
        _refresh(repository, writes=writes)
    assert not vector_store.load(vector_store.cache_path(repository.path), _target(repository))
    assert writes.active == 0


def test_vector_cache_partitions_and_retirement(repository, monkeypatch):
    cache, target = vector_store.cache_path(repository.path), _target(repository)
    first, _ = vector_cache.prepare(cache, target)
    second, _ = vector_cache.prepare(cache, target)
    with pytest.raises(ValueError, match="代次"):
        vector_cache.put(cache, target, first, next(iter(target.prompts)), VECTOR)
    with pytest.raises(ValueError):
        vector_cache.put(cache, target, second, next(iter(target.prompts)), (1.0,))
    with pytest.raises(ValueError, match="不完整"):
        vector_cache.finish(cache, target, second)
    generate = Mock(return_value=[VECTOR])
    monkeypatch.setattr(embeddings, "request_embeddings", generate)
    _refresh(repository)
    _refresh(repository, settings=replace(SETTINGS, pid=124, min_similarity=0.9))
    assert generate.call_count == 2
    replacement = replace(SETTINGS, digest="b" * 64)
    _refresh(repository, settings=replacement)
    assert generate.call_count == 4
    assert not vector_store.load(cache, target)
    assert vector_store.load(cache, _target(repository, replacement))


def test_cache_writer_validates_every_vector_without_retaining_the_whole_index(repository, monkeypatch):
    cache = vector_store.cache_path(repository.path)
    settings = replace(SETTINGS, input_bytes=4, query_template="{query}", document_template="{text}")
    target = _target(repository, settings)
    generation, _ = vector_cache.prepare(cache, target)
    assert len(target.prompts) > 2
    for key in target.prompts:
        vector_cache.put(cache, target, generation, key, VECTOR)

    checked_chunk = vector_store.checked_chunk
    checked = {}

    def track(target, key, value, fingerprint):
        vector = checked_chunk(target, key, value, fingerprint)
        checked[key] = weakref.ref(vector)
        # The previous loop variable may still be alive during this call.
        assert sum(ref() is not None for ref in checked.values()) <= 2
        return vector

    monkeypatch.setattr(vector_store, "checked_chunk", track)
    vector_cache.finish(cache, target, generation)
    assert checked.keys() == target.prompts.keys()


@pytest.mark.parametrize("width", [1, 2, 768, 16384])
def test_cache_round_trip_is_compact_and_preserves_float32_values(repository, monkeypatch, width):
    settings = replace(SETTINGS, dimensions=width)
    # At width 2 these components would change under a second normalization.
    vector = retrieval.checked_vector(([11, 37] + [0] * width)[:width])
    generate = Mock(return_value=[vector])
    monkeypatch.setattr(embeddings, "request_embeddings", generate)
    _refresh(repository, settings=settings)
    cache = vector_store.cache_path(repository.path)
    with closing(sqlite3.connect(cache)) as db:
        expected = struct.pack(f"<{width}f", *vector)
        assert list(db.execute("SELECT value FROM vectors")) == [(expected,), (expected,)]
    rows = vector_store.load(cache, _target(repository, settings))
    loaded, = rows[FIRST]
    assert loaded == vector and loaded.itemsize == 4
    assert retrieval.vector_scores(vector, [FIRST], rows) == {FIRST: 1.0}
    _refresh(repository, settings=settings)
    assert generate.call_count == 2


@pytest.mark.parametrize("bad", [(1.0,), (0, 0, 0), (1, 1, 1), (math.nan, 1, 0), (math.inf, 1, 0)])
def test_cache_repairs_invalid_vector_even_with_matching_checksum(repository, monkeypatch, bad):
    cache, target = vector_store.cache_path(repository.path), _target(repository)
    generate = Mock(return_value=[VECTOR])
    monkeypatch.setattr(embeddings, "request_embeddings", generate)
    _refresh(repository)
    key = next(iter(target.prompts))
    raw = struct.pack(f"<{len(bad)}f", *bad)
    with closing(sqlite3.connect(cache)) as db, db:
        db.execute("UPDATE vectors SET value=?,checksum=? WHERE digest=?",
                   (raw, vector_store.checksum(target.model, key, raw), key))
    with pytest.raises(ValueError):
        vector_store.load(cache, target)
    _refresh(repository)
    assert generate.call_count == 3
    assert vector_store.load(cache, target) == {FIRST: (VECTOR,), OTHER: (VECTOR,)}


def test_disposable_cache_recovers_missing_rows_bad_checksums_and_damage(repository, monkeypatch):
    generate = Mock(return_value=[VECTOR])
    monkeypatch.setattr(embeddings, "request_embeddings", generate)
    cache, target = vector_store.cache_path(repository.path), _target(repository)
    _refresh(repository)
    assert vector_cache.is_owned(cache)
    assert vector_cache.registered_marker(cache.with_suffix(".registration.json"))
    with closing(sqlite3.connect(cache)) as db, db:
        db.execute("UPDATE vectors SET value=? WHERE digest=?",
                   (vector_store.encode(SECOND, target.dimensions), next(iter(target.prompts))))
    with pytest.raises(ValueError, match="摘要"):
        vector_store.load(cache, target)
    _refresh(repository)
    assert generate.call_count == 3
    with closing(sqlite3.connect(cache)) as db, db:
        db.execute("UPDATE metadata SET generation='invalid'")
    assert not vector_store.load(cache, target)
    _refresh(repository)
    assert generate.call_count == 3 and vector_store.load(cache, target)
    cache.write_bytes(b"broken")
    _refresh(repository)
    assert generate.call_count == 5
    damaged, = cache.parent.glob("*.corrupt-*")
    assert damaged.read_bytes() == b"broken"
    cache.unlink()
    _refresh(repository)
    assert generate.call_count == 7 and vector_store.load(cache, target)
    cache.rename(cache.with_name("old.sqlite3"))
    cache.write_bytes(b"foreign file")
    with pytest.raises(ValueError, match="归属"):
        _refresh(repository)
    assert cache.read_bytes() == b"foreign file"


def test_busy_request_pauses_after_one_inflight_chunk_and_resume_skips_it(repository, monkeypatch):
    started, release, foreground, paused, done, stop = (Event() for _ in range(6))
    calls, errors = [], []
    writes = Writes()
    revisions = []

    def generate(settings, prompts, *, timeout):
        assert 0 < timeout <= 1.975 and len(prompts) == 1 and not writes.active
        calls.append(prompts[0])
        started.set()
        assert release.wait(5)
        return [VECTOR]

    def report(phase, count, total, reason):
        if phase == "paused":
            assert count == 1 and total == 2
            paused.set()
        if phase == "ready":
            assert count == total == 2
            assert revisions == [repository.head().revision]
            done.set()

    def worker():
        try:
            embeddings.run_index(repository.path, SETTINGS, stop.is_set, writes, report,
                                 lambda: not foreground.is_set(), indexed_revision=revisions.append)
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(embeddings, "request_embeddings", generate)
    thread = Thread(target=worker)
    thread.start()
    try:
        assert started.wait(5)
        foreground.set()
        release.set()
        assert paused.wait(5)
        assert len(calls) == 1 and not done.wait(0.6)
        assert not vector_store.load(vector_store.cache_path(repository.path), _target(repository))
        foreground.clear()
        assert done.wait(5)
    finally:
        stop.set()
        release.set()
        thread.join(5)
    assert not errors and not thread.is_alive()
    assert len(calls) == len(set(calls)) == 2
    assert vector_store.load(vector_store.cache_path(repository.path), _target(repository))


def test_ready_monitor_runs_outside_cache_writes_and_can_force_retirement(repository, monkeypatch):
    writes, report = Writes(), Mock()
    generate = Mock(return_value=[VECTOR])
    monkeypatch.setattr(embeddings, "request_embeddings", generate)

    def monitor():
        assert report.call_args.args[0] == "ready"
        assert not writes.active and not writes.condition.locked()
        raise RuntimeError("restart required")

    deadline = time.monotonic() + 5
    with pytest.raises(RuntimeError, match="restart required"):
        embeddings.run_index(repository.path, SETTINGS, lambda: time.monotonic() >= deadline, writes, report, lambda: True,
                             monitor=monitor)
    assert generate.call_count == 2


def test_timeout_hands_control_back_to_lifecycle_before_retry(repository, monkeypatch):
    generate = Mock(side_effect=TimeoutError)
    monkeypatch.setattr(embeddings, "request_embeddings", generate)
    deadline = time.monotonic() + 5
    with pytest.raises(embeddings.InferenceFailed):
        embeddings.run_index(repository.path, SETTINGS, lambda: time.monotonic() >= deadline,
                             Writes(), Mock(), lambda: True)
    assert generate.call_count == 1
    assert not vector_store.load(vector_store.cache_path(repository.path), _target(repository))


def test_vector_ranking_needs_evidence_in_document_and_reports_best_chunk():
    doc = SimpleNamespace(relative_path=FIRST, category="AboutVASTARMOR", title="标题",
                          metadata={"source_status": "body_verified", "transcription_status": "verified"},
                          body="甲" * 1000 + "唯一答案", content_body="")
    chunks = list(retrieval.document_keys(doc))
    vectors = {doc.relative_path: [VECTOR] + [SECOND] * (len(chunks) - 1)}
    docs = {doc.relative_path: doc}
    case = Case("natural", "问题", doc.relative_path, "唯一答案")
    result = evidence_rank(case, docs, vectors, VECTOR)
    assert vector_hit(result) and not result["chunkEvidence"]
    result = evidence_rank(replace(case, evidence="没有依据"), docs, vectors, VECTOR)
    assert result["vectorRank"] == 1 and not vector_hit(result)


def test_benchmark_embeds_shared_prompts_once_in_document_order(monkeypatch):
    target = vector_store.Manifest("r", "m", "d", 3, {"a": "one", "b": "two"},
                                   {FIRST: ("b", "a", "b"), OTHER: ("a",)})
    embed = Mock(side_effect=lambda _, text: VECTOR if text == "one" else SECOND)
    monkeypatch.setattr(retrieval_benchmark, "embed", embed)
    result = retrieval_benchmark._document_vectors(SETTINGS, target)
    assert result == {FIRST: (SECOND, VECTOR, SECOND), OTHER: (VECTOR,)}
    assert result[FIRST][1] is result[OTHER][0] and embed.call_count == 2
    monkeypatch.setattr(retrieval_benchmark, "embed", lambda *_: VECTOR)
    with pytest.raises(ValueError, match="Collapsed"):
        retrieval_benchmark._document_vectors(SETTINGS, target)


@pytest.mark.parametrize("limit", [96, 64])
def test_benchmark_keeps_oversized_questions_distinct_from_negatives(monkeypatch, limit):
    def embed(settings, prompt, *, timeout=2.0):
        assert 0 < len(prompt.encode()) <= settings.input_bytes
        return VECTOR if len(prompt.encode()) % 2 else SECOND

    monkeypatch.setattr(retrieval_benchmark, "embed", embed)
    cases = questions() + questions(holdout=True)
    result = retrieval_benchmark.evaluate(replace(SETTINGS, input_bytes=limit))
    rows = result["rows"]
    assert [row["query"] for row in rows] == [case.query for case in cases]
    unscored = []
    for case, row in zip(cases, rows, strict=True):
        if case.evidence == "-":
            assert row["vectorRank"] is None and not row.get("vectorOverBudget")
            assert isinstance(row["lexical"], list) and isinstance(row["hybrid"], list)
        elif len(retrieval.query_prompt(case.query, SETTINGS).encode()) > limit:
            assert row["vectorOverBudget"] and row["vectorRank"] is None and not vector_hit(row)
            unscored.append(case.query)
        else:
            assert row["vectorRank"] >= 1
        if row["hybridOverBudget"]:
            assert row["hybrid"] == row["lexical"]

    summary = report("probe", result)
    assert (summary["positives"], summary["negatives"]) == (125, 25)
    assert summary["vectorScored"] == 125 - len(unscored)
    assert summary["vectorUnscored"] == unscored and not summary["hybridPass"]
    if limit == 96:
        assert len(unscored) == 2
    else:
        fallbacks = [row for row in rows if row["hybridOverBudget"]]
        assert {"natural", "absent"} <= {row["group"] for row in fallbacks}
        assert summary["hybridOverBudget"] == [row["query"] for row in fallbacks]


def test_incomplete_benchmark_cannot_pass_even_with_gains_and_no_regressions():
    gain = dict(group="natural", path="p", query="自然语言", vectorRank=1, lexical=None, hybrid=1,
                documentEvidence=True, chunkEvidence=True)
    exact = dict(gain, group="exact", query="精确", lexical=1)
    unscored = dict(group="exact", path="p", query="精确", vectorRank=None, vectorOverBudget=True,
                    lexical=1, hybrid=1)
    results = dict(lexicalP95ms=1, hybridP95ms=21, rows=[gain, exact])
    assert report("probe", results)["hybridPass"]
    summary = report("probe", dict(results, rows=[gain, unscored]))
    assert not summary["regressions"] and not summary["hybridPass"]
    assert summary["vectorUnscored"] == ["精确"]
    for before, after in ((exact, unscored), (unscored, exact), (unscored, unscored)):
        comparison = compare_models([gain, before], [gain, after])
        assert not comparison["pureVectorPass"] and comparison["vectorUnscored"] == ["精确"]
    negative = dict(group="absent", path="x", query="无证据", lexical=[], hybrid=[],
                    vectorRank=None, hybridOverBudget=True)
    summary = report("probe", dict(results, rows=[gain, negative]))
    assert not summary["vectorUnscored"] and summary["hybridOverBudget"] == ["无证据"]
    assert not summary["hybridPass"]


def test_pure_vector_gate_does_not_average_away_failures():
    first = dict(group="natural", path="test", query="第一题", lexical=1, vectorRank=1, documentEvidence=True)
    last = dict(first, group="exact", query="第二题", vectorRank=6)
    for group in ["natural", "exact", "driver", "conflict"]:
        hit = dict(first, group=group)
        miss = dict(last, group="exact" if group == "natural" else group)
        assert not compare_models([hit, miss], [dict(hit, vectorRank=6), dict(miss, vectorRank=1)])["pureVectorPass"]
    reject = dict(group="absent", path="test", query="无证据", lexical=[], hybrid=[], vectorRank=None)
    assert not compare_models([reject], [dict(reject, hybrid=["invalid"])])["pureVectorPass"]
    assert not compare_models([first], [dict(first, documentEvidence=False)])["pureVectorPass"]
    assert compare_models([first, last], [first, dict(last, vectorRank=3)])["pureVectorPass"]


def test_hybrid_gate_rejects_new_content_and_missing_exact_answer():
    natural = dict(group="natural", path="p", query="自然语言", vectorRank=1, lexical=None, hybrid=1,
                   documentEvidence=True, chunkEvidence=True)
    negative = dict(group="withdrawn", path="x", query="已撤下", lexical=[], hybrid=[], vectorRank=None)
    exact = dict(natural, group="exact", query="精确", lexical=1)
    results = dict(lexicalP95ms=1, hybridP95ms=21, rows=[natural, exact, negative])
    assert report("probe", results)["hybridPass"]
    assert not report("probe", dict(results, rows=[natural, dict(exact, hybrid=None)]))["hybridPass"]
    assert not report("probe", dict(results, rows=[natural, dict(negative, hybrid=["x"])]))["hybridPass"]


@pytest.mark.parametrize("failure", ["stage_flush", "registration", "marker_sync", "rename", "published"])
def test_cache_creation_interruption_has_no_unregistered_live_file(repository, monkeypatch, failure):
    cache = vector_store.cache_path(repository.path)
    target = _target(repository)
    publish = vector_cache._publish

    def interrupt(*args):
        if failure == "published":
            publish(*args)
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        if failure == "stage_flush":
            patch.setattr(vector_cache.os, "fsync", interrupt)
        elif failure == "registration":
            patch.setattr(vector_cache.state, "write_json", interrupt)
        elif failure == "marker_sync":
            patch.setattr(vector_cache, "_sync_parent", interrupt)
        else:
            patch.setattr(vector_cache, "_publish", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            vector_cache.prepare(cache, target)
    assert cache.exists() == (failure == "published")
    assert not list(cache.parent.glob("*.stage-*"))
    if cache.exists():
        assert vector_cache.is_owned(cache)
    vector_cache.prepare(cache, target)
    assert vector_cache.is_owned(cache)


@pytest.mark.parametrize("stage", ["unregistered", "registered", "replaced", "changed"])
def test_cache_restart_between_staging_and_publication(repository, stage):
    cache = vector_store.cache_path(repository.path)
    marker = cache.with_suffix(".registration.json")
    vector_cache._create(cache)
    record = vector_store.registration(marker)
    staged = cache.with_name(f".{cache.name}.stage-{record['stage']}")
    cache.rename(staged)
    if stage == "unregistered":
        marker.unlink()
    elif stage == "replaced":
        staged.rename(staged.with_name("other.sqlite3"))
        staged.write_bytes(b"foreign file")
    elif stage == "changed":
        staged.write_bytes(b"unknown data")
    original = staged.read_bytes()
    vector_cache.prepare(cache, _target(repository))
    assert vector_cache.is_owned(cache)
    if stage == "registered":
        assert not staged.exists() and cache.stat().st_ino == record["inode"]
    else:
        assert staged.read_bytes() == original and cache.stat().st_ino != staged.stat().st_ino


def test_cache_creation_never_overwrites_a_racing_file(repository, monkeypatch):
    cache = vector_store.cache_path(repository.path)
    target = _target(repository)
    publish = vector_cache._publish

    def race(source, destination):
        destination.write_bytes(b"concurrent data")
        publish(source, destination)

    monkeypatch.setattr(vector_cache, "_publish", race)
    with pytest.raises(FileExistsError):
        vector_cache.prepare(cache, target)
    with pytest.raises(ValueError, match="归属"):
        vector_cache.prepare(cache, target)
    assert cache.read_bytes() == b"concurrent data"
    assert not list(cache.parent.glob("*.stage-*"))


def test_foreground_enters_between_idle_observation_and_dispatch(repository, monkeypatch):
    """Hold the worker after its final idle check but before sending the first request."""
    checked, release, foreground, observed, resumed, stop = (Event() for _ in range(6))
    events, errors = [], []

    def idle():
        if foreground.is_set():
            if not observed.is_set():
                events.append("observed")
                observed.set()
            return False
        return True

    def trace(message, stamp):
        if "dispatch" in message:
            checked.set()
            assert release.wait(5)

    def send(settings, prompts, *, timeout):
        events.append("sent")
        return [VECTOR]

    def report(phase, done, total, reason):
        if phase == "ready":
            resumed.set()

    def work():
        try:
            embeddings.run_index(repository.path, SETTINGS, stop.is_set, Writes(), report, idle,
                                 log=SimpleNamespace(debug=trace))
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(embeddings, "request_embeddings", send)
    thread = Thread(target=work)
    thread.start()
    try:
        assert checked.wait(5)
        events.append("entered")
        foreground.set()
        release.set()
        assert observed.wait(5)
        assert not resumed.wait(0.6)
        assert events == ["entered", "sent", "observed"]
        events.append("idle")
        foreground.clear()
        assert resumed.wait(5)
    finally:
        stop.set()
        release.set()
        thread.join(5)
    assert not thread.is_alive() and not errors
    assert events == ["entered", "sent", "observed", "idle", "sent"]


def test_private_official_summary_cannot_rerank_or_enter_embedding_prompts(repository):
    from vastarmorai_mcp_materials.config import MaterialSettings
    from vastarmorai_mcp_materials.database_index import DatabaseIndex

    source = repository.snapshot()
    index = DatabaseIndex(MaterialSettings(repository.path.parent, 3, 5, 2000, 6000, repository.path))
    subject = "技术研发中心"
    before = index.search("AboutVASTARMOR", subject)
    assert len(before["results"]) == 2
    owner = before["results"][1]["relativePath"]
    copy = {"overview": "技术研发中心", "state": "ready",
            "fragments": [{"location": "正文", "summary": "非公开推断", "text": "禁止替代原文"}]}
    enhanced = replace(source, official={owner: copy})
    index._snapshot = loaded = build_snapshot(enhanced)
    doc = next(d for d in loaded.documents if d.relative_path == owner)
    assert not doc.interpretation and "非公开推断" not in doc.searchable
    after = index.search("AboutVASTARMOR", subject)
    assert after == before
    assert "非公开推断" not in str(after) and "禁止替代原文" not in str(after)
    assert not index.search("AboutVASTARMOR", "非公开推断")["results"]
    manifest = vector_store.manifest(source.head.revision, loaded.documents, SETTINGS)
    baseline = vector_store.manifest(source.head.revision, build_snapshot(source).documents, SETTINGS)
    assert manifest.prompts == baseline.prompts and manifest.documents == baseline.documents
    withheld = build_snapshot(replace(enhanced, restrictions={owner: "原件变化"}))
    assert not withheld.official and not any(d.interpretation for d in withheld.documents)
    assert owner not in vector_store.manifest(source.head.revision, withheld.documents, SETTINGS).documents
    missing = build_snapshot(replace(source, official={owner: {**copy, "state": "missing"}}))
    assert not missing.official and not any(d.interpretation for d in missing.documents)


def test_official_picture_scores_keep_the_same_scope_and_query_vector(repository, monkeypatch):
    from tests.evidence_fixtures import reviewed
    from vastarmorai_mcp_materials import database_index, knowledge_vectors
    from vastarmorai_mcp_materials.config import MaterialSettings

    source = repository.snapshot()
    settings = replace(SETTINGS, vision=True)
    index = database_index.DatabaseIndex(MaterialSettings(
        repository.path.parent, 3, 5, 2000, 6000, repository.path, embedding=settings,
    ))
    subject = "技术研发"
    owner = index.search("AboutVASTARMOR", subject)["results"][1]["relativePath"]
    official = {owner: reviewed({"overview": "私有摘要", "state": "ready", "fragments": [{
        "visual": True, "location": "图片 总览", "observationModel": "model",
        "observations": ["桌边放有陶瓷花瓶"],
    }]}, official=True)}
    index._snapshot = loaded = build_snapshot(replace(source, official=official))
    index._ready = database_index._ReadyIndex(
        loaded.version, loaded.epoch, retrieval.model_key(settings), 1,
        {path: (SECOND,) for path in (FIRST, OTHER)},
    )
    monkeypatch.setattr(vector_store, "stamp", lambda _: 1)
    encode = Mock(return_value=[VECTOR])
    pictures = Mock(return_value={owner: 1.0, "unrelated": 1.0})
    monkeypatch.setattr(database_index, "request_embeddings", encode)
    monkeypatch.setattr(knowledge_vectors, "official_scores", pictures)
    assert index.search("AboutVASTARMOR", subject)["results"][0]["relativePath"] == owner
    encode.assert_called_once()
    pictures.assert_called_once()
    _, revision, vector, paths, copies, _ = pictures.call_args.args
    assert revision == source.head.revision and vector is VECTOR and set(paths) == {FIRST, OTHER}
    assert copies == loaded.official and "私有摘要" not in str(copies)
    assert copies[owner]["fragments"][0]["observations"] == ["桌边放有陶瓷花瓶"]
    for scoped in ("AH-TEST 技术研发", "R9700 技术研发", "无关气象"):
        assert not index.search("AboutVASTARMOR", scoped)["results"]
    assert pictures.call_count == encode.call_count == 1
