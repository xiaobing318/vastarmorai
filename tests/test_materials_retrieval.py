from __future__ import annotations

from collections import Counter
from contextlib import closing
import sqlite3
import time
from threading import Event, Thread
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.retrieval_benchmark import (
    Case, Corpus, compare_models, evidence_rank, questions, report, synchronized_cases, vector_hit,
)
from vastarmorai_mcp_materials import materials, retrieval, vector_store
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_service_manager.materials_sync import embeddings, vector_cache
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.request_gate import Writes

SETTINGS = EmbeddingSettings(12345, "a" * 64, 123, 1.0)
VECTOR = (1.0,) + (0.0,) * 767
SECOND = (0.0, 1.0) + (0.0,) * 766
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
    assert all(len(p.encode()) <= retrieval.INPUT_BYTES and p.startswith(prefix) for p in prompts)
    assert "".join(p.removeprefix(prefix) for p in prompts) == text
    assert retrieval.query_prompt("换卡") == "task: search result | query: 换卡"
    with pytest.raises(ValueError):
        retrieval.query_prompt(text)
    with pytest.raises(ValueError):
        list(retrieval.document_prompts(text, "x"))


@pytest.mark.parametrize("value", [
    (value,) + (0.0,) * 767 for value in (float("nan"), float("inf"), 0.0, 1.01, True)
] + [(1.0,)])
def test_invalid_vectors(value):
    with pytest.raises(ValueError):
        retrieval.checked_vector(value)


def test_fusion_preserves_identity_and_filters_weak_or_unrelated_scores(repository):
    candidates = build_snapshot(repository.snapshot()).documents
    scores = retrieval.vector_scores(VECTOR, ["a", "b"], {"a": [SECOND, VECTOR], "b": [SECOND]})
    assert scores == {"a": 1.0, "b": 0.0}
    assert retrieval.fuse(["a", "a", "b"], ["b", "c"]) == ["b", "a", "c"]
    q = materials._prepare_query("你们在哪些城市搞技术开发？")
    hits = retrieval.hybrid_hits(candidates, q, [], {FIRST: 0.7, OTHER: 0.699})
    assert [hit.document.relative_path for hit in hits] == [FIRST]
    tied = {FIRST: 0.8, OTHER: 0.8}
    expected = sorted(doc.title for doc in candidates)
    for ordered in (candidates, candidates[::-1]):
        assert [h.document.title for h in retrieval.hybrid_hits(ordered, q, [], tied)] == expected
    for text in ("24.3.1 技术", "保险", "Windows 11 技术支持", "AH-TEST 技术", "RX 9070 XT 技术"):
        assert not retrieval.hybrid_hits(candidates, materials._prepare_query(text), [], {FIRST: 0.99})


def _target(repository, digest=SETTINGS.digest):
    source = repository.snapshot()
    return vector_store.manifest(source.head.revision, build_snapshot(source).documents, digest)


def _refresh(repository, *, writes=None, cancelled=lambda: False, idle=lambda: True, settings=SETTINGS):
    return embeddings._refresh(repository, settings, cancelled, writes or Writes(), Mock(), idle)


def test_incremental_index_and_safety_restrictions(repository, monkeypatch):
    generate = Mock(return_value=[VECTOR])
    monkeypatch.setattr(embeddings, "request_embeddings", generate)
    writes = Writes()
    cache = vector_store.cache_path(repository.path)
    assert _refresh(repository, writes=writes)[0] == repository.head().revision
    assert generate.call_count == 2
    assert vector_store.load(cache, _target(repository)) == {FIRST: (VECTOR,), OTHER: (VECTOR,)}
    assert not vector_store.load(cache, _target(repository, "b" * 64))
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
    _refresh(repository, settings=replace(SETTINGS, digest="b"*64))
    assert generate.call_count == 4
    assert not vector_store.load(cache, target)
    assert vector_store.load(cache, _target(repository, "b"*64))


def test_disposable_cache_recovers_missing_rows_bad_checksums_and_damage(repository, monkeypatch):
    generate = Mock(return_value=[VECTOR])
    monkeypatch.setattr(embeddings, "request_embeddings", generate)
    cache, target = vector_store.cache_path(repository.path), _target(repository)
    _refresh(repository)
    assert vector_cache.is_owned(cache)
    assert vector_cache.registered_marker(cache.with_suffix(".registration.json"))
    with closing(sqlite3.connect(cache)) as db, db:
        db.execute("UPDATE vectors SET value=? WHERE digest=?",
                   (retrieval.BINARY_VECTOR.pack(*SECOND), next(iter(target.prompts))))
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
            done.set()

    def worker():
        try:
            embeddings.run_index(repository.path, SETTINGS, stop.is_set, writes, report,
                                 lambda: not foreground.is_set())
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


def test_secret_isolation_and_wrong_weight_digest():
    main = {"LLAMA_ARG_MODEL": "default", "LLAMA_API_KEY": "key", "LLAMA_ARG_API_KEY_FILE": "secret",
            "HIP_VISIBLE_DEVICES": "1"}
    assert embeddings.clean_environment(main) == {"HIP_VISIBLE_DEVICES": "1"}
    assert main["LLAMA_API_KEY"] == "key"
    with TemporaryDirectory() as work:
        folder = Path(work) / "embeddinggemma-2"
        folder.mkdir()
        (folder / "embeddinggemma-2-F16.gguf").write_bytes(b"wrong weight")
        with pytest.raises(ValueError, match="digest"):
            embeddings.model_args(SimpleNamespace(models_root=Path(work)), SETTINGS.port)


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
