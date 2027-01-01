from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import math
import sqlite3
import struct
import time
import weakref
from threading import Event, Thread
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.fixtures.retrieval import SETTINGS, VECTOR, FIRST, OTHER, repository
from vastarmorai_mcp_materials import materials, retrieval, vector_store
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_service_manager.materials_sync import embeddings, vector_cache
from vastarmorai_service_manager.request_gate import Writes

SECOND = retrieval.checked_vector([0, 1, 0])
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
    q = materials._prepare_query("技术")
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


def test_scoped_and_restricted_hits_never_request_semantic_expansion(repository, monkeypatch):
    from vastarmorai_mcp_materials import database_index

    repository.restrict({FIRST: "待核验"})
    monkeypatch.setattr(embeddings, "request_embeddings", Mock(return_value=[VECTOR]))
    _refresh(repository)
    index = database_index.DatabaseIndex(materials.MaterialSettings(
        repository.path.parent, 3, 5, 2000, 6000, repository.path, embedding=SETTINGS,
    ))
    encode = Mock(return_value=[VECTOR])
    monkeypatch.setattr(database_index, "request_embeddings", encode)
    index.refresh_if_changed()
    assert index.search("AboutVASTARMOR", "技术研发")["results"][0]["relativePath"] == OTHER
    encode.assert_called_once()
    encode.reset_mock()

    assert not index.search("AboutVASTARMOR", "AH-TEST 技术研发")["results"]
    assert index.search("AboutVASTARMOR", "Windows 11 技术研发")["results"]
    # A restricted primary hit must not be replaced by another document matching the second term.
    reply = index.search("AboutVASTARMOR", "品牌愿景 技术研发")
    assert reply["responseMode"] == "source_unverified" and reply["results"]
    assert all(not row["content"] for row in reply["results"])
    encode.assert_not_called()


def _target(repository, settings=SETTINGS):
    source = repository.snapshot()
    return vector_store.manifest(source.head.revision, build_snapshot(source).documents, settings)


def _refresh(repository, *, writes=None, cancelled=lambda: False, idle=lambda: True, settings=SETTINGS):
    return embeddings._refresh(repository, settings, cancelled, writes or Writes(), Mock(), idle)


@pytest.mark.parametrize("seconds", [2, 5])
def test_text_index_uses_calibrated_batches_and_rechecks_width(repository, monkeypatch, seconds):
    settings = replace(SETTINGS, input_bytes=4, query_template="{query}", document_template="{text}",
                       background_timeout_seconds=seconds)
    target = _target(repository, settings)
    expected = list(target.prompts.values())
    calls = []

    def send(service, prompts, *, timeout):
        assert seconds - 1 < timeout <= seconds - 0.05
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


def test_width_expiring_during_final_idle_check_cannot_skip_text_keys(repository, monkeypatch):
    settings = replace(SETTINGS, input_bytes=4, query_template="{query}", document_template="{text}")
    target = _target(repository, settings)
    assert len(target.prompts) >= 3
    width = [3]
    observed = []

    def select(limit):
        observed.append(width[0])
        return min(width[0], limit)

    def idle():
        width[0] = 1
        return True

    send = Mock(side_effect=lambda _, prompts, **kwargs: [VECTOR] * len(prompts))
    monkeypatch.setattr(embeddings, "request_embeddings", send)
    embeddings._refresh(repository, settings, lambda: False, Writes(), Mock(), idle, parallelism=select)
    assert observed[:2] == [3, 1]
    assert [call.args[1] for call in send.call_args_list] == [[p] for p in target.prompts.values()]


@pytest.mark.parametrize("blocked", ["maintenance", "foreground"])
def test_activity_during_batch_selection_blocks_new_dispatch(repository, monkeypatch, blocked):
    writes, foreground = Writes(), Event()

    def select(limit):
        if blocked == "maintenance":
            writes.drain()
        else:
            foreground.set()
        return limit

    send = Mock()
    monkeypatch.setattr(embeddings, "request_embeddings", send)
    with pytest.raises(embeddings._Pause):
        embeddings._refresh(repository, SETTINGS, lambda: False, writes, Mock(), lambda: not foreground.is_set(),
                            parallelism=select)
    send.assert_not_called()


def test_two_remaining_texts_do_not_imply_an_approved_pair(repository, monkeypatch):
    target = _target(repository)
    assert len(target.prompts) == 2
    send = Mock(side_effect=lambda _, prompts, **kwargs: [VECTOR] * len(prompts))
    monkeypatch.setattr(embeddings, "request_embeddings", send)
    embeddings._refresh(repository, SETTINGS, lambda: False, Writes(), Mock(), lambda: True,
                        parallelism=lambda limit: 3 if limit >= 3 else 1)
    assert [call.args[1] for call in send.call_args_list] == [[p] for p in target.prompts.values()]
    assert vector_store.load(vector_store.cache_path(repository.path), target)


@pytest.mark.parametrize("replace_cache", [False, True])
def test_official_cursor_keeps_its_generation_until_committed(repository, monkeypatch, replace_cache):
    writes, cursor, pins = Writes(), embeddings._Cursor(), []
    events = []
    log = SimpleNamespace(debug=lambda message, *args: events.append(message % args))
    send = Mock(return_value=[VECTOR])
    monkeypatch.setattr(embeddings, "request_embeddings", send)

    def step(idle=True):
        return embeddings._refresh(repository, SETTINGS, lambda: False, writes, Mock(), lambda: idle, log,
                                   cursor=cursor, batch_revision=pins.append)

    assert step() is None
    generation, revision = cursor.generation, cursor.target.revision
    assert len(cursor.pending) == 1
    with pytest.raises(embeddings._Pause):
        step(False)
    assert send.call_count == 1 and len(cursor.pending) == 1
    cache = vector_store.cache_path(repository.path)
    if replace_cache:
        vector_cache.prepare(cache, cursor.target)
        with pytest.raises(ValueError, match="代次"):
            step()
        assert len(cursor.pending) == 1 and not vector_store.load(cache, cursor.target)
    else:
        assert step()[0] == revision
        assert not cursor.pending and vector_store.load(cache, cursor.target)
    assert pins == [revision, None] * 3 and not writes.active
    assert cursor.generation == generation and send.call_count == 2
    completed = [event for event in events if event.startswith("materials-index complete ")]
    committed = [event for event in events if event.startswith("materials-index-commit ")]
    assert len(completed) == 2 and len(committed) == (1 if replace_cache else 2)
    for receipt, done, key in zip(committed, completed, cursor.target.prompts):
        assert done.split(" batch=")[1] in receipt
        assert f" revision={sha256(revision.encode()).hexdigest()[:24]} " in receipt
        digest = sha256(key.encode()).hexdigest()
        assert receipt.endswith(f" digest={digest} keys={digest[:24]}")
        assert events.index(receipt) > events.index(done)


def test_large_batch_receipt_is_bounded_and_hides_source_identifiers():
    keys = [sha256(str(i).encode()).hexdigest() for i in range(1024)]
    log = Mock()
    embeddings._receipt(log, 42, 123, "private-revision", keys, source="official")
    message, *args = log.debug.call_args.args
    receipt = message % tuple(args)
    assert len(receipt) < 300 and receipt.endswith(" keys=omitted")
    assert " count=1024 " in receipt and "private-revision" not in receipt
    digest = sha256("\n".join(keys).encode()).hexdigest()
    assert f" digest={digest} " in receipt


def test_text_batch_rolls_back_all_rows_on_a_late_insert_failure(repository, monkeypatch):
    target, path = _target(repository), vector_store.cache_path(repository.path)
    first, second = target.prompts
    generation, _ = vector_cache.prepare(path, target)
    vector_cache.put(path, target, generation, second, VECTOR)
    transaction = Mock(wraps=vector_cache._transaction)
    monkeypatch.setattr(vector_cache, "_transaction", transaction)
    with pytest.raises(ValueError):
        vector_cache.put_many(path, target, generation, [(first, VECTOR), (second, (1.0,))])
    transaction.assert_not_called()
    with pytest.raises(sqlite3.IntegrityError):
        vector_cache.put_many(path, target, generation, [(first, VECTOR), (second, VECTOR)])
    transaction.assert_called_once()
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT digest FROM vectors").fetchall() == [(second,)]
        assert db.execute("SELECT ready FROM metadata").fetchone() == (0,)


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
    _refresh(repository, settings=replace(SETTINGS, pid=124, min_similarity=0.9, image_min_similarity=0.0,
                                          background_timeout_seconds=5))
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
        assert 0 < timeout <= settings.background_timeout_seconds and len(prompts) == 1 and not writes.active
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


@pytest.mark.parametrize("load_after", [1, 3, None])
def test_official_rebind_precedes_first_manual_turn_and_bounds_reader_wait(repository, monkeypatch, load_after):
    generate = Mock(return_value=[VECTOR])
    monkeypatch.setattr(embeddings, "request_embeddings", generate)
    _refresh(repository)
    writes, turns, checked = Writes(), [], []
    now = 1_000_000_000

    def sleep(seconds):
        nonlocal now
        assert not writes.active and not writes.condition.locked()
        now += round(seconds * 1e9)

    def readers(token):
        assert not writes.active
        target = _target(repository)
        path = vector_store.cache_path(repository.path)
        assert token == vector_store.ready_token(target.revision, target.model, vector_store.stamp(path))
        checked.append(token)
        return load_after is not None and checked.count(token) >= load_after

    def monitor(revision):
        assert revision == repository.head().revision
        assert vector_store.load(vector_store.cache_path(repository.path), _target(repository))
        turns.append((revision, now))
        if len(turns) == 1:
            repository.activate(repository.stage(1, dict(repository.snapshot().documents)), 1)
        return True

    monkeypatch.setattr(embeddings, "time", SimpleNamespace(monotonic_ns=lambda: now, sleep=sleep))
    embeddings.run_index(repository.path, SETTINGS, lambda: len(turns) == 2 or now > 6_000_000_000,
                         writes, Mock(), lambda: True, monitor=monitor, readers_ready=readers)
    assert len(turns) == len(set(checked)) == 2 and turns[0][0] != turns[1][0]
    assert generate.call_count == 2
    wait = (load_after - 1) * 50_000_000 if load_after else 2_000_000_000
    assert turns[1][1] - turns[0][1] == turns[0][1] - 1_000_000_000 == wait


@pytest.mark.parametrize("reuse", [False, True])
def test_pause_after_last_official_input_cannot_skip_reader_handoff(repository, monkeypatch, reuse):
    monkeypatch.setattr(embeddings, "request_embeddings", Mock(return_value=[VECTOR]))
    if reuse:
        _refresh(repository)
    report, loaded, stop = Mock(), Event(), Event()
    paused = False

    def idle():
        nonlocal paused
        if not paused and report.called:
            phase, done, total, _ = report.call_args.args
            if phase == "building" and done == total:
                paused = True
                return False
        return True

    def monitor(revision):
        phase, done, total, _ = report.call_args.args
        if done == total:
            assert phase == "ready" and loaded.is_set()
            stop.set()

    until = time.monotonic() + 5
    embeddings.run_index(repository.path, SETTINGS, lambda: stop.is_set() or time.monotonic() >= until,
                         Writes(), report, idle, monitor=monitor, readers_ready=lambda _: loaded.set() or True)
    assert paused and stop.is_set()


def test_no_reader_handoff_for_empty_official_manifest(repository, monkeypatch):
    repository.restrict({FIRST: "待核实", OTHER: "待核实"})
    loaded = Mock(return_value=True)
    stop = Event()
    until = time.monotonic() + 5
    embeddings.run_index(repository.path, SETTINGS, lambda: stop.is_set() or time.monotonic() >= until,
                         Writes(), Mock(), lambda: True, monitor=lambda _: stop.set(), readers_ready=loaded)
    assert stop.is_set() and not loaded.called


def test_monitor_runs_between_batches_outside_cache_writes_and_can_force_retirement(repository, monkeypatch):
    writes, report, phases = Writes(), Mock(), []
    generate = Mock(return_value=[VECTOR])
    monkeypatch.setattr(embeddings, "request_embeddings", generate)

    def monitor(revision):
        assert revision == repository.head().revision
        phases.append(report.call_args.args[0])
        assert not writes.active and not writes.condition.locked()
        if phases[-1] == "ready":
            raise RuntimeError("restart required")

    deadline = time.monotonic() + 5
    with pytest.raises(RuntimeError, match="restart required"):
        embeddings.run_index(repository.path, SETTINGS, lambda: time.monotonic() >= deadline, writes, report, lambda: True,
                             monitor=monitor)
    assert generate.call_count == 2 and phases == ["building", "ready"]


def test_timeout_hands_control_back_to_lifecycle_before_retry(repository, monkeypatch):
    generate = Mock(side_effect=TimeoutError)
    monkeypatch.setattr(embeddings, "request_embeddings", generate)
    deadline = time.monotonic() + 5
    with pytest.raises(embeddings.InferenceFailed):
        embeddings.run_index(repository.path, SETTINGS, lambda: time.monotonic() >= deadline,
                             Writes(), Mock(), lambda: True)
    assert generate.call_count == 1
    assert not vector_store.load(vector_store.cache_path(repository.path), _target(repository))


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

    def trace(message, *args):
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
