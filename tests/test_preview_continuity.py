"""Exercise the private proof at scale. Set VASTARMORAI_PREVIEW_BENCHMARK=1 for 20 timed samples."""

from hashlib import sha256
import json
from math import ceil
import os
import random
import time

import pytest

from tests.fixtures.manual_store import _DOC, _KEY, repo
from tests.fixtures.manual_preview import _add, _allow, _candidate
from vastarmorai_service_manager.materials_sync import (
    preview_continuity as proof, preview_refs as refs, preview_store as store, reviews_cache,
)


@pytest.fixture(autouse=True)
def isolate_review_cache(monkeypatch):
    monkeypatch.setattr(reviews_cache, "_profiles", type(reviews_cache._profiles)())
    try:
        yield
    finally:
        store._decode_keys.cache_clear()
        store._recent_withdrawals.cache_clear()


def _reference(db):
    """The original v1 byte stream, independent of SQL aggregation and batch boundaries."""
    digest = sha256()
    for table in ("owner", "preview_rejections", "preview_rejection_sync", "preview_revocations", "preview_disabled"):
        digest.update(table.encode())
        for row in db.execute(f"SELECT * FROM {table} ORDER BY 1"):
            digest.update(json.dumps(list(row), separators=(",", ":")).encode() + b"\n")
    return {"format": "vastarmorai-preview-v1", "history": digest.hexdigest()}


def _history(queue, table, count):
    # Insertion order deliberately differs from primary key order.
    rng = random.Random(972419)
    keys = [rng.randbytes(32).hex() for _ in range(count)]
    with store.connection(queue, update=True) as db:
        if table == "preview_rejections":
            db.executemany("INSERT INTO preview_rejections VALUES(?,?)",
                           ((key, rng.randbytes(32).hex()) for key in keys))
        else:
            db.executemany("INSERT INTO preview_revocations VALUES(?)", ((key,) for key in keys))
    if table == "preview_rejections":
        with reviews_cache.reading(queue.repository.path) as (db, head):
            slot = reviews_cache.local(db, head)
            slot.data["rejected"].update(dict.fromkeys(keys, "2026-12-01"))
            slot.save(flush=True)
    return keys


def _p95(samples):
    return round(sorted(samples)[ceil(0.95 * len(samples)) - 1], 2)


@pytest.mark.parametrize("batch", [1, 2, 3, 8, 9])
def test_proof_matches_v1_across_layouts_and_escaped_batch_boundaries(repo, monkeypatch, batch):
    queue = _add(repo)
    monkeypatch.setattr(proof, "_BATCH", batch)
    keys = ["", "\0", "x", "x\0y", "\n\r", '"\\', "中文", "\x7f😀"]
    with store.connection(queue, update=True) as db:
        assert proof._proof(db) == _reference(db)
        db.executemany("INSERT INTO preview_rejections VALUES(?,?)", zip(keys, [None, "", *keys[2:]]))
        db.executemany("INSERT INTO preview_revocations VALUES(?)", ((k,) for k in reversed(keys)))
        db.executemany("INSERT INTO preview_disabled VALUES(?)", ((k,) for k in keys))
        db.execute("INSERT INTO preview_rejection_sync VALUES(1,0)")
        expected = _reference(db)
        assert proof._proof(db) == expected
    for layout in ("STRICT", "STRICT, WITHOUT ROWID"):
        with queue._db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("ALTER TABLE preview_rejections RENAME TO prior")
            db.execute(f"CREATE TABLE preview_rejections(key TEXT PRIMARY KEY, digest TEXT) {layout}")
            db.execute("INSERT INTO preview_rejections SELECT * FROM prior ORDER BY key DESC")
            db.execute("DROP TABLE prior")
        with store.connection(queue) as db:
            assert proof.verify(db, queue.path) == expected


def test_replaced_nonunique_table_cannot_hide_rows_after_batch_boundary(repo, monkeypatch):
    queue = _add(repo)
    monkeypatch.setattr(proof, "_BATCH", 2)
    with store.connection(queue, update=True) as db:
        db.executemany("INSERT INTO preview_rejections VALUES(?,?)", [("a", "1"), ("b", "2")])
    with queue._db() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("DROP TABLE preview_rejections")
        db.execute("CREATE TABLE preview_rejections(key TEXT NOT NULL, digest TEXT) STRICT")
        db.executemany("INSERT INTO preview_rejections VALUES(?,?)", [("a", "1"), ("b", "2"), ("b", "3")])
    with pytest.raises(proof.Unavailable), store.connection(queue):
        pytest.fail("Duplicate keys must not be skipped by an ordered batch")


@pytest.mark.parametrize("table", ["preview_revocations", "preview_rejections"])
@pytest.mark.parametrize("count", [10_000, 30_000])
def test_register_and_read_large_history(repo, table, count):
    queue = _add(repo)
    _allow(queue)
    keys = _history(queue, table, count)
    revision = repo.head().revision
    reader = refs.Renderer()
    candidates = [_candidate(repo)]
    with queue._db() as db:
        assert proof._proof(db) == _reference(db)
    timed = os.getenv("VASTARMORAI_PREVIEW_BENCHMARK") == "1"
    checks, registrations, tiles = [], [], []
    for i in range(20 if timed else 1):
        with queue._db() as db:
            start = time.perf_counter()
            assert proof.verify(db, queue.path)
            checks.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        issued, = refs.register(queue, "instance", "model", revision, candidates)
        registrations.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        result = reader.read(queue, "instance", "model", issued["ref"], "tile", i % 2, 0)
        tiles.append((time.perf_counter() - start) * 1000)
        assert result.startswith(b"\x89PNG")
    if timed:
        print(f"{table} n={count}, {len(checks)} samples, p95 ms, verify {_p95(checks)}, "
              f"register {_p95(registrations)}, tile {_p95(tiles)}")
    # A same-size replacement at the end must invalidate the proof even
    # when both the source image and the existing reference are cached.
    with queue._db() as db:
        db.execute(f"UPDATE {table} SET key=? WHERE key=?", ("f" * 64, max(keys)))
    assert not refs.register(queue, "instance", "model", revision, candidates)
    with pytest.raises(proof.Unavailable):
        reader.read(queue, "instance", "model", issued["ref"], "tile", 0, 0)
    if timed:
        assert _p95(registrations) < 225
        assert _p95(tiles) < 5000


def _withdrawn_profile(repo, seed):
    queue = _add(repo)
    _allow(queue)
    rng = random.Random(seed)
    records = [dict(claim=rng.randbytes(32).hex(), id=rng.randbytes(32).hex(),
                    sha256=rng.randbytes(32).hex(), owner="official:brand_vision",
                    locator="原件", url="https://example.invalid/poster.png", text="合成图表")
               for _ in range(33_000)]
    store.remember_revocations(queue, records)
    with queue._db() as db:
        assert db.execute("SELECT count(*) FROM preview_revocations").fetchone()[0] == 99_000
    revision = repo.revoke_reviews(repo.head().revision, {r["claim"]: r["owner"] for r in records})
    return queue, revision, [_candidate(repo)]


def test_official_withdrawals_and_private_keys_change_without_reopening_older_refs(repo, tmp_path):
    from vastarmorai_service_manager.materials_sync.repository import Repository

    seed = tmp_path / "seed"
    (seed / _KEY).parent.mkdir(parents=True)
    (seed / _KEY).write_text(_DOC, encoding="utf-8")
    other = Repository(tmp_path / "second/materials.sqlite3")
    other.initialize(seed)
    profiles = [_withdrawn_profile(repo, 116833), _withdrawn_profile(other, 164128)]
    store._recent_withdrawals.cache_clear()
    store._decode_keys.cache_clear()
    timed = os.getenv("VASTARMORAI_PREVIEW_BENCHMARK") == "1"
    cold, warm, alternating, tiles = [], [], [], []

    def register(index, times):
        queue, revision, candidate = profiles[index]
        start = time.perf_counter()
        issued, = refs.register(queue, "instance", "model", revision, candidate)
        times.append((time.perf_counter() - start) * 1000)
        return issued

    issued = register(0, cold)
    assert register(1, cold)["ref"] != issued["ref"]
    queue, revision, candidate = profiles[0]
    reader = refs.Renderer()
    misses = store._recent_withdrawals.cache_info().misses
    for i in range(20 if timed else 2):
        assert register(0, warm) == issued
        start = time.perf_counter()
        result = reader.read(queue, "instance", "model", issued["ref"], "tile", i % 2, 0)
        tiles.append((time.perf_counter() - start) * 1000)
        assert result.startswith(b"\x89PNG")
    for i in range(20 if timed else 2):
        register(i % 2, alternating)
    assert store._recent_withdrawals.cache_info().misses == misses
    if timed:
        print(f"33k withdrawn, 99k private keys per profile, cold ms {[round(t, 2) for t in cold]}, "
              f"20 samples p95 ms, warm {_p95(warm)}, alternating {_p95(alternating)}, tile {_p95(tiles)}")

    # A newly withdrawn image is protected before publication changes, even
    # when the previously rendered original is already resident in memory.
    frame, = set(store.view(queue, revision, "model").frames.values())
    current = dict(claim="7" * 64, id="8" * 64, owner="official:brand_vision",
                   locator="原件", url="https://example.invalid/poster.png", text="新增撤销")
    current["sha256"], = frame.assets
    store.remember_revocations(queue, [current])
    assert not refs.register(queue, "instance", "model", revision, candidate)
    with pytest.raises(store.StaleRevision):
        reader.read(queue, "instance", "model", issued["ref"], "tile", 0, 0)
    if timed:
        assert max(_p95(warm), _p95(alternating)) < 225
        assert _p95(tiles) < 5000


def test_warm_withdrawal_keys_do_not_confer_approval_on_a_different_owner(repo):
    queue = _add(repo)
    _allow(queue)
    claim, owner = "4" * 64, 'official:新源"一"'
    marker = store.fingerprint(["withdrawn", claim, owner])
    assert store._seen(claim, owner) == marker
    with store.connection(queue, update=True) as db:
        db.execute("INSERT INTO preview_revocations VALUES(?)", (marker,))
    revision = repo.revoke_reviews(repo.head().revision, {claim: owner})
    candidate = [_candidate(repo)]
    issued, = refs.register(queue, "instance", "model", revision, candidate)
    reader = refs.Renderer()
    assert reader.read(queue, "instance", "model", issued["ref"], "info", 0, 0)["width"]
    revision = repo.revoke_reviews(revision, {claim: owner.replace("一", "二")})
    assert store.view(queue, revision, "model").unknown
    assert not refs.register(queue, "instance", "model", revision, candidate)
    with pytest.raises(store.StaleRevision):
        reader.read(queue, "instance", "model", issued["ref"], "info", 0, 0)


def test_verified_update_with_same_key_count_replaces_only_current_batch(repo, monkeypatch):
    queue = _add(repo)
    monkeypatch.setattr(store, "_KEY_BATCH", 2)
    keys = ["", "a", "b", "c", "d", "e"]
    with store.connection(queue, update=True) as db:
        db.executemany("INSERT INTO preview_revocations VALUES(?)", ((k,) for k in reversed(keys)))
    with store.connection(queue, update=True) as db:
        assert store._holds(db) == frozenset(keys)
        db.execute("UPDATE preview_revocations SET key='f' WHERE key='e'")
    with store.connection(queue) as db:
        assert store._holds(db) == frozenset([*keys[:-1], "f"])
