"""Durable official vetoes also protect matching bytes in independent manual uploads."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
import multiprocessing
import sqlite3
from threading import Barrier
import time
from types import SimpleNamespace

import pytest

from tests.fixtures import website_review as official
from tests.fixtures.manual_inputs import _pdf, _picture
from tests.fixtures.manual_store import _ID, _OTHER, _publish, _request, repo
from tests.fixtures.website_review import site
from tests.fixtures.website_previews import _approve, _piece, _search, _site
from tests.document_inputs import mock_upload
from vastarmorai_mcp_materials import official_previews
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_intake, knowledge_store, preview_continuity, preview_refs as refs, preview_store as store,
    reviews, reviews_cache as cache, veto,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.repository import Repository


@pytest.fixture
def legacy(site):
    repo, pages = site
    pages[official.IMAGE] = data = _picture(width=71)
    assert official._run(repo)["candidate"]
    items = []
    for owner, content in ((_ID, data), (_OTHER, _picture(width=82))):
        item = _request(repo, identifier=owner, data=content)
        item.update(name=owner + ".png", related={})
        item["fragments"][0].update(location="图片 总览", visual=True, pending=[])
        items.append(item)
    _publish(repo, *items)
    image = reviews.next_image(repo, repo.vision_model)
    assert image["data"] == data
    reviews.submit_image(repo, image, repo.vision_model, official.TRANSCRIPT)
    with cache.reading(repo.path) as (db, head):
        slot = cache.local(db, head)
        # A genuine 0.19.2 cache predates the marker on rebuilt OCR caches.
        slot.data.pop("generated", None)
        slot.save(flush=True)
        row, = cache.collect(db, head, slot, repo.vision_model).items.values()
    queue = Intake(repo)
    revision = repo.head().revision
    with queue._db() as db:
        assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name LIKE 'preview_%'").fetchone()
    return SimpleNamespace(repo=repo, queue=queue, revision=revision, path=slot.path, row=row, pages=pages)


@pytest.fixture
def copies(legacy):
    queue, revision = legacy.queue, legacy.revision
    state = store.view(queue, revision, "model")
    assert not state.snapshot.official and all(not frame.official for frame in state.frames.values())
    selected = store.targets(queue, revision, "model")
    assert len(selected) == 2
    for target in selected:
        store.save_review(queue, revision, "model", target, 1, "allowed")
    candidates = [dict(owner=owner, index=0, kind="image",
                       proof={"stamp": state.snapshot.knowledge[owner]["stamp"], "fact": 0})
                  for owner in (_ID, _OTHER)]
    twin, other = refs.register(queue, "A", "model", revision, candidates)
    reader = refs.Renderer()
    assert reader.read(queue, "A", "model", twin["ref"], "info", 0, 0)["width"] == 71
    return SimpleNamespace(**vars(legacy), candidates=candidates, twin=twin, other=other, reader=reader)


def _check(copies, intake):
    state = store.view(intake, copies.revision, "model")
    assert state.rejected is None and copies.row["sha256"] in state.banned
    assert refs.register(intake, "A", "model", copies.revision, copies.candidates) == [copies.other]
    with pytest.raises(catalog.StaleRevision):
        copies.reader.read(intake, "A", "model", copies.twin["ref"], "preview", 0, 0)
    assert copies.reader.read(intake, "A", "model", copies.other["ref"], "info", 0, 0)["width"] == 82


@pytest.mark.parametrize("damage", ["deleted", "corrupt"])
def test_reject_survives_cache_loss_without_official_copy_and_after_restart(copies, damage):
    request = official._request(copies.repo, "reject", copies.row["id"])
    # The review transaction takes an independent Intake. Neither lock of
    # the active worker is needed to record the rejection and flush the cache.
    with ThreadPoolExecutor(max_workers=1) as pool:
        with copies.queue._lock, copies.queue.preview_lock:
            assert pool.submit(official._publish, copies.repo, request).result(timeout=3) is None
    good = copies.path.read_bytes()
    with pytest.raises(catalog.StaleRevision):
        store.view(copies.queue, copies.revision, "model")
    with pytest.raises(catalog.StaleRevision):
        copies.reader.read(copies.queue, "A", "model", copies.other["ref"], "info", 0, 0)
    copies.revision = copies.repo.head().revision
    copies.other, = refs.register(copies.queue, "A", "model", copies.revision, copies.candidates)
    assert copies.row["sha256"] in store.view(copies.queue, copies.revision, "model").rejected
    if damage == "deleted":
        copies.path.unlink()
    else:
        copies.path.write_bytes(b"{")
    _check(copies, copies.queue)
    with cache.lock:
        cache._profiles.pop(copies.path, None)
    reopened = Repository(copies.repo.path)
    reopened.initialize(copies.repo.path.parent / "no-seed")
    _check(copies, Intake(reopened))
    copies.path.write_bytes(good)
    assert copies.row["sha256"] in store.view(copies.queue, copies.revision, "model").rejected
    assert refs.register(copies.queue, "A", "model", copies.revision, copies.candidates) == [copies.other]


@pytest.mark.parametrize("reason", ["interrupted", "disabled"])
def test_new_veto_invalidates_cached_view_while_official_cache_remains_corrupt(copies, reason):
    copies.path.write_bytes(b"{")
    before = store.view(copies.queue, copies.revision, "model")
    assert before.rejected is None and copies.row["sha256"] not in before.banned
    separate = Intake(copies.repo)
    if reason == "interrupted":
        store.remember_rejections(separate, [copies.row])
    else:
        with store.connection(separate, update=True) as db:
            db.execute("INSERT INTO preview_disabled VALUES(?)", (copies.row["sha256"],))
    _check(copies, copies.queue)
    _check(copies, Intake(copies.repo))


def test_unresolved_legacy_key_closes_images_until_digest_is_known(copies):
    with cache.reading(copies.repo.path) as (db, head):
        slot = cache.local(db, head)
        slot.data["rejected"][copies.row["id"]] = "2026-12-01"
        slot.save(flush=True)
        complete = copies.path.read_bytes()
        slot.data["images"].clear()
        slot.queue = None
        slot.save(flush=True)
    state = store.view(copies.queue, copies.revision, "model")
    assert state.rejected is None and state.unknown
    assert not refs.register(copies.queue, "A", "model", copies.revision, copies.candidates)
    copies.path.unlink()
    assert not refs.register(Intake(copies.repo), "A", "model", copies.revision, copies.candidates)
    copies.path.write_bytes(complete)
    repaired = store.view(copies.queue, copies.revision, "model")
    assert not repaired.unknown and copies.row["sha256"] in repaired.rejected
    assert refs.register(copies.queue, "A", "model", copies.revision, copies.candidates) == [copies.other]


def test_first_upgrade_cannot_assume_empty_history_when_legacy_cache_is_corrupt(legacy):
    with cache.reading(legacy.repo.path) as (db, head):
        slot = cache.local(db, head)
        slot.data["rejected"][legacy.row["claim"]] = "2026-12-01"
        slot.save(flush=True)
    valid = legacy.path.read_bytes()
    legacy.path.write_bytes(b"{")
    state = store.view(legacy.queue, legacy.revision, "model")
    assert state.unknown and state.rejected is None and not state.banned
    assert not store.targets(legacy.queue, legacy.revision, "model")
    with store.connection(legacy.queue) as db:
        assert not db.execute("SELECT 1 FROM preview_rejections").fetchone()
    legacy.path.unlink()
    restarted = Intake(legacy.repo)
    assert not store.targets(restarted, legacy.revision, "model")
    legacy.path.write_bytes(valid)
    other, = store.targets(restarted, legacy.revision, "model")
    assert other["owner"] == _OTHER
    assert legacy.row["sha256"] in store.view(restarted, legacy.revision, "model").rejected
    legacy.path.write_bytes(b"{")
    assert store.targets(Intake(legacy.repo), legacy.revision, "model") == [other]


@pytest.mark.parametrize("writer", ["ocr", "table", "reject"])
def test_regenerated_cache_cannot_certify_lost_history(legacy, writer):
    repo, rev = legacy.repo, legacy.revision
    with cache.reading(repo.path) as (db, head):
        slot = cache.local(db, head)
        slot.data["rejected"][legacy.row["claim"]] = "2026-12-01"
        slot.save(flush=True)
    old = legacy.path.read_bytes()
    legacy.path.write_bytes(b"{")
    assert store.view(legacy.queue, rev, "model").unknown
    legacy.path.unlink()
    # Rebuild without an intervening preview request. Even a new, valid
    # refusal cannot establish whether there were other historical ones.
    if writer == "table":
        cache.prepare_tables(repo.path, [dict(legacy.row, input="new")], {})
        reviews.flush(repo)
    else:
        image = reviews.next_image(repo, repo.vision_model)
        reviews.submit_image(repo, image, repo.vision_model, "新识别的公开文字")
        if writer == "reject":
            pending, = reviews.listing(repo)["items"]
            official._publish(repo, official._request(repo, "reject", pending["id"]))
            rev = repo.head().revision
    assert legacy.path.exists()
    with cache.lock:
        cache._profiles.pop(legacy.path, None)
    with cache.reading(repo.path) as (db, head):
        regenerated = cache.local(db, head).data
        assert regenerated["generated"] and regenerated[{"ocr": "images", "table": "tables",
                                                        "reject": "rejected"}[writer]]
    for intake in (legacy.queue, Intake(repo)):
        assert store.view(intake, rev, "model").unknown
        assert not store.targets(intake, rev, "model")
    legacy.path.write_bytes(old)
    recovered = store.view(Intake(repo), rev, "model")
    assert not recovered.unknown and legacy.row["sha256"] in recovered.banned
    assert [target["owner"] for target in store.targets(Intake(repo), rev, "model")] == [_OTHER]


def _closed(copies):
    for intake in (copies.queue, Intake(copies.repo)):
        state = store.view(intake, copies.revision, "model")
        assert state.unknown and state.rejected is None
        assert all(frame.key in state.blocked for frame in state.frames.values())
        assert not store.targets(intake, copies.revision, "new model")
        assert not refs.register(intake, "A", "model", copies.revision, copies.candidates)
        with pytest.raises(catalog.StaleRevision):
            copies.reader.read(intake, "A", "model", copies.twin["ref"], "info", 0, 0)
        with pytest.raises(preview_continuity.Unavailable):
            store.remember_rejections(intake, [copies.row])
    assert not knowledge_intake.owned_files(copies.repo.path)


@pytest.mark.parametrize("loss", ["queue", "backup", "proof", "corrupt", "unbound", "tamper",
                                  "preview_revocations", "preview_disabled", "preview_rejections",
                                  "preview_rejection_sync", "preview_reviews", "preview_refs"])
def test_private_history_loss_cannot_reopen_identical_bytes(copies, loss, tmp_path):
    db = copies.queue.path
    marker = preview_continuity.path(db)
    before = db.read_bytes()
    old = marker.read_bytes()
    store.remember_revocations(Intake(copies.repo), [copies.row])
    saved, current = db.read_bytes(), marker.read_bytes()
    assert old != current and copies.row["sha256"].encode() not in current
    assert refs.register(copies.queue, "A", "model", copies.revision, copies.candidates) == [copies.other]
    if loss == "queue":
        db.rename(tmp_path / "original")
        # Even if a normal upload has already recreated the queue, it is
        # not evidence of a fresh 0.19.2 installation.
        with Intake(copies.repo)._db() as fresh:
            assert not fresh.execute("SELECT 1 FROM sqlite_schema WHERE name LIKE 'preview_%'").fetchone()
    elif loss == "backup":
        db.write_bytes(before)
    elif loss == "proof":
        marker.unlink()
    elif loss == "corrupt":
        marker.write_bytes(b"{")
    elif loss == "unbound":
        marker.write_bytes(old)
    elif loss == "tamper":
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("DELETE FROM preview_revocations")
    else:
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute(f"DROP TABLE {loss}")
    _closed(copies)
    if loss == "queue":
        (tmp_path / "original").replace(db)
    else:
        db.write_bytes(saved)
    if loss == "proof":
        marker.touch(mode=0o600)
    marker.write_bytes(current)
    assert knowledge_intake.owned_files(copies.repo.path) == {db, marker}
    assert refs.register(Intake(copies.repo), "A", "model", copies.revision, copies.candidates) == [copies.other]


def test_restoring_older_private_database_cannot_undo_admin_opt_out(repo):
    _site(repo)
    _approve(repo)
    queue, revision = Intake(repo), repo.head().revision
    target, = store.targets(queue, revision, "model")
    store.save_review(queue, revision, "model", target, 1, "allowed")
    prior = queue.path.read_bytes()
    item, = store.official_images(queue, revision)
    store.disable_official(queue, revision, item["key"])
    with pytest.raises(catalog.StaleRevision):
        store.official_images(queue, revision)
    revision = repo.head().revision
    assert store.official_images(queue, revision)[0]["blocked"]
    current = queue.path.read_bytes()
    queue.path.write_bytes(prior)
    assert store.view(Intake(repo), revision, "model").unknown
    assert not refs.register(queue, "A", "model", revision, _search(repo)[0])
    queue.path.write_bytes(current)
    assert store.official_images(Intake(repo), revision)[0]["blocked"]


@pytest.mark.parametrize("slow", [False, True])
def test_independent_intakes_serialize_vetoes_and_initial_proof(legacy, monkeypatch, slow):
    if slow:
        # Each proof is durable in under the busy budget, but two in succession
        # take longer than the time allowed for one external SQLite writer.
        write_json = preview_continuity.state.write_json
        marker = preview_continuity.path(legacy.queue.path)

        def delayed(path, value):
            if path == marker:
                time.sleep(.09)
            write_json(path, value)

        monkeypatch.setattr(preview_continuity.state, "write_json", delayed)
    start = Barrier(3, timeout=3)

    def write(index):
        intake = Intake(legacy.repo)
        row = dict(legacy.row, id=str(index) * 64, sha256=str(index + 1) * 64)
        start.wait()
        store.remember_revocations(intake, [row])
        return row["sha256"]

    with ThreadPoolExecutor(max_workers=3) as pool:
        digests = list(pool.map(write, range(3)))
    state = store.view(Intake(legacy.repo), legacy.revision, "model")
    assert not state.unknown and all(knowledge_store.preview_blocked(state.holds, d, "") for d in digests)
    assert knowledge_intake.owned_files(legacy.repo.path) == {
        legacy.queue.path, preview_continuity.path(legacy.queue.path)}


def test_local_wait_is_bounded_and_does_not_block_another_queue(legacy, repo, monkeypatch):
    waiting = Intake(legacy.repo)
    others = [Intake(repo) for _ in range(3)]
    assert not others[0].path.exists()
    start = Barrier(3, timeout=3)

    def reject(intake):
        start.wait()
        store.remember_rejections(intake, [legacy.row])

    with ThreadPoolExecutor(max_workers=4) as pool:
        with store._veto_writer(legacy.queue), monkeypatch.context() as patch:
            patch.setattr(waiting, "_db", lambda **_: pytest.fail("already held by a local veto writer"))
            blocked = pool.submit(store.remember_rejections, waiting, [legacy.row])
            # Three first writes of the same denial in an unrelated, new file.
            list(pool.map(reject, others, timeout=4))
            with pytest.raises(ValueError, match="导入队列繁忙"):
                blocked.result(timeout=3)
    store.remember_rejections(waiting, [legacy.row])
    expected = {key: legacy.row["sha256"] for key in {legacy.row["id"], *cache.veto_claims(legacy.row)}}
    for library in (repo, legacy.repo):
        with store.reader(Intake(library)) as db:
            assert dict(db.execute("SELECT key,digest FROM preview_rejections")) == expected


def _hold_first_veto(path, row, ready, release):
    intake = Intake(Repository(path))
    with store._veto_writer(intake):
        ready.set()
        assert release.wait(20)
    store.remember_revocations(intake, [row])


def test_separate_process_retains_short_busy_budget_and_committed_proof(legacy, monkeypatch):
    context = multiprocessing.get_context("spawn")
    ready, release = context.Event(), context.Event()
    child = context.Process(target=_hold_first_veto, args=(legacy.repo.path, legacy.row, ready, release))
    connect, timeouts = legacy.queue._db, []

    def measured(*, timeout):
        timeouts.append(timeout)
        return connect(timeout=timeout)

    monkeypatch.setattr(legacy.queue, "_db", measured)
    child.start()
    try:
        assert ready.wait(20)
        before = time.monotonic()
        with pytest.raises(ValueError, match="导入队列繁忙"):
            store.remember_rejections(legacy.queue, [legacy.row])
        assert time.monotonic() - before < 1.5
        assert timeouts == [.15]
    finally:
        release.set()
        child.join(10)
        if child.is_alive():
            child.terminate()
            child.join(5)
    assert child.exitcode == 0
    with store.reader(Intake(legacy.repo)) as db:
        assert not db.execute("SELECT 1 FROM preview_rejections").fetchone()
    store.remember_rejections(legacy.queue, [legacy.row])
    with store.reader(Intake(legacy.repo)) as db:
        assert store._holds(db) == store._revocation_keys([legacy.row])
        assert dict(db.execute("SELECT key,digest FROM preview_rejections"))[legacy.row["id"]] == legacy.row["sha256"]


def test_first_veto_database_error_propagates_and_releases_writer(legacy, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(store, "_initialize", lambda db: db.execute("SELECT * FROM missing_table"))
        with pytest.raises(sqlite3.OperationalError) as error:
            store.remember_rejections(legacy.queue, [legacy.row])
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_ERROR
    _pre_upgrade(legacy.queue)
    store.remember_rejections(Intake(legacy.repo), [legacy.row])
    with store.reader(legacy.queue) as db:
        assert dict(db.execute("SELECT key,digest FROM preview_rejections"))[legacy.row["id"]] == legacy.row["sha256"]


def test_proof_failure_does_not_publish_a_rejection_or_overwrite_an_unrelated_file(copies, monkeypatch):
    marker = preview_continuity.path(copies.queue.path)
    proof = marker.read_bytes()
    previous = copies.path.read_bytes()
    request = official._request(copies.repo, "reject", copies.row["id"])

    def fail(path, value):
        assert path == marker
        raise OSError("synthetic write failure")

    with monkeypatch.context() as patch:
        patch.setattr(preview_continuity.state, "write_json", fail)
        with pytest.raises(OSError, match="synthetic"):
            reviews.apply(copies.repo, **request)
    assert marker.read_bytes() == proof and copies.path.read_bytes() == previous
    assert reviews.listing(copies.repo)["items"][0]["status"] == "pending"
    marker.write_bytes(b"{}")
    with pytest.raises(preview_continuity.Unavailable):
        reviews.apply(copies.repo, **request)
    assert marker.read_bytes() == b"{}" and copies.path.read_bytes() == previous
    marker.write_bytes(proof)
    assert reviews.apply(copies.repo, **request)["counts"]["records"] == 1


@pytest.mark.parametrize("mode", ["IMMEDIATE", "EXCLUSIVE", "DEFERRED"])
@pytest.mark.parametrize("initialized", [False, True])
def test_rejection_has_short_lock_budget_even_before_private_schema_creation(legacy, mode, initialized):
    if initialized:
        store.view(legacy.queue, legacy.revision, "model")
    request = official._request(legacy.repo, "reject", legacy.row["id"])
    prior = legacy.path.read_bytes()
    with closing(sqlite3.connect(legacy.queue.path)) as blocker:
        blocker.execute(f"BEGIN {mode}")
        # A deferred reader allows the writes but prevents the final commit.
        blocker.execute("SELECT * FROM owner").fetchall()
        before = time.monotonic()
        with pytest.raises(ValueError, match="导入队列繁忙"):
            reviews.apply(legacy.repo, **request)
        assert time.monotonic() - before < 1.5
        assert legacy.path.read_bytes() == prior
        assert reviews.listing(legacy.repo)["items"][0]["status"] == "pending"
    with legacy.queue._db() as db:
        if initialized:
            assert not db.execute("SELECT 1 FROM preview_rejections").fetchone()
        else:
            assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name LIKE 'preview_%'").fetchone()
    assert reviews.apply(legacy.repo, **request)["counts"]["records"] == 1
    assert reviews.listing(legacy.repo)["items"][0]["status"] == "rejected"


def test_revoked_original_stays_blocked_after_website_replaces_its_copy(copies):
    repo = copies.repo
    assert copies.row["method"] == "vision"
    assert official._legacy_publish(repo, official._request(repo, "approve", copies.row["id"]))
    assert official._publish(repo, official._request(repo, "revoke", copies.row["id"]))
    copies.pages[official.IMAGE] = _picture(width=93)
    assert official._run(repo)["candidate"]
    revision = repo.head().revision
    fresh = Intake(repo)
    state = store.view(fresh, revision, "model")
    assert not state.snapshot.official and copies.row["sha256"] not in state.banned
    assert knowledge_store.preview_blocked(state.holds, copies.row["sha256"], "图片 总览")
    remaining, = refs.register(fresh, "A", "model", revision, copies.candidates)
    assert remaining["ref"] != copies.other["ref"]
    assert remaining == dict(copies.other, ref=remaining["ref"])
    with pytest.raises(catalog.StaleRevision):
        refs.Renderer().read(fresh, "A", "model", copies.other["ref"], "info", 0, 0)


@pytest.mark.parametrize("suffix,label,member,scope,other", [
    ("pdf", "PDF 第 2 页 第 3 段", "", "PDF 第 2 页", "PDF 第 1 页"),
    ("gif", "图片 第 2 帧 总览", "", "图片 第 2 帧 总览", "图片 第 1 帧 总览"),
    ("zip", "图片 总览", "part/a.png", "part/a.png图片 总览", "part/b.png图片 总览"),
])
def test_private_revocation_preserves_physical_scope(copies, suffix, label, member, scope, other):
    row = dict(copies.row, url=f"https://example.invalid/chart.{suffix}", locator=label, member=member)
    store.remember_revocations(Intake(copies.repo), [row])
    state = store.view(copies.queue, copies.revision, "model")
    assert knowledge_store.preview_blocked(state.holds, row["sha256"], scope)
    assert not knowledge_store.preview_blocked(state.holds, row["sha256"], other)
    assert knowledge_store.preview_blocked(state.holds, row["sha256"], "")
    assert not knowledge_store.preview_blocked(state.holds, "f" * 64, scope)


def _pre_upgrade(queue):
    with queue._db() as db:
        assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name LIKE 'preview_%'").fetchone()
    assert not preview_continuity.path(queue.path).exists()


@pytest.mark.parametrize("legacy", [False, True])
def test_active_pdf_revocation_only_blocks_the_verified_page(repo, legacy, monkeypatch):
    _site(repo, url=official.IMAGE.replace(".png", ".pdf"), name="poster.pdf", location="PDF 第 1 页", data=_pdf())
    copy = repo.sources()[official.KEY]["understanding"]
    first, = copy["fragments"]
    copy["fragments"].append(_piece(copy, first, "南部站点流量测试为 38 L/min", location="PDF 第 2 页"))
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}, understandings={official.KEY: copy}), parent)
    approved = _approve(repo)
    second, = [row for row in approved if row["locator"] == "PDF 第 2 页"]
    with monkeypatch.context() as patch:
        if legacy:
            # 0.19.2 recorded the claim in maintenance and the revoked row in
            # the published copy, without creating a preview database or proof.
            patch.setattr(store, "remember_revocations", lambda *_: None)
        official._publish(repo, official._request(repo, "revoke", second["id"]))
    queue = Intake(repo)
    if legacy:
        _pre_upgrade(queue)
    state = store.view(queue, repo.head().revision, "model")
    assert not state.unknown
    assert knowledge_store.preview_blocked(state.holds, second["sha256"], "PDF 第 2 页")
    assert not knowledge_store.preview_blocked(state.holds, second["sha256"], "PDF 第 1 页")
    assert state.frames[official.KEY, 1].key in state.blocked
    assert state.frames[official.KEY, 0].key not in state.blocked
    hit, = _search(repo)[0]
    assert hit["index"] == 0
    assert not _search(repo, "南部站点流量测试")[0]
    damaged = replace(state.snapshot, official=deepcopy(state.snapshot.official))
    parts = damaged.official[official.KEY]["fragments"]
    parts.append(parts[1].copy())
    assert (official.KEY, 0) in official_previews.blocked(damaged, set())


def _prune(repo):
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}), parent, max_versions=1)
    assert repo.confirmed_versions() == (repo.head().active,)


def _old_withdrawal(legacy, *, owner=None):
    repo, row = legacy.repo, legacy.row
    before = repo.head().active
    assert row["method"] == "vision"
    confirmed = official._legacy_publish(repo, official._request(repo, "approve", row["id"]))
    # This is the durable 0.19.2 withdrawal step, before the cleaned
    # replacement can be staged. It restricts the edition containing the claim.
    repo.revoke_reviews(repo.head().revision, {row["claim"]: owner or row["owner"]})
    assert official.KEY in repo.snapshot(confirmed).restrictions
    with cache.reading(repo.path) as (db, head):
        slot = cache.local(db, head)
        slot.data["images"].clear()
        slot.queue = None
        slot.save(flush=True)
    _pre_upgrade(legacy.queue)
    return before


@pytest.mark.parametrize("mode", ["restricted", "replacement", "rollback"])
def test_upgrade_recovers_all_confirmed_editions_before_history_is_pruned(legacy, mode, monkeypatch):
    repo = legacy.repo
    before = _old_withdrawal(legacy)
    if mode == "replacement":
        legacy.pages[official.IMAGE] = _picture(width=93)
        assert official._run(repo)["candidate"]
        assert repo.assets()[official.IMAGE]["sha256"] != legacy.row["sha256"]
    elif mode == "rollback":
        repo.rollback(before)
    if mode != "restricted":
        assert not repo.sources()[official.KEY].get("reviewedFacts")
    rev = repo.head().revision
    state = store.view(legacy.queue, rev, "model")
    assert not state.unknown
    # A legacy whole-image OCR locator does not prove a specific frame.
    assert knowledge_store.preview_blocked(state.holds, legacy.row["sha256"], "图片 第 2 帧 总览")
    assert [target["owner"] for target in store.targets(legacy.queue, rev, "model")] == [_OTHER]
    monkeypatch.setattr(cache, "revocation_origins", lambda *_: pytest.fail("already migrated"))
    if mode == "restricted":
        repo.rollback(before)
    _prune(repo)
    opened = Repository(repo.path)
    opened.initialize(repo.path.parent / "no-seed")
    fresh = Intake(opened)
    rev = opened.head().revision
    other, = store.targets(fresh, rev, "model")
    assert other["owner"] == _OTHER
    store.save_review(fresh, rev, "model", other, 1, "allowed")
    state = store.view(fresh, rev, "model")
    assert not state.unknown and state.frames[_ID, 0].key in state.blocked
    assert state.frames[_OTHER, 0].key not in state.blocked


@pytest.mark.parametrize("loss", ["pruned", "wrong-owner"])
def test_missing_legacy_digest_or_owner_mismatch_closes_images_without_repeated_scans(legacy, loss, monkeypatch):
    repo = legacy.repo
    before = _old_withdrawal(legacy, owner="different" if loss == "wrong-owner" else None)
    repo.rollback(before)
    if loss == "pruned":
        _prune(repo)
    rev = repo.head().revision
    state = store.view(legacy.queue, rev, "model")
    assert state.unknown and all(frame.key in state.blocked for frame in state.frames.values())
    monkeypatch.setattr(cache, "revocation_origins", lambda *_: pytest.fail("duplicate history scan"))
    assert not store.targets(legacy.queue, rev, "model")
    assert not store.targets(Intake(repo), rev, "other model")


def test_new_withdrawal_tracks_flattened_compatibility_claim_even_after_pruning(repo, monkeypatch):
    url = official.IMAGE.replace(".png", ".pdf")
    _site(repo, "ORIOLE · QUIET · 排量: +18.60 L/min", url=url, name="a.pdf", location="PDF 第 1 页", data=_pdf())
    copy = repo.sources()[official.KEY]["understanding"]
    first, = copy["fragments"]
    copy["fragments"].append(_piece(copy, first, "北部站点流量测试图", location="PDF 第 2 页"))
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}, understandings={official.KEY: copy}), parent)
    revoked, = [r for r in _approve(repo) if r["locator"] == "PDF 第 1 页"]
    official._publish(repo, official._request(repo, "revoke", revoked["id"]))
    assert len(repo.maintenance("revokedReviews")) == 2
    copy = repo.sources()[official.KEY]["understanding"]
    copy["fragments"][0] = _piece(copy, first)
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}, understandings={official.KEY: copy}), parent, max_versions=1)
    surviving, = repo.sources()[official.KEY]["reviewedFacts"]
    assert surviving["id"] != revoked["id"] and surviving["locator"] == "PDF 第 2 页"
    monkeypatch.setattr(cache, "revocation_origins", lambda *_: pytest.fail("already recorded at withdrawal"))
    state = store.view(Intake(repo), repo.head().revision, "model")
    assert not state.unknown and state.frames[official.KEY, 0].key in state.blocked
    assert state.frames[official.KEY, 1].key not in state.blocked


def _legacy_pdf_revoke(repo, row, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(store, "remember_revocations", lambda *_: None)
        # The legacy library had no scoped portable revocation records either.
        patch.setattr(veto, "record_official", lambda repo, rev, rows, **kw: repo.revoke_reviews(
            rev, {key: r["owner"] for r in rows for key in cache.veto_claims(r)}))
        report = reviews.apply(repo, **official._request(repo, "revoke", row["id"]))
    repo.activate(report["candidate"], repo.head().active, max_versions=5)
    assert any(r["id"] == row["id"] and r["status"] == "revoked"
               for r in repo.sources()[official.KEY]["reviewedFacts"])
    _pre_upgrade(Intake(repo))


@pytest.mark.parametrize("legacy", [False, True])
def test_each_historical_location_of_the_same_claim_is_covered(repo, legacy, monkeypatch):
    url = official.IMAGE.replace(".png", ".pdf")
    _site(repo, url=url, name="poster.pdf", location="PDF 第 1 页", data=_pdf())
    first, = _approve(repo)
    first_version = repo.head().active
    official._copy(repo, first["text"], url=url, name="poster.pdf", location="PDF 第 2 页")
    second, = _approve(repo)
    assert first["claim"] == second["claim"] and first["id"] != second["id"]
    assert first_version in repo.confirmed_versions()
    if legacy:
        _legacy_pdf_revoke(repo, second, monkeypatch)
    else:
        official._publish(repo, official._request(repo, "revoke", second["id"]))
    state = store.view(Intake(repo), repo.head().revision, "model")
    assert not state.unknown
    assert all(knowledge_store.preview_blocked(state.holds, first["sha256"], f"PDF 第 {n} 页") for n in (1, 2))
    assert not knowledge_store.preview_blocked(state.holds, first["sha256"], "PDF 第 3 页")


def _recrawl_pdf(repo, url, *, invalid_date=None):
    path = official.KEY
    prior = repo.sources()[path]
    source = {k: v for k, v in prior.items() if k not in ("reviewedFacts", "understanding")}
    doc = reviews.parse_document(path, repo.snapshot().documents[path])
    base = reviews._base(doc, source, prior["reviewedFacts"])
    result = reviews.merge(repo, path, base, prior, source, {url: repo.assets()[url]})
    if invalid_date is not None:
        source["reviewedFacts"][0]["revokedAt"] = invalid_date
    parent = repo.head().active
    repo.activate(repo.stage(parent, {path: result.raw}, sources={path: source}), parent, max_versions=1)
    return repo.sources()[path]["reviewedFacts"]


def test_recrawling_the_original_withdrawal_preserves_its_exact_proof(repo, monkeypatch):
    url = official.IMAGE.replace(".png", ".pdf")
    _site(repo, url=url, name="poster.pdf", location="PDF 第 2 页", data=_pdf())
    row, = _approve(repo)
    _legacy_pdf_revoke(repo, row, monkeypatch)
    original, = repo.sources()[official.KEY]["reviewedFacts"]
    assert original["revokedAt"]
    for _ in range(2):
        copied, = _recrawl_pdf(repo, url)
        assert copied == original
    _pre_upgrade(Intake(repo))
    state = store.view(Intake(repo), repo.head().revision, "model")
    assert not state.unknown and knowledge_store.preview_blocked(state.holds, row["sha256"], "PDF 第 2 页")
    assert not knowledge_store.preview_blocked(state.holds, row["sha256"], "PDF 第 1 页")


@pytest.mark.parametrize("mode", ["approved", "recrawl", "bad-date", "before-approval"])
def test_legacy_partial_prune_cannot_substitute_an_approval_on_another_page(repo, monkeypatch, mode):
    url = official.IMAGE.replace(".png", ".pdf")
    data = _pdf()
    _site(repo, url=url, name="poster.pdf", location="PDF 第 1 页", data=data)
    copies = []
    for owner, content in ((_ID, data), (_OTHER, data.replace(b"Hello", b"Other"))):
        item = _request(repo, identifier=owner, data=content)
        item.update(mock_upload(owner + ".pdf", content))
        item["fragments"][0].update(location="PDF 第 2 页", visual=True, pending=[])
        copies.append(item)
    # Identical page-two pixels belong to two different original files.
    assert copies[0]["digest"] != copies[1]["digest"]
    assert copies[0]["frameSet"]["frames"][1] == copies[1]["frameSet"]["frames"][1]
    _publish(repo, *copies)
    first, = _approve(repo)
    first_version = repo.head().active
    official._copy(repo, first["text"], url=url, name="poster.pdf", location="PDF 第 2 页")
    second, = _approve(repo)
    assert first["claim"] == second["claim"] and first["id"] != second["id"]
    _legacy_pdf_revoke(repo, second, monkeypatch)

    # The original withdrawal was on page two. Recrawling page one's approval
    # projects that status onto a different proof, without recording a new decision.
    repo.rollback(first_version)
    if mode == "approved":
        repo.activate(repo.stage(first_version, {official.KEY: None}), first_version, max_versions=2)
        assert set(repo.confirmed_versions()) == {first_version, repo.head().active}
        remaining, = repo.sources(first_version)[official.KEY]["reviewedFacts"]
        assert remaining["status"] == "approved" and official.KEY not in repo.sources()
    else:
        invalid = {"bad-date": "2026-02-30", "before-approval": "2000-01-01"}.get(mode)
        remaining, = _recrawl_pdf(repo, url, invalid_date=invalid)
        assert repo.confirmed_versions() == (repo.head().active,)
        assert remaining["status"] == "revoked" and remaining.get("revokedAt") == invalid
    assert remaining["id"] == first["id"] and remaining["locator"] == "PDF 第 1 页"
    assert repo.maintenance("revokedReviews") == {first["claim"]: first["owner"]}
    intake = Intake(repo)
    _pre_upgrade(intake)
    state = store.view(intake, repo.head().revision, "model")
    assert not state.unknown and state.frames[_ID, 0].key in state.blocked
    assert knowledge_store.preview_hold(first["sha256"], "") in state.holds
    assert [t["owner"] for t in store.targets(intake, repo.head().revision, "model")] == [_OTHER]

    _prune(repo)
    opened = Repository(repo.path)
    opened.initialize(repo.path.parent / "no-seed")
    fresh = Intake(opened)
    revision = opened.head().revision
    state = store.view(fresh, revision, "model")
    assert not state.unknown and state.frames[_ID, 0].key in state.blocked
    other, = store.targets(fresh, revision, "model")
    assert other["owner"] == _OTHER
    store.save_review(fresh, revision, "model", other, 1, "allowed")
    candidates = [dict(owner=owner, index=0, kind="pdf",
                       proof={"stamp": state.snapshot.knowledge[owner]["stamp"], "fact": 0})
                  for owner in (_ID, _OTHER)]
    issued, = refs.register(fresh, "A", "model", revision, candidates)
    assert issued["frame"] == state.frames[_OTHER, 0].key
    assert refs.Renderer().read(fresh, "A", "model", issued["ref"], "info", 0, 0)["page"] == 2
