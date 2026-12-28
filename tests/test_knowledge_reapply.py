"""Reapply manual vetoes to sealed editions without asking the model for another reading."""

import sqlite3

import pytest

from tests.evidence_fixtures import witnessed
from tests.portable_materials import localize
from tests.test_knowledge_batch import cancel, restart
from tests.test_knowledge_files import _picture
from tests.test_knowledge_readings import _reading
from tests.test_knowledge_store import _ID, _PATH, _publish, _request, repo
from tests.test_knowledge_transfer import _migrate
from tests.test_knowledge_worker import service
from tests.test_review_overlap import _FULL, _SHORT, _visible, visual_fact
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import (
    backup, knowledge_store as store, knowledge_transfer, knowledge_undo, knowledge_worker, review_overlap,
)
from vastarmorai_service_manager.materials_sync.publisher import Publisher


FULL = visual_fact(_FULL)
SHORT = visual_fact(_SHORT)
FAST = visual_fact(_reading(condition="FAST"))
UNIT = visual_fact(_reading(condition="", unit="L/h"))


def _pair(repo, action="revoke", *, reverse=False, human=False):
    request = _request(repo, dataset="one", data=_picture())
    automatic = [FAST, UNIT] if human else [SHORT, FAST, UNIT]
    pending = [SHORT] if human else []
    if action == "revoke":
        automatic.insert(0, FULL)
    elif action == "reject":
        pending.append(FULL)
    if reverse:
        automatic.reverse()
    part = dict(location="图片 总览", visual=True, text="", summary="工况", safety="allowed",
                facts=list(automatic), approved=list(automatic), automatic=automatic, pending=pending)
    request.update(name="同帧.png", related={}, fragments=[part], hasVisual=True)
    if request["expected"]:
        del request["data"], request["related"]
    _publish(repo, witnessed(request) if human else request)
    return store.entry(repo, _ID)


def _review(repo, action, fact):
    item = store.entry(repo, _ID)
    field = "approved" if action == "revoke" else "pending"
    part = item["fragments"][0]
    assert fact in part[field]
    index = part["candidates"].index(fact)
    knowledge_worker.review(item, dict(action=action, fragment=0, kind="fact", fact=index))
    return dict(item, expected=item["digest"], expectedStamp=item["stamp"], baseRevision=repo.head().revision)


async def _assert_veto(repo, *, human=False, portable=False):
    part, = store.entry(repo, _ID)["fragments"]
    if portable:
        assert FULL not in str(part) and part["frameBlocked"]
        assert human or SHORT not in str(part)
    else:
        assert part["rejected"] == [FULL]
    assert set(part["automatic"]) == {FAST, UNIT}
    assert set(part["facts"]) == set(part["approved"]) == ({FAST, UNIT, SHORT} if human else {FAST, UNIT})
    assert part["pending"] == ([] if human or portable else [SHORT])
    assert part.get("deferred", {}) == ({} if human or portable else {SHORT: review_overlap.REASON})
    assert not await _visible(repo, "manual", FULL)
    assert await _visible(repo, "manual", SHORT) == human
    assert await _visible(repo, "manual", FAST)


def _preload_failure(repo, monkeypatch, stage):
    publisher = Publisher(repo, lambda payload: None)
    calls = []

    def wait(targets, head, cancelled, *, final):
        calls.append(final)
        if final == (stage == "final"):
            raise RuntimeError("受控预载失败")

    monkeypatch.setattr(publisher, "_wait", wait)
    return publisher, calls


@pytest.mark.parametrize("action,reverse,human", [
    ("reject", False, False), ("revoke", True, False), ("revoke", False, True),
])
@pytest.mark.parametrize("stage", ["first", "final", "commit"])
async def test_review_updates_retained_pairs_before_both_preloads(repo, tmp_path, monkeypatch,
                                                                 action, reverse, human, stage):
    _pair(repo, action, reverse=reverse, human=human)
    if human:
        _publish(repo, _review(repo, "approve", SHORT))
    old = repo.head()
    before = store.entry(repo, _ID)
    assert await _visible(repo, "manual", SHORT)
    request = _review(repo, action, FULL)
    if stage == "commit":
        _publish(repo, request)
    else:
        publisher, calls = _preload_failure(repo, monkeypatch, stage)
        with pytest.raises(RuntimeError, match="受控预载失败"):
            store.publish(repo, publisher, [request], lambda: False)
        assert calls == ([False] if stage == "first" else [False, True])
        assert repo.head().active == old.active and repo.head().pending is None
    await _assert_veto(repo, human=human)
    with database.reader(repo.path) as db:
        moves = knowledge_transfer._read(db, knowledge_transfer.REVIEWS)
    retained = repo.sources(old.active)[_PATH]["knowledge"]
    assert moves[before["stamp"]] == [_ID, retained["stamp"], old.epoch + 1]
    assert retained["stamp"] != before["stamp"] and retained["publishedAt"] == before["publishedAt"]
    stable = repo.head()
    repo.initialize(tmp_path / "unused")
    assert repo.head().revision == stable.revision
    if stage == "commit":
        repo.rollback(old.active)
    await _assert_veto(repo, human=human)
    for version in (old.active, None):
        migrated = _migrate(repo, tmp_path / str(version), version=version)
        await _assert_veto(migrated, human=human, portable=True)


async def test_local_veto_and_restored_earlier_reading_apply_in_the_same_startup(repo, tmp_path):
    _pair(repo)
    _pair(repo, action=None)
    prior = tmp_path / "earlier.sqlite3"
    backup.export_database(repo.path, prior)
    _pair(repo)
    _publish(repo, _review(repo, "revoke", FULL))
    # The target supplies the veto. The old backup lacks both the decision
    # and its full reading on the active pair, but preserves an exact witness.
    localize(prior, target=repo.path)
    prior.replace(repo.path)
    repo.initialize(tmp_path / "unused")
    await _assert_veto(repo, portable=True)
    stable = repo.head().revision
    repo.initialize(tmp_path / "unused")
    assert repo.head().revision == stable


async def test_existing_rejection_without_a_new_exact_hit_needs_one_reseal(repo, tmp_path):
    _pair(repo, action=None)
    # Seal an older pair with a rejection already present, but its sibling still automatic.
    old = repo.head().active
    source = repo.sources(old)[_PATH]
    item = source["knowledge"]
    item["fragments"][0]["rejected"] = [FULL]
    stage = repo.stage(old, {_PATH: database.pair_raw(item)}, sources={_PATH: store._source(item)})
    repo.activate(stage, old)
    before = repo.head()
    repo.initialize(tmp_path / "unused")
    assert repo.head().epoch == before.epoch + 1
    assert store.entry(repo, _ID)["stamp"] != item["stamp"]
    await _assert_veto(repo)
    repo.initialize(tmp_path / "unused")
    assert repo.head().epoch == before.epoch + 1
    repo.rollback(old)
    await _assert_veto(repo)


async def _replace(repo, service):
    runner, probe = service
    queue = runner.queue
    uid = queue.create("owner", "one", repo.head().revision, mode="append")
    queue.upload(uid, "owner", "new.txt", b"new")
    queue.upload(uid, "owner", "同帧.png", _picture(width=44))
    queue.commit(uid, "owner")
    for _ in range(4):
        assert await runner.step(probe)
    assert queue.batch_status(uid)[0]["status"] == "open"
    assert store.original(repo, _ID)[0] == _picture(width=44)
    return uid


@pytest.mark.parametrize("witness", ["snapshot", "retained"])
async def test_batch_rechecks_old_pair_on_retry_and_settles_the_corrected_stamp(service, repo, monkeypatch, witness):
    runner, probe = service
    original = _pair(repo)
    if witness == "retained":
        original = _pair(repo, action=None)
    else:
        activate = repo.activate

        def single(*args, **kwargs):
            activate(*args, **{**kwargs, "max_versions": 1})

        monkeypatch.setattr(repo, "activate", single)
    uid = await _replace(repo, service)
    if witness == "snapshot":
        assert repo.head().previous is None
    # A local hold for the superseded bytes arrives after the private snapshot was taken.
    location = original["fragments"][0]["location"]
    store._record(repo, repo.head().revision, store._claims(original, location, FULL))
    cancel(runner.queue, uid)
    revision = repo.head().revision
    with monkeypatch.context() as patch:
        publisher, waits = _preload_failure(repo, patch, "final")
        patch.setattr(runner.scheduler, "publisher", publisher)
        assert await runner.step(probe)
        assert waits == [False, True]
    assert runner.queue.batch_status(uid)[0]["status"] == "conflict"
    assert repo.head().pending is None and repo.head().revision == revision
    assert not repo.knowledge_receipts() and len(store.list_entries(repo)) == 2
    cancel(runner.queue, uid)

    def full(*args):
        raise sqlite3.OperationalError("database or disk is full")

    with monkeypatch.context() as patch:
        patch.setattr(knowledge_undo, "_apply", full)
        with pytest.raises(sqlite3.OperationalError, match="disk is full"):
            await runner.step(probe)
    assert len(repo.knowledge_receipts()) == 1
    activated = repo.head()
    runner = restart(runner)
    assert await runner.step(probe)
    assert runner.queue.batch_status(uid)[0]["status"] == "cancelled"
    assert not repo.knowledge_receipts() and activated.revision == repo.head().revision
    restored, = store.list_entries(repo)
    assert restored["publishedAt"] == original["publishedAt"] and restored["stamp"] != original["stamp"]
    assert store.original(repo, _ID)[0] == _picture()
    await _assert_veto(repo)


async def test_batch_cannot_undo_a_later_human_decision(service, repo, monkeypatch):
    runner, probe = service
    _pair(repo)

    async def blind(*args, **kwargs):
        return '{"blocked": false, "facts": ["待核对的附加说明"]}'

    monkeypatch.setattr(knowledge_worker.evidence_review.vision_model, "deep_complete", blind)
    uid = await _replace(repo, service)
    item = store.entry(repo, _ID)
    _publish(repo, _review(repo, "approve", item["fragments"][0]["pending"][0]))
    before = repo.head().revision
    cancel(runner.queue, uid)
    assert await runner.step(probe)
    assert runner.queue.batch_status(uid)[0]["status"] == "conflict"
    assert repo.head().revision == before and not repo.knowledge_receipts()
    assert len(store.list_entries(repo)) == 2
    assert store.original(repo, _ID)[0] == _picture(width=44)
