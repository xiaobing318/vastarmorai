"""A waiting edition cannot grant permission by retiring a newer worker's private reading."""

import pytest

from tests import test_supplement_holds
from tests.test_knowledge_files import _picture
from tests.test_knowledge_store import repo
from tests.test_knowledge_worker import service
from tests.test_official_roundtrip import _draft, _switch
from tests.test_official_understanding import worker
from tests.test_official_wait import drain
from tests.test_supplement_holds import KEY, MODEL, _OCR, _answers, _check, _install
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import (
    official_store, official_understanding as official, official_wait as waits, review_safety, reviews, website_drafts,
)
from vastarmorai_service_manager.materials_sync.summary_policy import MissingSummary


def _retry(engine):
    head = engine.repository.head()
    waiting, = waits.status(engine.scheduler, head.revision)["items"]
    assert waiting["path"] == KEY and waiting["attempts"] == 3
    waits.retry(engine.scheduler, head.revision, KEY, waiting["id"])


async def _editions(repo, worker, monkeypatch, verdict, *, gaps=False):
    engine, probe = worker
    _install(repo)

    async def missing(probe, operation, cancelled):
        if operation.purpose == "validity":
            return "valid"
        raise MissingSummary(operation.keywords["fragment"]["location"])

    monkeypatch.setattr(engine.vision, "generate", missing)
    official.request(engine.scheduler, repo.head().revision)
    await drain(_switch(engine, "first"), probe)
    waiting = repo.head().active
    calls = _answers(engine, monkeypatch, verdict, gaps=gaps)
    _retry(engine)
    await drain(_switch(engine, "A"), probe)
    ready = repo.head().active
    assert ready != waiting and not waits.trials(engine.scheduler.intake)

    # Stop B after the durable reading but before the next publication turn.
    changed = _switch(engine, "B")
    official.request(engine.scheduler, repo.head().revision)
    assert await changed.step(probe) and repo.head().active == ready
    draft = _draft(changed, KEY)
    expected = [] if verdict == "allowed" else [verdict]
    assert list(review_safety.restrictions(draft).values()) == expected
    repo.rollback(waiting)
    record = official_store.read(repo, KEY, repo.head().revision, review=True)
    assert record["origin"] == draft["_origin"] and record["binding"] == draft["binding"]
    assert record["source"]["summaryDisposition"]["state"] == "waiting"
    return changed, probe, ready, calls


def _capture(repo, engine, verdict):
    with engine.queue._db() as db:
        snapshot = website_drafts.read(db)
    records = {}
    with database.reader(repo.path) as db:
        origins = website_drafts.capture(db, snapshot, records)
        website_drafts.require(db, origins)
    parked = _draft(engine, KEY)
    if verdict == "allowed":
        assert not origins and not records and not parked
        return
    assert parked and origins == {(KEY, parked["_origin"]): parked} and records
    assert list(review_safety.restrictions(parked).values()) == [verdict]
    assert parked["_round"] == snapshot.trials.get(parked["_origin"], {}).get("base", "")


async def _finish(repo, engine, probe, verdict):
    image = reviews.next_image(repo, MODEL)
    reviews.submit_image(repo, image, MODEL, _OCR)
    resumed = _switch(engine, "C")
    await drain(resumed, probe)
    _check(repo, resumed, verdict)


@pytest.mark.parametrize("verdict", ["blocked", "unknown", "allowed"])
@pytest.mark.parametrize("action", ["direct", "scan", "retry", "stale"])
async def test_waiting_edition_does_not_clear_a_same_source_hold(repo, worker, monkeypatch, verdict, action):
    engine, probe, ready, calls = await _editions(repo, worker, monkeypatch, verdict)
    if action == "stale":
        # A subsequent rollback invalidates the authorization, not the safety judgment.
        waiting = repo.head().active
        _retry(engine)
        repo.rollback(ready)
        repo.rollback(waiting)
    if action in ("scan", "stale"):
        waiting = repo.head()
        official.request(engine.scheduler, waiting.revision)
        await drain(_switch(engine, "idle"), probe)
        assert repo.head() == waiting and len(calls) == 2
        _capture(repo, engine, verdict)
    if action == "retry":
        _retry(engine)
    else:
        repo.rollback(ready)
        official.request(engine.scheduler, repo.head().revision)
    await _finish(repo, engine, probe, verdict)
    assert [stage for _, stage in calls if stage != "read"] == (["verify", "align"] if verdict == "allowed" else [])


async def test_manual_retry_resets_the_budget_and_cursor_but_cannot_forget_a_missing_unsafe_view(
        repo, worker, monkeypatch):
    engine, probe, _, _ = await _editions(repo, worker, monkeypatch, "blocked", gaps=True)
    draft = _draft(engine, KEY)
    gap, = draft["_gaps"].values()
    assert gap["imageAttempts"] == 1 and gap["safety"] == "blocked"
    assert waits.trials(engine.queue)[draft["_origin"]]["attempts"] == 1
    _retry(engine)
    trial = waits.trials(engine.queue)[draft["_origin"]]
    assert trial["attempts"] == 0 and trial["base"] and not trial["location"]
    reset = _draft(engine, KEY)
    assert reset["_round"] == trial["base"] and not reset["_gaps"]
    assert not {"_readings", "fragments", "_proofs", "_cursor", "overview"}.intersection(reset)
    assert review_safety.restrictions(reset) == review_safety.restrictions(draft)
    await _finish(repo, engine, probe, "blocked")


@pytest.mark.parametrize("field", ["_origin", "binding", "_layoutKey", "_cursor"])
async def test_a_hold_needs_the_same_source_and_layout_but_not_a_valid_review_cursor(
        repo, worker, monkeypatch, field):
    engine, probe, _, _ = await _editions(repo, worker, monkeypatch, "unknown")
    draft = _draft(engine, KEY)
    draft[field] = True if field == "_cursor" else "1" * 64
    with engine.queue._db() as db:
        db.execute("UPDATE official_drafts SET data=? WHERE path=?", (official._checkpoint(draft), KEY))
    _retry(engine)
    await _finish(repo, engine, probe, "unknown" if field == "_cursor" else "allowed")


async def test_a_replaced_image_at_the_same_url_does_not_inherit_a_private_hold(repo, worker, monkeypatch):
    engine, probe, _, _ = await _editions(repo, worker, monkeypatch, "blocked")
    previous = _draft(engine, KEY)
    _retry(engine)
    monkeypatch.setattr(test_supplement_holds, "_picture", lambda: _picture(width=97))
    _install(repo)
    record = official_store.read(repo, KEY, repo.head().revision)
    assert record["origin"] != previous["_origin"] and record["binding"] != previous["binding"]
    official.request(engine.scheduler, repo.head().revision)
    await _finish(repo, engine, probe, "allowed")


async def test_a_retry_registered_during_selection_owns_the_parked_round(repo, worker, monkeypatch):
    engine, probe, _, _ = await _editions(repo, worker, monkeypatch, "blocked")
    official.request(engine.scheduler, repo.head().revision)
    pending = official_store.pending

    def retry(*args, **kwargs):
        selected = pending(*args, **kwargs)
        _retry(engine)
        return selected

    with monkeypatch.context() as patch:
        patch.setattr(official_store, "pending", retry)
        assert not await _switch(engine, "idle").step(probe)
    draft = _draft(engine, KEY)
    assert draft["_round"] == waits.trials(engine.queue)[draft["_origin"]]["base"]
    await _finish(repo, engine, probe, "blocked")


async def test_a_retired_authorization_preserves_a_readable_hold_before_the_first_new_reply(
        repo, worker, monkeypatch):
    engine, probe, ready, _ = await _editions(repo, worker, monkeypatch, "unknown")
    _retry(engine)
    repo.rollback(ready)
    official.request(engine.scheduler, repo.head().revision)

    async def pause(*args, **kwargs):
        raise official._Pause

    with monkeypatch.context() as patch:
        patch.setattr(engine.vision, "generate", pause)
        with pytest.raises(official._Pause):
            await _switch(engine, "idle").step(probe)
    assert not waits.trials(engine.queue)
    _capture(repo, engine, "unknown")
    await _finish(repo, engine, probe, "unknown")
