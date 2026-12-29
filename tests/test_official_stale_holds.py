"""A waiting edition cannot grant permission by retiring a newer worker's private reading."""

import pytest

from tests.fixtures import website_holds
from tests.fixtures.manual_inputs import _picture
from tests.fixtures.manual_store import repo
from tests.fixtures.manual_worker import service
from tests.fixtures.website_worker import _draft, _switch, worker, drain
from tests.fixtures.website_review import KEY
from tests.fixtures.website_holds import _install
from tests.fixtures.website_rechecks import _retry, _editions, _capture, _finish
from vastarmorai_service_manager.materials_sync import (
    official_store, official_understanding as official, official_wait as waits, review_safety,
)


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
    monkeypatch.setattr(website_holds, "_picture", lambda: _picture(width=97))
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
