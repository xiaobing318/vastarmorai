"""Recovery of earlier official reviews across revisions."""
from tests.fixtures.website_holds import _OCR, _answers, _check, _install
from tests.fixtures.website_review import KEY, MODEL
from tests.fixtures.website_worker import _draft, _switch, drain

from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import (
    official_store, official_understanding as official, official_wait as waits, review_safety, reviews,
    website_drafts,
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
