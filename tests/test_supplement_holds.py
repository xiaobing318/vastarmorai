"""Late OCR must not turn a superseded worker's private refusal into public evidence."""

import json

import pytest

from tests.pipeline_responses import matching
from tests.test_knowledge_files import _picture
from tests.test_knowledge_store import _KEY, _publish, _request, repo
from tests.test_knowledge_worker import service
from tests.test_materials_reviews import BRAND, IMAGE, KEY, MODEL, _body, _prepare
from tests.test_official_previews import _search
from tests.test_official_roundtrip import _draft, _switch
from tests.test_official_understanding import worker
from tests.test_official_wait import drain, restart
from vastarmorai_service_manager.materials_sync import (
    adapters, official_store, official_understanding as official, preview_store, review_safety, reviews,
)
from vastarmorai_service_manager.materials_sync.summary_policy import MissingSummary


_OCR = "MOONLATCH 工作压力上限为 12 Pa"
_EARLIER = "DRIFTARC 指示灯为蓝色"


def _install(repo):
    repo.vision_model = MODEL
    repo.restrict({_KEY: "仅测试官网图片"})
    page = adapters.Record(KEY, BRAND, "品牌愿景", "brand_vision", "# 品牌愿景\n\n独立可用的官网正文。",
                           "official:brand_vision", ".brand", facts={"description_images": [IMAGE]},
                           asset_urls=(IMAGE,))
    _prepare(repo, [page], _picture())


def _transcribe(repo):
    image = reviews.next_image(repo, MODEL)
    assert image["url"] == IMAGE
    reviews.submit_image(repo, image, MODEL, _OCR)
    record = official_store.read(repo, KEY, repo.head().revision, review=True)
    frame, = [p for p in record["supplement"]["fragments"] if p["visual"]]
    assert reviews.attachment_candidates(record, frame) == [_OCR]


def _answers(engine, monkeypatch, verdict, *, gaps=False, earlier=False):
    calls = []

    async def generate(probe, operation, cancelled):
        model = engine.vision.identities["visual"]
        if operation.purpose == "validity":
            return "valid"
        if operation.purpose in ("understand", "confirm"):
            view = operation.keywords["fragment"]
            if not view["image"]:
                return {"summary": "独立官网正文", "safety": "allowed"}
            calls.append((model, "read"))
            if gaps and (model == "B" or calls.count(("A", "read")) == 2):
                raise MissingSummary(view["location"], blocked=model == "B" and verdict == "blocked")
            if earlier and model == "A":
                return {"summary": "图示设备", "safety": "allowed", "pending": [_EARLIER]}
            return {"summary": "图示设备", "safety": verdict if model == "B" else "allowed"}
        if operation.purpose == "synthesize":
            return "官网概述"
        calls.append((model, operation.purpose))
        if operation.purpose == "verify":
            first = earlier and calls.count(("A", "verify")) == 1
            return json.dumps({"blocked": False, "facts": [_EARLIER if first else _OCR]})
        assert operation.purpose == "align"
        return matching(operation)

    monkeypatch.setattr(engine.vision, "generate", generate)
    return calls


def _check(repo, engine, verdict):
    allowed = verdict == "allowed"
    copy = repo.sources()[KEY]["understanding"]
    frame, = [p for p in copy["fragments"] if p["visual"]]
    assert "独立可用的官网正文" in _body(repo)
    candidates, results = _search(repo, "MOONLATCH")
    targets = preview_store.targets(engine.queue, repo.head().revision, "A")
    visible = dict(automatic=bool(frame.get("automatic")), body=_OCR in _body(repo),
                   search="MOONLATCH" in str(results["results"]), candidates=bool(candidates),
                   preview=any(t["owner"] == KEY for t in targets))
    assert visible == dict.fromkeys(visible, allowed)
    assert frame["safety"] == verdict


@pytest.mark.parametrize("verdict", ["allowed", "blocked", "unknown"])
@pytest.mark.parametrize("park", [False, True])
async def test_late_ocr_after_an_interrupted_reader_keeps_the_stronger_verdict(
        repo, worker, monkeypatch, verdict, park):
    engine, probe = worker
    _install(repo)
    calls = _answers(engine, monkeypatch, verdict, earlier=park)
    official.request(engine.scheduler, repo.head().revision)
    await drain(_switch(engine, "A"), probe)
    assert (_EARLIER in _body(repo)) == park
    original = repo.head()
    changed = _switch(engine, "B")
    assert await changed.step(probe) and repo.head() == original
    if park:
        await drain(_switch(changed, "A"), probe)
    if verdict != "allowed":
        assert list(review_safety.restrictions(_draft(changed, KEY)).values()) == [verdict]
    _transcribe(repo)
    before = calls.copy()
    resumed = _switch(changed, "A")
    assert await resumed.step(probe)
    await drain(restart(resumed), probe)
    assert repo.head().revision != original.revision
    _check(repo, resumed, verdict)
    assert (_EARLIER in _body(repo)) == (park and verdict == "allowed")
    if verdict == "allowed":
        assert calls[len(before):] == [("A", "verify"), ("A", "align")]
    else:
        assert calls == before
        # If no review call wrote an A checkpoint, B's parked marker must
        # contain only the restriction, never an old grant or pending task.
        if parked := _draft(resumed, KEY):
            assert list(review_safety.restrictions(parked).values()) == [verdict]
            assert not parked["_gaps"] and not {"fragments", "_proofs", "overview"}.intersection(parked)
        published = repo.head()
        await drain(restart(resumed), probe)
        assert repo.head() == published and calls == before
        await drain(_switch(resumed, "C"), probe)
        _check(repo, resumed, verdict)
    assert not _draft(resumed, KEY)


@pytest.mark.parametrize("verdict", ["blocked", "allowed"])
async def test_new_ocr_cannot_replace_an_unfinished_position_or_reset_its_budget(
        repo, worker, monkeypatch, verdict):
    engine, probe = worker
    _install(repo)
    calls = _answers(engine, monkeypatch, verdict, gaps=True)
    official.request(engine.scheduler, repo.head().revision)
    await drain(_switch(engine, "A"), probe)
    original = repo.head()
    changed = _switch(engine, "B")
    assert await changed.step(probe)
    gap, = _draft(changed, KEY)["_gaps"].values()
    assert gap["imageAttempts"] == 1
    await drain(_switch(changed, "A"), probe)
    _transcribe(repo)
    resumed = restart(changed)
    assert await resumed.step(probe) and repo.head() == original
    current, = _draft(resumed, KEY)["_gaps"].values()
    assert current["imageAttempts"] == 2 and current["location"] == gap["location"]
    await drain(restart(resumed), probe)
    assert [model for model, stage in calls if stage == "read"] == ["A", "B", "A", "A"]
    _check(repo, resumed, verdict)
    assert not _draft(resumed, KEY)


@pytest.mark.parametrize("change", ["other", "retry"])
@pytest.mark.parametrize("verdict", ["blocked", "unknown"])
async def test_reselection_cannot_erase_a_same_source_hold_before_the_first_read(
        repo, worker, monkeypatch, change, verdict):
    from tests.test_official_stale_holds import _editions, _finish, _retry

    engine, probe, ready, _ = await _editions(repo, worker, monkeypatch, verdict)
    waiting = repo.head().active
    repo.rollback(ready)
    official.request(engine.scheduler, repo.head().revision)
    reader = _switch(engine, "C")
    process = reader._process
    observed = []

    async def advance(path, *args):
        assert path == KEY
        if change == "other":
            _publish(repo, _request(repo))
        else:
            repo.rollback(waiting)
            _retry(reader)
        observed.append(_draft(reader, path))
        return await process(path, *args)

    monkeypatch.setattr(reader, "_process", advance)
    with pytest.raises(official.StaleRevision):
        await reader.step(probe)
    checkpoint, = observed
    assert list(review_safety.restrictions(checkpoint).values()) == [verdict]
    assert bool(checkpoint["_round"]) == (change == "retry")
    assert _draft(reader, KEY) == checkpoint
    await _finish(repo, reader, probe, verdict)


async def test_a_misplaced_retry_cursor_drops_its_position_without_losing_the_bound_refusal(
        repo, worker, monkeypatch):
    from tests.test_official_stale_holds import _editions, _finish

    engine, probe, ready, _ = await _editions(repo, worker, monkeypatch, "blocked", gaps=True)
    repo.rollback(ready)
    official.request(engine.scheduler, repo.head().revision)
    draft = _draft(engine, KEY)
    gap, = draft["_gaps"].values()
    # The cursor names the correct picture, but claims it occupies the article's first position.
    assert gap["safety"] == "blocked" and gap["position"] == 1
    draft["_gaps"] = {"0": dict(gap, position=0)}
    with engine.queue._db() as db:
        db.execute("UPDATE official_drafts SET data=? WHERE path=?", (official._checkpoint(draft), KEY))
    reader = _switch(engine, "C")
    with pytest.raises(official.StaleRevision, match="原件位置"):
        await reader.step(probe)
    parked = _draft(reader, KEY)
    assert review_safety.restrictions(parked) == review_safety.restrictions(draft)
    assert not parked["_gaps"]
    await _finish(repo, reader, probe, "blocked")
