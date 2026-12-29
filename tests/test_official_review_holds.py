"""Official page-level review limits survive parallel reads, pauses and publication."""

import json

import pytest

from tests.pipeline_responses import matching
from tests.portable_materials import localize
from tests.fixtures.manual_inputs import _pdf
from tests.fixtures.manual_store import _KEY, repo
from tests.fixtures.manual_worker import service
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from tests.fixtures.website_review import _prepare
from tests.fixtures.website_store import _MANUAL
from tests.fixtures.website_worker import worker, restart
from vastarmorai_service_manager.materials_sync import (
    adapters, backup, knowledge_files, official_store, official_understanding as official,
)
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.materials_sync.vision import _Pause


_SECOND = "PDF 第 2 页"


def _manual(engine, repo):
    pytest.importorskip("PySide6.QtPdf")
    repo.restrict({_KEY: "本次只审附件"})
    record = adapters.Record(_MANUAL, ORIGIN + "/Manual/", "使用说明", "user_manual", "# 使用说明",
                             "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                             asset_urls=(ORIGIN + "/static/upload/manual.pdf",), source_only=True)
    data = _pdf([b"BT /F1 7 Tf 10 40 Td (PINE. LIME. PALM.) Tj ET",
                 b"BT /F1 7 Tf 10 40 Td (BIRCH) Tj ET"])
    _prepare(repo, [record], data)
    official.request(engine.scheduler, repo.head().revision)


def _model(monkeypatch, engine, stage, verdict, *, pause=False):
    locations, calls = {}, []
    denied = False
    persist = official._persist

    async def save(pool, write, draft):
        nonlocal pause
        await persist(pool, write, draft)
        if draft.get("state"):
            locations.update({part["inputDigest"]: part["location"] for part in draft["fragments"]})
            first = draft["fragments"][0]
            if pause and first.get("safety") == verdict and first.get("_review"):
                pause = False
                raise _Pause

    async def generate(probe, request, cancelled):
        nonlocal denied
        assert not cancelled()
        if request.purpose == "validity":
            return "valid"
        if request.purpose == "understand":
            fragment = request.keywords["fragment"]
            safety = verdict if stage == "understand" and fragment["location"] != _SECOND else "allowed"
            return {**official.understand.extract(fragment), "summary": fragment["location"], "safety": safety}
        if request.purpose == "synthesize":
            if stage == "understand":
                assert [p["location"] for p in request.keywords["fragments"]] == [_SECOND]
                return "独立第二页"
            return "两页说明"
        assert request.purpose in ("verify", "align")
        label = locations[request.location]
        calls.append((label, request.purpose, denied))
        result = {"blocked": False, "facts": []} if request.purpose == "verify" else json.loads(matching(request))
        if request.purpose == stage and label in ("PDF 第 1 页", "PDF 第 1 页 第 1 段") and not denied:
            if verdict == "unknown":
                result.pop("blocked")
            else:
                result["blocked"] = True
            denied = True
        return json.dumps(result)

    monkeypatch.setattr(official, "_persist", save)
    monkeypatch.setattr(engine.vision, "generate", generate)
    return calls


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("stage", ["verify", "align"])
@pytest.mark.parametrize("verdict", ["blocked", "unknown"])
@pytest.mark.parametrize("split", [False, True])
async def test_same_page_stops_dispatch_after_hold(worker, repo, monkeypatch, width, stage, verdict, split):
    engine, probe = worker
    if split:
        monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 6)
    monkeypatch.setattr(engine.vision, "parallelism", width)
    _manual(engine, repo)
    calls = _model(monkeypatch, engine, stage, verdict)
    assert await engine.step(probe)
    draft = engine.batch[_MANUAL]
    parts = draft["fragments"]
    first = ["PINE.", "LIME.", "PALM."] if split else ["PINE. LIME. PALM."]
    assert [p["text"].strip() for p in parts] == [*first, "BIRCH"]
    expected = ["verify", "align"] if stage == "align" else ["verify"]
    assert [phase for label, phase, _ in calls if label == parts[0]["location"]] == expected
    assert [c for c in calls if c[0] != _SECOND and c[2]] == []
    assert [p["safety"] for p in parts] == [verdict] * len(first) + ["allowed"]
    assert [phase for label, phase, _ in calls if label == _SECOND] == ["verify", "align"]
    if stage == "align" and verdict == "blocked":
        # Keep the actual alignment decision private. Never infer decisions for unsent pieces.
        assert parts[0]["proofs"][0]["decision"] == "uncertain"
    assert all(not part.get("proofs") for part in parts[1:-1])
    assert official._valid_draft(draft, official_store.read(repo, _MANUAL, repo.head().revision, review=True))
    assert await engine.step(probe)
    source = repo.sources()[_MANUAL]
    assert not source["understanding"]["overview"]
    assert source["understanding"]["fragments"][0]["summary"] == parts[0]["location"]
    row, = source["reviewedFacts"]
    assert row["locator"] == _SECOND and row["text"] == "BIRCH"


async def test_synthesis_already_excluding_a_held_page_survives_restart(worker, repo, monkeypatch):
    engine, probe = worker
    _manual(engine, repo)
    calls = _model(monkeypatch, engine, "understand", "unknown")
    assert await engine.step(probe)
    assert engine.batch[_MANUAL]["overview"] == "独立第二页"
    engine = restart(engine)
    assert await engine.step(probe) and await engine.step(probe)
    assert repo.sources()[_MANUAL]["understanding"]["overview"] == "独立第二页"
    assert [label for label, _, _ in calls] == [_SECOND, _SECOND]


@pytest.mark.parametrize("split", [False, True])
async def test_blocked_blind_checkpoint_cannot_escape_the_queue(worker, repo, monkeypatch, tmp_path, split):
    engine, probe = worker
    if split:
        monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 6)
    _manual(engine, repo)
    calls = _model(monkeypatch, engine, "verify", "blocked", pause=True)
    with pytest.raises(_Pause):
        await engine.step(probe)
    with engine.queue._db() as db:
        draft = official._restore(db.execute("SELECT data FROM official_drafts WHERE path=?", (_MANUAL,)).fetchone()[0])
    first = draft["fragments"][0]
    assert first["safety"] == "blocked" and first["_review"]["replies"]
    assert not draft["overview"]
    assert official._valid_draft(draft, official_store.read(repo, _MANUAL, repo.head().revision, review=True))
    engine = restart(engine)
    assert await engine.step(probe)
    complete = engine.batch[_MANUAL]
    assert "_review" not in complete["fragments"][0]
    assert not complete["overview"]
    assert complete["fragments"][0]["actualByStage"] == first["actualByStage"]
    assert complete["_cursor"] == len(complete["fragments"]) and len(complete["_proofs"]) == 1
    # Complete pre-fix cursors could retain a stale synthesis with or without the raw reply.
    complete["overview"] = "两页说明"
    if not split:
        complete["fragments"][0]["_review"] = first["_review"]
    engine._save(_MANUAL, complete, engine.queue.generation)
    engine = restart(engine)
    assert await engine.step(probe)
    assert engine.batch[_MANUAL]["_proofs"] == complete["_proofs"]
    assert not engine.batch[_MANUAL]["overview"]
    assert await engine.step(probe)
    assert [c for c in calls if c[0] != _SECOND] == [(first["location"], "verify", False)]
    assert [phase for label, phase, _ in calls if label == _SECOND] == ["verify", "align"]
    migrated = Repository(tmp_path / "export.sqlite3")
    backup.export_database(repo.path, migrated.path, version=repo.head().active)
    localize(migrated.path)
    migrated.initialize(tmp_path / "unused")
    for library in (migrated, repo):
        source = library.sources()[_MANUAL]
        assert not source["understanding"]["overview"]
        parts = source["understanding"]["fragments"]
        assert all("_review" not in part for part in parts), library.path.name
        assert all(part["safety"] == "blocked" for part in parts[:-1])
        assert parts[-1]["proofs"][0]["decision"] == "supported"
        row, = source["reviewedFacts"]
        assert row["locator"] == _SECOND and row["text"] == "BIRCH"
