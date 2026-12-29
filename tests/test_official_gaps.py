"""Per-position official exclusions are independent of the model's execution checkpoint."""

from collections import Counter

import pytest

from tests.pipeline_responses import staged

from tests.portable_materials import localize
from tests.test_knowledge_files import _pdf, _picture
from tests.test_knowledge_store import _KEY, repo
from tests.test_knowledge_worker import service
from tests.test_official_store import _IMAGE, _URL, _asset, _edit
from tests.test_official_understanding import worker
from tests.test_official_wait import drain, restart
from tests.test_understanding_policy import _select
from vastarmorai_service_manager.materials_sync import (
    backup, knowledge_files, official_store, official_understanding as official, preview_store,
)
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


_PDF = _URL + "two.pdf"
_ONE, _TWO = "PDF 第 1 页", "PDF 第 2 页"


def _attach(repo, url, data):
    asset = _asset(repo, data)
    _edit(repo, {}, links={_KEY: [url]}, assets={url: asset})
    return asset["sha256"]


def _answers(monkeypatch, issues):
    calls = Counter()

    async def read(client, slot, fragment, context):
        location = fragment["location"]
        calls[location] += 1
        if effect := issues.get(location):
            raise effect
        return {"summary": "设备用途"}

    async def overview(client, slot, fragments):
        return "设备用途"

    monkeypatch.setattr(official.understand, "understand", read)
    monkeypatch.setattr(official.understand, "synthesize", overview)
    return calls


@pytest.mark.parametrize("blocked", [True, False])
async def test_switch_attachments_before_publication_keeps_each_reading_budget(repo, worker, monkeypatch, blocked):
    pytest.importorskip("PySide6.QtPdf")
    engine, probe = worker
    _attach(repo, _PDF, _pdf())
    previous = repo.head().active
    _select(engine.vision, "low")
    calls = _answers(monkeypatch, {_ONE: EmptyMaterial, _TWO: MissingSummary(_TWO, blocked=blocked)})
    official.request(engine.scheduler, repo.head().revision)
    for _ in range(2):
        assert await engine.step(probe)
    assert calls[_ONE] == 1 and calls[_TWO] == 2 and repo.head().active == previous
    _attach(repo, _IMAGE, _picture(width=90))
    await drain(restart(engine), probe)
    assert repo.sources()[_KEY]["understanding"]["state"] == "ready"
    repo.rollback(previous)
    official.request(engine.scheduler, repo.head().revision)
    await drain(restart(engine), probe)
    assert (calls[_ONE], calls[_TWO]) == (1, 3)
    skipped = repo.sources()[_KEY]["understanding"]["skipped"]
    assert [(g["reason"], g["attempts"]) for g in skipped] == [("empty", 1), ("missing", 3)]
    assert (skipped[-1].get("safety") == "blocked") == blocked


@pytest.mark.parametrize("single", [True, False])
async def test_switch_before_and_after_cutover_then_export_and_rollback(repo, worker, monkeypatch, tmp_path, single):
    pytest.importorskip("PySide6.QtPdf")
    engine, probe = worker
    digest = _attach(repo, _PDF, _pdf())
    _select(engine.vision, "low")
    issues = {_ONE: EmptyMaterial, _TWO: MissingSummary}
    calls = _answers(monkeypatch, issues)
    official.request(engine.scheduler, repo.head().revision)
    for _ in range(3):
        assert await engine.step(probe)
    draft = engine.batch[_KEY]
    assert calls == {"正文": 1, _ONE: 1, _TWO: 3}
    assert not repo.snapshot().official
    skipped = draft["skipped"]
    assert [(g["position"], g["location"], g["reason"], g["attempts"]) for g in skipped] == [
        (1, _ONE, "empty", 1), (2, _TWO, "missing", 3),
    ]
    assert all(g["sha256"] == digest and g["url"] == _PDF for g in skipped)
    issues.clear()  # A replay would now turn both excluded pages into positives.
    for level in ("high", "low"):
        engine = restart(engine)
        _select(engine.vision, level)
        assert await engine.step(probe)
        assert engine.batch[_KEY]["skipped"] == skipped
        assert engine.batch[_KEY]["reasoningEffort"] == level
    await drain(engine, probe)
    before = repo.head()
    assert calls == {"正文": 3, _ONE: 1, _TWO: 3}
    _select(engine.vision, "high")
    official.request(engine.scheduler, before.revision)
    await drain(restart(engine), probe)
    assert repo.head() == before
    engine.vision.identities["visual"] = "new"
    _select(engine.vision, "high")
    await drain(restart(engine), probe)
    current = repo.snapshot().official[_KEY]
    assert [p["location"] for p in current["fragments"]] == ["正文"] and current["skipped"] == skipped
    assert not preview_store.targets(engine.scheduler.intake, repo.head().revision, "new")
    repo.rollback(before.active)
    official.request(engine.scheduler, repo.head().revision)
    await drain(restart(engine), probe)
    assert calls == {"正文": 5, _ONE: 1, _TWO: 3}

    restored = Repository(tmp_path / "迁入 样本.sqlite3")
    backup.export_database(repo.path, restored.path, version=repo.head().active if single else None)
    localize(restored.path)
    restored.initialize(tmp_path / "unused")
    migrated, ready = worker_factory(restored, monkeypatch)
    migrated.vision.identities["text"] = "import"
    migrated_calls = _answers(monkeypatch, issues)
    official.request(migrated.scheduler, restored.head().revision)
    await drain(migrated, ready)
    assert migrated_calls == {"正文": 1}
    assert restored.snapshot().official[_KEY]["skipped"] == skipped


def worker_factory(repo, monkeypatch):
    return worker.__wrapped__(service.__wrapped__(repo, monkeypatch))


async def test_late_gap_has_its_own_attempt_budget(repo, worker, monkeypatch):
    pytest.importorskip("PySide6.QtPdf")
    engine, probe = worker
    _attach(repo, _PDF, _pdf())
    issues = {_ONE: MissingSummary}
    calls = _answers(monkeypatch, issues)
    official.request(engine.scheduler, repo.head().revision)
    for _ in range(2):
        assert await engine.step(probe)
    assert calls == {"正文": 1, _ONE: 2, _TWO: 1}
    issues[_TWO] = MissingSummary
    _select(engine.vision, "high")
    await drain(restart(engine), probe)
    assert calls == {"正文": 2, _ONE: 3, _TWO: 4}
    copy = repo.snapshot().official[_KEY]
    assert [(g["location"], g["attempts"]) for g in copy["skipped"]] == [(_ONE, 3), (_TWO, 3)]


async def test_missing_capability_and_replaced_asset_are_revisited(repo, worker, monkeypatch):
    engine, probe = worker
    _attach(repo, _IMAGE, _picture())
    engine.vision.identities["visual"] = ""
    issues = {}
    calls = _answers(monkeypatch, issues)
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    entry = repo.snapshot().official[_KEY]
    gap, = entry["skipped"]
    assert entry["state"] == "partial" and gap["reason"] == "unsupported" and gap["attempts"] == 0
    location = gap["location"]
    issues[location] = EmptyMaterial
    engine.vision.identities["visual"] = "vision"
    await drain(restart(engine), probe)
    assert repo.snapshot().official[_KEY]["skipped"][0]["reason"] == "empty"
    issues.clear()
    _attach(repo, _IMAGE, _picture(width=119))
    await drain(restart(engine), probe)
    assert calls[location] == 2 and not repo.snapshot().official[_KEY].get("skipped")


async def test_published_positions_are_not_truncated_or_applied_to_a_changed_layout(repo, monkeypatch):
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 4)
    _attach(repo, _URL + "big.txt", b"ABC\n" * 55)
    record = official_store.read(repo, _KEY, repo.head().revision, review=True)
    draft = {"fragments": [], "overview": ""}

    @staged
    async def generate(op):
        if op.func == official.understand.synthesize:
            return "设备信息"
        if op.keywords["fragment"]["text"].strip() == "ABC":
            raise EmptyMaterial
        return {"summary": "设备信息"}

    await official.interpret(repo, record, True, generate, draft, lambda: None)
    assert len(draft["errors"]) == 50 and len(draft["skipped"]) == 55
    assert len(official._terminal(record, draft)) == 55
    assert official._valid_draft(draft, record)
    bad = {**draft["skipped"][0], "attempts": True}
    assert not official._valid_draft({**draft, "skipped": [bad, *draft["skipped"][1:]]}, record)
    assert not official._terminal({**record, "origin": "new order"}, draft)
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 32)
    assert not official._terminal(record, draft)


async def test_partial_backfill_and_legacy_pending_cursor_keep_only_terminal_positions(repo, worker, monkeypatch):
    pytest.importorskip("PySide6.QtPdf")
    engine, probe = worker
    _attach(repo, _PDF, _pdf())
    engine.vision.identities["visual"] = ""
    issues = {_ONE: MissingSummary}
    calls = _answers(monkeypatch, issues)
    official.request(engine.scheduler, repo.head().revision)
    assert await engine.step(probe)
    with engine.queue._db() as db:
        row = db.execute("SELECT data FROM official_drafts WHERE path=?", (_KEY,)).fetchone()
        draft = official._restore(row[0])
        draft.pop("_layoutKey")
        draft["_layout"] = 2
        for gap in draft["_gaps"].values():
            gap.pop("attempts")
            gap.pop("position")
        db.execute("UPDATE official_drafts SET data=? WHERE path=?", (official._checkpoint(draft), _KEY))
    await drain(restart(engine), probe)
    current = repo.snapshot().official[_KEY]
    assert current["state"] == "partial" and calls[_ONE] == 3 and not calls[_TWO]
    assert [(g["reason"], g["attempts"]) for g in current["skipped"]] == [("missing", 3), ("unsupported", 0)]
    issues.clear()
    official.request(engine.scheduler, repo.head().revision)
    await drain(restart(engine), probe)
    assert calls[_ONE] == 3 and not calls[_TWO]
    engine.vision.identities["visual"] = "vision"
    await drain(restart(engine), probe)
    current = repo.snapshot().official[_KEY]
    assert current["state"] == "ready" and calls[_ONE] == 3 and calls[_TWO] == 1
    assert [g["location"] for g in current["skipped"]] == [_ONE]


async def test_manual_retry_authorization_cannot_replay_on_older_mixed_edition(repo, worker, monkeypatch):
    engine, probe = worker
    data = _picture()
    _attach(repo, _IMAGE, data)
    position, = knowledge_files.iter_fragments("chart.png", data, outline=True)
    issues = {position["location"]: EmptyMaterial}
    calls = _answers(monkeypatch, issues)
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    before = repo.head()
    image, = repo.snapshot().official[_KEY]["skipped"]
    issues["正文"] = EmptyMaterial
    engine.vision.identities["text"] = "changed"
    await drain(restart(engine), probe)
    waits = official.official_wait
    item, = waits.status(engine.scheduler, repo.head().revision)["items"]
    assert item["skipped"]
    waits.retry(engine.scheduler, repo.head().revision, _KEY, item["id"])
    repo.rollback(before.active)
    issues.clear()
    official.request(engine.scheduler, repo.head().revision)
    await drain(restart(engine), probe)
    assert calls[image["location"]] == 1
    assert repo.snapshot().official[_KEY]["skipped"] == [image]


@pytest.mark.parametrize("visual", [True, False])
async def test_optional_chart_crop_counts_only_an_actual_joint_request(repo, visual):
    from tests.test_knowledge_files import _record

    _attach(repo, _IMAGE, _record(_picture(width=3400, height=900)))
    record = official_store.read(repo, _KEY, repo.head().revision, review=True)
    draft = {"fragments": [], "overview": ""}

    @staged
    async def generate(op):
        if op.func is official.understand.synthesize:
            return "设备说明"
        if op.func is official.understand.understand_chart:
            assert visual
            return [{"summary": "总览"}]
        return {"summary": "设备"}

    await official.interpret(repo, record, visual, generate, draft, lambda: None)
    gap, = draft["skipped"]
    assert "局部" in gap["location"]
    assert (gap["reason"], gap["attempts"]) == (("detail", 1) if visual else ("unsupported", 0))
    assert not official._terminal(record, draft)
