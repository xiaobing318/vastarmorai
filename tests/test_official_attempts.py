"""Official projector recovery follows actual requests and never separates chart views."""

from io import BytesIO
from zipfile import ZipFile

import pytest

from tests.pipeline_responses import staged

from tests.test_knowledge_files import _picture, _record
from tests.test_knowledge_store import _KEY, repo
from tests.test_knowledge_worker import service
from tests.test_official_gaps import _PDF, _attach
from tests.test_official_projection import _columns
from tests.test_official_roundtrip import _draft, _switch
from tests.test_official_store import _IMAGE
from tests.test_official_understanding import worker
from tests.test_official_wait import drain, restart
from tests.test_safety_retry import _MANUAL, _install
from tests.test_understanding_policy import _select
from vastarmorai_service_manager.materials_sync import official_store, official_understanding as site, official_wait
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


def _source(kind):
    if kind == "chart":
        return _IMAGE, _record(_picture(width=3400, height=900))
    pytest.importorskip("PySide6.QtPdf")
    return _PDF, _columns()


def _record_calls(monkeypatch, kind, *, finish=None, block=False):
    sent = []

    def answer(view, size):
        assert (bool(view["records"]) if kind == "chart" else view["text"] == "1")
        sent.append(size)
        if size and sent.count(size) == finish:
            return {"summary": "图中说明", "safety": "allowed"}
        if size and finish == "empty" and sent.count(size) == 2:
            raise EmptyMaterial
        raise MissingSummary(view["location"], blocked=block and len(sent) == 1)

    async def read(client, slot, fragment, context):
        if fragment["location"] == "正文":
            return {"summary": "独立正文"}
        assert kind != "chart" or not fragment["image"]
        return answer(fragment, int(bool(fragment["image"])))

    async def pair(client, slot, overview, detail):
        assert kind == "chart" and overview["image"] and detail["image"] and not detail["records"]
        return [answer(overview, 2), {"summary": "图中局部", "safety": "allowed"}]

    async def describe(client, slot, fragments):
        return "资料摘要"

    monkeypatch.setattr(site.understand, "understand", read)
    monkeypatch.setattr(site.understand, "understand_chart", pair)
    monkeypatch.setattr(site.understand, "synthesize", describe)
    return sent


async def _exhaust(worker, cut):
    engine, probe = worker
    site.request(engine.scheduler, engine.repository.head().revision)
    for projector in ["", "A"] * cut + [""] * (3 - cut):
        engine = _switch(engine, projector)
        assert await engine.step(probe)
    await drain(engine, probe)
    return engine


@pytest.mark.parametrize("kind,size", [("pdf", 1), ("chart", 2)])
@pytest.mark.parametrize("cut,projector,finish", [
    (1, "A", None), (1, "B", 2), (1, "B", 3), (1, "A", "empty"),
    (2, "A", 3), (2, "B", None),
])
async def test_only_open_visual_budget_survives_text_exhaustion(
        repo, worker, monkeypatch, kind, size, cut, projector, finish):
    _attach(repo, *_source(kind))
    sent = _record_calls(monkeypatch, kind, finish=finish, block=True)
    engine = await _exhaust(worker, cut)
    probe = worker[1]
    initial = [0, size] * cut + [0] * (3 - cut)
    assert sent == initial
    copy = repo.sources()[_KEY]["understanding"]
    assert copy["state"] == "partial" and copy["fragments"][0]["summary"] == "独立正文"
    assert copy["skipped"][0]["textOutcome"] == "missing"
    assert copy["skipped"][0]["textAttempts"] == 3
    assert [p["imageAttempts"] for p in copy["skipped"]] == [cut] * size
    site.request(engine.scheduler, repo.head().revision)
    _select(engine.vision, "high")
    await drain(restart(engine), probe)
    assert sent == initial
    engine = _switch(engine, projector)
    await drain(engine, probe)
    # An empty caption cannot exclude unexamined native data behind a record example.
    total = 2 if finish == 2 or (finish == "empty" and kind != "chart") else 3
    assert sent == initial + [size] * (total - cut)
    copy = repo.sources()[_KEY]["understanding"]
    assert copy["state"] == "ready"
    if isinstance(finish, int):
        assert not copy.get("skipped")
        assert len(copy["fragments"]) == size + 1
        assert all(part["safety"] == "blocked" for part in copy["fragments"][1:])
        _select(engine.vision, "high")
        await drain(restart(engine), probe)
        # A later processor change does not grant three more text-only attempts.
        await drain(_switch(engine, ""), probe)
        parked = repo.sources()[_KEY]["understanding"]
        assert parked["state"] == "partial" and parked["skipped"][0]["textOutcome"] == "missing"
        assert len(parked["skipped"]) == size
    else:
        assert [p["imageAttempts"] for p in copy["skipped"]] == [total] * size
        assert all(p["safety"] == "blocked" for p in copy["skipped"])
        await drain(_switch(engine, "C"), probe)
    assert sent == initial + [size] * (total - cut)


@pytest.mark.parametrize("kind,size", [("pdf", 1), ("chart", 2)])
async def test_another_projection_loss_does_not_reset_either_count(repo, worker, monkeypatch, kind, size):
    _attach(repo, *_source(kind))
    sent = _record_calls(monkeypatch, kind)
    engine = await _exhaust(worker, 1)
    probe = worker[1]
    engine = _switch(engine, "B")
    assert await engine.step(probe)
    assert sent == [0, size, 0, 0, size]
    gap = _draft(engine, _KEY)["_gaps"]["1"]
    assert gap["imageAttempts"] == 2 and gap["textAttempts"] == 3
    await drain(_switch(engine, ""), probe)
    engine = _switch(engine, "A")
    _select(engine.vision, "high")
    await drain(engine, probe)
    assert sent == [0, size, 0, 0, size, size]
    assert [g["imageAttempts"] for g in repo.sources()[_KEY]["understanding"]["skipped"]] == [3] * size


@pytest.mark.parametrize("kind", ["pdf", "chart"])
async def test_layout_bound_legacy_gap_needs_actual_image_count(repo, kind):
    _attach(repo, *_source(kind))
    record = official_store.read(repo, _KEY, repo.head().revision, review=True)
    calls = []

    @staged
    async def generate(op):
        if op.func == site.understand.synthesize:
            return "资料摘要"
        if op.func == site.understand.understand_chart:
            assert op.keywords["overview"]["records"] and op.keywords["detail"]["image"]
        else:
            fragment = op.keywords["fragment"]
            if fragment["location"] == "正文":
                return {"summary": "正文"}
            assert kind == "pdf" and fragment["image"] and fragment["text"] == "1"
        calls.append(op.func)
        raise MissingSummary

    entries = list(site._parts(repo, record, [], {}))
    index, source, view = entries[-1]
    rows = [{**source, "position": index, "location": view["location"],
             "reason": "missing", "attempts": 3, "imageAttempts": 2}]
    if kind == "chart":
        rows.append({**source, "position": index + 1, "location": view["detail"]["location"],
                     "reason": "unsupported", "attempts": 2, "imageAttempts": 2})
    old = {"skipOrigin": site._layout_key(record), "skipped": rows}
    assert not site._terminal({**record, "origin": "different"}, old)
    malformed = {**rows[0], "imageAttempts": True}
    with pytest.raises(RuntimeError):
        site._terminal(record, {**old, "skipped": [malformed]}, strict=True)
    if kind == "chart":
        with pytest.raises(RuntimeError):
            site._terminal(record, {**old, "skipped": rows[::-1]}, strict=True)
    draft = {"fragments": [], "overview": "", "_gaps": site._terminal(record, old)}
    await site.interpret(repo, record, True, generate, draft, lambda: None)
    assert len(calls) == 1 and all(g["imageAttempts"] == 3 for g in draft["skipped"])
    if kind == "pdf":
        rows[0].pop("imageAttempts")
        draft = {"fragments": [], "overview": "", "_gaps": site._terminal(record, old)}
        await site.interpret(repo, record, True, generate, draft, lambda: None)
        assert len(calls) == 1


@pytest.mark.parametrize("whole", [True, False])
async def test_three_record_misses_do_not_create_crop_requests(repo, worker, monkeypatch, whole):
    url, data = _source("chart")
    if whole:
        _install(repo, "sample.png", data)
    else:
        _attach(repo, url, data)
    sent = _record_calls(monkeypatch, "chart")
    engine = await _exhaust(worker, 0)
    if whole:
        marker = repo.sources()[_MANUAL]["summaryDisposition"]
        assert marker["state"] == "waiting" and marker["attempts"] == 3
    else:
        first, second = repo.sources()[_KEY]["understanding"]["skipped"]
        assert first["reason"] == "missing" and first["attempts"] == 3
        assert second["reason"] == "unsupported" and second["attempts"] == 0
        assert first["imageAttempts"] == second["imageAttempts"] == 0
    site.request(engine.scheduler, repo.head().revision)
    await drain(_switch(engine, "A"), worker[1])
    assert sent == [0, 0, 0]
    if whole:
        revision = repo.head().revision
        item, = official_wait.status(engine.scheduler, revision)["items"]
        official_wait.retry(engine.scheduler, revision, _MANUAL, item["id"])
        await drain(restart(engine), worker[1])
        assert sent == [0, 0, 0, 2, 2, 2]


@pytest.mark.parametrize("reverse", [True, False])
def test_true_chart_in_zip_does_not_capture_plain_crops_or_adjacent_members(repo, reverse):
    data = BytesIO()
    wide = _picture(width=3400, height=900)
    sources = [("图/对照.png", wide), ("图/记录.png", _record(wide))]
    with ZipFile(data, "w") as archive:
        for name, pixels in reversed(sources) if reverse else sources:
            archive.writestr(name, pixels)
    _attach(repo, _IMAGE + ".zip", data.getvalue())
    record = official_store.read(repo, _KEY, repo.head().revision, review=True)
    parts = list(site._parts(repo, record, [], {}))
    chart, = [(i, source, view) for i, source, view in parts if view.get("detail")]
    index, source, view = chart
    assert source["name"] == "图/记录.png"
    before = {**source, "position": index, "location": view["location"],
              "reason": "missing", "attempts": 3, "imageAttempts": 0, "attempt": 1}
    crop = {**before, "position": index + 1, "location": view["detail"]["location"],
            "reason": "unsupported", "attempts": 0}
    gaps = {str(index): before, str(index + 1): crop}
    kept = list(site._parts(repo, record, [], site._saved([], {}, gaps, 1, True), gaps))
    assert [i for i, _, _ in kept] == [i for i, _, _ in parts if i != index]
    assert sum(" 局部 " in p["location"] for _, _, p in kept) > 1
    for inconsistent in ({str(index): before}, {str(index + 1): {**crop, "imageAttempts": 1, "attempts": 1}},
                         {**gaps, str(index): {**before, "imageAttempts": 1}}):
        with pytest.raises(RuntimeError, match="图表"):
            list(site._parts(repo, record, [], site._saved([], {}, inconsistent, 2, True), inconsistent))
