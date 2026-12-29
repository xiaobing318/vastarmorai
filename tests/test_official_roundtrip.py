"""A running official reading can outlive a projector or a temporarily reusable edition."""

import json

import pytest

from tests.portable_materials import localize
from tests import test_knowledge_worker as manual, test_official_understanding as site
from tests.test_knowledge_files import _picture, _record
from tests.test_knowledge_store import _KEY, repo
from tests.test_knowledge_worker import service
from tests.test_materials_reviews import BRAND, IMAGE, KEY, _body, _prepare
from tests.test_official_gaps import _attach, _PDF
from tests.test_official_previews import _search
from tests.test_official_projection import _columns
from tests.test_official_store import _IMAGE
from tests.test_official_understanding import worker
from tests.test_official_wait import drain, restart
from tests.test_safety_retry import _attachment, _install, _MANUAL
from tests.test_understanding_policy import _select
from vastarmorai_service_manager.materials_sync import (
    adapters, backup, knowledge_understand, official_understanding as official, official_wait, preview_store,
    review_safety, vision_model,
)
from vastarmorai_service_manager.materials_sync.knowledge_understand import understand as read_page
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


def _switch(engine, projector):
    engine.vision.identities["visual"] = projector
    _select(engine.vision, "low")
    return restart(engine)


def _draft(engine, key):
    with engine.queue._db() as db:
        row = db.execute("SELECT data FROM official_drafts WHERE path=?", (key,)).fetchone()
    return official._restore(row[0]) if row else {}


@pytest.mark.parametrize("kind,cut,mode,finish", [
    ("png", 1, "same", "empty"),
    ("png", 1, "single", "missing"),
    ("png", 2, "all", "missing"),
    ("png", 1, "legacy", "missing"),
    ("chart", 2, "legacy", "missing"),
    ("png", 2, "rollback", "missing"),
    ("pdf", 2, "single", "missing"),
    ("pdf", 1, "all", "third"),
    ("chart", 1, "all", "missing"),
    ("chart", 2, "rollback", "missing"),
    ("only", 1, "same", "missing"),
    ("only", 2, "new", "missing"),
])
async def test_projected_failures_survive_a_text_pass_and_migration(
        repo, worker, monkeypatch, tmp_path, kind, cut, mode, finish):
    engine, probe = worker
    if kind == "pdf":
        pytest.importorskip("PySide6.QtPdf")
        _attach(repo, _PDF, _columns())
    elif kind == "only":
        _install(repo, "sample.png", _picture())
    else:
        _attach(repo, _IMAGE, _record(_picture(width=3400, height=900)) if kind == "chart" else _picture())
    key = _MANUAL if kind == "only" else _KEY
    sent = []

    def charge(*views):
        sent.append([(v["location"], bool(v["image"]), v["text"], len(v["records"])) for v in views])
        if finish == "empty" and len(sent) == 2:
            raise EmptyMaterial
        if len(sent) < 3 or finish != "third":
            raise MissingSummary(views[0]["location"], blocked=len(sent) == 1)
        return {"summary": "图中有三列", "safety": "allowed"}

    async def read(client, slot, fragment, context):
        if not fragment["image"]:
            return {"summary": "独立文字说明"}
        assert kind != "chart"
        return charge(fragment)

    async def pair(client, slot, overview, detail):
        assert kind == "chart" and overview["records"] and not detail["records"]
        charge(overview, detail)

    async def describe(client, slot, fragments):
        return "资料概述"

    def install():
        monkeypatch.setattr(official.understand, "understand", read)
        monkeypatch.setattr(official.understand, "understand_chart", pair)
        monkeypatch.setattr(official.understand, "synthesize", describe)

    install()
    official.request(engine.scheduler, repo.head().revision)
    engine = _switch(engine, "A")
    for _ in range(8):
        engine.retry = 0
        assert await engine.step(probe)
        if len(sent) == cut:
            break
    assert len(sent) == cut
    if mode == "legacy":
        prior = _draft(engine, key)
        for old in prior["_gaps"].values():
            del old["imageAttempts"]
        with engine.queue._db() as db:
            db.execute("UPDATE official_drafts SET data=? WHERE path=?", (official._checkpoint(prior), key))
    engine = _switch(engine, "")
    await drain(engine, probe)
    assert len(sent) == cut
    if kind == "only":
        draft = _draft(engine, key)
        gap, = draft["_gaps"].values()
        assert gap["reason"] == "unsupported" and gap["imageAttempts"] == cut
    else:
        partial = repo.sources()[key]["understanding"]
        assert partial["state"] == "partial" and partial["fragments"][0]["name"] == "正文.md"
        rows = [p for p in partial["fragments"] + partial.get("skipped", []) if p["name"] != "正文.md"]
        assert len(rows) == len(sent[0])
        assert all(p["imageAttempts"] == cut and "textOutcome" not in p for p in rows)
        if kind == "pdf":
            assert not partial.get("skipped")
    if mode in ("single", "all"):
        restored = Repository(tmp_path / "异地迁入 资料.sqlite3")
        backup.export_database(repo.path, restored.path, version=repo.head().active if mode == "single" else None)
        localize(restored.path)
        restored.initialize(tmp_path / "unused")
        repo = restored
        engine, probe = site.worker.__wrapped__(manual.service.__wrapped__(repo, monkeypatch))
        install()
    elif mode == "rollback":
        parked = repo.head().active
        _attach(repo, _IMAGE, _picture(width=90))
        repo.rollback(parked)
        official.request(engine.scheduler, repo.head().revision)
    engine = _switch(engine, "A" if mode == "same" else "B")
    await drain(engine, probe)
    expected = [sent[0]] * (2 if finish == "empty" else 3)
    assert sent == expected
    if finish == "third":
        committed = repo.head()
        await drain(restart(engine), probe)
        _select(engine.vision, "high")
        await drain(restart(engine), probe)
        assert repo.head() == committed
    else:
        await drain(_switch(engine, "C"), probe)
    assert sent == expected
    if kind == "only":
        waiting, = official_wait.status(engine.scheduler, repo.head().revision)["items"]
        assert waiting["attempts"] == 3 and waiting["path"] == key
    else:
        copy = repo.sources()[key]["understanding"]
        assert copy["state"] == "ready"
        if finish == "third":
            assert not copy.get("skipped") and copy["fragments"][-1]["safety"] == "blocked"
            # Replacing the projector after a successful publication is a separate rebuild.
            await drain(_switch(engine, "C"), probe)
            assert sent == [*expected, sent[0]]
            latest = repo.sources()[key]["understanding"]
            assert latest["processor"] != copy["processor"] and latest["fragments"][-1]["safety"] == "blocked"
        else:
            assert [(p["reason"], p["attempts"]) for p in copy["skipped"]] == [(finish, len(sent))] * len(sent[0])
            assert all(p["safety"] == "blocked" for p in copy["skipped"])


@pytest.mark.parametrize("old,model,block,change", [
    ("", "B", True, False), ("", "C", True, False),
    ("A", "B", True, False), ("A", "C", True, False),
    ("A", "B", False, False), ("", "B", True, True),
])
async def test_hitting_a_completed_copy_keeps_only_the_open_round_limits(
        repo, worker, monkeypatch, old, model, block, change):
    engine, probe = worker
    page = adapters.Record(KEY, BRAND, "品牌愿景", "brand_vision", "# 品牌愿景\n\n独立可用的官网正文。",
                           "official:brand_vision", ".brand", facts={"description_images": [IMAGE]},
                           asset_urls=(IMAGE,))
    _prepare(repo, [page], _picture())
    claim = dict(subject="MOONLATCH", condition="ECO", metric="flow", value="26", unit="L/min")
    sent = []

    async def answer(client, slot, prompt, image=None, **kwargs):
        if "noInformation" not in prompt:
            if "blocked" not in prompt:
                return "资料概述"
            row = json.loads(prompt.splitlines()[-1])
            if "编号" in row:
                return json.dumps({"blocked": False, "selected": list(range(len(row["编号"])))})
            return json.dumps({"blocked": False, "facts": [claim]})
        if not image or engine.vision.identities["visual"] == "A":
            return json.dumps({"summary": "本轮说明", "blocked": False})
        sent.append(image)
        if len(sent) == 1:
            return json.dumps({"blocked": block, "summary": ""})
        return json.dumps({"blocked": False, "summary": "画面设备", "facts": [claim]})

    monkeypatch.setattr(knowledge_understand, "understand", read_page)
    monkeypatch.setattr(vision_model, "deep_complete", answer)
    official.request(engine.scheduler, repo.head().revision)
    engine = _switch(engine, old)
    await drain(engine, probe)
    previous = repo.sources()[KEY]["understanding"]
    assert previous["state"] == ("ready" if old else "partial")
    engine = _switch(engine, "B")
    for _ in range(8):
        assert await engine.step(probe)
        if sent:
            break
    assert len(sent) == 1
    for _ in range(2):
        engine = _switch(engine, old)
        await drain(engine, probe)
        assert repo.sources()[KEY]["understanding"] == previous
        parked = _draft(engine, KEY)
        assert not {"fragments", "_ready", "_proofs", "overview"}.intersection(parked)
        assert bool(review_safety.restrictions(parked)) == block
        gap, = parked["_gaps"].values()
        assert gap["imageAttempts"] == 1
    if change:
        _prepare(repo, [page], _picture(width=70))

    engine = _switch(engine, model)
    await drain(engine, probe)
    assert len(sent) == 2 and (sent[0] != sent[1]) == change
    item = repo.sources()[KEY]["understanding"]
    part, = [p for p in item["fragments"] if p["visual"]]
    allowed = not block or change
    assert part["safety"] == ("allowed" if allowed else "blocked")
    assert bool(part.get("automatic")) == allowed
    assert ("MOONLATCH" in _body(repo, KEY)) == allowed
    candidates, results = _search(repo, "MOONLATCH")
    assert ("MOONLATCH" in str(results["results"])) == bool(candidates) == allowed
    targets = preview_store.targets(engine.queue, repo.head().revision, model)
    assert any(t["owner"] == KEY for t in targets) == allowed
    assert not _draft(engine, KEY)


@pytest.mark.parametrize("verdict", ["unknown", "blocked"])
async def test_sibling_with_a_valid_summary_keeps_its_own_hold(repo, worker, monkeypatch, verdict):
    pytest.importorskip("PySide6.QtPdf")
    engine, probe = worker
    _install(repo, *_attachment("pair"))
    sent = []

    async def answer(client, slot, fragment, context):
        if fragment["image"] and engine.vision.identities["visual"] == "B":
            sent.append(fragment["location"])
            if len(sent) == 1:
                return {"summary": "未允许公开的画面", "safety": verdict}
            raise MissingSummary(fragment["location"])
        return {"summary": "说明", "safety": "allowed"}

    async def describe(client, slot, fragments):
        return "概述"

    monkeypatch.setattr(official.understand, "understand", answer)
    monkeypatch.setattr(official.understand, "synthesize", describe)
    official.request(engine.scheduler, repo.head().revision)
    await drain(_switch(engine, "A"), probe)
    engine = _switch(engine, "B")
    for _ in range(8):
        assert await engine.step(probe)
        if sent:
            break
    assert len(sent) == 2
    await drain(_switch(engine, "A"), probe)
    assert list(review_safety.restrictions(_draft(engine, _MANUAL)).values()) == [verdict]
    await drain(_switch(engine, "C"), probe)
    copy = repo.sources()[_MANUAL]["understanding"]
    assert [p["safety"] for p in copy["fragments"]] == [verdict, "allowed"]


async def test_interleaved_text_and_image_gaps_do_not_charge_each_other(repo, worker, monkeypatch):
    pytest.importorskip("PySide6.QtPdf")
    engine, probe = worker
    _attach(repo, _PDF, _columns())
    sent = []

    async def read(client, slot, fragment, context):
        if not fragment["location"].startswith("PDF"):
            return {"summary": "设备正文"}
        sent.append((fragment["text"], bool(fragment["image"])))
        if len(sent) == 5:
            raise EmptyMaterial
        raise MissingSummary(fragment["location"])

    async def describe(client, slot, fragments):
        return "设备说明"

    monkeypatch.setattr(official.understand, "understand", read)
    monkeypatch.setattr(official.understand, "synthesize", describe)
    official.request(engine.scheduler, repo.head().revision)
    for projector in ("", "A", "", "A", ""):
        engine = _switch(engine, projector)
        assert await engine.step(probe)
    await drain(engine, probe)
    partial, = repo.sources()[_KEY]["understanding"]["skipped"]
    assert partial["textOutcome"] == "empty" and partial["textAttempts"] == 3
    assert partial["imageAttempts"] == 2
    await drain(_switch(engine, "B"), probe)
    assert sent == [("1", False), ("1", True), ("1", False), ("1", True), ("1", False), ("", True)]
    skipped, = repo.sources()[_KEY]["understanding"]["skipped"]
    assert skipped["reason"] == "missing" and skipped["textAttempts"] == skipped["imageAttempts"] == 3
