"""An overlapping model reading needs human inspection. It is not itself a new veto."""

import json
from dataclasses import replace

import pytest

from tests.evidence_fixtures import pending_reading, reviewed
from tests.review_responses import response, supported
from tests.test_knowledge_files import _pdf, _picture
from tests.test_knowledge_readings import _reading, _proposal, _blind
from tests.test_knowledge_search import CONFIG
from tests.test_knowledge_store import repo
from tests.test_knowledge_transfer import _migrate
from tests.test_knowledge_worker import service, submit, drain
from tests.test_materials_reviews import ORIGIN, _prepare, _request, _publish, _body
from tests.test_official_batch_review import _MANUAL
from tests.test_official_understanding import Publisher
from vastarmorai_mcp_materials.config import load_server_config
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, create_mcp
from vastarmorai_service_manager.materials_sync import (
    adapters, knowledge_store as store, knowledge_understand, official_store,
    official_understanding as official, review_overlap, reviews, reviews_cache, vision_model,
)
from vastarmorai_service_manager.materials_sync.knowledge_understand import understand, visual_fact


_URL = ORIGIN + "/static/upload/review.png"
_PAGE = adapters.Record(_MANUAL, ORIGIN + "/Manual/", "使用说明", "user_manual", "# 使用说明",
                        "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                        asset_urls=(_URL,), source_only=True)
_FULL = _reading()
_SHORT = _reading(condition="")
_UNITLESS = _reading(unit="")
_RATE = _reading(subject="R9700", condition="单卡", metric="解码速度", value="42", unit="tokens/s")


async def _website(repo, model, data):
    async def generate(operation):
        if getattr(operation, "purpose", "") == "validity":
            return "valid"
        return await operation(None, 0)

    if data:
        page = replace(_PAGE, asset_urls=(_URL.replace(".png", ".pdf"),)) if data.startswith(b"%PDF") else _PAGE
        _prepare(repo, [page], data)
    revision = repo.head().revision
    record = official_store.read(repo, _MANUAL, revision, review=True)
    draft = dict(binding=record["binding"], processor=model, fragments=[], overview="")
    await official.interpret(repo, record, True, generate, draft, lambda: None)
    draft = official._restore(official._checkpoint(draft))
    await official._review(repo, record, True, generate, draft, lambda: None)
    copy = {k: v for k, v in draft.items() if not k.startswith("_")}
    proofs = {_MANUAL: set(draft.get("_proofs", []))}
    official_store.publish(repo, Publisher(repo), revision, {_MANUAL: copy}, lambda: False, proofs=proofs)
    return repo.sources()[_MANUAL]["understanding"]["fragments"][0]


async def _scan(repo, source, monkeypatch, model, candidate, *, data=None, initial=False, witnessed=False):
    async def read(client, slot, prompt, *args, **kwargs):
        if "候选" in prompt.splitlines()[-1]:
            if source == "official" and witnessed:
                data = json.loads(prompt.splitlines()[-1])
                assert data["候选"] == data["证据"]
                return response((0, 0, "uncertain"))
            return supported(prompt)
        if "noInformation" in prompt:
            return _proposal(candidate)
        assert "ORIOLE" not in prompt
        return _blind() if initial and not witnessed else _blind(candidate)

    repo.vision_model = model
    if source == "manual":
        worker, probe = service.__wrapped__(repo, monkeypatch)
        if witnessed:
            pending_reading(worker.vision, lambda: True)
        monkeypatch.setattr(knowledge_understand, "understand", understand)
        worker.vision.identities["visual"] = model
    monkeypatch.setattr(vision_model, "deep_complete", read)
    if source == "official":
        return await _website(repo, model, data)
    if data:
        submit(worker.queue, data, "review.pdf" if data.startswith(b"%PDF") else "review.png")
    await drain(worker, probe)
    await drain(worker, probe)  # An idle pass schedules the reading for the new model.
    row, = store.list_entries(repo)
    assert row["model"] == model
    return store.entry(repo, row["id"])["fragments"][0]


async def _decision(repo, source, monkeypatch, action, fact):
    if source == "official":
        row, = [row for row in reviews.listing(repo)["items"] if row["text"] == fact]
        _publish(repo, _request(repo, action, row["id"]))
    else:
        worker, probe = service.__wrapped__(repo, monkeypatch)
        row, = store.list_entries(repo)
        worker.vision.identities["visual"] = row["model"]
        part = store.entry(repo, row["id"])["fragments"][0]
        position = part["candidates"].index(fact)
        worker.queue.enqueue([row["id"]], repo.head().revision, action, fragment=0, fact=position, kind="fact")
        await drain(worker, probe)


async def _visible(repo, source, fact):
    mcp, _ = create_mcp(load_server_config(CONFIG, database=repo.path))
    tool = "get_service_support_info" if source == "official" else KNOWLEDGE_TOOL
    answer = await mcp.call_tool(tool, {"query": fact.partition(" ")[0]})
    assert json.loads(answer.content[0].text) == answer.structuredContent
    found = any(fact in row["content"] for row in answer.structuredContent["results"])
    if source == "official":
        assert found == (fact in _body(repo, _MANUAL))
    return found


async def test_rejecting_a_qualified_reading_also_protects_automatic_rollback(repo, monkeypatch, tmp_path):
    part = await _scan(repo, "official", monkeypatch, "first", _SHORT, data=_picture())
    assert visual_fact(_SHORT) in part["automatic"]
    approved = repo.head().active
    await _scan(repo, "official", monkeypatch, "second", _FULL, initial=True)
    await _decision(repo, "official", monkeypatch, "reject", visual_fact(_FULL))
    repo.rollback(approved)
    assert not await _visible(repo, "official", visual_fact(_SHORT))
    migrated = _migrate(repo, tmp_path / "transfer", version=approved)
    assert visual_fact(_SHORT).encode() not in migrated.path.read_bytes()
    assert not await _visible(migrated, "official", visual_fact(_SHORT))


@pytest.mark.parametrize("candidate,held", [
    ("R9700 · — · 生成速度: 42 tokens/s", True),
    ("R9700 · 一卡 · 生成速度: 42 tokens/s", True),
    ("R9700 一卡 生成速度为 42 tokens/s", True),
    ("单卡下，R9700生成速度为 42 tokens/s", True),
    ("双卡下，R9700生成速度为 42 tokens/s", False),
    ("R9700 · 双卡 · 生成速度: 42 tokens/s", False),
    ("R9700 · 一卡 · 生成速度: 42 tokens/min", False),
    ("R9700 · 一卡 · 生成速度: 43 tokens/s", False),
    ("R9700 一卡 生成速度低于 42 tokens/s", False),
    ("R9700 一卡 生成速度 ≤42 tokens/s", False),
    ("R9700 · 一卡 · 生成速度峰值: 42 tokens/s", False),
    ("R9700 · 一卡 · 提示词处理速度: 42 tokens/s", False),
    ("R9700 · 一卡 · 平均生成速度: 42 tokens/s", False),
    ("R9700XT · 一卡 · 生成速度: 42 tokens/s", False),
])
def test_human_review_requires_the_same_value_and_compatible_series(candidate, held):
    previous = visual_fact(_RATE)
    assert review_overlap.same_reading_overlap(previous, candidate) == held
    assert review_overlap.same_reading_overlap(candidate, previous) == held


@pytest.mark.parametrize("left,right,held", [
    ("设备 R9700 单卡 解码速度低于 42 tokens/s", "R9700设备 一卡 生成速度 <42 tokens/s", True),
    ("设备 R9700 单卡 解码速度等于 42 tokens/s", "R9700设备 一卡 生成速度 =42 tokens/s", True),
    ("设备 R9700 单卡 解码速度等于 42 tokens/s", "R9700设备 · 一卡 · 生成速度: 42 tokens/s", True),
    ("单卡下，设备 R9700 解码速度低于 42 tokens/s", "R9700设备 一卡 生成速度 <42 tokens/s", True),
    ("单卡下，R9700解码速度等于 42 tokens/s", "R9700 · 一卡 · 生成速度: 42 tokens/s", True),
    ("R9700 单卡 解码速度低于 42 tokens/s", "一卡下，R9700生成速度 <42 tokens/s", True),
    ("设备 甲 压力低于 12 kPa", "甲设备的压力 < 12.0 kPa", True),
    ("设备 甲 压力不超过 12 kPa", "甲设备的压力 <= 1.2e1 kPa", True),
    ("设备 甲 压力等于 12 kPa", "甲设备的压力为 12 kPa", True),
    ("设备 甲 压力低于 12 kPa", "甲设备的压力 ≤ 12 kPa", False),
    ("设备 甲 压力不超过 12 kPa", "甲设备的压力 = 12 kPa", False),
    ("设备 甲 压力低于 12 kPa", "甲设备的压力 > 12 kPa", False),
    ("设备 甲 压力低于 12 kPa", "甲设备的压力 < 12 Pa", False),
    ("设备 甲 压力低于 12 kPa", "甲设备的压力 < -12 kPa", False),
    ("设备 甲 压力低于 12 kPa", "甲工位的压力 < 12 kPa", False),
    ("设备 甲 压力低于 12 kPa", "乙设备的压力 < 12 kPa，甲设备的压力 < 12 kPa", False),
    ("设备 甲 压力低于 12 kPa", "其他记录。甲设备的压力 < 12 kPa", False),
    ("设备 甲 压力低于 12 kPa", "甲设备的压力 < 12 kPa，乙状态正常", False),
    ("单卡下，R9700解码速度低于 42 tokens/s", "R9700 双卡 生成速度 <42 tokens/s", False),
    ("单卡下，R9700解码速度低于 42 tokens/s", "R9700 单卡 生成速度 <40 tokens/s", False),
])
def test_only_one_complete_equivalent_measurement_can_overlap_a_manual_decision(left, right, held):
    assert review_overlap.same_reading_overlap(left, right) == held
    assert review_overlap.same_reading_overlap(right, left) == held


@pytest.mark.parametrize("prior,candidate,held", [
    ("单卡下，ORIOLE 解码速度低于 42 tokens/s", "ORIOLE 生成速度 <42 tokens/s", True),
    ("单卡下，ORIOLE 解码速度至多 42 tokens/s", "ORIOLE生成速度 ≤42 tokens/s", True),
    ("单卡下，ORIOLE 解码速度等于 42 tokens/s", "ORIOLE 生成速度 =42 tokens/s", True),
    ("单卡下，ORIOLE 解码速度等于 42 tokens/s", "ORIOLE · — · 生成速度: 42 tokens/s", True),
    ("ORIOLE · 单卡 · 解码速度: 42 tokens/s", "ORIOLE 生成速度等于 42 tokens/s", True),
    ("ORIOLE · 单卡 · 解码速度: 42 tokens/s", "ORIOLE · — · 生成速度: 42 tokens/s", True),
    ("单卡下，ORIOLE 解码速度低于 42 tokens/s", "一卡下，ORIOLE 生成速度 <42 tokens/s", True),
    ("单卡下，ORIOLE 解码速度低于 42 tokens/s", "双卡下，ORIOLE 生成速度 <42 tokens/s", False),
    ("单卡下，ORIOLE 解码速度低于 42 tokens/s", "ORIOLE 双卡 生成速度 <42 tokens/s", False),
    ("单卡下，ORIOLE 解码速度等于 42 tokens/s", "ORIOLE · 双卡 · 生成速度: 42 tokens/s", False),
    ("Radeon AI PRO R9700 单卡 解码速度低于 42 tokens/s", "一卡下，Radeon AI PRO R9700 生成速度 <42 tokens/s", True),
    ("Radeon AI PRO R9700 单卡 解码速度低于 42 tokens/s", "Radeon AI PRO R9700 生成速度 <42 tokens/s", True),
    ("Radeon AI PRO R9700 单卡 解码速度低于 42 tokens/s", "双卡下，Radeon AI PRO R9700 生成速度 <42 tokens/s", False),
    ("Radeon AI PRO R9700 单卡 解码速度低于 42 tokens/s", "Radeon AI PRO R9700X 生成速度 <42 tokens/s", False),
    ("设备 Radeon AI PRO R9700 单卡 解码速度低于 42 tokens/s",
     "一卡下，Radeon AI PRO R9700设备 生成速度 <42 tokens/s", True),
    ("设备 Radeon AI PRO R9700 单卡 解码速度低于 42 tokens/s",
     "Radeon AI PRO R9700设备 生成速度 <42 tokens/s", True),
    ("设备 Radeon AI PRO R9700 单卡 解码速度低于 42 tokens/s",
     "Radeon AI PRO R9700工位 生成速度 <42 tokens/s", False),
    ("标准模式下，甲压力低于 12 kPa", "甲 压力 <12 kPa", True),
    ("标准模式下，甲 压力低于 12 kPa", "甲压力 <12 kPa", True),
    ("标准模式下，甲 压力低于 12 kPa", "甲节能模式压力 <12 kPa", False),
    ("标准模式下，甲设备 压力低于 12 kPa", "设备 甲 压力 <12 kPa", True),
    ("标准模式下，甲设备 压力低于 12 kPa", "工位 甲 压力 <12 kPa", False),
    ("标准模式下，甲设备 压力低于 12 kPa", "设备 乙 压力 <12 kPa", False),
    ("标准模式下，甲设备 压力低于 12 kPa", "设备 甲 压力 <13 kPa", False),
    ("标准模式下，甲设备 压力低于 12 kPa", "设备 甲 压力 <12 Pa", False),
    ("标准模式下，甲设备 压力低于 12 kPa", "设备 甲 压力 ≤12 kPa", False),
    ("标准模式下，甲设备 压力低于 12 kPa", "设备 甲 压力 =12 kPa", False),
])
def test_omitted_precondition_preserves_the_human_veto_without_joining_explicit_modes(prior, candidate, held):
    assert review_overlap.same_reading_overlap(prior, candidate) == held
    assert review_overlap.same_reading_overlap(candidate, prior) == held


@pytest.mark.parametrize("candidate,held", [
    ("Radeon AI PRO R9700生成速度 <42 tokens/s", True),
    ("Radeon AI PRO R9700的生成速度 <42 tokens/s", True),
    ("Radeon  AI PRO  R9700生成速度 <42 tokens/s", True),
    ("Radeon AI PRO R9700一卡生成速度 <42 tokens/s", True),
    ("Radeon AI PRO R9700 一卡生成速度 <42 tokens/s", True),
    ("Radeon AI PRO R9700一卡下 生成速度 <42 tokens/s", True),
    ("Radeon AI PRO R9700单卡下生成速度 <42 tokens/s", True),
    ("一卡下，Radeon AI PRO R9700生成速度 <42 tokens/s", True),
    ("设备 Radeon AI PRO R9700生成速度 <42 tokens/s", True),
    ("Radeon AI PRO R9700设备生成速度 <42 tokens/s", True),
    ("Radeon AI PRO R9700XT生成速度 <42 tokens/s", False),
    ("Radeon AI PRO R9700 XT生成速度 <42 tokens/s", False),
    ("Radeon AI PRO R9700双卡生成速度 <42 tokens/s", False),
    ("Radeon AI PRO R9700双卡下 生成速度 <42 tokens/s", False),
    ("Radeon AI PRO R9700平均生成速度 <42 tokens/s", False),
    ("双卡下，Radeon AI PRO R9700生成速度 <42 tokens/s", False),
    ("Radeon AI PRO R9700工位生成速度 <42 tokens/s", False),
    ("Radeon AI PRO R9700生成速度 ≤42 tokens/s", False),
])
def test_metric_joined_to_the_last_word_keeps_the_full_model_and_role(candidate, held):
    first = "设备 Radeon AI PRO R9700 单卡 解码速度低于 42 tokens/s"
    assert review_overlap.same_reading_overlap(first, candidate) == held
    assert review_overlap.same_reading_overlap(candidate, first) == held


@pytest.mark.parametrize("source", ["manual", "official"])
@pytest.mark.parametrize("action", ["reject", "revoke"])
@pytest.mark.parametrize("relation,alias", [("低于", "<"), ("等于", "=")])
@pytest.mark.parametrize("form", ["full", "omitted", "joined"])
async def test_publication_holds_a_rephrased_comparison_at_the_same_pdf_location(
        repo, monkeypatch, source, action, relation, alias, form):
    pytest.importorskip("PySide6.QtPdf")
    pdf = _pdf([b"q 60 0 0 60 10 10 cm BI /W 1 /H 1 /BPC 8 /CS /G ID \0 EI Q"])
    subject = {"full": "ORIOLE 单卡", "omitted": "单卡下，ORIOLE", "joined": "ORIOLE AI PRO X17 单卡"}[form]
    original = f"{subject} 解码速度{relation} 42 tokens/s"
    before = await _scan(repo, source, monkeypatch, "first", original, data=pdf, initial=True, witnessed=action == "revoke")
    assert original in before["pending"]
    if action == "revoke":
        await _decision(repo, source, monkeypatch, "approve", original)
        assert await _visible(repo, source, original)
    await _decision(repo, source, monkeypatch, action, original)
    assert not await _visible(repo, source, original)
    repo.initialize(repo.path.parent / "no-seed")
    subject = {"full": "ORIOLE 一卡 ", "omitted": "ORIOLE ", "joined": "ORIOLE AI PRO X17"}[form]
    candidate = f"{subject}生成速度 {alias}42 tokens/s"
    after = await _scan(repo, source, monkeypatch, "next", candidate)
    assert before["location"] == after["location"]
    assert candidate in after["pending"] and candidate not in after.get("automatic", ())
    assert after["deferred"][candidate] == review_overlap.REASON
    assert not await _visible(repo, source, candidate)
    other = {"full": "ORIOLE 一卡 生成速度 ≤42 tokens/s", "omitted": f"ORIOLE 双卡 生成速度 {alias}42 tokens/s",
             "joined": f"ORIOLE AI PRO X17XT生成速度 {alias}42 tokens/s"}[form]
    independent = await _scan(repo, source, monkeypatch, "last", other)
    assert other in independent["automatic"]
    assert await _visible(repo, source, other)


@pytest.mark.parametrize("source", ["manual", "official"])
@pytest.mark.parametrize("action", ["reject", "revoke"])
@pytest.mark.parametrize("mode", ["restart", "single", "all"])
async def test_alias_cannot_reissue_a_traceable_human_veto(repo, monkeypatch, tmp_path, source, action, mode):
    rate = dict(_RATE, subject=_FULL["subject"])
    original = visual_fact(rate)
    await _scan(repo, source, monkeypatch, "first", rate, data=_picture(), initial=True, witnessed=action == "revoke")
    if action == "revoke":
        await _decision(repo, source, monkeypatch, "approve", original)
        assert await _visible(repo, source, original)
    await _decision(repo, source, monkeypatch, action, original)
    assert not await _visible(repo, source, original)
    with reviews_cache.reading(repo.path) as (db, head):
        reviews_cache._profiles.pop(reviews_cache._path(db, head), None)
    if mode == "restart":
        repo.initialize(tmp_path / "unused")
    else:
        repo = _migrate(repo, tmp_path / "transfer", version=repo.head().active if mode == "single" else None)
    for index, condition in enumerate(("", "一卡")):
        alias = dict(rate, condition=condition, metric="生成速度")
        text = visual_fact(alias)
        part = await _scan(repo, source, monkeypatch, f"next-{index}", alias)
        assert text not in part.get("automatic", ())
        assert not await _visible(repo, source, text)
        assert part["deferred"][text] == review_overlap.REASON
        assert text in part["pending"] and text not in part.get("rejected", ())
    independent = dict(alias, condition="双卡")
    other = await _scan(repo, source, monkeypatch, "other", independent)
    assert visual_fact(independent) in other["automatic"]
    assert await _visible(repo, source, visual_fact(independent))


@pytest.mark.parametrize("source", ["manual", "official"])
@pytest.mark.parametrize("action", ["reject", "revoke"])
@pytest.mark.parametrize("mode", ["restart", "single", "all", "rollback", "replace"])
async def test_human_veto_cannot_be_reissued_with_missing_labels(repo, monkeypatch, tmp_path, source, action, mode):
    before = await _scan(repo, source, monkeypatch, "first", _FULL, data=_picture(),
                         initial=True, witnessed=action == "revoke")
    text = visual_fact(_FULL)
    assert before["pending"] == [text]
    if action == "revoke":
        await _decision(repo, source, monkeypatch, "approve", text)
        assert await _visible(repo, source, text)
    await _decision(repo, source, monkeypatch, action, text)
    assert not await _visible(repo, source, text)
    with reviews_cache.reading(repo.path) as (db, head):
        reviews_cache._profiles.pop(reviews_cache._path(db, head), None)
    if mode in ("single", "all"):
        repo = _migrate(repo, tmp_path / "迁入 资料", version=repo.head().active if mode == "single" else None)
        assert b"rejectedReadings" not in repo.path.read_bytes()
    elif mode == "rollback":
        version = repo.head().active
        repo.activate(repo.stage(version, {}), version)
        repo.rollback(version)
    else:
        repo.initialize(tmp_path / "unused")
    held = mode != "replace"
    for index, candidate in enumerate((_SHORT, _UNITLESS, _FULL)):
        item = visual_fact(candidate)
        changed = _picture(width=44) if mode == "replace" and not index else None
        part = await _scan(repo, source, monkeypatch, f"next-{index}", candidate, data=changed)
        assert part["location"] == before["location"]
        assert (item in part.get("automatic", [])) != held
        assert await _visible(repo, source, item) != held
        if held and candidate != _FULL:
            assert item in part["pending"] and part["deferred"][item] == review_overlap.REASON
            assert item not in part.get("rejected", ())
    if mode == "restart":
        for index, row in enumerate((_reading(subject="SPARROW"), _reading(condition="FAST"))):
            part = await _scan(repo, source, monkeypatch, f"other-{index}", row)
            assert visual_fact(row) in part["automatic"]
            assert await _visible(repo, source, visual_fact(row))
        await _scan(repo, source, monkeypatch, "inspect", _SHORT, witnessed=True)
        await _decision(repo, source, monkeypatch, "approve", visual_fact(_SHORT))
        part = await _scan(repo, source, monkeypatch, "inspect-again", _SHORT)
        assert visual_fact(_SHORT) not in part.get("automatic", [])
        assert await _visible(repo, source, visual_fact(_SHORT))


@pytest.mark.parametrize("source", ["manual", "official"])
async def test_publication_rechecks_a_previously_verified_machine_proposal(repo, source, monkeypatch):
    from tests.test_knowledge_store import _Publisher

    await _scan(repo, source, monkeypatch, "first", _FULL, data=_picture(), initial=True)
    await _decision(repo, source, monkeypatch, "reject", visual_fact(_FULL))
    text = visual_fact(_SHORT)
    revision = repo.head().revision
    if source == "manual":
        row, = store.list_entries(repo)
        request = store.entry(repo, row["id"])
        part = request["fragments"][0]
        part.update(facts=[text], approved=[text], automatic=[text], pending=[], rejected=[], deferred={})
        request.update(expected=row["digest"], expectedStamp=row["stamp"], baseRevision=revision)
        store.publish(repo, _Publisher(repo), [request], lambda: False)
        after = store.entry(repo, row["id"])["fragments"][0]
        assert after["rejected"] == [visual_fact(_FULL)]
    else:
        record = official_store.read(repo, _MANUAL, revision, review=True)
        draft = repo.sources()[_MANUAL]["understanding"]
        draft["processor"] = "new"
        draft["fragments"][0].update(pending=[text], candidates=[text], rows=[0], facts=[text],
                                     automatic=[text], deferred={})
        reviewed(draft, official=True)
        _, _, proof, _, _ = next(reviews.proposals(record, draft))
        official_store.publish(repo, Publisher(repo), revision, {_MANUAL: draft}, lambda: False,
                               proofs={_MANUAL: {proof["id"]}})
        after = repo.sources()[_MANUAL]["understanding"]["fragments"][0]
    assert after["deferred"][text] == review_overlap.REASON
    assert not await _visible(repo, source, text)


def test_legacy_rejection_recovered_only_for_exact_member_at_same_location(repo):
    from tests.test_materials_reviews import IMAGE, KEY
    from tests.test_official_previews import _site
    from tests.test_product_images import package

    asset = package(("front.png", _picture()), ("rear.png", _picture()))
    _site(repo, visual_fact(_FULL), url=IMAGE.replace(".png", ".zip"), name="front.png", data=asset)
    row, = [r for r in reviews.listing(repo)["items"] if r["method"] == "understanding"]
    _publish(repo, _request(repo, "reject", row["id"]))
    with reviews_cache.reading(repo.path) as (db, head):
        slot = reviews_cache.local(db, head)
        slot.data.pop("rejectedReadings")
        slot.save(flush=True)
    record = official_store.read(repo, KEY, repo.head().revision, review=True)
    draft = repo.sources()[KEY]["understanding"]
    draft["processor"] = "next"
    first, = draft["fragments"]
    first["pending"] = [visual_fact(_SHORT)]
    first["candidates"] = first["pending"].copy()
    first.pop("proofs", None)
    draft["fragments"].extend([dict(first, name="rear.png"), dict(first, location="图片 局部 0,0,10,10")])
    reasons = [reason for _, _, _, reason, _ in reviews.proposals(record, draft)]
    assert reasons[0] == review_overlap.REASON and not any(reasons[1:])


async def test_archived_revocation_can_prove_a_location_after_a_full_migration(repo, monkeypatch, tmp_path):
    await _scan(repo, "official", monkeypatch, "first", _FULL, data=_picture(), initial=True, witnessed=True)
    for action in ("approve", "revoke"):
        await _decision(repo, "official", monkeypatch, action, visual_fact(_FULL))
    await _scan(repo, "official", monkeypatch, "other", _reading(subject="SPARROW"))
    assert not any(row.get("revokedAt") for row in repo.sources()[_MANUAL].get("reviewedFacts", ()))
    # The active edition no longer contains the original proposal. A bare veto hash
    # can still block the exact label but cannot identify a human decision's location.
    single = _migrate(repo, tmp_path / "single", version=repo.head().active)
    record = official_store.read(single, _MANUAL, single.head().revision, review=True)
    assert not record["deniedReadings"] and record["blocked"]
    await _scan(single, "official", monkeypatch, "exact", _FULL)
    assert not await _visible(single, "official", visual_fact(_FULL))
    current = _migrate(repo, tmp_path / "new")
    part = await _scan(current, "official", monkeypatch, "last", _SHORT)
    assert part["deferred"][visual_fact(_SHORT)] == review_overlap.REASON
    assert not await _visible(current, "official", visual_fact(_SHORT))
