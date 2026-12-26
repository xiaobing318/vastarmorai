"""Comparison-only spelling variants must not change admission, identity or review scope."""

import json
from unittest.mock import AsyncMock, patch

import pytest

from tests.evidence_fixtures import assert_private_witness
from tests.pipeline_responses import staged
from tests.test_knowledge_files import _picture
from tests.test_knowledge_readings import _blind, _proposal, _reading, _source
from tests.test_knowledge_store import repo
from tests.test_knowledge_transfer import _migrate
from tests.test_materials_reviews import BRAND, IMAGE, KEY, _prepare, _body
from tests.test_official_understanding import Publisher
from tests.test_product_images import package
from tests.test_review_overlap import _scan, _decision, _visible
from vastarmorai_mcp_materials import database, knowledge_metrics
from vastarmorai_service_manager.materials_sync import (
    adapters, evidence_review as review, knowledge_files, knowledge_understand as u, knowledge_worker as worker,
    official_store, official_understanding as official, reading_conflicts, review_overlap, reviews_cache,
)


_FLOW = _reading()
_RPM = _reading(metric="转速", value="1200", unit="rpm")
_SCORE = _reading(metric="评分", value="60", unit="分")
_OTHER = "ORIOLE QUIET 评分为 61 分"
_SAFE = _reading(subject="ROBIN", condition="FAST", metric="转速", value="77", unit="rpm")
_EXPONENT = "ORIOLE QUIET 排量为 1.861e+1 L/min"
_SPEED = "ORIOLE QUIET 转速为 1300 rpm"
_SHORT = "ORIOLE · — · 排量"
_FLAT = "ORIOLE 排量: +18.60 L/min"
_VARIANTS = [f"{_SHORT}{colon}+18.60 L/min" for colon in ("： ", ":", "：", ":  ", " ： ", " : ")]
_VARIANTS += [_FLAT + punctuation for punctuation in ("。", "！", ".", "!")]


@pytest.mark.parametrize("variant", _VARIANTS + [
    "ORIOLE · — · 排量：1.86e1 L/min。", "ORIOLE 排量为 +18.60 L/min。", "ORIOLE 排量 = +18.60 L/min！",
])
def test_one_equal_reading_can_only_defer_automatic_variants(variant):
    full = u.visual_fact(_FLOW)
    assert reading_conflicts.same_reading_overlap(full, variant)
    assert reading_conflicts.same_reading_overlap(variant, full)
    assert knowledge_metrics.veto_key(variant) != knowledge_metrics.veto_key(full)
    part = dict(facts=[variant], approved=[variant], automatic=[], rejected=[full], pending=[])
    review_overlap.defer(part)
    assert part["facts"] == [variant] and part["approved"] == [variant]
    part["automatic"] = [variant]
    review_overlap.defer(part)
    assert part["pending"] == [variant] and part["deferred"][variant] == review_overlap.REASON
    assert part["rejected"] == [full] and not part["facts"] and not part["approved"]


@pytest.mark.parametrize("other", [
    "ORIOLES 排量: +18.60 L/min。", "ORIOLE · FAST · 排量：+18.60 L/min",
    "ORIOLE · — · 进量：+18.60 L/min", "ORIOLE 排量: +18.60 l/min。", "ORIOLE 排量: +18.60 L/h。",
    "ORIOLE 排量: -18.60 L/min。", "ORIOLE 排量: +18.60000000000000001 L/min。",
    "ORIOLE 排量: +18.60 L/min。另有数据。", "两次记录。ORIOLE 排量: +18.60 L/min。",
    "ORIOLE 排量: +18.60 L/min。ORIOLE 排量: +18.61 L/min。", "ORIOLE 排量: +18.60 L/min\n备注",
])
def test_review_does_not_reuse_a_different_unit_scope_sentence_or_value(other):
    full = u.visual_fact(_FLOW)
    assert not reading_conflicts.same_reading_overlap(full, other)
    assert not reading_conflicts.same_reading_overlap(other, full)


@pytest.mark.parametrize("prefix", ["两次记录。 ", "两次记录. "])
def test_implicit_measurement_cannot_cross_sentence_boundary(prefix):
    partial = u.visual_fact(_reading(condition=""))
    caption = "ORIOLE 排量 +18.60 L/min。"
    assert reading_conflicts.same_reading_overlap(partial, caption)
    assert not reading_conflicts.same_reading_overlap(partial, prefix + caption)


@pytest.mark.parametrize("unit", ["N · m", "r.p.m.", "kPa", "次 · 人⁻¹ · 时⁻¹"])
def test_comparison_preserves_units_and_approval_spelling(unit):
    full = u.visual_fact(_reading(unit=unit))
    variant = f"{_SHORT}：+18.60 {unit}。"
    assert reading_conflicts.same_reading_overlap(variant, full)
    assert not reading_conflicts.same_reading_overlap(variant, u.visual_fact(_reading(unit=unit + "X")))
    assert knowledge_metrics.visual_key(variant) != knowledge_metrics.visual_key(full)


@pytest.mark.parametrize("source", ["manual", "official"])
@pytest.mark.parametrize("action", ["reject", "revoke"])
@pytest.mark.parametrize("mode", ["restart", "single", "all"])
@pytest.mark.parametrize("variant", [_VARIANTS[0], _FLAT + "。"])
async def test_overlap_survives_reopen_and_transfer_of_existing_decisions(
        repo, monkeypatch, tmp_path, source, action, mode, variant):
    before = await _scan(repo, source, monkeypatch, "first", _FLOW, data=_picture(), initial=True)
    full = u.visual_fact(_FLOW)
    if action == "revoke":
        await _decision(repo, source, monkeypatch, "approve", full)
        assert await _visible(repo, source, full)
    await _decision(repo, source, monkeypatch, action, full)
    assert not await _visible(repo, source, full)
    with reviews_cache.reading(repo.path) as (db, head):
        reviews_cache._profiles.pop(reviews_cache._path(db, head), None)
    if mode == "restart":
        repo.initialize(tmp_path / "unused")
    else:
        repo = _migrate(repo, tmp_path / "迁入", version=repo.head().active if mode == "single" else None)
    part = await _scan(repo, source, monkeypatch, "second", variant)
    assert before["summary"] == part["summary"] and part["location"] == before["location"]
    # Unpublished website rejections live only in the originating profile.
    available = mode == "restart" or source == "manual" or action == "revoke"
    assert (variant in part.get("automatic", ())) != available
    assert await _visible(repo, source, variant) != available
    if available:
        assert part["deferred"][variant] == review_overlap.REASON and variant not in part.get("rejected", ())
        await _decision(repo, source, monkeypatch, "approve", variant)
        assert await _visible(repo, source, variant)


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("row, sentence", [
    (_RPM, _SPEED), (_FLOW, _EXPONENT), (_FLOW, _EXPONENT.replace("e+", "e")),
    (_RPM, "ORIOLE QUIET 转速为 −1200 rpm。"),
    (_FLOW, "ORIOLE QUIET 排量为 1.86000000000000000001e+1 L/min！"),
])
async def test_known_counterreading_on_either_pass_is_not_an_approval(first, row, sentence):
    part = u.extract(_source())
    answer = json.loads(_proposal(row, _SAFE, *([sentence] if first else [])))
    answer["observations"] = [{"subject": "门", "relation": "颜色", "value": "红色", "reference": ""}]
    u._interpret(part, json.dumps(answer))
    assert sentence not in part["pending"]
    if first:
        assert sentence in part["_counter"]
    part = json.loads(json.dumps(part))
    call = AsyncMock(return_value=_blind(row, _SAFE, *([] if first else [sentence])))
    await worker._verify(part, _source(), "v", staged(call), "a" * 64, None)
    assert "ORIOLE" not in call.await_args.args[0].keywords["prompt"]
    assert part["automatic"] == [u.visual_fact(_SAFE)] and part["pending"] == [u.visual_fact(row)]
    assert part["summary"] and part["safety"] == "allowed"


@pytest.mark.parametrize("other", [
    "ORIOLE QUIET 转速为 1.2e3 rpm", "ORIOLE QUIET 转速不为 1300 rpm", "ORIOLE QUIET 转速约为 1300 rpm",
    "ORIOLE QUIET 转速为 1300–1400 rpm", "ORIOLE QUIET 转速不超过 1400 rpm",
    "ORIOLE FAST 转速为 1300 rpm", "ORIOLES QUIET 转速为 1300 rpm", "ORIOLE QUIET 转速为 1300 RPM",
])
def test_terminal_comparison_keeps_unrelated_and_equivalent_evidence(other):
    original = u.visual_fact(_RPM)
    assert not review.conflicts([original, other], [original])


@pytest.mark.parametrize("sentence", [
    "ORIOLE QUIET 评分为 6.000e+1 分", "ORIOLE QUIET 评分为 61 rpm", "ORIOLE QUIET 评分为 61",
    "ORIOLE QUIET 评分约为 61 分", "ORIOLE QUIET 评分不为 61 分", "ORIOLE QUIET 评分为 61 至 70 分",
    "ORIOLE QUIET 评分为 61 分？", "ORIOLE QUIET 评分为 61 分。另有说明。",
    "ORIOLE FAST 评分为 61 分", "ORIOLES QUIET 评分为 61 分",
])
def test_protected_ending_needs_an_exact_affirmative_countervalue(sentence):
    claim = u.visual_fact(_SCORE)
    assert not review.conflicts([claim, sentence], [claim])


@pytest.mark.parametrize("label,word", [
    ("ORIOLE · QUIET · 分类分", "ORIOLE QUIET 分类分"),
    ("ORIOLE · QUIET · 行", "ORIOLE QUIET 行"),
    ("ORIOLE · QUIET · 认", "ORIOLE QUIET 认"),
    ("ORIOLE · — · 评分", "ORIOLE 评分"),
    ("— · QUIET · 评分", "QUIET 评分"),
    ("ORIOLE QUIET 评分", "ORIOLE QUIET 评分"),
])
def test_protected_ending_does_not_supply_missing_boundaries(label, word):
    claim = label + ": 60 分"
    assert not review.conflicts([claim, word + "为 61 分"], [claim])


@pytest.mark.parametrize("reverse", [True, False])
def test_competing_field_boundaries_cancel_only_the_additional_veto(reverse):
    claim = "ORIOLE A · QUIET · 评分: 60 分"
    rival = "ORIOLE · A QUIET · 评分: 60 分"
    sentence = "ORIOLE A QUIET 评分为 60.00000000000000001 分。"
    for other in (claim, rival):
        source = [claim, sentence, other]
        if reverse:
            source.reverse()
        expected = {claim} if other == claim else set()
        assert review.conflicts(source, [claim]) == expected
        assert not review.conflicts(source, [claim], grouped=False)
        assert review.conflicts([claim, sentence], [claim], retained=[other]) == expected
        assert review.conflicts([claim, other], [claim], retained=[sentence]) == expected
    # Neither column reassignment nor a changed unit lifts the earlier exact-label veto.
    for other in (rival.replace("60", "61"), "ORIOLE A QUIET 评分为 61 %"):
        assert review.conflicts([claim, other], [claim]) == {claim}


@pytest.mark.parametrize("sentence,target", [(_EXPONENT, _FLOW), (_SPEED, _RPM), (_OTHER, _SCORE)])
@pytest.mark.parametrize("same", [False, True])
@pytest.mark.parametrize("blind", [False, True])
async def test_archive_counterreading_scoped_to_original_member_after_restore_and_publication(
        repo, sentence, target, same, blind):
    front, rear = _picture(width=2400, height=72), _picture(width=100)
    data = package(("front.png", front), ("rear.png", rear))
    url = IMAGE.replace(".png", ".zip")
    rec = adapters.Record(KEY, BRAND, "品牌愿景", "brand_vision", "# 品牌愿景\n\n说明", "official:brand_vision",
                          ".brand", facts={"description_images": [url]}, asset_urls=(url,))
    _prepare(repo, [rec], data)
    parent = repo.head().active
    metadata = {**repo.assets()[url], "mime": "application/zip"}
    repo.activate(repo.stage(parent, {}, assets={url: metadata}), parent)
    revision = repo.head().revision
    record = official_store.read(repo, KEY, revision, review=True)
    draft = dict(binding=record["binding"], processor="test", fragments=[], overview="")
    overview, *crops = knowledge_files.iter_fragments("front.png", front)
    rear_page, = knowledge_files.iter_fragments("rear.png", rear)
    assert crops and len({overview["image"], crops[0]["image"], rear_page["image"]}) == 3
    item = u.visual_fact(target)
    safe = u.visual_fact(_SAFE)

    @staged
    async def generate(op):
        if op.func is u.synthesize:
            return "前后两图各有测量说明"
        checking = getattr(op, "purpose", "") == "verify"
        image = op.keywords["image"] if checking else op.keywords["fragment"]["image"]
        facts = []
        if image:
            if image == overview["image"]:
                facts.append(target)
            else:
                facts.append(_SAFE)
                if (image != rear_page["image"]) == same and checking == blind:
                    facts.append(sentence)
        if checking:
            assert "ORIOLE" not in op.keywords["prompt"] and image
            return _blind(*facts)
        assert op.func is u.understand
        with patch.object(u.vision_model, "deep_complete", AsyncMock(return_value=_proposal(*facts))):
            return await op(None, 0)

    await official.interpret(repo, record, True, generate, draft, lambda: None, width=2)
    draft = official._restore(official._checkpoint(draft))
    assert official._valid_draft(draft, record)
    await official._review(repo, record, True, generate, draft, lambda: None, width=2)
    draft = official._restore(official._checkpoint(draft))
    assert official._valid_draft(draft, record)
    proofs = {KEY: set(draft["_proofs"])}
    copy = {k: v for k, v in draft.items() if not k.startswith("_")}
    official_store.publish(repo, Publisher(repo), revision, {KEY: copy}, lambda: False, proofs=proofs)
    repo.initialize(repo.path.parent / "no-seed")
    stored = repo.sources()[KEY]["understanding"]
    parts = [p for p in stored["fragments"] if p["url"] == url]
    assert len(parts) == len(crops) + 2 and all(p["summary"] for p in parts)
    assert {p["name"] for p in parts} == {"front.png", "rear.png"}
    assert "_counter" not in str(stored)
    if blind:
        assert_private_witness(repo, stored, sentence)
    else:
        assert sentence not in str(stored)
    with database.reader(repo.path) as db:
        assert reviews_cache.original(db, parts[0]["sha256"]) == data
    primary, = [p for p in parts if p["name"] == "front.png" and p["location"] == overview["location"]]
    assert (item in primary.get("automatic", [])) != same
    assert (item in primary.get("deferred", {})) == same
    assert (item in _body(repo)) != same and safe in _body(repo)
