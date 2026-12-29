"""A change of visual field delimiters cannot revive a disputed reading."""

from pathlib import Path

import pytest

from tests.evidence_fixtures import reviewed
from tests.portable_materials import localize
from tests.review_responses import paired
from tests.fixtures.manual_preview import _library, _search
from tests.fixtures.manual_readings import _blind, _reading, _source
from tests.fixtures.manual_search import _entry
from tests.fixtures.manual_store import _ID, _publish, _request, repo
from vastarmorai_mcp_materials import database, knowledge, knowledge_metrics as metrics, knowledge_previews as previews
from vastarmorai_service_manager.materials_sync import backup, evidence_review, knowledge_decisions, ownership
from vastarmorai_service_manager.materials_sync import knowledge_retained, veto
from vastarmorai_service_manager.materials_sync import knowledge_store as store, knowledge_worker as worker
from vastarmorai_service_manager.materials_sync.knowledge_understand import visual_fact


OLD = "ORIOLE QUIET 排量：+18.60 L/min"
NEW = visual_fact(_reading())
QUERY = "ORIOLE 工位在 QUIET 档的排量是多少"


@pytest.mark.parametrize("unit,first,second", [
    ("FPS", "60", "65"), ("tokens/s", "1.2e3", "1.3e3"), ("L/min", ".60", ".61"),
    ("秒", "11", "13"), ("kPa", "−.9E+2", "+.9E+2"), ("N · m", "-10.40", "-10.41"),
    ("次 · 人⁻¹ · 时⁻¹", "5e-3", "5e-2"), ("r.p.m.", "99", "100"),
])
def test_five_field_dispute_rejects_current_and_replayed_references(unit, first, second):
    original = visual_fact(_reading(value=first, unit=unit))
    changed = visual_fact(_reading(value=second, unit=unit))
    assert metrics.is_reading(original) and metrics.is_reading(changed)
    assert not metrics.is_reading(changed.replace(" · ", " ", 2))
    entries = _library(_entry([original], approved=[original]))
    _, (earlier,) = _search(entries, QUERY)
    for other in (changed, changed.replace(" · ", " ", 2)):
        updated = _library(_entry([original], approved=[original]), _entry([other], approved=[other]))
        assert knowledge._conflicts(updated) == {("本机", original), ("本机", other)}
        assert previews.resolve(updated, earlier) is None
        reply, candidates = _search(updated, QUERY)
        assert not candidates and not reply["results"]


@pytest.mark.parametrize("caption", [
    "ORIOLE QUIET 排量: 65 FPS", "ORIOLE · QUIET 排量: 65 FPS", "— · — · —: 65",
    "ORIOLE · QUIET · 排量: 范围 FPS", "ORIOLE · QUIET · 排量: 1e+ FPS", "ORIOLE · · 排量: 65 FPS",
    "ORIOLE · QUIET · 排量: 65 FPS\n备注", "ORIOLE · QUIET · 排量: 65\tFPS", "工位共有 65 个部件",
])
def test_non_measurement_captions_do_not_define_a_unit(caption):
    assert not metrics.is_reading(caption)


def test_partial_readings_keep_field_boundaries_and_conflicts_without_guessing_units():
    first = visual_fact(_reading(condition="", unit="", value="65"))
    second = visual_fact(_reading(condition="", unit="", value="66"))
    assert metrics.reading_parts(first) == ("ORIOLE", "", "排量", "65", "")
    assert metrics.veto_key(first) == metrics.veto_key("ORIOLE 排量: 65")
    assert metrics.visual_key(first) != metrics.visual_key(visual_fact(_reading(subject="", condition="ORIOLE",
                                                                               unit="", value="65")))
    assert knowledge._conflicts(_library(_entry([first, second]))) == {("本机", first), ("本机", second)}


def test_conflict_checks_do_not_expand_public_unit_permissions():
    values = [visual_fact(_reading(value=value, unit="次 / (人 · 时)")) for value in ("5", "6")]
    rows = _library(*(_entry([value]) for value in values))
    assert knowledge._conflicts(rows) == {("本机", value) for value in values}
    assert all(not knowledge._public(value) for value in values)


def test_new_units_only_compare_matching_labels_under_an_independent_reading():
    reference = visual_fact(_reading(value="6.0e1", unit="FPS"))
    unrelated = [
        visual_fact(_reading(value="61", unit="fps")),
        visual_fact(_reading(condition="quiet", value="61", unit="FPS")),
        visual_fact(_reading(subject="OTHER", value="61", unit="FPS")),
        visual_fact(_reading(value="60", unit="FPS")),
        "ORIOLE QUIET 排量: 65 FPS 的推断未经验证", "说明: 12 个项目已归档", "说明: 13 个项目已归档",
    ]
    rows = _library(_entry([reference]), _entry(unrelated),
                    _entry([reference.replace("6.0e1", "65")], dataset="另一批"))
    assert not knowledge._conflicts(rows)
    different_subjects = [
        visual_fact(_reading(subject="ORIOLE A", value="60", unit="FPS")),
        visual_fact(_reading(condition="A QUIET", value="61", unit="FPS")),
    ]
    assert not knowledge._conflicts(_library(*(_entry([row]) for row in different_subjects)))
    paragraph = "说明\nORIOLE QUIET 排量：65 FPS。\n测试结束"
    rows = _library(_entry([paragraph]), _entry([reference]))
    assert knowledge._conflicts(rows) == {("本机", paragraph), ("本机", reference)}


def test_unrepresentable_exponent_does_not_abort_conflict_or_sibling_queries():
    readings = [visual_fact(_reading(value=f"{i}e" + "9" * 50, unit="Pa")) for i in (1, 2)]
    rows = _library(*(_entry([reading]) for reading in readings), _entry(["辅助设备已校准"]))
    assert knowledge._conflicts(rows) == {("本机", reading) for reading in readings}
    assert _search(rows, "辅助设备")[0]["results"][0]["content"] == "辅助设备已校准"


@pytest.mark.parametrize("value", ["+18.61", "-18.60", "−18.60"])
def test_cross_document_dispute_withdraws_previously_valid_picture(value):
    entries = _library(_entry([NEW], approved=[NEW]))
    reply, (earlier,) = _search(entries, QUERY)
    assert reply["results"][0]["content"] == NEW
    other = OLD.replace("+18.60", value)
    updated = _library(_entry([NEW], approved=[NEW]), _entry([other], approved=[other]))
    assert knowledge._conflicts(updated) == {("本机", NEW), ("本机", other)}
    assert previews.blocked(updated) == {(owner, 0) for owner in updated}
    assert previews.resolve(updated, earlier) is None
    reply, candidates = _search(updated, QUERY)
    assert not candidates and not reply["results"]


def test_compare_complete_readings_inside_legacy_paragraphs_without_dropping_headings():
    other = "另一份报告\n" + OLD.replace("18.60", "18.61") + "\n其余数据见附录"
    entries = _library(_entry([other]), _entry([NEW], approved=[NEW]))
    reply, candidates = _search(entries, QUERY)
    assert not candidates and not reply["results"]
    unrelated = _library(_entry(["甲工位\n低速排量: 5 L/min"]), _entry(["乙工位\n低速排量: 6 L/min"]))
    assert not knowledge._conflicts(unrelated)


@pytest.mark.parametrize("unit,first,second", [
    ("Hz", "48", "49"), ("FPS", "4.8e1", "4.9e1"), ("N · m", ".48", ".49"),
])
@pytest.mark.parametrize("legacy_image", [True, False])
def test_disputed_paragraph_and_standalone_picture_in_either_order(unit, first, second, legacy_image):
    query = "SPARROW 工位在 Morning 档的转速是多少"
    image, row = [visual_fact(_reading(subject="SPARROW", condition="Morning", metric="转速", unit=unit, value=n))
                  for n in (first, second)]
    if legacy_image:
        image = image.replace(" · ", " ", 2)
    else:
        row = row.replace(" · ", " ", 2)
    paragraph = f"试验说明\n{row}\n测试结束"
    entries = _library(_entry([image], approved=[image]), _entry([paragraph], visual=False))
    owner = next(iter(entries))
    _, (earlier,) = _search({owner: entries[owner]}, query)
    assert previews.resolve({owner: entries[owner]}, earlier) == {}
    for rows in (entries, dict(reversed(entries.items()))):
        assert knowledge._conflicts(rows) == {("本机", image), ("本机", paragraph)}
        assert previews.resolve(rows, earlier) is None
        reply, candidates = _search(rows, query)
        assert not candidates and not reply["results"]


def test_structured_paragraph_cannot_reassign_a_qualifier_or_cross_collections():
    image = "测点 A · 低速 · 扭矩: 12 N · m"
    row = "测点 · A 低速 · 扭矩: 13 N · m"
    legacy = "测点 A 低速 扭矩: 14 N · m"
    entries = _library(_entry([image], approved=[image]), _entry([f"说明\n{row}\n结束"], visual=False),
                       _entry([legacy], dataset="另一批"), _entry([legacy.replace("N · m", "N · M")]),
                       _entry([legacy.replace("低速", "高速")]))
    assert not knowledge._conflicts(entries)
    assert not previews.blocked(entries)


def test_dispute_key_preserves_scope_and_does_not_promote_a_reading():
    unrelated = [
        OLD.replace("QUIET", "FAST"), OLD.replace("排量", "进量"),
        OLD.replace("ORIOLE", "OTHER"), OLD.replace("L/min", "mL/min"),
    ]
    entries = _library(_entry([NEW, "测点 · 低速 · 功率: 2 mW"]),
                       _entry([fact.replace("18.60", "18.61") for fact in unrelated] + ["测点 低速 功率: 7 MW", OLD]),
                       _entry([OLD.replace("18.60", "18.61")], dataset="另一批"))
    assert not knowledge._conflicts(entries)
    assert metrics.visual_key(NEW) != metrics.visual_key(OLD)
    assert metrics.veto_key(NEW) == metrics.veto_key(OLD)
    assert metrics.veto_key("A · B · 力矩: 5 N · m") == "A B 力矩:5 N · m"
    assert metrics.veto_key("A · B\t\tC") == "A · B\t\tC"
    assert metrics.veto_key(NEW) != metrics.veto_key(OLD.replace("+", "-"))


async def test_legacy_reading_cannot_approve_structured_reading_or_vice_versa():
    for claim, confirmation in [(NEW, OLD), (OLD, _reading())]:
        decision = await evidence_review.verify(_source(), [claim], paired(_blind(confirmation)))
        assert decision[claim]


@pytest.mark.parametrize("rejected,changed", [(NEW, OLD), (OLD, NEW)])
def test_existing_rejections_override_human_and_automatic_carryover(rejected, changed):
    sibling = NEW.replace("QUIET", "FAST")
    part = {"location": "图", "text": "", "facts": [changed], "pending": [changed]}
    prior = {**part, "approved": [changed, sibling], "rejected": [rejected]}
    worker.preserve_review(part, prior)
    assert part["facts"] == part["approved"] == [sibling]
    assert not worker._candidates(part)
    with pytest.raises(ValueError, match="已处理"):
        worker.review({"fragments": [part]}, {"action": "approve", "fragment": 0, "fact": 0})


def _picture(repo, fact):
    item = _request(repo, fact=fact)
    item["fragments"][0].update(visual=True, pending=[], automatic=[fact])
    return reviewed(item)


def test_legacy_hold_also_removes_unresolved_alias_but_not_another_location():
    part = {"location": "图一", "pending": [NEW], "deferred": {NEW: "待复核"}}
    other = {**part, "location": "图二", "deferred": dict(part["deferred"])}
    item = {"id": _ID, "digest": "a" * 64, "fragments": [part, other]}
    old_key = store._hash([_ID, item["digest"], "图一", "ORIOLE QUIET 排量:+18.60 L/min"])
    assert store._remove(item, {old_key})
    assert not part["pending"] and not part["deferred"] and part["rejected"] == [NEW]
    assert other["pending"] == [NEW] and other["deferred"] == {NEW: "待复核"}
    assert not store._remove(item, {old_key})


@pytest.mark.parametrize("original,changed", [(OLD, NEW), (NEW, OLD)])
def test_rollback_restore_and_reimport_honor_both_rejection_formats(repo, original, changed):
    _publish(repo, _picture(repo, original))
    _, (old_ref,) = _search(repo.snapshot().knowledge, QUERY)
    before = repo.path.parent / "before"
    backup.export_database(repo.path, before)
    _publish(repo, _picture(repo, changed))
    item = _picture(repo, changed)
    worker.review(item, {"action": "revoke", "fragment": 0, "kind": "fact", "fact": 0})
    _publish(repo, item)
    holds = ownership.registration(repo.path)["knowledgeHolds"]
    revocation, = item["revoke"]
    keys = knowledge_decisions.revoke_keys(item, revocation)
    assert store._claims(item, "第一段", changed) < keys <= holds.keys()
    for label in {metrics.visual_key(changed), metrics.visual_key(OLD)}:
        assert store._hash([_ID, item["digest"], "第一段", label]) in keys

    def check(*, imported=False):
        snapshot = repo.snapshot().knowledge
        assert previews.resolve(snapshot, old_ref) is None
        part, = snapshot[_ID]["fragments"]
        assert part["facts"] == ["保留"] and "rejected" not in part
        assert set(part["approved"]) <= {"保留"} and not part.get("automatic")
        entry = store.entry(repo, _ID)
        private, = entry["fragments"]
        if imported:
            assert private["frameBlocked"] and original not in str(private) and changed not in str(private)
            with database.reader(repo.path) as db:
                assert keys <= veto.index(db).manual[knowledge_retained._original(entry)]
        else:
            assert private["rejected"] in ([original], [changed])

    check()
    repo.rollback()
    check()
    repo.rollback()
    check()
    localize(before, target=repo.path)
    before.replace(repo.path)
    repo.initialize(Path("missing"))
    check(imported=True)
    _publish(repo, _picture(repo, original))
    check()
    _publish(repo, _picture(repo, original.replace("QUIET", "FAST")))
    assert store.entry(repo, _ID)["fragments"][0]["approved"] == [original.replace("QUIET", "FAST")]
