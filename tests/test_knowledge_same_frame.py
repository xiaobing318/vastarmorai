"""Read-time checks for disputed automatic restatements and anchored statements."""

from copy import deepcopy
import json

import pytest

from tests.evidence_fixtures import reviewed
from tests.test_knowledge_assignment_conflicts import _FULL, _OTHER_VALUE, _QUERY, _image
from tests.test_knowledge_files import _picture
from tests.test_knowledge_previews import _library, _search
from tests.test_knowledge_search import CONFIG, _entry
from tests.test_knowledge_store import _ID, _OTHER, _publish, _request, repo
from tests.test_preview_store import _allow
from vastarmorai_mcp_materials import knowledge, knowledge_metrics, knowledge_previews, knowledge_readings
from vastarmorai_mcp_materials.config import load_server_config
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, create_mcp
from vastarmorai_service_manager.materials_sync import catalog, knowledge_store, preview_refs
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


_FLAT = "ORIOLE 排量: +18.60 L/min"
_SCORE = "ORIOLE · QUIET · 评分: 60 分"


@pytest.mark.parametrize("alias", [
    _FLAT, "ORIOLE 排量：1.86e1 L/min", "ORIOLE · — · 排量： +18.60 L/min",
    "ORIOLE · — · 排量:+18.60 L/min", "ORIOLE · — · 排量：+18.60 L/min",
    "ORIOLE · — · 排量:   +18.60 L/min", "ORIOLE · — · 排量: 18.600 L/min。",
])
def test_same_frame_alias_uses_one_disputed_owner_and_keeps_independent_evidence(alias, monkeypatch):
    first = _image(alias, location="图片 局部 0,0,50,50")
    first["fragments"].extend(_image(_FULL)["fragments"])
    entries = _library(reviewed(first), _entry([_OTHER_VALUE], visual=False), _image(alias, manual=True))
    owner, _, human = entries
    before = deepcopy(entries)
    calls = []

    def verify(settings, revision, item, index, query, *, facts):
        assert facts == [0]
        calls.append(item["id"])
        return []

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", verify)
    for rows in (entries, dict(reversed(entries.items()))):
        blocked = knowledge.disputes(rows)
        assert blocked[owner, 0] == {alias} and blocked[owner, 1] == {_FULL}
        assert (human, 0) not in blocked
        reply, candidates = _search(rows, _QUERY)
        assert reply["results"] == [{"content": alias}]
        assert [c["owner"] for c in candidates] == [human]
        assert not _search(rows, "核对原件 " + _QUERY)[0]["results"]
    assert calls == [human, human] and entries == before


@pytest.mark.parametrize("both", [True, False])
def test_multiple_full_anchors_do_not_supply_the_missing_condition(both):
    other = _FULL.replace("QUIET", "ALT")
    counters = [_OTHER_VALUE]
    if both:
        counters.append(_OTHER_VALUE.replace("QUIET", "ALT"))
    rows = _library(_image(_FULL, _FLAT, other), _entry(counters, visual=False))
    owner = next(iter(rows))
    assert knowledge.disputes(rows)[owner, 0] == {_FULL, _FLAT} | ({other} if both else set())
    assert _search(rows, _QUERY)[0]["results"] == ([] if both else [{"content": other}])


@pytest.mark.parametrize("change", [
    {"manual": True}, {"location": "图片 第 2 帧 总览"}, {"name": "独立成员"},
    {"sha256": "b" * 64}, {"url": "other"}, {"location": "未知位置"},
])
def test_flat_alias_is_not_a_global_veto(change):
    first = _image(_FULL)
    first["fragments"].extend(_image(_FLAT, **change)["fragments"])
    rows = _library(reviewed(first), _image(_OTHER_VALUE))
    assert (next(iter(rows)), 1) not in knowledge.disputes(rows)
    assert _search(rows, _QUERY)[0]["results"] == [{"content": _FLAT}]


@pytest.mark.parametrize("alternative", [
    "ORIOLE 排量: +18.63 L/min", "ORIOLE 排量: -18.60 L/min", "ORIOLE 排量: +18.60 l/min",
    "ORIOLES 排量: +18.60 L/min", "ORIOLE 总排量: +18.60 L/min", "ORIOLE FAST 排量: +18.60 L/min",
    "排量 ORIOLE: +18.60 L/min", "ORIOLE 排量: +18.60 L/min。仍需确认。",
])
def test_fields_must_match_in_order_and_value(alternative):
    rows = _library(_image(alternative, _FULL), _image(_OTHER_VALUE))
    assert knowledge.disputes(rows)[next(iter(rows)), 0] == {_FULL}


@pytest.mark.parametrize("metric,a,b,unit", [
    ("评分", "60", "61", "分"), ("评分", "80", "90", "%"), ("得分", "91", "92", "%"),
    ("功率变化", "12", "13", "W"), ("能耗变化", "1200", "1.3e3", "mWh"),
    ("温度变化", "7", "8", "℃"), ("总评分", "4", "5", "分"),
])
def test_one_tight_assertion_against_a_complete_independent_anchor(metric, a, b, unit):
    anchor = f"ORIOLE · QUIET · {metric}: {a} {unit}"
    for pattern in ["{}", "说明\n{}。\n测试结束"]:
        for value in (b, a + ".00"):
            sentence = pattern.format(f"ORIOLE QUIET {metric}为 {value} {unit}")
            rows = _library(_image(anchor), _entry([sentence], visual=False))
            expected = set() if value != b else {("本机", sentence), ("本机", anchor)}
            assert knowledge._conflicts(rows) == knowledge._conflicts(dict(reversed(rows.items()))) == expected
            assert not knowledge._conflicts(_library(_image(anchor), _entry([sentence], dataset="异集")))


@pytest.mark.parametrize("metric,phrase", [
    ("行", "行为 61 分"), ("认", "认为 61 分"), ("分", "分为 61 分"),
    ("分类分", "分类分为 61 分"), ("分类分", "分类分为多项 61 分"),
    ("评分", "评分不为 61 分"), ("评分", "评分约为 61 分"), ("评分", "评分 >= 61 分"),
    ("评分", "评分为 60 至 61 分"), ("评分", "评分为 61 %"), ("评分", "评分为 61 分。待检查。"),
])
def test_ambiguous_and_non_assertive_word_endings_stay_outside_the_join(metric, phrase):
    rows = _library(_image(_SCORE.replace("评分", metric)), _entry(["ORIOLE QUIET " + phrase]))
    assert not knowledge._conflicts(rows)


def test_no_inferred_anchor_from_flat_text_headings_or_ambiguous_slots():
    literal = "ORIOLE QUIET 评分为 61 分"
    for label in ("ORIOLE QUIET 评分: 60 分", "ORIOLE · FAST · 评分: 60 分"):
        assert not knowledge._conflicts(_library(_image(label), _entry([literal])))
    assert not knowledge._conflicts(_library(_image(_SCORE), _entry([literal.replace(" 评", "\n评")])))
    rows = _library(_image(_SCORE.replace("ORIOLE", "ORIOLE A")), _image(_SCORE.replace("QUIET", "A QUIET")),
                    _entry([literal.replace("QUIET", "A QUIET")]))
    assert not knowledge._conflicts(rows)
    # A flat legacy label also matches the incomplete row, so it has no unique interpretation.
    rows = _library(_image(_SCORE), _image("ORIOLE QUIET · — · 评分: 60 分"), _entry([literal]))
    assert not knowledge._conflicts(rows)


def test_comparison_does_not_change_the_blind_key_or_erase_decimal_spelling():
    variant = "SITE · — · 转速：−1.230e+3 r.p.m.！"
    assert knowledge_readings.comparison_parts(variant) == ("SITE", "", "转速", "−1.230e+3", "r.p.m.")
    assert knowledge_metrics.reading_parts(variant) is None
    assert knowledge_metrics.visual_key(variant).endswith("r.p.m.！")
    assert knowledge_readings.terminal_value("SITE 转速为 +1.23e3 rpm") == ("SITE 转速", "rpm", "+1.23e3")
    assert knowledge_readings.terminal_value("SITE 评分为 61 分") is None
    assert knowledge_readings.terminal_value("SITE 转速为 10 rpm。其他为 11 rpm") is None


@pytest.mark.parametrize("facts,text,query", [
    ([_FLAT, _FULL], _OTHER_VALUE, _QUERY),
    ([_SCORE], "ORIOLE QUIET 评分为 61 分", "ORIOLE 评分"),
])
async def test_old_candidate_cannot_be_resigned_after_a_counterexample(repo, facts, text, query):
    raw = _picture()
    item = _request(repo, data=raw)
    item.update(_image(*facts, dataset="第一组"), name="picture.png", related={})
    item["fragments"][0]["summary"] = "已读取的完整页面"
    _publish(repo, item)
    intake = Intake(repo)
    _allow(intake)
    _, prior = _search(repo.snapshot().knowledge, query)
    old, = preview_refs.register(intake, "local", "model", repo.head().revision, prior)
    record = _request(repo, identifier=_OTHER, data=text.encode())
    record.update(name="note.txt", related={}, fragments=[dict(location="正文", visual=False, text=text, facts=[text])])
    _publish(repo, record)
    assert knowledge_store.original(repo, _ID)[0] == raw
    part, = knowledge_store.entry(repo, _ID)["fragments"]
    assert part["approved"] == facts and part["summary"] == "已读取的完整页面"
    with pytest.raises(catalog.StaleRevision):
        preview_refs.Renderer().read(intake, "local", "model", old["ref"], "info", 0, 0)
    assert not any(knowledge_previews.resolve(repo.snapshot().knowledge, row) for row in prior)
    assert not preview_refs.register(intake, "local", "model", repo.head().revision, prior)
    mcp, _ = create_mcp(load_server_config(CONFIG, database=repo.path))
    for question in (query, "核对原件 " + query):
        response = await mcp.call_tool(KNOWLEDGE_TOOL, {"query": question})
        assert json.loads(response.content[0].text) == response.structuredContent
        assert not response.structuredContent["results"]
