"""A conflict is a read-time decision on approved evidence, never a new permanent veto."""

import json

import pytest

from tests.evidence_fixtures import reviewed
from tests.test_knowledge_files import _picture
from tests.test_knowledge_previews import _library, _search
from tests.test_knowledge_search import CONFIG, _entry
from tests.test_knowledge_store import _ID, _OTHER, _publish, _request, repo
from tests.test_preview_store import _allow
from vastarmorai_mcp_materials import knowledge, knowledge_metrics as metrics, knowledge_previews as previews
from vastarmorai_mcp_materials.config import load_server_config
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, create_mcp
from vastarmorai_service_manager.materials_sync import catalog, knowledge_store, preview_refs
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


_FULL = "ORIOLE · QUIET · 排量: +18.60 L/min"
_SHORT = "ORIOLE · — · 排量: +18.60 L/min"
_OTHER_VALUE = "ORIOLE QUIET 排量 = 18.61 L/min"
_QUERY = "ORIOLE 排量"
_SPECIFIC = "ORIOLE 工位在 QUIET 档的排量是多少"
_SIBLING = "辅助设备已校准"


def _image(*facts, location="图片 总览", manual=False, **fields):
    return _entry(facts, location=location, approved=list(facts), automatic=[] if manual else list(facts), **fields)


@pytest.mark.parametrize("link", ["=", " ＝ ", "为", " 为 "])
@pytest.mark.parametrize("number", ["+18.61", "−18.60", "-1.86e1", "1.861e+1", ".1861e2"])
def test_explicit_assignments_in_either_order_and_in_original_paragraphs(link, number):
    literal = f"ORIOLE QUIET 排量{link}{number} L/min"
    for text in (literal, f"试验记录\n{literal}。\n测试结束"):
        entries = _library(_image(_FULL), _entry([text], visual=False))
        for rows in (entries, dict(reversed(entries.items()))):
            assert knowledge._conflicts(rows) == {("本机", text), ("本机", _FULL)}
            for query in (_QUERY, _SPECIFIC, "核对原件 " + _QUERY):
                answer, candidates = _search(rows, query)
                assert not answer["results"] and not candidates
    assert metrics.veto_key(literal) != metrics.veto_key(_FULL.replace("+18.60", number))


@pytest.mark.parametrize("literal", [
    "ORIOLE QUIET 排量 = 1.86e1 L/min", "ORIOLE QUIET 排量 = 19 l/min", "ORIOLE QUIET 排量为 19 mL/min",
    "ORIOLE QUIET 排量 = 19", "ORIOLE QUIET 排量：19 L/min 的推断未经验证", "ORIOLE QUIET 排量为 19 L/min 左右",
    "ORIOLE QUIET 排量不为 19 L/min", "ORIOLE QUIET 排量约为 19 L/min", "ORIOLE QUIET 排量 ≈ 19 L/min",
    "ORIOLE QUIET 排量 != 19 L/min", "ORIOLE QUIET 排量 >= 19 L/min", "ORIOLE QUIET 排量 ≤ 19 L/min",
    "ORIOLE QUIET 排量 ≠ 19 L/min", "ORIOLE QUIET 排量 == 19 L/min", "ORIOLE QUIET 排量为 18-19 L/min",
    "ORIOLE QUIET 排量\t= 19 L/min", "ORIOLE FAST 排量为 19 L/min", "ORIOLE quiet 排量为 19 L/min",
    "另一工位 QUIET 排量为 19 L/min", "ORIOLE QUIET 进量为 19 L/min", "ORIOLE 排量为 19 L/min",
])
def test_no_false_assignments_or_inferred_labels(literal):
    entries = _library(_image(_FULL), _entry([literal]), _image(_OTHER_VALUE, dataset="异集"))
    assert not knowledge._conflicts(entries)


def test_field_boundaries_compound_word_and_heading_are_significant():
    entries = _library(_image("A1: 10 W"), _image("A1=14 W"),
                       _image("ORIOLE A · QUIET · 排量: 18 L/min"), _image("ORIOLE · A QUIET · 排量 = 19 L/min"),
                       _image("ORIOLE · QUIET · 行: 12 W"), _image("ORIOLE QUIET 行为 15 W"),
                       _entry(["甲工位\n低速排量为 5 L/min"]), _entry(["乙工位\n低速排量为 6 L/min"]))
    assert not knowledge._conflicts(entries)


def test_eligible_filter_cannot_hide_a_counterexample(monkeypatch):
    entries = _library(_image(_FULL), _image(_OTHER_VALUE))
    monkeypatch.setattr(knowledge._Selection, "eligible",
                        lambda self, item, accepts_record: item["id"] == next(iter(entries)))
    assert _search(dict(list(entries.items())[:1]), _QUERY)[0]["results"]
    assert not _search(entries, _QUERY)[0]["results"]


@pytest.mark.parametrize("label,crop", [
    ("图片 总览", "图片 局部 0,0,50,50"),
    ("PDF 第 2 页 第 1 段", "PDF 第 2 页 第 2 段"),
    ("网页插图 1 总览", "网页插图 1 局部 0,0,50,50"),
])
def test_disputed_anchor_retires_only_the_matching_automatic_alias(label, crop, monkeypatch):
    old = _image(_SHORT, location=crop)
    old["fragments"].extend(_image(_FULL, location=label)["fragments"])
    entries = _library(reviewed(old), _image(_OTHER_VALUE))
    owner = next(iter(entries))
    _, (prior,) = _search({owner: entries[owner]}, _QUERY, limit=1)
    assert previews.resolve(entries, prior) is None
    assert {(owner, 0), (owner, 1)} <= previews.blocked(entries)
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, **kw: pytest.fail("disputed frame"))
    for query in (_QUERY, "核对原件 " + _QUERY):
        reply, candidates = _search(entries, query)
        assert not candidates and not reply["results"]


@pytest.mark.parametrize("change", [
    {"manual": True}, {"location": "图片 第 2 帧 总览"}, {"name": "另一个成员"},
    {"sha256": "b" * 64}, {"url": "other"},
])
def test_identical_words_with_independent_support_are_preserved(change):
    first = _image(_FULL)
    first["fragments"].extend(_image(_SHORT, **change)["fragments"])
    entries = _library(reviewed(first), _image(_OTHER_VALUE))
    assert _search(entries, _QUERY)[0]["results"] == [{"content": _SHORT}]
    assert (next(iter(entries)), 1) not in previews.blocked(entries)


def test_automatic_abbreviation_cannot_displace_an_independent_human_or_reach_rereading(monkeypatch):
    abbreviation = _SHORT.replace("+18.60", "1.86e1")
    entries = _library(_image(abbreviation, _FULL, _SIBLING), _image(_OTHER_VALUE), _image(abbreviation, manual=True))
    first, _, human = entries
    assert knowledge.disputes(entries)[first, 0] == {_FULL, abbreviation}
    assert _search(entries, _QUERY)[1][0]["owner"] == human
    calls = []

    def verify(settings, revision, item, index, query, *, facts):
        assert facts == [0]
        calls.append(item["id"])
        return []

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", verify)
    reply, candidates = _search(entries, "核对原件 " + _QUERY)
    assert calls == [human] and reply["results"] == [{"content": _SIBLING}] and not candidates
    reply, _ = _search(entries, "核对原件 辅助设备")
    assert reply["results"] == [{"content": _SIBLING}] and calls == [human]


@pytest.mark.parametrize("alternative", [
    _SHORT.replace("18.60", "18.62"), _SHORT.replace("18.60", "-18.60"),
    _SHORT.replace("L/min", "l/min"), _SHORT.replace("ORIOLE", "OTHER"),
    _SHORT.replace("排量", "进量"), _FULL.replace("QUIET", "FAST"),
])
def test_no_alias_when_any_known_field_differs(alternative):
    entries = _library(_image(_FULL, alternative), _image(_OTHER_VALUE))
    assert knowledge.disputes(entries)[next(iter(entries)), 0] == {_FULL}


@pytest.mark.parametrize("separator", ["=", "为"])
async def test_replay_requires_a_fresh_conflict_check_and_both_mcp_representations_agree(repo, separator):
    data = _picture()
    item = _request(repo, data=data)
    item.update(_image(_SHORT, _FULL, dataset="第一组"), name="picture.png", related={})
    _publish(repo, item)
    intake = Intake(repo)
    _allow(intake)
    _, prior = _search(repo.snapshot().knowledge, _QUERY)
    before = repo.head().revision
    old, = preview_refs.register(intake, "test", "model", before, prior)
    assert preview_refs.register(intake, "test", "model", before, prior) == [old]
    assert preview_refs.Renderer().read(intake, "test", "model", old["ref"], "info", 0, 0)["width"] == 30

    text = _OTHER_VALUE.replace("=", separator)
    record = _request(repo, identifier=_OTHER, data=text.encode())
    record.update(name="note.txt", related={}, fragments=[dict(location="正文", visual=False, text=text, facts=[text])])
    _publish(repo, record)
    assert knowledge_store.original(repo, _ID)[0] == data
    assert knowledge_store.entry(repo, _ID)["fragments"][0]["approved"] == [_SHORT, _FULL]
    with pytest.raises(catalog.StaleRevision):
        preview_refs.Renderer().read(intake, "test", "model", old["ref"], "info", 0, 0)
    assert not preview_refs.register(intake, "test", "model", repo.head().revision, prior)
    mcp, _ = create_mcp(load_server_config(CONFIG, database=repo.path))
    for query in (_QUERY, _SPECIFIC, "核对原件 " + _QUERY):
        response = await mcp.call_tool(KNOWLEDGE_TOOL, {"query": query})
        assert json.loads(response.content[0].text) == response.structuredContent
        assert not response.structuredContent["results"]
