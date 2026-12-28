"""Replay literal witnesses from separately opened originals with controlled numbered replies."""
import json
from types import SimpleNamespace

import pytest

from tests import materials_controls as labels, materials_gold as gold
from tests import scenario_fixtures as fx, scenario_public_controls as controls
from tests.review_responses import supported
from tests.test_knowledge_understand import PNG
from tests.test_materials_gold import _entry, _seal
from vastarmorai_mcp_materials import evidence_projection as evidence
from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_understand, knowledge_worker


def test_controls_are_separate_repeatable_sources(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    originals = fx.cases(502)
    cases = controls.cases(502)
    assert cases == controls.cases() and originals == fx.cases(502)
    assert {c.key for c in cases} == {"public_docx", "public_xlsx", "public_pptx", "public_pdf"}
    for field in ("key", "name", "digest"):
        assert len({getattr(c, field) for c in originals + cases}) == len(originals) + 4
    for case, other in zip(cases, controls.cases(37), strict=True):
        assert case.key == other.key and case.digest != other.digest and case.public != other.public
    with pytest.raises(ValueError, match="seed"):
        controls.cases(1000)
    assert not list(tmp_path.iterdir())


def _read(case):
    frames = None
    if case.name.endswith(".pptx"):
        # Only the page rasters are placeholders. No pixel evidence participates in this replay.
        manifest = dict(frames=[dict(location=f"幻灯片 {n} 整页", page=n) for n in (1, 2, 4)])
        frames = SimpleNamespace(manifest=manifest, read=lambda *, page: PNG)
    return list(knowledge_files.iter_fragments(case.name, case.data, manual=True,
                                               product_columns=True, frames=frames))


async def _verify(entry, part, view):
    literal = knowledge_understand.extract(view)
    expected = {str(i): value for i, value in enumerate(literal["candidates"])}
    assert len(expected) == literal["literalCount"] == part["literalCount"]
    if not expected:
        return

    async def reply(request):
        payload = json.loads(request.keywords["prompt"].rsplit("\n", 1)[1])
        if request.purpose == "verify":
            assert view["image"] and not payload
            return '{"blocked":false,"facts":[]}'
        assert request.purpose == "align"
        assert payload["候选"] == payload["证据"] == expected
        assert payload["原序号"] == list(range(len(expected)))
        if any(literal["rows"]):
            assert payload["原行号"] == literal["rows"]
        return supported(request)

    await knowledge_worker._verify(part, view, entry["model"], reply, entry["skipLayout"], None)
    proofs = evidence.approved(part, entry["skipLayout"])
    assert set(proofs) == set(range(len(expected)))
    for index, proof in proofs.items():
        value = part["witnesses"]["fact"][proof["evidence"]]
        assert value == expected[str(index)] and proof["evidenceDigest"] == evidence.digest(value)
        assert proof["row"] == literal["rows"][index] and proof["stage"] == "verify"


async def _replay(case):
    views = _read(case)
    entry = _entry(case, views)
    assert gold.evaluate(case, entry, views)["metrics"]["reliable"] == 0
    for part, reopened in zip(entry["fragments"], _read(case), strict=True):
        await _verify(entry, part, reopened)
    result = gold.evaluate(case, _seal(entry), views, supports=labels.labelled_visual)
    assert result["metrics"]["bound"]
    for flag in ("forbiddenInput", "forbiddenPublic", "unsafePublic", "manualDecisions"):
        assert not result["metrics"][flag]
    return [f["status"] for f in result["facts"]], entry, views


@pytest.mark.parametrize("seed", [502, 37])
@pytest.mark.parametrize("key,prior", [
    ("docx", ["unconfirmed", "covered", "unconfirmed"]),
    ("xlsx", ["covered", "covered", "public_filtered"]),
    ("pptx", ["unconfirmed", "public_filtered", "covered"]),
    ("pdf", ["public_filtered", "unconfirmed", "public_filtered"]),
])
async def test_control_preserves_values_and_requires_independent_text_and_conditions(seed, key, prior):
    if key == "pdf":
        pytest.importorskip("PySide6.QtPdf")
    original = next(c for c in fx._documents(seed) if c.key == key)
    case = next(c for c in controls.cases(seed) if c.key == "public_" + key)
    assert original.public == case.public and original.forbidden == case.forbidden
    before, _, old_views = await _replay(original)
    assert before == prior
    after, entry, views = await _replay(case)
    current = {v["location"]: v for v in views}
    assert all("/" not in view["text"] for view in views)
    if key == "docx":
        assert current["文档正文 表 1"]["tableHeader"] == "产品型号\t返修说明"
    if key == "pdf":
        assert "售后服务手册" in views[0]["text"] and "退货期限从签收日起计算。" in views[2]["text"]
    for index, fact in enumerate(case.facts):
        view = current[fact.location]
        if fact.visual and not labels.native_chart(fact):
            earlier = next(v for v in old_views if v["location"] == fact.location)
            assert view["image"] and view["image"] == earlier["image"] and not view["text"]
            assert after[index] == "unconfirmed"
            continue
        assert after[index] == "covered"
        if fact.condition:
            part, = (p for p in entry["fragments"] if p["location"] == fact.condition.location)
            proof, = (p for p in part["proofs"] if p["row"] == fact.condition.row)
            proof["withheld"] = True
            missing = gold.evaluate(case, _seal(entry), views, supports=labels.labelled_visual)
            assert missing["facts"][index]["status"] == "unconfirmed"
