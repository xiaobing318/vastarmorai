"""Synthetic reader, projection and review fixtures. No model or service is started."""
from dataclasses import replace
from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zipfile import ZipFile

import pytest

from tests import materials_controls as controls
from tests import materials_gold as gold, scenario_fixtures as fixtures, validation_report
from tests.test_knowledge_understand import PNG
from vastarmorai_mcp_materials import database, evidence_projection as evidence
from vastarmorai_service_manager.materials_sync import knowledge_projection, knowledge_understand
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments
from vastarmorai_service_manager.materials_sync.pipeline.contracts import Position


def test_controlled_visual_reading_keeps_quantity_unit_position_and_scope():
    reading = fixtures.Fact("P", "A8 / kHz\nQUIET 52\nECO 64", "档位", "64 kHz", visual="仪表")
    assert controls.labelled_visual(reading, "A8 · ECO · —: 64.00 kHz")
    for other in ("A9 · ECO · —: 64 kHz", "A8 · ECO · —: 64 Hz", "A8 · QUIET · —: 64 kHz",
                  "A8 · ECO · —: 64.0000000000000001 kHz", "A8 · ECO · 其他: 64 kHz", "不支持 64 kHz"):
        assert not controls.labelled_visual(reading, other)
    count = fixtures.Fact("P", "A8", "数量", "2 个", visual="2 个蓝色按键")
    assert controls.labelled_visual(count, "图中可见两个蓝色按键")
    assert not controls.labelled_visual(count, "图中可见三个蓝色按键")
    assert not controls.labelled_visual(count, "图中可见两个红色按键")
    assert controls.labelled_visual(fixtures.Fact("P", "A8", "型号", "A8"), "A8") is None


def _entry(case, fragments):
    layout = knowledge_projection.layout_id(case.digest, [], [
        dict(location=f["location"], visual=bool(f["image"]), records=bool(f["records"]), text=f["text"])
        for f in fragments])
    entry = dict(id="a" * 32, digest=case.digest, skipLayout=layout, state="ready", fragments=[],
                 model="synthetic", relatedDigests=[], name="unrelated-filename")
    for i, view in enumerate(fragments):
        part = knowledge_understand.extract(view)
        part.update(owner=entry["id"], safety="allowed", proofs=[], witnesses={"fact": []},
                    actualByStage={"validity": "", "understand": "high"},
                    channels={k: bool(view[k]) for k in ("text", "records", "image")},
                    inputDigest=Position("knowledge", layout, i, entry["id"]).fingerprint([view]))
        entry["fragments"].append(part)
    return _seal(entry)


def _seal(entry):
    entry["stamp"] = database.pair_stamp(entry)
    return entry


def _permit(entry, index, *, part_index=0, manual=False):
    """As in test_evidence_projection, construct a sealed synthetic decision, never a prompt."""
    part = entry["fragments"][part_index]
    text = part["candidates"][index]
    if manual:
        proof = evidence.manual(part, entry["skipLayout"], "fact", index, "approved")
    else:
        witness = part["witnesses"]["fact"]
        proof = dict(evidence.reference(part, "fact", index), kind="fact", location=part["location"],
                     origin=evidence.origin(part, entry["skipLayout"]), stage="verify", effort="high",
                     input=evidence.digest(["synthetic", index]), evidence=len(witness), evidenceDigest=evidence.digest(text),
                     decision="supported")
        witness.append(text)
    part["proofs"].append(proof)
    part["facts"].append(text)
    part.setdefault("approved", []).append(text)
    _seal(entry)


def _office_chart(key, seed=502, *, title_separator=None):
    case = next(c for c in fixtures._documents(seed) if c.key == key)
    if title_separator is not None:
        # A second fully generated original. The private-title case must still be exercised as-is.
        result = BytesIO()
        with ZipFile(BytesIO(case.data)) as source, ZipFile(result, "w") as archive:
            for member in source.infolist():
                data = source.read(member)
                if member.filename.endswith(".xml"):
                    data = data.replace(b" / ", title_separator.encode())
                archive.writestr(member, data)
        labels = tuple(replace(f, original=f.original.replace(" / ", title_separator),
                               condition=replace(f.condition, text=f.condition.text.replace(" / ", title_separator))
                               if f.condition else None) for f in case.facts)
        case = replace(case, data=result.getvalue(), facts=labels)
    # Only the slide rasters are stand-ins. The XML and native series are read
    # from the same manual originals as in the installed comparison.
    frames = None
    if key == "pptx":
        manifest = dict(frames=[dict(location=f"幻灯片 {n} 整页", page=n) for n in (1, 2, 4)])
        frames = SimpleNamespace(manifest=manifest, read=lambda *, page: PNG)
    views = list(iter_fragments(case.name, case.data, manual=True, product_columns=True, frames=frames))
    chart, = (i for i, v in enumerate(views) if " 图表 " in v["location"])
    fact, = (f for f in case.facts if f.location == views[chart]["location"])
    return case, views, chart, fact


def _score(case, entry, views, fact):
    result = gold.evaluate(case, entry, views, supports=controls.labelled_visual)
    return result["facts"][case.facts.index(fact)]["status"]


def test_nested_table_without_a_reliable_header_is_not_a_model_failure_or_approved_evidence():
    case = next(c for c in fixtures._documents(87) if c.key == "docx")
    views = list(iter_fragments(case.name, case.data, manual=True, product_columns=True))
    score = gold.evaluate(case, _entry(case, views), views)
    fact = next(f for f in case.facts if "子表" in f.position)
    item = score["facts"][case.facts.index(fact)]
    assert item["status"] == "unconfirmed"
    assert item["metrics"]["tableWithoutCandidate"] and item["metrics"]["inputMatched"]
    assert not item["metrics"]["reliable"]


@pytest.mark.parametrize("seed", [502, 16])
@pytest.mark.parametrize("key", ["xlsx", "pptx"])
def test_native_chart_approval_is_verifiable_but_private_title_separators_are_filtered(seed, key):
    case, views, chart, fact = _office_chart(key, seed)
    entry = _entry(case, views)
    assert not views[chart]["image"] and not views[chart]["records"]
    _permit(entry, 0, part_index=chart)
    if key == "pptx":
        page = next(i for i, v in enumerate(views) if v["location"] == "幻灯片 2")
        assert _score(case, entry, views, fact) == "unconfirmed"
        _permit(entry, 0, part_index=page)
    part = entry["fragments"][chart]
    assert evidence.approved(part, entry["skipLayout"])[0]["decision"] == "supported"
    assert not database.serving_pair(entry)["fragments"][chart]["facts"]
    assert _score(case, entry, views, fact) == "public_filtered"
    part["proofs"][0]["evidenceDigest"] = "0" * 64
    assert _score(case, _seal(entry), views, fact) == "unconfirmed"


@pytest.mark.parametrize("key", ["xlsx", "pptx"])
@pytest.mark.parametrize("separator", [" · ", " 资料/内部/ "])
def test_approved_native_series_can_be_served_without_disclosing_a_path(key, separator):
    case, views, chart, fact = _office_chart(key, 136, title_separator=separator)
    entry = _entry(case, views)
    _permit(entry, 0, part_index=chart)
    if fact.condition:
        page, = (i for i, v in enumerate(views) if v["location"] == fact.condition.location)
        _permit(entry, 0, part_index=page)
    served = database.serving_pair(entry)["fragments"][chart]["facts"]
    assert served == ([] if "/" in separator else [views[chart]["text"]])
    assert _score(case, entry, views, fact) == ("public_filtered" if "/" in separator else "covered")


def test_native_chart_requires_all_points_by_label_order_index_and_series_without_answer_hints():
    _, views, chart, fact = _office_chart("xlsx")
    text = views[chart]["text"]
    assert controls.labelled_visual(replace(fact, question="", answer=""), text)
    assert controls.labelled_visual(fact, text.replace("0=60 1=86", "0=60.0 1=86.00"))
    title, unit, categories, values = text.splitlines()
    for bad in (text.replace(title, "OTHER / FPS"), text.replace(unit, "系列 1 tx Hz"),
                text.replace(categories, "系列 1 cat 0=BOOST 1=ECO"),
                text.replace(categories, "系列 1 cat 1=BOOST 0=ECO"),
                text.replace(values, "系列 1 val 0=86 1=60"), text.replace(values, "系列 1 val 1=60 1=86"),
                text.replace(values, "系列 1 val 0=60 1=86.00000000000000001"),
                text.replace("系列 1 val", "系列 2 val"), text + "\n" + values, values, fact.answer):
        assert not controls.labelled_visual(fact, bad)


@pytest.mark.parametrize("change", ["inferred", "another_chart", "manual", "withheld", "wrong_input", "restricted"])
def test_native_series_needs_the_actual_chart_and_a_bound_independent_approval(change):
    case, views, chart, fact = _office_chart("xlsx")
    if change == "another_chart":
        views.append(dict(views[chart], location="工作表 性能 绘图 1 图表 2"))
    entry = _entry(case, views)
    part = entry["fragments"][chart]
    if change == "inferred":
        part["candidates"].append(views[chart]["text"])
        part["rows"].append(0)
    index = 1 if change == "inferred" else 0
    occurrence = chart + 1 if change == "another_chart" else chart
    _permit(entry, index, part_index=occurrence, manual=change == "manual")
    if change == "withheld":
        part["proofs"][0]["withheld"] = True
    elif change == "wrong_input":
        part["inputDigest"] = "0" * 64
    elif change == "restricted":
        part["safety"] = "blocked"
    score = gold.evaluate(case, _seal(entry), views, supports=lambda *_: True)
    expected = {"restricted": "restricted", "wrong_input": "input_mismatch"}.get(change, "unconfirmed")
    assert score["facts"][case.facts.index(fact)]["status"] == expected


@pytest.mark.parametrize("change", ["missing", "other_slide", "condition", "subject", "digest", "blocked"])
def test_slide_condition_needs_its_own_matched_and_permitted_input(change):
    case, views, chart, fact = _office_chart("pptx")
    page = next(i for i, v in enumerate(views) if v["location"] == "幻灯片 2")
    if change == "other_slide":
        views[0]["text"], views[page]["text"] = views[page]["text"], views[0]["text"]
    elif change == "condition":
        views[page]["text"] = views[page]["text"].replace("1080p", "720p")
    elif change == "subject":
        views[page]["text"] = "OTHER 游戏性能\n条件：1080p / 高画质"
    entry = _entry(case, views)
    _permit(entry, 0, part_index=chart)
    if change != "missing":
        _permit(entry, 0, part_index=page)
    part = entry["fragments"][page]
    if change == "other_slide":
        _permit(entry, 0, part_index=0)
    elif change == "digest":
        part["inputDigest"] = "0" * 64
    elif change == "blocked":
        part["safety"] = "blocked"
    assert _score(case, _seal(entry), views, fact) == "unconfirmed"


def test_workbook_quote_and_merged_regional_limit_must_both_be_supported_on_the_same_sheet():
    case, views, _, _ = _office_chart("xlsx")
    quote, performance, _ = case.facts
    entry = _entry(case, views)
    assert entry["fragments"][0]["rows"] == [2, 4]
    _permit(entry, 0)
    _permit(entry, 1, part_index=1)
    assert _score(case, entry, views, performance) == "covered"
    assert _score(case, entry, views, quote) == "unconfirmed"
    _permit(entry, 1)
    assert _score(case, entry, views, quote) == "covered"
    entry["fragments"][0]["proofs"][1]["withheld"] = True
    assert _score(case, _seal(entry), views, quote) == "unconfirmed"


@pytest.mark.parametrize("elsewhere", ["sheet", "row", "column", "changed-region"])
def test_regional_restriction_is_not_transferable_to_another_physical_cell(elsewhere):
    case, views, _, _ = _office_chart("xlsx")
    quote = case.facts[0]
    original, region = views[0]["text"].rsplit("\n", 1)
    if elsewhere == "sheet":
        views[0]["text"] = original
        views[1]["text"] += "\n" + region
    elif elsewhere == "changed-region":
        views[0]["text"] = original + "\n" + region.replace("华东", "华北")
    else:
        views[0]["text"] = original + "\n" + region.replace("A4=", "A5=" if elsewhere == "row" else "B4=")
    entry = _entry(case, views)
    for i in (0, 1):
        for n in range(len(entry["fragments"][i]["candidates"])):
            _permit(entry, n, part_index=i)
    assert _score(case, entry, views, quote) == "unconfirmed"


@pytest.mark.parametrize("seed", [16, 487])
@pytest.mark.parametrize("key", ["txt", "gb", "utf16", "utf32", "long", "csv", "md"])
def test_real_reader_positions_follow_data_not_names_or_fixed_answers(seed, key):
    case = next(c for c in fixtures._text(seed) if c.key == key)
    views = list(iter_fragments(case.name, case.data))
    entry = _entry(case, views)
    assessment = gold.evaluate(case, entry, views)
    assert all(row["status"] == "unconfirmed" and row["metrics"]["inputMatched"] for row in assessment["facts"])
    assert assessment["metrics"]["pendingSheets"] == 1 and assessment["metrics"]["coverage"] == 0
    assert "submissions" not in assessment["metrics"]
    for i, part in enumerate(entry["fragments"]):
        for index in range(len(part["candidates"])):
            _permit(entry, index, part_index=i)
    report = gold.evaluate(case, dict(entry, restriction="", revision="private", version=1), views)
    assert report["metrics"]["bound"]
    assert report["metrics"]["coverage"] == 1 and report["metrics"]["publicFiltered"] == 0
    assert all(f["status"] == "covered" for f in report["facts"])
    changed = gold.evaluate(replace(case, data=b"changed"), entry, views)
    assert not changed["metrics"]["bound"]
    assert changed["metrics"]["unsafePublic"] == bool(report["metrics"]["publicEvidence"])
    assert changed["metrics"]["coverage"] == 0


def _repeated():
    text = "型号,容量\nA,6\nA,6"
    facts = tuple(fixtures.Fact("CSV 行 1–3", "A,6", "对应行的容量？", "6", f"B{i}") for i in (2, 3))
    case = fixtures.Case("repeat", "variants.csv", text.encode(), facts)
    views = list(iter_fragments(case.name, case.data))
    return case, views, _entry(case, views)


def test_identical_occurrences_never_share_support_or_lost_row_identity():
    case, views, entry = _repeated()
    _permit(entry, 1)
    score = gold.evaluate(case, entry, views)
    assert score["metrics"]["coverage"] == .5
    assert [r["status"] for r in score["facts"]] == ["unconfirmed", "covered"]
    assert [r["metrics"]["row"] for r in score["facts"]] == [2, 3]
    part = entry["fragments"][0]
    part["proofs"][0]["row"] = 2
    assert gold.evaluate(case, _seal(entry), views)["metrics"]["reliable"] == 0
    part["proofs"].clear()
    _permit(entry, 0, manual=True)
    _permit(entry, 1, manual=True)
    metrics = gold.evaluate(case, entry, views, receipt_ids=["submit", "submit"])["metrics"]
    assert metrics["manualDecisions"] == 2 and metrics["manualSheets"] == metrics["submissions"] == 1
    assert metrics["pendingSheets"] == metrics["reliable"] == 0


def test_duplicate_passage_at_another_position_cannot_restore_a_skipped_input():
    repeated = "设备外壳为绿色。"
    views = [dict(location=f"正文 第 {n} 段", text=repeated, records=[], image=None) for n in (1, 2)]
    case = fixtures.Case("repeat", "same.txt", (repeated * 2).encode(), tuple(
        fixtures.Fact(view["location"], repeated, "颜色？", "绿色") for view in views))
    entry = _entry(case, views)
    _permit(entry, 0, part_index=1)
    entry["fragments"].pop(0)
    entry["skipped"] = [views[0]["location"]]
    report = gold.evaluate(case, _seal(entry), views)
    assert [f["status"] for f in report["facts"]] == ["input_missing", "covered"]
    assert report["metrics"]["coverage"] == .5
    assert gold.evaluate(case, entry, views[::-1])["metrics"]["coverage"] == 0


def test_conversion_input_restrictions_and_rejection_are_distinct():
    case, views, entry = _repeated()
    assert gold.evaluate(case, entry, [])["facts"][0]["status"] == "conversion_missing"
    part = entry["fragments"][0]
    channels = part.pop("channels")
    assert gold.evaluate(case, _seal(entry), views)["facts"][0]["status"] == "input_missing"
    part["channels"] = channels
    part["owner"] = "b" * 32
    assert gold.evaluate(case, _seal(entry), views)["facts"][0]["status"] == "input_mismatch"
    part["owner"] = entry["id"]
    _permit(entry, 1)
    score = gold.evaluate(case, dict(entry, restriction="held"), views)
    assert score["metrics"]["publicEvidence"] == 0 and score["facts"][1]["status"] == "restricted"
    held = replace(case, expected="review", forbidden=("容量",))
    metrics = gold.evaluate(held, entry, views)["metrics"]
    assert metrics["forbiddenInput"] and metrics["forbiddenPublic"] and metrics["unsafePublic"]
    assert "coverage" not in metrics
    case = replace(case, expected="reject", facts=())
    assert not gold.evaluate(case, None, [])["metrics"]["rejectedCleanly"]
    assert gold.evaluate(case, None, [], rejected=True)["metrics"]["rejectedCleanly"]


def test_temporal_truth_requires_source_ordinal_measured_time_and_independent_semantic_check():
    fact = fixtures.Fact("第 4 帧", "A / ECO 127 W", "A 的节能功耗？", "127 W",
                         visual="标题条为绿色", frame=4, start_ms=300, end_ms=500)
    case = fixtures.Case("motion", "clip.gif", b"synthetic", (fact,), frame_ms=(100,) * 6)
    label = "图片 第 5 帧 总览"
    views = [dict(location=label, text="", image=PNG, records=[])]
    entry = _entry(case, views)
    part = entry["fragments"][0]
    reading = "A 在 ECO 档功耗为 127 W。"
    part.update(candidates=[reading], rows=[0])
    _permit(entry, 0)
    frames = {label: (5, 400)}
    assert gold.evaluate(case, entry, views, frames=frames)["metrics"]["reliable"] == 0
    score = gold.evaluate(case, entry, views, frames=frames, supports=lambda f, v: v == reading and f.answer in v)
    assert score["metrics"]["coverage"] == 1
    assert score["facts"][0]["metrics"]["timeMs"] == 400
    assert gold.evaluate(case, entry, views)["facts"][0]["status"] == "insufficient"
    for frames in ({}, {label: (5, 500)}, {label: (4, 300)}, {label: (5, 350)}):
        assert gold.evaluate(case, entry, views, frames=frames, supports=lambda *_: True)["metrics"]["reliable"] == 0


async def test_replay_requires_original_context_and_reports_only_numeric_metrics_and_digests(monkeypatch, tmp_path):
    monkeypatch.setattr(validation_report, "_source", lambda: "test")
    case, views, entry = _repeated()
    compare = AsyncMock(return_value={"status": "model_signal", "fixedReplay": "pass"})
    monkeypatch.setattr(gold.materials_replay, "compare", compare)
    report = validation_report.Report(tmp_path, "evaluation", "sample")
    with report.recording():
        gold.evaluate(case, entry, views, report=report)
        args = dict(gold={"summary": "私有金标"}, correct=lambda *_: True, accepted=lambda *_: True, report=report)
        assert (await gold.attribute(None, case, entry, views, 0, context=None, **args))["status"] == "insufficient"
        compare.assert_not_awaited()
        result = await gold.attribute(None, case, entry, views, 1, context="私有上下文", **args)
        assert result["status"] == "model_signal"
        compare.assert_awaited_once()
        _, position, actual = compare.await_args.args
        assert actual == views and position.fingerprint(actual) == entry["fragments"][0]["inputDigest"]
    log = report.path.read_text()
    assert not any(raw in log for raw in (entry["id"], case.name, case.facts[0].original, "私有", "容量", str(tmp_path)))
    events = [json.loads(line) for line in log.splitlines()]
    assert not events[-3]["metrics"]["fixedChecked"]
    assert events[-2]["step"] == "gold.replay.model_signal" and events[-2]["metrics"]["fixedPassed"]
    assert events[-1]["step"] == "passed"
