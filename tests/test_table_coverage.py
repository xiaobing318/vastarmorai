"""Complete physical rows survive chunking, a review checkpoint and the public projection."""

import json
import time

import pytest

from tests.evidence_fixtures import accepted
from tests.document_inputs import workbook
from tests.review_responses import response, supported
from tests.fixtures.manual_search import _search
from tests.fixtures.manual_store import repo
from tests.fixtures.manual_tables import _fragments, _sheet
from tests.fixtures.manual_worker import drain, service, submit
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from tests.fixtures.website_review import _prepare, _publish, _request
from tests.fixtures.website_store import _MANUAL
from tests.fixtures.website_worker import worker, drain as finish
from vastarmorai_mcp_materials import evidence_projection, official_copies
from vastarmorai_service_manager.materials_sync import (
    adapters, knowledge_files, knowledge_store, knowledge_understand, knowledge_verify,
    knowledge_worker, official_understanding as official, reviews, xlsx,
)
from vastarmorai_service_manager.materials_sync.pipeline import assessment, contracts, progress, worksheet
from vastarmorai_service_manager.materials_sync.vision import _Pause


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
@pytest.mark.parametrize("header", [
    ("型号", "第1档功率(W)"), ("站点", "P99.9 延迟(ms)"), ("型号", "第3档流量(m3/h)"), ("温度(℃)",),
    ("设备", "P95"), ("延迟(ms)", "P50"), ("流量（L/min）",), ("压力[kPa]",), ("吞吐量(tokens/s)",),
    ("型号（含版本）", "状态"), ("site", "notice"),
])
def test_numbered_headers_and_single_column_units_follow_every_complete_row(header, suffix):
    rows = [tuple((f"Q{i:04d}", str(i))[-len(header):]) for i in range(1200)]
    parts = _fragments(suffix, [header, *rows])
    assert len(parts) > 1 and all(len(p["text"]) <= knowledge_files._MAX_TEXT for p in parts)
    assert [n for p in parts for n in p["rows"]] == list(range(2, len(rows) + 2))
    assert all(not p.get("unconfirmedRows") and not p["unreviewedText"] for p in parts)
    for p in parts:
        for value in p["candidates"]:
            title, body = value.splitlines()
            assert all(field in title for field in header) and body


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
@pytest.mark.parametrize("rows", [
    [("温度(℃)",), ("28（实测）",)],
    [("延迟(ms)",), ("16",)],
    [("型号（含版本）", "状态"), ("覆盆子(A)", "正常")],
    [("设备", "系列(A)"), ("Q2", "松柏(M)")],
])
def test_annotated_data_keeps_independent_column_headings(suffix, rows):
    part, = _fragments(suffix, rows)
    assert part["rows"] == [2] and not part["unconfirmedRows"]
    assert part["candidates"] == [part["text"]]


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_numbered_columns_keep_the_requested_unit_and_value(suffix):
    parts = _fragments(suffix, [("型号", "第1档功率(W)", "第2档功率(W)"), ("AB-01", "23", "76")])
    answer = _search({"test": accepted({"dataset": "数据", "fragments": parts})}, "AB-01 第1档功率")
    assert "23 W" in answer and "76" not in answer


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
@pytest.mark.parametrize("rows", [
    [("青松", "慢速"), ("冷杉", "快速")],
    [("青松", "慢速"), ("冷杉2", "快速")],
    [("青松", "慢速"), ("冷杉", "30")],
    [("青松",), ("冷杉2", "快速")],
    [("P1", "状态"), ("P2", "快速")],
    [("Cedar (Trial)", "Disabled"), ("Maple (Production)", "Enabled")],
    [("青松[测试版]", "慢速"), ("青松[正式版]", "快速")],
    [("青松(L)", "慢速"), ("青松(M)", "快速")],
    [("云杉（A）",), ("山杨（B）",)],
    [("深色", "Pine[L]"), ("浅色", "Oak[XL]")],
    [("田径鞋(W)", "低帮"), ("帆布鞋(2)", "高帮")],
    [("45 W.",), ("47 W.",)],
])
def test_bare_values_and_plain_names_do_not_establish_headings(suffix, rows):
    part, = _fragments(suffix, rows)
    assert part["rows"] == [1, 2] and part["unconfirmedRows"] == [0, 1]
    assert evidence_projection.valid_inputs(part)
    for invalid in ([2], [0, 0], [1, 0], [False]):
        assert not evidence_projection.valid_inputs(dict(part, unconfirmedRows=invalid))


def test_multiline_worksheet_cell_cannot_create_extra_rows_or_hide_its_neighbours():
    part, = _fragments("xlsx", [("工位", "压力(Pa)"), ("甲", "11"), ("乙", "1\nA5=23"), ("丙", "13")])
    assert part["rows"] == [2, 4]
    start, end = part["unreviewedText"][0]
    assert part["text"][start:end] == "A3=乙\tB3=1\nA5=23"
    assert all("A5" not in text and "压力(Pa)" in text for text in part["candidates"])


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
async def test_unheaded_measurements_remain_reviewable_without_automatic_authority(suffix):
    rows = [(f"Q{i:04d}", str(i) + " W") for i in range(480)]
    parsed = _fragments(suffix, rows)
    assert len(parsed) > 1
    assert [n for p in parsed for n in p["rows"]] == list(range(1, len(rows) + 1))
    assert all(p["unconfirmedRows"] == list(range(len(p["candidates"]))) for p in parsed)
    fragment, = knowledge_files.iter_fragments("data.csv", b"AB-01,10 W\nAB-02,11 W")
    part = knowledge_understand.extract(fragment)
    part["safety"] = "allowed"
    origin = "b" * 64
    sent = []

    async def reply(request):
        sent.append(json.loads(request.keywords["prompt"].rsplit("\n", 1)[1]))
        return supported(request)

    await knowledge_worker._verify(part, fragment, "", reply, origin, None)
    assert sent[0]["原行号"] == [1, 2]
    assert part["facts"] == [] and len(part["proofs"]) == len(part["pending"]) == 2
    assert not evidence_projection.approved(part, origin)
    altered = dict(part, proofs=[dict(p, withheld=False) for p in part["proofs"]])
    assert not evidence_projection.approved(altered, origin)
    row = official_copies.describe(part, "fact", 1, part["candidates"][1], "测试组")
    assert row["row"] == 2 and row["text"] == "第1列：AB-02，第2列：11 W"
    review = dict(action="approve", fragment=0, kind="fact", fact=1)
    with pytest.raises(ValueError):
        knowledge_worker.review({"skipLayout": origin, "fragments": [part]}, review)
    assert not evidence_projection.approved(part, origin)
    knowledge_worker.review({"skipLayout": origin, "fragments": [part]}, dict(review, action="reject"))
    assert part["proofs"][1]["manual"] == "rejected"


def test_multiline_cell_and_oversize_row_do_not_hide_the_next_complete_row():
    text = '工位,压力(Pa)\n甲,11\n乙,"断\n行"\n丙,12\n丁,' + "5" * 4200 + "\n戊,13\n"
    parts = [knowledge_understand.extract(f) for f in knowledge_files.iter_fragments("test.csv", text.encode())]
    assert [n for p in parts for n in p["rows"]] == [2, 5, 7]
    assert [f for p in parts for f in p["candidates"]] == [
        "工位\t压力(Pa)\n甲\t11", "工位\t压力(Pa)\n丙\t12", "工位\t压力(Pa)\n戊\t13"]
    assert all(p["unreviewedText"] for p in parts if "断" in p["text"] or "555" in p["text"])


@pytest.mark.parametrize("label", ["仪表", "测量记录 行 7–8"])
async def test_sheet_windows_use_cell_addresses_in_prompts_and_admin_only(label, monkeypatch):
    rows = [["B4=扭矩\nB999=示例\tC998=备注"], ["A9=力臂 12 mm"],
            ["D724=力臂 10 mm"], ["B1048576=力臂 9 mm"]]
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", len("\n".join(row[0] for row in rows[:2])))
    name = f"工作表 {label}"
    parts = list(knowledge_files.table_parts(rows, name, addresses=True))
    assert len(parts) == 2
    captured = []

    async def complete(_client, _slot, prompt, *_args, **_kwargs):
        captured.append(json.loads(prompt.rsplit("\n", 1)[1])["位置"])
        if len(captured) % 2:
            return '{"validity":"valid"}'
        return '{"summary":"设备尺寸记录","blocked":false,"facts":[],"uncertain":""}'

    monkeypatch.setattr(knowledge_understand.vision_model, "deep_complete", complete)
    sealed = []
    for position, table, image, records in parts:
        view = dict(location=position, sheetName=table.sheet, text=table.text, image=image, records=records,
                    tableHeader=table.header, tableOmissions=[list(span) for span in table.omissions])
        assert await assessment.screen(None, 0, view) == "valid"
        sealed.append(await knowledge_understand.understand(None, 0, view))
    originals = [f"{name} 行 1–2", f"{name} 行 3–4"]
    expected = [f"{name} 行 4–9", f"{name} 行 724–1048576"]
    assert captured == [s for s in expected for _ in range(2)]
    assert [part["location"] for part in sealed] == originals
    prompt, _ = knowledge_understand.synthesis_prompt(sealed)
    assert all(s in prompt for s in expected)
    admin = [part.copy() for part in sealed]
    worksheet.annotate(admin)
    assert [part.pop("sourceLocation") for part in admin] == expected
    assert admin == sealed


@pytest.mark.parametrize("text", [
    "A10=甲\nA7=乙", "A10=甲\tB99=乙\nA11=丙", "A10=甲\nA10=乙", "A4=甲\nA1048577=乙",
    "A2=甲\nA3=乙\nB90=备注", "A7=甲\n残缺", "",
])
def test_ambiguous_sheet_boundaries_only_display_ordinals(text):
    part = dict(location="工作表 台账 行 4–5", sheetName="台账", text=text, unreviewedText=[])
    assert worksheet.source_location(part) == "工作表 台账 非空行序号 4–5"
    assert worksheet.source_location(dict(part, location="CSV 行 4–5")) == "CSV 行 4–5"
    assert worksheet.source_location(dict(part, location="工作表 台账")) == "工作表 台账"
    assert worksheet.source_location(dict(part, location="工作表 台账 行 4–5 第 2 段")).endswith("非空行序号 4–5 第 2 段")


def test_sheet_windows_require_retained_boundaries_and_keep_long_range_labels():
    part = dict(location="工作表 " + "试验" * 15 + " 行 8–9", sheetName="试验" * 15,
                text="B95432=甲\nC1032157=乙", summary="项目清单")
    assert worksheet.source_location(part).endswith("非空行序号 8–9")
    assert worksheet.source_location(dict(part, unreviewedText=[[0, 3]])).endswith("非空行序号 8–9")
    assert worksheet.source_location(dict(part, location=None)) == ""
    part["unreviewedText"] = []
    assert worksheet.source_location(part).endswith("行 95432–1032157")
    short = worksheet.excerpt_location(part)
    assert len(short) == 32 and short.endswith("行 95432–1032157")
    prompt, _ = knowledge_understand.synthesis_prompt([part, part])
    assert prompt.count(short) == 2


def test_single_page_sheet_names_can_end_in_a_range():
    names = ["测量记录 行 7–8", "测量记录 行 9–10"]
    data = workbook((names[0], [[], ["参数", "读数"], [], ["扭矩", "16 Nm"]]),
                    (names[1], [[], ["参数", "读数"], [], ["扭矩", "43 Nm"]]))
    views = list(knowledge_files.iter_fragments("tables.xlsx", data, manual=True))
    assert [view["sheetName"] for view in views] == names
    for view, name, reading in zip(views, names, ["16 Nm", "43 Nm"], strict=True):
        label = "工作表 " + name
        assert reading in view["text"]
        assert view["location"] == worksheet.source_location(view) == label
        sealed = knowledge_understand.extract(view)
        worksheet.annotate([sealed])
        assert sealed.pop("sourceLocation") == label
        field = dict(locator=name + "!B4", scope="仪表", condition="", text=reading, fieldIndex=0)
        assert xlsx.located(field, sealed)["row"] == 4
        assert not xlsx.located(dict(field, locator="测量记录!B4"), sealed)
        sealed.pop("sheetName")
        assert worksheet.source_location(sealed) == label
        worksheet.annotate([sealed])
        assert "sourceLocation" not in sealed


@pytest.mark.parametrize("sparse", [False, True])
def test_unfinished_screening_resumes_only_if_model_location_is_unchanged(sparse, monkeypatch):
    part = dict(location="工作表 记录 行 1–2", sheetName="记录", text=f"A1=参数\nA{4 if sparse else 2}=扭矩",
                tableHeader=None, image=None)
    position = contracts.Position("manual", "table", 1)
    with monkeypatch.context() as legacy:
        legacy.setattr(contracts, "source_location", lambda view: view["location"])
        prior = position.fingerprint([part])
    saved = dict(input=prior, validity="valid", confirm=True, actualByStage={"validity": "low"})
    restored = progress.restore({"_readings": {"1": saved}}, position, [part])
    assert restored == ({"input": position.fingerprint([part]), "actualByStage": {}} if sparse else saved)
    assert saved["confirm"]


def _start(repo, runner, source, data, name="report.csv"):
    if source == "official":
        url = ORIGIN + "/static/upload/" + name
        record = adapters.Record(_MANUAL, ORIGIN + "/Manual/", "说明", "user_manual", "# 说明",
                                 "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                                 asset_urls=(url,), source_only=True)
        _prepare(repo, [record], data)
        official.request(runner.scheduler, repo.head().revision)
    else:
        submit(runner.queue, data, name)


@pytest.mark.parametrize("source", ["knowledge", "official"])
@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
@pytest.mark.parametrize("cells", [
    [("青松", "慢速"), ("冷杉2", "快速")],
    [("P1", "慢速"), ("P2", "快速"), ("P3", "低速")],
    [("青松（试用版）", "不支持"), ("青松（正式版）", "支持")],
    [("青松（ECO）", "慢速"), ("青松（TURBO）", "快速")],
    [("夹克(S)", "蓝色"), ("风衣(M)", "黑色")],
], ids=["mixed", "consecutive", "editions", "settings", "sizes"])
async def test_uncertain_columns_keep_the_original_position_but_cannot_be_approved(
        repo, monkeypatch, source, suffix, cells):
    test_service = service.__wrapped__(repo, monkeypatch)
    runner, probe = worker.__wrapped__(test_service) if source == "official" else test_service
    data = _sheet(cells) if suffix == "xlsx" else "\n".join(",".join(row) for row in cells).encode()
    values = [f"A{i}={left}\tB{i}={right}" if suffix == "xlsx" else f"{left}\t{right}"
              for i, (left, right) in enumerate(cells, 1)]
    reviewed = []

    async def generate(_probe, operation, _cancelled):
        if operation.purpose == "validity":
            return "valid"
        if operation.purpose == "understand":
            fragment = operation.keywords["fragment"]
            return {**knowledge_understand.extract(fragment), "summary": "设备资料", "safety": "allowed"}
        if operation.purpose == "synthesize":
            return "设备说明"
        assert operation.purpose == "align"
        payload = json.loads(operation.keywords["prompt"].rsplit("\n", 1)[1])
        reviewed.extend(zip(payload["原行号"], payload["候选"].values(), strict=True))
        return supported(operation)

    monkeypatch.setattr(runner.vision, "generate", generate)
    _start(repo, runner, source, data, "report." + suffix)
    await (finish if source == "official" else drain)(runner, probe)
    assert reviewed == list(enumerate(values, 1))
    if source == "official":
        private, = repo.sources()[_MANUAL]["understanding"]["fragments"]
        rows = [r for r in reviews.listing(repo)["items"] if r["path"] == _MANUAL]
        assert len(rows) == len(cells) and all(r["status"] == "pending" for r in rows)
        selected, = [r for r in rows if cells[1][0] in r["text"]]
        assert selected["text"] == "第1列：" + values[1].replace("\t", "，第2列：")
        head = repo.head()
        with pytest.raises(ValueError):
            _publish(repo, _request(repo, "approve", selected["id"]))
        assert repo.head() == head
        visible = repo.snapshot().official.get(_MANUAL, {})
        assert all(name not in repo.snapshot().documents[_MANUAL] for name, _ in cells)
    else:
        item, = knowledge_store.list_entries(repo)
        private, = knowledge_store.entry(repo, item["id"])["fragments"]
        assert item["pending"] == len(cells)
        runner.queue.enqueue([item["id"]], repo.head().revision, "approve", fragment=0, fact=1, kind="fact")
        await drain(runner, probe)
        assert knowledge_store.list_entries(repo)[0]["pending"] == len(cells)
        assert any(job["status"] == "failed" for job in runner.queue.status())
        visible = repo.snapshot().knowledge[item["id"]]
    assert private["unconfirmedRows"] == list(range(len(cells))) and private["rows"] == list(range(1, len(cells) + 1))
    assert all(proof["withheld"] for proof in private["proofs"])
    assert not any(part.get("facts") or part.get("factRefs") for part in visible.get("fragments", ()))


@pytest.mark.parametrize("source", ["knowledge", "official"])
@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
async def test_explicit_headings_and_independent_original_allow_only_the_selected_row(
        repo, monkeypatch, source, suffix):
    test_service = service.__wrapped__(repo, monkeypatch)
    runner, probe = worker.__wrapped__(test_service) if source == "official" else test_service
    rows = [("型号", "状态"), ("青松", "慢速"), ("冷杉", "快速")]
    data = _sheet(rows) if suffix == "xlsx" else "\n".join(",".join(row) for row in rows).encode()

    async def generate(_probe, operation, _cancelled):
        if operation.purpose == "validity":
            return "valid"
        if operation.purpose == "understand":
            fragment = operation.keywords["fragment"]
            return {**knowledge_understand.extract(fragment), "summary": "设备资料", "safety": "allowed"}
        if operation.purpose == "synthesize":
            return "设备说明"
        assert operation.purpose == "align"
        payload = json.loads(operation.keywords["prompt"].rsplit("\n", 1)[1])
        assert payload["原行号"] == [2, 3] and payload["候选"] == payload["证据"]
        return response((0, 0, "uncertain"), (1, 1, "uncertain"))

    monkeypatch.setattr(runner.vision, "generate", generate)
    _start(repo, runner, source, data, "report." + suffix)
    await (finish if source == "official" else drain)(runner, probe)
    if source == "official":
        private, = repo.sources()[_MANUAL]["understanding"]["fragments"]
        selected, = [r for r in reviews.listing(repo)["items"] if r["path"] == _MANUAL and r.get("row") == 3]
        assert not selected.get("error")
        _publish(repo, _request(repo, "approve", selected["id"]))
        visible = repo.snapshot().official[_MANUAL]
        document = repo.snapshot().documents[_MANUAL]
        assert "原始行 3" in document and "冷杉" in document and "青松" not in document
    else:
        item, = knowledge_store.list_entries(repo)
        private, = knowledge_store.entry(repo, item["id"])["fragments"]
        assert item["pending"] == 2
        runner.queue.enqueue([item["id"]], repo.head().revision, "approve", fragment=0, fact=1, kind="fact")
        await drain(runner, probe)
        assert knowledge_store.list_entries(repo)[0]["pending"] == 1
        visible = repo.snapshot().knowledge[item["id"]]
    assert not private.get("unconfirmedRows") and private["rows"] == [2, 3]
    result, = visible["fragments"]
    value = private["candidates"][1]
    assert "型号" in value and "状态" in value and "冷杉" in value and "快速" in value
    assert result["facts"] == [value]
    assert result["factRefs"] == [dict(index=1, row=3, digest=evidence_projection.digest(value))]


@pytest.mark.parametrize("source", ["knowledge", "official"])
@pytest.mark.parametrize("heading", [True, False])
@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
async def test_long_table_resumes_at_next_review_batch_and_keeps_only_supported_physical_row(
        repo, monkeypatch, source, heading, suffix):
    lines = ["型号,第1档功率(W)"] if heading else []
    for i in range(108):
        label = f"Q{i:04d}设备" + "仅用标准环境" * 8
        lines.append(f"{label},{i+11}" if heading else f"{label}的额定功率为 {i+11} W。")
    if suffix == "xlsx":
        lines = [value for i, row in enumerate(lines) for value in (("", row) if i % 5 == 1 else (row,))]
        data = _sheet([row.split(",") for row in lines])
    else:
        data = "\n".join(lines).encode()
    name = f"report.{suffix}"
    views = list(knowledge_files.iter_fragments(name, data))
    assert len(views) >= 2
    all_rows = [i for i, row in enumerate(lines, 1) if row and (i > 1 or not heading)]
    second_rows = knowledge_understand.extract(views[1])["rows"]
    if suffix == "xlsx":
        assert worksheet.source_location(views[1]) == f"工作表 记录 行 {second_rows[0]}–{second_rows[-1]}"
    target = second_rows[len(second_rows) // 2]
    test_service = service.__wrapped__(repo, monkeypatch)
    runner, probe = worker.__wrapped__(test_service) if source == "official" else test_service
    vision = runner.vision
    acknowledged, paused = [], []

    async def generate(_probe, operation, _cancelled):
        if operation.purpose == "validity":
            return "valid"
        if operation.purpose == "understand":
            fragment = operation.keywords["fragment"]
            return {**knowledge_understand.extract(fragment), "summary": "设备资料", "safety": "allowed"}
        if operation.purpose == "synthesize":
            return "设备说明"
        assert operation.purpose == "align"
        payload = json.loads(operation.keywords["prompt"].rsplit("\n", 1)[1])
        numbers = payload["原行号"]
        assert payload["候选"] == payload["证据"]
        if acknowledged and not paused:
            paused.extend(numbers)
            raise _Pause
        acknowledged.extend(numbers)
        return response(*((i, i, "supported" if n == target else "uncertain") for i, n in enumerate(numbers)))

    monkeypatch.setattr(vision, "generate", generate)
    _start(repo, runner, source, data, name)
    with pytest.raises(_Pause):
        await (finish if source == "official" else drain)(runner, probe)
    assert paused and acknowledged
    if source == "official":
        await finish(official.OfficialWorker(vision), probe)
        visible = repo.snapshot().official[_MANUAL]
        private = repo.sources()[_MANUAL]["understanding"]
        assert f"原始行 {target}" in repo.snapshot().documents[_MANUAL]
    else:
        await drain(knowledge_worker.KnowledgeWorker(vision), probe)
        item, = knowledge_store.list_entries(repo)
        visible = repo.snapshot().knowledge[item["id"]]
        private = knowledge_store.entry(repo, item["id"])
    assert sorted(acknowledged) == all_rows
    assert [p["row"] for f in private["fragments"] for p in f["proofs"]] == all_rows
    hit, = [f for f in visible["fragments"] if f.get("facts")]
    ref, = hit["factRefs"]
    value, = hit["facts"]
    assert ref["row"] == target and ref["digest"] == evidence_projection.digest(value)
    assert ref["index"] == second_rows.index(target)
    if suffix == "xlsx":
        expected = "\t".join(f"{col}{target}={cell}" for col, cell in zip("AB", lines[target - 1].split(",")))
        assert expected in value
        assert worksheet.source_location(private["fragments"][1]) == worksheet.source_location(views[1])
    else:
        assert lines[target - 1].replace(",", "\t") in value
    if source == "knowledge":
        prompt, image, count = knowledge_verify._prepare(repo, dict(
            id=item["id"], revision=repo.head().revision, stamp=visible["stamp"],
            facts=[ref], index=1, query="设备的功率", deadline=time.monotonic() + 15))
        assert image is None and count == 1
        assert json.loads(prompt.rsplit("\n", 1)[1])["原文"] == value
