"""Complete physical rows survive chunking, a review checkpoint and the public projection."""

import json
import time

import pytest

from tests.evidence_fixtures import accepted
from tests.review_responses import response, supported
from tests.test_knowledge_search import _search
from tests.test_knowledge_store import repo
from tests.test_knowledge_tables import _fragments, _sheet
from tests.test_knowledge_worker import drain, service, submit
from tests.test_materials_reviews import ORIGIN, _prepare, _publish, _request
from tests.test_official_batch_review import _MANUAL
from tests.test_official_understanding import worker
from tests.test_official_wait import drain as finish
from vastarmorai_mcp_materials import evidence_projection, official_copies
from vastarmorai_service_manager.materials_sync import (
    adapters, knowledge_files, knowledge_store, knowledge_understand, knowledge_verify,
    knowledge_worker, official_understanding as official, reviews,
)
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
    knowledge_worker.review({"skipLayout": origin, "fragments": [part]},
                            dict(action="approve", fragment=0, kind="fact", fact=1))
    assert list(evidence_projection.approved(part, origin)) == [1]


def test_multiline_cell_and_oversize_row_do_not_hide_the_next_complete_row():
    text = '工位,压力(Pa)\n甲,11\n乙,"断\n行"\n丙,12\n丁,' + "5" * 4200 + "\n戊,13\n"
    parts = [knowledge_understand.extract(f) for f in knowledge_files.iter_fragments("test.csv", text.encode())]
    assert [n for p in parts for n in p["rows"]] == [2, 5, 7]
    assert [f for p in parts for f in p["candidates"]] == [
        "工位\t压力(Pa)\n甲\t11", "工位\t压力(Pa)\n丙\t12", "工位\t压力(Pa)\n戊\t13"]
    assert all(p["unreviewedText"] for p in parts if "断" in p["text"] or "555" in p["text"])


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
async def test_uncertain_columns_require_the_reviewed_position_and_human_approval(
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
        _publish(repo, _request(repo, "approve", selected["id"]))
        visible = repo.snapshot().official[_MANUAL]
        document = repo.snapshot().documents[_MANUAL]
        assert "原始行 2" in document and cells[1][0] in document
        assert all(name not in document for i, (name, _) in enumerate(cells) if i != 1)
    else:
        item, = knowledge_store.list_entries(repo)
        private, = knowledge_store.entry(repo, item["id"])["fragments"]
        assert item["pending"] == len(cells)
        runner.queue.enqueue([item["id"]], repo.head().revision, "approve", fragment=0, fact=1, kind="fact")
        await drain(runner, probe)
        assert knowledge_store.list_entries(repo)[0]["pending"] == len(cells) - 1
        visible = repo.snapshot().knowledge[item["id"]]
    assert private["unconfirmedRows"] == list(range(len(cells))) and private["rows"] == list(range(1, len(cells) + 1))
    assert all(proof["withheld"] for proof in private["proofs"])
    result, = visible["fragments"]
    value = values[1]
    assert result["facts"] == [value]
    assert result["factRefs"] == [dict(index=1, row=2, digest=evidence_projection.digest(value))]


@pytest.mark.parametrize("source", ["knowledge", "official"])
@pytest.mark.parametrize("heading", [True, False])
async def test_long_table_resumes_at_next_review_batch_and_keeps_only_supported_physical_row(
        repo, monkeypatch, source, heading):
    lines = ["型号,第1档功率(W)"] if heading else []
    for i in range(108):
        label = f"Q{i:04d}设备" + "仅用标准环境" * 8
        lines.append(f"{label},{i+11}" if heading else f"{label}的额定功率为 {i+11} W。")
    data = "\n".join(lines).encode()
    views = list(knowledge_files.iter_fragments("report.csv", data))
    assert len(views) >= 2
    all_rows = list(range(2 if heading else 1, len(lines) + 1))
    second_rows = knowledge_understand.extract(views[1])["rows"]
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
    _start(repo, runner, source, data)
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
    assert lines[target - 1].replace(",", "\t") in value
    if source == "knowledge":
        prompt, image, count = knowledge_verify._prepare(repo, dict(
            id=item["id"], revision=repo.head().revision, stamp=visible["stamp"],
            facts=[ref], index=1, query="设备的功率", deadline=time.monotonic() + 15))
        assert image is None and count == 1
        assert json.loads(prompt.rsplit("\n", 1)[1])["原文"] == value
