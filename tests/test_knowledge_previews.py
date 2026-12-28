"""Synthetic, in-memory checks of manual evidence links at the MCP boundary."""

from copy import deepcopy
from dataclasses import replace
import json

import pytest

from tests.evidence_fixtures import accepted, reviewed
from tests.test_knowledge_search import _entry, _record, HEAD, SETTINGS
from tests.test_knowledge_tables import _document, _fragments
from vastarmorai_mcp_materials import database, knowledge, knowledge_previews as previews, preview_candidates
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments
from vastarmorai_service_manager.materials_sync.knowledge_understand import extract


def _library(*items):
    result = {}
    for number, entry in enumerate(items, 1):
        owner = f"{number:032x}"
        entry.update(id=owner, digest=f"{number:064x}")
        if "skipLayout" not in entry or any("proofs" not in part for part in entry["fragments"]):
            reviewed(entry)
        entry["stamp"] = database.pair_stamp(entry)
        result[owner] = entry
    return result


def _search(entries, query, *, limit=5, settings=SETTINGS):
    with preview_candidates.capture() as candidates:
        reply = knowledge.search(settings, HEAD, entries, query, limit)
    for candidate in candidates:
        assert previews.resolve(entries, json.loads(json.dumps(candidate))) is not None
        assert query not in json.dumps(candidate, ensure_ascii=False)
    assert all(set(row) == {"content"} for row in reply["results"])
    assert "private.pdf" not in json.dumps([reply, candidates])
    return reply, candidates


def test_measurement_caption_distinguishes_groups_without_inventing_a_prompt_length():
    from vastarmorai_service_manager.materials_sync import preview_refs

    for group in ("throughput_4k", "throughput_16k", "qualitative"):
        row = _record(split=group, channel="speed", mode="off", pp=0, metric="output_tps")
        caption = preview_refs._record_caption(row)
        assert caption.startswith(group + " 生成 128 ")
        assert "输入" not in caption and "×2" in caption


def test_measurement_caption_distinguishes_the_approved_load_on_each_image():
    from types import SimpleNamespace
    from vastarmorai_service_manager.materials_sync import preview_refs

    entries = _library(*[_entry(records=[_record(pp=count)]) for count in (512, 2048)])
    _, candidates = _search(entries, "R9700 双卡并发8 原生批量总吞吐量")
    snapshot = SimpleNamespace(knowledge=entries)
    assert len(candidates) == 2
    labels = set()
    for item in candidates:
        caption = preview_refs._caption(snapshot, item, {}, True)
        row = entries[item["owner"]]["fragments"][0]["records"][0]
        assert caption.startswith(f"输入 {row['pp']} 生成 {row['tg']} ")
        assert "R9700 ×2" in caption and "并发 8" in caption
        assert len(caption) <= 96 and "private.pdf" not in caption
        labels.add(caption)
    assert len(labels) == 2


def test_record_coverage_before_semantic_rank_and_review_fallback(monkeypatch):
    pair = [_record(), _record(3, 218.4)]
    entries = _library(_entry(records=[pair[0]]), _entry(records=pair),
                       _entry(records=pair[::-1]), _entry(records=[_record(1, 7.9)]))
    a, b, c, _ = entries
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(a, 0): .99, (c, 0): .7})
    query = "R9700 双卡和三卡的总吞吐量"
    expected = knowledge.search(SETTINGS, HEAD, entries, query, 5)
    answer, candidates = _search(entries, query)
    assert answer == expected
    assert [item["owner"] for item in candidates] == [c, b, a]
    first, second, last = [item["proof"]["coverage"] for item in candidates]
    assert len(first) == 2 and set(first) == set(second) > set(last)
    assert previews.resolve(entries, candidates[0]) == {}
    assert not _search(entries, "H100 三卡的总吞吐量")[1]
    assert not _search(entries, "R9700 双卡解码速度")[1]
    assert not _search(entries, "R9700 四卡总吞吐量")[1]
    with preview_candidates.capture() as empty:
        assert knowledge.search(SETTINGS, HEAD, entries, "", 5)["results"]
    assert not empty


def test_only_representative_rows_that_fit_are_linked():
    entries = _library(*[_entry(records=[_record(2, count + .5, concurrency=count)]) for count in range(1, 7)])
    query = "有没有 R9700 性能测试数据"
    reply, candidates = _search(entries, query)
    assert "6 条去重记录" in reply["results"][0]["content"]
    assert {item["owner"] for item in candidates} == set(list(entries)[2:])
    lines = reply["results"][0]["content"].splitlines()
    first = next(i for i, line in enumerate(lines) if "中位数" in line)
    for count in (0, 1, 2):
        budget = len("\n".join(lines[:first + count]))
        small, kept = _search(entries, query, settings=replace(SETTINGS, total_character_limit=budget))
        assert small["truncated"] and len(kept) == count
        assert all(f"并发 {int(candidate['owner'], 16)}，" in small["results"][0]["content"] for candidate in kept)


def test_verified_measurements_bind_only_to_the_read_original(monkeypatch):
    rows = [_record(), _record(3, 11.5)]
    entries = _library(_entry(records=rows), _entry(records=[rows[1]]))
    query = "核读原图 R9700 双卡和三卡总吞吐量"
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, **kwargs: [knowledge.metrics.describe(rows[1])])
    reply, (item,) = _search(entries, query)
    assert item["owner"] == next(iter(entries)) and item["proof"]["records"] == [1]
    assert "11.5" in reply["results"][0]["content"]
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, **kwargs: [])
    assert not _search(entries, query)[1]


def test_off_scope_conflict_disallows_whole_chart_and_preserves_text():
    entries = _library(_entry(records=[_record(), _record(3, 44)]), _entry(records=[_record(3, 51)]),
                       _entry(records=[_record(3, 95)], dataset="第二批"))
    a, b, _ = entries
    assert previews.blocked(entries) == {(a, 0), (b, 0)}
    reply, candidates = _search(entries, "R9700 双卡总吞吐量")
    assert not candidates and "143.1" in reply["results"][0]["content"]


@pytest.mark.parametrize("veto", [{"pending": ["复核中"]}, {"rejected": ["撤销"]}, {"deferred": {"标签": "冲突"}},
                                  {"facts": ["https://example.org/private"]}, {"approved": ["已移除"]}])
def test_whole_view_veto(veto):
    entries = _library(_entry(records=[_record()], **veto))
    assert previews.blocked(entries) == {(next(iter(entries)), 0)}
    assert not _search(entries, "R9700 双卡总吞吐量")[1]


def test_sibling_pdf_segments_and_cross_document_disputes():
    entry = _entry(["A1 工位测量值为 8 W"], location="PDF 第 2 页 第 1 段")
    entry["fragments"].append({"location": "PDF 第 2 页 第 2 段", "facts": ["检验流程分成三步"], "visual": False})
    entries = _library(entry, _entry(["A1 工位测量值为 9 W"]))
    a, b = entries
    assert previews.blocked(entries) == {(a, 0), (b, 0)}
    # The service aggregates vetoes by physical page after resolving these indices.
    _, (item,) = _search(entries, "检验流程")
    assert item["index"] == 1 and item["kind"] == "pdf"


@pytest.mark.parametrize("suffix", ["csv", "xlsx", "docx", "pptx"])
def test_sparse_table_uses_exact_approved_rows_headers_units_and_omissions(suffix):
    rows = [("工位", "模式", "流量(L/min)", "温度(℃)"),
            ("B3", "ECO", "23", "54"), ("A1", "ECO", "", "75"), ("A1", "BOOST", "39", "83")]
    if suffix in {"docx", "pptx"}:
        fragments = [extract(part) for part in iter_fragments("test." + suffix, _document(suffix, rows))]
    else:
        fragments = _fragments(suffix, rows)
    entries = _library(accepted({"dataset": "测点", "fragments": fragments}))
    _, (item,) = _search(entries, "A1 工位 ECO 模式的温度")
    assert item["kind"] == "table"
    assert previews.resolve(entries, item) == {"columns": list(rows[0]), "rows": [list(rows[2])]}
    _, (item,) = _search(entries, "A1 工位 BOOST 模式的流量")
    assert previews.resolve(entries, item) == {"columns": list(rows[0][:3]), "rows": [list(rows[3][:3])]}
    assert not _search(entries, "A1 工位 ECO 模式的流量")[1]


def test_plain_projection_does_not_restore_unrelated_or_private_claims():
    source = "A1 工位 BOOST 18 L/min，B3 工位 ECO 23 L/min"
    entries = _library(_entry([source], visual=False, location="正文"))
    _, (item,) = _search(entries, "A1 工位在 BOOST 档时流量")
    assert previews.resolve(entries, item) == {"text": "A1 工位 BOOST 18 L/min"}
    assert not _search(entries, "A1 工位在 ECO 档时流量")[1]
    entries = _library(_entry(["A1 工位流量（L/min）\nECO 25\nBOOST 66"], visual=False))
    _, (item,) = _search(entries, "A1 工位在 ECO 档的流量")
    assert previews.resolve(entries, item) == {"text": "A1 工位流量（L/min）\nECO 25"}


def test_visual_fact_requires_explicit_image_support_and_not_just_nearby_text(monkeypatch):
    fact = "机箱内有两个风扇"
    near = _library(_entry([fact], location="网页插图 1 总览"))
    assert not _search(near, "机箱风扇")[1]
    entries = _library(_entry([fact], approved=[fact], location="网页插图 1 总览"))
    assert _search(entries, "机箱风扇")[1][0]["kind"] == "image"
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(next(iter(entries)), 0): .95})
    answer, candidates = _search(entries, "气流")
    assert answer["results"] and not candidates
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: [fact])
    assert _search(entries, "核对原图中的气流")[1][0]["kind"] == "image"


def test_replay_rechecks_stamp_current_evidence_and_untrusted_selectors():
    entries = _library(_entry(records=[_record()]))
    _, (item,) = _search(entries, "R9700 性能测试")
    for field, value in (("records", [-1]), ("records", [True]), ("coverage", []), ("text", "恶意注入")):
        broken = deepcopy(item)
        broken["proof"][field] = value
        assert previews.resolve(entries, broken) is None
    for key, value in (("index", -1), ("index", False), ("kind", "pdf"), ("owner", None), ("proof", [])):
        assert previews.resolve(entries, {**item, key: value}) is None
    entry = entries[item["owner"]]
    entry["fragments"][0]["rejected"] = ["撤回"]
    assert previews.resolve(entries, item) is None
    entry["fragments"][0]["rejected"] = []
    entry["digest"] = "a" * 64
    entry["stamp"] = database.pair_stamp(entry)
    assert previews.resolve(entries, item) is None


def test_english_station_names_constrain_other_sources_with_the_same_mode(monkeypatch):
    image = "WREN ECO flow = 43 L/min"
    entries = _library(_entry(["工位\t档位\t流量(L/min)\n松鸦\tECO\t56"], visual=False),
                       _entry(["SISKIN ECO flow = 51 L/min"], location="PDF 第 2 页"),
                       _entry([image], approved=[image]), _entry(["青鸾 ECO 流量 18 L/min"], visual=False))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(owner, 0): .99 for owner in entries})
    for query, value, kind in [("请查询 SISKIN ECO flow", "51 L/min", "pdf"),
                               ("What is the ECO flow at WREN?", "43 L/min", "image")]:
        reply, (item,) = _search(entries, query)
        assert item["kind"] == kind and len(reply["results"]) == 1
        assert value in reply["results"][0]["content"]
    assert not _search(entries, "UNKNOWN ECO flow")[1]


def test_partial_candidate_failure_never_displaces_verified_text(monkeypatch):
    entries = _library(_entry(records=[_record()]))
    query = "R9700 总吞吐量"
    expected = knowledge.search(SETTINGS, HEAD, entries, query, 5)
    assert expected["results"]

    def broken(*args):
        raise RuntimeError("synthetic preview failure")

    monkeypatch.setattr(previews, "candidates", broken)
    assert _search(entries, query) == (expected, [])


def test_all_duplicate_sources_are_blocked_after_a_late_disagreement():
    entries = _library(*[_entry(records=[_record(2, value)]) for value in (7.5, 7.5, 7.4, 7.5)])
    assert previews.blocked(entries) == {(owner, 0) for owner in entries}


def test_duplicate_literal_prefers_only_an_independently_approved_same_dataset_image(monkeypatch):
    fact = "前面板有两个风扇"
    entries = _library(_entry([fact], visual=False), _entry([fact], location="网页插图 1 总览"),
                       _entry([fact], approved=[fact], dataset="其他批次"), _entry([fact], approved=[fact]))
    owners = list(entries)
    answer, items = _search(entries, "前面板风扇")
    assert answer["results"] == [{"content": fact}]
    assert [(c["kind"], c["owner"]) for c in items] == [("image", owners[3]), ("text", owners[0])]
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: [fact])
    _, (item,) = _search(entries, "核对原件前面板风扇")
    assert item["kind"] == "text"


def test_table_and_text_reject_invalid_indices_and_injected_content():
    entries = _library(_entry(["工位\t模式\t流量(L/min)\nW5\tECO\t23"], visual=False),
                       _entry(["面板标为蓝色"], visual=False))
    _, (table,) = _search(entries, "W5 工位 ECO 档的流量")
    _, (text,) = _search(entries, "面板颜色")
    for item, field, value in ((table, "rows", [0]), (table, "rows", [True]), (table, "columns", [-1]),
                               (table, "rows", [1, 1]), (text, "parts", ["替换正文"]), (text, "parts", [1])):
        invalid = deepcopy(item)
        invalid["proof"][field] = value
        assert previews.resolve(entries, invalid) is None


@pytest.mark.parametrize("location", ["PDF 第 2 页", "图片 总览"])
def test_partial_fact_never_returns_a_hidden_clause_in_caption(location):
    from types import SimpleNamespace
    from vastarmorai_service_manager.materials_sync import preview_refs

    source = "A1 工位 BOOST 18 L/min，B3 工位 ECO 23 L/min"
    entries = _library(_entry([source], location=location, approved=[source]))
    answer, (item,) = _search(entries, "A1 工位在 BOOST 档时流量")
    assert "B3" not in str(answer)
    assert item["proof"]["excerpt"] is True
    assert "B3" not in preview_refs._caption(SimpleNamespace(knowledge=entries), item, {}, True)
    for value in [False, 1, "B3"]:
        item["proof"]["excerpt"] = value
        assert previews.resolve(entries, item) is None


def test_one_ordinary_frame_combines_only_retained_approved_crops():
    def part(text, location):
        return _entry([text], approved=[text], location=location)["fragments"][0]

    entries = _library({"dataset": "样例", "fragments": [
        part("面板亮度设置", "图片 第 1 帧 总览"),
        part("面板亮度设置位于下方", "图片 第 1 帧 局部 0,0,512,512"),
        part("面板亮度设置位于上方", "图片 第 2 帧 总览"),
    ]})
    response, (item, other) = _search(entries, "面板亮度设置")
    entry = entries[item["owner"]]
    assert previews.picture_lines(entry, item, set()) == [r["content"] for r in response["results"][:2]]
    assert previews.resolve(entries, item, exclusions={(entry["id"], 1)}) is None
    _, (first,) = _search(entries, "面板亮度设置", limit=1)
    assert "also" not in first["proof"]
    item["proof"]["also"][0]["index"] = other["index"]
    assert previews.resolve(entries, item) is None
