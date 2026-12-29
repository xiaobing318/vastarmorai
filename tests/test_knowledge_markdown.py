"""Markdown table evidence must be recoverable from one approved occurrence."""

from hashlib import sha256
import json

import pytest

from tests.evidence_fixtures import accepted
from tests.pipeline_responses import staged
from tests.review_responses import response, supported
from tests.test_knowledge_search import HEAD, SETTINGS, _entry, _record, _search
from tests.test_knowledge_store import _publish, repo
from tests.test_knowledge_transfer import _migrate
from tests.test_knowledge_worker import drain, service, submit
from vastarmorai_mcp_materials import evidence_projection, knowledge
from vastarmorai_service_manager.materials_sync import (
    knowledge_decisions, knowledge_files, knowledge_store, knowledge_understand, knowledge_worker,
)
from vastarmorai_service_manager.materials_sync.pipeline import decisions, projection


def _read(text, name="notes.md"):
    return list(knowledge_files.iter_fragments(name, text.encode()))


def _items(parts):
    return {"data": accepted({"dataset": "环境", "fragments": parts})}


@pytest.mark.parametrize("name", ["notes.MD", "notes.markdown"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_long_markdown_groups_keep_their_own_heading_and_exact_original_rows(name, newline):
    header = "| 设备  | 处理器 | 系统内存 | 显存 |"
    rule = "| --- | :--- | ---: | ---: |"
    rows = [f"| B{i:03} × 1 | 处理器 {i} | {i}.00 GiB | 23 GiB |" for i in range(18)]
    second = "| 设备 | 显存 | 处理器 | 系统内存 |"
    last = "| B552 × 2 | 17 GiB | 测试  处理器 | 67 GiB |"
    text = newline.join(["", "说明", "", header, rule, *rows, "", "其他情况", "", second, rule, last, "", "限制说明"])
    fragment, = _read(text, name)
    part = knowledge_understand.extract(fragment)
    expected = ["\n".join([header, rule, row]) for row in rows] + ["\n".join([second, rule, last])]
    assert part["pending"] == part["candidates"] == ["说明", *expected[:-1], "其他情况", expected[-1], "限制说明"]
    assert part["rows"] == [0, *range(6, 24), 0, 29, 0]
    assert not part["unconfirmedRows"] and not part["unreviewedText"] and not part["facts"]
    assert part["text"] == fragment["text"]
    answer = _search(_items([part]), "B552 双卡的处理器和系统内存")
    assert "处理器 测试  处理器" in answer and "系统内存 67 GiB" in answer
    assert "17 GiB" not in answer and "B017" not in answer


async def test_markdown_rows_are_paired_by_source_number_and_only_approved_rows_are_readable():
    text = "设备 | 系统内存\n--- | ---:\nB601 × 2 | 18 GiB\nB602 × 1 | 75 GiB\nB601 × 2 | 18 GiB"
    fragment, = _read(text)
    part = knowledge_understand.extract(fragment)
    part["safety"] = "allowed"
    batches = []

    async def decide(request):
        batch = json.loads(request.keywords["prompt"].rsplit("\n", 1)[1])
        batches.append(batch)
        return response((0, 2, "supported"), (1, -1, "uncertain"), (2, 2, "supported"))

    original = "a" * 64
    await knowledge_worker._verify(part, fragment, "", decide, original, None)
    assert len(batches) == 1 and batches[0]["原行号"] == [3, 4, 5]
    assert batches[0]["候选"] == batches[0]["证据"]
    assert list(evidence_projection.approved(part, original)) == [2]
    projected = evidence_projection.project(part, original, official=False, denied=False)
    assert projected["factRefs"] == [evidence_projection.reference(part, "fact", 2)]
    assert "75 GiB" not in str(projected)
    items = {"a": {"dataset": "设备", "fragments": [part], "skipLayout": original}}
    assert "系统内存 18 GiB" in _search(items, "B601 双卡的系统内存")
    assert not _search(items, "B602 单卡的系统内存")


def test_matrix_never_combines_a_device_in_one_heading_with_another_columns_card_count():
    text = """| 模型 | B501 × 1 | B502 × 2 | B502 × 3 |
| --- | :---: | :---: | :---: |
| Gemma-7B | 可用 | 无数据 | — |
| Gemma-8B | 其他 | | 故障 |
| **总数** | **12** | **4** | **7** |"""
    items = _items([knowledge_understand.extract(_read(text)[0])])
    assert not _search(items, "Gemma-7B 在 B501 双卡")
    assert not _search(items, "Gemma-7B 在 B501 双卡和 B502 单卡")
    assert not _search(items, "Gemma-8B 在 B502 双卡")
    assert not _search(items, "B502 双卡的处理器与系统内存")
    result = _search(items, "Gemma-7B 在 B502 双卡")
    assert "Gemma-7B" in result and "B502 × 2 无数据" in result
    assert "B501" not in result and "× 3" not in result and "其他" not in result
    assert "B502 × 3 —" in _search(items, "Gemma-7B 在 B502 三卡")
    result = _search(items, "B502 双卡和三卡")
    assert "B502 × 2 **4**" in result and "B502 × 3 **7**" in result and "B501" not in result
    result = _search(items, "B501 单卡和 B502 三卡")
    assert "B501 × 1" in result and "B502 × 3" in result and "B502 × 2" not in result


async def test_ambiguous_markdown_never_slides_a_value_or_invents_a_column():
    text = """| 设备 | 模式 | 功耗(W) |
| --- | --- | ---: |
| B661 | ECO | 23 |
| B662 | 24 |
| B663 | TURBO | 27 | 35 |
| B664 | ECO | |
| B665 | ECO | 34 |"""
    fragment, = _read(text)
    part = knowledge_understand.extract(fragment)
    part["safety"] = "allowed"

    async def decide(request):
        return supported(request)

    original = "c" * 64
    await knowledge_worker._verify(part, fragment, "", decide, original, None)
    assert part["rows"] == [3, 4, 5, 6, 7]
    assert part["unconfirmedRows"] == [1, 2]
    assert part["pending"] == text.splitlines()[3:5]
    assert list(evidence_projection.approved(part, original)) == [0, 3, 4]
    items = {"a": {"dataset": "设备", "fragments": [part], "skipLayout": original}}
    assert not _search(items, "B664 功耗")
    assert "功耗(W) 34" in _search(items, "B665 功耗")


def test_a_transposed_matrix_cannot_borrow_quantization_from_a_different_model():
    text = "设备 | Gemma-7B Q8_0 | Gemma-8B Q4_K_M\n--- | --- | ---\nB771 × 2 | 有 | 未测"
    items = _items([knowledge_understand.extract(_read(text)[0])])
    assert not _search(items, "Gemma-7B Q4_K_M 在 B771 双卡有吗")
    answer = _search(items, "Gemma-8B Q4_K_M 在 B771 双卡有吗")
    assert "Gemma-8B Q4_K_M 未测" in answer and "Gemma-7B" not in answer


@pytest.mark.parametrize("term", ["处理器、内存、单 GPU 显存", "内存与处理器", "处理器和内存是多少"])
def test_explicit_row_label_outside_the_first_column_and_unique_abbreviation(term):
    text = ("单 GPU 显存 | 设备配置 | 处理器 | 系统内存\n--- | --- | --- | ---\n"
            "68 GiB | B771 × 2 | 锦葵 | 256 GiB\n41 GiB | B771 × 1 | 云杉 | 16 GiB")
    items = _items([knowledge_understand.extract(_read(text)[0])])
    answer = _search(items, "B771 双卡的" + term)
    assert "设备配置 B771 × 2" in answer and "处理器 锦葵" in answer and "系统内存 256 GiB" in answer
    assert "16 GiB" not in answer and ("68 GiB" in answer) == ("显存" in term)
    assert "256 GiB" not in _search(items, "B771 双卡的处理器和手机内存")


_PLATFORM_TABLE = """## 测试环境与硬件配置

**操作系统** Linux 6.10

显卡配置 | 处理器 | 系统内存
--- | --- | ---
B770 × 1 | ARM 22 with B771 | 46 GiB
B771 × 2 | ARM 44 with B771 | 92 GiB"""


_FOLLOWUP = "核对原件 B771 双卡 Qwen4-35B-A3B Q6_K 输入2048 生成128 上下文98304 并发8 测试环境 处理器 操作系统 内存"


def _with_chart(table=_PLATFORM_TABLE, dataset="环境"):
    items = _items([knowledge_understand.extract(_read(table)[0])])
    items["chart"] = _entry(dataset=dataset, records=[_record(gpu="B771")])
    return items


@pytest.mark.parametrize("where", ["的测试环境中", "测试环境下", "的测试环境里", "硬件配置下"])
@pytest.mark.parametrize("cards, expected", [("单卡", "B771 × 1 —"), ("双卡", "B771 × 2 有实测")])
def test_benchmark_coverage_in_an_environment_keeps_the_requested_matrix_cell(where, cards, expected):
    table = ("模型 | B771 × 1 | B771 × 2\n--- | --- | ---\n"
             "Gemma-7B | — | 有实测\nGemma-8B | 有实测 | —")
    items = _items([knowledge_understand.extract(_read(table)[0])])
    question = f"B771 {cards}{where} Gemma-7B 有实测吗？"
    answer = _search(items, question)
    assert "Gemma-7B" in answer and expected in answer
    assert "Gemma-8B" not in answer and answer.count("B771") == 1
    assert not _search(items, question.replace(cards, "三卡"))
    assert not _search(items, question.replace("Gemma-7B", "Gemma-9B"))


@pytest.mark.parametrize("query", [
    "Gemma-7B 在 B771 双卡的测试环境中有实测吗？",
    "在 B771 双卡的测试环境下，Gemma-7B 测试过吗？",
    "B771 双卡测试环境里有测过 Gemma-7B 吗？",
])
def test_coverage_keeps_model_and_device_when_their_order_changes(query):
    table = "模型 | B771 × 2 | B771 × 3\n--- | --- | ---\nGemma-7B | 已测 | 未测"
    items = _items([knowledge_understand.extract(_read(table)[0])])
    answer = _search(items, query)
    assert "B771 × 2 已测" in answer and "未测" not in answer


@pytest.mark.parametrize("prefix", [
    "请核对录入的测试资料，", "请查询录入的测试资料，", "请按后台录入的测试数据，",
    "请查已录入的测试资料，", "根据后台录入的测试资料，", "在已录入的测试资料里，",
    "查看后台录入的测试环境，", "请根据录入资料中的测试数据，", "从本地已录入的测试记录中，",
    "查一下录入的测试资料，", "请确认录入的测试数据，", "在录入的资料里查看测试结果，",
    "我录入的测试资料中，", "请根据录入的测试表格，", "根据后台录入的性能测试，",
    "请只查后台录入的测试资料。", "仅查询录入的实测数据，", "请仅根据本地录入的基准测试记录，",
    "请按照后台录入的测试环境，", "请基于我们录入的测试表格，", "仅参考已录入的实测数据，", "请参照手动录入的性能测试记录，",
])
def test_intake_source_preserves_coverage_counts_and_hardware_columns(prefix):
    table = ("模型 | B771 × 1 | B771 × 2 | B772 × 1\n--- | --- | --- | ---\n"
             "Gemma-7B | 有实测 | 有实测 | —\nGemma-8B | — | 有实测 | —\n有实测的模型数 | 1 | 2 | 0")
    setup = ("显卡配置 | 处理器 | 系统内存\n--- | --- | ---\n"
             "B771 × 2 | 云杉 | 64 GiB\nB771 × 1 | 锦葵 | 16 GiB\nB772 × 1 | 白桦 | 32 GiB")
    coverage = _items([knowledge_understand.extract(_read(table)[0])])
    hardware = _items([knowledge_understand.extract(_read(setup)[0])])
    answer = _search(coverage, prefix + "B771 单卡、双卡各有多少个模型实测过？")
    assert "B771 × 1 1" in answer and "B771 × 2 2" in answer and "B772" not in answer
    answer = _search(hardware, prefix + "B771 双卡用了什么处理器和系统内存？")
    assert "云杉" in answer and "64 GiB" in answer and "锦葵" not in answer and "白桦" not in answer
    assert not _search(hardware, prefix + "B771 三卡用了什么处理器？")


@pytest.mark.parametrize("query, other", [
    ("单卡、双卡分别有多少个模型实测过？", True),
    ("模型测试覆盖情况 有实测的模型数 B771 单卡 双卡", False),
    ("有实测的模型数 B771 单卡 双卡", False),
    ("B771 单卡和双卡各实测了多少个模型？", False),
    ("B771 单卡和双卡的模型覆盖情况", False),
    ("B771 单卡 双卡 测试环境 模型数量 统计", False),
    ("测试环境 B771 单卡 双卡 模型 实测 数量", False),
    ("测试环境，B771 单卡和双卡各实测了多少个模型？", False),
    ("测试环境中，单卡和双卡各有多少个模型实测过？", True),
])
def test_source_environment_does_not_hide_coverage_totals(query, other):
    table = ("模型 | B771 × 1 | B771 × 2 | B772 × 1\n--- | --- | --- | ---\n"
             "Gemma-7B | 已测 | 已测 | —\n有实测的模型数 | 1 | 2 | 0")
    coverage = _items([knowledge_understand.extract(_read(table)[0])])
    for prefix in ("", "查看后台录入的测试环境，"):
        answer = _search(coverage, prefix + query)
        assert "有实测的模型数" in answer and "B771 × 1 1" in answer and "B771 × 2 2" in answer
        assert ("B772 × 1 0" in answer) == other
        for detail in ("操作系统", "系统内存", "处理器", "显存占用"):
            assert not _search(coverage, prefix + query + " " + detail)


def test_list_models_in_recorded_environment_uses_readings_not_platform_info():
    items = _with_chart()
    question = "B771 双卡测试过哪些模型？"
    for prefix in ("", "查看后台录入的测试环境，"):
        answer = _search(items, prefix + question)
        assert "Qwen4-35B-A3B" in answer and "ARM 44" not in answer
        assert not _search(items, prefix + question.replace("双卡", "三卡"))


@pytest.mark.parametrize("subject", ["B771", "B771 双卡", "双卡", "显卡"])
@pytest.mark.parametrize("request_text", [
    "的实测结果", "的实测结果 ？", " 的实测结果有哪些？", " 的性能测试结果？", " 的实测记录怎么样？",
])
def test_requested_measurements_take_precedence_over_location(subject, request_text):
    items = _with_chart()
    source = "查看后台录入的测试环境，"
    result = _search(items, source + subject + request_text)
    assert "143.1 tokens/s" in result
    assert "143.1" not in _search(items, source + subject + "的处理器和系统内存")


@pytest.mark.parametrize("prefix", ["", "查看后台录入的测试环境，", "根据录入的实测数据，"])
@pytest.mark.parametrize("request_text", [
    "测试过哪些模型", "实测过哪些模型", "实测了几个模型", "的实测结果", "性能实测过多少个模型",
    "的模型覆盖情况", "的模型总数", "模型的数量", "模型测试覆盖情况", "的模型数",
    "有哪些模型", " 有多少个模型", "有几种模型", "的模型测试覆盖",
    " 有多少个模型实测过", " 有几种型号实测过", " 的哪些组合实测过", " 有哪些配置实测过",
])
def test_named_equipment_cannot_use_unrelated_model_counts_or_measurements(prefix, request_text, monkeypatch):
    table = ("模型 | B771 × 1 | B771 × 2\n--- | --- | ---\n"
             "Gemma-7B | 有实测 | 有实测\n有实测的模型数 | 1 | 2")
    items = _with_chart(_PLATFORM_TABLE + "\n\n" + table)
    fact = "手持终端实测过的模型包括青松"
    items["device"] = _entry([fact])
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 0.99 for k in items})
    for device in ("手持终端", "网络网关"):
        query = prefix + device + request_text
        assert knowledge.metrics.conditions(query).topic == device
        answer = _search(items, query)
        assert all(term not in answer for term in ("B771", "ARM 44", "143.1", "有实测的模型数"))
        assert (fact in answer) == (device == "手持终端")


@pytest.mark.parametrize("location", ["测试环境 ", "测试环境，", "测试环境里，", "硬件配置下，"])
@pytest.mark.parametrize("words", [" 模型 实测 数量", " 大模型 实测结果", "实测过哪些模型？", "的模型覆盖情况"])
def test_location_keywords_preserve_the_tested_subject(location, words, monkeypatch):
    table = "模型 | B771 × 2\n--- | ---\nGemma-7B | 有实测\n有实测的模型数 | 1"
    items = _with_chart(_PLATFORM_TABLE + "\n\n" + table)
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 0.99 for k in items})
    for device in ("路由设备", "手持终端", "终端机"):
        query = location + device + words
        assert knowledge.metrics.conditions(query).topic == device
        answer = _search(items, query)
        assert all(term not in answer for term in ("B771", "ARM 44", "143.1", "Gemma-7B"))
    assert "B771" in _search(items, location + "B771" + words)


@pytest.mark.parametrize("subject", ["相机 采集端", "手机 移动端", "路由器 联网设备", "平板 嵌入式平台"])
def test_qualified_device_keywords_cannot_recover_a_gpu_matrix(subject, monkeypatch):
    table = "模型 | B771 × 2\n--- | ---\nGemma-7B | 有实测\n有实测的模型数 | 1"
    items = _with_chart(_PLATFORM_TABLE + "\n\n" + table)
    fact = f"{subject} 实测模型包含云杉"
    items["terminal"] = _entry([fact])
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 0.99 for k in items})
    for prefix in ("", "测试环境 "):
        answer = _search(items, prefix + subject + " 实测模型")
        assert fact in answer and "B771" not in answer and "143.1" not in answer


@pytest.mark.parametrize("qualifier", ["设备", "平台", "端"])
@pytest.mark.parametrize("words", ["模型 数量 测试记录", "实测过哪些模型？", "模型覆盖情况"])
@pytest.mark.parametrize("separator", [" ", ""])
def test_separate_equipment_label_preserves_the_subject_and_the_requested_matrix(
    qualifier, words, separator, monkeypatch,
):
    table = ("模型 | B771 × 2 | B772 × 1\n--- | --- | ---\n"
             "Gemma-7B | 有实测 | —\n有实测的模型数 | 1 | 0")
    items = _with_chart(_PLATFORM_TABLE + "\n\n" + table)
    fact = "便携终端实测过的模型包括青松"
    items["terminal"] = _entry([fact])
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 0.99 for k in items})
    for subject in ("便携终端", "路由器"):
        query = f"{subject} {qualifier}{separator}{words}"
        assert knowledge.metrics.conditions(query).topic == subject
        answer = _search(items, query)
        assert (fact in answer) == (subject == "便携终端")
        assert all(s not in answer for s in ("B771", "B772", "Gemma", "有实测的模型数", "143.1"))
    for subject in ("显卡", "B771", "双卡"):
        query = f"{subject} {qualifier}{separator}{words}"
        assert knowledge.metrics.conditions(query) == knowledge.metrics.conditions(f"{subject} {words}")
        answer = _search(items, query)
        assert "B771" in answer and ("143.1" in answer or "有实测的模型数" in answer)
        if subject != "显卡":
            assert "B772" not in answer and fact not in answer


@pytest.mark.parametrize("location", ["测试环境", "硬件配置"])
@pytest.mark.parametrize("words", ["实测过哪些模型", "测试了几种大模型", "有哪些模型"])
@pytest.mark.parametrize("separator", [" ", ""])
def test_model_coverage_after_environment_keeps_explicit_hardware_fields(location, words, separator):
    table = "模型 | B771 × 2\n--- | ---\nGemma-7B | 有实测\n有实测的模型数 | 1"
    items = _with_chart(_PLATFORM_TABLE + "\n\n" + table)
    query = f"B771 {location}{separator}{words}"
    answer = _search(items, query)
    assert "Qwen4-35B-A3B" in answer or "Gemma-7B" in answer
    for field in ("处理器", "系统内存", "显存占用峰值", "测试方法"):
        detail = _search(items, query + " " + field)
        assert "143.1" not in detail and "Gemma-7B" not in detail
    other = f"采集器 {location}{separator}{words}"
    assert knowledge.metrics.conditions(other).topic == "采集器"
    assert "B771" not in _search(items, other)


@pytest.mark.parametrize("axis", ["显卡", "双卡", "双卡和三卡", "B771"])
@pytest.mark.parametrize("wording", ["模型测试覆盖情况", "的模型测试覆盖", "的模型总数"])
def test_coverage_axis_is_not_an_equipment_name(axis, wording):
    table = "模型 | B771 × 2 | B772 × 1\n--- | --- | ---\n有实测的模型数 | 2 | 1"
    items = _items([knowledge_understand.extract(_read(table)[0])])
    answer = _search(items, "查看后台录入的测试环境，" + axis + wording)
    assert "B771 × 2 2" in answer and ("B772 × 1 1" in answer) == (axis == "显卡")


@pytest.mark.parametrize("query", [
    "有哪些模型？", "哪些模型？", "请列出有哪些模型？", "有哪些大模型？", "有多少个模型？",
    "测试环境 模型 列表", "测试环境，大模型清单",
])
def test_list_all_models_preserves_unqualified_coverage_question(query):
    table = ("模型 | B771 × 1 | B771 × 2\n--- | --- | ---\n"
             "Gemma-7B | 有实测 | —\nGemma-8B | — | 有实测")
    items = _items([knowledge_understand.extract(_read(_PLATFORM_TABLE + "\n\n" + table)[0])])
    for prefix in ("", "查看后台录入的测试环境，"):
        answer = _search(items, prefix + query)
        assert "Gemma-7B" in answer and "Gemma-8B" in answer
        assert "Gemma-7B" not in _search(items, prefix + "处理器和系统内存 " + query)


@pytest.mark.parametrize("noun", ["模型", "大模型"])
@pytest.mark.parametrize("form", [
    "有多少个{}实测过", "有几种{}实测过", "有哪些{}实测过", "的哪些{}测试过",
    "的{}总数", " 的{}覆盖情况", " 请列出有哪些{}", " {}实测过哪些模型",
    "的{}实测结果", "的{}实测记录", "的{}实测数据", "的{}性能测试结果",
    "有{}实测吗", " {} 实测过哪些模型", " 的 {} 实测结果", " {} 的实测数据",
])
def test_explicit_device_takes_precedence_over_generic_model_benchmark(noun, form):
    matrix = "模型 | B771 × 2\n--- | ---\nGemma-7B | 有实测\n有实测的模型数 | 1"
    items = _with_chart(matrix)
    request = form.format(noun)
    for source in ("", "查看后台录入的测试环境，"):
        other = source + "手持终端" + request
        scope = knowledge.metrics.conditions(other)
        assert scope.topic == "手持终端" and not scope.benchmark
        assert not _search(items, other)
        assert "B771" in _search(items, source + "B771" + request)


@pytest.mark.parametrize("words", [
    "的处理器型号是什么？", "的系统内存容量是多少？", "的单 GPU 显存是多少？", "的显卡型号",
    " CPU", " 处理器", " 系统内存", " 硬件配置", "的操作系统", "使用的处理器", " 设备 的系统内存",
    "处理器", "硬件配置", "系统内存", "的 CPU 型号", "单 GPU 显存", "使用什么处理器", "的 GPU 型号",
])
@pytest.mark.parametrize("semantic", [False, True])
def test_hardware_attribute_preserves_the_named_device(words, semantic, monkeypatch):
    items = _with_chart()
    fact = "便携终端的硬件配置，处理器为银杉，系统内存 12 GiB，单 GPU 显存 2 GiB，操作系统为澄空"
    items["portable"] = _entry([fact])
    scores = {(k, 0): 0.99 for k in items} if semantic else {}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: scores)
    for device in ("便携终端", "采集器"):
        for source in ("", "请查后台录入的测试资料，", "测试环境 "):
            query = source + device + words
            assert knowledge.metrics.conditions(query).topic == device
            answer = _search(items, query)
            assert all(s not in answer for s in ("B770", "B771", "143.1", "ARM"))
            if words == "的处理器型号是什么？":
                assert ("银杉" in answer) == (device == "便携终端")


@pytest.mark.parametrize("column", ["设备", "设备配置", "硬件配置", "设备型号", "设备名称"])
@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("query", [
    "路由器的系统内存是多少", "硬件配置 路由器 处理器", "路由器 设备清单",
    "测试环境 硬件配置 设备清单 路由器", "设备列表 路由器", "请按录入测试资料核查路由器的处理器型号",
    "测试环境 硬件配置 设备清单 路由器 系统内存", "设备列表 路由器 处理器", "设备清单 路由器的处理器型号",
    "设备清单 路由器 router 内存 RAM", "设备清单里路由器的系统内存有多少",
    "配置列表中的路由器使用的处理器", "从设备列表内查路由器的系统内存", "设备清单路由器的系统内存",
])
def test_named_device_in_a_mixed_platform_table_must_match_its_own_row(column, semantic, query, monkeypatch):
    matrix = (f"{column} | 处理器 | 系统内存\n--- | --- | ---\n"
              "路由器 | 云杉 | 4 GiB\n相机 | 白杨（与路由器相同） | 8 GiB")
    items = _with_chart(_PLATFORM_TABLE + "\n\n" + matrix)
    scores = {(k, 0): 0.99 for k in items} if semantic else {}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: scores)
    assert knowledge.metrics.conditions(query).topic == "路由器"
    answer = _search(items, query)
    assert "路由器" in answer and ("4 GiB" in answer or "云杉" in answer)
    assert all(s not in answer for s in ("B770", "B771", "相机", "白杨", "8 GiB"))


@pytest.mark.parametrize("words", [
    "{}的处理器型号", "{} 系统内存", "设备清单 {}", "设备列表 {} 处理器",
    "在配置清单里，{}的处理器型号", "设备列表 中的 {} 系统内存", "配置列表上的{}的系统内存",
])
def test_hardware_and_model_queries_share_the_qualified_equipment_name(words, monkeypatch):
    items = _with_chart()
    fact = "相机 采集端的处理器为青松，系统内存为 6 GiB"
    items["camera"] = _entry([fact])
    for scores in ({}, {(k, 0): 0.99 for k in items}):
        monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: scores)
        for subject in ("相机 采集端", "相机 移动端", "路由器 联网设备"):
            query = words.format(subject)
            assert knowledge.metrics.conditions(query).topic == subject
            answer = _search(items, query)
            assert (fact in answer) == (subject == "相机 采集端")
            assert "B770" not in answer and "B771" not in answer


@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("field,other", [
    ("处理器型号是什么", "系统内存 44 GiB"), ("CPU 型号", "系统内存 44 GiB"),
    ("系统内存有多少", "处理器为紫檀"),
])
def test_device_field_needs_its_own_evidence_in_a_matching_fragment(field, other, semantic, monkeypatch):
    query = "请按照录入的测试环境，设备清单里便携终端的" + field
    mixed = (f"# 测试环境与硬件配置\n**操作系统** 晴空\n## 便携终端\n便携终端的{other}\n\n"
             "设备名称 | 处理器 | 系统内存\n--- | --- | ---\n"
             "运动终端 | 云杉 | 32 GiB\n相机 | 红松（与便携终端相同） | 8 GiB\n非便携终端 | 紫藤 | 14 GiB\n\n"
             "## 便携终端的处理器型号\n便携终端的处理器使用率为 72%\n相机的处理器为赤杨，兼容便携终端\n\n"
             "设备 | CPU占用率 | 系统内存使用率\n--- | --- | ---\n便携终端 | 4% | 7%\n\n"
             "部件 | 处理器 | 系统内存\n--- | --- | ---\n"
             "录音机 | 黑松（兼容便携终端） | 16 GiB\n\n有实测不代表每项均有成绩。")
    items = _items([knowledge_understand.extract(_read(mixed)[0])])
    scores = {("data", 0): 0.99} if semantic else {}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: scores)
    assert not _search(items, query)
    mixed += "\n\n设备 | CPU | 系统内存\n--- | --- | ---\n便携终端 | 白桦 | 6 GiB"
    items = _items([knowledge_understand.extract(_read(mixed)[0])])
    answer = _search(items, query)
    assert "便携终端" in answer and ("6 GiB" if "内存" in field else "白桦") in answer
    assert all(s not in answer for s in ("晴空", "##", "云杉", "红松", "黑松", "不代表", other))


def test_device_inventory_does_not_match_a_generic_note_or_partial_name(monkeypatch):
    note = "太阳能终端的处理器为青松"
    items = {"notes": _entry(["# 测试环境", "操作系统为晴空", "## 便携终端", note])}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("notes", 0): 0.99})
    assert not _search(items, "设备列表 便携终端")
    assert _search(items, "设备列表 太阳能终端") == note


@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("separator", ["，", "；", ", ", "; ", "。", "、"])
def test_device_property_stops_when_the_owner_changes(separator, semantic, monkeypatch):
    memory = "便携终端的系统内存为 12 GiB"
    camera = "相机的处理器为赤杨"
    cpu = "处理器为白桦"
    query = "请按照录入的测试环境，设备清单里便携终端的处理器型号"
    items = {"notes": _entry([memory + separator + camera])}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("notes", 0): .99} if semantic else {})
    assert not _search(items, query)
    assert _search(items, "便携终端的系统内存有多少？") == memory
    assert _search(items, "相机的 CPU 型号") == camera
    items = {"notes": _entry([memory + separator + cpu + separator + camera])}
    answer = _search(items, query)
    assert memory in answer and cpu in answer and "相机" not in answer and "赤杨" not in answer


@pytest.mark.parametrize("markdown", [True, False])
@pytest.mark.parametrize("question,good,bad", [
    ("处理器型号", "CPU", "CPU（使用率）"),
    ("CPU 型号", "处理器（型号）", "处理器(频率)"),
    ("处理器型号", "CPU 型号", "CPU [温度]"),
    ("单 GPU 显存容量", "单GPU显存 (GiB)", "显存"),
    ("单 GPU 显存", "单 GPU 显存容量", "系统内存 (GB)"),
    ("系统内存有多少", "系统内存（GB）", "系统内存（峰值）"),
])
def test_named_hardware_field_retains_the_unit_and_full_resource_qualifier(markdown, question, good, bad):
    query = "设备清单里便携终端的" + question
    wrong = _readings_table(markdown, ["设备名称", bad], [["便携终端", "72%"]])
    assert not _search(wrong, query)
    correct = _readings_table(markdown, ["设备名称", good, bad], [["便携终端", "31", "72%"]])
    answer = _search(correct, query)
    assert good in answer and "31" in answer and "72%" not in answer


@pytest.mark.parametrize("markdown", [True, False])
@pytest.mark.parametrize("load", ["", "98%"])
def test_a_load_cell_cannot_replace_or_hide_the_cpu_name(markdown, load):
    items = _readings_table(markdown, ["设备", "处理器", "CPU（占用率）"], [["便携终端", "白桦", load]])
    answer = _search(items, "设备清单里便携终端的处理器型号")
    assert "白桦" in answer and "占用率" not in answer and "%" not in answer


@pytest.mark.parametrize("line", [
    "便携终端扩展坞的处理器为青松", "便携终端支持连接相机，相机的处理器为青松",
    "便携终端的内存为 8 GB，相机处理器为青松", "非便携终端的 CPU 为青松",
    "便携终端的操作系统为晴空。相机的 CPU 为青松", "便携终端的配件支持相机的 CPU 为青松",
])
def test_named_hardware_match_preserves_both_edges_of_the_device(line, monkeypatch):
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("notes", 0): .99})
    assert not _search({"notes": _entry([line])}, "设备清单里便携终端的处理器型号")


@pytest.mark.parametrize("wrong", [
    "CPU（占用率）为 13%", "处理器 [频率] 2.2 GHz", "处理器 CPU 使用率为 35%", "CPU 处理器（频率）为 2 GHz",
    "内存为 8 GB 和相机的 CPU 为赤杨", "内存为 8 GB，B771 的 CPU 是白杨",
    "内存为 8 GB；相机：处理器为青松", "系统内存 8 GiB；相机，处理器为紫檀",
])
def test_prose_field_does_not_borrow_other_owners_or_attributes(wrong):
    assert not _search({"notes": _entry(["便携终端的" + wrong])}, "便携终端的处理器型号")


@pytest.mark.parametrize("description", [
    "便携终端使用的处理器为红杉，限样机。",
    "便携终端搭载 CPU 红杉，系统内存 12 GiB，限样机。",
    "便携终端的处理器型号为红杉，限样机，未在量产设备使用。",
    "便携终端的硬件配置，处理器为红杉，系统内存 12 GiB，限样机。",
])
def test_device_attributes_keep_source_qualifications(description):
    assert _search({"notes": _entry([description])}, "便携终端的处理器型号") == description


@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("prefix", ["仅限样机，", "限样机，不适用于量产设备，"])
@pytest.mark.parametrize("separator", ["，", "；", ", ", "; ", "、"])
def test_repeated_hardware_owner_keeps_leading_and_trailing_conditions(prefix, separator, semantic, monkeypatch):
    sentence = prefix + "便携终端的系统内存为 12 GiB" + separator + "便携终端的处理器为白桦，未作量产测试。"
    items = {"notes": _entry([sentence])}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("notes", 0): 0.99} if semantic else {})
    assert _search(items, "设备清单里便携终端的处理器型号") == sentence


@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("second", ["相机：", "相机: ", "相机的", "B773 的", "B773：", "AB7 "])
@pytest.mark.parametrize("first", ["便携终端：", "便携终端的"])
def test_named_hardware_cannot_inherit_metrics_after_a_device_label(first, second, semantic, monkeypatch):
    memory = first + "系统内存为 12 GiB"
    cpu = second + "处理器为赤杨"
    rate = second + "处理器使用率为 57%"
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("notes", 0): 0.99} if semantic else {})
    for other in (cpu, rate):
        items = {"notes": _entry([memory + "；" + other])}
        assert _search(items, "便携终端的系统内存和处理器型号") == memory
        assert not _search(items, "便携终端的处理器使用率")
        if second.startswith("相机"):
            field = "处理器使用率" if other == rate else "处理器型号"
            assert _search(items, "相机的" + field) == other


@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("separator", ["；", "; ", "。", "，", ", ", "、"])
@pytest.mark.parametrize("field,left,right", [
    ("处理器型号", "处理器为白桦", "处理器为赤杨"),
    ("系统内存", "系统内存为 16 GiB", "系统内存为 12 GiB"),
    ("处理器使用率", "处理器使用率为 55%", "处理器使用率为 21%"),
])
def test_device_conditions_are_contiguous_with_their_own_attribute(field, left, right, separator, semantic, monkeypatch):
    a = "仅限便携终端样机，便携终端的" + left
    b = "仅限量产机，相机的" + right
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("notes", 0): 0.99} if semantic else {})
    for one, two in ((a, b), (b, a)):
        items = {"notes": _entry([one + separator + two])}
        for owner, expected in (("便携终端", a), ("相机", b)):
            answer = _search(items, "设备清单里" + owner + "的" + field)
            # A comma alone does not establish which side the intervening restriction qualifies.
            assert answer == (expected if separator in ("；", "; ", "。") else "")


@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("separator", ["；", "; ", "，", ", ", "、"])
def test_a_device_mentioned_before_its_field_keeps_the_full_condition(separator, semantic, monkeypatch):
    statement = "仅限便携终端样机" + separator + "便携终端的处理器为白桦，未作量产测试。"
    items = {"notes": _entry([statement])}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("notes", 0): 0.99} if semantic else {})
    assert _search(items, "设备清单里便携终端的处理器型号") == statement


@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("first,second", [
    ("解码阶段", "预填充阶段"), ("并发 2", "并发 4"), ("输入 512", "输入 128"),
])
def test_hardware_resource_readings_retain_their_own_phase_and_load(first, second, semantic, monkeypatch):
    name = "便携终端的处理器使用率"
    one = first + "，" + name + "为 55%"
    two = second + "，" + name + "为 13%"
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("notes", 0): 0.99} if semantic else {})
    for phase, wanted, other in ((first, one, two), (second, two, one)):
        query = name + "（" + phase + "）"
        assert _search({"notes": _entry([wanted])}, query) == wanted
        assert not _search({"notes": _entry([other])}, query)
        assert _search({"notes": _entry([one + "；" + two])}, query) == wanted
        prefix = phase + "，处理器使用率为 55%，便携终端的系统内存为 16 GiB"
        assert not _search({"notes": _entry([prefix])}, query)


@pytest.mark.parametrize("separator", ["；", "; "])
@pytest.mark.parametrize("semantic", [False, True])
def test_same_owner_with_an_independent_qualifier_starts_a_new_claim(separator, semantic, monkeypatch):
    first = "便携终端的系统内存为 12 GiB"
    second = "仅限样机，便携终端的处理器为白桦"
    items = {"notes": _entry([first + separator + second])}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("notes", 0): 0.99} if semantic else {})
    assert _search(items, "便携终端的处理器型号") == second
    assert _search(items, "便携终端的系统内存") == first


def test_processor_alias_can_match_the_only_lexical_term_with_a_card_filter():
    items = _with_chart()
    for query in ("单卡 CPU", "设备清单 单卡 CPU", "配置列表 单卡的处理器型号"):
        answer = _search(items, query)
        assert "ARM 22" in answer and "ARM 44" not in answer


@pytest.mark.parametrize("device", ["中继器", "内网网关", "上位机", "查询终端"])
def test_space_after_inventory_preserves_the_first_character_of_a_device(device):
    for prefix in ("设备清单 ", "设备列表中的", "配置清单里，", "设备清单 中的"):
        assert knowledge.metrics.conditions(f"{prefix}{device}的系统内存").topic == device


@pytest.mark.parametrize("query", ["配置清单里有哪些设备", "设备列表中有多少种平台", "设备清单上有什么终端"])
def test_inventory_question_does_not_introduce_an_equipment_name(query, monkeypatch):
    items = _with_chart()
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 0.99 for k in items})
    assert not knowledge.metrics.conditions(query).topic
    assert "B770" in _search(items, query)


@pytest.mark.parametrize("query", [
    "显卡的系统内存", "测试环境 硬件配置 设备清单", "测试环境 硬件配置 设备清单 终端",
    "测试平台的系统内存", "这批实测的处理器", "处理器 系统内存", "单卡的系统内存",
    "B770 的处理器型号", "双卡和单卡 硬件配置", "使用的处理器是什么", "各设备的系统内存",
    "测试用的处理器、操作系统、内存是什么？", "这次测试用的处理器", "处理器型号 系统内存",
    "处理器和系统内存", "操作系统及处理器", "显卡配置 系统内存", "系统内存", "测试时使用的处理器",
    "设备清单里的系统内存有多少", "配置清单中各设备的系统内存", "设备列表内存容量是多少",
    "设备清单 处理器和系统内存", "设备列表里的单卡 CPU",
])
def test_platform_dimensions_and_generic_questions_are_not_new_equipment(query):
    assert not knowledge.metrics.conditions(query).topic
    assert "B770" in _search(_with_chart(), query)


@pytest.mark.parametrize("prefix", ["测试环境", "测试平台", "这批实测"])
@pytest.mark.parametrize("suffix", ["的模型总数", "实测过哪些模型？"])
def test_section_or_run_description_preserves_the_model_matrix(prefix, suffix):
    table = "模型 | B771 × 2\n--- | ---\nGemma-7B | 有实测\n有实测的模型数 | 1"
    items = _items([knowledge_understand.extract(_read(table)[0])])
    assert "B771" in _search(items, prefix + suffix)


@pytest.mark.parametrize("prefix", ["", "显卡的", "双卡", "B771 双卡的"])
@pytest.mark.parametrize("question", ["大模型实测结果", "大模型 实测记录", "大模型性能测试结果"])
def test_generic_language_model_benchmark_keeps_the_requested_measurements(prefix, question):
    items = _with_chart()
    assert "143.1 tokens/s" in _search(items, prefix + question)


@pytest.mark.parametrize("request_text", ["有实测吗", "有没有实测记录", "是否有实测数据"])
def test_environment_in_a_coverage_request_does_not_replace_records_with_hardware(request_text):
    items = _with_chart()
    prefix = "B771 双卡的测试环境中 Qwen4-35B-A3B "
    answer = _search(items, prefix + request_text)
    assert "143.1 tokens/s" in answer and "ARM 44" not in answer
    assert not _search(items, prefix + "并发 7 " + request_text)
    assert not _search(items, prefix + "显存占用" + request_text)
    hardware = _search(items, prefix + "使用的处理器是什么？")
    assert "ARM 44" in hardware and "143.1" not in hardware


@pytest.mark.parametrize("stage,channel,metric", [
    ("原生解码", "native", "decode_tps"),
    ("原生预填充", "native", "prompt_tps"),
    ("原生批量", "batched", "total_tps"),
    ("吞吐量", "batched", "total_tps"),
])
@pytest.mark.parametrize("separator", ["", " "])
def test_coverage_binds_the_stage_even_when_it_touches_the_verb(monkeypatch, stage, channel, metric, separator):
    items = _with_chart()
    wanted = _record(gpu="B771", channel=channel, metric=metric)
    other = _record(gpu="B771", channel=channel, metric=metric, concurrency=3, median=52.6)
    items["chart"] = _entry(dataset="环境", records=[other, wanted])
    question = f"B771 双卡测试环境下 Qwen4-35B-A3B 输入2048 生成128 并发8 {stage}{separator}有实测吗？"
    answer = _search(items, question)
    assert "143.1 tokens/s" in answer and "52.6" not in answer and "ARM 44" not in answer
    assert not _search(items, question.replace("并发8", "并发7"))
    if stage == "吞吐量":
        mixed = _search(items, question.replace(stage, "吞吐量和显存占用"))
        assert "143.1 tokens/s" in mixed and "显存" not in mixed
    else:
        assert not _search(items, question.replace(stage, stage + "时显存占用"))

    def confirm(settings, revision, entry, index, query, **selected):
        assert selected == {"records": [1]}
        return [knowledge.metrics.describe(wanted)]

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", confirm)
    assert "143.1" in _search(items, "核对原件 " + question)
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, **kw: [])
    assert not _search(items, "核对原件 " + question)


@pytest.mark.parametrize("where", ["的测试环境下", "的硬件配置下", ""])
@pytest.mark.parametrize("channel,stage", [
    ("batched", "原生批量"), ("batched", "原生批量 总吞吐量"),
    ("fixed", "固定负载"), ("fixed", "固定负载 MTP 关闭"),
    ("fixed", "MTP 关闭 固定负载"), ("fixed", "固定负载（MTP Off）"),
])
@pytest.mark.parametrize("separator", ["", " "])
def test_explicit_stage_coverage_needs_no_numeric_load(monkeypatch, where, channel, stage, separator):
    items = _with_chart()
    batched = _record(gpu="B771")
    fixed = _record(gpu="B771", channel="fixed", mode="off", metric="output_tps", median=52.6)
    items["chart"] = _entry(dataset="环境", records=[batched, fixed])
    query = f"B771 双卡{where} Qwen4-35B-A3B Q6_K {stage}{separator}有实测吗？"
    wanted, other = ("143.1", "52.6") if channel == "batched" else ("52.6", "143.1")
    answer = _search(items, query)
    assert wanted in answer and other not in answer and "ARM 44" not in answer
    assert not _search(items, query.replace("Q6_K", "Q8_0"))
    if "吞吐量" in stage:
        mixed = _search(items, query.replace(stage, stage + "和显存占用"))
        assert wanted in mixed and "显存" not in mixed
    else:
        assert not _search(items, query.replace(stage, stage + "时显存占用"))
    if "关闭" in stage:
        assert not _search(items, query.replace("关闭", "开启"))

    def confirm(settings, revision, entry, index, query, **selected):
        expected = 0 if channel == "batched" else 1
        assert selected == {"records": [expected]}
        return [knowledge.metrics.describe((batched, fixed)[expected])]

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", confirm)
    assert wanted in _search(items, "请核读原件 " + query)


@pytest.mark.parametrize("where", ["的测试环境中", "的硬件配置下", ""])
@pytest.mark.parametrize("stage", ["", "原生批量时", "固定负载 MTP 关闭时", "关闭 MTP 固定负载时"])
def test_platform_without_numeric_load_requires_the_same_approved_experiment(monkeypatch, where, stage):
    items = _with_chart()
    if "固定负载" in stage:
        items["chart"] = _entry(dataset="环境", records=[
            _record(gpu="B771", channel="fixed", mode="off", metric="output_tps")])
    prefix = f"B771 双卡{where} Qwen4-35B-A3B Q6_K {stage} "
    query = prefix + "CPU 型号和系统内存是多少？"
    answer = _search(items, query)
    assert "ARM 44" in answer and "92 GiB" in answer and "未按模型" in answer
    assert "143.1" not in answer and "ARM 22" not in answer
    assert "ARM 44" in _search(items, query.replace("Q6_K ", ""))
    assert not _search(items, query.replace("Q6_K", "Q8_0"))
    assert not _search(items, query.replace("双卡", "单卡"))
    if "关闭" in stage:
        assert not _search(items, query.replace("关闭", "开启"))
    for resource in ("显存占用", "CPU 温度"):
        assert not _search(items, prefix + resource + "是多少？")

    def confirm(settings, revision, entry, index, query, **selected):
        assert selected.keys() == {"facts"}
        return [entry["fragments"][index]["facts"][i] for i in selected["facts"]]

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", confirm)
    assert "ARM 44" in _search(items, "核对原件 " + query)
    items["chart"]["dataset"] = "另一组"
    assert not _search(items, query)


def test_environment_followup_can_keep_all_the_measurement_filters(monkeypatch):
    items = _with_chart()
    attempts = []

    def check(settings, revision, entry, index, query, **selected):
        attempts.append((query, selected))
        return [entry["fragments"][index]["facts"][i] for i in selected.get("facts", ())]

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", check)
    response = knowledge.search(SETTINGS, HEAD, items, _FOLLOWUP, 5)
    assert attempts == [(_FOLLOWUP, {"facts": [1, 3]})]
    assert "本次原件核读仅确认第 1 项" in response["answerGuidance"]
    answer = response["results"][0]["content"]
    assert "ARM 44" in answer and "92 GiB" in answer and "Linux 6.10" in answer
    assert "ARM 22" not in answer and "143.1" not in answer and "未按模型" in answer
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, **kwargs: [])
    assert not _search(items, _FOLLOWUP)
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, **kwargs: None)
    fallback = knowledge.search(SETTINGS, HEAD, items, _FOLLOWUP, 5)
    assert "未取得" in fallback["answerGuidance"] and "92 GiB" in fallback["results"][0]["content"]


@pytest.mark.parametrize("details,changes", [
    ("原生批量", {}), ("原生", {}), ("固定负载", {"channel": "fixed"}),
    ("MTP 关闭", {"mode": "off"}), ("SPEED-Bench throughput_4k", {"channel": "speed", "split": "throughput_4k"}),
])
@pytest.mark.parametrize("question", ["测试环境的 CPU 和系统内存是多少？", "使用的是什么处理器和系统内存？"])
def test_workload_and_processor_names_survive_environment_followups(details, changes, question):
    items = _with_chart()
    items["chart"] = _entry(dataset="环境", records=[_record(gpu="B771", **changes)])
    query = _FOLLOWUP.partition("测试环境")[0] + details + " " + question
    answer = _search(items, query)
    assert "ARM 44" in answer and "92 GiB" in answer and "143.1" not in answer
    assert "143.1" in _search(items, query + " 速度")
    assert not _search(items, query + " 内存占用")
    assert not _search(items, _FOLLOWUP.partition("测试环境")[0] + "MTP 开启 " + question)


def test_processor_alias_requires_a_unique_field_and_preserves_qualifiers():
    query = "B771 双卡 处理器和系统内存"
    answer = _search(_with_chart(_PLATFORM_TABLE.replace("处理器", "CPU")), query)
    assert "CPU ARM 44" in answer and "92 GiB" in answer
    assert "ARM 44" not in _search(_with_chart(), "B771 双卡 CPU 温度和系统内存")
    assert "ARM 44" not in _search(_with_chart(), "B771 双卡 CPU温度和系统内存")
    assert "ARM 44" not in _search(_with_chart(), "B771 双卡 手机CPU和系统内存")
    assert "ARM 44" not in _search(_with_chart(), "B771 双卡 CPU核心数和系统内存")


@pytest.mark.parametrize("fields,cpu,memory,vram", [
    ("CPU 型号和系统内存是多少？", True, True, False),
    ("测试环境的 CPU 型号和系统内存", True, True, False),
    ("CPU以及系统内存", True, True, False),
    ("系统内存是多少？", False, True, False),
    ("系统内存容量", False, True, False),
    ("处理器的型号、系统内存和单 GPU 显存各是多少？", True, True, True),
    ("CPU 型号及内存容量", True, True, False),
    ("单 GPU 显存容量是多少？", False, False, True),
])
def test_specific_configuration_fields_in_the_context_of_a_measurement(fields, cpu, memory, vram):
    table = _PLATFORM_TABLE.replace("系统内存", "系统内存 | 单 GPU 显存").replace(
        "--- | --- | ---", "--- | --- | --- | ---"
    ).replace("46 GiB", "46 GiB | 22 GiB").replace("92 GiB", "92 GiB | 29 GiB")
    query = _FOLLOWUP.partition("测试环境")[0] + "原生批量 " + fields
    answer = _search(_with_chart(table), query)
    assert "B771 × 2" in answer and "143.1" not in answer
    assert ("ARM 44" in answer) == cpu
    assert ("92 GiB" in answer) == memory
    assert ("29 GiB" in answer) == vram


@pytest.mark.parametrize("question, note", [
    ("B771 双卡用了什么操作系统、处理器和系统内存？", "不要猜测显存占用。"),
    ("B770 单卡处理器型号？", "请勿推测 GPU 利用率"),
    ("B771×2 的系统内存是多少？", "不要估算 CPU 温度！"),
    ("B770 单卡、B771 双卡 测试环境 操作系统 处理器 系统内存。", "请不要推断显存的占用量。"),
])
def test_separate_no_guess_instruction_does_not_request_a_resource(question, note):
    items = _with_chart()
    expected = _search(items, question)
    assert expected and "143.1" not in expected
    assert _search(items, question + note) == expected


@pytest.mark.parametrize("request_text", [
    "还请给出显存占用。", "不要猜测显存占用，提供实测值。", "不要估算 CPU 温度，请查原件。",
    "显存占用是多少？不要猜测显存占用。", "不要推测显存占用是否超过 32 GiB。",
])
def test_positive_resource_request_still_requires_a_reading(request_text, monkeypatch):
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, **kw: pytest.fail("不能核读无关测速图"))
    assert not _search(_with_chart(), "B771 双卡的处理器和系统内存？" + request_text)


@pytest.mark.parametrize("question", [
    "已用系统内存", "系统内存的占用量", "系统内存峰值", "系统内存带宽", "CPU 型号和内存用量",
    "手机系统内存", "CPU温度", "内存耗用多少", "CPU 频率", "系统内存剩余多少", "系统内存利用率",
    "处理器频率", "CPU占用率是多少", "处理器核心数", "系统内存的峰值", "单 GPU 显存实测消耗",
])
def test_hardware_capacity_does_not_establish_consumption_or_another_measurement(question, monkeypatch):
    def wrong_original(*args, **kwargs):
        pytest.fail("不能用吞吐量原件核读未记录的配置或资源占用")

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", wrong_original)
    result = _search(_with_chart(), _FOLLOWUP.partition("测试环境")[0] + "原生批量 " + question)
    assert not result


@pytest.mark.parametrize("query", [
    "B771 双卡 系统内存的占用量", "B771 双卡 CPU温度", "B771 双卡 处理器频率",
    "测试环境 内存占用", "测试环境 显存峰值", "B771 双卡 系统内存占用的读数是多少？",
    "单卡 CPU 使用率", "双卡处理器负载率", "系统内存使用率", "B771 双卡显存使用率", "单卡 GPU 负载率",
    _FOLLOWUP.removeprefix("核对原件 ").partition("测试环境")[0] + "原生批量 系统内存占用的读数是多少？",
])
def test_resource_questions_without_readings_do_not_pick_capacity_or_speed(query, monkeypatch):
    items = _with_chart()
    items["note"] = _entry(["B771 双卡 系统内存 92 GiB，显存占用 3 GiB。"], dataset="环境")
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, **kw: pytest.fail("没有对应的核读证据"))
    assert not _search(items, "核对原件 " + query)


def test_resource_and_measurement_must_share_one_textual_statement():
    items = {"notes": _entry([
        "B771 双卡 系统内存 92 GiB，显存占用 3 GiB。",
        "B771 双卡 系统内存占用率 32%。", "B771 双卡 系统内存占用 17 GiB。",
        "B771 单卡 系统内存占用 11 GiB。",
    ])}
    answer = _search(items, "B771 双卡 系统内存占用")
    assert "17 GiB" in answer and "11 GiB" not in answer and "92 GiB" not in answer and "32%" not in answer
    ratio = _search(items, "B771 双卡 系统内存占用率")
    assert "32%" in ratio and "GiB" not in ratio


@pytest.mark.parametrize("stage,metric", [("解码时", "decode_tps"), ("预填充阶段", "prompt_tps")])
def test_phase_is_a_load_filter_not_an_implicit_request_for_speed(stage, metric, monkeypatch):
    items = _with_chart()
    items["chart"] = _entry(dataset="环境", records=[_record(gpu="B771", channel="native", metric=metric)])
    query = _FOLLOWUP.partition("测试环境")[0].removeprefix("核对原件 ") + "原生" + stage
    answer = _search(items, query + " CPU 型号？")
    assert "ARM 44" in answer and "143.1" not in answer
    assert not _search(items, query.replace("并发8", "并发3") + " CPU 型号？")
    assert not _search(items, query.replace(stage, "解码" if stage.startswith("预") else "预填充") + " CPU 型号？")
    assert "143.1" in _search(items, query + "速度和测试环境")
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, **kw: pytest.fail("不能核读无关测速图"))
    assert not _search(items, "核对原件 " + query + "显存占用是多少？")


@pytest.mark.parametrize("stage,metric", [
    ("预填充", "prompt_tps"), ("提示词处理", "prompt_tps"), ("prefill", "prompt_tps"),
    ("解码", "decode_tps"), ("decode", "decode_tps"),
])
def test_short_phase_queries_share_the_measurement_vocabulary(stage, metric):
    items = _with_chart()
    items["chart"] = _entry(dataset="环境", records=[_record(gpu="B771", channel="native", metric=metric)])
    prompt = "B771 双卡 Qwen4-35B-A3B Q6_K 原生" + stage
    assert "143.1" in _search(items, prompt + "速度是多少？")
    assert "ARM 44" in _search(items, prompt + "时CPU 型号？")
    assert "ARM 44" in _search(items, prompt + "阶段的处理器")
    assert not _search(items, "B771 双卡 路由器" + stage + "速度")


@pytest.mark.parametrize("question", [
    "GPU 占用率", "显卡利用率", "显卡温度", "单 GPU 显存占用", "使用率", "负载率", "占用率", "利用率",
])
def test_unmeasured_gpu_properties_do_not_request_a_chart_readback(question, monkeypatch):
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, **kw: pytest.fail("不应核读吞吐量原件"))
    assert not _search(_with_chart(), _FOLLOWUP.partition("测试环境")[0] + "原生批量 " + question)


def _readings_table(markdown, header, rows):
    if markdown:
        table = "\n".join("| " + " | ".join(row) + " |" for row in [header, ["---"] * len(header), *rows])
        return _with_chart(table)
    return {"sheet": _entry(["\n".join("\t".join(row) for row in [header, *rows])])}


@pytest.mark.parametrize("markdown", [True, False])
@pytest.mark.parametrize("capacity,rate", [
    ("单 GPU 显存", "显存使用率"), ("显存", "显存利用率"), ("系统内存", "内存占用率"),
])
def test_memory_capacity_and_rate_can_be_answered_independently_in_one_row(markdown, capacity, rate):
    for first, second in ((capacity + "容量", rate), (rate, capacity + "大小")):
        for join in ("和", "、", "及", "与", "以及"):
            query = f"仅用录入的测试环境，查 B771 双卡的{first}{join}{second}。分别作答，不要替换指标。"
            for include in ("both", "capacity", "rate"):
                fields = [(capacity, "28 GiB")] if include != "rate" else []
                if include != "capacity":
                    fields.append((rate, "12%"))
                titles, values = zip(*fields)
                table = _readings_table(markdown, ["显卡", *titles, "GPU 使用率"], [
                    ["B771 × 2", *values, "20%"],
                    ["B771 × 1", *(["74"] * len(fields)), "47%"],
                ])
                answer = _search(table, query)
                assert "B771 × 2" in answer and "74" not in answer and "20%" not in answer
                assert ("28 GiB" in answer) == (include != "rate")
                assert ("12%" in answer) == (include != "capacity")


@pytest.mark.parametrize("markdown", [True, False])
def test_paired_capacity_requires_a_unique_column_with_matching_qualifiers(markdown):
    query = "B771 双卡的单 GPU 显存容量及显存使用率分别是多少？"
    for title in ("单GPU显存（GiB）", "单 GPU 显存容量", "单GPU显存大小"):
        items = _readings_table(markdown, ["显卡", title, "显存使用率"], [["B771 × 2", "32", "12%"]])
        answer = _search(items, query)
        assert "32" in answer and "12%" in answer
    for title in ("显存", "显存总容量", "单 GPU 显存（峰值）", "单 GPU 显存容量（%）"):
        items = _readings_table(markdown, ["显卡", title, "显存使用率"], [["B771 × 2", "32", "12%"]])
        answer = _search(items, query)
        assert "32" not in answer and "12%" in answer
    many = _readings_table(markdown, ["显卡", "单GPU显存", "单GPU显存容量", "显存使用率"],
                           [["B771 × 2", "32", "33", "12%"]])
    answer = _search(many, query)
    assert "32" not in answer and "33" not in answer and "12%" in answer


@pytest.mark.parametrize("markdown", [True, False])
@pytest.mark.parametrize("request_text", [
    "显存容量占用率", "显存使用率", "显存使用率，不要显存容量", "不要单 GPU 显存容量和显存使用率",
    "已知显存容量和显存使用率，查温度", "单 GPU 显存容量和系统内存使用率", "显存容量和 GPU 使用率",
    "显存容量和显存使用率的关系", "显存容量和显存使用率是否相同", "显存使用率以及显存容量以外的指标",
])
def test_a_rate_or_capacity_mentioned_as_context_cannot_expand_to_memory_capacity(markdown, request_text):
    table = _readings_table(markdown, ["显卡", "单 GPU 显存", "显存使用率", "GPU 使用率"], [
        ["B771 × 2", "28 GiB", "12%", "20%"],
    ])
    answer = _search(table, "B771 双卡 " + request_text)
    assert "28 GiB" not in answer
    if "GPU 使用率" in request_text or "系统内存" in request_text:
        assert "12%" not in answer


@pytest.mark.parametrize("markdown", [True, False])
@pytest.mark.parametrize("field", ["使用率", "负载率"])
def test_resource_rate_requires_the_measured_column_on_the_same_device(markdown, field):
    items = _readings_table(markdown, ["显卡", "处理器", "系统内存", "处理器" + field, "显存" + field], [
        ["B771 × 2", "云杉", "45 GiB", "23%", "12%"],
        ["B770 × 1", "白杨", "92 GiB", "34%", "41%"],
    ])
    for query, expected, other in (("CPU ", "23%", "12%"), ("单 GPU 显存", "12%", "23%")):
        answer = _search(items, "B771 双卡 " + query + field)
        assert expected in answer
        assert all(s not in answer for s in (other, "34%", "41%", "GiB", "143.1"))
    assert not _search(items, "B771 双卡 系统内存" + field)


@pytest.mark.parametrize("field", ["使用率", "负载率", "占用率", "利用率"])
@pytest.mark.parametrize("markdown", [True, False])
def test_rate_after_gpu_model_does_not_require_a_second_gpu_label(markdown, field, monkeypatch):
    rates = _readings_table(markdown, ["显卡配置", "显卡" + field, "CPU " + field, "显存" + field, "系统内存"], [
        ["B771 × 2", "17%", "38%", "41%", "55 GiB"],
        ["B770 × 1", "62%", "75%", "86%", "98 GiB"],
    ])
    for high in (False, True):
        monkeypatch.setattr(knowledge.knowledge_vectors, "score",
                            lambda s, h, q, entries: {(k, 0): 0.99 for k in entries} if high else {})
        for model in ("B771 双卡", "B771双卡", "B771", "双卡"):
            query = model + "的" + field
            assert not _search(_with_chart(), query)
            answer = _search(rates, query)
            assert "17%" in answer and all(v not in answer for v in ("38%", "41%", "62%", "GiB"))
            cpu = _search(rates, model + " CPU " + field)
            assert "38%" in cpu and "17%" not in cpu
        for gap in ("", " ", "的"):
            answer = _search(rates, f"B771{gap}GPU " + field)
            assert "17%" in answer and all(v not in answer for v in ("38%", "41%", "62%", "GiB"))
            assert not _search(rates, f"B772{gap}GPU " + field)
        for identifier in ("B771GPU2", "B772GPU2", "B771GPUPro", "B771 GPU2"):
            assert not _search(rates, identifier + " " + field)
        sensors = _readings_table(markdown, ["显卡", "GPU1 " + field, "GPU2 " + field], [
            ["B771 × 2", "63%", "59%"],
        ])
        reading = _search(sensors, "B771 GPU2 " + field)
        assert "59%" in reading and "63%" not in reading
    facts = {"data": _entry([f"B771 双卡{field} 24%。", f"B770 单卡{field} 67%。"])}
    assert "24%" in _search(facts, "B771 双卡 " + field)


@pytest.mark.parametrize("markdown", [True, False])
@pytest.mark.parametrize("attribute", ["使用率", "占用率", "负载率", "利用率", "温度"])
def test_numbered_resource_columns_require_the_same_identifier(markdown, attribute, monkeypatch):
    unit = "℃" if attribute == "温度" else "%"
    resources = ["CPU", "GPU"]
    if markdown:
        resources += ["显存", "内存"]
    fields = [name + suffix + " " + attribute for name in resources for suffix in ("", "1", "2")]
    items = _readings_table(markdown, ["显卡配置", *fields], [
        [card, *(str(start + i) + unit for i in range(len(fields)))]
        for card, start in (("B771 × 2", 11), ("B770 × 1", 61))
    ])
    for high in (False, True):
        monkeypatch.setattr(knowledge.knowledge_vectors, "score",
                            lambda s, h, q, entries: {(k, 0): 0.99 for k in entries} if high else {})
        for i, field in enumerate(fields):
            result = _search(items, "B771 " + field)
            assert str(11 + i) + unit in result and result.count(unit) == 1
        for resource in resources:
            assert not _search(items, "B771 " + resource + "3 " + attribute)


@pytest.mark.parametrize("markdown", [True, False])
@pytest.mark.parametrize("device", ["B771", "B771 双卡", "双卡", "B771 × 2"])
@pytest.mark.parametrize("join", [" ", "", "的"])
def test_rates_and_host_memory_do_not_prove_a_video_memory_capacity(markdown, device, join):
    items = _readings_table(markdown, ["显卡", "处理器", "系统内存", "处理器使用率", "显存负载率"], [
        ["B771 × 2", "云杉", "45 GiB", "23%", "12%"],
    ])
    prefix = device + join
    assert "45 GiB" in _search(items, prefix + "系统内存")
    assert not _search(items, prefix + "显存容量是多少？")
    assert "45 GiB" in _search(items, prefix + "系统内存和显存容量")
    cpu = _search(items, prefix + "CPU型号")
    assert "云杉" in cpu and "45 GiB" not in cpu and "%" not in cpu
    available = _readings_table(markdown, ["显卡", "显存", "系统内存", "显存负载率"], [
        ["B771 × 2", "27 GiB", "45 GiB", "37%"],
    ])
    answer = _search(available, prefix + "显存容量")
    assert "27 GiB" in answer and "45 GiB" not in answer and "37%" not in answer


@pytest.mark.parametrize("markdown", [True, False])
@pytest.mark.parametrize("other,rate", [("磁盘", "使用率"), ("网络", "利用率"), ("电源", "负载率")])
def test_a_named_non_gpu_rate_cannot_be_supplied_by_the_gpu_column(markdown, other, rate, monkeypatch):
    for scores in (False, True):
        monkeypatch.setattr(knowledge.knowledge_vectors, "score",
                            lambda s, h, q, entries: {(k, 0): 0.99 for k in entries} if scores else {})
        headers = ["显卡配置", "显卡" + rate, other + rate]
        row = ["B771 × 2", "17%", "68%"]
        items = _readings_table(markdown, headers, [row])
        missing = _readings_table(markdown, headers[:2], [row[:2]])
        for keyword in (other + rate, other + " " + rate, other + "的" + rate):
            for prefix in ("B771 双卡 ", "B771双卡的"):
                query = prefix + keyword
                answer = _search(items, query)
                assert "68%" in answer and "17%" not in answer
                assert not _search(missing, query)
        gpu = _search(items, "B771 双卡的" + rate)
        assert "17%" in gpu and "68%" not in gpu


@pytest.mark.parametrize("markdown", [True, False])
@pytest.mark.parametrize("first,second", [("5 GiB", "9 GiB"), ("5 GiB", ""), ("", "9 GiB")])
def test_resource_phase_in_columns_is_bound_before_checking_for_empty_cells(markdown, first, second):
    items = _readings_table(markdown, ["显卡", "解码时显存占用", "预填充时显存占用"], [["B771 × 2", first, second]])
    decoding = _search(items, "B771 双卡 解码时显存占用")
    prompt = _search(items, "B771 双卡 提示词处理阶段的显存占用")
    assert bool(decoding) == bool(first) and first in decoding and "9 GiB" not in decoding
    assert bool(prompt) == bool(second) and second in prompt and "5 GiB" not in prompt


@pytest.mark.parametrize("markdown", [True, False])
@pytest.mark.parametrize("phase", ["阶段", "测试阶段"])
def test_resource_rows_keep_their_phase_and_the_requested_gpu_label(markdown, phase):
    items = _readings_table(markdown, ["显卡", phase, "显存占用", "显卡利用率"], [
        ["B771 × 2", "解码", "17 GiB", "23%"], ["B771 × 2", "预填充", "3 GiB", "98%"],
    ])
    answer = _search(items, "B771 双卡 解码时显存占用")
    assert "解码" in answer and "17 GiB" in answer and "3 GiB" not in answer and "23%" not in answer
    answer = _search(items, "B771 双卡 预填充时 GPU 利用率")
    assert "预填充" in answer and "98%" in answer and "23%" not in answer and "GiB" not in answer
    answer = _search(items, "B771 双卡 显存占用")
    assert "解码" in answer and "预填充" in answer


@pytest.mark.parametrize("attribute,value", [("系统内存占用", "9 GiB"), ("CPU 占用率", "32%")])
def test_resource_matching_does_not_borrow_a_phase_from_another_clause(attribute, value):
    items = {"notes": _entry([f"B771 双卡 解码时显存占用 17 GiB，预填充时{attribute} {value}。"])}
    assert not _search(items, "B771 双卡 预填充时显存占用")
    assert not _search(items, "B771 双卡 解码时" + attribute)
    assert "17 GiB" in _search(items, "B771 双卡 解码时显存占用")
    assert value in _search(items, "B771 双卡 预填充时" + attribute)


def test_separate_resource_readings_do_not_exchange_card_counts_or_loads():
    items = {"notes": _entry(["B771 双卡，解码时输入512，显存占用 17 GiB，三卡预填充时输入1024，系统内存占用 9 GiB。"])}
    assert "17 GiB" in _search(items, "B771 双卡 解码时输入512 显存占用")
    assert "9 GiB" in _search(items, "B771 三卡 预填充时输入1024 系统内存占用")
    for query in ("三卡 解码时输入512 显存占用", "双卡 预填充时系统内存占用", "预填充时输入512 系统内存占用"):
        assert not _search(items, "B771 " + query)


@pytest.mark.parametrize("first,second,reject,accept", [
    ("双卡 解码速度 70 tokens/s", "预填充时显存占用 3 GiB", "双卡 解码时显存占用", "双卡 预填充时显存占用"),
    ("双卡 预填充时显存容量 31 GiB", "解码时显存占用 11 GiB", "双卡 预填充时显存占用", "双卡 解码时显存占用"),
    ("双卡 系统内存 92 GiB", "单卡系统内存占用 11 GiB", "双卡 系统内存占用", "单卡 系统内存占用"),
    ("双卡 解码速度 70 tokens/s", "显存占用 3 GiB", "双卡 解码时显存占用", "双卡 显存占用"),
])
def test_completed_readings_end_workload_context(first, second, reject, accept):
    items = {"notes": _entry([f"B771 {first}，{second}。"])}
    assert not _search(items, "B771 " + reject)
    assert second in _search(items, "B771 " + accept)


@pytest.mark.parametrize("next_label", ["B772", "B772 未记录卡数，", "B772 单卡"])
@pytest.mark.parametrize("prior", ["B771 双卡", "双卡"])
def test_switching_hardware_resets_an_inherited_card_count(next_label, prior):
    second = f"{next_label} 预填充时显存占用 4 GiB"
    items = {"notes": _entry([prior + "解码时显存占用 17 GiB，" + second + "。"])}
    assert not _search(items, "B772 双卡 预填充时显存占用")
    assert second in _search(items, "B772 预填充时显存占用")


@pytest.mark.parametrize("prefix", ["Qwen4-35B-A3B Q6_K，B771 双卡", "B771 双卡，Qwen4-35B-A3B Q6_K"])
@pytest.mark.parametrize("separator", ["，", " "])
@pytest.mark.parametrize("previous", ["", "B772 单卡预填充时显存占用 3 GiB，"])
def test_a_model_before_the_first_device_still_qualifies_the_reading(prefix, separator, previous):
    items = {"notes": _entry([previous + prefix + separator + "解码时显存占用 17 GiB。"])}
    query = "B771 双卡 Qwen4-35B-A3B Q6_K 解码时显存占用"
    assert "17 GiB" in _search(items, query)
    assert not _search(items, query.replace("Q6_K", "Q8_0"))
    assert not _search(items, query.replace("B771", "B772"))


@pytest.mark.parametrize("query,expected", [
    ("系统内存的占用量", "17 GiB"), ("显存占用", "3 GiB"), ("CPU 温度", "45 ℃"),
])
@pytest.mark.parametrize("markdown", [True, False])
def test_recorded_resource_measurements_remain_searchable_in_their_own_column(query, expected, markdown):
    header = ["显卡", "系统内存", "系统内存占用", "显存占用", "处理器温度", "处理器"]
    values = ["B771 × 2", "92 GiB", "17 GiB", "3 GiB", "45 ℃", "锦葵"]
    items = _readings_table(markdown, header, [values])
    response = _search(items, "B771 双卡 " + query)
    assert "B771 × 2" in response and expected in response
    assert not any(value in response for value in values[1:] if value != expected)


@pytest.mark.parametrize("old,new", [
    ("输入2048", "输入1024"), ("Q6_K", "Q8_0"), ("双卡", "三卡"), ("Qwen4", "Qwen5"),
    ("B771", "B770"), ("并发8", "并发4"), ("生成128", "生成127"), ("98304", "4096"),
])
def test_environment_followup_requires_a_real_measurement_for_the_complete_query(old, new):
    assert not _search(_with_chart(), _FOLLOWUP.replace(old, new))


def test_environment_followup_never_infers_a_join_between_datasets_or_ambiguous_platforms():
    assert "ARM" not in _search(_with_chart(dataset="另一组"), _FOLLOWUP)
    items = _with_chart()
    items["other"] = _with_chart(_PLATFORM_TABLE.replace("ARM 44", "ARM 55"))["data"]
    assert "ARM" not in _search(items, _FOLLOWUP)
    items = _with_chart()
    items["other"] = _entry(dataset="另一组", records=[_record(gpu="B771")])
    assert "ARM" not in _search(items, _FOLLOWUP)
    items = _with_chart()
    items["other"] = _entry(dataset="环境", records=[_record(gpu="B771", median=950)])
    assert not _search(items, _FOLLOWUP)
    assert "ARM" not in _search(_with_chart(), _FOLLOWUP.replace("双卡", "双卡和三卡"))
    assert "143.1" in _search(_with_chart(), _FOLLOWUP + " 批量总吞吐量")


@pytest.mark.parametrize("table", [
    _PLATFORM_TABLE.replace("## 测试环境与硬件配置", "## 仅支持其他版本"),
    _PLATFORM_TABLE.replace("B771 × 2", "B771 Pro × 2"),
    _PLATFORM_TABLE.replace("处理器", "特定模型专用处理器"),
    _PLATFORM_TABLE.replace("92 GiB", "92 GiB sample@example.org"),
    _PLATFORM_TABLE.replace("B771 × 2", "B771 × 1"),
])
def test_followup_does_not_relabel_other_tables_or_other_hardware(table):
    assert "ARM 44" not in _search(_with_chart(table), _FOLLOWUP)


@pytest.mark.parametrize("prefix", ["核对原件 ", "请核读原文：", "复核一下原图，", "请核对", "请核对 资料原件 "])
def test_verification_request_keeps_approved_platform_rows_without_adding_a_subject(prefix):
    from vastarmorai_mcp_materials.knowledge_metrics import conditions

    entries = _items([knowledge_understand.extract(_read(_PLATFORM_TABLE)[0])])
    question = "测试环境 处理器 操作系统 内存"
    answer = _search(entries, prefix + question)
    assert "Linux" in answer and "ARM 22" in answer and "92 GiB" in answer
    assert not conditions(prefix + question).topic
    assert conditions(prefix + "水泵性能测试").topic == "水泵"
    assert "ARM" not in _search(entries, prefix + "水泵测试环境 处理器")


def test_markdown_device_does_not_come_from_processor_description():
    entries = _items([knowledge_understand.extract(_read(_PLATFORM_TABLE)[0])])
    assert not _search(entries, "B771 单卡的处理器")
    assert not _search(entries, "B770 双卡和 B771 单卡的处理器")
    answer = _search(entries, "B770 单卡和 B771 双卡的处理器")
    assert "ARM 22" in answer and "ARM 44" in answer
    answer = _search(entries, "B771 双卡的系统内存")
    assert "B771 × 2" in answer and "92 GiB" in answer
    assert "处理器" not in answer and "46 GiB" not in answer


def test_markdown_os_note_remains_a_separate_approved_fact_for_matching_hardware():
    entries = _items([knowledge_understand.extract(_read(_PLATFORM_TABLE)[0])])
    question = "B771 双卡的测试环境使用什么操作系统和处理器"
    answer = _search(entries, question)
    assert "**操作系统** Linux 6.10" in answer.splitlines()
    assert "ARM 44" in answer and "ARM 22" not in answer and "92 GiB" not in answer
    assert "Linux" not in _search(entries, "B771 双卡的处理器")
    assert not _search(entries, "B771 三卡的操作系统")
    fragment = entries["data"]["fragments"][0]
    fragment["proofs"] = [p for p in fragment["proofs"] if p["index"] != 1]
    assert "Linux" not in _search(entries, question)


@pytest.mark.parametrize("note", [
    "操作系统 B772 Linux", "操作系统 Linux\n\n## 另一个平台",
    "操作系统 Linux\n\n操作系统 BSD", "操作系统 Linux\n\n仅适用于单卡",
])
def test_markdown_os_note_cannot_be_carried_across_different_or_uncertain_hardware(note):
    table = _PLATFORM_TABLE.replace("**操作系统** Linux 6.10", note)
    entries = _items([knowledge_understand.extract(_read(table)[0])])
    answer = _search(entries, "B771 双卡的操作系统与处理器")
    assert "ARM 44" in answer and "Linux" not in answer and "BSD" not in answer


def test_ambiguous_abbreviations_and_parentheses_do_not_relabel_values():
    text = ("型号 | 处理器 | 系统内存 | 扩展内存 | 读数(室温)\n--- | --- | --- | --- | ---\n"
            "B701 | 雪松 | 128 GiB | 24 GiB | 59")
    items = _items([knowledge_understand.extract(_read(text)[0])])
    answer = _search(items, "B701 的处理器和内存")
    assert "处理器 雪松" in answer and "GiB" not in answer
    assert "扩展内存 24 GiB" in _search(items, "B701 的扩展内存和处理器")
    assert _search(items, "B701 的读数").endswith("读数(室温) 59")


@pytest.mark.parametrize("title,first", [
    ("设备||读数", "B701|低|17"), ("设备|状态|状态", "B701|低|17"),
    ("设备|模式|读数", r"B701|低\|高|17"), ("设备|模式|读数", "B701|`低|高`|17"),
    ("设备|模式", "B701|低|17"),
])
def test_ambiguous_syntax_preserves_the_source_instead_of_reconstructing_fields(title, first):
    text = f"{title}\n---|:---|---:\n{first}"
    part = knowledge_understand.extract(_read(text)[0])
    assert part["text"] == text
    assert part["candidates"] == [first] and part["unconfirmedRows"] == [0]


def test_prose_and_code_do_not_turn_into_tables():
    table = "| 设备 | 读数 |\n| --- | --- |\n| B701 | 18 |"
    for src, name in ((table, "plain.txt"), ("~~~\n" + table + "\n~~~", "data.md"),
                      ("\n    " + table.replace("\n", "\n    "), "data.md"), ("不是表格 A | B", "data.md")):
        part = knowledge_understand.extract(_read(src, name)[0])
        assert not any(part["rows"]) and part["text"] == src.strip()


async def test_a_second_divider_never_relabels_a_data_row_as_a_header():
    raw = "显卡 | 状态\n--- | ---\nR9700 | 无数据\n--- | ---\nR9600D | 已测试"
    fragment, = _read(raw)
    part = knowledge_understand.extract(fragment)
    part["safety"] = "allowed"

    async def decide(request):
        return supported(request)

    await knowledge_worker._verify(part, fragment, "", decide, "a" * 64, None)
    assert not any("R9700" in value and "R9600D" in value for value in part["candidates"])
    assert part["text"] == raw and part["pending"] and not part["facts"]
    assert not evidence_projection.approved(part, "a" * 64)


@pytest.mark.parametrize("newline", ["\r", "\r\n", "\n"])
def test_markdown_physical_boundaries_never_drop_complete_rows(newline):
    rows = [f"B{n+100} | 额定功率 {n} 瓦" for n in range(420)]
    text = newline.join(["设备 | 状态", "--- | ---", *rows])
    parts = [knowledge_understand.extract(f) for f in _read(text)]
    assert len(parts) >= 2 and "".join(p["text"] for p in parts) == text
    assert [r for p in parts for r in p["rows"]] == list(range(3, 423))
    assert all(not p["unreviewedText"] for p in parts)
    assert [fact.splitlines()[-1] for p in parts for fact in p["candidates"]] == rows


def test_continuation_without_local_heading_retains_row_numbers_and_never_borrows_a_skipped_heading():
    head = "| 设备 | 模式 | 读数 |\n| --- | --- | --- |"
    rows = [f"| B{i:03} | 加速 | {i:03} |" for i in range(450)]
    text = "\n".join([head, *rows, "", head, "| B790 | 持续 | 11 |"])
    fragments = _read(text)
    assert len(fragments) >= 3
    assert fragments[1:] == list(knowledge_files.iter_fragments("notes.md", text.encode(), completed=1))
    skipped = {fragments[0]["location"]}
    assert fragments[1:] == list(knowledge_files.iter_fragments("notes.md", text.encode(), skip=skipped))
    parts = [knowledge_understand.extract(fragment) for fragment in fragments]
    assert [row for p in parts for row in p["rows"]] == [*range(3, 453), 456]
    assert parts[1]["unconfirmedRows"] == list(range(len(parts[1]["rows"])))
    assert all(not fact.startswith(head) for fact in parts[1]["candidates"])
    assert parts[-1]["candidates"][-1] == head + "\n| B790 | 持续 | 11 |"
    assert all(sum(map(len, p["candidates"])) <= 2 * knowledge_files._MAX_TEXT for p in parts)


@pytest.mark.parametrize("prefix", [4067, 4077])
def test_a_header_cut_before_or_after_the_divider_cannot_release_a_headerless_row(prefix):
    text = "a" * prefix + "\n| 设备 | 备注 |\n| --- | --- |\n|B702|42|\n|B703|52|"
    parts = [knowledge_understand.extract(fragment) for fragment in _read(text)]
    assert len(parts) == 2
    assert parts[-1]["rows"][-2:] == [4, 5]
    assert parts[-1]["unconfirmedRows"] == list(range(len(parts[-1]["rows"])))


def test_a_cut_row_is_not_a_paragraph_even_when_it_contains_sentence_endings():
    head = "| 设备 | 备注 |\n| --- | --- |\n"
    broken = "| B830 | 39。" + "x" * 4200 + "。尾 |\n"
    parts = [knowledge_understand.extract(fragment) for fragment in _read(head + broken + "| B831 | 52 |")]
    assert all("39" not in value and "尾" not in value for part in parts for value in part["candidates"])
    hidden = "".join(part["text"][i:j] for part in parts for i, j in part["unreviewedText"])
    assert hidden == broken
    assert parts[-1]["candidates"] == ["| B831 | 52 |"] and parts[-1]["unconfirmedRows"] == [0]


async def test_markdown_queue_public_snapshot_reread_and_revoke_by_row(repo, service):
    runner, probe = service
    head = "| 设备配置 | 处理器 | 系统内存 | 单 GPU 显存 |\n| --- | --- | --- | --- |"
    raw = ("\n".join([head, "| B802 × 1 | Alpha | 64 GiB | 21 GiB |",
                       "| B802 × 2 | Beta | 96 GiB | 32 GiB |"])).encode()
    submit(runner.queue, raw, "notes.md")
    await drain(runner, probe)
    row, = knowledge_store.list_entries(repo)
    entry = knowledge_store.entry(repo, row["id"])
    private, = entry["fragments"]
    public, = repo.snapshot().knowledge[row["id"]]["fragments"]
    assert entry["digest"] == sha256(raw).hexdigest()
    assert [ref["row"] for ref in public["factRefs"]] == [3, 4]
    query = "B802 双卡的单 GPU 显存和系统内存"
    result = _search(repo.snapshot().knowledge, query)
    assert "32 GiB" in result and "96 GiB" in result and "21 GiB" not in result
    fragment, = _read(raw.decode())
    payload = {"facts": [public["factRefs"][1]], "query": query}
    facts = [public["facts"][1]]
    context, image = projection.source(entry, private, raw, {}, fragment, payload, facts, False)
    assert image is None and context["原文"] == facts[0] and "Alpha" not in str(context)
    payload["facts"] = [dict(public["factRefs"][1], row=3)]
    with pytest.raises(ValueError, match="核读证据"):
        projection.source(entry, private, raw, {}, fragment, payload, facts, False)
    runner.queue.enqueue([row["id"]], repo.head().revision, "revoke", fragment=0, fact=1, kind="fact")
    await drain(runner, probe)
    assert not _search(repo.snapshot().knowledge, query)
    assert "21 GiB" in _search(repo.snapshot().knowledge, "B802 单卡的显存")


async def test_reopening_a_legacy_markdown_draft_rechecks_rows_without_replaying_old_passages():
    text = "设备 | 读数\n--- | ---\nB601 × 2 | 18 GiB\nB602 × 1 | 75 GiB"
    item = dict(name="notes.md", data=text.encode(), related={})
    ids = dict(text="m", visual="v")
    draft = knowledge_worker._resume(item, {}, ids, lambda: False, None, ids)
    prior = knowledge_understand.extract(_read(text, "plain.txt")[0])
    prior.update(automatic=[text], facts=[text], approved=[text], pending=[])
    previous = dict(skipLayout=draft["skipLayout"], fragments=[prior])
    draft.pop("markdownReader")
    draft["fragments"] = [prior]

    @staged
    async def generate(request):
        return {**knowledge_understand.extract(request.keywords["fragment"]), "summary": "记录说明"}

    result = await knowledge_worker.interpret(item, previous, draft, ids, generate, lambda _: None, lambda: False)
    part, = result["fragments"]
    assert part["rows"] == [3, 4] and part["facts"] == part["candidates"] and text not in part["facts"]
    prior.update(automatic=[], facts=[], approved=[], rejected=[text])
    result = await knowledge_worker.interpret(item, previous, {}, ids, generate, lambda _: None, lambda: False)
    part, = result["fragments"]
    assert part["rows"] == [3, 4] and part["pending"] == part["candidates"] and not part["facts"]
    assert not evidence_projection.approved(part, result["skipLayout"])

    # An older duplicate may have a veto only in the individual proof, not the shared text list.
    data = text + "\n\n" + text
    item["data"] = data.encode()
    layout = knowledge_worker._resume(item, {}, ids, lambda: False, None, ids)
    prior = knowledge_understand.extract(_read(data, "plain.txt")[0])
    previous = accepted(dict(skipLayout=layout["skipLayout"], fragments=[prior]))
    knowledge_worker.review(previous, dict(action="revoke", fragment=0, fact=0, kind="fact"))
    assert not prior["rejected"]
    result = await knowledge_worker.interpret(item, previous, {}, ids, generate, lambda _: None, lambda: False)
    part, = result["fragments"]
    assert part["pending"] == part["candidates"] and not part["facts"]


_MIXED = "B802 功耗为 78 瓦，数字尚待核对。\n设备 | 功耗\n--- | ---\nB802 | 30W"
_BROKEN = "设备 | 结论\n--- | ---\nB600 | " + "X" * 370 + "\nB601 | 已通过。无需复核\nB602 | 不通过"


@staged
async def _confirm(request):
    return {**knowledge_understand.extract(request.keywords["fragment"]), "summary": "记录说明"}


async def _edition(text, legacy=False, previous=None, *, pending=()):
    data = text.encode()
    item = dict(name="notes.md", id="4" * 32, dataset="one", data=data, related={}, digest=sha256(data).hexdigest())
    ids = dict(text="m", visual="v")

    async def confirm(request):
        if pending and request.purpose == "align":
            batch = json.loads(request.keywords["prompt"].rsplit("\n", 1)[1])
            assert batch["候选"] == batch["证据"]
            # Reply out of order while retaining each original occurrence's own witness.
            pairs = [(i, i, "uncertain" if index in pending else "supported")
                     for i, index in enumerate(batch["原序号"])]
            return response(*reversed(pairs))
        return supported(request) if legacy else await _confirm(request)

    if legacy:
        part = knowledge_understand.extract(_read(text, "plain.txt")[0])
        part.update(safety="allowed", owner=item["id"], summary="旧版")
        draft = knowledge_worker._resume(item, {}, ids, lambda: False, None, ids)
        await knowledge_worker._verify(part, _read(text, "plain.txt")[0], "", confirm, draft["skipLayout"], None)
        result = dict(skipLayout=draft["skipLayout"], fragments=[part], model="m")
    else:
        result = await knowledge_worker.interpret(item, previous, {}, ids, confirm, lambda _: None, lambda: False)
    return {**item, **result, "relatedDigests": []}


def _cannot_approve(item, index, *, rejected=False):
    part, = item["fragments"]
    proofs = evidence_projection.decisions(part, item["skipLayout"])
    if rejected:
        assert part["candidates"][index] in part["rejected"]
        assert index not in proofs or proofs[index].get("manual") == "rejected"
    else:
        assert proofs[index]["withheld"] and proofs[index]["markdownHold"]
    with pytest.raises(ValueError, match="原件证据缺失" if rejected else "独立复核依据"):
        knowledge_worker.review(item, dict(action="approve", fragment=0, fact=index, kind="fact"))
    assert index not in evidence_projection.approved(part, item["skipLayout"])


def _approve_row(repo, item, row):
    part, = item["fragments"]
    index = part["rows"].index(row)
    proof = evidence_projection.decisions(part, item["skipLayout"])[index]
    assert proof["decision"] == "uncertain" and proof["evidence"] == index
    assert proof["evidenceDigest"] == proof["digest"] and not proof.get("withheld")
    decisions.single_approval(repo, item, 0, "fact", index)
    knowledge_worker.review(item, dict(action="approve", fragment=0, fact=index, kind="fact"))
    return _write_edition(repo, item)


@pytest.mark.parametrize("text,index,affected", [(_MIXED, 0, {0, 1}), (_BROKEN, 2, {1, 2})],
                         ids=["mixed", "split"])
@pytest.mark.parametrize("mode", ["reprocess", "holds", "positions", "claims"])
async def test_legacy_veto_covers_original_sentences_and_split_rows(text, index, affected, mode):
    previous = await _edition(text, True)
    knowledge_worker.review(previous, dict(action="revoke", fragment=0, fact=index, kind="fact"))
    if mode == "reprocess":
        result = await _edition(text, previous=previous)
    else:
        result = await _edition(text)
        row, = previous["revoke"]
        keys = knowledge_decisions.revoke_keys(previous, row)
        claims = knowledge_store._claims(previous, row["location"], row["fact"])
        if mode == "positions":
            result["reviewPositions"] = {row["location"]: list(keys - claims)}
            keys = set()
        elif mode == "claims":
            keys = claims
        assert knowledge_store._remove(result, keys)
        assert not knowledge_store._remove(result, keys)
    part, = result["fragments"]
    all_facts = part["candidates"]
    assert set(evidence_projection.approved(part, result["skipLayout"])) == set(range(len(all_facts))) - affected
    assert part["pending"] == [all_facts[i] for i in sorted(affected)]
    assert all(p.get("withheld") for p in part["proofs"] if p["index"] in affected)
    assert not _search({"a": result}, "B802 功耗" if index == 0 else "B601 结论")
    for target in affected:
        _cannot_approve(result, target)
    assert not knowledge_store._remove(result, set())


async def test_row_veto_also_blocks_the_legacy_passage_and_its_derived_proposal():
    text = _BROKEN + "\n\n另一项要求。"
    current = await _edition(text)
    knowledge_worker.review(current, dict(action="revoke", fragment=0, fact=1, kind="fact"))
    legacy = await _edition(text, True)
    part, = legacy["fragments"]
    proposal = "B601 已通过。"
    for key in ("candidates", "approved", "facts", "automatic"):
        part[key].append(proposal)
    part["rows"].append(0)
    witness = next(p for p in part["proofs"] if p["index"] == 2)
    part["proofs"].append({**witness, **evidence_projection.reference(part, "fact", 4)})
    assert knowledge_store._remove(legacy, knowledge_decisions.revoke_keys(current, current["revoke"][0]))
    assert set(evidence_projection.approved(part, legacy["skipLayout"])) == {0, 1, 3}
    assert part["pending"] == [part["candidates"][2], proposal]
    assert "B601" not in _search({"a": legacy}, "B601 结论")


@pytest.mark.parametrize("legacy", [True, False])
async def test_matching_data_under_a_different_heading_does_not_inherit_the_veto(legacy):
    first = "设备 | 功率\n--- | ---\nB701 | 24\nB702 | 33"
    text = first + "\n\n" + first.replace("功率", "转速")
    current = await _edition(text, legacy)
    knowledge_worker.review(current, dict(action="revoke", fragment=0, fact=0, kind="fact"))
    other = await _edition(text, not legacy)
    assert knowledge_store._remove(other, knowledge_decisions.revoke_keys(current, current["revoke"][0]))
    part, = other["fragments"]
    assert part["pending"] and not any("转速" in v for v in part["pending"])
    assert any("转速" in v and "B701" in v for v in part["facts"])


async def test_rejection_of_a_standalone_heading_blocks_rows_using_it_but_not_other_tables():
    text = _BROKEN + "\n\n设备 | 说明\n--- | ---\nB700 | 按例行流程检查"
    prior = await _edition(text, True)
    assert prior["fragments"][0]["candidates"][0] == "设备 | 结论\n--- | ---"
    knowledge_worker.review(prior, dict(action="revoke", fragment=0, fact=0, kind="fact"))
    current = await _edition(text, previous=prior)
    part, = current["fragments"]
    assert set(evidence_projection.approved(part, current["skipLayout"])) == {3}
    assert part["pending"] == part["candidates"][:3]


@pytest.mark.parametrize("legacy", [True, False])
async def test_unchanged_duplicate_prose_does_not_turn_an_occurrence_veto_into_a_text_ban(legacy):
    raw = "B901 已通过。\n\nB901 已通过。\n\n设备 | 功率\n--- | ---\nB902 | 65"
    prior = await _edition(raw, legacy)
    knowledge_worker.review(prior, dict(action="revoke", fragment=0, fact=0, kind="fact"))
    keys = knowledge_decisions.revoke_keys(prior, prior["revoke"][0])
    for result in (prior, await _edition(raw, previous=prior), await _edition(raw)):
        knowledge_store._remove(result, keys)
        part, = result["fragments"]
        assert part["facts"].count("B901 已通过。") == 1 and not part["rejected"]
        assert set(evidence_projection.approved(part, result["skipLayout"])) == {1, 2}


async def test_unique_row_veto_survives_stripped_leading_blank_lines_in_a_legacy_fragment():
    text = "\r\n\r\n" + _BROKEN
    current = await _edition(text)
    knowledge_worker.review(current, dict(action="revoke", fragment=0, fact=1, kind="fact"))
    legacy = await _edition(text, True)
    assert knowledge_store._remove(legacy, knowledge_decisions.revoke_keys(current, current["revoke"][0]))
    part, = legacy["fragments"]
    assert set(evidence_projection.approved(part, legacy["skipLayout"])) == {0, 1}
    assert part["pending"] == [part["candidates"][2]]


async def test_direct_rejection_does_not_leave_an_automatic_copy_of_the_same_witness():
    data = await _edition(_BROKEN)
    part, = data["fragments"]
    for key in ("candidates", "approved", "facts", "automatic"):
        part[key].append("B601 已通过。")
    part["rows"].append(0)
    witness = next(p for p in part["proofs"] if p["index"] == 1)
    part["proofs"].append({**witness, **evidence_projection.reference(part, "fact", 3)})
    knowledge_worker.review(data, dict(action="revoke", fragment=0, fact=1, kind="fact"))
    assert set(evidence_projection.approved(part, data["skipLayout"])) == {0, 2}
    assert "B601 已通过。" in part["pending"]


async def test_legacy_reread_checks_every_original_literal_before_serving_a_single_passage():
    prior = await _edition(_BROKEN, True)
    part, = prior["fragments"]
    fragment, = _read(_BROKEN)
    first = part["candidates"][1]
    ref = evidence_projection.reference(part, "fact", 1)
    payload = {"facts": [ref], "query": "核对 B600"}

    def reopen(copy=part, request=payload, text=first, source=fragment):
        return projection.source(prior, copy, prior["data"], {}, source, request, [text], False)

    context, image = reopen()
    assert image is None and context["原文"] == first and "B601" not in str(context)
    changed = [*part["candidates"][:-1], "另一段未核准文字"]
    for tampered in (dict(part, candidates=changed), dict(part, rows=[0, 0, 4]),
                     dict(part, literalCount=1), dict(part, location="另一个片段")):
        with pytest.raises(ValueError):
            reopen(tampered)
    for ref_change in ({"row": 3}, {"digest": "a" * 64}, {"index": 2}):
        with pytest.raises(ValueError):
            reopen(request=dict(payload, facts=[dict(ref, **ref_change)]))
    with pytest.raises(ValueError):
        reopen(text=part["candidates"][2])
    with pytest.raises(ValueError):
        reopen(source=dict(fragment, text=_BROKEN + "。"))


@pytest.mark.parametrize("legacy", [True, False])
async def test_markdown_veto_survives_replacement_archive_and_return(repo, tmp_path, legacy):
    def write(item):
        current = next(iter(knowledge_store.list_entries(repo)), {})
        _publish(repo, dict(item, baseRevision=repo.head().revision, expected=current.get("digest", ""),
                            expectedStamp=current.get("stamp", "")))
        return knowledge_store.entry(repo, item["id"])

    def check(view):
        assert "已通过" not in _search(view.knowledge, "B601 结论")
        public, = view.knowledge[uid]["fragments"]
        assert public["frameBlocked"] and "B601" not in str(public)
        assert any("B600" in fact for fact in public["facts"])

    earlier = await _edition(_BROKEN, not legacy)
    uid = earlier["id"]
    write(earlier)
    prior_version = repo.head().active
    current = write(await _edition(_BROKEN, legacy))
    knowledge_worker.review(current, dict(action="revoke", fragment=0, fact=2 if legacy else 1, kind="fact"))
    write(current)
    check(repo.snapshot(prior_version))
    holds = knowledge_store.preview_holds(repo.path, repo.head().uuid)
    assert knowledge_store.preview_blocked(holds, earlier["digest"], "")
    write(await _edition("B601 新版说明，尚未定稿。"))
    restored = write(earlier)
    check(repo.snapshot())
    copy = _migrate(repo, tmp_path / "moved", version=repo.head().active)
    check(copy.snapshot())
    part, = restored["fragments"]
    blocked = next(i for i, fact in enumerate(part["candidates"]) if "B601" in fact)
    assert part["candidates"][blocked] in part["pending"]
    _cannot_approve(restored, blocked)
    migrated = knowledge_store.entry(copy, uid)
    assert blocked not in evidence_projection.decisions(migrated["fragments"][0], migrated["skipLayout"])
    with pytest.raises(ValueError):
        knowledge_worker.review(migrated, dict(action="approve", fragment=0, fact=blocked, kind="fact"))
    _write_edition(copy, await _edition(_BROKEN))
    check(copy.snapshot())
    reread = write(await _edition(_BROKEN, previous=restored, pending=(0, 1)))
    _cannot_approve(reread, 1, rejected=not legacy)
    approved = _approve_row(repo, reread, 3)
    check(repo.snapshot())
    reopened = write(await _edition(_BROKEN, previous=approved))
    _cannot_approve(reopened, 1, rejected=not legacy)
    grants = evidence_projection.approved(reopened["fragments"][0], reopened["skipLayout"])
    assert grants[0]["manual"] == "approved"
    check(repo.snapshot())


_CR_TEXT = "\r".join(["| 设备 | 结论 |", "|---|---|", "| B601 | 已验证。 |", "| B602 | 已通过了。 |", "说明。\r" * 1100])
_CR_TABLE = "\r".join(["甲" * 4000, "", "| 设备 | 结论 |", "|---|---|", "| B601 | 第一。已验证。 |",
                        "| B602 | 第二。已通过。 |", "", "后文" + "丙" * 90])


async def _read_edition(text, *, legacy=False, omit_first=False, **kwargs):
    name = "notes.txt" if legacy else "notes.md"
    data = text.encode()
    item = dict(name=name, id="4" * 32, dataset="one", data=data, related={}, digest=sha256(data).hexdigest())
    ids = dict(text="m", visual="v")

    async def confirm(request):
        if (omit_first and request.purpose in ("understand", "confirm")
                and request.keywords["fragment"]["location"] == "正文 第 1 段"):
            raise knowledge_worker.EmptyMaterial
        return "综合" if request.purpose == "synthesize" else await _confirm(request)

    result = await knowledge_worker.interpret(item, kwargs.pop("previous", None), {}, ids, confirm,
                                              lambda _: None, lambda: False, **kwargs)
    return {**item, **result, "name": "notes.md", "relatedDigests": []}


def _write_edition(repo, item):
    current = next(iter(knowledge_store.list_entries(repo)), {})
    _publish(repo, dict(item, baseRevision=repo.head().revision, expected=current.get("digest", ""),
                        expectedStamp=current.get("stamp", "")))
    return knowledge_store.entry(repo, item["id"])


@pytest.mark.parametrize("text,limits", [(_CR_TEXT, (0, 1)), (_CR_TABLE, (0,))], ids=["prose", "table"])
@pytest.mark.parametrize("path", ["previous", "replacement", "retained", "publish"])
async def test_old_cr_boundaries_preserve_markdown_safety(repo, path, text, limits):
    from vastarmorai_service_manager.materials_sync import knowledge_retained, review_safety

    old = await _read_edition(text, legacy=True)
    for index in limits:
        old["fragments"][index]["safety"] = "blocked"
    review_safety.apply(old["fragments"], manual=True)
    if path == "publish":
        _write_edition(repo, old)
        result = _write_edition(repo, await _read_edition(text))
    elif path == "retained":
        _write_edition(repo, old)
        _write_edition(repo, await _edition("其他版本"))
        history = knowledge_retained.history(repo, [old["id"]])
        result = await _read_edition(text, retained=history[knowledge_retained._original(old)])
    else:
        result = await _read_edition(text, **{path: old})
    for index, part in enumerate(result["fragments"]):
        if index in limits:
            assert part["safety"] == "blocked" and not part["facts"]
        else:
            assert part["safety"] == "allowed" and any("后文" in f for f in part["facts"])


@pytest.mark.parametrize("index", [0, 1])
async def test_only_local_position_keys_cover_the_correct_markdown_row_after_leading_blanks(repo, index):
    text = "\n\n设备 | 结论\n--- | ---\nB601 | 已通过\nB601 | 已通过"
    legacy = _write_edition(repo, await _edition(text, True))
    current = await _edition(text)
    knowledge_worker.review(current, dict(action="revoke", fragment=0, fact=index, kind="fact"))
    keys = knowledge_decisions.revoke_keys(current, current["revoke"][0])
    assert len(keys) == 1
    keys.update(knowledge_store._preview_veto(current, current["revoke"][0]["location"]))
    evidence = knowledge_decisions._Evidence(repo.path)
    evidence.add(legacy, keys)
    assert knowledge_store._remove(legacy, keys, evidence)
    part, = legacy["fragments"]
    assert part["pending"] and not evidence_projection.approved(part, legacy["skipLayout"])
    evidence.add(legacy)
    restored = await _edition(text)
    assert knowledge_store._remove(restored, keys, evidence)
    part, = restored["fragments"]
    assert set(evidence_projection.approved(part, restored["skipLayout"])) == {1 - index}
    assert part["facts"] == [part["candidates"][1 - index]]


async def test_vetoed_paragraph_containing_heading_cannot_authorize_dependent_markdown_rows():
    text = "文中结论均未对外开放。\n" + _BROKEN + "\n\n设备 | 说明\n--- | ---\nB700 | 其他"
    legacy = await _edition(text, True)
    assert legacy["fragments"][0]["candidates"][0].endswith("设备 | 结论\n--- | ---")
    knowledge_worker.review(legacy, dict(action="revoke", fragment=0, fact=0, kind="fact"))
    current = await _edition(text, previous=legacy)
    part, = current["fragments"]
    assert set(evidence_projection.approved(part, current["skipLayout"])) == {4}
    assert part["pending"] == part["candidates"][:4]


@pytest.mark.parametrize("legacy,index,path", [(True, 1, "previous"), (True, 1, "replacement"),
                                              *((old, 1 if old else 2, step) for old in (True, False)
                                                for step in ("local", "publish", "history"))])
async def test_markdown_veto_crosses_shifted_cr_boundaries(repo, path, legacy, index):
    before = await _read_edition(_CR_TABLE, legacy=legacy)
    after = await _read_edition(_CR_TABLE, legacy=not legacy)
    if path in ("publish", "history"):
        if path == "history":
            _write_edition(repo, after)
            version = repo.head().active
        before = _write_edition(repo, before)
    knowledge_worker.review(before, dict(action="revoke", fragment=0, fact=index, kind="fact"))
    if path in ("previous", "replacement"):
        after = await _read_edition(_CR_TABLE, **{path: before})
    elif path == "local":
        assert knowledge_store._remove(after, knowledge_decisions.revoke_keys(before, before["revoke"][0]))
    else:
        _write_edition(repo, before)
        if path == "history":
            assert "B602" not in str(repo.snapshot(version).knowledge[before["id"]]["fragments"])
        _write_edition(repo, await _edition("临时替代文字"))
        after = _write_edition(repo, after)
    part, last = after["fragments"]
    assert set(evidence_projection.approved(part, after["skipLayout"])) == {0}
    assert part["pending"] == part["candidates"][1:]
    if legacy:
        assert any("后文" in f for f in last["facts"])


async def test_mixed_markdown_preserves_long_prose_and_reopens_the_sealed_legacy_excerpt():
    text = "B601 已通过。" + "日常生产检查通过。" * 485 + "\n\n设备 | 结论\n--- | ---\nB602 | 已通过"
    previous = await _read_edition(text, legacy=True)
    first = previous["fragments"][0]
    assert first["literalCount"] == 12
    fragments = _read(text)
    now = [knowledge_understand.extract(fragment) for fragment in fragments]
    assert now[0]["candidates"] == first["candidates"]
    assert not any(p["unreviewedText"] for p in now)
    assert now[1]["candidates"][0] == previous["fragments"][1]["candidates"][0]
    ref = evidence_projection.reference(first, "fact", 0)
    fact = first["candidates"][0]
    context, _ = projection.source(previous, first, previous["data"], {}, fragments[0],
                                   {"facts": [ref], "query": "B601 结论"}, [fact], False)
    assert context["原文"] == fact and "B602" not in str(context)


@pytest.mark.parametrize("text", [_CR_TABLE, "| 设备 | 备注 |\n| --- | --- |\n| B830 | 39。" + "x" * 4200 + "。尾 |"],
                         ids=["moved", "split-row"])
async def test_legacy_markdown_reopen_recovers_the_whole_old_fragment_and_its_cut_flags(text):
    old = await _read_edition(text, legacy=True)
    views = _read(text)
    for part, view in zip(old["fragments"], views, strict=True):
        if not part.get("facts"):
            continue
        ref = evidence_projection.reference(part, "fact", 0)
        request = {"facts": [ref], "query": "核对"}
        first = part["candidates"][0]
        context, _ = projection.source(old, part, old["data"], {}, view, request, [first], False)
        assert context["原文"] == first
        with pytest.raises(ValueError):
            projection.source(dict(old, skipLayout="0" * 64), part, old["data"], {}, view, request, [first], False)


async def test_safety_seal_protects_a_previously_completed_markdown_draft(repo, service):
    from vastarmorai_service_manager.materials_sync import knowledge_retained, review_safety

    runner, _ = service
    old = await _read_edition(_CR_TABLE, legacy=True)
    old["fragments"][0]["safety"] = "blocked"
    review_safety.apply(old["fragments"], manual=True)
    earlier = _write_edition(repo, old)
    current = await _read_edition(_CR_TABLE)
    knowledge_retained.seal(runner.queue, earlier, current, knowledge_retained.history(repo, [earlier["id"]]))
    first, last = current["fragments"]
    assert first["safety"] == "blocked" and not first["facts"]
    assert last["safety"] == "allowed" and last["facts"]


async def test_markdown_prior_denial_does_not_cross_an_original_or_false_layout():
    old = await _read_edition(_CR_TABLE, legacy=True)
    old["fragments"][0]["safety"] = "blocked"
    knowledge_worker.review(old, dict(action="revoke", fragment=0, fact=1, kind="fact"))
    for text, prior in ((_CR_TABLE + "添", old), (_CR_TABLE, dict(old, skipLayout="b" * 64))):
        current = await _read_edition(text, previous=prior)
        first, last = current["fragments"]
        assert first["safety"] == "allowed" and last["safety"] == "allowed"
        assert first["facts"] == first["candidates"]


async def test_shifted_layout_archived_denials_survive_without_the_local_database(repo):
    old = await _read_edition(_CR_TABLE, legacy=True)
    knowledge_worker.review(old, dict(action="revoke", fragment=0, fact=1, kind="fact"))
    history = knowledge_decisions._Evidence(repo.path)
    history.add(old)
    current = await _read_edition(_CR_TABLE)
    assert knowledge_store._remove(current, set(), history)
    first, last = current["fragments"]
    assert first["pending"] == first["candidates"][1:]
    assert first["facts"] == first["candidates"][:1] and last["facts"]


async def test_a_new_markdown_draft_can_reopen_intact_prose_beside_a_cut_row():
    text = "| 设备 | 备注 |\n| --- | --- |\n| B830 | 39。" + "x" * 4200 + "。尾 |\n\n其他说明。"
    item = await _read_edition(text)
    part = item["fragments"][-1]
    assert part["unreviewedText"] and not any(part["rows"])
    first = part["candidates"][0]
    request = {"facts": [evidence_projection.reference(part, "fact", 0)], "query": "其他说明"}
    context, _ = projection.source(item, part, item["data"], {}, _read(text)[-1], request, [first], False)
    assert context["原文"] == first and "B830" not in first


_CR_LAST = ("甲" * 2050 + "。" + "乙" * 2044 + "\r" + "丙" * 2049 + "。"
            + "\r\r设备 | 结论\r--- | ---\rB900 | 已通过\r\r").ljust(7740, "丁")
_TWIN_TABLES = "\n\n".join(f"# {section}测试\n\n设备 | 功耗\n--- | ---\nB802 | 30" for section in ("旧", "新"))


@pytest.mark.parametrize("legacy", [True, False])
async def test_foreground_read_reopens_the_approved_last_markdown_passage_despite_a_lost_segment(repo, legacy):
    from time import monotonic
    from vastarmorai_service_manager.materials_sync import knowledge_verify

    item = _write_edition(repo, await _read_edition(_CR_LAST, legacy=legacy))
    expected = [2051, 4095, 1594] if legacy else [4096, 3644]
    assert [len(p["text"]) for p in item["fragments"]] == expected
    query = "B900 结论"
    assert "已通过" in _search(repo.snapshot().knowledge, query)
    view = repo.snapshot().knowledge[item["id"]]
    part = view["fragments"][-1]
    position = next(i for i, text in enumerate(part["facts"]) if "B900" in text)
    ref = part["factRefs"][position]
    request = dict(id=item["id"], revision=repo.head().revision, stamp=view["stamp"], deadline=monotonic() + 20,
                   query=query, index=len(expected) - 1, facts=[ref])
    prompt, image, count = knowledge_verify._prepare(repo, request)
    context = json.loads(prompt.rsplit("\n", 1)[1])
    assert count == 1 and image is None and context["原文"] == part["facts"][position]
    assert "丁" not in prompt and "丙" not in prompt
    for change in (dict(row=5), dict(index=9), dict(digest="f" * 64)):
        with pytest.raises(ValueError):
            knowledge_verify._prepare(repo, dict(request, facts=[dict(ref, **change)]))
    with pytest.raises(ValueError):
        knowledge_verify._prepare(repo, dict(request, index=0))


@pytest.mark.parametrize("index", [1, 3])
async def test_legacy_repeated_markdown_rows_keep_their_separate_positions_during_reread(repo, index):
    earlier = await _edition(_TWIN_TABLES, legacy=True)
    knowledge_worker.review(earlier, dict(action="revoke", fragment=0, kind="fact", fact=index))
    assert not earlier["fragments"][0]["rejected"]
    keys = knowledge_decisions.revoke_keys(earlier, earlier["revoke"][0])
    history = knowledge_decisions._Evidence(repo.path)
    history.add(earlier, keys)
    recovered = await _edition(_TWIN_TABLES)
    assert knowledge_store._remove(recovered, keys, history)
    fresh = await _edition(_TWIN_TABLES, previous=earlier)
    for item in (recovered, fresh):
        part, = item["fragments"]
        assert part["rows"] == [0, 5, 0, 11]
        assert set(evidence_projection.approved(part, item["skipLayout"])) == {0, 1, 2, 3} - {index}
        assert part["pending"] == [part["candidates"][index]] and not part["rejected"]
        knowledge_store._remove(item, keys, history)
        assert not knowledge_store._remove(item, keys, history)
        assert part["pending"] == [part["candidates"][index]]


_CR_SKIPPED = _CR_TABLE.replace("后文", "说明。B777 结论为通过。")


@pytest.mark.parametrize("route", ["previous", "replacement", "local"])
async def test_markdown_veto_overlaps_retained_prose_even_when_the_only_table_is_skipped(route):
    prior = await _read_edition(_CR_SKIPPED, legacy=True)
    knowledge_worker.review(prior, dict(action="revoke", fragment=0, kind="fact", fact=2))
    keys = knowledge_decisions.revoke_keys(prior, prior["revoke"][0])
    if route == "local":
        current = await _read_edition(_CR_SKIPPED, omit_first=True)
        assert "B777" in _search({"a": current}, "B777 结论")
        assert knowledge_store._remove(current, keys)
        assert not knowledge_store._remove(current, keys)
    else:
        current = await _read_edition(_CR_SKIPPED, omit_first=True, **{route: prior})
    assert current["skipped"] == ["正文 第 1 段"] and knowledge_store._parts(current)
    part, = current["fragments"]
    assert "|" not in part["text"] and part["pending"] == part["candidates"]
    assert not evidence_projection.approved(part, current["skipLayout"])
    assert not _search({"a": current}, "B777 结论")


async def test_markdown_veto_in_a_retained_prose_only_copy_also_protects_the_intersecting_old_tail():
    current = await _read_edition(_CR_SKIPPED, omit_first=True)
    knowledge_worker.review(current, dict(action="revoke", fragment=0, kind="fact", fact=0))
    keys = knowledge_decisions.revoke_keys(current, current["revoke"][0])
    old = await _read_edition(_CR_SKIPPED, legacy=True, omit_first=True)
    assert knowledge_store._remove(old, keys)
    part, = old["fragments"]
    assert "|" not in part["text"] and not evidence_projection.approved(part, old["skipLayout"])
    assert part["pending"] == part["candidates"]


@pytest.mark.parametrize("legacy", [False, True])
async def test_shifted_markdown_position_survives_a_fully_skipped_intermediate_copy(repo, legacy):
    prior = await _read_edition(_CR_SKIPPED, legacy=legacy)
    knowledge_worker.review(prior, dict(action="revoke", fragment=0 if legacy else 1, kind="fact",
                                        fact=2 if legacy else 0))
    keys = knowledge_decisions.revoke_keys(prior, prior["revoke"][0])
    omitted = await _read_edition(_CR_SKIPPED, legacy=not legacy)
    omitted.update(skipped=[p["location"] for p in omitted["fragments"]], fragments=[], state="skipped",
                   model="", overview="")
    skipped = _write_edition(repo, omitted)
    skipped = {k: v for k, v in skipped.items() if k not in ("revision", "version", "restriction")}
    archive = knowledge_decisions._Evidence(repo.path)
    assert knowledge_store._remove(skipped, keys, archive)
    assert knowledge_store._parts(skipped) and knowledge_decisions.valid(skipped)
    assert not skipped["fragments"] and skipped["reviewPositions"]
    archive.add(skipped)
    for plain in (legacy, not legacy):
        restored = await _read_edition(_CR_SKIPPED, legacy=plain)
        assert knowledge_store._remove(restored, set(), archive)
        assert not _search({"a": restored}, "B777 结论")
        assert any("B601" in fact for fact in restored["fragments"][0]["facts"])


@pytest.mark.parametrize("withdrawn,allowed", [(1, 11), (3, 5)])
@pytest.mark.parametrize("action", ["revoke", "reject"])
async def test_repeated_markdown_row_admin_approval_is_preserved_after_a_legacy_withdrawal(
        repo, withdrawn, allowed, action):
    pending = (withdrawn,) if action == "reject" else ()
    prior = _write_edition(repo, await _edition(_TWIN_TABLES, legacy=True, pending=pending))
    knowledge_worker.review(prior, dict(action=action, fragment=0, kind="fact", fact=withdrawn))
    prior = _write_edition(repo, prior)
    new = _write_edition(repo, await _edition(_TWIN_TABLES, previous=prior))

    def visible():
        part, = repo.snapshot().knowledge[prior["id"]]["fragments"]
        return [ref["row"] for ref in part["factRefs"] if ref["row"]]

    assert visible() == [allowed]
    _cannot_approve(new, withdrawn)
    reread = _write_edition(repo, await _edition(_TWIN_TABLES, previous=new, pending=(1, 3)))
    assert visible() == []
    _cannot_approve(reread, withdrawn)
    approved = _approve_row(repo, reread, allowed)
    assert visible() == [allowed]
    reopened = _write_edition(repo, await _edition(_TWIN_TABLES, previous=approved))
    _cannot_approve(reopened, withdrawn)
    part, = reopened["fragments"]
    grants = evidence_projection.approved(part, reopened["skipLayout"])
    assert grants[part["rows"].index(allowed)]["manual"] == "approved"
    assert visible() == [allowed]


async def test_missing_legacy_markdown_segment_requires_the_complete_sealed_sequence():
    from vastarmorai_service_manager.materials_sync.pipeline import markdown_history

    item = await _read_edition(_CR_LAST, legacy=True)
    part = item["fragments"][-1]
    raw = item["data"]
    assert markdown_history.legacy_view(item, part, raw)["text"] == part["text"]
    for changed in (dict(part, location="正文 第 2 段"), dict(part, literalCount=1),
                    dict(part, rows=[0, 3]), dict(part, rows=[0, False]),
                    dict(part, candidates=[part["candidates"][0], "被改动的后一条"])):
        with pytest.raises(ValueError):
            markdown_history.legacy_view(item, changed, raw)
    for changed in (dict(item, skipLayout="c" * 64), dict(item, digest="b" * 64),
                    dict(item, relatedDigests=[dict(name="other", digest="a" * 64)])):
        with pytest.raises(ValueError):
            markdown_history.legacy_view(changed, part, raw)


@pytest.mark.parametrize("legacy", [True, False])
async def test_skipped_markdown_recovers_the_exact_occurrence_when_physical_layouts_coincide(legacy):
    prior = await _edition(_TWIN_TABLES, legacy=legacy)
    knowledge_worker.review(prior, dict(action="revoke", fragment=0, kind="fact", fact=1))
    keys = knowledge_decisions.revoke_keys(prior, prior["revoke"][0])
    omitted = await _edition(_TWIN_TABLES, legacy=not legacy)
    omitted.update(skipped=[omitted["fragments"][0]["location"]], fragments=[], state="skipped", model="", overview="")
    assert knowledge_store._remove(omitted, keys)
    assert not knowledge_store._remove(omitted, keys)
    archive = knowledge_decisions._Evidence(None)
    archive.add(omitted)
    for plain in (True, False):
        restored = await _edition(_TWIN_TABLES, legacy=plain)
        assert knowledge_store._remove(restored, set(), archive)
        part, = restored["fragments"]
        assert set(evidence_projection.approved(part, restored["skipLayout"])) == {0, 2, 3}
