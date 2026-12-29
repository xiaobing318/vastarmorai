"""Chart quantities constrain the approved record, including verification and previews."""

import pytest

from tests.fixtures.manual_search import _entry, _record
from tests.fixtures.manual_preview import _library, _search
from vastarmorai_mcp_materials import knowledge, knowledge_verify


@pytest.fixture
def verified(monkeypatch):
    verified = []

    def verify(settings, revision, entry, index, query, *, records):
        verified.append(records)
        return knowledge_verify.record_facts(entry["fragments"][index], query, records)

    monkeypatch.setattr(knowledge_verify, "verify", verify)
    return verified


@pytest.mark.parametrize("claim", [
    "总吞吐量为 23 tokens/s", "总吞吐量为143.10000000000001 tokens/s", "总吞吐量为 143.1 W", "总吞吐量均值为 143.1 tokens/s",
    "平均 总吞吐量为143.1 tokens/s", "总吞吐量为143.1 tokens/s（均值）",
    "总吞吐量最大值为 143.1 tokens/s", "峰值总吞吐量为 143.1 tokens/s",
    "总吞吐量为143.1 tokens/s（最大）", "总吞吐量为143.1 tokens/s（最高值）",
    "总吞吐量为143.1 tokens/s（最低值）", "总吞吐量为143.1 tokens/s（P95读数）",
    "总吞吐量为143.1 tokens/s（maximum）", "最小总吞吐量为143.1 tokens/s",
    "总吞吐量为143.1 tokens/s（minimum）", "总吞吐量为143.1 tokens/s（百分位数）",
    "总吞吐量等于 23", "总吞吐量的 P50 值约为 143.1 tps",
    "总吞吐量的最高值是多少", "总吞吐量最低值", "总吞吐量平均值", "总吞吐量 P95",
    "总吞吐量为 23 tps", "总吞吐量 P50 = 143.1", "总吞吐量 23 tok/s",
    "总吞吐量为143.1 tokens/s，延迟为2", "总吞吐量为143.1 tokens/s，功率为5 W", "总吞吐量为143.1 tokens/s，延迟为2 秒",
])
def test_chart_value_not_supplied_by_another_field_or_statistic(monkeypatch, claim):
    row = _record(minimum=23, maximum=180)
    entries = _library(_entry(records=[row]))
    owner, = entries
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *_: {(owner, 0): 1.0})
    query = "R9700 " + claim
    answer, refs = _search(entries, query)
    assert not answer["results"] and not refs
    with pytest.raises(ValueError, match="条件"):
        knowledge_verify.record_facts({"records": [row]}, query, [0])


@pytest.mark.parametrize(("metric", "claim"), [
    ("total_tps", "总吞吐量的 P50 值为23 tokens/s"),
    ("total_tps", "总吞吐量 P50 为23 tokens/s"), ("total_tps", "总吞吐量为23 tokens/s（p50）"),
    ("total_tps", "P50 总吞吐量为23 tokens/s"), ("total_tps", "总吞吐量为23 tokens/s"), ("total_tps", "原生批量总吞吐量为23 tokens/s"),
    ("total_tps", "批量总吞吐量中位数为23.00 tokens/s"), ("total_tps", "PP 2048 tokens 双卡总吞吐量为23 tokens/s"),
    ("output_tps", "输出吞吐量为23 tokens/s"), ("decode_tps", "解码速度为23 tokens/s"),
    ("prompt_tps", "提示词处理速度为23 tokens/s"), ("latency_s", "延迟为23秒"),
])
def test_only_the_matching_record_is_verified_and_linked(verified, metric, claim):
    rows = [_record(1, 143.1, metric=metric), _record(2, 23, metric=metric),
            _record(3, 23, metric="output_tps" if metric != "output_tps" else "total_tps")]
    entries = _library(_entry(records=rows))

    query = "R9700 " + claim
    for prefix in ("", "核对原件 "):
        answer, refs = _search(entries, prefix + query)
        assert len(answer["results"]) == 1 and "143.1" not in str(answer["results"])
        assert [ref["proof"]["records"] for ref in refs] == [[1]]
    assert verified == [[1]]
    with pytest.raises(ValueError, match="条件"):
        knowledge_verify.record_facts({"records": rows}, query, [0])


def test_metrics_from_different_rows_cannot_jointly_prove_one_hit():
    rows = [_record(), _record(metric="latency_s", median=2)]
    query = "R9700 总吞吐量为143.1 tokens/s，延迟为2 秒"
    answer, refs = _search(_library(_entry(records=rows)), query)
    assert not answer["results"] and not refs
    with pytest.raises(ValueError, match="条件"):
        knowledge_verify.record_facts({"records": rows}, query, [0, 1])


def test_model_size_never_discards_the_adjacent_measurement():
    row = _record(model="Cedar-V5-8B")
    entries = _library(_entry(records=[row]))
    query = "R9700 Cedar V5 8B 总吞吐量为143.1 tokens/s"
    assert _search(entries, query)[0]["results"]
    assert not _search(entries, query.replace("143.1", "23"))[0]["results"]


@pytest.mark.parametrize("claim, expected", [
    ("23 tokens/s 是 R9700 的总吞吐量吗", False), ("143.1 tokens/s 是 R9700 的总吞吐量吗", True),
    ("143.1 tokens/s 是 R9700 的输出吞吐量吗", False), ("143.1 W 是 R9700 的总吞吐量吗", False),
    ("143.1 tokens/s 是 R9700 的最大总吞吐量吗", False),
    ("23 tps 是 R9700 的总吞吐量吗", False), ("143.1 是 R9700 的总吞吐量吗", False),
    ("143.1 tokens/s 是 R9700 双卡 Qwen4 35B A3B Q6_K 的总吞吐量吗", True),
    ("R9700 总吞吐量是不是 23 tps", False), ("R9700 总吞吐量是不是 23", False),
    ("R9700 总吞吐量是否为 143.1 tps", False), ("R9700 总吞吐量等于143.1 tokens/s", True),
    ("R9700 总吞吐量是不是143.1 tokens/s", True),
    ("R9700 总吞吐量是否为143.1 tokens/s", True), ("R9700 总吞吐量是否等于23 tokens/s", False),
    ("143.1 tokens/s 是不是 R9700 的总吞吐量", True),
    ("R9700 总吞吐量的 P50 是多少", True), ("R9700 总吞吐量 2 卡 2048/128 8 并发", True),
    ("R9700 总吞吐量 P50 为23 tokens/s", False), ("R9700 Cedar-V5 总吞吐量 P50 为143.1 tokens/s", False),
])
def test_chart_value_checks_metric_unit_and_device_in_both_orders(monkeypatch, verified, claim, expected):
    row = _record(minimum=23, maximum=180)
    entries = _library(_entry(records=[row]))
    owner, = entries
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *_: {(owner, 0): 1.0})
    for prefix in ("", "请核读原件，"):
        query = prefix + claim
        answer, refs = _search(entries, query)
        assert bool(answer["results"]) == bool(refs) == expected
        if expected:
            assert refs[0]["proof"]["records"] == [0]
        else:
            with pytest.raises(ValueError, match="条件"):
                knowledge_verify.record_facts({"records": [row]}, query, [0])
    assert verified == ([[0]] if expected else [])


@pytest.mark.parametrize("metric, claim", [
    ("total_tps", "总吞吐量的最高值是多少"), ("total_tps", "总吞吐量为 23 tps"),
    ("output_tps", "输出吞吐量是23"), ("prompt_tps", "提示词处理速度：23 tps"),
    ("decode_tps", "解码速度中位数=23"), ("latency_s", "延迟为 23 ticks"),
])
def test_matching_caption_cannot_restore_a_rejected_chart_record(metric, claim):
    row = _record(metric=metric)
    caption = "R9700 " + knowledge.metrics.METRICS[metric][0]
    entries = _library(_entry([caption], records=[row]))
    query = "R9700 " + claim
    answer, refs = _search(entries, query)
    assert not any("143.1" in item["content"] for item in answer["results"])
    assert not any(ref["proof"].get("records") for ref in refs)
    with pytest.raises(ValueError, match="条件"):
        knowledge_verify.record_facts({"records": [row]}, query, [0])


@pytest.mark.parametrize("title", ["设备", "型号", "显卡型号"])
@pytest.mark.parametrize("card", ["R9700", "RX 9070 XT"])
def test_chart_gpu_id_keeps_mixed_suffixes_out_of_generic_rows(title, card):
    rows = [_record(gpu=label) for label in (card, card + "甲", card + "乙")]
    entries = _library(_entry(records=rows))
    for i, name in enumerate((card, card + "甲", card + "乙")):
        query = f"{title} {name}，双卡总吞吐量为143.1 tokens/s"
        _, refs = _search(entries, query)
        assert [p["proof"]["records"] for p in refs] == [[i]]
        for choice in range(len(rows)):
            if choice == i:
                assert knowledge_verify.record_facts({"records": rows}, query, [choice])
            else:
                with pytest.raises(ValueError, match="条件"):
                    knowledge_verify.record_facts({"records": rows}, query, [choice])


@pytest.mark.parametrize("first, second, partial", [
    ("晨光", "云杉A7", "A7"), ("云杉A7", "晨光", "A7"), ("Qwen4", "云杉A7", "A7"),
    ("晨光", "太和-3", "太"), ("青云", "松林", "林"),
])
@pytest.mark.parametrize("separator", [" 和 ", "、", " 与 ", " 或 "])
def test_inherited_software_heading_never_accepts_a_version_suffix(first, second, partial, separator):
    rows = [_record(model=name) for name in (first, second, partial)]
    query = f"模型 {first}{separator}{second} 双卡总吞吐量为143.1 tokens/s"
    _, refs = _search(_library(_entry(records=rows)), query)
    assert [p["proof"]["records"] for p in refs] == [[0, 1]]
    assert len(knowledge_verify.record_facts({"records": rows}, query, [0, 1])) == 2
    with pytest.raises(ValueError, match="条件"):
        knowledge_verify.record_facts({"records": rows}, query, [2])


@pytest.mark.parametrize("first, second", [
    ("晨光", "云杉A7"), ("太和-3", "云杉A7"), ("Qwen4", "太和-3"), ("晨光", "和美A7"),
])
@pytest.mark.parametrize("label", ["", "模型 "])
@pytest.mark.parametrize("join", [" ", "-"])
def test_an_inherited_model_keeps_its_own_quantization(first, second, label, join):
    rows = [_record(model=name, quantization=level)
            for name in (first, second, "A7", "太") for level in ("Q6_K", "Q8_0")]
    query = f"模型 {first}{join}Q6_K 和 {label}{second}{join}Q8_0 双卡批量总吞吐量为143.1 tokens/s"
    _, refs = _search(_library(_entry(records=rows)), query)
    assert [p["proof"]["records"] for p in refs] == [[0, 3]]
    assert len(knowledge_verify.record_facts({"records": rows}, query, [0, 3])) == 2
    for index in (1, 2, 4, 5, 6, 7):
        with pytest.raises(ValueError, match="条件"):
            knowledge_verify.record_facts({"records": rows}, query, [index])


@pytest.mark.parametrize("title", ["模型", "推理模型", "模型名称", "model"])
@pytest.mark.parametrize("name", ["晨光", "青云-3", "云杉A7", "太和-3"])
def test_explicit_local_model_names_constrain_both_search_and_verification(title, name):
    rows = [_record(), _record(model=name), _record(model="另一" + name), _record(model=name + "甲")]
    entries = _library(_entry(records=rows))
    for value in (name, "未列模型"):
        query = f"{title} {value}，R9700 双卡总吞吐量为143.1 tokens/s"
        _, refs = _search(entries, query)
        assert [ref["proof"]["records"] for ref in refs] == ([[1]] if value == name else [])
        for i in range(len(rows)):
            if i == 1 and value == name:
                assert knowledge_verify.record_facts({"records": rows}, query, [i])
            else:
                with pytest.raises(ValueError, match="条件"):
                    knowledge_verify.record_facts({"records": rows}, query, [i])


@pytest.mark.parametrize("name, label", [("Cedar-Max", "Cedar Max"), ("P95", "模型 P95")])
def test_chart_statistic_inside_a_requested_preset(name, label):
    row = _record(model=name)
    query = f"R9700 双卡 {label} Q6_K 2048/128 原生批量总吞吐量"
    answer, refs = _search(_library(_entry(records=[row])), query)
    assert answer["results"] and refs[0]["proof"]["records"] == [0]
    assert knowledge_verify.record_facts({"records": [row]}, query, [0])


@pytest.mark.parametrize("prefix", ["", "请核读原件，"])
def test_card_count_with_a_value_selects_the_requested_configuration(verified, prefix):
    query = prefix + "双卡 总吞吐量为143.1 tokens/s"
    rows = [_record(1), _record(2)]
    assert knowledge_verify.record_facts({"records": rows}, query, [1])
    answer, refs = _search(_library(_entry(records=rows)), query)
    assert answer["results"] and [r["proof"]["records"] for r in refs] == [[1]]
    assert verified == ([[1]] if prefix else [])


@pytest.mark.parametrize("query, index", [
    ("8060S 双卡批量总吞吐量", 0), ("8060S 双卡批量总吞吐量是不是 143.1 tokens/s", 0),
    ("143.1 tokens/s 是 8060S 的总吞吐量吗", 0),
    ("8060S 延迟为8060秒", 1), ("8060S 延迟为8060s", 1), ("R9700 延迟为8060s", 2), ("8060s 是 R9700 的延迟吗", 2),
])
def test_device_suffix_and_seconds_bind_to_separate_fields(verified, query, index):
    rows = [_record(gpu="AMD Radeon 8060S Graphics"),
            _record(gpu="8060S", metric="latency_s", median=8060), _record(metric="latency_s", median=8060)]
    entries = _library(_entry(records=rows))
    for prefix in ("", "请核读原件，"):
        answer, refs = _search(entries, prefix + query)
        assert answer["results"] and [r["proof"]["records"] for r in refs] == [[index]]
        for other in set(range(len(rows))) - {index}:
            with pytest.raises(ValueError, match="条件"):
                knowledge_verify.record_facts({"records": rows}, prefix + query, [other])
    assert verified == [[index]]


@pytest.mark.parametrize("field", [
    "设备 135，", "订单编号 135 ", "设备 X135 ", "工位编号 135 ", "工位 135，", "工位 135 ",
    "工位 甲泵，", "序列号 001-A ", "订单编号为中-12，", "订单编号 甲泵，",
    "订单编号 2026-001 ", "设备号 AC-02-14，", "单号 K/19.7 ", "订单编号 XP，",
    "显卡型号 Qwen4，", "设备型号 Qwen4 ", "GPU 型号 Qwen4，", "模型 R9700，",
])
def test_chart_cannot_attest_an_unreported_identifier(verified, field):
    row = _record()
    entries = _library(_entry(records=[row]))
    for prefix in ("", "请核读原件，"):
        for who in (field + "R9700", "R9700 " + field):
            query = prefix + who + " 双卡总吞吐量为143.1 tokens/s"
            with pytest.raises(ValueError, match="条件"):
                knowledge_verify.record_facts({"records": [row]}, query, [0])
            answer, refs = _search(entries, query)
            assert not answer["results"] and not refs
    assert not verified


@pytest.mark.parametrize("phrase", ["总吞吐量的中位数", "总吞吐量 中位数", "总吞吐量的 P50",
                                     "型号为8060S 总吞吐量", "设备是8060S 总吞吐量"])
def test_statistic_and_device_are_not_new_owners(verified, phrase):
    row = _record(gpu="8060S")
    entries = _library(_entry(records=[row]))
    for prefix in ("", "请核读原件，"):
        query = prefix + phrase + "为143.1 tokens/s"
        assert knowledge_verify.record_facts({"records": [row]}, query, [0])
        answer, refs = _search(entries, query)
        assert len(answer["results"]) == len(refs) == 1
    assert verified == [[0]]


@pytest.mark.parametrize("fields", [
    "显卡型号 R9700", "模型 Qwen4", "显卡型号 R9700，模型 Qwen4-35B-A3B", "设备型号 R9700，模型 Qwen4",
    "显卡型号 Radeon AI PRO R9700",
])
def test_chart_identifiers_match_their_respective_fields(verified, fields):
    row = _record()
    entries = _library(_entry(records=[row]))
    for prefix in ("", "请核读原件，"):
        query = prefix + fields + " 双卡总吞吐量为143.1 tokens/s"
        assert knowledge_verify.record_facts({"records": [row]}, query, [0])
        answer, refs = _search(entries, query)
        assert len(answer["results"]) == len(refs) == 1
    assert verified == [[0]]


@pytest.mark.parametrize("field", ["工位 甲泵", "工位：甲泵", "测点=主机", "站点为西区"])
def test_station_constraints_do_not_depend_on_clause_order(verified, field):
    row = _record()
    entries = _library(_entry(records=[row]))
    for prefix in ("", "请核读原件，"):
        for pair in (f"R9700，{field}，", f"{field}，R9700 ", f"R9700；{field}。"):
            query = prefix + pair + "双卡总吞吐量为143.1 tokens/s"
            with pytest.raises(ValueError, match="条件"):
                knowledge_verify.record_facts({"records": [row]}, query, [0])
            reply, refs = _search(entries, query)
            assert not reply["results"] and not refs
    assert not verified


@pytest.mark.parametrize("first,second", [("Qwen4", "Llama3"), ("DeepSeek-V3", "Qwen4"), ("Qwen3", "Qwen4")])
def test_shared_software_field_keeps_each_requested_model(verified, first, second):
    rows = [_record(model=name) for name in (first, second, "GLM-5")]
    entries = _library(_entry(records=rows))
    for heading in ("", "模型 "):
        for prefix in ("", "请核读原件，"):
            query = prefix + f"模型 {first} 和 {heading}{second} 双卡总吞吐量为143.1 tokens/s"
            assert len(knowledge_verify.record_facts({"records": rows}, query, [0, 1])) == 2
            with pytest.raises(ValueError, match="条件"):
                knowledge_verify.record_facts({"records": rows}, query, [2])
            answer, refs = _search(entries, query)
            assert answer["results"] and [ref["proof"]["records"] for ref in refs] == [[0, 1]]
    assert verified == [[0, 1], [0, 1]]


def test_shared_hardware_field_keeps_distinct_chart_rows(verified):
    rows = [_record(), _record(gpu="RX 9070 XT"), _record(gpu="RX 7900 XT")]
    entries = _library(_entry(records=rows))
    for prefix in ("", "请核读原件，"):
        query = prefix + "显卡型号 R9700 和 RX 9070 XT 双卡总吞吐量为143.1 tokens/s"
        assert len(knowledge_verify.record_facts({"records": rows}, query, [0, 1])) == 2
        with pytest.raises(ValueError, match="条件"):
            knowledge_verify.record_facts({"records": rows}, query, [2])
        answer, refs = _search(entries, query)
        assert answer["results"] and [ref["proof"]["records"] for ref in refs] == [[0, 1]]
    assert verified == [[0, 1]]


def test_device_name_in_a_single_text_reading_is_not_a_second_quantity():
    entries = _library(_entry(["8060S 总吞吐量为143.1 tokens/s"]))
    assert _search(entries, "8060S 总吞吐量等于143.1 tokens/s")[0]["results"]
    assert not _search(entries, "8060S 总吞吐量等于23 tokens/s")[0]["results"]


def test_chart_conflict_precedes_reverse_lookup():
    entries = _library(_entry(records=[_record(2, 23)]), _entry(records=[_record(2, 32)]))
    answer, refs = _search(entries, "R9700 总吞吐量为23 tokens/s")
    assert not answer["results"] and not refs
