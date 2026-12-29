"""A structured measurement must match the requested software preset in its own row."""

import pytest

from tests.fixtures.manual_search import _entry, _record, _search
from vastarmorai_mcp_materials.knowledge_metrics import conditions, distinct, reading_identity
from vastarmorai_mcp_materials.knowledge_verify import record_facts


_LOAD = "原生批量总吞吐量，输入2048，生成128，并发8"
_FIRST = _record(3, model="DeepSeek-R1-0528-Qwen3-8B-Q8_0", quantization="Q8_0")
_SECOND = _record(3, model="DeepSeek-R1-Distill-Qwen-32B-Q8_0", quantization="Q8_0")
_THIRD = _record(3, model="GLM-4.7-Flash-Q8_0", quantization="Q8_0")


def _check(query, rows, expected):
    scope = conditions(query)
    entries = {"chart": _entry(records=rows)}
    assert [i for i, row in enumerate(rows) if scope.matches(row)] == expected
    assert distinct(entries, scope).get("本机", []) == [rows[i] for i in expected]
    result = _search(entries, query)
    if expected:
        assert f"匹配 {len(expected)} 条" in result
        assert len(record_facts({"records": rows}, query, expected)) == len(expected)
    else:
        assert not result
    for index in set(range(len(rows))) - set(expected):
        with pytest.raises(ValueError, match="条件"):
            record_facts({"records": rows}, query, [index])


@pytest.mark.parametrize(("model", "expected"), [
    ("DeepSeek R1 0528 Qwen3 8B Q8_0", [0]),
    ("DeepSeek-R1 0528 Qwen3-8B-Q8_0", [0]),
    ("DeepSeek R1 Distill Qwen 32B Q8_0", [1]),
    ("DeepSeek R1 Q8_0", [0, 1]),
    ("DeepSeek", [0, 1]),
    ("Q8_0", [0, 1, 2]),
    ("", [0, 1, 2]),
    ("DeepSeek R1 0528 Qwen3 16B Q8_0", []),
    ("DeepSeek R1 0529 Qwen3 8B Q8_0", []),
    ("DeepSeek R1 528 Qwen3 8B Q8_0", []),
    ("DeepSeek R1 0528 Qwen4 8B Q8_0", []),
    ("DeepSeek R10 0528 Qwen3 8B Q8_0", []),
    ("DeepSeek R1 0528 Qwen3 8B Q4_K_M", []),
    ("DeepSeek R1 Instruct Qwen 32B", []),
    ("Cedar-V5-3B Q8_0", []),
    ("Cedar Ultra Q8_0", []),
    ("模型 Cedar Ultra", []),
    ("SD 3.5 Medium Q8_0", []),
    ("Sonata 7.1 Ultra", []),
])
def test_record_identity_applies_to_the_whole_model_name(model, expected):
    _check(f"R9700 三卡 {model} {_LOAD}", [_FIRST, _SECOND, _THIRD], expected)


@pytest.mark.parametrize(("label", "query"), [
    ("Sonata-7.1-Ultra", "Sonata 7.1 Ultra"),
    ("Cedar V5 3B", "Cedar-V5-3B"),
    ("Cedar-Ultra", "Cedar Ultra"),
    ("SD 3.5 Medium", "SD 3.5 Medium"),
    ("Mistral Small 3.1", "Mistral Small 3.1"),
])
def test_open_model_names_are_matchable_without_a_family_dictionary(label, query):
    rows = [dict(_FIRST, model=label), dict(_FIRST, model=label + "x"),
            dict(_FIRST, model=label + "-Q8_0", quantization="Q4_K_M"), _SECOND]
    _check(f"R9700 三卡 {query} Q8_0 {_LOAD}", rows, [0])


@pytest.mark.parametrize("heading", ["Performance Charts", "performancechart", "PerformanceCharts", "Benchmark Chart"])
def test_chart_heading_between_gpu_and_metric_keeps_the_same_measurements(heading):
    rows = [_FIRST, dict(_FIRST, cards=2), _SECOND, dict(_THIRD, metric="latency_s")]
    query = f"R9700 三卡 {heading} 批量总吞吐量 中位数 测试数据"
    _check(query, rows, [0, 2])
    _check(query + " 输入256", rows, [])
    _check(query.replace(heading, f"模型 {heading}"), rows, [])
    _check(query.replace(heading, f"{heading}-Pro-7B"), rows, [])


@pytest.mark.parametrize("heading", ["Performance Charts", "performancechart", "Benchmark Charts", "BenchmarkChart"])
@pytest.mark.parametrize("name", ["DeepSeek R1 0528 Qwen3 8B", "Cedar-4-13B"])
def test_chart_heading_does_not_change_the_preset_or_drop_the_requested_input(heading, name):
    row = dict(_FIRST, model=name + "-Q8_0")
    rows = [dict(row, pp=512), _SECOND, dict(row, cards=2), row]
    query = f"R9700 三卡 {heading} {name} Q8_0 {_LOAD}"
    _check(query, rows, [3])
    _check(query.replace("输入2048", "输入4096"), rows, [])
    _check(query.replace(name, name + " Pro"), rows, [])


@pytest.mark.parametrize("name", ["PerformanceChart-Pro-7B", "Performance Charts 7B", "Cedar PerformanceCharts 7B",
                                  "PerformanceChart Cedar-7B"])
def test_explicit_model_names_own_their_chart_words(name):
    rows = [dict(_FIRST, model=name), dict(_FIRST, model="Cedar-7B"), _SECOND]
    _check(f"R9700 三卡 模型 {name} Q8_0 {_LOAD}", rows, [0])


def test_separated_model_parts_stay_with_their_card_count_and_quantization():
    first = dict(_FIRST, model="Cedar-V5-3B", quantization="Q4_K - Medium")
    second = dict(_SECOND, cards=2, model="Cedar-V5-8B")
    query = f"R9700（三卡，Cedar V5 3B Q4_K_M）与 R9700（双卡，Cedar V5 8B Q8_0）{_LOAD}"
    _check(query, [first, second, dict(first, cards=2), dict(second, model=first["model"]),
                   dict(first, quantization="Q8_0"), dict(second, quantization="Q4_K_M")], [0, 1])


def test_unqualified_workload_and_quantization_do_not_supply_a_model_name():
    rows = [_FIRST, _SECOND, _THIRD]
    for labels in ("Q8_0 2048/128 ctx 98304", "input 2K Q8_0 output 128", "Q8_0 8 并发", "model Q8_0"):
        _check(f"AMD Radeon AI PRO R9700 三卡 {labels} 原生批量总吞吐量", rows, [0, 1, 2])


def test_distinct_spaced_models_bind_their_own_load_even_with_the_same_family_and_quantization():
    query = ("R9700 三卡 对比 DeepSeek R1 0528 Qwen3 8B Q8_0 输入512 与 "
             "DeepSeek R1 Distill Qwen 32B Q8_0 输入2048 原生批量总吞吐量，生成128，并发8")
    _check(query, [dict(_FIRST, pp=512), _SECOND, _FIRST, dict(_SECOND, pp=512)], [0, 1])


@pytest.mark.parametrize("length", ["输入2048", "input 2K", "pp 2 k", "PP2Ktokens", "输入 2K tokens"])
def test_model_initial_does_not_extend_a_token_length(length):
    model = "Kimi-Linear-48B-A3B-Instruct"
    row = _record(model=model)
    query = f"R9700 双卡 {length} {model} Q6_K 原生批量总吞吐量"
    assert conditions(query).fields["pp"] == {2048}
    _check(query, [row, dict(row, pp=2048 * 1024), dict(row, model="Kimi-Linear-48B-A3B")], [0])


_GLM = [_record(model=f"GLM-4.7-Flash-{name}", quantization=quant) for name, quant in (
    ("Q4_K_M", "Q4_K - Medium"), ("Q5_K_M", "Q5_K_M"), ("Q4_K_S", "Q4_K - Small"), ("Q8_0", "Q8_0"),
)]


@pytest.mark.parametrize(("preset", "expected"), [
    ("GLM-4.7-Flash-Q4_K_M 仅限量化为 Q5_K_M", []),
    ("GLM-4.7-Flash-Q4_K_M Q5_K_M", []),
    ("GLM-4.7-Flash-Q4_K_M 只查 Q8_0", []),
    ("GLM-4.7-Flash-Q4_K_M（Q5_K_M）", []),
    ("GLM-4.7-Flash-Q4_K_M，量化：Q4_K_S", []),
    ("GLM-4.7-Flash-Q4_K_M Q4_K - Medium", [0]),
    ("GLM-4.7-Flash-Q4_K_M 量化为 Q4_K", [0]),
    ("GLM-4.7-Flash 仅限量化为 Q5_K_M", [1]),
    ("GLM-4.7-Flash Q4_K", [0, 2]),
    ("GLM-4.7-Flash Q4_K_M Q5_K_M", [0, 1]),
    ("GLM-4.7-Flash 对比 Q4_K_M 与 Q5_K_M", [0, 1]),
    ("GLM-4.7-Flash（Q4_K_M、Q5_K_M）", [0, 1]),
    ("GLM-4.7-Flash-Q4_K_M 和 Q5_K_M", [0, 1]),
    ("GLM-4.7-Flash-Q4_K_M 与 GLM-4.7-Flash-Q5_K_M", [0, 1]),
])
def test_quantization_suffix_and_its_single_qualification_must_both_hold(preset, expected):
    _check(f"R9700 双卡 {preset} {_LOAD}", _GLM, expected)


@pytest.mark.parametrize(("quant", "expected"), [("Q4_K_M", [0]), ("Q5_K_M", []), ("Q8_0", [])])
def test_single_quantization_qualification_can_follow_the_load(quant, expected):
    query = f"R9700 双卡 GLM-4.7-Flash-Q4_K_M Q4_K - Medium {_LOAD}，只查 {quant}"
    _check(query, _GLM, expected)


@pytest.mark.parametrize(("groups", "expected"), [
    ("双卡 GLM-4.7-Flash-Q4_K_M 只查 Q5_K_M 与三卡 GLM-4.7-Flash-Q4_K_M", [2]),
    ("双卡 GLM-4.7-Flash-Q4_K_M 与三卡 GLM-4.7-Flash-Q5_K_M", [0, 3]),
    ("双卡 GLM-4.7-Flash-Q4_K_M 与三卡 GLM-4.7-Flash 仅限量化为 Q5_K_M", [0, 3]),
    ("双卡和三卡 GLM-4.7-Flash 对比 Q4_K_M 和 Q5_K_M", [0, 1, 2, 3]),
])
def test_a_conflicting_preset_is_local_to_its_alternative(groups, expected):
    rows = _GLM[:2] + [dict(row, cards=3) for row in _GLM[:2]]
    _check(f"R9700 {groups} {_LOAD}", rows, expected)


@pytest.mark.parametrize("separator", ["", "-", "_", " "])
def test_model_version_before_next_card_count_remains_in_its_own_arm(separator):
    rows = [_record(cards, model=f"Qwen{version}-35B") for cards in (2, 3, 4) for version in (4, 3)]
    query = f"R9700 双卡 Qwen{separator}4 与三卡 Qwen{separator}3 {_LOAD}"
    _check(query, rows, [0, 3])


def test_an_unqualified_card_list_after_model_family_still_selects_both_counts():
    _check(f"R9700 Qwen 4 和 3 卡 {_LOAD}", [_record(2), _record(3), _record(4)], [1, 2])


@pytest.mark.parametrize(("request_text", "expected"), [
    ("排除 Q4_K_M", [1, 2, 3]),
    ("排除量化 Q4_K - Medium", [1, 2, 3]),
    ("排除 Q4_K", [1, 3]),
    ("只看 Q5_K_M，排除 Q4_K_M", [1]),
    ("排除 Q4_K_M，限量化 Q5_K_M", [1]),
    ("Q4_K_M 排除 Q4_K_M", []),
    ("Q4_K，排除 Q4_K_S", [0]),
    ("Q4_K_M 和 Q5_K_M，不要 Q4_K_M", [1]),
    ("排除 Q4_K_S、Q8_0 和 Q5_K_M", [0]),
    ("Q4_K_M 或 Q5_K_M", [0, 1]),
    ("仅限 Q4_K_M，不要将结果取整", [0]),
])
def test_excluded_quantizations_are_never_positive_alternatives(request_text, expected):
    _check(f"R9700 双卡 GLM-4.7-Flash {request_text} {_LOAD}", _GLM, expected)


def test_exclusion_uses_the_recorded_measurement_and_needs_a_readable_quantization():
    model = "GLM-4.7-Flash-Q4_K_M"
    rows = [dict(_GLM[0], model=model, quantization=q) for q in ("Q4_K - Medium", "Q5_K_M", "未知")]
    _check(f"R9700 双卡 GLM-4.7-Flash 排除 Q4_K_M {_LOAD}", rows, [1])


@pytest.mark.parametrize(("question", "label"), [
    ("设备清单里便携终端的显存使用量", "便携终端的显存使用量"),
    ("配置列表中的平板设备的系统内存用量", "平板设备的系统内存用量"),
    ("flux.1 schnell 双卡 输入512 常规显存使用量", "flux.1 schnell 常规显存使用量"),
    ("r9700 双卡显存占用", "r9700 显存占用"),
    ("r9700双卡显存占用", "r9700 显存占用"),
    ("三卡 输入0 生成512 设备 X17 并发8 系统内存用量", "设备 X17 系统内存用量"),
    ("Radeon AI PRO R9700 × 2 pp2048 tg128 ctx 8K 解码阶段显存占用", "Radeon AI PRO R9700 显存占用"),
    ("2×r9700 512/128 原生批量 显存使用量", "r9700 显存使用量"),
    ("双卡 SD 3.5 Medium 输入 2K tokens 显存使用量,单位 GB", "SD 3.5 Medium 显存使用量,单位 GB"),
    ("DeepSeek R1 0528 Qwen3 8B Q8_0 双卡 显存用量", "DeepSeek R1 0528 Qwen3 8B Q8_0 显存用量"),
    ("GLM-4.7-Flash-Q4_K_M 解码速度", "GLM-4.7-Flash-Q4_K_M 解码速度"),
    ("设备清单里便携终端 32 GB 输出12V 显存使用量", "便携终端 32 GB 输出12V 显存使用量"),
])
def test_reading_identity_keeps_the_original_labels_and_units(question, label):
    assert reading_identity(question) == label


@pytest.mark.parametrize(("preset", "expected"), [
    ("仅限量化为 Q5_K_M，GLM-4.7-Flash-Q4_K_M", []),
    ("只查 Q8_0，GLM-4.7-Flash-Q4_K_M", []),
    ("量化档位 Q4_K，GLM-4.7-Flash-Q4_K_M", [0]),
    ("仅限量化档 Q4_K - Medium，GLM-4.7-Flash-Q4_K_M", [0]),
    ("Q5_K_M GLM-4.7-Flash-Q4_K_M", []),
    ("仅限量化档 Q5_K_M，GLM-4.7-Flash-Q4_K_M 排除 Q4_K_M", []),
    ("GLM-4.7-Flash-Q4_K_M 仅限量化档 Q5_K_M", []),
    ("GLM-4.7-Flash 排除量化档 Q4_K_M", [1, 2, 3]),
    ("GLM-4.7-Flash 排除量化档位为 Q4_K_M 和 Q8_0", [1, 2]),
    ("GLM-4.7-Flash 不要精度档位 Q4_K", [1, 3]),
    ("Q4_K_M 或 Q5_K_M GLM-4.7-Flash", [0, 1]),
])
def test_limits_and_global_exclusions_around_one_preset(preset, expected):
    _check(f"R9700 双卡 {preset} {_LOAD}", _GLM, expected)


@pytest.mark.parametrize(("groups", "expected"), [
    ("双卡仅限量化为 Q5_K_M，GLM-4.7-Flash-Q4_K_M 与三卡 GLM-4.7-Flash-Q5_K_M", [3]),
    ("双卡量化档为 Q5_K_M，GLM-4.7-Flash-Q4_K_M，三卡 GLM-4.7-Flash-Q5_K_M", [3]),
    ("双卡量化档为 Q5_K_M、GLM-4.7-Flash-Q4_K_M 与三卡 GLM-4.7-Flash-Q5_K_M", [3]),
    ("双卡 GLM-4.7-Flash-Q4_K_M、Q5_K_M", [0, 1]),
    ("双卡 GLM-4.7-Flash-Q4_K_M 与三卡只查 Q5_K_M，GLM-4.7-Flash-Q4_K_M", [0]),
    ("双卡 GLM-4.7-Flash-Q4_K_M，三卡 GLM-4.7-Flash Q5_K_M", [0, 3]),
    ("双卡只查 Q5_K_M，GLM-4.7-Flash 与三卡 GLM-4.7-Flash-Q4_K_M", [1, 2]),
    ("双卡只查 Q5_K_M，GLM-4.7-Flash 与三卡 GLM-4.7-Flash-Q4_K_M，排除量化档 Q5_K_M", [2]),
])
def test_qualified_comparisons_keep_configuration_boundaries(groups, expected):
    rows = _GLM[:2] + [dict(row, cards=3) for row in _GLM[:2]]
    _check(f"R9700 {groups} {_LOAD}", rows, expected)


@pytest.mark.parametrize("exclusion,indices", [
    ("", [0, 3]), ("，排除 Q4_K_M", [3]), ("，排除量化档 Q5_K_M", [0]),
    ("，排除 Q4_K_M 和 Q5_K_M", []),
])
@pytest.mark.parametrize("quant", ["Q4_K_M", "Q4_K - Medium"])
def test_consistent_multiple_quantizations_stay_bound_to_their_own_preset(quant, exclusion, indices):
    rows = _GLM[:2] + [dict(row, cards=3) for row in _GLM[:2]]
    query = f"R9700 双卡量化档为 {quant}，GLM-4.7-Flash-Q4_K_M，三卡 GLM-4.7-Flash-Q5_K_M {_LOAD}{exclusion}"
    _check(query, rows, indices)
