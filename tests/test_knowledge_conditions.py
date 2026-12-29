"""Direct evidence filters are independent of GPU performance intent."""

import pytest

from tests.fixtures.manual_search import _entry, _record, _search
from vastarmorai_mcp_materials.knowledge_metrics import conditions


@pytest.mark.parametrize(("phrase", "count"), [
    ("单卡", 1), ("双卡", 2), ("两张显卡", 2), ("五卡", 5), ("六卡", 6),
    ("七卡", 7), ("九卡", 9), ("十卡", 10), ("十一卡", 11), ("二十一卡", 21),
    ("一百零二张显卡", 102), ("两千零一十二卡", 2012), ("卡数为十二", 12),
    ("x 2", 2), ("×3", 3), (" １２ 卡", 12), ("伍卡", 5), ("x十一", 11),
])
def test_complete_gpu_count_numerals(phrase, count):
    query = conditions(f"R9700{phrase}性能测试")
    assert query.fields == {"cards": {count}}
    assert query.matches(_record(count))
    assert not query.matches(_record(count + 1))


@pytest.mark.parametrize("phrase", ["五卡", "六卡", "七卡", "十一卡", "一百零一卡", "十几卡", "1.5卡", "五六卡"])
def test_unsupported_counts_never_match_fewer_cards(phrase):
    data = {"chart": _entry(records=[_record(1), _record(2), _record(3)]),
            "text": _entry(["R9700 单卡性能测试结果可用。"])}
    assert not _search(data, f"R9700 {phrase} 性能测试")


def test_image_ordinals_and_display_resolution_are_not_card_counts():
    for query in ("第一张表", "R9700 的第十一张图", "展示两张测试图", "R9700 7680×4320 分辨率",
                  "输入 2048 R9700 性能", "R9700 单 GPU 显存"):
        assert "cards" not in conditions(query).fields
    assert conditions("五张 R9700 性能对比").fields["cards"] == {5}
    assert conditions("2xR9700 性能对比").fields["cards"] == {2}
    assert conditions("单、双、三卡性能对比").fields["cards"] == {1, 2, 3}
    assert conditions("第一张表中 R9700 双卡与十一卡性能对比").fields["cards"] == {2, 11}


def test_count_interrogatives_are_not_single_card_requests():
    question = "这组数据能否说明增加显卡数量一定会提速？"
    assert "cards" not in conditions(question).fields
    assert "cards" not in conditions("显卡数量一直增加").fields
    data = {"chart": _entry(records=[_record(i) for i in (1, 2, 3)])}
    assert "3 条去重记录" in _search(data, question)


def test_numeric_fields_follow_the_same_all_or_nothing_rule():
    scope = conditions("R9700 双卡 输入二千零四十八 生成一百二十八 并发八")
    assert scope.matches(_record())
    assert not scope.matches(_record(concurrency=4))
    assert not conditions("R9700 并发十几").matches(_record())
    assert not conditions("R9700 并发八和并发十几").matches(_record())
    assert not conditions("R9700 并发数是多少").fields
    assert conditions("输入 2048 并发性能").fields == {"pp": {2048}}


@pytest.mark.parametrize("phrase", ["输入512和2048", "输入 512、2048", "输入512 与 2K", "pp 512 and 2048"])
def test_token_list_has_the_same_filters_in_search_and_original_verification(phrase):
    from vastarmorai_mcp_materials.knowledge_verify import record_facts

    query = f"R9700 双卡 原生批量总吞吐量，{phrase}，生成128 上下文98304 并发8"
    rows = [_record(pp=512), _record(), _record(pp=4096), _record(tg=256)]
    scope = conditions(query)
    assert [i for i, row in enumerate(rows) if scope.matches(row)] == [0, 1]
    assert "匹配 2 条" in _search({"a": _entry(records=rows)}, query)
    assert len(record_facts({"records": rows}, query, [0, 1])) == 2
    with pytest.raises(ValueError, match="条件"):
        record_facts({"records": rows}, query, [2])


def test_load_choices_do_not_absorb_hardware_or_separate_fields():
    assert conditions("并发4和8，生成128或256，上下文8K及96K").fields == {
        "concurrency": {4, 8}, "tg": {128, 256}, "ctx": {8192, 98304},
    }
    for term in ("3卡", "3 张卡", "3 GPUs", "8060S", "8 并发", "2×R9700"):
        assert conditions("输入512和" + term).fields["pp"] == {512}
    query = conditions("R9700 双卡 输入512和2048 与三卡 输入4096 批量总吞吐")
    rows = [_record(), _record(pp=512), _record(3, pp=4096), _record(3), _record(pp=4096)]
    assert [i for i, row in enumerate(rows) if query.matches(row)] == [0, 1, 2]


def test_os_versions_are_not_a_benchmark_pair():
    assert not conditions("Windows 10/11").fields
    assert conditions("Win 10 / 11 解码 0/128").fields["pp"] == {0}
    data = {"a": _entry(["R9700 支持 Windows 10 和 Windows 11 的测试环境。"])}
    assert "Windows 11" in _search(data, "R9700 Windows 10/11 测试环境")


@pytest.mark.parametrize("arms", [
    "R9700（双卡，输入 512）、R9700（三卡，输入 2048）",
    "R9700 (双卡, 输入512), R9700 (三卡, 输入2048)",
    "R9700【双卡、输入512】，R9700【三卡、输入2048】",
    "R9700 [双卡、输入512] 与 R9700 [三卡、输入2048]",
    "R9700（双卡，输入512，生成128）、R9700（三卡，输入2048，生成128）",
])
def test_comparison_delimiters_inside_a_hardware_group_cannot_mix_token_lengths(arms):
    from vastarmorai_mcp_materials.knowledge_verify import record_facts

    query = f"对比 {arms} 原生批量总吞吐量，生成128，上下文98304，并发8"
    rows = [_record(2, pp=512), _record(3), _record(2), _record(3, pp=512)]
    assert "匹配 2 条" in _search({"chart": _entry(records=rows)}, query)
    assert len(record_facts({"records": rows}, query, [0, 1])) == 2
    for i in (2, 3):
        with pytest.raises(ValueError, match="条件"):
            record_facts({"records": rows}, query, [i])


@pytest.mark.parametrize("suffix", [
    "throughput_8k 上下文8k 并发8",
    "上下文8192 生成128 throughput-8k",
    "输入0 输出128 8k 上下文8192",
    "ctx 8k throughput 8k tg128",
])
def test_split_and_lengths_are_separate_filters_for_search_and_original_verification(suffix):
    from vastarmorai_mcp_materials.knowledge_verify import record_facts

    def reading(split, value):
        return _record(2, value, metric="latency_s", channel="speed", mode="off", pp=0, ctx=8192, split=split)

    rows = [reading("throughput_2k", 1.72), reading("qualitative", 2.63), reading("throughput_8k", 7.65)]
    query = "R9700 双卡 SPEED-Bench 延迟 " + suffix
    result = _search({"a": _entry(records=rows)}, query)
    assert "7.65 秒" in result and "2.63" not in result and "1.72" not in result
    assert not _search({"a": _entry(records=rows[:2])}, query)
    assert "7.65 秒" in record_facts({"records": rows}, query, [2])[0]
    with pytest.raises(ValueError, match="条件"):
        record_facts({"records": rows}, query, [0])


@pytest.mark.parametrize("load", [
    "PP2K", "input 2K", "pp 2 k", "输入2K tokens", "PP2Ktokens",
    "输入512 与 2K", "生成128 上下文8k", "上下文 8192 tokens", "2K 输入", "8K 的上下文",
])
def test_qualified_lengths_leave_other_quantities_intact(load):
    from vastarmorai_mcp_materials import knowledge_table_claims as claims

    for title, unit in [("温度", "K"), ("输入", "A"), ("功率", "kW"), ("总吞吐量", "tokens/s")]:
        query = f"北风31 {load}，{title} 25 {unit}"
        value, = claims.lookup(query)
        assert value.bind(title).names(title)
        assert value.value == (25, unit)
        assert query[value.start:value.end] == f"25 {unit}"


def test_lengths_are_not_implicit_speed_splits():
    for query in ("上下文8k 生成128", "pp2k tg128", "输入2K 输出128", "生成8k", "context 8k"):
        assert "split" not in conditions("R9700 SPEED-Bench 延迟 " + query).fields
    assert conditions("SPEED-Bench qualitative 与 throughput_2k 延迟").fields["split"] == {
        "throughput_2k", "qualitative",
    }


@pytest.mark.parametrize(("phrase", "expected"), [
    ("8K 上下文", {"ctx": {8192}}), ("2K输入", {"pp": {2048}}),
    ("2K tokens 的输入", {"pp": {2048}}), ("32k context", {"ctx": {32768}}),
    ("throughput_2k 8K 上下文", {"ctx": {8192}, "split": {"throughput_2k"}}),
    ("throughput_8k 上下文8192", {"ctx": {8192}, "split": {"throughput_8k"}}),
    ("throughput_8k 输出吞吐量", {"split": {"throughput_8k"}}),
    ("8K 输出吞吐量", {"split": {"throughput_8k"}}),
])
def test_labelled_token_lengths_in_both_orders(phrase, expected):
    fields = conditions("R9700 SPEED-Bench " + phrase).fields
    assert {key: value for key, value in fields.items() if key in {"pp", "tg", "ctx", "split"}} == expected


@pytest.mark.parametrize("name", ["GLM4.7", "GLM-4.7-Flash", "GLM4.7-Flash", "GLM_4.7_Flash"])
def test_model_punctuation_preserves_digit_boundaries(name):
    row = _record(model="GLM-4.7-Flash-Q8_0", quantization="Q8_0")
    assert conditions(name + " Q8_0").matches(row)
    assert not conditions("GLM47").matches(row)
    assert not conditions("GLM-4.70").matches(row)
    assert not conditions("GLM-4.7-Flash Q8_0").matches(dict(row, quantization="Q4_K - Medium"))


@pytest.mark.parametrize("phrase", ["MTP Off 下", "MTP=off", "关闭 MTP", "MTP OFF 模式", "MTP-Off 模式"])
def test_explicit_mtp_scope_does_not_become_an_unrelated_station_mode(phrase):
    rows = [_record(channel="fixed", metric="latency_s", mode="off"),
            _record(2, 98, channel="fixed", metric="latency_s", mode="on")]
    text = _search({"a": _entry(records=rows)}, f"R9700 双卡 {phrase} 延迟")
    assert "143.1 秒" in text and "98 秒" not in text


@pytest.mark.parametrize("lengths", ["输入2048 输出256", "Input 2048 Output 256", "输入2048 输出长度256",
                                     "2K 输入，输出256", "2k input output 256"])
def test_output_count_cannot_be_discarded(lengths):
    assert not _search({"a": _entry(records=[_record()])}, "R9700 " + lengths + " 总吞吐量")
    assert conditions("R9700 供电规格 输出12V").fields == {}


@pytest.mark.parametrize("phrase", ["MTP ON", "MTP=on", "开启 MTP", "MTP 开启"])
def test_mtp_mode_is_not_interchangeable(phrase):
    rows = [_record(channel="fixed", metric="output_tps", mode="off")]
    question = "R9700 固定负载 输出吞吐量 上下文98304 " + phrase
    assert not _search({"a": _entry(records=rows)}, question)
    assert conditions(question).matches(dict(rows[0], mode="on"))
    assert conditions("R9700 MTP OFF").matches(rows[0])
    assert not conditions("R9700 MTP 关闭").matches(dict(rows[0], mode="on"))


@pytest.mark.parametrize(("hardware", "model", "count"), [
    ("R9600Dx2", "R9600D", 2), ("8060Sx2", "8060S", 2), ("R9700 4 GPUs", "R9700", 4),
    ("AMD Radeon 8060S Graphics × 2", "8060S", 2), ("2xR9600D", "R9600D", 2),
])
def test_card_count_for_letter_suffixes_and_long_names(hardware, model, count):
    scope = conditions(hardware + " 批量总吞吐量")
    assert scope.matches(_record(count, gpu=model))
    assert not scope.matches(_record(count + 1, gpu=model))
    assert not scope.matches(_record(count, gpu="H100"))


@pytest.mark.parametrize(("name", "other", "quant"), [
    ("DeepSeek-R10", "DeepSeek-R1-0528-Qwen3-8B-Q8_0", "Q8_0"),
    ("Qwen4.3", "Qwen4-35B-A3B", "Q6_K"),
    ("Qwen4-3", "Qwen4-35B-A3B", "Q6_K"),
    ("GLM-4.7-Flash Q4_K - Small", "GLM-4.7-Flash-Q4_K_M", "Q4_K - Medium"),
    ("Qwen4-35B-A3B FP16", "Qwen4-35B-A3B", "Q6_K"),
])
def test_model_boundaries_and_quantisation_do_not_coalesce(name, other, quant):
    scope = conditions("R9700 " + name + " 吞吐量")
    assert not scope.matches(_record(model=other, quantization=quant))
    assert not scope.identifies(("R9700 " + other + " " + quant).lower())
    assert conditions("Qwen4").matches(_record())
    assert conditions("Qwen4 FP16").matches(_record(quantization="F16"))
    assert conditions("GLM-4.7-Flash Q4_K_M").matches(
        _record(model="GLM-4.7-Flash", quantization="Q4_K - Medium"))


def test_zero_input_length_pair_and_reason_question():
    rows = [_record(channel="native", metric="decode_tps", pp=0),
            _record(2, 99, channel="native", metric="decode_tps", pp=0, tg=256)]
    text = _search({"a": _entry(records=rows)}, "R9700 解码 0/128")
    assert "143.1" in text and "99 tokens/s" not in text
    assert not _search({"a": _entry(records=rows)}, "R9700 解码 0/2048")
    assert conditions("R9700 双卡和三卡 Qwen4 Q6_K 为什么批量总吞吐量有差异").benchmark


@pytest.mark.parametrize(("first", "second"), [("R9600D × 1", "R9700 × 2"), ("单卡 R9600D", "双卡 R9700")])
def test_comparisons_bind_each_device_and_preset_to_its_own_qualifier(first, second):
    data = {"a": _entry(records=[_record(), _record(1, 73, gpu="R9600D"), _record(2, 77, gpu="R9600D")])}
    text = _search(data, f"{first} 和 {second} 批量总吞吐 输入2048 生成128")
    assert "143.1" in text and "73 tokens/s" in text and "77 tokens/s" not in text
    assert "77 tokens/s" in _search(data, "R9600D 和 R9700 单卡与双卡的批量总吞吐 输入2048")
    presets = {"a": _entry(records=[_record(), _record(2, 77, model="Qwen3.8-27B", quantization="BF16")])}
    assert not _search(presets, "R9700 双卡 Qwen4-35B-A3B BF16 与 Qwen3.8-27B Q6_K 总吞吐量 输入2048")


@pytest.mark.parametrize("join", ["对比", " 与 ", " vs. ", "以及", "，", " / "])
def test_each_requested_configuration_stays_together(join):
    from vastarmorai_mcp_materials.knowledge_verify import record_facts

    other = {"model": "Gemma-8B", "quantization": "Q8_0"}
    rows = [_record(), _record(1, 31, gpu="B772", **other), _record(1, 42, gpu="B772"),
            _record(2, 73, **other), _record(2, 84, gpu="B772", **other), _record(1, 92)]
    q = f"R9700 双卡运行Qwen4-35B-A3B Q6_K{join}B772 单卡运行Gemma-8B Q8_0 的批量总吞吐 输入2048 生成128"
    assert [i for i, row in enumerate(rows) if conditions(q).matches(row)] == [0, 1]
    result = _search({"a": _entry(records=rows)}, q)
    assert "匹配 2 条" in result and "143.1 tokens/s" in result and "31 tokens/s" in result
    for index in range(2, len(rows)):
        with pytest.raises(ValueError, match="条件"):
            record_facts({"records": rows}, q, [index])


@pytest.mark.parametrize("q", [
    "R9700 双卡 Qwen4 与 R9700 三卡 Gemma-8B",
    "R9700 双卡，Qwen4 对比 三卡，Gemma-8B",
    "R9700 双卡 输入2048 与 三卡 输入512",
])
def test_distinct_arms_keep_their_model_or_workload_even_with_a_shared_gpu(q):
    choice = conditions(q + " 批量总吞吐量 生成128 并发8")
    rows = [_record(), _record(3, 27, model="Gemma-8B", pp=512),
            _record(3, 73), _record(2, 45, model="Gemma-8B", pp=512)]
    assert [i for i, row in enumerate(rows) if choice.matches(row)] == [0, 1]


@pytest.mark.parametrize(("left", "right", "wanted"), [
    ("原生 解码速度", "固定负载 延迟", {0, 1}),
    ("原生 解码速度", "批量 总吞吐量", {0, 4}),
    ("原生 解码速度", "SPEED-Bench throughput_2k 延迟", {0, 3}),
    ("固定负载 延迟", "SPEED-Bench throughput_2k 延迟", {1, 3}),
    ("SPEED-Bench throughput_8k 延迟", "批量 总吞吐量", {2, 4}),
])
def test_explicitly_separate_workloads_do_not_inherit_another_split_or_mode(left, right, wanted):
    rows = [_record(channel="native", metric="decode_tps"),
            _record(channel="fixed", mode="off", metric="latency_s"),
            _record(channel="speed", mode="off", metric="latency_s", split="throughput_8k"),
            _record(channel="speed", mode="off", metric="latency_s", split="throughput_2k"),
            _record(), _record(1, 91)]
    scope = conditions(f"R9700 双卡 {left} 与 {right}，生成128 并发8")
    assert {i for i, row in enumerate(rows) if scope.matches(row)} == wanted


@pytest.mark.parametrize(("query", "matching"), [
    ("B770 双卡、B771 单卡和 H111 单卡 批量总吞吐", {(0, 2), (1, 1), (2, 1)}),
    ("B770 双卡和 B771 单卡和双卡 原生批量总吞吐", {(0, 2), (1, 1), (1, 2)}),
    ("B770 双卡与 B771 单卡的固定负载输出吞吐量和延迟", {(0, 2), (1, 1)}),
    ("B770、B771 单卡和双卡的批量总吞吐", {(0, 2), (1, 1), (1, 2), (0, 1)}),
])
def test_shared_metrics_and_nonuniform_hardware_lists(query, matching):
    choice = conditions(query)
    assert choice.benchmark
    for metric in choice.fields["metric"]:
        channel, = choice.fields["channel"]
        found = {(i, c) for i, gpu in enumerate(("B770", "B771", "H111")) for c in (1, 2)
                 if choice.matches(_record(c, gpu=gpu, metric=metric, channel=channel))}
        assert found == matching


@pytest.mark.parametrize("suffix", [
    "双卡 Qwen4 与三卡 Qwen3.8",
    "双卡 Qwen4 Q6_K 2048/128 与三卡 Qwen3.8 BF16 512/128",
    "双卡 2048 / 128 与三卡 512 / 128",
    "双卡 2048/128 与三卡 512/128",
])
def test_model_digits_and_paired_token_counts_do_not_become_card_counts(suffix):
    from vastarmorai_mcp_materials.knowledge_verify import record_facts

    query = "R9700 " + suffix + " 批量总吞吐量 并发8"
    choice = conditions(query)
    assert choice.fields["cards"] == {2, 3}
    other = _record(3, 27, model="Qwen3.8-27B", quantization="BF16", pp=512)
    rows = [_record(), other, dict(other, cards=2), _record(3, 39)]
    if "/" in suffix:
        rows.extend([dict(other, pp=2048), _record(pp=512)])
    assert [i for i, row in enumerate(rows) if choice.matches(row)] == [0, 1]
    assert "匹配 2 条" in _search({"a": _entry(records=rows)}, query)
    assert len(record_facts({"records": rows}, query, [0, 1])) == 2
    for i in range(2, len(rows)):
        with pytest.raises(ValueError, match="条件"):
            record_facts({"records": rows}, query, [i])


@pytest.mark.parametrize("phrase", ["原生解码 输出256", "native decode output 256"])
def test_decode_output_and_mtp_overview_require_the_requested_test(phrase):
    rows = [_record(channel="native", metric="decode_tps", pp=0, tg=256),
            _record(2, 19, channel="native", metric="decode_tps", pp=0, tg=128),
            _record(2, 38, channel="fixed", mode="off", metric="output_tps")]
    data = {"a": _entry(records=rows)}
    prefix = "R9700 双卡 Qwen4-35B-A3B Q6_K "
    answer = _search(data, prefix + phrase)
    assert "143.1 tokens/s" in answer and "19 tokens/s" not in answer
    answer = _search(data, prefix + "MTP Off 性能")
    assert "38 tokens/s" in answer and "143.1 tokens/s" not in answer
    assert not conditions("B770 MTP Off 路由器性能").benchmark


@pytest.mark.parametrize("phrase", [
    "B770 双卡和 B771 单卡，比较 512/128 与 2048/128",
    "B770 双卡跟 B771 单卡，512/128 和 2048/128",
    "512/128 和 2048/128，分别看 B770 双卡和 B771 单卡",
])
def test_load_list_does_not_break_hardware_comparisons(phrase):
    from itertools import product
    from vastarmorai_mcp_materials.knowledge_verify import record_facts

    q = phrase + " 批量总吞吐量，并发8"
    series = product(("B770", "B771"), (1, 2), (512, 1024, 2048))
    rows = [_record(cards, n, gpu=gpu, pp=load) for n, (gpu, cards, load) in enumerate(series, 1)]
    wanted = [i for i, row in enumerate(rows) if row["pp"] != 1024
              and row["cards"] == (2 if row["gpu"] == "B770" else 1)]
    assert [i for i, row in enumerate(rows) if conditions(q).matches(row)] == wanted
    assert "匹配 4 条" in _search({"a": _entry(records=rows)}, q)
    for i in set(range(len(rows))) - set(wanted):
        with pytest.raises(ValueError, match="条件"):
            record_facts({"records": rows}, q, [i])


def test_device_and_preset_lists_bind_independently_without_crossing():
    q = "B770 双卡和 B771 单卡，比较 Qwen4 Q6_K 与 Gemma-8B Q8_0 批量总吞吐量"
    scope = conditions(q)
    for gpu, count in [("B770", 2), ("B771", 1)]:
        for model, quant in [("Qwen4", "Q6_K"), ("Gemma-8B", "Q8_0")]:
            row = _record(count, gpu=gpu, model=model, quantization=quant)
            assert scope.matches(row)
            assert not scope.matches(dict(row, cards=3 - count))
            assert not scope.matches(dict(row, quantization="Q6_K" if quant == "Q8_0" else "Q8_0"))


@pytest.mark.parametrize("phrase", ["比较 B770 双卡和 B771 单卡", "B770 双卡和 B771 单卡，比较"])
def test_trailing_comparison_of_two_metrics_keeps_both_subjects(phrase):
    q = phrase + "固定负载输出吞吐量和延迟"
    scope = conditions(q)
    assert scope.benchmark
    for gpu, count in [("B770", 2), ("B771", 1)]:
        for metric in ("output_tps", "latency_s"):
            row = _record(count, gpu=gpu, channel="fixed", metric=metric)
            assert scope.matches(row)
            assert not scope.matches(dict(row, cards=3 - count))


@pytest.mark.parametrize(("inputs", "outputs", "term"), [
    ("输入(tokens)", "生成(tokens)", "生成"),
    ("提示词长度（词元）", "上下文长度（词元）", "上下文"),
    ("输入令牌数", "输出长度", "生成"),
    ("PP(tokens)", "TG(tokens)", "生成"),
    ("pp", "ctx [tokens]", "上下文"),
    ("input_tokens", "context_length", "上下文"),
])
@pytest.mark.parametrize("markdown", [True, False])
@pytest.mark.parametrize("other", ["128", "64"])
def test_query_keeps_table_load_and_display_units(inputs, outputs, term, markdown, other):
    from tests.fixtures.manual_markdown import _items, _read
    from vastarmorai_service_manager.materials_sync import knowledge_understand

    header = ["设备", inputs, outputs, "总吞吐量(tokens/s)"]
    rows = [["B601", "2048", "128", "23"], ["B601", "512", other, "27"]]
    if markdown:
        raw = "\n".join(" | ".join(line) for line in [header, ["---"] * 4, *rows])
        data = _items([knowledge_understand.extract(_read(raw)[0])])
    else:
        data = {"a": _entry(["\n".join("\t".join(line) for line in [header, *rows])])}
    answer = _search(data, "B601 总吞吐量")
    assert all(item in answer for item in (inputs, outputs, "2048", "512", "128", "23", "27"))
    assert not _search(data, "B601 输入8192 总吞吐量")
    if other != "128":
        for label, first, second in (("PP", 2048, 512), ("输入", 2048, 512),
                                     ("TG" if term == "生成" else "CTX", 128, 64), (term, 128, 64)):
            for count, hit, miss in ((first, "23", "27"), (second, "27", "23")):
                query = f"B601 {label} {count} tokens 总吞吐量"
                answer = _search(data, query)
                assert hit in answer and miss not in answer
                assert hit in _search(data, query + f"为{hit} tokens/s")
                assert not _search(data, query + f"为{miss} tokens/s")
    for where in (["2048/128"] if term == "生成" else []) + ["输入2048 " + term + "128"]:
        answer = _search(data, "B601 " + where + " 总吞吐量")
        assert all(item in answer for item in (inputs, outputs, "2048", "128", "23", "tokens/s"))
        assert "512" not in answer and "27" not in answer


@pytest.mark.parametrize(("title", "value", "units"), [
    ("PP", "23 tokens/s", ""), ("输入", "23 W", ""), ("TG", "23", "tokens/s"),
    ("输出长度", "23", "s"), ("PP(tokens/s)", "23", ""), ("PP(M tokens)", "23", ""),
])
def test_table_rates_and_other_units_cannot_answer_a_token_count(title, value, units):
    fact = f"设备\t{title}\t单位\t总吞吐量(tokens/s)\nB601\t{value}\t{units}\t87"
    data = {"a": _entry([fact])}
    assert "87" in _search(data, "B601 总吞吐量")
    for name in ("输入", "生成"):
        assert not _search(data, f"B601 {name}23 总吞吐量")


def test_device_lists_and_matrix_columns_apply_the_same_groups():
    from tests.fixtures.manual_markdown import _items, _read
    from vastarmorai_service_manager.materials_sync import knowledge_understand

    q = "B812 双卡、三卡与 B715 单卡"
    query = conditions(q + " 批量总吞吐 输入2048 生成128 并发8")
    assert {(gpu, n) for gpu in ("B812", "B715") for n in (1, 2, 3) if query.matches(_record(n, gpu=gpu))} == {
        ("B812", 2), ("B812", 3), ("B715", 1)}
    table = ("模型 | B812 × 1 | B812 × 2 | B812 × 3 | B715 × 1 | B715 × 2\n"
             "--- | --- | --- | --- | --- | ---\n"
             "Gemma-8B | 有 | 无 | 有 | 有 | 无\nQwen4 | 有 | 有 | 无 | 有 | 有")
    entries = _items([knowledge_understand.extract(_read(table)[0])])
    result = _search(entries, q)
    assert "B812 × 1" not in result and "B715 × 2" not in result
    assert all(term in result for term in ("B812 × 2", "B812 × 3", "B715 × 1"))
    result = _search(entries, "B812 双卡 Gemma-8B 与 B715 单卡 Qwen4")
    left = next(line for line in result.splitlines() if "Gemma-8B" in line)
    right = next(line for line in result.splitlines() if "Qwen4" in line)
    assert "B812 × 2 无" in left and "B715" not in left
    assert "B715 × 1 有" in right and "B812" not in right


@pytest.mark.parametrize("topic", ["显卡配置", "设备配置", "硬件配置"])
def test_general_environment_question_preserves_the_device_in_every_answer_row(topic):
    from tests.fixtures.manual_markdown import _items, _read
    from vastarmorai_service_manager.materials_sync import knowledge_understand

    table = (f"处理器 | {topic} | 系统内存 | 单 GPU 显存\n--- | --- | --- | ---\n"
             "ARM 24 | B881 × 2 | 175 GiB | 16 GiB\nARM 24 | B881 × 3 | 175 GiB | 32 GiB")
    data = _items([knowledge_understand.extract(_read(table)[0])])
    result = _search(data, "测试环境使用什么操作系统、处理器和系统内存？")
    assert "显存" not in result
    for count in (2, 3):
        assert any(f"B881 × {count}" in line and "处理器 ARM 24" in line and "175 GiB" in line
                   for line in result.splitlines())


@pytest.mark.parametrize(("cpu", "memory", "ambiguous"), [
    ("ARM 24", "175 GiB", False), ("ARM 32", "175 GiB", True), ("ARM 24", "64 GiB", True),
])
def test_one_environment_table_is_not_several_sources_when_only_the_card_count_changes(cpu, memory, ambiguous):
    from tests.fixtures.manual_markdown import _items, _read
    from vastarmorai_service_manager.materials_sync import knowledge_understand

    table = ("## 测试环境与硬件配置\n\n**操作系统** Ubuntu\n\n"
             "处理器 | 显卡配置 | 系统内存\n--- | --- | ---\n"
             f"ARM 24 | B881 × 2 | 175 GiB\n{cpu} | B881 × 3 | {memory}")
    data = _items([knowledge_understand.extract(_read(table)[0])])
    data["chart"] = _entry(dataset="环境", records=[_record(n, gpu="B881") for n in (2, 3)])
    result = _search(data, "B881 测试环境 处理器 操作系统 内存")
    assert "Ubuntu" in result and "B881 × 2" in result and "B881 × 3" in result
    assert "同资料集含多份环境说明" not in result
    assert ("无法确定" in result) == ambiguous
    assert ("同一测试资料集" in result) != ambiguous


@pytest.mark.parametrize("query", [
    "", "有哪些性能测试数据", "每秒能处理多少词元", "每秒生成的 token 数", "哪些模型适合高并发推理",
    "请介绍一下性能概览", "推理吞吐量", "显卡性能测试", "并发8", "双卡和三卡差距大吗",
    "R9700 有性能测试数据吗", "R9700 是否有实测数据", "请给出性能测试报告",
])
def test_chart_only_overviews_and_rate_questions(query):
    data = {"chart": _entry(records=[_record()])}
    assert "143.1 tokens/s" in _search(data, query)


@pytest.mark.parametrize(("query", "fact"), [
    ("网络网关延迟是多少", "网络网关延迟为 5 ms"),
    ("A1 工位在 ECO 模式延迟是多少", "A1 工位 ECO 模式延迟为 7 ms"),
    ("电池测试结论", "电池测试结论为合格"),
    ("R9700 双卡供电接口", "R9700 双卡供电接口采用 8 针"),
    ("R9700 散热测试", "R9700 散热测试温度为 52 ℃"),
    ("R9700 质保多久", "R9700 质保期限 3 年"),
])
def test_ordinary_answers_survive_mixed_collections(query, fact):
    assert not conditions(query).benchmark
    data = {"chart": _entry(records=[_record()]), "ordinary": _entry([fact])}
    answer = _search(data, query)
    assert fact in answer and "143.1" not in answer


@pytest.mark.parametrize(("query", "fact", "other"), [
    ("水泵性能测试结果", "水泵性能测试结果合格", "风机性能测试结果不合格"),
    ("路由器吞吐量是多少", "路由器吞吐量为 12 Gbps", "交换机吞吐量为 92 Gbps"),
    ("请问路由器的吞吐量是多少", "路由器吞吐量为 12 Gbps", "交换机的吞吐量为 92 Gbps"),
    ("根据录入资料查询水泵性能测试结果", "水泵性能测试通过", "涡轮性能测试结果异常"),
])
def test_measurement_words_do_not_override_named_equipment(query, fact, other):
    data = {"chart": _entry(["R9700 双卡性能测试结果为吞吐量 143.1 tokens/s"], records=[_record()]),
            "other": _entry([other]), "ordinary": _entry([fact])}
    assert not conditions(query).benchmark
    assert _search(data, query) == fact
    assert not conditions("吞吐量最高的路由器").benchmark


def test_ordinary_topic_does_not_disable_semantic_matches_without_a_competing_label(monkeypatch):
    from vastarmorai_mcp_materials import knowledge

    data = {"a": _entry(["该装置满足标定要求"])}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("a", 0): 0.95})
    assert _search(data, "水泵性能测试结果") == "该装置满足标定要求"


@pytest.mark.parametrize("query", [
    "R9700，双卡，总吞吐量", "总吞吐量、R9700、双卡", "请问 R9700，双卡，总吞吐量是多少？",
    "请帮我对比一下 R9700，双卡，Qwen4-35B-A3B，Q6_K，批量总吞吐量，输入 2048，并发 8",
])
def test_punctuated_conditions_still_limit_the_public_result(query):
    data = {"chart": _entry(records=[_record(), _record(1, 54), _record(3, 111), _record(2, 99, gpu="R9600D")])}
    result = _search(data, query)
    assert "匹配 1 条" in result and "143.1 tokens/s" in result and "R9600D" not in result


@pytest.mark.parametrize("query", [
    "对比输出延迟的图表，单位为秒", "请详细比较一下输出延迟的图表（秒）", "请问输出延迟是多少？",
    "请对比输出延迟图表，以秒为单位", "输出延迟的图表，单位：秒",
])
def test_measurement_units_do_not_exclude_the_requested_metric(query):
    data = {"chart": _entry(records=[_record(), _record(2, 1.23, metric="latency_s", channel="fixed")])}
    result = _search(data, query)
    assert "延迟中位数 1.23 秒" in result and "143.1" not in result


def test_general_model_dimension_does_not_override_coverage_table_rows():
    scope = conditions("请查看模型测试覆盖情况表中有哪些组合")
    assert not scope.topic and scope.matches_fact("R9700 × 2")
    scope = conditions("请查看水泵的性能测试结果")
    assert scope.topic == "水泵"
    assert not scope.matches_fact("R9700 × 2")
    assert not scope.matches_fact("风机性能测试结果合格")


@pytest.mark.parametrize(("question", "subject"), [
    ("请在后台录入的测试资料里，查询水泵性能测试结果", "水泵"),
    ("已录入的测试数据中的路由器吞吐量是多少", "路由器"),
    ("请查录入的测试报告，网络网关延迟是多少", "网络网关"),
    ("请用后台录入的实测资料回答，手持终端的模型实测结果有哪些？", "手持终端"),
    ("以录入的测试资料为准，终端机实测过哪些模型？", "终端机"),
    ("数据录入测试结果", "数据录入"),
    ("录入延迟是多少", "录入"),
    ("后台录入测试结果", "后台录入"),
    ("请按照后台录入的测试数据，终端机实测过哪些模型", "终端机"),
    ("参考我们已录入的测试报告，水泵性能测试结果", "水泵"),
    ("请参照录入的测试环境，传感器的处理器型号", "传感器"),
    ("基于录入的实测记录，交换机延迟是多少", "交换机"),
    ("参考机性能测试结果", "参考机"),
    ("参照设备录入测试结果", "参照设备录入"),
    ("查看后台录入的实测资料，交换机是否有实测记录", "交换机"),
    ("查看后台录入的测试环境，手持终端配置实测过哪些模型", "手持终端配置"),
    ("路由器配置的测试结果", "路由器配置"),
    ("请查终端有哪些模型实测过", "终端"),
    ("网络网关有多少种配置实测过", "网络网关"),
    ("风机的哪些型号测试过", "风机"),
])
def test_intake_reference_does_not_hide_a_named_subject(question, subject):
    scope = conditions(question)
    assert scope.topic == subject and not scope.benchmark
    assert not scope.matches_fact("B771 × 2")


@pytest.mark.parametrize("query", [
    "哪些模型有实测记录", "有多少个模型实测过", "哪些组合没有实测",
    "没有实测的模型", "已有实测的配置", "哪些型号实测过", "不同配置实测了哪些模型",
    "单卡和双卡各有多少个模型实测过",
    "测试过哪些模型", "实测过哪些模型", "测试了几种模型",
])
def test_coverage_dimensions_do_not_name_competing_equipment(query):
    scope = conditions(query)
    assert not scope.topic and scope.matches_fact("B771 × 2")


@pytest.mark.parametrize(("cards", "prompt", "match"), [
    (2, 512, "54.2 tokens/s"), (2, 2048, "143.1 tokens/s"), (4, 512, ""),
])
def test_limit_applies_after_filtering_card_count_and_input_size(cards, prompt, match):
    records = [_record(2, 143.1), _record(2, 54.2, pp=512)]
    result = _search({"chart": _entry(records=records)}, f"R9700 × {cards} 输入 {prompt} 批量总吞吐量", limit=1)
    if match:
        assert match in result
    else:
        assert not result


def test_disjoint_semantic_match_still_requires_a_public_entry(monkeypatch):
    from vastarmorai_mcp_materials import knowledge

    query = "Which operating system is in use?"
    entry = _entry(["测试环境\n操作系统 Ubuntu"])
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("system", 0): 0.95})
    assert "Ubuntu" in _search({"system": entry}, query, limit=1)
    assert not _search({}, query, limit=1)


def _assert_comparison_rows(query, wanted, other):
    from vastarmorai_mcp_materials.knowledge_verify import record_facts

    rows = wanted + other
    scope = conditions(query)
    indices = list(range(len(wanted)))
    assert [i for i, row in enumerate(rows) if scope.matches(row)] == indices
    result = _search({"chart": _entry(records=rows)}, query)
    assert f"匹配 {len(wanted)} 条" in result
    assert not _search({"chart": _entry(records=other)}, query)
    assert len(record_facts({"records": rows}, query, indices)) == len(wanted)
    for index in range(len(wanted), len(rows)):
        with pytest.raises(ValueError, match="条件"):
            record_facts({"records": rows}, query, [0, index])


@pytest.mark.parametrize(("brackets", "inside", "between"), [
    ("（）", "，", "、"), ("()", ", ", " vs. "), ("[]", " and ", ", "),
    ("【】", "、", " 与 "), ("（）", "；", " / "), ("()", " / ", "；"), ("()", "，", "/"),
])
def test_device_model_and_quantization_are_one_parenthesized_request(brackets, inside, between):
    left, right = brackets
    query = (f"对比 R9700{left}三卡{inside}GLM-4.7-Flash Q4_K_M{right}{between}"
             f"R9600D{left}双卡{inside}Qwen4-35B-A3B Q6_K{right}原生批量总吞吐量，输入2048，生成128，并发8")
    first = _record(3, model="GLM-4.7-Flash-Q4_K_M", quantization="Q4_K - Medium")
    second = _record(2, gpu="Radeon AI PRO R9600D")
    _assert_comparison_rows(query, [first, second], [
        _record(3), dict(first, gpu=second["gpu"], cards=2), dict(second, cards=3),
        dict(first, quantization="Q6_K"), dict(second, model=first["model"]),
        dict(first, pp=512), dict(second, tg=256), dict(first, concurrency=4),
    ])


@pytest.mark.parametrize("arms", [
    "B770（双卡，输入512 并发4）、B771（单卡，输入2048 并发8）",
    "B770（双卡，输入512），并发4 与 B771（单卡，输入2048），并发8",
    "B770（双卡【输入512，并发4】）和 B771（单卡【输入2048，并发8】）",
    "（B770（双卡，输入512 并发4）、B771（单卡，输入2048 并发8））",
    "B770（双卡，输入512 并发4） B771（单卡，输入2048 并发8）",
    "（B770 双卡 输入512 并发4 与 B771 单卡 输入2048 并发8）",
    "B770 双卡，输入512 并发4 与 B771 单卡，输入2048 并发8",
    "B770 双卡，输入512 并发4 与 B771 单卡，输入2048 并发8 (tokens/s)",
    "B770 双卡 输入512 并发4 与 B771 单卡 输入2048 并发8 (tokens/s",
])
def test_grouped_device_workloads_and_unrelated_parentheses(arms):
    first = _record(2, gpu="B770", pp=512, concurrency=4)
    second = _record(1, gpu="B771")
    _assert_comparison_rows(f"比较 {arms} 原生批量总吞吐量，生成128", [first, second], [
        dict(first, pp=2048, concurrency=8), dict(second, pp=512, concurrency=4),
        dict(first, cards=1), dict(second, pp=512), dict(first, concurrency=8),
    ])


def test_three_bracketed_comparisons_keep_shared_load_choices():
    query = ("B770（双卡，Gemma-8B Q8_0）、B771（单卡，Qwen4 Q6_K）与 H111（三卡，GLM-4.7 Q4_K_S）"
             "原生批量总吞吐量，输入512和2048，生成128，并发8")
    rows = [_record(2, gpu="B770", model="Gemma-8B", quantization="Q8_0"), _record(1, gpu="B771"),
            _record(3, gpu="H111", model="GLM-4.7", quantization="Q4_K_S")]
    _assert_comparison_rows(query, rows + [dict(row, pp=512) for row in rows], [
        dict(row, model=preset["model"], quantization=preset["quantization"])
        for row in rows for preset in rows if row is not preset
    ] + [dict(rows[0], pp=4096)])


@pytest.mark.parametrize("models", ["Qwen4 Q6_K 与 Gemma-8B Q8_0", "（Qwen4 Q6_K、Gemma-8B Q8_0）"])
def test_independent_preset_list_preserves_each_device_load_pair(models):
    query = f"比较 B770（双卡，输入512）、B771（单卡，输入2048），分别用 {models} 的批量总吞吐量，生成128，并发8"
    rows = [_record(2, gpu="B770", pp=512), _record(1, gpu="B771")]
    rows += [dict(row, model="Gemma-8B", quantization="Q8_0") for row in rows]
    _assert_comparison_rows(query, rows, [
        dict(rows[0], pp=2048), dict(rows[1], cards=2), dict(rows[2], quantization="Q6_K"),
        dict(rows[3], model="Qwen4"), dict(rows[3], pp=512),
    ])


@pytest.mark.parametrize("join", [" 与 ", " 和 ", "、", "，", "；", " vs. "])
@pytest.mark.parametrize("left,right", [("4并发", "并发8"), ("并发数 4", "8 并发"), ("4 并发", "并发度为 8")])
@pytest.mark.parametrize("reverse", [True, False])
def test_prefix_and_postfix_concurrency_share_the_same_device_filter(join, left, right, reverse):
    arms = [f"B770 单卡 {left}", f"H100 单卡 {right}"]
    prompt = join.join(reversed(arms) if reverse else arms) + " 原生批量 总吞吐量 输入512"
    a = _record(1, gpu="B770", pp=512, concurrency=4)
    b = _record(1, gpu="H100", pp=512, concurrency=8)
    _assert_comparison_rows(prompt, [a, b], [dict(a, concurrency=8), dict(b, concurrency=4), dict(a, pp=2048)])


@pytest.mark.parametrize("text", [
    "输入512 并发8", "生成128 并发度为8", "上下文4096 并发数=8", "Oriole 017 并发 8",
    "Oriole 017 并发数为八", "Qwen3 12 并发8", "H100 并发 8", "R9700 单卡 8并发",
])
def test_prefix_concurrency_cannot_borrow_the_preceding_number(text):
    assert conditions(text).fields["concurrency"] == {8}
