"""Direct evidence filters are independent of GPU performance intent."""

import pytest

from tests.test_knowledge_search import _entry, _record, _search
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
    for query in ("第一张表", "R9700 的第十一张图", "展示两张测试图", "R9700 7680×4320 分辨率"):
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


def test_recall_questions_reach_the_final_answer_after_filtering(monkeypatch):
    from tests.knowledge_recall import _CASES
    from vastarmorai_mcp_materials import knowledge

    data = {
        "system": _entry(["测试环境\n操作系统 Ubuntu\n处理器 7965WX"]),
        "coverage": _entry(["模型测试覆盖情况\nR9700 × 1\nR9700 × 2\nQwen4 有实测"]),
        "chart": _entry(records=[_record(2, 143.1), _record(2, 54.2, pp=512),
                                 _record(2, 1.23, metric="latency_s", channel="fixed")]),
    }
    expected = {
        "platform": ("Ubuntu", "7965WX"), "matrix": ("有实测", "R9700 × 2"),
        "bars": ("批量总吞吐量", "tokens/s"), "latency": ("延迟中位数 1.23 秒",),
        "paraphrase": ("Ubuntu", "7965WX"), "short": ("输入 512", "54.2 tokens/s"),
        "long": ("输入 2048", "143.1 tokens/s"), "missing": (), "unrelated": (),
    }
    for case in _CASES:
        # Supply only the semantic hit for the disjoint paraphrase. All
        # other cases must work without a running embedding service.
        hits = {("system", 0): 0.95} if case.group == "disjoint" else {}
        monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args, result=hits: result)
        result = _search(data, case.question, limit=1)
        terms = expected[case.name]
        assert bool(result) == bool(terms) and all(term in result for term in terms), (case.name, result)
