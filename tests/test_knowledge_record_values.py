"""Chart quantities constrain the approved record, including verification and previews."""

import pytest

from tests.test_knowledge_previews import _entry, _library, _record, _search
from vastarmorai_mcp_materials import knowledge, knowledge_verify


@pytest.mark.parametrize("claim", [
    "总吞吐量为 23 tokens/s", "总吞吐量为143.10000000000001 tokens/s", "总吞吐量为 143.1 W", "总吞吐量均值为 143.1 tokens/s",
    "平均 总吞吐量为143.1 tokens/s", "总吞吐量为143.1 tokens/s（均值）",
    "总吞吐量最大值为 143.1 tokens/s", "峰值总吞吐量为 143.1 tokens/s",
    "总吞吐量为143.1 tokens/s（最大）", "总吞吐量为143.1 tokens/s（最高值）",
    "总吞吐量为143.1 tokens/s（最低值）", "总吞吐量为143.1 tokens/s（P95读数）",
    "总吞吐量为143.1 tokens/s（maximum）", "最小总吞吐量为143.1 tokens/s",
    "总吞吐量为143.1 tokens/s（minimum）", "总吞吐量为143.1 tokens/s（百分位数）",
    "总吞吐量为143.1 tokens/s，功率为5 W", "总吞吐量为143.1 tokens/s，延迟为2 秒",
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
    ("total_tps", "总吞吐量 P50 为23 tokens/s"), ("total_tps", "总吞吐量为23 tokens/s（p50）"),
    ("total_tps", "P50 总吞吐量为23 tokens/s"), ("total_tps", "总吞吐量为23 tokens/s"), ("total_tps", "原生批量总吞吐量为23 tokens/s"),
    ("total_tps", "批量总吞吐量中位数为23.00 tokens/s"), ("total_tps", "PP 2048 tokens 双卡总吞吐量为23 tokens/s"),
    ("output_tps", "输出吞吐量为23 tokens/s"), ("decode_tps", "解码速度为23 tokens/s"),
    ("prompt_tps", "提示词处理速度为23 tokens/s"), ("latency_s", "延迟为23秒"),
])
def test_only_the_matching_record_is_verified_and_linked(monkeypatch, metric, claim):
    rows = [_record(1, 143.1, metric=metric), _record(2, 23, metric=metric),
            _record(3, 23, metric="output_tps" if metric != "output_tps" else "total_tps")]
    entries = _library(_entry(records=rows))

    verified = []

    def verify(settings, revision, entry, index, query, *, records):
        verified.append(records)
        return knowledge_verify.record_facts(entry["fragments"][index], query, records)

    monkeypatch.setattr(knowledge_verify, "verify", verify)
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
    ("R9700 总吞吐量 P50 为23 tokens/s", False), ("R9700 Cedar-V5 总吞吐量 P50 为143.1 tokens/s", False),
])
def test_chart_value_checks_metric_unit_and_device_in_both_orders(monkeypatch, claim, expected):
    row = _record(minimum=23, maximum=180)
    entries = _library(_entry(records=[row]))
    owner, = entries
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *_: {(owner, 0): 1.0})
    answer, refs = _search(entries, claim)
    assert bool(answer["results"]) == bool(refs) == expected
    if expected:
        assert knowledge_verify.record_facts({"records": [row]}, claim, [0])
    else:
        with pytest.raises(ValueError, match="条件"):
            knowledge_verify.record_facts({"records": [row]}, claim, [0])


def test_chart_conflict_precedes_reverse_lookup():
    entries = _library(_entry(records=[_record(2, 23)]), _entry(records=[_record(2, 32)]))
    answer, refs = _search(entries, "R9700 总吞吐量为23 tokens/s")
    assert not answer["results"] and not refs
