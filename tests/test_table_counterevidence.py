"""Conflict checks span batches, repeated headings and both review pipelines."""

import json
from unittest.mock import AsyncMock

import pytest

from tests.review_responses import official_draft, supported
from vastarmorai_mcp_materials import evidence_projection
from vastarmorai_service_manager.materials_sync import (
    evidence_review, knowledge_files, knowledge_understand, knowledge_worker, official_understanding as official,
    reading_conflicts, reviews,
)
from vastarmorai_service_manager.materials_sync.vision import _Pause


def _table(*rows, heading="设备\t档位\t功率"):
    return "\n".join([heading, *rows])


@pytest.mark.parametrize("first,other", [
    (_table("Z1\t慢速\t23 W"), _table("Z1\t慢速\t76 W")),
    (_table("Z1\t慢速\t23", heading="设备\t档位\t功率 (W)"),
     _table("Z1\t慢速\t76", heading="设备\t档位\t功率 (W)")),
    (_table("Z1\t慢速\t23\tW", heading="设备\t档位\t数值\t单位"),
     _table("Z1\t慢速\t76\tW", heading="设备\t档位\t数值\t单位")),
    (_table("Z1\t慢速\t23 W"), _table("Z1\t慢速\t23 kW")),
    (_table("Z1\t慢速\t23 W\t10 ms", heading="设备\t档位\t功率\t延迟"),
     _table("Z1\t慢速\t76 W\t11 ms", heading="设备\t档位\t功率\t延迟")),
    (_table("A7=Z1\tB7=慢速\tD7=23", heading="A1=设备\tB1=档位\tC1=位置\tD1=功率(W)"),
     _table("A39=Z1\tB39=慢速\tD39=76", heading="A1=设备\tB1=档位\tC1=位置\tD1=功率(W)")),
])
def test_matching_table_columns_contradict_each_other_even_if_one_page_is_omitted(first, other):
    assert evidence_review.conflicts([first, other], [first, other]) == {first, other}
    assert evidence_review.conflicts([first, other], [first]) == {first}


@pytest.mark.parametrize("dimension", ["设备", "记录编号", "采集批次", "record_id", "运行环境", "适用条件"])
def test_numeric_labels_are_part_of_the_scope_even_when_they_look_like_measurements(dimension):
    header = f"{dimension}\t档位\t功率(W)"
    rows = [_table("81\t慢速\t23", heading=header), _table("87\t慢速\t76", heading=header)]
    assert not evidence_review.conflicts(rows, rows)


@pytest.mark.parametrize("other", [
    "81\tZ1\t慢速\t5 ℃\t76 W", "72\tZ2\t慢速\t5 ℃\t76 W",
    "72\tZ1\t快速\t5 ℃\t76 W", "72\tZ1\t慢速\t9 ℃\t76 W",
    "72\tZ1\t慢速\t5 ℃\t23.0 W", "72\tZ1\t\t5 ℃\t76 W",
])
def test_changed_identifier_subject_mode_or_condition_does_not_attach_counterevidence(other):
    header = "记录编号\t设备\t档位\t环境温度(℃)\t功率"
    first = _table("72\tZ1\t慢速\t5 ℃\t23 W", heading=header)
    different = _table(other, heading=header)
    assert not evidence_review.conflicts([first, different], [first, different])


def test_repeated_values_do_not_cross_another_column_or_a_different_header():
    first = _table("Z1\t慢速\t23 W")
    other = _table("Z1\t慢速\t76 W", heading="设备\t档位\t峰值功率")
    sparse = _table("A3=Z1\tB3=慢速\tC3=76 W", heading="A1=设备\tB1=档位\tC1=上限\tD1=功率")
    second = _table("A4=Z1\tB4=慢速\tD4=23 W", heading="A1=设备\tB1=档位\tC1=上限\tD1=功率")
    rows = [first, other, sparse, second]
    assert not evidence_review.conflicts(rows, rows)


def test_only_full_table_labels_can_veto_a_separate_measurement():
    row = _table("Z1\t慢速\t23 W")
    structured = "Z1 · 慢速 · 功率: 76 W"
    assert reading_conflicts.conflicts([row, structured], [row, structured]) == {row, structured}
    assert not reading_conflicts.conflicts([row, "Z1 功率: 76 W"], [row])


async def test_batch_boundaries_do_not_hide_other_rows_in_the_same_fragment():
    data = "\n".join(["设备,档位,功率", "Z1,慢速,23 W", *["Z1,快速,50 W"] * 34, "Z1,慢速,76 W"])
    source, = knowledge_files.iter_fragments("small.csv", data.encode())
    part = knowledge_understand.extract(source)
    part.update(safety="allowed")
    generate = AsyncMock(side_effect=supported)
    await knowledge_worker._verify(part, source, "", generate, "a" * 64, None)
    assert generate.await_count > 1
    assert [proof["decision"] for proof in part["proofs"]] == ["conflict", *(["supported"] * 34), "conflict"]
    assert part["pending"] == [part["candidates"][0], part["candidates"][-1]]


@pytest.mark.parametrize("left,right", [("23 W", "76 W"), ("≤12 W", "≥30 W")])
async def test_repeated_header_batches_are_rechecked_across_the_complete_original_on_both_paths(left, right):
    rows = [f"Z1,慢速,{left}", *(f"Z{i},慢速,70 W" for i in range(2, 420)), f"Z1,慢速,{right}"]
    data = "\n".join(["设备,档位,功率", *rows]).encode()
    parts, proposals = [], []
    original = "a" * 64
    for source in knowledge_files.iter_fragments("lab.csv", data):
        part = knowledge_understand.extract(source)
        part.update(safety="allowed", url="https://example.invalid/lab.csv", sha256=original)
        await knowledge_worker._verify(part, source, "", AsyncMock(side_effect=supported), original, None)
        assert len(part["automatic"]) == len(part["candidates"])
        proposals.extend((part, text, {"id": text}, "", "") for text in part["candidates"])
        parts.append(part)
    assert len(parts) >= 2
    first, last = parts[0], parts[-1]
    disputed = {first["candidates"][0], last["candidates"][-1]}
    verified = {text for _, text, *_ in proposals}
    assert reviews._conflicting({"fragments": parts}, proposals, verified, []) == disputed
    knowledge_worker._defer_conflicts(parts, [])
    assert {text for part in parts for text in part["pending"]} == disputed
    assert sum(len(evidence_projection.approved(part, original)) for part in parts) == len(rows) - 2


@pytest.mark.parametrize("header,left,right", [
    ("型号\t模式\t风扇状态", "K2\t高速\t开启", "K2\t高速\t关闭"),
    ("设备\t工况\t热插拔", "K2\t高速\t支持", "K2\t高速\t不支持"),
    ("设备\t工况\t兼容性", "K2\t高速\t兼容", "K2\t高速\t不兼容"),
    ("型号\t模式\t指标\t结果", "K2\t高速\t照明\t是", "K2\t高速\t照明\t否"),
    ("设备\t工况\t状态\t功率", "K2\t高速\tenabled\t23 W", "K2\t高速\tOFF\t23 W"),
    ("A1=设备\tC1=工况\tD1=状态", "A4=K2\tC4=高速\tD4=启用", "A31=K2\tC31=高速\tD31=禁用"),
])
def test_mutually_exclusive_table_states_across_fragments_and_omitted_positions(header, left, right):
    rows = [f"{header}\n{row}" for row in [left, right]]
    assert evidence_review.conflicts(rows, rows) == set(rows)
    assert evidence_review.conflicts(rows, rows[:1]) == {rows[0]}
    assert reading_conflicts.conflicts(rows, rows) == set(rows)


@pytest.mark.parametrize("second", [
    "11\tK1\t高速\t开启\t风扇\t关闭", "12\tK2\t高速\t开启\t风扇\t关闭",
    "12\tK1\t低速\t开启\t风扇\t关闭", "12\tK1\t高速\t关闭\t风扇\t关闭",
    "12\tK1\t高速\t开启\t照明\t关闭", "12\tK1\t高速\t开启\t风扇\t已开启",
    "12\tK1\t高速\t开启\t风扇\t支持", "12\tK1\t高速\t开启\t风扇\t不明确",
])
def test_different_status_scope_or_compatible_state_is_not_a_contradiction(second):
    header = "记录编号\t型号\t模式\t适用条件\t指标\t状态"
    rows = [f"{header}\n{row}" for row in ["12\tK1\t高速\t开启\t风扇\t开启", second]]
    assert not evidence_review.conflicts(rows, rows)


@pytest.mark.parametrize("left,right,conflict", [
    ("≤12", "≥30", True), ("≤12", "≥12", False), ("<12", "≥12", True),
    ("<= 12", "> 12", True), ("不超过 12", "不低于 12", False), ("低于 12", "至少 12", True),
    ("≤12", "=12", False), ("≤12", "=13", True), (">12", "12", True), ("≤12", "10", False),
    (">=12", "≥30", False), ("大于 12", "小于 30", False), ("≥-1.25", "<-1.25", True),
])
def test_table_bounds_intersect_only_at_inclusive_endpoints(left, right, conflict):
    header = "设备\t模式\t功率(W)"
    rows = [_table(f"X1\t低速\t{value}", heading=header) for value in (left, right)]
    expected = set(rows) if conflict else set()
    assert evidence_review.conflicts(rows, rows) == expected
    assert evidence_review.conflicts(rows, rows[:1]) == (set(rows[:1]) if conflict else set())
    assert reading_conflicts.conflicts(rows, rows) == expected


@pytest.mark.parametrize("different", ["X2\t低速\t≥30 W", "X1\t高速\t≥30 W", "X1\t低速\t≥30 mW"])
def test_table_range_veto_keeps_model_condition_and_unit(different):
    rows = [_table("X1\t低速\t≤12 W"), _table(different)]
    assert not evidence_review.conflicts(rows, rows)


@pytest.mark.parametrize("website", [False, True])
@pytest.mark.parametrize("field,left,right", [
    ("风扇状态", "开启", "关闭"), ("远程管理", "支持", "不支持"),
    ("功率(W)", "≤12", "≥30"), ("压力", "低于 12 kPa", "至少 12 kPa"),
])
async def test_table_veto_survives_two_batches_and_resuming_both_sources(monkeypatch, website, field, left, right):
    rows = [f"型号,模式,{field}", f"K1,标准,{left}", *(f"K{i},高速,{right}" for i in range(1, 32)),
            f"K1,标准,{right}"]
    source, = knowledge_files.iter_fragments("states.csv", "\n".join(rows).encode())
    part = knowledge_understand.extract(source)
    part.update(safety="allowed", summary="按型号列示结果")
    original = "a" * 64
    calls, saved = [], []

    async def generate(request):
        batch = json.loads(request.keywords["prompt"].splitlines()[-1])["原序号"]
        calls.append(batch)
        if len(calls) == 2:
            raise _Pause
        return supported(request)

    generate.context = 65536
    if website:
        part.update(url="https://example.invalid/states.csv", name="states.csv", sha256="c" * 64)
        draft = official_draft(monkeypatch, part, source, original)
        with pytest.raises(_Pause):
            await official._review(None, {}, "", generate, draft, lambda: saved.append(official._checkpoint(draft)))
        resumed = official._restore(saved[-1])
        await official._review(None, {}, "", generate, resumed, lambda: None)
        part, = resumed["fragments"]
        assert set(resumed["_proofs"]) == {str(i) for i in range(1, 32)}
    else:
        async def save(value):
            saved.append(json.dumps(value))

        with pytest.raises(_Pause):
            await knowledge_worker._verify(part, source, "", generate, original, save)
        part = json.loads(saved[-1])
        await knowledge_worker._verify(part, source, "", generate, original, save)
    assert calls == [list(range(32)), [32], [32]]
    assert set(evidence_projection.approved(part, original)) == set(range(1, 32))
    assert [p["decision"] for p in part["proofs"]] == ["conflict", *(["supported"] * 31), "conflict"]


@pytest.mark.parametrize("columns,second", [
    ("输入(tokens) | 生成(tokens)", "512 | 128"),
    ("输入(tokens) | 生成(tokens)", "2048 | 256"),
    ("提示词长度（词元） | 上下文长度（词元）", "2048 | 256"),
    ("输入令牌数 | 输出长度", "512 | 128"),
    ("PP(tokens) | TG(tokens)", "2048 | 256"),
    ("pp | ctx [tokens]", "2048 | 256"),
    ("input_tokens | context_length", "512 | 128"),
])
@pytest.mark.parametrize("unit_in_header", [False, True])
async def test_token_loads_qualify_the_rate_but_only_matching_loads_conflict(columns, second, unit_in_header):
    rate, suffix = ("总吞吐量(tokens/s)", "") if unit_in_header else ("总吞吐量", " tokens/s")
    text = (f"设备 | {columns} | {rate}\n--- | --- | --- | ---\n"
            f"B601 | 2048 | 128 | 23{suffix}\nB601 | {second} | 27{suffix}")
    fragment, = knowledge_files.iter_fragments("bench.md", text.encode())
    part = knowledge_understand.extract(fragment)
    part["safety"] = "allowed"
    await knowledge_worker._verify(part, fragment, "", AsyncMock(side_effect=supported), "a" * 64, None)
    assert [p["decision"] for p in part["proofs"]] == ["supported", "supported"]
    first, other = part["candidates"]
    duplicate = first.replace("23", "31")
    rows = [first, other, duplicate]
    assert evidence_review.conflicts(rows, rows) == {first, duplicate}
    assert reading_conflicts.conflicts(rows, rows) == {first, duplicate}


@pytest.mark.parametrize("label", [
    "PP(tokens/s)", "TG(tokens/s)", "生成速度(tokens/s)", "输出吞吐量(tokens/s)", "输入(W)", "输出(V)",
])
def test_rate_or_electrical_output_is_still_a_measurement(label):
    rows = [f"设备\t{label}\nB601\t{value}" for value in (23, 27)]
    assert evidence_review.conflicts(rows, rows) == set(rows)


@pytest.mark.parametrize("heading,row", [
    ("设备\tPP\t单位", "B601\t{}\ttokens/s"),
    ("设备\t单位\tTG", "B601\ttokens/s\t{}"),
    ("设备\tTG", "B601\t{} tokens/s"),
])
def test_rate_units_in_the_row_also_keep_abbreviated_rates_as_measurements(heading, row):
    rows = [heading + "\n" + row.format(value) for value in (23, 27)]
    assert evidence_review.conflicts(rows, rows) == set(rows)
