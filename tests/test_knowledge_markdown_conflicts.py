"""An affirmative reviewer cannot resolve conflicting measurements in a Markdown table."""

import pytest

from tests.pipeline_responses import staged
from tests.fixtures.manual_search import _search
from vastarmorai_mcp_materials import database, evidence_projection
from vastarmorai_service_manager.materials_sync import evidence_review, knowledge_understand, knowledge_worker


async def _interpret(text, name="readings.md"):
    @staged
    async def generate(request):
        return {**knowledge_understand.extract(request.keywords["fragment"]), "summary": "设备测量结果"}

    item = dict(name=name, data=text.encode(), related={})
    result = await knowledge_worker.interpret(item, None, {}, dict(text="m", visual="v"), generate,
                                              lambda _: None, lambda: False)
    return dict(result, name=name, dataset="设备")


@pytest.mark.parametrize("name,text", [
    ("readings.csv", "设备,功耗(W)\nB802,30\nB802,75"),
    ("readings.md", "设备 | 功耗(W)\n--- | ---\nB802 | 30\nB802 | 75"),
    ("readings.md", "| 设备 | 功耗 |\n| :--- | ---: |\n| B802 | 30 W |\n| B802 | 75 W |"),
    ("readings.markdown", "设备 | 功耗(W)\n--- | ---\nB802 | ≤30\nB802 | ≥75"),
    ("readings.md", "| 设备 | 风扇状态 |\n| --- | --- |\n| B802 | 开启 |\n| B802 | 关闭 |"),
    ("readings.md", "设备 | 数值 | 单位\n--- | --- | ---\nB802 | 30 | W\nB802 | 75 | W"),
    ("readings.md", "设备 | 状态\n--- | ---\nB802 | 支持\nB802 | 暂不支持"),
    ("readings.md", "设备 | 状态 | 功耗\n--- | --- | ---\nB802 | 支持 | 30 W\nB802 | 暂不支持 | 30 W"),
    ("readings.md", "设备 | 8060S × 1 | B701 × 2\n--- | --- | ---\nB802 | 开启 | 支持\nB802 | 关闭 | 支持"),
])
async def test_markdown_and_csv_veto_each_conflicting_occurrence(name, text):
    item = await _interpret(text, name)
    part, = item["fragments"]
    assert [proof["decision"] for proof in part["proofs"]] == ["conflict", "conflict"]
    assert part["pending"] == part["candidates"] and not part["facts"]
    assert not evidence_projection.approved(part, item["skipLayout"])
    assert not _search({"source": item}, "B802")


async def test_markdown_preserves_only_independent_rows_with_their_original_indices():
    head = "| 设备 | 模式 | 功耗(W) |\n| --- | --- | ---: |"
    rows = ["| B802 | ECO | 30 |", "| B802 | BOOST | 76 |", "| B803 | ECO | 29 |", "| B802 | ECO | 75 |"]
    item = await _interpret("\n".join([head, *rows]))
    part, = item["fragments"]
    assert part["candidates"] == [head + "\n" + row for row in rows]
    assert part["rows"] == [3, 4, 5, 6]
    assert [p["decision"] for p in part["proofs"]] == ["conflict", "supported", "supported", "conflict"]
    view, = database.serving_pair(item)["fragments"]
    assert view["facts"] == part["candidates"][1:3]
    assert [(r["index"], r["row"]) for r in view["factRefs"]] == [(1, 4), (2, 5)]
    assert not _search({"source": item}, "B802 ECO 模式功耗")
    assert "76" in _search({"source": item}, "B802 BOOST 模式功耗")


@pytest.mark.parametrize("heading,left,right", [
    ("设备 | 卡数 | 吞吐量", "B802 | 1 | 30", "B802 | 2 | 75"),
    ("GPU | 设备 | 显存", "8060S | A | 64 GiB", "8070S | A | 32 GiB"),
    ("设备 | 条件 | 功耗", "B802 | 5 ℃ | 30 W", "B802 | 9 ℃ | 75 W"),
    ("设备 | 模式 | 读数 | 单位", "B802 | 1 | 30 | W", "B802 | 2 | 75 | W"),
    ("设备 | 状态 | 风扇", "B802 | 开启 | 支持", "B803 | 关闭 | 不支持"),
    ("设备 | 功耗 | 风扇", "B802 | 30 W | 支持", "B802 | 30.0 W | 已支持"),
    ("设备 | 功耗", "B802 | ≤30 W", "B802 | ≥75 mW"),
    ("模型 | B802 × 1 | B802 × 2", "M1 | 支持 | 不支持", "M2 | 不支持 | 支持"),
])
def test_markdown_table_scope_keeps_labels_units_and_columns(heading, left, right):
    rule = " | ".join(["---"] * len(heading.split("|")))
    rows = ["\n".join((heading, rule, data)) for data in (left, right)]
    assert not evidence_review.conflicts(rows, rows)


def test_whole_markdown_fragments_can_supply_counterevidence_to_another_fragment():
    heading = "| 设备 | 功耗(W) |\n| --- | --- |\n"
    proposal = heading + "| B802 | 30 |"
    skipped = "数据\n\n" + heading + "| B803 | 30 |\n| B802 | 75 |"
    assert evidence_review.conflicts([proposal, skipped], [proposal]) == {proposal}
    assert not evidence_review.conflicts([proposal, "~~~\n" + skipped + "\n~~~"], [proposal])


def test_distinct_headings_do_not_turn_into_a_single_unnamed_amount():
    rows = ["设备 | 功耗\n--- | ---\nB802 | 30 W", "设备 | 最大功耗\n--- | ---\nB802 | 75 W"]
    assert not evidence_review.conflicts(rows, rows)


def test_unit_changes_and_mixed_readings_retain_their_vetoes():
    proposal = "设备 | 模式 | 功耗\n--- | --- | ---\nB802 | ECO | 30 W"
    for other in (proposal.replace("30 W", "30 kW"), "B802 · ECO · 功耗: 75 W"):
        assert evidence_review.conflicts([proposal, other], [proposal]) == {proposal}
