"""Native table rows may suppress a disputed fact. They never grant a new one."""

import json

import pytest

from tests.evidence_fixtures import accepted
from tests.fixtures.manual_preview import _library, _search
from tests.fixtures.manual_search import CONFIG, _entry
from tests.fixtures.manual_store import _ID, _OTHER, _Publisher, _publish, _request, repo
from tests.fixtures.manual_tables import _fragments
from tests.fixtures.manual_review import _apply, _copy
from vastarmorai_mcp_materials import database, knowledge, knowledge_conflicts, knowledge_previews
from vastarmorai_mcp_materials.config import load_server_config
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, create_mcp
from vastarmorai_service_manager.materials_sync import catalog, knowledge_store, review_manual


def _views(items):
    return {key: database.serving_pair(value) for key, value in items.items()}


def _table(fact, *, row=2, dataset="本机"):
    return _entry([fact], visual=False, rows=[row], dataset=dataset)


@pytest.mark.parametrize("fact,text", [
    ("型号\t起算点\t质保月数\nQ-72\t出厂日起\t9", "Q-72 自出厂日起质保 15 个月。"),
    ("型号\t起算点\t质保月数\nQ-72\t出厂日起\t9", "Q-72自出厂日起质保15个月。"),
    ("型号\t起算日\t服务年数\n竹影8\t激活日起\t4", "竹影8从激活日起 服务 3 年。"),
    ("机型\t起算点\t维护天数\n竹影8\t交付日起\t30", "竹影8 自 交付日起维护 35 天"),
    ("设备型号\t档位\t转速\nH88\t高\t1200 rpm", "H88 高 转速 1420 rpm"),
    ("型号\t档位\t压强(kPa)\nT9\t标准\t70", "T9 · 标准 · 压强: 72 kPa"),
    ("起算日\t维护年数\t产品型号\n交付日起\t4\tA101", "A101 从交付日起维护 1 年"),
    ("型号\t服务天数\t起算时间\nB675\t11\t启用日起", "B675 自启用日起服务 5 天"),
    ("型号\t模式\t功率（W）\nC-01\tECO\t+106.00", "C-01 · ECO · 功率: 107 W"),
    ("温度\t机型\n−20 ℃\tN20", "N20 温度为 20 °C"),
    ("A1=型号\tC1=档位\tF1=功率\nA3=J9\tC3=速冷\tF3=30.25 W", "J9 速冷 功率 35 W"),
    ("| 型号 | 档位 | 频率 (Hz) |\n| --- | --- | --- |\n| L11 | 标准 | 72 |", "L11 · 标准 · 频率: 78 Hz"),
])
def test_only_matching_facts_are_withheld_until_a_disputed_row_is_removed(fact, text):
    sibling = "同系列外壳通过防尘测试。"
    rows = _library(_entry([text, sibling], visual=False), _table(fact, row=3), _entry([text], visual=False))
    first, other, last = rows
    for items in (rows, dict(reversed(rows.items()))):
        view = _views(items)
        assert knowledge_conflicts.disputes(view) == {
            (first, 0): {text}, (other, 0): {fact}, (last, 0): {text},
        }
        assert knowledge._conflicts(view) == {("本机", fact), ("本机", text)}
    assert not knowledge._conflicts(_views({first: rows[first], last: rows[last]}))
    assert not knowledge._conflicts(_views({other: rows[other]}))


@pytest.mark.parametrize("metric,unit", [
    ("功率", "W"), ("转速", "rpm"), ("电压", "V"), ("电流", "A"),
    ("压力", "kPa"), ("帧率", "FPS"), ("流量", "mL/s"),
])
def test_queries_and_previously_issued_previews_recheck_the_same_conflict(metric, unit):
    text = f"风铃37 · 增强 · {metric}: 162 {unit}"
    fact = f"型号\t档位\t{metric}({unit})\n风铃37\t增强\t135"
    query = f"风铃37 增强 {metric}"
    entries = _library(_entry([text], approved=[text]), _table(fact))
    owner, other = entries
    subset = {owner: entries[owner]}
    answer, candidates = _search(subset, query)
    assert answer["results"] and candidates
    for _ in range(2):
        filtered, frames = _search(entries, query)
        assert not filtered["results"] and not frames
        assert all(knowledge_previews.resolve(entries, candidate) is None for candidate in candidates)
        assert _search(subset, query) == (answer, candidates)
    assert _search({other: entries[other]}, query)[0]["results"]


@pytest.mark.parametrize("metric,unit,other", [
    ("功率", "W", "瓦"), ("功率", "瓦", "W"),
    ("扭矩", "N · m", "N · m"), ("扭矩", "N·m", "N · m"), ("扭矩", "N · m", "N·m"),
    ("扭矩", "N*m", "N * m"), ("流量", "mL / s", "mL/s"),
])
@pytest.mark.parametrize("placement", ["title", "value", "both"])
def test_compound_unit_rechecks_both_previews_on_conflict_and_withdrawal(metric, unit, other, placement):
    reading = f"风铃37 · 增强 · {metric}: 5 {unit}"
    title = metric if placement == "value" else f"{metric}({other})"
    value = {"title": "6", "value": "6 " + other, "both": "6 " + unit}[placement]
    row = f"型号\t档位\t{title}\n风铃37\t增强\t{value}"
    entries = _library(_entry([reading], approved=[reading]), _table(row))
    query = f"风铃37 增强 {metric}"
    for owner in entries:
        surviving = {owner: entries[owner]}
        answer, candidates = _search(surviving, query)
        assert answer["results"] and candidates
        combined, previews = _search(entries, query)
        assert not combined["results"] and not previews
        assert all(knowledge_previews.resolve(entries, candidate) is None for candidate in candidates)
        assert _search(surviving, query) == (answer, candidates)


@pytest.mark.parametrize("row", [
    "设备\t档位\t扭矩(N · m)\n风铃37 · 日间\t增强\t6",
    "设备\t档位\t扭矩(N · m)\n风铃37\t日间 · 增强\t6",
    "设备\t档位\t增强 · 扭矩(N · m)\n风铃37\t日间\t6",
])
def test_compound_unit_does_not_allow_more_label_slots(row):
    text = "风铃37 日间 增强 扭矩 5 N · m"
    assert not knowledge._conflicts(_views(_library(_entry([text]), _table(row))))


@pytest.mark.parametrize("unit", ["V", "rpm", "kPa", "mL/s", "N · m"])
@pytest.mark.parametrize("difference", ["scale", "case", "condition", "subject", "metric", "uncertain", "same"])
def test_table_unit_does_not_infer_scale_case_or_missing_context(unit, difference):
    table = f"型号\t模式\t测量值({unit})\nN8\t静音\t135"
    field = dict(subject="N8", condition="静音", metric="测量值", number="171", unit=unit)
    if difference in ("condition", "subject", "metric"):
        field[difference] += "X"
    elif difference == "uncertain":
        table = table.replace("135", "约135")
    elif difference == "same":
        field["number"] = "135.00"
    else:
        field["unit"] = unit.swapcase() if difference == "case" else "m" + unit
    reading = "{subject} · {condition} · {metric}: {number} {unit}".format(**field)
    assert not knowledge_conflicts.disputes(_views(_library(_entry([reading]), _table(table))))


@pytest.mark.parametrize("metric,first,head,value", [
    ("转速", "松林81 · 日间 · 转速: 1630 rpm", ("型号", "档位", "转速(rpm)"), ("松林81", "日间", "1370")),
    ("转速", "H88 · 高 · 转速: 1630 rpm", ("型号", "工况", "转速(rpm)"), ("H88", "高", "1370")),
    ("功率", "ZX9 · 增强 · 功率: 159 W", ("型号", "工况", "功率(瓦)"), ("ZX9", "增强", "135")),
    ("功率", "ZX9 · 增强 · 功率: 159 W", ("型号", "工况", "功率(W)"), ("ZX9", "增强", "135瓦")),
    ("功率", "ZX9 · 增强 · 功率: 5 W", ("型号", "工况", "功率(W)"), ("ZX9", "增强", "6")),
    ("扭矩", "风铃37 · 增强 · 扭矩: 5 N · m", ("型号", "档位", "扭矩(N · m)"), ("风铃37", "增强", "6")),
    ("扭矩", "风铃37 · 增强 · 扭矩: 5 N · m", ("型号", "档位", "扭矩"), ("风铃37", "增强", "6 N · m")),
    ("扭矩", "风铃37 · 增强 · 扭矩: 5 N · m", ("型号", "档位", "扭矩(N·m)"), ("风铃37", "增强", "6")),
    ("扭矩", "风铃37 · 增强 · 扭矩: 5 N*m", ("型号", "档位", "扭矩"), ("风铃37", "增强", "6 N * m")),
    ("流量", "风铃37 · 增强 · 流量: 5 mL/s", ("型号", "档位", "流量(mL / s)"), ("风铃37", "增强", "6")),
    ("保修", "H-419自发货日起保修18个月。", ("型号", "起算点", "保修月数"), ("H-419", "发货日起", "36")),
])
async def test_two_readers_recheck_active_source_and_restore_the_surviving_claim(repo, metric, first, head, value):
    raw = _request(repo, data=first.encode())
    raw.update(_entry([first], dataset=raw["dataset"], visual=False, approved=[first]),
               name="说明.txt", related={})
    _publish(repo, raw)
    readers = [create_mcp(load_server_config(CONFIG, database=repo.path)) for _ in range(2)]
    query = f"{value[0]} {value[1]} {metric}"

    async def check(expected):
        for reader, index in readers:
            index.refresh_if_changed()
            answer = await reader.call_tool(KNOWLEDGE_TOOL, {"query": query})
            assert not answer.isError and json.loads(answer.content[0].text) == answer.structuredContent
            assert answer.structuredContent["materialsVersion"] == repo.head().active
            assert [item["content"] for item in answer.structuredContent["results"]] == expected
            if head[1] == "工况":
                for mode in (value[1], "静音"):
                    postfix = f"{value[0]} {metric}（{mode}档）"
                    answer = await reader.call_tool(KNOWLEDGE_TOOL, {"query": postfix})
                    wanted = expected if mode == value[1] else []
                    assert [item["content"] for item in answer.structuredContent["results"]] == wanted

    await check([first])
    rows = [head, value]
    other = _request(repo, identifier=_OTHER, data="\n".join(",".join(row) for row in rows).encode())
    other.update(name="补充.csv", fragments=_fragments("csv", rows), related={})
    _publish(repo, accepted(other))
    await check([])
    knowledge_store.withdraw(repo, _Publisher(repo), _OTHER, repo.head().revision, lambda: False)
    await check([first])


@pytest.mark.parametrize("table", [
    "型号\t功率(W)\nH8\t90千瓦", "型号\t功率(w)\nH8\t90瓦",
    "型号\t功率(W)\nH8\t70.0", "型号\t功率(W)\nh8\t90", "型号\t功率(W)\nH7\t90",
    "型号\t峰值功率(W)\nH8\t90", "型号\t功率(mW)\nH8\t90", "型号\t功率(W)\nH8\t90 mW",
    "型号\t功率\nH8\t90", "型号\t功率(W)\nH8\t约 90", "型号\t功率(W)\nH8\t≤90",
    "型号\t功率(W)\nH8\t不超过90", "型号\t功率(W)\nH8\t90–99", "型号\t档位\t功率(W)\nH8\t静音\t90",
    "型号\t档位\t功率(W)\nH8\t\t90", "型号\t其他\t功率(W)\nH8\tA\t90", "型号\t功率(W)\nH8\t90\t",
    "型号\t功率(W)\t功率(W)\nH8\t90\t91", "A1=型号\tC1=功率(W)\nA2=H8\tB2=90",
    "A1=型号\tC1=功率(W)\nA2=H8\tC3=90", "编号\t功率(W)\nH8\t90", "型号\t功率(W)\nH8\t90\nH2\t91",
])
def test_do_not_conflate_identifiers_conditions_units_bounds_or_unaligned_cells(table):
    assert not knowledge._conflicts(_views(_library(_entry(["H8 · — · 功率: 70 W"]), _table(table))))


def test_only_a_bound_original_in_the_same_dataset_can_supply_the_table_labels():
    row = "型号\t起算点\t维护月数\nK9\t签收日起\t23"
    text = "K9 自签收日起维护 24 个月"
    for other in (_table(row, row=0), _table(row, dataset="别处"), _entry([row], literalCount=0, rows=[2])):
        assert not knowledge._conflicts(_views(_library(_entry([text]), other)))
    for different in ("自交货日起", "自签收日起至少", "自签收之日起"):
        assert not knowledge._conflicts(_views(_library(_entry([text.replace("自签收日起", different)]), _table(row))))


def test_missing_spaces_do_not_resolve_ambiguous_column_boundaries():
    heading = "设备\t起算点\t维护月数\n"
    first = heading + "一号\t订单签收日起\t13"
    second = heading + "一号订单\t签收日起\t14"
    ambiguous = "一号订单签收日起维护15个月"
    explicit = "一号订单 签收日起维护15个月"
    items = _library(_table(first), _entry([ambiguous]), _table(second))
    for view in (_views(items), _views(dict(reversed(items.items())))):
        assert not knowledge._conflicts(view)
    items = _library(_table(first), _entry([explicit]), _table(second))
    assert knowledge._conflicts(_views(items)) == {("本机", fact) for fact in (second, explicit)}


@pytest.mark.parametrize("table", [False, True])
def test_space_separated_claim_only_binds_to_one_eligible_reading(table):
    def row(subject, mode, number):
        if table:
            return _table(f"设备\t档位\t功率(W)\n{subject}\t{mode}\t{number}")
        return _entry([f"{subject} · {mode} · 功率: {number} W"])

    first = row("一号", "晨间 低速", 13)
    second = row("一号 晨间", "低速", 14)
    legacy = _entry(["一号 晨间 低速 功率 15 W"])
    for own in (first, second):
        assert len(knowledge._conflicts(_views(_library(own, legacy)))) == 2
    for entries in ((first, second, legacy), (legacy, second, first)):
        assert not knowledge._conflicts(_views(_library(*entries)))
    # An explicit contradiction with identical boundaries is still a conflict.
    conflict = row("一号", "晨间 低速", 18)
    expected = knowledge._conflicts(_views(_library(first, conflict)))
    assert len(expected) == 2
    assert knowledge._conflicts(_views(_library(first, second, legacy, conflict))) == expected


def test_spaces_within_duration_cells_do_not_choose_between_competing_boundaries():
    heading = "设备\t起算点\t维护月数\n"
    first = heading + "一号\t订单 签收日起\t13"
    second = heading + "一号 订单\t签收日起\t14"
    prose = "一号 订单 签收日起 维护 15 个月"
    for row in (first, second):
        pair = _library(_table(row), _entry([prose]))
        assert knowledge._conflicts(_views(pair)) == {("本机", row), ("本机", prose)}
    for text, match in ((prose, None), ("一号订单 签收日起 维护 15 个月", first),
                        ("一号 订单签收日起 维护 15 个月", second)):
        items = _library(_table(first), _entry([text]), _table(second))
        expected = {("本机", match), ("本机", text)} if match else set()
        for view in (_views(items), _views(dict(reversed(items.items())))):
            assert knowledge._conflicts(view) == expected


def test_terminal_unit_alias_requires_positive_source_support():
    first = "产品标题\t品类\n样品\t标定"
    second = "设备\t条件\t电流(A)\n天目66\t低速\t5"
    other = "天目66 低速 电流 8 A"
    raw = "天目66 低速 电流 9 A"
    # The extra grammar exists only to corroborate an explicit labelled measurement.
    assert not knowledge._conflicts(_views(_library(_entry([raw, other]), _table(first))))
    view = _views(_library(_entry([raw, other]), _table(first), _table(second)))
    assert knowledge._conflicts(view) == {("本机", fact) for fact in (second, raw, other)}


def test_equivalent_phrasings_of_a_disputed_duration_are_all_withheld():
    row = "型号\t起算点\t维护月数\nK9\t签收日起\t23"
    prose = ["K9 自签收日起维护 24 个月", "K9从签收日起维护23个月。", "K9 自 签收日起 维护 23 个月"]
    items = _library(_entry(prose), _table(row))
    assert knowledge._conflicts(_views(items)) == {("本机", fact) for fact in [row, *prose]}


def test_a_pending_interpretation_cannot_override_a_published_native_row(repo):
    rows = [("型号", "模式", "频率(Hz)"), ("S22", "高刷", "142")]
    original = "\n".join(",".join(row) for row in rows).encode()
    tab = dict(_request(repo, identifier=_OTHER, data=original), name="报告.csv", related={},
               fragments=_fragments("csv", rows))
    proposed = _copy(repo, ["S22 · 高刷 · 频率: 135 Hz"])
    _publish(repo, accepted(tab), proposed)
    before = repo.head()
    for document in (None, _ID):
        row, = review_manual.rows(repo, document=document)
        assert row["status"] == "blocked" and row["choices"] == []
        with pytest.raises(catalog.StaleRevision):
            _apply(repo, {row["itemId"]: "accept"})
        assert repo.head() == before


@pytest.mark.parametrize("left,right", [
    ("N · m", "n·m"), ("N · m", "mN·m"), ("N · m", "N*m"),
    ("瓦", "w"), ("瓦", "千瓦"), ("千瓦", "kw"), ("秒", "ms"), ("瓦·秒", "W·s"), ("安", "a"),
    ("X · Y", "X·Y"), ("N · m 说明", "N·m 说明"),
])
def test_unit_spacing_never_converts_case_scale_operator_or_unknown_units(left, right):
    readings = [f"风铃37 · 增强 · 测量值: 5 {left}", f"风铃37 · 增强 · 测量值: 6 {right}"]
    assert not knowledge._conflicts(_views(_library(_entry(readings))))


@pytest.mark.parametrize("name,symbol", [
    ("瓦", "W"), ("千瓦", "kW"), ("伏", "V"), ("安", "A"), ("秒", "s"), ("毫秒", "ms"),
])
def test_unit_aliases_bind_disputed_readings_and_only_same_frame_abbreviations(name, symbol):
    full = f"青松42 · 常规 · 测量值: 135 {symbol}"
    short = f"青松42 · — · 测量值: 135 {name}"
    other = f"青松42 · 常规 · 测量值: 159 {name}"
    facts = [full, short, f"青松42 测量值: 135 {name}"]
    image = _entry(facts, approved=facts, automatic=facts)
    rows = _views(_library(image, _entry([other]), _entry([short], approved=[short], automatic=[short])))
    first, second, _ = rows
    assert knowledge_conflicts.disputes(rows) == {(first, 0): set(facts), (second, 0): {other}}
    assert not knowledge_conflicts.disputes(_views(_library(image, _entry([other.replace("159", "135.0")]))))


@pytest.mark.parametrize("other", ["风铃37 · 增强 · 功率积分: 6 W·s", "风铃37 增强 功率积分为 6 W·s"])
def test_compound_unit_spacing_keeps_assignments_and_frame_aliases_bound(other):
    facts = ["风铃37 · 增强 · 功率积分: 5 W · s", "风铃37 · — · 功率积分: 5 W·s", "风铃37 功率积分: 5 W·s"]
    view = _views(_library(_entry(facts, approved=facts, automatic=facts), _entry([other], visual=False)))
    a, b = view
    assert knowledge_conflicts.disputes(view) == {(a, 0): set(facts), (b, 0): {other}}


@pytest.mark.parametrize("unit", ["W·s", "W · s", "m/s", "m / s"])
def test_reverse_units(repo, unit):
    from vastarmorai_mcp_materials import preview_candidates

    title = "流速" if "/" in unit else "功率积分"
    items = []
    for name, u in zip("甲乙丙", (unit.replace(" ", ""), unit[0], "k" + unit)):
        row = f"型号\t{title}\n{name}\t5 {u}"
        fact = f"{name}牌 · — · {title}: 5 {u}"
        for text, entry in [(row, _table(row)), (fact, _entry([fact], visual=False))]:
            item = _request(repo, identifier=f"{len(items) + 1:032x}", data=text.encode())
            item.update(entry, name=f"{len(items)}.txt", related={})
            items.append(item)
    _publish(repo, *items)
    for _ in range(2):
        _, index = create_mcp(load_server_config(CONFIG, database=repo.path))
        with preview_candidates.capture() as refs:
            rows = index.search_knowledge(f"{title}为5 {unit}的型号")["results"]
        assert len(rows) == 2 and all("甲" in row["content"] for row in rows)
        assert {r["owner"] for r in refs} == {i["id"] for i in items[:2]}


@pytest.mark.parametrize("label", ["输入功率", "输出功率", "待机功率"])
def test_shorter_column_cannot_take_over_after_conflict_or_withdrawal(repo, label):
    from vastarmorai_mcp_materials import preview_candidates

    def reading(identifier, title, value):
        line = f"37 · A · {title}: {value} W"
        item = _request(repo, identifier=identifier, data=line.encode())
        item.update(_entry([line], dataset=item["dataset"], visual=False, approved=[line]),
                    name=f"{title}-{identifier}.txt", related={})
        return item

    _publish(repo, reading(_ID, "功率", 123))
    readers = [create_mcp(load_server_config(CONFIG, database=repo.path))[1] for _ in range(2)]

    def check(expected):
        for index in readers:
            index.refresh_if_changed()
            for query in (f"{label}为123 W的型号", f"型号 37 A档 {label}为123瓦", f"型号 37 A档 {label}为155瓦",
                          f"{label} 123 W 的型号", f"型号 37 A档 {label} 123瓦", f"型号 37 A档 {label} 155瓦"):
                owners = expected if "123" in query else set()
                with preview_candidates.capture() as refs:
                    reply = index.search_knowledge(query)
                assert reply["materialsVersion"] == repo.head().active
                assert {r["owner"] for r in refs} == owners
                assert len(reply["results"]) == len(owners)
            with preview_candidates.capture() as refs:
                rows = index.search_knowledge("型号 37 A档 功率为123瓦")["results"]
            assert len(rows) == 1
            assert {r["owner"] for r in refs} == {_ID}

    check(set())
    _publish(repo, reading(_OTHER, label, 123))
    check({_OTHER})
    disputed = "3" * 32
    _publish(repo, reading(disputed, label, 135))
    check(set())
    for key, owners in [(disputed, {_OTHER}), (_OTHER, set())]:
        knowledge_store.withdraw(repo, _Publisher(repo), key, repo.head().revision, lambda: False)
        check(owners)
