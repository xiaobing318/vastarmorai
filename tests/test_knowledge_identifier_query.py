"""An approved model name and its trailing number are distinct row identifiers."""

import pytest

from tests.fixtures.manual_preview import _library, _search
from tests.fixtures.manual_search import _entry
from vastarmorai_mcp_materials import knowledge


def _table(identifier, watts, *, field="型号", mode="增强", note=""):
    row = f"{field}\t档位\t功率(W)\t备注\n{identifier}\t{mode}\t{watts}\t{note}"
    return _entry([row], visual=False, rows=[2])


def _results(items, query):
    reply, _ = _search(items, query)
    return {row["content"] for row in reply["results"]}


@pytest.mark.parametrize("query", [
    "风铃37 增强 功率", "型号 风铃37 增强 功率", "请问型号为风铃37在增强档的功率是多少？",
    "风铃３７的增强档功率", "查一下风铃37增强功率", "请告诉我风铃37的功率", "比较晨光37和风铃37的增强档功率",
])
def test_a_number_inside_a_model_name_is_never_a_second_identifier(query, monkeypatch):
    expected = {"型号 风铃37\t档位 增强\t功率(W) 135 W"}
    own = _table("风铃37", 135)
    assert _results(_library(own), query) == expected
    items = _library(own, _table("37", 156), _table("风铃371", 184), _table("风铃37a", 224),
                     _table("晨光37", 218), _table("风铃37", 98, mode="节能"))
    if "增强" not in query:
        expected.add("型号 风铃37\t档位 节能\t功率(W) 98 W")
    if "晨光37" in query:
        expected.add("型号 晨光37\t档位 增强\t功率(W) 218 W")
    monkeypatch.setattr(knowledge.knowledge_vectors, "score",
                        lambda *args: {(owner, 0): 1 for owner in items})
    assert _results(items, query) == expected
    assert _results(dict(reversed(items.items())), query) == expected


@pytest.mark.parametrize("query", [
    "风铃37 增强 功率", "型号风铃37 增强 功率", "晨光37 增强 功率", "北风铃37 增强 功率",
])
def test_numeric_id_cannot_stand_in_for_an_unknown_or_remark_only_model(query):
    items = _library(_table("37", 155), _table("风铃38", 120, note="风铃37"))
    assert not _results(items, query)


@pytest.mark.parametrize("query", [
    "红风铃37 功率", "风铃37Pro 增强 功率", "风铃37 静音 功率", "风铃37在强力档的功率",
    "风铃37 低增强 功率", "风铃37 增强款 功率", "风铃37 SLOW 功率",
])
def test_a_nearby_name_or_an_unlisted_mode_is_not_the_selected_operating_point(query):
    items = _library(_table("风铃37", 123), _table("37", 150))
    assert not _results(items, query)


def test_multiple_named_models_stay_on_the_requested_identifier_column():
    items = _library(_table("星河12", 116, field="产品型号"), _table("紫藤19", 39, field="产品型号"),
                     _table("紫藤19", 76, field="兼容型号"), _table("12", 905, field="订单编号"))
    assert _results(items, "产品型号 星河12、紫藤19 增强 功率") == {
        "产品型号 星河12\t档位 增强\t功率(W) 116 W", "产品型号 紫藤19\t档位 增强\t功率(W) 39 W",
    }
    assert not _results(items, "订单编号 星河12 增强 功率")


def test_only_the_matching_table_and_reading_survive_a_numeric_neighbour_and_a_note():
    matching = "青竹49 · 夜间 · 功率: 231 W"
    items = _library(_table("青竹49", 231, mode="夜间"), _table("青竹49A", 134, mode="夜间"),
                     _entry(["备注\t档位\t功率(W)\n青竹49\t夜间\t514"], visual=False, rows=[2]),
                     _entry([matching, "49 · 夜间 · 功率: 412 W", "青竹59 · 夜间 · 功率: 89 W"], visual=False))
    assert _results(items, "青竹49 夜间 功率") == {matching, "型号 青竹49\t档位 夜间\t功率(W) 231 W"}
    assert _results(items, "青竹49A 夜间 功率") == {"型号 青竹49A\t档位 夜间\t功率(W) 134 W"}


@pytest.mark.parametrize("field", ["工位", "设备", "设备型号"])
def test_device_and_station_names_are_bound_to_their_own_cells(field):
    items = _library(_table("青藤82", 398, field=field), _table("82", 177, field=field),
                     _table("青藤83", 611, field=field, note="青藤82"))
    assert _results(items, f"{field} 青藤82 增强 功率") == {f"{field} 青藤82\t档位 增强\t功率(W) 398 W"}


@pytest.mark.parametrize("field", ["型号", "工位", "设备"])
@pytest.mark.parametrize("mode", ["ECO", "节能"])
def test_subject_can_bind_to_the_identifying_column_only(monkeypatch, field, mode):
    entries = _library(_table("甲泵", 7, field=field, mode=mode),
                       _table("备用甲泵", 12, field=field, mode=mode, note="甲泵"),
                       _table("甲泵", 18, field=field, mode="标准"))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in entries})
    for subject, owners in [("甲泵", [1]), ("丙泵", []), ("甲泵工位", [1] if field == "工位" else [])]:
        answer, refs = _search(entries, f"{subject}在{mode}档的功率是多少？")
        assert [int(p["owner"]) for p in refs] == owners
        assert len(answer["results"]) == len(owners)


@pytest.mark.parametrize("title", ["工位", "机组", "测点", "产线"])
@pytest.mark.parametrize("prefix", ["", "请问"])
def test_station_field_is_not_an_alias_for_a_different_column(monkeypatch, title, prefix):
    fields = ["工位", "机组", "测点", "产线", "型号"]
    items = _library(*[_table("甲泵", n + 3, field=f, mode="节能") for n, f in enumerate(fields)])
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in items})
    answer, refs = _search(items, f"{prefix}甲泵{title}在节能档的功率是多少？")
    assert [int(p["owner"]) for p in refs] == [1 + fields.index(title)]
    assert len(answer["results"]) == 1


@pytest.mark.parametrize("metric, unit", [("功率", "W"), ("延迟", "ms")])
@pytest.mark.parametrize("form", ["{name} {metric}为9 {unit}", "{name}的{metric}为9 {unit}",
                                  "{name}在静音模式下{metric}为9 {unit}"])
@pytest.mark.parametrize("kind", ["plain", "structured", "table", "mixed"])
def test_plain_subject_survives_a_metric_or_the_absence_of_mode(monkeypatch, metric, unit, form, kind):
    def source(name, syntax):
        if syntax == "table":
            return _entry([f"设备\t工况\t{metric}({unit})\n{name}\t静音\t9"], visual=False, rows=[2])
        if syntax == "structured":
            field = f"{name} · 静音 · {metric}: 9 {unit}"
            return _entry([field], approved=[field])
        return _entry([f"{name} 静音 {metric}为9 {unit}"], visual=False)
    kinds = ["table", "plain", "structured"] if kind == "mixed" else [kind]
    entries = _library(*(source(n, t) for t in kinds for n in ("甲泵", "乙泵", "备用甲泵")))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in entries})
    for name in ("甲泵", "乙泵", "丙泵"):
        reply, refs = _search(entries, form.format(name=name, metric=metric, unit=unit), limit=10)
        assert len(reply["results"]) == len(refs) == (0 if name == "丙泵" else len(kinds))
        assert all(name in r["content"] and "备用" not in r["content"] for r in reply["results"])


@pytest.mark.parametrize("separator", ["、", " ", "，", "；", "。", "\n"])
@pytest.mark.parametrize("order", [True, False])
def test_two_assignments_in_one_fact_cannot_exchange_subjects(monkeypatch, separator, order):
    lines = ["甲泵 静音 功率为9 W", "乙泵 静音 功率为12 W"]
    text = separator.join(lines if order else reversed(lines))
    items = _library(_entry([text], visual=False))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in items})
    for name, watts in (("甲泵", 12), ("乙泵", 9)):
        answer, refs = _search(items, f"{name}在静音模式下功率为{watts} W")
        assert not answer["results"] and not refs


@pytest.mark.parametrize("device", ["甲泵", "R9700"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("other", ["乙泵 内存 16 GB", "乙泵 CPU 功率为 12 W", "乙泵 测试环境 功率为 12 W"])
def test_neighboring_context_cannot_extend_a_reading_or_move_its_preview(device, reverse, other):
    from vastarmorai_mcp_materials import knowledge_previews

    line = f"{device} 功率为 9 W"
    text = "\n".join([other, line] if reverse else [line, other])
    library = _library(_entry([text], visual=False))
    answer, refs = _search(library, f"{device} 功率为9 W")
    assert answer["results"] == [{"content": line}]
    ref, = refs
    assert knowledge_previews.resolve(library, ref) == {"text": line}


@pytest.mark.parametrize("model", ["135", "X135"])
@pytest.mark.parametrize("field", ["型号", "设备"])
def test_identifier_requires_positive_evidence_before_scoring(monkeypatch, model, field):
    from tests.fixtures.manual_search import _record

    items = _library(_reading("甲泵", "静音", 135), _entry(["甲泵 功率为 135 W"], visual=False),
                     _entry(["工况\t功率(W)\n静音\t135"], visual=False, rows=[2]), _entry(records=[_record()]))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in items})
    for measure in ("功率为135 W", "功率", "总吞吐量为143.1 tokens/s"):
        query = f"{field} {model} {measure}"
        answer, refs = _search(items, query)
        assert not answer["results"] and not refs, query
    matched = _library(_reading(model, "静音", 135))
    answer, refs = _search(matched, f"{field} {model} 功率为135 W")
    assert len(answer["results"]) == len(refs) == 1


@pytest.mark.parametrize("kind", ["text", "reading", "table"])
def test_a_known_gpu_cannot_supply_a_different_requested_identifier(monkeypatch, kind):
    sample = {"text": _entry(["R9700 静音 功率为135 W"], visual=False),
              "reading": _reading("R9700", "静音", 135), "table": _table("R9700", 135, mode="静音")}[kind]
    rows = _library(sample)
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in rows})
    for request in ("订单编号 135 R9700", "设备 135，R9700", "R9700 设备 135", "订单编号 R9700"):
        query = request + " 功率为135 W"
        answer, refs = _search(rows, query)
        assert not answer["results"] and not refs, query
    answer, refs = _search(rows, "型号 R9700 功率为135 W")
    assert len(answer["results"]) == len(refs) == 1


def test_plain_value_is_neither_a_model_identifier_nor_another_subject(monkeypatch):
    data = _library(_entry(["风38 增强 功率: 135 W"], visual=False),
                    _entry(["甲泵 功率为 9 W\n乙泵 功率为 9 W"], visual=False))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in data})
    answer, refs = _search(data, "型号 135 功率为 135 W")
    assert not answer["results"] and not refs
    answer, refs = _search(data, "甲泵 功率为 9 W")
    assert answer["results"] == [{"content": "甲泵 功率为 9 W"}]
    assert [int(p["owner"]) for p in refs] == [2]


@pytest.mark.parametrize("query", ["甲泵工位在静音模式下功率为9 W", "工位 甲泵 在静音模式下功率为9 W",
                                   "甲泵工位在静音模式下功率是多少"])
def test_explicit_station_keeps_standalone_readings_but_excludes_another_named_column(monkeypatch, query):
    rows = _library(_entry(["甲泵工位 静音 功率为9 W"], visual=False),
                    _entry(["甲泵机组 静音 功率为9 W"], visual=False), _table("甲泵", 9, field="工位", mode="静音"),
                    _table("甲泵", 9, field="机组", mode="静音"), _reading("甲泵", "静音", 9))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in rows})
    answer, refs = _search(rows, query)
    assert sorted(int(p["owner"]) for p in refs) == [1, 3, 5]
    assert len(answer["results"]) == 3


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("spec", ["静音档功率", "静音 功率", "静音模式下功率"])
def test_name_and_mode_do_not_depend_on_another_table(monkeypatch, structured, spec):
    def source(name, mode):
        if structured:
            return _reading(name, mode, 9)
        return _entry([f"{name} {mode} 功率为9 W"], visual=False)

    items = [source("甲泵", "静音"), source("乙泵", "静音"), source("甲泵", "增强")]
    for rows in (items, [*items, _table("丙泵", 9, mode="增强")]):
        entries = _library(*rows)
        monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in entries})
        for mode, owners in (("静音", [1]), ("增强", [3]), ("未知", [])):
            answer, refs = _search(entries, "甲泵 " + spec.replace("静音", mode) + "为9 W")
            assert [int(p["owner"]) for p in refs] == owners
            assert len(answer["results"]) == len(owners)


@pytest.mark.parametrize("prefix", ["请核读原件，", "请问"])
def test_request_instructions_do_not_hide_an_explicit_identifier(monkeypatch, prefix):
    entries = _library(_reading("甲泵", "静音", 135))
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, **k: pytest.fail("wrong identifier"))
    answer, refs = _search(entries, prefix + "设备 135 功率为135 W")
    assert not answer["results"] and not refs


@pytest.mark.parametrize("query", ["甲泵 静音档功率为9 W", "甲泵 静音 功率为9 W", "甲泵 静音模式下功率为9 W"])
def test_separate_subject_and_operating_point_are_bound_to_the_same_value(monkeypatch, query):
    rows = _library(_entry(["甲泵 静音 功率为9 W"], visual=False),
                    _entry(["乙泵 静音 功率为9 W"], visual=False), _table("甲泵", 9, field="型号", mode="静音"),
                    _table("乙泵", 9, field="型号", mode="静音"), _reading("甲泵", "静音", 9))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in rows})
    answer, refs = _search(rows, query)
    assert sorted(int(p["owner"]) for p in refs) == [1, 3, 5]
    assert len(answer["results"]) == 3


def test_trailing_station_and_ambiguous_mode_comparison_do_not_relax_row_filters():
    items = _library(_table("青藤82", 398, field="工位"), _table("82", 177, field="工位"),
                     _table("青藤82", 279), _table("寒松94", 82, mode="节能"))
    assert _results(items, "青藤82工位增强功率") == {"工位 青藤82\t档位 增强\t功率(W) 398 W"}
    assert not _results(items, "青藤82节能和寒松94增强功率")


@pytest.mark.parametrize("query", [
    "37 功率", "型号37功率", "请问37的增强档功率", "请问型号为37的功率是多少", "共计37台的功率", "第37号的功率",
])
def test_explicit_numeric_id_survives_the_presence_of_longer_model_names(query):
    items = _library(_table("风铃37", 135), _table("37", 156))
    assert _results(items, query) == {"型号 37\t档位 增强\t功率(W) 156 W"}


@pytest.mark.parametrize("query", ["风37 增强 功率", "型号 风37 增强 功率", "请问风37在增强档的功率是多少"])
def test_a_single_character_in_a_confirmed_model_name_cannot_be_dropped(query):
    numbers = _library(_table("37", 186))
    assert not _results(numbers, query)
    items = _library(_table("风37", 135), _table("西风37", 78), _table("37", 186))
    assert _results(items, query) == {"型号 风37\t档位 增强\t功率(W) 135 W"}


def _reading(name, mode, value):
    line = f"{name} · {mode} · 功率: {value} W"
    return _entry([line], approved=[line])


@pytest.mark.parametrize("name", ["风37", "西风37"])
@pytest.mark.parametrize("table", [False, True])
@pytest.mark.parametrize("semantic", [False, True])
def test_readings_and_previews_require_the_whole_identifier_and_operating_point(monkeypatch, name, table, semantic):
    target = _reading(name, "增强", 135)
    entries = [target, _reading(name, "节能", 85), _reading("37", "增强", 139),
               _reading("南风37", "增强", 225)]
    if table:
        entries += [_table(name, 135), _table("37", 139)]
    items = _library(*entries)
    if semantic:
        monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {
            (key, 0): int(key != target["id"]) for key in items
        })
    for query in (f"{name} 静音 功率", f"{name}在静音档的功率是多少", f"{name} 低增强 功率",
                  f"{name} 静音档", f"静音档 {name} 的功率", "北风37 增强 功率"):
        answer, previews = _search(items, query)
        assert not answer["results"] and not previews
    for query in (f"{name} 增强 功率", f"请问{name}在增强档的功率是多少", f"增强档 {name} 的功率", f"增强 {name} 功率"):
        answer, previews = _search(items, query)
        expected = {f"{name} · 增强 · 功率: 135 W"}
        owners = {target["id"]}
        if table:
            expected.add(f"型号 {name}\t档位 增强\t功率(W) 135 W")
            owners.add(entries[4]["id"])
        assert {row["content"] for row in answer["results"]} == expected
        assert {preview["owner"] for preview in previews} == owners


def test_numeric_question_cannot_choose_a_longer_structured_identifier():
    items = _library(_reading("风37", "增强", 110), _reading("37", "增强", 135))
    for query in ("37 增强 功率", "型号为37 的增强档功率"):
        answer, previews = _search(items, query)
        assert answer["results"] == [{"content": "37 · 增强 · 功率: 135 W"}]
        assert [p["owner"] for p in previews] == [list(items)[1]]


@pytest.mark.parametrize("name", ["风37", "X-37", "ZX9", "37", "S37a", "X-37-Pro"])
@pytest.mark.parametrize("semantic", [False, True])
def test_mixed_identifiers_bind_the_entire_reading_and_preview(name, semantic, monkeypatch):
    target = _reading(name, "增强", 135)
    identifiers = ("风37", "X-37", "ZX9", "37", "X17", "S37a", "X-37-Pro")
    others = [_reading(other, "增强", 225) for other in identifiers if other != name]
    items = _library(target, _reading(name, "节能", 85), *others)
    if semantic:
        monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {
            (key, 0): int(key != target["id"]) for key in items
        })
    for entries in (items, dict(reversed(items.items()))):
        for query in (f"{name} 增强 功率", f"请问{name}在增强档的功率是多少", f"增强档 {name} 的功率",
                      f"增强 {name} 功率"):
            answer, previews = _search(entries, query)
            assert answer["results"] == [{"content": f"{name} · 增强 · 功率: 135 W"}]
            assert [preview["owner"] for preview in previews] == [target["id"]]
        for query in (f"{name} 静音 功率", f"静音档 {name} 的功率", "Y-38 增强 功率",
                      "X-37-Plus 增强 功率", "S37b 增强 功率", "南风37 增强 功率"):
            answer, previews = _search(entries, query)
            assert not answer["results"] and not previews


@pytest.mark.parametrize("name", ["风37", "ZX9", "37"])
@pytest.mark.parametrize("column", ["模式", "档位", "挡位", "工况", "条件", "Mode", "condition"])
def test_conditions_match_in_original_rows_and_absent_columns_are_not_evidence(column, name):
    def row(mode, watts):
        fact = f"型号\t{column}\t功率(W)\n{name}\t{mode}\t{watts}"
        return _entry([fact], visual=False, rows=[2])

    missing = _entry([f"型号\t功率(W)\n{name}\t146"], visual=False, rows=[2])
    items = _library(row("增强", 135), row("节能", 85), missing)
    for mode, watts in (("增强", 135), ("节能", 85)):
        answer, previews = _search(items, f"{name} {mode} 功率")
        assert answer["results"] == [{"content": f"型号 {name}\t{column} {mode}\t功率(W) {watts} W"}]
        assert [p["owner"] for p in previews] == [list(items)[int(watts == 85)]]
    answer, previews = _search(items, f"{name} 静音 功率")
    assert not answer["results"] and not previews
    assert _results({missing["id"]: missing}, f"{name} 功率") == {f"型号 {name}\t功率(W) 146 W"}


def test_an_unlabelled_metric_keeps_its_explicit_mode_without_inventing_a_heading():
    line = "春山58 · 热车 · —: 28.6 kPa"
    items = _library(_entry([line], approved=[line]))
    for query in ("春山58 热车 压力", "春山58在热车模式下的压力"):
        assert _results(items, query) == {line}
    for query in ("春山58 冷车 压力", "春山58在冷车模式下的压力"):
        answer, previews = _search(items, query)
        assert not answer["results"] and not previews


@pytest.mark.parametrize("query", ["增强档功率135 W", "功率为135瓦的型号是？", "共计37台的功率"])
def test_measured_values_and_counts_do_not_replace_the_subject(query):
    assert _results(_library(_reading("风37", "增强", 135)), query) == {"风37 · 增强 · 功率: 135 W"}


@pytest.mark.parametrize("name", ["风37", "ZX9", "37"])
@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("form", [
    "{name} 功率（工况：{mode}）", "{name} 功率 档位={mode}",
    "{name} 工况：{mode} 功率", "{name} 模式={mode} 功率",
    "{name} 功率 {mode}档", "{name} 功率（{mode}档）", "{name} 功率，在{mode}模式下？", "{mode} {name} 功率",
    "请问{name}的功率（{mode}档）", "{mode}档 {name} 的功率", "{name} {mode} 功率",
])
def test_query_operating_point_has_the_same_scope_in_rows_and_readings(monkeypatch, name, semantic, form):
    missing = _entry([f"型号\t功率(W)\n{name}\t146"], visual=False, rows=[2])
    entries = _library(_table(name, 135), _table(name, 85, mode="节能"), missing,
                       _reading(name, "增强", 135), _reading(name, "节能", 85), _reading(name, "—", 146))
    if semantic:
        monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in entries})
    for mode, owners in (("增强", [1, 4]), ("节能", [2, 5]), ("静音", [])):
        reply, previews = _search(entries, form.format(name=name, mode=mode), limit=10)
        assert sorted(int(p["owner"]) for p in previews) == owners
        assert len(reply["results"]) == len(owners)


@pytest.mark.parametrize("name", ["风37", "H88", "37"])
def test_single_character_conditions_belong_to_the_original_field(name):
    rows = _library(*[_entry([f"型号\t档位\t转速(rpm)\n{name}\t{mode}\t{rpm}"], visual=False, rows=[2])
                      for mode, rpm in (("高", 1200), ("低", 800))])
    for mode, owners in (("高", [1]), ("低", [2]), ("中", [])):
        for query in (f"{name} {mode} 转速", f"{name} 转速 {mode}档", f"{name}{mode}档转速"):
            reply, previews = _search(rows, query)
            assert [int(p["owner"]) for p in previews] == owners
            assert len(reply["results"]) == len(owners)
    assert len(_search(rows, f"{name} 转速")[0]["results"]) == 2


@pytest.mark.parametrize(("first", "second"), [
    ("Z9", "Z7"), ("2025-001", "2025-001-2"), ("K-19.7", "K-19.70"),
    ("AB-02-14", "AB-02-14A"), ("XP", "XP-2"), ("中-12", "中-123"), ("甲泵", "甲泵-2"),
    ("Z9", "Z9甲"), ("Z9甲", "Z9乙"),
])
def test_queries_with_two_identifiers_require_both_columns(first, second):
    def pair(receipt, device, mode, watts):
        content = f"订单编号\t型号\t档位\t功率(W)\n{receipt}\t{device}\t{mode}\t{watts}"
        return _entry([content], visual=False, rows=[2])

    entries = _library(pair(first, "ZX9", "增强", 75), pair(second, "ZX9", "增强", 70),
                       pair(first, "ZX8", "增强", 85), pair(first, "ZX9", "标准", 55),
                       _reading("ZX9", "增强", 75))
    for index, order in enumerate((first, second), start=1):
        for fields in (f"订单编号 {order} 型号 ZX9", f"型号 ZX9 订单编号 {order}"):
            reply, previews = _search(entries, f"{fields} 增强 功率")
            assert [int(p["owner"]) for p in previews] == [index]
            assert len(reply["results"]) == 1
    reply, previews = _search(entries, f"订单编号 {first}/004 型号 ZX9 增强 功率")
    assert not reply["results"] and not previews


@pytest.mark.parametrize(("short", "long"), [("XP", "XP.004"), ("XP", "XP/004"), ("K-19", "K-19.7"),
                                             ("Z9", "Z9甲"), ("甲泵", "甲泵-12")])
def test_a_typed_order_cannot_match_a_prefix_in_prose(short, long):
    values = [short, long]
    entries = _library(*[_entry([f"订单编号 {name} 功率为75 W"], visual=False) for name in values])
    for sep in (" ", "", "为"):
        _, refs = _search(entries, f"订单编号{sep}{short} 功率为75 W")
        assert [int(p["owner"]) for p in refs] == [1]
        _, refs = _search(entries, f"订单编号{sep}{long} 功率为75 W")
        # A slash in the original sentence can cause the private-path filter to withhold it.
        assert [int(p["owner"]) for p in refs] == ([] if "/" in long else [2])


@pytest.mark.parametrize("label", [
    "订单编号 X1 备注 型号 ZX9", "型号 ZX9 对照 型号 ZX7", "型号 ZX9.4 订单编号 ZX9",
])
def test_a_mention_outside_the_leading_field_group_cannot_prove_the_reading(label):
    entries = _library(_entry([f"{label} 功率为75 W"], visual=False))
    answer, refs = _search(entries, "型号 ZX9 功率为75 W")
    assert not answer["results"] and not refs


@pytest.mark.parametrize("order", ["Z9", "Z9甲", "甲-12", "K-19.7"])
def test_two_identifiers_in_prose_belong_to_the_same_reading(order):
    rows = [f"订单编号 {order} 型号 ZX9", f"型号 ZX9 订单编号 {order}",
            f"订单编号 {order} 型号 ZX1", f"订单编号 ZX9 型号 {order}"]
    entries = _library(*[_entry([f"{head} 功率为75 W"], visual=False) for head in rows])
    for sep in (" ", "", "是"):
        _, refs = _search(entries, f"订单编号{sep}{order} 型号 ZX9 功率为75 W")
        assert sorted(int(p["owner"]) for p in refs) == [1, 2]


@pytest.mark.parametrize("field", ["订单编号", "设备编号", "供应商编码"])
def test_the_explicit_field_cannot_be_shortened_to_an_available_column(field):
    suffix = field[-2:]
    coarse = _table("XP", 75, field=suffix)
    exact = _table("XP", 75, field=field)
    for sep in (" ", "", "为"):
        for items, owners in [([coarse], []), ([coarse, exact], [2])]:
            _, refs = _search(_library(*items), f"{field}{sep}XP 功率为75 W")
            assert [int(p["owner"]) for p in refs] == owners


@pytest.mark.parametrize("name", ["甲泵", "ZX9", "中-1"])
@pytest.mark.parametrize("field", ["设备", "型号", "工位"])
def test_a_mode_after_a_typed_identifier_constrains_readings(name, field):
    entries = _library(_reading(name, "静音", 9), _reading(name, "增强", 9))
    for mode, owners in (("静音", [1]), ("增强", [2]), ("未知", [])):
        _, refs = _search(entries, f"{field} {name} {mode}档功率为9 W")
        assert [int(p["owner"]) for p in refs] == owners


@pytest.mark.parametrize("value", ["Z9甲", "甲泵", "中-1"])
@pytest.mark.parametrize("field", ["型号", "设备"])
def test_shorter_neighbours_do_not_change_a_full_identifier_or_mode(value, field):
    known = [_reading(value, "静音", 75), _reading(value, "增强", 75),
             _entry([f"{field} {value} 静音档功率为75 W"], visual=False)]
    for extras in ([], [_table("Z9", 75), _reading("Z9", "增强", 75)]):
        entries = _library(*known, *extras)
        for suffix, owners in [(" 功率为75 W", [1, 2, 3]), ("在静音模式下功率为75 W", [1, 3]),
                              (" 未知档功率为75 W", [])]:
            _, refs = _search(entries, f"{field} {value}" + suffix)
            assert sorted(int(p["owner"]) for p in refs) == owners


@pytest.mark.parametrize("field", ["订单编号", "型号", "设备", "工位"])
@pytest.mark.parametrize("value, neighbour", [("Z9甲", "Z9"), ("甲-35", "甲-3"), ("甲泵", "乙机")])
def test_mixed_identifiers_survive_an_adjacent_field_and_a_shorter_name(field, value, neighbour):
    items = _library(_table(value, 75, field=field), _table(neighbour, 75, field=field),
                     _entry([f"{field} {value} 功率为75 W"], visual=False))
    for separator in ("", " ", "为"):
        _, refs = _search(items, f"{field}{separator}{value} 功率为75 W")
        assert sorted(int(p["owner"]) for p in refs) == [1, 3]


@pytest.mark.parametrize("column", ["测点", "型号", "设备"])
def test_overlapping_subject_keys_do_not_turn_one_label_into_two_columns(column):
    items = _library(_reading("甲泵", "静音", 75), _entry([f"{column} 甲泵 功率为75 W"], visual=False))
    answer, refs = _search(items, f"工位 甲泵，{column} 甲泵，功率为75 W")
    assert not answer["results"] and not refs


@pytest.mark.parametrize("sep", ["", " ", "为", "是", "="])
def test_unrelated_header_never_changes_an_explicit_identifier(sep):
    adjacent = _entry(["序号\t甲\n3\t8"], visual=False, rows=[2])
    facts = [_entry([f"订单编号 {value} 功率为75 W"], visual=False) for value in ("Z9", "Z9甲")]
    for extras in ([], [adjacent]):
        _, refs = _search(_library(*facts, *extras), f"订单编号{sep}Z9甲 功率为75 W")
        assert [int(p["owner"]) for p in refs] == [2]


@pytest.mark.parametrize("code", ["R9700", "RX 9070 XT", "B771"])
@pytest.mark.parametrize("field", ["型号", "设备"])
def test_assigned_card_uses_its_own_complete_identifier(code, field):
    identifiers = [code, code + "甲", code + "乙"]
    items = _library(*[_table(name, 75, field=field) for name in identifiers],
                     *[_reading(name, "静音", 75) for name in identifiers])
    for index, name in enumerate(identifiers, 1):
        _, refs = _search(items, f"{field} {name} 功率为75 W")
        assert sorted(int(p["owner"]) for p in refs) == [index, index + 3]


@pytest.mark.parametrize("point", ["乙机", "乙机7", "XP", "甲泵"])
def test_multiple_station_fields_require_distinct_evidence(point):
    row = f"工位\t测点\t功率(W)\n甲泵\t{point}\t75"
    entries = _library(_reading("甲泵", "静音", 75), _table("甲泵", 75, field="工位"),
                       _entry([row], visual=False, rows=[2]))
    for prefix in (f"工位 甲泵，测点 {point}", f"测点 {point}，工位 甲泵"):
        _, refs = _search(entries, prefix + "，功率为75 W")
        assert [int(p["owner"]) for p in refs] == [3]


@pytest.mark.parametrize("field", ["订单编号 XP", "订单编号 A-17-49", "型号 XP", "序列号 甲-12"])
def test_a_reading_requires_all_declared_identifiers(monkeypatch, field):
    entries = _library(_reading("甲泵", "静音", 75), _reading("ZX9", "增强", 75))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in entries})
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, **k: pytest.fail("wrong identifier"))
    for query in (f"功率为 75 W，{field}", f"{field} 功率为 75 W", f"{field} 功率"):
        for prefix in ("", "请核读原件，"):
            reply, previews = _search(entries, prefix + query)
            assert not reply["results"] and not previews


@pytest.mark.parametrize("field", ["订单编号", "型号", "设备", "工位"])
@pytest.mark.parametrize("value", ["XP", "甲泵", "A-01-02", "Z9甲", "中-1"])
def test_declared_identity_uses_complete_values_across_readings_and_tables(field, value):
    entries = _library(_table(value, 75, field=field), _reading(value, "增强", 75),
                       _entry([f"{field} {value} 功率为75 W"], visual=False),
                       _table("ZX1", 75, field=field), _reading("WX3", "增强", 75))
    _, refs = _search(entries, f"{field} {value} 功率为75 W")
    # A standalone device or station label doesn't imply a separate order number.
    assert sorted(int(p["owner"]) for p in refs) == ([1, 3] if field == "订单编号" else [1, 2, 3])


@pytest.mark.parametrize("query", [
    "工位 甲泵，订单编号 XP 功率为75 W", "甲泵在静音档的功率为75 W，订单编号 XP",
])
def test_naming_a_station_does_not_satisfy_an_unreported_order(query):
    entries = _library(_reading("甲泵", "静音", 75), _entry(["甲泵 静音 功率为75 W"], visual=False))
    reply, refs = _search(entries, query)
    assert not reply["results"] and not refs


@pytest.mark.parametrize("prefix", ["请给我", "我想查", "能否提供", "请告诉我"])
def test_polite_requests_keep_unqualified_measurements(prefix):
    reply, previews = _search(_library(_table("ZX9", 120), _reading("ZX9", "增强", 120)),
                              f"{prefix} ZX9 的功率")
    assert sorted(int(p["owner"]) for p in previews) == [1, 2]
    assert len(reply["results"]) == 2


@pytest.mark.parametrize("query", [
    "青藤82节能和寒松94增强功率", "订单编号 青藤82 增强 功率", "青藤82 增强 功率（静音档）",
])
def test_unproven_field_bindings_cannot_select_a_structured_reading(monkeypatch, query):
    entries = _library(_reading("青藤82", "增强", 279), _reading("寒松94", "节能", 82))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in entries})
    for order in (entries, dict(reversed(entries.items()))):
        reply, previews = _search(order, query)
        assert not reply["results"] and not previews


@pytest.mark.parametrize("metric,unit,spelling", [("功率", "W", "瓦"), ("电压", "V", " V"), ("转速", "rpm", " rpm")])
def test_unit_bearing_value_is_not_a_model_in_neighbouring_numeric_rows(metric, unit, spelling):
    def pair(name, value):
        raw = f"型号\t{metric}({unit})\n{name}\t{value}"
        line = f"{name} · 增强 · {metric}: {value} {unit}"
        return _entry([raw], visual=False, rows=[2]), _entry([line], approved=[line])

    entries = _library(*pair("风37", 135), *pair("135", 298))
    reply, previews = _search(entries, f"{metric}为135{spelling}的型号是？")
    assert {int(p["owner"]) for p in previews} == {1, 2}
    assert len(reply["results"]) == 2
    reply, previews = _search(entries, f"型号 135 的{metric}")
    assert {int(p["owner"]) for p in previews} == {3, 4}
    assert len(reply["results"]) == 2


@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("form", ["型号 {name} {mode}档 功率", "型号{name}在{mode}模式下的功率",
                                   "{name}在{mode}模式下的功率",
                                   "{name} 功率（工况：{mode}）", "{name} 功率 模式={mode}",
                                   "型号 {name} 的功率（{mode}档）"])
def test_numeric_models_have_their_own_named_modes(monkeypatch, form, semantic):
    rows = _library(_table("37", 135, mode="A"), _table("37", 155, mode="B"), _table("55", 165, mode="A"),
                    _reading("37", "A", 135), _reading("37", "B", 155), _reading("55", "A", 165))
    if semantic:
        monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in rows})
    for name, mode, owners in [("37", "A", [1, 4]), ("37", "B", [2, 5]), ("55", "A", [3, 6]),
                               ("37", "C", []), ("99", "A", [])]:
        reply, previews = _search(rows, form.format(name=name, mode=mode), limit=10)
        assert sorted(int(p["owner"]) for p in previews) == owners, (name, mode)
        assert len(reply["results"]) == len(owners)


@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("fmt", ["请问{mode}档功率135 W", "功率为135瓦的型号（{mode}档）",
                                 "在{mode}模式下功率 135 W", "工况：{mode} 功率135W",
                                 "{mode}档功率135 W", "{mode}模式下的功率为135瓦的型号是？",
                                 "功率为 135 W（工况：{mode}）", "功率为135瓦的型号"])
@pytest.mark.parametrize("kinds", ["table", "reading", "both"])
def test_reverse_lookup_requires_the_requested_metric_and_mode(monkeypatch, fmt, semantic, kinds):
    def results(items):
        entries = _library(*items)
        if semantic:
            monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in entries})
        for mode, group in (("增强", [0]), ("节能", [1]), ("静音", [])):
            expected = [0, 1, 2] if "{mode}" not in fmt else group
            owners = [i + 1 + j for j in range(0, len(items), 5) for i in expected]
            reply, previews = _search(entries, fmt.format(mode=mode), limit=12)
            assert sorted(int(p["owner"]) for p in previews) == owners, mode
            assert len(reply["results"]) == len(owners)

    table = [_table("风37", 135), _table("风38", 135, mode="节能"),
             _entry(["型号\t功率(W)\n风39\t135"], visual=False, rows=[2]),
             _entry(["型号\t档位\t电压(V)\n135\t增强\t135"], visual=False, rows=[2]), _table("风40", 145)]
    volts = "135 · 增强 · 电压: 135 V"
    readings = [_reading("风37", "增强", 135), _reading("风38", "节能", 135), _reading("风39", "—", 135),
                _entry([volts], approved=[volts]), _reading("风40", "增强", 145)]
    results(table if kinds == "table" else readings if kinds == "reading" else table + readings)


@pytest.mark.parametrize("text", ["甲泵 功率为 90 W", "甲泵 功率: 90 W", "甲泵 功率 90 瓦", "甲泵 功率=90 W"])
@pytest.mark.parametrize("semantic", [False, True])
def test_plain_readings_share_the_table_and_chart_value_constraints(monkeypatch, text, semantic):
    entries = _library(_entry([text], visual=False), _entry(["乙泵 功率: 135 W"], visual=False),
                       _entry(["丙泵 电压: 90 V"], visual=False),
                       _reading("泵1", "—", 90), _table("泵2", 135),
                       _entry(["丁泵 额定功率: 90 W"], visual=False))
    if semantic:
        monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in entries})
    for value, expected in [("90 W", [1, 4]), ("135 W", [2, 5]), ("99 W", []), ("90 V", [])]:
        reply, previews = _search(entries, f"功率为 {value} 的型号", limit=10)
        assert sorted(int(p["owner"]) for p in previews) == expected
        assert len(reply["results"]) == len(expected)


@pytest.mark.parametrize("suffix", ["，乙泵 电压为 15 V", "\n乙泵 电压为 15 V", "。乙泵 电压为 15 V"])
def test_plain_text_never_joins_separate_measurements(monkeypatch, suffix):
    entries = _library(_entry(["甲泵 功率为 90 W" + suffix], visual=False))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in entries})
    reply, refs = _search(entries, "功率为90 W，电压为15 V 的型号")
    assert not reply["results"] and not refs


@pytest.mark.parametrize("semantic", [False, True])
def test_plain_text_selects_the_named_value_on_one_line(monkeypatch, semantic):
    entries = _library(_entry(["风37 增强 功率: 135 W\n风46 增强 功率: 159 W"], visual=False),
                       _entry(["风38 增强 功率: 135 W"], visual=False))
    if semantic:
        monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in entries})
    for name, expected in (("风37", [1]), ("风38", [2]), ("风46", []), ("风49", [])):
        reply, refs = _search(entries, f"{name} 增强档功率为135 W")
        assert [int(p["owner"]) for p in refs] == expected
        assert len(reply["results"]) == len(expected)
        if expected:
            assert reply["results"][0]["content"] == f"{name} 增强 功率: 135 W"


@pytest.mark.parametrize("name", ["ZX9", "青藤82", "37"])
@pytest.mark.parametrize("sep", ["", " "])
def test_model_and_measurement_can_both_bound_the_same_reading(name, sep):
    entries = _library(_table(name, 135), _table("晴空95", 135), _table(name, 159, mode="节能"),
                       _reading(name, "增强", 135), _reading("晴空95", "增强", 135), _reading(name, "节能", 159))
    for mode, watts, owners in (("增强", 135, [1, 4]), ("增强", 159, []), ("静音", 135, [])):
        query = f"{name}{sep}{mode}档功率为{watts}瓦"
        reply, previews = _search(entries, query, limit=8)
        assert sorted(int(p["owner"]) for p in previews) == owners, (mode, watts)
        assert len(reply["results"]) == len(owners)


@pytest.mark.parametrize("semantic", [False, True])
def test_the_complete_metric_field_takes_precedence_over_a_shorter_suffix(monkeypatch, semantic):
    rows = []
    for i, label in enumerate(("输出功率", "功率", "输入功率")):
        name = f"风{40 + i}"
        surface = f"型号\t{label}(W)\n{name}\t123"
        fact = f"{name} · 增强 · {label}: 123 W"
        rows.extend((_entry([surface], visual=False, rows=[2]), _entry([fact], approved=[fact])))
    entries = _library(*rows)
    if semantic:
        monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in entries})
    for label, owners in [("输出功率", [1, 2]), ("功率", [3, 4]), ("输入功率", [5, 6])]:
        reply, previews = _search(entries, f"{label}为 123 W 的型号有哪几款？", limit=8)
        assert sorted(int(p["owner"]) for p in previews) == owners
        assert len(reply["results"]) == len(owners)


@pytest.mark.parametrize("style", ["型号 37 A档", "型号 37 B模式", "37 V 档位", "37 W挡", "型号 37 K工况"])
@pytest.mark.parametrize("semantic", [False, True])
def test_mode_symbol_does_not_hide_a_real_quantity(monkeypatch, style, semantic):
    mode = next(c for c in style if c.isalpha() and c.isascii())
    rows = _library(_table("37", 135, mode=mode), _reading("37", mode, 135),
                    _table("55", 159, mode=mode), _reading("55", mode, 159))
    if semantic:
        monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in rows})
    for value, owners in [("159瓦", []), ("135 W", [1, 2]), ("135 V", [])]:
        reply, previews = _search(rows, f"{style} 功率为{value}", limit=6)
        assert sorted(int(p["owner"]) for p in previews) == owners, value
        assert len(reply["results"]) == len(owners)


@pytest.mark.parametrize("secondary", ["", "120", "120W", "120 W", "120瓦"])
@pytest.mark.parametrize("reverse", [True, False])
def test_single_value_must_not_select_a_different_measurement_in_the_same_row(secondary, reverse):
    cols = [("输入功率(W)", "123"), ("功率(W)", secondary)]
    if reverse:
        cols.reverse()
    raw = "型号\t" + "\t".join(k for k, v in cols) + "\n风37\t" + "\t".join(v for k, v in cols)
    entries = _library(_entry([raw], visual=False, rows=[2]))
    for q in ("输入功率为123 W的型号", "风37 输入功率为123瓦"):
        answer, previews = _search(entries, q)
        assert len(answer["results"]) == len(previews) == 1
        content = answer["results"][0]["content"]
        assert "输入功率(W) 123" in content and "120" not in content


@pytest.mark.parametrize("label", ["输入功率", "输出功率", "待机功率", "峰值功率", "功率上限"])
@pytest.mark.parametrize("semantic", [False, True])
def test_an_unknown_field_cannot_inherit_an_unrelated_short_measurement(monkeypatch, label, semantic):
    entries = _library(_table("风37", 123), _reading("风37", "增强", 123))
    if semantic:
        monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 1 for k in entries})
    for q in (f"{label}为123 W的型号", f"风37 {label}为123瓦", f"{label}为123 W",
              f"{label} 123 W 的型号", f"风37 {label}123瓦", f"{label} 159 W"):
        answer, previews = _search(entries, q)
        assert not answer["results"] and not previews, q
    answer, previews = _search(entries, "请问哪些型号的功率为 123 W")
    assert len(answer["results"]) == len(previews) == 2


@pytest.mark.parametrize("field", ["工况：增强", "模式=增强", "档位：增强", "挡位为增强"])
@pytest.mark.parametrize("unit", ["瓦", "W", " W"])
def test_a_tagged_mode_after_a_measurement_is_not_a_unit_or_identifier(field, unit):
    entries = _library(_table("风37", 135), _reading("风37", "增强", 135),
                       _table("135", 298), _reading("135", "增强", 298),
                       _table("风38", 135, mode="低"), _reading("风38", "低", 135))
    reply, previews = _search(entries, f"功率为 135{unit} {field}", limit=10)
    assert sorted(int(p["owner"]) for p in previews) == [1, 2]
    assert len(reply["results"]) == 2


@pytest.mark.parametrize("unit", ["℃", "°C"])
@pytest.mark.parametrize("symbol", ["℃", "°C"])
def test_temperature_units_match_in_readings_and_original_tables(unit, symbol):
    raw = f"型号\t热点温度({unit})\n夏木71\t83"
    line = f"夏木71 · 增强 · 热点温度: 83 {unit}"
    other = "冬青82 · 增强 · 热点温度: 83 °F"
    items = _library(_entry([raw], visual=False, rows=[2]), _entry([line], approved=[line]),
                     _entry([other], approved=[other]))
    reply, previews = _search(items, f"热点温度为83{symbol}的型号")
    assert sorted(int(p["owner"]) for p in previews) == [1, 2]
    assert len(reply["results"]) == 2


@pytest.mark.parametrize("heading,cell,good", [
    ("电压(mV)", "135 V", False), ("电压(V)", "135 mV", False),
    ("电压(mV)", "135 mV", False), ("电压(V)", "135 V", True), ("电压", "135 V", True),
])
def test_reverse_lookup_rejects_a_cell_that_disagrees_with_its_heading(heading, cell, good):
    field = heading.split("(")[0]
    raw = f"型号\t{heading}\n风37\t{cell}"
    entries = _library(_entry([raw], visual=False, rows=[2]))
    reply, previews = _search(entries, f"{field}为135 V的型号")
    assert bool(reply["results"]) == bool(previews) == good


@pytest.mark.parametrize("label", ["功率", "工况", "输出功率"])
def test_a_single_row_must_bind_all_its_named_values(label):
    if label == "工况":
        query = "增强档功率为 123 W，电压为 15 V 的型号"
    else:
        query = f"{label}为 123 W，电压为 15 V 的型号"
    field = "功率" if label == "工况" else label

    def row(name, watts, volts, mode="增强"):
        raw = f"型号\t档位\t{field}(W)\t电压(V)\n{name}\t{mode}\t{watts}\t{volts}"
        return _entry([raw], visual=False, rows=[2])

    entries = _library(row("晴21", 123, 15), row("晴22", 111, 15), row("晴23", 123, 13),
                       _reading("冬37", "增强", 123), row("晴24", 123, 15, mode="静音"))
    reply, previews = _search(entries, query, limit=10)
    owners = [1] if label == "工况" else [1, 5]
    assert sorted(int(p["owner"]) for p in previews) == owners
    assert len(reply["results"]) == len(owners)


@pytest.mark.parametrize("volts", ["", "42", "50", "50 mV", "135 V", "135"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("style", ["native", "markdown", "reading"])
def test_distinct_columns_of_one_metric_require_the_matching_unit_and_value(volts, reverse, style):
    cols = [("电压(V)", "135"), ("电压(mV)", volts)]
    if reverse:
        cols.reverse()
    if style == "reading":
        readings = ["北风25 · 稳态 · 电压: 135 V"]
        if volts and volts.isdigit():
            readings.append(f"北风25 · 稳态 · 电压: {volts} mV")
        source = _entry(readings, approved=readings)
    else:
        join = "\t" if style == "native" else " | "
        header = join.join(["型号", *(k for k, v in cols)])
        values = join.join(["北风25", *(v for k, v in cols)])
        if style == "native":
            source = _entry([header + "\n" + values], visual=False, rows=[2])
        else:
            from tests.fixtures.manual_markdown import _items, _read
            from vastarmorai_service_manager.materials_sync import knowledge_understand

            page = f"| {header} |\n| --- | --- | --- |\n| {values} |"
            source = _items([knowledge_understand.extract(_read(page)[0])])["data"]
    entries = _library(source)
    for question in ("电压为135 V的型号", "电压 135 V 的型号", "北风25 电压135伏"):
        answer, previews = _search(entries, question)
        assert len(answer["results"]) == len(previews) == 1, question
        content = answer["results"][0]["content"]
        assert "135" in content and "mV" not in content
    assert not _results(entries, "电压 134 V 的型号")
    if volts == "50" and style == "native":
        answer, previews = _search(entries, "电压135伏和电压50 mV的型号")
        assert len(answer["results"]) == len(previews) == 1
        assert "135" in answer["results"][0]["content"] and "50" in answer["results"][0]["content"]


@pytest.mark.parametrize("question", [
    "输入功率 123 W，电压为 15 V 的型号", "电压为 15 V，输入功率 123 W 的型号",
    "功率为 123 W，输入电压 15 V 的型号", "功率 123瓦 频率 15 MHz 的型号", "功率123 W，电流2 A的型号",
])
def test_no_part_of_an_incomplete_measured_query_can_be_dropped(question):
    doc = _entry(["型号\t功率(W)\t电压(V)\n山谷25\t123\t15"], visual=False, rows=[2])
    entries = _library(doc)
    reply, previews = _search(entries, question)
    assert not reply["results"] and not previews
    assert _results(entries, "功率 123 W，电压 15 V 的型号")
