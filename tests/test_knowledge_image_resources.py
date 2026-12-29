"""Keep identity, qualifiers and resource units on the same approved chart reading."""

import pytest

from tests.fixtures.manual_search import _entry, _search
from vastarmorai_mcp_materials import knowledge


_NAMES = (
    "Oriole 4.0 12B Instruct 017", "Cedar.2 Mini", "Cedar.2 Max", "Cedar.3 Mini",
    "Qwen 6 3B Q4", "Qwen 6 13B Q4", "Iris-X 3.5 Medium",
)
_GROUPS = ("语音模型", "生成模型", "生成模型", "生成模型", "语言模型", "语言模型", "生成模型")
_READINGS = tuple(f"{name} · {group} · 常规显存使用量: {i + 12} GB"
                  for i, (name, group) in enumerate(zip(_NAMES, _GROUPS, strict=True)))


@pytest.fixture(params=["chart", "collection"])
def figures(request, monkeypatch):
    items = ({"single": _entry(_READINGS)} if request.param == "chart" else
             {str(i): _entry([line]) for i, line in enumerate(_READINGS)})
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(key, 0): .99 for key in items})
    return items


@pytest.mark.parametrize("prefix,suffix", [
    ("", ""), ("配图中", "是多少？"), ("只查询", "，不要列出其他模型的数据。"), ("请核对原图", "。"),
])
@pytest.mark.parametrize("index", range(len(_NAMES)))
def test_single_model_uses_its_own_reading(figures, prefix, suffix, index):
    q = f"{prefix} {_NAMES[index].upper()} 的常规显存使用量{suffix}"
    assert _search(figures, q) == _READINGS[index]


@pytest.mark.parametrize("name", [
    "Oriole 4.0 12B Instruct 17", "Oriole 4.1 12B Instruct 017", "Oriole 4.0 2B Instruct 017",
    "Cedar.20 Mini", "Cedar.2 Prime", "Cedar.3 Max", "Cedar.2 Mini Q4", "Cedar.2 Mini Max",
    "Qwen 6 9B Q4", "Qwen 6 3B Q5", "Iris-X 3.5 Large", "Iris-Y 3.5 Medium", "Rose 6.3 2B",
    "不存在的模型", "未知版本 Cedar.2 Mini", "Cedar.2 Mini 语音模型",
])
def test_unknown_or_reassigned_subject_never_lends_a_measurement(figures, name):
    assert not _search(figures, f"配图中 {name} 的常规显存使用量是多少？")


@pytest.mark.parametrize("label,indices", [
    ("生成模型", (1, 2, 3, 6)), ("语音模型", (0,)), ("语言模型", (4, 5)),
    ("Cedar.2 Mini 和 Cedar.3 Mini", (1, 3)), ("Qwen 6 3B Q4 与 Cedar.2 Max", (4, 2)),
    ("未列出的模型", ()), ("Cedar.2 Mini 和 Iris-Y 3.5", (1,)),
])
def test_shared_label_and_multi_subject_query_return_only_the_named_rows(figures, label, indices):
    result = _search(figures, f"{label}的常规显存使用量")
    assert sorted(result.splitlines()) == sorted(_READINGS[i] for i in indices)


@pytest.mark.parametrize("index", [1, 4])
def test_raw_image_verification_cannot_see_ineligible_neighbours(monkeypatch, index):
    calls = []

    def check(*args, facts):
        calls.append(list(facts))

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", check)
    query = f"请核读原件 {_NAMES[index]} 常规显存使用量"
    assert _search({"all": _entry(_READINGS)}, query) == _READINGS[index]
    assert calls == [[index]]
    rest = [line for i, line in enumerate(_READINGS) if i != index]
    assert not _search({"rest": _entry(rest)}, query)
    assert calls == [[index]]


def test_label_does_not_override_requested_evidence_or_qualifiers():
    item = _entry([_READINGS[1], "Cedar.2 Mini · 生成模型 · 显存使用率: 10 %",
                   "Cedar.2 Mini · 生成模型 · 显存容量: 48 GB",
                   "Cedar.2 Mini · 生成模型 · 峰值显存使用量: 23 GB"])
    assert _search({"img": item}, "Cedar.2 Mini 的常规显存使用量") == _READINGS[1]
    for qualifier in ["解码阶段", "双卡", "运行在 B710 上", "并发 16", "输入 512"]:
        assert not _search({"img": item}, f"Cedar.2 Mini {qualifier}的常规显存使用量")
    assert not _search({"img": item}, "Cedar.3 Mini 显存使用率")


@pytest.mark.parametrize("pattern", [
    "常规显存使用量 {name}", "显存用量：{name}", "只看 {name} 的显存使用量", "图中 {name} 显存用量",
    "配图中 {name} 的常规显存使用量，单位 GB", "请从后台录入资料查 {name} 的常规显存使用量",
    "请给出 {name} 的显存用量，按原文回答。", "显存使用量是多少？我问的是 {name}",
])
def test_reading_label_is_not_lost_with_short_or_field_first_queries(figures, pattern):
    assert _search(figures, pattern.format(name=_NAMES[1])) == _READINGS[1]
    assert not _search(figures, pattern.format(name="Cedar.7 Mini"))


@pytest.mark.parametrize("query", [
    "Cedar.2 Mini 常规显存使用量，单位 MB", "常规显存使用量 Cedar.2 Mini Q5",
    "Cedar.2 Mini 显存使用量峰值", "Cedar.2 Mini 常规显存使用量，限于双卡",
    "Cedar.2 Mini 常规显存使用量，限于语音模型",
    "Cedar.2 Mini 显存使用率", "Cedar.2 Mini 解码时延", "Cedar.2 迷你 常规显存使用量",
])
def test_unknown_reading_condition_does_not_fall_back_to_other_values(figures, query):
    assert not _search(figures, query)


@pytest.mark.parametrize("name", ["按时", "在线", "东方和平", "Sun and Moon", "Cedar.2 Mini"])
def test_whole_name_precedes_source_words_and_conjunctions(name):
    fact = f"{name} · 生成模型 · 常规显存使用量: 17 GB"
    assert _search({"img": _entry([fact])}, f"{name} 的显存使用量") == fact


@pytest.mark.parametrize("pattern", [
    "常规显存 使用量 {name}", "显存的使用量是多少？我问的是{name}", "图中 {name} 的显存 用量",
])
def test_compact_qualifiers_preserve_model_spelling(pattern):
    item = _entry([_READINGS[1], "Cedar.2 Mini Q8 · 生成模型 · 常规显存使用量: 21 GB"])
    assert _search({"img": item}, pattern.format(name=_NAMES[1])) == _READINGS[1]
    assert not _search({"img": item}, pattern.format(name="Cedar.2 Max"))


@pytest.mark.parametrize("title,query,miss", [
    ("R9700 · 双卡", "R9700 双卡", "R9700 单卡"),
    ("H100 · 单卡", "H100 单卡", "B100 单卡"),
    ("LARK 工位 · ECO 档", "LARK 工位 ECO 档", "LARK 工位 TURBO 档"),
    ("R9700 · 输入512", "R9700 输入512", "R9700 输入1024"),
])
def test_hardware_and_load_still_use_their_own_dimensions(title, query, miss):
    fact = f"{title} · 显存占用: 17 GB"
    assert _search({"img": _entry([fact])}, query + "显存占用") == fact
    assert not _search({"img": _entry([fact])}, miss + "显存占用")


@pytest.mark.parametrize("title", ["Sun and Moon", "东方和平", "Rose、Iris", "Cedar 与 Sage"])
def test_a_known_whole_name_does_not_select_constituent_rows(title, monkeypatch):
    names = ["Sun and Moon", "Sun", "Moon", "东方和平", "东方", "平", "Rose、Iris", "Rose", "Iris",
             "Cedar 与 Sage", "Cedar", "Sage"]
    rows = [f"{name} · 视觉模型 · 常规显存使用量: {i + 1} GB" for i, name in enumerate(names)]
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("img", 0): .99})
    assert _search({"img": _entry(rows)}, f"{title} 的显存使用量") == rows[names.index(title)]


@pytest.mark.parametrize("pattern", ["常规显存使用量：{name}", "{name} 的常规显存使用量"])
@pytest.mark.parametrize("constraint,accepted", [
    ("单位 MB", False), ("单位 GB", True), ("限于语音模型", False), ("限于生成模型", True),
    ("限于双卡", False), ("单位是 GB，限于语音模型", False), ("限于生成模型，单位为 GB", True),
    ("单位为 GB，单位 MB", False),
])
def test_units_and_class_apply_on_both_sides_of_the_field(monkeypatch, pattern, constraint, accepted):
    ids = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: ids.extend(facts))
    query = "请核读原图 " + pattern.format(name=_NAMES[1]) + "，" + constraint
    result = _search({"img": _entry(_READINGS)}, query)
    assert result == (_READINGS[1] if accepted else "")
    assert ids == ([1] if accepted else [])


@pytest.mark.parametrize("subject", [_NAMES[1], "Cedar.2 Ultra"])
@pytest.mark.parametrize("extra", [
    "Cedar.2 Mini · 生成模型 · 平均显存使用量: 12 GB",
    "Iris-X 3.5 Medium · 生成模型 · 最大显存使用量: 11 GB",
    "— · 生成模型 · 常规显存使用量: 19 GB",
    "— · — · 常规显存使用量: 19 GB",
])
@pytest.mark.parametrize("original", [True, False])
def test_missing_label_or_different_metric_cannot_borrow_a_match(monkeypatch, subject, extra, original):
    ids = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: ids.extend(facts))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("img", 0): .99})
    item = _entry([extra, _READINGS[1]] if original else [extra])
    expected = subject == _NAMES[1] and original
    result = _search({"img": item}, f"请核读原图 {subject} 常规显存使用量")
    assert result == (_READINGS[1] if expected else "")
    assert ids == ([1] if expected else [])


@pytest.mark.parametrize("query", [
    "请列出各模型的常规显存使用量", "每个模型的显存用量", "查询所有模型的常规显存使用量",
    "各个模型的常规显存使用量分别是多少？", "常规显存使用量",
])
def test_generic_requests_still_return_all_matching_measurements(query, figures):
    assert sorted(_search(figures, query, limit=10).splitlines()) == sorted(_READINGS)


@pytest.mark.parametrize("query,indices", [
    ("Cedar.2 Mini 的常规显存使用量", [1, 4]),
    ("Cedar.2 Max 的常规显存使用量", [2, 3]),
    ("Cedar.2 Mini 的常规显存使用量，单位 MB", []),
    ("Cedar.2 Ultra 的常规显存使用量", []),
    ("生成模型的常规显存使用量", [1, 2]),
])
def test_one_line_usage_statement_does_not_lend_a_neighbouring_name(monkeypatch, query, indices):
    rows = [*_READINGS[:3], "Cedar.2 Max 的常规显存使用量为 14 GB。",
            "Cedar.2 Mini 常规显存使用量 13 GB。", "常规显存使用量为 12 GB。",
            "Cedar.2 Mini Q8 常规显存使用量 21 GB。"]
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("img", 0): .99})
    result = _search({"img": _entry(rows)}, "请核读原图 " + query)
    assert result.splitlines() == [rows[i] for i in indices]
    assert calls == indices


@pytest.mark.parametrize("query,indices", [
    ("Sun and Moon、Oak", [0, 3]), ("Sun、Moon", [1, 2]),
    ("Sun and Moon、Sun", [0, 1]), ("Sun、Oak、Moon", [1, 2, 3]),
])
@pytest.mark.parametrize("suffix", ["", " GB 图表 原图数值", " 官网图表 单位 GB"])
def test_conjunction_in_one_name_survives_a_list(query, indices, suffix):
    rows = [f"{name} · 语音模型 · 常规显存使用量: {i + 1} GB"
            for i, name in enumerate(["Sun and Moon", "Sun", "Moon", "Oak"])]
    assert _search({"img": _entry(rows)}, query + " 的显存使用量" + suffix).splitlines() == [rows[i] for i in indices]


@pytest.mark.parametrize("template", [
    "{condition}，Cedar.2 Mini 的常规显存使用量",
    "Cedar.2 Mini，{condition}，常规显存使用量",
    "常规显存使用量，{condition}，Cedar.2 Mini",
    "{condition}，常规显存使用量：Cedar.2 Mini",
    "Cedar.2 Mini 的常规显存使用量，{condition}",
])
@pytest.mark.parametrize("condition,ids", [
    ("限于语音模型", []), ("单位 MB", []), ("单位 GB", [1]), ("限于生成模型", [1]),
    ("限于生成模型，单位 MB", []),
])
def test_named_conditions_do_not_become_alternatives(template, condition, ids, monkeypatch):
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))
    query = "请核读原图 " + template.format(condition=condition)
    assert _search({"img": _entry(_READINGS)}, query) == (_READINGS[1] if ids else "")
    assert calls == ids


@pytest.mark.parametrize("end", ["，限样机。", "，来源是图片。", "；仅供参考。", "（样机）", "，限条件一、二"])
def test_restriction_on_a_plain_claim_cannot_swap_the_model_or_be_lost(monkeypatch, end):
    claim = "Cedar.2 Max 的常规显存使用量为 14 GB" + end
    items = {"mixed": _entry([claim, _READINGS[1]])}
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("mixed", 0): .99})
    for name, expected, ids in [("Mini", _READINGS[1], [1]), ("Max", claim, [0]), ("Ultra", "", [])]:
        calls.clear()
        assert _search(items, f"请核读原件 Cedar.2 {name} 常规显存使用量") == expected
        assert calls == ids


@pytest.mark.parametrize("title", ["便携终端", "中继器"])
@pytest.mark.parametrize("resource", ["显存", "系统内存"])
def test_inventory_prefix_does_not_become_part_of_a_usage_owner(title, resource):
    claim = f"{title}的{resource}使用量为 17 GB。"
    items = {"manual": _entry([claim])}
    for prefix in ("设备清单里", "配置列表中", "设备清单 "):
        assert _search(items, prefix + title + "的" + resource + "使用量") == claim
        assert not _search(items, prefix + "打印机的" + resource + "使用量")


@pytest.mark.parametrize("condition", ["双卡", "输入512", "生成256", "并发4", "上下文4096"])
@pytest.mark.parametrize("name,ids", [("Cedar.2 Mini", [0]), ("Cedar.2 Max", [1]), ("Cedar.2 Ultra", [])])
def test_load_filter_does_not_disable_subject_filter(monkeypatch, name, ids, condition):
    rows = [f"Cedar.2 {size} · {condition} · 常规显存使用量: {i + 12} GB" for i, size in enumerate(["Mini", "Max"])]
    rows += ["Cedar.2 Mini · 单卡 · 常规显存使用量: 19 GB"]
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))
    for request_text in (f"{name} {condition} 的常规显存使用量", f"{condition} {name} 显存用量"):
        calls.clear()
        assert _search({"img": _entry(rows)}, "请核读原件 " + request_text) == (rows[ids[0]] if ids else "")
        assert calls == ids


def test_names_with_internal_separators_are_preserved_inside_comparisons():
    labels = ["Rose、Iris", "Oak", "Rose", "Iris", "Sun and Moon", "Sun", "Moon"]
    rows = [f"{name} · 视觉模型 · 常规显存使用量: {i + 12} GB" for i, name in enumerate(labels)]
    for query in ("Rose、Iris 与 Oak", "Oak、Rose、Iris", "Rose、Iris 与 Oak 和 Sun and Moon"):
        selected = [rows[0], rows[1]] + ([rows[4]] if "Sun" in query else [])
        assert _search({"img": _entry(rows)}, query + " 的常规显存使用量").splitlines() == selected


@pytest.mark.parametrize("other", [
    "Cedar.2 Max 常规显存使用量为 14 GB、限样机",
    "Cedar.2 Max 的常规显存使用量约 14 GB",
    "Cedar.2 Max 的常规显存使用量为 14 GB*",
    "Cedar.2 Max · 生成模型 · 常规显存使用量：14 GB",
    "Cedar.2 Mini 的常规显存使用量为 13 GB，Cedar.2 Max 的常规显存使用量为 14 GB。",
])
def test_ambiguous_or_unparsed_neighbour_never_uses_a_different_label(other, monkeypatch):
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))
    items = {"mixed": _entry([other, _READINGS[1]])}
    assert _search(items, "请核读原图 Cedar.2 Mini 的常规显存使用量") == _READINGS[1]
    assert not _search(items, "请核读原图 Cedar.2 Ultra 的常规显存使用量")
    assert calls == [1]


@pytest.mark.parametrize("title,expected", [
    ("H100 双卡 Cedar.2 Mini", [0]), ("Cedar.2 Mini H100 双卡", [0]),
    ("H100 双卡 Cedar.2 Max", [1]), ("H100 双卡", [0, 1]),
    ("H100 双卡 Cedar.2 Ultra", []), ("B100 双卡 Cedar.2 Mini", [2]),
    ("H100 三卡 Cedar.2 Mini", []), ("H200 双卡", []),
])
def test_explicit_gpu_conditions_do_not_hide_or_replace_the_model(title, expected):
    rows = ["Cedar.2 Mini · H100 双卡 · 常规显存使用量: 17 GB",
            "Cedar.2 Max · H100 双卡 · 常规显存使用量: 19 GB",
            "Cedar.2 Mini · B100 双卡 · 常规显存使用量: 21 GB"]
    assert _search({"img": _entry(rows)}, title + " 的显存用量").splitlines() == [rows[i] for i in expected]


@pytest.mark.parametrize("note", [
    "测试数据", "实测资料", "数值 单位 来源", "原图 来源", "性能测试数据 来源",
    "官网图表 原图数值 单位 来源", "官网图表 数值 单位", "网页配图 具体模型 原图数值",
])
def test_requested_source_metadata_does_not_hide_an_explicit_subject(note, figures):
    q = "Cedar.2 Mini 常规显存使用量 " + note
    assert _search(figures, q) == _READINGS[1]
    assert not _search(figures, q.replace("Cedar.2", "Cedar.4"))
    assert not _search(figures, q + " 单位 MB")
    assert not _search(figures, q + " 仅限于语音模型")


def test_chart_metadata_keeps_original_verification_and_all_explicit_constraints(monkeypatch):
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))
    items = {"img": _entry(_READINGS)}
    query = "Cedar.2 Mini 常规显存使用量 官网图表 原图数值 单位 来源"
    assert _search(items, query + "，单位 GB") == _READINGS[1]
    for word in ("仅限官网图表", "来源是官网图表", "图表平均值", "官网图表 双卡", "官网图表，单位 MB"):
        assert not _search(items, query.replace("官网图表", word))
    assert not _search(items, query.removeprefix("Cedar.2 Mini "))
    assert calls == [1]


@pytest.mark.parametrize("target,limit,index", [
    ("Cedar.2 Mini", "", 1), ("语言模型", " Q4 量化", 4),
])
def test_comma_fields_may_share_a_chart_subject_but_distinct_requests_may_not(target, limit, index, monkeypatch):
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("img", 0): .99})
    items = {"img": _entry(_READINGS[:index + 1])}
    measure = "常规显存使用量" + limit + " 官网图表 原图数值 单位 来源"
    for parts in ((target, "单位 GB", measure), (measure, target, "单位 GB"), (target, measure, "单位 GB")):
        query = "，".join(parts)
        assert _search(items, query) == _READINGS[index]
        assert not _search(items, query.replace("GB", "MB"))
        assert not _search(items, query.replace("官网图表", "仅限官网图表"))
        assert not _search(items, query.replace(target, "未知机型"))
        assert not _search(items, query.replace("，", "；"))
    assert calls == [index] * 3


@pytest.mark.parametrize("suffix,expected", [
    ("GB 图表 原图数值", [0]), ("官网图表 数值 单位 MB", [1]), ("单位 GiB 原图数值 来源", [2]),
    ("GB 测试 图表", [0]), ("单位 GB，单位 MB", []), ("MB GB 图表", []),
    ("GB 平均值", []), ("单位 KB", []), ("1 GB", []), ("GB/s 图表", []),
])
def test_inline_chart_units_are_constraints_not_display_preferences(suffix, expected, monkeypatch):
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("a", 0): .99})
    rows = [f"Oriole Q5 · 语言模型 · 常规显存使用量: {x}" for x in ("7 GB", "8192 MB", "9 GiB")]
    for title in ("Oriole Q5 常规显存使用量", "语言模型，常规显存使用量 Q5 量化"):
        calls.clear()
        query = "请核读原件 " + title + " " + suffix
        assert _search({"a": _entry(rows)}, query).splitlines() == [rows[i] for i in expected]
        assert calls == expected


@pytest.mark.parametrize("name,expected", [
    ("Iris-X 3.5、Cedar.2 Mini", [0, 1]), ("Cedar.2 Mini 和 Iris-X 3.5", [0, 1]),
    ("Iris-X 4.5、Cedar.2 Mini", [0]), ("Cedar.2 Mini 以及 Iris-X 4.5", [0]),
    ("各模型", [0, 1]), ("生成模型、语言模型", [0, 1]), ("Iris-X 3.5、Oriole", [1]),
])
def test_shared_unit_uses_only_the_named_approved_readings(name, expected, monkeypatch):
    rows = ["Cedar.2 Mini · 语言模型 · 常规显存使用量: 17 GB",
            "Iris-X 3.5 · 生成模型 · 常规显存使用量: 19 GB",
            "Oriole · 生成模型 · 常规显存使用量: 8192 MB"]
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("a", 0): .99})
    items = {"a": _entry(rows)}
    query = f"请核读原图 {name} 的常规显存使用量"
    for suffix in (" GB 图表 原图数值", "，单位 GB", " 官网配图 数值 单位 GB"):
        calls.clear()
        assert _search(items, query + suffix).splitlines() == [rows[i] for i in expected]
        assert calls == expected
    for suffix in (" GiB 图表", " GB 图表，单位 MB", " GB 只看平均值"):
        assert not _search(items, query + suffix)
    assert not _search(items, name + "；常规显存使用量 GB 图表 原图数值")


@pytest.mark.parametrize("structured", [True, False])
@pytest.mark.parametrize("front", [True, False])
@pytest.mark.parametrize("label", ["H100 双卡", "双卡", "输入512", "生成256", "R9700 三卡", "并发4"])
def test_measurements_and_query_share_condition_removal(structured, front, label, monkeypatch):
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))

    def owner(name):
        return label + " " + name if front else name + " " + label

    reading = " · 生成模型 · 常规显存使用量: {} GB" if structured else " 的常规显存使用量为 {} GB。"
    rows = [owner(name) + reading.format(17 + i) for i, name in enumerate(["Iris-X 3.5 Medium", "Cedar.2 Mini"])]
    items = {"a": _entry([*rows, "Cedar.2 Mini 单卡的常规显存使用量为 21 GB。"])}
    for name, selected in [("Cedar.2 Mini", [1]), ("Iris-X 3.5 Medium", [0]), ("Cedar.2 Max", [])]:
        calls.clear()
        result = _search(items, "请核读原图 " + owner(name) + " 的常规显存使用量")
        assert result == (rows[selected[0]] if selected else "")
        assert calls == selected


@pytest.mark.parametrize("label", ["H100 双卡", "R9700 双卡", "双卡"])
def test_device_as_subject_still_supports_category_lookup(label, monkeypatch):
    rows = [f"{label} · 生成模型 · 常规显存使用量: 24 GB", f"{label} · 语音模型 · 常规显存使用量: 13 GB",
            "— · 生成模型 · 常规显存使用量: 28 GB"]
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))
    for device, expected in [(label.replace("双", "三"), []), (label, [0]), ("", [0])]:
        calls.clear()
        result = _search({"a": _entry(rows)}, f"请核读原图 {device} 生成模型的常规显存使用量")
        assert result == (rows[0] if expected else "")
        assert calls == expected


@pytest.mark.parametrize("join", ["、", " 和 ", " 与 ", "，", "；", " and "])
@pytest.mark.parametrize("hardware", [
    ("H100 双卡", "B100 双卡"), ("双卡", "三卡"), ("输入512", "输入1024"), ("并发4", "并发8"),
])
@pytest.mark.parametrize("front", [False, True])
@pytest.mark.parametrize("style", ["subject", "condition", "plain"])
@pytest.mark.parametrize("suffix", ["", " GB 图表 原图数值"])
def test_resource_names_keep_their_respective_devices_and_loads(join, hardware, front, style, suffix, monkeypatch):
    first, second = hardware
    names = ("Cedar.2 Mini", "Iris-X 3.5 Medium")
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("img", 0): .99})

    def group(name, condition):
        return f"{condition} {name}" if front else f"{name} {condition}"

    def reading(name, condition, value):
        if style == "plain":
            return f"{group(name, condition)} 的常规显存使用量为 {value} GB。"
        fields = f"{name} · {condition}" if style == "condition" else group(name, condition) + " · 生成模型"
        return f"{fields} · 常规显存使用量: {value} GB"

    prompt = "请核读原图 " + join.join(group(n, c) for n, c in zip(names, hardware, strict=True)) + " 的常规显存使用量" + suffix
    rows = [reading(names[0], second, 13), reading(names[1], first, 14),
            reading(names[0], first, 17), reading(names[1], second, 19)]
    assert not _search({"img": _entry(rows[:2])}, prompt)
    assert not calls
    assert _search({"img": _entry(rows)}, prompt).splitlines() == rows[2:]
    assert calls == [2, 3]


@pytest.mark.parametrize("name", ["Sun and Moon", "Rose、Iris", "东方和平", "Cedar 与 Sage"])
def test_qualifiers_do_not_split_registered_names_or_rebind_separate_lists(name):
    subjects = [name, "Oak"]
    devices = ["H100", "B100"]
    rows = [f"{subject} · {device} 双卡 · 常规显存使用量: {i + k + 12} GB"
            for i, subject in enumerate(subjects) for k, device in enumerate(devices)]
    for target, selected in [
        (f"{name} H100、Oak B100", [0, 3]),
        (f"H100 双卡 {name}、Oak", [0, 2]),
        (f"{name}、Oak，H100、B100", [0, 1, 2, 3]),
        (f"{name}、Oak，H100 和 B100", [0, 1, 2, 3]),
    ]:
        result = _search({"img": _entry(rows)}, target + " 的常规显存使用量")
        assert result.splitlines() == [rows[i] for i in selected]


@pytest.mark.parametrize("names", [
    ("Oriole 4.0 12B Instruct 017", "Cedar.2 Mini"), ("Qwen 6 3B Q4", "Iris-X 3.5 Medium"),
    ("Oak", "Qwen 6 13B Q4"), ("Mistral 3.1 12B Instruct 017", "Cedar.2 Mini"),
])
@pytest.mark.parametrize("conditions", [
    ("双卡", "三卡"), ("B100 双卡", "H100 双卡"), ("并发 4", "并发 8"), ("输入512", "输入1024"),
])
@pytest.mark.parametrize("pattern", [
    "{0} {1}、{2} {3} 的显存用量",
    "{1}，{0} 的显存用量；{3}，{2} 的显存用量",
    "{0}，{1}；{2}，{3} 的显存用量",
    "{1}，{0} 与 {3}，{2} 的显存用量",
    "显存用量：{0} {1} 和 {2} {3}",
])
def test_one_models_family_and_quantization_never_exclude_the_other_arm(names, conditions, pattern, monkeypatch):
    ids = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: ids.extend(facts))
    rows = [f"{name} {config} · 生成模型 · 常规显存使用量: {i + 12} GB"
            for i, (name, config) in enumerate(zip(names * 2, conditions[::-1] + conditions, strict=True))]
    query = "请核读原图 " + pattern.format(names[0], conditions[0], names[1], conditions[1])
    assert not _search({"img": _entry(rows[:2])}, query)
    assert not ids
    assert _search({"img": _entry(rows)}, query).splitlines() == rows[2:]
    assert ids == [2, 3]


@pytest.mark.parametrize("qualifier", ["并发4", "并发 4", "并发数为 4", "4并发"])
def test_final_digits_belong_to_the_model_before_explicit_concurrency(qualifier):
    rows = [f"{_NAMES[0]} {qualifier} · 语音模型 · 常规显存使用量: 17 GB",
            f"{_NAMES[0]} 并发8 · 语音模型 · 常规显存使用量: 23 GB"]
    item = {"img": _entry(rows)}
    assert _search(item, f"并发4 {_NAMES[0]} 的常规显存使用量") == rows[0]
    assert not _search(item, f"{_NAMES[0][:-1]}8 并发4 的常规显存使用量")


@pytest.mark.parametrize("join", ["、", " 和 ", "，", "；"])
@pytest.mark.parametrize("note", ["", "，单位 GB", "，限于生成模型"])
def test_known_reading_keeps_its_device_when_the_other_name_is_absent(join, note, monkeypatch):
    ids = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: ids.extend(facts))
    rows = [f"Cedar.2 Mini {device} · 生成模型 · 常规显存使用量: {i + 12} GB"
            for i, device in enumerate(["B100", "H100"])]
    item = {"img": _entry(rows)}
    query = f"请核读原图 Cedar.2 Mini H100{join}Cedar.3 Mini B100 的常规显存使用量{note}"
    assert _search(item, query) == rows[1]
    assert ids == [1]
    assert not _search(item, query + "，单位 MB")
    assert not _search(item, query + "，限于语言模型")
    assert ids == [1]


@pytest.mark.parametrize("device", ["", "B100 双卡 "])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("join", ["、", "，", " 和 ", "；", " 的显存用量；", " 的显存用量，", " 的显存用量 和 "])
def test_missing_subject_with_no_device_change_does_not_hide_a_supported_one(device, reverse, join, monkeypatch):
    names = [device + "Cedar.2 Mini", device + "Cedar.2 Ultra"]
    query = "请核读原件 " + join.join(reversed(names) if reverse else names) + " 的显存用量"
    ids = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: ids.extend(facts))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("img", 0): .99})
    rows = [device + r for r in _READINGS]
    items = {"img": _entry(rows)}
    for note in ("", "，单位 GB", "，限于生成模型", " GB 图表 原图数值"):
        ids.clear()
        assert _search(items, query + note) == rows[1]
        assert ids == [1]
    for note in ("，单位 MB", "，仅限于语音模型", " 单位 MB"):
        ids.clear()
        assert not _search(items, query + note)
        assert not ids


@pytest.mark.parametrize("join", ["、", "，", " 和 ", "；", " and "])
@pytest.mark.parametrize("first,second", [
    (" GB", " GB"), (" GB 官网图表 原图数值", ""), ("", " 单位 GB 图表 原图数值"),
])
@pytest.mark.parametrize("other", ["Iris-X 3.5 Medium", "Iris-X 3.5 Unknown"])
def test_individual_readings_check_each_inline_unit_and_device(join, first, second, other, monkeypatch):
    rows = [f"{name} {device} · 生成模型 · 常规显存使用量: {13 + i} GB"
            for i, (name, device) in enumerate([
                ("Cedar.2 Mini", "B100"), ("Iris-X 3.5 Medium", "H100"),
                ("Cedar.2 Mini", "H100"), ("Iris-X 3.5 Medium", "B100"),
            ])]
    ids = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: ids.extend(facts))
    items = {"img": _entry(rows)}
    expected = [2] if other.endswith("Unknown") else [2, 3]
    a = "Cedar.2 Mini H100 的常规显存使用量" + first
    b = other + " B100 的常规显存使用量" + second
    for pair in ((a, b), (b, a)):
        query = "请核读原图 " + join.join(pair)
        ids.clear()
        assert _search(items, query).splitlines() == [rows[i] for i in expected]
        assert ids == expected
        assert not _search(items, query.replace("GB", "MB", 1))
        assert ids == expected


@pytest.mark.parametrize("limit,expected", [
    ("排除 Q6", [1]), ("排除 Q4", [0, 1]), ("排除 Q4_K_M", [0]), ("不要量化 Q4_K", [0]),
    ("排除 Q6 和 Q4_K_M", []), ("只查 Q4_K_M", [1]), ("只查 Q6，排除 Q6", []),
    ("Q6", [0]), ("量化 Q4", []), ("量化为 Q6", [0]), ("只查 Q4_K_M 或 Q6", [0, 1]),
    ("精度 Q5_K", []), ("只看 Q4_K，排除 Q4_K_S", [1]),
])
@pytest.mark.parametrize("pattern", [
    "生成模型的常规显存使用量，{}", "{}，生成模型的常规显存使用量", "生成模型，{}，常规显存使用量",
])
@pytest.mark.parametrize("gpu", ["", "H100 双卡 "])
def test_quantization_is_a_constraint_not_a_second_subject(monkeypatch, limit, expected, pattern, gpu):
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("a", 0): .99})
    rows = [f"{gpu}{name} · 生成模型 · 常规显存使用量: {i + 15} GB"
            for i, name in enumerate(("Oriole 4.0 Q6", "Cedar.2 Mini Q4_K_M", "Cedar.2 Mini", "Iris-X 3.5 08"))]
    query = "请核读原图 " + gpu + pattern.format(limit)
    assert _search({"a": _entry(rows)}, query).splitlines() == [rows[i] for i in expected]
    assert calls == expected


@pytest.mark.parametrize("precision,expected", [
    ("Q6 量化", [0]), ("Q4_K 精度", [1]), ("Q4_K_M 或 Q6 量化", [0, 1]),
    ("Q8 量化", []), ("Q6 版本", []), ("Q6 量化 Q8", []), ("Q6 量化 平均值", []),
])
def test_precision_after_measure_must_be_proven_on_the_selected_row(monkeypatch, precision, expected):
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("a", 0): .99})
    rows = [f"{name} · 语言模型 · 常规显存使用量: {i + 10} GB"
            for i, name in enumerate(("Cedar.5 Q6", "Cedar.5 Q4_K_M", "Iris-X 08", "Oriole 4.0"))]
    query = f"语言模型常规显存使用量 {precision} 官网图表 具体模型 原图数值 单位"
    items = {"a": _entry(rows)}
    assert _search(items, query).splitlines() == [rows[i] for i in expected]
    assert not _search(items, query + "，单位 MB")
    assert not _search(items, query + "，排除 Q6 和 Q4_K_M")
    assert not _search(items, query.replace("语言模型", "语音模型"))
    assert calls == expected


@pytest.mark.parametrize("pattern,indices", [
    ("语言模型 Q4 量化 常规显存使用量 官网图表 具体模型 数值 单位 GB", [4, 5]),
    ("语言模型 Q4 精度的常规显存使用量", [4, 5]),
    ("语言模型，Q4 量化，常规显存使用量", [4, 5]),
    ("语言模型 量化 Q4 常规显存使用量", [4, 5]),
    ("语言模型 Q4 常规显存使用量", [4, 5]),
    ("Q4 语言模型 常规显存使用量", [4, 5]),
    ("语言模型 常规显存使用量 Q4 单位 GB", [4, 5]),
    ("Q4 量化 显存使用量 图表", [4, 5]),
    ("Q4 量化 显存使用量 图表 官网配图 名称 单位 数值", [4, 5]),
    ("语言模型 显存使用量 名称 数值 单位 GB Q4 量化", [4, 5]),
    ("Q4 量化 显存使用量 图表 官网配图 名称 单位 MB 数值", []),
    ("Q4 量化 显存使用量 图表 官网配图 服务器名称 单位 数值", []),
    ("Q4 常规显存使用量", [4, 5]),
    ("显存使用量 Q4", [4, 5]),
    ("Qwen 6 3B Q4 量化 常规显存使用量", [4]),
    ("Qwen 6 3B Q4 量化 常规显存使用量，排除 Q4", []),
    ("语言模型 Q4 量化 常规显存使用量 官网配图 数值 单位 MB", []),
    ("语言模型 Q4 量化 常规显存使用量，单位 GiB", []),
    ("Q4 量化 常规显存使用量，限于语音模型", []),
    ("语言模型 Q5 量化 常规显存使用量", []),
    ("未知模型 Q4 量化 常规显存使用量", []),
    ("语言模型 排除 Q4 常规显存使用量", []),
    ("语言模型 Q4 量化 常规显存使用量 Q5 量化", []),
    ("语言模型 Q4 量化 峰值显存使用量", []),
    ("Qwen 6 7B Q4 量化 常规显存使用量", []),
    ("Cedar.2 Mini Q4 量化 常规显存使用量", []),
    ("Q4 量化 显存占用率", []),
])
def test_precision_position_preserves_identity_units_and_approval(figures, pattern, indices):
    assert set(_search(figures, pattern).splitlines()) == {_READINGS[i] for i in indices}


@pytest.mark.parametrize("pattern", [
    "语言模型，单位 {unit}，Q4 量化 常规显存使用量 官网图表 具体模型 数值 单位",
    "语言模型，单位 {unit}，常规显存使用量 Q4 量化 官网图表 具体模型 数值 单位",
    "语言模型，单位 {unit}，常规显存使用量 官网图表 具体模型 数值 单位 Q4 量化",
    "单位 {unit}，语言模型 常规显存使用量 图表 单位 Q4 精度",
    "单位 {unit}，语言模型 Q4 量化 常规显存使用量",
    "单位 {unit}，Q4 量化 显存使用量 图表",
    "语言模型，单位为 {unit}，Q4 量化，常规显存使用量",
    "语言模型，Q4 精度 常规显存使用量，单位 {unit}",
])
def test_unit_position_does_not_become_a_model_or_drop_precision(monkeypatch, pattern):
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, facts: calls.extend(facts))
    rows = [f"{name} · 语言模型 · 常规显存使用量: {value}" for name, value in (
        ("Cedar Q4", "14 GB"), ("Cedar Q6", "11 GB"), ("Cedar Q4", "8192 MB"), ("Iris-X 04", "13 GB")
    )]
    items = {"chart": _entry(rows)}
    for unit, expected in (("GB", [0]), ("MB", [2]), ("GiB", [])):
        calls.clear()
        query = "请核读原图 " + pattern.format(unit=unit)
        assert _search(items, query).splitlines() == [rows[i] for i in expected]
        assert calls == expected
        assert not _search(items, query + "，单位 KB")
        assert not _search(items, query + "，排除 Q4")
        if "语言模型" in query:
            assert not _search(items, query.replace("语言模型", "图片模型"))
        if "官网图表" in query:
            assert not _search(items, query.replace("官网图表", "仅限官网图表"))
            assert not _search(items, query.replace("官网图表", "官网图表 单位 GiB"))


def test_a_whole_reading_label_owns_its_precision():
    rows = ["Cedar Q4 · 语言模型 · 常规显存使用量: 8 GB",
            "Cedar · 语言模型 Q4 · 常规显存使用量: 9 GB",
            "Cedar Q4 Lite · 语言模型 · 常规显存使用量: 10 GB"]
    items = {"x": _entry(rows)}
    for marker in ("", " 量化"):
        assert _search(items, f"Cedar Q4{marker} 常规显存使用量") == rows[0]
    assert _search(items, "Cedar Q4 Lite 常规显存使用量") == rows[2]


def test_unknown_precision_on_a_list_member_does_not_filter_its_neighbour():
    rows = ["Pine Q6 · 语言模型 · 常规显存使用量: 7 GB",
            "Cedar Q4 · 语言模型 · 常规显存使用量: 8 GB",
            "Q4 Cedar · 语言模型 · 常规显存使用量: 9 GB"]
    items = {"x": _entry(rows)}
    for name in ("Cedar Q5", "Unknown Q4"):
        assert _search(items, f"Pine Q6、{name} 常规显存使用量") == rows[0]
    assert _search(items, "Q4 Cedar 显存使用量") == rows[2]
    assert _search(items, "显存使用量 Q4 Cedar") == rows[2]


@pytest.mark.parametrize("condition", ["排除 Q6", "只查 Q6", "量化 Q4"])
def test_a_note_cannot_supply_the_requested_model_quantization(condition):
    rows = ["Cedar.2 Mini 的常规显存使用量为 13 GB，仅供参考，另有 Q6 和 Q4 可选。"]
    assert not _search({"i": _entry(rows)}, f"Cedar.2 Mini 的常规显存使用量，{condition}")


@pytest.mark.parametrize("phrase", [
    "仅用 MB", "以 MB 为单位", "只看平均用量", "平均值", "只看 Q6 量化", "仅统计 Q6", "只查量化为 Q6 的",
    "量化 Q8_0", "不包括 Q4", "仅限双卡", "只看峰值", "限制显存用量小于 8GB",
])
def test_unverified_conditions_are_not_absent_model_names(phrase, monkeypatch):
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: calls.extend(facts))
    items = {"a": _entry(_READINGS)}
    for question in [f"Cedar.2 Mini 的常规显存使用量，{phrase}", f"{phrase}，Cedar.2 Mini 的常规显存使用量"]:
        assert not _search(items, "请核读原件 " + question)
    assert not calls
