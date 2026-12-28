"""Compare table fields for vetoes without collapsing empty or sparse columns."""

import re

from vastarmorai_mcp_materials import markdown_tables, table_columns
from vastarmorai_mcp_materials.knowledge_metrics import READING_NUMBER

from . import bounds, markdown


_ADDRESS = re.compile(r"([A-Z]{1,3})([1-9][0-9]{0,6})=")
_UNIT = re.compile(r"单位|units?", re.I)
_SUFFIX = re.compile(r"(.+?)[（(\[]([^()（）\[\]]+)[）)\]]")
_DIMENSION = re.compile(
    r"编号|编码|序号|标识|批次|型号|货号|工位|测点|对象|档位|挡位|模式|条件|工况|范围|环境|配置|并发|日期|时间戳"
    r"|^(?:设备|产品|版本|机型|平台|工位|记录|模型|量化|显卡|显卡数量|卡数"
    r"|gpu\s*(?:数量|卡数)|gpus?|cards?|(?:gpu|card) count)$"
    r"|\b(?:id|code|index|no|record|batch|model|sku|device|mode|condition|scope|setting|date|timestamp)\b", re.I,
)
_STATES = {
    word: (family, polarity)
    for family, positive, negative in (
        ("operation", ("开启", "已开启", "打开", "启用", "已启用", "on", "enabled"),
         ("关闭", "已关闭", "停用", "禁用", "已禁用", "off", "disabled")),
        ("support", ("支持", "已支持", "supported"), ("不支持", "未支持", "不受支持", "unsupported", "not supported")),
        ("compatibility", ("兼容", "compatible"), ("不兼容", "incompatible")),
        ("availability", ("可用", "available"), ("不可用", "unavailable")),
        ("test", ("通过", "合格", "pass"), ("未通过", "不通过", "不合格", "fail")),
        ("boolean", ("是", "有", "yes", "true"), ("否", "无", "no", "false")),
    )
    for polarity, words in (("positive", positive), ("negative", negative))
    for word in words
}


def _cells(line):
    cells = {}
    addresses = set()
    for index, value in enumerate(line.split("\t")):
        if match := _ADDRESS.match(value):
            index, row = match.groups()
            value = value[match.end():]
            addresses.add(row)
        else:
            addresses.add(None)
        if index in cells or len(addresses) > 1:
            return {}
        cells[index] = value.strip()
    return cells


def readings(text):
    """Index each field by its original column and all row labels, including explicit identifiers."""
    if "\n" not in text and "\r" not in text:
        return
    if "\t" in text:
        first, *lines = text.splitlines()
        titles = _cells(first)
        if (len(titles) >= 2 and len(set(titles.values())) == len(titles)
                and all(name and not READING_NUMBER.match(name) for name in titles.values())):
            yield from _readings(titles, map(_cells, lines))
    if "|" in text and "---" in text:
        # An omitted fragment may supply a complete table instead of individual row proofs.
        for _, left, right, heading in markdown.Reader("").rows(text, False, False):
            if heading and (pair := markdown_tables.row(text[slice(*heading)] + text[left:right])):
                # Keep literal cells positional. A value such as A7= is not an Excel address.
                yield from _readings(dict(enumerate(pair[0])), (dict(enumerate(pair[1])),))


def _readings(titles, rows):
    header = tuple(titles.items())
    units = [column for column, title in header if _UNIT.fullmatch(title)]
    for cells in rows:
        if (not cells or not cells.keys() <= titles.keys()
                or 0 in titles and cells.keys() != titles.keys()):
            continue
        dimensions, numbers, states = [], [], {}
        common = cells.get(units[-1], "") if units else ""
        for column, title in header:
            value = cells.get(column, "")
            if column in units:
                continue
            if _DIMENSION.search(title.replace("_", " ")):
                dimensions.append((column, value))
                continue
            if state := _STATES.get(value.casefold()):
                states[column] = state
                continue
            comparison, measured = bounds.split(value)
            number = READING_NUMBER.match(measured)
            suffix = measured[number.end():].strip() if number else ""
            if not number or suffix and (suffix[0].isdigit() or suffix[0] in ".,_+-−~:"):
                dimensions.append((column, value))
                continue
            label, unit = title, ""
            if match := _SUFFIX.fullmatch(title):
                label, unit = (field.strip() for field in match.groups())
            unit = suffix or unit or common
            # Token counts describe the test load. A rate such as PP (tokens/s) is a measurement.
            if table_columns.load_key(label, unit):
                dimensions.append((column, value))
                continue
            numbers.append((column, label, comparison, number[0], unit))

        # Unlabelled numbers next to explicit measurements may be identifiers or conditions.
        if not common and numbers and (states or any(unit for *_, unit in numbers)):
            numbers = [field for field in numbers if field[-1]]
            measured = states.keys() | {field[0] for field in numbers}
            dimensions = [(col, cells.get(col, "")) for col in titles if col not in measured]
        # A bare set of measurements cannot identify the same object across different rows.
        if not (states or numbers) or not any(value for _, value in dimensions):
            continue
        scope = tuple(dimensions)
        labels = " ".join(value for _, value in dimensions if value)
        for column, label, comparison, number, unit in numbers:
            yield (header, scope, column), (labels, label), number, unit, comparison
        # Capability and current operation are independent. Compare states only inside their field.
        for column, (family, polarity) in states.items():
            yield (header, scope, column, family), (), polarity, "", "="
