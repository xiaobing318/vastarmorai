"""A conservative subset of Excel display formats for manual uploads."""

from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP, localcontext
from functools import partial
import math
import re

from .knowledge_ooxml import MIME, REL, SHEET, enabled, require


# Keep only fields visible in the format. Calendar output uses an unambiguous
# component order even when Excel chooses a date separator from the locale.
_BUILTIN = {
    0: "general", 1: "0", 2: "0.00", 3: "#,##0", 4: "#,##0.00", 9: "0%", 10: "0.00%",
    14: "m/d/yy", 15: "d-mmm-yy", 16: "d-mmm", 17: "mmm-yy", 18: "h:mm am/pm", 19: "h:mm:ss am/pm",
    20: "h:mm", 21: "h:mm:ss", 22: "m/d/yy h:mm", 49: "@",
}
_DATE = (r"(?:y{2,4}[-/.]m{1,2}[-/.]d{1,2}|d{1,2}[-/.]m{1,3}[-/.]y{2,4}|m{1,2}[-/.]d{1,2}[-/.]y{2,4}"
         r'|y{2,4}"年"m{1,2}"月"d{1,2}"日"|d-mmm|mmm-yy)')
_TIME = r"h{1,2}:mm(?::ss)?(?: am/pm)?"


def _clock_seconds(value, clock):
    # Keep the full 128-character input plus the scale factor until the
    # single half-up rounding step at the smallest visible unit.
    unit = 1 if "ss" in clock else 60
    with localcontext(prec=134):
        if isinstance(value, datetime):
            elapsed = value.hour * 3600 + value.minute * 60 + value.second + Decimal(value.microsecond).scaleb(-6)
        else:
            elapsed = (value - int(value)) * 86400
        return int((elapsed / unit).to_integral_value(ROUND_HALF_UP)) * unit


def _calendar(value, *, mac, day, clock):
    if isinstance(value, datetime):
        origin = value.replace(hour=0, minute=0, second=0, microsecond=0)
        days = 0
    else:
        value = Decimal(value)
        if not 0 <= value < 3_000_000:
            return ""
        days = int(value)
        # In the 1900 system serial 60 denotes a nonexistent leap day.
        if day and not mac and days in {0, 60}:
            return ""
        origin = datetime(1904, 1, 1) if mac else datetime(1899, 12, 31)
        days -= int(not mac and days > 60)

    # A hidden clock cannot move a date. A clock alone wraps at midnight.
    seconds = _clock_seconds(value, clock) if clock else 0
    if not day:
        seconds %= 86400
    try:
        stamp = origin + timedelta(days=days, seconds=seconds)
    except OverflowError:
        return ""
    parts = []
    if day:
        iso = stamp.date().isoformat()
        parts.append(iso[5:] if day == "d-mmm" else iso[:7] if day == "mmm-yy" else iso)
    if clock:
        parts.append(stamp.time().isoformat(timespec="seconds" if "ss" in clock else "minutes"))
    return " ".join(parts)


def _number(value, *, grouping, places, percent):
    if isinstance(value, datetime):
        return ""
    with localcontext(prec=128, rounding=ROUND_HALF_UP):
        number = Decimal(value)
        if percent:
            number *= 100
        text = format(number, f"{',' if grouping else ''}.{len(places)}f")
    if places.endswith("#"):
        for _ in range(places.count("#")):
            text = text.removesuffix("0")
        text = text.removesuffix(".")
    return text + percent


def display(render, kind, value, hide_zeros):
    if kind == "d":
        if not re.fullmatch(r"\d{4}-\d\d-\d\d(?:T\d\d:\d\d(?::\d\d(?:\.\d{1,6})?)?)?", value):
            return ""
        try:
            stamp = datetime.fromisoformat(value)
        except ValueError:
            return ""
        return value if render is str else render(stamp)
    require(len(value) <= 128 and re.fullmatch(
            r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,4})?", value)
            and math.isfinite(float(value)), "工作表数值无效")
    return "" if hide_zeros and float(value) == 0 else render(value)


def _renderer(code, mac):
    if code in {"general", "@"}:
        return str
    if match := re.fullmatch(r"(#,##)?0(?:\.(0{0,15}#{0,15}))?(%?)", code):
        return partial(_number, grouping=match[1], places=match[2] or "", percent=match[3])
    if match := re.fullmatch(f"({_DATE})(?: ({_TIME}))?|({_TIME})", code):
        return partial(_calendar, mac=mac, day=match[1], clock=match[2] or match[3])
    # Includes ;;;, conditional sections, unsupported units and locale-dependent
    # formats. Suppress text as well: the fourth section can hide text.
    return None


def _index(value):
    require(re.fullmatch(r"[0-9]{1,5}", value) and int(value) < 65536, "工作表样式索引无效")
    return int(value)


def _group(root, name, child):
    groups = root.findall(SHEET + name)
    if not groups:
        return []
    group = groups[0]
    require(len(groups) == 1 and _index(group.get("count", str(len(group)))) == len(group)
            and all(node.tag == SHEET + child for node in group), "工作表样式表结构无效")
    return group


def styles(package, main, workbook):
    """Resolve each style once, including the default at cellXfs index zero."""
    props = workbook.findall(SHEET + "workbookPr")
    require(len(props) <= 1)
    mac = bool(props) and enabled(props[0].get("date1904"))
    paths = [path for role, path in package.checked.relations[main].values() if role == REL + "styles"]
    declared = [path for path, mime in package.checked.types.items() if mime == MIME + "spreadsheetml.styles+xml"]
    require(len(paths) <= 1 and paths == declared, "工作表样式表引用无效")
    if not paths:
        return [str]
    root = package.xml(paths[0])
    require(root.tag == SHEET + "styleSheet", "工作表样式表无效")
    require(root.find(f".//{SHEET}dxf/{SHEET}numFmt") is None, "工作表含动态数字格式，请先转换为静态值")
    codes = {}
    for node in _group(root, "numFmts", "numFmt"):
        key = _index(node.get("numFmtId", ""))
        code = node.get("formatCode")
        require(key not in codes and code is not None and len(code) <= 1024, "工作表数字格式无效或重复")
        codes[key] = code.lower()

    def number(node):
        key = _index(node.get("numFmtId", "0"))
        require(key < 164 or key in codes, "工作表数字格式缺失")
        return key

    renderers = {key: _renderer(code, mac) for key, code in (_BUILTIN | codes).items()}
    parents = [number(node) for node in _group(root, "cellStyleXfs", "xf")] or [0]
    result = []
    for node in _group(root, "cellXfs", "xf"):
        parent = _index(node.get("xfId", "0"))
        require(parent < len(parents), "工作表基础样式缺失")
        direct = renderers.get(number(node))
        base = renderers.get(parents[parent])
        apply = node.get("applyNumberFormat")
        # An ambiguous or disabled override must not turn hidden data into General.
        if not enabled(apply, "numFmtId" in node.attrib):
            direct = base if direct is not None else None
        elif apply is None and base is None:
            direct = None
        result.append(direct)
    return result or [renderers.get(parents[0])]


def resolve(formats, index):
    key = _index(index)
    require(key < len(formats), "工作表单元格样式缺失")
    return formats[key]
