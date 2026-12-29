"""Recognize column labels without treating a leading data row as a heading."""

import re
from unicodedata import normalize


_FIELD = re.compile(
    r"(?:编号|序号|型号|名称|日期|时间|记录|说明|备注|内容|数值|单位|"
    r"(?<![a-z])(?:id|sku|model|name|date|time|description|notes?|value|units?))$", re.I,
)
_COLUMN = re.compile(
    r"地点|位置|工位|站点|测点|机组|机台|产线|机架|仓库|库存|设备|模式|档位|挡位|状态|"
    r"place|location|position|site|station|warehouse|stock|device|mode|status", re.I,
)
_NOTE = re.compile(r"\(([^()]+)\)$|\[([^\[\]]+)\]$")
_SYMBOL = (
    r"(?:[fpnuμmcdhkgt]?(?:s|m|g|l|W|Wh|V|A|Ah|Hz|Pa|N|J|Ω)|[kmgtpe]?i?B|"
    r"°[CF]?|K|%|‰|dB|rpm|fps|tokens?|min|h|"
    r"摄氏度|华氏度|毫秒|秒|分钟|小时|毫米|厘米|米|千米|毫升|升|克|千克|瓦|千瓦|伏|安|次|个)(?:\^?[23])?"
)
UNIT = re.compile(rf"{_SYMBOL}(?:\s*[/·*]\s*{_SYMBOL})*", re.I)
_ORDINAL = re.compile(r"第\s*\d+\s*(?=[^\W\d_])|(?<![a-z0-9])P\d{1,2}(?:\.\d+)?(?!\d)", re.I)


def _parts(name: str) -> tuple[str, str]:
    if note := _NOTE.search(name):
        return name[:note.start()].strip(), (note[1] or note[2]).strip()
    return name, ""


def measurement_title(name: str) -> tuple[str, str]:
    """A duration count can carry its unit in the title even when cells are just numbers."""
    title, unit = _parts(name)
    if not unit and (count := re.fullmatch(r"(.+?)(年|月|天)数", title)):
        return count[1].strip(), "个月" if count[2] == "月" else count[2]
    return title, unit


_TOKEN_COUNT = re.compile(r"(?:[km]\s*)?(?:tokens?|词元|令牌)", re.I)
_LOAD_LENGTH = re.compile(
    r"pp|tg|ctx|n[ _-](?:prompt|gen|ctx)|上下文|context"
    r"|(?:输入|生成|输出|提示词|上下文)\s*(?:长度|容量|(?:tokens?|令牌|词元)\s*(?:数|数量|长度)?)"
    r"|(?:input|prompt|generation|output|context|ctx)[ _-]+(?:length|len|size|tokens?(?:[ _-]+count)?)",
    re.I,
)
_LOAD_ROLE = re.compile(r"输入|生成|输出|提示词|input|prompt|generation|output", re.I)


def load_key(label: str, unit: str) -> str:
    """Identify a token count used as a workload condition, never a rate or an electrical reading."""
    count = _TOKEN_COUNT.fullmatch(unit)
    if not ((not unit or count) and _LOAD_LENGTH.fullmatch(label) or count and _LOAD_ROLE.fullmatch(label)):
        return ""
    if re.match(r"pp|n[ _-]prompt|输入|提示词|input|prompt", label, re.I):
        return "pp"
    if re.match(r"tg|n[ _-]gen|生成|输出|generation|output", label, re.I):
        return "tg"
    return "ctx"


_LOAD_SUFFIX = re.compile(rf"(?<![a-z])(?:{_LOAD_LENGTH.pattern}|{_LOAD_ROLE.pattern})$", re.I)


def is_load(prefix: str, unit: str) -> bool:
    label = _LOAD_SUFFIX.search(prefix)
    return bool(label and load_key(label[0], "tokens" if unit.casefold() == "k" else unit))


def load_term(title: str, value: str, common: str) -> str | None:
    """Return a labelled count, an empty match for incompatible units, or None for ordinary columns."""
    name, unit = _parts(normalize("NFKC", title).strip())
    match = re.fullmatch(r"(\d+)\s*(.*)", normalize("NFKC", value).strip())
    if not match:
        return None
    if match[2].casefold() == "k" and not (unit or common):
        return None  # The ordinary query grammar already handles explicit 2K, 8K, etc.
    unit = match[2] or unit or common
    key = load_key(name, unit)
    if not key:
        # Do not let the generic parser read the rate in "PP 23 tokens/s" as an input of 23.
        return "" if unit and (_LOAD_LENGTH.fullmatch(name) or _LOAD_ROLE.fullmatch(name)) else None
    scale = unit[:1].casefold()
    if scale == "m":
        return ""  # No million-token shorthand in the query grammar.
    return f"{key} {match[1]}" + ("k" if scale == "k" else "")


def heading(labels: list[str], sample: list[str] | None = None) -> bool:
    """Allow numbered dimensions and percentile labels, but not values such as 24 W or Q500."""
    labels = [normalize("NFKC", name).strip() for name in labels]
    if not labels or len({name.casefold() for name in labels}) != len(labels):
        return False
    # The next row can rule out a header when the first column continues a numbered series.
    if sample and re.search(r"\d", labels[0]):
        form = re.sub(r"\d+", "#", labels[0].casefold())
        if form == re.sub(r"\d+", "#", sample[0].strip().casefold()):
            return False
    named = False
    for i, name in enumerate(labels):
        stem, note = _parts(name)
        unit = bool(UNIT.fullmatch(note))
        if note and sample and i < len(sample):
            other, suffix = _parts(normalize("NFKC", sample[i]).strip())
            if suffix and stem.casefold() == other.casefold():
                return False
            # A repeated name-with-annotation pattern may encode variants or sizes.
            # A unit-like abbreviation in this column cannot establish a header by itself.
            if suffix and any(c.isalpha() for c in other):
                unit = False
        if (not any(c.isalpha() for c in stem) or re.search(r"[。！？.!?]$", name)
                or re.search(r"\d", _ORDINAL.sub("", stem))):
            return False
        # P1 can be an identifier. An ordinal alone never establishes a header.
        named |= bool(unit or _FIELD.search(stem) or len(labels) > 1 and _COLUMN.fullmatch(stem))
    return named


def statement(text: str) -> bool:
    """An individual sentence in a one-column file can be read without borrowing a heading."""
    value = re.sub(r"^[A-Z]{1,3}\d+=", "", text).strip()
    if "\t" in value or not any(c.isalpha() for c in value) or not re.search(r"[。！？.!?]$", value):
        return False
    return not re.fullmatch(r"(?:[+−-]?\d+(?:\.\d+)?\s*[A-Za-zμ°℃℉%/²³]*|[A-Za-z]+[-_]?\d+)", value[:-1])
