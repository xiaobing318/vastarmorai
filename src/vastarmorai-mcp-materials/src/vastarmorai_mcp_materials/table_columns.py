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
_UNIT = re.compile(rf"{_SYMBOL}(?:\s*[/·*]\s*{_SYMBOL})*", re.I)
_ORDINAL = re.compile(r"第\s*\d+\s*(?=[^\W\d_])|(?<![a-z0-9])P\d{1,2}(?:\.\d+)?(?!\d)", re.I)


def _parts(name: str) -> tuple[str, str]:
    if note := _NOTE.search(name):
        return name[:note.start()].strip(), (note[1] or note[2]).strip()
    return name, ""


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
        unit = bool(_UNIT.fullmatch(note))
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
