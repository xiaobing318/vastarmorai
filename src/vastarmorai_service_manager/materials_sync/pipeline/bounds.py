"""Canonical comparisons and intersections for counterevidence only."""

from dataclasses import dataclass
from decimal import Decimal
import re


_OPERATORS = {
    term: operator
    for operator, terms in (
        ("<=", ("不超过", "不大于", "不高于", "不多于", "至多", "最多", "小于等于", "小于或等于", "≤", "<=", "＜＝")),
        (">=", ("不低于", "不小于", "不少于", "至少", "最少", "大于等于", "大于或等于", "≥", ">=", "＞＝")),
        ("<", ("小于", "低于", "少于", "<", "＜")),
        (">", ("大于", "高于", "超过", "多于", ">", "＞")),
    )
    for term in terms
}
COMPARISON = re.compile("|".join(_OPERATORS))
TRAILING = re.compile(f"(?:{COMPARISON.pattern})$")
RELATION = re.compile(
    rf"(?:{COMPARISON.pattern}|等于|为|[:：=＝]|(?<!\s)\s|(?<=[\u3400-\u4dbf\u4e00-\u9fff])(?=[+−.\d-]))"
)


def operator(term):
    return _OPERATORS[term]


def split(value):
    if mark := COMPARISON.match(value):
        return operator(mark[0]), value[mark.end():].lstrip()
    return "=", value[1:].lstrip() if value.startswith(("=", "＝")) else value


@dataclass(slots=True)
class Interval:
    lower: tuple[Decimal, bool] | None = None
    upper: tuple[Decimal, bool] | None = None

    def include(self, number, comparison):
        # At equal endpoints the strict constraint wins in either direction.
        if comparison in ("=", ">", ">="):
            limit = (number, comparison == ">")
            self.lower = max(self.lower, limit) if self.lower else limit
        if comparison in ("=", "<", "<="):
            limit = (number, comparison != "<")
            self.upper = min(self.upper, limit) if self.upper else limit

    def empty(self):
        if self.lower is None or self.upper is None:
            return False
        low, exclusive = self.lower
        high, inclusive = self.upper
        return low > high or low == high and (exclusive or not inclusive)
