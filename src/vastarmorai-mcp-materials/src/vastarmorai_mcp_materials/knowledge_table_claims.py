"""Conflict keys for complete, source-bound rows. Never infer a new public reading."""

import re
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from unicodedata import normalize

from . import knowledge_metrics as metrics, knowledge_readings, markdown_tables, table_columns
from .terms import _normalise


SUBJECT = re.compile(r"(?:产品|设备)?型号|机型|产品|设备|对象|sku|model|device", re.I)
MODE_TITLES = frozenset({"模式", "档位", "挡位", "工况", "条件", "mode", "condition"})
_START = {"起算点", "起算日", "起算时间"}
_ADDRESS = re.compile(r"([A-Z]{1,3})([1-9]\d{0,6})=")
_VALUE = re.compile(
    rf"({metrics.READING_NUMBER.pattern})\s*({metrics.MEASUREMENT_UNIT.pattern}|{table_columns.UNIT.pattern})?", re.I,
)
TERMINAL = re.compile(
    rf"(?<![a-z0-9_.+-])({metrics.READING_NUMBER.pattern})\s*({table_columns.UNIT.pattern})(?=\s*[。.!！]?\s*$)", re.I,
)


def unit_key(unit: str) -> str:
    """Only recognized compound units may ignore spaces around their operators."""
    unit = normalize("NFKC", unit)
    unit = _UNIT_NAMES.get(unit, unit)
    if " " in unit and table_columns.UNIT.fullmatch(unit):
        return re.sub(r" *([/·*]) *", r"\1", unit)
    return unit


_QUANTITY = re.compile(rf"(?<![a-z0-9_.-]){_VALUE.pattern}(?![a-z0-9]|\s*[/·*^×÷⁄∕])", re.I)
_UNIT_NAMES = {"瓦": "W", "千瓦": "kW", "伏": "V", "安": "A", "秒": "s", "毫秒": "ms"}


def number_key(value: str) -> Decimal | str:
    try:
        return Decimal(value.replace("−", "-"))
    except InvalidOperation:
        # An exponent outside Decimal's range must not abort retrieval.
        return value


def _quantity(number, unit):
    return number_key(number), unit_key(unit)


# A tagged field follows a complete quantity. Only an actual postfix can
# turn a unit symbol (e.g. A) into the operating point of a numeric model.
MODE_POSTFIX = re.compile(r"\s*(?:档位?|挡位?|模式|工况)(?!位|\s*[:=为是])")
_METRIC_START = re.compile(
    r"(?:^|[\W\d]|请问|查(?:询|找|一下|看)?|比较|给出|提供|告诉我|对比|[与和或及且的]|"
    r"(?:档位?|挡位?|模式|工况)(?:下|时)?)$"
)


@dataclass(frozen=True)
class Quantity:
    """A single number with a measured unit, bound to the longest original heading."""

    prefix: str
    value: tuple[Decimal | str, str]
    start: int
    end: int
    metric: str = ""

    def bind(self, title: str) -> "Quantity":
        metric, _ = table_columns.measurement_title(normalize("NFKC", title))
        key = metric.casefold()
        if (len(key) > len(self.metric) and self.prefix.endswith(key)
                and _METRIC_START.search(self.prefix[:-len(key)])):
            return replace(self, metric=key)
        return self

    def matches(self, number: str, unit: str) -> bool:
        return self.value == _quantity(number, unit)

    def names(self, title: str) -> bool:
        metric, _ = table_columns.measurement_title(normalize("NFKC", title))
        return bool(self.metric and self.metric == metric.casefold())


def _measurements(text: str):
    for match in _QUANTITY.finditer(text):
        unit = match[2]
        if unit and not (unit.casefold() == "s" and metrics.numeric_device(text, *match.span())):
            yield match


def lookup(query: str) -> tuple[Quantity, ...]:
    """Preserve each named quantity. Token counts and operating modes use other fields."""
    query = normalize("NFKC", query)
    selected = []
    lengths = None
    for match in _measurements(query):
        unit = match[2]
        if MODE_POSTFIX.match(query, match.end()):
            continue
        if unit.casefold() in ("k", "tokens", "token"):
            if lengths is None:
                lengths = metrics.token_lengths(query)
            if match.start() in lengths:
                continue
        before = metrics.VALUE_LINK_END.sub("", query[:match.start()]).casefold().rstrip()
        if not table_columns.is_load(before, unit):
            selected.append(Quantity(before, _quantity(match[1], unit), *match.span()))
    return tuple(selected)


def excluding_names(query: str, quantities: tuple[Quantity, ...], names) -> tuple[Quantity, ...]:
    """Exclude a model suffix only at its actual occurrence inside an approved name."""
    if not quantities:
        return ()
    text = _normalise(query)
    spans = []
    for name in names:
        label = _normalise(name)
        if label and label in text:
            spans.extend(m.span() for m in re.finditer(r"(?<![a-z0-9])" + re.escape(label) + r"(?![a-z0-9])", text))
    if not spans:
        return quantities

    def measured(q):
        if q.metric or metrics.VALUE_LINK_END.search(query, 0, q.start):
            return True
        end = len(_normalise(query[:q.end]))
        start = end - len(_normalise(query[q.start:q.end]))
        return not any(left <= start and end <= right and right - left > end - start for left, right in spans)

    return tuple(q for q in quantities if measured(q))


def compatible(lookup: Quantity, title: str, value: str, unit: str = "") -> bool:
    """A measured cell must match its column as well as its stated unit."""
    if not lookup.names(title):
        return False
    _, header = table_columns.measurement_title(normalize("NFKC", title))
    match = _VALUE.fullmatch(normalize("NFKC", value).strip())
    if not match:
        return False
    units = {symbol for symbol in (match[2], header, unit) if symbol}
    return bool(units) and all(lookup.matches(match[1], symbol) for symbol in units)


def text_context(quantities: tuple[Quantity, ...], source: str) -> str | None:
    """A flat line can prove one terminal reading, never a join across subjects."""
    text = knowledge_readings.comparison_sentence(normalize("NFKC", source))
    if not text or "," in text:
        return None
    if assignment := knowledge_readings.terminal_value(text):
        label, unit, value = assignment
    elif (match := metrics.MEASUREMENT.search(text) or TERMINAL.search(text)):
        label = text[:match.start()].rstrip()
        if not label or label[-1] in ":=<>!≤≥≠≈~±":
            return None
        value, unit = match.groups()
    else:
        return None
    # Two assignments can share a line without any punctuation. The
    # first subject is not a qualifier of the terminal reading.
    if "、" in label or any(_measurements(label)):
        return None
    label = _normalise(label)
    context = None
    for q in quantities:
        if not q.matches(value, unit):
            return None
        # A longer label such as rated power must not satisfy a shorter
        # field merely because both end with the same word.
        metric = q.metric or q.bind(label.rsplit(" ", 1)[-1]).metric or q.bind(label).metric
        if not metric or not label.endswith(metric) or not _METRIC_START.search(label[:-len(metric)]):
            return None
        prefix = label[:-len(metric)].rstrip()
        if context is not None and prefix != context:
            return None
        context = prefix
    return context


def _cells(fact: str, row: int):
    if "\t" not in fact:
        return markdown_tables.row(fact)
    lines = fact.splitlines()
    if len(lines) != 2:
        return None
    titles, fields = (line.split("\t") for line in lines)
    if len(titles) not in (2, 3) or len(titles) != len(fields):
        return None
    # An Excel row retains its physical addresses, including any gaps.
    cells = titles + fields
    addresses = [_ADDRESS.match(cell) for cell in cells]
    if not any(addresses):
        return titles, fields
    if not all(addresses):
        return None
    width = len(titles)
    columns = [address[1] for address in addresses]
    if (columns[:width] != columns[width:] or len(set(columns)) != width
            or len({address[2] for address in addresses[:width]}) != 1
            or int(addresses[0][2]) >= row or any(int(a[2]) != row for a in addresses[width:])):
        return None
    values = [cell[address.end():] for cell, address in zip(cells, addresses, strict=True)]
    return values[:width], values[width:]


def measurement(fact: str, row: int):
    """Require one named subject, at most one explicit condition and exactly one reading."""
    if type(row) is not int or row <= 0 or "\n" not in fact or not (cells := _cells(fact, row)):
        return
    labels, values = ([metrics.visual_key(normalize("NFKC", s)) for s in fields] for fields in cells)
    if len(labels) not in (2, 3) or any(v in ("", "—", "-") or ":" in v for v in labels + values):
        return
    subject = condition = title = field = ""
    temporal = False
    for label, value in zip(labels, values, strict=True):
        if SUBJECT.fullmatch(label):
            if subject:
                return
            subject = value
        elif label.lower() in MODE_TITLES or label in _START:
            if condition:
                return
            temporal = label in _START
            condition = value
        elif not title:
            title, field = label, value
        else:
            return  # Ignoring another dimension could associate values from different products.
    # A middle dot may multiply units. It must never introduce another label slot.
    if (not subject or not title or " · " in subject or " · " in condition
            or not (match := _VALUE.fullmatch(field.replace("−", "-")))):
        return
    metric, header = table_columns.measurement_title(title)
    header = unit_key(header)
    unit = unit_key(match[2]) if match[2] else header
    if (not re.fullmatch(r"[^\W\d_][\w -]*", metric)
            or not (metrics.MEASUREMENT_UNIT.fullmatch(unit) or table_columns.UNIT.fullmatch(unit))
            or header and header != unit):
        return
    duration = temporal and condition.endswith("起") and unit in {"年", "个月", "天"}
    return (f"{subject} · {condition or '—'} · {metric}", unit, match[1], True), duration


def bind_flat_labels(values, standalone, durations):
    """Join a flat label only if exactly one structured interpretation is possible."""
    aliases = {}

    def register(key, anchor):
        if key != anchor and key in values and aliases.setdefault(key, anchor) != anchor:
            aliases[key] = None

    for anchor in standalone:
        dataset, label, unit = anchor
        if " · " not in label:
            continue
        register((dataset, metrics.veto_key(label), unit), anchor)
        if anchor not in durations:
            continue
        subject, condition, metric = label.split(" · ")
        for prefix in ("", "自", "从", "自 ", "从 "):
            for start in ("", " "):
                for end in ("", " "):
                    key = dataset, f"{subject}{start}{prefix}{condition}{end}{metric}", unit
                    register(key, anchor)
    for key, anchor in aliases.items():
        if anchor:
            for number, facts in values[key].items():
                values[anchor].setdefault(number, set()).update(facts)
