"""Bounded counterevidence for one source. None of these comparisons can approve a claim."""

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from itertools import combinations
import re

from vastarmorai_mcp_materials import markdown_tables
from vastarmorai_mcp_materials.knowledge_metrics import MEASUREMENT
from vastarmorai_mcp_materials.knowledge_readings import (
    comparison_parts, comparison_sentence, terminal_value, unambiguous_metric,
)

from .pipeline import bounds, constraints, table_readings


_CONTINUATION = re.compile(r"([:：=＝]) *\r?\n *(?=[+−-]?\d)")
_LINK = re.compile(r"(?:\s+(?:is|are|was|of)|为|是)$", re.I)


@dataclass(frozen=True, slots=True)
class _Reading:
    labels: tuple[str, ...]
    structured: bool
    number: Decimal | str
    unit: str
    column: tuple | None = None
    comparison: str = "="

    def _table_key(self):
        labels = tuple(filter(None, self.labels))
        if len(labels) > 1:
            yield "object" if self.structured else "flat", "table", (" ".join(labels[:-1]), labels[-1])

    def veto_keys(self):
        """Normalize complete labels for vetoes without inferring an omitted role."""
        if self.column is not None:
            yield from self.keys()
            return
        if self.structured:
            name, condition, metric, role = constraints.series_key(*self.labels)
            labels = name, ", ".join(condition), metric
        else:
            scope, target, role = constraints.caption_parts(" ".join(self.labels))
            labels = tuple("，".join((*scope, target)).split())
        canonical = _Reading(labels, self.structured, self.number, self.unit)
        for own, other, key in canonical.keys():
            if other == "table":
                continue
            yield (own, role), (other, role), key
            # Only the opposite side may omit its role. Two distinct explicit roles never match.
            if role:
                yield (own, None), (other, ""), key
            else:
                yield (own, ""), (other, None), key
        yield from self._table_key()

    def keys(self):
        """Emit (own form, counterpart form, shared labels). Never match two shortened keys."""
        if self.column is not None:
            if self.comparison != "=":
                return
            yield "table", "table", self.column
            if self.labels:
                yield "table", "object", self.labels
                yield "table", "flat", self.labels
            return
        labels = tuple(filter(None, self.labels))
        full = " ".join(labels)
        yield from self._table_key()
        if self.structured:
            mask = sum(1 << i for i, value in enumerate(self.labels) if value)
            # Each of the seven possible label layouts fixes which slots must agree.
            for other in range(1, 8):
                common = mask & other
                if common:
                    yield mask, other, tuple(v for i, v in enumerate(self.labels) if common & (1 << i))
        if self.structured:
            yield "object", "flat", full
            if len(labels) < 3:
                yield "object", "flat subset", full
        else:
            yield "flat", "flat", full
            yield "flat", "flat subset", full
            yield "flat", "object", full
            yield "flat", "object subset", full

        # A caption has no declared slots. Compare whole labels in their original
        # order and never generate arbitrary word combinations from a long sentence.
        if not self.structured and 3 < len(labels) <= 8:
            # Preserve compound names. A single extra qualifier in a short
            # caption can sit between an object's subject and metric.
            for i in range(len(labels)):
                yield "flat subset", "object", " ".join((*labels[:i], *labels[i + 1:]))
        elif len(labels) <= 3:
            for size in range(1, len(labels)):
                for subset in combinations(labels, size):
                    short = " ".join(subset)
                    if self.structured:
                        yield "object subset", "flat", short
                    else:
                        yield "flat subset", "object", short
                        yield "flat subset", "flat", short


def _decimal(number):
    try:
        return Decimal(number.replace("−", "-"))
    except InvalidOperation:
        # Extreme exponents remain comparable by spelling, without conversion via float.
        return number


def _line(line):
    # Whole tables need their headings and original cells. Never flatten a lone row.
    if "\t" in line:
        return None
    # Relax delimiters only for private comparisons. The saved spelling
    # remains authoritative for blind approval and exact human decisions.
    line = line.strip()
    if fields := comparison_parts(line):
        labels, number, unit = fields[:3], fields[3], fields[4]
    else:
        if assignment := terminal_value(line):
            label, unit, number = assignment
        else:
            # Retain the legacy implicit measurement grammar for a single
            # caption, without joining context from neighbouring sentences.
            caption = comparison_sentence(line)
            if not (match := MEASUREMENT.search(caption)):
                return None
            label = _LINK.sub("", caption[:match.start()].rstrip())
            if bounds.TRAILING.search(label) or label.endswith(("=", "≠", "等于")):
                return None
            number, unit = match[1], match[2]
        labels = tuple(label.split())
        if not labels:
            return None
    return _Reading(labels, bool(fields), _decimal(number), unit)


def table_rows(text):
    for key, labels, value, unit, comparison in table_readings.readings(text):
        yield _Reading(labels, False, _decimal(value) if labels else value, unit, key, comparison)


def table_and_prose(text):
    """Keep polarity checks, but never compare a typed terminal amount again without its heading."""
    rows = table_rows(text)
    if ("|" in text and "---" in text and (amount := MEASUREMENT.search(text))
            and (pair := markdown_tables.row(text))):
        rows = tuple(rows)
        if any(row.labels and row.column[2] == len(pair[1]) - 1 for row in rows):
            text = text[:amount.start()]
    return rows, text


def _readings(text):
    rows, text = table_and_prose(text)
    yield from rows
    text = _CONTINUATION.sub(r"\1 ", text)
    for line in re.split(r"[\r\n。！？；;]|(?<!\d)\.(?=\s|$)", text):
        if reading := _line(line):
            yield reading


def _tentative(text):
    """Keep a protected word ending unresolved until all slots are known."""
    if "为" not in text:
        return
    for line in text.splitlines():
        if "为" not in line or any(c in line for c in "=:＝：") or terminal_value(line):
            continue
        if value := terminal_value(line, anchored=True):
            label, unit, number = value
            if unit:
                try:
                    yield (label, unit), Decimal(number.replace("−", "-"))
                except InvalidOperation:
                    continue


def _anchored(candidates):
    """Index complete claims by flat label and unit, without guessing slot boundaries."""
    anchors, claims = {}, []
    for fact in candidates:
        row = _line(fact)
        if row and row.structured and row.unit and unambiguous_metric(row.labels):
            key = " ".join(row.labels), row.unit
            if anchors.setdefault(key, row.labels) != row.labels:
                anchors[key] = None
            if isinstance(row.number, Decimal):
                claims.append((fact, key, row.number))
    return anchors, claims


def remember(part, values):
    """Only keep interpretable machine readings inside the private checkpoint."""
    if part is None:
        return
    evidence = dict.fromkeys(part.get("_counter", ()))
    for value in values:
        if (next(_readings(value), None) or next(_tentative(value), None)
                or constraints.named_bounds(value, partial=True)):
            evidence[value] = None
    if evidence:
        part["_counter"] = list(evidence)


def _shares_labels(left, right):
    if left.structured != right.structured:
        caption, labeled = (left, right) if right.structured else (right, left)
        if caption.column is None and constraints.caption_overlap(
                " ".join(caption.labels), constraints.series_key(*labeled.labels)):
            return True
    elif not left.structured and left.column is None and right.column is None:
        scope, target, role = constraints.quantity_key(" ".join(left.labels))
        other, field, other_role = constraints.quantity_key(" ".join(right.labels))
        if scope and other and scope != other or role and other_role and role != other_role:
            return False
        if target == field:
            return True
        if scope or other:
            for spaced, compact in ((target, field), (field, target)):
                name, gap, metric = spaced.partition(" ")
                if gap and re.match(r"[\u4e00-\u9fff]", metric) and name + metric == compact:
                    return True
    return not set(left.veto_keys()).isdisjoint((y, x, key) for x, y, key in right.veto_keys())


def affected(fact, scope):
    """A damaged object can veto a flat reading only along whole label boundaries."""
    if not any(scope):
        return True
    known = _Reading(tuple(scope), True, "", "")
    for row in _readings(fact):
        matched = constraints.overlap(row.labels, scope) if row.structured else _shares_labels(known, row)
        if matched:
            return True
    for field, operator, number, unit in constraints.named_bounds(fact, partial=True):
        # A damaged value disputes the label of a bound, never its endpoint as an exact reading.
        row = _Reading(tuple(field.split()), False, number, unit, comparison=operator)
        if _shares_labels(known, row):
            return True
    return False


def _single(text):
    """A manual decision can overlap only one complete comparison in a single sentence."""
    sentence = comparison_sentence(text)
    if not sentence:
        return None
    reading = _line(sentence)
    if reading and reading.structured:
        return reading
    fields = constraints.named_bounds(sentence)
    if len(fields) > 1:
        return None
    if fields:
        label, operator, number, unit = fields[0]
        if operator != "=" or not reading:
            return _Reading(tuple(label.split()), False, _decimal(number), unit, comparison=operator)
    return reading


def same_reading_overlap(a: str, b: str) -> bool:
    """An equal reading with compatible labels may need human review."""
    if any(c in text for text in (a, b) for c in "\r\n\t"):
        return False
    left, right = _single(a), _single(b)
    if (not left or not right or left.comparison != right.comparison or left.number != right.number
            or left.unit and right.unit and left.unit != right.unit):
        return False
    return _shares_labels(left, right)


def conflicts(sources, candidates, *, grouped=True, retained=()):
    """Index only scopes requested by this original's proposed automatic readings."""
    candidates = tuple(candidates)
    proposed = [(text, row) for text in candidates for row in _readings(text)]
    wanted = {key for _, row in proposed for key in row.veto_keys()}
    limits = defaultdict(bounds.Interval)
    for _, row in proposed:
        if row.column is not None and isinstance(row.number, Decimal):
            limits[row.column, row.unit].include(row.number, row.comparison)
    if not wanted and not limits:
        return set()
    # Wait for the whole original or ZIP member. Retained pages paired with
    # omitted passages have already passed the ordinary checks separately.
    anchors, claims = _anchored(candidates) if grouped else ({}, [])
    numbers, values = defaultdict(set), defaultdict(set)

    def index(source, *, anchors_only=False):
        if anchors:
            for key, number in _tentative(source):
                if anchors.get(key):
                    values[key].add(number)
        for row in _readings(source):
            # A filtered proposal can still identify a competing slot layout.
            if anchors and row.structured:
                key = " ".join(filter(None, row.labels)), row.unit
                if key in anchors and anchors[key] != row.labels:
                    anchors[key] = None
            if anchors_only:
                continue
            if row.column is not None and isinstance(row.number, Decimal):
                if interval := limits.get((row.column, row.unit)):
                    interval.include(row.number, row.comparison)
            for own, other, label in row.veto_keys():
                key = other, own, label
                if key in wanted:
                    numbers[key, row.unit].add(row.number)
                    numbers[key, None].add(row.number)

    for source in sources:
        index(source)
    # A missing unit cannot rule out a conflict. Known different units alone
    # never connect two partial labels. Exact-label checks are separate.
    blocked = {text for text, row in proposed for key in row.veto_keys()
               for unit in ((row.unit, "") if row.unit else (None,))
               if (seen := numbers.get((key, unit))) and (len(seen) > 1 or row.number not in seen)}
    blocked.update(text for text, row in proposed if row.column is not None
                   and (limit := limits.get((row.column, row.unit))) and limit.empty())
    if anchors:
        for source in retained:
            index(source, anchors_only=True)
        blocked.update(fact for fact, key, number in claims if anchors[key]
                       and (seen := values.get(key)) and (len(seen) > 1 or number not in seen))
    return blocked
