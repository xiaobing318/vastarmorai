"""Match explicit chart readings to their native series before considering any objections."""

from collections import defaultdict
from decimal import Decimal, InvalidOperation
import re

from vastarmorai_mcp_materials import knowledge_metrics as metrics
from vastarmorai_mcp_materials.knowledge_readings import comparison_parts

from . import bounds


_STATISTICS = {
    "minimum": re.compile(r"最小|最低|下限|(?<![a-z/])min(?:imum)?(?![a-z])"),
    "median": re.compile(r"中位|(?<![a-z])(?:median|p50)(?![a-z0-9])"),
    "maximum": re.compile(r"最大|最高|峰值|上限|(?<![a-z])max(?:imum)?(?![a-z])"),
}


def statistics(text):
    label = text.casefold()
    return {key for key, pattern in _STATISTICS.items() if pattern.search(label)}


def _series_labels(records, groups):
    """Recognize this chart's labels, including series unknown to the general query parser."""
    for field in ("model", "gpu", "quantization", "category", "split", "mode"):
        values = {i: " ".join(records[i][field].casefold().split()) for group in groups.values() for i in group}
        names = set(values.values()) - {""}
        if names:
            # Prefer a complete legend entry over a shorter name inside it.
            alternatives = "|".join(map(re.escape, sorted(names, key=lambda name: (-len(name), name))))
            if field == "gpu":
                pattern = re.compile(r"(?:(?<![a-z0-9])|(?<=\dx))(?:" + alternatives + r")(?:(?![a-z0-9])|(?=x\d))")
            else:
                pattern = re.compile(r"(?<![a-z0-9])(?:" + alternatives + r")(?![a-z0-9])")
            yield field, values, pattern


def _matching(records, groups, series, label):
    normalized = " ".join(label.casefold().split())
    named = []
    conditions = normalized
    for field, values, pattern in series:
        if found := set(pattern.findall(normalized)):
            named.append((values, found))
            if field == "gpu":
                # A custom GPU name can end in a digit. Parse its adjacent card
                # multiplier only after matching the full name against this legend.
                conditions = pattern.sub("gpu", conditions)
    query = metrics.conditions(conditions)
    if not (named or query.devices or query.models or query.fields):
        return []
    return [i for group in groups.values() for i in group
            if all(values[i] in found for values, found in named) and query.matches(records[i])]


def _compatible(row, statistic, number, operator):
    interval = bounds.Interval()
    interval.include(number, operator)
    if statistic:
        interval.include(Decimal(str(row[statistic])), "=")
    else:
        interval.include(Decimal(str(row["minimum"])), ">=")
        interval.include(Decimal(str(row["maximum"])), "<=")
    return not interval.empty()


def objections(records, readings, disputed=()) -> tuple[set[int], set[int]]:
    """Repeated native identities and explicit contrary pixel readings are vetoes only."""
    groups = defaultdict(list)
    disputes, unresolved = set(), set()
    for index, row in enumerate(records):
        if (not metrics.valid_record(row) or row["metric"] not in metrics.METRICS
                or row["channel"] not in metrics.CHANNELS):
            disputes.add(index)
        else:
            groups[metrics.identity(row)].append(index)
    for indices in groups.values():
        if len({metrics.reading(records[i]) for i in indices}) > 1:
            disputes.update(indices)
    if not readings and not disputed:
        return disputes, unresolved - disputes
    series = tuple(_series_labels(records, groups))
    for scope in disputed:
        # Malformed numeric observations can withhold a reading, never supply one.
        unresolved.update(_matching(records, groups, series, " ".join(scope)))
    for line in readings:
        if parts := comparison_parts(line):
            label, number, unit = " ".join(parts[:3]), parts[3], parts[4]
        elif match := metrics.MEASUREMENT.search(line):
            label, number, unit = line[:match.start()].strip(), match[1], match[2]
        else:
            continue
        matched = _matching(records, groups, series, label)
        if not matched:
            continue
        # Unlabelled chart marks can represent another series. A vote cannot rescue a
        # contradiction when none of the corresponding records admits this value.
        try:
            measured = Decimal(number.replace("−", "-"))
        except InvalidOperation:
            disputes.update(matched)
            continue
        metric = parts[2] if parts and parts[2] else label
        names = statistics(metric)
        statistic = next(iter(names)) if len(names) == 1 else None
        suffix = bounds.TRAILING.search(label.rstrip(" :："))
        op = bounds.operator(suffix[0]) if suffix else "="
        possible = [i for i in matched if (not unit or unit == metrics.METRICS[records[i]["metric"]][1])
                    and _compatible(records[i], statistic, measured, op)]
        if not possible:
            disputes.update(matched)
        elif not statistic:
            # A range cannot establish which statistic an unqualified figure represents.
            unresolved.update(i for i in possible if records[i]["minimum"] != records[i]["maximum"])
    return disputes, unresolved - disputes
