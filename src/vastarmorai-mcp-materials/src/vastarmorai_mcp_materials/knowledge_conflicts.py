"""Read-only conflicts shared by manual retrieval and preview proof validation."""

from decimal import Decimal, InvalidOperation
from unicodedata import normalize

from . import knowledge_metrics as metrics
from .fragment_scope import frame_key, location
from .knowledge_readings import comparison_parts, terminal_value, unambiguous_metric


def _number(value: str) -> Decimal | str:
    try:
        return Decimal(value.replace("−", "-"))
    except InvalidOperation:
        # An exponent outside Decimal's range must not abort retrieval.
        return value


def _assignment(line: str) -> tuple[str, str, str, bool] | None:
    """Add a conflict alias for one affirmative terminal assignment. Keep the original key too."""
    if not ("=" in line or "为" in line or "＝" in line) or ":" in line or "：" in line:
        return None
    text = normalize("NFKC", line).replace("−", "-")
    parts = terminal_value(text)
    if not parts:
        return None
    label, unit, number = parts
    if unit:
        return label, unit, number, metrics.MEASUREMENT.fullmatch(f"{number} {unit}") is not None
    return None


def _measurement(line: str) -> tuple[str, str, str, bool] | None:
    """Compare unfamiliar or absent units only against a structured reading."""
    text = metrics.visual_key(normalize("NFKC", line)).replace("−", "-")
    label, _, reading = text.partition(":")
    if label and (number := metrics.READING_NUMBER.match(reading)):
        unit = reading[number.end():].strip()
        structured = metrics.is_reading(line)
        if unit or structured:
            # An arbitrary sentence after a number is not by itself a unit.
            complete = structured or metrics.MEASUREMENT.fullmatch(reading.rstrip("。.!！")) is not None
            return label, unit.rstrip("。.!！").rstrip() or unit, number[0], complete
    if (match := metrics.MEASUREMENT.search(text)) and (label := text[:match.start()].strip()):
        return label, match[2], match[1], True
    return None


def conflicts(entries: dict) -> set[tuple[str, str]]:
    """Only compare like-for-like statements with one differing terminal measurement."""
    values = {}
    standalone = set()
    keys = set()
    anchors = {}
    deferred = []

    def record(dataset, fact, line, measurement):
        label, unit, number, complete = measurement
        key = dataset, label, unit
        # A structured line carries its own labels even inside a paragraph.
        # A flat row may still depend on the heading.
        if complete and (line == fact or metrics.is_reading(line)):
            standalone.add(key)
        value = _number(number)
        choices = values.setdefault(key, {})
        choices.setdefault(value, set()).add(fact)

    for entry in entries.values():
        dataset = entry["dataset"]
        for part in entry["fragments"]:
            for fact in part.get("facts", ()):
                lines = fact.splitlines() if "\n" in fact and "\t" not in fact else ()
                for line in (fact, *lines):
                    if original := _measurement(line):
                        record(dataset, fact, line, original)
                        if " · " in original[0] and (fields := comparison_parts(line)):
                            # A flat sentence cannot distinguish competing slot boundaries.
                            # Keep the key used by the measurement index for the final lookup.
                            key = dataset, " ".join(filter(None, fields[:3])), fields[4]
                            anchor = fields[:3], metrics.veto_key(original[0]), original[1]
                            if anchors.setdefault(key, anchor) != anchor:
                                anchors[key] = None
                    if alias := _assignment(line):
                        record(dataset, fact, line, alias)
                    elif "为" in line and not any(c in line for c in "=:＝："):
                        if candidate := terminal_value(line, anchored=True):
                            deferred.append((dataset, fact, line, candidate))
    for dataset, fact, line, (label, unit, number) in deferred:
        anchor = anchors.get((dataset, label, unit))
        if anchor and unit and unambiguous_metric(anchor[0]):
            _, indexed_label, indexed_unit = anchor
            record(dataset, fact, line, (indexed_label, indexed_unit, number, False))
    # Look up legacy counterparts only after indexing all documents.
    for dataset, label, unit in standalone:
        choices = values[dataset, label, unit]
        # Distinct five-field readings cannot exchange words between subject
        # and condition. Only compare the flattened label with legacy text.
        alias = metrics.veto_key(label)
        legacy = values.get((dataset, alias, unit), {}) if alias != label else {}
        if len(choices) > 1 or legacy and (len(legacy) > 1 or next(iter(legacy)) not in choices):
            keys.add((dataset, label, unit))
            if legacy:
                keys.add((dataset, alias, unit))
    return {(key[0], fact) for key in keys for texts in values[key].values() for fact in texts}


def disputes(entries: dict) -> dict[tuple[str, int], set[str]]:
    """Scope a disputed reading's automatic abbreviation to the same physical frame."""
    exact = conflicts(entries)
    blocked = {}
    if not exact:
        return blocked
    for owner, item in entries.items():
        anchors = set()
        missing = []
        for index, part in enumerate(item["fragments"]):
            automatic = set(part.get("automatic", ()))
            for fact in part.get("facts", ()):
                conflict = (item["dataset"], fact) in exact
                if conflict:
                    blocked.setdefault((owner, index), set()).add(fact)
                if not conflict and fact not in automatic:
                    continue
                # Unknown labels cannot establish shared pixels across two fragments.
                frame = frame_key(part) if location(part.get("location", "")) else index
                fields = comparison_parts(fact)
                if not fields:
                    if fact in automatic and (plain := terminal_value(fact)):
                        label, unit, number = plain
                        missing.append((index, fact, (frame, label, _number(number), unit)))
                    continue
                subject, condition, metric, number, unit = fields
                if not subject or not metric or not unit:
                    continue
                key = frame, (subject, metric), _number(number), unit
                if conflict and condition:
                    anchors.add(key)
                    anchors.add((frame, f"{subject} {metric}", _number(number), unit))
                elif not condition and fact in automatic:
                    missing.append((index, fact, key))
        for index, fact, key in missing:
            if key in anchors:
                blocked.setdefault((owner, index), set()).add(fact)
    return blocked
