"""Conservative comparison views. These never generate or approve a reading."""

import re

from . import knowledge_metrics as metrics
from .terms import _normalise


_SOURCE = re.compile(
    r"^(?:[只仅]?(?:看|查(?:询)?)\s*)?"
    r"(?:(?:按|根据|从|在)?\s*(?:后台录入|网页|官网|录入)(?:资料|的)?\s*)?"
    r"(?:(?:按|根据|从|在)?\s*(?:配图|原图|图表|图)(?:中|里|上)的?)?\s*"
)
_JOIN = r"(?:以及|和|与|、|,)"
_ALTERNATIVES = re.compile(rf"(?:{_JOIN}|\s(?:and|vs\.?)\s)\s*")
_ONLY_JOINS = re.compile(rf"(?:(?:{_JOIN}|and|vs\.?)\s*)+")
_QUESTION = re.compile(r"(?:分别|各自|各)?(?:是|为|有)?(?:多少|几(?:个|种)?|有哪些|是什么)?(?:呢|吗)?[。?!]*")
_FORMAT = re.compile(r"(?:按原文(?:回答|列出)|(?:不要|不用)(?:返回|列出|补充)其他[^a-z0-9,;。?!]*)[。?!]*")
_USAGE = metrics.READING_USAGE
_METADATA = re.compile(rf"(?:{metrics.TEST_MATERIAL}|原图|数值|单位|来源)")
_CHART_METADATA = re.compile(r"(?:(?:官网|网页)?(?:图表|配图)|原图数值|具体模型|名称)")
_ALL_MODELS = re.compile(r"(?:各个?|各种|不同|每个|每种|全部|所有)?模型")

_PLAIN_USAGE = re.compile(rf"((?:常规)?{_USAGE.pattern})\s*[:为是=]?\s*$")
_END_CLAIM = re.compile(r"[,;。?!、(\[]")


def resource_parts(text: str) -> tuple[str, ...] | None:
    """Identify a single reading. A following note stays part of the original evidence."""
    if " · " in text:
        parts = metrics.reading_parts(text) or comparison_parts(text)
        if not parts:
            return None
        # Hardware can share the subject column with the model name. The
        # caller checks device and workload against the complete reading.
        return _without_hardware(_normalise(parts[0])) or parts[0], *parts[1:]
    if "用量" not in text or any(ch in text for ch in "\r\n\t"):
        return None
    claim = _normalise(text)
    if not (usage := _USAGE.search(claim)):
        return None
    if _USAGE.search(claim, usage.end()):
        return None
    end = _END_CLAIM.search(claim, usage.end())
    if not (value := metrics.MEASUREMENT.search(claim, usage.end(), end.start() if end else len(claim))):
        return None
    if not (title := _PLAIN_USAGE.search(claim, 0, value.start())):
        return None
    name = claim[:title.start()].strip().removesuffix("的").strip()
    return _without_hardware(name), "", title[1], value[1], value[2]


def ambiguous_usage(text: str) -> bool:
    """Do not retry an unbound usage claim under the less restrictive resource matcher."""
    return ("用量" in text and not any(ch in text for ch in "\r\n\t")
            and bool(_USAGE.search(_normalise(text))))


def _without_hardware(text: str) -> str:
    return " ".join(re.sub(metrics.GPU_PATTERN, " ", metrics.reading_identity(text)).split())


def resource_question(query: str) -> str:
    """Remove syntax, leaving hardware and load checks to their original matcher."""
    query = metrics.requested_test(_SOURCE.sub("", metrics.requested_test(query)))
    return _USAGE.sub(r"\1用量", _without_hardware(query))


ReadingGroups = tuple[tuple[str, dict[str, set]], ...]
_GROUP = re.compile(_ALTERNATIVES.pattern + "|;")


def _hint_units(text: str, *, named: bool = True) -> tuple[str, ...] | None:
    """Recognize a complete chart suffix. Keep every explicit unit as a constraint."""
    words = text.split()
    units = []
    i = 0
    while i < len(words):
        word = words[i]
        i += 1
        if _METADATA.fullmatch(word) or named and _CHART_METADATA.fullmatch(word):
            continue
        if named and i < len(words) and re.fullmatch(metrics.TEST_MATERIAL, word + words[i]):
            i += 1
        elif named and metrics.MEASUREMENT_UNIT.fullmatch(word):
            units.append(word)
        else:
            return None
    return tuple(units) if words else None


def manual_source_references(text: str) -> str:
    """Ignore chart hints only in a complete usage suffix of an explicit knowledge request."""
    def reference(clause: str) -> str:
        if "官网" not in clause:
            return clause
        # Only a second measure establishes another reading. A separate
        # request such as “和官网图表对照” must keep its source.
        usages = list(_USAGE.finditer(clause))
        keep, start = [], 0
        for i, usage in enumerate(usages):
            precision = metrics.USAGE_PRECISION.match(clause, usage.end())
            end = precision.end() if precision else usage.end()
            stop = len(clause)
            if i + 1 < len(usages):
                stop = usages[i + 1].start()
                if join := _GROUP.search(clause, end, stop):
                    stop = join.start()
            if not precision and (tail := metrics.TRAILING_PRECISION.search(clause, end, stop)):
                stop = tail.start()
            if _hint_units(clause[end:stop]) is not None:
                keep.append(clause[start:end])
                start = stop
        return " ".join([*keep, clause[start:]])

    return " ".join(reference(clause) for clause in re.split("[,;。?!]", _normalise(text)))


def _separate_fields(clause: str, labels: tuple[str, ...], quantified: bool) -> str:
    """A comma can separate the name, unit and measure. A semicolon starts a new request."""
    if not (usage := _USAGE.search(clause)) or _USAGE.search(clause, usage.end()):
        return clause
    end = clause.find(",", usage.end())
    end = len(clause) if end < 0 else end
    units = _hint_units(clause[usage.end():end].strip().rstrip("。?!"))
    if units is None:
        return clause

    def named(field: str) -> bool:
        name = resource_question(field.strip())
        return bool(_ALL_MODELS.fullmatch(name)) or any(_listed(name, labels))

    # Preserve lists and punctuation inside complete names. Only identify
    # the request here. Each row must still pass resource_matches below.
    prefix = clause[:usage.start()].strip().removesuffix("常规").strip().removesuffix("的")
    if not (quantified and not prefix.rsplit(",", 1)[-1].strip()
            or named(prefix) or any(named(field) for field in clause.split(","))):
        return clause
    return clause[:usage.end()] + "".join(",单位 " + u for u in units) + clause[end:]


def resource_query(query: str, scope: metrics.Conditions, labels: tuple[str, ...],
                   quantified: bool = False) -> tuple[str, ReadingGroups]:
    """Keep the local subject of each varying hardware or load condition before stripping it."""
    varied = {k for k, values in dict(scope.fields, gpu=scope.devices).items() if len(values) > 1}
    if labels or "模型" in query or quantified:
        query = ";".join(_separate_fields(clause, labels, quantified and ";" not in query)
                         for clause in query.split(";"))
    if not _GROUP.search(query):
        return resource_question(query), ()
    # Some complete names contain a conjunction or list separator.
    internal = set()
    for name in labels:
        if _GROUP.search(name):
            for match in re.finditer(re.escape(name), query):
                internal.update(range(*match.span()))
    # Try complete clauses first. In "device, name; device, name" a
    # comma separates properties, whereas a semicolon separates requests.
    separators = [m for m in _GROUP.finditer(query) if m.start() not in internal]
    splits = ([m.span() for m in separators if m[0].strip() == ";"],
              [m.span() for m in separators if m[0].strip() != ","],
              [m.span() for m in separators])
    # Names remain alternatives even when the hardware is shared or absent.
    for cuts in splits if varied else splits[-1:]:
        if not cuts:
            continue
        groups, words = [], []
        start = 0
        for end, following in [*cuts, (len(query), len(query))]:
            part, start = query[start:end].strip(), following
            name = resource_question(part)
            words.append(name)
            dimensions = metrics.conditions(part).dimensions() if varied else {}
            fields = {k: dimensions[k] for k in varied if dimensions.get(k)}
            if name and (fields or not varied):
                groups.append((name, fields))
        if len(groups) > 1:
            return ";".join(words), tuple(groups)
    return resource_question(query), ()


def _listed(text: str, labels: tuple[str, ...]):
    """Read the longest complete label at each position, even if it contains a list separator."""
    while text:
        for name in labels:
            if text.startswith(name):
                rest = text[len(name):]
                delim = _ALTERNATIVES.match(rest) or _ALTERNATIVES.match(rest.lstrip())
                if not rest or delim:
                    yield name
                    text = delim.string[delim.end():] if delim else ""
                    break
        else:
            # A missing named alternative cannot supply another row's reading.
            if not (delimiter := _ALTERNATIVES.search(text)):
                return
            text = text[delimiter.end():]


def _target(segment: str, metric: str, *, unit: str | None = None) -> str | None:
    before, field, after = segment.partition(metric)
    target = before.strip().removesuffix("的").strip()
    # A chart reference can accompany an explicit name. It cannot select a
    # source or stand in for an unspecified subject.
    if field:
        units = _hint_units(after, named=bool(target) and not _ONLY_JOINS.fullmatch(target))
        if units is not None:
            # Bind names before comparing individual rows. When matching
            # a row every explicit unit must agree with its original unit.
            if unit is not None and any(value != unit for value in units):
                return None
            after = ""
    if field and not _QUESTION.fullmatch(after.strip()):
        if target:
            return None
        target = re.sub(r"^(?:是多少\?\s*)?(?:我问的是)?[\s:]*", "", after).strip()
    return target


def _bindings(groups: ReadingGroups, metric: str):
    """A missing alternative must not suppress a separately named, fully supported one."""
    for clause, fields in groups:
        targets = []
        for word in clause.split(","):
            word = word.strip().rstrip("。?!")
            if word.startswith(("单位", "限于", "仅限")) or _FORMAT.fullmatch(word):
                continue
            if (name := _target(word, metric)) and not _ONLY_JOINS.fullmatch(name):
                targets.append(name)
        if len(targets) == 1:
            yield targets[0], fields


def resource_matches(question: str, parts: tuple[str, ...], labels: tuple[str, ...],
                     groups: ReadingGroups, text: str) -> bool:
    """Require the subject, every qualifier, measure and unit on the same approved reading."""
    subject, category, metric, _, unit = map(_normalise, parts)
    metric = _USAGE.sub(r"\1用量", metric)
    if metric not in question:
        metric = metric.removeprefix("常规").strip()
    if not metric or metric not in question:
        return False
    bindings = list(_bindings(groups, metric)) if groups else []
    paired = {name for name, _ in bindings} if len(bindings) > 1 else set()
    names = set()
    for segment in re.split("[,;]", question):
        segment = segment.strip().rstrip("。?!")
        if not segment or _FORMAT.fullmatch(segment):
            continue
        if value := metrics.READING_UNIT.fullmatch(segment):
            if value[1] != unit:
                return False
            continue
        if value := re.fullmatch(r"(?:仅限于?|限于)\s*(.+)", segment):
            if value[1] != category:
                return False
            continue
        target = _target(segment, metric, unit=unit)
        if target is None:
            return False
        if target:
            if target in labels or target in (subject, category) or target in paired and metrics.model_label(target):
                names.add(target)
            elif _ONLY_JOINS.fullmatch(target):
                # A separate list of hardware leaves only its separators.
                continue
            elif _ALL_MODELS.fullmatch(target):
                if not category.endswith("模型"):
                    return False
            else:
                options = set(_listed(target, labels))
                if not options:
                    return False
                names.update(options)
    if names and not (subject and (subject in names or category in names)):
        return False
    # Separate lists of names and devices do not assert specific pairings.
    if not paired or not any(fields for _, fields in bindings):
        return True
    actual = metrics.conditions(text).dimensions()
    return any(name in (subject, category) and all(v & actual.get(k, set()) for k, v in fields.items())
               for name, fields in bindings)


def comparison_sentence(line: str) -> str:
    if not isinstance(line, str) or any(ch in line for ch in "\r\n\t"):
        return ""
    text = line.strip()
    if text.endswith(("。", "!", "！")) or text.endswith(".") and not re.search(r"\.[A-Za-z]+\.$", text):
        text = text[:-1].rstrip()
    if any(ch in text for ch in "。!?！？;；") or re.search(r"\.\s", text):
        return ""
    return text


def comparison_parts(line: str) -> tuple[str, str, str, str, str] | None:
    """Tolerate colon spacing and one sentence terminator, retain field boundaries."""
    text = metrics.visual_key(comparison_sentence(line))
    if text.count(":") != 1:
        return None
    fields = metrics.reading_parts(text.replace(":", ": ", 1))
    if fields:
        subject, condition, metric, number, unit = fields
        return subject, condition, metric, number, unit
    return None


def unambiguous_metric(labels: tuple[str, ...]) -> bool:
    """Require all slots. A single or repeated final syllable can start a verb."""
    if not all(labels):
        return False
    word = labels[2].split()[-1]
    return len(word) > 1 and word[-1] not in word[:-1]


def terminal_value(line: str, *, anchored: bool = False) -> tuple[str, str, str] | None:
    """Return label, unit and number. A caller relaxing the word ending must verify a full anchor."""
    text = metrics.visual_key(comparison_sentence(line)).replace("＝", "=")
    label, link, reading = text.rpartition(":" if ":" in text else "=" if "=" in text else "为")
    if not link or not label or any(ch in label for ch in ":=<>!≤≥≠≈~±"):
        return None
    if link == "为" and not anchored and label[-1] in "行因以作视认称变改化华人分":
        return None
    label = label.rstrip()
    if not label or link == "=" and re.fullmatch(r"[A-Z]{1,3}[0-9]{1,7}", label):
        return None
    if label.endswith(("不", "非", "未", "无", "约", "近似", "大概", "大致", "大于", "小于", "至多", "至少")):
        return None
    reading = reading.strip()
    if not (number := metrics.READING_NUMBER.match(reading)):
        return None
    unit = reading[number.end():].strip()
    if unit and (unit[0] in "-+~–—至" or any(ch in unit for ch in ":=<>≤≥≠≈~±")):
        return None
    return label, unit, number[0]
