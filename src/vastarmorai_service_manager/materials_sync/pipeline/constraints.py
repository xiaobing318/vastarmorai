"""A positive semantic comparison cannot overrule original values and scope."""

from collections import Counter
import re

from vastarmorai_mcp_materials import knowledge_metrics as metrics
from vastarmorai_mcp_materials.knowledge_readings import comparison_parts, terminal_value

from . import bounds, native_records

_IDENTIFIER = re.compile(r"(?<![A-Za-z0-9])(?:[A-Z](?![a-z])|[A-Za-z]+[-_]?\d+)[A-Za-z0-9_.+-]*(?![A-Za-z0-9])")
_NUMBER = re.compile(r"(?<![a-zA-Z_0-9])(" + metrics.READING_NUMBER.pattern + r")"
                     r" *(%|℃|°C|[A-Za-zμ]+(?:/[A-Za-z]+)?|年|个月|天|小时|分钟|秒|千瓦|瓦|千米|厘米|毫米|米)?")
_QUANTITY = re.compile(rf"({bounds.RELATION.pattern})\s*{_NUMBER.pattern}$")
_CODE = re.compile(r"(?:型号|编号|标识|序列号|\b(?:model|sku|id))$", re.I)
_CONDITION = re.compile(r"(?:.+(?:模式|工况|档位|条件|下|时|期间)|(?:当|若|如果|仅在).+)")
_MODE = re.compile(r"模式|工况|档位|适用范围|适用对象|(?:[单一双二两三四五六七八九十]|\d)\s*卡")
_INLINE_MODE = re.compile(r"(.+?) ((?:\S+(?:模式|工况|档位|条件)|\d+卡)(?:下)?) (.+)")
_WORD_BREAK = re.compile(r"(?<=[A-Za-z0-9_.+-])(?=[\u4e00-\u9fff])(?!卡)")
_MODE_BREAK = re.compile(r"(?<!\S)((?:\S+(?:模式|工况|档位|条件)|\d+卡)(?:下)?)(?!下)(?=[\u4e00-\u9fff])")
_CARDS = re.compile(r"([单一双两二三四五六七八九])\s*(?=卡)")
_CARD_COUNT = str.maketrans("单一双两二三四五六七八九", "112223456789")
_ROLE = r"(?:设备|型号|工位|机型|装置|机组|测点|样机)"
_OBJECT = re.compile(rf"(?:({_ROLE})\s*(?:[:：]\s*)?|(\S+(?:\s+\S+)*?)\s*({_ROLE})\s*(?:的\s*)?)(\S.*)")
_SUBJECT = re.compile(rf"({_ROLE})\s*(\S.*)|(.+?)\s*({_ROLE})")
_METRIC_ALIAS = re.compile(
    rf"(?:预填充速度|生成速度|输出速度|时延|(?<![a-z0-9_])(?:prefill|decode|latency|{'|'.join(metrics.METRICS)}))$",
    re.I | re.ASCII,
)
_STATISTIC = re.compile(r"(?:最大值|最高值|峰值|最小值|最低值|中位数|中位值)$")
_STATISTIC_NAME = {"minimum": "最小值", "median": "中位数", "maximum": "最大值"}
_APPLIES = re.compile(r"(?:仅|只)?适用(?:于|范围|对象)|(?:仅|只)限于?|限定于")
_MEMBER = re.compile(r"(?<!\d),|,(?!\d)|，")
_COLOR = re.compile(r"[赤红橙黄绿青蓝紫黑灰白棕粉金银铜褐靛碧]色")
_NEGATIVE = re.compile(r"不(?!超过|低于|大于|小于|高于|多于|少于)|禁止|未|无(?!线)|否|非|\b(?:not|no|never|without|cannot)\b", re.I)
_CLAUSE = re.compile(
    r"[，。；;！!？?\r\n]|(?<!\d),|,(?!\d)|(?<!\d)\.(?=\s|$)"
    r"|但是|然而|但|(?:并|而)?且|而|\b(?:but|while|whereas)\b", re.I,
)
_STATE = re.compile(r"(开启|启用|打开|\benabled\b)|(关闭|停用|禁用|\bdisabled\b)", re.I)
_LIMITS = (r"仅|只限|限定|\bonly\b", r"除外|除了|\bexcept\b")
_LIMITS = tuple(re.compile(rule, re.I) for rule in _LIMITS)


def clauses(text):
    return [piece.strip() for piece in _CLAUSE.split(text) if piece.strip()]


def _scope(value):
    # Separate a Chinese card count from the complete model suffix before translating it to digits.
    value = _WORD_BREAK.sub(" ", " ".join(value.split()))
    value = _CARDS.sub(lambda m: m[1].translate(_CARD_COUNT), value)
    if value.startswith("在") and value.endswith("下"):
        value = value[1:]
    if value.endswith(("模式下", "工况下", "条件下", "档位下", "卡下")):
        value = value[:-1]
    return value


def subject_key(value):
    """Keep an explicit role separate from the object's name."""
    if slot := _SUBJECT.fullmatch(value):
        return slot[2] or slot[3], slot[1] or slot[4]
    return value, ""


def _same_subject(left, right):
    name, role = left
    other, other_role = right
    return name == other and (not role or not other_role or role == other_role)


def metric_key(value):
    """Replace only explicit aliases, preserving the rest of a qualified measurement."""
    suffix = ""
    if mark := _STATISTIC.search(value):
        statistic, = native_records.statistics(mark[0])
        suffix = _STATISTIC_NAME[statistic]
        value = value[:mark.start()].rstrip()
    if match := _METRIC_ALIAS.search(value):
        kinds = metrics.conditions(match[0]).fields.get("metric", ())
        if len(kinds) == 1:
            kind, = kinds
            value = value[:match.start()] + metrics.METRICS[kind][0]
    return value + suffix


def condition_key(text):
    """Only intact comma-delimited conditions may change order within the condition slot."""
    parts = tuple(_scope(member) for member in _MEMBER.split(text))
    if len(parts) > 1 and all(part and not _NEGATIVE.search(part) and not any(rule.search(part) for rule in _LIMITS)
                              and not re.search(r"^(?:[<>=≤≥]|且|或|及)|[<>=≤≥]$", part) for part in parts):
        return tuple(sorted(parts))
    return parts


def series_key(subject, condition="", metric=""):
    name, role = subject_key(subject)
    return name, condition_key(condition) if condition else (), metric_key(metric), role


def overlap(left, right):
    """Absent labels cannot establish that a damaged reading concerns a different series."""
    if not left or not right:
        return True
    return all(not a or not b or a == b for a, b in zip(series_key(*left), series_key(*right)))


def caption_parts(label):
    """Keep all preconditions with the complete named object and field."""
    *scope, target = map(_scope, label.split("，"))
    role = ""
    if slot := _OBJECT.fullmatch(target):
        role = slot[1] or slot[3]
        target = slot[4] if slot[1] else slot[2] + " " + slot[4]
    target = re.sub(r"^(\S+?)\s*的\s*", r"\1 ", target)
    target = re.sub(r"(?<=[A-Za-z0-9_.+-])\s*的\s*", " ", target)
    target = _MODE_BREAK.sub(r"\1 ", target)
    return tuple(scope), metric_key(target), role


def quantity_key(label, *, include_role=True):
    """An independent mode can precede a reading or separate its subject and metric."""
    scope, target, role = caption_parts(label)
    if not scope and (inline := _INLINE_MODE.fullmatch(target)):
        scope = (_scope(inline[2]),)
        target = inline[1] + " " + inline[3]
    return scope, target, role if include_role else ""


def reading_labels(subject, condition, metric):
    """An explicit series can appear as a flat caption or a prefixed condition."""
    yield quantity_key(" ".join(filter(None, (subject, condition, metric))))
    if subject and metric and len(condition_key(condition)) == 1:
        prefix = condition + "，" if condition else ""
        yield quantity_key(prefix + subject + " " + metric)
        if re.match(r"[\u4e00-\u9fff]", metric):
            yield quantity_key(prefix + subject + metric)


def caption_overlap(field, series):
    """Use explicit preconditions, or infer a middle clause only between complete labels."""
    name, condition, metric, role = series
    scope, target, other_role = caption_parts(field)
    if role and other_role and role != other_role:
        return False
    if scope and condition and condition_key("，".join(scope)) != condition:
        return False
    if not name or not metric:
        if not scope:
            return False
        if name:
            return bool(re.match(re.escape(name) + r"(?:$|\s|(?<=[A-Za-z0-9])[\u4e00-\u9fff])", target))
        if metric:
            return bool(re.search(r"(?:^|\s|(?<=[A-Za-z0-9])(?=[\u4e00-\u9fff]))" + re.escape(metric) + "$", target))
        return bool(condition)
    if target == name + metric and re.match(r"[\u4e00-\u9fff]", metric):
        return True
    if not target.startswith(name + " ") or not target.endswith(" " + metric):
        return False
    middle = target[len(name):-len(metric)].strip()
    return not middle or not scope and (not condition or condition_key(middle) == condition)


def _qualified(rows, bind_objects, include_role):
    """Bind each explicitly qualified target to its own condition, value and comparison."""
    for label, op, value, unit in rows:
        if bind_objects or "，" in label or _MODE.search(label):
            yield quantity_key(label, include_role=include_role), op, value, unit


def _applicability(text):
    for clause in clauses(text):
        if marker := _APPLIES.search(clause):
            subject = subject_key(clause[:marker.start()].strip())
            target = clause[marker.end():].lstrip(" ：:为").removesuffix("使用")
            yield subject, subject_key(_scope(target))
        elif _CONDITION.fullmatch(clause) and _MODE.search(clause):
            yield ("", ""), (_scope(clause), "")


def polarity(text):
    """Keep the clause and nearest named subject of each negation, even without punctuation."""
    if not _NEGATIVE.search(text):
        return ()
    signs = []
    for index, clause in enumerate(clauses(text)):
        names = iter(_IDENTIFIER.finditer(clause))
        current, following = "", next(names, None)
        for mark in _NEGATIVE.finditer(clause):
            while following and following.start() < mark.start():
                current = following[0].removesuffix(".")
                following = next(names, None)
            signs.append((index, current))
    return tuple(signs)


def _quantity(clause):
    mark = _QUANTITY.search(clause.removesuffix("."))
    if not mark or not (label := clause[:mark.start()].strip()):
        return None
    link, value, unit = mark.groups()
    if (_CODE.search(label) or label.endswith(("!", "=", "≠", "≈", "~", "不", "非", "约", "近似", "大概", "大致"))
            or link in ("=", "＝") and re.fullmatch(r"[A-Z]{1,3}[0-9]{1,7}", label)
            or link == "为" and not terminal_value(clause)
            or not unit and not link.strip()):
        return None
    operator = bounds.operator(link) if bounds.COMPARISON.fullmatch(link) else "="
    return label, operator, value, unit or ""


def named_bounds(text, *, partial=False):
    """Keep explicit conditions. Only a veto can use one complete clause from a longer passage."""
    if "\t" in text or " · " in text or not any(map(str.isdigit, text)):
        return []
    fields, scope = [], []
    waiting = False
    for clause in clauses(text):
        if field := _quantity(clause):
            label, operator, value, unit = field
            fields.append(("，".join([*scope, label]), operator, value, unit))
            waiting = False
        elif _CONDITION.fullmatch(clause):
            scope = [*scope, clause] if waiting else [clause]
            waiting = True
        elif not partial:
            return []
    return [] if waiting and not partial else fields


def _comparisons(text):
    if not bounds.COMPARISON.search(text):
        return
    for i, clause in enumerate(clauses(text)):
        for mark in bounds.COMPARISON.finditer(clause):
            start = mark.end()
            while start < len(clause) and clause[start].isspace():
                start += 1
            number = _NUMBER.match(clause, start)
            yield i, bounds.operator(mark[0]), number.groups() if number else None


def _attributes(text):
    text = _scope(text)
    identifiers = tuple(name.removesuffix(".") for name in _IDENTIFIER.findall(text))
    statistics = tuple((i, frozenset(labels)) for i, clause in enumerate(clauses(text))
                       if (labels := native_records.statistics(_NUMBER.sub("", clause))))
    return (identifiers, tuple(_NUMBER.findall(text)), polarity(text),
            tuple(match.lastindex for match in _STATE.finditer(text)), tuple(_COLOR.findall(text)),
            tuple(_comparisons(text)), tuple(bool(rule.search(text)) for rule in _LIMITS), statistics,
            tuple(_applicability(text)))


def _attribute_conflict(left, right):
    *a, first = _attributes(left)
    *b, second = _attributes(right)
    if a != b or len(first) != len(second):
        return True
    return any(not _same_subject(x, y) for p, q in zip(first, second) for x, y in zip(p, q))


def _metric(label):
    """The query parser distinguishes prompt, decode, output and total rates."""
    label = metric_key(label)
    kinds = metrics.conditions(label).fields.get("metric", set())
    return label if kinds else bool(label), _attributes(label)


def assignment(label, value):
    """An arbitrary paraphrase is not a contradictory assignment to a text field."""
    if re.search(r"型号|设备编号|序列号|工况|档位|适用范围|\b(?:model|mode|sku)\b", label, re.I):
        return value
    return _attributes(value)


def color_conflict(left, right):
    a, b = set(_COLOR.findall(left)), set(_COLOR.findall(right))
    return bool(a and b and a != b)


def inconsistent(left: str, right: str) -> bool:
    """Check signs, units, qualifiers and physical cells without granting literal matches."""
    a, b = comparison_parts(left), comparison_parts(right)
    if a or b:
        if not a or not b or a[3:] != b[3:]:
            return True
        if not _same_subject(subject_key(a[0]), subject_key(b[0])):
            return True
        if condition_key(a[1]) != condition_key(b[1]):
            return True
        return _metric(a[2]) != _metric(b[2])
    left_bounds, right_bounds = named_bounds(left), named_bounds(right)
    # An incomplete passage can veto a scoped reading, never establish a positive reordering.
    rows_left = left_bounds or named_bounds(left, partial=True)
    rows_right = right_bounds or named_bounds(right, partial=True)
    roles = [any(_OBJECT.fullmatch(row[0].rpartition("，")[2]) for row in rows) for rows in (rows_left, rows_right)]
    qualified_left = _qualified(rows_left, any(roles), all(roles))
    qualified_right = _qualified(rows_right, any(roles), all(roles))
    if Counter(qualified_left) != Counter(qualified_right):
        return True
    if left_bounds and right_bounds:
        if all(roles):
            return False
        if Counter(row[0] for row in left_bounds) == Counter(row[0] for row in right_bounds):
            return Counter(left_bounds) != Counter(right_bounds)
    if "\t" in left or "\t" in right:
        cells = [re.split(r"[\t\n]", text) for text in (left, right)]
        if (len(cells[0]) != len(cells[1]) or left.count("\n") != right.count("\n")
                or any(bool(x) != bool(y) or _attribute_conflict(x, y) for x, y in zip(*cells))):
            return True
    return _attribute_conflict(left, right)
