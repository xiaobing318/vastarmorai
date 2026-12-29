"""Bind user-specified subjects, identifiers and operating points to approved evidence."""

from dataclasses import dataclass
from itertools import chain
import re

from . import knowledge_metrics as metrics, knowledge_table_claims, table_columns
from .terms import _normalise


STATIONS = {"工位", "测点", "站点", "机组", "机台", "产线", "机架"}
_STATION_TITLE = "(?:" + "|".join(sorted(STATIONS)) + ")"
STATION = re.compile(r"(?:^|[\s,。:、])([a-z0-9_.-]{2,40}|[\u4e00-\u9fff]{2,12})\s*" + _STATION_TITLE)
_MODE = re.compile(rf"(?<![a-z0-9])([a-z][a-z0-9_-]{{0,31}}){knowledge_table_claims.MODE_POSTFIX.pattern}")
_MODE_FIELD = re.compile(r"(?<!量化)(?:档位|挡位|模式|工况)\s*[:=为是]\s*([\w-]{1,40})")
FILLER = {"如何", "数据", "资料", "是否", "可以", "一下", "说明", "详细", "关于", "什么", "有没", "没有", "查询", "关系", "之间"}


# Recognise the full device span but retain punctuation in order and station IDs.
_MODEL_SUFFIX = r"[-_]?[a-z][a-z0-9_-]{0,31}"
CODE = re.compile(
    rf"(?<![a-z0-9_.-])(?:{metrics.GPU_PATTERN}|[a-z]{{1,12}}[-_]?\d{{1,18}}(?:{_MODEL_SUFFIX})?|\d{{1,18}})"
    r"(?![a-z0-9_.-])"
)
_SERIAL_SUFFIX = r"(?:编号|编码|单号|产品号|设备号|序列号)"
_IDENTIFIER = re.compile(rf".*(?:型号|{_SERIAL_SUFFIX})|id")
# Adjacent local names need their own boundary, so a question such as
# “型号和系统内存” keeps both requested fields.
_ASSIGN = (
    r"(?:\s*[:=为是]\s*|\s+|(?=[a-z0-9])|(?=[\u4e00-\u9fff]{1,12}[._/-][a-z0-9])"
    rf"|(?<=(?:设备|机型|型号|{_STATION_TITLE}))(?=[^\W\d_a-z在的与和及或]+(?:$|[\s,、。;:()])))"
)
_SERIAL = re.compile(
    rf"(?:^|[\s,、。;:()])([\u4e00-\u9fff]{{0,12}}(?:{_SERIAL_SUFFIX}|型号)|设备名称|设备|机型|"
    r"推理模型|软件模型|模型名称|模型|model|id)"
    rf"(?:{_ASSIGN}|(?<=编号)|(?<=编码)|(?<=序列号)|(?<=单号))"
    rf"({metrics.GPU_PATTERN}[\w./-]*?|[\w./-]+?)(?=$|[\s,、。;:()在的])"
)
NAMED_CODE = re.compile(rf"(?<![\u4e00-\u9fff])([\u4e00-\u9fff]+)\d{{1,18}}({_MODEL_SUFFIX})?(?![a-z0-9_.-])")
_SOFTWARE = {"模型", "模型名称", "模型型号", "推理模型", "软件模型", "软件型号", "model"}
_HARDWARE = {"设备", "设备名称", "机型", "设备型号", "硬件型号", "显卡型号", "gpu型号", "device"}
_SKUS = {"sku", "产品号", "产品编号"}
_GENERIC = {"型号", "产品", "产品型号", "对象"}
_NAMED_FIELDS = _SOFTWARE | _HARDWARE | _SKUS | _GENERIC
# Explicit fields can contain codes outside the device grammar (including numeric order numbers).
_FIELD_VALUE = re.compile(
    rf"(?<![a-z0-9_./-])(?:{metrics.GPU_PATTERN}|[a-z0-9]+(?:[._/-][a-z0-9]+)*)(?![a-z0-9_./-])"
)
_NAME_PREFIX = re.compile(r"(?:请问|查(?:询|找|一下|看)?|告诉我|给我|给出|提供|了解|关于|比较|对比|分别|以及|[与和或的在第]|"
                          r"(?:型号|编号|编码|单号|产品号|设备号|设备|机型|工位)(?:为|是)?)$")
_MEASURED_UNIT = re.compile(rf"(?:{table_columns.UNIT.pattern}|{metrics.MEASUREMENT_UNIT.pattern})"
                            rf"(?![a-z0-9]|{knowledge_table_claims.MODE_POSTFIX.pattern})", re.I)
COUNT_OR_UNIT = re.compile(r"\s*(?:个|台|件|组|张|卡|次|条|份|页|年|月|天|小时|分钟|秒|核|路|位|倍|瓦|千瓦|"
                           rf"(?:{_MEASURED_UNIT.pattern})(?![a-z]))", re.I)
_LEADING_MODE = re.compile(r"(?:^|\s)(?:请问|在)?([\w-]{1,40}?)(?:档位?|挡位?|模式)(?:下|时)?的?$")
_MODE_END = re.compile(r"(?:在|的|处于|使用)?\s*([\w-]{1,40}?)\s*(?:档位?|挡位?|模式|工况)(?:下|时)?")


def subject_label(text: str, name: str) -> bool:
    # A longer name can end in the requested one, including across scripts.
    end = r"(?=$|[^\w./-]|[./](?!\w)|在|的|处于|" + _STATION_TITLE + ")"
    return bool(re.search(r"(?<![\w./-])" + re.escape(name) + end, _normalise(text)))


_SUBJECT_MODE = re.compile(
    r"(?:(\w[\w.-]{0,39}?)\s*)?在\s*([\w-]{1,40}?)" + knowledge_table_claims.MODE_POSTFIX.pattern
)
_REQUEST = re.compile(r"^(?:请问|请?查(?:询|找|一下|看)?|帮我查(?:询)?|请?核(?:对|读|实)(?:原件)?)\s*[,、]?\s*")


def _mode_context(question: str) -> tuple[str, str]:
    """Bind X and Y in 'X 在 Y 模式' independently of the available originals."""
    if not (match := _SUBJECT_MODE.match(question)):
        return "", ""
    name = match[1] or ""
    return ("" if name in FILLER or name in STATIONS else name), match[2]


_STATION_FIRST = re.compile(
    rf"(?:^|(?<=[,、。;:()]))\s*({_STATION_TITLE}){_ASSIGN}([\w./-]{{1,40}}?)(?=$|[\s,、。;:()在的])"
)


def station_fields(text: str) -> list[tuple[str, str]]:
    """Keep the exact column name, including when written before the subject."""
    if given := [(m[2], m[1]) for m in _STATION_FIRST.finditer(text)]:
        return given
    return [(m[1], text[m.end(1):m.end()].strip()) for m in STATION.finditer(text)]


_GENERIC_OWNER = re.compile(r"(?:哪(?:[一几]?[种款个台类组]|些)?|什么|所有|全部|各)(?:型号|编号|设备|机型|产品)?")


def _value_subject(quantities, labels) -> tuple[str, str]:
    """A delimited name before a measured field can be absent from all originals."""
    if not quantities:
        return "", ""
    first = quantities[0]
    phrase = _REQUEST.sub("", first.prefix)
    if metrics.chart_heading(phrase):
        return "", ""
    # Do not make the last word of the metric a separate query.
    if first.metric and phrase.endswith(first.metric):
        leading = phrase[:-len(first.metric)]
    elif "的" in phrase and " " not in phrase.partition("的")[0]:
        # A possessive can delimit the subject even when no other document
        # supplies a matching metric header.
        leading = phrase.partition("的")[0] + "的"
    else:
        leading, separator, _ = phrase.rpartition(" ")
        leading += separator
    name, space, qualifier = leading.partition(" ")
    if not space and not name.endswith("的"):
        return "", ""
    name = name.removesuffix("的")
    if (not re.fullmatch(r"[^\W\d_][\w.-]{1,39}", name) or name in FILLER or _NAME_PREFIX.fullmatch(name)
            or name in labels.get("mode", ()) or _MODE_END.fullmatch(name)
            or name in _NAMED_FIELDS or name in STATIONS or _GENERIC_OWNER.fullmatch(name)
            or not metrics.reading_identity(name)):
        return "", ""
    qualifier = qualifier.rstrip().removesuffix("的")
    # A printed operating point can run into the metric even in a document
    # with no other example of the field or its possible values.
    tail = phrase[len(name):].lstrip().removeprefix("的")
    if marked := _MODE_END.match(tail):
        return name, marked[1]
    if qualifier and not re.fullmatch(r"[\w-]{1,40}", qualifier):
        return "", ""
    return name, qualifier


def mode_label(text: str, mode: str) -> bool:
    return bool(re.search(r"(?:^|[^\w-]|在|使用|处于)" + re.escape(mode)
                          + r"(?=$|[^\w-]|档|挡|模式|工况|下|时|的)", _normalise(text)))


@dataclass(frozen=True, slots=True)
class Request:
    """Explicit qualifiers extracted before reading any table or candidate."""

    stations: tuple[tuple[str, str], ...]
    modes: frozenset[str]
    context: str

    @property
    def station(self) -> str:
        return self.stations[0][0] if len(self.stations) == 1 else ""

    @property
    def mode(self) -> str:
        return next(iter(self.modes)) if len(self.modes) == 1 else ""

    @classmethod
    def parse(cls, query: str) -> "Request":
        question = _REQUEST.sub("", query)
        subjects = station_fields(question)
        modes = set(_MODE.findall(metrics.MTP_PATTERN.sub(" ", query)))
        modes.update(_MODE_FIELD.findall(query))
        context, operating = _mode_context(_STATION_FIRST.sub(r"\2\1", question))
        if operating:
            modes.add(operating)
        return cls(tuple(subjects), frozenset(modes), context if operating else "")

    def resolve(self, query, original, scope, quantities, labels, names, titles, headings):
        """Refine labels using the actual columns and confirmed device names."""
        subject, mode = self.station, self.mode
        codes, named = _query_codes(query, names, titles)
        bindings, last_field = _bindings(query, titles, codes, named, headings)
        if self.stations:
            # The exact station column is part of the evidence. Never
            # replace it by another column just because the cell is equal.
            for field in {title for _, title in self.stations}:
                bindings[field] = {name for name, title in self.stations if title == field}
        if (quantities or last_field) and not self.modes:
            before = _REQUEST.sub("", query[max(last_field, max(named or codes, default=0)):].lstrip())
            after = _normalise(original[quantities[-1].end:]).lstrip(" ,、:([") if quantities else ""
            after = re.sub(r"^(?:的)?(?:型号|机型|产品|设备)\s*[(\[]?", "", after)
            if marked := _MODE_END.match(before) or _MODE_END.match(after):
                mode = marked[1]
                labels["mode"] = {mode}
        if not self.stations and not (named or scope.devices or scope.models or scope.quant):
            # A metric such as latency identifies the reading, not its owner.
            subject = self.context if self.mode else ""
            if not (subject or codes or bindings):
                subject, qualifier = _value_subject(quantities, labels)
                if qualifier and not mode:
                    mode = qualifier
                    labels["mode"] = {mode}
            if subject:
                labels.pop("station", None)
                labels["subject"] = {subject}
        if subject and mode and not scope.hardware_topic and scope.topic.startswith(subject) and mode in scope.topic:
            # The free-text topic can include the operating point, which
            # a structured source prints in a separate column.
            scope.topic = subject
        # A named station before a known mode or after "at" must constrain
        # all sources, even if its reading is on a page outside the tables.
        if (not subject and "station" not in labels and len(labels.get("mode", ())) == 1
                and not (scope.devices or scope.models or scope.quant or scope.fields)):
            operating = next(iter(labels["mode"]))
            pattern = (rf"(?<![a-zA-Z0-9_-])([A-Z]{{2,32}})\s+(?i:{re.escape(operating)})(?![a-zA-Z0-9_-])"
                       r"|(?i:\bat\s+)([A-Z]{2,32})(?![a-zA-Z0-9_-])")
            names = {(left or right).casefold() for left, right in re.findall(pattern, original)}
            for given in bindings.values():
                names.difference_update(given)
            if len(names) == 1 and operating not in names:
                subject, mode = next(iter(names)), operating
                labels["station"] = names
        return subject, mode, bindings, codes, named


def identifier(title, named):
    return bool(title in STATIONS or _IDENTIFIER.fullmatch(title) or named and title in _NAMED_FIELDS)


def roles(columns: dict) -> dict:
    return {key: "station" if name in STATIONS else "mode"
            for key, title in columns.items()
            if (name := _normalise(title)) in STATIONS | knowledge_table_claims.MODE_TITLES}


def _query_codes(query, names, titles):
    """Replace embedded numeric suffixes in place. Keep only approved names for positive scoping."""
    codes = {match.end(): match[0] for match in CODE.finditer(query)
             if not (match[0].isdecimal() and _MEASURED_UNIT.match(query[match.end():].lstrip()))}
    named = {}
    ordered = sorted(names, key=len, reverse=True)
    for match in NAMED_CODE.finditer(query):
        before, end = match.start(), match.end()
        for name in ordered:
            if not query.endswith(name, before, end):
                continue
            prefix = query[before:end - len(name)]
            if not prefix or _NAME_PREFIX.search(prefix) or _LEADING_MODE.search(prefix) or prefix in titles:
                codes[end] = named[end] = name
                break
        else:
            # An unknown name cannot be shortened to a different, numeric-only device.
            if (not _NAME_PREFIX.search(match[1]) and match[1] not in titles and not COUNT_OR_UNIT.match(query, end)
                    and not _MEASURED_UNIT.fullmatch(match[2] or "")):
                codes[end] = match[0]
    named.update((end, code) for end, code in codes.items() if code in names)
    return codes, named


def _field_tokens(query: str, codes: dict[int, str], headings) -> dict[int, str]:
    """Keep one complete identifier per start position, including mixed scripts."""
    tokens = {m.start(): m[0] for m in _FIELD_VALUE.finditer(query)}
    for end, code in codes.items():
        if not code.isascii() and not query.startswith("/", end):
            tokens[end - len(code)] = code
    text = _REQUEST.sub("", query)
    for match in chain(_SERIAL.finditer(text), _STATION_FIRST.finditer(text)):
        start = len(query) - len(text) + match.start(2)
        value = match[2]
        field = match[1]
        if field in _SOFTWARE and metrics.model_heading(value, text[match.start(1):]):
            continue
        if match.start(2) == match.end(1) and match.end() == len(text) and (bare := tokens.get(start)):
            # Split a glued column only when the same row proves the field,
            # its complete value and the trailing heading. Explicit assignments stay intact.
            if value.startswith(bare) and (field, bare, value[len(bare):]) in headings:
                value = bare
        if field in _GENERIC or field in _HARDWARE or field in _SKUS:
            known = tokens.get(start)
            if known and metrics.device_qualifier(value, known):
                value = known
        if (field.endswith("型号") or field in _HARDWARE) and (
                metrics.field_request(field, text[match.start(1):]) or value in FILLER or _GENERIC_OWNER.fullmatch(value)
                or metrics.attribute_request(value)):
            continue
        if not value.isascii() or start not in tokens:
            tokens[start] = value
    return tokens


def _bindings(query, titles, codes, named, headings=()) -> tuple[dict[str, set[str]], int]:
    """Only bind tokens to the field that names them, ignoring overlapping suffixes."""
    filters = {}
    last, previous, bound = 0, "", 0
    for start, code in sorted(_field_tokens(query, codes, headings).items()):
        if start < last and (previous or last in named):
            continue
        end = start + len(code)
        prefix = query[:start].rstrip().rstrip("为是:=").rstrip()
        field = re.split(r"[\s,、。;:()]+", _REQUEST.sub("", prefix))[-1]
        if hint := re.search(r"(?:^|[\s,、。;:()])(gpu|显卡|设备|硬件|软件|模型)\s+型号$", prefix):
            field = hint[1] + "型号"
        if _IDENTIFIER.fullmatch(field) or field in _NAMED_FIELDS or field in STATIONS:
            title = field
        else:
            title = max((name for name in titles if prefix.endswith(name)), key=len, default="")
        if title in _SOFTWARE and not metrics.model_key(code):
            # Quantization after a model heading already has a separate filter.
            title = ""
        if not title and end in named:
            if previous and last in named and query[last:start].strip() in (",", "、", "和", "与", "或", "及"):
                title = previous
            else:
                title = next((s for s in STATIONS if query[end:].lstrip().startswith(s)), "")
        if title:
            filters.setdefault(title, set()).add(code)
            bound = end
            # A shorter name on another row cannot split an explicit identifier.
            for stop in tuple(named):
                if start < stop < end:
                    del named[stop]
                    del codes[stop]
        last, previous = end, title
    return filters, bound


def named_mode(selection, headings, labels):
    """Bind every explicit operating point before ranking either a reading or a row."""
    supplied = labels.get("mode", set())
    requested = selection.labels.get("mode", set())
    if requested and not supplied.intersection(requested):
        return False
    start = min(end - len(name) for end, name in selection.named.items())
    last = max(selection.named)
    prefix = selection.query[:start].rstrip()
    tail = selection.query[last:]
    if len(selection.bindings) > 1:
        # The table matcher checks these fields separately, in any order.
        def field(match):
            title, value = match.groups()
            return " " if value in selection.bindings.get(title, ()) else match[0]

        tail = _STATION_FIRST.sub(field, _SERIAL.sub(field, tail)).lstrip(", ")
    if len(selection.named) > 1:
        # Independent arms cannot be flattened into a Cartesian product of
        # all devices and conditions. Keep only shared, unambiguous qualifiers.
        between = selection.query[min(selection.named):last]
        if any(mode in between for mode in requested) or _MODE_END.search(between):
            return False
    headings = tuple(filter(None, headings))
    first, _, title = min(((tail.index(t), -len(t), t) for t in headings if t in tail),
                          default=(len(tail), 0, ""))
    leading = _LEADING_MODE.search(prefix)
    if leading:
        supplied = {m for m in supplied if m in (leading[1], leading[0].strip())}
        if not supplied:
            return False
        labels["mode"] = supplied
    elif (prefix and not requested and not selection.bindings and not _NAME_PREFIX.search(prefix)
          and re.fullmatch(r"[\w-]{1,40}", prefix) and selection.query[start - 1].isspace()):
        return False
    if title:
        # Match explicit postfixes with or without parentheses, including
        # modes not found anywhere in this edition.
        suffix = tail[first + len(title):].lstrip(" ,、:([")
        if marked := _MODE_END.match(suffix):
            supplied = {m for m in supplied if m in (marked[1], marked[0].strip())}
            if not supplied:
                return False
            labels["mode"] = supplied
    gap = tail[:first].strip(" ?.。")
    if selection.named[last].isdecimal() and (gap in ("号", "号的") or gap.startswith("号 ")):
        gap = gap.removeprefix("号").lstrip()
    if gap and selection.scope.fields.keys() & {"pp", "tg", "ctx", "concurrency"}:
        # The load filter checks these against the full original row. Only
        # the residual words can specify a separate operating point.
        gap = metrics.reading_identity(gap)
    if not headings and gap:
        # A reading may have a unit but no printed metric. Match only a separately
        # delimited mode and preserve the original empty metric slot.
        marked = re.match(r".{1,40}?(?:档位?|挡位?|模式)(?:下|时)?的?", gap)
        gap = marked[0] if marked else gap.rsplit(" ", 1)[0]
    if station := next((s for s in STATIONS if gap.startswith(s)), ""):
        gap = gap[len(station):].strip()
    if not gap or gap in ("的", "设备", "各档", "各档位"):
        return True
    if tagged := _MODE_FIELD.fullmatch(gap):
        return tagged[1] in supplied

    matches = {mode for mode in labels.get("mode", ()) if re.fullmatch(
        r"(?:在|的|处于|使用)?\s*" + re.escape(mode) + r"\s*(?:档位?|挡位?|模式|工况)?(?:下|时)?的?", gap)}
    if not matches:
        return False
    labels["mode"] = matches
    return True


def explicit_identifiers(query: str) -> dict[str, set[str]]:
    """Recognize an explicit field even if a chart has no neighbouring tables."""
    question = _normalise(query)
    codes, _ = _query_codes(question, set(), set())
    bindings, _ = _bindings(question, set(), codes, {})
    for name, field in station_fields(_REQUEST.sub("", question)):
        bindings.setdefault(field, set()).add(name)
    return bindings


def unbound_identifiers(bindings: dict[str, set[str]], *, devices: set[str],
                        skus: frozenset[str] = frozenset(),
                        models: frozenset[tuple[str, ...]] = frozenset(),
                        record: bool = False) -> dict[str, set[str]]:
    """Leave recognized product and GPU selectors to the per-target checks.

    A shared field can cover multiple independent questions. A value in the wrong
    field or without a target must still be checked against the original row.
    """
    result = {}
    for field, codes in bindings.items():
        if field in _SKUS or field in _GENERIC:
            codes = codes - skus
        if field in _HARDWARE or field in _GENERIC:
            remaining = {c for c in codes if re.sub(r"[ -]", "", c) not in devices}
            # Multiple targets can share a field label. For chart records the
            # actual GPU must also carry one of those complete card codes.
            codes = remaining | devices if record and codes != remaining else remaining
        if models and (field in _SOFTWARE or field in _GENERIC):
            codes = {c for c in codes if not metrics.named_model(c, models)}
        if codes:
            result[field] = codes
    return result


def identifies(bindings, *, device: str, model: str = "", sku: str = "") -> bool:
    """Require every requested field to have its own identifier on the same source."""
    if not bindings:
        return True
    for field, codes in bindings.items():
        if field in _SKUS:
            if not sku or _normalise(sku) not in codes:
                return False
        elif field in _NAMED_FIELDS:
            gpu = "" if field in _SOFTWARE else device
            software = "" if field in _HARDWARE else model
            product = sku if field in _GENERIC else ""
            names = {_normalise(s) for s in (gpu, software, product) if s}
            if not (codes & names or metrics.matches_identifier(gpu, software, codes)):
                return False
        else:
            # E.g. an order or station number is not a GPU identifier.
            return False
    return True


def leading_identifier(bindings, clause: str, stations) -> bool:
    """The value at the end of a sentence is not its owner."""
    required = bindings.keys() - stations
    if not required:
        return True
    text = _normalise(clause)
    given = {}
    end = 0
    for match in _SERIAL.finditer(text):
        if text[end:match.start()].strip():
            # A separate comparison or comment cannot identify the owner.
            return False
        field, value = match.groups()
        given.setdefault(field, set()).add(value)
        end = match.end(2)
    for field in required:
        names = bindings[field]
        if field in given:
            if not given[field] <= names:
                return False
        elif field not in _NAMED_FIELDS or not any(
                text.startswith(name) and subject_label(text, name) for name in names):
            return False
    return True


def reading_matches(selection, reading):
    """Apply identifier and operating-point constraints before ranking or producing previews."""
    device, mode, metric = map(_normalise, reading[:3])
    if selection.bindings:
        # A standalone reading can name a station directly, but cannot
        # establish a different column such as an order number.
        if len(selection.bindings) > 1:
            # This format carries only one subject. Even equal values cannot
            # fill two distinct columns without source labels.
            return False
        station = selection.bindings.keys() & STATIONS
        for field in station:
            values = selection.bindings[field]
            if device not in values and not any(t == field and name in values for name, t in station_fields(device)):
                return False
        other = {name: values for name, values in selection.bindings.items() if name not in station}
        if not identifies(other, device=device):
            return False
    if selection.named:
        return device in selection.named.values() and named_mode(
            selection, [metric], {"mode": {mode} if mode else set()})
    if not (CODE.fullmatch(device) or NAMED_CODE.fullmatch(device)):
        return True
    # An unknown full name or an explicit bare number cannot select a near neighbour.
    return device in selection.codes.values() or all(
        COUNT_OR_UNIT.match(selection.query, end) for end in selection.codes
    )


def id_matches(title: str, value: str, codes: set[str], scope: metrics.Conditions) -> bool:
    if _normalise(value) in codes:
        return True
    # A model cell may contain the full marketing name. Do not apply this
    # relaxation to stations, order numbers, remarks or near-miss devices.
    if title.endswith("型号") and (scope.devices or codes & scope.models):
        devices = {code.replace("-", "").replace(" ", "") for code in codes} & scope.devices
        actual = metrics.conditions(value)
        return bool(devices & metrics.device_codes(value)) or any(
            metrics.model_matches(model, code) for model in actual.models for code in codes & scope.models
        )
    return False
