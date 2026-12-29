"""Select one approved, self-contained cell at a time. Never infer a product from its file name."""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
import re
from typing import NamedTuple
from unicodedata import normalize

from . import knowledge_metrics as metrics, knowledge_table_claims as claims, table_columns
from .product_specs import _requested_specs
from .query import _product_targets
from .records import ReviewedField
from .terms import _CAPACITY_FIELD_LABELS, _SKU, _colors, _normalise, _search_text, _variants


_PREFIX = "产品编号\t型号\t适用条件\t"
_TOKEN = re.compile(r"[a-z0-9_-]+(?:\.[a-z0-9_-]+)*")
_SERVICE = (
    re.compile(r"保修|质保|送修|三包|售后|维修|返修|保固"),
    re.compile(r"购买|网购|电商|经销商|销售渠道|旗舰店|专卖店|线上商城|专营店|购物平台|销售网点|网店|授权店"),
    re.compile(r"驱动|driver\b|whql"),
)
_BOARD = re.compile(r"电源|供电|输出接口|显示接口|hdmi|displayport|(?:显存)?位宽|带宽|显存类型|尺寸|双\s*bios|风扇|(?<![a-z])(?:tbp|tdp|dp)(?![a-z])")
_USAGE = re.compile(rf"{metrics.RESOURCE_RATE}|实测|占用|用量|峰值|剩余|耗用|消耗|已用|测试环境|操作系统|系统内存"
                    r"|(?<![a-z])(?:usage|used|utili[sz]ation|load)(?![a-z])")
_GENERAL = re.compile(r"规格|参数|配置表")
_COMPONENT_SIZE = re.compile(r"(?:包装(?:盒|箱)?|外箱|背板|散热器|支架|机箱)(?:的)?尺寸")
_INSTRUCTION = re.compile(
    r"根据|依据|参照|按照|查阅|查看|查找|检查|核实|复查|请读(?:取)?|请写(?:明|出)|"
    r"原表|原始文件|原始资料|(?:后台)?录入(?:的)?|资料库|资料|原始|"
    r"所?(?:记录|记载|写明|列出|所列|注明|标注|提供)(?:的)?|所显示的?|显示的|"
    r"(?<![a-z0-9])ai(?=\s+pro(?:\s|$))"
)
_LINK = re.compile(r"pci(?:e| express)|总线|链路|接口|网络|传输|上行|下行|(?:读写|读|写)(?:取|入)?\s*(?=带宽|吞吐|速度|速率)|read|write")
_TRANSFER = re.compile(r"带宽|吞吐|速率|速度|bandwidth|throughput")
_QUESTIONS = re.compile(r"(以及|还有|并且|分别问|[，,、;；。!?！？和与及]|\b(?:and|vs)\b)")
# Keep devices from the performance corpus distinct from shorter product names.
_DEVICE = re.compile(
    rf"(?<![-_.])(?:{metrics.GPU_PATTERN}|(?<![a-z0-9])(?:rx?|rtx|gtx|mi)[ -]*\d{{3,5}}[a-z][a-z0-9]*)"
    r"(?:\s+(?:plus|super)(?![a-z0-9]))?"
)
_MEMORY = re.compile(r"(?<![a-z0-9.])(\d{1,6}(?:\.\d+)?)\s*(gib|mib|tib|mb|tb|gb|g)"
                     r"(?![a-z0-9]|\s*/\s*[a-z])(?:\s*(?:显存)?版本?)?", re.I)
_SHARED = re.compile(r"(?:的|均为|都是|同为|共同的)\s*(?=\d+\s*[gmt]|[长短]背板|[白黑红蓝绿银金粉紫]色|超?合金|星空|探索)", re.I)
_Capacity = tuple[Decimal | str, str]


def _devices(text: str) -> frozenset[str]:
    return frozenset(re.sub(r"[ -]", "", m[0]) for m in _DEVICE.finditer(text))


def _bits(unit: str) -> bool:
    # Keep explicit bit symbols distinct from the accepted lowercase version spelling.
    return unit.endswith("b") and not unit.islower()


def _capacity_unit(unit: str) -> str:
    if _bits(unit):
        return unit
    unit = unit.casefold()
    return "gb" if unit == "g" else unit


def _sizes(text: str) -> set[_Capacity]:
    return {(claims.number_key(size), _capacity_unit(unit)) for size, unit in _MEMORY.findall(normalize("NFKC", text))}


def _product_text(query: str, reviews: tuple[ReviewedField, ...]) -> str:
    """Normalize product identities without folding distinct units such as mW and MW."""
    text = normalize("NFKC", query.replace("™", " ").replace("®", " "))
    pieces, start, capacity_end = [], 0, 0
    for value in claims.lookup(text):
        raw = text[value.start:value.end]
        if _DEVICE.fullmatch(raw.casefold()):
            continue
        if (memory := _MEMORY.fullmatch(raw)) and not _bits(memory[2]):
            # Only variants belong to the product identity. Keep an assigned size
            # out of the lowercase variant grammar until its question is bound.
            if re.match(r"\s*(?:显存)?版", text[value.end:]):
                continue
            prefix = _search_text(_QUESTIONS.split(text[:value.start])[-1])
            requested = _requested_specs(prefix, reviews)
            continuation = capacity_end and _QUESTIONS.fullmatch(text[capacity_end:value.start].strip())
            if continuation or any(group & _CAPACITY_FIELD_LABELS for group in requested):
                raw = raw.upper()
                capacity_end = value.end
            elif not any(requested):
                continue
        pieces.extend((_search_text(text[start:value.start]), raw))
        start = value.end
    pieces.append(_search_text(text[start:]))
    return metrics.HARDWARE_BOUNDARY.sub(r"\g<0> ", " ".join(pieces).strip())


def _label(title: str) -> str:
    title = _normalise(title)
    name, unit = table_columns.measurement_title(title)
    return name if table_columns.UNIT.fullmatch(unit) else title


class Field(NamedTuple):
    sku: str
    model: str
    condition: str
    label: str
    value: str

    def cell_capacities(self) -> set[_Capacity | None]:
        """Keep both units on disagreement so the model cannot resolve the conflict."""
        if _label(self.label) not in _CAPACITY_FIELD_LABELS:
            return set()
        _, header = table_columns.measurement_title(normalize("NFKC", self.label).strip())
        value = normalize("NFKC", self.value).strip()
        match = _MEMORY.fullmatch(value) or _MEMORY.fullmatch(f"{value} {header}")
        if not match:
            # A bare number, wrong unit or multiple readings cannot borrow the model's unit.
            return {None} if header or metrics.READING_NUMBER.search(value) else set()
        return {(claims.number_key(match[1]), _capacity_unit(unit)) for unit in (header, match[2]) if unit}

    def capacities(self) -> set[_Capacity | None]:
        return _sizes(self.model) | _sizes(self.condition) | self.cell_capacities()

    def statement(self) -> str:
        return f"{_PREFIX}{self.label}\n{self.sku}\t{self.model}\t{self.condition}\t{self.value}"

    @classmethod
    def read(cls, text: str) -> Field | None:
        if not text.startswith(_PREFIX) or text.count("\n") != 1:
            return None
        label, cells = text[len(_PREFIX):].split("\n")
        parts = cells.split("\t")
        if (len(parts) != 4 or not label or "\t" in label or not all((parts[0], parts[1], parts[3]))
                or not re.fullmatch(r"[A-Z0-9][A-Z0-9-]{2,63}", parts[0])):
            return None
        return cls(*parts[:3], label, parts[3])


class _Question(NamedTuple):
    labels: frozenset[str]
    values: tuple[claims.Quantity, ...]

    def for_product(self, index: int, count: int) -> _Question:
        # Only an explicit one-to-one list assigns different values by position.
        if len(self.values) == count > 1 and self.values[0].prefix.endswith("分别"):
            return _Question(self.labels, (self.values[index],))
        return self

    def matches(self, field: Field, capacity: _Capacity | None) -> bool:
        label = _label(field.label)
        if label not in self.labels:
            return False
        if self.values and label in _CAPACITY_FIELD_LABELS:
            return all((q.value[0], _capacity_unit(q.value[1])) == capacity for q in self.values)
        # The specification resolver already checked the alias (e.g. 尺寸 for 显卡尺寸).
        return all(claims.compatible(replace(value, metric=label), field.label, field.value)
                   for value in self.values)


@dataclass(frozen=True)
class _Target:
    skus: frozenset[str]
    devices: frozenset[str]
    options: frozenset[str]
    conditions: frozenset[str]
    questions: tuple[_Question, ...]
    capacities: frozenset[_Capacity]
    general: bool
    bare: bool
    shared: bool

    def ask(self, question: _Target, index: int = 0, count: int = 1) -> _Target:
        # In “A 16GB 和 B 8GB 的尺寸” the capacities stay local. A suffix such as
        # “A 和 B 的 16GB 版尺寸” also constrains an unqualified A.
        questions = tuple(q.for_product(index, count) for q in question.questions)
        return replace(self, questions=questions, general=question.general,
                       capacities=self.capacities or (question.capacities if question.shared else frozenset()),
                       conditions=self.conditions or (question.conditions if question.shared else frozenset()),
                       options=self.options or (question.options if question.shared else frozenset()))

    def matches(self, field: Field, capacity: _Capacity | None) -> bool:
        if (self.skus and _normalise(field.sku) not in self.skus
                or self.conditions and _normalise(field.condition) not in self.conditions
                or not self.general and not any(q.matches(field, capacity) for q in self.questions)):
            return False
        model = _search_text(field.model + " " + field.condition)
        if self.devices and not self.devices <= _devices(model):
            return False
        return self.options <= _variants(model) | _colors(model)


def _bind_questions(requests: list[_Target]):
    """Bind common fields to their own products before filtering any unsupported question."""
    pending = []
    previous = None
    for request in requests:
        if request.bare:
            pending.append(request)
            continue
        for index, product in enumerate((*pending, request)):
            yield product.ask(request, index, len(pending) + 1)
        pending.clear()
        previous = request
    for product in pending:
        yield product.ask(previous) if previous else product


def _questions(
    text: str, reviews: tuple[ReviewedField, ...], labels: set[str],
) -> tuple[tuple[_Question, ...], frozenset[_Capacity], bool]:
    """Bind each specification independently. Unsupported measures never widen a sibling."""
    text = _INSTRUCTION.sub(" ", _DEVICE.sub(" ", text))
    text = re.sub(r"(?:^|\s)(?:中|中所)(?=\s|的|$)", " ", text)
    text = re.sub(r"参数表|规格表|两者", " ", text)
    found, sizes, bare = [], set(), True
    pending = ()
    parts = _QUESTIONS.split(text)
    for i in range(0, len(parts), 2):
        part = parts[i]
        if not part.strip():
            continue
        # In "clock and 200 mm, size" the comma binds more closely than "and".
        follows = bool(found) and (i + 1 == len(parts) or parts[i - 1] in ",、" or parts[i + 1] not in ",、")
        # A size before a specification identifies a memory variant. A measurement
        # assigned to a different field must be checked there, even if its unit is GB.
        for match in reversed(list(_MEMORY.finditer(part))):
            prefix = part[:match.start()]
            if not match[0].endswith(("版", "版本")) and (
                    any(_requested_specs(prefix, reviews)) or found and _MEMORY.fullmatch(part.strip())):
                continue
            sizes.update(_sizes(match[0]))
            part = prefix + " " + part[match.end():]
        if (_USAGE.search(part) or _LINK.search(part) and _TRANSFER.search(part)
                or any(topic.search(part) for topic in _SERVICE) and not _BOARD.search(part)
                or any(match[0].replace("的", "") not in labels for match in _COMPONENT_SIZE.finditer(part))):
            bare = False
            continue
        # A count or citation request can qualify a connector without changing its name.
        part = re.sub(r"能?(?:支持|提供)?\s*\d+\s*(?:个|路)(?=\s*(?:hdmi|dp|displayport))", " ", part)
        values = claims.lookup(part)
        requested = _requested_specs(part, reviews)
        if values:
            bare = False
            if len(values) != 1:
                continue
            # In a phrase such as "120 mm 风扇" the value identifies the specification.
            if not all(requested):
                value, = values
                part = part[:value.start].rstrip(" :=为是") + " " + part[value.end:]
                requested = _requested_specs(part, reviews)
        if not requested:
            # Punctuation may separate a value from its heading.
            if values and follows:
                found[-1] = _Question(found[-1].labels, found[-1].values + values)
            elif pending is not None:
                pending += values
            continue
        bare = False
        residual = _SKU.sub(" ", part)
        if not all(requested) and re.search(r"(?<![a-z0-9_.-])\d", residual):
            if not any(requested) and metrics.READING_NUMBER.match(residual.lstrip(" :=为是")):
                if follows:
                    found.pop()
                else:
                    pending = None  # An invalid reading precedes its heading.
            continue  # An unrecognised unit or partial reading cannot reduce to just a label.
        names = {label for group in requested for label in group}
        explicit = {name for name in labels if len(name) > 1 and name in part
                    and any(label in name for label in names)}
        # An empty group marks an unrecognised qualifier. A word like 显存 alone
        # cannot attest to the quantity in 显存温度, even with a positive vector match.
        wanted = explicit if not all(requested) else names | explicit
        if wanted and pending is not None:
            found.append(_Question(frozenset(wanted), pending + values))
        pending = ()
    return tuple(found), frozenset(sizes), bare


@dataclass(frozen=True)
class Selection:
    skus: frozenset[str] = frozenset()
    targets: tuple[_Target, ...] = ()
    topics: tuple[re.Pattern, ...] = ()
    malformed: bool = False
    sizes: frozenset[tuple[str, str, str, str, _Capacity]] = frozenset()

    @classmethod
    def parse(cls, query: str, fields: set[tuple[str, str, str]], capacities=None) -> Selection:
        original, query = query, _normalise(query)
        words = _TOKEN.findall(query)
        codes = {sku for sku, _, _ in fields}
        # Matching just the AH-... prefix in a longer token would silently change products.
        if any(("ah-" in word or re.search(r"vst\d", word)) and not _SKU.fullmatch(word)
               and word not in codes for word in words):
            return cls(malformed=True)
        skus = frozenset(word for word in words if _SKU.fullmatch(word) or word in codes)
        topics = tuple(topic for topic in (*_SERVICE, _BOARD) if topic.search(query))
        if not fields:
            return cls(skus, topics=topics)
        families = {sku.partition("-")[0] for sku in codes if "-" in sku}
        labels = {_label(name) for _, _, name in fields}
        # A capacity-only condition is already checked by the sealed size key.
        # Removing its spelling globally would also erase another SKU's reading.
        conditions = {c for _, c, _ in fields if c and not _MEMORY.fullmatch(c)}
        reviews = tuple(ReviewedField(frozenset(), name) for name in labels)
        targets = []
        for target in _product_targets(_product_text(original, reviews), device_pattern=_DEVICE):
            text = target.text
            specific = target.skus | frozenset(code for code in _TOKEN.findall(text)
                                               if code in codes or "-" in code and code.partition("-")[0] in families)
            skus |= specific
            devices = _devices(text)
            shared = bool(_SHARED.search(text))
            folded = text.casefold()
            variants = {c for c in conditions if c in folded} | set(re.findall(r"[长短]背板", text))
            for variant in sorted(variants, key=len, reverse=True):
                text = re.sub(re.escape(variant), " ", text, flags=re.I)
            wanted, requested_sizes, bare = _questions(text, reviews, labels)
            requested_sizes |= _sizes(" ".join(variants))
            general = not query or bare and bool(specific or devices or _GENERAL.search(text))
            targets.append(_Target(specific, devices, target.variants | target.colors, frozenset(variants),
                                   wanted, requested_sizes, general, bare, shared))
        # Never join two uploads by SKU alone. The same sealed copy and column must attest to one size.
        sizes = frozenset((*key, next(iter(values))) for key, values in (capacities or {}).items()
                          if len(values) == 1 and None not in values)
        return cls(skus, tuple(_bind_questions(targets)), topics, sizes=sizes)

    def allows(self, text: str) -> bool:
        """An unrelated match in the same fragment does not identify the product of a raw row."""
        if self.malformed:
            return False
        if not (self.skus or self.topics):
            return True
        body = _normalise(text)
        # Hardware inventories also mention “显卡”. They cannot answer a purchase or warranty question.
        if self.topics and not any(topic.search(body) for topic in self.topics):
            return False
        if not self.skus:
            return True
        codes = {word for word in _TOKEN.findall(body) if _SKU.fullmatch(word) or word in self.skus}
        return len(codes) == 1 and codes <= self.skus

    def select(self, field: Field, stamp: str = "") -> str:
        key = stamp, field.sku, field.model, field.condition
        # A capacity reading needs both this cell and unique evidence for this copy.
        capacity = None
        if values := field.cell_capacities():
            if len(values) != 1 or None in values:
                return ""
            capacity, = values
            if (*key, capacity) not in self.sizes:
                return ""
        if not any(target.matches(field, capacity) and (not target.capacities
                   or any((*key, size) in self.sizes for size in target.capacities)) for target in self.targets):
            return ""
        return "\t".join(filter(None, (f"产品编号 {field.sku}", f"型号 {field.model}",
                                      field.condition, f"{field.label} {field.value}")))
