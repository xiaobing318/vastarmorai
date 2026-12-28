"""Select one approved, self-contained cell at a time. Never infer a product from its file name."""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import NamedTuple

from . import knowledge_metrics as metrics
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
_QUESTIONS = re.compile(r"以及|还有|并且|分别问|[，,、;；。!?！？和与及]|\b(?:and|vs)\b")
# Keep devices from the performance corpus distinct from shorter product names.
_DEVICE = re.compile(
    rf"(?<![-_.])(?:{metrics.GPU_PATTERN}|(?<![a-z0-9])(?:rx?|rtx|gtx|mi)[ -]*\d{{3,5}}[a-z][a-z0-9]*)"
    r"(?:\s+(?:plus|super)(?![a-z0-9]))?"
)
_MEMORY = re.compile(r"(?<![a-z0-9.])(\d{1,6}(?:\.\d+)?)\s*(gib|mib|tib|mb|tb|gb|g)"
                     r"(?![a-z0-9]|\s*/\s*[a-z])(?:\s*(?:显存)?版本?)?")
_SHARED = re.compile(r"(?:的|均为|都是|同为|共同的)\s*(?=\d+\s*[gmt]|[长短]背板|[白黑红蓝绿银金粉紫]色|超?合金|星空|探索)")


def _devices(text: str) -> frozenset[str]:
    return frozenset(re.sub(r"[ -]", "", m[0]) for m in _DEVICE.finditer(text))


def _sizes(text: str) -> set[str]:
    return {size + ("gb" if unit == "g" else unit) for size, unit in _MEMORY.findall(text)}


class Field(NamedTuple):
    sku: str
    model: str
    condition: str
    label: str
    value: str

    def capacities(self) -> set[str]:
        text = self.model + " " + self.condition
        if _normalise(self.label) in _CAPACITY_FIELD_LABELS:
            text += " " + self.value
        return _sizes(_normalise(text))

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


@dataclass(frozen=True)
class _Target:
    skus: frozenset[str]
    devices: frozenset[str]
    options: frozenset[str]
    conditions: frozenset[str]
    labels: frozenset[str]
    capacities: frozenset[str]
    general: bool
    bare: bool
    shared: bool

    def ask(self, question: _Target) -> _Target:
        # In “A 16GB 和 B 8GB 的尺寸” the capacities stay local. A suffix such as
        # “A 和 B 的 16GB 版尺寸” also constrains an unqualified A.
        return replace(self, labels=question.labels, general=question.general,
                       capacities=self.capacities or (question.capacities if question.shared else frozenset()),
                       conditions=self.conditions or (question.conditions if question.shared else frozenset()),
                       options=self.options or (question.options if question.shared else frozenset()))

    def matches(self, field: Field) -> bool:
        if (self.skus and _normalise(field.sku) not in self.skus
                or self.conditions and _normalise(field.condition) not in self.conditions
                or self.labels and _normalise(field.label) not in self.labels
                or not self.labels and not self.general):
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
        for product in pending:
            yield product.ask(request)
        pending.clear()
        yield request
        previous = request
    for product in pending:
        yield product.ask(previous) if previous else product


def _labels(text: str, reviews: tuple[ReviewedField, ...], labels: set[str]) -> tuple[frozenset, bool]:
    """Bind each specification independently. Unsupported measures never widen a sibling."""
    text = _INSTRUCTION.sub(" ", _MEMORY.sub(" ", text))
    text = re.sub(r"(?:^|\s)(?:中|中所)(?=\s|的|$)", " ", text)
    text = re.sub(r"参数表|规格表|两者", " ", text)
    found, bare = set(), True
    for part in _QUESTIONS.split(text):
        if not part.strip():
            continue
        if (_USAGE.search(part) or _LINK.search(part) and _TRANSFER.search(part)
                or any(topic.search(part) for topic in _SERVICE) and not _BOARD.search(part)
                or any(match[0].replace("的", "") not in labels for match in _COMPONENT_SIZE.finditer(part))):
            bare = False
            continue
        # A count or citation request can qualify a connector without changing its name.
        part = re.sub(r"能?(?:支持|提供)?\s*\d+\s*(?:个|路)(?=\s*(?:hdmi|dp|displayport))", " ", part)
        requested = _requested_specs(part, reviews)
        if not requested:
            continue
        bare = False
        names = {label for group in requested for label in group}
        explicit = {name for name in labels if len(name) > 1 and name in part
                    and any(label in name for label in names)}
        # An empty group marks an unrecognised qualifier. A word like 显存 alone
        # cannot attest to the quantity in 显存温度, even with a positive vector match.
        found.update(explicit if not all(requested) else names | explicit)
    return frozenset(found), bare


@dataclass(frozen=True)
class Selection:
    skus: frozenset[str] = frozenset()
    targets: tuple[_Target, ...] = ()
    topics: tuple[re.Pattern, ...] = ()
    malformed: bool = False
    sizes: frozenset[tuple[str, str, str, str, str]] = frozenset()

    @classmethod
    def parse(cls, query: str, fields: set[tuple[str, str, str]], capacities=None) -> Selection:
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
        labels = {name for _, _, name in fields}
        conditions = {c for _, c, _ in fields if c}
        reviews = tuple(ReviewedField(frozenset(), name) for name in labels)
        targets = []
        for target in _product_targets(_search_text(query), device_pattern=_DEVICE):
            text = target.text
            specific = target.skus | frozenset(code for code in _TOKEN.findall(text)
                                               if code in codes or "-" in code and code.partition("-")[0] in families)
            skus |= specific
            devices = _devices(text)
            requested_sizes = frozenset(_sizes(text))
            shared = bool(_SHARED.search(text))
            variants = {c for c in conditions if c in text} | set(re.findall(r"[长短]背板", text))
            for variant in sorted(variants, key=len, reverse=True):
                text = text.replace(variant, " ")
            wanted, bare = _labels(text, reviews, labels)
            general = not query or bare and bool(specific or devices or _GENERAL.search(text))
            targets.append(_Target(specific, devices, target.variants | target.colors, frozenset(variants),
                                   wanted, requested_sizes, general, bare, shared))
        # Never join two uploads by SKU alone. The same sealed copy and column must attest to one size.
        sizes = frozenset((*key, next(iter(values))) for key, values in (capacities or {}).items()
                          if len(values) == 1)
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
        if not any(target.matches(field) and (not target.capacities
                   or any((*key, size) in self.sizes for size in target.capacities)) for target in self.targets):
            return ""
        return "\t".join(filter(None, (f"产品编号 {field.sku}", f"型号 {field.model}",
                                      field.condition, f"{field.label} {field.value}")))
