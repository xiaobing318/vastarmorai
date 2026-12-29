"""Exact queries over the optional structured evidence in performance charts."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from operator import itemgetter
import re

from .terms import _SKU, _normalise


_LABELS = {"source", "model", "gpu", "quantization", "channel", "metric", "category", "mode", "split"}
_COUNTS = {"cards", "pp", "tg", "ctx", "concurrency", "rounds", "sample_count"}
_VALUES = {"minimum", "median", "maximum"}


def valid_record(row) -> bool:
    if not isinstance(row, dict) or row.keys() != _LABELS | _COUNTS | _VALUES:
        return False
    for field in _LABELS:
        value = row[field]
        if (not isinstance(value, str) or not re.fullmatch(r"[\w.+() -]{0,128}", value)
                or (not value.strip() and field not in {"category", "split"})):
            return False
    for field in _COUNTS:
        if type(row[field]) is not int or not (0 if field in {"pp", "tg"} else 1) <= row[field] <= 2**31 - 1:
            return False
    if any(type(row[k]) not in (int, float) or not 0 <= row[k] <= 1e15 for k in _VALUES):
        return False
    return row["minimum"] <= row["median"] <= row["maximum"]


def visual_key(value: str) -> str:
    """Blind approval preserves field boundaries, case, signs and units."""
    if any(char in value for char in "\t\r\n"):
        return value
    return re.sub(r" *[:：] *", ":", re.sub(" +", " ", value.strip()))


def veto_key(value: str) -> str:
    """Match older space-delimited labels only for conflict checks and revocations."""
    key = visual_key(value)
    if " · " not in key or any(char in key for char in "\t\r\n"):
        return key
    label, colon, reading = key.partition(":")
    # A middle dot inside a unit is not a field boundary.
    return " ".join(v for v in label.split(" · ") if v != "—") + colon + reading


# Keep this grammar aligned with knowledge_understand.visual_fact. A unit
# can itself contain spaces and middle dots, so only split the label.
READING_NUMBER = re.compile(r"[+−-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")


def reading_parts(fact: str) -> tuple[str, ...] | None:
    """Parse one structured reading without inferring a label, condition or unit."""
    if not isinstance(fact, str) or any(char in fact for char in "\r\n\t"):
        return None
    label, _, reading = fact.partition(": ")
    fields = label.split(" · ")
    number, space, unit = reading.partition(" ")
    if (len(fields) == 3 and ":" not in label and "：" not in label
            and all(value and value == value.strip() for value in fields) and any(v != "—" for v in fields)
            and (not space or unit and unit == unit.strip()) and READING_NUMBER.fullmatch(number)):
        return (*(v if v != "—" else "" for v in fields), number, unit)
    return None


def is_reading(fact: str) -> bool:
    return reading_parts(fact) is not None


MEASUREMENT_UNIT = re.compile(
    r"tokens?/s|t/s|[kmg]?l/min|[kmgt]?i?b(?:/s)?|[kmgt]?hz|[muμ]?s|[km]?w|[cm]?m|%|℃|°C|年|个月|天", re.I,
)
MEASUREMENT = re.compile(
    rf"(?<![a-z0-9_.+-])([+-]?\d+(?:\.\d+)?)\s*({MEASUREMENT_UNIT.pattern})"
    r"(?=\s*[。.!！]?\s*$)", re.I,
)


_DEVICE = r"(?<![a-z0-9])(?:(?:r|rx|rtx|gtx|mi|a|b|h)[ -]*\d{3,5}(?:[ -]*(?:xtx|xt|gre|d|ti|x))?|\d{4}s)"
GPU_PATTERN = _DEVICE + r"(?![a-z0-9])"
_GPU = re.compile(GPU_PATTERN)
_QUANT = re.compile(
    r"(?<![a-z0-9])(?:i?q\d+(?:[_-][0-9kmsl]){0,2}(?:\s*[-_]\s*(?:small|medium|large))?"
    r"|b?fp?(?:16|32))(?![a-z0-9])"
)
_QUANT_FIELD = r"(?:(?:量化|精度|quantization)\s*(?:档位?|方式|精度)?|档位?)"
_QUANT_LABEL = rf"\s*(?:{_QUANT_FIELD})?\s*[为是:=]?\s*"
_QUANT_CHOICES = rf"{_QUANT.pattern}(?:\s*(?:[、和与或及/]|以及)\s*{_QUANT.pattern})*"
_READING_QUANT = re.compile(
    rf"(?:[仅只](?:限于?|查(?:询)?|看|用|要)|限定?|限于)?{_QUANT_LABEL}({_QUANT_CHOICES})[。?!]*"
)
READING_USAGE = re.compile(r"(显存|(?:系统)?内存|处理器|cpu|gpu)\s*的?\s*(?:使\s*)?用量")
READING_UNIT = re.compile(r"单位\s*[为是:]?\s*(\S+)")
_READING_FIELD_END = re.compile("[,;。?!]")
_PRECISION_FIELD = rf"(?:{_QUANT_FIELD}\s*[为是:=]?\s*)?({_QUANT_CHOICES})(?:\s*(?:量化|精度))?"
USAGE_PRECISION = re.compile(rf"\s*{_PRECISION_FIELD}(?=$|[\s,;。?!])")
TRAILING_PRECISION = re.compile(rf"(?<!\S)({_QUANT_CHOICES})\s*(?:量化|精度)\s*$")
_BEFORE_USAGE = re.compile(
    rf"(?<![\w.+-]){_PRECISION_FIELD}(?=\s*的?\s*(?:常规)?\s*$)"
)
# An explicit exclusion applies to the whole query. Consume only its named
# values so a following device or load still belongs to the original arm.
_EXCLUDED_QUANT = re.compile(
    rf"(?<![不未])(?:排除|不要|不含|不包括|不看|不查|剔除|去掉){_QUANT_LABEL}"
    rf"({_QUANT_CHOICES})"
)
_MODEL = re.compile(r"(?<![a-z0-9])(?:qwen|deepseek|glm|kimi|muse|llama|gemma|mistral)[a-z0-9]*(?:[._-][a-z0-9]+)*")
_DIGITS = "零〇一二两三四五六七八九"
_TRANSLATE = str.maketrans(_DIGITS, "001223456789")
_FORMAL = str.maketrans("壹贰叁肆伍陆柒捌玖拾佰仟萬", "一二三四五六七八九十百千万")
_SECTION = re.compile(r"(?:([1-9])千)?(?:0?([1-9])百)?(?:0?([1-9])十)?(?:0?([1-9]))?")
_NUMERALS = rf"\d{_DIGITS}十百千万亿"
_NUMBER = rf"[{_NUMERALS}]+(?:[.点][{_NUMERALS}]+)?[多余几半]?"
_COUNT = rf"(?:[单双]|{_NUMBER})"
_CHOICES = rf"{_COUNT}(?:\s*[、/或与和及]\s*{_COUNT})*"
_CARDS = re.compile(
    rf"(?<![第.{_NUMERALS}])({_CHOICES})\s*(?:张?卡|显卡|[张块×*x]\s*(?:显卡|gpu))"
    rf"|(?:显卡|gpu(?:\s+graphics)?)\s*(?:[×*x]\s*({_CHOICES})|({_CHOICES})\s*张(?=$|[ ,。?]))"
    rf"|(?:卡数|显卡数量)\s*[=:为是]?\s*({_CHOICES})(?=$|[\s,。!?、]|卡|张|时|的|性能|测试|并发)"
)
_GPU_COUNT = re.compile(r"(?<![a-z0-9.])(\d+)\s*gpus?(?![a-z0-9])")
_FIELDS = {
    "pp": r"pp|(?:prompt|input)(?: length)?|输入(?:长度|令牌数)?|提示词(?:长度)?",
    "tg": r"tg|生成(?:长度|令牌数)?|输出(?:长度|令牌数)|output length",
    "ctx": r"ctx|context|上下文(?:长度|容量)?",
    "concurrency": r"concurrency|并发(?:数|度)?",
}
_SPLIT = re.compile(r"(?<![a-z0-9.])(?:throughput[ _-]*)?(\d{1,4})\s*k(?![a-z0-9])")
_TOKEN_PAIR = re.compile(r"(?<!windows )(?<!win )(?<![a-z\d.])(0|\d{2,8})\s*/\s*(\d{1,8})(?!\d)")
_LOAD_LABEL = "|".join(_FIELDS.values())
# A model following a count can start with K. Only consume a complete length unit.
_KILO = rf"k(?=$|[^a-z0-9]|tokens?(?![a-z])|(?:{_LOAD_LABEL})\s*[=:为是]?\s*[{_NUMERALS}])"
_LOAD_JOIN = r"\s*(?:[和与或及、]|以及|and)\s*"
_LOAD_LIST = re.compile(
    rf"({_LOAD_LABEL})\s*[=:为是]?\s*(\d+k?(?:{_LOAD_JOIN}\d+k?)+)"
    rf"(?=\s*(?:$|[,;。!?)\]】]|的|时|下|tokens?\b|(?:{_LOAD_LABEL})\s*[=:为是]?\s*\d"
    rf"|(?:{_LOAD_JOIN})(?!\d)))"
)
MTP_PATTERN = re.compile(
    r"(?<![a-z0-9])mtp\s*[-_=:为是]?\s*(on|off|开启|关闭|启用|禁用)(?![a-z0-9])"
    r"|(开启|关闭|启用|禁用)\s*mtp(?![a-z0-9])"
)
_LENGTH_SUFFIX = re.compile(
    r"\s*(?:tokens?\s*)?(?:的\s*)?(?:(?P<ctx>上下文|context|ctx)"
    r"|(?P<pp>输入|input|pp)|(?P<tg>生成|输出|output|tg))"
    rf"(?![a-z]|吞吐|速度|延迟|时延|\s*[=:为是]?\s*[{_NUMERALS}])"
)
METRICS = {
    "prompt_tps": ("提示词处理速度", "tokens/s"),
    "decode_tps": ("解码速度", "tokens/s"),
    "total_tps": ("批量总吞吐量", "tokens/s"),
    "output_tps": ("输出吞吐量", "tokens/s"),
    "latency_s": ("延迟", "秒"),
}
CHANNELS = {"native": "原生", "batched": "批量", "fixed": "固定负载", "speed": "SPEED-Bench"}
_DIMENSIONS = ("gpu", "model", "quantization", "channel", "metric", "mode", "split", "category",
               "pp", "tg", "ctx", "concurrency")
_IDENTITY = itemgetter("cards", *_DIMENSIONS)
reading = itemgetter("minimum", "median", "maximum", "sample_count", "rounds")


def _number(value: str) -> int | None:
    """Parse the complete count. An unsupported numeral must never become its last digit."""
    if value in {"单", "双"}:
        return 1 if value == "单" else 2
    if value.isdecimal():
        return int(value) if len(value) <= 10 else None
    if value in {"零", "〇"}:
        return 0
    sections = value.translate(_TRANSLATE).split("万")
    if len(sections) > 2 or not sections[0]:
        return None
    total = 0
    for section in sections:
        if section.startswith("十"):
            section = "1" + section
        if not (match := _SECTION.fullmatch(section)):
            return None
        total = total * 10000 + sum(int(n or 0) * factor
                                    for n, factor in zip(match.groups(), (1000, 100, 10, 1)))
    return total


def _normalise_conditions(text: str) -> str:
    # Disambiguate R9700x2 and 2xR9700 from an actual GPU model suffix.
    text = _normalise(text).translate(_FORMAL)
    text = re.sub(rf"({_DEVICE})\s*x(?=\s*[{_NUMERALS}])", r"\1 × ", text)
    return re.sub(rf"(?<=\d)\s*x(?=\s*(?:[{_NUMERALS}]|[a-z]+\d))", "×", text)


_REQUEST_VERB = r"(?:查(?:询|看|找)?|汇总|介绍|列出|展示|给出|对比|比较)(?:一下)?"
_REQUEST = re.compile(
    r"^(?:请(?:问|帮我)?\s*)?(?:详细\s*)?"
    r"(?:(?:核对|核读|复核|核查)(?:一下)?(?:\s*(?:资料)?(?:原件|原图|原文))?[\s,:、]*)?"
    rf"(?:{_REQUEST_VERB}\s*)?"
    r"(?:(?:有(?:哪些|没有|什么)|是否有|哪些|所有|具体的)\s*)?"
)
# A source qualifier before a test is not the equipment being tested.
# Keep bare subjects such as 数据录入测试 and 录入延迟 intact.
TEST_MATERIAL = r"(?:性能|基准)?(?:测试|实测)(?:资料库?|数据|记录|报告|环境|图表|表格|结果)"
_TEST_SOURCE = re.compile(
    r"^(?:[只仅]\s*)?(?:(?:查(?:询|看|找)?|看|确认|核实)(?:一下)?|根据|依据|按照?|基于|参考|参照|从|在|以|用)?\s*"
    r"(?:我们?\s*)?(?:(?:后台|本地|手动)\s*)?(?:已(?:经)?\s*)?录入\s*"
    r"(?:(?:的\s*)?(?:资料|数据)库?[中里内]?的?(?:查询|查看)?|的|(?=(?:性能|基准)?(?:测试|实测)资料))\s*"
    rf"(?:{TEST_MATERIAL}|(?:性能|基准)?(?:测试|实测)(?=[,。:]))[中里内]?的?"
    r"(?:(?:为准|回答)(?=[,。:]))?[\s,:、。]*"
)
SETTING = r"(?:测试环境|硬件配置|测试平台)"
_LOCATION_PREFIX = re.compile(rf"^{SETTING}(?:[中下里内][\s,:、。]*|[\s,:、。]+)")
_SEPARATOR = re.compile(r"[\s,、;:。!?()]+")
_TIME_UNIT = r"(?:毫秒|秒|ms|s)"
_UNITS = re.compile(rf"单位\s*[为是用:]?\s*{_TIME_UNIT}|以\s*{_TIME_UNIT}\s*为单位|\(\s*{_TIME_UNIT}\s*\)")
_RATE = re.compile(r"每秒.{0,24}(?:词元|令牌|tokens?)|(?:词元|令牌|tokens?)\s*/\s*(?:秒|s)")
_PERFORMANCE = r"(?:性能|基准测试|实测|跑分|(?:批量)?(?:总|输出)?吞吐量?|输出(?:延迟|时延)|benchmark)"
PERFORMANCE_OVERVIEW = re.compile(
    rf"{_PERFORMANCE}(?:测试|数据|报告|记录|结果|概览|汇总|对比|的|图表|柱状图)*"
    r"(?:有哪些|怎么样|是多少|有多少|呢|吗)?[?。!]*"
)
_CHANNEL_TERMS = {
    "batched": r"批量|批处理|batched|total_tps|总吞吐",
    "speed": r"speed[ -]?bench",
    "fixed": r"固定负载|fixed",
}
_METRIC_TERMS = {
    "total_tps": r"总吞吐量?|total_tps",
    "prompt_tps": r"提示词处理|预填充(?:速度)?|prefill|prompt_tps",
    "decode_tps": r"解码|decode|生成速度",
    "latency_s": r"延迟|时延|latency",
    "output_tps": r"输出吞吐|output_tps|输出速度",
}
_COVERAGE = r"实测(?:数据|记录|结果)?[吗呢]?[?。!]*$|(?:实测|测试|测)过(?=$|[^\u4e00-\u9fff]|[吗呢])"
COVERAGE_QUESTION = re.compile(_COVERAGE)
_AXIS = r"(?:大?模型|显卡|gpu|配置|卡数|组合|型号)"
_QUANTITY = r"(?:分别|各)?\s*有?\s*(?:多少|几|哪些|不同|所有|每|各)\s*[个种款台]?\s*"
_QUANTIFIED_AXIS = re.compile(rf"{_QUANTITY}{_AXIS}")
MODEL_COVERAGE = re.compile(
    r"(?:有实测的)?大?模型\s*的?\s*(?:(?:(?:实测|测试)\s*)?总?数(?!据)|(?:测试)?覆盖|列表|清单)|"
    rf"(?:(?:测试|实测|测)[过了]?)?{_QUANTITY}大?模型"
)
_STAGE_COVERAGE = re.compile(
    rf"(?:{'|'.join(_CHANNEL_TERMS.values())}|{'|'.join(_METRIC_TERMS.values())}|原生|native|{MTP_PATTERN.pattern})"
    rf"(?:量|速度|模式)?[\s)\]】]*(?:是否)?(?:有(?:没有)?|有无)?\s*(?:{_COVERAGE})"
)
_DEVICE_CLASS = r"(?:端|设备|平台)"
_DEVICE_QUALIFIER = rf"(?:\s+[\u4e00-\u9fff]{{1,6}}{_DEVICE_CLASS})?"
# Keep 采集端 in 相机 采集端. The following question can start immediately after a separate label.
_DEVICE_LABEL = rf"(?:\s+(?:{_DEVICE_CLASS}|硬件配置))?"
_CHART_TITLE = r"(?:performance|benchmark) *charts?"
_GPU_TEST = re.compile(
    rf"(?:gpu|显卡|大模型){_DEVICE_LABEL}\s*(?:的|有(?:哪些|没有|什么)?|是否有|为什么|为何|比较|对比)?\s*"
    rf"(?:{_CHART_TITLE}\s+)?"
    r"(?:大?模型\s*的?\s*(?=性能|基准|实测))?"
    rf"(?:原生|native)?\s*(?:(?:{'|'.join(_CHANNEL_TERMS.values())})\s*)?"
    rf"(?:{_PERFORMANCE}|{'|'.join(_METRIC_TERMS.values())}|"
    r"测试|推理|测速|速度|更快|提速|差距|并发)"
)
_SUBJECT = re.compile(
    r"^((?:[\u4e00-\u9fff]{2,16}?|[a-z0-9_-]{2,32})"
    rf"{_DEVICE_QUALIFIER}){_DEVICE_LABEL}\s*的?\s*"
    rf"(?=(?:请?{_REQUEST_VERB}\s*)?(?:"
    r"(?:是否有?|有没有|有无|已经?|没有|有)?\s*(?:大?模型\s*的?\s*)?(?:性能|基准)?\s*(?:测试|实测)|"
    rf"{MODEL_COVERAGE.pattern}|{_QUANTIFIED_AXIS.pattern}\s*(?:测试|实测)|吞吐量|延迟|时延))"
)
HARDWARE_COLUMN = re.compile(r"处理器|cpu|系统内存|内存|(?:单\s*gpu\s*)?显存")
# Insert only the boundary after a supported model or card count. Keep
# qualifiers such as 手机内存 attached to their original field.
HARDWARE_BOUNDARY = re.compile(
    rf"(?:{_DEVICE}(?:\s*[×*x]\s*{_CHOICES})?|{_CARDS.pattern}|{_GPU_COUNT.pattern})"
    rf"(?={HARDWARE_COLUMN.pattern}|gpu(?![a-z0-9]))"
)
_INVENTORY = r"(?:设备|配置)(?:清单|列表)"
_HARDWARE_ATTRIBUTE = re.compile(
    rf"{HARDWARE_COLUMN.pattern}|硬件配置|操作系统|(?:显卡|gpu)\s*(?:型号|配置)|{_INVENTORY}"
)
# Bind a device before the field, not a processor brand or a second field in a list.
_HARDWARE_OWNER = re.compile(
    rf"^(?!{_HARDWARE_ATTRIBUTE.pattern})([\u4e00-\u9fff]{{2,16}}?{_DEVICE_QUALIFIER}){_DEVICE_LABEL}\s*"
    r"(?:使用|搭载|采用|配备|用)?(?:的|什么|哪款)?\s*"
    rf"(?={_HARDWARE_ATTRIBUTE.pattern})"
)
# The location belongs to the heading in 设备清单里的路由器. After a
# separator it can start a device name instead, as in 设备清单 中继器.
_INVENTORY_PREFIX = re.compile(
    rf"^(?P<preposition>[在从])?\s*{_INVENTORY}"
    r"(?:(?:中|里面?|上面?|内(?!存))的?|的|\s+[中里内上](?:的|(?=[\s,:、。])))?[\s,:、。]*"
)
_INVENTORY_OWNER = re.compile(rf"([\u4e00-\u9fff]{{2,16}}{_DEVICE_QUALIFIER}){_DEVICE_LABEL}(?=\s|[。?]*$)")
_GENERIC_SUBJECT = re.compile(
    rf"已有|没有|是否|有没有|有无|{_AXIS}|gpu(?:[和与及]gpu)+|{SETTING}|"
    r"(?:这|本|该|此)(?:批|次|组)(?:实测|测试)?"
)
_GENERIC_HARDWARE = re.compile(
    rf"(?:{_HARDWARE_ATTRIBUTE.pattern})(?:型号|容量|大小)?|系统|"
    rf"(?:{_QUANTITY}|全部|有无|有没有|有什么)?(?:设备(?:配置)?|平台|终端|显卡(?:配置|设备)?|配置|硬件)|"
    r"(?:[这本该此][批次组轮]?)?(?:实测|测试)(?:机|时|中|用)?|使用|搭载|采用|配备"
)
_INFERENCE_READING = re.compile(
    rf"{_METRIC_TERMS['prompt_tps']}|(?:total|output|decode)_tps|(?<![a-z0-9])tps(?![a-z0-9])"
    r"|(?:生成|推理|批量)(?:总?吞吐|速度|延迟|时延)"
)
_WORKLOAD_READING = re.compile(
    rf"(?:gpu|显卡|大模型|原生|native|{'|'.join(_CHANNEL_TERMS.values())}|{MTP_PATTERN.pattern}|qualitative)"
    r"\s*"
    r"(?:(?:输出|总)?(?:吞吐|延迟|时延)|输出速度|latency|解码速度|decode\b)"
)
# Remove only grammatical links when binding a reading. An intervening
# subject such as a video codec, repair or network must remain visible.
_READING_LINK = re.compile(
    r"(?:请|麻烦|能否?|可以)?(?:帮我|给我)?(?:问|查询?|查找|告诉我|给出|列出|看看)(?:一下)?"
    r"|(?:(?:[这那](?:个|组|种|套)?|该|此|上述|以上|当前|相同)\s*)?"
    r"(?:模式|测试|设置|情况|条件|组合|配置|场景|参数|(?<!固定)负载)(?:上|下|时)?的?"
    r"|它的|[上时下]的?|的"
)
_BUS_READING = re.compile(
    r"(?:pci[- ]?e(?:xpress)?(?:\s*(?:gen\s*)?\d+(?:\.\d+)?)?"
    r"(?:\s*(?:[x×*]\s*\d+|\d+\s*[x×*]))?|总线|接口|网络)"
    r"(?:\s*(?:链路|接口|总线|通道|的|单向|双向|上行|下行|理论|实际|有效|峰值|最大)){0,6}\s*总?吞吐量"
)
RESOURCE_RATE = r"(?:占用|使用|利用|负载)率"
_RESOURCE_READING = re.compile(rf"{RESOURCE_RATE}|占用|用量|消耗")
_LOAD_VALUE = re.compile(rf"(?<![a-z])(?:{_LOAD_LABEL})\s*[=:为是]?\s*[{_NUMERALS}]+")
_POSTFIX_CONCURRENCY = re.compile(
    rf"(?<![a-z.{_NUMERALS}])({_NUMBER})\s*并发(?![数度]?\s*[=:为是]?\s*[{_NUMERALS}])"
)
_READING_LOAD = re.compile(
    rf"{_LOAD_VALUE.pattern}(?:\s*{_KILO})?(?:\s*tokens?)?(?![a-z0-9._]|点)"
    rf"|{_POSTFIX_CONCURRENCY.pattern}"
)
_READING_STAGE = re.compile(
    r"(?<![a-z0-9_-])(?:原生|native|批量|批处理|batched|固定负载|fixed|speed[ -]?bench|解码|decode|预填充|prefill)"
    r"(?![a-z0-9_-]|速度|延迟|时延|总?吞吐)(?:阶段|时|下)?"
)
_READING_CARDS = re.compile(
    rf"(?P<after>{_DEVICE})\s*[×*x]\s*{_CHOICES}(?![a-z0-9])"
    rf"|(?<![a-z0-9.]){_CHOICES}\s*[×*x]\s*(?P<before>{GPU_PATTERN})"
)


def reading_identity(text: str) -> str:
    """Remove recognized query conditions for label matching only. Keep the original name and units."""
    text = _INVENTORY_PREFIX.sub("", text, count=1)
    scan = re.sub("[A-Z]", lambda m: m[0].lower(), text)
    scan = re.sub(r"(?<=\d)x(?=[a-z]+\d)", "×", scan)
    chars = list(text)

    def remove(start: int, end: int):
        chars[start:end] = " " * (end - start)

    for count in _READING_CARDS.finditer(scan):
        if count["after"]:
            remove(count.end("after"), count.end())
        else:
            remove(count.start(), count.start("before"))
    # Protect both the name and the character offsets of versions and device codes.
    for pattern in (_GPU, _MODEL, _QUANT):
        scan = pattern.sub(lambda m: "#" * len(m[0]), scan)
    for pattern in (_CARDS, _GPU_COUNT, _TOKEN_PAIR, _READING_LOAD, MTP_PATTERN, _READING_STAGE):
        for match in pattern.finditer(scan):
            remove(*match.span())
    for length in _SPLIT.finditer(scan):
        if length.start(1) == length.start() and (suffix := _LENGTH_SUFFIX.match(scan, length.end())):
            remove(length.start(), suffix.end())
    return " ".join("".join(chars).split())


def _label_devices(text: str) -> str:
    """Keep any competing subject between a known identifier and a measurement."""
    labelled = _CARDS.sub("gpu", _GPU.sub("gpu", _GPU_COUNT.sub("gpu", text)))
    return _QUANT.sub("gpu", _MODEL.sub("gpu", labelled))


_RATE_CONTEXT = re.compile(
    rf"(?:gpu)+|显卡|原生|native|(?:原生)?(?:{'|'.join(_CHANNEL_TERMS.values())})|"
    rf"(?:{'|'.join(_METRIC_TERMS.values())})(?:时|阶段)?"
)


_MEMORY = r"(?:(?:单gpu)?显存|(?:系统)?内存)"
_CAPACITY = rf"({_MEMORY})的?(?:容量|大小)"
_RATE_FIELD = rf"({_MEMORY})的?{RESOURCE_RATE}"
_JOIN = r"(?:以及|[和与及、])"


def paired_capacity(text: str) -> str:
    """Accept an explicit capacity and rate pair for a single named setup."""
    question = re.split(r"[?。!;]", requested_test(text), maxsplit=1)[0]
    labelled = _label_devices(question).replace(" ", "")
    for first, second in ((_CAPACITY, _RATE_FIELD), (_RATE_FIELD, _CAPACITY)):
        pair = re.fullmatch(
            rf"(?:gpu){{1,2}}的?{first}{_JOIN}{second}(?:(?:分别|各)?(?:是|有)?多少)?", labelled,
        )
        if pair and pair[1][-2:] == pair[2][-2:]:
            return pair[1] if first == _CAPACITY else pair[2]
    return ""


def rate_subject(text: str) -> str:
    """Retain the resource immediately before a rate, even on a known GPU."""
    rate = re.search(RESOURCE_RATE, text)
    if not rate:
        return ""
    prefix = _label_devices(text[:rate.start()].rstrip().removesuffix("的").rstrip())
    # An unrecognised identifier such as GPU2 is a specific label. Neither
    # strip its number nor reinterpret the embedded GPU as every device.
    match = re.search(r"[\u4e00-\u9fff]+$|(?<![a-z0-9_-])[a-z0-9_-]+$", prefix)
    if not match or match[0].isdigit() or _LOAD_VALUE.fullmatch(match[0]):
        return ""
    name = match[0].rsplit("的", 1)[-1]
    return "" if name.endswith("显卡") or _RATE_CONTEXT.fullmatch(name) else name


def inference_query(text: str) -> bool:
    """Identify a measurement before an explicit GPU forces the website-only tool set."""
    # Reuse the dimensions without expanding comparison groups in the gateway.
    text = _normalise(text)
    if "吞吐量" in text and "吞吐量" in _BUS_READING.sub("", text):
        return True
    if not (_MODEL.search(text) or _QUANT.search(text) and _GPU.search(text)):
        return False
    if _RATE.search(text) or _INFERENCE_READING.search(text):
        return True
    # A model may only be background to a question about a repair delay,
    # video codecs or bus throughput. Bind generic metrics to the workload.
    labelled = _SPLIT.sub("gpu", _TOKEN_PAIR.sub("gpu", _LOAD_VALUE.sub("gpu", _label_devices(text))))
    if _WORKLOAD_READING.search(_SEPARATOR.sub(" ", _READING_LINK.sub(" ", labelled))):
        return True
    # Numeric input/output settings alone need not be a measurement request.
    first = _LOAD_VALUE.search(text)
    return bool(first and _LOAD_VALUE.search(text, first.end()) and _RESOURCE_READING.search(text))


def _benchmark(text: str, fields: dict, named: bool) -> bool:
    """Generic performance terms need either a GPU subject or a subject-free request."""
    if not text or _RATE.search(text) or re.search(r"并发推理|推理(?:性能|速度|吞吐|延迟)|speed[ -]?bench", text):
        return True
    if named and "metric" in fields and MTP_PATTERN.search(text):
        return True
    if fields.keys() & {"pp", "tg", "ctx", "concurrency", "split"}:
        if named or re.match(rf"pp|tg|ctx|输入|提示词|生成|上下文|并发|concurrency|{_NUMBER}\s*并发|\d+/\d+", text):
            return True
    labelled = _label_devices(text)
    if named:
        labelled = MTP_PATTERN.sub(" ", labelled)
    # Identifiers can precede or follow a metric. Ignore list separators and
    # display units only here, after parsing the actual measurement filters.
    labelled = _SEPARATOR.sub(" ", _UNITS.sub("", labelled)).strip()
    overview = labelled.replace("gpu", "").replace(" ", "")
    return bool(PERFORMANCE_OVERVIEW.fullmatch(overview) or _GPU_TEST.search(labelled)
                or re.search(r"显卡数量.{0,8}提速", labelled))


def _parts(pattern: re.Pattern, text: str) -> set[str]:
    if pattern is _GPU:
        values = [m[0] for m in pattern.finditer(text) if not text[m.start()].isdigit()
                  or numeric_device(text, *m.span())]
    else:
        values = pattern.findall(text)
    if pattern is _MODEL:
        # A caller may append the quantization to a model name or send it
        # separately. Check it as a distinct condition in both cases.
        # Keep model components separate so version digits cannot run into a
        # parameter count, e.g. the "1" in R1-0528 is not the start of R10.
        return {re.sub(r"(?<!\d)[-_]|[-_](?!\d)", "", _QUANT.sub("", s).strip("-_")).replace("_", "-")
                for s in values}
    if pattern is _QUANT:
        values = [re.sub(r"small|medium|large", lambda m: m[0][0], s.replace("fp", "f")) for s in values]
    return {re.sub(r"[-_ .]", "", s) for s in values}


def model_matches(found: str, wanted: str) -> bool:
    if not found.startswith(wanted):
        return False
    return len(found) == len(wanted) or not (wanted[-1].isdigit() and found[len(wanted)].isdigit())


def model_key(name: str) -> tuple[str, ...]:
    return tuple(_COMPONENT.findall(_QUANT.sub("", _normalise(name))))


def named_model(code: str, models: frozenset[tuple[str, ...]]) -> bool:
    key = model_key(code)
    return bool(key) and any(name[:len(key)] == key for name in models)


_CARD_CODE = re.compile(rf"(?<![\w./-]){GPU_PATTERN}(?![\w./-])")


def device_codes(device: str) -> set[str]:
    """A source label can include a marketing name but not an ambiguous code prefix."""
    return {re.sub(r"[ -]", "", m[0]) for m in _CARD_CODE.finditer(_normalise(device))}


def device_qualifier(value: str, code: str) -> bool:
    """Separate only a known attribute, card count or second device from a complete identifier."""
    if value == code or not value.startswith(code) or not (_GPU.fullmatch(code) or _SKU.fullmatch(code)):
        return False
    tail = value[len(code):]
    if join := re.match(_COMPARE, tail):
        return bool(_GPU.match(tail, join.end()) or _SKU.match(tail, join.end()))
    return bool(_CARDS.match(tail) or _GPU_COUNT.match(tail) or _HARDWARE_ATTRIBUTE.match(tail)
                or chart_heading(tail))


def matches_identifier(device: str, model: str, codes: set[str]) -> bool:
    """Use the same whole GPU codes and model-name boundaries as the query filters."""
    if device:
        keys = {re.sub(r"[-_ .]", "", code) for code in codes}
        text = _normalise(device)
        if keys & device_codes(text) or any(code.isalpha() and text.startswith(code + " ") for code in codes):
            return True
    if model:
        actual = frozenset((model_key(model),))
        return any(named_model(code, actual) for code in codes if not code.isdecimal())
    return False


def _quant_match(found: str, wanted: str) -> bool:
    return found == wanted or (wanted.endswith("k") and found[:-1] == wanted and found[-1] in "sml")


def _excluded(actual: set[str], excluded: frozenset[str]) -> bool:
    return any(_quant_match(value, q) for q in excluded for value in actual)


def reading_quantizations(text: str, strip_syntax: Callable[[str], str],
                          labels: tuple[str, ...]) -> tuple[str, tuple[frozenset[str], ...]]:
    """Bind precision to a single measure without detaching it from an approved name."""
    if not _QUANT.search(text):
        return text, ()
    limits, request = [], []
    text = _EXCLUDED_QUANT.sub(" ", requested_test(text))

    def extract(match: re.Match, *, before_measure: bool = False) -> str:
        # A precision inside an approved label belongs only to that name.
        # Do not turn the last model's Q4 into a filter for its neighbours.
        for label in labels:
            if not _QUANT.search(label):
                continue
            for name in re.finditer(re.escape(label), text):
                if name.start() <= match.start(1) < name.end():
                    if name.end() == match.end(1):
                        return text[:name.end()] + " " + text[match.end():]
                    return text
        if before_measure:
            subject = strip_syntax(text[:match.start()]).strip(" ,")
            # Unit fields are independent constraints. Ignore them only for
            # recognizing the subject, leaving each one in the query to check.
            if subject not in labels:
                subject = ",".join(part.strip() for part in subject.split(",")
                                   if part.strip() and not READING_UNIT.fullmatch(part.strip()))
            if subject and subject not in labels:
                # This may be a missing alternative such as “Oak、Unknown Q4”.
                return text
        limits.append(frozenset(_parts(_QUANT, match[1])))
        return text[:match.start()] + " " + text[match.end():]

    usage = READING_USAGE.search(text)
    if usage and not READING_USAGE.search(text, usage.end()):
        # Output hints may precede a labelled precision in the same field.
        # Leave the intervening words intact for the source and unit checks.
        stop = _READING_FIELD_END.search(text, usage.end())
        end = stop.start() if stop else len(text)
        if suffix := (USAGE_PRECISION.match(text, usage.end())
                      or TRAILING_PRECISION.search(text, usage.end(), end)):
            text = extract(suffix)
        before = text[:usage.start()]
        if prefix := _BEFORE_USAGE.search(before) or USAGE_PRECISION.match(before):
            text = extract(prefix, before_measure=True)
    for part in re.split("([,;])", text):
        field = strip_syntax(part.strip()) if _QUANT.search(part) else ""
        if (field and field not in labels
                and (match := _READING_QUANT.fullmatch(field) or USAGE_PRECISION.fullmatch(field))):
            limits.append(frozenset(_parts(_QUANT, match[1])))
        else:
            request.append(part)
    return "".join(request), tuple(limits)


def permits_precision(labels: tuple[str, ...], limits: tuple[frozenset[str], ...],
                      excluded: frozenset[str]) -> bool:
    """The approved subject and condition must establish the precision, never a trailing note."""
    if not (limits or excluded):
        return True
    actual = _parts(_QUANT, _normalise(" ".join(labels)))
    if len(actual) != 1 or _excluded(actual, excluded):
        return False
    value, = actual
    return all(any(_quant_match(value, wanted) for wanted in choices) for choices in limits)


def _card_counts(text: str) -> set[int | None]:
    # Count English GPU labels before substituting a GPU name with a placeholder.
    # Otherwise "pp 2048 R9700" also looks like "2048 GPU".
    counts = {_number(n) for n in _GPU_COUNT.findall(text)}
    counts.update(_number(n) for match in _CARDS.finditer(_GPU.sub("gpu", text))
                  for n in re.findall(_COUNT, match[match.lastindex]))
    return counts


_COMPARE = r"对比|比较|相比|比起|相较|以及|[和与及或跟;]|(?<![a-z])(?:and|vs\.?|versus)(?![a-z])|\s+/\s+"
_CARD_MODEL = rf"{_COUNT}\s*(?:张?卡|显卡)\s*[,、]?\s*(?:运行|使用)?\s*{_MODEL.pattern}"
_PAIRED_VERSION = re.compile(rf"({_CARD_MODEL})\s+(\d+(?:\.\d+)*)(?=\s*(?:{_COMPARE}|、)\s*{_CARD_MODEL})")


_PRESET_BOUNDARY = re.compile(
    rf"{GPU_PATTERN}|{_GPU_COUNT.pattern}|{_QUANT.pattern}|{_TOKEN_PAIR.pattern}|{_SPLIT.pattern}"
    rf"|{MTP_PATTERN.pattern}|{_LOAD_VALUE.pattern}(?:\s*{_KILO})?(?:\s*tokens?(?![a-z]))?|{_COMPARE}"
    rf"|(?<![a-z0-9._-])(?:{_CARDS.pattern}|\d+\s*并发)"
    rf"|(?<![a-z0-9])(?:{'|'.join(_CHANNEL_TERMS.values())}|{'|'.join(_METRIC_TERMS.values())}"
    r"|native|qualitative|output|tokens?|tps|cpu|gpu|graphics|quantization|benchmark(?! +charts?\b))(?![a-z0-9])"
    r"|(?<![a-z0-9_-])(?:of|for|using|with|on|at|compare|run)(?![a-z0-9_-])"
)
_CHART_HEADING = re.compile(rf"^{_CHART_TITLE} +(?=[a-z])")
_PRESET = re.compile(
    r"(?<![a-z0-9])(?:(模型|model\b)\s*[:为是]?\s*)?((?!model\b)[a-z][a-z0-9]*(?:[._ -]+[a-z0-9]+)*)"
)
_FOLLOWING_QUANT = re.compile(rf"[ _-]*{_QUANT.pattern}")
_COMPONENT = re.compile(r"[a-z\u4e00-\u9fff]+|\d+[a-z0-9\u4e00-\u9fff]*|(?<=\d)\.(?=\d)")
_QUANT_LIMIT = re.compile(rf"(?:[仅只](?:限|查(?:询)?|看|用|要)|限定?){_QUANT_LABEL}\Z")


def _separator_text(text: str) -> str:
    """Find separators outside explicit names, retaining offsets into the original string."""
    return _LOCAL_MODEL.sub(lambda m: "." * len(m[0]), text)


def _split_presets(text: str, pattern: str) -> list[str]:
    parts = []
    pos = 0
    for match in re.finditer(pattern, _separator_text(text)):
        parts.append(text[pos:match.start()])
        pos = match.end()
    return [*parts, text[pos:]]


def _preset_groups(text: str):
    """Commas between attributes stay local until a new configuration starts."""
    for arm in _split_presets(text, rf"{_COMPARE}|[、/](?=\s*{_QUANT.pattern})"):
        start = 0
        seen = set()
        for item in re.finditer("[^,、]+", arm):
            part = item[0]
            labels = {key for key, match in (
                ("gpu", _GPU.search(part)), ("cards", _card_counts(part)), ("model", _record_models(part))
            ) if match}
            if seen & labels:
                yield arm[start:item.start()]
                start = item.start()
                seen.clear()
            seen.update(labels)
        yield arm[start:]


def _record_quantizations(text: str) -> frozenset[frozenset[str]]:
    """A model suffix and a separate single requirement apply in either order."""
    options = set()
    for group in _preset_groups(text):
        suffixes, separate = set(), set()
        limited = False
        end = 0
        for match in _QUANT.finditer(group):
            start = match.start()
            if start >= 2 and group[start - 1] in "-_" and group[start - 2].isalnum():
                suffixes.update(_parts(_QUANT, match[0]))
            else:
                separate.update(_parts(_QUANT, match[0]))
                limited |= bool(_QUANT_LIMIT.search(group[end:start]))
            end = match.end()
        values = suffixes | separate
        if len(values) == 2 and (len(suffixes) == 1 or limited):
            options.add(frozenset(values))
        else:
            options.update(frozenset([q]) for q in values)
    return frozenset(options)


def _record_models(text: str) -> frozenset[tuple[str, ...]]:
    return frozenset(key for name, _ in _model_labels(text) if (key := model_key(name)))


_LOCAL_MODEL = re.compile(
    r"(?<!\w)(推理模型|软件模型|软件型号|模型型号|模型名称|模型|model)(?:\s*[:=为是]\s*|\s+)([\u4e00-\u9fff][\w.-]*)"
)
_NEXT_MODEL = re.compile(rf"(\s+(?:{_COMPARE}|/)\s+|\s*、\s*)([\u4e00-\u9fff][\w.-]*)")


def model_heading(value: str, phrase: str) -> bool:
    """Do not treat a request for model coverage or a test result as a software name."""
    if value.isascii():
        return False
    name = value.removeprefix("的")
    return bool(MODEL_COVERAGE.match(phrase) or PERFORMANCE_OVERVIEW.fullmatch(name)
                or attribute_request(name) or name == "量化")


def _local_names(text: str, masked: str | None = None):
    # A connector inside a name is not a field separator. Keep the original
    # span before masking and inherit an explicit heading across distinct alternatives.
    for label in _LOCAL_MODEL.finditer(text):
        if not model_heading(label[2], text[label.start():]):
            yield label
            yield from _local_siblings(text, label.end())
    if masked is None:
        masked = _PRESET_BOUNDARY.sub(lambda m: "," * len(m[0]), text)
    for label in _PRESET.finditer(masked):
        if label[1]:
            yield from _local_siblings(text, label.end())


def _local_siblings(text: str, offset: int):
    while True:
        if quant := _FOLLOWING_QUANT.match(text, offset):
            offset = quant.end()
        if not (label := _NEXT_MODEL.match(text, offset)):
            return
        if model_heading(label[2], "模型 " + label[2]) or _PRESET_BOUNDARY.fullmatch(label[2]):
            return
        yield label
        offset = label.end()


def _model_labels(text: str):
    """A versioned software name can span several words, even two known model families."""
    if "模型" not in text and "软件型号" not in text and not re.search("[a-z]", text):
        return
    # Do not let a GPU, a quantization or an input length extend the software name.
    text = _PAIRED_VERSION.sub(r"\1-\2", text)
    masked = _PRESET_BOUNDARY.sub(lambda m: "," * len(m[0]), text)
    # A chart percentile is not a second software version. Leave model
    # components such as Cedar-P50 and explicit "模型 P50" intact.
    if "p50" in masked and any(re.search(term, text) for term in _METRIC_TERMS.values()):
        masked = re.sub(r"(?<![a-z0-9_-])p50(?![a-z0-9_-])",
                        lambda m: m[0] if re.search(r"(?:模型|model)\s*[:为是]?\s*$", text[:m.start()]) else ",,,",
                        masked)
    # A local-language label can contain a version that also looks like a bare
    # ASCII model. Parse it once, keeping the original offsets for value checks.
    if "模型" in text or "软件型号" in text or "model" in text:
        chars = list(masked)
        for label in _local_names(text, masked):
            yield label[2], label
            chars[label.start():label.end()] = "," * len(label[0])
        masked = "".join(chars)
    for label in _PRESET.finditer(masked):
        # A leading chart heading can precede the preset in a tool query.
        # Keep explicit model names, internal words and hyphenated names intact.
        name = label[2] if label[1] else _CHART_HEADING.sub("", label[2])
        if (label[1] or _MODEL.search(name) or re.search(r"\d", name)
                or _FOLLOWING_QUANT.match(text, label.end())):
            yield name, label


def model_label(text: str) -> bool:
    """An unlisted alternative needs an identifiable name, not a free-form restriction."""
    return bool(_PRESET.fullmatch(text) and _record_models(text))


@dataclass(slots=True)
class Conditions:
    devices: set[str]
    models: set[str]
    quant: set[str]
    fields: dict[str, set]
    benchmark: bool
    topic: str = ""
    comparisons: tuple[tuple[Conditions, ...], ...] = ()
    hardware_topic: bool = False
    excluded_quants: frozenset[str] = frozenset()
    record_models: frozenset[tuple[str, ...]] = frozenset()
    record_quants: frozenset[frozenset[str]] = frozenset()
    record_comparisons: tuple[tuple[Conditions, ...], ...] | None = None

    def dimensions(self) -> dict[str, set]:
        return dict(self.fields, gpu=self.devices, model=self.models, quantization=self.quant)

    def reading_conditions(self) -> Conditions:
        """Exact reading labels own model and precision. Retain the hardware and workload checks."""
        if not (self.models or self.quant):
            return self
        groups = tuple(tuple(arm.reading_conditions() for arm in group) for group in self.comparisons)
        return replace(self, models=set(), quant=set(), comparisons=groups)

    def identifies(self, text: str) -> bool:
        """Reject near misses before a semantic score can promote them."""
        if self.devices and not self.devices.intersection(_parts(_GPU, text)):
            return False
        quant = _parts(_QUANT, text) if self.quant or self.excluded_quants else set()
        if self.excluded_quants and (not quant or _excluded(quant, self.excluded_quants)):
            return False
        if self.quant and not any(_quant_match(f, w) for f in quant for w in self.quant):
            return False
        if self.models:
            present = _parts(_MODEL, text)
            if not any(model_matches(found, wanted) for found in present for wanted in self.models):
                return False
        return True

    def matches(self, row: dict) -> bool:
        if not all(row[key] in values for key, values in self.fields.items()):
            return False
        groups = self.comparisons if self.record_comparisons is None else self.record_comparisons
        if any(not any(arm.matches(row) for arm in group) for group in groups):
            return False
        # A suffix in a software name cannot supply the measured quantization.
        if self.devices and self.devices.isdisjoint(_parts(_GPU, _normalise(row["gpu"]))):
            return False
        if self.quant or self.record_quants or self.excluded_quants:
            actual = _parts(_QUANT, _normalise(row["quantization"]))
            if not actual or _excluded(actual, self.excluded_quants):
                return False
            if self.quant or self.record_quants:
                options = self.record_quants or ((wanted,) for wanted in self.quant)
                if not any(all(_quant_match(value, q) for q in group) for group in options for value in actual):
                    return False
        if self.record_models:
            name = model_key(row["model"])
            return any(name[:len(wanted)] == wanted for wanted in self.record_models)
        return not self.models or any(model_matches(f, w) for f in _parts(_MODEL, _normalise(row["model"]))
                                      for w in self.models)

    def matches_fact(self, text: str, *, hardware: Conditions | None = None) -> bool:
        text = _normalise_conditions(text)
        if hardware is not None and self.devices and not self.devices.intersection(hardware.devices):
            return False
        if not self.identifies(text):
            return False
        if not self.matches_comparisons(text, hardware=hardware):
            return False
        # A qualified metric about another subject is not evidence. A
        # semantic match without an explicit competing label remains usable.
        if self.topic and self.topic not in text:
            if self.hardware_topic:
                return False
            other = _HARDWARE_OWNER.match(text) or _SUBJECT.match(text)
            if (other and not self.topic.endswith(other[1])) or _GPU.search(text) or _GPU_TEST.search(text):
                return False
        if not self.fields:
            return True
        actual = _parse(text)
        if hardware is not None and "cards" in hardware.fields:
            actual.fields["cards"] = hardware.fields["cards"]
        return all(allowed.intersection(actual.fields.get(key, ())) for key, allowed in self.fields.items())

    def matches_comparisons(self, text: str, *, hardware: Conditions | None = None) -> bool:
        return all(any(arm.matches_fact(text, hardware=hardware) for arm in group) for group in self.comparisons)


def requested_test(text: str) -> str:
    """Remove a leading source reference without discarding any test conditions."""
    question = _REQUEST.sub("", text) or text
    if source := _TEST_SOURCE.match(question):
        question = _REQUEST.sub("", question[source.end():])
    # A tool query can put more than one section heading before the device.
    # Keep the requested hardware fields, even if there is no model name.
    if "模型" in question or _HARDWARE_ATTRIBUTE.search(question):
        while location := _LOCATION_PREFIX.match(question):
            question = _REQUEST.sub("", question[location.end():])
    return question


def _equipment(question: str) -> tuple[str, bool]:
    """Return the subject and whether it owns an explicit hardware or inventory request."""
    inventory = _INVENTORY_PREFIX.match(question)
    if inventory:
        question = question[inventory.end():]
        if inventory["preposition"] or question.startswith("请"):
            question = _REQUEST.sub("", question)
    if MODEL_COVERAGE.match(question) or _QUANTIFIED_AXIS.match(question):
        return "", False
    # A field following the device is a request, not part of its name.
    owner = _HARDWARE_OWNER.match(question)
    topic = owner or _SUBJECT.match(question)
    if inventory and not topic and not _HARDWARE_ATTRIBUTE.match(question):
        # A translated keyword may follow the original device name.
        owner = topic = _INVENTORY_OWNER.match(question)
    if not topic or (owner and _GENERIC_HARDWARE.fullmatch(owner[1])):
        return "", False
    # A count can be unqualified or refer to equipment absent from the table.
    # Keep the name in 手机有哪些模型实测过 and in 路由器配置测试.
    name = topic[1]
    if _GENERIC_SUBJECT.fullmatch(_label_devices(name)):
        return "", False
    return name, bool(owner or inventory)


def _statement_owner(text: str) -> str:
    """Recognise an explicit owner independently of which device was requested."""
    if prefix := _INVENTORY_PREFIX.match(text):
        text = text[prefix.end():]
    if _HARDWARE_ATTRIBUTE.match(text):
        return ""
    if owner := _HARDWARE_OWNER.match(text):
        return owner[1]
    label, colon, value = text.partition(":")
    if colon and _HARDWARE_ATTRIBUTE.match(value.lstrip()):
        return label.strip()
    if field := _HARDWARE_ATTRIBUTE.search(text):
        prefix = text[:field.start()].strip()
        if _GPU.search(prefix) or re.fullmatch(r"[a-z0-9_.-]+(?:\s*的)?", prefix):
            return prefix
    return ""


def hardware_statements(line: str, topic: str):
    """Return contiguous source spans and the claims starting at the actual owner."""
    owners = []
    last_field = 0
    for part in re.finditer(r"[^,，;；。!?！？、]+", line):
        text = _normalise(part[0]).strip(" *-_")
        owner = _statement_owner(text)
        if owner and not owners:
            owners.append((owner, 0, part.start()))
        elif owner:
            # Only a sentence or semicolon boundary can attach an intervening
            # restriction to one side. Never stitch a prefix onto a later owner.
            gap = line[last_field:part.start()]
            boundaries = list(re.finditer(r"[;；。!?！？]", gap))
            if owners[-1][0] == owner and not (
                len(boundaries) == 1 and gap[boundaries[0].end():].strip(" ,，、")
            ):
                last_field = part.end()
                continue
            if len(boundaries) == 1:
                start = last_field + boundaries[0].end()
            elif boundaries or gap.strip(" ,，、") or owners[-1][1] != owners[-1][2]:
                return
            else:
                start = part.start()
            owners.append((owner, start, part.start()))
        if owner or _HARDWARE_ATTRIBUTE.match(text):
            last_field = part.end()
    for index, (owner, start, declaration) in enumerate(owners):
        if owner == topic:
            end = owners[index + 1][1] - 1 if index + 1 < len(owners) else len(line)
            yield line[start:end].strip(), line[declaration:end].strip()


def token_lengths(text: str) -> set[int]:
    """Return number positions in a workload list or a length with its label after it."""
    text = text.lower()
    offsets = {m.start(2) + n.start() for m in _LOAD_LIST.finditer(text)
               for n in re.finditer(r"\d+", m[2])}
    offsets.update(m.start() for m in _SPLIT.finditer(text) if m.start() == m.start(1)
                   and _LENGTH_SUFFIX.match(text, m.end()))
    return offsets


def _parse(text: str) -> Conditions:
    fields = {}
    used = set()
    thousands = [(m, _LENGTH_SUFFIX.match(text, m.end()) if m.start() == m.start(1) else None)
                 for m in _SPLIT.finditer(text)]
    for key, terms in _FIELDS.items():
        # A bare output number is a token count only in a generation context.
        if key == "tg" and ("pp" in fields or any(s and s.lastgroup == "pp" for _, s in thousands)
                            or re.search(r"并发|上下文|ctx|tokens?|解码|decode|批量|固定负载|speed[ -]?bench", text)):
            terms += "|输出|output"
        matches = list(re.finditer(rf"(?:{terms})\s*[=:为是]?\s*({_NUMBER})\s*({_KILO})?", text))
        used.update(m.start(1) for m in matches)
        numbers = [(_number(m[1]), m[2]) for m in matches]
        if key == "concurrency" and "并发" in text:
            # Separate arms may use "4并发" and "并发8" in either order.
            # The preceding count must not be part of a device or another load.
            masked = _GPU.sub(lambda m: " " * len(m[0]), text)
            for match in _POSTFIX_CONCURRENCY.finditer(masked):
                if match.start(1) not in used:
                    numbers.append((_number(match[1]), ""))
                    used.add(match.start(1))
        if numbers:
            fields[key] = {n * (1024 if k else 1) for n, k in numbers if n is not None}
            if any(n is None for n, _ in numbers):
                fields[key].clear()
    for pair in _TOKEN_PAIR.finditer(text):
        for i, field in enumerate(("pp", "tg"), 1):
            used.add(pair.start(i))
            if field not in fields or fields[field]:
                fields.setdefault(field, set()).add(int(pair[i]))
    # A length, model version or precision ending one comparison arm
    # is not a card count in the next arm, e.g. "Qwen4 与 三卡".
    card_text = re.sub(_NUMBER, lambda m: "#" if m.start() in used else m[0], text) if used else text
    # Only bind a spaced version across a list separator when both arms name their own hardware.
    card_text = _PAIRED_VERSION.sub(r"\1-\2", card_text)
    cards = _card_counts(_QUANT.sub("#", _MODEL.sub("#", card_text)))
    if cards:
        fields["cards"] = set() if None in cards else cards
    # A split and an independently specified token count may both end in K.
    for match, suffix in thousands:
        if match.start(1) in used:
            continue
        if suffix:
            key = suffix.lastgroup
            if key not in fields or fields[key]:
                fields.setdefault(key, set()).add(int(match[1]) * 1024)
        elif re.search(r"吞吐|延迟|测试|测速|bench|throughput", text):
            fields.setdefault("split", set()).add(f"throughput_{match[1]}k")
    if "qualitative" in text:
        fields.setdefault("split", set()).add("qualitative")
    fields["channel"] = {name for name, pattern in _CHANNEL_TERMS.items() if re.search(pattern, text)}
    fields["metric"] = {name for name, pattern in _METRIC_TERMS.items() if re.search(pattern, text)}
    if not fields["metric"] and "吞吐" in text:
        fields["metric"] = {"total_tps", "output_tps"}
    mtp = {a or b for a, b in MTP_PATTERN.findall(text)}
    if mtp:
        fields["mode"] = {"on" if value in ("on", "开启", "启用") else "off" for value in mtp}
    elif re.search(r"原生|native", text):
        fields["mode"] = {"native"}
    # Empty sets for explicit but unreadable numerical constraints are
    # intentional. Both textual and structured evidence must fail closed.
    for optional in ("channel", "metric"):
        if not fields[optional]:
            del fields[optional]
    devices, models, quant = _parts(_GPU, text), _parts(_MODEL, text), _parts(_QUANT, text)
    question = requested_test(text)
    # A named workload can be a coverage question without a token count.
    # Bind the question to that stage, never to a nearby resource attribute.
    coverage = bool(devices and models and _STAGE_COVERAGE.search(question))
    named = bool(devices or models or quant)
    test = coverage or _benchmark(question or text, fields, named)
    # Generic model tests and counts can both refer to other equipment.
    # A benchmark hint alone cannot override that explicit subject.
    subject, hardware = _equipment(question) if not test or (not named and "模型" in question) else ("", False)
    return Conditions(devices, models, quant, fields, test and not subject, subject, hardware_topic=hardware)


def _workload(fields: dict[str, set]) -> frozenset[str]:
    """Only a clause naming both a workload and a measurement can stand alone."""
    if not fields.get("metric"):
        return frozenset()
    if fields.get("channel"):
        return frozenset(fields["channel"])
    return frozenset({"native"}) if "native" in fields.get("mode", ()) else frozenset()


_WORKLOAD_FIELDS = {"channel", "mode", "split", "metric"}
_GROUP_BREAK = re.compile(
    # A named device following a closed group starts another arm, even inside a wrapper.
    rf"(?P<device>(?<=[)\]】])\s*(?:(?:{_COMPARE}|[,、/|+&])\s*)?(?=(?:[(\[【]\s*)?{GPU_PATTERN}))"
    rf"|{_COMPARE}|(?<=[)\]】])\s*/\s*|[()\[\]【】,、]"
)


def _outer_clauses(text: str, *, commas: bool = True) -> list[str]:
    """Separate complete alternatives without splitting a parenthesized list of attributes."""
    closing = {"(": ")", "[": "]", "【": "】"}
    stack, parts = [], []
    start = 0
    for match in _GROUP_BREAK.finditer(_separator_text(text)):
        token = match[0]
        if token in closing:
            stack.append(closing[token])
        elif token in closing.values():
            if not stack or stack.pop() != token:
                return []
        elif match.lastgroup == "device" or (not stack and (commas or token not in {",", "、"})):
            parts.append(text[start:match.start()])
            start = match.end()
    return [*parts, text[start:]] if parts and not stack else []


def _comparison_groups(parts: list[str], varied: dict[str, set], *, bind_workloads: bool = True):
    clauses = []
    for part in parts:
        if part.strip():
            fields = _parse(part).dimensions()
            if "record_model" in varied:
                fields["record_model"] = _record_models(part)
            if "record_quant" in varied:
                fields["record_quant"] = _record_quantizations(part)
            clauses.append(fields)
    workloads = {_workload(clause) for clause in clauses} - {frozenset()}
    separate = bind_workloads and len(workloads) > 1
    groups = []
    for local in clauses:
        options = {k for k in varied if local.get(k)}
        workload = separate and _workload(local)
        if not options and not workload:
            continue
        # A bare continuation like "和三卡" or "与延迟" extends a list.
        # A complete configuration or a distinct workload starts a new arm.
        if (groups and not local["gpu"] and not workload and len(options) == 1
                and options <= {"cards", "metric"}):
            key, = options
            if key in groups[-1]:
                groups[-1][key].update(local[key])
                continue
        groups.append(local)
    # Bind only dimensions stated in the same clauses. A separate list of
    # loads or presets must not erase a complete list of device/count pairs.
    bindings = defaultdict(set)
    for key, values in varied.items():
        positions = tuple(i for i, g in enumerate(groups) if g.get(key))
        if len(positions) > 1 and set().union(*(groups[i][key] for i in positions)) == values:
            bindings[positions].add(key)
    workloads = tuple(i for i, g in enumerate(groups) if _workload(g)) if separate else ()
    if workloads:
        bindings[workloads].update(_WORKLOAD_FIELDS)
    bindings = {idx: keys for idx, keys in bindings.items() if len(keys) >= 2}
    # At equal coverage keep co-located fields together before counting alternatives.
    score = sum(map(len, bindings.values())), -len(bindings), sum(map(len, bindings))
    return score, bindings, groups, workloads


def _comparison_plans(text: str, varied: dict[str, set]):
    # A comma may introduce a property or a new alternative. Compare both
    # readings at the same nesting level before considering inner lists.
    bind_workloads = True
    for outer in (True, False):
        if outer and not re.search(r"[(\[【]", text):
            continue
        choices = []
        if "record_quant" in varied:
            # A comma can separate both attributes and complete presets in a single comparison.
            choices.append(_comparison_groups(list(_preset_groups(text)), varied, bind_workloads=bind_workloads))
        for commas in (False, True):
            if commas and not re.search("[,、]", text):
                continue
            parts = (_outer_clauses(text, commas=commas) if outer
                     else _split_presets(text, _COMPARE + ("|[,、]" if commas else "")))
            if parts:
                choices.append(_comparison_groups(parts, varied, bind_workloads=bind_workloads))
        if not choices:
            continue
        _, bindings, groups, workloads = max(choices, key=lambda item: item[0])
        if not bindings:
            continue
        yield bindings, groups, workloads
        # A separate list such as (model A Q4, model B Q6) can still bind
        # its own fields. It cannot break an established device/load pair.
        bound = set().union(*bindings.values())
        varied = {key: values for key, values in varied.items() if key not in bound}
        bind_workloads = bound.isdisjoint(_WORKLOAD_FIELDS)
        if not varied or (len(varied) == 1 and not _WORKLOAD_FIELDS.intersection(varied)):
            return


def _comparisons(text: str, scope: Conditions, *, records: bool = False):
    dimensions = scope.dimensions()
    if records:
        dimensions.pop("model")
        dimensions["record_model"] = scope.record_models
        if scope.record_quants:
            dimensions.pop("quantization")
            dimensions["record_quant"] = scope.record_quants
    varied = {key: values for key, values in dimensions.items() if len(values) > 1}
    channels = scope.fields.get("channel", ())
    if len(varied) < 2 and not (len(channels) > 1 or channels and re.search(r"原生|native", text)):
        return ()

    if "record_model" in varied:
        # After splitting, each arm must still know which words name the
        # software. Expand the shared heading only in the comparison text.
        positions = {label.start(2) for label in _local_names(text) if label.re is _NEXT_MODEL}
        for start in sorted(positions, reverse=True):
            text = text[:start] + "模型 " + text[start:]
    comparisons = []
    for bindings, groups, workloads in _comparison_plans(text, varied):
        if workloads and not records:
            # Workload-specific fields need not exist in every arm.
            for key in _WORKLOAD_FIELDS:
                if all(key in groups[i] for i in workloads):
                    scope.fields[key] = set().union(*(groups[i][key] for i in workloads))
                else:
                    scope.fields.pop(key, None)
        for positions, keys in bindings.items():
            arms = []
            for i in positions:
                filters = {k: groups[i][k] for k in keys if k in groups[i]}
                arms.append(Conditions(filters.pop("gpu", set()), filters.pop("model", set()),
                                       filters.pop("quantization", set()), filters, False,
                                       record_models=filters.pop("record_model", frozenset()),
                                       record_quants=filters.pop("record_quant", frozenset())))
            comparisons.append(tuple(arms))
    return tuple(comparisons)


def conditions(text: str) -> Conditions:
    """Bind conditions given together. A shared qualifier still applies to every alternative."""
    text = _TOKEN_PAIR.sub(r"\1/\2", _normalise_conditions(text))
    # Keep "输入 512 和 2048" together before splitting comparison arms.
    # Require a clear boundary so "输入 512 和 3 卡" retains its GPU count.
    text = _LOAD_LIST.sub(lambda m: " ".join(m[1] + n for n in re.split(_LOAD_JOIN, m[2])), text)
    excluded = frozenset(q for item in _EXCLUDED_QUANT.findall(text) for q in _parts(_QUANT, item))
    if excluded:
        text = _EXCLUDED_QUANT.sub(" , ", text)
    scope = _parse(text)
    scope.excluded_quants = excluded
    scope.record_models = _record_models(text)
    if len(scope.quant) > 1:
        # Bind presets even when their suffix agrees with a separate field.
        scope.record_quants = _record_quantizations(text)
    # Only a typed record has an authoritative software label. Keep free-text
    # comparisons independent when one name contains multiple family words.
    if scope.record_quants or (scope.record_models and (len(scope.record_models) > 1 or len(scope.models) > 1)):
        scope.record_comparisons = _comparisons(text, scope, records=True)
    scope.comparisons = _comparisons(text, scope)
    return scope


def identity(row: dict) -> tuple:
    return _IDENTITY(row)


_OTHER_STAT = re.compile(
    r"平均|均值|峰值|最[大小高低]|极[值大小]|分位|"
    r"(?<![a-z0-9_-])(?:average|avg|mean|min(?:imum)?|max(?:imum)?|peak|percentile|"
    r"p(?!50(?![.\d]))\d+(?:\.\d+)?)(?![a-z0-9_-])", re.I,
)
_CHART_FIELDS = {
    key: rf"(?:{title}|{key}|{_METRIC_TERMS[key]})"
         r"(?:\s*(?:的\s*)?(?:中位[数值]|median|p50(?:\s*值)?))?"
    for key, (title, _) in METRICS.items()
}
_CHART_LABELS = {
    key: re.compile(rf"(?:{_COUNT}卡)?(?:原生)?{label}$") for key, label in _CHART_FIELDS.items()
}
# Exact value links are shared with the query-side quantity parser.
_VALUE_LINK = r"(?:(?:是不是|(?:是否\s*)?(?:等于|[为是]))(?:\s*[:=])?|[:=])"
VALUE_LINK_END = re.compile(rf"{_VALUE_LINK}\s*$")
_VALUE_LINK_AFTER = re.compile(rf"\s*{_VALUE_LINK}")
_CHART_VALUE = re.compile(
    rf"(?:^|(?:{'|'.join(_CHART_FIELDS.values())}|吞吐量?)\s*"
    rf"(?:(?P<link>(?:大?约)?{_VALUE_LINK})\s*)?)"
    rf"(?<![a-z])(?P<number>{READING_NUMBER.pattern})", re.I,
)


def field_request(field: str, phrase: str) -> bool:
    """A count or an inventory heading requests data without assigning a particular value."""
    return bool(_QUANTIFIED_AXIS.fullmatch(field) or _INVENTORY_PREFIX.match(phrase))


def attribute_request(text: str) -> bool:
    """An adjacent column name or a coverage question need not identify a device."""
    return bool(_HARDWARE_ATTRIBUTE.fullmatch(text) or MODEL_COVERAGE.match(text)
                or re.fullmatch(_AXIS, text) or chart_heading(text))


def chart_heading(text: str) -> bool:
    """A statistic can be part of the field, even if no table carries that heading."""
    return any(pattern.fullmatch(text) for pattern in _CHART_LABELS.values())


def numeric_device(text: str, start: int, end: int) -> bool:
    """A numeric GPU name ending in S can also spell a reading in seconds."""
    if not _GPU.fullmatch(text[start:end].casefold()):
        return False
    before = text[:start].casefold().strip()
    if _REQUEST.fullmatch(before):
        return not _VALUE_LINK_AFTER.match(text, end)
    # A sign or a fractional part can precede the same digit sequence.
    before = before.rstrip("+−-").rstrip()
    if not before or before.endswith(".") or _CHART_LABELS["latency_s"].search(before):
        return False
    if link := VALUE_LINK_END.search(before):
        # A device field assigns an identifier, unlike a latency in seconds.
        field = before[:link.start()].rstrip()
        if field.endswith(("型号", "机型", "设备", "显卡", "gpu")):
            return True
        return bool(MEASUREMENT.search(field))
    return True


def _non_median(question: str) -> bool:
    """Keep statistics in multi-word presets and explicitly named models inside their own labels."""
    if not _OTHER_STAT.search(question):
        return False
    text = _normalise(question)
    masked = list(text)
    for name, label in _model_labels(text):
        if label[1] or not _OTHER_STAT.fullmatch(name):
            end = label.end(2)
            masked[end - len(name):end] = " " * len(name)
    return bool(_OTHER_STAT.search("".join(masked)))


def _missing_chart_unit(question: str, measured: set[int]) -> bool:
    """A number assigned to a metric needs a parsed unit, even when other values were recognized."""
    for match in _CHART_VALUE.finditer(question):
        start = match.start("number")
        if start in measured:
            continue
        # Bare card counts, splits and loads may follow a field or lead a question.
        tail = _normalise_conditions(question[start:])
        if match["link"] or not any(pattern.match(tail) for pattern in (
                _GPU, _CARDS, _GPU_COUNT, _READING_CARDS, _SPLIT, _TOKEN_PAIR, _POSTFIX_CONCURRENCY)):
            return True
    return False


def record_filter(query: str, quantities=None, *, full_query: str = "") -> Callable[[dict], bool]:
    """Every explicit reading must be the reported median of this one record."""
    from unicodedata import normalize
    from . import knowledge_subjects as subjects, knowledge_table_claims as claims

    query = normalize("NFKC", query)
    # Official comparisons can be split into separate target strings. Retain explicit
    # field constraints even when a product boundary falls inside a field assignment.
    bindings = subjects.explicit_identifiers(full_query or query)
    if bindings:
        text = _normalise(full_query or query)
        bindings = subjects.unbound_identifiers(bindings, devices=_parts(_GPU, text),
                                                models=_record_models(text), record=True)
    if quantities is None:
        quantities = claims.lookup(query)
    # Request syntax is not a heading. Keep offsets in the original query for unit and name checks.
    question = requested_test(query.lstrip()).lstrip()
    start = len(query) - len(question)
    if _non_median(question) or _missing_chart_unit(question, {q.start - start for q in quantities}):
        return lambda row: False
    if quantities:
        # Presets in other comparison arms can also carry sizes such as “8B”.
        names = (name for name, _ in _model_labels(query.casefold()))
        quantities = claims.excluding_names(query, quantities, names)
    if not quantities and not bindings:
        return lambda row: True
    leading = {key for key, pattern in _METRIC_TERMS.items()
               if re.search(pattern, question, re.I)} if quantities and quantities[0].start == start else set()

    def matches(row):
        if not subjects.identifies(bindings, device=row["gpu"], model=row["model"]):
            return False
        names = row["gpu"], row["model"]
        metric = row["metric"]
        if metric not in _CHART_LABELS:
            return False
        for q in claims.excluding_names(query, quantities, names):
            # A SPEED-Bench split can follow a second token count.
            if (not q.metric and q.value[1].lower() == "k" and row["split"] == f"throughput_{q.value[0]}k"
                    and re.search(r"(?:^|\d|throughput|延迟|吞吐量?)\s*$", query[start:q.start], re.I)):
                continue
            # A leading number has no heading to its left. Only one explicit
            # metric in the question can identify what is being checked.
            if q.start == start:
                if leading != {metric} or not q.matches(str(row["median"]), METRICS[metric][1]):
                    return False
                continue
            title = _CHART_LABELS[metric].search(q.prefix)
            if not title or not claims.compatible(
                    q.bind(title[0]), title[0], str(row["median"]), METRICS[metric][1]):
                return False
        return True

    return matches


def distinct(entries: dict[str, dict], query: Conditions, *, for_platform: bool = False) -> dict[str, list[dict]]:
    """Deduplicate two projections and withhold every conflicting measurement."""
    from .fragment_scope import serving_copy

    if not (query.benchmark or for_platform):
        return {}
    groups = defaultdict(dict)
    for entry in entries.values():
        for fragment in serving_copy(entry)["fragments"]:
            for row in fragment.get("records", []):
                if row["metric"] not in METRICS or row["channel"] not in CHANNELS or not query.matches(row):
                    continue
                key = identity(row)
                records = groups[entry["dataset"]]
                if key not in records:
                    records[key] = row
                elif (prior := records[key]) and reading(prior) != reading(row):
                    records[key] = None
    return {group: [value for value in rows.values() if value] for group, rows in groups.items()}


def describe(row: dict) -> str:
    metric, unit = METRICS[row["metric"]]
    labels = [row["model"], row["quantization"], CHANNELS[row["channel"]], row["mode"],
              row["category"], row["split"]]
    for name, key in (("输入", "pp"), ("生成", "tg"), ("上下文", "ctx"), ("并发", "concurrency")):
        if row[key]:
            labels.append(f"{name} {row[key]}")
    return (f"{row['gpu']} × {row['cards']}，{'，'.join(filter(None, labels))}，"
            f"{metric}中位数 {row['median']} {unit}，{row['rounds']} 轮，{row['sample_count']} 个样本。")


def sample_note(rows: list[dict]) -> list[str]:
    """Keep optional context after the readings so it cannot displace a comparison."""
    if rows and all(row["rounds"] == row["sample_count"] == 1 for row in rows):
        return ["各组仅一轮、一个样本。仅凭这些读数无法判断差异成因、正常波动范围或长期性能优劣。"]
    return []


def report(rows: list[dict], query: Conditions, *, samples: dict[int, dict] | None = None) -> list[str]:
    """Compute full coverage before selecting homogeneous comparison examples."""
    devices, comparisons = defaultdict(set), defaultdict(list)
    for row in rows:
        devices[row["gpu"], row["cards"]].add((row["model"], row["quantization"]))
        comparisons[tuple(row[field] for field in _DIMENSIONS)].append(row)
    coverage = "，".join(f"{gpu} × {count} 覆盖 {len(models)} 种模型预设"
                        for (gpu, count), models in sorted(devices.items()))
    metrics = "、".join(sorted({METRICS[row["metric"]][0] for row in rows}))
    lines = [f"匹配 {len(rows)} 条去重记录，共 {sum(map(len, devices.values()))} 个硬件与模型组合。",
             f"{coverage}。指标包括{metrics}。只依据所列实测条件，不推断未测组合。"]
    presets = sorted(set().union(*devices.values()))
    if 1 < len(presets) <= 16:
        lines.append("模型预设包括" + "、".join(f"{model}（{quant}）" for model, quant in presets) + "。")
    for key, label in (("cards", "卡数"), ("concurrency", "并发数")):
        if missing := query.fields.get(key, set()) - {row[key] for row in rows}:
            lines.append(f"缺少{label}为 {sorted(missing)} 的对应记录。")
    # Prefer direct comparisons across requested card counts. Include more
    # than one metric before showing more conditions for the same metric.
    by_metric = defaultdict(list)
    for group in comparisons.values():
        by_metric[group[0]["metric"]].append(group)
    for metric, groups in by_metric.items():
        # Include representative high-throughput runs at the busiest load,
        # without ranking unlike workloads as an overall winner.
        groups.sort(key=lambda group: (len(group) == 1, -group[0]["concurrency"], -group[0]["pp"],
                                        -max(r["median"] for r in group) if metric == "total_tps" else -len(group),
                                        group[0]["model"], group[0]["quantization"]))
    size = 4 if len(by_metric) == 1 else 2
    if any(len(groups) > size for groups in by_metric.values()):
        lines.append("下列为部分同条件对比样例。")
    for i in range(size):
        for metric in ("total_tps", "prompt_tps", "decode_tps", "output_tps", "latency_s"):
            if i < len(by_metric[metric]):
                group = by_metric[metric][i]
                for row in sorted(group, key=lambda row: row["cards"]):
                    if samples is not None:
                        samples[len(lines)] = row
                    lines.append(describe(row))
    return lines + sample_note(rows)
