"""Exact queries over the optional structured evidence in performance charts."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from operator import itemgetter
import re

from .terms import _normalise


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


MEASUREMENT = re.compile(
    r"(?<![a-z0-9_.+-])([+-]?\d+(?:\.\d+)?)\s*"
    r"(tokens?/s|t/s|[kmg]?l/min|[kmgt]?i?b(?:/s)?|[kmgt]?hz|[muμ]?s|[km]?w|[cm]?m|%|℃|°C|年|个月|天)"
    r"(?=\s*[。.!！]?\s*$)", re.I,
)


GPU_PATTERN = (
    r"(?<![a-z0-9])(?:(?:r|rx|rtx|gtx|mi|a|b|h)[ -]*\d{3,5}(?:[ -]*(?:xtx|xt|gre|d|ti|x))?|\d{4}s)"
    r"(?![a-z0-9])"
)
_GPU = re.compile(GPU_PATTERN)
_QUANT = re.compile(r"(?<![a-z0-9])(?:i?q\d+(?:[_-][0-9kms]){0,2}|b?f(?:16|32))(?![a-z0-9])")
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
    rf"|(?:显卡|gpu)\s*(?:[×*x]\s*({_CHOICES})|({_CHOICES})\s*张(?=$|[ ,。?]))"
    rf"|(?:卡数|显卡数量)\s*[=:为是]?\s*({_CHOICES})(?=$|[\s,。!?、]|卡|张|时|的|性能|测试|并发)"
)
_FIELDS = {
    "pp": r"pp|prompt(?: length)?|输入(?:长度|令牌数)?|提示词(?:长度)?",
    "tg": r"tg|生成(?:长度|令牌数)?|输出长度",
    "ctx": r"ctx|context|上下文(?:长度|容量)?",
    "concurrency": r"concurrency|并发(?:数|度)?",
}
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
    return re.sub(rf"(?<=\d)\s*x(?=\s*(?:[{_NUMERALS}]|[a-z]+\d))", "×", text)


_REQUEST = re.compile(
    r"^(?:请(?:问|帮我)?\s*)?(?:详细\s*)?(?:(?:查询|查看|汇总|介绍|列出|展示|给出|对比|比较)(?:一下)?\s*)?"
    r"(?:(?:有(?:哪些|没有|什么)|是否有|哪些|所有|具体的)\s*)?"
)
_SEPARATOR = re.compile(r"[\s,、;:。!?()]+")
_TIME_UNIT = r"(?:毫秒|秒|ms|s)"
_UNITS = re.compile(rf"单位\s*[为是用:]?\s*{_TIME_UNIT}|以\s*{_TIME_UNIT}\s*为单位|\(\s*{_TIME_UNIT}\s*\)")
_RATE = re.compile(r"每秒.{0,24}(?:词元|令牌|tokens?)|(?:词元|令牌|tokens?)\s*/\s*(?:秒|s)")
_PERFORMANCE = r"(?:性能|基准测试|实测|跑分|(?:批量)?(?:总|输出)?吞吐量?|输出(?:延迟|时延)|benchmark)"
_OVERVIEW = re.compile(
    rf"{_PERFORMANCE}(?:测试|数据|报告|记录|结果|概览|汇总|对比|的|图表|柱状图)*"
    r"(?:有哪些|怎么样|是多少|有多少|呢|吗)?[?。!]*"
)
_GPU_TEST = re.compile(
    rf"(?:gpu|显卡|大模型)\s*(?:的|有(?:哪些|没有|什么)?|是否有)?\s*(?:原生|固定负载)?\s*(?:{_PERFORMANCE}|"
    r"测试|推理|测速|速度|更快|提速|差距|并发|延迟|时延|解码|提示词处理)"
)
_SUBJECT = re.compile(r"^([\u4e00-\u9fff]{2,16}?|[a-z0-9_-]{2,32})\s*的?\s*(?=(?:性能|基准)?测试|吞吐量|延迟|时延)")


def _benchmark(text: str, fields: dict, named: bool) -> bool:
    """Generic performance terms need either a GPU subject or a subject-free request."""
    if not text or _RATE.search(text) or re.search(r"并发推理|推理(?:性能|速度|吞吐|延迟)|speed[ -]?bench", text):
        return True
    if fields.keys() & {"pp", "tg", "ctx", "concurrency", "split"}:
        if named or re.match(rf"pp|tg|ctx|输入|提示词|生成|上下文|并发|concurrency|{_NUMBER}\s*并发|\d+/\d+", text):
            return True
    # Replace only recognised hardware, model, quantisation and card counts.
    # A different subject between an identifier and a test still matters.
    labelled = _CARDS.sub("gpu", _GPU.sub("gpu", text))
    labelled = _QUANT.sub("gpu", _MODEL.sub("gpu", labelled))
    # Identifiers can precede or follow a metric. Ignore list separators and
    # display units only here, after parsing the actual measurement filters.
    labelled = _SEPARATOR.sub(" ", _UNITS.sub("", labelled)).strip()
    overview = labelled.replace("gpu", "").replace(" ", "")
    return bool(_OVERVIEW.fullmatch(overview) or _GPU_TEST.search(labelled) or re.search(r"显卡数量.{0,8}提速", labelled))


def _parts(pattern: re.Pattern, text: str) -> set[str]:
    values = pattern.findall(text)
    if pattern is _MODEL:
        # A caller may append the quantization to a model name or send it
        # separately. Check it as a distinct condition in both cases.
        values = [_QUANT.sub("", s) for s in values]
    return {re.sub(r"[-_ .]", "", s) for s in values}


@dataclass(slots=True)
class Conditions:
    devices: set[str]
    models: set[str]
    quant: set[str]
    fields: dict[str, set]
    benchmark: bool
    topic: str = ""

    def identifies(self, text: str) -> bool:
        """Reject near misses before a semantic score can promote them."""
        if self.devices and not self.devices.intersection(_parts(_GPU, text)):
            return False
        if self.quant and not self.quant.intersection(_parts(_QUANT, text)):
            return False
        if self.models:
            present = _parts(_MODEL, text)
            if not any(found.startswith(wanted) for found in present for wanted in self.models):
                return False
        return True

    def matches(self, row: dict) -> bool:
        if not all(row[key] in values for key, values in self.fields.items()):
            return False
        return self.identifies(_normalise(f"{row['gpu']} {row['model']} {row['quantization']}"))

    def matches_fact(self, text: str) -> bool:
        text = _normalise_conditions(text)
        if not self.identifies(text):
            return False
        # A qualified metric about another subject is not evidence. A
        # semantic match without an explicit competing label remains usable.
        if self.topic and self.topic not in text:
            other = _SUBJECT.match(text)
            if (other and not self.topic.endswith(other[1])) or _GPU.search(text) or _GPU_TEST.search(text):
                return False
        if not self.fields:
            return True
        actual = conditions(text).fields
        return all(allowed.intersection(actual.get(key, ())) for key, allowed in self.fields.items())


def conditions(text: str) -> Conditions:
    text = _normalise_conditions(text)
    fields = {}
    used = set()
    for key, terms in _FIELDS.items():
        matches = list(re.finditer(rf"(?:{terms})\s*[=:为是]?\s*({_NUMBER})\s*(k?)", text))
        used.update(m.start(1) for m in matches)
        numbers = [(_number(m[1]), m[2]) for m in matches]
        if key == "concurrency" and not numbers:
            masked = _GPU.sub(lambda m: " " * len(m[0]), text)
            numbers.extend((_number(m[1]), "") for m in re.finditer(rf"(?<![a-z.{_NUMERALS}])({_NUMBER})\s*并发", masked)
                           if m.start(1) not in used)
        if numbers:
            fields[key] = {n * (1024 if k else 1) for n, k in numbers if n is not None}
            if any(n is None for n, _ in numbers):
                fields[key].clear()
    if pair := re.search(r"(?<!\d)(\d{2,8})\s*/\s*(\d{1,8})(?!\d)", text):
        fields.setdefault("pp", {int(pair[1])})
        fields.setdefault("tg", {int(pair[2])})
    # Mask model digits first, so R9700五卡 cannot be parsed as 9700五.
    cards = {_number(n) for match in _CARDS.finditer(_GPU.sub("gpu", text))
             for n in re.findall(_COUNT, match[match.lastindex])}
    if cards:
        fields["cards"] = set() if None in cards else cards
    split = re.search(r"(?:throughput[ _-]*)?(?<!\d)(\d{1,4})\s*k(?![a-z0-9])", text)
    if split and not ({"pp", "ctx", "tg"} & fields.keys()) and re.search(r"吞吐|延迟|测试|测速|bench|throughput", text):
        fields["split"] = {f"throughput_{split[1]}k"}
    if "qualitative" in text:
        fields["split"] = {"qualitative"}
    fields["channel"] = {name for name, pattern in (
        ("batched", r"批量|批处理|batched|total_tps|总吞吐"), ("speed", r"speed[ -]?bench"),
        ("fixed", r"固定负载|fixed"),
    ) if re.search(pattern, text)}
    fields["metric"] = {name for name, pattern in (
        ("total_tps", r"总吞吐|total_tps"), ("prompt_tps", r"提示词处理|预填充|prefill|prompt_tps"),
        ("decode_tps", r"解码|decode|生成速度"), ("latency_s", r"延迟|时延|latency"),
        ("output_tps", r"输出吞吐|output_tps|输出速度"),
    ) if re.search(pattern, text)}
    if not fields["metric"] and "吞吐" in text:
        fields["metric"] = {"total_tps", "output_tps"}
    if re.search(r"原生|native", text):
        fields["mode"] = {"native"}
    # Empty sets for explicit but unreadable numerical constraints are
    # intentional. Both textual and structured evidence must fail closed.
    for optional in ("channel", "metric"):
        if not fields[optional]:
            del fields[optional]
    devices, models, quant = _parts(_GPU, text), _parts(_MODEL, text), _parts(_QUANT, text)
    question = _REQUEST.sub("", text) or text
    test = _benchmark(question, fields, bool(devices or models or quant))
    topic = _SUBJECT.match(question) if not test else None
    # A request for a model comparison table needs its GPU rows even when
    # only the table heading names the model dimension.
    subject = topic[1] if topic and topic[1] not in {"模型", "大模型", "显卡", "gpu"} else ""
    return Conditions(devices, models, quant, fields, test, subject)


def identity(row: dict) -> tuple:
    return _IDENTITY(row)


def distinct(entries: dict[str, dict], query: Conditions) -> dict[str, list[dict]]:
    """Deduplicate two projections and withhold every conflicting measurement."""
    from .fragment_scope import serving_copy

    if not query.benchmark:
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
