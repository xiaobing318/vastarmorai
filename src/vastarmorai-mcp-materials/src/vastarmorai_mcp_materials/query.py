"""Validate search requests and separate product, support and driver scopes."""
from __future__ import annotations

import re
from dataclasses import replace

from .documents import _ATTACHMENT_SOURCE, _attachment_field, _attachment_label, _full_record
from .records import _ProductTarget, _Query
from .support import (
    FAULT_TERMS, consultation_hours, driver_system_labels, driver_systems, separate_policy_requests, support_intents,
)
from .terms import (
    _BOARD_EDITION, _BOARD_SERIES, _CAPACITY, _CAPACITY_FIELD_LABELS, _COLOR, _COLOR_FIELD_LABELS,
    _DRIVER_VERSION, _GPU, _MODEL_FIELD_LABELS, _PRO_GPU, _SKU, _colors, _identities, _search_text,
    _variants,
)


MAX_QUERY_CHARACTERS = 4096
MAX_QUERY_TOKENS = 1024
MAX_QUERY_SEGMENTS = 16
_LATIN_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_HAN_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_ATTACHMENT_PREFIX = re.compile(
    r"(?:(?:请问|比较|对比|请)\s*)*(" + _ATTACHMENT_SOURCE + r"(?:核验)?)\s*" + _SKU.pattern
)
_IDENTITY_FIELD_SUFFIX = re.compile(
    r"(?<![a-z0-9])(?:" + "|".join(re.escape(label) for label in sorted(_MODEL_FIELD_LABELS, key=len, reverse=True))
    + r")\s*(?:(?:[:：]|是|为|is\b)\s*)*$"
)
_IDENTITY_MODIFIER_LABEL = re.compile("|".join(
    re.escape(label) for label in sorted(
        _CAPACITY_FIELD_LABELS | _COLOR_FIELD_LABELS | {"显存", "容量"},
        key=lambda label: (-len(label), label),
    )
))
_WINDOWS_PRO = re.compile(r"(?<![a-z0-9_-])(win(?:dows)?(?:\s*(?:10|11))?)\s*pro(?![a-z0-9])")
_RELEASE_QUERY = re.compile(
    r"新品|新款|新产品|新发布|(?:最新|最近|近期|新近).{0,12}(?:发布|上市|首发|显卡|产品|新闻)"
    r"|(?:发布|上市|首发).{0,8}(?:显卡|产品)|(?:产品|显卡).{0,8}(?:发布|上市|首发|新闻)"
)
_ALTERNATIVE = re.compile(
    r"(?:以及|和|与|对比|比较|[/、,]|(?<![a-z0-9])vs\.?(?![a-z0-9])"
    r"|(?:另(?:外)?一?|第[二三四五])(?:张|款|个|种)(?:显卡|型号|版本)?(?:是|为|用的?是?)?[:：]?"
    r"|另外|还有|还要|(?:(?<=gb)|(?<=g))\s+(?=\d{1,3}\s*g))\s*"
)
_NEGATED_VARIANT = re.compile(
    r"(?:非|不是|不要|不含|排除|不带|不选|不考虑|不想要|除了?)\s*(?:的|那款|这个)?\s*"
    r"(?:超合金|合金|星空|探索|升级版|[白黑红蓝绿银金粉紫]色|(?:lp|pro|ultra|\d{1,3}\s*gb?)(?![a-z0-9]))"
)
_GPU_OR_NUMBER = re.compile(_GPU.pattern + r"|(?<![a-z0-9_.-])([5-9]\d{3})(?![a-z0-9_-]|\.\d)")
_MEASUREMENT_PREFIX = re.compile(
    r"(?:预算|售价|价格|报价|价位|买成|到手价|花了|花费|人民币|[$¥]|内存|功率|频率|cpu|电源|转速|锐龙|ryzen|ddr\d?)"
    r"\s*(?:为|是|约|在|有|共|[:=])?\s*$"
)
_MEASUREMENT_UNIT = re.compile(
    r"\s*(?:(?:和|与|、|,)\s*\d{4}\s*){0,3}"
    r"(?:预算|价位|元|美元|块钱?|人民币|年|瓦|转|赫兹|毫安|毫米|兆|mhz|ghz|hz|rpm|mt/s|mm|gb|mb|w(?![a-z])|分\b)"
)
_CARD_NOUN = re.compile(r"超合金|合金|星空|探索|显卡|供电|建议电源|电源|显存|驱动|质保|保修|送修|型号|规格|参数")
_VIDEO_PAGE_QUERY = re.compile(
    r"(?:视频|宣传片).{0,16}(?:时长|多长|多久|几分钟|几秒|谁发|谁(?:发布|上传)|发布者|发布账号)"
    r"|(?:谁(?:发布|上传)|发布者|发布账号|时长).{0,16}(?:视频|宣传片)"
)


def _requested_capacities(text: str) -> tuple[frozenset[str], bool]:
    capacities: set[str] = set()
    workload = False
    for match in _CAPACITY.finditer(text):
        before, after = text[max(0, match.start() - 16):match.start()], text[match.end():match.end() + 16]
        # A host RAM label can occur in the same comparison as the board VRAM.
        host_memory = bool(
            re.match(r"\s*(?:的)?(?:系统内存|主内存|内存|ram(?![a-z]))", after)
            or re.search(
                r"(?:(?<!显卡)内存|\bram)\s*(?:大小)?\s*(?:为|有|是)?\s*[:：]?\s*$",
                before,
            )
        )
        if host_memory:
            continue
        explicit_variant = bool(re.match(r"\s*(?:显存)?\s*(?:的)?\s*(?:版|版本|型号)", after))
        usage = bool(
            re.search(r"(?:占用|用量|消耗|需求|需要)[^，。；,;]{0,8}$", before)
            or re.match(r"\s*(?:的)?(?:显存)?(?:用量|占用|需求|消耗)", after)
        )
        if usage and not explicit_variant:
            workload = True
        else:
            capacities.add(match[1])
    return frozenset(capacities), workload


def _variant_comparison(text: str, gpu_end: int) -> tuple[str, ...]:
    """Carry common identifiers across a list such as LP 8GB、16GB 和 32GB."""
    parts = []
    prefix = ""
    start = 0
    for connector in _ALTERNATIVE.finditer(text, gpu_end):
        left = prefix + text[start:connector.start()]
        for field in (_CAPACITY, _COLOR, _BOARD_SERIES, _BOARD_EDITION):
            alternative = field.match(text, connector.end())
            if not alternative:
                continue
            first = field.search(left, gpu_end)
            # LP is a board edition, 星空 a series. They can still be the
            # two alternatives in the same question.
            if first is None and (
                connector[0].strip() not in {",", "、"}
                or re.search(r"对比|比较|区别|差别|哪[款个]", text)
            ):
                if field is _BOARD_EDITION:
                    first = _BOARD_SERIES.search(left, gpu_end)
                elif field is _BOARD_SERIES:
                    first = _BOARD_EDITION.search(left, gpu_end)
            if not first:
                continue
            if field is _CAPACITY and (
                first[1] not in _requested_capacities(left)[0]
                or alternative[1] not in _requested_capacities(text[connector.end():alternative.end() + 16])[0]
            ):
                continue
            parts.append(left)
            prefix = left[:first.start()]
            start = connector.end()
            break
    return (*parts, prefix + text[start:])


def _product_targets(text: str, *, device_pattern: re.Pattern | None = None) -> tuple[_ProductTarget, ...]:
    devices = (device_pattern,) if device_pattern else (_GPU, _PRO_GPU)
    mentions = sorted(
        (match.start(), match.end(), kind, match[0])
        for kind, pattern in (("sku", _SKU), *(("gpu", pattern) for pattern in devices))
        for match in pattern.finditer(text)
    )
    starts = [0]
    previous_end = 0
    kinds: set[str] = set()
    for start, end, kind, _ in mentions:
        gap = text[previous_end:start]
        # Adjacent GPU and SKU tokens can describe one product. A second GPU,
        # SKU, or explicit comparison separator begins a separately bound group.
        boundary = _target_boundary(gap)
        field = _IDENTITY_FIELD_SUFFIX.search(gap) if kind not in kinds else None
        identity_supplement = field is not None and _identity_prefix(gap[:field.start()])
        if field is not None and not identity_supplement:
            labelled_boundary = _target_boundary(gap[:field.start()])
            if labelled_boundary is not None:
                boundary = labelled_boundary
        if kinds and not identity_supplement and (kind in kinds or boundary is not None):
            starts.append(previous_end + boundary if boundary is not None else start)
            kinds.clear()
        kinds.add(kind)
        previous_end = end
    targets: list[_ProductTarget] = []
    parts = []
    for start, end in zip(starts, [*starts[1:], len(text)], strict=True):
        group = text[start:end]
        gpu = next((match for device in devices if (match := device.search(group))), None)
        if gpu and not _SKU.search(group):
            parts.extend(_variant_comparison(group, gpu.end()))
        else:
            parts.append(group)
    for raw in parts:
        part = raw.strip(" ,，、。;；!?！？\r\n与和")
        skus, gpus = _identities(part)
        capacities, _ = _requested_capacities(part)
        colors = _colors(part)
        targets.append(_ProductTarget(part, frozenset(_query_tokens(part)), skus, gpus, capacities, colors, _variants(part)))
    return tuple(targets)


def _identity_prefix(text: str) -> bool:
    """Whether text before a model consists only of its identity modifiers."""
    remainder = _CAPACITY.sub("", text)
    remainder = _BOARD_EDITION.sub("", _BOARD_SERIES.sub("", remainder))
    for color in _colors(remainder):
        remainder = remainder.replace(color, "")
    remainder = _IDENTITY_MODIFIER_LABEL.sub("", remainder)
    # Field formatting belongs to the identity block. Comparison connectors
    # and question delimiters remain significant and must not be consumed.
    remainder = re.sub(r"的|款|版本|版|为|是|[\s,，、:：=]", "", remainder)
    return not remainder


def _target_boundary(gap: str) -> int | None:
    # Question boundaries take precedence over commas separating one product's
    # attributes. A comparison connector can precede several prefix attributes,
    # but must not move a preceding product's second support topic to the next.
    strong = list(re.finditer(r"[;；\n\r。!?！？]", gap))
    start = strong[-1].end() if strong else 0
    following_identity = re.sub(
        r"^\s*(?:另(?:外)?一个问题|问题[一二三四五六七八九十0-9]+)\s*[:：]?\s*",
        "", gap[start:],
    )
    if strong and _identity_prefix(following_identity):
        return start
    for connector in re.finditer(r"以及|[与和]|\bvs\.?\b", gap[start:]):
        end = start + connector.end()
        if _identity_prefix(gap[end:]):
            return end
        # In “Win7 A 驱动和 Win10 B 驱动” the second OS prefixes B.
        prefix = gap[end:]
        for label in driver_system_labels(prefix):
            prefix = prefix.replace(label, " ", 1)
        if _identity_prefix(_DRIVER_VERSION.sub("", prefix)):
            return end
    commas = list(re.finditer(r"[,，、]", gap[start:]))
    if commas:
        return start + commas[-1].end()
    return start if strong else None


def _expand_compared_gpus(text: str) -> str:
    """Carry the RX prefix through a whole comparison list or a named card series."""
    groups: list[list[re.Match[str]]] = []
    for match in _GPU_OR_NUMBER.finditer(text):
        if match[1] in {"rtx", "gtx"}:
            continue
        if not match[1] and (
            _MEASUREMENT_PREFIX.search(text[max(0, match.start() - 16):match.start()])
            or _MEASUREMENT_UNIT.match(text, match.end())
        ):
            continue
        gap = text[groups[-1][-1].end():match.start()] if groups else ""
        # Modifiers such as the 16G in “9070 16G和9070XT” belong to the
        # preceding model. Do not infer a card from a price or unrelated text.
        if not groups or not any(
            _identity_prefix(gap[:connector.start()]) and _identity_prefix(gap[connector.end():])
            for connector in _ALTERNATIVE.finditer(gap)
        ):
            groups.append([])
        groups[-1].append(match)

    expanded = []
    start = 0
    for group in groups:
        before = text[max(0, group[0].start() - 10):group[0].start()].rstrip()
        after = text[group[-1].end():group[-1].end() + 14].lstrip()
        if not (
            any(item[1] == "rx" for item in group)
            or _CARD_NOUN.match(after)
            or re.search(r"(?:瀚铠|显卡|超合金|合金|星空|探索|radeon)$", before)
            or len(group) > 1 and re.match(r"(?:的)?(?:对比|比较|区别|差别|哪个好)", after)
            or group[0][0] == text
        ):
            continue
        for item in group:
            if not item[1]:
                expanded.append(text[start:item.start()] + "rx ")
                start = item.start()
    return "".join(expanded) + text[start:]


def _share_parameter(target: _ProductTarget, request: _ProductTarget | None) -> _ProductTarget:
    """Keep the model being asked about, without transferring a different board's identity."""
    if (request is None or len(request.skus) != 1 or request.gpus
            or request.colors or request.variants or request.capacities):
        return target
    sku, = target.skus
    text = _SKU.sub(sku, request.text)
    return replace(target, text=text, tokens=frozenset(_query_tokens(text)))


def _parameter_targets(targets: tuple[_ProductTarget, ...]) -> tuple[_ProductTarget, ...]:
    """Bind each consecutive list of bare SKUs before deduplicating fully specified requests."""
    scoped = []
    pending = []
    prefix = ""
    previous = None
    for target in targets:
        # “参数表 A 和 B 的热管” places the source before the models and the field after them.
        source = _ATTACHMENT_PREFIX.fullmatch(target.text)
        if source or (len(target.skus) == 1 and not _full_record(target.text) and not _attachment_field(target.text)):
            if source:
                prefix, previous = source[1], target
            pending.append(target)
            continue
        if prefix and not _full_record(target.text):
            text = f"{prefix} {target.text}"
            target = replace(target, text=text, tokens=frozenset(_query_tokens(text)))
        scoped.extend(_share_parameter(member, target) for member in pending)
        scoped.append(target)
        previous, prefix = target, ""
        pending.clear()
    scoped.extend(_share_parameter(member, previous) for member in pending)
    unique = {}
    for target in scoped:
        label = _attachment_label(target.text) if target.skus else None
        key = (target.skus, target.gpus, target.capacities, target.colors, target.variants, label) if label else target
        unique.setdefault(key, target)
    return tuple(unique.values())


def _prepare_query(query: str, *, products: bool = False) -> _Query:
    if not isinstance(query, str):
        raise ValueError("query 必须是字符串")
    if len(query) > MAX_QUERY_CHARACTERS:
        raise ValueError(f"query 最多包含 {MAX_QUERY_CHARACTERS} 个字符（characters），请缩短后重试")
    # Preserve line breaks as clause boundaries before whitespace normalisation.
    text = _search_text(re.sub(r"[\r\n]+", "；", query))
    # Keep the operating system edition from matching or boosting a PRO card.
    text = _WINDOWS_PRO.sub(r"\1", text)
    text = _expand_compared_gpus(text)
    tokens = frozenset(_query_tokens(text))
    if len(tokens) > MAX_QUERY_TOKENS:
        raise ValueError(f"query 最多包含 {MAX_QUERY_TOKENS} 个不同检索词（tokens），请精简关键词后重试")
    segments = _query_segments(query)
    if len(segments) > MAX_QUERY_SEGMENTS:
        raise ValueError(_segment_budget_error())
    # Keep positions for “A 和 B Win10 驱动，A 和 B Win7 驱动”. The second A
    # acquires its own constraints only after the list boundaries are known.
    occurrences = _product_targets(text)
    skus, gpus = _identities(text)
    shared_fields = False
    if products and skus and len(occurrences) > 1 and "驱动" not in text:
        shared_fields = _full_record(text)
        if not shared_fields and sum(len(target.skus) for target in occurrences) > len(skus):
            from .evidence import _requested_specs
            shared_fields = any(_requested_specs(text))
    targets = _parameter_targets(occurrences) if shared_fields else tuple(dict.fromkeys(occurrences))
    if len(targets) > MAX_QUERY_SEGMENTS:
        raise ValueError(_segment_budget_error())
    capacities, workload = _requested_capacities(text)
    prepared = _Query(text, tokens, segments, skus, gpus, capacities, _colors(text), support_intents(text),
                      targets, _video_requested(text), _catalog_requested(text), workload)
    support_query = replace(prepared, targets=occurrences) if "驱动" in text else prepared
    return replace(prepared, support_scopes=_support_queries(support_query))


def _segment_budget_error() -> str:
    return (
        f"query 最多包含 {MAX_QUERY_SEGMENTS} 个不同的子问题或型号分组（segments），"
        "请拆分为多次检索"
    )


def _query_tokens(query: str) -> set[str]:
    tokens = set(_LATIN_TOKEN.findall(query))
    for run in _HAN_RUN.findall(query):
        if len(run) == 1:
            tokens.add(run)
        else:
            for size in (2, 3):
                if len(run) >= size:
                    tokens.update(run[index : index + size] for index in range(len(run) - size + 1))
    return {token for token in tokens if token}


def _query_segments(query: str) -> tuple[str, ...]:
    segments = tuple(dict.fromkeys(
        segment for value in re.split(r"[\n\r,，。！？!?；;]+", query)
        if (segment := _search_text(value))
    ))
    return segments if len(segments) > 1 else ()


def _video_requested(text: str) -> bool:
    return bool(re.search(
        r"视频(?:教程|讲解|教学|演示|内容|链接|说了什么)|(?:安装|卸载|教程|讲解|教学|演示)视频"
        r"|卸载.*[an]\s*卡篇",
        text,
    ))


def _tutorial_subject(text: str) -> str:
    if "卸载" in text:
        return "uninstall"
    if "安装" in text:
        if "驱动" in text:
            return "install_driver"
        if "显卡" in text:
            return "install_card"
    return ""


def _tutorial_vendor(text: str) -> str:
    if re.search(r"(?<![a-z0-9])(?:n\s*卡|nvidia(?![a-z0-9]))|英伟达", text):
        return "nvidia"
    if re.search(r"(?<![a-z0-9])(?:a\s*卡|amd(?![a-z0-9]))", text):
        return "amd"
    return ""


def _tutorial_scope(query: _Query) -> tuple[str, str]:
    subject = _tutorial_subject(query.text)
    vendor = _tutorial_vendor(query.text) if subject in {"install_driver", "uninstall"} else ""
    if query.video_requested or (
        "uninstall" in query.intents and subject == "uninstall" and vendor and "驱动" in query.text
    ):
        return subject, vendor
    return "", ""


def _catalog_requested(text: str) -> bool:
    return bool(re.search(
        r"(?:目录|(?:资料|文章|教程|视频|产品|驱动|支持)(?:的)?清单|有哪些.*(?:资料|文章|教程))[?？。.!！\s]*$",
        text,
    ))


def _catalog_subject(text: str) -> str:
    subject = re.sub(r"(?:目录|清单)[?？。.!！\s]*$", "", text)
    return re.sub(r"^有哪些", "", subject).strip()


def _independent_support_request(text: str) -> bool:
    marked = bool(re.search(
        r"(?:另外|另)一?[台个]|另外(?:请)?说明|另一个问题|独立的|问题[一二三四五六七八九十0-9]+\s*[：:]",
        text,
    ))
    return (marked or bool(_VIDEO_PAGE_QUERY.search(text))) and not _proposed_fault_cure(text)


def _proposed_fault_cure(text: str) -> bool:
    return bool(re.search(r"(?:重装|重新安装|安装|卸载).{0,12}(?:能|可以|是否|会).{0,8}(?:解决|修复|恢复)", text))


def _support_clause_groups(text: str) -> list[list[str]]:
    clauses = [clause.strip() for clause in re.split(r"[\n\r,，、。！？!?；;]+|以及|[和与]", text) if clause.strip()]
    boundaries = {0, len(clauses)}
    for index, clause in enumerate(clauses):
        if _independent_support_request(clause):
            boundaries.update((index, index + 1))
    positions = sorted(boundaries)
    return [clauses[start:end] for start, end in zip(positions, positions[1:])]


def _target_query(query: _Query, target: _ProductTarget) -> _Query:
    own_intents = support_intents(target.text)
    return replace(
        query, text=target.text, tokens=target.tokens, skus=target.skus, gpus=target.gpus,
        capacities=target.capacities, colors=target.colors, targets=(target,), segments=(),
        intents=own_intents or query.intents, support_scopes=(),
        video_requested=_video_requested(target.text) if own_intents else query.video_requested,
        catalog_requested=_catalog_requested(target.text) if own_intents else query.catalog_requested,
    )


def _support_bases(query: _Query) -> list[tuple[_Query, str]]:
    """Bind shared questions to each consecutive list of boards, including abbreviated variants."""
    if len(query.targets) == 1:
        return [(query, "")]
    bases = [_target_query(query, target) for target in query.targets]
    if "驱动" not in query.text:
        return [(base, "") for base in bases]

    # Use the expanded targets, not the original count of GPU mentions.
    # Questions or OS constraints between boards start an independent list.
    edges = []
    for base in bases:
        mentions = [m for pattern in (_GPU, _PRO_GPU, _SKU) for m in pattern.finditer(base.text)]
        prefix = base.text[:min(m.start() for m in mentions)] if mentions else ""
        suffix = base.text[max(m.end() for m in mentions):] if mentions else base.text
        edges.append((prefix, suffix))
    result = []
    start = 0
    for end in range(1, len(bases) + 1):
        if end < len(bases):
            between = edges[end - 1][1] + " " + edges[end][0]
            if not (driver_systems(between) or _DRIVER_VERSION.search(between) or support_intents(between)):
                continue
        # Both “Win7 下，A 和 B 能用 26.2.2 驱动吗” and the reverse order
        # have conditions on both sides. Preserve other topics for each board.
        common = edges[start][0] + " " + edges[end - 1][1]
        shared = end - start > 1 and (
            "驱动" in common
            or query.intents == ("driver",) and bool(driver_systems(common) or _DRIVER_VERSION.search(common))
        )
        for base in bases[start:end]:
            if shared:
                base = replace(base, text=common, intents=support_intents(common) or base.intents)
            result.append((base, common if shared else ""))
        start = end
    return result


def _split_driver_systems(scope: _Query, shared_conditions: str) -> tuple[_Query, ...]:
    """Keep one model's separately requested systems independently citable."""
    if scope.intents != ("driver",) or scope.video_requested or scope.catalog_requested:
        return (scope,)
    target = scope.targets[0]
    conditions = shared_conditions or target.text
    systems = driver_system_labels(conditions)
    versions = _DRIVER_VERSION.findall(conditions)
    if _NEGATED_VARIANT.search(target.text) or not (systems or versions):
        return (scope,)
    split = len(systems) > 1 and len(versions) in (0, 1, len(systems))
    if not split and not shared_conditions:
        return (scope,)
    # Preserve the original model identity for ranking. Only the label and
    # system/version used to check the matching download row vary here.
    identity = " ".join((
        *(gpu.replace(":", " ").strip() for gpu in sorted(target.gpus)),
        *sorted(target.variants), *(f"{size}g" for size in sorted(target.capacities)),
        *sorted(target.colors), *sorted(target.skus),
    ))
    if not split:
        # Preserve all constraints together when a pairing cannot be inferred.
        label = " ".join((identity, *systems, "驱动", *versions))
        return (replace(scope, targets=(replace(target, text=label),)),)
    parts = []
    for i, system in enumerate(systems):
        version = versions[i] if len(versions) > 1 else versions[0] if versions else ""
        label = f"{identity} {system} 驱动 {version}".strip()
        parts.append(replace(scope, targets=(replace(target, text=label),)))
    return tuple(parts)


def _support_queries(query: _Query) -> tuple[_Query, ...]:
    if not query.intents:
        return ()
    scopes: list[_Query] = []
    expanded: set[tuple] = set()
    seen: set[tuple] = set()
    for base, shared_conditions in _support_bases(query):
        if base.catalog_requested:
            candidates = [base]
        else:
            candidates = []
            has_fault = any(intent in FAULT_TERMS for intent in base.intents)
            for group in _support_clause_groups(base.text):
                group_fault = any(intent in FAULT_TERMS for clause in group for intent in support_intents(clause))
                for clause in group:
                    intents = support_intents(
                        clause, fault_context=has_fault, contact_context="consultation_hours" in base.intents,
                    )
                    if group_fault or has_fault and _proposed_fault_cure(clause):
                        # An explicitly separate question keeps its own scope,
                        # while a proposed cure still requires fault evidence.
                        intents = tuple(intent for intent in intents if intent not in {"install", "uninstall"})
                    for intent in intents:
                        candidates.append(replace(
                            base, text=clause, tokens=frozenset(_query_tokens(clause)), intents=(intent,),
                            video_requested=_video_requested(clause), catalog_requested=_catalog_requested(clause),
                            support_scopes=(),
                        ))
            if not candidates:
                candidates = [replace(base, intents=(intent,), support_scopes=()) for intent in base.intents]
        for scope in candidates:
            key = (scope.skus, scope.gpus, scope.capacities, scope.colors, scope.targets[0].variants, scope.intents,
                   scope.video_requested, scope.catalog_requested, _tutorial_scope(scope))
            # Several clauses may describe the same list. Expand that list once,
            # then count distinct, fully bound board/system/version requests.
            driver = "driver" in scope.intents
            conditions = (shared_conditions or scope.targets[0].text) if driver else ""
            if (key, conditions) in expanded:
                continue
            expanded.add((key, conditions))
            for bound in _split_driver_systems(scope, shared_conditions):
                identity = key
                if driver:
                    target = bound.targets[0].text
                    identity += (tuple(driver_systems(target)), tuple(_DRIVER_VERSION.findall(target)))
                if identity in seen:
                    continue
                seen.add(identity)
                scopes.append(bound)
                if len(scopes) > MAX_QUERY_SEGMENTS:
                    raise ValueError(_segment_budget_error())
    return tuple(scopes)


def _contact_scopes(
    text: str, scopes: tuple[_Query, ...], phone: str, remainder: str,
) -> tuple[tuple[_Query, ...], tuple[_Query, ...]]:
    """Return searchable requests and separate receipts for unsupported owners."""
    missing: list[_Query] = []
    if policies := separate_policy_requests(text):
        # Rebind the policy topics only. Retain independent driver, fault,
        # tutorial and wallpaper requests in their original scopes.
        scopes = tuple(scope for scope in scopes if (
            set(scope.intents) - {"warranty", "consultation_hours"}
            or scope.video_requested or scope.catalog_requested or re.search(r"壁纸|wallpapers?", scope.text)
        ))
        # Bound the combined expansion before preparing a query per owner.
        if len(scopes) + len(policies) > MAX_QUERY_SEGMENTS:
            raise ValueError(_segment_budget_error())
        for policy in policies:
            part = replace(_prepare_query(policy.text), intents=(policy.topic,), support_scopes=())
            if policy.allowed:
                scopes += (part,)
            else:
                missing.append(part)
    elif consultation_hours(text):
        # The time question may be in the removed phone clause itself.
        if phone and (not remainder or not any(
            s.intents or s.gpus or s.skus or s.video_requested or s.catalog_requested
            or re.search(r"壁纸|wallpapers?", s.text) for s in scopes
        )):
            scopes = ()
        if not any("consultation_hours" in scope.intents for scope in scopes):
            scopes = (_prepare_query("售后咨询时间"), *scopes)
    if len(scopes) > MAX_QUERY_SEGMENTS:
        raise ValueError(_segment_budget_error())
    return scopes, tuple(missing)


def _release_request(query: _Query) -> bool:
    if query.catalog_requested or re.search(r"视频|宣传片|评测|驱动", query.text):
        return False
    return bool(
        _RELEASE_QUERY.search(query.text)
        or (query.gpus or query.skus) and re.search(r"发布|上市|首发", query.text)
    )


def _missing_model(category: str, query: _Query) -> bool:
    if category == "ServiceSupport" and query.intents == ("driver",):
        if not (query.gpus or query.skus or query.catalog_requested):
            return True
    elif category != "Products" and not (category == "ServiceSupport" and not query.intents):
        return False
    return bool(_NEGATED_VARIANT.search(query.targets[0].text))
