"""Check that sources and returned passages support each requested fact."""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from .documents import (
    _evidence_status, _explicit_field_values, _extract_explicit_fields, _first_heading,
    _product_content_view, _string_list,
)
from .passages import _truncate
from .records import MaterialDocument, ReviewedField, _Evidence, _Query
from .support import FAULT_TERMS, WARRANTY_TERMS, driver_systems, hotline_line, official_hotline
from .terms import (
    _BOARD_EDITION, _BOARD_SERIES, _CAPACITY, _CAPACITY_FIELD_LABELS, _COLOR, _COLOR_FIELD_LABELS,
    _DRIVER_VERSION, _GPU, _PRO_GPU, _SKU, _colors, _identities, _normalise, _search_text, _variants,
)


_FAN_SIZE_FIELDS = frozenset({"风扇直径", "风扇尺寸"})
_FAN_DIAMETER = re.compile(r"(?<![\d.])(\d{2,3})\s*(?:mm|毫米)的?(?:大?直径)?风扇", re.I)
_FAN_MEASUREMENT = r"(?:多少|几|\d{1,3}(?:\.\d{1,2})?)\s*(?:毫米|mm|厘米|cm)"
# Consume specific terms first. For example, a memory clock cannot be evidenced
# by a memory size or the chip's boost clock. Labels use _normalise spelling.
_SPECIFICATION_REQUESTS = (
    # A feature name in promotional copy, the dimensions of the whole card
    # or the recommended PSU do not establish these component measurements.
    (re.compile(r"(?:光追|光线追踪|光线|rt)(?:单元|核心|加速器)(?:数量|个数|数)?"),
     frozenset({"光追单元数量", "光线追踪加速器数量", "光追核心数"})),
    (re.compile(r"(?<![a-z0-9])tbp(?![a-z0-9])"), frozenset({"tbp", "典型板卡功耗"})),
    (re.compile(r"(?<![a-z0-9])tdp(?![a-z0-9])"), frozenset({"tdp", "热设计功耗"})),
    (re.compile(r"(?:整卡|板卡|显卡|典型|满载)?功耗"), frozenset({"功耗", "整卡功耗", "板卡功耗", "典型功耗"})),
    (re.compile(rf"风扇的?(?:直径|尺寸|大小|有?多大|(?:是不是|是|有|为)?\s*{_FAN_MEASUREMENT})"
                rf"|(?<![\d.]){_FAN_MEASUREMENT}\s*的?(?:大?直径)?风扇"), _FAN_SIZE_FIELDS),
    (re.compile(r"风扇(?:个数|数量|数)"), frozenset({"风扇数量", "风扇个数"})),
    (re.compile(r"供电相数|几相供电"), frozenset({"供电相数"})),
    (re.compile(r"显存延迟"), frozenset({"显存延迟"})),
    (re.compile(r"显存接口"), frozenset({"显存接口"})),
    (re.compile(r"流处理器(?:数量|个数|数)?|stream processors?"), frozenset({"流处理器"})),
    (re.compile(r"(?:显存)?位宽"), frozenset({"显存位宽"})),
    (re.compile(r"(?:最大)?(?:显存)?带宽"), frozenset({"最大显存带宽"})),
    (re.compile(r"显存(?:类型|种类)"), frozenset({"显存类型"})),
    (re.compile(r"显存(?:频率|时钟|速率)"), frozenset({"显存频率"})),
    (re.compile(r"显存(?!接口)(?:大小|容量|配置)?|vram"), _CAPACITY_FIELD_LABELS),
    (re.compile(r"核心(?:频率|时钟)"), frozenset({"核心频率"})),
    (re.compile(r"基础频率|基准频率|base clock"), frozenset({"基础频率"})),
    (re.compile(r"游戏频率|game clock"), frozenset({"游戏频率"})),
    (re.compile(r"加速频率|boost(?: clock|频率)?"), frozenset({"加速频率"})),
    (re.compile(r"infinity\s*cache|无限缓存"), frozenset({"infinity cache", "infinitycache"})),
    (re.compile(r"总线(?:标准|接口)?|pci(?:e| express)(?:版本|接口)?"), frozenset({"总线标准"})),
    (re.compile(r"direct\s*x|dx\d+"), frozenset({"directx"})),
    (re.compile(r"双\s*bios"), frozenset({"是否支持双bios"})),
    (re.compile(r"风扇(?:不转|停转|启停|温控启停)|温控启停"), frozenset({"是否支持风扇温控启停"})),
    (re.compile(r"尺寸|长度|宽度|厚度|高度|长宽高|多长"), frozenset({"显卡尺寸", "尺寸"})),
    (re.compile(r"(?:外接)?供电(?:接口|插头)?|几针|pin"), frozenset({"供电接口"})),
    (re.compile(r"(?:建议|推荐)?电源(?:功率)?"), frozenset({"建议电源"})),
    (re.compile(r"(?:视频|显示)?输出(?:接口)?|(?<![a-z0-9])(?:hdmi|displayport|dp)(?![a-z])(?:接口)?"), frozenset({"输出接口"})),
    (re.compile(r"上行接口"), frozenset({"上行接口"})),
    (re.compile(r"[拓扩]展接口"), frozenset({"拓展接口", "扩展接口"})),
    (re.compile(r"支[援持](?:的)?(?:操作)?系统"), frozenset({"支援系统", "支持系统"})),
    (re.compile(r"材质|材料"), frozenset({"材质"})),
    (re.compile(r"(?:外观)?颜色"), _COLOR_FIELD_LABELS),
)
_COMPARISON_WORDS = re.compile(
    r"请问|请帮我|帮我|请|查询|查一下|列出|说明|给出|比较|对比|区别|差异|不同|一样|分别|详细|具体"
    r"|瀚铠|显卡|产品|型号|编号|参数|规格|版本|系列|详情|两款|这两张|两张|这两款|各自|各项"
    r"|是否|支持|有没有|有哪些|有何|是什么|什么|多少|几个|哪个|多大|以及|[的和与及是有吗呢]"
    r"|vastarmor|radeon|amd|egpu dock|gpu|vs|sku"
)


def _requested_specs(text: str, reviews: tuple[ReviewedField, ...] = ()) -> tuple[frozenset[str], ...]:
    for condition in sorted({row.condition for row in reviews if row.condition}, key=len, reverse=True):
        text = text.replace(condition, " ")
    text = re.sub(r"(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff])", "", text)
    for identity in (_SKU, _GPU, _PRO_GPU, _CAPACITY, _BOARD_EDITION, _BOARD_SERIES, _COLOR):
        text = identity.sub(" ", text)
    requests = []
    for pattern, labels in _SPECIFICATION_REQUESTS:
        text, matches = pattern.subn(" ", text)
        if matches:
            requests.append(labels)
    # Unqualified terms need all relevant rows, not an arbitrary single match.
    if "频率" in text:
        requests.extend(frozenset({key}) for key in ("基础频率", "游戏频率", "加速频率", "核心频率", "显存频率"))
        text = text.replace("频率", " ")
    if "接口" in text:
        requests.extend((frozenset({"供电接口", "上行接口"}), frozenset({"输出接口", "拓展接口"})))
        text = text.replace("接口", " ")
    # The spreadsheet can name a field not present in the site's HTML template.
    for label in sorted({row.label for row in reviews if len(row.label) > 1}, key=len, reverse=True):
        if label in text:
            requests.append(frozenset({label}))
            text = text.replace(label, " ")
    # A truncated page with only a matching model cannot establish an unknown
    # specification. An empty set means no known field can satisfy this part.
    if re.search(r"\w", _COMPARISON_WORDS.sub(" ", text)):
        requests.append(frozenset())
    return tuple(requests)


def _source_reference(source: dict[str, Any]) -> str:
    title = str(source.get("title") or "未命名资料")
    details = []
    if date := source.get("publishedDate"):
        details.append(f"发布日期：{date}")
    if publisher := source.get("publisher"):
        details.append(f"发布账号：{publisher}")
    if seconds := source.get("durationSeconds"):
        details.append(f"播放器时长约 {seconds} 秒")
    attribution = f"（{'，'.join(details)}）" if details else ""
    source_urls: list[tuple[str, str]] = []
    seen_urls: set[str] = set()

    source_url = str(source.get("sourceUrl") or "").strip()
    if source_url:
        seen_urls.add(source_url)
        source_urls.append(("原始页面", source_url))

    related_urls = source.get("relatedUrls", [])
    if isinstance(related_urls, list):
        for value in related_urls:
            related_url = str(value).strip()
            if related_url and related_url not in seen_urls:
                seen_urls.add(related_url)
                source_urls.append(("相关页面", related_url))

    if not source_urls:
        return f"相关资料：《{title}》{attribution}（暂无可用来源链接）。"
    links = "、".join(f"[{label}]({url})" for label, url in source_urls)
    return f"可先参考《{title}》{attribution}：{links}。"


def _applicable_reviews(document: MaterialDocument, query: _Query) -> tuple[ReviewedField, ...]:
    """Retain stated conditions. Unresolved qualifiers cannot prove a conditional claim."""
    if not document.reviews:
        return ()
    requested = {row.condition for row in document.reviews if row.condition and row.condition in query.text}
    unspecified = not requested and frozenset() not in _requested_specs(query.text, document.reviews)
    return tuple(
        row for row in document.reviews
        if (not query.skus or row.skus & query.skus)
        and (not row.condition or unspecified or row.condition in requested)
    )


def _review_supports(document: MaterialDocument, labels: frozenset[str], query: _Query, content: str) -> bool:
    if not document.reviews:
        return False
    # A shared document is one result for multiple scopes. Check the actual
    # returned rows independently for each SKU, including when a passage is cut.
    target = query.skus or document.skus
    lines = set(content.splitlines())
    values: dict[tuple[str, str], set[str]] = {}
    returned = set()
    for row in _applicable_reviews(document, query):
        if (row.label not in labels or not row.line
                or row.value in {"官网该字段留空", "未知", "暂无", "-", "—", "/"}):
            continue
        for sku in target & row.skus:
            key = sku, row.condition
            values.setdefault(key, set()).add(row.value)
            if row.line in lines:
                returned.add(key)
    # Different applicable conditions can legitimately have different values.
    # A shortened comparison must still show a complete citation for each.
    return bool(target) and {sku for sku, _ in returned} == target and returned == values.keys() and all(
        len(seen) == 1 for seen in values.values()
    )


def _has_specs(fields: tuple[str, ...], requests: tuple[frozenset[str], ...], *,
               document: MaterialDocument, content: str, query: _Query | None = None) -> bool:
    # The catalogue often states the finish only in the product heading.
    # Never infer it from a SKU suffix, a related product or an omitted heading.
    return all(
        (labels == _COLOR_FIELD_LABELS and len(_colors(_first_heading(content))) == 1)
        or (labels == _FAN_SIZE_FIELDS and document.metadata.get("image_transcription_status") == "verified"
            and len({size for line in content.splitlines() if "[官网原件](" not in line
                     for size in _FAN_DIAMETER.findall(line)}) == 1)
        or any(value not in {"官网该字段留空", "未知", "暂无", "-"} for value in _explicit_field_values(fields, labels))
        or (query is not None and _review_supports(document, labels, query, content))
        for labels in requests
    )


def _field_name(labels: frozenset[str]) -> str:
    if labels == _FAN_SIZE_FIELDS:
        return "风扇直径"
    if labels == _CAPACITY_FIELD_LABELS:
        return "显存大小"
    return min(labels, key=lambda name: (name.isascii(), -len(name), name))


def invalidated_product_fields(previous: MaterialDocument, body: str, metadata: dict[str, Any]) -> list[str]:
    """Retain names, never values, of previously answerable fields awaiting new evidence."""
    def available(doc: MaterialDocument) -> set[str]:
        if _evidence_status(doc.metadata) != "verified":
            return set()
        content, _ = _product_content_view(doc.body, drop_driver=True)
        fields = _extract_explicit_fields(content)[1]
        return {_field_name(labels) for _, labels in _SPECIFICATION_REQUESTS
                if _has_specs(fields, (labels,), document=doc, content=content)}

    prior = set(_string_list(previous.metadata.get("invalidated_fields"))) | available(previous)
    return sorted(prior - available(replace(previous, body=body, metadata=metadata)))


def _driver_record_available(body: str, target: str) -> bool:
    """Match system and driver version in the same complete download row."""
    systems = driver_systems(target)
    versions = _DRIVER_VERSION.findall(target)
    if not systems and not versions:
        return True
    records = []
    for line in body.splitlines():
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = line[1:-1].split("|")
        if len(cells) != 5 or cells[2].strip() in {"", "-", "官网该字段留空", "未知", "暂无"}:
            continue
        for system in driver_systems(_normalise(cells[0])):
            records.append((system, set(_DRIVER_VERSION.findall(cells[2]))))
    # An unspecified Windows release can match any Windows row, but never
    # a different operating system.
    for index, (release, bits, platform) in enumerate(systems or [("", "", "")]):
        available = [
            row_versions for (row_release, row_bits, row_platform), row_versions in records
            if (not systems or row_platform == platform)
            and (not release or release == row_release) and (not bits or bits == row_bits)
        ]
        # Pair one version per system in order. A single shared version must
        # instead be present for every requested system.
        requested = {versions[index]} if versions and len(versions) == len(systems) else set(versions)
        if not available or not requested.issubset(set().union(*available)):
            return False
    return True


def _passage_supports(
    query: _Query, document: MaterialDocument, passage: str, spec_requests: tuple[frozenset[str], ...],
) -> bool:
    """Only count a shared source for the identities and topics actually shown."""
    text = _search_text(passage)
    skus, gpus = _identities(text)
    if query.skus & document.skus and not query.skus & skus:
        return False
    if query.gpus & document.gpus and not query.gpus & gpus:
        return False
    if document.metadata.get("page_type") in {"product_detail", "driver_entry"}:
        _, fields = _extract_explicit_fields(passage)
        title = _search_text(_first_heading(passage))
        capacities = " ".join([title, *_explicit_field_values(fields, _CAPACITY_FIELD_LABELS)])
        colors = " ".join([title, *_explicit_field_values(fields, _COLOR_FIELD_LABELS)])
        series = " ".join([title, *_explicit_field_values(fields, frozenset({"所属系列"}))])
        if not query.capacities.issubset(_CAPACITY.findall(capacities)) or not query.colors <= _colors(colors):
            return False
        if not query.targets[0].variants <= _variants(series):
            return False
        if not _has_specs(fields, spec_requests, document=document, content=passage, query=query):
            return False
    if document.category == "ServiceSupport":
        for intent in query.intents:
            terms = FAULT_TERMS.get(intent) or {
                "warranty": WARRANTY_TERMS, "manual": ("使用说明",), "driver": ("驱动", "adrenalin"),
                "install": ("安装",), "uninstall": ("卸载",), "bracket_install": ("支架",),
            }.get(intent, ())
            if terms and not any(term in text for term in terms):
                return False
    return bool(text.strip(".… #"))


_SECTION_QUERIES = {
    "介绍图片中的已核验知识": r"介绍图|图文介绍|图片转录",
    "参数附件核验": r"附件|参数表|xls",
    "产品资料下载": r"参数下载|下载参数|附件|参数表|xls",
    "官网兼容范围的不同表述": r"兼容(?:范围|性)?.{0,8}(?:差异|不同|矛盾|冲突)",
    "官网首页介绍": r"首页(?:介绍|图|轮播|海报)|banner",
    "图片核验与知识转录": r"图片核验|图片转录",
    "官网页脚二维码": r"二维码",
    "申请单需要填写与准备的内容": r"申请单|申请表",
}


def _split_invalidated(
    item: _Evidence, requests: tuple[frozenset[str], ...], *, multiple: bool,
) -> list[_Evidence]:
    """Split stale topics from the still-verified parts of this particular source."""
    if item.hit is None:
        return [item]
    doc = item.hit.document
    fields = set(_string_list(doc.metadata.get("invalidated_fields")))
    sections = _string_list(doc.metadata.get("invalidated_sections"))
    unavailable_phone = (doc.metadata.get("page_type") == "official_channels"
                         and official_hotline(item.query.text) and not hotline_line(doc.body))
    for row in _applicable_reviews(doc, item.query):
        if not row.line and row.skus & (item.query.skus or doc.skus):
            label = frozenset({row.label})
            if not _has_specs(doc.specification_fields, (label,), document=doc, content=doc.body, query=item.query):
                fields.add(row.label)
    if not (fields or sections or unavailable_phone) or _evidence_status(doc.metadata) != "verified":
        return [item]
    text = item.query.text
    if multiple and requests:
        requests = _requested_specs(text, doc.reviews) or requests
    blocked = [
        section for section in sections
        if section in text or section in _SECTION_QUERIES and re.search(_SECTION_QUERIES[section], text)
    ]
    if unavailable_phone:
        blocked.append("官网页脚服务热线")
    if item.query.colors and fields.intersection(_COLOR_FIELD_LABELS):
        blocked.append(_field_name(_COLOR_FIELD_LABELS))
    if item.query.capacities and fields.intersection(_CAPACITY_FIELD_LABELS):
        blocked.append(_field_name(_CAPACITY_FIELD_LABELS))
    remaining = []
    for labels in requests:
        if labels:
            if fields.intersection(labels) and not _review_supports(doc, labels, item.query, doc.body):
                blocked.append(_field_name(labels))
            else:
                remaining.append(labels)
    if not blocked:
        return [item]
    # This view is query-local. A different field can still cite the same page.
    source = replace(
        doc, title="待核验资料", identity_source_urls=(), video_details=None, published_date=None,
        metadata={**doc.metadata, "source_status": "changed_unverified", "transcription_status": "unverified",
                  "verified_at": "unknown", "related_urls": [], "image_transcription_status": "unverified"},
    )
    restricted = _Evidence(item.query, replace(item.hit, document=source), topic="、".join(dict.fromkeys(blocked)))
    if not remaining:
        return [restricted]
    valid = replace(item, fields=tuple(remaining), topic="、".join(map(_field_name, remaining)))
    return [valid, restricted]


def _apply_evidence_guidance(
    response: dict[str, Any], required: list[_Evidence], passages: dict[str, str],
    spec_requests: tuple[frozenset[str], ...],
) -> bool:
    """Return whether a verified source itself lacks an explicitly requested fact."""
    # A single missing topic is already described by status=no_results. Several
    # requested topics keep one no_results scope each so none is silently lost.
    if not required or (not response["results"] and len(required) < 2 and required[0].hit is None):
        return False
    returned = {result["relativePath"] for result in response["results"]}
    has_driver_system = any(
        "driver" in item.query.intents and driver_systems(item.query.targets[0].text) for item in required
    )
    missing_fields = False
    scopes: list[dict[str, Any]] = []
    source_references: dict[str, dict[str, Any]] = {}
    candidates: set[str] = set()
    for item in required:
        query, hit = item.query, item.hit
        scope: dict[str, Any] = {
            "topic": item.topic or ",".join(query.intents) or "requested_source",
            "query": _truncate(query.targets[0].text if query.gpus or query.skus else query.text, 256)[0],
            "status": "no_results", "returned": False,
        }
        if item.candidate_skus:
            scope["candidateSkus"] = list(item.candidate_skus)
            candidates.update(item.candidate_skus)
        if hit is not None:
            document = hit.document
            status = _evidence_status(document.metadata)
            scope.update(
                status=status, title=document.title, sourceUrl=document.source_url,
                relatedUrls=_string_list(document.metadata.get("related_urls")),
                relativePath=document.relative_path, returned=document.relative_path in returned,
            )
            if status == "verified":
                target = query.targets[0].text
                requests = spec_requests
                page_type = document.metadata.get("page_type")
                passage = passages.get(document.relative_path)
                absent = False
                if page_type == "product_detail" and spec_requests:
                    # A shared suffix covers both cards unless each names
                    # its own field. Unknown words constrain excerpts only.
                    if item.fields is not None:
                        requests = item.fields
                    elif len(required) > 1:
                        requests = _requested_specs(target, document.reviews) or spec_requests
                    if any(requests):
                        fields = document.specification_fields
                        if document.content_body:
                            fields = _extract_explicit_fields(document.content_body)[1]
                        absent = not _has_specs(
                            fields, tuple(labels for labels in requests if labels),
                            document=document, content=document.content_body or document.body, query=query,
                        )
                elif page_type == "official_channels" and official_hotline(query.text):
                    absent = not hotline_line(document.body)
                    if passage is not None and not hotline_line(passage):
                        scope["returned"] = False
                elif page_type == "driver_entry":
                    # Conditions are already bound to the individual board.
                    # Unknown user input cannot be supplied by another board or by the web.
                    if has_driver_system and not driver_systems(target):
                        scope["returned"] = False
                        if "clarification" not in response:
                            board = document.title.removesuffix("驱动").strip()
                            response["clarification"] = f"请确认 {board} 的操作系统及版本。"
                            response["answerGuidance"] += "系统未说明的型号请先追问，不借用其他型号的系统或推荐下载包。"
                    else:
                        absent = not _driver_record_available(document.body, target)
                        if passage is not None and not _driver_record_available(passage, target):
                            scope["returned"] = False
                if absent:
                    scope["returned"] = False
                    missing_fields = True
                elif scope["returned"] and hit.measurements and passage is not None:
                    from .official_metrics import line
                    shown = set(passage.splitlines())
                    scope["returned"] = any(line(cell) in shown for cell in hit.measurements)
                elif scope["returned"] and passage is not None:
                    scope["returned"] = _passage_supports(query, document, passage, requests)
            if document.video_details is not None:
                scope.update(document.video_details)
            if status != "verified":
                source_references[document.relative_path] = scope
        scopes.append(scope)
    if candidates:
        response["candidateSkus"] = sorted(candidates)
    statuses = {scope["status"] for scope in scopes}
    if statuses == {"verified"} and all(scope["returned"] for scope in scopes):
        if len(scopes) > 1:
            response["evidenceScopes"] = scopes
        return False
    response["evidenceScopes"] = scopes
    if not response["results"] and "unverified" not in statuses:
        return False
    if "verified" in statuses:
        response["responseMode"] = "partial_evidence"
        if "unverified" in statuses:
            response["answerGuidance"] += "unverified 主题仅提供来源，不得联网补答，也不能用同页其他字段替代。"
        response["answerGuidance"] += (
            "只依据 evidenceScopes 中 status=verified 且 returned=true 的主题正文作答。"
            "若问视频时长或发布信息，可直接引用对应主题中实际返回的元数据和来源。"
            "先简答这些主题。因截断未返回的主题可单独检索后补充。缺少所问规格或系统版本时，不得用其他字段或系统代替。"
            "再对没有可用正文的主题逐一说明限制，并引用其可用来源。"
            "不要用通用使用说明、其他主题或其他视频替代缺失的故障处理或教程正文。"
        )
    elif "unverified" in statuses:
        response["responseMode"] = "source_unverified"
        response["safeAnswer"] = "\n\n".join([
            *(_source_reference(source) for source in source_references.values()),
            "部分来源仅收录视频元数据，其余来源的正文尚未核验，不能据此引用具体事实、参数或处理步骤。"
            if "metadata_only" in statuses
            else "这些资料的正文尚未核验，暂不能引用其中的具体事实、参数或处理步骤。",
        ])
        response["answerGuidance"] += "只原样输出 safeAnswer，不使用其他结果或常识补充。"
    elif "metadata_only" in statuses:
        response["responseMode"] = "metadata_only"
        response["answerGuidance"] += (
            "只提供相关视频元数据。若用户询问步骤、评测数据或视频讲解，先给来源，再说明不收录视频内容。"
            "不使用其他结果、通用手册或常识补充所问视频的内容。"
        )
    return missing_fields
