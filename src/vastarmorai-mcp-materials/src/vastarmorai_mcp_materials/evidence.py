"""Check that sources and returned passages support each requested fact."""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from .documents import (
    _ATTACHMENT, _ATTACHMENT_SOURCE, _attachment_label, _evidence_status, _explicit_field_values,
    _extract_explicit_fields,
    _first_heading, _full_record, _product_content_view, _string_list,
)
from .passages import _parameter_audit, _truncate
from .product_specs import (
    _FAN_SIZE_FIELDS, _SPECIFICATION_REQUESTS, _attachment_returned, _download_returned, _requested_specs,
    _unbound_parameter_field,
)
from .records import MaterialDocument, ReviewedField, _Evidence, _MaterialSnapshot, _Query
from .support import (
    FAULT_TERMS, WARRANTY_TERMS, consultation_line, driver_systems, hotline_line, official_hotline,
)
from .terms import (
    _CAPACITY, _CAPACITY_FIELD_LABELS, _COLOR_FIELD_LABELS,
    _DRIVER_VERSION, _colors, _identities, _normalise, _search_text, _variants,
)


_FAN_DIAMETER = re.compile(r"(?<![\d.])(\d{2,3})\s*(?:mm|毫米)的?(?:大?直径)?风扇", re.I)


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
            if intent == "warranty" and passage.strip() == consultation_line(passage):
                return False
            terms = FAULT_TERMS.get(intent) or {
                "warranty": WARRANTY_TERMS, "manual": ("使用说明",), "driver": ("驱动", "adrenalin"),
                "install": ("安装",), "uninstall": ("卸载",), "bracket_install": ("支架",),
            }.get(intent, ())
            if terms and not any(term in text for term in terms):
                return False
    return bool(text.strip(".… #"))


_SECTION_QUERIES = {
    "介绍图片中的已核验知识": r"介绍图|图文介绍|图片转录",
    "参数附件核验": _ATTACHMENT_SOURCE,
    "产品资料下载": rf"参数下载|下载参数|{_ATTACHMENT_SOURCE}",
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
    spec_requests: tuple[frozenset[str], ...], snapshot: _MaterialSnapshot,
) -> bool:
    """Return whether a verified source itself lacks an explicitly requested fact."""
    # A single missing topic is already described by status=no_results. Several
    # requested topics keep one no_results scope each so none is silently lost.
    if not required or (not response["results"] and len(required) < 2 and required[0].hit is None):
        return False
    returned = {result["relativePath"]: result["content"] for result in response["results"]}
    has_driver_system = any(
        "driver" in item.query.intents and driver_systems(item.query.targets[0].text) for item in required
    )
    missing_fields = False
    supplemental_skus: set[str] = set()
    needs_parameter_sku = False
    records_requested = any(_full_record(item.query.targets[0].text) for item in required)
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
                supplemental = False
                if (page_type == "product_detail" and not query.skus and _ATTACHMENT.search(target)
                        and _unbound_parameter_field(target)):
                    # A GPU name can resolve to several different workbook columns.
                    needs_parameter_sku = True
                    scope["returned"] = False
                elif page_type == "product_detail" and spec_requests:
                    # A shared suffix covers both cards unless each names
                    # its own field. Unknown words constrain excerpts only.
                    if item.fields is not None:
                        requests = item.fields
                    elif len(required) > 1:
                        requests = _requested_specs(target, document.reviews) or spec_requests
                    label = _attachment_label(target) if query.skus else None
                    if label:
                        shown = _attachment_returned(
                            document, query, returned.get(document.relative_path, ""), snapshot, label, item.fields,
                        )
                        if isinstance(shown, tuple):
                            requests = item.fields or shown
                        else:
                            supplemental = shown
                            scope["returned"] = shown
                            requests = ()
                    elif _ATTACHMENT.search(target):
                        # A download or full audit has no column to attest. A GPU
                        # name still needs to appear in a shortened response.
                        audit = _parameter_audit(document.body)
                        content = returned.get(document.relative_path, "")
                        complete = bool(audit and audit in content)
                        if re.search("下载|链接", target):
                            scope["returned"] = _download_returned(document, content, audit) and (
                                complete or not re.search("完整|全部|记录|核验|校验|审核|sha", target)
                            )
                        else:
                            scope["returned"] = complete
                        requests = ()
                    elif records_requested and query.skus and label is None and not all(requests):
                        # A neighbouring audit record cannot substantiate a different, unresolved field.
                        scope["returned"] = False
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
                elif page_type == "warranty_policy" and "consultation_hours" in query.intents:
                    line = consultation_line(document.body)
                    absent = not line
                    # Only credit the original complete field, never a nearby
                    # repair deadline or a schedule cut at the content limit.
                    if not line or line != consultation_line(returned.get(document.relative_path, "")):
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
                if supplemental and scope["returned"]:
                    supplemental_skus.update(sku.upper() for sku in query.skus)
            if document.video_details is not None:
                scope.update(document.video_details)
            if status != "verified":
                source_references[document.relative_path] = scope
        scopes.append(scope)
    if candidates:
        response["candidateSkus"] = sorted(candidates)
    if needs_parameter_sku:
        response["answerGuidance"] += (
            "参数表中的字段需要按完整产品编号（SKU）核对。若型号唯一，使用对应编号和参数表字段重新查询。"
            "存在多个版本时请先确认具体编号，不要用网页概览代替附件。"
        )
    statuses = {scope["status"] for scope in scopes}
    if supplemental_skus:
        models = f" {'、'.join(sorted(supplemental_skus))} 的" if len(scopes) > 1 else ""
        response["answerGuidance"] += f"引用{models}附件新增字段时，注明来自该型号的官网参数表。"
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
