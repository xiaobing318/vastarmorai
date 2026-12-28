"""Render evidence, warnings and customer guidance for the five materials tools."""
from __future__ import annotations

import re
from typing import Any

from . import official_metrics
from .config import MaterialSettings
from .documents import (
    SITE_PAGES, _ATTACHMENT, _DRIVER_SECTION, _FULL_BODY_TERMS, _content_view, _evidence_status, _is_unverified,
    _string_list,
)
from .evidence import _applicable_reviews, _apply_evidence_guidance, _requested_specs, _split_invalidated
from .passages import _excerpt, _parameter_audit, _parameter_passage, _relevant_content, _specification_passage
from .query import _missing_model
from .ranking import _select_hits
from .records import SearchHit, _Evidence, _MaterialSnapshot, _Query
from .support import (
    OFFICIAL_PRIORITY, WARRANTY_TERMS, WEB_FALLBACK, apply_customer_guidance, consultation_hours,
    consultation_line, hotline_line, official_hotline,
)
from .terms import _search_text
from .wechat import album_request


_CATEGORY_TOOLS = {
    "Products": "get_products_info",
    "ServiceSupport": "get_service_support_info",
    "SocialMedia": "get_social_media_info",
    "SalesNetwork": "get_sales_network_info",
    "AboutVASTARMOR": "get_about_vastarmor_info",
}
_ROUTING_TERMS = (
    ("ServiceSupport", ("驱动", "说明书", "手册", *WARRANTY_TERMS, "故障", "黑屏", "无信号", "花屏", "安装", "壁纸")),
    ("SocialMedia", ("评测", "视频", "新闻", "新品", "发布", "微博", "微信")),
    ("SalesNetwork", ("购买", "店铺", "京东", "天猫", "经销商", "价格")),
    ("AboutVASTARMOR", ("品牌", "条款", "隐私")),
    ("Products", ("参数", "规格", "尺寸", "长度", "风扇", "启停", "机箱")),
)
_PRICE_TERMS = ("价格", "多少钱", "售价", "报价")
_HISTORICAL_NOTE = re.compile(r"^以下外部页面内容于 (\d{4}-\d{2}-\d{2}) 人工核验，本轮仅核对官网入口。$", re.M)


def build_response(
    snapshot: _MaterialSnapshot, settings: MaterialSettings,
    category: str, query: str, prepared: _Query, requested_limit: int,
    hits: list[SearchHit], evidence: list[_Evidence], *,
    overview: bool, needs_model: bool, needs_symptom: bool, release_request: bool,
) -> dict[str, Any]:
    """Limit hits, check the actual returned passages and apply scope guidance."""
    releases = category == "SocialMedia" and release_request
    reviews = tuple(row for item in evidence if item.hit for row in item.hit.document.reviews)
    spec_requests = _requested_specs(prepared.text, reviews) if category == "Products" else ()
    evidence = [
        part for item in evidence
        for part in _split_invalidated(item, spec_requests, multiple=len(evidence) > 1)
    ]
    # A withheld SKU can impose an answer constraint without matching a requested variant.
    matched = {hit.document.relative_path: hit for hit in hits}
    coverage = [matched[item.hit.document.relative_path] if item.hit.measurements else item.hit
                for item in evidence if item.hit and item.hit.document.relative_path in matched]
    mixed_support_evidence = len(evidence) > 1 and len({
        _evidence_status(hit.document.metadata) == "verified" for hit in coverage
    }) == 2
    if mixed_support_evidence:
        coverage.sort(key=lambda hit: _evidence_status(hit.document.metadata) != "verified")
    # News is ordered by publication date even when the question mentions
    # multiple cards in a different order. Scope order stays as requested.
    selected = hits[:requested_limit] if releases else _select_hits(hits, coverage, prepared, requested_limit)
    if snapshot.version is not None and coverage and all(
            _evidence_status(hit.document.metadata) != "verified" for hit in coverage):
        # Some clients only consume structuredContent. Do not attach unrelated
        # verified bodies to a source-only reply, even as secondary matches.
        selected = [hit for hit in selected if _evidence_status(hit.document.metadata) != "verified"]
    results, passages, truncated = _render_results(selected, query, prepared, spec_requests, settings)
    truncated = truncated or len(hits) > len(selected)

    if snapshot.errors:
        status = "partial"
    elif not results:
        status = "no_results"
    else:
        status = "ok"
    response: dict[str, Any] = {
        "answerGuidance": _answer_guidance(
            results, overview=overview, releases=releases, mixed_support_evidence=mixed_support_evidence,
            driver_requested=category == "ServiceSupport" and any(
                item.hit and "driver" in item.query.intents for item in evidence
            ),
        ),
        "status": status,
        "category": category,
        "query": query,
        "results": results,
        "truncated": truncated,
    }
    missing_fields = _apply_evidence_guidance(response, evidence, passages, spec_requests, snapshot)
    if any(hit.measurements for hit in selected) and not response.get("safeAnswer"):
        from .knowledge import _MEASUREMENT_GUIDANCE

        response["answerGuidance"] += _MEASUREMENT_GUIDANCE
    if category == "SocialMedia" and album_request(prepared.text) and not response.get("safeAnswer"):
        response["answerGuidance"] = (
            "专辑入口只原样引用本轮官网导航中对应标签的完整链接，附官网 sourceUrl。"
            "未返回链接时说明无法确认。不要猜测公众号菜单、访问路径、账号或专辑 ID。"
            + response["answerGuidance"]
        )
    if prepared.workload_memory:
        response["answerGuidance"] += (
            "工作负载所需的显存不是产品的显存容量版本，应单独说明已核验的设备显存。"
            "仅凭显存大小不能判断 AI 模型能否运行，也不能判断其性能。"
        )
    if needs_model:
        response["clarification"] = "请提供显卡的完整型号或产品编号（SKU），以便找到对应版本。"
        response["answerGuidance"] += "先确认未指定或仅排除某个版本的型号，不能推荐其他型号的驱动或参数。"
        if response.get("responseMode") == "source_unverified":
            response["safeAnswer"] += "\n\n" + response["clarification"]
    if not results:
        if needs_model:
            response["message"] = "缺少可确定的产品型号，请先确认完整型号，不要用其他型号替代。"
        elif needs_symptom:
            response["message"] = "此次追问只说明了驱动变更后的情况，定位排障文章还需要原先的具体症状。"
            response["clarification"] = "显卡具体出现了什么异常？"
        elif category == "ServiceSupport" and prepared.video_requested:
            response["message"] = "没有找到对应的视频资料，不要用通用手册或其他视频替代。"
        elif prepared.skus or prepared.gpus:
            response["message"] = "资料中没有找到与指定型号或产品编号匹配的内容。不要用其他型号替代。"
        else:
            response["message"] = "本分类没有找到匹配的瀚铠资料。"
    if status == "no_results" and not needs_model and response.get("responseMode") != "source_unverified":
        recovery_hints = (
            ["请从前文补入原先的具体症状，再检索对应排障文章。前文也未说明症状时，先请用户说明。"]
            if needs_symptom else _recovery_hints(category, prepared)
        )
        if recovery_hints:
            response["recoveryHints"] = recovery_hints
    if not overview and not prepared.catalog_requested:
        intents = prepared.intents
        if category == "ServiceSupport" and prepared.support_scopes:
            intents = tuple(dict.fromkeys(intent for scope in prepared.support_scopes for intent in scope.intents))
        apply_customer_guidance(response, prepared.text, intents, releases=release_request)
        scopes = response.get("evidenceScopes", ())
        if missing_fields and len(scopes) == 1 and scopes[0]["topic"] == "driver":
            # A complete card was checked. Ask for any missing constraints
            # before interpreting a mismatch as an unavailable download.
            if response.get("clarification"):
                response["answerGuidance"] += "先追问缺少的条件，用户补充前请勿重复检索或推荐下载包。"
                missing_fields = False
            else:
                response["answerGuidance"] += (
                    "本轮已完整检查对应资料，未找到所问操作系统或版本匹配的驱动记录。"
                    "请勿换词重复调用资料工具或跨系统推荐驱动。若可联网，只核对缺项的官方来源。"
                    "没有联网工具时直接说明无法确认适用性，提供本条 sourceUrl 和 relatedUrls 中的官方入口，结束回答。"
                )
        # One ambiguous variant does not prevent looking up a different
        # model that was explicitly named but absent from the catalogue.
        missing = missing_fields or any(item.hit is None and not _missing_model(category, item.query) for item in evidence)
        if (missing and not needs_symptom and not (category != "SocialMedia" and official_hotline(prepared.text))
                and response.get("responseMode") not in {"source_unverified", "metadata_only"}):
            response["answerGuidance"] = WEB_FALLBACK + response["answerGuidance"]
            if "recoveryHints" in response:
                response["recoveryHints"].insert(0, WEB_FALLBACK)
            if not results:
                response["nextStep"] = WEB_FALLBACK + response.get("nextStep", "")
    _apply_snapshot_metadata(response, snapshot)
    return response


def _render_results(
    selected: list[SearchHit], query: str, prepared: _Query,
    spec_requests: tuple[frozenset[str], ...], settings: MaterialSettings,
) -> tuple[list[dict[str, Any]], dict[str, str], bool]:
    """Return displayed results and only the passages whose source was shortened."""
    remaining = settings.total_character_limit
    results: list[dict[str, Any]] = []
    passages: dict[str, str] = {}
    truncated = False
    for hit in selected:
        if remaining <= 1:
            truncated = True
            break
        allowance = min(settings.per_result_character_limit, remaining)
        document = hit.document
        verified = _evidence_status(document.metadata) == "verified"
        reviews = _applicable_reviews(document, prepared)
        view_body, omitted_sections = _content_view(document, prepared, reviews) if verified else ("", ())
        if verified and hit.measurements:
            content, was_truncated = official_metrics.passage(hit.measurements, allowance)
            if not content:
                truncated = True
                continue
        elif (verified and document.metadata.get("page_type") == "official_channels"
                and official_hotline(prepared.text)):
            line = hotline_line(view_body)
            # A partial phone number is unusable. Only include a complete field.
            was_truncated = len(view_body) > allowance
            content = line if len(line) <= allowance else ""
            if line and not was_truncated and re.search(r"微信|微博|二维码|网址", prepared.text):
                content = view_body
        elif (verified and document.metadata.get("page_type") == "warranty_policy"
              and len(view_body) > allowance and consultation_hours(prepared.text)):
            line = consultation_line(view_body)
            content, was_truncated = (line if len(line) <= allowance else ""), True
        elif document.metadata.get("page_type") == "catalog" and album_request(prepared.text):
            was_truncated = len(view_body) > allowance
            content = "" if was_truncated else view_body
        elif (document.metadata.get("page_type") == "product_detail" and len(view_body) > allowance
              and _ATTACHMENT.search(prepared.text) and (audit := _parameter_audit(view_body))):
            content = _parameter_passage(view_body, audit, spec_requests, allowance, reviews)
            was_truncated = True
        elif (
            document.metadata.get("page_type") == "product_detail" and len(view_body) > allowance
            and (any(spec_requests) or prepared.capacities or prepared.colors or any(t.variants for t in prepared.targets))
            and not any(term in prepared.text for term in _FULL_BODY_TERMS)
        ):
            content, was_truncated = _specification_passage(view_body, spec_requests, allowance, reviews), True
        else:
            content, was_truncated = _relevant_content(view_body, prepared, allowance)
        if was_truncated:
            passages[document.relative_path] = content
        remaining -= len(content)
        truncated = truncated or was_truncated
        results.append(
            {
                "title": document.title,
                "sourceUrl": document.source_url,
                "relativePath": document.relative_path,
                "pageType": str(document.metadata.get("page_type", "unknown")),
                "collectedAt": str(document.metadata.get("collected_at", "unknown")),
                "verifiedAt": str(document.metadata.get("verified_at", "unknown")),
                "transcriptionStatus": str(
                    document.metadata.get("transcription_status", "unknown")
                ),
                "excerpt": _excerpt(content, query, prepared),
                "content": content,
                "score": round(hit.score, 3),
                "relatedUrls": _string_list(document.metadata.get("related_urls")),
            }
        )
        if document.identity_source_urls:
            results[-1]["identitySourceUrls"] = list(document.identity_source_urls)
        if verified and document.metadata.get("page_type") in SITE_PAGES:
            if column := document.metadata.get("column"):
                results[-1]["column"] = column
            if kind := document.metadata.get("column_kind"):
                results[-1]["columnKind"] = kind
        if document.video_details is not None:
            results[-1].update(bodyStatus="metadata_only", **document.video_details)
        if document.published_date:
            results[-1]["publishedDate"] = document.published_date
            if (share := document.metadata.get("source_url")) and share != document.source_url:
                results[-1]["publishedDateSourceUrl"] = share
        if verified and document.metadata.get("page_type") in {"partner_stores", "warranty_policy"}:
            # Preserve the scope even when passage selection omits the date marker.
            if marker := _HISTORICAL_NOTE.search(document.body):
                results[-1]["historicalNoteVerifiedAt"] = marker[1]
        for metadata_key, result_key in (
            ("last_checked_at", "lastCheckedAt"),
            ("source_status", "sourceStatus"),
            ("coverage_notes", "coverageNotes"),
            ("image_transcription_status", "imageTranscriptionStatus"),
        ):
            value = document.metadata.get(metadata_key)
            if metadata_key == "coverage_notes":
                # Maintainers may write one note as a string. The public
                # field is always a list.
                if (verified or document.video_details is not None) and isinstance(value, (str, list)):
                    results[-1][result_key] = _string_list(value)
            elif isinstance(value, str):
                results[-1][result_key] = value
        if omitted_sections:
            results[-1]["omittedSections"] = list(omitted_sections)
    return results, passages, truncated


def _apply_snapshot_metadata(response: dict[str, Any], snapshot: _MaterialSnapshot) -> None:
    results = response["results"]
    if snapshot.errors:
        response["warnings"] = list(snapshot.errors[:10])
    if snapshot.version is not None:
        response["materialsVersion"] = snapshot.version
        response["materialsEpoch"] = snapshot.epoch
        if results and response.get("responseMode") not in {"source_unverified", "metadata_only"}:
            # Some clients retain the tool reply but omit the server instructions.
            response["answerGuidance"] += (
                "这份资料只供本轮回答。用户发来下一条与资料有关的消息时，"
                "即使只是追问或要求办理，也必须先调用对应资料工具重新核实，"
                "旧版本的参数、流程、网址和联系方式可能已失效。本轮已核实的内容不用重复查询。"
            )
    if snapshot.warnings:
        notes = []
        for result in results:
            warning = snapshot.warnings.get(result["relativePath"])
            if warning and not _result_unverified(result):
                result.setdefault("coverageNotes", []).append(warning)
                notes.append(f"{result['title']}（上次核验 {result['verifiedAt']}）：{warning}")
        if notes:
            response.setdefault("warnings", []).extend(notes)
            response["answerGuidance"] += "引用本次未能复核的内容时，须说明上次核验日期和 warnings 中的限制。"
    if snapshot.restricted_paths:
        # Several historical names contain an entire SKU. Preserve the
        # scope-to-result join, without republishing that stale identifier.
        for item in (*results, *response.get("evidenceScopes", ())):
            if alias := snapshot.restricted_paths.get(item.get("relativePath", "")):
                item["relativePath"] = alias


def _answer_guidance(
    results: list[dict[str, Any]], *, overview: bool, releases: bool, mixed_support_evidence: bool, driver_requested: bool,
) -> str:
    guidance: list[str] = []
    if overview:
        guidance.append(
            "这是分类概览，结果按目录顺序排列，不代表与具体问题的相关度。"
            "需要具体事实时请用具体中文关键词和型号再次检索。"
        )
    elif results and releases:
        guidance.append("产品新闻按发布日期从新到旧排列，未知日期置后。")
    elif results and mixed_support_evidence:
        guidance.append("多主题支持查询优先返回已核验的必要主题，结果顺序不代表整体相关度。")
    elif results:
        guidance.append("results[0] 是与 query 最相关的结果。")
    guidance.extend((
        OFFICIAL_PRIORITY,
        "有可用的已核验正文时，先简短回答用户的问题。非排障类问题可以再展开细节。",
        "排障每轮只问一个关键问题或给一个有依据且可逆的步骤，结合前文避开已试操作。仅在影响建议时提及资料的覆盖范围。",
        "只使用返回且已核验的正文，不补充产品、品牌、安装或故障处理方面的说法。",
        "回答末尾用可点击链接列出实际使用的每条结果的精确 sourceUrl。",
    ))
    if any("historicalNoteVerifiedAt" in result for result in results):
        guidance.append(
            "店铺或送保表单的外部附注只代表 historicalNoteVerifiedAt 当日所见。引用时单列该日期，"
            "verifiedAt 只说明官网正文及入口的核验日期，不能证明外部页面仍然相同。"
        )
    if any("publishedDateSourceUrl" in result for result in results):
        guidance.append("publishedDate 是微信分享页的发布日期，出处为 publishedDateSourceUrl。原刊正文引用 sourceUrl，分别注明。")
    if any(result["pageType"] == "wallpaper" for result in results):
        guidance.append(
            "仅就本轮返回的壁纸条目回答，不把部分条目推广至整个分类。区分官网按钮标注和已核验的原图实际像素。"
            "只有标注时列出官网标注，说明无法确认实际像素及两者是否相同，不借用其他壁纸或旧版尺寸。"
        )
    if any(result["pageType"] in SITE_PAGES for result in results):
        guidance.append(
            "通用栏目按 column 区分归属。columnKind=list 仅提供目录，查询正文时按文章标题重新检索。"
            "产品规格、驱动、质保等业务事实只采用对应业务页面的核验结果。"
        )
    if any("[官网原件](" in row["content"] and not _result_unverified(row)
           and row.get("bodyStatus") != "metadata_only" for row in results):
        guidance.append(
            "引用已核验的附件读数时，直接保留原文中的对象、档位、指标、数值和单位。"
            "原文是简写时按原标签回答，不推测缩写含义。单行完整回答所问读数且证据一致时，"
            "正文只引用匹配的那一行，保留适用条件，不要复述或补写缺项。"
            "末尾另列来源，在同一行用“官网页面”和“官网原件”作两个 Markdown 链接的标题。"
            "页面地址取该条结果的 sourceUrl，原件地址取摘录同行的官网原件链接。仅使用本轮返回的真实地址。"
        )
    if any("适用条件【" in result["content"] for result in results):
        guidance.append(
            "原件摘录仅适用于同行列出的型号和适用条件。按条件分别列出对应值，保留条件和官网原件链接。"
            "不得把有条件的规格概括为所有型号或版本都适用。用户条件与原件不符时，说明无法确认。"
        )
    if any(result.get("pageType") == "warranty_policy" and result.get("content")
           and not _result_unverified(result) for result in results):
        guidance.append(
            "引用时限请原样保留数字、单位和限定语，分别说明起算点和对应事项。"
            "原文以小时计且含工作日限定时，保留该限定，不得将小时换算为工作日。"
            "原文以天或工作日计时沿用原单位，不添加原文没有的限定。"
        )
    if driver_requested:
        guidance.append(
            "回答驱动类结果时，明确写出页面记录的确切驱动版本和该结果的 collectedAt 日期，"
            "说明这是带日期的快照，区分瀚铠驱动页的适用记录与 relatedUrls 中的 AMD 官方驱动页面。"
        )
    if any(result["pageType"] == "technical_support_article" and not _result_unverified(result)
           and result.get("bodyStatus") != "metadata_only" for result in results):
        guidance.append(
            "排障或追问原因时，把操作后的变化作为排查线索。仅在正文给出明确诊断判据、且用户报告满足该判据时才确认原因。"
            "若正文只建议尝试某项操作，症状随后消失只提示该因素可能有关。"
        )
    if any(result.get("identitySourceUrls") for result in results):
        guidance.append(
            "identitySourceUrls 指向通过唯一完整 SKU 匹配补充显存容量、颜色或 GPU 属性的产品页，"
            "它们不能证明驱动程序包本身。"
        )
    if any(_result_unverified(result) for result in results):
        guidance.append(
            "未核验的来源只作原文参考。仅对用户所问且缺少已核验正文的主题说明限制，"
            "引用其精确 sourceUrl 和相关 relatedUrls，"
            "不推断文章中的具体步骤。"
        )
    if any(result.get("bodyStatus") == "metadata_only" for result in results):
        guidance.append(
            "bodyStatus=metadata_only 的视频可直接提供标题、发布日期、发布账号和精确 sourceUrl，"
            "播放器时长以返回的 durationSeconds 为准，单位为秒。仅引用实际返回的字段，不推断步骤、评测数据或视频内容。"
            "发布平台和账号以来源页标注为准。公众号文章里的内嵌播放器不能证明视频另发于微信视频号或其他平台。"
            "若用户询问该视频的内容，先给视频来源，再说明只收录元数据，不用通用资料或其他视频替代。"
        )
    if any(result["pageType"] == "product_video_entry" and result.get("sourceStatus") == "body_verified" for result in results):
        guidance.append(
            "视频页的正文可包括随文活动、图片说明和播放器标注。询问活动时间、奖品等时，直接按随文回答。"
            "若询问片中游戏帧率、画面或解说，而该页文字没有给出所问内容，先给该视频的 sourceUrl，再简要说明。"
            "不要以活动信息代答，也不要把另一篇评测、其他视频或型号规格中的数据归给这段视频。"
        )
    if any(
        result.get("bodyStatus") != "metadata_only"
        and result.get("sourceStatus") != "body_verified"
        for result in results
    ):
        guidance.append(
            "注意区分 lastCheckedAt 与 verifiedAt。元数据检查或访问失败不代表当前来源正文已核验，"
            "说明已知内容时遵循 sourceStatus 和 coverageNotes。"
        )
    omitted = {section for result in results for section in result.get("omittedSections", ())}
    if omitted:
        guidance.append(
            "产品页 content 省略了核验记录类章节（见 omittedSections）。"
            + ("驱动版本请用 get_service_support_info 查询。" if _DRIVER_SECTION in omitted else "")
            + "参数附件的核验细节可在 query 中加入“附件”或“核验”再次检索，原始页面见 sourceUrl。"
        )
    return "".join(guidance)


def _result_unverified(result: dict[str, Any]) -> bool:
    return _is_unverified({
        "transcription_status": result.get("transcriptionStatus"),
        "source_status": result.get("sourceStatus"),
        "verified_at": result.get("verifiedAt"),
        "image_transcription_status": result.get("imageTranscriptionStatus"),
        "page_type": result.get("pageType"),
    })


def _recovery_hints(category: str, prepared: _Query) -> list[str]:
    """Suggest how a model can recover from an empty result set."""
    if category != "SocialMedia" and official_hotline(prepared.text):
        return ["请改用 get_social_media_info 查询“服务热线”，核对官网首页页脚。"]
    hints = [
        "换用中文关键词重新检索。涉及型号时使用官网标准写法（例如 RX 9070 XT）或完整产品编号。",
    ]
    if prepared.text:
        hints.append("传空 query 可返回本分类目录，用于核对型号写法和资料范围。")
    for target_category, terms in _ROUTING_TERMS:
        if target_category == category:
            continue
        # Price words get their own hint below, which also names the sales tool.
        matched = list(dict.fromkeys(
            canonical for term in terms
            if term not in _PRICE_TERMS and (canonical := _search_text(term)) in prepared.text
        ))
        if matched:
            hints.append(
                f"query 中的“{'、'.join(matched)}”属于 {_CATEGORY_TOOLS[target_category]} 的范围，请改用该工具检索。"
            )
    if any(term in prepared.text for term in _PRICE_TERMS):
        hints.append(
            "资料不含实时价格、库存和促销信息，只能提供购买渠道和店铺链接。"
            if category == "SalesNetwork"
            else "资料不含实时价格、库存和促销信息。需要购买渠道时可改用 get_sales_network_info。"
        )
    if prepared.skus or prepared.gpus:
        hints.append("确认型号写法无误后仍无结果时，如实说明资料中没有该型号，不要用相近型号替代。")
    else:
        hints.append("调整后仍无结果时，如实说明资料中没有相关内容。")
    return hints
