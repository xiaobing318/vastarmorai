"""Parse directory and database documents into the same searchable, evidence-aware form."""
from __future__ import annotations

import json
import re
import tomllib
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

from .records import CATEGORY_DIRECTORIES, MaterialDocument, ReviewedField, _Query
from .support import DOCK_TITLE, local_phone_only, verified_footer
from .terms import (
    _CAPACITY, _CAPACITY_FIELD_LABELS, _COLOR_FIELD_LABELS, _MODEL_FIELD_LABELS, _SKU, _URL, _colors, _identities,
    _normalise, _search_text, _variants,
)


_LABELLED_LIST_ITEM = re.compile(r"^\s*[-*+]\s+([^：:|]{1,40})\s*[：:]\s*(.+?)\s*$")
_TABLE_HEADER_LABELS = frozenset(
    {"参数", "字段", "项目", "规格", "规格项目", "官网字段", "页面标注的操作系统", "系列"}
)
_TABLE_HEADER_VALUES = frozenset(
    {"值", "内容", "页面记录", "参数值", "规格值", "官网记录", "核验记录", "官网所列入口", "产品数"}
)
_WECHAT_ENTRY_TYPES = frozenset({
    "technical_support_article", "product_video_entry", "product_review_entry", "community_service",
})
_WECHAT_CATEGORIES = frozenset({"SocialMedia", "ServiceSupport"})
SITE_PAGES = frozenset({"site_column", "site_article"})
_PUBLISHED_DATE_LINE = re.compile(r"^[ \t]*(?:[-*][ \t]+)?发布日期[ \t]*[：:][ \t]*(\d{4}-\d{2}-\d{2})\b", re.MULTILINE)
_WECHAT_BYLINE = re.compile(
    r"^- (\d{4}-\d{2}-\d{2}) 发布(?:（中国标准时间）)?，\[阅读原文\]\((https://mp\.weixin\.qq\.com/s\?[^)]+)\)", re.M,
)
_COMMUNITY_DATE = re.compile(r"公告发布于 (\d{4}-\d{2}-\d{2})。")
_PUBLISHER_LINE = re.compile(r"^[-*][ \t]+发布账号[ \t]*[：:][ \t]*([^\r\n]+)", re.MULTILINE)
_PUBLISHER_BYLINE = re.compile(r"^([^\s，。]{1,64})于 \d{4}-\d{2}-\d{2} 发布《", re.MULTILINE)
_PLAYER_DURATION = re.compile(r"播放器标示(?:的)?时长(?:约为|约|为)?[ \t]*(?:(\d+)[ \t]*分[ \t]*)?(\d+)[ \t]*秒")
# Product leaves end with maintenance records about attachments, image hashes
# and source checks. They stay searchable but are omitted from returned content.
_SCAFFOLDING_SECTIONS = frozenset({"参数附件核验", "介绍图片与核验范围", "来源与检查状态"})
_KEPT_SCAFFOLDING_SUBSECTIONS = frozenset({"网页与附件的差异", "概览字段的记法差异"})
_DRIVER_SECTION = "驱动下载"
_REVIEW_SECTION = "\n\n## 官网原件核验摘录\n\n"
_FULL_BODY_TERMS = ("核验", "校验", "sha")
_ATTACHMENT_SOURCE = r"(?:(?:官方|官网)\s*)?(?:(?:产品)?参数表|参数附件|附件|xlsx?|(?<![a-z0-9])excel(?![a-z0-9]))"
_ATTACHMENT = re.compile(_ATTACHMENT_SOURCE + r"(?:核验记录|核验)?(?:\s*(?:里面?|上面?|中|内))?")
_RECORD_ONLY = re.compile(
    r"(?:完整|全部|原始|原件|下载|详情|核验|校验|审核|记录|链接|来源|字段|(?:原图\s*)?sha(?:[- ]?256)?|[的 ])*"
)
_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_IMAGE_HASH_LINE = re.compile(r"^\s*原图 SHA-256：")
_INLINE_IMAGE_HASH = re.compile(r"[，,]?\s*原图 SHA-256：`[0-9a-fA-F]+`")
_IMAGE_LINK_LINE = re.compile(r"^\s*\[官网原图\]\([^)\s]*\)(?:\s*·\s*\[核验附件\]\([^)\s]*\))?\s*$")


class _UnterminatedFrontMatterError(ValueError):
    """Identify a known format error with a stable public diagnostic code."""


def manual_image_evidence(body: str) -> str:
    """The archived manual proves its own QR payloads, independent of the live footer."""
    heading = "## 原图二维码"
    before, marker, remainder = body.partition(heading)
    if not marker:
        return body
    section, end, tail = remainder.partition("\n## ")
    # This comparison belongs to the original human audit. Keep the raw
    # revision intact even when the first sync is interrupted or rolled back.
    section = section.replace("，中文两个二维码的载荷与官网页脚二维码一致", "")
    section = section.replace("| 本轮目标访问结果 |", "| 原图核验时的目标访问结果 |")
    return before + marker + section + end + tail


def _reviewed_fields(metadata: dict, body: str) -> tuple[ReviewedField, ...]:
    """Bind every reviewed product claim to its published line, including the original link."""
    approved = metadata.get("reviewed_fields", ())
    withdrawn = metadata.get("revoked_fields", ())
    _, marker, suffix = body.rstrip().rpartition(_REVIEW_SECTION)
    lines = suffix.splitlines() if marker else []
    if len(approved) != len(lines):
        raise ValueError("核验摘录数量与资料正文不一致")
    fields = []
    for index, encoded in enumerate((*approved, *withdrawn)):
        item = json.loads(encoded)
        if not isinstance(item, dict) or not isinstance(item.get("scope"), str):
            raise ValueError("核验摘录缺少适用编号")
        scope = frozenset(_normalise(sku) for sku in item["scope"].split("/"))
        condition = item.get("condition", "")
        if not isinstance(condition, str):
            raise ValueError("核验摘录适用条件必须为文本")
        if index >= len(lines):
            if not isinstance(item.get("label"), str):
                raise ValueError("已撤销字段缺少名称")
            fields.append(ReviewedField(scope, _normalise(item["label"]), condition=_search_text(condition)))
            continue
        line = lines[index]
        text = item.get("text")
        prefix = f"适用条件【{condition}】 " if condition else ""
        if (not isinstance(text, str) or not line.startswith(f"- {item['scope']}（")
                or f"核验） {prefix}{text} [官网原件](" not in line or not line.endswith(")")):
            raise ValueError("核验摘录与资料正文不一致")
        pair = _LABELLED_LIST_ITEM.fullmatch("- " + text)
        fields.append(ReviewedField(scope, _normalise(pair[1]) if pair else "", line,
                                    pair[2] if pair else "", _search_text(condition)))
    return tuple(fields)


def parse_document(
    relative: str, raw: str, *, restricted: bool = False, managed: bool = False, directory: bool = False,
) -> MaterialDocument:
    """Read explicit database sections even when inspecting unfiltered archival text.

    The standalone directory reader routes each file by the folder it scanned.
    Only the managed MCP view filters withdrawn evidence and embedded driver copies.
    """
    path = Path(relative)
    parts = path.parts
    if not parts or path.anchor or ".." in parts:
        raise ValueError("invalid relative document path")
    metadata, body = _parse_front_matter(raw)
    section = parts[0] if directory else metadata.get("section", parts[0])
    if not isinstance(section, str) or section not in CATEGORY_DIRECTORIES:
        raise ValueError("unsupported material section")
    fallback = metadata.get("source_url") or "未命名资料" if managed else path.stem
    title = str(metadata.get("title") or _first_heading(body) or fallback).strip()
    restricted = restricted or managed and metadata.get("source_status") == "changed_unverified"
    if restricted:
        metadata.update(source_status="changed_unverified", verified_at="unknown", transcription_status="unverified",
                        related_urls=[], image_transcription_status="unverified")
    if managed and metadata.get("page_type") == "user_manual":
        body = manual_image_evidence(body)
    if metadata.get("page_type") == "official_channels":
        body = verified_footer(body)
    if managed and metadata.get("page_type") == "product_detail" and not DOCK_TITLE.search(_normalise(title)):
        # Only the download page establishes a graphics card driver. A full
        # attachment query must not reopen a stale copy from a product page.
        body = re.sub(r"^##[ \t]+驱动下载[ \t]*\r?$.*?(?=^#{1,2}[ \t]|\Z)", "", body, flags=re.M | re.S)
        metadata["related_urls"] = [
            url for url in _string_list(metadata.get("related_urls"))
            if not re.match(r"https?://(?:www\.)?amd\.com/", url, re.I)
        ]
    source_url = str(metadata.get("source_url") or "").strip()
    content_source_url = str(metadata.get("content_source_url") or "").strip()
    if (
        metadata.get("page_type") == "product_review_entry"
        and (managed or metadata.get("source_status") == "body_verified")
        and not _is_unverified(metadata)
        and not _is_video_metadata(metadata)
        and content_source_url.startswith("https://")
        and content_source_url != source_url
    ):
        related_urls = _string_list(metadata.get("related_urls"))
        metadata["related_urls"] = list(dict.fromkeys(filter(None, [source_url, *related_urls])))
        source_url = content_source_url
    video_details = None
    if _is_video_metadata(metadata):
        video_details = _video_page_details(metadata, body)
        body = ""
    model_fields, specification_fields = _extract_explicit_fields(body)
    normalised_title = _search_text(title)
    normalised_body = _search_text(body)
    if metadata.get("page_type") in SITE_PAGES and metadata.get("column"):
        column = _search_text(metadata["column"])
        if column not in normalised_body:
            normalised_body += "\n" + column
    searchable = f"{normalised_title}\n{normalised_body}"
    # A product leaf can mention another SKU while explaining a conflicting
    # attachment or comparing models. Only its explicit fields identify it.
    if metadata.get("applies_to") == "graphics_cards":
        # Examples and counterexamples do not constrain a general GPU guide.
        identity_text = ""
    else:
        identity_body = "\n".join(model_fields) if metadata.get("page_type") in {"product_detail", "driver_entry"} else body
        identity_text = _normalise(_URL.sub(" ", f"{title}\n{identity_body}"))
    skus, gpus = _identities(identity_text)
    capacity_text = " ".join([normalised_title, *_explicit_field_values(specification_fields, _CAPACITY_FIELD_LABELS)])
    color_text = " ".join(
        [normalised_title, *(value for value in specification_fields if _normalise(value).partition(" ")[0] in _COLOR_FIELD_LABELS)]
    )
    series = _explicit_field_values(specification_fields, frozenset({"所属系列"}))
    if restricted:
        # Keep enough identity to find the source, never use its old prose for matching or display.
        title = "待核验资料"
        body = normalised_body = ""
        searchable = normalised_title
        specification_fields = model_fields = ()
        # Even a source-only hit must not confirm an outdated image colour or capacity filter.
        capacity_text = color_text = ""
        series = []
    return MaterialDocument(
        title=title,
        source_url=source_url,
        category=section,
        relative_path=relative,
        legacy_sections=() if managed else parts[1:-1],
        managed=managed,
        metadata=metadata,
        video_details=video_details,
        published_date=_publication_date(metadata, body),
        reviews=_reviewed_fields(metadata, body)
        if not restricted and metadata.get("page_type") == "product_detail" else (),
        body=body.strip(),
        model_fields=model_fields,
        specification_fields=specification_fields,
        searchable=searchable,
        normalised_title=normalised_title,
        normalised_body=normalised_body,
        normalised_models=tuple(_search_text(value) for value in model_fields),
        normalised_specifications=_search_text(" ".join(specification_fields)),
        skus=skus,
        gpus=gpus,
        capacities=frozenset(_CAPACITY.findall(_search_text(capacity_text))),
        colors=_colors(_search_text(color_text)),
        variants=_variants(" ".join([normalised_title, *series])),
    )


def _in_category(document: MaterialDocument, category: str) -> bool:
    """Allow a verified album binding to route one article to both tools."""
    bindings = document.metadata.get("wechat_categories")
    if (document.managed and bindings is not None and document.category in _WECHAT_CATEGORIES
            and document.metadata.get("page_type") in _WECHAT_ENTRY_TYPES
            and str(document.metadata.get("source_url", "")).startswith("https://mp.weixin.qq.com/")):
        return category in _WECHAT_CATEGORIES and category in bindings
    return document.category == category


def _inherit_driver_attributes(documents: list[MaterialDocument]) -> list[MaterialDocument]:
    products: dict[str, list[MaterialDocument]] = {}
    for document in documents:
        if document.metadata.get("page_type") == "product_detail":
            for sku in document.skus:
                products.setdefault(sku, []).append(document)
    enriched: list[MaterialDocument] = []
    for document in documents:
        if (document.metadata.get("page_type") == "driver_entry" and document.skus
                and _evidence_status(document.metadata) == "verified"):
            matches = [products.get(sku, []) for sku in document.skus]
            if all(len(match) == 1 for match in matches):
                sources = {match[0].relative_path: match[0] for match in matches}
                # Every SKU on a shared driver card must identify the same leaf.
                if len(sources) == 1:
                    product = next(iter(sources.values()))
                    if _evidence_status(product.metadata) != "verified":
                        enriched.append(document)
                        continue
                    attributes = {
                        name: getattr(product, name)
                        for name in ("capacities", "colors", "gpus")
                        if not getattr(document, name) and getattr(product, name)
                    }
                    if document.variants < product.variants:
                        attributes["variants"] = product.variants
                    if attributes:
                        document = replace(document, **attributes, identity_source_urls=(product.source_url,))
        enriched.append(document)
    return enriched


def _finalise_content_views(documents: list[MaterialDocument]) -> list[MaterialDocument]:
    """Attach the returned content view to product leaves.

    A product page's driver block duplicates the driver cards. It is omitted only
    when every SKU on the page has its own driver card, so a product without a
    card (such as an eGPU dock) keeps the only copy of that record.
    """

    driver_skus = {
        sku for document in documents
        if document.metadata.get("page_type") == "driver_entry"
        for sku in document.skus
    }
    finalised: list[MaterialDocument] = []
    for document in documents:
        if document.metadata.get("page_type") == "product_detail":
            drop_driver = bool(document.skus) and document.skus <= driver_skus
            content_body, omitted = _product_content_view(document.body, drop_driver=drop_driver)
            if content_body != document.body:
                document = replace(document, content_body=content_body, omitted_sections=omitted)
        finalised.append(document)
    return finalised


def _product_content_view(body: str, *, drop_driver: bool) -> tuple[str, tuple[str, ...]]:
    body, marker, reviews = body.partition(_REVIEW_SECTION)
    dropped = _SCAFFOLDING_SECTIONS | ({_DRIVER_SECTION} if drop_driver else frozenset())
    kept: list[str] = []
    omitted: list[str] = []
    in_dropped = False
    keep_subsection = False
    for line in body.splitlines():
        heading = _MARKDOWN_HEADING.match(line)
        level = len(heading[1]) if heading else 0
        if heading and level <= 2:
            title = heading[2].strip()
            in_dropped = level == 2 and title in dropped
            keep_subsection = False
            if in_dropped:
                if title not in omitted:
                    omitted.append(title)
                continue
        elif heading and level == 3 and in_dropped:
            # Real caveats, such as a dimension axis order that differs between
            # the page and its attachment, survive inside a dropped record.
            keep_subsection = heading[2].strip() in _KEPT_SCAFFOLDING_SUBSECTIONS
        if in_dropped and not keep_subsection:
            continue
        if _IMAGE_HASH_LINE.match(line) or _IMAGE_LINK_LINE.match(line):
            continue
        # A knowledge sentence can cite its image hash inline. Keep the sentence.
        kept.append(_INLINE_IMAGE_HASH.sub("", line))
    view = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return view + marker + reviews, tuple(omitted)


def _full_record(text: str) -> bool:
    return bool(_ATTACHMENT.search(text)) or any(term in text for term in _FULL_BODY_TERMS)


def _attachment_terms(text: str) -> str:
    text = _normalise(re.sub(r"[?!。,:、‘’“”\"']", " ", text)).strip(".; ")
    text = re.sub(r"^(?:(?:请问|请|帮我|查一下|查询|给出|比较|对比|各自|分别|的)\s*)+", "", text)
    text = re.sub(r"(?:[是为有]?\s*(?:什么|多少|几[个种根条项组]|如何|怎么样|多大))?[呢吗]?$", "", text).strip()
    return text.removesuffix("分别").strip()


def _attachment_field(text: str) -> str:
    """Remove the framing of a question, leaving any extra fields or qualifiers intact."""
    # A brand immediately before the SKU belongs to the product identity.
    # A standalone citation instruction does not request a separate column.
    if sku := _SKU.search(text):
        if re.fullmatch(r"(?:请(?:问|帮我)?\s*)?(?:(?:查(?:询|看|一下)?|核对)\s*)?(?:瀚铠|vastarmor)\s*", text[:sku.start()]):
            text = text[sku.start():]
        text = re.sub(r"[,。!?:、]\s*(?:请)?(?:标注|注明|附上)来源[。.!?]*$", "", text)
    source = _SKU.sub(" ", text)
    field = _attachment_terms(_ATTACHMENT.sub(" ", source))
    if _RECORD_ONLY.fullmatch(field):
        return ""
    # An entire noun like “参数附件核验记录” can form one side of the conjunction.
    # Keep the original fields intact if any part still needs its own evidence.
    if re.search(r"[和与及]", field):
        request = _attachment_terms(_ATTACHMENT.sub(" 记录 ", source))
        parts = re.split(r"以及|[和与及]", request)
        if all(part.strip(" 的") and _RECORD_ONLY.fullmatch(part) for part in parts):
            return ""
    return field


def _attachment_label(text: str) -> str | None:
    """An empty label asks only for the record. None cannot establish an attachment fact."""
    if not _full_record(text):
        return None
    field = _attachment_field(text)
    return field if not field or _ATTACHMENT.search(text) else None


def _content_view(document: MaterialDocument, query: _Query,
                  reviews: tuple[ReviewedField, ...]) -> tuple[str, tuple[str, ...]]:
    """Return the body used for content and excerpts and its omitted sections."""
    full = not document.content_body or any(
        _full_record(target.text) and (
            len(query.targets) == 1 or (target.skus & document.skus if target.skus else target.gpus & document.gpus)
        )
        for target in query.targets
    )
    body = document.body if full else document.content_body
    if document.metadata.get("page_type") == "official_channels" and local_phone_only(query.text):
        body = verified_footer(body, allow_number=False)
    if document.reviews:
        # One product detail can carry separate rows for multiple board variants.
        included = set(reviews)
        excluded = {row.line for row in document.reviews if row.line and row not in included}
        if excluded:
            body = "\n".join(line for line in body.splitlines() if line not in excluded)
            body = body.rstrip().removesuffix(_REVIEW_SECTION.rstrip()).rstrip()
    return body, () if full else document.omitted_sections


def _string_list(value: object) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [text for item in value if (text := str(item)).strip()]
    return []


def _dated(metadata: dict[str, Any]) -> bool:
    verified = str(metadata.get("verified_at", ""))
    try:
        return date.fromisoformat(verified).isoformat() == verified
    except ValueError:
        return False


def _is_unverified(metadata: dict[str, Any]) -> bool:
    """Whether a source cannot supply facts, per the maintenance status definitions.

    metadata_unchanged only means the body was not re-checked this round. It
    keeps an earlier, dated verification. Source-only media are handled separately.
    """
    if metadata.get("source_status") not in ("body_verified", "metadata_unchanged"):
        return True
    if metadata.get("transcription_status") == "source_only":
        return metadata.get("page_type") != "wallpaper" and not _is_video_metadata(metadata)
    if metadata["source_status"] == "metadata_unchanged" and not _dated(metadata):
        return True
    return metadata.get("transcription_status") not in ("verified", "not_required")


def _publication_date(metadata: dict[str, Any], body: str) -> str | None:
    kind = metadata.get("page_type")
    if (kind != "news_article" and kind not in SITE_PAGES and kind not in _WECHAT_ENTRY_TYPES) or _is_unverified(metadata):
        return None
    raw = metadata.get("published_date")
    if not raw and kind not in SITE_PAGES and (match := _PUBLISHED_DATE_LINE.search(body)):
        raw = match[1]
    if not raw and kind in _WECHAT_ENTRY_TYPES:
        # Some older reviews also credit a publisher with a different release date.
        if (match := _WECHAT_BYLINE.search(body)) and match[2] == metadata.get("source_url"):
            raw = match[1]
        elif kind == "community_service" and (match := _COMMUNITY_DATE.search(body)):
            raw = match[1]
    if raw:
        try:
            return date.fromisoformat(str(raw)).isoformat()
        except ValueError:
            pass
    return None


def _is_video_metadata(metadata: dict[str, Any]) -> bool:
    return (
        metadata.get("page_type") in _WECHAT_ENTRY_TYPES
        and metadata.get("transcription_status") == "source_only"
        and metadata.get("source_status") == "metadata_unchanged"
        and metadata.get("image_transcription_status") == "not_required"
    )


def _video_page_details(metadata: dict[str, Any], body: str) -> dict[str, str | int]:
    """Expose credited page metadata before withholding the untranscribed video body."""
    details: dict[str, str | int] = {}
    if date := metadata.get("published_date"):
        details["publishedDate"] = str(date)
    elif match := _PUBLISHED_DATE_LINE.search(body):
        details["publishedDate"] = match[1]
    publisher = metadata.get("publisher")
    if isinstance(publisher, str) and publisher.strip():
        details["publisher"] = publisher.strip()
    elif match := _PUBLISHER_LINE.search(body) or _PUBLISHER_BYLINE.search(body):
        details["publisher"] = match[1].strip()
    seconds = metadata.get("duration_seconds")
    if type(seconds) is int and seconds > 0:
        details["durationSeconds"] = seconds
    elif match := _PLAYER_DURATION.search(body):
        seconds = int(match[1] or 0) * 60 + int(match[2])
        if seconds > 0:
            details["durationSeconds"] = seconds
    return details


def _evidence_status(metadata: dict[str, Any]) -> str:
    if _is_video_metadata(metadata):
        return "metadata_only"
    return "unverified" if _is_unverified(metadata) else "verified"


def _explicit_field_values(fields: tuple[str, ...], labels: frozenset[str]) -> list[str]:
    values: list[str] = []
    for field in fields:
        normalised = _normalise(field)
        for label in labels:
            if normalised.startswith(label + " "):
                values.append(normalised[len(label) + 1:])
                break
    return values


def split_front_matter(raw: str) -> tuple[str | None, str]:
    """Split on a complete delimiter line, including for titles containing +++."""
    if not raw.startswith("+++\n") and not raw.startswith("+++\r\n"):
        return None, raw
    lines = raw.splitlines(keepends=True)
    end = next((index for index in range(1, len(lines)) if lines[index].strip() == "+++"), None)
    if end is None:
        raise _UnterminatedFrontMatterError("unterminated TOML front matter")
    return "".join(lines[1:end]), "".join(lines[end + 1 :])


def _parse_front_matter(raw: str) -> tuple[dict[str, Any], str]:
    front_matter, body = split_front_matter(raw)
    if front_matter is None:
        return {}, body
    metadata = tomllib.loads(front_matter)
    for key in (
        "title", "source_url", "content_source_url", "page_type", "publisher", "applies_to", "column",
        "transcription_status", "source_status", "image_transcription_status",
    ):
        if key in metadata and not isinstance(metadata[key], str):
            raise ValueError(f"{key} must be a string")
    if "column_kind" in metadata and metadata["column_kind"] not in ("list", "page"):
        raise ValueError("column_kind must be list or page")
    for key in ("collected_at", "verified_at", "last_checked_at", "published_date"):
        if key in metadata and not isinstance(metadata[key], (str, date)):
            raise ValueError(f"{key} must be a date or string")
    for key in ("coverage_notes", "related_urls"):
        value = metadata.get(key, [])
        if not (isinstance(value, str) or isinstance(value, list) and all(isinstance(item, str) for item in value)):
            raise ValueError(f"{key} must be a string or an array of strings")
    for key in ("invalidated_fields", "invalidated_sections", "wechat_categories", "reviewed_fields", "revoked_fields"):
        value = metadata.get(key, [])
        if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
            raise ValueError(f"{key} must be an array of non-empty strings")
    if "duration_seconds" in metadata and type(metadata["duration_seconds"]) is not int:
        raise ValueError("duration_seconds must be an integer")
    return metadata, body


def _first_heading(body: str) -> str:
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return ""


def _field_rows(body: str) -> list[tuple[str, str]]:
    """Extract maintainable model and specification fields from Markdown leaves.

    Two-column tables and labelled list items represent a single page's explicit
    fields. Wider catalog tables are intentionally ignored so a catalog that
    repeats many products does not outrank the matching leaf document.
    """

    fields: list[tuple[str, str]] = []
    lines = body.splitlines()
    for index, line in enumerate(lines):
        table_cells = _two_column_table_cells(line)
        if table_cells is not None:
            label, value = table_cells
            normalised_label = _normalise(label)
            normalised_value = _normalise(value)
            if (
                not normalised_label
                or not normalised_value
                or _is_table_separator(label)
                or _is_table_separator(value)
                # A row followed by a separator row is a Markdown table header.
                or _is_table_header(lines, index)
                or (
                    normalised_label in _TABLE_HEADER_LABELS
                    and normalised_value in _TABLE_HEADER_VALUES
                )
            ):
                continue
            fields.append((label, value))
            continue

        labelled_item = _LABELLED_LIST_ITEM.match(line)
        if labelled_item:
            fields.append((labelled_item.group(1).strip(), labelled_item.group(2).strip()))

    return fields


def _extract_explicit_fields(body: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Deduplicate only for search. Workbook checks use original values and units."""
    fields = _field_rows(body)
    model_fields: list[str] = []
    specification_fields: list[str] = []
    seen_models: set[str] = set()
    seen_specifications: set[str] = set()
    for label, value in fields:
        specification = f"{label} {value}".strip()
        normalised_specification = _normalise(specification)
        if normalised_specification and normalised_specification not in seen_specifications:
            seen_specifications.add(normalised_specification)
            specification_fields.append(specification)

        if _normalise(label) in _MODEL_FIELD_LABELS:
            normalised_value = _normalise(value)
            if normalised_value and normalised_value not in seen_models:
                seen_models.add(normalised_value)
                model_fields.append(value)

    return tuple(model_fields), tuple(specification_fields)


def _two_column_table_cells(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return None
    cells = [cell.strip() for cell in stripped[1:-1].split("|")]
    if len(cells) != 2:
        return None
    return cells[0], cells[1]


def _is_table_separator(value: str) -> bool:
    return bool(re.fullmatch(r":?-{3,}:?", value.strip()))


def _is_table_header(lines: list[str], index: int) -> bool:
    following = next((line.strip() for line in lines[index + 1:] if line.strip()), "")
    if not following.startswith("|") or not following.endswith("|"):
        return False
    cells = following[1:-1].split("|")
    return all(_is_table_separator(cell) for cell in cells)


def _is_catalog(document: MaterialDocument) -> bool:
    page_type = str(document.metadata.get("page_type", ""))
    if page_type in SITE_PAGES:
        return page_type == "site_column" and document.metadata.get("column_kind") == "list"
    if page_type in {"catalog", "product_series"} or page_type.endswith("_catalog"):
        return True
    # Older collections use index.md inside a specific material section.
    return bool(document.legacy_sections) and document.relative_path.casefold().endswith("/index.md") and any(
        section in {"GraphicsCards", "DriverDownload", "TechnicalSupport", "ProductReviews", "ProductVideos"}
        for section in document.legacy_sections
    )
