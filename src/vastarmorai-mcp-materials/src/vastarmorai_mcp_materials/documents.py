"""Parse directory and database documents into the same searchable, evidence-aware form."""
from __future__ import annotations

import re
import tomllib
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

from .records import CATEGORY_DIRECTORIES, MaterialDocument, _Query
from .support import DOCK
from .terms import (
    _CAPACITY, _CAPACITY_FIELD_LABELS, _COLOR_FIELD_LABELS, _MODEL_FIELD_LABELS, _URL, _colors, _identities,
    _normalise, _search_text, _variants,
)


_LABELLED_LIST_ITEM = re.compile(r"^\s*[-*+]\s+([^：:|]{1,40})\s*[：:]\s*(.+?)\s*$")
_TABLE_HEADER_LABELS = frozenset(
    {"参数", "字段", "项目", "规格", "规格项目", "官网字段", "页面标注的操作系统", "系列"}
)
_TABLE_HEADER_VALUES = frozenset(
    {"值", "内容", "页面记录", "参数值", "规格值", "官网记录", "核验记录", "官网所列入口", "产品数"}
)
_VIDEO_METADATA_PAGE_TYPES = frozenset({"technical_support_article", "product_video_entry", "product_review_entry"})
_PUBLISHED_DATE_LINE = re.compile(r"^[ \t]*(?:[-*][ \t]+)?发布日期[ \t]*[：:][ \t]*(\d{4}-\d{2}-\d{2})\b", re.MULTILINE)
_PUBLISHER_LINE = re.compile(r"^[-*][ \t]+发布账号[ \t]*[：:][ \t]*([^\r\n]+)", re.MULTILINE)
_PUBLISHER_BYLINE = re.compile(r"^([^\s，。]{1,64})于 \d{4}-\d{2}-\d{2} 发布《", re.MULTILINE)
_PLAYER_DURATION = re.compile(r"播放器标示(?:的)?时长(?:约为|约|为)?[ \t]*(?:(\d+)[ \t]*分[ \t]*)?(\d+)[ \t]*秒")
# Product leaves end with maintenance records about attachments, image hashes
# and source checks. They stay searchable but are omitted from returned content.
_SCAFFOLDING_SECTIONS = frozenset({"参数附件核验", "介绍图片与核验范围", "来源与检查状态"})
_KEPT_SCAFFOLDING_SUBSECTIONS = frozenset({"网页与附件的差异", "概览字段的记法差异"})
_DRIVER_SECTION = "驱动下载"
_FULL_BODY_TERMS = ("附件", "核验", "校验", "sha")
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
    if managed and metadata.get("page_type") == "product_detail" and not DOCK.search(_normalise(title)):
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
        and metadata.get("source_status") == "body_verified"
        and not _is_unverified(metadata)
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
        published_date=_news_date(metadata, body),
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
    return view, tuple(omitted)


def _content_view(document: MaterialDocument, query: _Query) -> tuple[str, tuple[str, ...]]:
    """Return the body used for content and excerpts and its omitted sections."""
    if not document.content_body or any(term in query.text for term in _FULL_BODY_TERMS):
        return document.body, ()
    return document.content_body, document.omitted_sections


def _string_list(value: object) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [text for item in value if (text := str(item)).strip()]
    return []


def _is_unverified(metadata: dict[str, Any]) -> bool:
    """Whether a source cannot supply facts, per the maintenance status definitions.

    metadata_unchanged only means the body was not re-checked this round. It
    keeps an earlier, dated verification. Source-only media are handled separately.
    """
    if metadata.get("source_status") not in ("body_verified", "metadata_unchanged"):
        return True
    if metadata.get("transcription_status") == "source_only":
        return metadata.get("page_type") != "wallpaper" and not _is_video_metadata(metadata)
    if metadata["source_status"] == "metadata_unchanged":
        verified = str(metadata.get("verified_at", ""))
        try:
            if date.fromisoformat(verified).isoformat() != verified:
                return True
        except ValueError:
            return True
    return metadata.get("transcription_status") not in ("verified", "not_required")


def _news_date(metadata: dict[str, Any], body: str) -> str | None:
    if metadata.get("page_type") != "news_article" or _is_unverified(metadata):
        return None
    raw = metadata.get("published_date")
    if not raw and (match := _PUBLISHED_DATE_LINE.search(body)):
        raw = match[1]
    if raw:
        try:
            return date.fromisoformat(str(raw)).isoformat()
        except ValueError:
            pass
    return None


def _is_video_metadata(metadata: dict[str, Any]) -> bool:
    return (
        metadata.get("page_type") in _VIDEO_METADATA_PAGE_TYPES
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


def _parse_front_matter(raw: str) -> tuple[dict[str, Any], str]:
    if not raw.startswith("+++\n") and not raw.startswith("+++\r\n"):
        return {}, raw
    lines = raw.splitlines(keepends=True)
    end = next((index for index in range(1, len(lines)) if lines[index].strip() == "+++"), None)
    if end is None:
        raise _UnterminatedFrontMatterError("unterminated TOML front matter")
    front_matter = "".join(lines[1:end])
    metadata = tomllib.loads(front_matter)
    for key in (
        "title", "source_url", "content_source_url", "page_type", "publisher", "applies_to",
        "transcription_status", "source_status", "image_transcription_status",
    ):
        if key in metadata and not isinstance(metadata[key], str):
            raise ValueError(f"{key} must be a string")
    for key in ("collected_at", "verified_at", "last_checked_at", "published_date"):
        if key in metadata and not isinstance(metadata[key], (str, date)):
            raise ValueError(f"{key} must be a date or string")
    for key in ("coverage_notes", "related_urls"):
        value = metadata.get(key, [])
        if not (isinstance(value, str) or isinstance(value, list) and all(isinstance(item, str) for item in value)):
            raise ValueError(f"{key} must be a string or an array of strings")
    for key in ("invalidated_fields", "invalidated_sections"):
        value = metadata.get(key, [])
        if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
            raise ValueError(f"{key} must be an array of non-empty strings")
    if "duration_seconds" in metadata and type(metadata["duration_seconds"]) is not int:
        raise ValueError("duration_seconds must be an integer")
    return metadata, "".join(lines[end + 1 :])


def _first_heading(body: str) -> str:
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return ""


def _extract_explicit_fields(body: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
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
    if page_type in {"catalog", "product_series"} or page_type.endswith("_catalog"):
        return True
    # Older collections use index.md inside a specific material section.
    return bool(document.legacy_sections) and document.relative_path.casefold().endswith("/index.md") and any(
        section in {"GraphicsCards", "DriverDownload", "TechnicalSupport", "ProductReviews", "ProductVideos"}
        for section in document.legacy_sections
    )
