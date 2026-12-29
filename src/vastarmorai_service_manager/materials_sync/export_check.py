"""Validate the portable release boundary on a verified, read-only snapshot."""

from __future__ import annotations

import json
import re
import sqlite3

from vastarmorai_mcp_materials import evidence_projection as evidence, knowledge_metrics, official_copies

from . import export_projection, knowledge_transfer, official_wait

_INVALID = "迁入资料包含未发布的内容、无效的审核凭据或非导出字段"
_DIGEST = re.compile("[a-f0-9]{64}")


def _fields(names, **children):
    return {**dict.fromkeys(names.split()), **children}


# This is the metadata written by the official adapters, separate from free
# text, archived downloads and the tool-specific schemas of reviewed claims.
_URL_MAP = object()
_FACTS = _fields(
    "title model skus overview specifications disclaimer gallery_images description_images manual_images "
    "phone codes contacts conflicts applies_to name filter language pages directory members published_date "
    "published_label publisher published duration video column column_kind column_url column_children "
    "column_section sitemap_only text",
    entries=_fields("title url model skus overview excerpt published_date"),
    stores=_fields("title platform url"), banners=_fields("url images text"), featured=_fields("title url"),
    downloads=_fields("label url"), driver=_fields("型号 系统类型 更新时间 软体语言 文件大小 软件描述"),
    drivers=_fields("system date size description url"), groups=_URL_MAP, filters=_URL_MAP, series=_URL_MAP,
)
_SEED = _fields(
    "description_image_urls document_path html_sha256 model published_at source_status source_url title",
    downloads=_fields("label os url"), fields=_fields("lines name value"), specifications=_fields("name value"),
    operating_systems=_fields("date description download_status os size url version"),
)
_HEADER = _fields(
    "title source_url content_source_url section page_type collected_at last_checked_at language related_urls "
    "asset_urls coverage_notes verified_at source_status transcription_status image_transcription_status "
    "published_date publisher duration_seconds wechat_categories wechat_page_type column column_kind applies_to "
    "invalidated_sections invalidated_fields reviewed_fields revoked_fields"
)
_PAGE = {**dict.fromkeys(export_projection._PAGE), "facts": _FACTS, "seed": _SEED,
         "missingAssets": _fields("url reason datedReview"),
         "reviewBase": _fields("source_status transcription_status coverage_notes verified_at")}
_PAGE_LISTS = {"excludedMembers", "pageAssets", "relatedUrls", "dependencies", "conflicts", "withdrawn", "retiredFields"}
_PAGE_FLAGS = {"identityReview", "columnReader", "listingConflict", "reviewableManual"}


def _require(condition):
    if not condition:
        raise ValueError(_INVALID)


def _tree(value, schema):
    """Do not treat an arbitrary JSON object as a field value or attachment description."""
    if isinstance(value, list):
        for row in value:
            _tree(row, schema)
    elif isinstance(value, dict):
        if schema is _URL_MAP:
            for url, label in value.items():
                _require(url.startswith("https://") and isinstance(label, str))
        else:
            _require(isinstance(schema, dict) and value.keys() <= schema.keys())
            for name, entry in value.items():
                _tree(entry, schema[name])


def _page_fields(source):
    for name, value in source.items():
        if name in ("reviewedFacts", "understanding", "summaryDisposition"):
            continue
        if name in _PAGE_LISTS:
            _require(isinstance(value, list) and all(isinstance(s, str) for s in value))
        elif name in _PAGE_FLAGS:
            _require(type(value) is bool)
        elif name == "missing":
            _require(type(value) is int and value >= 0)
        elif name in ("seed", "missingAssets"):
            _require(isinstance(value, list) and all(isinstance(row, dict) for row in value))
            if name == "missingAssets":
                _require(all(isinstance(s, str) for gap in value for s in gap.values()))
            _tree(value, _PAGE[name])
        elif isinstance(_PAGE[name], dict):
            _require(isinstance(value, dict))
            _tree(value, _PAGE[name])
        else:
            _require(isinstance(value, str))


def _cell(part, index, cell):
    """Check both cell representations produced by the workbook reader."""
    _require(isinstance(cell, dict) and cell["text"] == part["candidates"][index]
             and type(cell["row"]) is int and cell["row"] == part["rows"][index] > 0
             and type(cell["fieldIndex"]) is int and cell["fieldIndex"] >= 0
             and all(isinstance(cell[key], str) for key in ("text", "field", "locator", "scope", "condition"))
             and re.search(r"![A-Z]{1,3}" + str(cell["row"]) + "$", cell["locator"]))
    if "url" in part:
        _require(not {"held", "placeholder", "value"}.intersection(cell))
        joined = (cell["locator"], cell["scope"], cell["condition"], cell["field"])
        _require(cell["text"] == " · ".join(filter(None, joined)))
    else:
        from vastarmorai_mcp_materials.knowledge_products import Field

        field = Field.read(cell["text"])
        _require(field and type(cell["held"]) is bool and type(cell["placeholder"]) is bool
                 and field.sku == cell["scope"] and field.condition == cell["condition"]
                 and field.value == cell["value"] and field.label + "：" + field.value == cell["field"])


def _fragment(part, original):
    _require(evidence.valid_inputs(part))
    _require(all(knowledge_metrics.valid_record(row) for row in part.get("records", ())))
    for field in (*export_projection._PART, "observationModel"):
        if field in part and field not in ("channels", "records", "unreviewedText"):
            _require(not isinstance(part[field], (list, dict)))
    for i, cell in enumerate(part.get("worksheet", ())):
        if cell is not None:
            _cell(part, i, cell)
    for field in ("inputDigest", "pixelDigest"):
        if field in part:
            _require(_DIGEST.fullmatch(part[field]))
    if "position" in part:
        _require(type(part["position"]) is int and part["position"] >= 0)
    if "imageAttempts" in part:
        _require(type(part["imageAttempts"]) is int and 0 <= part["imageAttempts"] <= evidence.MAX_ATTEMPTS)
    if "textOutcome" in part or "textAttempts" in part:
        _require(part["textOutcome"] in ("empty", "missing") and type(part["textAttempts"]) is int
                 and 1 <= part["textAttempts"] <= evidence.MAX_ATTEMPTS)
    for kind in ("fact", "record", "observation"):
        accepted = evidence.approved(part, original, kind)
        for proof in accepted.values():
            _require(re.fullmatch("[a-z0-9_-]{0,32}", proof["effort"]))
            for key in ("evidenceDigest", "execution", "blindInput", "recordsDigest"):
                if key in proof:
                    _require(_DIGEST.fullmatch(proof[key]))
    for key in ("frameBlocked", "visual", "chart"):
        if key in part:
            _require(type(part[key]) is bool)
    if "safety" in part:
        _require(part["safety"] in ("blocked", "unknown", "allowed"))


def _manual(item):
    for key in ("processor", "executionProcessor", "state", "model"):
        if key in item:
            _require(isinstance(item[key], str))
    if "hasVisual" in item:
        _require(type(item["hasVisual"]) is bool)
    if "state" in item:
        _require(item["state"] in ("pending", "skipped", "partial", "ready"))
    labels = {part["location"] for part in item["fragments"]} | set(item.get("skipped", ()))
    for field in ("textOnly", "imageAttempts"):
        for label, count in item.get(field, {}).items():
            _require(label in labels and type(count) is int
                     and int(field == "textOnly") <= count <= evidence.MAX_ATTEMPTS)
    for part in item["fragments"]:
        _require(not {"url", "sha256", "name", *export_projection._ATTEMPTS}.intersection(part))
        _fragment(part, item.get("skipLayout"))


def _official(raw, source):
    metadata, _ = official_copies.page(raw)
    _tree(metadata, _HEADER)
    _page_fields(source)
    if "reviewed_fields" in metadata:
        _require(metadata.get("page_type") == "product_detail")
    if marker := source.get("summaryDisposition"):
        if "skipOrigin" in marker:
            _require(marker["skipOrigin"] == official_wait.layout_key(marker["binding"]))
        for hold in marker.get("_holds", ()):
            _require(hold["location"] and hold["name"] and hold["url"] and _DIGEST.fullmatch(hold["sha256"]))
    for row in source.get("reviewedFacts", ()):
        _require(row["status"] == "approved" and row["method"] in ("understanding", "xlsx", "vision"))
        _require(all(not isinstance(v, (dict, list)) for k, v in row.items() if k != "proof"))
        _require(all(type(row[k]) is int and row[k] >= 0 for k in ("index", "row", "fieldIndex") if k in row))
        if row["method"] == "understanding":
            _require(row.get("proof") and evidence.supported(row["proof"]))
            _require(all(type(row["proof"][k]) is int for k in ("index", "row", "evidence") if k in row["proof"]))
            _require(type(row["proof"].get("withheld", False)) is bool)
            if row.get("automatic") is True:
                _require("manual" not in row and "manual" not in row["proof"])
            else:
                _require("automatic" not in row and row.get("manual") == row["proof"].get("manual") == "approved")
        else:
            _require("proof" not in row and not row.get("automatic"))
    if item := source.get("understanding"):
        for key in ("processor", "executionProcessor"):
            if key in item:
                _require(isinstance(item[key], str))
        if "skipOrigin" in item:
            _require(_DIGEST.fullmatch(item["skipOrigin"]))
        for gap in item.get("skipped", ()):
            from .official_understanding import _valid_gap

            _require(_valid_gap(gap))
        for part in item["fragments"]:
            _fragment(part, item["binding"])
    _require(official_copies._public_text(raw, source, source.get("reviewedFacts", [])) == raw)


def validate(db: sqlite3.Connection) -> None:
    """A portable edition must be a fixed point, even after an attacker recomputes its seals.

    Check one document at a time, including inactive editions. Compare the serialized
    form, not decoded objects. Equality in Python conflates booleans with integers
    and normal JSON decoding silently drops duplicate keys.
    """
    try:
        for row in db.execute("SELECT * FROM documents"):
            _require(export_projection.document(db, row, {}) == tuple(row))
            source = json.loads(row[3])
            if row[5] == "Knowledge":
                _manual(source["knowledge"])
            else:
                _official(row[2], source)
        knowledge_transfer.validate(db)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError, RecursionError) as error:
        raise ValueError(_INVALID) from error
