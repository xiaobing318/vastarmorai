"""分别统计本轮主站采集与已发布资料，避免将下载数当成可引用数。"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import PurePosixPath
import sqlite3
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from vastarmorai_mcp_materials.materials import CATEGORY_DIRECTORIES

from .adapters import products
from .history import resource_url

if TYPE_CHECKING:
    from .engine import _Round

CONFLICT = ("(coalesce(json_extract(source,'$.listingConflict'),0)=1 "
            "OR coalesce(json_array_length(source,'$.conflicts'),json_array_length(source,'$.facts.conflicts'),0)>0)")
WARNING = "coalesce(json_extract(source,'$.warning'),'')"
_SEPARATE = {"column_section", "column_url", "sitemap_only", "published_label", "conflicts", "gallery_images", "description_images", "manual_images", "pages", "directory"}


def _values(value: object, name: str = "") -> int:
    """按记录统计结构化字段的非空值，规格标签、图片和冲突说明不算作字段值。"""
    if isinstance(value, dict):
        return sum(_values(item, key) for key, item in value.items() if key not in _SEPARATE)
    if isinstance(value, (tuple, list)):
        if name in {"overview", "specifications"}:
            return sum(_values(item[1] if isinstance(item, (list, tuple)) and len(item) == 2 else item)
                       for item in value)
        return sum(_values(item) for item in value)
    return int(value is not None and value != "")


def _section(url: str) -> str | None:
    """尚未解析的已知入口仍应计入所属栏目。未知模板另外报告。"""
    path = urlsplit(url).path.strip("/").partition("/")[0]
    base = path.split("_")[0]
    if path in products.SERIES or base == "vga":
        return "Products"
    if base in {"download", "list", "Manual", "policy", "wallpaper"}:
        return "ServiceSupport"
    if base in {"", "news"}:
        return "SocialMedia"
    if base == "network":
        return "SalesNetwork"
    if base in {"about", "brand", "privacyclause", "useclause"}:
        return "AboutVASTARMOR"
    return None


def _assets(originals: dict[str, str], galleries: set[str]) -> dict:
    images = sheets = 0
    for url, mime in originals.items():
        if mime.startswith("image/"):
            images += 1
        elif url.partition("?")[0].lower().endswith(".xlsx"):
            sheets += 1
    return {"assets": len(originals), "images": images, "spreadsheets": sheets,
            "galleryImages": len(originals.keys() & galleries)}


def round_summary(crawl: _Round) -> dict[str, dict]:
    """按栏目去重页面和业务原件，在不同栏目出现的同一原件保留各自归属。"""
    found = defaultdict(set)
    parsed = defaultdict(set)
    resources = defaultdict(set)
    galleries = defaultdict(set)
    fields = defaultdict(Counter)
    counts = Counter()
    partial = Counter()
    conflicts = defaultdict(set)
    restricted = defaultdict(set)
    sections = {}
    for key, record in crawl.records.items():
        path = crawl.destinations[key]
        section = sections[path] = record.facts.get("column_section") or PurePosixPath(path).parts[0]
        counts[section] += 1
        if crawl.provenance[path].get("warning"):
            partial[section] += 1
        parsed[section].add(record.source_url)
        resources[section].update(resource_url(url) for url in record.asset_urls)
        galleries[section].update(resource_url(url) for url in record.facts.get("gallery_images", ()))
        for name, value in record.facts.items():
            if name not in _SEPARATE:
                fields[section][name] += _values(value, name)
        if record.page_type in {"product_series", "news_catalog", "wallpaper_catalog"} or key in {
            "catalog:products", "catalog:graphics_cards"
        }:
            found[section].update(set(record.related_urls) & crawl.discovery.urls)
    for url in crawl.discovery.urls:
        route = crawl.discovery.columns.routes.get(url)
        if section := (route[1] if route else _section(url)):
            found[section].add(url)
    for change in crawl.changes:
        if change.get("scope") == "external":
            continue
        path = change["path"]
        section = sections.get(path) or path.partition("/")[0]
        if change["kind"] == "conflict":
            conflicts[section].add(path)
        if change["kind"] == "restricted":
            restricted[section].add(path)

    result = {}
    for key in CATEGORY_DIRECTORIES:
        available = {url: crawl.downloaded[url].get("mime", "") for url in resources[key] if url in crawl.downloaded}
        result[key] = {
            "discovered": len(found[key] | parsed[key]), "pages": len(parsed[key]), "parsed": counts[key],
            "fields": fields[key].total(), "fieldCounts": dict(fields[key]),
            "expectedAssets": len(resources[key]), **_assets(available, galleries[key]),
            "conflicts": len(conflicts[key]), "restricted": len(restricted[key]), "partial": partial[key],
        }
    return result


def published(db: sqlite3.Connection, version: int, eligibility: dict[str, str]) -> dict:
    """Count archived pages and business attachments by ownership, without reading any BLOBs."""
    empty = dict(documents=0, verified=0, citable=0, restricted=0, unavailable=0, metadataOnly=0,
                 conflicts=0, fields=0, partial=0)
    result = {s: empty.copy() for s in CATEGORY_DIRECTORIES}
    pages = defaultdict(set)
    galleries = defaultdict(set)
    originals = defaultdict(dict)
    excluded = {}
    dates = []
    rows = db.execute(
        f"SELECT section,path,url,status,{CONFLICT},{WARNING},json_extract(source,'$.facts','$.pageAssets','$.withdrawn'),"
        "digest,coalesce(json_extract(source,'$.verifiedDate'),verified) FROM documents "
        "LEFT JOIN source_pages USING(version,path) WHERE version=?", (version,),
    )
    for section, path, url, status, conflict, warning, references, archived, verified in rows:
        if section == "Knowledge" and section not in result:
            result[section] = empty.copy()
        item = result[section]
        item["documents"] += 1
        item["verified"] += status == "body_verified"
        item["unavailable"] += status == "unavailable"
        item["citable"] += eligibility[path] == "verified"
        item["restricted"] += eligibility[path] == "restricted"
        item["metadataOnly"] += eligibility[path] == "metadata_only"
        item["conflicts"] += conflict
        item["partial"] += bool(warning)
        if eligibility[path] == "verified" and isinstance(verified, str):
            try:
                dates.append(date.fromisoformat(verified).isoformat())
            except ValueError:
                pass  # 旧库可能使用 unknown，不能将迁入日期写作核验日期。
        facts, decorative, withdrawn = json.loads(references)
        item["fields"] += _values(facts)
        galleries[section].update(resource_url(u) for u in (facts or {}).get("gallery_images", ()))
        excluded[path] = set(decorative or ()) | set(withdrawn or ())
        if archived:
            pages[section].add(url)
    for section, path, url, mime in db.execute(
        "SELECT section,path,links.url,json_extract(metadata,'$.mime') FROM links JOIN assets USING(version,url) "
        "JOIN documents USING(version,path) WHERE version=?", (version,),
    ):
        if resource_url(url) not in excluded[path]:
            originals[section][resource_url(url)] = mime or ""
    for section, item in result.items():
        item.update(pages=len(pages[section]), **_assets(originals[section], galleries[section]))
    return {"coverage": result, "earliestVerifiedAt": min(dates, default=None),
            "latestVerifiedAt": max(dates, default=None)}
