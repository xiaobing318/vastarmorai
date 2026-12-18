"""Select and rank lexical matches while preserving explicit product constraints."""
from __future__ import annotations

import math
from pathlib import Path

from .documents import _evidence_status, _explicit_field_values, _is_catalog, _is_video_metadata
from .query import (
    _VIDEO_PAGE_QUERY, _catalog_subject, _prepare_query, _tutorial_scope, _tutorial_subject,
    _tutorial_vendor,
)
from .records import MaterialDocument, SearchHit, _ProductTarget, _Query
from .support import DOCK, FAULT_TERMS
from .terms import _CAPACITY_FIELD_LABELS, _COLOR_FIELD_LABELS


def tie_key(document: MaterialDocument) -> tuple[str, ...]:
    """Keep managed documents in the same order after a logical path change."""
    if document.managed:
        return document.title, document.source_url, document.body
    return document.title, document.relative_path


def _overview_order(item: MaterialDocument) -> tuple[bool, bool, tuple[str, ...]]:
    if item.managed:
        return item.metadata.get("page_type") != "catalog", not _is_catalog(item), tie_key(item)
    return (not (_is_catalog(item) and len(Path(item.relative_path).parts) == 2),
            not _is_catalog(item), (item.relative_path, item.title))


def _overview_branch(item: MaterialDocument) -> tuple[str, ...]:
    if item.managed:
        role = item.metadata.get("page_type", "")
        # Each series is a distinct catalog. Pair a topic's catalog with its
        # articles so a long list of drivers cannot crowd out other topics.
        if role in {"catalog", "product_series"}:
            return role, item.title
        return (role.removesuffix("_catalog").removesuffix("_entry").removesuffix("_article"),)
    parts = Path(item.relative_path).parts
    return parts[:3] if item.category == "Products" and len(parts) > 3 else parts[:2]


def _overview_hits(candidates: list[MaterialDocument]) -> list[SearchHit]:
    representatives: list[MaterialDocument] = []
    remainder: list[MaterialDocument] = []
    branches: set[tuple[str, ...]] = set()
    for document in sorted(candidates, key=_overview_order):
        branch = _overview_branch(document)
        if branch not in branches:
            representatives.append(document)
            branches.add(branch)
        else:
            remainder.append(document)
    return [SearchHit(document, 0.0) for document in [*representatives, *remainder]]


def _sort_hits(hits: list[SearchHit], *, releases: bool) -> None:
    hits.sort(key=lambda hit: (-hit.score, tie_key(hit.document)))
    if releases:
        hits.sort(key=lambda hit: hit.document.published_date or "", reverse=True)


def _candidate_skus(query: _Query, hits: list[SearchHit]) -> tuple[str, ...]:
    if query.skus or not (query.gpus or query.targets[0].variants):
        return ()
    skus = {
        sku.upper() for hit in hits
        if hit.document.metadata.get("page_type") in {"product_detail", "driver_entry"}
        and _evidence_status(hit.document.metadata) == "verified"
        for sku in hit.document.skus
    }
    return tuple(sorted(skus)) if len(skus) > 1 else ()


def _prioritise_power_differences(hits: list[SearchHit]) -> list[SearchHit]:
    """Expose distinct power and connector requirements before repeated variants."""
    seen = set()
    representatives = []
    remainder = []
    for hit in hits:
        fields = tuple(_explicit_field_values(hit.document.specification_fields, frozenset({"建议电源", "供电接口"})))
        if fields and fields not in seen and _evidence_status(hit.document.metadata) == "verified":
            seen.add(fields)
            representatives.append(hit)
        else:
            remainder.append(hit)
    return representatives + remainder


def _select_hits(
    hits: list[SearchHit], coverage: list[SearchHit], query: _Query, limit: int,
) -> list[SearchHit]:
    if not query.text:
        return hits[:limit]
    selected: list[SearchHit] = []
    seen_paths: set[str] = set()
    for hit in [*coverage, *hits]:
        if hit.document.relative_path in seen_paths:
            continue
        selected.append(hit)
        seen_paths.add(hit.document.relative_path)
        if len(selected) == limit:
            break
    return selected


def _matches_target(document: MaterialDocument, target: _ProductTarget) -> bool:
    if (target.skus and target.gpus or target.variants and (target.skus or target.gpus)) and _is_catalog(document):
        # A catalog lists independent identities. Their presence together does
        # not prove that a requested SKU belongs to the requested GPU family.
        return False
    if target.skus and not target.skus.intersection(document.skus):
        return False
    if target.gpus and not target.gpus.intersection(document.gpus):
        return False
    if document.category == "Products" or document.metadata.get("page_type") == "driver_entry":
        if not target.variants <= document.variants:
            return False
    if target.skus or target.gpus or document.category == "Products" or document.metadata.get("page_type") == "driver_entry":
        # For an exact SKU a stale modifier may only locate the source. It
        # must not select a card by that modifier in a broader model search.
        stale = document.metadata.get("invalidated_fields", ()) if target.skus else ()
        if target.capacities and not target.capacities.intersection(document.capacities):
            if not _CAPACITY_FIELD_LABELS.intersection(stale):
                return False
        if target.colors and not target.colors.intersection(document.colors):
            if not _COLOR_FIELD_LABELS.intersection(stale):
                return False
    return True


def _intent_matches(document: MaterialDocument, intent: str, *, catalog_requested: bool = False) -> bool:
    title = document.normalised_title
    page_type = document.metadata.get("page_type")
    legacy = document.legacy_sections
    is_manual = page_type == "user_manual" or "UserManual" in legacy
    if intent in FAULT_TERMS:
        return any(term in title for term in FAULT_TERMS[intent]) or (
            catalog_requested and _is_catalog(document)
            and (page_type == "technical_support_catalog" or "TechnicalSupport" in legacy)
            and any(term in document.normalised_body for term in FAULT_TERMS[intent])
        )
    if intent == "warranty":
        return page_type == "warranty_policy" or "WarrantyPolicy" in legacy or "质保" in title or "三包" in title
    if intent == "manual":
        return is_manual or "使用说明" in title
    if intent == "bracket_install":
        return "支架" in title and "安装" in title
    if intent == "uninstall":
        return "卸载" in title or is_manual
    if intent == "install":
        return "安装" in title or is_manual or "使用说明" in title
    return page_type in {"driver_entry", "driver_catalog"} or "DriverDownload" in legacy or "驱动" in title and "下载" in title


def _score(document: MaterialDocument, query: _Query | str) -> float:
    prepared = _prepare_query(query) if isinstance(query, str) else query
    query = prepared.text
    title = document.normalised_title
    body = document.normalised_body
    models = document.normalised_models
    specifications = document.normalised_specifications
    intents = prepared.intents if document.category == "ServiceSupport" else ()
    if document.category == "ServiceSupport" and (
        document.metadata.get("applies_to") == "graphics_cards" or document.metadata.get("page_type") == "warranty_policy"
    ) and any(DOCK.search(target.text) for target in prepared.targets):
        return 0.0
    if prepared.catalog_requested and not _is_catalog(document):
        return 0.0
    if document.category == "SocialMedia" and not prepared.catalog_requested and _VIDEO_PAGE_QUERY.search(query):
        if document.video_details is None and document.metadata.get("page_type") != "product_video_entry":
            return 0.0
    catalog_subject = _catalog_subject(query) if prepared.catalog_requested else ""
    catalog_title_match = bool(
        catalog_subject and len(catalog_subject) >= 2
        and (catalog_subject in title or title in catalog_subject)
    )
    if document.category == "ServiceSupport" and not prepared.catalog_requested:
        if prepared.video_requested and "视频" not in title and not _is_video_metadata(document.metadata):
            return 0.0
        subject, vendor = _tutorial_scope(prepared)
        if subject and _tutorial_subject(title) != subject:
            return 0.0
        if vendor and _tutorial_vendor(title) != vendor:
            return 0.0
    matching_intents = tuple(intent for intent in intents if _intent_matches(document, intent, catalog_requested=prepared.catalog_requested))
    if intents and not matching_intents:
        return 0.0
    # General manuals/policies/troubleshooting articles apply across models.
    # Product-specific sources still have to match the requested identity.
    generic_support = bool(matching_intents) and "driver" not in matching_intents and not document.skus and not document.gpus
    matched_targets = [target for target in prepared.targets if _matches_target(document, target)]
    if not matched_targets and not generic_support:
        return 0.0
    identity_match = any(target.skus or target.gpus for target in matched_targets)
    score = 0.0
    if catalog_title_match:
        score += 900.0 if catalog_subject == title else 600.0
    if query == title:
        score += 900.0
    elif len(title) >= 6 and title in query:
        score += 700.0
    elif query in title:
        score += 60.0
    if query in document.searchable:
        score += 35.0
    if query in body:
        score += 20.0
    for model in models:
        if query == model:
            score += 220.0
        elif len(model) >= 3 and model in query:
            score += 140.0
        elif len(query) >= 3 and query in model:
            score += 100.0
    if query in specifications:
        score += 35.0

    if identity_match:
        score += 180.0 if prepared.skus else 90.0
    if matching_intents:
        score += 300.0 * len(matching_intents)
        if not _is_catalog(document) and document.metadata.get("transcription_status") in {"verified", "not_required"}:
            score += 90.0
        is_manual = document.metadata.get("page_type") == "user_manual" or "UserManual" in document.legacy_sections
        if is_manual and any(intent in matching_intents for intent in ("install", "uninstall", "manual")):
            score += 120.0
    if _is_catalog(document) and not prepared.catalog_requested:
        score -= 70.0
    tokens = prepared.tokens
    if not tokens:
        return score
    matched = 0
    for token in tokens:
        title_count = title.count(token)
        body_count = body.count(token)
        model_count = sum(model.count(token) for model in models)
        specification_count = specifications.count(token)
        if title_count or body_count:
            matched += 1
            score += min(title_count, 3) * 8.0
            score += min(model_count, 2) * 24.0
            score += min(specification_count, 3) * 5.5
            score += min(body_count, 8) * 1.5
    coverage = matched / len(tokens)
    if len(tokens) <= 12:
        minimum_coverage = 0.35
        minimum_matches = 1
    else:
        minimum_coverage = max(0.10, 3 / len(tokens))
        minimum_matches = 3
    if not (identity_match or matching_intents or catalog_title_match) and (matched < minimum_matches or coverage < minimum_coverage):
        return 0.0
    score += 25.0 * coverage
    return score + math.log1p(len(body)) * 0.01
