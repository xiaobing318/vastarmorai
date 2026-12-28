"""Materials search entry points shared by the MCP server and the service manager."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from . import official_metrics, preview_candidates
from .config import MaterialSettings
from .directory import DirectoryIndex, _material_diagnostic
from .documents import (
    _evidence_status, _extract_explicit_fields, _finalise_content_views, _inherit_driver_attributes,
    _in_category, _is_catalog, parse_document,
)
from .evidence import invalidated_product_fields
from .passages import _truncate
from .query import (
    MAX_QUERY_CHARACTERS, MAX_QUERY_SEGMENTS, MAX_QUERY_TOKENS, _catalog_subject, _missing_model,
    _contact_scopes, _prepare_query, _release_request, _target_query, _tutorial_scope,
)
from .ranking import (
    _candidate_skus, _event_query, _overview_hits, _primary_sources, _prioritise_power_differences, _matches_target, _score, _sort_hits,
    _policy_candidates, _topic_candidates, _wallpaper_hits,
)
from .records import (
    CATEGORY_DIRECTORIES, MaterialDiagnostic, MaterialDocument, SearchHit, _Evidence, _MaterialSnapshot,
    _Query,
)
from .results import _CATEGORY_TOOLS, build_response
from .support import (
    DOCK, ROLLBACK_OUTCOME, driver_systems, hotline_topics, needs_driver_symptom, official_hotline,
)
from .terms import _identities, _normalise, _search_text
from .wechat import album_navigation, album_request, latest_album, latest_request


def _rank_hits(candidates: list[MaterialDocument], query: _Query, *, releases: bool) -> list[SearchHit]:
    policy = (candidates and candidates[0].category == "ServiceSupport"
              and query.intents in (("consultation_hours",), ("warranty",)))
    if official_hotline(query.text) and not policy:
        # A restricted footer still needs to provide the source-only reply.
        hits = [SearchHit(doc, 1.0) for doc in candidates
                if doc.category == "SocialMedia" and doc.metadata.get("page_type") == "official_channels"
                and doc.source_url.rstrip("/") in {"https://www.vastarmor.com.cn", "https://www.vastarmor.com"}]
    elif candidates and candidates[0].category == "SocialMedia" and (topics := album_request(query.text)):
        menu = album_navigation(candidates, topics)
        hits = [SearchHit(menu, 1.0)] if menu else []
    elif releases:
        # A general release request need not contain terms from each headline.
        target = query.targets[0]
        hits = [
            SearchHit(doc, _score(doc, query)) for doc in candidates
            if doc.metadata.get("page_type") == "news_article"
            and target.variants <= doc.variants and _matches_target(doc, target)
        ]
    else:
        hits = [SearchHit(document, score) for document in _topic_candidates(candidates, query)
                if (score := _score(document, query)) > 0]
    _sort_hits(hits, releases=releases)
    return hits


class MaterialIndex(DirectoryIndex):
    """Search an immutable directory or managed database snapshot."""

    def search(
        self, category: str, query: str = "", limit: int | None = None, *,
        report: Callable[[tuple[int, tuple[MaterialDiagnostic, ...]]], object] | None = None,
    ) -> dict[str, Any]:
        if category not in CATEGORY_DIRECTORIES:
            raise ValueError(f"Unsupported category: {category}")
        prepared = _prepare_query(query, products=category == "Products")
        requested_limit = self.settings.default_limit if limit is None else limit
        if isinstance(requested_limit, bool) or not isinstance(requested_limit, int):
            raise ValueError("limit must be an integer")
        if not 1 <= requested_limit <= self.settings.max_limit:
            raise ValueError(f"limit must be between 1 and {self.settings.max_limit}")

        for _ in range(2):
            snapshot = self._current_snapshot()
            evidence = []
            preview_candidates.scores().clear()
            response = self._search_snapshot(snapshot, category, query, prepared, requested_limit, evidence)
            if self._still_current(snapshot):
                if report is not None:
                    report((len(snapshot.documents), snapshot.diagnostics))
                if preview_candidates.enabled() and snapshot.official_sources:
                    try:
                        from .official_previews import collect

                        collect(snapshot, response, evidence, prepared)
                    except Exception:
                        # Optional private metadata must not change the verified tool answer.
                        pass
                return response
        raise RuntimeError("资料正在更新，请稍后重新检索")

    def _still_current(self, snapshot: _MaterialSnapshot) -> bool:
        # A directory search keeps its immutable view until the next query.
        return True

    def _rank_single(
        self, snapshot: _MaterialSnapshot, candidates: list[MaterialDocument], scope: _Query,
    ) -> list[SearchHit]:
        return _rank_hits(candidates, scope, releases=False)

    def _search_snapshot(
        self, snapshot: _MaterialSnapshot, category: str, query: str, prepared: _Query, requested_limit: int,
        evidence: list[_Evidence],
    ) -> dict[str, Any]:
        normalised_query = prepared.text
        candidates = [
            document if document.category == category else replace(document, category=category)
            for document in snapshot.documents if _in_category(document, category)
        ]
        hits: list[SearchHit]
        needs_model = False
        if category in {"ServiceSupport", "SocialMedia"}:
            # A phone clause can be the only place naming the dock or store.
            candidates = _policy_candidates(candidates, normalised_query)
        phone, remainder = hotline_topics(prepared.text)
        split_album = category == "SocialMedia" and phone and latest_request(remainder or normalised_query)
        if category == "SocialMedia" and not phone and (topics := latest_request(normalised_query)):
            hits, answer = latest_album(snapshot, candidates, topics, prepared)
            response = build_response(
                snapshot, self.settings, category, query, prepared, requested_limit, hits, [],
                overview=False, needs_model=False, needs_symptom=False, release_request=False,
            )
            if answer:
                response.pop("recoveryHints", None)
                response.update(responseMode="source_unverified", safeAnswer=answer,
                                answerGuidance="只原样输出 safeAnswer，不根据检索顺序推断最新文章或正文。")
            else:
                response["answerGuidance"] = (
                    "已按专辑完整目录核对最晚发布日期，首条为对应文章。正文核验日期仅使用该文章的 verifiedAt。"
                    + response["answerGuidance"]
                )
            return response
        release_request = not phone and not _event_query(prepared) and _release_request(prepared)
        releases = category == "SocialMedia" and release_request
        if releases:
            # A complete headline names the article before its models are split into separate searches.
            exact = [doc for doc in candidates if doc.metadata.get("page_type") == "news_article"
                     and doc.normalised_title == normalised_query]
            if exact:
                candidates = exact
        general_catalog = (
            prepared.catalog_requested and not (prepared.skus or prepared.gpus or prepared.intents)
            and _catalog_subject(prepared.text) in {
                "", "资料", "支持资料", "全部资料", "所有资料", "产品", "产品资料",
                "服务支持", "服务支持资料", "社交媒体", "社交媒体资料", "销售网络", "销售网络资料", "品牌资料",
            }
        )
        # An overview lists catalog order, which is not query relevance.
        overview = not normalised_query or general_catalog
        # Search calls are stateless. A change in symptoms after a rollback
        # cannot identify the earlier symptom or the relevant fault article.
        needs_symptom = category == "ServiceSupport" and (
            not prepared.intents and bool(ROLLBACK_OUTCOME.search(normalised_query))
            or prepared.intents == ("driver",) and needs_driver_symptom(normalised_query)
        )
        if needs_symptom:
            hits = []
        elif not overview:
            # Split a phone question from a different business topic before
            # assigning product, support or dealer constraints to that topic.
            scoped = _prepare_query(remainder, products=category == "Products") if phone and remainder else prepared
            scopes = (
                scoped.support_scopes if category == "ServiceSupport" and scoped.support_scopes
                else tuple(_target_query(scoped, target) for target in scoped.targets) if len(scoped.targets) > 1
                else (scoped,)
            )
            if category == "ServiceSupport":
                scopes, unsupported = _contact_scopes(normalised_query, scopes, phone, remainder)
                evidence.extend(_Evidence(scope, None) for scope in unsupported)
            if split_album:
                # Relevance-ranked articles cannot establish publication order.
                scopes = (_prepare_query(phone),)
            elif category == "SocialMedia" and phone and remainder:
                additional = scopes if re.search(r"新闻|视频|评测|新品|社群", remainder) else ()
                scopes = (_prepare_query(phone), *additional)
            merged: dict[str, SearchHit] = {}
            for scope in scopes:
                missing = _missing_model(category, scope)
                if missing:
                    needs_model = True
                    group = []
                elif (category == "ServiceSupport" and not (scope.intents or scope.skus or scope.gpus)
                      and re.search(r"壁纸|wallpapers?", scope.text)):
                    group = _wallpaper_hits(candidates, scope)
                elif len(scopes) == 1 and not releases:
                    group = self._rank_single(snapshot, candidates, scope)
                else:
                    group = _rank_hits(candidates, scope, releases=releases or (
                        bool(phone) and category == "SocialMedia" and _release_request(scope)
                    ))
                if snapshot.measurements and not (phone or releases or missing):
                    group = official_metrics.rank(snapshot, candidates, scope, prepared, group)
                group = _primary_sources(category, scope, group)
                if len(prepared.targets) > 1 or (scope.gpus or scope.skus) and any(
                    hit.document.metadata.get("page_type") in {"product_detail", "driver_entry"} for hit in group
                ):
                    # Prefer explicit data sheets when the catalogue also matches.
                    group = [hit for hit in group if not _is_catalog(hit.document)] or group
                primary = group[0] if group else None
                if not group and scope.skus and not scope.catalog_requested:
                    # A withdrawn SKU cannot prove a colour or capacity. Keep its
                    # restriction even when a qualifier filters out the old hit.
                    check_product = (category == "ServiceSupport" and scope.intents == ("driver",)
                                     and (scope.colors or scope.capacities or scope.targets[0].variants))
                    primary = next((SearchHit(doc, 0.0) for doc in snapshot.documents
                                    if doc.relative_path in snapshot.restricted_paths
                                    and not _is_catalog(doc) and scope.skus & doc.skus
                                    and (_in_category(doc, category) or check_product
                                         and doc.metadata.get("page_type") == "product_detail")), None)
                if category == "ServiceSupport" and scope.intents == ("driver",) and (scope.skus or scope.gpus) and not scope.catalog_requested:
                    primary = next((hit for hit in group if hit.document.metadata.get("page_type") == "driver_entry"), primary)
                evidence.append(_Evidence(scope, primary, _candidate_skus(scope, group)))
                for hit in group:
                    previous = merged.get(hit.document.relative_path)
                    if previous and previous.measurements and hit.measurements:
                        cells = {(m.locator, m.index): m for m in (*previous.measurements, *hit.measurements)}
                        merged[hit.document.relative_path] = SearchHit(
                            hit.document, max(previous.score, hit.score), tuple(cells.values()),
                        )
                    elif previous is None or hit.score > previous.score:
                        merged[hit.document.relative_path] = hit
            hits = list(merged.values())
            if len(scopes) > 1:
                _sort_hits(hits, releases=releases)
            if category == "Products" and re.search(r"电源|供电|功率", normalised_query):
                hits = _prioritise_power_differences(hits)
        else:
            hits = _overview_hits([document for document in candidates if not general_catalog or _is_catalog(document)])

        response = build_response(
            snapshot, self.settings, category, query, prepared, requested_limit, hits, evidence,
            overview=overview, needs_model=needs_model, needs_symptom=needs_symptom,
            release_request=release_request,
        )
        if split_album:
            step = "本次只核对官网热线。请去掉热线问题，保留专辑和日期条件，单独调用 get_social_media_info 核对最新条目。"
            response["nextStep"] = response.get("nextStep", "") + step
            response["answerGuidance"] = step + response["answerGuidance"]
            if response.get("safeAnswer"):
                response["safeAnswer"] += "请单独查询专辑的最新条目。"
        return response
