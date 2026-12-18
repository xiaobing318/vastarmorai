"""Materials search entry points shared by the MCP server and the service manager."""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from .config import MaterialSettings
from .directory import DirectoryIndex, _material_diagnostic
from .documents import (
    _evidence_status, _extract_explicit_fields, _finalise_content_views, _inherit_driver_attributes,
    _is_catalog, parse_document,
)
from .evidence import invalidated_product_fields
from .passages import _truncate
from .query import (
    MAX_QUERY_CHARACTERS, MAX_QUERY_SEGMENTS, MAX_QUERY_TOKENS, _catalog_subject, _missing_model,
    _prepare_query, _release_request, _target_query, _tutorial_scope,
)
from .ranking import (
    _candidate_skus, _overview_hits, _prioritise_power_differences, _matches_target, _score, _sort_hits,
)
from .records import (
    CATEGORY_DIRECTORIES, MaterialDiagnostic, MaterialDocument, SearchHit, _Evidence, _MaterialSnapshot,
    _Query,
)
from .results import _CATEGORY_TOOLS, build_response
from .support import DOCK, ROLLBACK_OUTCOME, driver_systems, needs_driver_symptom
from .terms import _identities, _normalise, _search_text


def _rank_hits(candidates: list[MaterialDocument], query: _Query, *, releases: bool) -> list[SearchHit]:
    if releases:
        # A general release request need not contain terms from each headline.
        target = query.targets[0]
        hits = [
            SearchHit(doc, _score(doc, query)) for doc in candidates
            if doc.metadata.get("page_type") == "news_article"
            and target.variants <= doc.variants and _matches_target(doc, target)
        ]
    else:
        hits = [SearchHit(document, score) for document in candidates if (score := _score(document, query)) > 0]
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
        prepared = _prepare_query(query)
        requested_limit = self.settings.default_limit if limit is None else limit
        if isinstance(requested_limit, bool) or not isinstance(requested_limit, int):
            raise ValueError("limit must be an integer")
        if not 1 <= requested_limit <= self.settings.max_limit:
            raise ValueError(f"limit must be between 1 and {self.settings.max_limit}")

        for _ in range(2):
            snapshot = self._current_snapshot()
            response = self._search_snapshot(snapshot, category, query, prepared, requested_limit)
            if self._still_current(snapshot):
                if report is not None:
                    report((len(snapshot.documents), snapshot.diagnostics))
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
    ) -> dict[str, Any]:
        normalised_query = prepared.text
        candidates = [document for document in snapshot.documents if document.category == category]
        hits: list[SearchHit]
        evidence: list[_Evidence] = []
        needs_model = False
        release_request = _release_request(prepared)
        releases = category == "SocialMedia" and release_request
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
            scopes = (
                prepared.support_scopes if category == "ServiceSupport" and prepared.support_scopes
                else tuple(_target_query(prepared, target) for target in prepared.targets) if len(prepared.targets) > 1
                else (prepared,)
            )
            merged: dict[str, SearchHit] = {}
            for scope in scopes:
                if _missing_model(category, scope):
                    needs_model = True
                    group = []
                elif len(scopes) == 1 and not releases:
                    group = self._rank_single(snapshot, candidates, scope)
                else:
                    group = _rank_hits(candidates, scope, releases=releases)
                if len(prepared.targets) > 1 or (scope.gpus or scope.skus) and any(
                    hit.document.metadata.get("page_type") in {"product_detail", "driver_entry"} for hit in group
                ):
                    # Prefer explicit data sheets when the catalogue also matches.
                    group = [hit for hit in group if not _is_catalog(hit.document)] or group
                primary = group[0] if group else None
                if category == "ServiceSupport" and scope.intents == ("driver",) and (scope.skus or scope.gpus) and not scope.catalog_requested:
                    primary = next((hit for hit in group if hit.document.metadata.get("page_type") == "driver_entry"), primary)
                evidence.append(_Evidence(scope, primary, _candidate_skus(scope, group)))
                for hit in group:
                    previous = merged.get(hit.document.relative_path)
                    if previous is None or hit.score > previous.score:
                        merged[hit.document.relative_path] = hit
            hits = list(merged.values())
            if len(scopes) > 1:
                _sort_hits(hits, releases=releases)
            if category == "Products" and re.search(r"电源|供电|功率", normalised_query):
                hits = _prioritise_power_differences(hits)
        else:
            hits = _overview_hits([document for document in candidates if not general_catalog or _is_catalog(document)])

        return build_response(
            snapshot, self.settings, category, query, prepared, requested_limit, hits, evidence,
            overview=overview, needs_model=needs_model, needs_symptom=needs_symptom,
            release_request=release_request,
        )
