"""Release-qualified anonymous search engines, in the measured default order."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import NotRequired, TypedDict

from .network import WebError
from .serp import Candidate


class EngineInfo(TypedDict):
    id: str
    label: str
    scope: str
    search: NotRequired[Callable[[dict], Awaitable[tuple[list[Candidate], list[str]]]]]


# Keep this list in qualification order. Explicit instance settings opt in by ID.
ENGINE_CATALOG: dict[str, EngineInfo] = {
    "bing-web": {"id": "bing-web", "label": "Bing Web", "scope": "general"},
    "naver": {"id": "naver", "label": "Naver", "scope": "general"},
}
DEFAULT_AUTO_ORDER: tuple[str, ...] = tuple(ENGINE_CATALOG)


def validate_auto_engine_order(value: object) -> None:
    if not isinstance(value, list) or not value:
        raise ValueError("autoEngineOrder must be a nonempty list of qualified engine IDs")
    if any(not isinstance(item, str) or item not in ENGINE_CATALOG for item in value):
        raise ValueError("autoEngineOrder contains an unknown or unqualified engine")
    if len(set(value)) != len(value):
        raise ValueError("autoEngineOrder contains duplicate engine IDs")
    if not any(ENGINE_CATALOG[item]["scope"] == "general" for item in value):
        raise ValueError("autoEngineOrder needs at least one general search engine")


def applies_to(engine_id: str, args: dict) -> bool:
    if ENGINE_CATALOG[engine_id]["scope"] == "general":
        return True
    return (args["language"].split("-")[0] in {"en", "all"}
            and any(domain in {"en.wikipedia.org", "wikipedia.org"} for domain in args["domains"]))


def rate_group(engine_id: str) -> str:
    if engine_id in {"bing-web", "bing-cn", "bing-intl"}:
        return "bing"
    return engine_id


async def search_variant(engine_id: str, args: dict) -> tuple[list[Candidate], list[str]]:
    adapter = ENGINE_CATALOG[engine_id].get("search")
    if adapter is None:
        raise WebError("provider_unavailable", "No search adapter is registered for this engine.")
    return await adapter(args)
