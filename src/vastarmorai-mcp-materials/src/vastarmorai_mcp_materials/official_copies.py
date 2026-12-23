"""Bind a derived interpretation only to its own public page and usable originals."""

from __future__ import annotations

from hashlib import sha256
import json
from urllib.parse import urlsplit

from .documents import _REVIEW_SECTION, _evidence_status, _parse_front_matter


def _official(url: str) -> bool:
    parts = urlsplit(url)
    return (parts.scheme in ("http", "https") and parts.hostname in {"www.vastarmor.com.cn", "www.vastarmor.com"}
            and parts.username is None and parts.password is None)


def eligible(url: str, source: dict) -> bool:
    return (source.get("sourceKind") != "manual" and not source.get("identityReview")
            and not source.get("wechatIdentity") and _official(url)
            and all(not source.get(k) or _official(source[k]) for k in ("url", "finalUrl")))


def page(raw: str) -> tuple[dict, str]:
    """Keep original business dates in the body, never append a previous model's reviewed output."""
    metadata, body = _parse_front_matter(raw.replace("\r\n", "\n"))
    return metadata, body.partition(_REVIEW_SECTION)[0].strip()


def available(source: dict, links: dict[str, str]) -> dict[str, str]:
    """Exclude decorative or unconfirmed files even when a historical BLOB still exists."""
    excluded = [*source.get("pageAssets", ()), *source.get("withdrawn", ())]
    excluded.extend(a["url"] for a in source.get("missingAssets", ()) if isinstance(a, dict) and "url" in a)
    blocked = {u.partition("#")[0] for u in excluded}
    return {url: digest for url, digest in links.items() if url.partition("#")[0] not in blocked}


def reviewable(meta: dict, source: dict, links: dict[str, str]) -> dict[str, str]:
    """Only the page's own archived files may be interpreted before a source-only page is approved."""
    kind = meta.get("page_type")
    if (not source.get("reviewableManual") or kind not in ("user_manual", "news_article")
            or not source.get("identityKey", "").startswith(kind + ":") or not source.get("fingerprint")
            or not eligible(meta.get("source_url", ""), source)
            or meta.get("source_status") != "changed_unverified"
            or meta.get("coverage_notes") != "原件尚未完成正文核验，仅提供来源。"):
        return {}
    return {url: digest for url, digest in available(source, links).items()
            if url in meta.get("asset_urls", ()) and url.startswith("https://") and _official(url)}


def binding(path: str, raw: str, source: dict, links: dict[str, str]) -> str:
    meta, body = page(raw)
    return _digest(path, meta, body, source, available(source, links))


def _digest(path: str, meta: dict, body: str, source: dict, links: dict[str, str]) -> str:
    # Reverification and manual approvals are not new primary evidence.
    scope = {k: meta.get(k) for k in ("source_url", "section", "title", "page_type", "column", "applies_to")}
    capture = {k: source.get(k) for k in ("url", "finalUrl", "identityKey", "fingerprint", "htmlSha256", "officialText")}
    value = [path, scope, body, capture, links]
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def current(path: str, raw: str, source: dict, links: dict[str, str], *, private: bool = False) -> dict:
    copy = source.get("understanding")
    if (not isinstance(copy, dict) or not isinstance(copy.get("processor"), str) or not copy["processor"]
            or copy.get("state") not in ("ready", "partial", "missing")
            or not isinstance(copy.get("overview"), str) or not isinstance(copy.get("fragments"), list)
            or not all(isinstance(f, dict) for f in copy["fragments"])):
        return {}
    meta, body = page(raw)
    if not eligible(meta.get("source_url", ""), source):
        return {}
    usable = available(source, links)
    if copy.get("binding") != _digest(path, meta, body, source, usable):
        return {}
    verified = _evidence_status(meta) == "verified"
    if not verified and (not private or not (usable := reviewable(meta, source, links))):
        return {}
    body_digest = sha256(body.encode()).hexdigest()
    for part in copy["fragments"]:
        if any(not isinstance(part.get(k), str) or not part[k].strip() for k in ("name", "location", "url", "sha256")):
            return {}
        if (verified and not part.get("visual") and part["name"] == "正文.md" and part["url"] == meta["source_url"]
                and part["sha256"] == body_digest):
            continue
        if usable.get(part["url"]) != part["sha256"]:
            return {}
    return copy
