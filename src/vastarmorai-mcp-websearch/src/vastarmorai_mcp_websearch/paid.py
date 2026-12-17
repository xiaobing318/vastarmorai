"""Explicitly selected, authenticated search APIs. These endpoints never redirect."""
from __future__ import annotations

import calendar
import json
import re
from datetime import UTC, datetime, timedelta
from urllib.parse import urlencode

import idna

from .config import valid_provider_key
from .network import WebError, checked_url, fetch
from .serp import Candidate


_HTTP_ERRORS = frozenset(range(400, 600))
_SURROGATE = re.compile(r"[\ud800-\udfff]")
QUERY_LIMIT = 10_000
ENDPOINTS = {
    "brave": "https://api.search.brave.com/res/v1/web/search",
    "tavily": "https://api.tavily.com/search",
    "exa": "https://api.exa.ai/search",
    "perplexity": "https://api.perplexity.ai/search",
    "deepseek": "https://api.deepseek.com/v1/tools/search",
}


class AccountError(WebError):
    """Keep the v1 public error code while distinguishing account recovery delays."""

    def __init__(self, reason: str, message: str, retry_after: str):
        super().__init__("provider_unavailable", message, retry_after=retry_after)
        self.reason = reason


def validate_query_text(query: str) -> None:
    if not isinstance(query, str) or not query.strip() or _SURROGATE.search(query):
        raise WebError("invalid_argument", "Query must contain valid Unicode text.")
    if len(query) > QUERY_LIMIT:
        raise WebError("invalid_argument", f"Shorten the query to {QUERY_LIMIT} Unicode characters or fewer.")


def _fits_brave(query: str) -> bool:
    return len(query) <= 600 and len(query.split()) <= 75


def validate_query(provider: str, args: dict) -> None:
    """Check provider limits even when no credentials or no live primary are available."""
    query = args["query"]
    validate_query_text(query)
    if provider != "auto" and provider not in ENDPOINTS:
        raise WebError("invalid_argument", "Unknown search provider.")
    if provider == "brave" and not _fits_brave(query):
        raise WebError("invalid_argument", "Shorten the Brave query to at most 600 characters and 75 words.")
    if provider == "perplexity" and len(query.encode("utf-8")) > 8192:
        raise WebError("invalid_argument", "Shorten the Perplexity query to at most 8192 UTF-8 bytes.")


def query_with_domains(query: str, domains: list[str]) -> str:
    if not domains:
        return query
    sites = " OR ".join("site:" + domain for domain in domains)
    return f"{query} ({sites})"


def _start_time(interval: str) -> datetime:
    now = datetime.now(UTC)
    if interval in ("day", "week"):
        return now - timedelta(days=1 if interval == "day" else 7)
    if interval == "month":
        year, month = divmod(now.year * 12 + now.month - 2, 12)
        month += 1
    else:
        year, month = now.year - 1, now.month
    return now.replace(year=year, month=month, day=min(now.day, calendar.monthrange(year, month)[1]))


def _parameters(provider: str, args: dict, warnings: list[str]) -> dict:
    query, count, domains = args["query"], args["limit"], args["domains"]
    interval = args["time_range"]
    language = args["language"].lower() if args["language"] != "all" else ""
    lang = language.partition("-")[0]
    if provider == "brave":
        combined = query_with_domains(query, domains)
        if _fits_brave(combined):
            query = combined
        else:
            warnings.append("The domain filter was applied locally only to fit Brave's query limit.")
        params = {"q": query, "count": count, "result_filter": "web", "text_decorations": "false"}
        if lang:
            if lang == "zh":
                lang = "zh-hant" if language in {"zh-tw", "zh-hk", "zh-hant"} else "zh-hans"
            params["search_lang"] = lang
        if interval != "any":
            params["freshness"] = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}[interval]
        return params
    if language and (provider == "exa" or len(lang) != 2):
        warnings.append("The requested language preference was not sent to the search provider.")
    if provider == "tavily":
        params = {"query": query, "max_results": count, "include_answer": False, "include_images": False,
                  "include_raw_content": False, "include_published_date": True}
        if domains:
            params["include_domains"] = domains
        if interval != "any":
            params["time_range"] = interval
        if len(lang) == 2:
            params["language"] = language
        return params
    if provider == "exa":
        params = {"query": query, "numResults": count, "contents": {"highlights": True}}
        if domains:
            params["includeDomains"] = domains
        if interval != "any":
            params["startPublishedDate"] = _start_time(interval).isoformat(timespec="seconds").replace("+00:00", "Z")
        return params
    if provider == "perplexity":
        params = {"query": query, "max_results": count}
        if domains:
            params["search_domain_filter"] = domains
        if interval != "any":
            params["search_recency_filter"] = interval
        if len(lang) == 2:
            params["search_language_filter"] = [lang]
        return params
    hints = []
    if domains:
        hints.append(("domain filter", " OR ".join("site:" + domain for domain in domains)))
    if len(lang) == 2:
        hints.append(("language preference", "lang:" + lang))
    if interval != "any":
        hints.append(("time range", "after:" + _start_time(interval).date().isoformat()))
    for label, hint in hints:
        if len(query) + 1 + len(hint) <= QUERY_LIMIT:
            query += " " + hint
        else:
            warnings.append(f"The {label} was not sent to fit DeepSeek's query limit.")
    return {"query": query, "count": count, "need_content": False}


async def search_paid(provider: str, args: dict, key: str | None, warnings: list[str]) -> list[Candidate]:
    validate_query(provider, args)
    if provider == "auto":
        raise WebError("invalid_argument", "Select a commercial search provider.")
    if not valid_provider_key(key):
        raise WebError("provider_not_configured", "The selected provider needs a valid key.")
    headers = {"Accept": "application/json"}
    params = _parameters(provider, args, warnings)
    url = ENDPOINTS[provider]
    try:
        if provider == "brave":
            headers["X-Subscription-Token"] = key
            response = await fetch(url + "?" + urlencode(params), headers=headers, max_redirects=0,
                                   skip_body_statuses=_HTTP_ERRORS)
        else:
            if provider == "exa":
                headers["x-api-key"] = key
            else:
                headers["Authorization"] = "Bearer " + key
            headers["Content-Type"] = "application/json"
            response = await fetch(url, method="POST", body=json.dumps(params).encode(),
                                   headers=headers, max_redirects=0, skip_body_statuses=_HTTP_ERRORS)
    except WebError as exc:
        if exc.code in {"timeout", "cancelled", "busy", "invalid_argument", "destination_blocked"}:
            raise
        raise WebError("provider_unavailable", "The selected search provider could not be reached.",
                       exc.retryable) from None
    retry_after = response.headers.get("retry-after", "")
    if response.status == 429 or (response.status == 503 and retry_after):
        raise WebError("rate_limited", "The selected search provider has requested a pause.", True,
                       retry_after=retry_after)
    if response.status == 408:
        raise WebError("timeout", "The selected search provider timed out.", True, retry_after=retry_after)
    if response.status in (400, 413, 414, 422):
        raise WebError("invalid_argument", "The search provider rejected the parameters. Shorten the query or check the filters.")
    if response.status in (401, 403):
        raise AccountError("authentication_failed", "The selected search provider rejected its credentials.",
                           retry_after)
    if response.status == 402:
        raise AccountError("insufficient_balance", "The selected search provider requires payment.", retry_after)
    if response.status != 200:
        raise WebError("provider_unavailable", "The selected search provider failed.",
                       response.status >= 500, retry_after=retry_after)
    try:
        data = json.loads(response.body)
    except (ValueError, UnicodeError, RecursionError):
        raise WebError("provider_unavailable", "Search provider returned invalid JSON.", True) from None
    if provider == "brave" and isinstance(data, dict):
        if data.get("web") is None and data.get("type") == "search":
            return []
        data = data.get("web")
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise WebError("provider_unavailable", "Search provider returned an unexpected result format.", True)

    snippet_key, date_key = {
        "brave": ("description", "page_age"), "tavily": ("content", "published_date"),
        "exa": ("highlights", "publishedDate"), "perplexity": ("snippet", "date"),
        "deepseek": ("snippet", "date"),
    }[provider]
    rows = []
    for item in data["results"][:100]:
        if not isinstance(item, dict) or not isinstance(item.get("url"), str):
            continue
        snippet = item.get(snippet_key)
        if provider == "exa" and isinstance(snippet, list):
            snippet = next((s for s in snippet if isinstance(s, str) and s.strip()), "")
        if provider == "deepseek" and not snippet:
            snippet = item.get("summary")
        title, date = item.get("title"), item.get(date_key)
        if not isinstance(title, str) or not title.strip():
            continue
        # JSON combines valid pairs but also accepts isolated surrogates that cannot be sent as UTF-8.
        if any(isinstance(value, str) and _SURROGATE.search(value) for value in (item["url"], title, snippet, date)):
            continue
        # Only validate structure here. Public address, domain and relevance filters run during ranking.
        try:
            host = checked_url(item["url"]).host
            if ":" not in host:
                idna.encode(host.removesuffix("."), uts46=True, std3_rules=True)
        except (WebError, UnicodeError):
            continue
        rows.append(Candidate(item["url"], title,
                              snippet if isinstance(snippet, str) else "", date if isinstance(date, str) else ""))
    if data["results"] and not rows:
        raise WebError("provider_unavailable", "Search provider returned unrecognizable result records.", True)
    return rows
