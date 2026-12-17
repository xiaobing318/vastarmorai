"""Normalize queries and run the user's selected web search source."""
from __future__ import annotations

import asyncio
import ipaddress
import math
import re
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from enum import IntEnum
from itertools import pairwise
from urllib.parse import quote, urlencode, urlsplit, urlunsplit

import idna

from . import engines
from .config import valid_provider_key
from .network import WebError, checked_public_url, checked_url, fetch
from .paid import AccountError, query_with_domains, search_paid, validate_query, validate_query_text
from .serp import Candidate, parse_results


_URLS = {"html": "https://html.duckduckgo.com/html/", "lite": "https://lite.duckduckgo.com/lite/"}
_INTERVAL = 2.5
_DEADLINE = 15.0
_PRIMARY_BUDGET = 9.0
_FINISH_RESERVE = 0.1
_MODEL_NUMBER = r"\d{3,4}(?:[\s_-]*(?:xtx|xt|gre|ti(?:[\s_-]*super)?|super))?"
_MODEL = re.compile(rf"(?<![a-z0-9])(?:(?:amd(?:\s+radeon)?|radeon)\s+(?=rx)"
                    rf"|(?:nvidia(?:\s+geforce)?|geforce)\s+(?=rtx|gtx))?"
                    rf"(?P<family>rx|rtx|gtx)[\s_-]*(?P<id>{_MODEL_NUMBER})(?![a-z0-9])", re.I)
_STAGE_LABEL = r"(?:release\s+candidate|alpha|beta|rc)"
_PRERELEASE = re.compile(rf"[\s_.-]?({_STAGE_LABEL}|a|b)[\s_.-]?(\d+)$", re.I)
_VERSION_NUMBER = rf"\d+(?:\.\d+){{1,3}}(?:[\s_.-]?(?:[ab]\d+|{_STAGE_LABEL}[\s_.-]?\d+))?"
_VERSION_END = r"(?![a-z0-9]|\.\d)"
_VERSION_MARKER = r"(?:v(?:ersions?)?|版本|版)[\s:：_-]*"
_VERSION = re.compile(
    r"(?<![a-z0-9])(?P<family>[a-z][a-z0-9+#.]{1,31})"
    rf"(?:\s*(?P<direction>\bfrom\b|\bto\b|从|由)\s*(?:{_VERSION_MARKER})?"
    rf"|[\s/_-]+(?:{_VERSION_MARKER})?|(?:版本|版)[\s:：_-]*)"
    rf"(?P<id>{_VERSION_NUMBER}){_VERSION_END}", re.I,
)
_ALTERNATIVE_JOIN = r"(?:[,，]\s*)?(?:(?<![a-z0-9])or(?![a-z0-9])|或者|或)"
_COMPARISON = rf"(?:\b(?:vs\.?|versus|and)\s+|{_ALTERNATIVE_JOIN}|/|、|与|和|对比)"
_COMPARISON_WORD = re.compile(r"(?<![a-z0-9])(?:vs|versus|compare|compared|comparing|comparisons?)(?![a-z0-9])"
                              r"|对比|比较|相比|差异|区别", re.I)
_EITHER_OR = re.compile(rf"\s*{_ALTERNATIVE_JOIN}\s*", re.I)
_TRANSITION = rf"(?:{_COMPARISON}|\b(?:to|from|through)\s+|(?:升级|降级|迁移)?[到至]|--?>|[→↔←~～–—])"
_NEXT_VERSION = re.compile(rf"\s*{_TRANSITION}\s*(?P<target>(?:{_VERSION_MARKER})?(?P<id>{_VERSION_NUMBER})){_VERSION_END}", re.I)
_PREVIOUS_VERSION = re.compile(rf"(?<![a-z0-9.])v?(?P<id>{_VERSION_NUMBER})\s*{_TRANSITION}\s*$", re.I)
_NEXT_MODEL = re.compile(rf"\s*{_COMPARISON}\s*(?P<id>{_MODEL_NUMBER})(?![a-z0-9.])", re.I)
_NON_PRODUCTS = {"from", "to", "vs", "versus", "and", "or", "through", "between", "version", "versions"}
_SKU = re.compile(r"(?<![a-z0-9])(?P<family>ah)-(?P<id>[a-z0-9]{6,32})(?![a-z0-9])", re.I)
_GPU_FAMILIES = {"rx": "rx", "rtx": "rtx", "gtx": "gtx"}
_RUNTIME_FAMILIES = {
    "python": "python", "cpython": "python", "node.js": "node.js", "nodejs": "node.js", "node": "node.js",
    "deno": "deno", "bun": "bun", "ruby": "ruby", "php": "php",
}
_COMPARABLE = {"model": _GPU_FAMILIES, "version": _RUNTIME_FAMILIES}
_SEARCH_MODES = {
    "bing-web": ("bing",), "naver": ("naver",),
    "duckduckgo": ("html", "lite"), "bing-cn": ("bing-cn",), "bing-intl": ("bing-intl",),
}
_DDG_REGIONS = frozenset("""
ar-es au-en at-de be-fr be-nl br-pt bg-bg ca-en ca-fr ct-ca cl-es cn-zh co-es hr-hr cz-cs dk-da ee-et
fi-fi fr-fr de-de gr-el hk-tzh hu-hu is-is id-en in-en ie-en il-en it-it jp-jp kr-kr lv-lv lt-lt
my-en mx-es nl-nl nz-en no-no pk-en pe-es ph-en pl-pl pt-pt ro-ro ru-ru sa-ar sg-en sk-sk sl-sl za-en
es-es se-sv ch-de ch-fr tw-tzh th-th tr-tr ua-uk uk-en us-en us-es vn-vi
""".split())


def normalize_search(arguments: dict) -> dict:
    """Complete schema-validated arguments before choosing a cache key or issuing a query."""
    validate_query_text(arguments["query"])
    query = " ".join(arguments["query"].split())
    try:
        domains = {idna.encode(value.removesuffix("."), uts46=True, std3_rules=True).decode("ascii")
                   for value in arguments.get("domains", [])}
    except idna.IDNAError:
        raise WebError("invalid_argument", "Invalid domain filter.") from None
    return {"query": query, "limit": arguments.get("limit", 10), "domains": sorted(domains),
            "language": arguments.get("language", "all").lower(), "time_range": arguments.get("time_range", "any")}


def _date(value: str) -> str | None:
    if not value or len(value) > 64:
        return None
    try:
        try:
            date = datetime.fromisoformat(value)
        except ValueError:
            date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            date = date.replace(tzinfo=UTC)
        return date.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    except (ValueError, TypeError, OverflowError):
        return None


def _result_url(value: str):
    if not value or len(value) > 4096 or "\\" in value or any(ord(c) < 32 or ord(c) == 127 for c in value):
        return None
    try:
        url = urlsplit(value)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None:
            return None
        if ":" in url.hostname:
            host = ipaddress.IPv6Address(url.hostname).compressed
            authority = f"[{host}]"
        else:
            host = idna.encode(url.hostname.removesuffix("."), uts46=True, std3_rules=True).decode("ascii")
            authority = host
        if url.port is not None and url.port != {"http": 80, "https": 443}[url.scheme]:
            authority += f":{url.port}"
        path = quote(url.path, safe="/:@!$&'()*+,;=%-._~")
        query = quote(url.query, safe="/?:@!$&'()*+,;=%-._~")
    except (UnicodeError, ValueError):
        return None
    link = urlunsplit((url.scheme, authority, path, query, ""))
    if len(link) > 4096:
        return None
    try:
        checked_public_url(link)
    except WebError:
        return None
    parts = []
    for part in query.split("&"):
        name = part.partition("=")[0].lower()
        if part and not name.startswith("utm_") and name not in {"gclid", "fbclid"}:
            parts.append(part)
    return host, link, (authority.removeprefix("www."), path.rstrip("/"), "&".join(parts))


def _identifier(kind: str, value: str) -> str:
    value = value.lower()
    if kind == "model":
        return re.sub(r"[\s_-]", "", value)
    if kind == "version" and (tag := _PRERELEASE.search(value)):
        stage = {"alpha": "a", "beta": "b", "release candidate": "rc"}.get(" ".join(tag[1].split()), tag[1])
        return value[:tag.start()] + "-" + stage + tag[2]
    return value


@dataclass(slots=True)
class _AnchorSpan:
    key: tuple[str, str]
    value: str
    start: int
    end: int


def _anchor_spans(text: str):
    owned_versions = set()
    for kind, pattern in (("model", _MODEL), ("version", _VERSION), ("sku", _SKU)):
        for match in pattern.finditer(text):
            family = match["family"].lower().rstrip(".")
            if kind == "sku" and (match["id"].isalpha() or match["id"].isdecimal()):
                continue
            if kind == "version":
                if family in _NON_PRODUCTS or (match["direction"] and family not in _RUNTIME_FAMILIES):
                    continue
                family = _RUNTIME_FAMILIES.get(family, family)
            key = (kind, family)
            yield _AnchorSpan(key, _identifier(kind, match["id"]), match.start(), match.end())
            if kind == "sku":
                continue
            if kind == "version":
                # "from 3.13 to Python 3.14" may name the product on the right. A
                # version already assigned to another product keeps its owner.
                previous = _PREVIOUS_VERSION.search(text, max(0, match.start() - 100), match.start())
                if previous is not None and previous.start("id") not in owned_versions:
                    yield _AnchorSpan(key, _identifier(kind, previous["id"]), previous.start("id"), previous.end("id"))
                    owned_versions.add(previous.start("id"))
                owned_versions.add(match.start("id"))
            # In "Python 3.13 to 3.14" and "RX 7800 XT / 9070 XT" the bare
            # right-hand identifier immediately follows a comparison/range connector.
            continuation = _NEXT_VERSION if kind == "version" else _NEXT_MODEL
            end = match.end()
            while following := continuation.match(text, end):
                value = _identifier(kind, following["id"])
                if kind == "model" and (
                    (family == "rx" and value.endswith(("ti", "super")))
                    or (family != "rx" and value.endswith(("xt", "xtx", "gre")))
                ):
                    break
                start = following.start("target") if kind == "version" else following.start("id")
                yield _AnchorSpan(key, value, start, following.end("id"))
                if kind == "version":
                    owned_versions.add(following.start("id"))
                end = following.end()


def _anchors(text: str, positions: list[_AnchorSpan] | None = None) -> dict[tuple[str, str], set[str]]:
    anchors: dict[tuple[str, str], set[str]] = {}
    for item in _anchor_spans(text):
        anchors.setdefault(item.key, set()).add(item.value)
        if positions is not None:
            positions.append(item)
    return anchors


def _names_product(text: str, aliases: dict[str, str], products: set[str]) -> bool:
    return any(name in products and re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", text, re.I)
               for alias, name in aliases.items())


def _version_prefixes(version: str) -> set[str]:
    """Strict series prefixes of a normalized version, starting with major.minor."""
    parts = version.split(".")
    return {".".join(parts[:end]) for end in range(2, len(parts))}


def _version_targets(actual: str) -> set[str]:
    """Queries satisfied by this version, independent of how many were requested."""
    base, _, stage = actual.partition("-")
    if stage:
        # A prerelease matches its exact tag and major.minor series, never a final patch.
        return {actual, ".".join(base.split(".")[:2])}
    return {actual} | _version_prefixes(actual)


def _alternative_query(query: str, expected: dict, positions: list[_AnchorSpan]) -> bool:
    """The connector must sit directly between the same two targets used for filtering."""
    if sum(map(len, expected.values())) != 2 or _COMPARISON_WORD.search(query):
        return False
    for left, right in pairwise(sorted(positions, key=lambda item: item.start)):
        if left.key[0] == right.key[0] and (left.key != right.key or left.value != right.value):
            if _EITHER_OR.fullmatch(query[left.end:right.start]):
                return True
    return False


def _anchor_match(expected: dict, prefixes: dict, title: str, snippet: str,
                  comparison: bool, alternatives: bool) -> tuple[bool, bool]:
    """Check each named product independently. Absent targets can still provide context."""
    headline, summary = _anchors(title), _anchors(snippet)
    complete = True
    conflict = False
    for key, wanted in expected.items():
        primary = headline.get(key, set())
        seen = primary | summary.get(key, set())
        if not seen:
            complete = False
            continue
        if key[0] == "version":
            hits = wanted.intersection(target for actual in seen for target in _version_targets(actual))
        else:
            hits = wanted & seen
        if hits:
            if alternatives:
                return True, False
            complete = complete and hits == wanted
            if comparison and hits != wanted and len(primary) >= 2 and _COMPARISON_WORD.search(title):
                # A headline comparing A with C cannot stand in for A versus B.
                extra = primary - wanted
                if key[0] == "version":
                    extra = {v for v in extra if v not in prefixes[key] and wanted.isdisjoint(_version_targets(v))}
                if extra:
                    return False, True
            continue
        if key[0] == "version" and not seen.isdisjoint(prefixes[key]):
            complete = False
            continue
        if not alternatives:
            return False, True
        # Check the remaining optional product before discarding this row.
        conflict = True
    if conflict:
        return False, True
    for kind, aliases in _COMPARABLE.items():
        families = set(aliases.values())
        products = {name for group, name in expected if group == kind and name in families}
        peers = {name for group, name in headline.keys() | summary.keys() if group == kind and name in families}
        if not products or not peers or not products.isdisjoint(peers):
            continue
        if _names_product(title + " " + snippet, aliases, products):
            continue
        # Another runtime mentioned solely as a summary dependency does not
        # make it the subject of a guide with an otherwise unversioned title.
        if any((kind, name) in headline for name in peers) or _names_product(title, aliases, peers):
            return False, True
    return complete, False


class _Priority(IntEnum):
    COMPLETE = 0
    SNIPPET = 1
    CONTEXT = 2
    CONFLICTING_TITLE = 3


def _ranked(candidates: list[Candidate], provider: str, args: dict) -> tuple[list[dict], bool, bool]:
    by_url = {}
    positions = []
    expected = _anchors(args["query"], positions)
    prefixes = {key: {prefix for value in values for prefix in _version_prefixes(value)}
                for key, values in expected.items() if key[0] == "version"}
    multiple = any(sum(len(ids) for (kind, _), ids in expected.items() if kind == category) > 1
                   for category in ("model", "version"))
    alternatives = multiple and _alternative_query(args["query"], expected, positions)
    comparison = multiple and not alternatives
    single = bool(expected) and not multiple and len(expected.get(("sku", "ah"), ())) <= 1
    limit = args["limit"]
    complete = 0
    for rank, candidate in enumerate(candidates[:100]):
        title, snippet = candidate.title[:512], candidate.snippet[:2048]
        if not title.strip() or title.count("\ufffd") * 4 > len(title):
            continue
        parsed = _result_url(candidate.url)
        if not parsed:
            continue
        host, link, identity = parsed
        if args["domains"] and not any(
            host == domain or host.endswith("." + domain) for domain in args["domains"]
        ):
            continue
        earlier = by_url.get(identity)
        if earlier is not None and (not (single or comparison) or earlier[0] == _Priority.COMPLETE):
            continue
        matched = False
        if expected:
            matched, conflicts = _anchor_match(expected, prefixes, title, snippet, comparison, alternatives)
            if conflicts:
                continue
        priority = _Priority.COMPLETE if matched else _Priority.CONTEXT
        if single and snippet:
            title_match, title_conflict = _anchor_match(expected, prefixes, title, "", False, False)
            if title_conflict:
                priority = _Priority.CONFLICTING_TITLE
            elif matched and not title_match:
                priority = _Priority.SNIPPET
        if earlier is not None and priority >= earlier[0]:
            continue
        # Only the original first unique window can qualify a single-target source.
        # Better display records must not change which other engines receive the query.
        if comparison or (earlier is None and len(by_url) < limit):
            complete += matched
        row = {"title": title, "snippet": snippet, "url": link, "sources": [provider], "published_at": _date(candidate.date)}
        by_url[identity] = (priority, rank, row)
        if not single and (complete if comparison else len(by_url)) >= limit:
            break
    selected = list(by_url.values())
    if single or comparison:
        selected = sorted(selected, key=lambda item: item[:2])[:limit]
        if comparison:
            # Preserve the upstream order after reserving slots for complete comparisons.
            selected.sort(key=lambda item: item[1])
    return [row for _, _, row in selected], bool(complete), comparison


def _results(candidates: list[Candidate], provider: str, args: dict) -> list[dict]:
    return _ranked(candidates, provider, args)[0]


def _free_request(mode: str, args: dict) -> tuple[str, dict]:
    params = {"q": query_with_domains(args["query"], args["domains"])}
    if mode == "bing":
        if args["language"] != "all":
            params["setlang"] = args["language"]
        return "https://www.bing.com/search?" + urlencode(params), {"redirect_hosts": {"www.bing.com", "cn.bing.com"}}
    if mode == "naver":
        return "https://search.naver.com/search.naver?" + urlencode({"query": params["q"]}), {
            "headers": {"Accept": "text/html"}, "redirect_hosts": {"search.naver.com"},
        }
    language, _, region = args["language"].lower().partition("-")
    if language == "all":
        language = ""
    if language == "zh" and len(region) != 2:
        region = "tw" if region == "hant" else "cn"
    if len(region) != 2:
        region = ""
    locale = language + ("-" + region.upper() if region else "")
    headers = {"Accept": "text/html"}
    if locale:
        headers["Accept-Language"] = locale
    if mode in {"bing-cn", "bing-intl"}:
        params["ensearch"] = "0" if mode == "bing-cn" else "1"
        if language:
            params["setlang"] = language
        if region:
            params["mkt"] = locale
        return "https://cn.bing.com/search?" + urlencode(params), {
            "headers": headers, "redirect_hosts": {"www.bing.com", "cn.bing.com"},
        }
    ddg_language = {"ja": "jp", "ko": "kr", "nb": "no"}.get(language, language)
    if language == "zh" and region in {"tw", "hk"}:
        ddg_language = "tzh"
    ddg_region = ("uk" if region == "gb" else region) + "-" + ddg_language
    params["kl"] = ddg_region if ddg_region in _DDG_REGIONS else "wt-wt"
    if args["time_range"] != "any":
        params["df"] = args["time_range"][0]
    headers["Content-Type"] = "application/x-www-form-urlencoded"
    return _URLS[mode], {"method": "POST", "headers": headers, "body": urlencode(params).encode(),
                         "max_redirects": 0}


def _retry_after(value: str) -> float:
    value = value.strip()
    if value.isascii() and value.isdecimal():
        seconds = float(value)
        return seconds if math.isfinite(seconds) and seconds < 2**63 else 0.0
    # HTTP-date permits IMF-fixdate and the two obsolete HTTP forms.
    # The more permissive publication-date parser also accepts unrelated ISO dates.
    weekday = r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)"
    full_weekday = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
    month = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    clock = r"[0-9]{2}:[0-9]{2}:[0-9]{2}"
    if not re.fullmatch(rf"{weekday}, [0-9]{{2}} {month} [0-9]{{4}} {clock} GMT"
                        rf"|{full_weekday}, [0-9]{{2}}-{month}-[0-9]{{2}} {clock} GMT"
                        rf"|{weekday} {month} [ 0-9][0-9] {clock} [0-9]{{4}}", value):
        return 0.0
    try:
        date = parsedate_to_datetime(value).replace(tzinfo=UTC)
        now = datetime.now(UTC)
        if "-" in value:
            year = now.year // 100 * 100 + date.year % 100
            # RFC 850 dates resolve within a rolling 100-year window.
            distance = (year - now.year, date.month, date.day, date.hour, date.minute, date.second)
            boundary = (50, now.month, now.day, now.hour, now.minute, now.second)
            if distance > boundary:
                year -= 100
            elif distance <= (-50, *boundary[1:]):
                year += 100
            date = date.replace(year=year)
        return max(0.0, (date - now).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return 0.0


class _TransientError(WebError):
    """A live server error that can be retried within this source's time slot."""


class _Cooldown(WebError):
    """No new request was made during a previously observed refusal."""


class LocalSearchError(WebError):
    """No new upstream observation was made for this search."""


async def legacy_variant(mode: str, args: dict) -> tuple[list[Candidate], list[str]]:
    url, options = _free_request(mode, args)
    response = await fetch(url, skip_body_statuses={202, 403, 408, 429, *range(500, 600)}, **options)
    retry_after = response.headers.get("retry-after", "")
    if response.status in {202, 403, 429} or (response.status == 503 and retry_after):
        raise WebError("rate_limited", "Search source refused the request.", True, retry_after=retry_after)
    if response.status == 408:
        raise WebError("timeout", "Search source timed out.", True)
    if response.status >= 500:
        raise _TransientError("provider_unavailable", "Search source returned a server error.", True)
    if response.status != 200:
        raise WebError("provider_unavailable", "Search source returned an HTTP error.")
    try:
        candidates = await asyncio.to_thread(
            parse_results, mode, response.body, response.url, response.headers.get("content-type", ""),
        )
    except WebError as exc:
        if exc.code == "rate_limited":
            exc.retry_after = retry_after
        raise
    warnings = []
    if mode in {"bing", "bing-cn", "bing-intl"} and args["time_range"] != "any":
        warnings.append("Bing did not apply the requested time range.")
    if mode == "naver" and (args["language"] != "all" or args["time_range"] != "any"):
        warnings.append("Naver did not apply language or time range preferences.")
    return candidates, warnings


class _Pacer:
    """All modes of one upstream share their starts and observed refusal cooldown."""

    def __init__(self):
        self.lock = asyncio.Lock()
        self.starts: deque[float] = deque()
        self.resume = 0.0
        self.strikes = 0

    async def pace(self) -> None:
        now = time.monotonic()
        while self.starts and self.starts[0] + 60 <= now:
            self.starts.popleft()
        if self.resume > now:
            raise _Cooldown("rate_limited", "Search source is cooling down.", True)
        if len(self.starts) >= 8:
            raise WebError("busy", "The local search request window is full.", True)
        if self.starts:
            await asyncio.sleep(max(0, self.starts[-1] + _INTERVAL - now))
        self.starts.append(time.monotonic())

    def refuse(self, retry_after: str) -> None:
        self.strikes = min(self.strikes + 1, 5)
        self.resume = time.monotonic() + max(min(600, 60 << (self.strikes - 1)), _retry_after(retry_after))


@dataclass(slots=True)
class _Reply:
    provider: str
    rows: list[dict]
    warnings: list[str]

    @classmethod
    def assess(cls, provider: str, candidates: list[Candidate], args: dict, warnings: list[str]) -> tuple[_Reply, str]:
        rows, matched, comparison = _ranked(candidates, provider, args)
        reply = cls(provider, rows, warnings)
        if not candidates:
            return reply, "empty"
        if not rows:
            return reply, "low_quality"
        if comparison and not matched:
            return reply, "incomplete_comparison"
        if args["domains"] or matched or len(rows) >= min(3, args["limit"]):
            return reply, "available"
        return reply, "insufficient_results"

    def payload(self, status: str, failures: list[dict]) -> dict:
        return {
            "contract_version": 1, "status": status, "provider": self.provider, "results": self.rows,
            "warnings": self.warnings, "failures": failures, "corrections": [], "suggestions": [],
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        }


def _all_failed(failures: list[dict]) -> WebError:
    codes = {detail["code"] for detail in failures}
    contacted = any(detail.get("skipped") != "cooldown" and detail["code"] not in {"busy", "budget_exhausted"}
                    for detail in failures)
    error = WebError if contacted else LocalSearchError
    if len(codes) > 1:
        codes.discard("budget_exhausted")
    if codes == {"rate_limited"}:
        return error("rate_limited", "All applicable search sources are rate limited.", True)
    if codes in ({"timeout"}, {"budget_exhausted"}):
        return error("timeout", "All applicable search sources timed out.", True)
    if codes == {"busy"}:
        return error("busy", "All applicable search sources are busy locally.", True)
    return error("provider_unavailable", "No applicable search source returned a usable response.",
                 any(detail["retryable"] for detail in failures))


@dataclass(slots=True)
class _Primary:
    """One provider and credential generation. Only completed, ordered observations count."""

    issued: int = 0
    observed: int = 0
    last_checked: str | None = None
    reason: str | None = None
    code: str | None = None
    retryable: bool = False
    strikes: int = 0
    resume: float = 0.0
    probing: bool = False

    def observe(self, sequence: int, error: WebError | None) -> None:
        if sequence <= self.observed or (self.probing and sequence < self.issued):
            return
        self.observed = sequence
        self.last_checked = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
        if error is None:
            self.reason = self.code = None
            self.retryable = False
            self.strikes = 0
            self.resume = 0.0
            return

        # Only keep controlled codes and delays. Exceptions can reference request credentials.
        reason = error.reason if isinstance(error, AccountError) else error.code
        account = isinstance(error, AccountError)
        if account != (self.reason in {"authentication_failed", "insufficient_balance"}):
            self.strikes = 0
        self.reason, self.code, self.retryable = reason, error.code, error.retryable
        self.strikes = min(self.strikes + 1, 6)
        delay = _retry_after(error.retry_after)
        if account:
            delay = max(delay, min(300, 60 << (self.strikes - 1)))
        elif not delay and self.strikes >= 2:
            delay = min(60, 5 << (self.strikes - 2))
        # A failure from an overlapping request must not shorten an active Retry-After.
        now = time.monotonic()
        self.resume = max(self.resume if self.resume > now else 0.0, now + delay if delay else 0.0)

    def status(self) -> dict:
        remaining = max(0, math.ceil(self.resume - time.monotonic()))
        if self.probing:
            state = "probing"
        elif remaining:
            state = "cooling_down"
        elif self.resume:
            state = "probe_ready"
        elif self.reason:
            state = "unavailable"
        else:
            state = "available" if self.last_checked else "unknown"
        return {"state": state, "last_checked": self.last_checked, "last_error": self.reason,
                "retry_after_seconds": remaining, "probing": self.probing}


def _check_cancelled() -> None:
    # A provider may finish cleanup and return a value after catching cancellation.
    if asyncio.current_task().cancelling():
        raise asyncio.CancelledError


class SearchEngine:
    def __init__(self, auto_engine_order: tuple[str, ...] | None = None, *, fallback_to_free: bool = True):
        self.auto_engine_order = tuple(engines.DEFAULT_AUTO_ORDER if auto_engine_order is None else auto_engine_order)
        self._pacers = {engines.rate_group(name): _Pacer() for name in self.auto_engine_order}
        self.engine_states = {name: {"state": "unknown", "last_checked": None} for name in engines.ENGINE_CATALOG}
        self.fallback_to_free = fallback_to_free
        self._generation = 0
        self._primaries: dict[str, _Primary] = {}
        self._primary = _Primary()
        self.queued_requests = 0
        self.active_requests = 0
        self._closing: dict[asyncio.Task, asyncio.Task] = {}

    def closing_transport(self) -> asyncio.Task | None:
        """Keep the current search's capacity slot until its cancelled transport closes."""
        return self._closing.get(asyncio.current_task())

    async def _paid_request(self, provider: str, args: dict, key: str, warnings: list[str], stop: float):
        # Cancelling the network task can take longer than the remaining fallback budget.
        # Only this caller can commit a result or update the primary's recovery state.
        request = asyncio.create_task(search_paid(provider, args, key, warnings))
        try:
            async with asyncio.timeout_at(stop):
                return await asyncio.shield(request)
        finally:
            if not request.done():
                owner = asyncio.current_task()
                self._closing[owner] = request

                def closed(task):
                    if self._closing.get(owner) is task:
                        del self._closing[owner]
                    if not task.cancelled():
                        task.exception()

                request.add_done_callback(closed)
                request.cancel()

    def set_generation(self, generation: int) -> None:
        # In-flight requests retain only detached objects, never the newly selected key's state.
        if generation > self._generation:
            self._generation = generation
            self._primaries.clear()
            self._primary = _Primary()

    def primary_status(self) -> dict:
        return self._primary.status()

    def _checked(self, name: str, state: str) -> None:
        self.engine_states[name] = {
            "state": state,
            "last_checked": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        }

    async def _request(self, name: str, mode: str | None, args: dict, stop: float) -> tuple[list[Candidate], list[str]]:
        pacer = self._pacers[engines.rate_group(name)]
        for attempt in range(2):
            on_wire = False
            self.queued_requests += 1
            try:
                async with asyncio.timeout_at(stop), pacer.lock:
                    await pacer.pace()
                    self.queued_requests -= 1
                    self.active_requests += 1
                    on_wire = True
                    try:
                        if mode is None:
                            response = await engines.search_variant(name, args)
                        else:
                            response = await legacy_variant(mode, args)
                    except WebError as exc:
                        _check_cancelled()
                        if exc.code == "rate_limited":
                            pacer.refuse(exc.retry_after)
                        raise
                    _check_cancelled()
                    pacer.strikes = 0
                    return response
            except TimeoutError:
                _check_cancelled()
                if not on_wire:
                    raise WebError("busy", "The local search queue did not clear in time.", True) from None
                raise WebError("timeout", "The search source did not respond in time.", True) from None
            except WebError as exc:
                if attempt == 0 and (isinstance(exc, _TransientError) or exc.code == "timeout"):
                    if asyncio.get_running_loop().time() + _INTERVAL < stop:
                        continue
                raise
            finally:
                if on_wire:
                    self.active_requests -= 1
                else:
                    self.queued_requests -= 1
        raise AssertionError("search retry loop exhausted")

    def eligible_free_engines(self, args: dict, *, direct: bool) -> list[str]:
        order = []
        invalid = False
        for name in self.auto_engine_order:
            if not engines.applies_to(name, args):
                continue
            if name in _SEARCH_MODES and engines.ENGINE_CATALOG[name].get("search") is None:
                # GET query expansion can exceed the network URL limit before any I/O.
                try:
                    checked_url(_free_request(_SEARCH_MODES[name][0], args)[0])
                except WebError:
                    invalid = True
                    continue
            order.append(name)
        if direct and invalid and not order:
            raise WebError("invalid_argument", "Shorten the query or domain list to fit the 8192-character URL limit.")
        return order

    async def _auto(self, args: dict, stop: float, order: list[str]) -> dict:
        if not order:
            raise LocalSearchError(
                "provider_unavailable", "No qualified anonymous engine applies. Open a known public URL "
                "with web_open or select a configured API provider.",
            )
        failures: list[dict] = []
        best: _Reply | None = None
        loop = asyncio.get_running_loop()
        for index, name in enumerate(order):
            now = loop.time()
            if now >= stop:
                failures.append({"provider": name, "code": "budget_exhausted", "retryable": True})
                break
            source_stop = now + max(0.0, stop - now) / (len(order) - index)
            # A registered adapter owns the entire logical source, including formerly built-in IDs.
            registered = engines.ENGINE_CATALOG[name].get("search") is not None
            modes = (None,) if registered else _SEARCH_MODES.get(name, (None,))
            for position, mode in enumerate(modes):
                now = loop.time()
                attempt_stop = now + max(0.0, source_stop - now) / (len(modes) - position)
                detail = {"provider": name}
                if mode is not None and mode != name:
                    detail["mode"] = mode
                try:
                    candidates, warnings = await self._request(name, mode, args, attempt_stop)
                except WebError as exc:
                    if isinstance(exc, _Cooldown):
                        detail["skipped"] = "cooldown"
                    failures.append({**detail, "code": exc.code, "retryable": exc.retryable})
                    if exc.code != "busy" and not isinstance(exc, _Cooldown):
                        self._checked(name, exc.code)
                    if exc.code in {"rate_limited", "busy"}:
                        break
                    continue
                reply, outcome = _Reply.assess(name, candidates, args, warnings)
                if best is None or len(reply.rows) > len(best.rows):
                    best = reply
                self._checked(name, outcome)
                if outcome == "available":
                    return reply.payload("ok", failures)
                if outcome != "empty":
                    failures.append({**detail, "code": outcome, "retryable": True})
        if best is None:
            raise _all_failed(failures)
        return best.payload("partial" if failures else "ok", failures)

    async def _paid(self, args: dict, provider: str, key: str | None, primary: _Primary, stop: float) -> dict:
        if not valid_provider_key(key):
            primary.reason = "provider_not_configured"
            raise LocalSearchError("provider_not_configured", "The selected provider needs a valid key.")
        if primary.probing or primary.resume > time.monotonic():
            raise LocalSearchError(primary.code, "The selected provider is cooling down or being probed.",
                                   primary.retryable)
        # No await separates eligibility and ownership of the single recovery probe.
        probe = bool(primary.resume)
        primary.probing = probe
        primary.issued += 1
        sequence = primary.issued
        warnings: list[str] = []
        self.active_requests += 1
        try:
            if asyncio.get_running_loop().time() >= stop:
                raise TimeoutError
            candidates = await self._paid_request(provider, args, key, warnings, stop)
            _check_cancelled()
        except TimeoutError:
            _check_cancelled()
            failure = WebError("timeout", "Search deadline expired.", True)
            primary.observe(sequence, failure)
            raise failure from None
        except WebError as exc:
            _check_cancelled()
            if exc.code in {"provider_unavailable", "timeout", "rate_limited"}:
                primary.observe(sequence, exc)
            raise
        finally:
            if probe:
                primary.probing = False
            self.active_requests -= 1
        reply, outcome = _Reply.assess(provider, candidates, args, warnings)
        primary.observe(sequence, None)
        if outcome in {"available", "empty"}:
            return reply.payload("ok", [])
        return reply.payload("partial", [{"provider": provider, "code": outcome, "retryable": True}])

    async def search(self, arguments: dict, provider: str, key: str | None, *,
                     generation: int | None = None, started_at: float | None = None) -> dict:
        start = asyncio.get_running_loop().time() if started_at is None else started_at
        args = normalize_search(arguments)
        stop = start + _DEADLINE - _FINISH_RESERVE
        if provider == "auto":
            return await self._auto(args, stop, self.eligible_free_engines(args, direct=True))
        validate_query(provider, args)
        if generation is None:
            generation = self._generation
        if generation < self._generation:
            raise LocalSearchError("provider_unavailable", "The selected credential changed. Retry the search.", True)
        self.set_generation(generation)
        primary = self._primary = self._primaries.setdefault(provider, _Primary())
        fallback = self.eligible_free_engines(args, direct=False) if self.fallback_to_free else []
        try:
            return await self._paid(args, provider, key, primary,
                                    min(stop, start + _PRIMARY_BUDGET) if fallback else stop)
        except WebError as exc:
            if not fallback or exc.code not in {"provider_not_configured", "provider_unavailable",
                                                "timeout", "rate_limited"}:
                raise
            reason = exc.reason if isinstance(exc, AccountError) else exc.code
            detail = {"provider": provider, "code": exc.code, "retryable": exc.retryable}
            if isinstance(exc, LocalSearchError):
                if exc.code != "provider_not_configured":
                    reason = primary.reason
                detail["skipped"] = ("missing_key" if exc.code == "provider_not_configured"
                                     else "probing" if primary.probing else "cooldown")
            if reason != exc.code:
                detail["reason"] = reason

        try:
            result = await self._auto(args, stop, fallback)
        except WebError as exc:
            error = LocalSearchError if "skipped" in detail and isinstance(exc, LocalSearchError) else WebError
            failure = error("provider_unavailable", f"Selected provider failed ({reason}). "
                            f"Free search failed ({exc.code}).", detail["retryable"] or exc.retryable)
            failure.fallback_failed = True
            raise failure from None
        result["failures"].insert(0, detail)
        return result
