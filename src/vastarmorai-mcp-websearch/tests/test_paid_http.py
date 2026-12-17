import json
from datetime import UTC, datetime
from urllib.parse import parse_qs, urlsplit

import httpcore
import pytest

from vastarmorai_mcp_websearch import engines, network, paid
from vastarmorai_mcp_websearch.search import SearchEngine, _retry_after, normalize_search
from vastarmorai_mcp_websearch.serp import Candidate


@pytest.mark.parametrize("provider,endpoint,params,fields", [
    ("brave", "https://api.search.brave.com/res/v1/web/search",
     {"q": ["驱动 (site:example.org)"], "count": ["1"], "search_lang": ["zh-hans"], "freshness": ["pw"],
      "result_filter": ["web"], "text_decorations": ["false"]},
     {"description": "reference", "page_age": "2026-10-06"}),
    ("tavily", "https://api.tavily.com/search",
     {"query": "驱动", "max_results": 1, "language": "zh-cn", "include_domains": ["example.org"],
      "time_range": "week", "include_answer": False, "include_images": False, "include_raw_content": False,
      "include_published_date": True},
     {"content": "reference", "published_date": "2026-10-06", "raw_content": "not a snippet"}),
    ("exa", "https://api.exa.ai/search",
     {"query": "驱动", "numResults": 1, "includeDomains": ["example.org"], "contents": {"highlights": True},
      "startPublishedDate": "2026-10-05T00:00:00Z"},
     {"highlights": ["", "reference", "other"], "publishedDate": "2026-10-06"}),
    ("perplexity", "https://api.perplexity.ai/search",
     {"query": "驱动", "max_results": 1, "search_domain_filter": ["example.org"],
      "search_language_filter": ["zh"], "search_recency_filter": "week"},
     {"snippet": "reference", "date": "2026-10-06"}),
    ("deepseek", "https://api.deepseek.com/v1/tools/search",
     {"query": "驱动 site:example.org lang:zh after:2026-10-05", "count": 1, "need_content": False},
     {"snippet": "reference", "summary": "other", "date": "2026-10-06"}),
], ids=["brave", "tavily", "exa", "perplexity", "deepseek"])
async def test_offline_paid_contract(monkeypatch, provider, endpoint, params, fields):
    item = {"url": "https://example.org/doc", "title": "Documentation", **fields}
    document = {"results": [item]}
    if provider == "brave":
        document = {"web": document}
    payload = json.dumps(document).encode()
    destinations = []

    class Backend(httpcore.AsyncNetworkBackend):
        async def connect_tcp(self, host, port, **kwargs):
            destinations.append((host, port))
            headers = f"HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\n\r\n".encode()
            return httpcore.AsyncMockStream([headers, payload])

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 10, 12, tzinfo=tz)

    async def inspect_request(url, *, headers, method="GET", body=None, **options):
        assert url.partition("?")[0] == endpoint and options["max_redirects"] == 0
        auth = {"brave": {"X-Subscription-Token": "offline-key"}, "exa": {"x-api-key": "offline-key"}}
        expected = {"Accept": "application/json", **auth.get(provider, {"Authorization": "Bearer offline-key"})}
        if provider == "brave":
            assert method == "GET" and body is None and parse_qs(urlsplit(url).query) == params
        else:
            expected["Content-Type"] = "application/json"
            assert method == "POST" and url == endpoint and json.loads(body) == params
        assert headers == expected
        return await network.fetch(url, headers=headers, method=method, body=body, **options)

    monkeypatch.setattr(paid, "datetime", Clock)
    monkeypatch.setattr(paid, "fetch", inspect_request)
    monkeypatch.setattr(network, "_PublicBackend", Backend)
    args = {"query": "驱动", "domains": ["example.org"], "limit": 1, "language": "zh-CN", "time_range": "week"}
    result = await SearchEngine(()).search(args, provider, "offline-key")
    assert destinations == [(urlsplit(endpoint).hostname, 443)]
    assert result["results"] == [{"url": item["url"], "title": item["title"], "snippet": "reference",
                                  "published_at": "2026-10-06T00:00:00Z", "sources": [provider]}]
    if provider == "exa":
        assert "language" in " ".join(result["warnings"]).lower()
    else:
        assert not result["warnings"]


@pytest.mark.parametrize("length", [128, 129, 2048, 2049, 10_000])
async def test_deepseek_single_request_and_summary_fallback(monkeypatch, length):
    requests = []

    async def fetch(url, *, body, **kwargs):
        requests.append(json.loads(body))
        item = {"url": "https://example.org", "title": "Docs", "snippet": "", "summary": "reference"}
        return network.Response(url, 200, {}, json.dumps({"results": [item]}).encode())

    monkeypatch.setattr(paid, "fetch", fetch)
    query = "🔍" * length
    result = await SearchEngine(()).search({"query": query, "limit": 1}, "deepseek", "offline-key")
    assert requests == [{"query": query, "count": 1, "need_content": False}]
    assert result["results"][0]["snippet"] == "reference" and not result["warnings"]


@pytest.mark.parametrize("provider,length,suffix,omitted", [
    ("brave", 600, "", ["domain"]),
    ("deepseek", 10_000, "", ["domain", "language", "time range"]),
    ("deepseek", 9992, " lang:zh", ["domain", "time range"]),
    ("deepseek", 9983, " site:example.org", ["language", "time range"]),
], ids=["brave-full", "deepseek-full", "language-fits", "site-fits"])
async def test_preserve_query_and_domain_filter_when_hints_do_not_fit(monkeypatch, provider, length, suffix, omitted):
    requests = []

    async def fetch(url, *, body=None, **kwargs):
        requests.append(parse_qs(urlsplit(url).query)["q"][0] if body is None else json.loads(body)["query"])
        data = {"results": [{"url": "https://notexample.org", "title": "Outside"},
                            {"url": "https://docs.example.org/doc", "title": "Inside"}]}
        return network.Response(url, 200, {}, json.dumps({"web": data} if provider == "brave" else data).encode())

    monkeypatch.setattr(paid, "fetch", fetch)
    args = {"query": "测" * length, "domains": ["example.org"], "language": "zh", "time_range": "day"}
    result = await SearchEngine(()).search(args, provider, "offline-key")
    assert requests == [args["query"] + suffix]
    assert [row["title"] for row in result["results"]] == ["Inside"]
    warnings = result["warnings"]
    assert len(warnings) == len(omitted)
    assert all(any(topic in warning.lower() for warning in warnings) for topic in omitted)
    assert all(value not in str(warnings) for value in ("example.org", "测", "offline-key"))


@pytest.mark.parametrize("provider", ["tavily", "exa", "perplexity", "deepseek"])
def test_unsupported_language_preference_is_reported(provider):
    warnings = []
    params = paid._parameters(provider, normalize_search({"query": "docs", "language": "eng"}), warnings)
    assert "language" in " ".join(warnings).lower()
    assert "eng" not in str(params)


@pytest.mark.parametrize(("status", "code", "retryable"), [
    (429, "rate_limited", True), (503, "rate_limited", True), (403, "provider_unavailable", False),
    (408, "timeout", True),
])
async def test_paid_errors_classified_before_reading_body(monkeypatch, status, code, retryable):
    class Backend(httpcore.AsyncNetworkBackend):
        async def connect_tcp(self, *args, **kwargs):
            head = (f"HTTP/1.1 {status} Refused\r\nRetry-After: 90\r\nContent-Encoding: br\r\n"
                    "Content-Length: 99999999\r\n\r\n")
            return httpcore.AsyncMockStream([head.encode()])

    monkeypatch.setattr(network, "_PublicBackend", Backend)
    args = normalize_search({"query": "reference"})
    with pytest.raises(network.WebError) as caught:
        await paid.search_paid("brave", args, "offline-fixture-key", [])
    assert (caught.value.code, caught.value.retryable) == (code, retryable)
    assert caught.value.retry_after == "90"


async def test_paid_malformed_records_differ_from_confirmed_empty(monkeypatch):
    records = [None, {"title": "missing URL"}]

    async def fetch(url, **kwargs):
        return network.Response(url, 200, {}, json.dumps({"results": records}).encode())

    monkeypatch.setattr(paid, "fetch", fetch)
    args = normalize_search({"query": "reference"})
    with pytest.raises(network.WebError) as caught:
        await paid.search_paid("tavily", args, "offline-fixture-key", [])
    assert caught.value.code == "provider_unavailable"
    records.clear()
    assert await paid.search_paid("tavily", args, "offline-fixture-key", []) == []


@pytest.mark.parametrize("field", ["url", "title", "snippet", "summary", "date"])
@pytest.mark.parametrize("invalid", ["\ud800", "\udfff"])
async def test_paid_drops_only_records_with_unpaired_surrogates(monkeypatch, field, invalid):
    record = {"url": "https://example.org/bad", "title": "Unreadable"}
    record[field] = record.get(field, "") + invalid
    records = [record]

    async def fetch(url, **kwargs):
        return network.Response(url, 200, {}, json.dumps({"results": records}).encode())

    monkeypatch.setattr(paid, "fetch", fetch)
    engine = SearchEngine(())
    args = {"query": "example"}
    with pytest.raises(network.WebError) as caught:
        await engine.search(args, "deepseek", "offline-fixture-key")
    assert caught.value.code == "provider_unavailable" and caught.value.retryable
    records.append({"url": "https://example.org/valid", "title": "有效结果 🔍"})
    reply = await engine.search(args, "deepseek", "offline-fixture-key")
    assert reply["status"] == "partial" and reply["provider"] == "deepseek"
    assert [row["title"] for row in reply["results"]] == ["有效结果 🔍"]
    json.dumps(reply, ensure_ascii=False).encode("utf-8")


@pytest.mark.parametrize("item", [
    {"url": "https://example.org/bad", "title": "Example", "highlights": ["\ud800"]},
    {"url": "", "title": "Example"},
    {"url": "not-a-url", "title": "Example"},
    {"url": "ftp://example.org", "title": "Example"},
    {"url": "https://bad..example.org", "title": "Example"},
    {"url": "https://example.org:99999", "title": "Example"},
    {"url": "https://example.org/bad"},
    {"url": "https://example.org/bad", "title": 17},
    {"url": "https://example.org/bad", "title": " \t\n"},
])
async def test_malformed_paid_records_allow_offline_fallback(monkeypatch, item):
    records = [item]

    async def fetch(url, **kwargs):
        return network.Response(url, 200, {}, json.dumps({"results": records}).encode())

    async def free(args):
        return [Candidate("https://example.org/valid", "Example", "Public text")], []

    monkeypatch.setattr(paid, "fetch", fetch)
    monkeypatch.setattr(engines, "ENGINE_CATALOG", {"fixture": {"scope": "general", "search": free}})
    engine = SearchEngine(("fixture",))
    result = await engine.search({"query": "example", "limit": 1}, "exa", "offline-key")
    assert result["provider"] == "fixture" and result["failures"][0]["code"] == "provider_unavailable"
    records.append({"url": "https://example.org/valid", "title": "Valid record"})
    result = await engine.search({"query": "example"}, "exa", "offline-key")
    assert result["provider"] == "exa" and result["status"] == "partial"
    assert [row["title"] for row in result["results"]] == ["Valid record"]


@pytest.mark.parametrize("args,records,status", [
    ({"query": "example"}, [], "ok"),
    ({"query": "example"}, [{"url": "http://127.0.0.1", "title": "Local page"}], "partial"),
    ({"query": "example"}, [{"url": "http://[::1]", "title": "Local page"}], "partial"),
    ({"query": "example", "domains": ["example.org"]}, [{"url": "https://example.net", "title": "Page"}], "partial"),
    ({"query": "RX 9070 XT"}, [{"url": "https://example.org", "title": "RX 7800 XT"}], "partial"),
])
async def test_empty_or_locally_filtered_paid_records_never_fall_back(monkeypatch, args, records, status):
    async def fetch(url, **kwargs):
        return network.Response(url, 200, {}, json.dumps({"results": records}).encode())

    async def free(args):
        pytest.fail("Local filtering cannot authorize onward disclosure")

    monkeypatch.setattr(paid, "fetch", fetch)
    monkeypatch.setattr(engines, "ENGINE_CATALOG", {"fixture": {"scope": "general", "search": free}})
    result = await SearchEngine(("fixture",)).search(args, "deepseek", "offline-key")
    assert result["status"] == status and result["provider"] == "deepseek" and not result["results"]


@pytest.mark.parametrize("invalid", [
    "NaN", "Infinity", "9" * 400, "18446744073709551616",
    "2099-01-01", "2030-W05-2", "Fri, 01 Jan 2099 00:00:00 +0800",
])
async def test_invalid_retry_after_does_not_disable_paid_provider(monkeypatch, invalid):
    from vastarmorai_mcp_websearch import search

    calls = []

    async def upstream(*args):
        calls.append(1)
        if len(calls) == 1:
            raise network.WebError("rate_limited", "Refused", True, retry_after=invalid)
        return []

    monkeypatch.setattr(search, "search_paid", upstream)
    engine = SearchEngine(())
    with pytest.raises(network.WebError) as error:
        await engine.search({"query": "first"}, "brave", "offline-fixture-key")
    assert error.value.code == "rate_limited"
    assert (await engine.search({"query": "second"}, "brave", "offline-fixture-key"))["status"] == "ok"
    assert len(calls) == 2


def test_retry_after_accepts_all_http_date_forms(monkeypatch):
    from vastarmorai_mcp_websearch import search

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2029, 12, 25, tzinfo=UTC)

    monkeypatch.setattr(search, "datetime", Clock)
    expected = _retry_after("Tue, 01 Jan 2030 01:02:03 GMT")
    assert expected == 7 * 86400 + 3723
    assert _retry_after("Tuesday, 01-Jan-30 01:02:03 GMT") == expected
    assert _retry_after("Tue Jan  1 01:02:03 2030") == expected
    assert _retry_after("Sunday, 31-Dec-79 00:00:00 GMT") == 0
