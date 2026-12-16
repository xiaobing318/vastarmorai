import json
from datetime import UTC, datetime
from urllib.parse import urlsplit

import httpcore
import pytest

from vastarmorai_mcp_websearch import engines, network, paid
from vastarmorai_mcp_websearch.search import SearchEngine, _retry_after, normalize_search
from vastarmorai_mcp_websearch.serp import Candidate


@pytest.mark.parametrize("provider", list(paid.ENDPOINTS))
async def test_offline_paid_contract(monkeypatch, provider):
    snippets = {"brave": ("description", "reference"), "tavily": ("content", "reference"),
                "exa": ("highlights", ["reference"]), "perplexity": ("snippet", "reference"),
                "deepseek": ("summary", "reference")}
    field, value = snippets[provider]
    item = {"url": "https://example.org/doc", "title": "Documentation", field: value}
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

    monkeypatch.setattr(network, "_PublicBackend", Backend)
    args = normalize_search({"query": "reference", "domains": ["example.org"], "limit": 1})
    rows = await paid.search_paid(provider, args, "offline-fixture-key", [])
    assert destinations == [(urlsplit(paid.ENDPOINTS[provider]).hostname, 443)]
    assert [(row.url, row.title, row.snippet) for row in rows] == [
        ("https://example.org/doc", "Documentation", "reference")
    ]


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
