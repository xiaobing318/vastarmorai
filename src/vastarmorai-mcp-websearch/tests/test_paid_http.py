import json
from datetime import UTC, datetime
from urllib.parse import urlsplit

import httpcore
import pytest

from vastarmorai_mcp_websearch import network, paid
from vastarmorai_mcp_websearch.search import SearchEngine, _retry_after, normalize_search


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
    if code == "rate_limited":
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


@pytest.mark.parametrize("bad_date", ["2099-01-01", "2030-W05-2", "Fri, 01 Jan 2099 00:00:00 +0800"])
async def test_non_http_date_does_not_disable_paid_provider(monkeypatch, bad_date):
    from vastarmorai_mcp_websearch import search

    calls = []

    async def upstream(*args):
        calls.append(1)
        if len(calls) == 1:
            raise network.WebError("rate_limited", "Refused", True, retry_after=bad_date)
        return []

    monkeypatch.setattr(search, "search_paid", upstream)
    engine = SearchEngine()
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
