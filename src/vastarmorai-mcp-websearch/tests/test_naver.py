from urllib.parse import parse_qs, urlsplit

import pytest

from vastarmorai_mcp_websearch import paid, search
from vastarmorai_mcp_websearch.network import Response, WebError
from vastarmorai_mcp_websearch.serp import Candidate, parse_results


_URL = "https://search.naver.com/search.naver"
_EMPTY = '<div id="notfound" class="api_noresult_wrap _slog_visible">검색결과가 없습니다.</div>'


def _card(url, title, snippet=""):
    return f"""
        <div class="fds-web-doc-root fds-web-normal-doc-root">
          <a data-heatmap-target=".link" href="{url}"><span>2026.10.19.</span></a>
          <a data-heatmap-target=".link" href="{url}">
            <span class="sds-comps-text sds-comps-text-type-headline1">{title}</span>
            <span>새 창 열림</span>
          </a>
          <a data-heatmap-target=".link" href="https://example.net/other">
            <span class="sds-comps-text-type-body1">Unrelated</span>
          </a>
          <a data-heatmap-target=".link" href="{url}">
            <span class="sds-comps-text-type-body1">{snippet}</span>
          </a>
        </div>"""


def test_naver_extracts_visible_organic_text_and_omits_internal_redirects():
    card = _card("https://example.org/stale", "stale")
    body = (f'<div hidden>{card}</div><div data-result="ad">{card}</div>'
            + card.replace("fds-web-normal-doc-root", "shopping")
            + _card("https://adcr.naver.com/redirect", "ad")
            + _card("https://shopping.naver.com/redirect", "shopping")
            + _card("https://example.org/guide", "<mark>长城</mark>脚下", "北京<span hidden>隐藏</span>延庆"))
    assert parse_results("naver", body.encode(), _URL) == [
        Candidate("https://example.org/guide", "长城脚下", "北京延庆"),
    ]


def test_naver_only_recognizes_its_visible_empty_marker():
    assert parse_results("naver", _EMPTY.encode(), _URL) == []
    for body in (f"<div hidden>{_EMPTY}</div>", '<div id="notfound"></div>', '<div id="no-results"></div>'):
        with pytest.raises(WebError) as error:
            parse_results("naver", body.encode(), _URL)
        assert error.value.code == "provider_unavailable"


@pytest.mark.parametrize("challenge", ['<form id="captcha"></form>', "<h1>Verify you are human</h1>"])
async def test_naver_challenge_precedes_results_and_starts_cooldown(monkeypatch, challenge):
    calls = []

    async def fetch(url, **options):
        calls.append(url)
        body = _EMPTY + _card("https://example.org/guide", "Guide") + challenge
        return Response(url, 200, {}, body.encode())

    monkeypatch.setattr(search, "fetch", fetch)
    engine = search.SearchEngine(("naver",))
    for query in ("guide", "another guide"):
        with pytest.raises(WebError) as error:
            await engine.search({"query": query}, "auto", None)
        assert error.value.code == "rate_limited"
    assert len(calls) == 1


async def test_naver_fallback_filters_wrong_models_and_domains_and_sends_no_credentials(monkeypatch):
    async def payment_required(url, **options):
        return Response(url, 402, {}, b"")

    async def fetch(url, **options):
        endpoint = urlsplit(url)
        assert url.partition("?")[0] == _URL
        assert parse_qs(endpoint.query) == {"query": ["RX 9070 XT (site:amd.com)"]}
        assert options["headers"] == {"Accept": "text/html"} and not options.get("body")
        assert options["redirect_hosts"] == {"search.naver.com"}
        body = (_card("https://notamd.com/product", "RX 9070 XT")
                + _card("https://amd.com/wrong", "RX 7800 XT")
                + _card("https://www.amd.com/product", "Radeon™ <mark>RX 9070 XT</mark>"))
        return Response(url, 200, {}, body.encode())

    monkeypatch.setattr(paid, "fetch", payment_required)
    monkeypatch.setattr(search, "fetch", fetch)
    reply = await search.SearchEngine(("naver",)).search(
        {"query": "RX 9070 XT", "domains": ["amd.com"], "time_range": "week"}, "deepseek", "test",
    )
    assert reply["provider"] == "naver" and reply["warnings"]
    assert reply["failures"][0]["reason"] == "insufficient_balance"
    row, = reply["results"]
    assert row["url"] == "https://www.amd.com/product" and row["sources"] == ["naver"]
