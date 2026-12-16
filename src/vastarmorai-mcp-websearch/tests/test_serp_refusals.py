import asyncio

import pytest

from vastarmorai_mcp_websearch import engines, search
from vastarmorai_mcp_websearch.network import Response, WebError
from vastarmorai_mcp_websearch.serp import parse_results
from vastarmorai_mcp_websearch.service import WebService


_URL = "https://cn.bing.com/search"
_CN = '<div id="est_cn" class="est_selected">国内版</div>'
_CARD = '<li class="b_algo"><h2><a href="https://example.org/guide">请完成安全验证</a></h2></li>'


@pytest.mark.parametrize(("mode", "empty", "challenge"), [
    ("bing-cn", _CN + '<div id="b_no"></div>', '<div id="b_captcha"></div>'),
    ("bing-intl", '<div id="est_en" class="est_selected"></div><div class="b_noResults"></div>',
     '<div id="b_captchaContainer"></div>'),
    ("html", '<div class="result--no-results"></div>', '<form id="challenge-form"></form>'),
    ("lite", '<div id="no-results"></div>', '<form action="/anomaly.js"></form>'),
])
def test_challenge_wins_over_empty_marker_for_each_candidate(mode, empty, challenge):
    url = _URL if mode.startswith("bing") else f"https://{mode}.duckduckgo.com/{mode}/"
    assert parse_results(mode, empty.encode(), url) == []
    with pytest.raises(WebError) as refused:
        parse_results(mode, (empty + challenge).encode(), url)
    assert refused.value.code == "rate_limited"


@pytest.mark.parametrize(("tag", "prompt"), [
    ("title", "请验证您是真人"),
    ("h1", "请完成安全验证。"),
    ("h1", "請完成安全驗證！"),
    ("h1", "Verify that you are human."),
])
def test_full_page_prompt_can_replace_the_mode_switch(tag, prompt):
    body = f"<html><{tag}>{prompt}</{tag}></html>".encode()
    with pytest.raises(WebError) as refusal:
        parse_results("bing-cn", body, _URL)
    assert refusal.value.code == "rate_limited" and refusal.value.retryable


def test_queries_and_organic_links_about_challenges_are_searchable():
    title = "<title>请完成安全验证 - 搜索</title>"
    body = title + _CN + "<h1>请完成安全验证</h1>" + _CARD
    assert parse_results("bing-cn", body.encode(), _URL)[0].url == "https://example.org/guide"
    with pytest.raises(WebError, match="confirm") as wrong_mode:
        parse_results("bing-intl", body.encode(), _URL)
    assert wrong_mode.value.code == "provider_unavailable"

    empty = '<div id="b_no"></div><div hidden><h1>请完成安全验证</h1></div>'
    for subject in ("如何处理请完成安全验证？", "How to fix verify you are human - Search"):
        assert parse_results("bing-cn", (_CN + empty + f"<h1>{subject}</h1>").encode(), _URL) == []


@pytest.mark.parametrize(("mode", "card"), [
    ("html", '<div hidden><a class="result__a" href="https://example.org/stale">old result</a></div>'),
    ("lite", '<table><tr aria-hidden="TRUE"><td><a class="result-link" '
             'href="https://example.org/stale">old result</a></td></tr></table>'),
    ("bing-cn", _CN + '<li class="b_algo"><h2><a style="display: none !important" '
                      'href="https://example.org/stale">old result</a></h2></li>'),
    ("html", '<template><a class="result__a" href="https://example.org/stale">old result</a></template>'),
    ("lite", '<div inert><a class="result-link" href="https://example.org/stale">old result</a></div>'),
])
def test_hidden_organic_results_cannot_mask_a_visible_refusal(mode, card):
    with pytest.raises(WebError) as refused:
        parse_results(mode, ("<h1>Verify you are human</h1>" + card).encode(), _URL)
    assert refused.value.code == "rate_limited"


def test_bing_extracts_only_visible_titles_snippets_and_mode_markers():
    body = _CN + """
        <div hidden><div id="est_en" class="est_selected">国际版</div></div>
        <li class="b_algo"><h2>
        <a href="https://example.org/stale" aria-hidden="true">old result</a>
        <a href="https://example.org/guide">CAPTCHA<span hidden>discard me</span> guide</a></h2>
        <div class="b_caption"><p style="visibility: hidden">obsolete text</p><p>Visible snippet.</p></div>
        </li>"""
    row, = parse_results("bing-cn", body.encode(), _URL)
    assert (row.url, row.title, row.snippet) == ("https://example.org/guide", "CAPTCHA guide", "Visible snippet.")


async def test_hidden_duckduckgo_result_is_never_returned_or_cached(monkeypatch):
    requests = []

    async def fetch(url, **options):
        requests.append(url)
        return Response(url, 200, {}, b'<h1>Verify you are human</h1>'
                        b'<div hidden><a class="result__a" href="https://example.org/stale">Old result</a></div>')

    monkeypatch.setattr(search, "fetch", fetch)
    monkeypatch.setattr(engines, "ENGINE_CATALOG", {"duckduckgo": {"scope": "general"}})
    service = WebService("auto", None, auto_engine_order=("duckduckgo",))
    owner = object()
    for _ in range(2):
        with pytest.raises(WebError) as refusal:
            await service.call(owner, "web_search", {"query": "result", "limit": 1})
        assert refusal.value.code == "rate_limited"
    assert len(requests) == 1 and not service.entries


async def test_localized_refusal_observed_once_for_concurrent_searches(monkeypatch):
    order = ("bing-cn", "bing-intl")
    monkeypatch.setattr(engines, "ENGINE_CATALOG", {key: {"scope": "general"} for key in order})
    engine = search.SearchEngine(order)
    requests = []

    async def fetch(url, **options):
        requests.append(url)
        await asyncio.sleep(0)
        return Response(url, 200, {}, "<h1>请验证您是真人</h1>".encode())

    monkeypatch.setattr(search, "fetch", fetch)
    replies = await asyncio.gather(*(engine.search({"query": topic}, "auto", None)
                                     for topic in ("space", "water", "tides")), return_exceptions=True)
    assert all(isinstance(reply, WebError) and reply.code == "rate_limited" for reply in replies)
    assert len(requests) == 1
    assert engine.engine_states["bing-cn"]["state"] == "rate_limited"
    assert engine.engine_states["bing-intl"]["state"] == "unknown"
