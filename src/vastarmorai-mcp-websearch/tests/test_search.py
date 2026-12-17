from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from vastarmorai_mcp_websearch import engines, search
from vastarmorai_mcp_websearch.network import Response, WebError
from vastarmorai_mcp_websearch.serp import Candidate, parse_results


def _fixture(name: str) -> bytes:
    return (Path(__file__).parent / "fixtures" / (name + ".html")).read_bytes()


def test_version_index_agrees_with_pairwise_release_and_series_rules():
    versions = [base + stage for base in ("3.1", "3.10", "3.10.0", "3.10.0.1", "3.10.2", "3.11", "4.0")
                for stage in ("", "-a1", "-b2", "-rc1", "-rc2")]
    for actual in versions:
        base, _, stage = actual.partition("-")
        targets = search._version_targets(actual)
        for wanted in versions:
            if "-" in wanted:
                hit = actual == wanted
            elif stage and wanted.count(".") >= 2:
                hit = False
            else:
                hit = base == wanted or base.startswith(wanted + ".")
            assert (wanted in targets) == hit, (wanted, actual)
            assert (actual in search._version_prefixes(wanted)) == wanted.startswith(actual + ".")


def _upstream(monkeypatch, replies):
    seen = []
    answers = iter(replies)

    async def fetch(url, **options):
        seen.append((url, options))
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        status, body = answer
        return Response(url, status, {}, _fixture(body) if body else b"")

    monkeypatch.setattr(search, "fetch", fetch)
    monkeypatch.setattr(search, "_INTERVAL", 0)
    order = ("duckduckgo", "bing-cn")
    monkeypatch.setattr(engines, "DEFAULT_AUTO_ORDER", order)
    monkeypatch.setattr(engines, "ENGINE_CATALOG", {key: {"scope": "general"} for key in order})
    return seen


async def test_html_decodes_wrappers_omits_ads_and_preserves_rank(monkeypatch):
    seen = _upstream(monkeypatch, [(200, "ddg")])
    result = await search.SearchEngine().search({"query": "C++  &  QGIS", "language": "zh-CN",
                                                "time_range": "week", "limit": 2}, "auto", None)
    assert result["status"] == "ok" and result["provider"] == "duckduckgo"
    assert [row["title"] for row in result["results"]] == ["Open & GIS", "中文指南"]
    assert result["results"][0] == {"title": "Open & GIS", "snippet": "Read about QGIS projects.",
                                    "url": "https://example.com/qgis?x=1&y=two%20words",
                                    "sources": ["duckduckgo"], "published_at": None}
    fields = parse_qs(seen[0][1]["body"].decode())
    assert fields == {"q": ["C++ & QGIS"], "kl": ["cn-zh"], "df": ["w"]}


async def test_empty_html_switches_to_lite_and_reads_following_row(monkeypatch):
    seen = _upstream(monkeypatch, [(200, "ddg-empty"), (200, "ddg-lite")])
    result = await search.SearchEngine().search({"query": "qgis", "limit": 1}, "auto", None)
    assert [urlsplit(url).hostname for url, _ in seen] == ["html.duckduckgo.com", "lite.duckduckgo.com"]
    assert [r["snippet"] for r in result["results"]] == ["A separate table row."]


@pytest.mark.parametrize("fixture", ["ddg-blocked", "ddg-blocked-modal", "ddg-blocked-heading"])
async def test_blocked_html_skips_lite_and_shares_cooldown(monkeypatch, fixture):
    seen = _upstream(monkeypatch, [(200, fixture), (200, "bing"), (200, "bing")])
    args = {"query": "QGIS", "language": "zh-CN", "time_range": "week", "domains": ["example.net"]}
    engine = search.SearchEngine()
    first = await engine.search(args, "auto", None)
    second = await engine.search(args, "auto", None)
    assert [urlsplit(url).hostname for url, _ in seen] == ["html.duckduckgo.com", "cn.bing.com", "cn.bing.com"]
    assert parse_qs(urlsplit(seen[1][0]).query)["q"] == ["QGIS (site:example.net)"]
    assert first["provider"] == second["provider"] == "bing-cn"
    assert "time range" in first["warnings"][-1]
    assert first["results"] == [{"title": "QGIS Bing", "url": "https://example.net/bing?ref=search",
        "snippet": "A Bing search result.", "sources": ["bing-cn"], "published_at": "2026-09-02T10:20:00Z"}]


async def test_recognized_empty_is_success_and_changed_markup_is_failure(monkeypatch):
    _upstream(monkeypatch, [(200, "ddg-empty"), (200, "ddg-empty")])
    result = await search.SearchEngine(("duckduckgo",)).search({"query": "qgis"}, "auto", None)
    assert result["results"] == [] and result["status"] == "ok"
    _upstream(monkeypatch, [(200, "unrecognized")] * 3)
    with pytest.raises(WebError) as error:
        await search.SearchEngine().search({"query": "qgis"}, "auto", None)
    assert error.value.code == "provider_unavailable"


async def test_retry_only_transient_failures_and_report_all_limited(monkeypatch):
    seen = _upstream(monkeypatch, [(503, None), (200, "ddg")])
    assert (await search.SearchEngine().search({"query": "qgis", "limit": 2}, "auto", None))["results"]
    assert len(seen) == 2 and seen[0][0] == seen[1][0]
    _upstream(monkeypatch, [(429, None), (403, None)])
    with pytest.raises(WebError) as error:
        await search.SearchEngine().search({"query": "qgis"}, "auto", None)
    assert error.value.code == "rate_limited"


def test_domain_filters_precede_deduplication_and_trackers_do_not_change_order():
    args = search.normalize_search({"query": " sort\n   records ", "domains": ["www.bücher.de"]})
    assert args["query"] == "sort records" and args["domains"] == ["www.xn--bcher-kva.de"]
    urls = ["https://bücher.de/guide", "https://notwww.bücher.de/guide", "https://www.bücher.de/guide/?utm_id=3#faq",
            "http://www.xn--bcher-kva.de:80/guide", "https://docs.www.bücher.de/intro"]
    actual = search._results([Candidate(url, "t", "") for url in urls], "bing", args)
    assert [row["url"] for row in actual] == [
        "https://www.xn--bcher-kva.de/guide/?utm_id=3", "https://docs.www.xn--bcher-kva.de/intro",
    ]
    with pytest.raises(WebError):
        search.normalize_search({"query": "x", "domains": ["https://example.org/"]})


@pytest.mark.parametrize("failure, code, retryable", [
    ((404, None), "provider_unavailable", False),
    ((408, None), "timeout", True),
    (WebError("destination_blocked", "Destination is not public."), "provider_unavailable", False),
])
async def test_bing_failure_keeps_retryability(monkeypatch, failure, code, retryable):
    _upstream(monkeypatch, [failure, failure])
    with pytest.raises(WebError) as error:
        await search.SearchEngine(("bing-cn",)).search({"query": "QGIS"}, "auto", None)
    assert error.value.code == code
    assert error.value.retryable is retryable


def test_bing_mode_is_confirmed_from_markup_and_bare_english_does_not_choose_market():
    cn = _fixture("bing")
    international = cn.replace(b'est_selected', b'TEMP').replace(b'est_unselected', b'est_selected')
    international = international.replace(b'TEMP', b'est_unselected')
    for mode, flag, body in (("bing-cn", "0", cn), ("bing-intl", "1", international)):
        url, options = search._free_request(mode, search.normalize_search({"query": "Python", "language": "EN"}))
        assert parse_qs(urlsplit(url).query) == {"q": ["Python"], "ensearch": [flag], "setlang": ["en"]}
        assert options["headers"]["Accept-Language"] == "en"
        assert parse_results(mode, body, url)[0].title == "QGIS Bing"
        wrong = international if mode == "bing-cn" else cn
        for unconfirmed in (wrong, body.replace(b"est_selected", b"absent")):
            with pytest.raises(WebError, match="confirm"):
                parse_results(mode, unconfirmed, url)


def test_serp_decodes_header_bom_meta_and_recognizes_unreadable_pages():
    import codecs

    card = '<a class="result__a" href="https://example.org/">瀚铠𠀀</a>'
    url = "https://html.duckduckgo.com/html/"
    for raw, content_type in [
        (card.encode("gb18030"), "text/html; charset=GB18030"),
        (('<meta charset="gb18030">' + card).encode("gb18030"), "text/html; charset=utf-8"),
        (card.encode("gb18030"), "text/html"),
        (codecs.BOM_UTF16_LE + card.encode("utf-16-le"), "text/html; charset=gbk"),
    ]:
        assert parse_results("html", raw, url, content_type)[0].title == "瀚铠𠀀"
    with pytest.raises(WebError) as error:
        parse_results("html", b"\xff" * 64, url, "text/html; charset=gb18030")
    assert error.value.code == "provider_unavailable"
    handle = "中文" * 100
    damaged = b'<a class="result__a" href="https://example.org/">' + handle.encode() + b'\x81@</a>'
    assert parse_results("html", damaged, url, "text/html; charset=utf-8")[0].title == handle + "\ufffd@"


async def test_bing_modes_share_refusal_and_respect_retry_after(monkeypatch):
    import time

    calls = []

    async def refused(url, **options):
        calls.append(url)
        return Response(url, 429, {"retry-after": "7200"}, b"")

    monkeypatch.setattr(search, "fetch", refused)
    order = ("bing-cn", "bing-intl")
    monkeypatch.setattr(engines, "ENGINE_CATALOG", {name: {"scope": "general"} for name in order})
    engine = search.SearchEngine(order)
    with pytest.raises(WebError) as failure:
        await engine.search({"query": "test"}, "auto", None)
    assert failure.value.code == "rate_limited" and len(calls) == 1
    assert engine._pacers["bing"].resume - time.monotonic() > 7190
    assert engine.engine_states["bing-cn"]["state"] == "rate_limited"
    assert engine.engine_states["bing-intl"] == {"state": "unknown", "last_checked": None}


def test_visible_challenge_overrides_organic_cards_and_topic_mentions_are_harmless():
    url = "https://html.duckduckgo.com/html/"
    card = b'<a class="result__a" href="https://example.org/guide">Verify you are human: CAPTCHA guide</a>'
    page = b'<html><title>Are you a robot - Search</title><body>' + card
    with pytest.raises(WebError) as challenged:
        parse_results("html", page + b'<form id="challenge-form"></form></body></html>', url)
    assert challenged.value.code == "rate_limited"
    assert parse_results("html", page + b'<div id="captcha" hidden></div></body></html>', url)[0].url.endswith("/guide")


async def test_bing_web_uses_standard_endpoint_and_existing_bing_rate_group(monkeypatch):
    seen = []

    async def fetch(url, **options):
        seen.append((url, options))
        return Response(url, 200, {}, _fixture("bing"))

    monkeypatch.setattr(search, "fetch", fetch)
    engine = search.SearchEngine(("bing-web",))
    result = await engine.search({"query": "QGIS", "language": "zh-CN", "limit": 1}, "auto", None)
    assert result["provider"] == "bing-web"
    assert result["results"][0]["sources"] == ["bing-web"]
    (url, options), = seen
    assert url.partition("?")[0] == "https://www.bing.com/search"
    assert parse_qs(urlsplit(url).query) == {"q": ["QGIS"], "setlang": ["zh-cn"]}
    assert options["redirect_hosts"] == {"www.bing.com", "cn.bing.com"}
    assert "headers" not in options and "body" not in options
    assert engines.rate_group("bing-web") == engines.rate_group("bing-cn")


@pytest.mark.parametrize("marker", ["b_no", "b_noResults"])
def test_bing_web_recognizes_empty_pages_but_rejects_challenges(marker):
    url = "https://www.bing.com/search"
    empty = f'<li class="{marker}">No results</li>'
    assert parse_results("bing", empty.encode(), url) == []
    with pytest.raises(WebError) as refused:
        parse_results("bing", (empty + '<form id="captcha"></form>').encode(), url)
    assert refused.value.code == "rate_limited"
