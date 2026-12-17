import asyncio
import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import pytest

from vastarmorai_mcp_websearch import engines, paid, search, service
from vastarmorai_mcp_websearch.network import Response, WebError
from vastarmorai_mcp_websearch.serp import Candidate
from vastarmorai_mcp_websearch.service import CAPACITY, WebService


def _rows(count, title="Release notes", domain="example.org"):
    return [Candidate(f"https://{domain}/{i}", title, f"Public source {i}.") for i in range(count)]


def _sources(monkeypatch, answers):
    names = tuple(answers)
    monkeypatch.setattr(engines, "ENGINE_CATALOG", {name: {"scope": "general"} for name in names})
    monkeypatch.setattr(search, "_INTERVAL", 0)
    calls = []

    async def variant(name, args):
        calls.append(name)
        answer = answers[name]
        if isinstance(answer, WebError):
            raise answer
        if callable(answer):
            return await answer()
        return answer, []

    monkeypatch.setattr(engines, "search_variant", variant)
    return WebService("auto", None, names), calls


@pytest.mark.parametrize("status", [400, 413, 414, 422])
async def test_free_http_errors_keep_configured_engine_order(monkeypatch, status):
    calls = []

    async def fetch(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            return Response(url, status, {}, b"")
        return Response(url, 200, {}, b'<div id="notfound" class="api_noresult_wrap"></div>')

    monkeypatch.setattr(search, "fetch", fetch)
    web = WebService("auto", None, ("bing-web", "naver"))
    result = await web.call(object(), "web_search", {"query": "example"})
    assert calls == ["https://www.bing.com/search?q=example", "https://search.naver.com/search.naver?query=example"]
    assert result["provider"] == "naver" and result["failures"][0]["code"] == "provider_unavailable"


@pytest.mark.parametrize(("query", "other", "target"), [
    ("RX 9070 XT 驱动", "RX 7800 XT", "RX 9070 XT"),
    ("Python 3.14", "Python 3.13", "Python 3.14.2"),
    ("AH-9070XT16TVCC5BR8R", "AH-9070XT16TVCC5BR8S", "AH-9070XT16TVCC5BR8R"),
    ("RX 9070 XT AH-9070XT16TVCC5BR8R", "RX 9070 XT AH-9070XT16TVCC5BR8S", "RX 9070 XT AH-9070XT16TVCC5BR8R"),
])
@pytest.mark.parametrize("limit", [1, 3, 10])
async def test_single_target_ranks_title_then_snippet_then_context(monkeypatch, query, other, target, limit):
    rows = [Candidate("https://example.org/other", other, target),
            Candidate("https://example.org/catalog", "通用目录", ""),
            Candidate("https://example.org/summary", "型号列表", target),
            Candidate("https://example.org/first", target, "Details"),
            Candidate("https://example.org/second", target, "More details")]
    web, calls = _sources(monkeypatch, {"first": rows, "second": []})
    result = await web.call(object(), "web_search", {"query": query, "limit": limit})
    assert [row["url"] for row in result["results"]] == [rows[i].url for i in [3, 4, 2, 1, 0][:limit]]
    assert calls == ["first"] and result["status"] == "ok"


@pytest.mark.parametrize("index", [99, 100])
async def test_single_target_considers_only_first_hundred_candidates(monkeypatch, index):
    rows = _rows(index) + [Candidate("https://example.org/exact", "RX 9070 XT", "")]
    web, calls = _sources(monkeypatch, {"first": rows, "second": []})
    result = await web.call(object(), "web_search", {"query": "RX 9070 XT", "limit": 1})
    assert result["results"][0]["url"] == (rows[index].url if index < 100 else rows[0].url)
    assert calls == ["first"]


async def test_better_description_replaces_whole_row_without_changing_routing(monkeypatch):
    query = "RX 9070 XT"
    rows = [Candidate("https://example.org/item?utm_source=old", "目录", ""),
            Candidate("https://example.org/doc", "使用说明", ""),
            Candidate("https://example.org/item", query, "first exact", "2026-05-01"),
            Candidate("https://example.org/item/", query, "later exact")]
    web, calls = _sources(monkeypatch, {"first": rows, "second": []})
    result = await web.call(object(), "web_search", {"query": query})
    # The first two unique records were generic, hence the second engine was already eligible.
    assert calls == ["first", "second"] and result["status"] == "partial"
    assert len(result["results"]) == 2 and result["cache"]["ttl_seconds"] == 30
    assert result["results"][0] == {"title": query, "url": rows[2].url, "snippet": "first exact",
                                    "published_at": "2026-05-01T00:00:00Z", "sources": ["first"]}
    ranked = search._results([rows[0], Candidate(rows[1].url, query, ""), rows[2]], "first",
                             search.normalize_search({"query": query}))
    assert [row["url"] for row in ranked] == [rows[1].url, rows[2].url]


@pytest.mark.parametrize("rows", [
    _rows(3), [Candidate("https://example.org/other", "RX 7800 XT", "Related: RX 9070 XT")],
])
async def test_single_target_display_priority_cannot_expand_disclosure(monkeypatch, rows):
    web, calls = _sources(monkeypatch, {"first": rows, "never": []})
    result = await web.call(object(), "web_search", {"query": "RX 9070 XT"})
    assert calls == ["first"] and result["status"] == "ok" and result["cache"]["ttl_seconds"] == 1800
    assert web.status()["engine_states"]["first"]["state"] == "available"


@pytest.mark.parametrize(("query", "wrong", "correct"), [
    ("RX 9070 XT 驱动", "AMD Radeon RX 7800 XT 驱动", "AMD Radeon RX 9070 XT 驱动"),
    ("RTX 4070 Ti Super", "RTX 4070 Ti", "RTX-4070-Ti-SUPER"),
    ("Python 3.14 documentation", "Python 3.13 documentation", "Python 3.14.2 documentation"),
])
async def test_ten_wrong_models_or_versions_do_not_stop_fallback(monkeypatch, query, wrong, correct):
    web, calls = _sources(monkeypatch, {"first": _rows(10, wrong), "second": _rows(1, correct), "third": []})
    owner = object()
    result = await web.call(owner, "web_search", {"query": query})
    assert calls == ["first", "second"]
    assert result["status"] == "ok" and result["provider"] == "second"
    assert [item["title"] for item in result["results"]] == [correct]
    assert result["failures"] == [{"provider": "first", "code": "low_quality", "retryable": True}]
    assert result["cache"] == {"hit": False, "ttl_seconds": 1800}
    before_cache = web.status()["provider"]
    assert (await web.call(owner, "web_search", {"query": query}))["cache"]["hit"]
    status = await web.call(owner, "web_search_status", {})
    assert status["provider"] == before_cache
    assert (before_cache["last_outcome"], before_cache["last_provider"], before_cache["result_count"]) == (
        "ok", "second", 1,
    )
    states = status["engine_states"]
    assert [states[key]["state"] for key in ("first", "second", "third")] == ["low_quality", "available", "unknown"]


@pytest.mark.parametrize(("query", "wrong", "correct"), [
    ("Radeon RX 9070 XT 驱动", "GeForce RTX 5060 driver", "Radeon RX 9070 XT driver"),
    ("GeForce RTX 4070 specs", "Radeon RX 9070 XT", "GeForce RTX 4070 specs"),
    ("Python 版本 3.14 文档", "Node.js 22.15 documentation", "Python 3.14.1 documentation"),
    ("Node.js版本22.15", "Python 3.14 documentation", "NodeJS v22.15.0 documentation"),
    ("Python版本3.14", "Python 3.13.1 documentation", "Python 3.14.1 documentation"),
])
async def test_wrong_product_in_same_category_is_rejected_in_either_direction(monkeypatch, query, wrong, correct):
    web, calls = _sources(monkeypatch, {"wrong": _rows(3, wrong), "right": _rows(1, correct)})
    result = await web.call(object(), "web_search", {"query": query})
    assert calls == ["wrong", "right"] and result["provider"] == "right"
    assert result["status"] == "ok" and result["results"][0]["title"] == correct


async def test_comparisons_incidental_dependencies_and_unversioned_guides_remain_usable(monkeypatch):
    comparisons = [
        Candidate("https://example.org/pair", "RX 9070 XT vs RTX 4070",
                  "Includes a separate RTX 5060 comparison."),
        Candidate("https://example.org/other", "GeForce RTX 4070 benchmarks", ""),
    ]
    web, _ = _sources(monkeypatch, {"given": comparisons})
    result = await web.call(object(), "web_search", {"query": "RX 9070 XT vs RTX 4070"})
    assert [row["url"] for row in result["results"]] == [r.url for r in comparisons]
    runtimes = [
        Candidate("https://example.org/runtimes", "Python 3.14 and Node.js 22.15 in one build", ""),
        Candidate("https://example.org/migration", "Node.js 22.15 migration notes", ""),
    ]
    web, _ = _sources(monkeypatch, {"given": runtimes})
    result = await web.call(object(), "web_search", {"query": "Python 版本：3.14 和 Node.js 22.15"})
    assert [row["url"] for row in result["results"]] == [r.url for r in runtimes]
    related = [
        Candidate("https://example.org/guide", "Python packaging guide", "Build dependencies include Node.js 22.15."),
        Candidate("https://example.org/unrelated-version", "OpenSSL 3.3 integration", "Python installation guide"),
        Candidate("https://example.org/toolchain", "Building extensions", "The build tools use Node.js 22.15."),
        Candidate("https://example.org/interop", "Node.js 22.15 integration with Python", ""),
    ]
    web, _ = _sources(monkeypatch, {"given": related})
    result = await web.call(object(), "web_search", {"query": "Python 3.14 build documentation"})
    assert [row["url"] for row in result["results"]] == [r.url for r in related]


@pytest.mark.parametrize(("query", "title"), [
    ("Python 3.14 migration guide", "Migrate from Python 3.13 to 3.14"),
    ("Python 3.14 migration guide", "Python 3.13 → 3.14 迁移指南"),
    ("Python 3.14 迁移指南", "Python 3.13 升级至 3.14"),
    ("Python 3.14", "Python 3.13 vs. v3.14 comparison"),
    ("Python 3.13", "Migrate to Python 3.14 from 3.13"),
    ("Python 3.13", "Migrate from 3.13 to Python 3.14"),
    ("Python 3.14", "Upgrade Python from 3.13 to 3.14"),
    ("Python 3.13", "将 Python 从 3.14 降级至 3.13"),
    ("Python 3.13 to 3.14", "Python 3.13 to Python 3.14 migration"),
    ("RX 9070 XT", "Radeon RX 7800 XT / 9070 XT comparison"),
])
async def test_linked_versions_and_models_belong_to_the_named_product(monkeypatch, query, title):
    web, calls = _sources(monkeypatch, {"guide": _rows(1, title), "other": []})
    result = await web.call(object(), "web_search", {"query": query})
    assert calls == ["guide"] and result["status"] == "ok"
    assert result["results"][0]["title"] == title


@pytest.mark.parametrize(("query", "wrong", "right"), [
    ("Python 3.14", "Migrate from Python 3.13 to Node.js 3.14", "Python 3.14 migration guide"),
    ("Python 3.14", "Node.js 3.14 to Python 3.13 migration notes", "Python 3.14 migration guide"),
    ("Python 3.14", "Python 3.13 and Node.js 22.15 → 3.14", "Python 3.14 migration guide"),
    ("RX 9070 XT vs RTX 4070", "RX 7800 XT vs RTX 4070", "RX 9070 XT vs RTX 4070"),
    ("RX 9070 XT vs RTX 4070", "RX 9070 XT vs RTX 3050", "RX 9070 XT vs RTX 4070"),
    ("Python 3.14 vs Node.js 22.15", "Python 3.14 vs Node.js 18.4", "Python 3.14 and Node.js 22.15"),
    ("Python 3.15.0 final", "Python 3.15.0rc1 release", "Python 3.15.0 release"),
    ("Python 3.15.0rc2", "Python 3.15.0rc1 release", "Python 3.15.0-rc.2 release"),
    ("Python 3.15.0 final", "Python 3.15.0 RC 2 release", "Python 3.15.0 final release"),
    ("Python 3.15.0rc1", "Python 3.15.0 release candidate 2", "Python 3.15.0 release candidate 1"),
    ("Python 3.15.0a1", "Python 3.15.0b1 release", "Python 3.15.0-alpha.1 release"),
    ("Python 3.15.0b2", "Python 3.15.0 final", "Python 3.15.0-beta.2 release"),
])
async def test_version_ownership_comparison_and_prerelease_conflicts_fall_through(monkeypatch, query, wrong, right):
    web, calls = _sources(monkeypatch, {"wrong": _rows(3, wrong), "right": _rows(1, right)})
    result = await web.call(object(), "web_search", {"query": query})
    assert calls == ["wrong", "right"] and result["status"] == "ok"
    assert [row["title"] for row in result["results"]] == [right]


async def test_a_series_query_accepts_prereleases_and_their_context(monkeypatch):
    web, calls = _sources(monkeypatch, {"one": _rows(1, "Python 3.15.0rc1 migration guide")})
    result = await web.call(object(), "web_search", {"query": "Python 3.15 releases"})
    assert result["status"] == "ok" and calls == ["one"]


async def test_one_sided_comparison_rows_are_preserved_while_trying_for_both_products(monkeypatch):
    args = {"query": "Python 3.14 vs Node.js 22.15"}
    half = _rows(3, "Python 3.14 release notes")
    both = _rows(1, "Python 3.14 vs Node.js 22.15")
    web, calls = _sources(monkeypatch, {"half": half, "both": both})
    result = await web.call(object(), "web_search", args)
    assert calls == ["half", "both"] and result["provider"] == "both"
    web, _ = _sources(monkeypatch, {"half": half})
    partial = await web.call(object(), "web_search", args)
    assert partial["status"] == "partial" and len(partial["results"]) == 3


@pytest.mark.parametrize(("limit", "kinds", "kept", "status"), [
    (1, ["half", "both"], [1], "ok"),
    (2, ["half", "half", "both", "half"], [0, 2], "ok"),
    (2, ["half", "both", "both", "both"], [1, 2], "ok"),
    (2, ["both", "half", "half"], [0, 1], "ok"),
    (2, ["half", "half", "half"], [0, 1], "partial"),
    (1, ["half"] * 100 + ["both"], [0], "partial"),
])
async def test_comparison_window_prefers_complete_rows_and_preserves_their_ranks(monkeypatch, limit, kinds, kept, status):
    query = "RX 9070 XT vs RTX 4070"
    candidates = [Candidate(f"https://example.org/{i}", query if row == "both" else "RX 9070 XT review", "")
                  for i, row in enumerate(kinds)]
    web, calls = _sources(monkeypatch, {"given": candidates})
    result = await web.call(object(), "web_search", {"query": query, "limit": limit})
    assert calls == ["given"] and result["status"] == status
    assert [r["url"] for r in result["results"]] == [candidates[i].url for i in kept]


async def test_later_complete_description_of_the_same_comparison_url_can_replace_a_partial_one(monkeypatch):
    query = "RX 9070 XT vs RTX 4070"
    rows = [Candidate("https://example.org/guide?utm_source=first", "RX 9070 XT testing", ""),
            Candidate("https://example.org/guide", query, "Includes both GPUs")]
    web, _ = _sources(monkeypatch, {"given": rows})
    result = await web.call(object(), "web_search", {"query": query, "limit": 1})
    assert result["status"] == "ok" and [row["title"] for row in result["results"]] == [query]


async def test_a_headline_comparing_a_substituted_model_is_removed_but_context_is_retained(monkeypatch):
    query = "RX 9070 XT vs RX 7900 XT"
    titles = ["RX 9070 XT vs RX 7800 XT", "RX 9070 XT and RX 7800 XT driver support",
              "RX 9070 XT、RX 7900 XT、RX 7800 XT 对比", "RX 7900 XT testing"]
    rows = [Candidate(f"https://example.org/{i}", title, "") for i, title in enumerate(titles)]
    web, _ = _sources(monkeypatch, {"given": rows})
    result = await web.call(object(), "web_search", {"query": query})
    assert [row["title"] for row in result["results"]] == titles[1:]


@pytest.mark.parametrize(("query", "status"), [
    ("Release notes of either Python 3.14 or Node.js 22.15", "ok"),
    ("Python 3.14 或 Node.js 22.15 任一版本的发布说明", "ok"),
    ("Python 3.14 vs Node.js 22.15: read or download release notes", "partial"),
    ("Python 3.14 与 Node.js 22.15 对比，或查历史发布说明", "partial"),
    ("Documentation for Python 3.14 vs Node.js 22.15", "partial"),
])
async def test_only_an_explicit_disjunction_between_targets_uses_ordinary_coverage(monkeypatch, query, status):
    candidates = [Candidate("https://example.org/wrong", "Node.js 18.4 notes", ""), *_rows(3, "Python 3.14 notes")]
    web, _ = _sources(monkeypatch, {"given": candidates})
    result = await web.call(object(), "web_search", {"query": query})
    assert result["status"] == status
    assert [r["url"] for r in result["results"]] == [r.url for r in candidates[1:]]


@pytest.mark.parametrize(("full", "short", "correct", "wrong"), [
    ("Python 3.14 or Python 3.15", "Python 3.14 or 3.15", "Python 3.15 release notes", "Python 3.13 notes"),
    ("Python 3.14 或 Python 3.15", "Python 3.14 或 3.15", "Python 3.15 发布说明", "Python 3.16 说明"),
    ("Python 3.14 或者 Python 3.15", "Python 3.14或者3.15", "Python 3.15 发布说明", "Python 3.13 说明"),
    ("Python 3.14 or Python 3.15", "Python 3.14 or v3.15", "Python 3.15 notes", "Python 3.13 notes"),
    ("RX 9070 XT or RX 7900 XT", "RX 9070 XT or 7900 XT", "Radeon RX 7900 XT specs", "RX 7800 XT"),
    ("RTX 4070 或者 RTX 5060", "RTX 4070 或者 5060", "GeForce RTX 5060 规格", "RTX 3050"),
    ("RX 9070 XT or RTX 4070", "AMD RX 9070 XT or NVIDIA RTX 4070", "NVIDIA RTX 4070 specs", "RTX 3050"),
])
async def test_spelled_and_abbreviated_alternatives_accept_the_same_single_precise_hit(monkeypatch, full, short,
                                                                                    correct, wrong):
    for query in (full, short):
        initial = [Candidate("https://example.org/wrong", wrong, ""), Candidate("https://example.org/right", correct, "")]
        web, calls = _sources(monkeypatch, {"first": initial, "generic": _rows(3)})
        result = await web.call(object(), "web_search", {"query": query})
        assert (calls, result["status"], result["provider"]) == (["first"], "ok", "first")
        assert [row["title"] for row in result["results"]] == [correct]


@pytest.mark.parametrize("query", ["Python 3.14 or Node.js 22.15", "Node.js 22.15 或者 Python 3.14"])
async def test_one_correct_option_survives_other_version_mentions_in_the_same_result(monkeypatch, query):
    body = [Candidate("https://example.org/wrong", "Python 3.13 integration", "Uses Node.js 20.11."),
            Candidate("https://example.org/right", "Python 3.14 release notes", "The tools use Node.js 20.11.")]
    web, calls = _sources(monkeypatch, {"first": body, "generic": _rows(3)})
    result = await web.call(object(), "web_search", {"query": query})
    assert calls == ["first"] and [row["url"] for row in result["results"]] == [body[1].url]


async def test_domain_and_public_url_filters_precede_source_selection(monkeypatch):
    bad = _rows(3, domain="other.org") + _rows(3, domain="localhost")
    web, calls = _sources(monkeypatch, {"a": bad, "b": _rows(1, domain="docs.example.org")})
    args = {"query": "official guide", "domains": ["example.org"]}
    result = await web.call(object(), "web_search", args)
    assert calls == ["a", "b"]
    assert result["status"] == "ok" and result["results"][0]["url"] == "https://docs.example.org/0"
    web, calls = _sources(monkeypatch, {"first": _rows(1, domain="127.0.0.1"), "second": _rows(1)})
    result = await web.call(object(), "web_search", {"query": "guide", "limit": 1})
    assert calls == ["first", "second"] and result["provider"] == "second"


async def test_conflicting_vastarmor_sku_is_removed_but_unspecified_sku_can_remain(monkeypatch):
    query = "RX 9070 XT AH-9070XT16TVCC5BR8R"
    good = Candidate("https://example.org/product", query, "Official product information")
    ambiguous = Candidate("https://example.org/driver", "RX 9070 XT driver list", "All models")
    wrong = Candidate("https://example.org/sibling", "RX 9070 XT AH-9070XT16TVCC5BR8S", "")
    web, calls = _sources(monkeypatch, {"one": [wrong] * 10, "two": [wrong, good, ambiguous]})
    result = await web.call(object(), "web_search", {"query": query})
    assert calls == ["one", "two"] and result["provider"] == "two"
    assert [row["url"] for row in result["results"]] == [good.url, ambiguous.url]


@pytest.mark.parametrize(("answers", "query", "status", "provider", "ttl", "count"), [
    ({"a": [], "b": []}, "topic", "ok", "a", 0, 0),
    ({"a": _rows(10, "Python 3.11")}, "Python 3.14", "partial", "a", 0, 0),
    ({"a": [], "b": WebError("rate_limited", "refusal", True)}, "topic", "partial", "a", 0, 0),
    ({"a": _rows(1), "b": _rows(2), "c": _rows(2)}, "topic", "partial", "b", 30, 2),
])
async def test_confirmed_empty_mixed_evidence_and_best_partial(monkeypatch, answers, query, status, provider, ttl, count):
    web, calls = _sources(monkeypatch, answers)
    owner = object()
    for index in range(2):
        result = await web.call(owner, "web_search", {"query": query})
        assert (result["status"], result["provider"], len(result["results"])) == (status, provider, count)
        assert result["cache"] == {"hit": bool(index and ttl), "ttl_seconds": ttl}
        observation = web.status()["provider"]
        assert observation["last_outcome"] == status and observation["result_count"] == count
        assert observation["state"] == ("available" if status == "ok" or count else "unavailable")
    assert calls.count(next(iter(answers))) == (1 if ttl else 2)


async def test_last_source_timeout_keeps_two_earlier_rows_and_reports_timeout(monkeypatch):
    async def wait():
        await asyncio.Event().wait()

    monkeypatch.setattr(search, "_DEADLINE", 0.25)
    monkeypatch.setattr(search, "_FINISH_RESERVE", 0.05)
    web, calls = _sources(monkeypatch, {"first": _rows(2), "last": wait})
    result = await asyncio.wait_for(web.call(object(), "web_search", {"query": "topic"}), 1)
    assert calls == ["first", "last"] and len(result["results"]) == 2
    assert (result["provider"], result["status"], result["cache"]["ttl_seconds"]) == ("first", "partial", 30)
    assert result["failures"][-1]["code"] == "timeout"
    assert web.status()["engine_states"]["last"]["state"] == "timeout"


async def test_five_local_waiters_never_mark_an_upstream_unavailable(monkeypatch):
    arrived = asyncio.Event()

    async def wait():
        arrived.set()
        await asyncio.Event().wait()

    web, calls = _sources(monkeypatch, {"source": wait})
    monkeypatch.setattr(search, "_DEADLINE", 0.30)
    monkeypatch.setattr(search, "_FINISH_RESERVE", 0.05)
    # One request owns the source. The other calls must spend their entire budget waiting for that slot.
    owner = object()
    first = asyncio.create_task(web.call(owner, "web_search", {"query": "first"}))
    await arrived.wait()
    monkeypatch.setattr(search, "_DEADLINE", 0.12)
    others = asyncio.gather(*(web.call(owner, "web_search", {"query": str(i)}) for i in range(CAPACITY - 1)),
                            return_exceptions=True)
    async with asyncio.timeout(1):
        while web.engine.queued_requests != CAPACITY - 1:
            await asyncio.sleep(0)
    snapshot = await web.call(owner, "web_search_status", {})
    assert snapshot["active_calls"] == snapshot["active_upstream"] == snapshot["search_waiters"] == CAPACITY
    assert (snapshot["active_search_requests"], snapshot["queued_search_requests"]) == (1, CAPACITY - 1)
    errors = await others
    assert [error.code for error in errors] == ["busy"] * (CAPACITY - 1)
    assert calls == ["source"] and web.status()["engine_states"]["source"]["state"] == "unknown"
    assert web.status()["provider"]["state"] == "unknown"
    with pytest.raises(WebError) as timed_out:
        await first
    assert timed_out.value.code == "timeout"
    assert web.status()["engine_states"]["source"]["state"] == "timeout"
    assert web.status()["queued_search_requests"] == web.status()["active_search_requests"] == 0
    assert not web.pending and not web.upstream


async def test_empty_release_order_is_diagnostic_and_does_not_read_a_key_or_call_an_engine(monkeypatch):
    web, calls = _sources(monkeypatch, {})
    web._read_key = lambda name: pytest.fail("An anonymous search should not read an API key")
    status = await web.call(object(), "web_search_status", {})
    assert status["settings"]["auto_engine_order"] == [] and status["settings"]["provider_ready"] is False
    assert status["settings"]["readiness_reason"] == "no_qualified_engine"
    with pytest.raises(WebError) as absent:
        await web.call(object(), "web_search", {"query": "topic"})
    assert absent.value.code == "provider_unavailable" and not absent.value.retryable
    assert not calls and not web.entries
    assert web.status()["provider"] == status["provider"]


async def test_paid_missing_key_and_inactive_qualified_engines_are_distinct(monkeypatch):
    monkeypatch.setattr(engines, "ENGINE_CATALOG", {name: {"scope": "general"} for name in ("first", "second")})
    web = WebService("brave", None, ("second",), fallback_to_free=False)
    assert web.status()["settings"]["readiness_reason"] == "missing_key"
    assert web.status()["settings"]["auto_engine_order"] == ["second"]
    assert set(web.status()["engine_states"]) == {"first", "second"}
    assert all(item["state"] == "unknown" for item in web.status()["engine_states"].values())
    with pytest.raises(WebError) as missing:
        await web.call(object(), "web_search", {"query": "test"})
    assert missing.value.code == "provider_not_configured"
    assert (await web.call(object(), "web_search_status", {}))["provider"]["last_checked"] is None
    ready = WebService("brave", "offline-fixture-key", ("second",))
    assert (await ready.call(object(), "web_search_status", {}))["settings"]["readiness_reason"] == "ready"


async def test_cached_success_does_not_overwrite_a_newer_observed_failure(monkeypatch):
    answers = {"source": _rows(3)}
    web, calls = _sources(monkeypatch, answers)
    owner = object()
    await web.call(owner, "web_search", {"query": "cached query"})
    answers["source"] = WebError("provider_unavailable", "upstream changed", True)
    with pytest.raises(WebError):
        await web.call(owner, "web_search", {"query": "another query"})
    latest = web.status()
    assert latest["provider"]["last_outcome"] == "provider_unavailable"
    assert (await web.call(owner, "web_search", {"query": "cached query"}))["cache"]["hit"]
    assert web.status() == latest and calls == ["source", "source"]


async def test_mixed_transport_failures_are_diagnostic_and_not_cached(monkeypatch):
    web, calls = _sources(monkeypatch, {
        "refused": WebError("rate_limited", "refused", True), "broken": WebError("provider_unavailable", "failed"),
    })
    owner = object()
    for _ in range(2):
        with pytest.raises(WebError) as error:
            await web.call(owner, "web_search", {"query": "topic"})
        assert error.value.code == "provider_unavailable" and error.value.retryable
    assert calls == ["refused", "broken", "broken"] and not web.entries
    assert web.status()["engine_states"]["refused"]["state"] == "rate_limited"


@pytest.mark.parametrize(("args", "titles", "status", "count", "ttl", "reason"), [
    ({"query": "topic"}, [], "ok", 0, 0, None),
    ({"query": "topic"}, ["One result", "Another result"], "partial", 2, 30, "insufficient_results"),
    ({"query": "RX 9070 XT"}, ["RTX 4070", "RTX 5060", "GTX 1080"], "partial", 0, 0, "low_quality"),
    ({"query": "Python版本3.14"}, ["Python 3.14.1 release"], "ok", 1, 1800, None),
])
async def test_fixed_paid_provider_assesses_its_own_results_without_fallback(monkeypatch, args, titles, status,
                                                                           count, ttl, reason):
    calls = []

    async def fixture(url, **kwargs):
        calls.append(url)
        rows = [{"title": title, "url": f"https://example.org/{index}", "description": "Fixture"}
                for index, title in enumerate(titles)]
        return Response(url, 200, {}, json.dumps({"type": "search", "web": {"results": rows}}).encode())

    monkeypatch.setattr(paid, "fetch", fixture)
    web = WebService("brave", "offline-fixture", ())
    owner = object()
    for attempt in range(2):
        result = await web.call(owner, "web_search", args)
        assert (result["provider"], result["status"], len(result["results"])) == ("brave", status, count)
        assert result["cache"] == {"hit": bool(attempt and ttl), "ttl_seconds": ttl}
        assert [item["code"] for item in result["failures"]] == ([reason] if reason else [])
    assert len(calls) == (1 if ttl else 2)


@pytest.mark.parametrize("retry_after", ["172800", "http-date", "malformed"])
async def test_fixed_paid_provider_honors_only_valid_retry_after_without_refreshing_observation(monkeypatch, retry_after):
    calls = []
    if retry_after == "http-date":
        retry_after = format_datetime(datetime.now(UTC) + timedelta(days=2), usegmt=True)

    async def refused(url, **kwargs):
        calls.append(url)
        return Response(url, 429, {"retry-after": retry_after}, b"")

    monkeypatch.setattr(paid, "fetch", refused)
    web = WebService("brave", "offline-fixture", ())
    owner = object()
    with pytest.raises(WebError) as first:
        await web.call(owner, "web_search", {"query": "test"})
    assert first.value.code == "rate_limited"
    original = web.status()["provider"]

    class Later(datetime):
        @classmethod
        def now(cls, tz):
            return datetime.now(tz) + timedelta(seconds=30)

    monkeypatch.setattr(service, "datetime", Later)
    for _ in range(2):
        with pytest.raises(WebError) as again:
            await web.call(owner, "web_search", {"query": "test"})
        assert again.value.code == "rate_limited"
    if retry_after == "malformed":
        assert len(calls) == 2
        assert 0 < web.engine.primary_status()["retry_after_seconds"] <= 5
        assert web.status()["provider"]["last_checked"] != original["last_checked"]
    else:
        assert len(calls) == 1 and web.status()["provider"] == original
        assert web.engine.primary_status()["retry_after_seconds"] > 172795
