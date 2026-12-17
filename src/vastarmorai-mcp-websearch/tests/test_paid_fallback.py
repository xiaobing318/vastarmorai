"""Exercise paid/anonymous routing entirely through local test adapters."""
import asyncio
from types import SimpleNamespace

import pytest

from vastarmorai_mcp_websearch import engines, paid, search
from vastarmorai_mcp_websearch.network import Response, WebError
from vastarmorai_mcp_websearch.serp import Candidate


_QUERY = {"query": "release notes", "limit": 1}
_KEY = "fixture-credential"


@pytest.fixture
def sources(monkeypatch):
    log = SimpleNamespace(now=100.0, paid=[], free=[], status=402, body=b"sensitive upstream detail")

    async def free(args):
        log.free.append(args)
        return [Candidate("https://example.org/updates", "Release notes", "Public document")], []

    async def authenticated(url, **kwargs):
        log.paid.append(url)
        if isinstance(log.status, Exception):
            raise log.status
        return Response(url, log.status, {}, log.body)

    monkeypatch.setattr(search, "time", SimpleNamespace(monotonic=lambda: log.now))
    monkeypatch.setattr(search, "_INTERVAL", 0)
    monkeypatch.setattr(paid, "fetch", authenticated)
    monkeypatch.setattr(engines, "ENGINE_CATALOG", {"public": {"scope": "general", "search": free}})
    monkeypatch.setattr(engines, "DEFAULT_AUTO_ORDER", ("public",))
    return log


@pytest.mark.parametrize("provider", paid.ENDPOINTS)
async def test_payment_failure_falls_back_once_then_recovers(sources, provider):
    engine = search.SearchEngine()
    for skip in (False, True):
        reply = await engine.search(_QUERY, provider, _KEY)
        assert reply["provider"] == "public" and reply["results"][0]["sources"] == ["public"]
        detail, = reply["failures"]
        assert detail["provider"] == provider and detail["reason"] == "insufficient_balance"
        assert ("skipped" in detail) == skip
        assert _KEY not in str(reply) and "sensitive" not in str(reply)
        assert _KEY not in str(engine.primary_status()) and "sensitive" not in str(engine.primary_status())
    assert len(sources.paid) == 1 and sources.paid[0].startswith(paid.ENDPOINTS[provider])
    assert sources.free == [search.normalize_search(_QUERY)] * 2
    assert engine.primary_status()["retry_after_seconds"] == 60
    sources.now += 60
    sources.status = 200
    sources.body = b'{"type":"search"}' if provider == "brave" else b'{"results":[]}'
    reply = await engine.search(_QUERY, provider, _KEY)
    assert reply["provider"] == provider and not reply["failures"] and not reply["results"]
    assert len(sources.paid) == len(sources.free) == 2
    assert engine.primary_status()["state"] == "available" and engine.primary_status()["last_error"] is None


@pytest.mark.parametrize("key", [None, "", "not printable", "a" * 8193])
async def test_missing_key_obeys_switch_and_eligibility(sources, key):
    for engine in (search.SearchEngine(fallback_to_free=False), search.SearchEngine(())):
        with pytest.raises(search.LocalSearchError) as error:
            await engine.search(_QUERY, "deepseek", key)
        assert error.value.code == "provider_not_configured"
    reply = await search.SearchEngine().search(_QUERY, "deepseek", key)
    assert reply["failures"][0]["code"] == "provider_not_configured"
    assert not sources.paid and len(sources.free) == 1


@pytest.mark.parametrize("status", [400, 413, 414, 422, "busy", "cancelled", "destination_blocked"])
async def test_local_policy_and_invalid_arguments_are_never_forwarded(sources, status):
    engine = search.SearchEngine()
    sources.status = WebError(status, "refused") if isinstance(status, str) else status
    with pytest.raises(WebError) as error:
        await engine.search(_QUERY, "brave", _KEY)
    assert error.value.code == (status if isinstance(status, str) else "invalid_argument")
    assert engine.primary_status()["state"] == "unknown"
    assert not sources.free and len(sources.paid) == 1


@pytest.mark.parametrize("provider", ["exa", "tavily"])
@pytest.mark.parametrize("status", [400, 413, 414, 422])
async def test_upstream_query_rejection_does_not_disclose_long_query(sources, provider, status):
    sources.status = status
    with pytest.raises(WebError) as error:
        await search.SearchEngine().search({"query": "x" * 2049}, provider, _KEY)
    assert error.value.code == "invalid_argument" and not error.value.retryable
    assert "sensitive" not in error.value.message and "xxx" not in error.value.message
    assert sources.paid == [paid.ENDPOINTS[provider]] and not sources.free


@pytest.mark.parametrize("provider,query", [
    pytest.param("deepseek", "x" * 10_001, id="deepseek"),
    pytest.param("brave", "q " * 76, id="brave-words"),
    pytest.param("brave", "汉" * 601, id="brave-chars"),
    pytest.param("perplexity", "🔍" * 2048 + "a", id="perplexity-bytes"),
])
async def test_query_limits_also_checked_before_missing_key_and_cooldown(sources, provider, query):
    engine = search.SearchEngine()
    for key in [None, _KEY]:
        if key:
            await engine.search(_QUERY, provider, key)
        with pytest.raises(WebError) as error:
            await engine.search({"query": query}, provider, key)
        assert error.value.code == "invalid_argument"
    assert len(sources.free) == len(sources.paid) == 1


@pytest.mark.parametrize("provider,query", [
    pytest.param("brave", "q " * 75, id="brave-words"),
    pytest.param("brave", "汉" * 600, id="brave-chars"),
    pytest.param("perplexity", "🔍" * 2048, id="perplexity-bytes"),
    pytest.param("tavily", "x" * 10_000, id="tavily"),
    pytest.param("exa", "x" * 10_000, id="exa"),
])
async def test_full_provider_budget_is_usable(sources, provider, query):
    sources.status = 200
    sources.body = b'{"type":"search"}' if provider == "brave" else b'{"results":[]}'
    result = await search.SearchEngine().search({"query": query}, provider, _KEY)
    assert result["provider"] == provider and not result["warnings"]
    assert len(sources.paid) == 1 and not sources.free


@pytest.mark.parametrize("status", [408, 429, 500, 503, 200, WebError("upstream_http_error", "offline", True)])
async def test_transient_and_malformed_responses_allow_immediate_retry_then_back_off(sources, status):
    engine = search.SearchEngine()
    sources.status = status
    for delay in [0, 5, 10, 20, 40, 60, 60]:
        assert (await engine.search(_QUERY, "exa", _KEY))["provider"] == "public"
        assert engine.primary_status()["retry_after_seconds"] == delay
        sources.now += delay
    assert len(sources.paid) == len(sources.free) == 7


@pytest.mark.parametrize("status", [401, 402, 403])
async def test_account_cooldown_is_bounded_and_key_rotation_resets_it(sources, status):
    engine = search.SearchEngine()
    sources.status = status
    for delay in [60, 120, 240, 300, 300]:
        await engine.search(_QUERY, "deepseek", _KEY)
        assert engine.primary_status()["retry_after_seconds"] == delay
        sources.now += delay
    await engine.search(_QUERY, "deepseek", _KEY)
    engine.set_generation(1)
    assert engine.primary_status()["state"] == "unknown"
    sources.status, sources.body = 200, b'{"results":[]}'
    assert (await engine.search(_QUERY, "deepseek", "replaced", generation=1))["provider"] == "deepseek"


@pytest.mark.parametrize("enabled", [True, False])
async def test_probe_is_exclusive_and_released_on_cancellation(monkeypatch, sources, enabled):
    engine = search.SearchEngine(fallback_to_free=enabled)
    arrived = asyncio.Event()

    async def wait(*args):
        arrived.set()
        await asyncio.Event().wait()

    async def request(expected):
        if enabled:
            result = await engine.search(_QUERY, "deepseek", _KEY)
            assert result["failures"][0].get("skipped") == expected
        else:
            with pytest.raises(WebError) as error:
                await engine.search(_QUERY, "deepseek", _KEY)
            assert error.value.code == "provider_unavailable"

    await request(None)
    await request("cooldown")
    sources.now += 60
    assert engine.primary_status()["state"] == "probe_ready"
    with monkeypatch.context() as patch:
        patch.setattr(search, "search_paid", wait)
        probe = asyncio.create_task(engine.search(_QUERY, "deepseek", _KEY))
        try:
            async with asyncio.timeout(1):
                await arrived.wait()
                assert engine.primary_status()["probing"]
                await request("probing")
                assert engine.active_requests == 1
        finally:
            probe.cancel()
            with pytest.raises(asyncio.CancelledError):
                await probe
    assert engine.active_requests == 0 and engine.primary_status()["state"] == "probe_ready"
    sources.status, sources.body = 200, b'{"results":[]}'
    assert (await engine.search(_QUERY, "deepseek", _KEY))["provider"] == "deepseek"
    assert len(sources.paid) == 2 and len(sources.free) == (3 if enabled else 0)


@pytest.mark.parametrize("rotate", [False, True])
async def test_late_failure_cannot_overwrite_newer_success(monkeypatch, sources, rotate):
    engine = search.SearchEngine()
    started = asyncio.Event()
    finish = asyncio.Event()

    async def race(provider, args, key, warnings):
        if args["query"] == "older":
            started.set()
            await finish.wait()
            raise WebError("rate_limited", "secret upstream body", True, retry_after="1234")
        return []

    monkeypatch.setattr(search, "search_paid", race)
    async with asyncio.timeout(1), asyncio.TaskGroup() as tasks:
        tasks.create_task(engine.search({"query": "older"}, "deepseek", _KEY))
        await started.wait()
        engine.set_generation(int(rotate))
        await engine.search(_QUERY, "deepseek", "replacement" if rotate else _KEY, generation=int(rotate))
        finish.set()
    assert engine.primary_status()["state"] == "available"
    assert engine.primary_status()["retry_after_seconds"] == 0


async def test_overlapping_failure_cannot_shorten_retry_after(monkeypatch, sources):
    engine = search.SearchEngine()
    started = asyncio.Event()
    second = asyncio.Event()
    finish = asyncio.Event()

    async def race(provider, args, key, warnings):
        if args["query"] == "older":
            started.set()
            await second.wait()
            raise WebError("rate_limited", "limit", True, retry_after="172800")
        second.set()
        await finish.wait()
        raise WebError("timeout", "timeout", True)

    monkeypatch.setattr(search, "search_paid", race)
    async with asyncio.timeout(1), asyncio.TaskGroup() as tasks:
        older = tasks.create_task(engine.search({"query": "older"}, "deepseek", _KEY))
        await started.wait()
        tasks.create_task(engine.search(_QUERY, "deepseek", _KEY))
        await older
        finish.set()
    assert engine.primary_status()["retry_after_seconds"] == 172800


async def test_both_failures_are_sanitized_and_retain_retryability(sources):
    async def unavailable(args):
        raise WebError("provider_unavailable", "private free issue", True)

    engines.ENGINE_CATALOG["public"]["search"] = unavailable
    with pytest.raises(WebError) as error:
        await search.SearchEngine().search(_QUERY, "deepseek", _KEY)
    assert error.value.retryable
    assert error.value.message == ("Selected provider failed (insufficient_balance). "
                                   "Free search failed (provider_unavailable).")


async def test_partial_success_keeps_the_selected_provider(sources):
    sources.status = 200
    sources.body = b'{"results":[{"title":"Release notes","url":"https://example.org/notes"}]}'
    reply = await search.SearchEngine().search({"query": "release notes"}, "deepseek", _KEY)
    assert (reply["status"], reply["provider"]) == ("partial", "deepseek")
    assert not sources.free


async def test_disabled_switch_does_not_change_direct_auto(sources):
    reply = await search.SearchEngine(fallback_to_free=False).search(_QUERY, "auto", None)
    assert reply["provider"] == "public" and not sources.paid


async def test_inapplicable_engine_skipped_even_if_enabled(sources):
    engines.ENGINE_CATALOG["public"]["scope"] = "specialized"
    with pytest.raises(paid.AccountError):
        await search.SearchEngine().search(_QUERY, "deepseek", _KEY)
    assert not sources.free


@pytest.mark.parametrize("enabled,order", [(True, ("public",)), (False, ("public",)), (True, ())])
async def test_absolute_deadlines_include_credential_time(monkeypatch, sources, enabled, order):
    engine = search.SearchEngine(order, fallback_to_free=enabled)
    start = asyncio.get_running_loop().time() - 0.7
    deadlines = []
    original = asyncio.timeout_at

    def record(stop):
        deadlines.append(round(stop - start, 3))
        return original(stop)

    monkeypatch.setattr(asyncio, "timeout_at", record)
    if enabled and order:
        await engine.search(_QUERY, "deepseek", _KEY, started_at=start)
        assert deadlines == [9, 14.9]
    else:
        with pytest.raises(WebError):
            await engine.search(_QUERY, "deepseek", _KEY, started_at=start)
        assert deadlines == [14.9] and not sources.free


async def test_hanging_primary_leaves_time_for_free_search(monkeypatch, sources):
    async def hang(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr(search, "search_paid", hang)
    engine = search.SearchEngine()
    start = asyncio.get_running_loop().time() - 8.97
    async with asyncio.timeout(1):
        result = await engine.search(_QUERY, "deepseek", _KEY, started_at=start)
    assert result["provider"] == "public" and result["failures"][0]["code"] == "timeout"
    assert not engine.active_requests


@pytest.mark.parametrize("provider", ["auto", "deepseek"])
async def test_cancelled_adapter_cannot_publish_a_late_observation(monkeypatch, sources, provider):
    entered = asyncio.Event()

    async def late(*args):
        entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            return ([], []) if provider == "auto" else []

    engines.ENGINE_CATALOG["public"]["search"] = late
    monkeypatch.setattr(search, "search_paid", late)
    engine = search.SearchEngine()
    task = asyncio.create_task(engine.search(_QUERY, provider, _KEY))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert engine.primary_status()["state"] == "unknown"
    assert engine.engine_states["public"]["state"] == "unknown"
    assert not engine.active_requests


@pytest.mark.parametrize("enabled,order", [(False, ("public",)), (True, ())])
async def test_stalled_primary_without_fallback_records_consecutive_timeouts(monkeypatch, sources, enabled, order):
    from vastarmorai_mcp_websearch.service import WebService

    attempts = 0

    async def hang(*args):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            await asyncio.Future()
        return []

    monkeypatch.setattr(search, "_DEADLINE", 0.2)
    monkeypatch.setattr(search, "search_paid", hang)
    web = WebService("deepseek", _KEY, order, fallback_to_free=enabled)
    for _ in range(3):
        with pytest.raises(WebError) as caught:
            await web.call(object(), "web_search", _QUERY)
        assert caught.value.code == "timeout"
    assert web.status()["primary"]["state"] == "cooling_down"
    assert web.status()["provider"]["last_outcome"] == "timeout"
    assert attempts == 2 and not sources.free
    sources.now += 5
    assert (await web.call(object(), "web_search", _QUERY))["provider"] == "deepseek"
    assert web.status()["primary"]["state"] == "available"


async def test_free_url_limit_filters_only_engines_that_cannot_fit_the_whole_query(monkeypatch):
    prefix = "https://www.bing.com/search?q="
    query = "x" * (8192 - len(prefix))
    requests = []

    async def fetch(url, **kwargs):
        requests.append(url)
        return Response(url, 200, {}, b'<div id="b_no"></div>')

    monkeypatch.setattr(search, "fetch", fetch)
    engine = search.SearchEngine(("naver", "bing-web"))
    result = await engine.search({"query": query}, "auto", None)
    assert result["provider"] == "bing-web" and result["status"] == "ok"
    with pytest.raises(WebError) as error:
        await engine.search({"query": query + "x"}, "auto", None)
    assert error.value.code == "invalid_argument"
    assert requests == [prefix + query]


@pytest.mark.parametrize("provider,length", [("tavily", 1000), ("deepseek", 10_000)])
async def test_url_expansion_rejected_before_rate_accounting_or_fallback(monkeypatch, provider, length):
    async def unexpected(*args, **kwargs):
        pytest.fail("oversize query sent to a free engine")

    async def balance(*args, **kwargs):
        raise paid.AccountError("insufficient_balance", "payment required", "")

    monkeypatch.setattr(search, "fetch", unexpected)
    monkeypatch.setattr(search, "search_paid", balance)
    engine = search.SearchEngine(("bing-web", "naver"))
    query = {"query": "汉" * length}
    with pytest.raises(WebError) as caught:
        await engine.search(query, "auto", None)
    assert caught.value.code == "invalid_argument"
    with pytest.raises(paid.AccountError):
        await engine.search(query, provider, _KEY)
    assert all(not pacer.starts for pacer in engine._pacers.values())
    assert all(record["state"] == "unknown" for record in engine.engine_states.values())


@pytest.mark.parametrize("enabled", [False, True])
async def test_slow_transport_cleanup_cannot_delay_timeout_or_free_chain(monkeypatch, sources, enabled):
    from vastarmorai_mcp_websearch import service

    cleaning, release = asyncio.Event(), asyncio.Event()

    async def stalled(*args):
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cleaning.set()
            await release.wait()
            return []

    monkeypatch.setattr(search, "search_paid", stalled)
    monkeypatch.setattr(search, "_PRIMARY_BUDGET", 0.05)
    monkeypatch.setattr(search, "_DEADLINE", 0.25)
    monkeypatch.setattr(service, "CAPACITY", 1)
    web = service.WebService("deepseek", _KEY, fallback_to_free=enabled)
    try:
        if enabled:
            result = await web.call(object(), "web_search", _QUERY)
            assert result["provider"] == "public" and result["failures"][0]["code"] == "timeout"
        else:
            with pytest.raises(WebError) as failure:
                await web.call(object(), "web_search", _QUERY)
            assert failure.value.code == "timeout" and not sources.free
            assert web.status()["provider"]["last_outcome"] == "timeout"
        await asyncio.wait_for(cleaning.wait(), 1)
        assert web.status()["primary"]["last_error"] == "timeout"
        assert web.upstream == 1 and not web.pending
        with pytest.raises(WebError) as busy:
            await web.call(object(), "web_search", _QUERY)
        assert busy.value.code == "busy"
    finally:
        release.set()
        async with asyncio.timeout(1):
            while web.upstream:
                await asyncio.sleep(0)
    assert web.status()["primary"]["last_error"] == "timeout"
