import asyncio
import threading
import time

import pytest

from vastarmorai_mcp_websearch import engines, pages, service
from vastarmorai_mcp_websearch.network import WebError
from vastarmorai_mcp_websearch.payload import PAYLOAD_LIMIT, payload_size
from vastarmorai_mcp_websearch.service import CAPACITY, WebService


@pytest.mark.asyncio
async def test_oversized_auto_url_rejected_before_cache_and_upstream_slot(monkeypatch):
    web = WebService("auto", None)
    web.upstream = CAPACITY  # All slots may still be held by retiring transports.
    monkeypatch.setattr(web, "_cached", lambda key: pytest.fail("invalid query reached cache"))
    with pytest.raises(WebError) as error:
        await web.call(object(), "web_search", {"query": "汉" * 1000})
    assert error.value.code == "invalid_argument"
    assert not web.pending and not web._issued and not web.active_calls


@pytest.mark.asyncio
async def test_equivalent_searches_coalesce_and_cancel_independently(monkeypatch):
    web = WebService("auto", None)
    started = asyncio.Event()
    done = asyncio.Event()
    calls = []

    async def fetch(args, provider, key, **kwargs):
        calls.append(args)
        started.set()
        await done.wait()
        return {"provider": "bing", "status": "ok", "results": [{"url": "https://example.org"}]}

    monkeypatch.setattr(web.engine, "search", fetch)
    owner = object()
    query = {"query": " P y ", "domains": ["EXAMPLE.org"], "language": "ZH-CN"}
    first = asyncio.create_task(web.call(owner, "web_search", query))
    await started.wait()
    second = asyncio.create_task(web.call(owner, "web_search", {"query": "P    y", "domains": ["example.org"],
                                                               "language": "zh-cn"}))
    await asyncio.sleep(0)
    assert web.status()["search_waiters"] == 2 and web.upstream == 1
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert web.upstream == 1
    done.set()
    fresh = await second
    cached = await web.call(owner, "web_search", query)
    assert not fresh["cache"]["hit"] and cached["cache"]["hit"]
    assert fresh["results"] == cached["results"] and len(calls) == 1
    assert web.status()["provider"]["state"] == "available"
    assert not web.pending and not web.upstream
    web.close_session(owner)
    assert not web.entries and not web.cache_bytes


@pytest.mark.asyncio
async def test_outbound_capacity_and_cleanup_on_cancellation(monkeypatch):
    web = WebService("auto", None)
    owner = object()
    started = asyncio.Event()

    async def blocked(*args, **kwargs):
        if web.upstream == CAPACITY:
            started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(web.engine, "search", blocked)
    tasks = [asyncio.create_task(web.call(owner, "web_search", {"query": str(i)})) for i in range(CAPACITY)]
    try:
        await asyncio.wait_for(started.wait(), 2)
        with pytest.raises(WebError) as caught:
            await web.call(owner, "web_open", {"url": "https://example.org/"})
        assert caught.value.code == "busy"
    finally:
        for job in tasks:
            job.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.sleep(0)
    assert not web.upstream and not web.pending
    assert web.active_calls == 0


@pytest.mark.asyncio
async def test_temporary_failure_is_reported_and_can_be_retried(monkeypatch):
    web = WebService("auto", None)
    owner = object()
    attempts = 0

    async def search(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise WebError("provider_unavailable", "Search sources are unavailable.", True)
        return {"status": "ok", "provider": "duckduckgo", "results": []}

    monkeypatch.setattr(web.engine, "search", search)
    with pytest.raises(WebError):
        await web.call(owner, "web_search", {"query": "sample"})
    assert web.status()["provider"]["state"] == "unavailable" and not web.entries
    empty = await web.call(owner, "web_search", {"query": "sample"})
    assert empty["status"] == "ok" and empty["results"] == [] and attempts == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["ok", "partial"])
async def test_paid_empty_results_are_not_cached(monkeypatch, outcome):
    web = WebService("brave", "fixture-key")
    owner = object()
    calls = []

    async def search(args, provider, key, **kwargs):
        calls.append(args)
        return {"status": outcome, "provider": provider, "results": []}

    monkeypatch.setattr(web.engine, "search", search)
    for _ in range(2):
        result = await web.call(owner, "web_search", {"query": "no matches"})
        assert result["cache"] == {"hit": False, "ttl_seconds": 0}
    assert len(calls) == 2 and not web.entries


@pytest.mark.asyncio
async def test_key_rotation_isolates_pending_workers_cache_and_last_observation(monkeypatch):
    current = "previous-secret"
    web = WebService("deepseek", lambda _: current)
    owner, query = object(), {"query": "example"}
    entered, release = asyncio.Event(), asyncio.Event()
    generations = []

    async def search(args, provider, key, *, generation, started_at):
        generations.append(generation)
        if key == "previous-secret":
            entered.set()
            await release.wait()
            return {"status": "partial", "provider": provider, "results": [{"title": "old"}]}
        assert key == "current-secret"
        return {"status": "ok", "provider": provider, "results": [{"title": "new"}]}

    monkeypatch.setattr(web.engine, "search", search)
    pending = [asyncio.create_task(web.call(owner, "web_search", query)) for _ in range(2)]
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert web.status()["search_waiters"] == 2
        current = "current-secret"
        fresh = await web.call(owner, "web_search", query)
        assert not fresh["cache"]["hit"] and fresh["results"][0]["title"] == "new"
        assert len(generations) == 2 and generations[1] > generations[0]
    finally:
        release.set()
        old = await asyncio.gather(*pending)
    assert all(item["cache"]["ttl_seconds"] == 0 for item in old)
    cached = await web.call(owner, "web_search", query)
    assert cached["cache"]["hit"] and cached["results"] == fresh["results"]
    assert web.status()["provider"]["last_outcome"] == "ok"
    assert "secret" not in repr(web.entries) and len(web.entries) == 1
    assert not web.pending and web.active_calls == web.upstream == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_abandoned_read_never_leaks_a_slot_or_consumes_a_new_key(monkeypatch, cancel):
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()
    reads, sent = [], []

    def read(provider):
        reads.append(provider)
        if len(reads) == 1:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(3)
            return "abandoned"
        return "rotated"

    async def search(args, provider, key, **kwargs):
        sent.append(key)
        return {"status": "ok", "provider": provider, "results": []}

    web = WebService("brave", read)
    monkeypatch.setattr(web.engine, "search", search)
    monkeypatch.setattr(service, "KEY_TIMEOUT", 0.1)
    owner = object()
    request = asyncio.create_task(web.call(owner, "web_search", {"query": "example"}))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        if cancel:
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
        else:
            status = await web.call(owner, "web_search_status", {})
            assert status["settings"]["readiness_reason"] == "key_file_error"
            with pytest.raises(WebError) as error:
                await request
            assert error.value.code == "key_file_error"
        assert web.active_calls == web.upstream == 0 and not web.pending
        assert (await web.call(owner, "web_search_status", {}))["settings"]["readiness_reason"] == "key_file_error"
        with pytest.raises(WebError) as error:
            await web.call(owner, "web_search", {"query": "example"})
        assert error.value.code == "key_file_error" and not sent
        assert reads == ["brave"]
    finally:
        release.set()
        await asyncio.gather(request, return_exceptions=True)
        async with asyncio.timeout(2):
            while web._reading:
                await asyncio.sleep(0)
    assert web._generation == 0
    monkeypatch.setattr(service, "KEY_TIMEOUT", 1.0)
    await web.call(owner, "web_search", {"query": "example"})
    assert sent == ["rotated"] and web._generation == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,invalid", [
    pytest.param("deepseek", "x" * 10_001, id="common"),
    pytest.param("tavily", "x" + " " * 10_000, id="before-whitespace-folding"),
    pytest.param("exa", "x\ud800", id="isolated-surrogate"),
    pytest.param("perplexity", "汉" * 2731, id="utf8-bytes"),
    pytest.param("brave", "x" * 601, id="provider-limit"),
])
async def test_validation_precedes_key_lookup_and_read_time_is_included(monkeypatch, provider, invalid):
    starts = []
    loop = asyncio.get_running_loop()

    def read(provider):
        starts.append(loop.time())
        return "credential"

    async def search(args, provider, key, *, generation, started_at):
        assert started_at <= starts[0] <= loop.time()
        return {"status": "ok", "provider": provider, "results": []}

    web = WebService(provider, read)
    monkeypatch.setattr(web.engine, "search", search)
    with pytest.raises(WebError) as error:
        await web.call(object(), "web_search", {"query": invalid})
    assert error.value.code == "invalid_argument" and not starts
    await web.call(object(), "web_search", {"query": "x" * 129})
    assert len(starts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("credential", [None, "example-key"])
async def test_session_close_during_shared_key_read_cancels_only_its_callers(monkeypatch, credential):
    loop = asyncio.get_running_loop()
    started, release = asyncio.Event(), threading.Event()
    sent = []

    def read(provider):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(3)
        return credential

    async def fetch(*args, **kwargs):
        sent.append(args)
        return {"status": "ok", "provider": "fixture", "results": [{"title": "late"}]}

    web = WebService("deepseek", read)
    monkeypatch.setattr(web.engine, "search", fetch)
    owner = object()
    closed = [asyncio.create_task(web.call(owner, "web_search", {"query": "example"})),
              asyncio.create_task(web.call(owner, "web_search_status", {}))]
    other = asyncio.create_task(web.call(object(), "web_search_status", {}))
    try:
        await asyncio.wait_for(started.wait(), 1)
        web.close_session(owner)
        results = await asyncio.wait_for(asyncio.gather(*closed, return_exceptions=True), 1)
        assert all(isinstance(result, asyncio.CancelledError) for result in results)
        assert not other.done()
    finally:
        release.set()
        await asyncio.gather(*closed, other, return_exceptions=True)
    assert other.result()["settings"]["provider_ready"] is bool(credential)
    assert not sent and not web._owners and not web.pending and not web.entries
    assert not web.active_calls and not web.upstream and web._reading is None


@pytest.mark.asyncio
async def test_per_caller_deadline_preserves_another_waiter(monkeypatch):
    web = WebService("auto", None)
    owner = object()
    args = {"query": "example"}
    loop = asyncio.get_running_loop()
    release = asyncio.Event()
    sent = []

    async def fetch(*args, **kwargs):
        sent.append(args)
        await release.wait()
        return {"status": "ok", "provider": "fixture", "results": [{"title": "live"}]}

    monkeypatch.setattr(web.engine, "search", fetch)
    monkeypatch.setattr(service.search, "_DEADLINE", 2)
    first = asyncio.create_task(web.call(owner, "web_search", args, started_at=loop.time() - 1.9))
    second = asyncio.create_task(web.call(owner, "web_search", args))
    try:
        with pytest.raises(WebError) as error:
            await asyncio.wait_for(first, 1)
        assert error.value.code == "timeout" and not second.done()
        assert web.status()["search_waiters"] == web.upstream == 1
        assert not web.entries and web.status()["provider"]["state"] == "unknown"
    finally:
        release.set()
        await asyncio.gather(first, second, return_exceptions=True)
    assert second.result()["results"] == [{"title": "live"}] and len(sent) == 1
    assert (await web.call(owner, "web_search", args))["cache"]["hit"]
    assert not web._owners and not web.active_calls and not web.upstream and not web.pending


@pytest.mark.asyncio
@pytest.mark.parametrize("late", ["result", "error"])
async def test_last_timeout_keeps_worker_slot_until_cleanup_without_late_observations(monkeypatch, late):
    web = WebService("auto", None)
    owner = object()
    args = {"query": "example"}
    cancelled, release = asyncio.Event(), asyncio.Event()

    async def fetch(*args, **kwargs):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            await release.wait()
        if late == "error":
            raise WebError("provider_unavailable", "Late failure")
        return {"status": "ok", "provider": "fixture", "results": [{"title": "late"}]}

    monkeypatch.setattr(service, "CAPACITY", 1)
    monkeypatch.setattr(service.search, "_DEADLINE", 0.08)
    monkeypatch.setattr(web.engine, "search", fetch)
    try:
        with pytest.raises(WebError) as expired:
            await asyncio.wait_for(web.call(owner, "web_search", args), 1)
        assert expired.value.code == "timeout"
        await asyncio.wait_for(cancelled.wait(), 1)
        assert web.upstream == len(web._retiring) == 1
        assert not web.pending and not web._owners and not web.active_calls
        with pytest.raises(WebError) as busy:
            await web.call(owner, "web_search", args)
        assert busy.value.code == "busy"
    finally:
        release.set()
        async with asyncio.timeout(1):
            while web._retiring:
                await asyncio.sleep(0)
    assert not web.upstream and not web.entries and not web.cache_bytes
    assert web.status()["provider"]["state"] == "unknown"


@pytest.mark.asyncio
async def test_expired_request_and_failed_fallback_do_not_claim_a_paid_call(monkeypatch):
    reads, free_calls = [], []
    monkeypatch.setattr(engines, "ENGINE_CATALOG", {"fixture": {"scope": "general"}})
    web = WebService("deepseek", lambda provider: reads.append(provider), ("fixture",))
    args = {"query": "example"}

    async def failed(name, args):
        free_calls.append(name)
        raise WebError("provider_unavailable", "Free source unavailable")

    monkeypatch.setattr(engines, "search_variant", failed)
    with pytest.raises(WebError) as expired:
        await web.call(object(), "web_search", args, started_at=asyncio.get_running_loop().time() - 20)
    assert expired.value.code == "timeout" and not reads
    with pytest.raises(WebError):
        await web.call(object(), "web_search", args)
    assert reads == ["deepseek"] and free_calls == ["fixture"]
    assert web.status()["provider"]["last_provider"] is None
    assert web.status()["provider"]["last_outcome"] == "provider_unavailable"


def test_global_cache_item_byte_and_time_limits(monkeypatch):
    web = WebService("auto", None)
    clock = time.monotonic()
    monkeypatch.setattr(service, "MAX_ENTRIES", 2)
    monkeypatch.setattr(service, "MAX_BYTES", 300)
    owner = object()
    keys = [(owner, "page", str(i)) for i in range(3)]
    for key in keys:
        web._store(key, "page", 17, 10)
    assert list(web.entries) == keys[1:]
    web._store(keys[0], "big", 290, 10)
    assert web._cached(keys[0]) is None
    monkeypatch.setattr(time, "monotonic", lambda: clock + 11)
    assert web._cached(keys[1]) is None and web._cached(keys[2]) is None
    assert web.cache_bytes == 0


@pytest.mark.asyncio
async def test_business_capacity_limits_waiters_even_with_one_upstream(monkeypatch):
    web = WebService("auto", None)
    owner = object()
    started = asyncio.Event()

    async def blocked(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(web.engine, "search", blocked)
    args = {"query": "shared"}
    tasks = [asyncio.create_task(web.call(owner, "web_search", args)) for _ in range(CAPACITY)]
    try:
        await asyncio.wait_for(started.wait(), 2)
        status = await web.call(owner, "web_search_status", {})
        assert status["active_calls"] == status["search_waiters"] == CAPACITY
        assert status["active_upstream"] == 1
        with pytest.raises(WebError) as rejected:
            await web.call(owner, "web_search", args)
        assert rejected.value.code == "busy" and rejected.value.retryable
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.sleep(0)
    assert web.active_calls == web.upstream == 0 and not web.pending


@pytest.mark.asyncio
async def test_search_budget_includes_cache_and_keeps_ranked_prefix(monkeypatch):
    web = WebService("auto", None)
    owner = object()
    rows = [{"title": "🔍" * 512, "snippet": "🔍" * 2048,
             "url": f"https://example.org/{i}/" + "x" * 4000, "sources": ["bing"], "published_at": None}
            for i in range(20)]

    async def search(*args, **kwargs):
        return {"contract_version": 1, "status": "ok", "provider": "bing", "results": list(rows)}

    monkeypatch.setattr(web.engine, "search", search)
    fresh = await web.call(owner, "web_search", {"query": "sample", "limit": 20})
    cached = await web.call(owner, "web_search", {"query": "sample", "limit": 20})
    count = len(fresh["results"])
    assert 0 < count < 20 and fresh["results"] == cached["results"] == rows[:count]
    assert fresh["truncated"] and cached["cache"]["hit"]
    assert max(payload_size(fresh), payload_size(cached)) <= PAYLOAD_LIMIT
    assert payload_size({**fresh, "results": rows[:count + 1]}) > PAYLOAD_LIMIT


@pytest.mark.asyncio
async def test_page_just_under_budget_before_cache_resumes_at_first_omitted_line():
    web = WebService("auto", None)
    owner = object()
    lines = ["界" * 1000] * 81
    def snapshot(last):
        return pages.Snapshot("https://example.org/", "title", "2026-01-02T00:00:00Z",
                              (*lines, last), (), False, False, 400_000)

    # Fill the final line so the response fits by exactly one byte before the
    # cache object is attached. Every extracted line still fits the 1000 char cap.
    padding = PAYLOAD_LIMIT - 1 - payload_size(snapshot("").read("id"))
    assert 0 < padding < 2998
    last = "界" * (padding // 3) + "x" * (padding % 3)
    page = snapshot(last)
    assert payload_size(page.read("id")) == PAYLOAD_LIMIT - 1
    web._store((owner, "page", "id"), page, page.size_bytes, 60)
    returned = await web.call(owner, "web_open", {"page_id": "id"})
    assert returned["truncated"] and returned["cache"]["hit"] and payload_size(returned) <= PAYLOAD_LIMIT
    assert returned["next_start_line"] == len(lines) + 1
    next_page = await web.call(owner, "web_open", {"page_id": "id", "start_line": returned["next_start_line"]})
    assert next_page["lines"] == [{"line": len(lines) + 1, "text": last}]
