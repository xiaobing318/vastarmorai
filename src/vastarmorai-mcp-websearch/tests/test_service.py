import asyncio
import time

import pytest

from vastarmorai_mcp_websearch import pages, service
from vastarmorai_mcp_websearch.network import WebError
from vastarmorai_mcp_websearch.payload import PAYLOAD_LIMIT, payload_size
from vastarmorai_mcp_websearch.service import CAPACITY, WebService


@pytest.mark.asyncio
async def test_equivalent_searches_coalesce_and_cancel_independently(monkeypatch):
    web = WebService("auto", None)
    started = asyncio.Event()
    done = asyncio.Event()
    calls = []

    async def fetch(args, provider, key):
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

    async def blocked(*args):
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

    async def search(*args):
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

    async def search(args, provider, key):
        calls.append(args)
        return {"status": outcome, "provider": provider, "results": []}

    monkeypatch.setattr(web.engine, "search", search)
    for _ in range(2):
        result = await web.call(owner, "web_search", {"query": "no matches"})
        assert result["cache"] == {"hit": False, "ttl_seconds": 0}
    assert len(calls) == 2 and not web.entries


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

    async def blocked(*args):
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

    async def search(*args):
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
