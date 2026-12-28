"""Collection rate, resource budgets and transient retries without live network access."""

from contextlib import asynccontextmanager
from email.utils import formatdate

import anyio
import httpcore
import pytest

from vastarmorai_service_manager.materials_sync import fetcher
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.fetcher import BudgetExceeded, Fetcher
from vastarmorai_service_manager.materials_sync.limits import CrawlLimits


@pytest.fixture
def clock(monkeypatch):
    current = [100.]
    sleep = anyio.sleep

    async def advance(seconds):
        current[0] += seconds
        await sleep(0)

    monkeypatch.setattr(anyio, "sleep", advance)
    monkeypatch.setattr(fetcher, "monotonic", lambda: current[0])
    return current


@pytest.mark.parametrize("cap", [1, 5, 24])
async def test_admission_held_until_stream_exit_and_released_on_cancellation(monkeypatch, clock, cap):
    full = anyio.Event()
    opened = closed = 0

    @asynccontextmanager
    async def stream(*args, **kwargs):
        nonlocal opened, closed
        opened += 1
        if opened == cap:
            full.set()
        try:
            await anyio.sleep_forever()
            yield
        finally:
            closed += 1

    async with Fetcher(lambda: False, limits=CrawlLimits(8, cap)) as transport:
        monkeypatch.setattr(transport.pool, "stream", stream)
        with anyio.fail_after(3):
            async with anyio.create_task_group() as group:
                for _ in range(cap + 4):
                    group.start_soon(transport.get, ORIGIN + "/")
                await full.wait()
                await anyio.sleep(0)
                assert transport.requests == transport.in_flight == cap
                group.cancel_scope.cancel()
        assert transport.in_flight == transport.network.borrowed_tokens == 0
        assert opened == closed == transport.stats["peakInFlight"] == cap


async def test_network_retry_releases_the_only_permit_for_other_urls(monkeypatch):
    waiting = anyio.Event()
    resume = anyio.Event()
    sleep = anyio.sleep
    starts = []

    async def pause(delay):
        if delay == 1:
            waiting.set()
            await resume.wait()
        else:
            await sleep(delay)

    @asynccontextmanager
    async def stream(method, url, **kwargs):
        starts.append(url)
        if len(starts) == 1:
            raise httpcore.ReadTimeout()
        yield httpcore.Response(200, content=b"ok")

    monkeypatch.setattr(anyio, "sleep", pause)
    async with Fetcher(lambda: False, limits=CrawlLimits(8, 1)) as transport:
        monkeypatch.setattr(transport.pool, "stream", stream)
        with anyio.fail_after(3):
            async with anyio.create_task_group() as group:
                group.start_soon(transport.get, ORIGIN + "/news/")
                await waiting.wait()
                assert transport.in_flight == transport.network.borrowed_tokens == 0
                assert transport.next_start - transport.started_at < .5
                await transport.get(ORIGIN + "/")
                resume.set()
        assert starts == [ORIGIN + "/news/", ORIGIN + "/", ORIGIN + "/news/"]
        assert transport.stats["retries"] == transport.stats["timeouts"] == 1


@pytest.mark.parametrize("sequence,limit,requests,status", [
    ([502, 500, 503, 200], 5, 3, 503),
    ([None, 503, None, 200], 2, 3, None),
    ([None, 429, None, 200], 3, 4, 200),
    ([None, 200], 0, 1, None),
    ([404, 200], 3, 1, 404),
    ([403, 200], 3, 1, 403),
])
async def test_http_and_transport_retries_share_one_budget(monkeypatch, clock, sequence, limit, requests, status):
    attempts = iter(sequence)

    @asynccontextmanager
    async def stream(*args, **kwargs):
        current = next(attempts)
        if not current:
            raise httpcore.ConnectError()
        yield httpcore.Response(current, content=b"ok")

    async with Fetcher(lambda: False, limits=CrawlLimits(network_retries=limit)) as transport:
        monkeypatch.setattr(transport.pool, "stream", stream)
        if status in (200, 404):
            assert (await transport.get(ORIGIN + "/")).status == status
        else:
            with pytest.raises(ValueError, match=f"HTTP {status}" if status else "ConnectError"):
                await transport.get(ORIGIN + "/")
        assert transport.requests == requests
        assert transport.stats["retries"] == requests - 1
        assert transport.stats["networkErrors"] == sequence[:requests].count(None)


async def test_server_wait_cannot_overrun_deadline_or_be_shortened_by_a_duplicate(monkeypatch, clock):
    monkeypatch.setattr(fetcher, "time", lambda: 100.)
    assert fetcher._retry_after(formatdate(920, usegmt=True), 1) == 820
    assert fetcher._retry_after("000000000015", 0) == 15
    assert fetcher._retry_after("invalid", 2) == 4

    @asynccontextmanager
    async def stream(*args, **kwargs):
        yield httpcore.Response(429, headers=[(b"retry-after", v) for v in (b"1", b"9" * 5000, b"3")])

    async with Fetcher(lambda: False, limits=CrawlLimits(8, max_round_minutes=5)) as transport:
        monkeypatch.setattr(transport.pool, "stream", stream)
        with pytest.raises(BudgetExceeded, match="等待"):
            await transport.get(ORIGIN + "/")
        assert transport.requests == transport.requests_per_second == 1
        assert transport.next_start == transport.deadline == 400
        assert transport.stats["budgetReasons"] == ["wait"]
        assert transport.stats["retries"] == 0


async def test_wechat_rate_is_global_and_restricted_sibling_prevents_a_queued_send(monkeypatch, clock):
    starts = []
    first = anyio.Event()

    @asynccontextmanager
    async def stream(*args, **kwargs):
        starts.append(clock[0])
        if len(starts) == 2:
            first.set()
            await anyio.sleep(0)
            yield httpcore.Response(403)
        else:
            yield httpcore.Response(200, content=b"ok")

    async with Fetcher(lambda: False, limits=CrawlLimits(8, 2)) as transport:
        monkeypatch.setattr(transport.pool, "stream", stream)
        await transport.wechat_request("image1", {}, 1024)
        async with anyio.create_task_group() as group:
            group.start_soon(transport.wechat_request, "image2", {}, 1024)
            await first.wait()
            with pytest.raises(fetcher.WechatStopped):
                await transport.wechat_request("image3", {}, 1024)
        assert starts == pytest.approx([100., 100.5])
        assert transport.requests == 2


async def test_all_hops_share_the_last_request_and_deadline(monkeypatch, clock):
    @asynccontextmanager
    async def stream(*args, **kwargs):
        yield httpcore.Response(302, headers={"Location": "/news/"})

    async with Fetcher(lambda: False, limits=CrawlLimits(max_requests=100)) as transport:
        transport.requests = 99
        monkeypatch.setattr(transport.pool, "stream", stream)
        with pytest.raises(BudgetExceeded, match="次数"):
            await transport.get(ORIGIN + "/")
        assert transport.requests == 100
        assert transport.stats["redirects"] == 1
        clock[0] = transport.deadline
        with pytest.raises(BudgetExceeded, match="时间"):
            await transport.wechat_request("image", {}, 1024)
        assert transport.stats["budgetReasons"] == ["requests", "time"]


def test_http_dates_are_in_utc_even_without_an_explicit_zone(monkeypatch):
    monkeypatch.setattr(fetcher, "time", lambda: 100.)
    assert fetcher._retry_after("Thu Jan  1 00:02:03 1970", 0) == 23
    assert fetcher._retry_after("Thu, 01 Jan 1970 00:02:03 GMT", 0) == 23


async def test_last_request_does_not_sleep_before_rejecting_a_retry(monkeypatch, clock):
    @asynccontextmanager
    async def stream(*args, **kwargs):
        raise httpcore.ReadTimeout()
        yield

    async with Fetcher(lambda: False, limits=CrawlLimits(max_requests=100)) as transport:
        transport.requests = 99
        monkeypatch.setattr(transport.pool, "stream", stream)
        with pytest.raises(BudgetExceeded, match="次数"):
            await transport.get(ORIGIN + "/")
        assert clock[0] == 100 and transport.requests == 100
        assert transport.stats["timeouts"] == 1 and not transport.stats["retries"]


@pytest.mark.parametrize("case,errors,timeouts", [
    ("queued", 0, 0), ("read", 1, 1), ("backoff", 1, 0), ("inner", 1, 1),
])
async def test_wechat_item_deadline_counts_inflight_timeout_once(monkeypatch, case, errors, timeouts):
    fail_after = anyio.fail_after
    monkeypatch.setattr(anyio, "fail_after", lambda seconds: fail_after(.04 if seconds == 45 else seconds))

    @asynccontextmanager
    async def stream(*args, **kwargs):
        if case == "backoff":
            raise httpcore.ConnectError()
        if case == "inner":
            raise TimeoutError()
        await anyio.sleep_forever()
        yield

    async with Fetcher(lambda: False, limits=CrawlLimits(network_retries=0 if case == "inner" else 2)) as transport:
        monkeypatch.setattr(transport.pool, "stream", stream)
        if case == "queued":
            transport.next_start = transport.started_at + 10
        with pytest.raises(fetcher.WechatWait if case == "queued" else TimeoutError):
            await transport.wechat_request("image", {}, 1024)
        assert transport.stats["networkErrors"] == errors and transport.stats["timeouts"] == timeouts
        assert transport.in_flight == transport.network.borrowed_tokens == 0


async def test_only_main_site_originals_get_extended_transfer_time(monkeypatch, clock):
    limits = []
    fail_after = anyio.fail_after

    def observe(seconds):
        limits.append(seconds)
        return fail_after(seconds)

    @asynccontextmanager
    async def stream(*args, **kwargs):
        assert kwargs["extensions"]["timeout"]["read"] == 20
        yield httpcore.Response(200, content=b"body")

    monkeypatch.setattr(anyio, "fail_after", observe)
    async with Fetcher(lambda: False) as transport:
        monkeypatch.setattr(transport.pool, "stream", stream)
        await transport.get(ORIGIN + "/")
        await transport.get(ORIGIN + "/static/file.gif", asset=True)
        await transport.wechat_request("image", {}, 4096)
        transport.deadline = clock[0] + 10
        await transport.get(ORIGIN + "/static/file.gif", asset=True)
    assert limits == [75, 150, 45, 75, 9.5]


@pytest.mark.parametrize(("asset", "round_limit", "expected"), [
    (True, 900, [150, 150, 180, 240, 600]),
    (True, 173, [150, 150, 173, 173, 173]),
    (True, 25, [25, 25, 25, 25, 25]),
    (False, 900, [75, 75, 75, 75]),
])
async def test_transfer_time_tracks_received_original_bytes_only(monkeypatch, clock, asset, round_limit, expected):
    # Inspect the request scope directly. No network, real-time delay, or test-specific timeouts.
    periods = []
    start = None

    async def chunks():
        mb = 1024 * 1024
        for length in [mb - 1, 1, 2 * mb, *([15 * mb] if asset else [])]:
            periods.append(round(anyio.current_effective_deadline() - start, 2))
            yield b"." * length
        periods.append(round(anyio.current_effective_deadline() - start, 2))

    @asynccontextmanager
    async def stream(*args, **kwargs):
        nonlocal start
        start = anyio.current_effective_deadline() - min(150 if asset else 75, round_limit)
        assert kwargs["extensions"]["timeout"]["read"] == 20
        yield httpcore.Response(200, headers={"content-length": str((18 if asset else 3) * 1024 * 1024)},
                                content=chunks())

    async with Fetcher(lambda: False) as transport:
        transport.deadline = clock[0] + round_limit
        monkeypatch.setattr(transport.pool, "stream", stream)
        await transport.get(ORIGIN + ("/static/test.gif" if asset else "/"), asset=asset)
        assert periods == expected and transport.in_flight == 0
