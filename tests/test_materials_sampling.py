"""用内存中的 HTTP 响应验证实站采样工具，不接触外网或用户配置。"""
from contextlib import asynccontextmanager
from hashlib import sha256
import json

import anyio
import httpcore
import pytest

from tests import materials_sampling as sampling
from vastarmorai_service_manager.materials_sync import fetcher


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    data = [b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\nraw-body"] * 24
    backend = httpcore.AsyncMockBackend(data)
    monkeypatch.setattr(fetcher, "public_connection_pool",
                        lambda **opts: httpcore.AsyncConnectionPool(network_backend=backend, **opts))
    now = 100.0
    sleep = anyio.sleep

    async def advance(seconds):
        nonlocal now
        now += seconds
        await sleep(0)

    monkeypatch.setattr(anyio, "sleep", advance)
    monkeypatch.setattr(fetcher, "monotonic", lambda: now)
    monkeypatch.setattr(sampling, "monotonic", lambda: now)


async def test_interleaved_groups_use_identical_samples_and_report_real_streams(capsys, monkeypatch):
    # This fixture exercises the HTTP backend independently of page templates and file signatures.
    monkeypatch.setattr(sampling.engine, "_parse", lambda url, body: (None, sampling.engine.Blob(body)))
    monkeypatch.setattr(sampling.assets, "_mime", lambda url, body: "application/octet-stream")
    groups = list("ACDEFG")
    assert await sampling.run(groups, 2, False) == 0
    output = capsys.readouterr().out
    assert "raw-body" not in output
    rows = [json.loads(line) for line in output.splitlines()]
    rounds = [row for row in rows if row["event"] == "round"]
    assert [row["group"] for row in rounds] == groups + groups[1:] + groups[:1]
    for result in rounds:
        assert result["complete"] and result["success"] == result["requests"] == 24
        assert 0 < result["peakInFlight"] <= sampling.GROUPS[result["group"]].max_in_flight
        assert result["bytes"] == 24 * 8 and result["retries"] == 0
        assert result["pages"]["repeat"]["n"] == result["pages"]["first"]["n"] == 9
        entries = [row for row in rows if row["event"] == "sample" and row["group"] == result["group"]
                   and row["round"] == result["round"]]
        assert [row["path"] for row in sorted(entries, key=lambda row: row["index"])] == [
            *sampling.PAGES, *sampling.GIFS, *sampling.ORIGINALS, *sampling.PAGES]
        assert all(row["sha256"] == sha256(b"raw-body").hexdigest() for row in entries)
        first = min((row["attempts"][0] for row in entries), key=lambda a: a["offset"])
        assert first["tcpConnected"] <= first["tlsReady"] <= first["sent"] <= first["headers"]
        assert first["headers"] <= first["firstByte"] <= first["lastByte"] <= first["seconds"]
        assert first["remainingBytes"] == 0
        assert "maxChunkGap" not in first and "waitAfterLastByte" not in first
    for row in rows:
        if row["event"] == "summary":
            assert row["completeRounds"] == 2 and row["pages"]["repeat"]["n"] == 18


async def test_chunk_gap_excludes_first_byte_wait_and_empty_chunks(monkeypatch):
    async def chunks():
        for delay, chunk in ((9, b"GIF"), (2, b""), (3, b"89a"), (1, b"ok")):
            await anyio.sleep(delay)
            yield chunk

    @asynccontextmanager
    async def stream(self, method, url, **kwargs):
        yield httpcore.Response(200, content=chunks())

    monkeypatch.setattr(httpcore.AsyncConnectionPool, "stream", stream)
    monkeypatch.setattr(sampling, "GIFS", sampling.GIFS[:1])
    result, (row,) = await sampling.measure("D", 1, True)
    assert result["complete"]
    attempt, = row["attempts"]
    assert (attempt["firstByte"], attempt["lastByte"], attempt["maxChunkGap"]) == (9, 15, 5)
    assert "waitAfterLastByte" not in attempt


@pytest.mark.parametrize(("group", "retries"), [("A", 2), ("E", 3)])
async def test_gif_partial_transfers_preserve_retry_budget_and_received_bytes(monkeypatch, capsys, group, retries):
    async def partial():
        for _ in range(5):
            yield b"x"
            await anyio.sleep(15)
        raise TimeoutError

    @asynccontextmanager
    async def stream(self, method, url, *, headers, extensions):
        assert method == "GET" and extensions["timeout"]["read"] == 20
        body = partial() if url.endswith(sampling.GIFS[0]) else b"GIF89aok"
        yield httpcore.Response(200, headers={"Content-Length": "8"}, content=body)

    monkeypatch.setattr(httpcore.AsyncConnectionPool, "stream", stream)
    result, rows = await sampling.measure(group, 1, True)
    assert result["success"] == 2 and not result["complete"]
    assert result["requests"] == 3 + retries and result["timeouts"] == retries + 1
    assert result["retries"] == retries and result["bytes"] == 16 + 5 * (retries + 1)
    failed, = [row for row in rows if "error" in row]
    assert [a["retry"] for a in failed["attempts"]] == [False] + [True] * retries
    for attempt in failed["attempts"]:
        assert attempt["error"] == "TimeoutError" and attempt["status"] == 200
        assert attempt["bytes"] == 5 and attempt["remainingBytes"] == 3
        assert attempt["lastByte"] < attempt["seconds"] and attempt["seconds"] >= 75
        assert attempt["maxChunkGap"] >= 15
        assert attempt["waitAfterLastByte"] == attempt["seconds"] - attempt["lastByte"]
    events = [json.loads(line)["event"] for line in capsys.readouterr().out.splitlines()]
    assert "progress" in events and events.count("attemptError") == retries + 1


async def test_redirects_are_budgeted_and_checked_by_the_fetcher(monkeypatch):
    @asynccontextmanager
    async def stream(self, method, url, **kwargs):
        assert url.startswith(sampling.ORIGIN + "/")
        if url.endswith(sampling.GIFS[0]):
            yield httpcore.Response(302, headers={"Location": sampling.GIFS[1]})
        elif url.endswith(sampling.GIFS[2]):
            yield httpcore.Response(302, headers={"Location": "https://example.invalid/elsewhere.gif"})
        else:
            yield httpcore.Response(200, content=b"GIF89aok")

    monkeypatch.setattr(httpcore.AsyncConnectionPool, "stream", stream)
    result, rows = await sampling.measure("D", 1, True)
    assert result["requests"] == 4 and result["redirects"] == 1 and result["retries"] == 0
    assert result["success"] == 2 and not result["complete"]
    redirected, = [row for row in rows if row["path"] == sampling.GIFS[0]]
    assert [attempt["status"] for attempt in redirected["attempts"]] == [302, 200]


@pytest.mark.parametrize("status", [429, 503])
async def test_throttling_cancels_queued_samples_but_preserves_fetcher_backoff(monkeypatch, capsys, status):
    calls = []

    @asynccontextmanager
    async def stream(self, method, url, **kwargs):
        calls.append((url, sampling.monotonic()))
        if len(calls) == 1:
            yield httpcore.Response(status, headers={"Retry-After": "7"})
        else:
            yield httpcore.Response(200, content=b"GIF89aok")

    monkeypatch.setattr(httpcore.AsyncConnectionPool, "stream", stream)
    assert await sampling.run(["A", "G"], 3, False) == 1
    assert len(calls) == 2 and calls[0][0] == calls[1][0] and calls[1][1] - calls[0][1] >= 7
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    result, = [row for row in rows if row["event"] == "round"]
    assert result["group"] == "A" and result["stopped"] == f"HTTP {status}"
    assert result[f"http{status}"] == result["retries"] == 1 and not result["complete"]


async def test_budget_exhaustion_marks_the_measurement_incomplete(monkeypatch):
    monkeypatch.setattr(fetcher, "_ROUND_BYTES", 1)
    result, rows = await sampling.measure("A", 1, True)
    assert result["budgetReasons"] == ["bytes"] and result["stopped"] == "budget"
    assert not result["complete"] and result["success"] == 0
    assert all("sha256" not in row for row in rows)


@pytest.mark.parametrize("body", [b"", b"<html>soft error</html>"])
async def test_http_ok_does_not_qualify_unverified_samples(monkeypatch, body):
    @asynccontextmanager
    async def stream(*args, **kwargs):
        yield httpcore.Response(200, content=body)

    monkeypatch.setattr(httpcore.AsyncConnectionPool, "stream", stream)
    result, rows = await sampling.measure("D", 1, False)
    assert result["httpSuccess"] == 24 and result["success"] == 0
    assert not result["complete"] and result["pages"]["repeat"]["n"] == 0
    assert all("error" in row and "sha256" not in row for row in rows)


async def test_redirect_cannot_replace_news_with_catalog_or_spreadsheet_with_image(monkeypatch):
    @asynccontextmanager
    async def stream(self, method, url, **kwargs):
        if url.endswith("News11.html"):
            yield httpcore.Response(302, headers={"Location": "/news/"})
        elif url.endswith(".xlsx"):
            yield httpcore.Response(302, headers={"Location": sampling.GIFS[0]})
        else:
            yield httpcore.Response(200, content=b"GIF89aok")

    monkeypatch.setattr(httpcore.AsyncConnectionPool, "stream", stream)
    monkeypatch.setattr(sampling.engine, "_parse", lambda url, body: (None, sampling.engine.Blob(body)))
    result, rows = await sampling.measure("E", 1, False)
    assert not result["complete"] and result["httpSuccess"] == 24 and result["success"] == 21
    assert {r["path"] for r in rows if "error" in r} == {sampling.PAGES[5], sampling.ORIGINALS[0]}
