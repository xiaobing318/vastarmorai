"""Exercise actual gateway admission and forwarding with a non-buffering test upstream."""
from __future__ import annotations

import argparse
import asyncio
import gc
import io
import weakref
from pathlib import Path
from unittest.mock import patch

import httpx
import psutil

from vastarmorai_service_manager import gateway
from vastarmorai_service_manager.config import read_json

MIB = 1024 * 1024
ROUTE = "/v1/chat/completions"
CHUNK = b"x" * MIB


async def upload(size: int):
    for offset in range(0, size, MIB):
        await asyncio.sleep(0)
        yield CHUNK[:size - offset]


class Upstream(httpx.AsyncBaseTransport):
    """Hold each request before consumption so all admitted bodies coexist."""

    def __init__(self):
        self.admitted = 0
        self.ready = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()
        self.expected = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.admitted += 1
        if self.admitted == self.expected:
            self.ready.set()
        await self.release.wait()
        total = 0
        async for chunk in request.stream:
            total += len(chunk)
            await asyncio.sleep(0)
        if total != int(request.headers["content-length"]):
            raise RuntimeError("Forwarded body length differs from Content-Length")
        return httpx.Response(200, content=str(total).encode())


async def check(settings: dict) -> None:
    service = "vastarmorai-mcp-materials"
    raw = {"gateway": settings, "managedMcpServers": [
        {"id": service, "displayName": service, "url": f"/{service}/mcp", "tools": []},
    ]}
    app = gateway.create_gateway_app(raw, "http://127.0.0.1:8283", {service: "http://127.0.0.1:8284/mcp"})
    size = app.state.settings.max_model_request_body_bytes
    slots = app.state.settings.max_concurrent_model_requests
    process = psutil.Process()
    if size * slots > psutil.virtual_memory().available // 3:
        raise RuntimeError("Insufficient available RAM for this test. Reduce the test configuration.")
    active = weakref.WeakSet()

    class TrackedBody(io.BytesIO):
        def __init__(self):
            super().__init__()
            active.add(self)

    transport = Upstream()
    async with (
        httpx.AsyncClient(transport=transport) as upstream,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client,
    ):
        app.state.proxy.client = upstream
        with patch.object(gateway, "BytesIO", TrackedBody):
            for length in (size - 1, size, size + 1):
                result = await client.post(ROUTE, content=upload(length))
                print(f"bytes={length} status={result.status_code}", flush=True)
                if length > size:
                    assert result.status_code == 413
                else:
                    assert result.status_code == 200 and int(result.text) == length
            available = psutil.virtual_memory().available
            baseline = process.memory_info().rss
            print(f"available={available // MIB} MiB baseline={baseline // MIB} MiB", flush=True)
            residuals = []
            for number in (1, 2, 3):
                transport.ready.clear()
                transport.release.clear()
                transport.admitted = 0
                transport.expected = slots
                peak = baseline

                async def sample():
                    nonlocal peak
                    while True:
                        peak = max(peak, process.memory_info().rss)
                        await asyncio.sleep(0.01)

                async with asyncio.TaskGroup() as group:
                    sampler = group.create_task(sample())
                    requests = [group.create_task(client.post(ROUTE, content=upload(size))) for _ in range(slots)]
                    async with asyncio.timeout(app.state.settings.model_request_body_timeout_seconds + 10):
                        await transport.ready.wait()
                        assert len(active) == slots
                        peak = max(peak, process.memory_info().rss)
                        rejected = await client.post(ROUTE, content=upload(size))
                        assert rejected.status_code == 429
                        transport.release.set()
                        for request in requests:
                            response = await request
                            assert response.status_code == 200 and int(response.text) == size
                    sampler.cancel()
                assert transport.admitted == slots
                await asyncio.sleep(30)
                gc.collect()
                residuals.append(process.memory_info().rss)
                print(f"round={number} admitted={transport.admitted} rejected=1 peak_delta={(peak-baseline)/MIB:.1f}"
                      f" MiB rss_after_30s={residuals[-1]/MIB:.1f} MiB live_bodies={len(active)}", flush=True)
                assert not active and peak - baseline <= available / 2
            # Ignore allocator bookkeeping noise of less than one upload chunk.
            assert not all(b > a + len(CHUNK) for a, b in zip(residuals, residuals[1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "vastarmorai.json")
    asyncio.run(check(read_json(parser.parse_args().config)["gateway"]))
