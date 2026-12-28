"""Read the gateway's bounded, anonymous activity list on the sampler thread."""
from __future__ import annotations

import asyncio

from .session_live_ipc import LivePeer


def recent_requests(host: str, port: int, record: dict, secret: str) -> list[dict] | None:
    async def collect():
        # The admin listener has its own event loop and must keep its own client.
        peer = LivePeer(host, port, record, secret)
        try:
            return await peer.recent_requests()
        finally:
            await peer.close()

    return asyncio.run(collect())
