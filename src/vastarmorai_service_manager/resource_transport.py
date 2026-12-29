"""Bounded streaming read of a resident model's live slot observation."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
import json
from time import monotonic, time

import httpx


_MAX_BYTES = 256 * 1024


async def read_slots(client: httpx.AsyncClient, name: str, valid: Callable[[], bool]) -> tuple[object, float, float]:
    """Date the first body bytes, but require the entire HTTP response before using them."""
    if not valid():
        raise ValueError("Slot observation expired")
    async with asyncio.timeout(1):
        async with client.stream(
            "GET", "/slots", params={"model": name, "autoload": "false"},
            headers={"Accept-Encoding": "identity"}, extensions={"live_valid": valid},
            follow_redirects=False, timeout=1,
        ) as response:
            if response.status_code != 200:
                raise httpx.HTTPStatusError("Unexpected slot response status", request=response.request,
                                            response=response)
            if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
                raise ValueError("Unexpected slot response encoding")
            size = response.headers.get("content-length")
            if size is not None and (not size.isdecimal() or int(size) > _MAX_BYTES):
                raise ValueError("Invalid slot response size")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if not chunk:
                    continue
                if not body:
                    observed, stamp = time(), monotonic()
                if len(body) + len(chunk) > _MAX_BYTES:
                    raise ValueError("Slot response too large")
                body.extend(chunk)
            if not body or size is not None and len(body) != int(size):
                raise ValueError("Incomplete slot response")
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            raise ValueError("Invalid slot response JSON") from None
        if not valid():
            raise ValueError("Slot observation expired")
        return data, observed, stamp
