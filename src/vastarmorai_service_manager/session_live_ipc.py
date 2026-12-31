"""Read the live hub through an established connection to this run's gateway."""
from __future__ import annotations

import asyncio
import json

import httpx
import psutil

from .admin_auth import AdminError
from .analytics_sampler import _owned_connection
from .gateway_health import read_health


LIVE_READ_PATH = "/vastarmorai/internal/session-live/read"
ACTIVITY_PATH = "/vastarmorai/internal/business-activity"
WAVE_HEADER = "X-Vastarmor-Inference-Wave"
SPARE_HEADER = "X-Vastarmor-Idle-Slot-Model"
LEASE_HEADER = "X-Vastarmor-Inference-Lease"
RECENT_REQUESTS_PATH = "/vastarmorai/internal/recent-requests"
RECENT_LIMIT = 20
RECENT_FIELDS = ("route", "status", "outcome", "durationMs", "requestBytes", "responseBytes")
LIVE_KEY_HEADER = "X-Vastarmor-Live-Key"
MAX_REPLY = 8 * 1024 * 1024
_PUBLIC_ERRORS = {
    (400, "invalid_live_query"),
    (404, "session_not_found"),
    (409, "archive_format_unsupported"),
    (429, "live_busy"),
    (503, "live_unavailable"),
}


def _valid_summary(row: dict) -> bool:
    # Reject the whole sample on a schema mismatch. No free-form strings or
    # caller-controlled fields may pass through to an administrator's browser.
    return (
        isinstance(row, dict) and row.keys() == {"at", *RECENT_FIELDS}
        and row["route"] in ("mcp", "llama_completion", "llama_embedding", "llama_other")
        and row["outcome"] in ("complete", "incomplete", "error", "cancelled", "client_disconnected")
        and ((type(row["status"]) is int and 100 <= row["status"] <= 599)
             or (row["status"] is None and row["outcome"] != "complete" and row["responseBytes"] == 0))
        and type(row["at"]) in (int, float) and 0 <= row["at"] < 253402300800
        and type(row["durationMs"]) in (int, float) and 0 <= row["durationMs"] < 2**53
        and all(type(row[key]) is int and 0 <= row[key] < 2**53 for key in ("requestBytes", "responseBytes"))
    )


class LivePeer:
    def __init__(self, host: str, port: int, record: dict, secret: str):
        if host == "localhost":
            host = "127.0.0.1"
        if host not in {"127.0.0.1", "::1"} or type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Expected a managed gateway loopback endpoint")
        self._record = {key: record[key] for key in ("pid", "createTime", "executablePath")}
        self._address = (host, port)
        self._url = httpx.URL(scheme="http", host=host, port=port, path=LIVE_READ_PATH)
        self._secret = secret
        self._client = httpx.AsyncClient(
            trust_env=False, follow_redirects=False, timeout=httpx.Timeout(15, connect=2, pool=2),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )

    async def _verify_connection(self, event: str, info: dict) -> None:
        # The trace fires after acquiring the socket and before any HTTP bytes
        # are written. Reused keep-alive sockets retain the verified peer.
        if event != "connection.connect_tcp.complete":
            return
        stream = info["return_value"]
        try:
            local = stream.get_extra_info("client_addr")
            peer = stream.get_extra_info("server_addr")
            if local and peer and peer[:2] == self._address:
                for _ in range(3):
                    if await asyncio.to_thread(_owned_connection, self._record, local[:2], peer[:2]):
                        return
                    await asyncio.sleep(.01)
            raise AdminError(503, "live_unavailable")
        except BaseException:
            await stream.aclose()
            raise

    async def read(self, query: dict) -> dict:
        # A newly constructed internal request deliberately has no browser
        # headers, query string, cookie jar or caller-controlled destination.
        try:
            request = httpx.Request(
                "POST", self._url, content=json.dumps(query, ensure_ascii=True, allow_nan=False).encode("ascii"),
                headers={LIVE_KEY_HEADER: self._secret, "Content-Type": "application/json", "Accept-Encoding": "identity"},
                extensions={"trace": self._verify_connection},
            )
            async with asyncio.timeout(16):
                response = await self._client.send(request, stream=True)
                try:
                    if response.headers.get("content-encoding", "identity").lower() != "identity":
                        raise AdminError(503, "live_unavailable")
                    raw = bytearray()
                    async for chunk in response.aiter_raw():
                        if len(raw) + len(chunk) > MAX_REPLY:
                            raise AdminError(503, "live_unavailable")
                        raw.extend(chunk)
                    data = json.loads(raw)
                    if not isinstance(data, dict):
                        raise AdminError(503, "live_unavailable")
                    if response.status_code == 200:
                        return data
                    code = data.get("error")
                    if isinstance(code, str) and (response.status_code, code) in _PUBLIC_ERRORS:
                        raise AdminError(response.status_code, code)
                    raise AdminError(503, "live_unavailable")
                finally:
                    await response.aclose()
        except (httpx.HTTPError, OSError, ValueError, RecursionError, psutil.Error, RuntimeError):
            raise AdminError(503, "live_unavailable") from None

    async def materials_status(self) -> str:
        # The public health endpoint needs no live-session key. Reuse the
        # connection ownership checks and allow for one full probe round.
        try:
            async with asyncio.timeout(2):
                data = await read_health(self._client, self._url.copy_with(path="/vastarmorai/health"),
                                         self._verify_connection)
            value = data.get("materialsStatus")
            if data.get("status") == "ok" and value in ("ok", "degraded", "unavailable", "disabled"):
                return value
        except (AdminError, httpx.HTTPError, OSError, ValueError, RecursionError, psutil.Error, RuntimeError):
            pass
        return "unknown"

    async def business_activity(self, *, wave: int = 0, spare: str = "", lease: dict | None = None) -> dict:
        # Only the gateway peer has a run credential. Never forward it to MCP.
        if spare and (not self._secret or wave <= 0):
            raise ValueError("A spare slot belongs to an active gateway wave")
        if lease is not None and (not self._secret or spare or wave < 0):
            raise ValueError("Only the verified gateway accepts slot grants")
        if self._secret:
            path, headers = ACTIVITY_PATH, {LIVE_KEY_HEADER: self._secret}
            if wave:
                headers[WAVE_HEADER] = str(wave)
            if spare:
                headers[SPARE_HEADER] = spare
            if lease is not None:
                headers[LEASE_HEADER] = json.dumps(lease, separators=(",", ":"), allow_nan=False)
        else:
            if wave:
                raise ValueError("Only the verified gateway accepts a background wave")
            path, headers = "/health/activity", {}
        return await read_health(self._client, self._url.copy_with(path=path),
                                 self._verify_connection, headers=headers,
                                 method="POST" if wave or lease is not None else "GET")

    async def recent_requests(self) -> list[dict] | None:
        """Return the newest completed requests first, or None if the peer is unavailable."""
        if not self._secret:
            return None
        try:
            # read_health bounds the identity-encoded response to 64 KiB.
            async with asyncio.timeout(2):
                data = await read_health(self._client, self._url.copy_with(path=RECENT_REQUESTS_PATH),
                                         self._verify_connection, headers={LIVE_KEY_HEADER: self._secret})
                rows = data.get("requests")
                if (data.keys() == {"requests"} and isinstance(rows, list) and len(rows) <= RECENT_LIMIT
                        and all(_valid_summary(row) for row in rows)):
                    return rows
        except (AdminError, httpx.HTTPError, OSError, ValueError, RecursionError, psutil.Error, RuntimeError):
            pass
        return None

    async def close(self) -> None:
        await self._client.aclose()
