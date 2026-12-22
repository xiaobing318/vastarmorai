"""Direct, budgeted HTTPS transport restricted to public Vastarmor content."""

from __future__ import annotations

import re
from collections.abc import Callable
from concurrent.futures import CancelledError
from email.utils import parsedate_to_datetime
from time import monotonic, time
from urllib.parse import urljoin

import anyio
import httpcore

from vastarmorai_mcp_websearch.network import (
    BODY_LIMIT, HEADER_LIMIT, Response, WebError, checked_public_url, public_connection_pool,
)
from .adapters.contracts import wallpaper_filter


class BudgetExceeded(ValueError):
    """The round is incomplete and must never confirm removals."""


_PAGE = re.compile(
    r"/(?:sitemap\.xml|(?:vga|news|wallpaper|download|network|Manual|policy|about|brand|privacyclause|"
    r"useclause|Alloy|StarrySky|Explorer|superAlloy|Radeon-AI-PRO|eGPU-Dock)(?:_\d+)?/"
    r"(?:[\w.-]+\.html)?|list_[1-9]\d{0,7}(?:_\d+)?/(?:\d{1,10}\.html)?)?"
)
_ASSET = re.compile(r"/(?:static|uploadfiles|template)/[\w./ ()+-]+\.(?:jpe?g|png|gif|webp|bmp|avif|ico|svg|xlsx)", re.I)
_REDIRECTS = {301, 302, 303, 307, 308}
MAX_IN_FLIGHT = 4


def target(url: str, *, asset: bool, product_pages: set[str] | None = None) -> str:
    """Check the decoded path and authority at every hop, before sending any headers."""
    try:
        parsed = checked_public_url(url)
    except WebError as exc:
        raise ValueError(exc.message) from None
    allowed = {"www.vastarmor.com.cn", "www.vastarmor.com"} if asset else {"www.vastarmor.com.cn"}
    approved = (parsed.path == "/favicon.png" or _ASSET.fullmatch(parsed.path)) if asset else (
        _PAGE.fullmatch(parsed.path) or product_pages and str(parsed) in product_pages
    )
    if (parsed.host not in allowed or parsed.scheme != "https" or parsed.port not in (None, 443)
            or ".." in parsed.path or "//" in parsed.path or not approved
            or (parsed.query and not ((asset and re.fullmatch(rb"(?:v=)?[\d.]+", parsed.query))
                                      or (not asset and wallpaper_filter(str(parsed)))))):
        raise ValueError("网址不属于已核准的官网资料范围")
    return str(parsed)


def _retry_after(value: str, attempt: int) -> float:
    try:
        seconds = int(value) if value.isdecimal() else parsedate_to_datetime(value).timestamp() - time()
    except (ValueError, OverflowError, TypeError):
        seconds = 0
    return min(max(seconds, 2 ** attempt), 45 * 60)


class Fetcher:
    """One round owns a reusable connection pool. Redirects and retries also consume the budget."""

    def __init__(self, cancelled: Callable[[], bool], *, requests_per_second: int = 2):
        if type(requests_per_second) is not int or requests_per_second not in (1, 2):
            raise ValueError("每秒请求次数只能为 1 或 2")
        self.cancelled = cancelled
        self.pool = public_connection_pool(max_connections=MAX_IN_FLIGHT, keepalive_expiry=30)
        self.gate = anyio.Lock()
        self.requests_per_second = requests_per_second
        self.next_start = 0.0
        self.requests = self.bytes = 0
        self.deadline = monotonic() + 45 * 60
        # A new product series may only extend the current round with its confirmed public URLs.
        self.product_pages: set[str] = set()
        self.column_pages: set[str] = set()

    async def __aenter__(self):
        await self.pool.__aenter__()
        return self

    async def __aexit__(self, *exc):
        await self.pool.__aexit__(*exc)

    def check(self) -> None:
        if self.cancelled():
            raise CancelledError()
        if monotonic() >= self.deadline or self.bytes >= 1024 ** 3:
            raise BudgetExceeded("本轮采集已达到时间或流量上限")

    async def _start(self) -> None:
        async with self.gate:
            while True:
                self.check()
                if self.requests >= 2000 or self.next_start >= self.deadline:
                    raise BudgetExceeded("本轮请求次数或等待时间已达到上限")
                wait = self.next_start - monotonic()
                if wait <= 0:
                    break
                await anyio.sleep(min(wait, .2))
            self.requests += 1
            self.next_start = monotonic() + 1 / self.requests_per_second

    def _backoff(self, status: int, headers: dict, attempt: int) -> None:
        # 所有请求共享同一个事件循环。只延长等待，保留其他并发响应要求的更晚时间。
        if status in (429, 503):
            self.requests_per_second = 1
        delay = _retry_after(headers.get("retry-after", ""), attempt)
        self.next_start = max(self.next_start, monotonic() + delay)

    async def _request(self, url: str, headers: dict, limit: int) -> Response:
        await self._start()
        with anyio.fail_after(min(75, self.deadline - monotonic())):
            async with self.pool.stream(
                "GET", url, headers=headers,
                extensions={"timeout": {"connect": 35, "write": 5, "read": 20, "pool": 5}},
            ) as remote:
                if remote.status in (429, 503):
                    # 格式异常的响应也要退让。只读取有界的等待提示，随后仍拒绝超限响应头。
                    retry = next((v for k, v in remote.headers if k.lower() == b"retry-after"
                                  and len(v) <= HEADER_LIMIT), b"")
                    self._backoff(remote.status, {"retry-after": retry.decode("latin-1")}, 0)
                if sum(len(k) + len(v) for k, v in remote.headers) > HEADER_LIMIT:
                    raise ValueError("响应头过大")
                fields = {k.decode("ascii").lower(): v.decode("latin-1") for k, v in remote.headers}
                data = bytearray()
                if remote.status == 200:
                    if fields.get("content-encoding", "identity").lower() != "identity":
                        raise ValueError("不支持的资源编码")
                    if int(fields.get("content-length", 0)) > limit:
                        raise ValueError("资源大小超出限制")
                    async for chunk in remote.aiter_stream():
                        self.bytes += len(chunk)
                        self.check()
                        if len(data) + len(chunk) > limit:
                            raise ValueError("资源大小超出限制")
                        data.extend(chunk)
                elif remote.status in (404, 410):
                    # The sitemap contains many historical addresses. Drain small error responses
                    # for connection reuse, but never put their bytes into the page archive.
                    discarded = 0
                    async for chunk in remote.aiter_stream():
                        discarded += len(chunk)
                        self.bytes += len(chunk)
                        self.check()
                        if discarded > 32 * 1024:
                            break
                return Response(url, remote.status, fields, bytes(data))

    async def get(self, url: str, *, asset: bool = False, conditional: dict | None = None) -> Response:
        # Dynamic routes are granted individually for this round, never by URL prefix.
        approved = self.column_pages if url in self.column_pages else self.product_pages
        url = target(url, asset=asset, product_pages=approved)
        headers = {"user-agent": "VastarmorAI-Materials", "accept-encoding": "identity"}
        for key, value in (conditional or {}).items():
            if key in {"if-modified-since", "if-none-match"} and re.fullmatch(r"[ -~]{1,1024}", value):
                headers[key] = value
        retries = redirects = 0
        while True:
            try:
                response = await self._request(url, headers, 32 * 1024 ** 2 if asset else BODY_LIMIT)
            except (httpcore.NetworkError, httpcore.TimeoutException, httpcore.ProtocolError,
                    WebError, OSError, TimeoutError) as exc:
                if retries >= 2 or isinstance(exc, WebError) and not exc.retryable:
                    raise ValueError(f"官网连接失败 ({type(exc).__name__})") from None
                self.next_start = max(self.next_start, monotonic() + 2 ** retries)
            else:
                if response.status in _REDIRECTS:
                    if redirects >= 5 or not response.headers.get("location"):
                        raise ValueError("无效的官网重定向")
                    url = target(urljoin(url, response.headers["location"]), asset=asset,
                                 product_pages=approved)
                    headers.pop("if-none-match", None)
                    headers.pop("if-modified-since", None)
                    redirects += 1
                    continue
                if response.status in (200, 404, 410) or (
                    response.status == 304 and ("if-none-match" in headers or "if-modified-since" in headers)
                ):
                    return response
                if response.status != 429 and not 500 <= response.status < 600:
                    raise ValueError(f"官网返回 HTTP {response.status}")
                self._backoff(response.status, response.headers, retries)
                if retries >= 2:
                    raise ValueError(f"官网返回 HTTP {response.status}")
            retries += 1
