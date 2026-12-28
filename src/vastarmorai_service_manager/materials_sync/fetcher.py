"""Direct, budgeted HTTPS transport restricted to public Vastarmor content."""

from __future__ import annotations

import re
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from datetime import UTC
from email.utils import parsedate_to_datetime
from time import monotonic, time
from urllib.parse import urljoin, urlsplit

import anyio
import httpcore

from vastarmorai_mcp_websearch.network import (
    BODY_LIMIT, HEADER_LIMIT, Response, WebError, checked_public_url, public_connection_pool,
)
from .adapters.contracts import wallpaper_filter
from .limits import CrawlLimits


class BudgetExceeded(ValueError):
    """The round is incomplete and must never confirm removals."""


_PAGE = re.compile(
    r"/(?:sitemap\.xml|(?:vga|news|wallpaper|download|network|Manual|policy|about|brand|privacyclause|"
    r"useclause|Alloy|StarrySky|Explorer|superAlloy|Radeon-AI-PRO|eGPU-Dock)(?:_\d+)?/"
    r"(?:[\w.-]+\.html)?|list_[1-9]\d{0,7}(?:_\d+)?/(?:\d{1,10}\.html)?)?"
)
_ASSET_BASE = r"/(?:static|uploadfiles|template)/[\w./ ()+-]+\."
_ASSET = re.compile(_ASSET_BASE + r"(?:jpe?g|png|gif|webp|bmp|avif|ico|svg|xlsx|pdf)", re.I)
_PRODUCT_ARCHIVE = re.compile(_ASSET_BASE + "zip", re.I)
_REDIRECTS = {301, 302, 303, 307, 308}
_TRANSIENT = (httpcore.NetworkError, httpcore.TimeoutException, httpcore.ProtocolError, WebError, OSError)
_ASSET_LIMIT = 32 * 1024 ** 2
_ASSET_SECONDS = 150
_ASSET_MAX_SECONDS = 600
_ROUND_BYTES = 1024 ** 3


class WechatStopped(ValueError):
    """Another public WeChat resource has already required verification."""


class WechatWait(ValueError):
    """The item deadline elapsed before the transport could send a request."""


@dataclass(slots=True)
class _Attempt:
    asset: bool = False
    wechat: bool = False
    retry: bool = False
    sent: bool = False


def target(url: str, *, asset: bool, product_pages: set[str] | None = None, product_archive: bool = False) -> str:
    """Check the decoded path and authority at every hop, before sending any headers."""
    try:
        parsed = checked_public_url(url)
    except WebError as exc:
        raise ValueError(exc.message) from None
    allowed = {"www.vastarmor.com.cn", "www.vastarmor.com"} if asset else {"www.vastarmor.com.cn"}
    if product_archive:
        approved = asset and _PRODUCT_ARCHIVE.fullmatch(parsed.path)
    elif asset:
        approved = parsed.path == "/favicon.png" or _ASSET.fullmatch(parsed.path)
    else:
        approved = _PAGE.fullmatch(parsed.path) or product_pages and str(parsed) in product_pages
    if (parsed.host not in allowed or parsed.scheme != "https" or parsed.port not in (None, 443)
            or ".." in parsed.path or "//" in parsed.path or not approved
            or (parsed.query and not ((asset and re.fullmatch(rb"(?:v=)?[\d.]+", parsed.query))
                                      or (not asset and wallpaper_filter(str(parsed)))))):
        raise ValueError("网址不属于已核准的官网资料范围")
    address = str(parsed)
    if asset:
        address = re.sub(r"%[a-fA-F0-9]{2}", lambda m: m[0].upper(), address)
    return address


def _retry_after(value: str, attempt: int) -> float:
    """Keep a valid server delay even when it exceeds the entire collection budget."""
    value = value.strip()
    try:
        if value.isascii() and value.isdecimal():
            digits = value.lstrip("0") or "0"
            # Even the longest supported round is shorter than six decimal digits.
            seconds = int(digits) if len(digits) <= 5 else float("inf")
        else:
            date = parsedate_to_datetime(value)
            # The asctime form of an HTTP date omits its UTC zone.
            if date.tzinfo is None:
                date = date.replace(tzinfo=UTC)
            seconds = date.timestamp() - time()
    except (ValueError, OverflowError, TypeError, OSError):
        seconds = 0
    return max(seconds, 2 ** attempt)


class Fetcher:
    """One connection pool, start gate and set of budgets per round."""

    def __init__(self, cancelled: Callable[[], bool], *, limits: CrawlLimits = CrawlLimits()):
        self.cancelled = cancelled
        self.limits = limits
        self.pool = public_connection_pool(max_connections=limits.max_in_flight, keepalive_expiry=30)
        self.network = anyio.CapacityLimiter(limits.max_in_flight)
        self.gate = anyio.Lock()
        self.requests_per_second = limits.requests_per_second
        self.next_start = self.next_wechat = 0.0
        self.wechat_stopped = False
        self.requests = self.bytes = 0
        self.started_at = monotonic()
        self.deadline = self.started_at + limits.max_round_minutes * 60
        self.in_flight = 0
        self.stats = dict(peakInFlight=0, retries=0, redirects=0, notModified=0, throttled=0,
                          networkErrors=0, timeouts=0, budgetReasons=[])
        self.attempted: set[str] = set()
        # A new product series may only extend the current round with its confirmed public URLs.
        self.product_pages: set[str] = set()
        self.product_archives: set[str] = set()
        self.column_pages: set[str] = set()

    async def __aenter__(self):
        await self.pool.__aenter__()
        return self

    async def __aexit__(self, *exc):
        await self.pool.__aexit__(*exc)

    def _exceeded(self, kind: str, reason: str) -> BudgetExceeded:
        if kind not in self.stats["budgetReasons"]:
            self.stats["budgetReasons"].append(kind)
        return BudgetExceeded(reason)

    def check(self) -> None:
        if self.cancelled():
            raise CancelledError()
        if monotonic() >= self.deadline:
            raise self._exceeded("time", "本轮采集已达到时间上限")
        if self.bytes >= _ROUND_BYTES:
            raise self._exceeded("bytes", "本轮采集已达到流量上限")

    async def _start(self, *, wechat: bool = False) -> None:
        async with self.gate:
            while True:
                self.check()
                if wechat and self.wechat_stopped:
                    raise WechatStopped("微信已要求验证或限流，本轮停止新增请求")
                if self.requests >= self.limits.max_requests:
                    raise self._exceeded("requests", "本轮请求次数已达到上限")
                earliest = max(self.next_start, self.next_wechat) if wechat else self.next_start
                if earliest >= self.deadline:
                    raise self._exceeded("wait", "等待时间已超出本轮采集余量")
                wait = earliest - monotonic()
                if wait <= 0:
                    break
                await anyio.sleep(min(wait, .2))
            now = monotonic()
            self.requests += 1
            self.next_start = now + 1 / self.requests_per_second
            if wechat:
                self.next_wechat = now + .5

    def _backoff(self, status: int, headers: dict, attempt: int) -> None:
        if status in (429, 503):
            self.requests_per_second = 1
        delay = _retry_after(headers.get("retry-after", ""), attempt)
        self.next_start = max(self.next_start, min(self.deadline, monotonic() + delay))

    async def _request(self, url: str, headers: dict, limit: int, *, attempt: _Attempt | None = None) -> Response:
        attempt = attempt or _Attempt()
        # Admission precedes rate accounting. No waiting connection can start in a later burst.
        async with self.network:
            await self._start(wechat=attempt.wechat)
            attempt.sent = True
            self.attempted.add(url)
            self.stats["retries"] += int(attempt.retry)
            self.in_flight += 1
            self.stats["peakInFlight"] = max(self.stats["peakInFlight"], self.in_flight)
            try:
                remaining = max(0, self.deadline - monotonic())
                timeout = min(_ASSET_SECONDS if attempt.asset else 75, remaining)
                with anyio.fail_after(timeout) as scope:
                    transfer = None
                    if attempt.asset:
                        cap = scope.deadline + (min(_ASSET_MAX_SECONDS, remaining) - timeout)
                        transfer = (scope, cap)
                    return await self._read(url, headers, limit, attempt.wechat, transfer=transfer)
            except _TRANSIENT as exc:
                self.check()
                self.stats["networkErrors"] += 1
                if isinstance(exc, (TimeoutError, httpcore.TimeoutException)):
                    self.stats["timeouts"] += 1
                raise
            finally:
                self.in_flight -= 1

    async def _read(
        self, url: str, headers: dict, limit: int, wechat: bool,
        *, transfer: tuple[anyio.CancelScope, float] | None = None,
    ) -> Response:
        async with self.pool.stream(
            "GET", url, headers=headers,
            extensions={"timeout": {"connect": 35, "write": 5, "read": 20, "pool": 5}},
        ) as remote:
            status = remote.status
            # Commit access restrictions before inspecting potentially malformed headers.
            restricted = wechat and (status in (401, 403, 429, 503) or 300 <= status < 400)
            if restricted:
                self.wechat_stopped = True
            if status in (429, 503):
                self.stats["throttled"] += 1
                self._backoff(status, {}, 0)
                for key, value in remote.headers:
                    if key.lower() == b"retry-after" and len(value) <= HEADER_LIMIT:
                        self._backoff(status, {"retry-after": value.decode("latin-1")}, 0)
            if restricted:
                return Response(url, status, {}, b"")
            if sum(len(k) + len(v) for k, v in remote.headers) > HEADER_LIMIT:
                raise ValueError("响应头过大")
            fields = {k.decode("ascii").lower(): v.decode("latin-1") for k, v in remote.headers}
            data = bytearray()
            if status == 200:
                if fields.get("content-encoding", "identity").lower() != "identity":
                    raise ValueError("不支持的资源编码")
                if int(fields.get("content-length", 0)) > limit:
                    raise ValueError("资源大小超出限制")
                async for chunk in remote.aiter_stream():
                    self.bytes += len(chunk)
                    self.check()
                    if len(data) + len(chunk) > limit:
                        raise ValueError("资源大小超出限制")
                    previous = len(data)
                    data.extend(chunk)
                    # Credit completed MiB from this response only, never its declared size.
                    if transfer:
                        earned = (len(data) >> 20) - (previous >> 20)
                        if earned:
                            scope, cap = transfer
                            scope.deadline = min(cap, scope.deadline + 30 * earned)
            elif status in (404, 410):
                # Drain small error responses for connection reuse without archiving them.
                discarded = 0
                async for chunk in remote.aiter_stream():
                    discarded += len(chunk)
                    self.bytes += len(chunk)
                    self.check()
                    if discarded > 32 * 1024:
                        break
            return Response(url, status, fields, bytes(data))

    async def _retry_network(self, exc: Exception, retries: int) -> bool:
        self.check()
        if retries >= self.limits.network_retries or isinstance(exc, WebError) and not exc.retryable:
            return False
        if self.requests >= self.limits.max_requests:
            raise self._exceeded("requests", "本轮请求次数已达到上限")
        delay = 2 ** retries
        if monotonic() + delay >= self.deadline:
            raise self._exceeded("wait", "网络重试等待超出本轮采集余量")
        # Only the failed URL waits. The connection and its admission token are already free.
        await anyio.sleep(delay)
        return True

    async def wechat_request(self, url: str, headers: dict, limit: int) -> Response:
        """A single item deadline covers admission, I/O and every transient retry."""
        attempt = _Attempt(wechat=True)
        retries = 0
        retry_wait = False
        try:
            with anyio.fail_after(45) as item:
                while True:
                    if self.wechat_stopped:
                        raise WechatStopped("微信本轮已暂停访问")
                    try:
                        return await self._request(url, headers, limit, attempt=attempt)
                    except _TRANSIENT as exc:
                        retry_wait = True
                        if self.wechat_stopped or not await self._retry_network(exc, retries):
                            raise
                        retry_wait = False
                        retries += 1
                        attempt = _Attempt(wechat=True, retry=True)
        except TimeoutError:
            self.check()
            # The outer item deadline cancels the inner read before it can count a timeout.
            if item.cancelled_caught and attempt.sent and not retry_wait:
                self.stats["networkErrors"] += 1
                self.stats["timeouts"] += 1
            if not attempt.sent and not retries:
                raise WechatWait("微信单项等待超时，尚未发送请求") from None
            raise

    async def get(self, url: str, *, asset: bool = False, conditional: dict | None = None) -> Response:
        approved = self.column_pages if url in self.column_pages else self.product_pages
        archive = asset and url in self.product_archives
        url = target(url, asset=asset, product_pages=approved, product_archive=archive)
        headers = {"user-agent": "VastarmorAI-Materials", "accept-encoding": "identity"}
        for key, value in (conditional or {}).items():
            if key in {"if-modified-since", "if-none-match"} and re.fullmatch(r"[ -~]{1,1024}", value):
                headers[key] = value
        retries = http_retries = redirects = 0
        retry = False
        while True:
            try:
                response = await self._request(url, headers, _ASSET_LIMIT if asset else BODY_LIMIT,
                                               attempt=_Attempt(asset=asset, retry=retry))
            except _TRANSIENT as exc:
                if not await self._retry_network(exc, retries):
                    raise ValueError(f"官网连接失败 ({type(exc).__name__})") from None
            else:
                if response.status in _REDIRECTS:
                    if redirects >= 5 or not response.headers.get("location"):
                        raise ValueError("无效的官网重定向")
                    destination = target(urljoin(url, response.headers["location"]), asset=asset,
                                         product_pages=approved, product_archive=archive)
                    # A host alias may preserve the exact download, but cannot authorize another ZIP.
                    if archive and urlsplit(destination)[2:] != urlsplit(url)[2:]:
                        raise ValueError("产品图片包跳转到未标明用途的文件")
                    url = destination
                    headers.pop("if-none-match", None)
                    headers.pop("if-modified-since", None)
                    self.stats["redirects"] += 1
                    redirects += 1
                    retry = False
                    continue
                if response.status in (200, 404, 410):
                    return response
                if response.status == 304 and ("if-none-match" in headers or "if-modified-since" in headers):
                    self.stats["notModified"] += 1
                    return response
                if response.status != 429 and not 500 <= response.status < 600:
                    raise ValueError(f"官网返回 HTTP {response.status}")
                self._backoff(response.status, response.headers, retries)
                if retries >= self.limits.network_retries or http_retries >= 2:
                    raise ValueError(f"官网返回 HTTP {response.status}")
                http_retries += 1
            retries += 1
            retry = True
