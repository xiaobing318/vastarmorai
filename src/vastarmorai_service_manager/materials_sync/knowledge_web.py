"""Acquire one public HTML document and its bounded, static image context."""

from __future__ import annotations

import asyncio
import posixpath
from collections.abc import Callable
from dataclasses import dataclass
from unicodedata import normalize
from urllib.parse import unquote, urljoin, urlsplit

import anyio
import httpcore
from vastarmorai_mcp_websearch import network

from .assets import _mime
from .knowledge_files import html_image_sources


MAX_BYTES = 32 * 1024 * 1024
MAX_IMAGES = 16
_PAGE_SECONDS = 60
_MAX_SECONDS = 600
_DECORATION_SECONDS = 10
_MEDIA = {"image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp"}
_NETWORK_ERRORS = (network.WebError, httpcore.TimeoutException, httpcore.NetworkError,
                   httpcore.ProtocolError, httpcore.UnsupportedProtocol, OSError)


def _public(url: str) -> str:
    try:
        checked = network.checked_public_url(url)
    except network.WebError:
        raise ValueError("网址应为可公开访问的 HTTPS 地址") from None
    if checked.scheme != "https" or len(str(checked)) > 2048:
        raise ValueError("仅支持公开 HTTPS 网址，地址过长或协议无效")
    return str(checked)


@dataclass
class _Budget:
    remaining: int
    transfer: anyio.CancelScope | None
    latest: float

    def consume(self, size: int) -> None:
        # The page and required images share one allowance, even across redirects.
        received = MAX_BYTES - self.remaining
        self.remaining -= size
        earned = ((received + size) >> 20) - (received >> 20)
        if earned and self.transfer is not None:
            self.transfer.deadline = min(self.latest, self.transfer.deadline + 30 * earned)


async def _request(pool, url: str, budget: _Budget, *, page: bool) -> tuple[str, bytes]:
    headers = {"user-agent": "VastarmorAI", "accept-encoding": "identity"}
    for _ in range(6):
        url = _public(url)
        async with pool.stream("GET", url, headers=headers,
                               extensions={"timeout": {"connect": 35, "read": 20, "write": 5, "pool": 5}}) as response:
            if sum(len(k) + len(v) for k, v in response.headers) > network.HEADER_LIMIT:
                raise ValueError("网页响应头过大")
            fields = {k.lower(): v for k, v in response.headers}
            if response.status in (301, 302, 303, 307, 308) and fields.get(b"location"):
                url = urljoin(url, fields[b"location"].decode("latin-1"))
                continue
            if response.status != 200 or fields.get(b"content-encoding", b"identity").lower() != b"identity":
                raise ValueError("页面或配图未返回完整的公开原件")
            if page and fields.get(b"content-type", b"").split(b";", 1)[0].strip().lower() not in (
                b"text/html", b"application/xhtml+xml",
            ):
                raise ValueError("请输入 HTML 网页地址")
            limit = min(budget.remaining, network.BODY_LIMIT) if page else budget.remaining
            length = fields.get(b"content-length", b"")
            if length and (len(length) > 10 or not length.isdigit() or int(length) > limit):
                raise ValueError("网页正文或配图超过大小限制")
            data = bytearray()
            async for chunk in response.aiter_stream():
                # Charge even an incomplete or invalid decorative image against the one-page limit.
                budget.consume(len(chunk))
                if len(chunk) > limit - len(data):
                    raise ValueError("网页正文或配图超过大小限制")
                data.extend(chunk)
            if not data:
                raise ValueError("网页或配图没有内容")
            if not page and _mime("", data) not in _MEDIA:
                raise ValueError("暂不支持该配图格式")
            return url, bytes(data)
    raise ValueError("网址跳转次数过多")


def _sources(data: bytes) -> tuple[dict[str, int], list[str]]:
    # A decoration can use a body image before its first required occurrence.
    # Keep attachment order stable and number only distinct body references.
    required = {src: i for i, src in enumerate(html_image_sources(data, required_only=True), 1)}
    images = list(dict.fromkeys(html_image_sources(data)))
    if len(required) > MAX_IMAGES or any(not 0 < len(src) <= 2048 for src in required):
        raise ValueError("网页正文配图超过 16 张或引用过长")
    return required, sorted(images, key=lambda src: src not in required)


def _warnings(total: int, saved: int) -> list[str]:
    return [f"有 {total - saved} 张装饰性配图未保存"] if total > saved else []


class LocalImageError(ValueError):
    """Number distinct body references without reflecting a URL or its query string."""

    _messages = {
        "reference": "引用无效。请把配图保存在所选目录内，改用相对路径并一起上传。在线页面也可在“公开网页”填写原网页的 HTTPS 网址。",
        "missing": "未找到。请保留相对目录结构，在同一批次选择网页和配图。",
        "format": "格式不支持或内容无效。请检查图片是否为 PNG、JPEG、GIF、WebP 或 BMP。",
        "size": "使网页和配图的总大小超过 32 MiB。请减小图片后重试。",
    }

    def __init__(self, position: int, reason: str):
        self.position = position
        self.reason = reason
        super().__init__(f"正文配图 #{position} {self._messages[reason]}")


def _local_image(name: str, src: str, lookup: Callable[[str], bytes | None], remaining: int, position: int) -> bytes:
    try:
        if len(src) > 2048:
            raise ValueError
        ref = urlsplit(src)
        if ref.scheme or ref.netloc or not ref.path:
            raise ValueError
        path = unquote(ref.path, errors="strict")
        key = posixpath.normpath(posixpath.join(posixpath.dirname(name), path))
        if key.startswith(("/", "../")) or key in (".", "..") or "\\" in key:
            raise ValueError
    except ValueError:
        raise LocalImageError(position, "reference") from None
    image = lookup(normalize("NFC", key))
    if not image:
        raise LocalImageError(position, "missing")
    if len(image) > remaining:
        raise LocalImageError(position, "size")
    try:
        if _mime("", image) not in _MEDIA:
            raise ValueError
    except ValueError:
        raise LocalImageError(position, "format") from None
    return image


def local_images(name: str, data: bytes, lookup: Callable[[str], bytes | None]) -> tuple[dict[str, bytes], list]:
    """Resolve against the selected batch only. A relative URL never becomes a filesystem path."""
    required, images = _sources(data)
    related = {}
    size = len(data)
    for src in images[:MAX_IMAGES]:
        try:
            image = _local_image(name, src, lookup, MAX_BYTES - size, required.get(src, 0))
            related[src] = image
            size += len(image)
        except LocalImageError:
            if src in required:
                raise
    return related, _warnings(len(images), len(related))


async def fetch_page(url: str) -> tuple[str, bytes, dict[str, bytes], list]:
    """The caller's cookies, proxy settings and admin credentials never leave the application."""
    requested = _public(url)
    if len(requested) > 1024:
        raise ValueError("网页地址过长")
    try:
        async with network.public_connection_pool() as pool:
            with anyio.fail_after(_PAGE_SECONDS) as transfer:
                budget = _Budget(MAX_BYTES, transfer, transfer.deadline + _MAX_SECONDS - _PAGE_SECONDS)
                final, body = await _request(pool, requested, budget, page=True)
                required, images = await asyncio.to_thread(_sources, body)
                related = {}
                for src in images[:len(required)]:
                    try:
                        if budget.remaining <= 0:
                            raise ValueError
                        _, related[src] = await _request(pool, urljoin(final, src), budget, page=False)
                    except (ValueError, *_NETWORK_ERRORS):
                        raise ValueError("正文配图下载失败，原资料未更改") from None
            # Decorations may use the remaining time, but must never invalidate a complete page.
            budget.transfer = None
            remaining = max(0, transfer.deadline - anyio.current_time())
            with anyio.move_on_after(min(_DECORATION_SECONDS, remaining)):
                for src in images[len(required):MAX_IMAGES]:
                    if budget.remaining <= 0:
                        break
                    if len(src) > 2048:
                        continue
                    try:
                        _, related[src] = await _request(pool, urljoin(final, src), budget, page=False)
                    except (ValueError, *_NETWORK_ERRORS):
                        continue
            return requested, body, related, _warnings(len(images), len(related))
    except (TimeoutError, httpcore.TimeoutException):
        raise ValueError("无法在时限内从公开网络获取完整网页") from None
    except _NETWORK_ERRORS:
        raise ValueError("无法从公开网络获取网页，请检查网址和网络连接") from None
