"""Acquire one public HTML document and its bounded, static image context."""

from __future__ import annotations

import asyncio
import posixpath
from collections.abc import Callable
from dataclasses import dataclass
from unicodedata import normalize
from urllib.parse import unquote, urljoin, urlsplit

import httpcore
from vastarmorai_mcp_websearch import network

from .assets import _mime
from .knowledge_files import html_image_sources


MAX_BYTES = 32 * 1024 * 1024
MAX_IMAGES = 16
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


async def _request(pool, url: str, budget: _Budget, *, page: bool) -> tuple[str, bytes]:
    headers = {"user-agent": "VastarmorAI", "accept-encoding": "identity"}
    for _ in range(6):
        url = _public(url)
        async with pool.stream("GET", url, headers=headers,
                               extensions={"timeout": {"connect": 5, "read": 10, "write": 5, "pool": 5}}) as response:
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
                budget.remaining -= len(chunk)
                if len(chunk) > limit - len(data):
                    raise ValueError("网页正文或配图超过大小限制")
                data.extend(chunk)
            if not data:
                raise ValueError("网页或配图没有内容")
            if not page and _mime("", data) not in _MEDIA:
                raise ValueError("暂不支持该配图格式")
            return url, bytes(data)
    raise ValueError("网址跳转次数过多")


def _sources(data: bytes) -> tuple[set[str], list[str]]:
    required = set(html_image_sources(data, required_only=True))
    images = list(dict.fromkeys(html_image_sources(data)))
    if len(required) > MAX_IMAGES or any(not 0 < len(src) <= 2048 for src in required):
        raise ValueError("网页正文配图超过 16 张或引用过长")
    return required, sorted(images, key=lambda src: src not in required)


def _warnings(total: int, saved: int) -> list[str]:
    return [f"有 {total - saved} 张装饰性配图未保存"] if total > saved else []


def local_images(name: str, data: bytes, lookup: Callable[[str], bytes | None]) -> tuple[dict[str, bytes], list]:
    """Resolve against the selected batch only. A relative URL never becomes a filesystem path."""
    required, images = _sources(data)
    related = {}
    size = len(data)
    for src in images[:MAX_IMAGES]:
        try:
            ref = urlsplit(src)
            if ref.scheme or ref.netloc or len(src) > 2048:
                raise ValueError
            path = unquote(ref.path, errors="strict")
            key = posixpath.normpath(posixpath.join(posixpath.dirname(name), path))
            if not path or key.startswith(("/", "../")) or key == ".." or "\\" in key:
                raise ValueError
            image = lookup(normalize("NFC", key))
            if not image or len(image) > MAX_BYTES - size:
                raise ValueError
            if _mime("", image) not in _MEDIA:
                raise ValueError
            related[src] = image
            size += len(image)
        except ValueError:
            if src in required:
                raise ValueError(f"正文配图缺失、格式不支持或超限，请先在同一批次上传 {src[:160]}") from None
    return related, _warnings(len(images), len(related))


async def fetch_page(url: str) -> tuple[str, bytes, dict[str, bytes], list]:
    """The caller's cookies, proxy settings and admin credentials never leave the application."""
    requested = _public(url)
    if len(requested) > 1024:
        raise ValueError("网页地址过长")
    try:
        async with asyncio.timeout(60), network.public_connection_pool() as pool:
            budget = _Budget(MAX_BYTES)
            final, body = await _request(pool, requested, budget, page=True)
            required, images = await asyncio.to_thread(_sources, body)
            related = {}
            for src in images[:MAX_IMAGES]:
                try:
                    if len(src) > 2048 or budget.remaining <= 0:
                        raise ValueError
                    _, image = await _request(pool, urljoin(final, src), budget, page=False)
                except (ValueError, *_NETWORK_ERRORS):
                    if src in required:
                        raise ValueError("正文配图下载失败，原资料未更改") from None
                else:
                    related[src] = image
            return requested, body, related, _warnings(len(images), len(related))
    except _NETWORK_ERRORS:
        raise ValueError("无法在时限内从公开网络获取完整网页") from None
