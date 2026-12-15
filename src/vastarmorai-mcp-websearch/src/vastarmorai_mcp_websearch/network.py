"""Bounded, direct HTTP(S) transport for public pages and search providers."""

from __future__ import annotations

import ipaddress
import socket
import zlib
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import anyio
import httpcore
import httpx

from . import __version__


BODY_LIMIT = 5 * 1024 * 1024
HEADER_LIMIT = 64 * 1024
_REDIRECTS = {301, 302, 303, 307, 308}
_CREDENTIALS = {"authorization", "x-api-key", "x-subscription-token", "cookie", "proxy-authorization"}
_SPECIAL_V4 = tuple(map(ipaddress.ip_network, (
    "168.63.129.16/32", "192.0.0.0/24", "192.31.196.0/24", "192.52.193.0/24",
    "192.88.99.0/24", "192.175.48.0/24",
)))
_UNICAST_V6 = ipaddress.ip_network("2000::/3")
_SPECIAL_V6 = tuple(map(ipaddress.ip_network, ("2001::/23", "2002::/16", "2620:4f:8000::/48", "3fff::/20")))


class WebError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False, *, retry_after: str = ""):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.retry_after = retry_after


@dataclass(frozen=True, slots=True)
class Response:
    url: str
    status: int
    headers: dict[str, str]
    body: bytes


def checked_url(value: str) -> httpx.URL:
    if not value or len(value) > 8192 or any(ord(c) <= 32 or ord(c) == 127 or c == "\\" for c in value):
        raise WebError("invalid_argument", "Invalid HTTP URL.")
    try:
        parts = urlsplit(value)
        url = httpx.URL(value)
        if (parts.scheme not in {"http", "https"} or not url.raw_host or "@" in parts.netloc
                or "%" in parts.netloc or parts.port == 0):
            raise ValueError
        return url.copy_with(fragment=None)
    except (ValueError, UnicodeError, httpx.InvalidURL):
        raise WebError("invalid_argument", "Invalid HTTP URL.") from None


def _public(address: str) -> bool:
    if "%" in address:
        return False
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if not ip.is_global or ip.is_multicast:
        return False
    if isinstance(ip, ipaddress.IPv4Address):
        return not any(ip in network for network in _SPECIAL_V4)
    return ip in _UNICAST_V6 and not any(ip in network for network in _SPECIAL_V6)


def checked_public_url(value: str) -> httpx.URL:
    """Reject known local destinations early; the network backend verifies DNS and the peer."""
    url = checked_url(value)
    host = url.host.lower().rstrip(".")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        blocked = host == "localhost" or host.endswith(".localhost")
    else:
        blocked = not _public(host)
    if blocked:
        raise WebError("destination_blocked", "The destination is not public.")
    return url


class _PublicBackend(httpcore.AnyIOBackend):
    """Dial only validated numeric addresses. httpcore retains the URL host for TLS and HTTP."""

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        with anyio.fail_after(timeout):
            records = await anyio.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            addresses = list(dict.fromkeys(
                info[4][0] for info in records if _public(info[4][0]) and not (len(info[4]) > 3 and info[4][3])
            ))
            if not addresses:
                raise WebError("destination_blocked", "URL host resolves only to non-public addresses.")
            last_error = None
            only_timeouts = True
            for index, address in enumerate(addresses):
                attempt_timeout = timeout if index == len(addresses) - 1 else min(timeout or 2, 2)
                try:
                    stream = await super().connect_tcp(address, port, attempt_timeout, local_address, socket_options)
                except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                    last_error = exc
                    if not isinstance(exc, httpcore.ConnectTimeout):
                        only_timeouts = False
                    continue
                peer = stream.get_extra_info("server_addr")
                if not peer or not _public(peer[0]) or ipaddress.ip_address(peer[0]) != ipaddress.ip_address(address):
                    await stream.aclose()
                    raise WebError("destination_blocked", "Connection address differs from the verified destination.")
                return stream
            if only_timeouts:
                raise httpcore.ConnectTimeout("All public connection attempts timed out.") from last_error
            raise httpcore.ConnectError("Could not connect to the destination.") from last_error


def public_connection_pool(**options) -> httpcore.AsyncConnectionPool:
    """Open direct connections only to verified public peers, including after DNS changes."""
    return httpcore.AsyncConnectionPool(network_backend=_PublicBackend(), **options)


async def _read_body(response: httpcore.Response, headers: dict[str, str]) -> bytes:
    length = headers.get("content-length", "")
    if length.isdecimal() and (len(length) > 12 or int(length) > BODY_LIMIT):
        raise WebError("response_too_large", "Remote response exceeds the transfer limit.")
    encoding = headers.get("content-encoding", "identity").strip().lower()
    if encoding not in {"", "identity", "gzip", "x-gzip", "deflate"}:
        raise WebError("unsupported_content", "Unsupported response encoding.")
    decoder = None
    if encoding in {"gzip", "x-gzip", "deflate"}:
        decoder = zlib.decompressobj(zlib.MAX_WBITS if encoding == "deflate" else zlib.MAX_WBITS | 16)
    result = bytearray()
    wire_bytes = 0
    async for chunk in response.aiter_stream():
        wire_bytes += len(chunk)
        if wire_bytes > BODY_LIMIT:
            raise WebError("response_too_large", "Remote response exceeds the transfer limit.")
        if decoder is not None:
            chunk = decoder.decompress(chunk, BODY_LIMIT - len(result) + 1)
            if decoder.unused_data:
                raise WebError("unsupported_content", "Unexpected data after compressed response.")
        if len(chunk) + len(result) > BODY_LIMIT:
            raise WebError("response_too_large", "Decoded response exceeds the transfer limit.")
        result.extend(chunk)
    if decoder is not None and not decoder.eof:
        raise WebError("unsupported_content", "Incomplete compressed response.")
    return bytes(result)


async def fetch(
    url: str, *, method: str = "GET", headers: dict[str, str] | None = None,
    body: bytes | None = None, redirect_hosts=None, max_redirects: int = 5,
    skip_body_statuses: frozenset[int] | set[int] = frozenset(),
) -> Response:
    current = checked_url(url)
    request_headers = {"user-agent": f"vastarmorai-mcp-websearch/{__version__}", "accept-encoding": "gzip"}
    request_headers.update((key.lower(), val) for key, val in (headers or {}).items())
    credentialed = bool(request_headers.keys() & _CREDENTIALS)
    if credentialed and (current.scheme != "https" or current.port not in {None, 443}):
        raise WebError("destination_blocked", "Search credentials require a fixed HTTPS endpoint.")
    if credentialed or method != "GET":
        max_redirects = 0
    blocked = WebError("destination_blocked", "Redirect destination is not permitted.")
    try:
        # No system proxy, cookie jar, API credentials, or caller HTTP headers are inherited.
        async with public_connection_pool() as pool:
            with anyio.fail_after(20):
                for hop in range(min(max_redirects, 5) + 1):
                    async with pool.stream(
                        method, str(current), headers=request_headers, content=body,
                        extensions={"timeout": {"connect": 5, "write": 5, "read": 15, "pool": 5}},
                    ) as remote:
                        if sum(len(k) + len(v) for k, v in remote.headers) > HEADER_LIMIT:
                            raise WebError("response_too_large", "Remote response headers exceed the limit.")
                        fields = {k.decode("ascii").lower(): v.decode("latin-1") for k, v in remote.headers}
                        if remote.status in skip_body_statuses:
                            return Response(str(current), remote.status, fields, b"")
                        if remote.status not in _REDIRECTS:
                            data = await _read_body(remote, fields)
                            return Response(str(current), remote.status, fields, data)
                        if hop >= max_redirects or hop >= 5 or not fields.get("location"):
                            raise blocked
                        location = fields["location"]
                        target = checked_url(urljoin(str(current), location))
                        if current.scheme == "https" and target.scheme != "https":
                            raise blocked
                        if redirect_hosts is not None and (
                            target.scheme != "https" or target.port not in {None, 443}
                            or target.raw_host.decode("ascii") not in redirect_hosts
                        ):
                            raise blocked
                        current = target
    except (TimeoutError, httpcore.TimeoutException):
        raise WebError("timeout", "The remote request timed out.", True) from None
    except zlib.error:
        raise WebError("unsupported_content", "Invalid compressed response.") from None
    except (httpcore.NetworkError, httpcore.ProtocolError, OSError, UnicodeError):
        raise WebError("upstream_http_error", "Could not read a valid response from the remote host.", True) from None
    raise blocked
