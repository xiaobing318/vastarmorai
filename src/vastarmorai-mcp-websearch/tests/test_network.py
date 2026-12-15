import gzip
import socket
from unittest.mock import AsyncMock

import httpcore
import pytest

from vastarmorai_mcp_websearch import network


class _Reply:
    def __init__(self, chunks):
        self.chunks = chunks

    async def aiter_stream(self):
        for chunk in self.chunks:
            yield chunk


@pytest.mark.asyncio
async def test_compressed_and_wire_budgets(monkeypatch):
    monkeypatch.setattr(network, "BODY_LIMIT", 128)
    compressed = gzip.compress(b"x" * 128)
    assert await network._read_body(_Reply([compressed[:9], compressed[9:]]), {"content-encoding": "gzip"}) == b"x" * 128
    for chunks, headers in [
        ([gzip.compress(b"x" * 129)], {"content-encoding": "gzip"}),
        ([b"a" * 127, b"aa"], {}),
        ([], {"content-length": "500"}),
    ]:
        with pytest.raises(network.WebError) as error:
            await network._read_body(_Reply(chunks), headers)
        assert error.value.code == "response_too_large"


@pytest.mark.asyncio
async def test_incomplete_compressed_response():
    with pytest.raises(network.WebError, match="Incomplete"):
        await network._read_body(_Reply([gzip.compress(b"text")[:-1]]), {"content-encoding": "gzip"})


@pytest.mark.parametrize("status", [202, 403, 429, 503])
async def test_search_refusal_returns_headers_without_reading_challenge_body(monkeypatch, status):
    class Backend(httpcore.AsyncNetworkBackend):
        async def connect_tcp(self, *args, **kwargs):
            headers = (f"HTTP/1.1 {status} Refused\r\nRetry-After: 7200\r\n"
                       "Content-Encoding: br\r\nContent-Length: 99999999\r\n\r\n")
            return httpcore.AsyncMockStream([headers.encode()])

    monkeypatch.setattr(network, "_PublicBackend", Backend)
    result = await network.fetch("http://example.org/", skip_body_statuses={202, 403, 429, 503})
    assert (result.status, result.headers["retry-after"], result.body) == (status, "7200", b"")


@pytest.mark.asyncio
async def test_dials_only_approved_numeric_address(monkeypatch):
    answers = [
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, 443))
        for ip in ("127.0.0.1", "93.184.216.34")
    ]
    resolver = AsyncMock(return_value=answers)
    monkeypatch.setattr(network.anyio, "getaddrinfo", resolver)

    class Connected:
        def get_extra_info(self, key):
            assert key == "server_addr"
            return ("93.184.216.34", 443)

    dial = AsyncMock(return_value=Connected())
    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", dial)
    await network._PublicBackend().connect_tcp("example.com", 443, 5)
    resolver.assert_awaited_once_with("example.com", 443, type=socket.SOCK_STREAM)
    dial.assert_awaited_once()
    assert dial.await_args.args[:2] == ("93.184.216.34", 443)


async def test_connect_timeouts_across_resolved_addresses_remain_timeouts(monkeypatch):
    addresses = [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, 443)) for ip in ("1.1.1.1", "8.8.8.8")]
    monkeypatch.setattr(network.anyio, "getaddrinfo", AsyncMock(return_value=addresses))
    connections = AsyncMock(side_effect=httpcore.ConnectTimeout("test timeout"))
    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", connections)
    with pytest.raises(network.WebError) as failure:
        await network.fetch("https://example.org")
    assert failure.value.code == "timeout" and connections.await_count == 2


@pytest.mark.asyncio
async def test_redirect_policy_and_original_http_host(monkeypatch):
    class Backend(httpcore.AsyncNetworkBackend):
        def __init__(self, buffer):
            self.replies = iter(buffer)
            self.hosts = []

        async def connect_tcp(self, host, port, *args, **kwargs):
            self.hosts.append((host, port))
            return httpcore.AsyncMockStream(next(self.replies))

    def use_redirect(location, second=True):
        response = f"HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\n\r\n".encode()
        replies = [[response], [b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\ndone"]]
        backend = Backend(replies if second else replies[:1])
        monkeypatch.setattr(network, "_PublicBackend", lambda: backend)
        return backend

    backend = use_redirect("https://docs.example.com/next")
    result = await network.fetch("https://example.com/start", redirect_hosts={"docs.example.com"})
    assert result.url == "https://docs.example.com/next" and result.body == b"done"
    assert backend.hosts == [("example.com", 443), ("docs.example.com", 443)]

    for location, kwargs in [
        ("http://example.com/next", {}),
        ("https://docs.example.com/next", {"redirect_hosts": {"example.com"}}),
        ("https://example.com/next", {"headers": {"Authorization": "Bearer test"}}),
    ]:
        backend = use_redirect(location, second=False)
        with pytest.raises(network.WebError) as error:
            await network.fetch("https://example.com/start", **kwargs)
        assert error.value.code == "destination_blocked"
        assert backend.hosts == [("example.com", 443)]


@pytest.mark.parametrize("value", ["file:///example", "https://user@example.com/", "https://example.com:0/"])
def test_rejects_unsupported_url(value):
    with pytest.raises(network.WebError) as error:
        network.checked_url(value)
    assert error.value.code == "invalid_argument"
