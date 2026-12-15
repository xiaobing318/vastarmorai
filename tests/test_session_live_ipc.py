import asyncio
import errno
import json
import os
import socket
from contextlib import asynccontextmanager

import pytest

from vastarmorai_service_manager import session_live_ipc as ipc
from vastarmorai_service_manager.admin_auth import AdminError
from vastarmorai_service_manager.processes import identity


@asynccontextmanager
async def local_gateway(respond, address="127.0.0.1"):
    connections = []
    requests = []

    async def connection(reader, writer):
        connections.append(writer)
        try:
            while data := await reader.readline():
                headers = {}
                while (line := await reader.readline()) not in {b"\r\n", b""}:
                    name, value = line.decode("ascii").split(":", 1)
                    headers[name.lower()] = value.strip()
                body = await reader.readexactly(int(headers["content-length"]))
                requests.append((data.decode("ascii").strip(), headers, json.loads(body)))
                status, extra, payload = respond()
                writer.write(f"HTTP/1.1 {status} response\r\nContent-length: {len(payload)}\r\n".encode()
                             + extra + b"\r\n" + payload)
                await writer.drain()
        finally:
            writer.close()

    server = await asyncio.start_server(connection, address, 0)
    try:
        yield server.sockets[0].getsockname()[1], connections, requests
    finally:
        for writer in connections:
            writer.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("address", ["127.0.0.1", "::1"])
async def test_live_peer_only_sends_key_to_verified_socket_and_reuses_connection(address, monkeypatch):
    if address == "::1":
        if not socket.has_ipv6:
            pytest.skip("Python was built without IPv6")
        # An IPv6-capable Python can run on a host with IPv6 loopback disabled.
        try:
            with socket.socket(socket.AF_INET6) as probe:
                probe.bind((address, 0))
        except OSError as exc:
            if exc.errno in {errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT, errno.EADDRNOTAVAIL}:
                pytest.skip(f"IPv6 loopback unavailable: {exc}")
            raise
    for variable in ("HTTP_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(variable, "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    reply = {"content": "加载🐬\ud800"}
    async with local_gateway(lambda: (200, b"Set-Cookie: arbitrary=value\r\n", json.dumps(reply).encode()), address) as (
        port, connections, requests
    ):
        peer = ipc.LivePeer(address, port, identity(os.getpid()), "test-run-key")
        query = {"archiveId": "sample", "messageId": "Unicode标记", "cursor": None, "wait": 0}
        try:
            assert await peer.read(query) == await peer.read(query) == reply
            assert len(connections) == 1
            assert len(requests) == 2
            for line, headers, body in requests:
                assert line == f"POST {ipc.LIVE_READ_PATH} HTTP/1.1"
                assert headers[ipc.LIVE_KEY_HEADER.lower()] == "test-run-key"
                assert "cookie" not in headers and "authorization" not in headers
                assert body == query
        finally:
            await peer.close()


@pytest.mark.asyncio
async def test_reused_pid_or_foreign_listener_receives_no_request_bytes():
    record = identity(os.getpid())
    record["createTime"] -= 60
    async with local_gateway(lambda: (200, b"", b"{}")) as (port, connections, requests):
        peer = ipc.LivePeer("127.0.0.1", port, record, "must-be-withheld")
        try:
            with pytest.raises(AdminError) as error:
                await peer.read({})
            assert (error.value.status, error.value.code) == (503, "live_unavailable")
            assert connections and not requests
        finally:
            await peer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("upstream", "headers", "payload", "expected"), [
    (302, b"Location: http://127.0.0.1:1/private\r\n", b"{}", (503, "live_unavailable")),
    (404, b"", b'{"error":"session_not_found","detail":"sensitive"}', (404, "session_not_found")),
    (409, b"", b'{"error":"private details"}', (503, "live_unavailable")),
    (403, b"", b'{"error":"live_private"}', (503, "live_unavailable")),
    (200, b"", b'{"text":"' + b"x" * 100 + b'"}', (503, "live_unavailable")),
    (200, b"Content-Encoding: gzip\r\n", b"{}", (503, "live_unavailable")),
])
async def test_only_safe_errors_cross_boundary_and_replies_are_bounded(monkeypatch, upstream, headers, payload, expected):
    monkeypatch.setattr(ipc, "MAX_REPLY", 80)
    async with local_gateway(lambda: (upstream, headers, payload)) as (port, _, requests):
        peer = ipc.LivePeer("127.0.0.1", port, identity(os.getpid()), "test-run-key")
        try:
            with pytest.raises(AdminError) as error:
                await peer.read({})
            assert (error.value.status, error.value.code) == expected
            assert error.value.detail is None and len(requests) == 1
        finally:
            await peer.close()
