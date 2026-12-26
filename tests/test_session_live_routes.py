"""Exercise public/private live HTTP boundaries including changes during a long poll."""
import asyncio
import hashlib
import json
import logging
import os

import httpx
import pytest
from starlette.applications import Starlette

from tests import test_session_archive as archive_fixture
from tests.admin_client import login, reader_app
from tests.test_gateway import MCP_URLS, _root_config, _set_upstream_client
from tests.test_gateway_paths import managed_gateway
from tests.test_session_admin import ADMIN, CHAT, PREFIX
from vastarmorai_service_manager import cli, gateway, session_archive, session_live_routes
from vastarmorai_service_manager.admin_auth import API_PATH
from vastarmorai_service_manager.admin_listener import AdminListener
from vastarmorai_service_manager.processes import identity
from vastarmorai_service_manager.session_live_ipc import LivePeer
from vastarmorai_service_manager.supervisor import reserve_listener


SOURCE = "23" * 32
PRIVATE = "/vastarmorai/internal/session-live/read"
WRITER = "/vastarmorai/archive/live"
KEY = "test-run-key"


def start(conv="first"):
    return {"convId": conv, "epoch": 1, "op": "start", "messageId": "m1", "generation": 1, "seq": 0,
            "title": "Live question", "current": True,
            "node": {"id": "m1", "parent": None, "role": "assistant", "type": "text", "timestamp": 123}}


@pytest.mark.asyncio
async def test_live_rejects_old_start_before_reserving_a_fresh_archive(tmp_path):
    db = tmp_path / "sessions.sqlite3"
    run_id = "a" * 32
    app = Starlette(routes=session_live_routes.gateway_live_routes(db, [CHAT], KEY, run_id=run_id))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=CHAT,
                                 headers={"origin": CHAT, "x-archive-source": SOURCE}) as client:
        stale = await client.post(WRITER, json={**start(), "run": "b" * 32})
        assert stale.status_code == 410 and not db.exists()
        current = await client.post(WRITER, json={**start(), "run": run_id})
        assert current.status_code == 200 and current.json()["run"] == run_id


@pytest.mark.asyncio
async def test_private_gateway_role_registers_both_live_endpoints_with_its_run_key(tmp_path, monkeypatch):
    config, _ = managed_gateway(tmp_path, monkeypatch, allowedOrigins=[CHAT])
    apps = []
    monkeypatch.setenv("VASTARMORAI_SESSION_LIVE_KEY", KEY)
    monkeypatch.setattr(gateway, "serve_gateway", lambda app, **settings: apps.append(app))
    assert cli._private_role(["_gateway", "--config", str(config), "--llama-url", "http://127.0.0.1:12345"]) == 0
    assert "VASTARMORAI_SESSION_LIVE_KEY" not in os.environ
    async with httpx.AsyncClient(transport=httpx.ASGITransport(apps[0]), base_url=CHAT) as client:
        result = await client.post(WRITER, json=start(), headers={"Origin": CHAT, "X-Archive-Source": SOURCE})
        result.raise_for_status()
        response = await client.post(PRIVATE, json={"archiveId": None, "messageId": None, "cursor": None, "wait": 0},
                                     headers={"x-vastarmor-live-key": KEY})
        response.raise_for_status()
        assert [row["id"] for row in response.json()["sessions"]] == [result.json()["archiveId"]]


@pytest.mark.asyncio
async def test_writer_confined_to_its_source_and_reader_confined_to_supervised_peer(tmp_path):
    db = tmp_path / "sessions.sqlite3"
    app = Starlette(routes=session_live_routes.gateway_live_routes(db, [CHAT], KEY))
    origin = {"Origin": CHAT, "X-Archive-Source": SOURCE}
    read = {"archiveId": None, "messageId": None, "cursor": None, "wait": 0}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=CHAT) as client:
        assert (await client.post(WRITER, json=start())).status_code == 403
        assert (await client.post(WRITER, json=start(), headers={**origin, "Origin": "http://another-host"})).status_code == 403
        assert not db.exists()
        assert (await client.post(PRIVATE, json=read, headers=origin)).status_code == 403
        assert (await client.post(PRIVATE, json=read, headers={"x-vastarmor-live-key": KEY, "Forwarded": "for=local"})).status_code == 403
        invalid = {**start(), "node": None}
        assert (await client.post(WRITER, json=invalid, headers=origin)).status_code == 400
        assert not db.exists()
        removal = {"convId": "first", "epoch": 1, "messageId": "m1", "generation": 2,
                   "op": "remove", "seq": 0}
        assert (await client.post(WRITER, json={**removal, "convId": "other"}, headers=origin)).status_code == 410
        assert not db.exists()
        registered = await client.post(WRITER, json=start(), headers=origin)
        assert registered.status_code == 200, registered.text
        ack = registered.json()
        body = {**start(), "op": "patch", "archiveId": ack["archiveId"], "run": ack["run"],
                "seq": 1, "contentOffset": 0, "content": "draft-secret"}
        wrong = await client.post(WRITER, json=body, headers={**origin, "X-Archive-Source": "56"*32})
        assert wrong.status_code == 410
        assert (await client.post(WRITER, json=body, headers=origin)).status_code == 200
        private = {"x-vastarmor-live-key": KEY}
        catalog = (await client.post(PRIVATE, json=read, headers=private)).json()
        assert [row["id"] for row in catalog["sessions"]] == [ack["archiveId"]]
        assert "draft-secret" not in json.dumps(catalog)
        detail = {**read, "archiveId": ack["archiveId"], "messageId": "m1"}
        for invalid in (1, "1", None):
            assert (await client.post(PRIVATE, json={**detail, "bodyOnly": invalid}, headers=private)).status_code == 400
        assert (await client.post(PRIVATE, json={**read, "bodyOnly": True}, headers=private)).status_code == 400
        assert "draft-secret" in (await client.post(PRIVATE, json=detail, headers=private)).text
        removed = await client.post(WRITER, json=removal, headers=origin)
        assert removed.status_code == 200 and removed.json()["seq"] == 0
        after = (await client.post(PRIVATE, json=detail, headers=private)).json()
        assert after["nodes"] == [] and after["body"] is None
        obsolete = await client.post(WRITER, json=start(), headers=origin)
        assert obsolete.status_code == 410 and obsolete.json()["error"] == "live_generation_withdrawn"
        identified = await client.post(WRITER, json={**start(), "archiveId": ack["archiveId"]}, headers=origin)
        assert identified.json()["superseded"]


class GatedPeer:
    def __init__(self, result):
        self.result = result
        self.entered = asyncio.Event()
        self.resume = asyncio.Event()

    async def read(self, _query):
        self.entered.set()
        await self.resume.wait()
        return self.result

    async def close(self):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["logout", "delete", "delete-catalog"])
async def test_managed_long_poll_rechecks_identity_and_login_at_delivery(tmp_path, action):
    db = tmp_path / "sessions.sqlite3"
    archive_id = session_archive.reserve_live_archive(db, hashlib.sha256(SOURCE.encode()).hexdigest(), "test", 1)
    result = ({"sessions": [{"id": archive_id, "epoch": 1, "title": "draft-secret"}], "cursor": "c"}
              if action == "delete-catalog" else {"epoch": 1, "body": {"content": "draft-secret"}})
    peer = GatedPeer(result)
    app = reader_app(tmp_path, live_peer=peer)
    url = PREFIX + ("/live" if action == "delete-catalog" else "/" + archive_id + "/live")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=ADMIN, headers={"origin": ADMIN}) as client:
        assert (await client.get(url)).status_code == 401
        await login(client)
        assert (await client.get(url + "?wait=nan")).status_code == 400
        pending = asyncio.create_task(client.get(url))
        await asyncio.wait_for(peer.entered.wait(), 1)
        if action == "logout":
            assert (await client.post(API_PATH + "/logout", json={})).status_code == 200
        else:
            assert (await client.post(PREFIX + "/delete", json={"ids": [archive_id]})).status_code == 200
        peer.resume.set()
        reply = await pending
        assert "draft-secret" not in reply.text
        if action == "delete-catalog":
            assert reply.json()["sessions"] == []
        else:
            assert reply.status_code == (401 if action == "logout" else 404)


@pytest.mark.asyncio
async def test_failed_live_request_omits_private_exception_from_log(tmp_path, caplog, monkeypatch):
    def fail(_frame):
        raise RuntimeError("private fixture fragment")
    monkeypatch.setattr(session_live_routes, "validate_start", fail)
    caplog.set_level(logging.INFO, "vastarmorai.gateway")
    raw = {**_root_config(allowedOrigins=[CHAT]), "usageDb": str(tmp_path / "usage.sqlite3")}
    app = gateway.create_gateway_app(raw, "http://127.0.0.1:12345", MCP_URLS, live_key=KEY)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=CHAT) as client:
        response = await client.post(WRITER, json=start(), headers={"Origin": CHAT, "X-Archive-Source": SOURCE})
        assert response.status_code == 500
    assert "private fixture fragment" not in caplog.text
    assert "session_live" in caplog.text


@pytest.mark.asyncio
async def test_live_credential_is_removed_from_upstream_requests_and_responses():
    seen = []
    def remote(request):
        seen.append(request.headers)
        return httpx.Response(200, content=b"ok", headers={"x-vastarmor-live-key": "remote-value"})
    app = gateway.create_gateway_app(_root_config(enableCorsProxy=True), "http://127.0.0.1:12345", MCP_URLS)
    async with httpx.AsyncClient(transport=httpx.MockTransport(remote)) as upstream:
        _set_upstream_client(app, upstream)
        app.state.proxy.relay_client = upstream
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=CHAT) as client:
            llama = await client.get("/v1/models", headers={"x-vastarmor-live-key": KEY})
            relay = await client.get("/cors-proxy", params={"url": "https://example.org/icon"},
                                     headers={"x-llama-server-proxy-header-x-vastarmor-live-key": KEY})
        assert llama.status_code == relay.status_code == 200
        assert "x-vastarmor-live-key" not in llama.headers and "x-vastarmor-live-key" not in relay.headers
        assert len(seen) == 2 and all("x-vastarmor-live-key" not in headers for headers in seen)


@pytest.mark.asyncio
async def test_admin_reads_uncommitted_fields_over_the_verified_loopback_connection(tmp_path):
    sock = reserve_listener("127.0.0.1", 0, "live test")
    port = sock.getsockname()[1]
    chat = f"http://127.0.0.1:{port}"
    raw = {**_root_config(port=port, allowedOrigins=[chat]), "usageDb": str(tmp_path / "usage.sqlite3")}
    server = AdminListener(gateway.create_gateway_app(raw, "http://127.0.0.1:12345", MCP_URLS, live_key=KEY), sock)
    peer = LivePeer("127.0.0.1", port, identity(os.getpid()), KEY)
    app = reader_app(tmp_path, live_peer=peer)
    try:
        server.start(5)
        async with (httpx.AsyncClient(base_url=chat, trust_env=False, headers={"origin": chat, "x-archive-source": SOURCE}) as writer,
                    httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=ADMIN, headers={"origin": ADMIN}) as reader):
            await login(reader)
            first = await writer.post(WRITER, json=start())
            first.raise_for_status()
            ack = first.json()
            active = (await reader.get(PREFIX + "/live", params={"wait": 0})).json()
            assert [row["id"] for row in active["sessions"]] == [ack["archiveId"]]
            url = PREFIX + "/" + ack["archiveId"] + "/live"
            initial = (await reader.get(url, params={"message": "m1", "wait": 0})).json()
            frame = {"convId": "first", "epoch": 1, "op": "patch", "archiveId": ack["archiveId"], "run": ack["run"],
                     "messageId": "m1", "generation": 1, "seq": 1, "contentOffset": 0, "content": "已收到🪴"}
            pending = asyncio.create_task(reader.get(url, params={"message": "m1", "cursor": initial["cursor"]}))
            (await writer.post(WRITER, json=frame)).raise_for_status()
            update = await asyncio.wait_for(pending, 5)
            assert update.json()["body"]["content"] == "已收到🪴"
            child = {**start(), "messageId": "m2", "node": {"id": "m2", "parent": "m1", "role": "assistant",
                                                             "type": "text", "timestamp": 124}}
            (await writer.post(WRITER, json=child)).raise_for_status()
            (await writer.post(WRITER, json={**frame, "messageId": "m2", "content": "descendant-preview"})).raise_for_status()
            ancestor = await reader.get(url, params={"message": "m1", "wait": 0, "bodyOnly": "1"})
            ancestor.raise_for_status()
            assert ancestor.json()["nodes"] == [] and ancestor.json()["body"]["content"] == "已收到🪴"
            assert "descendant-preview" not in ancestor.text
            topology = await reader.get(url, params={"message": "m1", "wait": 0, "bodyOnly": "0"})
            assert [n["id"] for n in topology.json()["nodes"]] == ["m1", "m2"]
            for invalid in ("true", "", "2"):
                assert (await reader.get(url, params={"message": "m1", "bodyOnly": invalid})).status_code == 400
            assert (await reader.get(url, params={"bodyOnly": "1"})).status_code == 400
            assert session_archive.live_archive_states(tmp_path / "sessions.sqlite3", [ack["archiveId"]]) == {ack["archiveId"]: (1, 0)}
    finally:
        await peer.close()
        server.stop()


@pytest.mark.asyncio
async def test_continuous_patches_without_heartbeat_renew_the_unpublished_archive(tmp_path, monkeypatch):
    db = tmp_path / "sessions.sqlite3"
    now = [10000]
    monkeypatch.setattr(session_live_routes, "monotonic", lambda: now[0])
    monkeypatch.setattr(session_archive, "_now", lambda: now[0])
    checks = []
    original = session_archive.touch_live_archive
    def touch(*args):
        checks.append(now[0])
        return original(*args)
    monkeypatch.setattr(session_live_routes, "touch_live_archive", touch)
    app = Starlette(routes=session_live_routes.gateway_live_routes(db, [CHAT], KEY))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=CHAT,
                                 headers={"origin": CHAT, "x-archive-source": SOURCE}) as client:
        ack = (await client.post(WRITER, json=start())).json()
        seq = 0
        for _ in range(session_archive.LIVE_RESERVATION_TTL // 30 + 2):
            now[0] += 30
            for _ in range(3):
                seq += 1
                frame = {"convId": "first", "archiveId": ack["archiveId"], "run": ack["run"], "epoch": 1,
                         "generation": 1, "messageId": "m1", "op": "patch", "seq": seq,
                         "contentOffset": seq-1, "content": "x"}
                (await client.post(WRITER, json=frame)).raise_for_status()
            assert session_archive.expire_live_reservations(db) == 0
        assert 1 < len(checks) <= seq // 3
        assert session_archive.live_archive_states(db, [ack["archiveId"]]) == {ack["archiveId"]: (1, 0)}
        with session_archive.open_db(db) as conn, session_archive._write(conn):
            assert session_archive.delete_archives(conn, [ack["archiveId"]]) == 1
        now[0] += 31
        assert (await client.post(WRITER, json={**frame, "seq": seq+1, "contentOffset": seq})).status_code == 410


@pytest.mark.asyncio
async def test_oversize_request_reports_gap_until_the_exact_final_payload_is_published(tmp_path):
    db = tmp_path / "sessions.sqlite3"
    origin = archive_fixture.ORIGIN
    source = archive_fixture.SOURCE
    app = Starlette(routes=session_live_routes.gateway_live_routes(db, [origin], KEY))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=origin) as client:
        headers = {"origin": origin, "x-archive-source": source}
        initial = start(archive_fixture.CONVERSATION)
        ack = (await client.post(WRITER, json=initial, headers=headers)).json()
        base = {"archiveId": ack["archiveId"], "run": ack["run"], "convId": initial["convId"],
                "epoch": 1, "generation": 1, "messageId": "m1"}
        async def send(op, seq, **fields):
            return await client.post(WRITER, json={**base, "op": op, "seq": seq, **fields}, headers=headers)
        assert (await send("patch", 1, contentOffset=0, content="prefix")).is_success
        assert (await send("patch", 2, contentOffset=6, content="z" * (2*1024**2))).status_code == 413
        assert (await send("gap", 2)).is_success
        final = archive_fixture.body(archive_fixture.message("m1", "assistant", "prefix + complete response"))
        sha = hashlib.sha256(final).hexdigest()
        assert not (await send("finish", 3, sha256=sha)).json()["archived"]
        query = {"archiveId": ack["archiveId"], "messageId": "m1", "cursor": None, "wait": 0}
        view = (await client.post(PRIVATE, json=query, headers={"x-vastarmor-live-key": KEY})).json()
        assert view["body"]["content"] == "prefix" and view["body"]["status"] == "gap"
        with archive_fixture.browser(db) as publisher:
            archive_fixture.publish(publisher, 1, 1, {"message:m1": final, "header": archive_fixture.header("m1")})
        closed = (await send("ping", 3)).json()
        assert closed["publishedSha"] == sha and closed["archived"]


@pytest.mark.asyncio
async def test_parallel_writer_confirmations_query_only_their_own_message(tmp_path, monkeypatch):
    db = tmp_path / "sessions.sqlite3"
    checked = []
    original = session_archive.published_message_hashes
    def hashes(path, archive_id, epoch, message_ids):
        checked.append(list(message_ids))
        return original(path, archive_id, epoch, message_ids)
    monkeypatch.setattr(session_live_routes, "published_message_hashes", hashes)
    origin = archive_fixture.ORIGIN
    app = Starlette(routes=session_live_routes.gateway_live_routes(db, [origin], KEY))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=origin) as client:
        headers = {"origin": origin, "x-archive-source": archive_fixture.SOURCE}
        ids = [f"answer-{i}" for i in range(16)]
        records = {"header": archive_fixture.header(ids[-1])}
        base = {"epoch": 1, "convId": archive_fixture.CONVERSATION, "generation": 1}
        async def write(mid, op, seq, **fields):
            response = await client.post(WRITER, json={**base, "messageId": mid, "op": op, "seq": seq, **fields},
                                         headers=headers)
            response.raise_for_status()
            return response.json()
        for mid in ids:
            row = archive_fixture.message(mid, "assistant", mid)
            ack = await write(mid, "start", 0, node=row)
            base.update(archiveId=ack["archiveId"], run=ack["run"])
            records["message:" + mid] = wire = archive_fixture.body(row)
            await write(mid, "finish", 1, sha256=hashlib.sha256(wire).hexdigest())
        assert checked == [[mid] for mid in ids]
        checked.clear()
        for mid in ids:
            await write(mid, "ping", 1)
        assert checked == [[mid] for mid in ids]
        checked.clear()
        query = {"archiveId": base["archiveId"], "messageId": ids[-1], "cursor": None, "wait": 0}
        private = {"x-vastarmor-live-key": KEY}
        (await client.post(PRIVATE, json={**query, "bodyOnly": True}, headers=private)).raise_for_status()
        assert checked == [[ids[-1]]]
        checked.clear()
        with archive_fixture.browser(db) as publisher:
            archive_fixture.publish(publisher, 1, 1, records)
        result = await client.post(PRIVATE, json=query, headers=private)
        result.raise_for_status()
        assert result.json()["body"]["status"] == "archived"
        assert checked == [ids]
        checked.clear()
        for mid in ids:
            assert (await write(mid, "ping", 1))["archived"]
        assert checked == []


@pytest.mark.asyncio
async def test_live_archive_access_recovers_after_rejected_path(tmp_path):
    db = tmp_path / "sessions.sqlite3"
    app = Starlette(routes=session_live_routes.gateway_live_routes(db, [CHAT], KEY))
    peer = GatedPeer({"epoch": 1})
    peer.resume.set()
    manager = reader_app(tmp_path, live_peer=peer)
    async with (
        httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=CHAT) as client,
        httpx.AsyncClient(transport=httpx.ASGITransport(manager), base_url=ADMIN, headers={"origin": ADMIN}) as reader,
    ):
        await login(reader)
        origin = {"origin": CHAT, "x-archive-source": SOURCE}
        private = {"x-vastarmor-live-key": KEY}
        ack = (await client.post(WRITER, json=start(), headers=origin)).raise_for_status().json()
        archive_id = ack["archiveId"]
        finish = {**start(), "archiveId": archive_id, "run": ack["run"], "op": "finish", "seq": 1, "sha256": "ab" * 32}
        (await client.post(WRITER, json=finish, headers=origin)).raise_for_status()
        query = {"archiveId": archive_id, "messageId": "m1", "cursor": None, "wait": 0}
        live = PREFIX + "/" + archive_id + "/live"
        alias = tmp_path / "unexpected-link"
        alias.hardlink_to(db)
        try:
            for response in (
                await client.post(WRITER, json=start("other"), headers=origin),
                await client.post(WRITER, json={**start("missing"), "op": "remove"}, headers=origin),
                await client.post(PRIVATE, json=query, headers=private),
                await reader.get(live),
            ):
                assert response.status_code == 503
                assert response.json() == {"error": "live_unavailable"}
        finally:
            alias.unlink()
        (await client.post(WRITER, json=start("other"), headers=origin)).raise_for_status()
        (await client.post(PRIVATE, json=query, headers=private)).raise_for_status()
        (await reader.get(live)).raise_for_status()


@pytest.mark.asyncio
async def test_reservation_cleanup_retries_after_rejected_path(tmp_path, monkeypatch):
    from types import SimpleNamespace

    db = tmp_path / "sessions.sqlite3"
    identifier = session_archive.reserve_live_archive(db, SOURCE, "stale", 1)
    later = session_archive._now() + session_archive.LIVE_RESERVATION_TTL + 1
    monkeypatch.setattr(session_archive, "_now", lambda: later)
    alias = tmp_path / "unexpected-link"
    alias.hardlink_to(db)
    delays = asyncio.Queue()
    resume = asyncio.Event()

    async def pause(delay):
        delays.put_nowait(delay)
        await resume.wait()
        resume.clear()

    monkeypatch.setattr(session_live_routes, "asyncio", SimpleNamespace(
        create_task=asyncio.create_task, sleep=pause, gather=asyncio.gather,
    ))
    async with session_live_routes.live_reservation_cleanup(db):
        assert await asyncio.wait_for(delays.get(), 3) == 60
        alias.unlink()
        assert session_archive.lookup_live_archive(db, SOURCE, "stale", 1) == identifier
        resume.set()
        assert await asyncio.wait_for(delays.get(), 3) == 60
        assert session_archive.lookup_live_archive(db, SOURCE, "stale", 1) is None
