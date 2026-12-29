import asyncio
import threading

import httpx
import pytest
from starlette.applications import Starlette

from tests.fixtures.session_archive import ORIGIN, SOURCE
from vastarmorai_service_manager import session_archive, session_live_routes
from vastarmorai_service_manager.session_live_fence import LiveRemovalFence


def test_inflight_withdrawal_survives_expiry_and_capacity_backpressure():
    now = [100]
    fence = LiveRemovalFence(capacity=1, ttl=10, clock=lambda: now[0])
    key = ("source", "first", 1, "abc")
    other = ("source", "first", 1, "other")
    with fence.starting(key, 1) as first, fence.starting(key, 3) as newer:
        assert first.withdrawn_by is None
        assert fence.withdraw(key, 2)
        assert first.withdrawn_by == 2 and newer.withdrawn_by is None
        with fence.starting(other, 1) as unaffected:
            with pytest.raises(session_archive.ArchiveError) as busy:
                fence.withdraw(other, 2)
            assert busy.value.status == 429 and unaffected.withdrawn_by is None
        now[0] += 11
        assert not fence.withdraw(other, 2)
        assert first.withdrawn_by == 2 and newer.withdrawn_by is None
    now[0] += 11
    with fence.starting(key, 1) as after_retention:
        assert after_retention.withdrawn_by is None


def test_withdrawal_precedes_start_and_only_applies_to_its_own_source_epoch_and_generation():
    fence = LiveRemovalFence()
    key = ("source", "first", 1, "abc")
    assert not fence.withdraw(key, 2)
    for scope in (("second", "first", 1, "abc"), ("source", "second", 1, "abc"),
                  ("source", "first", 2, "abc"), ("source", "first", 1, "other")):
        with fence.starting(scope, 1) as allowed:
            assert allowed.withdrawn_by is None
    with fence.starting(key, 1) as obsolete, fence.starting(key, 3) as new:
        assert obsolete.withdrawn_by == 2
        assert new.withdrawn_by is None


def start(generation):
    return {"convId": "first", "epoch": 1, "op": "start", "messageId": "user", "generation": generation,
            "seq": 0, "node": {"id": "user", "role": "user", "parent": None, "type": "text", "timestamp": 10}}


REMOVAL = {"convId": "first", "epoch": 1, "op": "remove", "messageId": "user", "generation": 2, "seq": 0}
WRITER = "/vastarmorai/archive/live"
PRIVATE = "/vastarmorai/internal/session-live/read"
WRITER_HEADERS = {"Origin": ORIGIN, "X-Archive-Source": SOURCE}


@pytest.mark.asyncio
@pytest.mark.parametrize("newer_start", [False, True])
async def test_native_remove_during_first_reservation_fences_late_publication(tmp_path, monkeypatch, newer_start):
    db = tmp_path / "sessions.sqlite3"
    entered = threading.Event()
    release = threading.Event()
    original = session_archive.reserve_live_archive

    def reserve(*args):
        if not entered.is_set():
            entered.set()
            assert release.wait(10)
        return original(*args)

    monkeypatch.setattr(session_live_routes, "reserve_live_archive", reserve)
    app = Starlette(routes=session_live_routes.gateway_live_routes(db, [ORIGIN], "test-key"))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=ORIGIN) as client:
        delayed = asyncio.create_task(client.post(WRITER, json=start(1), headers=WRITER_HEADERS))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            withdrawn = await client.post(WRITER, json=REMOVAL, headers=WRITER_HEADERS)
            assert withdrawn.status_code == 410 and withdrawn.json()["error"] == "live_generation_withdrawn"
            assert not db.exists()
            if newer_start:
                (await client.post(WRITER, json=start(3), headers=WRITER_HEADERS)).raise_for_status()
        finally:
            release.set()
            first = await delayed
        first.raise_for_status()
        assert first.json()["superseded"]
        archive_id = first.json()["archiveId"]
        assert session_archive.live_archive_states(db, [archive_id]) == {archive_id: (1, 0)}
        route = {"archiveId": archive_id, "messageId": "user", "cursor": None, "wait": 0}
        result = await client.post(PRIVATE, json=route, headers={"x-vastarmor-live-key": "test-key"})
        result.raise_for_status()
        if newer_start:
            assert [node["generation"] for node in result.json()["nodes"]] == [3]
        else:
            assert result.json()["nodes"] == [] and result.json()["body"] is None


@pytest.mark.asyncio
async def test_remove_before_start_does_not_reserve_or_modify_the_database(tmp_path):
    db = tmp_path / "sessions.sqlite3"
    app = Starlette(routes=session_live_routes.gateway_live_routes(db, [ORIGIN], "test-key"))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=ORIGIN) as client:
        absent = await client.post(WRITER, json=REMOVAL, headers=WRITER_HEADERS)
        assert absent.status_code == 410 and absent.json()["error"] == "archive_deleted"
        obsolete = await client.post(WRITER, json=start(1), headers=WRITER_HEADERS)
        assert obsolete.status_code == 410 and obsolete.json()["error"] == "live_generation_withdrawn"
        assert not db.exists()
        current = await client.post(WRITER, json=start(3), headers=WRITER_HEADERS)
        current.raise_for_status()
        assert not current.json()["superseded"]
