"""Pause a local ASGI download and change its authorization before the next write."""

import asyncio
import sqlite3
import threading
from types import SimpleNamespace

import pytest
from starlette.requests import ClientDisconnect

from tests.test_knowledge_store import _KEY, repo
from vastarmorai_service_manager.admin_auth import AdminError, Session
from vastarmorai_service_manager.materials_sync import catalog, downloads
from vastarmorai_service_manager.request_gate import Writes


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
@pytest.mark.parametrize(("kind", "change"), [
    ("database", "restrict"), ("version", "switch"), ("asset", "restrict"),
    ("asset", "before-first"), ("waiting", "cancel-wait"), ("database", "history"),
])
async def test_export_rechecks_current_authorization_before_each_write(repo, spec, kind, change):
    data = b"synthetic asset " * (192 * 1024)
    digest = repo.put_blob(data)
    repo.refresh(1, sources={}, assets={"image": {"mime": "image/png", "sha256": digest}},
                 links={_KEY: ["image"]})
    revision = repo.head().revision
    manager = downloads.Downloads(Writes(), repo.path.parent)
    owner = Session("test", float("inf"))
    changed = False

    def waiting(*, check_only=False):
        if changed:
            raise catalog.StaleRevision("wait no longer valid")
        if not check_only:
            return "pending.png", data

    task = manager.start(owner, repo.path, digest if kind == "asset" else None, revision=revision,
                         version=1 if kind == "version" else None, waiting=waiting if kind == "waiting" else None)
    ticket = manager.tickets[task]
    await ticket.task
    folder = ticket.folder.path
    size = (folder / "snapshot").stat().st_size
    assert size >= len(data)
    request = SimpleNamespace(method="GET", headers={}, path_params={"token": ticket.token})
    response = await manager.claim(owner, request)
    chunks, finished = [], False

    def update():
        if change == "switch":
            repo.activate(repo.stage(1, {}), 1)
        elif change == "history":
            repo.start("test", "check")
            repo.finish("test", "success", {"complete": True})
        elif change != "cancel-wait":
            repo.restrict({_KEY: "withdrawn"})
        assert (repo.head().revision == revision) == (change in {"history", "cancel-wait"})

    async def send(message):
        nonlocal changed, finished
        if message["type"] == "http.response.start":
            assert int(dict(message["headers"])[b"content-length"]) == size
        else:
            if message["body"]:
                assert not changed or change == "history", "the next block escaped after authorization changed"
                chunks.append(len(message["body"]))
            finished = not message["more_body"]
        if not changed and (chunks or change == "before-first"):
            # Backpressure must not keep a SQLite transaction or the publication lock open.
            assert not manager.writes.materials_busy and not manager.writes.active
            await asyncio.to_thread(update)
            changed = True

    async def receive():
        await asyncio.Event().wait()

    async with asyncio.timeout(10):
        if change == "history":
            await response({"asgi": {"spec_version": spec}}, receive, send)
            assert finished and len(chunks) > 1 and sum(chunks) == size
        else:
            with pytest.raises(ClientDisconnect):
                await response({"asgi": {"spec_version": spec}}, receive, send)
            assert not finished and len(chunks) == (0 if change == "before-first" else 1)
            assert sum(chunks) < size
    assert changed and not folder.exists() and not manager.tickets
    with pytest.raises(AdminError, match="materials_not_found"):
        await manager.claim(owner, request)


@pytest.mark.parametrize("failure", [OSError, sqlite3.OperationalError, ValueError])
async def test_unreadable_revision_aborts_after_the_last_verified_block(tmp_path, failure):
    path = tmp_path / "snapshot"
    path.write_bytes(b"a" * downloads.CHUNK_BYTES + b"never sent")
    event_loop_thread = threading.get_ident()
    calls, writes = [], []

    def check():
        assert threading.get_ident() != event_loop_thread
        calls.append("checked")
        if len(calls) > 1:
            raise failure("private database detail")

    async def send(message):
        if message["type"] == "http.response.body":
            assert len(calls) == len(writes) + 1
            writes.append(message["body"])

    response = downloads._Download(path, "test.sqlite3", path.unlink, check)
    with pytest.raises(ClientDisconnect) as aborted:
        await response({"asgi": {"spec_version": "2.4"}}, None, send)
    assert len(calls) == 2 and writes == [b"a" * downloads.CHUNK_BYTES]
    assert "private" not in str(aborted.value) and not path.exists()
