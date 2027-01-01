"""A local verification channel with a mock model and a managed reader."""
from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import anyio
import pytest

from vastarmorai_mcp_materials import database, knowledge_verify as client
from vastarmorai_service_manager import admin, state
from vastarmorai_service_manager.admin_listener import AdminListener
from vastarmorai_service_manager.materials_sync import knowledge_store, knowledge_verify as server
from vastarmorai_service_manager.materials_sync.embedding_runtime import EmbeddingRuntime
from vastarmorai_service_manager.supervisor import reserve_listener


NAME = "vastarmorai-mcp-materials"


class _Completion(AsyncMock):
    """Enter the synthetic model only after the foreground handoff."""

    async def __call__(self, *args, on_send, **kwargs):
        on_send()
        return await super().__call__(*args, **kwargs)


def _public(item):
    return database.serving_pair({k: v for k, v in item.items() if k != "restriction"})


@pytest.fixture
def manager(monkeypatch):
    logger = logging.getLogger("test-knowledge-verify")
    head = SimpleNamespace(revision="rev")
    scheduler = SimpleNamespace(repository=SimpleNamespace(head=lambda: head), available=True, log=logger,
                                vision=SimpleNamespace(unreleased=False, target=object()), embedding=EmbeddingRuntime(False, logger))
    manager = SimpleNamespace(knowledge_keys={}, database_readers={NAME}, materials_sync=scheduler,
                              route_generation=1, stop_event=threading.Event(), runtime={"status": "running"},
                              sampler=object(), instance_states={NAME: {"status": "running"}})

    @asynccontextmanager
    async def connection(_sampler):
        yield "managed-model"

    monkeypatch.setattr(server.model, "connection", connection)
    monkeypatch.setattr(server.model, "resident", AsyncMock(return_value=(1, 2, 3.0)))
    monkeypatch.setattr(server.model, "slots", AsyncMock(return_value={1: True, 2: False}))
    monkeypatch.setattr(server.model, "complete", _Completion(return_value='{"selected":[1]}'))
    monkeypatch.setattr(server.model, "released", AsyncMock())
    return manager


@pytest.fixture
def channel(manager, tmp_path, monkeypatch):
    sock = reserve_listener("127.0.0.1", 0, "核读单元测试")
    port = sock.getsockname()[1]
    manager.config = SimpleNamespace(raw={"admin": {"port": port}})
    descriptor = server.issue_peer(manager, NAME)
    peer = json.loads(descriptor)
    manager.mcp_owners = {NAME: {"pid": peer["pid"], "createTime": peer["createTime"]}}
    monkeypatch.setenv("VASTARMORAI_KNOWLEDGE_PEER", descriptor)
    monkeypatch.setattr(client, "_peer", {})
    client.initialize()
    assert "VASTARMORAI_KNOWLEDGE_PEER" not in os.environ
    app = admin.create_admin_app(manager, state.default_config_path(), tmp_path, port, tmp_path / "static")
    manager.preparation = SimpleNamespace(writes=app.state.writes)
    listener = AdminListener(app, sock)
    settings = SimpleNamespace(database=tmp_path / "materials.sqlite3")

    async def verify(entry=None, query="请核对测试环境", records=None, *, facts=None):
        if entry is None:
            entry = _public(knowledge_store.entry.return_value)
        return await anyio.to_thread.run_sync(partial(
            client.verify, settings, "rev", entry, 0, query, facts=facts, records=records,
        ))

    try:
        listener.start(5)
        yield verify
    finally:
        listener.stop()
