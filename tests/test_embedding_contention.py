"""Two supervised readers can outlive either short SQLite timeout during publication."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import sqlite3
from threading import Barrier, Event, current_thread
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.test_materials_retrieval import FIRST, SETTINGS, VECTOR, repository
from vastarmorai_mcp_materials import database, vector_store
from vastarmorai_mcp_materials.config import MaterialSettings
from vastarmorai_mcp_materials.database_index import DatabaseIndex
from vastarmorai_service_manager.materials_sync import embeddings
from vastarmorai_service_manager.request_gate import Writes


@pytest.mark.parametrize("locked", ["publication", "cache"])
def test_two_readers_delay_commit_without_losing_hybrid_retrieval(repository, monkeypatch, locked):
    path = repository.path
    settings = MaterialSettings(path.parent, 3, 5, 2000, 6000, path, embedding=SETTINGS)
    readers = [DatabaseIndex(settings) for _ in range(2)]
    source = repository.snapshot()
    version = repository.stage(source.version, {FIRST: source.documents[FIRST] + "\n补充材料"})
    barrier, release, stop = Barrier(3, timeout=5), Event(), Event()
    reader, check = database.reader, vector_store.check_rows

    def hold():
        if current_thread().name.startswith("mcp") and not release.is_set():
            barrier.wait()
            assert release.wait(5)

    @contextmanager
    def snapshot(path, *, timeout=2.0):
        with reader(path, timeout=timeout) as db:
            yield db
            if timeout == 2.0:
                hold()

    def load(*args, **kwargs):
        check(*args, **kwargs)
        hold()

    # Extend real read transactions. All writes and their timeouts are unchanged.
    if locked == "publication":
        monkeypatch.setattr(database, "reader", snapshot)
    else:
        monkeypatch.setattr(vector_store, "check_rows", load)
    monkeypatch.setattr(embeddings, "request_embeddings", Mock(return_value=[VECTOR]))
    writes, log, revisions, states = Writes(), Mock(), [], []
    pending = []

    def report(phase, done, total, reason):
        states.append((phase, done, total, reason))
        if phase == "ready" and not pending:
            pending.extend(pool.submit(index.refresh_if_changed) for index in readers)
            barrier.wait()
            writes.materials_busy = True
            pending.append(pool.submit(repository.activate, version, source.version))
            if locked == "cache":
                pending[-1].result(timeout=5)
                writes.materials_busy = False
        elif phase == "waiting" and "占用" in reason:
            release.set()
            pending[-1].result(timeout=5)
            writes.materials_busy = False
        elif phase in ("unavailable", "ready"):
            stop.set()

    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="mcp") as pool:
        deadline = monotonic() + 10
        try:
            embeddings.run_index(path, SETTINGS, lambda: stop.is_set() or monotonic() > deadline,
                                 writes, report, lambda: True, log=log, indexed_revision=revisions.append)
        finally:
            release.set()
            barrier.abort()
        for job in pending:
            job.result(timeout=5)
    log.warning.assert_not_called()
    assert any(row[:3] == ("waiting", 0, 0) and "占用" in row[3] for row in states)
    assert revisions == [source.head.revision, repository.head().revision]
    assert states[-1][0] == "ready" and not writes.active
    for index in readers:
        index.refresh_if_changed()
        assert index._ready and index._ready.version == version


def _faults(repository, monkeypatch, code, attempts):
    failure = sqlite3.OperationalError("database is locked")
    if code:
        failure.sqlite_errorcode = getattr(sqlite3, code)
        failure.sqlite_errorname = code
    sleeps, states, log = [], [], Mock()
    monkeypatch.setattr(embeddings, "_refresh", Mock(side_effect=failure))
    monkeypatch.setattr(embeddings, "time", SimpleNamespace(sleep=sleeps.append))

    def report(phase, done, total, reason):
        states.append((phase, reason, sum(sleeps)))

    embeddings.run_index(repository.path, SETTINGS, lambda: len(states) >= attempts,
                         Writes(), report, lambda: True, log=log)
    return states, log


@pytest.mark.parametrize("code", ["SQLITE_BUSY", "SQLITE_BUSY_SNAPSHOT", "SQLITE_LOCKED", "SQLITE_LOCKED_SHAREDCACHE"])
def test_sustained_lock_is_visible_after_bounded_retries(repository, monkeypatch, code):
    states, log = _faults(repository, monkeypatch, code, 5)
    assert [phase for phase, _, _ in states] == ["waiting"] * 3 + ["unavailable"] * 2
    assert [elapsed for _, _, elapsed in states] == [0, 0.25, 0.75, 1.75, 6.75]
    assert "持续被占用" in states[-1][1] and code in states[-1][1]
    log.warning.assert_called_once()


@pytest.mark.parametrize("code", ["SQLITE_IOERR_READ", "SQLITE_FULL", "SQLITE_ERROR", None])
def test_uncoded_or_non_lock_error_is_reported_immediately_despite_its_text(repository, monkeypatch, code):
    states, log = _faults(repository, monkeypatch, code, 2)
    assert [phase for phase, _, _ in states] == ["unavailable", "unavailable"]
    assert [elapsed for _, _, elapsed in states] == [0, 5]
    assert (code or "OperationalError") in states[0][1]
    log.warning.assert_called_once()
