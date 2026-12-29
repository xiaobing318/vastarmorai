"""Exercise actual SQLite files and the monitor writer with a per-test data directory."""
from contextlib import closing, contextmanager
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from scripts.private_files import PRIVATE_FILENAMES, PRIVATE_SUFFIX
from vastarmorai_service_manager import resource_store as store, state


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=10000.0, monotonic=time.monotonic)
    clock.time = lambda: clock.now
    monkeypatch.setattr(store, "time", clock)
    return clock


@contextmanager
def running(path):
    writer = store.ResourceStore(path)
    records = writer.start(store.time.time())
    try:
        yield writer, records
    finally:
        writer.stop(time.monotonic() + 3)
        assert not writer._thread.is_alive()


def host(at):
    return {"at": at, "intervalMs": 100, "breakBefore": False, "gpus": [], "cpuPercent": 0}


def request(at):
    return {"at": at, "route": "llama_completion", "status": 200, "outcome": "complete",
            "durationMs": 123.5, "requestBytes": 1, "responseBytes": 2}


def test_tail_commit_preserves_order_and_exact_observations(tmp_path, clock):
    at = clock.now
    model = {"name": "Example", "role": "main", "generation": "abcd", "at": at - 3,
             "statusAt": at - 2, "slotsAt": at - 1, "used": 5, "status": "loaded"}
    records = [
        ("services", at - 2, [{"id": "vastarmorai-mcp-test", "status": "running", "restarts": 0}]),
        ("volumes", at - 1, [{"roles": ["data", "models"], "total": None, "free": None}]),
        ("models", at, [model]),
        ("host", at, {**host(at), "gpus": [{"pci": "0000:aa:01.0", "linkAt": at - 2, "usage": 12}]}),
    ]
    folder = tmp_path / "隔离 测试"
    with running(folder) as (writer, previous):
        assert previous == [] and writer.status()["state"] == "pending"
        for event in records:
            writer.append(*event)
        assert not writer._path.exists()
    assert writer.status() == {"state": "ok", "dropped": 0, "reason": None, "lastWriteAt": at}
    with running(folder) as (_, restored):
        assert restored == records
    clock.now += store.RETENTION_SECONDS - 1
    with running(folder) as (writer, restored):
        assert restored == records[2:]
        writer.append("host", clock.now, host(clock.now))
    with closing(sqlite3.connect(writer._path)) as db:
        assert db.execute("SELECT COUNT(*) FROM events").fetchone() == (3,)


def test_latest_whole_request_batch_per_run_and_twenty_across_runs(tmp_path, clock):
    first = [request(clock.now - n) for n in range(1, 18)]
    second = [request(clock.now + n) for n in range(1, 10)]
    with running(tmp_path) as (writer, _):
        writer.append("requests", clock.now - .25, [request(clock.now - .5)])
        writer.append("requests", clock.now, first + [request(clock.now - 600)])
    clock.now += 10
    with running(tmp_path) as (writer, restored):
        assert restored == [("requests", clock.now - 10, first)]
        writer.append("requests", clock.now, second)
    clock.now += 10
    with running(tmp_path) as (writer, _):
        writer.append("requests", clock.now, [])
    with running(tmp_path) as (_, restored):
        assert restored == [("requests", clock.now, (second[::-1] + first)[:20])]


def test_request_expiry_on_disk_uses_completion_time_across_runs(tmp_path, clock):
    recent = request(clock.now - 1)
    with running(tmp_path) as (first, _):
        first.append("requests", clock.now, [recent, request(clock.now - 599)])
    clock.now += 1
    with running(tmp_path) as (second, _):
        second.append("requests", clock.now, [])

    def batches():
        with closing(sqlite3.connect(first._path)) as db:
            return {run: json.loads(blob) for run, blob in db.execute(
                "SELECT run,payload FROM events WHERE source='requests'")}

    assert batches() == {first._run: [recent], second._run: []}
    clock.now += 598
    with running(tmp_path) as (third, _):
        third.append("host", clock.now, host(clock.now))
    assert batches() == {first._run: [], second._run: []}
    with running(tmp_path) as (_, restored):
        assert restored[0] == ("requests", clock.now - 598, [])


def test_malformed_records_are_isolated_and_unknown_fields_never_reach_disk(tmp_path, clock):
    now = clock.now
    with running(tmp_path) as (writer, _):
        writer.append("requests", now, [{**request(now), "prompt": "private-request"}])
        writer.append("host", now, {**host(now), "password": "private-password"})
        writer.append("host", now, host(now))
    assert writer.status()["dropped"] == 2 and b"private-" not in writer._path.read_bytes()
    with closing(sqlite3.connect(writer._path, autocommit=True)) as db:
        for i, raw in enumerate([b"{", b"null", b'{"gpus":[],"at":10000}', b"\xff",
                                 json.dumps({**host(now), "cpuPercent": float("nan")}).encode()]):
            db.execute("INSERT INTO events VALUES (?, 'host', ?, ?, ?)", ("a" * 32, i, now, raw))
    with running(tmp_path) as (writer, restored):
        assert restored == [("host", now, host(now))]
        assert writer.status()["dropped"] == 5
        writer.append("host", now, host(now))
    assert writer.status()["state"] == "ok"


@pytest.mark.parametrize("foreign", [True, False])
def test_foreign_and_corrupt_files_are_preserved(tmp_path, foreign, clock):
    path = tmp_path / "resources.sqlite3"
    if foreign:
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE private_data(value TEXT)")
    else:
        path.write_bytes(b"not a database" * 100)
    initial = path.read_bytes()
    with running(tmp_path) as (writer, restored):
        assert not restored and writer.status()["state"] == "degraded"
        writer.append("host", clock.now, host(clock.now))
    assert path.read_bytes() == initial and writer.status()["dropped"] == 1


def test_failed_integrity_check_prevents_writing_to_known_schema(tmp_path, clock, monkeypatch):
    with running(tmp_path) as (writer, _):
        writer.append("host", clock.now, host(clock.now))
    initial = writer._path.read_bytes()
    checks = []

    class Damaged(sqlite3.Connection):
        def execute(self, query, *args):
            if query.startswith("PRAGMA quick_check"):
                checks.append(query)
                return super().execute("SELECT 'damaged'")
            return super().execute(query, *args)

    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, factory=Damaged, **kw))
    with running(tmp_path) as (writer, restored):
        assert not restored and writer.status()["state"] == "degraded"
        writer.append("host", clock.now, host(clock.now))
    assert len(checks) >= 2 and writer._path.read_bytes() == initial


def test_rollback_discards_previous_timeline_even_after_restart(tmp_path, clock):
    with running(tmp_path) as (writer, _):
        writer.append("host", clock.now - 50, host(clock.now - 50))
    with running(tmp_path) as (writer, previous):
        assert previous
        writer.append("host", clock.now, host(clock.now))
        clock.now -= 2
        writer.reset()
        writer.append("host", clock.now, host(clock.now))
    with running(tmp_path) as (_, restored):
        assert restored == [("host", clock.now, host(clock.now))]


def test_locked_database_respects_shutdown_and_cannot_commit_late(tmp_path, clock):
    with running(tmp_path) as (writer, _):
        writer.append("host", clock.now, host(clock.now))
    old = store.ResourceStore(tmp_path)
    old.start(clock.now)
    clock.now += 1
    with closing(sqlite3.connect(writer._path)) as db:
        db.execute("BEGIN EXCLUSIVE")
        old.append("host", clock.now, host(clock.now))
        old.stop(time.monotonic() + .025)
    with running(tmp_path) as (new, _):
        old._thread.join(2)
        assert not old._thread.is_alive() and old.status()["state"] == "degraded"
        new.append("requests", clock.now, [])
    with running(tmp_path) as (_, restored):
        assert restored == [("host", clock.now - 1, host(clock.now - 1)), ("requests", clock.now, [])]


def test_expired_inflight_batch_cannot_overwrite_an_immediately_restarted_store(tmp_path, clock, monkeypatch, caplog):
    waiting, release = threading.Event(), threading.Event()
    connect = sqlite3.connect

    def delayed(*args, **kwargs):
        waiting.set()
        release.wait(3)
        return connect(*args, **kwargs)

    old = store.ResourceStore(tmp_path)
    old.start(clock.now)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", delayed)
            old.append("host", clock.now, host(clock.now))
            old._wake.set()
            assert waiting.wait(2)
            old.stop(time.monotonic())
            old.stop(time.monotonic())
            assert old._thread.is_alive()
            assert old.status() == {"state": "degraded", "reason": "shutdown_timeout",
                                    "dropped": 0, "lastWriteAt": None}
            warnings = [r.getMessage() for r in caplog.records if r.name == store.__name__]
            assert len(warnings) == 1 and "尾批写入结果尚未确认" in warnings[0] and "丢弃" not in warnings[0]
        clock.now += 1
        with running(tmp_path) as (new, _):
            new.append("host", clock.now, host(clock.now))
    finally:
        release.set()
        old.stop(time.monotonic() + 3)
    assert not old._thread.is_alive() and old.status()["dropped"] == 1
    assert any("累计丢弃 1 条" in message for message in caplog.messages)
    with running(tmp_path) as (_, restored):
        assert restored == [("host", clock.now, host(clock.now))]


def test_busy_database_reports_confirmed_tail_loss_even_when_reason_is_unchanged(tmp_path, clock, monkeypatch, caplog):
    failed = threading.Event()
    with running(tmp_path) as (writer, _):
        report = writer._report

        def signal(reason, **kwargs):
            report(reason, **kwargs)
            failed.set()

        monkeypatch.setattr(writer, "_report", signal)
        with closing(sqlite3.connect(writer._path)) as db:
            db.execute("BEGIN EXCLUSIVE")
            writer.append("host", clock.now, host(clock.now))
            writer._wake.set()
            assert failed.wait(3)
            assert writer.status()["reason"] == "busy" and writer.status()["dropped"] == 0
            writer.append("requests", clock.now, [])
            writer.stop(time.monotonic() + 2)
            assert not writer._thread.is_alive()
            assert writer.status()["reason"] == "busy" and writer.status()["dropped"] == 2
    warnings = [message for message in caplog.messages if "原因 busy" in message]
    assert len(warnings) == 2 and "累计丢弃 0 条" in warnings[0] and "累计丢弃 2 条" in warnings[1]


def test_mixed_sources_survive_long_write_lock_and_expire_by_observation(tmp_path, clock, monkeypatch):
    # Trigger real busy timeouts at virtual checkpoints instead of sleeping for ten minutes.
    monkeypatch.setattr(store, "_PERIOD", 3600)
    start = clock.now
    with running(tmp_path) as (writer, _):
        failed = threading.Event()
        report = writer._report

        def signal(reason, **kwargs):
            report(reason, **kwargs)
            failed.set()

        monkeypatch.setattr(writer, "_report", signal)
        with closing(sqlite3.connect(writer._path)) as db:
            db.execute("BEGIN EXCLUSIVE")
            for tick in range(1, 6101):
                clock.now = start + tick / 10
                writer.append("models", clock.now, [{"name": "Test", "role": "main", "status": "loaded",
                                                    "at": clock.now, "statusAt": clock.now}])
                writer.append("host", clock.now, host(clock.now))
                if tick % 50 == 0:
                    writer.append("requests", clock.now, [request(clock.now)])
                    writer.append("volumes", clock.now, [])
                    writer.append("services", clock.now, [])
                if tick in (1200, 6000, 6100):
                    failed.clear()
                    writer._wake.set()
                    assert failed.wait(3)
                    assert writer.status()["reason"] == "busy" and writer.status()["dropped"] == 0
                    assert len(writer._pending) == min(tick, 6000) // 50 * 103
    assert writer.status()["state"] == "ok" and writer.status()["dropped"] == 0
    with running(tmp_path) as (_, restored):
        for source in ("host", "models", "services", "volumes"):
            step = 1 if source in ("host", "models") else 50
            assert [at for name, at, _ in restored if name == source] == [
                start + tick / 10 for tick in range(100 + step, 6101, step)]
        assert restored[-1] == ("requests", clock.now, [request(clock.now)])


@pytest.mark.parametrize(("elapsed", "lost"), [(0, 2), (600, 1)])
def test_retry_on_disk_full_is_bounded_and_idempotent(tmp_path, clock, monkeypatch, elapsed, lost):
    monkeypatch.setattr(store, "_PERIOD", .01)
    monkeypatch.setattr(store, "_QUEUE_SIZE", 3)
    attempted, resume, committed = threading.Event(), threading.Event(), threading.Event()
    writer = store.ResourceStore(tmp_path)
    flush = writer._flush

    def flaky(pending, reset):
        if not attempted.is_set():
            attempted.set()
            resume.wait(3)
            exc = sqlite3.OperationalError("private-error")
            exc.sqlite_errorname = "SQLITE_FULL"
            raise exc
        flush(pending, reset)
        dropped = flush(pending, reset)
        committed.set()
        return dropped

    monkeypatch.setattr(writer, "_flush", flaky)
    writer.start(clock.now)
    try:
        writer.append("host", clock.now, host(clock.now))
        assert attempted.wait(2)
        clock.now += elapsed
        for _ in range(4):
            clock.now += 1
            writer.append("host", clock.now, host(clock.now))
        # A delayed observation older than the retention window must not evict a fresh one.
        writer.append("host", clock.now - 600, host(clock.now - 600))
        resume.set()
        assert committed.wait(2)
    finally:
        resume.set()
        writer.stop(time.monotonic() + 3)
    assert writer.status() == {"state": "ok", "reason": None, "lastWriteAt": clock.now, "dropped": lost}
    with running(tmp_path) as (_, restored):
        assert [at for _, at, _ in restored] == [clock.now - 2, clock.now - 1, clock.now]


def test_killed_writer_restarts_with_only_committed_batches(tmp_path):
    with running(tmp_path) as (writer, _):
        at = time.time()
        writer.append("host", at, host(at))
    program = """
import os, signal, sqlite3, time
from pathlib import Path
from vastarmorai_service_manager.resource_store import ResourceStore
writer = ResourceStore(Path.cwd())
writer.start(time.time())
connect = sqlite3.connect
def crash(command):
    if command == "COMMIT":
        if os.name == "posix":
            os.kill(os.getpid(), signal.SIGKILL)
        os._exit(21)
def opened(*args, **kwargs):
    db = connect(*args, **kwargs)
    db.set_trace_callback(crash)
    return db
sqlite3.connect = opened
writer.reset()
writer.stop(time.monotonic() + 3)
"""
    result = subprocess.run([sys.executable, "-IB", "-c", program], cwd=tmp_path, timeout=20, capture_output=True)
    assert result.returncode == (-signal.SIGKILL if os.name == "posix" else 21), result.stderr
    with running(tmp_path) as (_, restored):
        assert restored == [("host", at, host(at))]


@pytest.mark.parametrize("name", ["resource-monitor.json", "resources.sqlite3", "resources.sqlite3-wal",
                                  "resources.sqlite3-shm", "resources.sqlite3-journal"])
def test_paths_and_installer_reject_private_files(tmp_path, name):
    assert name in PRIVATE_FILENAMES or PRIVATE_SUFFIX.search(name)
    other = tmp_path / "other"
    other.touch()
    (tmp_path / name).hardlink_to(other)
    with pytest.raises(ValueError):
        state.checked_data_directory(tmp_path)
