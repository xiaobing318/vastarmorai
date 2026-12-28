"""Short read contention during a real publication must not lose a multi-hour observation."""
from contextlib import closing
import sqlite3

import httpx
import pytest

from tests import materials_poll as poll


def test_failed_constraint_reports_the_call_site_not_the_shared_guard():
    def _require(condition):
        if not condition:
            raise ValueError("private input")

    def check():
        _require(False)

    with pytest.raises(ValueError) as caught:
        check()
    details = poll.diagnostic(caught.value, __name__)
    assert details == {"checkLine": check.__code__.co_firstlineno + 1, "faultValue": True}


def test_release_real_rollback_lock_after_first_observation(monkeypatch, tmp_path):
    path = tmp_path / "临时 读锁.sqlite3"
    with closing(sqlite3.connect(path)) as writer, closing(sqlite3.connect(path, timeout=0)) as reader:
        writer.execute("CREATE TABLE counter (value INTEGER)")
        writer.execute("BEGIN EXCLUSIVE")
        writer.execute("INSERT INTO counter VALUES(8)")
        pauses = []

        def release(delay):
            pauses.append(delay)
            writer.commit()

        monkeypatch.setattr(poll.time, "sleep", release)
        assert poll.snapshot(lambda: reader.execute("SELECT * FROM counter").fetchall()) == [(8,)]
        assert len(pauses) == 1


@pytest.mark.parametrize("method,status,reason,retry", [
    ("GET", 503, "materials_unavailable", True),
    ("GET", 409, "stale_revision", True),
    ("GET", 503, "knowledge_queue_mismatch", False),
    ("GET", 503, "stopping", False),
    ("GET", 503, None, False),
    ("GET", 401, "materials_unavailable", False),
    ("POST", 503, "materials_unavailable", False),
    ("PUT", 409, "stale_revision", False),
])
def test_only_bounded_idempotent_observations(monkeypatch, method, status, reason, retry):
    attempts = []
    pauses = []
    monkeypatch.setattr(poll.time, "sleep", pauses.append)
    request = httpx.Request(method, "http://127.0.0.1/status")

    def read():
        attempts.append(1)
        return httpx.Response(status, json={"error": reason} if reason else {}, request=request).raise_for_status()

    with pytest.raises(httpx.HTTPStatusError):
        poll.snapshot(read)
    assert len(attempts) == len(pauses) + 1
    if retry:
        assert 2 <= len(attempts) <= 10 and 0 < sum(pauses) < 6
    else:
        assert not pauses


def test_never_retry_an_unknown_database_failure(monkeypatch):
    monkeypatch.setattr(poll.time, "sleep", lambda _: pytest.fail("unexpected retry"))
    with closing(sqlite3.connect(":memory:")) as db, pytest.raises(sqlite3.OperationalError):
        poll.snapshot(lambda: db.execute("SELECT * FROM missing"))
