import secrets
import sqlite3
import uuid

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from vastarmorai_service_manager import taskflow


@pytest.fixture
def chat(tmp_path, monkeypatch):
    clock = [1_000_000_000]
    monkeypatch.setattr(taskflow, "_now_ms", lambda: clock[0])
    database = tmp_path / "usage.sqlite3"
    origin = "http://127.0.0.1:31810"
    app = Starlette(routes=taskflow.task_routes(database, [origin]))
    with TestClient(app, base_url=origin, headers={"origin": origin}) as client:
        yield client, database, clock


def new_task(client):
    body = {"id": str(uuid.uuid4()), "token": secrets.token_hex(32)}
    assert client.post("/vastarmorai/tasks/start", json=body).status_code == 204
    return body


def finish(client, body, elapsed, state="completed"):
    return client.post("/vastarmorai/tasks/finish", json={**body, "state": state, "elapsedMs": elapsed})


def test_two_intents_in_one_chat_keep_their_own_wall_time(chat):
    client, db, clock = chat
    for minutes in (60, 23):
        body = new_task(client)
        clock[0] += 10_000
        taskflow.record_generation(db, body["token"])
        clock[0] += minutes * 60_000 - 10_000  # work done between two model turns
        taskflow.record_generation(db, body["token"])
        assert finish(client, body, minutes * 60_000).status_code == 204
        clock[0] += 15_000
        assert finish(client, body, minutes * 60_000 + 15_000).status_code == 204
    assert taskflow.task_summary(db) == {
        "longestTaskMs": 3_600_000, "completedTasks": 2, "incompleteTasks": 0,
    }


def test_unverified_cancellations_and_reloads_do_not_set_record(chat):
    client, db, clock = chat
    for state in ("cancelled", "failed", "incomplete", "completed"):
        started = new_task(client)
        clock[0] += 900
        taskflow.record_generation(db, started["token"])
        elapsed = 720_000 if state == "completed" else 900
        assert finish(client, started, elapsed, state).status_code == 204
    fake = new_task(client)
    assert finish(client, fake, 0).status_code == 204
    clock[0] += 80_000
    taskflow.record_generation(db, fake["token"])
    assert taskflow.task_summary(db) == {"longestTaskMs": None, "completedTasks": 0, "incompleteTasks": 5}


def test_replayed_start_and_stream_cleanup_race(chat):
    client, db, clock = chat
    started = new_task(client)
    clock[0] += 6500
    assert client.post("/vastarmorai/tasks/start", json=started).status_code == 204
    assert client.post("/vastarmorai/tasks/start", json={**started, "token": "1" * 64}).status_code == 409
    assert finish(client, started, 6500).status_code == 204
    clock[0] += 100
    taskflow.record_generation(db, started["token"])
    assert taskflow.task_summary(db)["longestTaskMs"] == 6500
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT token_hash FROM webui_tasks").fetchone()[0] != started["token"].encode()


def test_public_telemetry_checks_origin_and_data(chat):
    client, db, clock = chat
    path = "/vastarmorai/tasks/start"
    assert client.post(path, json={}, headers={"origin": "https://unrelated.example"}).status_code == 403
    assert client.post(path, content=b"{}", headers={"content-type": "text/plain"}).status_code == 415
    assert client.post(path, content=b"x"*1025, headers={"content-type": "application/json"}).status_code == 413
    body = new_task(client)
    assert client.post(path, json={**body, "prompt": "hidden"}).status_code == 400
    assert finish(client, {**body, "token": "2" * 64}, 0).status_code == 404


def test_inactive_starts_expire_without_scanning_completed_history(chat):
    client, db, clock = chat
    abandoned = new_task(client)
    with sqlite3.connect(db) as conn:
        plan = conn.execute("EXPLAIN QUERY PLAN SELECT COUNT(*) FROM webui_tasks WHERE inference_started IS NULL")
        assert "webui_task_unobserved" in str(plan.fetchall())
    clock[0] += 86_400_001
    new_task(client)
    assert finish(client, abandoned, 0).status_code == 404


def test_observed_task_can_complete_after_a_month_of_tool_approval(chat):
    client, db, clock = chat
    active = new_task(client)
    taskflow.record_generation(db, active["token"], final=False)
    duration = 31 * 86_400_000
    clock[0] += duration
    new_task(client)
    assert taskflow.task_summary(db)["incompleteTasks"] == 0
    taskflow.record_generation(db, active["token"])
    assert finish(client, active, duration).status_code == 204
    assert taskflow.task_summary(db)["longestTaskMs"] == duration


def test_original_task_store_migrates_verified_generation_to_first_observation(tmp_path):
    db = tmp_path / "analytics.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TABLE webui_tasks(id TEXT PRIMARY KEY, token_hash BLOB NOT NULL UNIQUE,
                        started INTEGER NOT NULL, generated INTEGER, ended INTEGER, elapsed INTEGER,
                        state TEXT NOT NULL DEFAULT 'running')""")
        conn.execute("INSERT INTO webui_tasks VALUES('one',X'AB',100,115,116,16,'completed')")
    assert taskflow.task_summary(db)["longestTaskMs"] == 16
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT inference_started FROM webui_tasks").fetchone() == (115,)


def test_task_operations_recheck_database_after_directory_replacement(tmp_path):
    root, outside = tmp_path / "data", tmp_path / "outside"
    database = root / "profile" / "analytics.sqlite3"
    outside.mkdir()
    origin = "http://127.0.0.1:31810"
    headers = {"origin": origin}
    app = Starlette(routes=taskflow.task_routes(database, [origin]))
    with TestClient(app, base_url=origin, headers=headers) as client:
        body = new_task(client)
        root.rename(tmp_path / "original")
        try:
            root.symlink_to(outside, target_is_directory=True)
        except OSError:
            pytest.skip("Windows symlink creation requires privileges")
        fresh = Starlette(routes=taskflow.task_routes(database, [origin]))
        with TestClient(fresh, base_url=origin, headers=headers) as other:
            response = other.post("/vastarmorai/tasks/start", json=body)
            assert response.status_code == 503 and response.json() == {"error": "telemetry_unavailable"}
        assert not list(outside.iterdir())
        target = outside / "profile"
        target.mkdir()
        assert finish(client, body, 100).status_code == 503
        with pytest.raises(sqlite3.OperationalError):
            taskflow.record_generation(database, body["token"])
        with pytest.raises(sqlite3.OperationalError):
            taskflow.task_summary(database)
        with pytest.raises(RuntimeError):
            taskflow._expire_tasks(database, taskflow.Writes())
        assert not list(target.iterdir())
