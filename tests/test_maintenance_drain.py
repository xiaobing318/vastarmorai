"""Stop is a separate commit after all running instances finish durable work."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import Response

from vastarmorai_service_manager import lifecycle_gate, state, taskflow
from vastarmorai_service_manager.maintenance_runtime import drained
from vastarmorai_service_manager.request_gate import Preparation, WriteGate, Writes
from vastarmorai_service_manager.supervisor import StopRequested, Supervisor


ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "http://localhost:31810"


@pytest.fixture
def intent(monkeypatch, tmp_path):
    flag = SimpleNamespace(active=True)
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    monkeypatch.setattr(lifecycle_gate, "maintenance_pending", lambda: flag.active)
    monkeypatch.setattr(lifecycle_gate, "maintenance_transaction", lambda: "e" * 32)
    monkeypatch.setattr(lifecycle_gate, "valid_transaction", lambda token: flag.active)
    return flag


def instance() -> SimpleNamespace:
    config = SimpleNamespace(path=state.default_config_path(), log_dir=state.paths().state / "logs",
                             raw=json.loads((ROOT / "vastarmorai.json").read_bytes()))
    manager = Supervisor(config)
    manager.runtime["status"] = "running"
    manager.preparation = Preparation(manager.directory, Writes(), manager.root / "maintenance-response.json")
    gateway = Preparation(manager.directory, Writes(), manager.directory / "gateway.ready")
    record = {"runId": manager.run_id, "stateDir": str(manager.root), "status": "running"}

    def poll():
        gateway.poll()
        manager.poll_preparation()

    return SimpleNamespace(manager=manager, gateway=gateway, record=record, poll=poll)


def request(run) -> dict:
    value = {"runId": run.record["runId"], "token": uuid.uuid4().hex}
    state.write_json(run.manager.root / "maintenance-request.json", value)
    return value


async def test_accepted_task_requires_authenticated_finish_during_drain(tmp_path, intent):
    run = instance()
    writes = run.gateway.writes
    db = tmp_path / "tasks.sqlite3"
    app = Starlette(routes=taskflow.task_routes(db, [ORIGIN], writes=writes))
    app.add_middleware(WriteGate, writes=writes)
    task = {"id": str(uuid.uuid4()), "token": "a" * 64}
    finish = {**task, "state": "cancelled", "elapsedMs": 10}
    intent.active = False
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN,
                                 headers={"origin": ORIGIN}) as client:
        assert (await client.post("/vastarmorai/tasks/start", json=task)).status_code == 204
        assert set(writes.tasks) == {task["id"]}
        intent.active = True
        token = request(run)
        run.poll()
        assert writes.draining and not writes.closed
        assert not run.manager.preparation.ready
        assert (await client.post("/vastarmorai/tasks/start", json=task)).status_code == 503
        assert (await client.post("/vastarmorai/tasks/finish", json={**finish, "token": "b" * 64})).status_code == 404
        run.poll()
        assert not run.gateway.ready
        assert (await client.post("/vastarmorai/tasks/finish", json=finish)).status_code == 204
        run.poll()
        assert not writes.tasks and writes.closed and run.manager.preparation.ready
        assert state.read_json(run.manager.preparation.response) == {**token, "status": "ready"}
        assert not (run.manager.directory / "gateway.stop").exists()
    assert taskflow.task_summary(db)["incompleteTasks"] == 1


async def test_task_finish_storage_failure_aborts_and_allows_retry(tmp_path, intent, monkeypatch):
    run = instance()
    db = tmp_path / "tasks.sqlite3"
    app = Starlette(routes=taskflow.task_routes(db, [ORIGIN], writes=run.gateway.writes))
    app.add_middleware(WriteGate, writes=run.gateway.writes)
    task = {"id": str(uuid.uuid4()), "token": "a" * 64}
    finish = {**task, "state": "failed", "elapsedMs": 20}
    intent.active = False
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN,
                                 headers={"origin": ORIGIN}) as client:
        assert (await client.post("/vastarmorai/tasks/start", json=task)).status_code == 204
        intent.active = True
        request(run)
        run.poll()
        with monkeypatch.context() as patch:
            def fail(*args):
                raise sqlite3.OperationalError("disk full")

            patch.setattr(taskflow, "_store", fail)
            assert (await client.post("/vastarmorai/tasks/finish", json=finish)).status_code == 503
        run.poll()
        assert state.read_json(run.manager.preparation.response)["status"] == "failed"
        assert set(run.gateway.writes.tasks) == {task["id"]}
        intent.active = False
        run.poll()
        assert (await client.post("/vastarmorai/tasks/finish", json=finish)).status_code == 204
        assert not run.gateway.writes.tasks
        intent.active = True
        request(run)
        run.poll()
        assert run.manager.preparation.ready


@pytest.mark.parametrize("failure", ["timeout", "storage"])
async def test_multiple_instances_keep_running_if_any_drain_fails(tmp_path, intent, failure, monkeypatch):
    first = instance()
    with monkeypatch.context() as patch:
        patch.setenv("VASTARMORAI_HOME", str(tmp_path / "second"))
        busy = instance()
    intent.active = False
    entered, finish = asyncio.Event(), asyncio.Event()
    stopped = []

    async def endpoint(scope, receive, send):
        if scope["path"] == "/stream":
            entered.set()
            await finish.wait()
            if failure == "storage":
                scope.setdefault("state", {})["persistenceFailed"] = True
        await Response(status_code=200)(scope, receive, send)

    def helper():
        with drained([first.record, busy.record], timeout=0.6):
            stopped.extend((first, busy))

    async def poll_until(predicate):
        async with asyncio.timeout(3):
            while not predicate():
                first.poll()
                busy.poll()
                await asyncio.sleep(0.01)

    app = WriteGate(endpoint, writes=busy.gateway.writes)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN) as client:
        stream = asyncio.create_task(client.post("/stream"))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            intent.active = True
            maintenance = asyncio.create_task(asyncio.to_thread(helper))
            await poll_until(lambda: first.manager.preparation.ready and busy.gateway.writes.draining)
            assert (await client.post("/new")).status_code == 503
            if failure == "storage":
                finish.set()
                await poll_until(lambda: busy.manager.preparation.replied)
            with pytest.raises(RuntimeError, match="超时" if failure == "timeout" else "失败"):
                await maintenance
            assert not stopped
            if failure == "timeout":
                assert not stream.done()
            intent.active = False
            for run in (first, busy):
                run.poll()
                assert run.manager.runtime["status"] == "running"
                assert not run.gateway.writes.closed and not run.manager.preparation.writes.closed
                assert not (run.manager.directory / "gateway.stop").exists()
                assert not state.stop_requested(run.manager.root, run.manager.run_id)
            assert (await client.post("/new")).status_code == 200
        finally:
            finish.set()
            assert (await stream).status_code == 200


def test_stale_ack_or_deferred_admin_write_never_authorizes_shutdown(intent):
    run = instance()
    manager = run.manager
    stale = request(run)
    run.gateway.poll()
    assert run.gateway.ready
    token = request(run)
    assert not manager.prepare_maintenance(token)
    assert stale["token"] != token["token"]
    manager.preparation.writes.active = 1
    run.poll()
    with pytest.raises(RuntimeError, match="排空确认"):
        state.request_maintenance_stop(manager.root, manager.run_id, token["token"])
    manager.checkpoint()
    assert not manager.preparation.ready
    manager.preparation.writes.active = 0
    run.poll()
    assert manager.preparation.ready
    state.request_maintenance_stop(manager.root, manager.run_id, token["token"])
    state.write_json(manager.directory / "gateway.accepted", token)
    with pytest.raises(StopRequested):
        manager.checkpoint()


@pytest.mark.parametrize("failure", ["sampler", "logs", "runtime"])
def test_preflight_rejects_unflushed_state_and_recovers_from_cancel(intent, monkeypatch, failure):
    run = instance()
    token = request(run)
    manager = run.manager
    if failure == "sampler":
        manager.sampler = SimpleNamespace(reopen=True)
    elif failure == "logs":
        manager.loggers["llama"] = SimpleNamespace(handlers=[SimpleNamespace(write_failed=True)])
    else:
        def fail(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(manager, "persist", fail)
    run.poll()
    assert state.read_json(manager.preparation.response)["status"] == "failed"
    assert not manager.preparation.ready
    assert not (manager.directory / "gateway.stop").exists()
    intent.active = False
    # A crashed helper can leave a request behind. Its token alone cannot keep the gate closed.
    run.poll()
    assert state.read_json(manager.root / "maintenance-request.json") == token
    assert not run.gateway.writes.draining and not manager.preparation.writes.draining


async def test_authenticated_heartbeats_keep_approval_waits_alive_while_draining(tmp_path, intent):
    run = instance()
    writes = run.gateway.writes
    db = tmp_path / "tasks.sqlite3"
    app = Starlette(routes=taskflow.task_routes(db, [ORIGIN], writes=writes))
    app.add_middleware(WriteGate, writes=writes)
    task = {"id": str(uuid.uuid4()), "token": "a" * 64}
    heartbeat = "/vastarmorai/tasks/heartbeat"
    intent.active = False
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN,
                                 headers={"origin": ORIGIN}) as client:
        assert (await client.post("/vastarmorai/tasks/start", json=task)).status_code == 204
        initial = writes.tasks[task["id"]]
        intent.active = True
        request(run)
        run.poll()
        assert (await client.post(heartbeat, json=task, headers={"origin": "https://example.org"})).status_code == 403
        assert (await client.post(heartbeat, json={**task, "token": "b" * 64})).status_code == 404
        assert writes.tasks[task["id"]] == initial
        assert (await client.post(heartbeat, json=task)).status_code == 204
        assert writes.tasks[task["id"]] > initial
        run.poll()
        assert not run.gateway.ready
        assert (await client.post("/vastarmorai/tasks/start", json=task)).status_code == 503
        finish = {**task, "state": "cancelled", "elapsedMs": 1}
        assert (await client.post("/vastarmorai/tasks/finish", json=finish)).status_code == 204
        assert (await client.post(heartbeat, json=task)).status_code == 404
        run.poll()
        assert run.manager.preparation.ready


def test_abandoned_task_expiry_waits_for_streams_and_survives_write_failure(tmp_path, intent):
    from contextlib import closing

    run = instance()
    writes = run.gateway.writes
    db = tmp_path / "tasks.sqlite3"
    taskflow.task_routes(db, [ORIGIN], writes=writes)
    taskflow._initialize(db)
    task = {"id": str(uuid.uuid4()), "token": "c" * 64}
    assert taskflow._store(db, task, True, writes) == 204
    writes.tasks[task["id"]] -= 181
    writes.active = 1
    request(run)
    run.poll()
    assert not run.gateway.ready and writes.tasks
    assert taskflow.task_summary(db)["incompleteTasks"] == 0
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("""CREATE TRIGGER fail BEFORE UPDATE ON webui_tasks
                        BEGIN SELECT RAISE(ABORT, 'write failure'); END""")
    writes.active = 0
    run.poll()
    assert state.read_json(run.manager.preparation.response)["status"] == "failed"
    assert task["id"] in writes.tasks
    # Startup refuses an unknown trigger. Inspect the failed write directly
    # and remove the fault before asking the normal reporting path to reopen.
    with pytest.raises(sqlite3.DatabaseError):
        taskflow.task_summary(db)
    with closing(sqlite3.connect(db)) as conn, conn:
        assert conn.execute("SELECT state,ended FROM webui_tasks WHERE id=?",
                            (task["id"],)).fetchone() == ("running", None)
        conn.execute("DROP TRIGGER fail")
    assert taskflow.task_summary(db)["incompleteTasks"] == 0
    intent.active = False
    run.poll()
    intent.active = True
    request(run)
    run.poll()
    assert run.gateway.ready and run.manager.preparation.ready
    assert not writes.tasks and taskflow.task_summary(db)["incompleteTasks"] == 1
    assert taskflow._store(db, task, False, writes, heartbeat=True) == 404


def test_anonymous_task_cleanup_releases_corresponding_leases(tmp_path, monkeypatch):
    writes = Writes()
    db = tmp_path / "tasks.sqlite3"
    taskflow._initialize(db)
    old = {"id": str(uuid.uuid4()), "token": "c" * 64}
    current = {"id": str(uuid.uuid4()), "token": "d" * 64}
    assert taskflow._store(db, old, True, writes) == 204
    later = taskflow._now_ms() + taskflow._DAY + 1
    monkeypatch.setattr(taskflow, "_now_ms", lambda: later)
    assert taskflow._store(db, current, True, writes) == 204
    assert set(writes.tasks) == {current["id"]}


def test_missing_gateway_ack_withdraws_only_the_failed_stop_and_allows_retry(intent):
    run = instance()
    command = request(run)
    run.poll()
    manager = run.manager
    state.request_maintenance_stop(manager.root, manager.run_id, command["token"])
    assert not manager.commit_gateway_stop(timeout=0)
    assert state.read_json(manager.directory / "gateway.failed") == command
    assert not state.stop_requested(manager.root, manager.run_id)
    assert manager.runtime["status"] == "running" and manager.runtime["stopError"]
    intent.active = False
    run.poll()
    intent.active = True
    new_command = request(run)
    run.poll()
    state.write_json(manager.directory / "gateway.accepted", new_command)
    state.request_maintenance_stop(manager.root, manager.run_id, new_command["token"])
    assert manager.commit_gateway_stop(timeout=0)
    assert manager.gateway_commit == new_command and new_command != command


def test_gateway_finishes_committed_stop_after_helper_disappears(intent, monkeypatch):
    import time
    from vastarmorai_service_manager import gateway

    run = instance()
    directory = run.manager.directory
    command = request(run)
    writes = Writes()
    app = SimpleNamespace(state=SimpleNamespace(directory=directory, writes=writes, shutdown_complete=False))

    def until(predicate):
        deadline = time.monotonic() + 5
        while not predicate():
            assert time.monotonic() < deadline
            time.sleep(0.01)

    class Server:
        started = True
        should_exit = False

        def __init__(self, *_):
            pass

        def run(self):
            until(lambda: state.read_json(directory / "gateway.ready") is not None)
            # The helper dies after approval. Another stream starts while the gate is open.
            intent.active = False
            (directory.parent / "maintenance-request.json").unlink()
            until(lambda: not writes.draining)
            with writes.condition:
                writes.active = 1
            state.write_json(directory / "gateway.stop", command)
            until(lambda: writes.draining)
            assert not self.should_exit
            with writes.condition:
                writes.active = 0
            until(lambda: self.should_exit)
            assert state.read_json(directory / "gateway.accepted") == command
            app.state.shutdown_complete = True

    monkeypatch.setattr(gateway.uvicorn, "Server", Server)
    gateway.serve_gateway(app)
    assert state.read_json(directory / "gateway.closed") == command


def test_exit_timeout_is_bounded_after_irreversible_gateway_acceptance(intent):
    import subprocess

    manager = instance().manager
    manager.gateway_commit = {"runId": manager.run_id, "token": uuid.uuid4().hex}

    def wait(*, timeout):
        assert 0 < timeout <= 30
        raise subprocess.TimeoutExpired("gateway", timeout)

    manager.children = [SimpleNamespace(record={"name": "gateway"}, process=SimpleNamespace(wait=wait))]
    with pytest.raises(RuntimeError, match="未能按时退出"):
        manager.drain_gateway()


def private_stop(run, token: bytes, monkeypatch) -> int:
    import io
    import sys

    from vastarmorai_service_manager import cli

    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(token)))
    return cli.main(["_maintenance_stop", "--RunId", run.manager.run_id,
                     "--RuntimeConfig", str(run.manager.config.path)])


@pytest.mark.parametrize("case", ["helper-exited", "released", "wrong-token", "wrong-generation",
                                   "missing-token", "malformed-token", "wrong-run", "missing-ack"])
async def test_delayed_maintenance_cli_never_becomes_an_ordinary_stop(intent, monkeypatch, case):
    run = instance()
    command = request(run)
    run.poll()
    manager = run.manager
    assert manager.preparation.ready
    token = command["token"].encode("ascii")
    if case == "wrong-token":
        token = b"e" * 32
    elif case == "missing-token":
        token = b""
    elif case == "malformed-token":
        token += b"\n"
    elif case == "wrong-generation":
        monkeypatch.setattr(lifecycle_gate, "valid_transaction", lambda _: False)
    elif case == "missing-ack":
        manager.preparation.response.unlink()
    elif case == "wrong-run":
        state.write_state(manager.root, {**manager.runtime, "runId": "1" * 32})
    else:
        intent.active = False
        if case == "released":
            run.poll()
            assert not manager.preparation.writes.closed
    assert private_stop(run, token, monkeypatch) == 1
    assert not state.stop_requested(manager.root, manager.run_id)
    intent.active = False
    run.poll()
    manager.checkpoint()
    assert not (manager.directory / "gateway.stop").exists()

    async def answer(scope, receive, send):
        await Response(status_code=204)(scope, receive, send)

    app = WriteGate(answer, writes=run.gateway.writes)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN) as client:
        assert (await client.post("/new")).status_code == 204


def test_submitted_stop_survives_helper_loss_and_cannot_be_overwritten(intent, monkeypatch):
    run = instance()
    command = request(run)
    run.poll()
    manager = run.manager
    submitted = state.request_maintenance_stop

    def handoff(root, run_id, token):
        submitted(root, run_id, token)
        assert state.stop_request(root, run_id) == {**command, "maintenance": True}
        with pytest.raises(RuntimeError, match="普通停机"):
            state.request_stop(root, run_id)
        intent.active = False
        (root / "maintenance-request.json").unlink()
        manager.preparation.response.unlink()
        # Simulate the private CLI being interrupted after atomic publication.
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(state, "request_maintenance_stop", handoff)
    assert private_stop(run, command["token"].encode("ascii"), monkeypatch) == 1
    run.poll()
    assert manager.preparation.ready and manager.preparation.writes.closed
    state.write_json(manager.directory / "gateway.accepted", command)
    with pytest.raises(StopRequested):
        manager.checkpoint()
    assert state.read_json(manager.directory / "gateway.stop") == command
    assert manager.gateway_commit == command


@pytest.mark.parametrize("released", [False, True])
def test_supervisor_withdraws_stale_request_and_accepts_fresh_transaction(intent, released):
    run = instance()
    manager = run.manager
    stale = request(run)
    run.poll()
    intent.active = False
    run.poll()
    if not released:
        intent.active = True
        request(run)
        run.poll()
    state.write_json(manager.root / "stop-request.json", {**stale, "maintenance": True})
    manager.checkpoint()
    assert manager.runtime["stopError"] and manager.runtime["status"] == "running"
    assert not state.stop_requested(manager.root, manager.run_id)
    assert not (manager.directory / "gateway.stop").exists()
    intent.active = True
    fresh = request(run)
    run.poll()
    with state.LauncherLock(manager.root):
        state.request_maintenance_stop(manager.root, manager.run_id, fresh["token"])
    state.write_json(manager.directory / "gateway.accepted", fresh)
    with pytest.raises(StopRequested):
        manager.checkpoint()
    assert manager.gateway_commit == fresh
    assert "stopError" not in manager.runtime
