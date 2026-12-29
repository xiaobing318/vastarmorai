"""Ordinary shutdown interrupts unfinished intents without committing a maintenance stop."""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import Response

from tests.fixtures.gateway import MCP_URLS, _root_config, _set_upstream_client
from vastarmorai_service_manager import cli, gateway, lifecycle_gate, processes, state, taskflow
from vastarmorai_service_manager.request_gate import Preparation, TaskClosed, WriteGate, Writes
from vastarmorai_service_manager.supervisor import Supervisor, stop_orphaned


FIRST = "a" * 32
SECOND = "b" * 32
ORIGIN = "https://chat.example"
TASKS = "/vastarmorai/tasks/"


def intent():
    return {"id": str(uuid.uuid4()), "token": secrets.token_hex(32)}


def finish(task, status="completed"):
    return {**task, "state": status, "elapsedMs": 1}


def tasks(path, writes):
    server = Starlette(routes=taskflow.task_routes(path, [ORIGIN], writes=writes))
    return WriteGate(server, writes=writes)


def browser(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=ORIGIN,
                             headers={"origin": ORIGIN})


def states(path):
    with closing(sqlite3.connect(path)) as db:
        return {key: (run, status) for key, run, status in db.execute(
            "SELECT id,run_id,state FROM webui_tasks")}


async def test_finish_only_grace_retires_tool_wait_and_never_renews(tmp_path):
    path = tmp_path / "analytics.sqlite3"
    writes = Writes(FIRST)
    taskflow.activate_run(path, FIRST)
    wait, done, late = intent(), intent(), intent()
    async with browser(tasks(path, writes)) as client:
        for task in (wait, done, late):
            result = await client.post(TASKS + "start", json=task)
            assert result.status_code == 204 and result.headers["X-Vastarmor-Run"] == FIRST
        taskflow.record_generation(path, wait["token"], final=False, writes=writes)
        taskflow.record_generation(path, done["token"], writes=writes)
        assert (await client.post(TASKS + "finish", json=finish(late))).status_code == 204
        lease = writes.tasks[wait["id"]]
        writes.begin_stop(grace=1)
        for _ in range(4):
            reply = await client.post(TASKS + "heartbeat", json=wait)
            assert reply.status_code == 503 and reply.json()["error"] == "stopping"
        assert writes.tasks[wait["id"]] == lease
        assert (await client.post(TASKS + "start", json=intent())).status_code == 503
        assert (await client.get("/v1/stream")).status_code == 503
        assert (await client.post(TASKS + "finish", json=finish(done))).status_code == 204
        assert (await client.post(TASKS + "finish", json=finish(intent()))).status_code == 404
        assert writes.finish_stop(timeout=0) == 2
        writes.resume()
        assert writes.closed and not writes.tasks and writes.business_snapshot()["active"] == 0
        assert (await client.post(TASKS + "finish", json=finish(wait))).status_code == 503
        assert taskflow._store(path, wait, False, writes, heartbeat=True) == 503
        assert taskflow._store(path, intent(), True, writes) == 503
        assert taskflow.record_generation(path, late["token"], writes=writes) is None
        assert states(path) == {wait["id"]: (FIRST, "incomplete"), done["id"]: (FIRST, "completed"),
                                late["id"]: (FIRST, "incomplete")}


@pytest.mark.parametrize("previous", ["alive", "unknown", "dead"])
async def test_same_origin_restart_reconciles_only_a_verified_dead_owner(tmp_path, monkeypatch, previous):
    path = tmp_path / "analytics.sqlite3"
    before, after = Writes(FIRST), Writes(SECOND)
    taskflow.activate_run(path, FIRST)
    wait, done, pending = intent(), intent(), intent()
    async with browser(tasks(path, before)) as client:
        receipts = {}
        for task in (wait, done, pending):
            started = await client.post(TASKS + "start", json=task)
            assert started.status_code == 204
            receipts[task["id"]] = started.headers["X-Vastarmor-Receipt"]
        taskflow.record_generation(path, done["token"], writes=before)
        assert (await client.post(TASKS + "finish", json=finish(done))).status_code == 204
        assert (await client.post(TASKS + "finish", json=finish(pending))).status_code == 204

    def identity(record):
        assert record["pid"] == os.getpid() and record["createTime"] > 0
        return previous

    monkeypatch.setattr(processes, "identity_state", identity)
    if previous != "dead":
        with pytest.raises(RuntimeError, match="上次"):
            taskflow.activate_run(path, SECOND)
        assert states(path)[wait["id"]] == (FIRST, "running")
        return
    assert taskflow.activate_run(path, SECOND) == 2
    assert taskflow._store(path, intent(), True, before) == 409
    assert taskflow.record_generation(path, pending["token"], writes=before) is None
    async with browser(tasks(path, after)) as client:
        for task in (wait, done, pending):
            assert (await client.post(TASKS + "start", json=task)).status_code == 409
            assert (await client.post(TASKS + "heartbeat", json=task)).status_code == 404
            assert (await client.post(TASKS + "finish", json=finish(task))).status_code == 404
            result = await client.post(TASKS + "status", json=task)
            assert result.json() == {"runId": FIRST, "current": False,
                                     "state": "completed" if task == done else "incomplete"}
            receipt = {"id": task["id"], "runId": FIRST, "receipt": receipts[task["id"]]}
            assert (await client.post(TASKS + "status", json=receipt)).json() == result.json()
            assert (await client.post(TASKS + "status", json={**receipt, "runId": SECOND})).status_code == 404
            assert (await client.post(TASKS + "heartbeat", json=receipt)).status_code == 400
        assert (await client.post(TASKS + "status", json={**wait, "token": "0" * 64})).status_code == 404
        fresh = intent()
        assert (await client.post(TASKS + "start", json=fresh)).status_code == 204
        assert states(path)[fresh["id"]] == (SECOND, "running")
    assert taskflow.task_summary(path)["incompleteTasks"] == 2


async def test_stop_waits_for_admitted_writes_and_reports_timeouts():
    started, commit = asyncio.Event(), asyncio.Event()
    writes = Writes(FIRST)

    async def writing(scope, receive, send):
        started.set()
        await commit.wait()
        await Response(status_code=204)(scope, receive, send)

    async with browser(WriteGate(writing, writes=writes)) as client:
        pending = asyncio.create_task(client.post("/save"))
        await asyncio.wait_for(started.wait(), 1)
        writes.begin_stop()
        assert (await client.get("/admin")).status_code == 503
        assert (await client.post("/new")).status_code == 503
        with pytest.raises(RuntimeError, match="超时"):
            writes.finish_stop(timeout=0)
        assert not pending.done()
        commit.set()
        assert (await pending).status_code == 204
        assert writes.active == 0


def test_commit_racing_with_stop_cannot_renew_a_tool_lease():
    writes = Writes(FIRST)
    writes.tasks["live"] = 10
    with pytest.raises(TaskClosed):
        writes.commit_task("live", True, writes.begin_stop)
    assert writes.tasks["live"] == 10


def test_orphan_recovery_requires_matching_run_and_confirmed_death(monkeypatch):
    config = state.default_config_path()
    root = state.state_dir(config)
    path = state.data_dir(config) / "analytics.sqlite3"
    runtime = {"runId": FIRST, "configPath": str(config), "status": "cleanup_failed",
               "processes": {}, "cleanupError": "网关超时"}
    state.write_state(root, runtime)
    taskflow.activate_run(path, FIRST)
    writes = Writes(FIRST)
    task = intent()
    assert taskflow._store(path, task, True, writes) == 204
    monkeypatch.setattr(lifecycle_gate, "maintenance_pending", lambda: False)
    monkeypatch.setattr(processes, "identity_state", lambda owner: "unknown" if owner else "dead")
    assert not stop_orphaned(root, runtime)
    assert states(path)[task["id"]] == (FIRST, "running")
    assert "网关超时" in state.read_state(root)["cleanupError"]
    monkeypatch.setattr(processes, "identity_state", lambda _: "dead")
    assert taskflow.retire_dead_run(path, SECOND) == 0
    assert states(path)[task["id"]] == (FIRST, "running")
    assert stop_orphaned(root, runtime)
    assert states(path)[task["id"]] == (FIRST, "incomplete")
    assert taskflow._store(path, intent(), True, writes) == 409
    assert state.read_json(root / "last-run.json")["interruptedTasks"] == 1
    assert taskflow.activate_run(path, SECOND) == 0


def test_old_unobserved_interruption_survives_anonymous_start_cleanup(tmp_path, monkeypatch):
    path = tmp_path / "analytics.sqlite3"
    clock = [100_000_000_000]
    monkeypatch.setattr(taskflow, "_now_ms", lambda: clock[0])
    taskflow.activate_run(path, FIRST)
    before, after = Writes(FIRST), Writes(SECOND)
    tasks(path, before)
    task = intent()
    assert taskflow._store(path, task, True, before) == 204
    assert before.finish_stop(timeout=0) == 1
    monkeypatch.setattr(processes, "identity_state", lambda _: "dead")
    taskflow.activate_run(path, SECOND)
    clock[0] += 3 * taskflow._DAY
    assert taskflow._store(path, intent(), True, after) == 204
    assert taskflow._store(path, task, True, after) == 409
    assert taskflow._store(path, task, False, after, heartbeat=True) == 404
    assert states(path)[task["id"]] == (FIRST, "incomplete")


@pytest.mark.parametrize("streaming", [False, True], ids=["prefill", "stream"])
async def test_stop_cancels_upstream_and_blocks_old_token_on_restart(tmp_path, monkeypatch, streaming):
    path = tmp_path / "analytics.sqlite3"
    started, closed = asyncio.Event(), asyncio.Event()
    task = intent()
    headers = {"X-Vastarmor-Task": task["token"], "X-Conversation-Id": "same"}
    calls = []

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"word"}}]}\n\n'
            started.set()
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    async def model(request):
        calls.append(request.url.path)
        if len(calls) > 1:
            pytest.fail("A retired task reached the model")
        if streaming:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Stream())
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()

    def app(run):
        directory = tmp_path / run
        return gateway.create_gateway_app({
            **_root_config(), "usageDb": str(path), "routeFile": str(directory / "mcp-routes.json"),
            "routeAckFile": str(directory / "mcp-routes.ack.json"),
        }, "http://127.0.0.1:8283", MCP_URLS)

    first = app(FIRST)
    async with httpx.AsyncClient(transport=httpx.MockTransport(model)) as upstream:
        _set_upstream_client(first, upstream)
        async with browser(first) as client:
            assert (await client.post(TASKS + "start", json=task)).status_code == 204
            sending = asyncio.create_task(client.post("/v1/chat/completions", headers=headers))
            await asyncio.wait_for(started.wait(), 2)
            writes = first.state.writes
            writes.begin_stop(grace=0)
            assert await asyncio.to_thread(writes.finish_stop, timeout=2) == 1
            result = await asyncio.wait_for(sending, 2)
            assert closed.is_set() and b"[DONE]" not in result.content
            assert result.status_code == (200 if streaming else 503)
        monkeypatch.setattr(processes, "identity_state", lambda _: "dead")
        second = app(SECOND)
        _set_upstream_client(second, upstream)
        async with browser(second) as client:
            assert (await client.post("/v1/chat/completions", headers=headers)).status_code == 409
            assert (await client.post("/chat/completions", headers=headers)).status_code == 409
            assert (await client.get("/v1/stream?conv_id=same", headers=headers)).status_code == 409
    assert calls == ["/v1/chat/completions"]
    assert states(path) == {task["id"]: (FIRST, "incomplete")}


def test_gateway_ordinary_stop_uses_current_run_and_confirms_shutdown(tmp_path, monkeypatch):
    directory = tmp_path / FIRST
    app = SimpleNamespace(state=SimpleNamespace(directory=directory, writes=Writes(FIRST), shutdown_complete=False))

    class Server:
        started = True
        should_exit = False

        def __init__(self, *_):
            pass

        def run(self):
            state.write_json(directory / "gateway.quit", {"runId": SECOND})
            time.sleep(0.35)
            assert not app.state.writes.draining
            state.write_json(directory / "gateway.quit", {"runId": FIRST})
            deadline = time.monotonic() + 2
            while not self.should_exit and time.monotonic() < deadline:
                time.sleep(0.02)
            assert self.should_exit and app.state.writes.closed
            assert not (directory / "gateway.closed").exists()
            app.state.shutdown_complete = True

    monkeypatch.setattr(gateway.uvicorn, "Server", Server)
    gateway.serve_gateway(app)
    assert state.read_json(directory / "gateway.closed") == {"runId": FIRST, "interruptedTasks": 0}
    assert not (directory / "gateway.accepted").exists()


def test_failure_persisting_interruption_holds_lease_for_verified_recovery(tmp_path, monkeypatch):
    path = tmp_path / "analytics.sqlite3"
    writes = Writes(FIRST)
    taskflow.activate_run(path, FIRST)
    tasks(path, writes)
    task = intent()
    assert taskflow._store(path, task, True, writes) == 204
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TRIGGER fail BEFORE UPDATE ON webui_tasks
                      BEGIN SELECT RAISE(ABORT, 'disk full'); END""")
    with pytest.raises(RuntimeError, match="中断状态"):
        writes.finish_stop(timeout=0)
    assert writes.closed and task["id"] in writes.tasks
    assert states(path)[task["id"]] == (FIRST, "running")
    assert taskflow._store(path, finish(task), False, writes) == 503
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TRIGGER fail")
    monkeypatch.setattr(processes, "identity_state", lambda _: "dead")
    assert taskflow.activate_run(path, SECOND) == 1
    assert states(path)[task["id"]] == (FIRST, "incomplete")


@pytest.mark.parametrize("finishes", [True, False])
def test_admin_listener_can_finish_pending_resolution_within_shared_stop_budget(monkeypatch, finishes):
    root = Path(__file__).resolve().parents[1]
    config = SimpleNamespace(path=state.default_config_path(), log_dir=state.paths().state / "logs",
                             raw=json.loads((root / "vastarmorai.json").read_bytes()))
    manager = Supervisor(config, run_id=FIRST)
    calls = []

    def join(timeout):
        calls.append(timeout)

    thread = SimpleNamespace(join=join, is_alive=lambda: not (finishes and calls))
    manager.admin = SimpleNamespace(stop=lambda deadline: None, thread=thread)
    monkeypatch.setattr(lifecycle_gate, "maintenance_pending", lambda: False)
    monkeypatch.setattr(manager, "log", lambda _: SimpleNamespace(exception=lambda *args: None))
    assert manager.shutdown() is finishes
    assert len(calls) == 1 and 0 < calls[0] <= 20
    if not finishes:
        assert "管理服务线程仍在运行" in manager.runtime["cleanupError"]


@pytest.mark.parametrize("correct", [True, False])
def test_supervisor_stops_admission_before_scheduler_and_requires_exact_gateway_reply(monkeypatch, correct):
    root = Path(__file__).resolve().parents[1]
    config = SimpleNamespace(path=state.default_config_path(), log_dir=state.paths().state / "logs",
                             raw=json.loads((root / "vastarmorai.json").read_bytes()))
    manager = Supervisor(config, run_id=FIRST)
    manager.runtime["status"] = "running"
    writes = Writes(FIRST)
    manager.preparation = Preparation(manager.directory, writes, manager.root / "maintenance-response.json")
    order = []

    def stop_scheduler(deadline):
        assert not manager.accepting_commands and writes.stopping and writes.draining
        assert state.read_json(manager.directory / "gateway.quit") == {"runId": FIRST}
        assert state.read_state(manager.root)["status"] == "stopping"
        assert 0 < deadline - time.monotonic() <= 20
        order.append("checkpoint")

    def wait(timeout):
        assert 0 < timeout <= 20 and writes.closed
        state.write_json(manager.directory / "gateway.closed",
                         {"runId": FIRST if correct else SECOND, "interruptedTasks": 3})
        order.append("closed")
        return 0

    monkeypatch.setattr(lifecycle_gate, "maintenance_pending", lambda: False)
    manager.children = [SimpleNamespace(record={"name": "gateway"}, process=SimpleNamespace(wait=wait),
                                        join_output=lambda: None, threads=[])]
    manager.materials_sync = SimpleNamespace(begin_stop=lambda: order.append("cancel"), stop=stop_scheduler)
    monkeypatch.setattr(manager, "log", lambda _: SimpleNamespace(exception=lambda *args: None))
    assert manager.shutdown() == correct
    assert order == ["cancel", "checkpoint", "closed"]
    assert not (manager.directory / "gateway.stop").exists()
    if correct:
        assert manager.runtime["interruptedTasks"] == 3
    else:
        assert "不匹配" in manager.runtime["cleanupError"]


def test_lost_stream_loop_does_not_prevent_cancelling_other_streams():
    from unittest.mock import Mock

    writes = Writes(FIRST)
    lost, live = Mock(), Mock()
    lost.get_loop.return_value.call_soon_threadsafe.side_effect = RuntimeError("Event loop is closed")
    writes.streams.update((lost, live))
    writes.begin_stop(grace=0)
    live.get_loop.return_value.call_soon_threadsafe.assert_called_once_with(live.cancel)
    writes.streams.clear()
    with pytest.raises(RuntimeError, match="未能确认"):
        writes.finish_stop(timeout=0)
    assert writes.closed


def test_cli_reports_failed_drain_and_preserves_diagnostics(monkeypatch):
    path = state.default_config_path()
    root = state.state_dir(path)
    active = {"runId": FIRST, "status": "running", "configPath": str(path),
              "supervisor": {"pid": 42}, "processes": {}}
    state.write_state(root, active)
    failed = {**active, "status": "cleanup_failed", "cleanupError": "未能保存聊天任务中断状态"}
    original = state.request_stop

    def request(directory, run_id):
        original(directory, run_id)
        state.write_state(root, failed)

    monkeypatch.setattr(lifecycle_gate, "maintenance_pending", lambda: False)
    monkeypatch.setattr(state, "request_stop", request)
    monkeypatch.setattr(processes, "is_alive", lambda _: False)
    with pytest.raises(RuntimeError, match="未能保存聊天任务中断状态"):
        cli.stop(path, timeout=1, expected_run_id=FIRST)
    assert state.read_state(root) == failed
    assert state.stop_request(root, FIRST) == {"runId": FIRST}


def test_cli_reports_unconfirmed_writes_after_supervisor_loss(monkeypatch, capsys):
    path = state.default_config_path()
    root = state.state_dir(path)
    active = {"runId": FIRST, "status": "stopping", "configPath": str(path),
              "supervisor": {"pid": 42}, "processes": {}}
    state.write_state(root, active)
    monkeypatch.setattr(lifecycle_gate, "maintenance_pending", lambda: False)
    monkeypatch.setattr(processes, "identity_state", lambda _: "dead")
    assert cli.stop(path, timeout=1, expected_run_id=FIRST) == 0
    assert "核对" in capsys.readouterr().out
    assert "未确认" in state.read_json(root / "last-run.json")["cleanupError"]
