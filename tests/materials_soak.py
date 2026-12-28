"""Interrupt an installed or an authenticated frozen stack, then exercise the restored publication."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from hashlib import sha256
import json
from pathlib import Path
import secrets
import sqlite3
import threading
import time
import uuid

import httpx

from tests import customer_stack, knowledge_samples, materials_installed as installed, resource_live
from tests import materials_latency as latency, materials_scenarios as cases, materials_tool_contract as tools
from tests.knowledge_formats import _isolated
from tests.knowledge_live import _BASE, _status
from tests.materials_live import _runtime, show
from tests.materials_versions import API, _switch, catalog, status
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL
from vastarmorai_service_manager import state
from vastarmorai_service_manager.admin_auth import API_PATH
from vastarmorai_service_manager.gateway_generation import TASK_HEADER

_TASKS = "/vastarmorai/tasks/"
_CHAT = "/v1/chat/completions"
_NOTE = "note.txt"


def _ticket() -> dict:
    return {"token": secrets.token_hex(32), "id": str(uuid.uuid4())}


def _ask(gateway, key) -> httpx.Client:
    return httpx.Client(base_url=gateway, headers={"Origin": gateway, "Authorization": f"Bearer {key}"},
                        trust_env=False, timeout=60)


def _long_stream(gateway, key, ticket, model, ready):
    message = {"role": "user", "content": "从1开始，依次逐一列出所有整数，直到10000为止。"}
    body = {"model": model, "stream": True, "messages": [message], "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 4096}
    count = 0
    with _ask(gateway, key) as chat:
        try:
            with chat.stream("POST", _CHAT, headers={TASK_HEADER: ticket["token"]}, json=body) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    value = line[5:].strip()
                    assert value != "[DONE]", "问答已正常结束，未覆盖流中停机"
                    for row in json.loads(value)["choices"]:
                        assert row.get("finish_reason") is None, "问答先于停机结束"
                        if row["delta"].get("content"):
                            count += 1
                            ready.set()
        except (httpx.ReadError, httpx.RemoteProtocolError):
            if not count:
                raise
    assert count
    return count


def _heartbeat(gateway, key, ticket):
    deadline = time.monotonic() + 25
    count = 0
    with _ask(gateway, key) as chat:
        while time.monotonic() < deadline:
            response = chat.post(_TASKS + "heartbeat", json=ticket)
            if response.status_code == 503:
                for blocked in (response, chat.post(_TASKS + "start", json=_ticket()), chat.post(_CHAT, json={})):
                    assert blocked.status_code == 503 and blocked.headers["X-Vastarmor-Gate"] == "stopping"
                return count
            assert response.status_code == 204
            count += 1
            time.sleep(.04)
    raise TimeoutError("停机期间仍可心跳续期")


def _start(gateway, key, run):
    ticket = _ticket()
    with _ask(gateway, key) as chat:
        response = chat.post(_TASKS + "start", json=ticket)
        assert response.status_code == 204 and response.headers["X-Vastarmor-Run"] == run
        receipt = dict(id=ticket["id"], runId=run, receipt=response.headers["X-Vastarmor-Receipt"])
        assert receipt["receipt"] != ticket["token"]
        assert chat.post(_TASKS + "status", json=receipt).raise_for_status().json() == dict(
            runId=run, state="running", current=True)
        assert chat.post(_TASKS + "heartbeat", json=ticket).status_code == 204
    return ticket, receipt


async def _waiting_tool(gateway, key, model, run):
    ticket, receipt = _start(gateway, key, run)
    async with customer_stack.connect(gateway, model) as chat:
        tool, = [t for t in chat.tools if t["function"]["name"] == KNOWLEDGE_TOOL]
        query = knowledge_samples.QUESTIONS[_NOTE][0]
        # Only the pending call is needed. An unbounded thought stream obscures the shutdown window.
        body = {"model": model, "stream": False, "temperature": 0, "tools": [tool],
                "messages": [{"role": "system", "content": "只发出查询资料的工具调用，等待用户确认，不要生成答文。"},
                             {"role": "user", "content": query}],
                "tool_choice": "required", "max_tokens": 1024,
                "chat_template_kwargs": {"enable_thinking": False}}
        headers = {"Authorization": f"Bearer {key}", TASK_HEADER: ticket["token"]}
        response = await chat.client.post(_CHAT, headers=headers, json=body)
        payload = response.raise_for_status().json()
        choice, = payload["choices"]
        message = choice["message"]
        calls = message.get("tool_calls")
        assert message.get("role") == "assistant" and choice.get("finish_reason") == "tool_calls"
        assert isinstance(calls, list) and calls, "未产生完整的待确认调用"
        assert all(part.get("truncated", False) is False for part in (payload, choice, message))
        ids = set()
        for call in calls:
            uid = call.get("id")
            assert isinstance(uid, str) and uid.strip() and uid not in ids
            ids.add(uid)
            assert all(part.get("truncated", False) is False for part in (call, call["function"]))
            assert call.get("type") == "function" and call["function"]["name"] == KNOWLEDGE_TOOL
            argument = customer_stack.tool_arguments(call["function"]).get("query")
            assert isinstance(argument, str) and argument.strip()
    show({"waitingForToolApproval": True, "toolCalls": len(calls), "dispatched": 0})
    return ticket, receipt


def _begin_chat(pool, gateway, key, model, run):
    ticket, receipt = _start(gateway, key, run)
    ready = threading.Event()
    stream = pool.submit(_long_stream, gateway, key, ticket, model, ready)
    if not ready.wait(60) or stream.done():
        stream.result(timeout=5)
        raise TimeoutError("未捕获正在生成的问答")
    heartbeats = pool.submit(_heartbeat, gateway, key, ticket)
    return (ticket, receipt), stream, heartbeats


def _check_chat(gateway, key, task, previous, db):
    ticket, receipt = task
    with _ask(gateway, key) as chat:
        def check():
            for proof in (receipt, ticket):
                report = chat.post(_TASKS + "status", json=proof).raise_for_status().json()
                assert report == {"runId": previous, "state": "incomplete", "current": False}

        check()
        late = {**ticket, "state": "completed", "elapsedMs": 1000}
        for action, body, code in (("finish", late, 404), ("heartbeat", ticket, 404), ("start", ticket, 409)):
            assert chat.post(_TASKS + action, json=body).status_code == code
        assert chat.post(_CHAT, json={}, headers={TASK_HEADER: ticket["token"]}).status_code == 409
        check()
    path = state.checked_database(db.with_name("analytics.sqlite3"))
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute("SELECT run_id,state,ended IS NOT NULL,inference_started IS NOT NULL FROM webui_tasks WHERE id=?",
                            (ticket["id"],)).fetchall()
    assert rows == [(previous, "incomplete", 1, 1)]
    show({"previous": previous, "answer": "incomplete", "oldTaskRejected": True, "lateFinishRejected": True})


def _batch_with_receipt(client, password, data) -> str:
    origin = str(client.base_url).rstrip("/")
    operation = secrets.token_hex(16)
    body = {"dataset": cases._DATASET, "revision": _status(client)["revision"],
            "mode": "new", "operationId": operation}
    with httpx.Client(base_url=origin, headers={"Origin": origin}, trust_env=False, timeout=12) as other:
        auth = other.post(API_PATH + "/login", json={"password": password}).raise_for_status().json()
        other.headers["X-CSRF-Token"] = auth["csrfToken"]
        assert other.headers["X-CSRF-Token"] != client.headers["X-CSRF-Token"]
        # Simulate a lost response, then recover solely by the operation's original capability.
        client.post(_BASE + "create", json=body).raise_for_status()
        assert other.post(_BASE + "create", json=body).status_code == 409
        assert client.post(_BASE + "create", json=body).raise_for_status().json()["id"] == operation
        result = client.post(_BASE + "upload", params={"id": operation, "name": _NOTE}, content=data,
                             headers={"Content-Type": "application/octet-stream"}).raise_for_status().json()
        assert result["change"] == "new" and not result["warnings"]
        client.post(_BASE + "commit", json={"id": operation}).raise_for_status()
        assert other.post(_BASE + "commit", json={"id": operation}).status_code == 409
        assert client.post(_BASE + "commit", json={"id": operation}).raise_for_status().json()["batchId"] == operation
    show({"administrators": 2, "operationRecovered": True, "foreignCommitRejected": True})
    return operation


def _during_read(client) -> dict:
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        progress = status(client)["visionProgress"]
        assert not progress["unreleased"]
        if len(progress.get("requests", [])) == 1:
            row, = progress["requests"]
            if row["accepted"] and row["streaming"] and row["purpose"] == "understand":
                return {"wave": progress["wave"], **{k: row[k] for k in ("request", "slot", "purpose", "position")}}
        time.sleep(.05)
    raise TimeoutError("未观察到录入资料的后台理解流")


def _cancelled(logs: Path, run: str, lane: dict) -> None:
    events = [e for e in latency._vision_events(logs, run)
              if (e.wave, e.request, e.slot, e.purpose) == tuple(lane[k] for k in ("wave", "request", "slot", "purpose"))]
    kinds = [e.kind for e in events]
    show({"run": run, "interruptedLane": latency._public(lane), "events": latency._public(kinds)})
    assert kinds in (["dispatch", "streaming", "cancel", "released"],
                     ["dispatch", "prefill", "streaming", "cancel", "released"]), "未证明流式后台推理被停机打断并释放"


async def _readers(gateway, model, head, expected):
    question, _, boost = knowledge_samples.QUESTIONS[_NOTE]
    for reader in (installed._PRIMARY, installed._SECOND):
        async with customer_stack.connect(gateway, model, reader=reader) as chat:
            reply = await chat.session.call_tool(KNOWLEDGE_TOOL, {"query": question})
            proof = tools.direct(reply, head, KNOWLEDGE_TOOL, expected, boost)
            assert proof.complete and proof.matched, f"{reader} 未从正确修订中返回完整依据"


def _verify_note(client, gateway, db, model, data, expected):
    head = database.head(db)
    note, = [item for item in _status(client)["entries"] if item["name"] == _NOTE]
    assert note["state"] == "ready" and note["digest"] == sha256(data).hexdigest()
    asyncio.run(_readers(gateway, model, head, expected))
    assert database.head(db) == head and head.pending is None
    return head


def _pin_preload(db: Path, target: int, folder: Path, run: str, ready: threading.Event):
    # Keep a read lock only on this disposable DELETE-mode catalog, below the writer busy timeout.
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        with database.reader(db) as conn:
            head = database.read_head(conn)
            if head.pending == target:
                ready.set()
                deadline = time.monotonic() + 4
                while time.monotonic() < deadline:
                    if state.stop_requested(folder, run):
                        return head
                    time.sleep(.01)
                raise TimeoutError("未在短读锁释放前观察到本轮停机")
        time.sleep(.005)
    raise TimeoutError("未捕获候选版本预载")


def _rollback(pool, client, db, folder, run, head, target):
    ready = threading.Event()
    window = pool.submit(_pin_preload, db, target, folder, run, ready)
    body = {"version": head.active, "targetVersion": target, "revision": head.revision}
    report = client.post(API + "/rollback", json=body)
    assert report.status_code == 202
    if not ready.wait(20):
        window.result(timeout=3)
        raise TimeoutError("未观察到切版窗口")
    return report.json()["taskId"], window


def _reconcile(client, db, task, prepared):
    current = database.head(db)
    result = client.get(API + "/report", params={"id": task}).raise_for_status().json()
    assert result["id"] == task and current.pending is None and current.uuid == prepared.uuid
    if result["status"] == "success":
        assert current.active == prepared.pending and current.epoch == prepared.epoch + 1
    else:
        assert result["status"] in ("interrupted", "cancelled")
        assert current.active == prepared.active and current.epoch == prepared.epoch
    show({"pendingAtStop": prepared.pending, "afterRestart": current.active, "rollbackStatus": result["status"]})


def _scheduled(db: Path) -> set:
    with database.reader(db) as reader:
        return {row[0] for row in reader.execute("SELECT id FROM tasks WHERE kind='scheduled'")}


def _minimum(values):
    return min((v for v in values if type(v) is int), default=None)


def _headroom(sample: dict) -> dict:
    def available(gpu):
        total, used = gpu.get("vramTotal"), gpu.get("vramUsed")
        if type(total) is int and type(used) is int:
            return total - used

    return dict(ramAvailableBytes=_minimum([sample.get("ramAvailable")]),
                vramFreeBytes=_minimum(available(gpu) for gpu in sample["gpus"]),
                volumeFreeBytes=_minimum(volume.get("free") for volume in sample["volumes"]))


def _resource_sample(client, model, last, observation):
    """Use the same authenticated read as the admin page. Never log raw services, requests or paths."""
    response = client.get(API_PATH + "/resources").raise_for_status()
    assert response.headers.get("cache-control") == "no-store"
    snapshot = response.json()
    points = snapshot["samples"]
    stale = any(snapshot[k] is not False for k in ("stale", "requestsStale", "servicesStale"))
    observation.update(samples=len(points), requests=len(snapshot["requests"]), stale=stale)
    assert 1 <= len(points) <= 180 and len(snapshot["requests"]) <= 20, "资源历史记录数量越界"
    assert not stale and snapshot["intervalSeconds"] == 5, "资源监控数据不新鲜"
    stamps = [p["at"] for p in points]
    assert all(b > a for a, b in zip(stamps, stamps[1:])), "资源样本时间未递增"
    assert stamps[-1] - stamps[0] < 900 and stamps[-1] > last, "资源历史未滚动或时间窗口越界"
    latest = points[-1]
    models = list(resource_live._main_rows([latest], model))
    assert len(models) == 1 and models[0]["status"] == "loaded", "资源页未显示当前已加载模型"
    row = models[0]
    novel = [_headroom(p) for p in points if p["at"] > last]
    observation.update(
        at=stamps[-1], windowSeconds=round(stamps[-1] - stamps[0], 3), newSamples=len(novel),
        gpus=len(latest["gpus"]), volumes=len(latest["volumes"]),
        minimum={k: _minimum(item[k] for item in novel) for k in novel[-1]},
        **novel[-1],
        **{k: row[k] if type(row.get(k)) is int else None for k in ("slots", "active", "queued", "context", "used")},
    )
    return stamps[-1]


def _observe_minute(client, gateway, db, model, run, minute, scheduled, last):
    observation = dict(event="soakMinute", runId=run, model=model, minute=minute, outcome="failed",
                       observedNs=time.monotonic_ns())
    try:
        assert _runtime(db, gateway)[1]["runId"] == run, "资源监控期间运行标识改变"
        settings = installed.sync_settings(client)["settings"]
        current = status(client)
        progress = current["visionProgress"]
        observation.update(
            scheduleEnabled=settings["enabled"] is not False,
            nextScheduled=current["nextAt"] is not None, scheduleError=bool(current["error"]),
            running=current["running"] is not False, newScheduledTasks=len(_scheduled(db) - scheduled),
            vision=latency._public({k: progress[k] for k in (
                "active", "waiting", "cancelled", "resumed", "releaseMs", "unreleased", "stage", "reasoningEffort",
            ) if k in progress}),
        )
        assert not any(observation[k] for k in (
            "scheduleEnabled", "nextScheduled", "scheduleError", "running", "newScheduledTasks",
        )), "合成长测必须保持官网定时更新关闭且没有新定时任务"
        assert progress["unreleased"] == 0 and progress["releaseMs"] <= 5000, "长测后台槽位未按时释放"
        stamp = _resource_sample(client, model, last, observation)
        observation["outcome"] = "ok"
        return stamp
    finally:
        show(observation)


@contextmanager
def _monitor(client, gateway, db, model, run, minutes):
    """Measure on a fixed clock while foreground streams or publication may block the load driver."""
    scheduled = _scheduled(db)
    stop = threading.Event()
    last = _observe_minute(client, gateway, db, model, run, 0, scheduled, 0)
    start = time.monotonic()

    def poll():
        stamp = last
        for minute in range(1, minutes + 1):
            target = start + 60 * minute
            if stop.wait(max(0, target - time.monotonic())):
                return minute - 1, stamp
            assert time.monotonic() < target + 60, "资源监控错过整分钟，禁止事后补采"
            stamp = _observe_minute(client, gateway, db, model, run, minute, scheduled, stamp)
        return minutes, stamp

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="soak-resources") as pool:
        future = pool.submit(poll)

        def check():
            if future.done():
                future.result()

        try:
            yield check
            assert time.monotonic() >= start + minutes * 60, "负载时长不足"
            completed, _ = future.result()
        finally:
            stop.set()
    assert completed == minutes and not (_scheduled(db) - scheduled), "资源采样不完整或出现额外定时任务"


def _sustain(client, gateway, db, model, key, run, minutes, data, expected, *, check=None):
    body = installed.sync_settings(client)
    body["settings"] = {"maxVersions": 1}
    saved = client.put(API + "/settings", json=body).raise_for_status().json()
    assert saved["settings"]["maxVersions"] == 1
    start = time.monotonic()
    deadline = start + minutes * 60
    calls, batches, next_batch, notice = 0, 0, start, start
    active = None
    with _ask(gateway, key) as chat:
        while time.monotonic() < deadline:
            if check:
                check()
            assert _runtime(db, gateway)[1]["runId"] == run
            current = _status(client)
            if active:
                batch, = [b for b in current["batches"] if b["id"] == active]
                assert batch["status"] in ("open", "completed")
                if batch["status"] == "completed":
                    assert batch["done"] == batch["total"] == 1
                    active = None
                    batches += 1
                    assert len(catalog(client)["items"]) == 1
            if active is None and time.monotonic() >= next_batch and deadline - time.monotonic() > 180:
                content = f"压力测试工位 {batches + 1} 的 ECO 档流量为 {31 + batches} L/min。".encode()
                active = cases._submit(client, {f"压力样本-{batches}.txt": content}, mode="append")
                next_batch = time.monotonic() + 300
            phase = status(client)
            assert not phase["visionProgress"]["unreleased"] and not phase["running"]
            if not active or phase["visionStatus"] != "processing":
                latency._request(chat, model)
                calls += 1
                if not active:
                    _verify_note(client, gateway, db, model, data, expected)
            if time.monotonic() >= notice:
                show({"run": run, "loadedSeconds": round(time.monotonic() - start), "chatCalls": calls,
                      "completedBatches": batches, "phase": latency._public(phase["visionStatus"])})
                notice = time.monotonic() + 60
            time.sleep(min(12, max(0, deadline - time.monotonic())))
    if active:
        cases._batch(client, active, "completed")
        batches += 1
    elapsed = time.monotonic() - start
    assert elapsed >= minutes * 60 and calls >= minutes and batches and len(catalog(client)["items"]) == 1
    _verify_note(client, gateway, db, model, data, expected)
    show({"run": run, "loadedSeconds": round(elapsed, 2), "chatCalls": calls, "completedBatches": batches,
          "retainedVersions": 1})


def run(cli: Path, root: Path, args, snapshot: Path, key: str):
    assert sum((args.installed, bool(args.package), bool(args.cli))) == 1 and bool(args.package) == bool(args.sha256)
    assert not args.browser and args.soak >= 30 and args.same_origin and args.dual_mcp
    deployment = "installed" if args.installed else "checkout" if args.cli else "verifiedFrozenPackage"
    runs = []
    first = knowledge_samples.samples()[_NOTE]
    second = first.replace(b"23 L/min", b"29 L/min")
    restart = None
    with ThreadPoolExecutor(max_workers=2) as pool:
        for phase in ("chat", "background", "publication", "load"):
            with installed.deployment(cli, root, args, snapshot if not restart else None, key=key,
                                      restart=restart, model_name=args.model) as (client, gateway, db, password):
                _isolated(client, gateway, db)
                folder, runtime = _runtime(db, gateway)
                run = runtime["runId"]
                assert run and run not in runs
                if runs:
                    assert (gateway, str(client.base_url), db) == origin
                else:
                    origin = gateway, str(client.base_url), db
                show({"phase": phase, "deployment": deployment, "previousRun": runs[-1] if runs else None, "run": run})
                runs.append(run)
                restart = password, None
                cases._verify(client, gateway, db, args.model, key, "auto")
                if phase == "chat":
                    waiting = asyncio.run(_waiting_tool(gateway, key, args.model, run))
                    ticket, stream, heartbeats = _begin_chat(pool, gateway, key, args.model, run)
                elif phase == "background":
                    _check_chat(gateway, key, waiting, runs[0], db)
                    _check_chat(gateway, key, ticket, runs[0], db)
                    batch = _batch_with_receipt(client, password, first)
                    lane = _during_read(client)
                elif phase == "publication":
                    completed = cases._batch(client, batch, "completed")
                    assert completed["done"] == completed["total"] == 1
                    initial = _verify_note(client, gateway, db, args.model, first, "23 L/min")
                    batch = cases._submit(client, {_NOTE: second}, mode="append", replace=True)
                    cases._batch(client, batch, "completed")
                    latest = _verify_note(client, gateway, db, args.model, second, "29 L/min")
                    task, window = _rollback(pool, client, db, folder, run, latest, initial.active)
                else:
                    _reconcile(client, db, task, prepared)
                    if database.head(db).active != latest.active:
                        _switch(client, latest.active)
                    for target, data, value in ((initial.active, first, "23 L/min"), (latest.active, second, "29 L/min")):
                        _switch(client, target)
                        _verify_note(client, gateway, db, args.model, data, value)
                    with _monitor(client, gateway, db, args.model, run, args.soak) as check:
                        _sustain(client, gateway, db, args.model, key, run, args.soak, second, "29 L/min", check=check)
                    _check_chat(gateway, key, ticket, runs[0], db)
            if phase == "chat":
                show({"run": run, "streamDeltas": stream.result(), "heartbeatsBeforeRefusal": heartbeats.result()})
            elif phase == "background":
                _cancelled(db.parents[2] / "state/logs", run, lane)
            elif phase == "publication":
                prepared = window.result()
                assert prepared.active == latest.active
    show({"model": args.model, "recoveredRuns": runs, "sameOrigin": True, "deployment": deployment,
          "systemInstallation": args.installed, "loadMinutes": args.soak})
