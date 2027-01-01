"""Distinguish an in-flight task from an unowned slot seen only after cancellation."""
import asyncio
from concurrent.futures import CancelledError
from functools import partial
import logging
from threading import Event

import pytest

from tests import materials_installed
from tests.fixtures.manual_store import _Publisher, repo
from tests.fixtures.public_review import audit
from tests.fixtures.vision import dispatch
from tests.fixtures.vision_wave import server
from vastarmorai_service_manager.materials_sync import official_understanding as official, vision_model as model
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.scheduler import Scheduler
from vastarmorai_service_manager.request_gate import Writes
from vastarmorai_service_manager.materials_sync.vision import _Pause, _Unreleased


def _diagnostics(caplog):
    return [dict(pair.split("=", 1) for pair in record.message.split()[1:])
            for record in caplog.records if record.message.startswith("materials-vision-drain ")]


@pytest.mark.parametrize("foreign", [True, False])
async def test_first_busy_after_cancel_cannot_prove_ownership(server, monkeypatch, caplog, foreign, tmp_path, capsys):
    caplog.set_level(logging.DEBUG, logger="test-wave")
    original = model.slot_snapshot
    reading = asyncio.Event()
    returned = []

    async def delayed(client):
        if server.issued and not server.ended:
            # Neither the old nor the new id was observed while our stream was live.
            server.rows[3]["id_task"] = 75 if foreign else 76
            reading.set()
            await asyncio.Future()
        if server.ended:
            server.rows[3].update(id_task=76, is_processing=not returned)
            returned.append(server.rows[3]["is_processing"])
        return await original(client)

    monkeypatch.setattr(model, "slot_snapshot", delayed)
    async with server.run(1, purpose="public_review") as task:
        await asyncio.wait_for(reading.wait(), 1)
        server.idle = False
        result, = await asyncio.wait_for(task, .8)
    assert isinstance(result, _Unreleased)
    assert server.vision.unreleased and "重新启动" in server.status()["reason"]
    assert server.issued == server.ended == [3] and returned == [True, False, False]
    start, end = _diagnostics(caplog)
    assert start["event"] == "start" and end["event"] == "failed" and end["trigger"] == "activity"
    assert start["accepted"] == end["accepted"] == end["acceptedNs"] == "0"
    assert start["lateBusy"] == "0" and end["lateBusy"] == "1"
    assert end["identity"] == "unconfirmed" and end["resident"] == "confirmed" and end["quiet"] == "2"
    assert 0 < int(end["signalNs"]) <= int(end["sampleNs"]) <= int(end["cancelNs"]) <= int(end["sampledNs"])
    assert int(end["sampledNs"]) <= int(start["eventNs"]) <= int(end["eventNs"])
    logs = tmp_path / "state/logs"
    for run in ("a" * 32, "b" * 32):
        folder = logs / run
        folder.mkdir(parents=True)
        (folder / "supervisor.log").write_text(caplog.text + "private", encoding="utf8")
    materials_installed._drain_log(tmp_path, {"runId": "a" * 32})
    shown = capsys.readouterr().out
    assert shown.count("lateBusy=1") == 1 and "private" not in shown and "never log this" not in shown


@pytest.mark.parametrize("task_changed", [False, True])
async def test_only_unchanged_idle_can_be_resampled_on_live_prefill(server, monkeypatch, caplog, task_changed):
    caplog.set_level(logging.DEBUG, logger="test-wave")
    original = model.slot_snapshot
    count = 0

    async def idle_once(client):
        nonlocal count
        rows = await original(client)
        if server.issued and not server.ended:
            count += 1
            if count == 1:
                rows[3] = {"id": 3, "is_processing": False}
                if task_changed:
                    rows[3]["id_task"] = 42
        return rows

    monkeypatch.setattr(model, "slot_snapshot", idle_once)
    async with server.run(1) as task:
        if not task_changed:
            async with asyncio.timeout(.8):
                await server.wait(lambda: server.issued and server.status()["requests"][0]["accepted"])
            server.idle = False
        result, = await task
    assert count == 2 and server.issued == server.ended == [3]
    start, end = _diagnostics(caplog)
    if task_changed:
        assert isinstance(result, _Unreleased) and end["identity"] == "slot-reused"
        assert start["accepted"] == end["accepted"] == "0"
    else:
        assert isinstance(result, _Pause) and end["event"] == "confirmed"
        assert end["samples"] == "2" and end["accepted"] == "1"
        assert 0 < int(end["sampledNs"]) <= int(end["acceptedNs"]) <= int(end["cancelNs"])


@pytest.mark.parametrize("cause", ["registration", "foreground", "stop", "version", "index"])
async def test_private_backfill_does_not_preempt_public_review_or_block_real_interruptions(
        server, repo, monkeypatch, caplog, cause):
    scheduler = Scheduler(repo, _Publisher(repo), lambda: {"idleSeconds": 5}, server.scheduler.log)
    scheduler._writes = Writes()
    scheduler.intake = Intake(repo)
    scheduler.set_available(True)
    caplog.set_level(logging.DEBUG, logger=scheduler.log.name)
    vision = server.vision
    del vision._block_reason
    vision.scheduler = scheduler
    scheduler.vision = vision
    vision.writes = writes = scheduler._writes
    reading = asyncio.Event()
    release_slots = asyncio.Event()
    entered, release_registration = Event(), Event()
    original_slots = model.slot_snapshot
    original_enable = official.enable

    async def delayed(client):
        if server.issued and not server.ended:
            reading.set()
            await release_slots.wait()
        return await original_slots(client)

    def hold(scheduler, epoch):
        entered.set()
        assert release_registration.wait(3)
        original_enable(scheduler, epoch)

    monkeypatch.setattr(official, "enable", hold)
    monkeypatch.setattr(model, "slot_snapshot", delayed)
    with vision._reserve():
        async with server.run(1, purpose="public_review") as task:
            await asyncio.wait_for(reading.wait(), 1)
            register = asyncio.create_task(asyncio.to_thread(official.request, scheduler, repo.head().revision))
            try:
                await server.wait(entered.is_set)
                assert writes.materials_busy and not vision._allowed()
                with pytest.raises(CancelledError), scheduler.knowledge_work(publish=True):
                    pytest.fail("登记期间禁止其他发布")
                await asyncio.sleep(.12)  # Keep the registration across two activity probes.
                assert not task.done() and not server.ended
                release_slots.set()
                await server.wait(lambda: server.status()["requests"][0]["accepted"])
                if cause == "registration":
                    server.streaming[3].set()
                    server.finish[3].set()
                elif cause == "foreground":
                    server.idle = False
                elif cause == "stop":
                    writes.draining = True
                elif cause == "version":
                    server.revision = "new"
                else:
                    scheduler.embedding._report("starting", 0, 0, "加载嵌入模型")
                result, = await asyncio.wait_for(task, 1)
            finally:
                release_registration.set()
                await register
    assert vision.backfill.is_set() and not scheduler.registering_backfill and not writes.materials_busy
    assert not writes.active and not vision.unreleased and server.issued == server.ended == [3]
    if cause == "registration":
        assert result == "3" and not _diagnostics(caplog)
    else:
        assert isinstance(result, _Pause)
        _, end = _diagnostics(caplog)
        trigger = {"foreground": "activity", "stop": "maintenance", "version": "revision", "index": "index"}
        assert end["event"] == "confirmed" and end["trigger"] == trigger[cause]


@pytest.mark.parametrize("purpose", ["public_review", "understand"])
async def test_only_review_can_finish_during_private_registration(dispatch, purpose):
    vision = dispatch.vision

    async def register():
        vision.scheduler.registering_backfill = True
        vision.writes.materials_busy = True

    dispatch.on_close = register
    request = partial(model.deep_complete, prompt="synthetic")
    request.tag, request.purpose = 0, purpose
    if purpose == "public_review":
        assert await vision.generate(dispatch.probe, request, lambda: False) == "result-0"
    else:
        with pytest.raises(_Pause):
            await vision.generate(dispatch.probe, request, lambda: False)
    assert dispatch.waves == [[0]] and not vision._allowed()


@pytest.mark.parametrize("interrupt", ["backfill", "generation", "policy", "publication"])
async def test_completed_review_checkpoint_preserves_all_identity_checks(audit, interrupt):
    vision = audit.vision
    calls = []

    async def finish(probe, request, cancelled):
        calls.append(request.purpose)
        if len(calls) == 1:
            vision.scheduler.registering_backfill = interrupt != "publication"
            vision.writes.materials_busy = True
            if interrupt == "generation":
                audit.queue.generation += 1
            if interrupt == "policy":
                vision.preview_generation = "new"
        return '{"decision":"allowed"}'

    vision.generate = finish
    with pytest.raises(_Pause):
        await audit.worker.step(audit.probe, "rev")
    assert calls == ["public_review"]
    if interrupt == "backfill":
        assert audit.saved == [(1, "pending")]
        vision.writes.materials_busy = False
        vision.scheduler.registering_backfill = False
        assert await audit.worker.step(audit.probe, "rev")
        assert audit.saved == [(1, "pending"), (2, "pending"), (3, "allowed")]
        assert calls == ["public_review"] * 3
    else:
        assert not audit.saved
