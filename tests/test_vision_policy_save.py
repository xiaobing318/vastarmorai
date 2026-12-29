"""Exercise real configuration and queue changes with an in-memory model stream."""

import asyncio
from contextlib import asynccontextmanager
from functools import partial
import logging
import os
from pathlib import Path
import stat
import tempfile

import httpx
import pytest

from scripts.temporary_workspace import profile_environment
from tests.fixtures.manual_store import _publish, _request, repo
from tests.fixtures.vision_wave import server
from vastarmorai_service_manager import state
from vastarmorai_service_manager.admin_settings import AdminSettings
from vastarmorai_service_manager.materials_sync import preview_policy, preview_store, vision_model
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.public_review import PublicReviewWorker
from vastarmorai_service_manager.materials_sync.vision import _Pause, _Unreleased
from vastarmorai_service_manager.request_gate import Writes


def _directory(path):
    info = state.checked_path(path).lstat()
    if not stat.S_ISDIR(info.st_mode) or os.name == "posix" and info.st_uid != os.geteuid():
        raise RuntimeError("测试目录归属不匹配")
    return info


def _settings(tmp_path, monkeypatch):
    """Only use fresh test paths. Never initialize or enroll an application profile."""
    owners = {tmp_path: _directory(tmp_path)}
    home = state.checked_path(tmp_path / "隔离配置")
    if home.exists():
        raise FileExistsError(home)
    for key, value in profile_environment(home).items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("_VASTARMORAI_HOME_HANDOFF", raising=False)
    for key in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    expected = state.paths(home)
    if expected != state.UserPaths(*(expected.home / name for name in ("config", "data", "state", "cache"))):
        raise RuntimeError("测试配置未隔离")
    path = expected.config / "vastarmorai.json"

    def verify():
        if (Path.home() != home / "profile" or state.ordinary_path(expected.home) != state.ordinary_path(home)
                or state.paths() != expected or state.default_config_path() != path
                or any(not os.path.samestat(info, _directory(folder)) for folder, info in owners.items())):
            raise RuntimeError("测试配置未隔离")
        state.checked_path(path)

    verify()
    store = AdminSettings(path)
    lock_dir = state.io_directory(expected.config / ".settings")
    if (store.path != path or store.secrets_path != expected.config / "vastarmorai-secrets.json"
            or store.lock_dir != lock_dir or store.pending != lock_dir / "pending.json"):
        raise RuntimeError("测试设置目录不匹配")
    for folder in (expected.home, expected.config):
        verify()
        folder.mkdir(mode=0o700)
        owners[folder] = _directory(folder)
    verify()
    with path.open("xb") as stream:
        stream.write((Path(__file__).resolve().parents[1] / "vastarmorai.json").read_bytes())
    verify()
    return store


@pytest.fixture
def settings(tmp_path, monkeypatch):
    return _settings(tmp_path, monkeypatch)


@pytest.mark.parametrize("directory", ["config", "state", "data", "cache"])
def test_profile_mismatch_rejected_before_creating_directories(tmp_path, monkeypatch, directory):
    from dataclasses import replace

    other = tmp_path / "其他"
    original = state.paths

    def redirect(home=None):
        user = original(home)
        return user if home is not None else replace(user, **{directory: other / directory})

    monkeypatch.setattr(state, "paths", redirect)
    with pytest.raises(RuntimeError, match="测试配置未隔离"):
        _settings(tmp_path, monkeypatch)
    assert not other.exists() and not (tmp_path / "隔离配置").exists()


def _preview(queue):
    with preview_store.connection(queue) as db:
        return preview_policy.read(db)


def _events(caplog, event):
    return [dict(value.split("=", 1) for value in record.message.split()[1:])
            for record in caplog.records if record.message.startswith(f"materials-vision-policy event={event} ")]


@pytest.fixture
def bound(settings, server, repo, monkeypatch):
    runtime = server.vision
    del runtime._block_reason
    runtime.writes = Writes()
    runtime.manager.store = settings
    runtime.scheduler.available = True
    runtime.scheduler.settings = lambda: state.read_json(settings.path)["materialsSync"]
    runtime.scheduler.intake = Intake(repo)
    runtime.repository = runtime.scheduler.repository = repo
    runtime._weights = dict.fromkeys(("model", "text", "visual", "transcription"), "a" * 64)
    runtime._alias = "fixture"
    server.progress = False
    runtime._bind(server.worker, ("low", "xhigh"))

    @asynccontextmanager
    async def connection(target):
        assert target == runtime.target
        async with httpx.AsyncClient(base_url="http://local", transport=httpx.MockTransport(server.respond),
                                     trust_env=False) as client:
            yield client

    monkeypatch.setattr(vision_model, "connection", connection)
    return runtime


@pytest.mark.parametrize("field, level", [
    ("validityEffort", "xhigh"), ("reasoningEffort", "low"), ("reviewEffort", "low"), ("previewEffort", "xhigh"),
])
async def test_other_stages_and_equivalent_edits_leave_an_active_public_review_running(
        field, level, settings, server, bound):
    runtime = bound
    queue = runtime.scheduler.intake
    before = _preview(queue)
    request = partial(vision_model.deep_complete, prompt="fixture")
    request.purpose = "public_review"
    task = asyncio.create_task(runtime.generate(server, request, lambda: False))
    try:
        await server.wait(lambda: server.issued or task.done())
        if task.done():
            task.result()
        assert server.issued == [3]
        selected = settings.save_materials(settings.materials_snapshot()["revision"], {
            field: level, "reasoningModel": runtime.reasoning()["identity"],
        }, vision=runtime)
        assert selected["settings"][field] == level
        assert runtime.current("public_review")
        assert _preview(queue) == before
        server.streaming[3].set()
        server.finish[3].set()
        assert await asyncio.wait_for(task, 3) == "3"
        assert server.issued == [3] and not server.rows[3]["is_processing"] and not runtime.unreleased
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if runtime.dispatch.runner:
            await runtime.dispatch.runner


async def test_retiring_a_failed_unpublished_batch_does_not_cancel_an_unrelated_review(server, bound, repo):
    queue = bound.scheduler.intake
    batch = queue.create("owner", "group", repo.head().revision)
    queue.upload(batch, "owner", "input.txt", b"x")
    queue.commit(batch, "owner")
    queue.finish(queue.next_job(), "read failed")
    generation = queue.generation
    request = partial(vision_model.deep_complete, prompt="fixture")
    request.purpose = "public_review"
    task = asyncio.create_task(bound.generate(server, request, lambda: generation != queue.generation))
    try:
        # POST is in flight. No progress has established slot ownership yet.
        await server.wait(lambda: server.issued or task.done())
        assert server.issued == [3] and not task.done()
        result = queue.cancel_batch(batch, queue.batch_status(batch)[0]["revision"])
        assert result["batch"]["status"] == "cancelled"
        assert queue.generation == generation
        server.streaming[3].set()
        server.finish[3].set()
        assert await asyncio.wait_for(task, 3) == "3"
        assert not bound.unreleased and not server.rows[3]["is_processing"]
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if bound.dispatch.runner:
            await bound.dispatch.runner


def test_return_to_auto_during_an_unrelated_drain_preserves_equivalent_public_review(settings, bound):
    queue = bound.scheduler.intake
    before = _preview(queue)
    identity = bound.reasoning()["identity"]
    saved = settings.save_materials(settings.materials_snapshot()["revision"], {
        "previewEffort": "xhigh", "reasoningModel": identity,
    }, vision=bound)
    pending = settings.save_materials(saved["revision"], {
        "reasoningEffort": "low", "reasoningModel": identity,
    }, vision=bound)
    assert not bound.current() and bound.current("public_review")
    automatic = settings.save_materials(pending["revision"], {"previewEffort": "auto"}, vision=bound)
    assert automatic["settings"]["reasoningModel"] == identity
    assert bound.current("public_review") and _preview(queue) == before


@pytest.mark.parametrize("case", [
    "low", "write-failure", "return-to-auto", "replace", "mixed", "undo", "low-and-undo",
])
async def test_policy_invalidation_and_real_queue_mutations_are_distinct(
        case, settings, server, repo, monkeypatch, caplog, bound):
    caplog.set_level(logging.DEBUG, logger="test-wave")
    runtime = bound
    queue, levels = runtime.scheduler.intake, runtime.levels
    replaces = case in ("replace", "mixed")
    if replaces:
        item = _request(repo, dataset="group")
        _publish(repo, item)
    original = _preview(queue)
    assert original.generation and original.managed and runtime.level == "xhigh"

    def save(level):
        values = dict(previewEffort=level)
        if level != "auto":
            values["reasoningModel"] = runtime._weights["model"]
        settings.save_materials(settings.materials_snapshot()["revision"], values, vision=runtime)

    def upload():
        uid = queue.create("owner", "group", repo.head().revision)
        if replaces:
            queue.upload(uid, "owner", item["name"], b"replacement", web={})
        if case != "replace":
            queue.upload(uid, "owner", "input.txt", b"synthetic")
        return queue.commit(uid, "owner")

    if case in ("undo", "low-and-undo"):
        uid = upload()
        job = queue.next_job()
        assert job["id"] == uid and not queue.cancelled(job)
    previous = repo.head()
    initial, generation = runtime._policy_epoch, queue.generation
    request = partial(vision_model.deep_complete, prompt="fixture")
    task = asyncio.create_task(PublicReviewWorker(runtime)._wave(server, [request], generation))
    queue_change = replaces or case in ("undo", "low-and-undo")
    policy_change = not replaces and case != "undo"
    try:
        await server.wait(lambda: server.issued or task.done())
        if task.done():
            task.result()
        assert server.issued
        if case == "write-failure":
            write = state.write_json

            def reject(path, value):
                if path == settings.path:
                    raise OSError("Controlled write failure")
                return write(path, value)

            with monkeypatch.context() as failure:
                failure.setattr(state, "write_json", reject)
                with pytest.raises(OSError, match="Controlled"):
                    save("low")
        elif policy_change:
            save("low")
            if case == "return-to-auto":
                save("auto")
        # Apply both changes before allowing the next gate observation.
        if case in ("undo", "low-and-undo"):
            queue.cancel_batch(uid, queue.batch_status(uid)[0]["revision"], "cancel")
            assert queue.cancelled(job)
        if replaces:
            upload()
        assert queue.generation - generation == int(queue_change)
        assert runtime._policy_epoch - initial == int(policy_change) + int(case == "return-to-auto")
        assert (_preview(queue).generation != original.generation) == policy_change
        stored = settings.materials_snapshot()["settings"]["previewEffort"]
        assert stored == ("low" if case in ("low", "low-and-undo") else "auto")
        if not queue_change:
            await server.wait(lambda: _events(caplog, "invalidated"))
            assert not server.ended
            server.streaming[3].set()
        with pytest.raises(_Unreleased if queue_change else _Pause):
            await asyncio.wait_for(task, 3)
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if runtime.dispatch.runner:
            await runtime.dispatch.runner
    assert server.issued == server.ended == [3]
    assert runtime.unreleased == queue_change and repo.head() == previous
    assert runtime.writes.active == 0 and runtime.scheduler.embedding._vision_lease is None
    assert not runtime.dispatch.queue
    if queue_change:
        event, = _events(caplog, "hard")
        # The public review caller also checks the intake generation.
        assert event["queueChanged"] == event["callerCancelled"] == event["hardCancel"] == "1"
        assert event["policyChanged"] == str(int(policy_change))
        assert event["accepted"] == "0"
    else:
        start, = _events(caplog, "invalidated")
        end, = _events(caplog, "discarded")
        assert start["purpose"] == end["purpose"] == "public_review"
        assert start["lastIdleNs"] == end["lastIdleNs"]
        assert int(start["deadlineNs"]) - int(start["lastIdleNs"]) == 5_000_000_000
        assert 0 < int(start["lastIdleNs"]) <= int(start["pauseNs"])
        assert start["policyChanged"] == start["submitted"] == "1"
        assert start["queueChanged"] == start["callerCancelled"] == start["hardCancel"] == "0"
        assert end["resultDiscarded"] == end["accepted"] == "1"
        assert not _preview(queue).managed
        runtime._bind(server.worker, levels)
        assert runtime.current() and runtime.level == "xhigh"
        assert runtime.reasoning()["effectiveByStage"]["public_review"] == ("xhigh" if stored == "auto" else stored)
        assert _preview(queue).generation != original.generation and _preview(queue).managed


def test_addition_notice_ignores_unchanged_or_replayed_batches(repo):
    item = _request(repo)
    _publish(repo, item)
    queue = Intake(repo)
    revision = repo.head().revision
    previous = queue.generation, queue.additions
    for add in (False, True):
        batch = queue.create("owner", item["dataset"], revision, mode="append")
        row = queue.upload(batch, "owner", item["name"], item["data"], web=item["related"])
        assert row["change"] == "same"
        if add:
            queue.upload(batch, "owner", "new.txt", b"additional")
        assert queue.commit(batch, "owner") == queue.commit(batch, "owner") == batch
        assert (queue.generation, queue.additions) == (previous[0], previous[1] + int(add))


@pytest.mark.parametrize("purpose", ["align", "public_review", "ocr"])
@pytest.mark.parametrize("interrupt", ["none", "undo", "foreground", "timeout"])
async def test_additions_during_the_first_slot_probe_yield_without_losing_ownership(
        purpose, interrupt, server, bound, repo, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger="test-wave")
    queue = bound.scheduler.intake
    item = _request(repo)
    _publish(repo, item)
    before = repo.head()
    server.progress = True
    if interrupt == "timeout":
        monkeypatch.setattr("vastarmorai_service_manager.materials_sync.vision_wave._POLICY_WAIT", .35)
    first_read, proceed = asyncio.Event(), asyncio.Event()
    snapshot = vision_model.slot_snapshot

    async def stall(client):
        if server.issued and not first_read.is_set():
            first_read.set()
            await proceed.wait()
        return await snapshot(client)

    monkeypatch.setattr(vision_model, "slot_snapshot", stall)
    request = partial(vision_model.deep_complete, prompt="fixture")
    request.purpose = purpose
    if purpose == "ocr":
        run = bound.dispatch.ocr(server, before.revision, ["fixture"])
    elif purpose == "public_review":
        run = PublicReviewWorker(bound)._wave(server, [request], queue.generation)
    else:
        run = bound.generate(server, request, lambda: False)
    task = asyncio.create_task(run)
    try:
        await server.wait(lambda: first_read.is_set() or task.done())
        if task.done():
            task.result()
        assert first_read.is_set()
        batch = queue.create("owner", item["dataset"], before.revision, mode="append")
        queue.upload(batch, "owner", "new.txt", b"first")
        queue.commit(batch, "owner")
        await server.wait(lambda: _events(caplog, "invalidated") or server.ended)
        assert not server.ended
        start, = _events(caplog, "invalidated")
        assert start["batchAdded"] == start["submitted"] == "1"
        assert start["policyChanged"] == start["accepted"] == start["hardCancel"] == "0"
        more = queue.create("owner", "other", before.revision, mode="new")
        queue.upload(more, "owner", "another.txt", b"second")
        queue.commit(more, "owner")
        if interrupt == "none":
            proceed.set()
        elif interrupt == "undo":
            queue.cancel_batch(batch, queue.batch_status(batch)[0]["revision"])
        elif interrupt == "foreground":
            server.idle = False
        with pytest.raises(_Pause if interrupt == "none" else _Unreleased):
            await asyncio.wait_for(task, 1)
        final, = _events(caplog, "discarded")
        assert start["deadlineNs"] == final["deadlineNs"]
        assert final["hardCancel"] == str(int(interrupt in ("undo", "foreground")))
        assert final["accepted"] == str(int(interrupt == "none"))
        assert bound.unreleased == (interrupt != "none") and repo.head() == before
        assert server.ended == server.issued == [3]
        assert queue.next_job()["id"] == (more if interrupt == "undo" else batch)
    finally:
        proceed.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if bound.dispatch.runner:
            await bound.dispatch.runner
