"""Disclosure decisions, resumable native crops and real foreground cancellation."""

import asyncio
import base64
from contextlib import asynccontextmanager, nullcontext
import json
import logging
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from tests.fixtures.manual_inputs import _picture
from tests.fixtures.manual_store import _publish, _request, repo
from tests.fixtures.vision import _runtime
from tests.fixtures.vision_wave import server
from tests.fixtures.public_review import audit
from vastarmorai_service_manager.materials_sync import (
    knowledge_images, knowledge_worker, official_understanding, preview_raster, preview_store, public_review,
    vision as runtime_module, vision_capacity, vision_dispatch, vision_model, vision_wave,
)
from vastarmorai_service_manager.materials_sync.catalog import StaleRevision
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.vision import _Pause

_ALLOW = '{"decision":"allowed"}'
_DENY = '{"decision":"denied"}'


async def test_independent_overviews_share_a_wave_without_sharing_decisions(audit):
    audit.vision.capacity.width = lambda purpose, channel: 6 if (purpose, channel) == ("public_review", "visual") else 1
    audit.store.targets.side_effect = [[dict(audit.target, index=i, key=str(i)) for i in range(6)]]
    saved, readers = [], set()
    small = audit.image.copy(0, 0, 640, 480)
    barrier = asyncio.Barrier(5)

    def load(_repo, _revision, _owner, index):
        readers.add(get_ident())
        if index == 5:
            raise ValueError("无法读取原图")
        return audit.image if index == 1 else small

    async def generate(probe, operation, cancelled):
        owner, index, crop = operation.location
        assert owner == "private" and crop == 0 and operation.purpose == "public_review"
        assert probe is audit.probe and not cancelled()
        await barrier.wait()
        if index == 3:
            raise _Pause
        return {2: _DENY, 4: '{"decision":"uncertain"}'}.get(index, _ALLOW)

    audit.load.side_effect = load
    audit.store.save_review = lambda *args: saved.append((args[3]["index"], args[4], args[5]))
    audit.vision.generate = generate
    async with asyncio.timeout(5):
        with pytest.raises(_Pause):
            await audit.worker.step(audit.probe, "rev")
    assert len(readers) == 1 and get_ident() not in readers
    assert saved == [(2, 0, "denied"), (0, 1, "allowed"), (1, 1, "pending"), (4, 0, "retry"), (5, 0, "retry")]
    assert [(t["index"], t["cursor"]) for t in audit.worker.pending] == [(1, 1), (3, 0)]
    audit.vision.generate = AsyncMock(return_value=_ALLOW)
    assert await audit.worker.step(audit.probe, "rev")
    assert await audit.worker.step(audit.probe, "rev")
    assert saved[-2:] == [(1, 3, "allowed"), (3, 1, "allowed")]
    assert [call.args[1].location[1:] for call in audit.vision.generate.await_args_list] == [[1, 1], [1, 2], [3, 0]]


@pytest.mark.parametrize("width", [0, 1, 2])
async def test_lost_review_quota_never_consumes_a_retry_or_skips_a_target(audit, width):
    audit.vision.capacity.width = lambda purpose, channel: width
    audit.store.targets.side_effect = [[audit.target, dict(audit.target, index=4, key="other")]]
    audit.vision.generate = AsyncMock()

    async def ready(idle):
        if not idle:
            audit.vision.capacity.width = lambda purpose, channel: 0
        return True

    audit.probe.ready.side_effect = ready
    with pytest.raises(_Pause):
        await audit.worker.step(audit.probe, "rev")
    audit.vision.generate.assert_not_awaited()
    assert not audit.saved and [row["cursor"] for row in audit.worker.pending] == [0, 0]


async def test_same_wave_denial_blocks_alias_without_losing_unrelated_checkpoint(repo):
    items = []
    for number, width in enumerate((30, 30, 42), 1):
        item = _request(repo, identifier=str(number) * 32, data=_picture(width=width))
        item.update(name=f"chart-{number}.png", related={})
        item["fragments"][0].update(location="图片 总览", visual=True, pending=[])
        items.append(item)
    _publish(repo, *items)
    vision = _runtime()
    vision.repository = vision.scheduler.repository = repo
    vision.scheduler.knowledge_work = nullcontext
    vision.scheduler.intake = Intake(repo)
    vision.identities = dict(visual="model")
    vision.current = lambda *args: True
    vision.capacity.width = lambda purpose, channel: 3
    vision.generate = AsyncMock(side_effect=[_ALLOW, _DENY, _ALLOW])
    probe = SimpleNamespace(ready=AsyncMock(return_value=True))
    worker = public_review.PublicReviewWorker(vision)
    with pytest.raises(StaleRevision):
        await worker.step(probe, repo.head().revision)
    stats = preview_store.stats(worker.queue, "model")
    assert stats["denied"] == 2 and stats["allowed"] == 1 and not stats["pending"]


async def test_overview_then_all_native_crops_are_charged_and_checkpointed(audit, monkeypatch):
    vision = audit.vision
    send = AsyncMock(return_value=_ALLOW)
    monkeypatch.setattr(vision_model, "_request", send)

    async def generate(_probe, task, _cancelled):
        return await task(None, 0)

    vision.generate = AsyncMock(side_effect=generate)
    assert await audit.worker.step(audit.probe, "rev")
    assert audit.saved == [(1, "pending"), (2, "pending"), (3, "allowed")]
    audit.load.assert_called_once_with(vision.repository, "rev", "private", 3)
    tiles = preview_raster.review_tiles(audit.image.width(), audit.image.height())
    images = [preview_raster.overview(audit.image)]
    images.extend(knowledge_images.png_bytes(audit.image.copy(*tile)) for tile in tiles)
    for index, (call, wire, picture) in enumerate(zip(vision.generate.await_args_list, send.await_args_list,
                                                      images, strict=True)):
        probe, task, cancelled = call.args
        assert probe is audit.probe and not cancelled()
        assert task.purpose == "public_review"
        assert task.location == ["private", 3, index]
        _, _, prompt, urls, limit, structured = wire.args
        assert structured and limit is None
        expected = [images[0], picture] if index else [picture]
        assert [base64.b64decode(url.split(",")[1]) for url in urls] == expected
        if index:
            x, y, w, h = tiles[index - 1]
            assert f"第 {index}/{len(tiles)} 个" in prompt and "宽 1450 高 1024" in prompt
            assert f"横向 [{x},{x + w})，纵向 [{y},{y + h})" in prompt
            assert ("右边由内部裁切" if not x else "左边由内部裁切") in prompt
            assert "不得因为总览" in prompt and "不得忽略边界残字" in prompt
            assert task.keywords["overview"]["image"] is vision.generate.await_args_list[0].args[1].keywords["image"]
        else:
            assert "第二张图" not in prompt
        cost = 4096 + len(prompt.encode())
        for png in expected:
            area = int.from_bytes(png[16:20]) * int.from_bytes(png[20:24])
            cost += max(4096, area // 256 + 1024)
        assert vision_dispatch._cost(vision_wave.Request(task, cancelled)) == cost
    assert not await audit.worker.step(audit.probe, "rev")
    audit.store.targets.assert_called_once()


async def test_native_small_frame_keeps_single_image_request(audit):
    audit.load.return_value = audit.image.copy(0, 0, 640, 480)
    audit.vision.generate = AsyncMock(return_value=_ALLOW)
    assert await audit.worker.step(audit.probe, "rev")
    task = audit.vision.generate.await_args.args[1]
    assert task.func is vision_model.deep_complete
    assert task.keywords == dict(prompt=public_review._SINGLE + public_review._RULES,
                                 image=preview_raster.overview(audit.load.return_value), json_object=True)
    assert audit.saved == [(1, "allowed")]


async def test_wide_chart_resumes_on_correct_tile_without_reusing_overview_decision(audit, monkeypatch):
    # Use the real 8K layout but allocate only the next visible region.
    tiles = preview_raster.review_tiles(7680, 4320)
    region = audit.image.copy(0, 0, 1024, 1024)
    canvas = SimpleNamespace(width=lambda: 7680, height=lambda: 4320, copy=Mock(return_value=region))
    overview = preview_raster.overview(audit.image.copy(0, 0, 1024, 576))
    monkeypatch.setattr(preview_raster, "overview", Mock(return_value=overview))
    audit.load.return_value = canvas
    audit.target["cursor"] = 6
    audit.vision.generate = AsyncMock(return_value='{"decision":"uncertain"}')
    assert await audit.worker.step(audit.probe, "rev")
    canvas.copy.assert_called_once_with(*tiles[5])
    fields = audit.vision.generate.await_args.args[1].keywords
    assert fields["overview"]["image"] == overview and fields["detail"]["image"] == knowledge_images.png_bytes(region)
    assert f"第 6/{len(tiles)} 个" in fields["prompt"] and "宽 7680 高 4320" in fields["prompt"]
    assert "左、右、下边由内部裁切" in fields["prompt"]
    assert audit.saved == [(6, "retry")]


@pytest.mark.parametrize("budget", ["pixels", "bytes"])
async def test_resume_never_drops_overview_or_downsamples_tile_to_bypass_input_limit(audit, monkeypatch, budget):
    audit.target["cursor"] = 1
    send = AsyncMock(return_value=_ALLOW)
    monkeypatch.setattr(vision_model, "_request", send)

    async def generate(_probe, task, _cancelled):
        prompt = task.keywords["prompt"]
        overview = task.keywords["overview"]["image"]
        detail = task.keywords["detail"]["image"]
        if budget == "pixels":
            monkeypatch.setattr(vision_model, "_MAX_PIXELS", 1024 * 1024)
        else:
            size = len(json.dumps(prompt, ensure_ascii=False).encode()) + 2048
            size += max(len(base64.b64encode(image)) for image in (overview, detail))
            monkeypatch.setattr(vision_model, "_MAX_BYTES", size)
        assert all(vision_model._urls(prompt, png, None) for png in (overview, detail))
        return await task(None, 0)

    audit.vision.generate = generate
    assert await audit.worker.step(audit.probe, "rev")
    send.assert_not_called()
    assert audit.saved == [(1, "retry")]


async def test_parallel_denial_on_last_tile_overrides_uncertain_sibling(audit):
    audit.vision.capacity.width = lambda purpose, channel: 2
    audit.vision.generate = AsyncMock(side_effect=[_ALLOW, '{"decision":"uncertain"}', _DENY])
    assert await audit.worker.step(audit.probe, "rev")
    assert audit.saved == [(1, "pending"), (1, "denied")]


@pytest.mark.parametrize("reply,expected", [(vision_model.ContextOverflow(), "retry"), (_DENY, "denied")])
async def test_cancelled_sibling_cannot_erase_real_failure_or_veto(audit, reply, expected):
    audit.vision.capacity.width = lambda purpose, channel: 2
    audit.vision.generate = AsyncMock(side_effect=[_ALLOW, _Pause(), reply])
    assert await audit.worker.step(audit.probe, "rev")
    assert audit.saved == [(1, "pending"), (1, expected)]


@pytest.mark.parametrize("reply", [
    '{"decision":"uncertain"}', '{"decision":"denied","decision":"allowed"}',
    '{"decision":"allowed","note":"x"}', '{"decision":true}', "allowed", None, TimeoutError(),
])
async def test_unknown_or_invalid_is_deferred_with_bounded_retry(audit, monkeypatch, reply):
    now = 100
    monkeypatch.setattr(public_review, "time", SimpleNamespace(monotonic=lambda: now))
    audit.vision.generate = AsyncMock(side_effect=[reply] * 3)
    for delay in (2, 4, 8):
        assert await audit.worker.step(audit.probe, "rev")
        assert not await audit.worker.step(audit.probe, "rev")
        now += delay
    assert not await audit.worker.step(audit.probe, "rev")
    assert audit.saved == [(0, "retry")] * 3


async def test_restart_resumes_at_first_unreviewed_crop(audit):
    audit.vision.generate = AsyncMock(side_effect=[_ALLOW, _Pause(), _ALLOW, _ALLOW])
    with pytest.raises(_Pause):
        await audit.worker.step(audit.probe, "rev")
    assert audit.saved == [(1, "pending")]
    restarted = public_review.PublicReviewWorker(audit.vision)
    assert await restarted.step(audit.probe, "rev")
    assert audit.saved == [(1, "pending"), (2, "pending"), (3, "allowed")]
    calls = audit.vision.generate.await_args_list
    assert calls[1].args[1].keywords == calls[2].args[1].keywords


@pytest.mark.parametrize("paused", [1, 2])
async def test_paused_tile_retains_sibling_without_skipping_a_gap(audit, paused):
    audit.vision.capacity.width = lambda purpose, channel: 2
    calls = []
    yielded = asyncio.Event()

    async def generate(_probe, operation, _cancelled):
        index = operation.location[-1]
        calls.append(index)
        if index == paused and calls.count(index) == 1:
            yielded.set()
            raise _Pause
        if index:
            await yielded.wait()
        return _ALLOW

    audit.vision.generate = generate
    async with asyncio.timeout(5):
        with pytest.raises(_Pause):
            await audit.worker.step(audit.probe, "rev")
        assert audit.saved == [(index, "pending") for index in range(1, paused + 1)]
        assert await audit.worker.step(audit.probe, "rev")
    assert calls == [0, 1, 2, paused]
    assert audit.saved[-1] == (3, "allowed")


async def test_new_generation_drops_out_of_order_tile_grant(audit):
    audit.vision.capacity.width = lambda purpose, channel: 2
    audit.vision.generate = AsyncMock(side_effect=[_ALLOW, _Pause(), _ALLOW, _ALLOW, _DENY])
    with pytest.raises(_Pause):
        await audit.worker.step(audit.probe, "rev")
    audit.queue.generation += 1
    assert await audit.worker.step(audit.probe, "rev")
    assert [call.args[1].location[-1] for call in audit.vision.generate.await_args_list] == [0, 1, 2, 1, 2]
    assert audit.saved == [(1, "pending"), (1, "denied")]


@pytest.mark.parametrize("resume,late,status", [(_ALLOW, _DENY, "allowed"), (_DENY, _ALLOW, "denied")])
async def test_real_queue_recovers_after_pause_and_rejects_late_writes(repo, resume, late, status, monkeypatch):
    item = _request(repo, data=_picture(width=1450))
    item.update(name="chart.png", related={})
    item["fragments"][0].update(location="图片 总览", visual=True, pending=[])
    _publish(repo, item)
    revision = repo.head().revision
    vision = _runtime()
    vision.repository = vision.scheduler.repository = repo
    vision.scheduler.knowledge_work = nullcontext
    vision.scheduler.intake = Intake(repo)
    vision.identities = dict(visual="model")
    vision.current = lambda *args: True
    vision.generate = AsyncMock(side_effect=[_ALLOW, _Pause(), _ALLOW, resume, late])
    probe = SimpleNamespace(ready=AsyncMock(return_value=True))
    old = public_review.PublicReviewWorker(vision)
    with pytest.raises(_Pause):
        await old.step(probe, revision)
    assert preview_store.stats(old.queue, "model")["pending"] == 1
    queue = vision.scheduler.intake = Intake(repo)
    target, = preview_store.targets(queue, revision, "model")
    assert target["cursor"] == 1 and target["failures"] == 0
    current = public_review.PublicReviewWorker(vision)
    assert await current.step(probe, revision)
    assert preview_store.stats(queue, "model")[status] == 1
    assert not preview_store.targets(queue, revision, "model")
    with pytest.raises(StaleRevision):
        await old.step(probe, revision)
    assert preview_store.stats(queue, "model")[status] == 1
    assert repo.head().revision == revision
    pending, = preview_store.targets(queue, revision, "different-model")
    assert pending["key"] != target["key"] and pending["cursor"] == 0
    monkeypatch.setattr(public_review, "POLICY", public_review._SINGLE + public_review._RULES)
    prior, = preview_store.targets(Intake(repo), revision, "model")
    assert prior["key"] != target["key"] and prior["cursor"] == 0


@pytest.mark.parametrize("change", ["revision", "worker", "model", "policy", "queue", "maintenance"])
async def test_invalidation_before_commit_cannot_grant_the_last_crop(audit, change):
    audit.target["cursor"] = 2

    async def generate(_probe, _request, cancelled):
        if change == "revision":
            audit.vision.repository.head().revision = "other"
        elif change == "worker":
            audit.vision.current = lambda *args: False
        elif change == "model":
            audit.vision.identities["visual"] = "new"
        elif change == "policy":
            audit.vision.preview_generation = "changed"
        elif change == "queue":
            audit.queue.generation += 1
            assert cancelled()
        else:
            audit.vision.writes.draining = True
        return _ALLOW

    audit.vision.generate = generate
    with pytest.raises(_Pause):
        await audit.worker.step(audit.probe, "rev")
    assert not audit.saved


async def test_old_official_seed_stays_dormant_until_opt_in(audit, monkeypatch):
    audit.target["official"] = True
    enabled = Mock(return_value=False)
    monkeypatch.setattr(official_understanding, "_enabled", enabled)
    assert not await audit.worker.step(audit.probe, "rev")
    audit.load.assert_not_called()
    enabled.return_value = True
    audit.worker.invalidate()
    audit.vision.generate = AsyncMock(return_value=_DENY)
    assert await audit.worker.step(audit.probe, "rev")
    assert audit.saved == [(0, "denied")]


async def test_finished_loop_rescans_same_revision_after_private_decision(audit, monkeypatch):
    runtime = audit.vision
    now = 0

    async def tick(_seconds):
        nonlocal now
        now += 61
        if now > 61:
            runtime._stop.set()

    monkeypatch.setattr(public_review, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(runtime_module, "asyncio", SimpleNamespace(sleep=tick))
    monkeypatch.setattr(knowledge_worker.KnowledgeWorker, "step", AsyncMock(return_value=False))
    other = SimpleNamespace(paths=[], batch=[], revision="rev", step=AsyncMock(return_value=False))
    monkeypatch.setattr(official_understanding, "OfficialWorker", lambda _: other)
    audit.store.targets.side_effect = [[], [audit.target]]
    runtime._step = AsyncMock(return_value=False)
    runtime.generate = AsyncMock(return_value=_DENY)
    async with asyncio.timeout(3):
        await runtime._loop(audit.probe)
    runtime._step.assert_awaited_once()
    assert audit.saved == [(0, "denied")]


async def test_paused_review_does_not_starve_official_queue(audit, monkeypatch):
    runtime = audit.vision
    turns = []

    async def official(_worker, _probe, *, interleave):
        turns.append(interleave)
        runtime._stop.set()
        return True

    monkeypatch.setattr(runtime_module, "asyncio", SimpleNamespace(sleep=AsyncMock()))
    monkeypatch.setattr(knowledge_worker.KnowledgeWorker, "step", AsyncMock(return_value=False))
    monkeypatch.setattr(official_understanding.OfficialWorker, "step", official)
    runtime.generate = AsyncMock(side_effect=_Pause)
    async with asyncio.timeout(3):
        await runtime._loop(audit.probe)
    assert turns == [False]
    runtime.generate.assert_awaited_once()
    assert not audit.saved


async def test_no_model_or_foreground_blocks_admission(audit):
    audit.vision.identities["visual"] = ""
    assert not await audit.worker.step(audit.probe, "rev")
    audit.vision.identities["visual"] = "model"
    audit.probe.ready.return_value = False
    with pytest.raises(_Pause):
        await audit.worker.step(audit.probe, "rev")
    audit.store.targets.assert_not_called()


async def test_calibration_never_includes_review_even_when_telemetry_fails(audit, monkeypatch, tmp_path):
    audit.vision.manager.config = SimpleNamespace(path=tmp_path / "test")
    monkeypatch.setattr(vision_capacity.cache, "testing", lambda _: tmp_path)
    monkeypatch.setattr(vision_capacity.resources, "profile", Mock(side_effect=ValueError))
    await audit.vision.capacity.start()
    assert audit.vision.capacity.status == "unsupported"
    assert not await audit.worker.step(audit.probe, "rev")
    audit.store.targets.assert_not_called()
    assert not list(tmp_path.iterdir())


async def test_review_uses_slot_acceptance_and_drain_without_retry(audit, server, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger="test-vision")
    vision = server.vision = audit.vision
    vision._resident = server.worker
    vision.level = "xhigh"

    @asynccontextmanager
    async def connection(_):
        async with httpx.AsyncClient(transport=httpx.MockTransport(server.respond), base_url="http://local") as client:
            yield client

    monkeypatch.setattr(vision_model, "connection", connection)
    server.streaming[3].set()
    task = asyncio.create_task(audit.worker.step(server, "rev"))
    try:
        await server.wait(lambda: server.status()["streaming"] and server.status()["requests"][0]["accepted"])
        progress = server.status()
        lane, = progress["requests"]
        assert lane["purpose"] == progress["purpose"] == "public_review" and lane["slot"] == 3
        server.idle = False
        with pytest.raises(_Pause):
            await asyncio.wait_for(task, 2)
        assert not audit.saved and not vision.writes.active
        assert server.status()["cancelled"] == 1 and not server.status()["unreleased"]
        assert "materials-vision released " in caplog.text
        assert f"purpose=public_review wave={progress['wave']} request={lane['request']} slot=3" in caplog.text
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
