"""Exercise the real vision dispatcher and OCR admission with in-memory model responses."""

import asyncio
from contextlib import asynccontextmanager
from functools import partial
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.test_materials_reviews import site
from tests.test_materials_review_windows import gallery
from tests.test_materials_vision import _runtime
from vastarmorai_service_manager.materials_sync import reviews, vision_model as model, vision_wave as wave
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary
from vastarmorai_service_manager.materials_sync.vision import _Pause, _Unreleased


@pytest.fixture
async def dispatch(monkeypatch):
    vision = _runtime()
    vision.scheduler.intake = SimpleNamespace(generation=1)
    vision._resident = (10, 123, 1.5)
    probe = SimpleNamespace(ready=AsyncMock(return_value=True))
    rows = {i: {"is_processing": False, "n_ctx": 32768} for i in range(5)}
    capacity = vision.capacity
    capacity.testing = True
    capacity.task = asyncio.get_running_loop().create_future()
    capacity.profile = SimpleNamespace(parallel=5, kv_unified=False)
    capacity.limit = capacity.target = 4
    capacity.latest = SimpleNamespace(sampled_ns=time.monotonic_ns(), cpu_free=12,
                                      vram_free=(8 << 30,), ram_free=32 << 30)
    capacity.tiers = {i: dict(vram=[0], foreground=[0], ram=0, cpu=1, tokens=1024) for i in (2, 3, 4)}
    state = SimpleNamespace(vision=vision, probe=probe, rows=rows, waves=[], during=None, on_close=None)

    @asynccontextmanager
    async def connection(sampler):
        assert sampler == vision.target
        yield object()
        if state.on_close:
            await state.on_close()

    async def run(runtime, active_probe, client, worker, revision, requests, guard):
        assert runtime is vision and active_probe is probe
        assert worker == runtime._resident and revision == runtime.repository.head().revision
        assert vision.writes.active == 1 and guard(rows)
        assert not vision.scheduler.embedding.vision_allowed(reserve=True, background=True)
        ids = [r.generate.tag if r.generate else r.image for r in requests]
        state.waves.append(ids)
        if state.during:
            await state.during(requests)
        return [f"result-{i}" for i in ids]

    monkeypatch.setattr(model, "connection", connection)
    monkeypatch.setattr(model, "slot_snapshot", AsyncMock(return_value=rows))
    monkeypatch.setattr(model, "alive", lambda worker: worker == vision._resident)
    monkeypatch.setattr(model, "resident", AsyncMock(return_value=vision._resident))
    monkeypatch.setattr(wave, "run", run)
    yield state
    capacity.task.cancel()
    if vision.dispatch.runner:
        await asyncio.wait_for(vision.dispatch.runner, 2)
    assert not vision.dispatch.queue and not capacity.measurement
    assert not vision.writes.active and vision.scheduler.embedding._vision_lease is None
    assert not vision.snapshot()["visionProgress"].get("waiting")


def _start(state, *lengths, offset=0, mixed=False):
    tasks = []
    for index, length in enumerate(lengths, offset):
        request = partial(model.deep_complete, prompt="x" * length, image=None)
        request.tag = index
        request.purpose = "verify" if mixed and index % 2 else "understand"
        tasks.append(asyncio.create_task(state.vision.generate(state.probe, request, lambda: False)))
    return tasks


async def test_four_mixed_inputs_keep_their_own_outputs(dispatch):
    tasks = _start(dispatch, 5, 6000, 30, 4200, mixed=True)
    assert await asyncio.gather(*tasks) == [f"result-{i}" for i in range(4)]
    assert dispatch.waves == [[0, 2], [1, 3]]


async def test_new_revision_waits_for_the_index_before_submitting_even_one_prefill(dispatch):
    vision = dispatch.vision
    index = vision.scheduler.embedding
    index._indexed("old")
    index._report("ready", 1, 1, "")
    with pytest.raises(_Pause), vision._reserve():
        await vision.dispatch.ocr(dispatch.probe, "rev", ["a", "b"])
    assert not dispatch.waves and not vision.unreleased and index._vision_lease is None
    assert all(isinstance(x, _Pause) for x in await asyncio.gather(*_start(dispatch, 100, 100),
                                                                   return_exceptions=True))
    assert not dispatch.waves and index.vision_allowed(reserve=True)
    index.release_vision()
    index._indexed("rev")
    with vision._reserve():
        assert await vision.dispatch.ocr(dispatch.probe, "rev", ["a", "b"]) == ["result-a", "result-b"]
    assert dispatch.waves == [["a", "b"]]
    index._report("unavailable", 0, 0, "")
    vision.repository.head().revision = "next"
    assert await asyncio.gather(*_start(dispatch, 50)) == ["result-0"]


async def test_running_wave_never_refills_and_oldest_waiter_anchors_the_next(dispatch):
    entered, finish = asyncio.Event(), asyncio.Event()

    async def wait(requests):
        entered.set()
        await finish.wait()

    dispatch.during = wait
    tasks = _start(dispatch, 8000, 5, 7990, 7980, 7950)
    try:
        await asyncio.wait_for(entered.wait(), 2)
        before = dispatch.vision.snapshot()["visionProgress"]["waiting"]
        tasks += _start(dispatch, 7900, 50, 500, offset=5)
        await asyncio.sleep(0)
        after = dispatch.vision.snapshot()["visionProgress"]["waiting"]
        assert dispatch.waves == [[0, 2, 3, 4]]
        assert all(not task.done() for task in tasks)
    finally:
        finish.set()
    assert await asyncio.gather(*tasks) == [f"result-{i}" for i in range(8)]
    assert dispatch.waves[1:] == [[1, 6, 7, 5]]
    assert (before, after) == (1, 4)


async def test_context_downgrade_keeps_remaining_requests_in_order(dispatch):
    capacity = dispatch.vision.capacity
    capacity.profile = SimpleNamespace(parallel=5, kv_unified=True, ctx_size=65536)
    for tier in capacity.tiers.values():
        tier["tokens"] = 8192
    dispatch.rows[0]["n_prompt_tokens"] = 15000

    async def reduce_width(requests):
        dispatch.vision.capacity.target = 1

    dispatch.during = reduce_width
    tasks = _start(dispatch, 5, 15, 8, 10)
    assert await asyncio.gather(*tasks) == [f"result-{i}" for i in range(4)]
    assert dispatch.waves == [[0], [1], [2], [3]]


async def test_cancellation_waits_for_the_wave_and_releases_one_lease(dispatch):
    entered, drained = asyncio.Event(), asyncio.Event()

    async def wait(requests):
        entered.set()
        await drained.wait()
        assert requests[0].cancelled()
        raise _Pause

    dispatch.during = wait
    tasks = _start(dispatch, 1, 2, 3, 4, 5)
    try:
        await asyncio.wait_for(entered.wait(), 2)
        tasks[0].cancel()
        await asyncio.sleep(0)
        assert not tasks[0].done() and dispatch.vision.writes.active == 1
    finally:
        drained.set()
    cancelled, *others = await asyncio.gather(*tasks, return_exceptions=True)
    assert isinstance(cancelled, asyncio.CancelledError)
    assert all(isinstance(result, _Pause) for result in others)
    assert dispatch.waves == [[0, 1, 2, 3]]


@pytest.mark.parametrize("change", ["generation", "additions", "revision", "worker", "unreleased", "transport", "close"])
async def test_final_check_drops_results_before_delivery(dispatch, change):
    vision = dispatch.vision

    async def change_before_return(requests):
        if change == "generation":
            vision.scheduler.intake.generation += 1
        elif change == "additions":
            vision.scheduler.intake.additions = 1
        elif change == "revision":
            vision.repository.head().revision = "replaced"
        elif change == "worker":
            model.resident.return_value = (10, 456, 3)
        elif change == "unreleased":
            vision.unreleased = True
        elif change == "transport":
            raise ConnectionError
        else:
            async def replace_on_close():
                await asyncio.sleep(0)
                vision.scheduler.intake.generation += 1

            dispatch.on_close = replace_on_close

    dispatch.during = change_before_return
    answers = await asyncio.gather(*_start(dispatch, 1, 2, 3, 4), return_exceptions=True)
    expected = _Unreleased if change == "unreleased" else _Pause
    assert all(isinstance(answer, expected) for answer in answers)
    assert len(dispatch.waves) == 1


@pytest.mark.parametrize("busy", ["slot", "foreground"])
async def test_unavailable_admission_never_starts_a_wave(dispatch, busy):
    if busy == "slot":
        dispatch.rows[1]["is_processing"] = True
    else:
        dispatch.probe.ready.return_value = False
    answers = await asyncio.gather(*_start(dispatch, 1, 2, 3, 4), return_exceptions=True)
    assert all(isinstance(answer, _Pause) for answer in answers)
    assert not dispatch.waves


@pytest.mark.parametrize("width", [1, 3])
@pytest.mark.parametrize("source_invalid", [True, False])
async def test_ocr_distinguishes_local_decode_from_incomplete_response(
    dispatch, gallery, monkeypatch, width, source_invalid,
):
    repo, _, urls = gallery
    vision = dispatch.vision
    vision.repository = vision.scheduler.repository = repo
    vision.capacity.target = width
    private = "do-not-copy-raw-input"

    def decode(_):
        if source_invalid:
            raise model.InvalidImage(private)
        return "raster"

    monkeypatch.setattr(model, "raster", decode)
    call = AsyncMock(return_value=[model.InvalidImage(private) for _ in range(width)])
    monkeypatch.setattr(vision.dispatch, "ocr", call)
    assert await vision._step(dispatch.probe)
    assert call.await_count == int(not source_invalid)
    failed = [row for row in reviews.listing(repo)["items"] if row.get("error")]
    assert [row["url"] for row in failed] == urls[:width]
    for row in failed:
        assert not row["text"] and row["status"] == "pending" and private not in row["error"]
        if source_invalid:
            assert "单帧" in row["error"] and "未发送" in row["error"]
        else:
            assert "模型" in row["error"] and "单帧" not in row["error"]


async def test_ocr_step_shares_the_outer_lease_and_stops_at_twenty(dispatch, gallery, monkeypatch):
    repo, _, urls = gallery
    vision = dispatch.vision
    vision.repository = vision.scheduler.repository = repo
    vision._batch = 16
    images = iter(("first", "second", "third", "fourth"))
    monkeypatch.setattr(model, "raster", lambda data: next(images))
    assert await vision._step(dispatch.probe)
    assert vision._batch == 0 and not await vision._step(dispatch.probe)
    assert dispatch.waves == [["first", "second", "third", "fourth"]]
    rows = reviews.listing(repo)["items"]
    assert [r["url"] for r in rows] == urls
    assert [r["text"] for r in rows] == [f"result-{image}" for image in dispatch.waves[0]]


@pytest.mark.parametrize("width", [1, 2, 3])
@pytest.mark.parametrize("cause", ["snapshot", "publication", "stop", "model"])
async def test_finished_ocr_saves_candidates_during_a_snapshot_only(dispatch, gallery, monkeypatch, width, cause):
    repo, _, urls = gallery
    vision = dispatch.vision
    vision.repository = vision.scheduler.repository = repo
    vision.capacity.target = width
    images = iter(f"image-{i}" for i in range(width))
    monkeypatch.setattr(model, "raster", lambda data: next(images))

    async def prepare_copy():
        with vision.writes.condition:
            vision.writes.materials_busy = True
            vision.writes.preparing_export = cause != "publication"
            if cause == "stop":
                vision.writes.draining = True
            elif cause == "model":
                repo.vision_model = "replaced"

    dispatch.on_close = prepare_copy
    if cause == "snapshot":
        assert await vision._step(dispatch.probe)
    else:
        with pytest.raises(_Pause):
            await vision._step(dispatch.probe)
    assert not vision._allowed() and not vision.unreleased
    assert dispatch.waves == [[f"image-{i}" for i in range(width)]]
    saved = width if cause == "snapshot" else 0
    assert vision._batch == saved
    rows = reviews.listing(repo)["items"]
    assert [row["url"] for row in rows if row["text"]] == urls[:saved]
    assert [row["text"] for row in rows if row["text"]] == [f"result-image-{i}" for i in range(saved)]
    assert all(row["status"] != "approved" for row in rows)


async def test_ocr_downgrade_requeues_the_unadmitted_tail(dispatch, gallery, monkeypatch):
    repo, _, urls = gallery
    vision = dispatch.vision
    vision.repository = vision.scheduler.repository = repo
    vision.capacity.profile = SimpleNamespace(parallel=5, kv_unified=True, ctx_size=65536)
    dispatch.rows[0]["n_prompt_tokens"] = 15500
    monkeypatch.setattr(model, "raster", lambda data: "raster")
    with pytest.raises(_Pause):
        await vision._step(dispatch.probe)
    assert dispatch.waves == [["raster"]] and vision._batch == 1
    assert reviews.next_image(repo, repo.vision_model)["url"] == urls[1]
    vision.capacity.target = 1
    vision._infer = AsyncMock(return_value="single")
    assert await vision._step(dispatch.probe)
    assert vision._infer.await_args.args[1]["url"] == urls[1]
    assert reviews.next_image(repo, repo.vision_model)["url"] == urls[2]


@pytest.mark.parametrize("shared", [False, True])
async def test_short_synthesis_fits_smaller_context_and_singletons_stay_local(dispatch, shared):
    from vastarmorai_service_manager.materials_sync import knowledge_understand

    vision = dispatch.vision
    vision.capacity.profile = SimpleNamespace(parallel=5, kv_unified=shared, ctx_size=98304)
    for row in dispatch.rows.values():
        row["n_ctx"] = 65536
    vision.capacity.target = 1

    async def synthesize(parts):
        request = partial(knowledge_understand.synthesize, fragments=parts)
        request.tag = len(parts)
        return await vision.generate(dispatch.probe, request, lambda: False)

    part = {"location": "第一页", "summary": "单卡覆盖范围"}
    assert await synthesize([]) == ""
    assert await synthesize([part]) == part["summary"]
    assert not dispatch.waves
    assert await synthesize([part, part]) == "result-2"
    assert dispatch.waves == [[2]]


async def test_cannot_fit_even_in_empty_pool_is_an_item_error(dispatch):
    for row in dispatch.rows.values():
        row["n_ctx"] = 14336
    dispatch.vision.capacity.target = 1
    with pytest.raises(ValueError, match="超过模型上下文容量"):
        await _start(dispatch, 16000)[0]
    assert not dispatch.waves


@pytest.mark.parametrize("width", [1, 3])
async def test_oversized_ocr_marks_only_one_original_at_a_time(dispatch, gallery, monkeypatch, width):
    repo, _, urls = gallery
    vision = dispatch.vision
    vision.repository = vision.scheduler.repository = repo
    vision.capacity.target = width
    for row in dispatch.rows.values():
        row["n_ctx"] = 8192
    monkeypatch.setattr(model, "raster", lambda data: "raster")
    for count in (1, 2):
        if width == 1:
            assert await vision._step(dispatch.probe)
        else:
            with pytest.raises(_Pause):
                await vision._step(dispatch.probe)
        assert vision._batch == count
        assert reviews.next_image(repo, repo.vision_model)["url"] == urls[count]
    assert not dispatch.waves
    rows = reviews.listing(repo)["items"]
    assert all("上下文容量" in row["error"] and not row["text"] for row in rows[:2])
    assert all(row["status"] != "approved" for row in rows[:2])


async def test_ocr_temporary_context_pressure_retains_unprocessed_input(dispatch, gallery, monkeypatch):
    repo, _, urls = gallery
    vision = dispatch.vision
    vision.repository = vision.scheduler.repository = repo
    vision.capacity.profile = SimpleNamespace(parallel=5, kv_unified=True, ctx_size=65536)
    dispatch.rows[0]["n_prompt_tokens"] = 28000
    monkeypatch.setattr(model, "raster", lambda data: "raster")
    with pytest.raises(_Pause):
        await vision._step(dispatch.probe)
    assert not dispatch.waves and not vision._batch
    assert reviews.next_image(repo, repo.vision_model)["url"] == urls[0]


@pytest.mark.parametrize("outcome", [EmptyMaterial, MissingSummary, model.InvalidImage])
async def test_only_confirmed_business_outcomes_allow_later_waves_to_continue(dispatch, monkeypatch, outcome):
    run = wave.run

    async def first_result(*args):
        results = await run(*args)
        if len(dispatch.waves) == 1:
            results[0] = outcome()
        return results

    monkeypatch.setattr(wave, "run", first_result)
    results = await asyncio.gather(*_start(dispatch, *([30] * 8)), return_exceptions=True)
    assert isinstance(results[0], outcome)
    assert results[1:4] == [f"result-{i}" for i in range(1, 4)]
    if outcome is model.InvalidImage:
        assert all(isinstance(v, _Pause) for v in results[4:])
        assert len(dispatch.waves) == 1
    else:
        assert results[4:] == [f"result-{i}" for i in range(4, 8)]
        assert len(dispatch.waves) == 2
