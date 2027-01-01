"""Exercise the real vision dispatcher and OCR admission with in-memory model responses."""

import asyncio
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.fixtures.website_review import site, gallery
from tests.fixtures.vision import dispatch
from vastarmorai_service_manager.materials_sync import reviews, vision_model as model, vision_wave as wave
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary
from vastarmorai_service_manager.materials_sync.vision import _Pause, _Unreleased
from vastarmorai_service_manager.materials_sync.vision_dispatch import producer_tasks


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


async def test_nested_readers_close_partial_waves_when_every_producer_is_waiting_or_done(dispatch, caplog):
    caplog.set_level("DEBUG", logger="test-vision")
    runtime = dispatch.vision
    preparing = asyncio.Event()
    wait = runtime.dispatch.arrived.wait

    async def waiting():
        preparing.set()
        return await wait()

    runtime.dispatch.arrived.wait = waiting

    async def page(index):
        request = partial(model.deep_complete, prompt="page", image=None)
        request.purpose = "verify" if index else "understand"
        request.tag = index
        return await runtime.generate(dispatch.probe, request, lambda: False)

    async def document():
        return await asyncio.gather(*producer_tasks(page(i) for i in range(2)))

    async def local():
        # A document may finish from its checkpoint and never submit a request.
        await preparing.wait()

    async with asyncio.timeout(3):
        results = await asyncio.gather(*producer_tasks([document(), local()]))
    assert results == [["result-0", "result-1"], None]
    assert dispatch.waves == [[0], [1]]
    selections = [line for line in caplog.messages if line.startswith("materials-vision selection ")]
    assert len(selections) == 2 and all("reason=ready" in line for line in selections)
    assert "candidates=2 compatible=1 preparedWidth=4 selected=1" in selections[0]
    assert "candidates=1 compatible=1 preparedWidth=4 selected=1" in selections[1]
    status = runtime.snapshot()["visionProgress"]
    assert (status["candidates"], status["compatible"], status["preparedWidth"]) == (1, 1, 4)


async def test_slot_count_changed_since_prepare_rejects_dispatch(dispatch):
    dispatch.vision._verified_parallel = len(dispatch.rows) - 1
    answers = await asyncio.gather(*_start(dispatch, 1, 2, 3, 4), return_exceptions=True)
    assert all(isinstance(answer, _Pause) for answer in answers)
    assert not dispatch.waves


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
    # The five-slot pool now reserves two foreground growth budgets of 8192.
    capacity.profile = SimpleNamespace(parallel=5, kv_unified=True, ctx_size=49152)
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


@pytest.mark.parametrize("change", ["generation", "additions", "revision", "worker", "device",
                                    "unreleased", "transport", "close"])
async def test_final_check_drops_results_before_delivery(dispatch, change, caplog):
    caplog.set_level("DEBUG", logger="test-vision")
    vision = dispatch.vision

    async def change_before_return(requests):
        for i, request in enumerate(requests):
            request.receipt.identity = (100, 110 + i, i)
        if change == "generation":
            vision.scheduler.intake.generation += 1
        elif change == "additions":
            vision.scheduler.intake.additions = 1
        elif change == "revision":
            vision.repository.head().revision = "replaced"
        elif change == "worker":
            model.resident.return_value = (10, 456, 3)
        elif change == "device":
            vision.capacity._invalidated = True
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
    assert "materials-vision delivered " not in caplog.text


async def test_each_result_passes_final_validation_before_delivery(dispatch, caplog):
    caplog.set_level("DEBUG", logger="test-vision")

    async def identify(requests):
        for i, request in enumerate(requests):
            request.receipt.identity = (100, 110 + i, i)

    dispatch.during = identify
    assert len(await asyncio.gather(*_start(dispatch, 1, 2, 3, 4))) == 4
    for i in range(4):
        assert caplog.text.count(f"purpose=understand wave=100 request={110 + i} slot={i}") == 1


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
    vision.capacity.profile = SimpleNamespace(parallel=5, kv_unified=True, ctx_size=49152)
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
    vision.capacity.profile = SimpleNamespace(parallel=5, kv_unified=True, ctx_size=49152)
    dispatch.rows[0]["n_prompt_tokens"] = 28000
    monkeypatch.setattr(model, "raster", lambda data: "raster")
    with pytest.raises(_Pause):
        await vision._step(dispatch.probe)
    assert not dispatch.waves and not vision._batch
    assert reviews.next_image(repo, repo.vision_model)["url"] == urls[0]


@pytest.mark.parametrize("late", [True, False])
async def test_zero_allowance_never_submits_a_tail_or_charges_an_overflow(dispatch, late):
    capacity = dispatch.vision.capacity

    async def close(_):
        capacity.set_pressure(0, 6)
        return True

    if late:
        dispatch.probe.ready = close
    else:
        capacity.set_pressure(0, 6)
    with pytest.raises(_Pause):
        await _start(dispatch, 1)[0]
    with pytest.raises(_Pause):
        await dispatch.vision.dispatch.ocr(dispatch.probe, "rev", ["a"])
    assert not dispatch.waves


@pytest.mark.parametrize("before_reserve", [True, False])
async def test_native_queue_stops_new_wave_even_while_positive_budget_is_cached(dispatch, before_reserve):
    probe = dispatch.probe
    probe.native_queue = before_reserve
    probe.supports_shared = True
    probe.foreground_slots = set()
    probe.release_wave = AsyncMock()

    async def reserve(*args):
        probe.native_queue = True
        return [4, 3, 2, 1]

    probe.reserve_wave = AsyncMock(side_effect=reserve)
    answers = await asyncio.gather(*_start(dispatch, 1, 2, 3, 4), return_exceptions=True)
    assert all(isinstance(answer, _Pause) for answer in answers)
    assert not dispatch.waves
    assert probe.reserve_wave.await_count == probe.release_wave.await_count == int(not before_reserve)


async def test_native_queue_keeps_six_results_after_partial_slot_reuse(dispatch, monkeypatch):
    probe, capacity = dispatch.probe, dispatch.vision.capacity
    probe.native_queue = False
    probe.supports_shared = True
    probe.foreground_slots = set()
    probe.release_wave = AsyncMock()
    probe.reserve_wave = AsyncMock(return_value=[7, 4, 6, 3, 5, 2])
    dispatch.rows.update({i: {"is_processing": False, "n_ctx": 32768} for i in (5, 6, 7)})
    capacity.profile = SimpleNamespace(parallel=8, kv_unified=True, ctx_size=131072)
    capacity.limit = capacity.target = 6
    capacity.tiers.update({n: dict(capacity.tiers[2], tokens=8192) for n in range(2, 7)})

    async def run(vision, probe, client, worker, revision, requests, guard, *, lease):
        assert len(requests) == 6
        for i, row in dispatch.rows.items():
            row.update(is_processing=True, id_task=i + 1, n_prompt_tokens=200)
        probe.native_queue = True
        capacity.set_pressure(0, 8, 6)
        assert guard(dispatch.rows)
        lease.held.remove(4)
        dispatch.rows[4].update(id_task=800, n_prompt_tokens=31000)
        # The new foreground prompt fits. Applying the old background
        # generation budget to this reused slot would exceed its own context.
        assert guard(dispatch.rows)
        return [r.generate.tag for r in requests]

    monkeypatch.setattr(wave, "run", run)
    results = await asyncio.gather(*_start(dispatch, *([4] * 7)), return_exceptions=True)
    assert results[:6] == list(range(6)) and isinstance(results[6], _Pause)
    assert probe.reserve_wave.await_count == probe.release_wave.await_count == 1
    assert not probe.release_wave.await_args.kwargs["abandon"]


async def test_ocr_commits_admitted_results_after_foreground_fills_the_pool(dispatch, gallery, monkeypatch):
    repo, _, urls = gallery
    vision = dispatch.vision
    vision.repository = vision.scheduler.repository = repo
    monkeypatch.setattr(model, "raster", lambda data: "raster")

    async def queue_foreground(requests):
        dispatch.probe.native_queue = True
        vision.capacity.set_pressure(0, 8, 7)

    dispatch.during = queue_foreground
    assert await vision._step(dispatch.probe)
    assert vision.capacity.width() == 0 and vision._batch == 4
    saved = reviews.listing(repo)["items"]
    assert [row["url"] for row in saved if row["text"] == "result-raster"] == urls[:4]


async def test_partial_trim_keeps_withdrawn_tickets_for_next_wave(dispatch, monkeypatch):
    run = wave.run
    end = dispatch.vision.capacity.end
    settled = []

    def observe(success, **kwargs):
        settled.append((success, kwargs))
        end(success, **kwargs)

    monkeypatch.setattr(dispatch.vision.capacity, "end", observe)

    async def partial_trim(*args, **kwargs):
        values = await run(*args, **kwargs)
        if len(dispatch.waves) == 1:
            values[2:] = [wave.Deferred(), wave.Deferred()]
            dispatch.vision.capacity.set_pressure(2, 2)
        return values

    monkeypatch.setattr(wave, "run", partial_trim)
    assert await asyncio.gather(*_start(dispatch, 1, 2, 3, 4)) == [f"result-{i}" for i in range(4)]
    assert dispatch.waves == [[0, 1, 2, 3], [2, 3]]
    assert settled == [(False, {"deferred": True}), (True, {})]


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
