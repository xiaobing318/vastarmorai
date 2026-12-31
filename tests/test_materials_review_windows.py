"""OCR windows use the original queue order and never persist an in-flight reservation."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tests.fixtures.website_review import MODEL, PNG, _run, site, gallery
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import reviews, reviews_cache as cache, vision_model, vision_ocr
from vastarmorai_service_manager.materials_sync.vision import _Pause


def _progress(repo):
    with database.reader(repo.path) as db:
        stats = reviews.stats(db)
        return stats["done"], stats["queued"]


def test_windows_keep_prefix_order_and_share_the_old_cache(gallery):
    repo, pages, urls = gallery
    assert not reviews.next_images(repo, "", 2)
    assert not reviews.next_images(repo, MODEL, 0)
    first = reviews.next_image(repo, MODEL)
    reviews.submit_image(repo, first, MODEL, "首图")
    reviews.flush(repo)
    with cache.reading(repo.path) as (db, head):
        path = cache.local(db, head).path
        cache._profiles.pop(path)
    before = json.loads(path.read_text())
    assert before["images"] == {first["id"]: {"text": "首图", "error": ""}}

    items = reviews.next_images(repo, MODEL, 2)
    assert [item["url"] for item in items] == urls[1:3]
    assert len({item["id"] for item in items}) == 2
    assert all(item["data"] == pages[item["url"]] == PNG for item in items)
    assert [item["done"] for item in items] == [1, 2]
    assert _progress(repo) == (1, 3) and not reviews.next_image(repo, MODEL)
    a, b = items
    for wrong in (b, {**b, "id": a["id"]}, {**a, "data": pages[urls[-1]]}):
        reviews.submit_image(repo, wrong, MODEL, "串件")
    assert _progress(repo) == (1, 3)
    reviews.submit_image(repo, a, MODEL, "第二张")
    reviews.submit_image(repo, a, MODEL, "重复提交")
    assert _progress(repo) == (2, 2)
    assert not reviews.next_images(repo, MODEL, 2)
    reviews.submit_image(repo, b, MODEL, "", error="原件模糊")
    reviews.release_images(repo, items)
    final, = reviews.next_images(repo, MODEL, 20)
    assert final["done"] == 3 and final["total"] == 4
    reviews.submit_image(repo, final, MODEL, "第四张")
    assert not reviews.next_images(repo, MODEL, 20)
    after = json.loads(path.read_text())
    assert after.keys() == before.keys()
    assert [after["images"][item["id"]]["text"] for item in (first, a, b, final)] == ["首图", "第二张", "", "第四张"]
    assert after["images"][b["id"]]["error"] == "原件模糊"


def test_release_retries_only_unfinished_items_and_ignores_late_results(gallery):
    repo, _, urls = gallery
    initial = reviews.next_images(repo, MODEL, 3)
    reviews.submit_image(repo, initial[0], MODEL, "已完成")
    reviews.release_images(repo, initial)
    reviews.submit_image(repo, initial[1], MODEL, "取消后到达")
    retry = reviews.next_images(repo, MODEL, 3)
    assert retry[0]["id"] == initial[1]["id"]
    assert [item["url"] for item in retry] == urls[1:]
    reviews.release_images(repo, initial)
    reviews.submit_image(repo, initial[1], MODEL, "过期")
    assert not reviews.next_images(repo, MODEL, 3)
    assert _progress(repo) == (1, 3)
    reviews.submit_image(repo, retry[0], MODEL, "恢复")
    reviews.release_images(repo, retry)
    assert [row["text"] for row in reviews.listing(repo)["items"]] == ["已完成", "恢复"]
    assert reviews.next_image(repo, MODEL)["url"] == urls[2]


def test_version_and_model_switch_replace_claims(gallery):
    repo, pages, urls = gallery
    original = reviews.next_images(repo, MODEL, 4)
    pages[urls[0]] += b"changed"
    assert _run(repo)["candidate"]
    changed = reviews.next_images(repo, MODEL, 4)
    reviews.submit_image(repo, original[0], MODEL, "旧版本")
    assert original[0]["sha256"] != changed[0]["sha256"]
    repo.vision_model = "replacement"
    other = reviews.next_images(repo, repo.vision_model, 4)
    reviews.submit_image(repo, changed[0], repo.vision_model, "旧模型")
    reviews.release_images(repo, changed)
    reviews.release_images(repo, original)
    assert not reviews.next_images(repo, repo.vision_model, 4)
    assert not reviews.listing(repo)["items"]
    reviews.submit_image(repo, other[0], repo.vision_model, "当前版本")
    reviews.release_images(repo, other)
    row, = reviews.listing(repo)["items"]
    assert row["text"] == "当前版本" and row["sha256"] == other[0]["sha256"]


def test_read_failure_returns_reservation_and_budget_stops_before_loading(gallery, monkeypatch):
    repo, _, urls = gallery
    original = cache.original
    loaded = []

    def read(db, digest):
        loaded.append(digest)
        if len(loaded) == 2:
            raise OSError("读取失败")
        return original(db, digest)

    monkeypatch.setattr(cache, "original", read)
    with pytest.raises(OSError, match="读取失败"):
        reviews.next_images(repo, MODEL, 4)
    assert _progress(repo) == (0, 4)
    monkeypatch.setattr(cache, "MAX_ORIGINAL_BYTES", 2 * len(PNG))
    items = reviews.next_images(repo, MODEL, 4)
    assert [item["url"] for item in items] == urls[:2] and len(loaded) == 4
    reviews.release_images(repo, items)


def test_corrupt_original_does_not_block_or_skip_the_valid_prefix(gallery, monkeypatch):
    repo, pages, urls = gallery
    original = cache.original

    def read(db, digest):
        if digest == cache.fingerprint(pages[urls[-1]]):
            raise ValueError("原件摘要不符")
        return original(db, digest)

    monkeypatch.setattr(cache, "original", read)
    items = reviews.next_images(repo, MODEL, 4)
    assert [item["url"] for item in items] == urls[:-1]
    for item in items:
        reviews.submit_image(repo, item, MODEL, "已完成")
    reviews.release_images(repo, items)
    with pytest.raises(ValueError, match="原件摘要不符"):
        reviews.next_images(repo, MODEL, 4)
    assert _progress(repo) == (3, 1)
    monkeypatch.setattr(cache, "original", original)
    assert reviews.next_image(repo, MODEL)["url"] == urls[-1]


def test_competing_readers_cannot_claim_an_in_flight_prefix(gallery, monkeypatch):
    repo, _, _ = gallery
    original = cache.original
    started, resume = Event(), Event()

    def read(db, digest):
        started.set()
        assert resume.wait(5)
        return original(db, digest)

    monkeypatch.setattr(cache, "original", read)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(reviews.next_images, repo, MODEL, 2)
        try:
            assert started.wait(5)
            assert _progress(repo) == (0, 4)
            assert not reviews.next_images(repo, MODEL, 2)
        finally:
            resume.set()
        items = future.result(5)
    assert len(items) == 2
    reviews.release_images(repo, items)


@pytest.fixture
def worker(gallery):
    repo, _, _ = gallery
    return SimpleNamespace(repository=repo, capacity=SimpleNamespace(width=lambda stage: 4 if stage == "ocr" else 1),
                           _batch=0, _allowed=lambda: True, _report=Mock(),
                           _block_reason=Mock(return_value=""), current=lambda stage: stage == "ocr",
                           dispatch=SimpleNamespace(ocr=AsyncMock()))


@pytest.mark.parametrize("initial", [0, 4])
async def test_zero_width_before_or_after_decode_keeps_the_original_queue(worker, gallery, monkeypatch, initial):
    repo, _, urls = gallery
    remaining = initial
    worker.capacity.width = lambda _: remaining

    def decode(data):
        nonlocal remaining
        remaining -= 1
        return "image"

    monkeypatch.setattr(vision_model, "raster", decode)
    with pytest.raises(_Pause):
        await vision_ocr.batch(worker, None)
    assert remaining == 0 and worker._batch == 0 and _progress(repo) == (0, 4)
    worker.dispatch.ocr.assert_not_awaited()
    assert reviews.next_image(repo, MODEL)["url"] == urls[0]


async def test_wave_maps_decode_and_transcription_errors_back_to_their_inputs(worker, gallery, monkeypatch):
    repo, _, urls = gallery
    thread = get_ident()
    decoded = []

    def raster(data):
        assert get_ident() != thread
        decoded.append(data)
        if len(decoded) == 2:
            raise vision_model.InvalidImage
        return f"image-{len(decoded)}"

    monkeypatch.setattr(vision_model, "raster", raster)
    worker.dispatch.ocr.return_value = ["首图", vision_model.InvalidImage(), "末图"]
    probe = object()
    expected = reviews.next_images(repo, MODEL, 4)
    reviews.release_images(repo, expected)
    assert await vision_ocr.batch(worker, probe)
    assert not await vision_ocr.batch(worker, probe)
    worker.dispatch.ocr.assert_awaited_once_with(probe, repo.head().revision, ["image-1", "image-3", "image-4"],
                                                 positions=[expected[i]["id"] for i in (0, 2, 3)])
    assert decoded == [PNG, PNG, PNG, PNG + b"new"]
    assert worker._batch == 4 and _progress(repo) == (4, 0)
    assert [call.kwargs["done"] for call in worker._report.call_args_list] == list(range(5))
    rows = reviews.listing(repo)["items"]
    assert [row["url"] for row in rows] == urls
    assert [row["text"] for row in rows] == ["首图", "", "", "末图"]
    assert rows[1]["error"] and rows[2]["error"]


async def test_invalid_only_wave_stops_at_the_review_boundary(worker, monkeypatch):
    monkeypatch.setattr(vision_model, "raster", Mock(side_effect=vision_model.InvalidImage))
    worker._batch = 18
    assert await vision_ocr.batch(worker, None)
    assert worker._batch == 20 and _progress(worker.repository) == (2, 2)
    assert not await vision_ocr.batch(worker, None)
    worker.dispatch.ocr.assert_not_called()


async def test_paused_wave_keeps_only_the_completed_prefix(worker, gallery, monkeypatch):
    repo, _, urls = gallery
    monkeypatch.setattr(vision_model, "raster", lambda data: "image")
    worker.capacity.width = lambda _: 3
    worker.dispatch.ocr.return_value = ["完成", _Pause(), "不能越过中断项"]
    with pytest.raises(_Pause):
        await vision_ocr.batch(worker, None)
    assert worker._batch == 1 and _progress(repo) == (1, 3)
    assert reviews.next_image(repo, MODEL)["url"] == urls[1]
    worker.dispatch.ocr.return_value = ["恢复", "重新识别", "完成"]
    assert await vision_ocr.batch(worker, None)
    assert [row["text"] for row in reviews.listing(repo)["items"]] == ["完成", "恢复", "重新识别", "完成"]


async def test_zero_quota_after_submission_still_saves_sent_ocr_prefix(worker, gallery, monkeypatch):
    repo, _, urls = gallery
    monkeypatch.setattr(vision_model, "raster", lambda data: "image")

    async def finish_sent(*args, **kwargs):
        worker.capacity.width = lambda _: 0
        return ["第一张", "第二张", _Pause(), _Pause()]

    worker.dispatch.ocr.side_effect = finish_sent
    with pytest.raises(_Pause):
        await vision_ocr.batch(worker, None)
    assert worker._batch == 2 and _progress(repo) == (2, 2)
    assert [row["text"] for row in reviews.listing(repo)["items"]] == ["第一张", "第二张"]
    assert reviews.next_image(repo, MODEL)["url"] == urls[2]


async def test_wave_rechecks_publication_before_saving_each_transcription(worker, gallery, monkeypatch):
    repo, _, urls = gallery
    monkeypatch.setattr(vision_model, "raster", lambda data: "image")
    worker.dispatch.ocr.return_value = ["完成", "过期", "过期", "过期"]
    worker._block_reason.side_effect = ["", "publication"]
    with pytest.raises(_Pause):
        await vision_ocr.batch(worker, None)
    assert worker._block_reason.call_count == 2
    assert all(call.kwargs == {"ongoing_wave": True} for call in worker._block_reason.call_args_list)
    assert worker._batch == 1 and _progress(repo) == (1, 3)
    assert [row["text"] for row in reviews.listing(repo)["items"]] == ["完成"]
    assert reviews.next_image(repo, MODEL)["url"] == urls[1]


async def test_changed_ocr_effort_discards_results_before_saving(worker, monkeypatch):
    monkeypatch.setattr(vision_model, "raster", lambda data: "image")

    async def changed(*args, **kwargs):
        worker.current = lambda stage: stage != "ocr"
        return ["过期"] * 4

    worker.dispatch.ocr.side_effect = changed
    with pytest.raises(_Pause):
        await vision_ocr.batch(worker, None)
    assert _progress(worker.repository) == (0, 4)
    assert not reviews.listing(worker.repository)["items"]


@pytest.mark.parametrize("failure", ["digest", "response-count", "disconnect", "stale"])
async def test_failed_wave_returns_all_unsubmitted_images(worker, gallery, monkeypatch, failure):
    repo, _, urls = gallery
    monkeypatch.setattr(vision_model, "raster", lambda data: "image")
    expected = ValueError
    if failure == "digest":
        acquire = reviews.next_images

        def changed(*args):
            items = acquire(*args)
            items[0]["data"] += b"changed"
            return items

        monkeypatch.setattr(reviews, "next_images", changed)
    elif failure == "response-count":
        worker.dispatch.ocr.return_value = ["缺少其他条目"]
    elif failure == "disconnect":
        worker.dispatch.ocr.side_effect = ConnectionError
        expected = ConnectionError
    else:
        async def replaced(*args, **kwargs):
            repo.vision_model = "replacement"
            return ["过期"] * 4

        worker.dispatch.ocr.side_effect = replaced
        expected = _Pause
    with pytest.raises(expected):
        await vision_ocr.batch(worker, None)
    repo.vision_model = MODEL
    assert worker._batch == 0 and _progress(repo) == (0, 4)
    assert reviews.next_image(repo, MODEL)["url"] == urls[0]


async def test_cancel_waits_for_the_single_active_decoder_before_releasing(worker, monkeypatch):
    started, resume = Event(), Event()

    def decode(data):
        started.set()
        assert resume.wait(5)
        return "image"

    monkeypatch.setattr(vision_model, "raster", decode)
    task = asyncio.create_task(vision_ocr.batch(worker, None))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done() and not reviews.next_images(worker.repository, MODEL, 2)
    finally:
        resume.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert reviews.next_image(worker.repository, MODEL)
    worker.dispatch.ocr.assert_not_called()
