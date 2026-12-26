"""Decode one raster at a time and commit a parallel OCR wave in original order."""

import asyncio
from hashlib import sha256

from . import reviews, vision_model as model


def _decode(item: dict) -> str:
    if sha256(item["data"]).hexdigest() != item["sha256"]:
        raise ValueError("原件摘要不一致")
    return model.raster(item["data"])


async def _raster(item: dict) -> str:
    # Cancelling an asyncio waiter cannot stop a running Qt decoder. Keep the
    # reservation until this single image has released its native resources.
    task = asyncio.create_task(asyncio.to_thread(_decode, item))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


async def batch(vision, probe) -> bool:
    """Run inside the caller's existing vision reservation."""
    from .vision import _Pause

    repository = vision.repository
    identity = repository.vision_model
    items = reviews.next_images(repository, identity, min(20 - vision._batch, vision.capacity.width("ocr")))
    if not items:
        return False
    try:
        first = items[0]
        revision = first["revision"]
        vision._report("waiting", "准备核验图片", done=first["done"], total=first["total"])
        images = {}
        for index, item in enumerate(items):
            if not vision._allowed() or not vision.current("ocr"):
                raise _Pause
            try:
                images[index] = await _raster(item)
            except model.InvalidImage:
                continue
        positions = [items[index]["id"] for index in images]
        replies = await vision.dispatch.ocr(probe, revision, list(images.values()), positions=positions) if images else []
        results = dict(zip(images, replies, strict=True))
        for index, item in enumerate(items):
            result = results.get(index)
            if isinstance(result, model.ContextOverflow):
                text, error = "", str(result)
            elif index not in results or isinstance(result, model.InvalidImage):
                text, error = "", "图片格式、尺寸或转录内容不符合自动核验要求，请查看原件"
            elif isinstance(result, BaseException):
                # Completed later entries must never pass an interrupted predecessor.
                raise result
            elif isinstance(result, str):
                text, error = result, ""
            else:
                raise ValueError("图片转录结果无效")
            if (not vision._allowed() or not vision.current("ocr") or repository.vision_model != identity
                    or repository.head().revision != revision):
                raise _Pause
            reviews.submit_image(repository, item, identity, text, error=error)
            vision._batch += 1
            vision._report("waiting", "等待下一张图片", done=item["done"] + 1)
        return True
    finally:
        reviews.release_images(repository, items)
