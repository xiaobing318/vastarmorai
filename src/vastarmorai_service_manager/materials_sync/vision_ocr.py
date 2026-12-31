"""Decode one raster at a time and commit a parallel OCR wave in original order."""

import asyncio
from hashlib import sha256

from . import reviews, vision_model as model


class _UnreadableOriginal(model.InvalidImage):
    """Local decoding failed before the model could see this image."""


def error_message(error: model.InvalidImage) -> str:
    """Do not expose the image data, model reply or raw decoder exception."""
    if isinstance(error, _UnreadableOriginal):
        return "原图未发送给模型。图片转录仅支持可解码的单帧图片，请检查格式、32 MiB 文件上限和 2400 万像素上限。"
    if isinstance(error, model.ContextOverflow):
        return str(error)
    return "未取得完整有效的模型转录，请核对原件和模型运行状态。"


def decode(item: dict) -> str:
    if sha256(item["data"]).hexdigest() != item["sha256"]:
        raise ValueError("原件摘要不一致")
    try:
        return model.raster(item["data"])
    except model.InvalidImage:
        raise _UnreadableOriginal from None


async def _raster(item: dict) -> str:
    # Cancelling an asyncio waiter cannot stop a running Qt decoder. Keep the
    # reservation until this single image has released its native resources.
    task = asyncio.create_task(asyncio.to_thread(decode, item))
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
    width = vision.capacity.width("ocr")
    if not width:
        raise _Pause
    items = reviews.next_images(repository, identity, min(20 - vision._batch, width))
    if not items:
        return False
    try:
        first = items[0]
        revision = first["revision"]
        vision._report("waiting", "准备核验图片", done=first["done"], total=first["total"])
        images = {}
        for index, item in enumerate(items):
            if not vision._allowed() or not vision.current("ocr") or not vision.capacity.width("ocr"):
                raise _Pause
            try:
                images[index] = await _raster(item)
            except model.InvalidImage:
                continue
        # A foreground arrival during the last decode must not consume the cursor.
        if not vision.capacity.width("ocr"):
            raise _Pause
        positions = [items[index]["id"] for index in images]
        replies = await vision.dispatch.ocr(probe, revision, list(images.values()), positions=positions) if images else []
        results = dict(zip(images, replies, strict=True))
        for index, item in enumerate(items):
            result = results.get(index)
            if index not in results:
                text, error = "", error_message(_UnreadableOriginal())
            elif isinstance(result, model.InvalidImage):
                text, error = "", error_message(result)
            elif isinstance(result, BaseException):
                # Completed later entries must never pass an interrupted predecessor.
                raise result
            elif isinstance(result, str):
                text, error = result, ""
            else:
                raise ValueError("图片转录结果无效")
            if (vision._block_reason(ongoing_wave=True) or not vision.current("ocr")
                    or repository.vision_model != identity or repository.head().revision != revision):
                raise _Pause
            reviews.submit_image(repository, item, identity, text, error=error)
            vision._batch += 1
            vision._report("waiting", "等待下一张图片", done=item["done"] + 1)
        return True
    finally:
        reviews.release_images(repository, items)
