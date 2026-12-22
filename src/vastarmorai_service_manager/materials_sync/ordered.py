"""Ordered results shared by website and linked-image workers."""

from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager

import anyio


@asynccontextmanager
async def _tasks():
    """单个任务失败时保留原异常类型，交给上层处理取消、预算和发布错误。"""
    try:
        async with anyio.create_task_group() as group:
            yield group
    except ExceptionGroup as exc:
        if len(exc.exceptions) == 1:
            raise exc.exceptions[0] from None
        raise


class _Pending[T]:
    def __init__(self, url: str):
        self.url = url
        self.ready = anyio.Event()

    async def run(self, prepare: Callable[[str], Awaitable[T]]) -> None:
        # 失败与成功的响应都按发现顺序处理。
        try:
            self.value = await prepare(self.url)
        except Exception as exc:
            self.value = exc
        self.ready.set()

    def result(self) -> T:
        try:
            if isinstance(self.value, Exception):
                raise self.value
            return self.value
        finally:
            del self.value
