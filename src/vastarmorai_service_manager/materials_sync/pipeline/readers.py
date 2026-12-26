"""Keep each decoder on its owning thread and expose only the channels actually supplied."""

import asyncio
from concurrent.futures import CancelledError
from contextvars import copy_context
from functools import partial


async def cpu(pool, operation, *args, **kwargs):
    if pool is None:
        return operation(*args, **kwargs)
    future = asyncio.get_running_loop().run_in_executor(pool, copy_context().run, partial(operation, *args, **kwargs))
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        # Closing a live Qt iterator must wait for its last next() on this thread.
        await asyncio.gather(future, return_exceptions=True)
        if not asyncio.current_task().cancelling():
            raise CancelledError from None
        raise


def channels(views, visual):
    """The paired chart crop shares its overview's dispatch and has no text-only cost."""
    if visual or not views[0].get("image"):
        return views
    return [{**views[0], "image": None}]


def pixels(view):
    return {**view, "text": "", "records": []}
