"""Keep presentation evidence scoped to one tool invocation, outside the model result."""

from contextlib import contextmanager
from contextvars import ContextVar
import re
from typing import Iterator


# Keep a small reserve so an unreviewed top hit cannot hide the next approved picture.
CANDIDATE_LIMIT = 48


class Candidates(list[dict]):
    def __init__(self):
        super().__init__()
        # This mapping belongs to one answer. It must never enter the proof or its persistent identity.
        self.rows: dict[tuple[str, int], int] = {}


def frame_label(label: str) -> str:
    """Keep separate GIF frames and Office illustrations, grouping only crops of one view."""
    return re.sub(r" 局部 [0-9]+,[0-9]+,[0-9]+,[0-9]+\Z", " 总览", label)


def bind(owner: str, index: int, row: int) -> None:
    state = _current.get()
    if state:
        state[0].rows.setdefault((owner, index), row)


_current: ContextVar[tuple[Candidates, dict] | None] = ContextVar("preview_candidates", default=None)


@contextmanager
def capture() -> Iterator[Candidates]:
    items = Candidates()
    token = _current.set((items, {}))
    try:
        yield items
    finally:
        _current.reset(token)


def enabled() -> bool:
    return _current.get() is not None


def add(candidate: dict) -> None:
    state = _current.get()
    if not state or len(state[0]) >= CANDIDATE_LIMIT or candidate in state[0]:
        return
    if candidate.get("kind") == "image":
        # The supervisor also resolves a matching picture's blind observations
        # when a returned fact already owns this position.
        if any(c.get("kind") == "image" and c["owner"] == candidate["owner"]
               and c["index"] == candidate["index"] for c in state[0]):
            return
    state[0].append(candidate)


def scores() -> dict:
    state = _current.get()
    return state[1] if state is not None else {}
