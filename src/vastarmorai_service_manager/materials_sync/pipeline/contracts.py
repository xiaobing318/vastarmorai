"""Bind one physical position to the exact channels and model request in use."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from hashlib import sha256

from ..schema import encode
from .worksheet import source_location


@dataclass(frozen=True, slots=True)
class Position:
    source: str
    origin: str
    number: int
    member: str = ""

    def fingerprint(self, views):
        channels = []
        for view in views:
            pixels = sha256(view["image"]).hexdigest() if view.get("image") else ""
            channels.append([view["location"], view["text"], pixels, view.get("records", []),
                             view.get("tableHeader"), view.get("continuedBefore"), view.get("continuedAfter")])
            if (label := source_location(view)) != view["location"]:
                channels[-1].append({"sourceLocation": label})
            if view.get("tableOmissions"):
                channels[-1].append(view["tableOmissions"])
            if view.get("productCells"):
                channels[-1].append({"productCells": view["productCells"]})
            if view.get("markdownRows"):
                channels[-1].append({"markdownRows": view["markdownRows"]})
            if view.get("markdownSplit"):
                channels[-1].append({"markdownSplit": view["markdownSplit"]})
        return sha256(encode([self.source, self.origin, self.number, self.member, channels]).encode()).hexdigest()


def request(purpose, function, *, reason="", **kwargs):
    operation = partial(function, **kwargs)
    operation.purpose = purpose
    if reason:
        operation.reason = reason
    return operation


def configure(generate, vision):
    """Use the capabilities of the same resident worker for admission and dispatch."""
    generate.effort = vision.effort
    generate.execution_for = vision.execution_for
    generate.context = vision.context
    generate.review_log = getattr(getattr(vision, "scheduler", None), "log", None)


def effort(generate, purpose):
    return generate.effort(purpose) if hasattr(generate, "effort") else ""
