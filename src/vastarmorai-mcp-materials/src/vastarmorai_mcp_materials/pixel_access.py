"""Ephemeral frame grants from the authenticated supervisor, never from a vector cache."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import re
import time

import anyio
import httpx

from . import knowledge_verify
from .fragment_scope import frame_key, serving_copy

_PATH = "/vastarmorai/internal/knowledge/previews/pixels"
_LIMIT = 32_768


def _digest(value) -> str:
    return sha256(knowledge_verify.encode(value)).hexdigest()


def source(owner, item, index) -> str:
    """The owner, original, member and physical frame must all match the active projection."""
    if "frameSet" in item:
        item = serving_copy(item)
    part = item["fragments"][index]
    if "binding" in item:
        original = ["official", item["binding"]]
    else:
        assets = [[a["name"], a["digest"]] for a in item.get("relatedDigests", ())]
        original = ["knowledge", item.get("id"), item.get("dataset"), item["name"], item["digest"], assets]
        if "frameSeal" in item:
            original.append(item["frameSeal"])
    return _digest([owner, original, index, frame_key(part), part["location"], part.get("pixelDigest")])


@dataclass(frozen=True, slots=True)
class Permits:
    revision: str = ""
    generation: str = ""
    frames: frozenset[str] = frozenset()

    def key(self, revision, owner, item, index) -> str:
        if self.revision != revision or not self.generation or not self.frames:
            return ""
        identity = source(owner, item, index)
        return _digest([self.generation, identity]) if identity in self.frames else ""

    def scope(self):
        return _digest([self.generation, sorted(self.frames)])

    def covers(self, prior: Permits) -> bool:
        """Allow an unrelated pending frame to gain approval during a request."""
        return (self.revision == prior.revision and self.generation == prior.generation
                and self.frames.issuperset(prior.frames))

    def packet(self):
        if len(self.frames) > _LIMIT:
            raise ValueError("画面许可数量超限")
        return dict(revision=self.revision, generation=self.generation, frames=sorted(self.frames))


NONE = Permits()


async def _fetch(revision, deadline):
    payload = knowledge_verify.encode({"revision": revision})
    code, mime, raw = await knowledge_verify.post(_PATH, payload, deadline, _LIMIT * 68 + 1024)
    if code != 200 or mime != "application/json":
        return NONE
    data = json.loads(raw)
    if (not isinstance(data, dict) or data.keys() != {"revision", "generation", "frames"}
            or data["revision"] != revision or not isinstance(data["frames"], list)
            or not 0 < len(data["frames"]) <= _LIMIT
            or not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)
                       for v in (data["generation"], *data["frames"]))):
        return NONE
    return Permits(revision, data["generation"], frozenset(data["frames"]))


def fetch(revision: str, deadline: float) -> Permits:
    if not knowledge_verify.configured() or time.monotonic() >= deadline:
        return NONE
    try:
        return anyio.from_thread.run(_fetch, revision, min(deadline, time.monotonic() + 0.15))
    except (OSError, RuntimeError, ValueError, TypeError, httpx.HTTPError, RecursionError):
        return NONE
