"""Immutable admission and wire identities for one background inference."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

from . import reasoning_policy
from .pipeline.worksheet import source_location


@dataclass(frozen=True, slots=True)
class Execution:
    purpose: str
    stage: str
    effort: str
    generation: int
    worker: tuple[int, int, float] | None
    model: str
    projection: str
    channel: str
    revision: str
    position: str
    input_digest: str
    execution: str
    calibration: str
    reason: str

    def batch(self):
        return (self.purpose, self.stage, self.effort, self.generation, self.worker, self.model, self.projection,
                self.channel, self.revision, self.execution, self.calibration)

    def matches(self, generate, image=""):
        return self.input_digest == _source(generate, image)[0]


def digest(*values) -> str:
    """Use ordered, length-prefixed channels without making a second copy of a full image batch."""
    result = sha256()
    for value in values:
        if isinstance(value, str):
            value = value.encode()
        result.update(len(value).to_bytes(8))
        result.update(value)
    return result.hexdigest()


def _source(generate, image):
    if image:
        return digest(image), True, []
    fields = getattr(generate, "keywords", {})
    views = [fields.get(name) or {} for name in ("fragment", "overview", "detail")]
    pictures = [fields.get("image")]
    metadata = [getattr(generate, key, None) for key in ("location", "purpose", "reason")]
    metadata.extend(fields.get(key) for key in ("json_object", "pixels_only"))
    texts = [fields.get("prompt", ""), fields.get("context", ""),
             json.dumps(metadata, ensure_ascii=False, sort_keys=True)]
    locations = []
    for view in views:
        if isinstance(view, bytes):
            pictures.append(view)
            continue
        pictures.append(view.get("image"))
        texts.extend((view.get("text", ""), source_location(view)))
        if "tableHeader" in view:
            texts.append(json.dumps(view["tableHeader"], ensure_ascii=False))
        if records := view.get("records"):
            texts.append(json.dumps(records, sort_keys=True, ensure_ascii=False))
        if location := view.get("location"):
            locations.append(location)
    if "fragments" in fields:
        from .knowledge_understand import synthesis_prompt

        texts.extend(synthesis_prompt(fields["fragments"]))
    return digest(*(text or "" for text in texts), *(picture or b"" for picture in pictures)), any(pictures), locations


def capture(vision, revision, generate, image="", *, position=None) -> Execution:
    from .knowledge_understand import synthesize

    purpose = getattr(generate, "purpose", "") or (
        "ocr" if generate is None else "synthesize" if getattr(generate, "func", None) is synthesize else "understand")
    stage = reasoning_policy.stage(purpose)
    source, visual, locations = _source(generate, image)
    location = position or getattr(generate, "location", None) or locations or source
    position = digest(json.dumps(location, ensure_ascii=False, sort_keys=True))
    channel = "transcription" if purpose == "ocr" else "visual" if visual else "text"
    with vision._lock:
        execution = vision.execution_for(purpose).get(channel, "")
        return Execution(
            purpose, stage, vision.effort(purpose), vision._stage_epoch[stage], vision._resident,
            vision._weights.get("model", ""), vision.identities.get("visual", ""), channel,
            revision, position, source, execution,
            vision.capacity.binding(purpose, channel=channel),
            getattr(generate, "reason", "") if purpose == "confirm" else "",
        )
