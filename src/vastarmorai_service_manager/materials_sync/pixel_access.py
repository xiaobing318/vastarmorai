"""Shared authorization for foreground original checks, image embeddings and ranking."""

from __future__ import annotations

import sqlite3

from vastarmorai_mcp_materials import pixel_access as access
from vastarmorai_mcp_materials.fragment_scope import frame_key, unavailable_frames

from . import preview_store as store


def approved(intake, revision, model, generation):
    """Recheck private vetoes and approval in the same transaction as the policy."""
    from . import preview_raster, public_review

    if not generation or not model:
        return access.NONE
    view = store.view(intake, revision, model, read_only=True)
    if (view.unknown or view.rejected is None or view.policy.generation != generation
            or not view.policy.enabled(model)):
        return access.NONE
    frames, allowed, blocked = set(), {}, {}
    with store.reader(intake) as db:
        if not view.current(db):
            return access.NONE
        for (owner, index), frame in view.frames.items():
            if frame.key in view.blocked or (owner, index) in view.exclusions:
                continue
            item = (view.snapshot.official if frame.official else view.snapshot.knowledge)[owner]
            part = item["fragments"][index]
            if not part.get("visual"):
                continue
            if owner not in blocked:
                blocked[owner] = unavailable_frames(item)
            if frame_key(part) in blocked[owner]:
                continue
            if frame.key not in allowed:
                allowed[frame.key] = frame.allowed(db)
            if allowed[frame.key]:
                frames.add(access.source(owner, item, index))
    if not frames or store.view(intake, revision, model, read_only=True) is not view:
        return access.NONE
    head = intake.repository.head()
    if head.revision != revision or head.pending is not None or head.uuid != intake.uid:
        return access.NONE
    scope = store.fingerprint([intake.uid, model, generation, view.policy.barrier, public_review.POLICY,
                               preview_raster.EDGE, preview_raster._OVERLAP])
    return access.Permits(revision, scope, frozenset(frames))


def current(scheduler, revision):
    """An unavailable, changed or unverified resident never enables original pixels."""
    intake = getattr(scheduler, "intake", None)
    vision = getattr(scheduler, "vision", None)
    if not intake or not vision or not scheduler.available or vision.unreleased:
        return access.NONE
    model = getattr(vision, "identities", {}).get("visual")
    generation = getattr(vision, "preview_generation", None)
    worker = getattr(vision, "_resident", None)

    def same():
        return (scheduler.available and scheduler.intake is intake and scheduler.vision is vision
                and worker is not None and vision._resident == worker and not vision.unreleased
                and vision.identities.get("visual") == model and vision.current("public_review")
                and vision.preview_generation == generation == getattr(intake, "preview_generation", None))

    if not model or not generation or not same():
        return access.NONE
    try:
        result = approved(intake, revision, model, generation)
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, IndexError, RecursionError, sqlite3.Error):
        return access.NONE
    return result if same() else access.NONE
