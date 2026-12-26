"""Transient stage decisions stored alongside each adapter's durable source and retry cursor."""

from contextvars import ContextVar

from vastarmorai_mcp_materials import evidence_projection as evidence

from ..vision import _Pause, _Unreleased
from .assessment import OUTCOMES
from .contracts import effort


# Each parallel page carries its own stage through the decoder's checkpoint transaction.
_stage = ContextVar("materials_stage", default="understand")


def review_started(parts):
    """An independently reviewed page remains complete if only the interpretation level changes."""
    return any(part.get("_review") or part.get("proofs") for part in parts)


def synthesis_key(draft):
    """Bind the completed inputs while parallel descriptions can still arrive independently."""
    transient = {"_synthesis", "overview", "difference", "executionProcessor", "reasoningEffort"}
    if "_reader" in draft:
        # Manual checkpoints call the execution fingerprint processor. Their stable model is _reader.
        transient.add("processor")
    return evidence.digest({k: v for k, v in draft.items() if k not in transient})


def valid_synthesis(draft, original):
    if draft.get("_synthesis") != synthesis_key(draft) or "verifying" in draft:
        return False
    for part in draft["fragments"]:
        if "_review" in part or not evidence.valid_inputs(part):
            return False
        proofs = part.get("proofs", [])
        if not isinstance(proofs, list) or len(proofs) != sum(
                len(evidence.decisions(part, original, kind)) for kind in ("fact", "record", "observation")):
            return False
    return True


def require_current(vision):
    if not vision.current(_stage.get()):
        raise _Pause


async def dispatch(vision, probe, request, cancelled):
    _stage.set(request.purpose)
    require_current(vision)
    try:
        answer = await vision.generate(probe, request, cancelled)
    except (_Pause, _Unreleased):
        raise
    except Exception:
        # A stale empty verdict cannot consume a retry or authorize an exclusion.
        require_current(vision)
        raise
    require_current(vision)
    return answer


def restore(draft, position, views):
    key = str(position.number)
    identity = position.fingerprint(views)
    states = draft.setdefault("_readings", {})
    if not isinstance(states, dict) or not isinstance(saved := states.get(key, {}), dict):
        raise ValueError("资料初筛或判空确认断点无效")
    if saved.get("input") != identity:
        return {"input": identity, "actualByStage": {}}
    if (saved.get("validity") not in OUTCOMES or type(saved.get("confirm", False)) is not bool
            or not isinstance(saved.get("actualByStage"), dict)
            or not all(k in ("validity", "understand", "confirm") and isinstance(v, str)
                       for k, v in saved["actualByStage"].items())):
        raise ValueError("资料初筛或判空确认断点无效")
    return saved


def record(draft, position, previous, generate, purpose, **fields):
    # Replace nested objects rather than mutate a snapshot already being written by another lane.
    levels = {**previous["actualByStage"], purpose: effort(generate, purpose)}
    state = {**previous, **fields, "actualByStage": levels}
    draft.setdefault("_readings", {})[str(position.number)] = state
    return state


def finished(draft, position):
    draft["_readings"].pop(str(position.number), None)
    if not draft["_readings"]:
        draft.pop("_readings")
