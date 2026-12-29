"""Defer uncertain machine claims without expanding an exact human veto."""

from vastarmorai_mcp_materials.knowledge_metrics import veto_key

from .reading_conflicts import same_reading_overlap


REASON = "与同一原件位置已拒绝或撤销的读数可能重叠，请人工核对适用条件和单位"


def defer(part, portable=()):
    """Only machine approvals can be demoted. The earlier human decisions stay intact."""
    if not part.get("automatic") or not (part.get("rejected") or portable):
        return
    vetoes = {veto_key(text) for text in part.get("rejected", ())}
    exact = {fact for fact in part["automatic"] if veto_key(fact) in vetoes}
    disputed = [fact for fact in part["automatic"] if fact not in exact
                and (fact in portable or any(same_reading_overlap(fact, prior) for prior in part.get("rejected", ())))]
    if exact or disputed:
        for key in ("automatic", "approved", "facts"):
            part[key] = [fact for fact in part.get(key, ()) if fact not in exact and fact not in disputed]
    if disputed:
        part["pending"] = list(dict.fromkeys([*part.get("pending", ()), *disputed]))
        part.setdefault("deferred", {}).update(dict.fromkeys(disputed, REASON))
