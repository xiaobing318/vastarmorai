"""Resolve the same sealed occurrence at admission and again at execution."""

import re

from vastarmorai_mcp_materials import evidence_projection
from vastarmorai_mcp_materials.knowledge_metrics import veto_key

from .. import review_overlap


def proof_for_action(part: dict, action: str, kind: str, index: int, original: str) -> dict:
    if (kind not in ("fact", "record", "observation") or type(index) is not int
            or action not in ("approve", "reject", "revoke")):
        raise ValueError("审核操作或位置无效")
    proof = evidence_projection.decisions(part, original, kind).get(index)
    if proof is None and action == "reject" and isinstance(part.get("proofs"), list):
        # A missing model response cannot grant approval. A human may still veto an
        # exact original occurrence, provided no stale or ambiguous proof claims it.
        if (isinstance(original, str) and re.fullmatch("[0-9a-f]{64}", original)
                and 0 <= index < len(evidence_projection.values(part, kind))
                and all(isinstance(p, dict) and (p.get("kind"), p.get("index")) != (kind, index)
                        for p in part["proofs"])):
            return evidence_projection.manual(part, original, kind, index, "rejected")
    if proof is None or proof.get("manual") == "rejected" or evidence_projection.opinion_only(proof):
        raise ValueError("原件证据缺失或审核决定已失效")
    if action == "approve" and kind == "fact" and not part.get("url") and part.get("worksheet"):
        fields = part["worksheet"]
        if index >= len(fields) or not isinstance(fields[index], dict) or fields[index].get("placeholder"):
            raise ValueError("原始单元格没有可核准的参数值")
    if (action == "revoke") != evidence_projection.supported(proof):
        raise ValueError("审核状态已变化，请重新核对原件")
    return proof


def project_facts(part, original, reasons):
    """Project private status lists from the exact approved occurrences, including duplicate text."""
    decisions = evidence_projection.decisions(part, original)
    pending, approved, automatic = [], [], []
    rejected = dict.fromkeys(part.get("rejected", ()))
    vetoes = {veto_key(text) for text in rejected}
    for i, text in enumerate(part["candidates"]):
        if text is None:
            continue
        proof = decisions.get(i)
        if evidence_projection.opinion_only(proof):
            continue
        if veto_key(text) in vetoes or proof and proof.get("manual") == "rejected":
            if veto_key(text) not in vetoes:
                rejected[text] = None
        elif proof and evidence_projection.supported(proof) and (proof.get("manual") or part.get("safety") == "allowed"):
            approved.append(text)
            if not proof.get("manual"):
                automatic.append(text)
        else:
            pending.append(text)
    part.update(approved=approved, facts=approved.copy(), automatic=automatic, pending=pending,
                rejected=[text for text in rejected if text not in approved and text not in pending],
                deferred={text: reasons.get(text) or "独立复核未确认该原件证据" for text in pending})
    review_overlap.defer(part)
    for index, proof in decisions.items():
        if not proof.get("manual") and evidence_projection.supported(proof) and part["candidates"][index] not in part["automatic"]:
            proof["withheld"] = True
