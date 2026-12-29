"""Resolve the same sealed occurrence at admission and again at execution."""

from contextlib import closing
import re

from vastarmorai_mcp_materials import database, evidence_projection, knowledge
from vastarmorai_mcp_materials.fragment_scope import frame_key, unavailable_frames
from vastarmorai_mcp_materials.knowledge_metrics import valid_record, veto_key

from .. import review_overlap, review_safety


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
    if action == "approve" and (proof["decision"] == "conflict" or proof["evidence"] < 0
                                or not proof.get("evidenceDigest") or proof.get("withheld")
                                or kind == "fact" and evidence_projection.needs_heading(part, index)):
        raise ValueError("独立复核依据缺失或存在冲突")
    if (action == "approve" and (kind == "record" or proof.get("row"))
            and (proof["evidence"] != index or proof["evidenceDigest"] != proof["digest"])):
        raise ValueError("原始行或记录与独立复核位置不符")
    return proof


def opinion_key(item, fragment, kind, index, proof, conflicts=()):
    """The sheet and the one-item action must offer the exact same model choice."""
    from .. import review_manual

    part = item["fragments"][fragment]
    value = evidence_projection.values(part, kind)[index]
    point = review_manual._Point(item, fragment, kind, index, value, proof)
    permitted = review_manual._permitted(point, unavailable_frames(item))
    if "accept" not in review_manual._status(point, permitted, conflicts)[1]:
        raise ValueError("该模型观点缺少独立依据或存在冲突")
    return point.key


def single_approval(repository, item, fragment, kind, fact):
    """Resolve an old action against the current sealed pair, never its prepared copy."""
    from .. import review_manual

    sealed = {k: v for k, v in item.items() if k not in ("restriction", "version", "revision")}
    if (item.get("restriction") or item.get("state") != "ready" or database.pair_stamp(sealed) != item["stamp"]
            or type(fragment) is not int or not 0 <= fragment < len(item["fragments"])):
        raise ValueError("原件已变化或受限")
    part = item["fragments"][fragment]
    layout = item.get("skipLayout", "")
    proof = proof_for_action(part, "approve", kind, fact, layout)
    if evidence_projection.is_inference(part, kind, fact):
        conflicts = review_manual._index(repository, item["version"], item["revision"]).conflicts
        return opinion_key(item, fragment, kind, fact, proof, conflicts)

    # Literal passages and native records are not model opinions. Reopen the
    # original and require the same physical occurrence and an independent match.
    value = evidence_projection.values(part, kind)[fact]
    if (part.get("safety") != "allowed" or frame_key(part) in unavailable_frames(item)
            or part.get("owner", item["id"]) != item["id"]
            or not evidence_projection.complete_inputs(item, part, official=False, layout=layout, position=fragment)
            or proof.get("stage") != "verify" or proof.get("decision") != "uncertain" or proof.get("withheld")
            or proof.get("evidenceDigest") != proof["digest"] or proof.get("evidence") != fact
            or not _original_matches(repository, item, fragment, kind, fact, value)):
        raise ValueError("原件证据受限或与复核位置不符")
    return None


def _original_matches(repository, item, fragment, kind, index, value):
    from .. import evidence_review, knowledge_files, review_manual

    part = item["fragments"][fragment]
    source, frames, _, numbers = review_manual._source(repository, item)
    with closing(knowledge_files.iter_fragments(*source, completed=numbers[fragment], resume_at=part["location"],
                                               product_columns=bool(item.get("columnReader")),
                                               manual=True, frames=frames)) as stream:
        view = next(stream, None)
    if not view or view["location"] != part["location"]:
        return False
    if kind == "record":
        return valid_record(value) and view["records"] == part["records"]
    values, rows = evidence_review._sources(view, part.copy())
    witnesses = part.get("witnesses", {}).get("fact", ())
    return (kind == "fact" and index < len(values) and isinstance(witnesses, list) and index < len(witnesses)
            and value == values[index] == witnesses[index] and view["text"] == part["text"]
            and rows[index] == evidence_projection.reference(part, kind, index)["row"] and knowledge._public(value)
            and not review_safety.FORGED.search(value)
            and "冲突" not in part.get("deferred", {}).get(value, "")
            and not evidence_projection.needs_heading(part, index))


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
