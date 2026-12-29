"""Reconcile a private pair, its citable projection and a freshly reopened original."""

from hashlib import sha256

from vastarmorai_mcp_materials import database, evidence_projection, pixel_access
from vastarmorai_mcp_materials.fragment_scope import frame_key, searchable, unavailable_frames
from vastarmorai_mcp_materials.knowledge_verify import mapped, record_facts

from . import markdown_history


def select(item: dict, payload: dict, permits=pixel_access.NONE):
    index = payload["index"]
    if not searchable(item) or type(index) is not int or not 0 <= index < len(item["fragments"]):
        raise ValueError("原件片段不可用")
    entry = {k: v for k, v in item.items() if k not in ("revision", "version", "restriction")}
    if item.get("restriction") or database.pair_stamp(entry) != item.get("stamp"):
        raise ValueError("核读原件已受限或已变化")
    view = database.serving_pair(entry)
    part = view["fragments"][index]
    pixels = frame_key(part) not in unavailable_frames(view)
    if not pixels and not (part.get("facts") or part.get("records")):
        raise ValueError("画面包含未采纳的位置")
    if payload.get("stamp") != view["stamp"]:
        raise ValueError("核读证据已变化，请重新核对")
    pixels = bool(pixels and part.get("visual")
                  and permits.key(payload["revision"], item["id"], view, index))
    chart = "records" in payload
    refs = payload["records" if chart else "facts"]
    indices = mapped(part, refs, chart=chart)
    facts = (record_facts(part, payload["query"], indices) if chart
             else [part["facts"][i] for i in indices])
    return facts, pixels


def source(item, part, data, related, fragment, payload, facts, pixels, *, frames=None):
    """Only approved source positions may be shown. Never pass a raw paragraph to the model."""
    from .. import knowledge_projection, knowledge_understand

    assets = [{"name": k, "digest": sha256(v).hexdigest()} for k, v in related.items()]
    if sha256(data).hexdigest() != item["digest"] or assets != item["relatedDigests"]:
        raise ValueError("原件或有序附件与副本不一致")
    if "pixelDigest" in part or part["location"] in item.get("textOnly", {}):
        fragment = knowledge_projection.verified_pixels(item, part, fragment, data, related, frames=frames)
    fragment = markdown_history.reopen(item, part, data, fragment)
    if (fragment["location"] != part["location"] or fragment["text"] != part["text"]
            or bool(fragment["image"]) != part["visual"]
            or fragment["records"] != part.get("records", [])):
        raise ValueError("原件片段与副本不一致")
    image = fragment["image"] if pixels else None
    context = {"原文": "", "问题": payload["query"], "候选": dict(enumerate(facts))}
    if "records" in payload:
        rows = []
        for ref in payload["records"]:
            index = ref["index"]
            if (type(index) is not int or not 0 <= index < len(fragment["records"])
                    or evidence_projection.digest(fragment["records"][index]) != ref["digest"]):
                raise ValueError("原件记录的原始序号或摘要不一致")
            rows.append({k: v for k, v in fragment["records"][index].items() if k != "source"})
        context["原图内嵌记录"] = rows
    elif fragment["text"]:
        if part.get("worksheet") != fragment.get("productCells"):
            raise ValueError("工作簿原始行列与候选定位不符")
        extracted = knowledge_understand.extract(fragment)
        approved = []
        for reference, fact in zip(payload["facts"], facts, strict=True):
            index = reference["index"]
            if index < len(extracted.get("candidates", ())):
                if (reference != evidence_projection.reference(extracted, "fact", index)
                        or fact != extracted["candidates"][index]):
                    raise ValueError("原件文字或表格行列与核读证据不符")
                approved.append(fact)
            elif reference["row"] or index < part.get("literalCount", 0):
                raise ValueError("原文或表格行号已失效")
        context["原文"] = "\n".join(approved)
    if not (image or context["原文"] or context.get("原图内嵌记录")):
        raise ValueError("无法单独核读已准证据")
    return context, image
