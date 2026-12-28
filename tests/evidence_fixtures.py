"""Build synthetic reviewed copies for tests that start after evidence review."""

from hashlib import sha256
import json
import re

from vastarmorai_mcp_materials.evidence_projection import digest, manual
from vastarmorai_service_manager.materials_sync.knowledge_projection import layout_id


def reviewed(item: dict, *, official: bool = False) -> dict:
    """Bind the fixture's accepted evidence without approving its pending claims."""
    parts = item["fragments"]
    field = "binding" if official else "skipLayout"
    if not re.fullmatch("[a-f0-9]{64}", item.get(field) or ""):
        assets = item.get("relatedDigests", [])
        if "related" in item:
            assets = [{"name": name, "digest": sha256(data).hexdigest()} for name, data in item["related"].items()]
        item[field] = layout_id(item.get("digest", ""), assets, [part["location"] for part in parts])
    for part in parts:
        part.setdefault("safety", "allowed")
        facts = part.get("facts", [])
        pending = part.get("pending", [])
        part.setdefault("candidates", list(dict.fromkeys([*facts, *pending])))
        illustration = part.get("visual") and "插图" in part["location"] and part.get("approved")
        part.setdefault("literalCount", 0 if illustration else len(facts))
        if part.get("observations"):
            part.setdefault("observationCandidates", list(part["observations"]))
        proofs = []
        witnesses = []
        for kind, key in (("fact", "candidates"), ("record", "records"), ("observation", "observations")):
            for index, value in enumerate(part.get(key, [])):
                proof = manual(part, item[field], kind, index, "approved")
                if kind == "fact" and value not in facts:
                    proof.pop("manual")
                    proof.update(stage="verify", decision="uncertain", evidence=-1)
                elif kind == "fact" and value in part.get("automatic", []):
                    proof.pop("manual", None)
                    proof.update(decision="supported", stage="verify",
                                 evidence=len(witnesses), evidenceDigest=digest(value))
                    witnesses.append(value)
                proofs.append(proof)
        if witnesses:
            part["witnesses"] = {"fact": witnesses}
        part["proofs"] = proofs
    return item


def accepted(item: dict) -> dict:
    """Model a human accepting every extracted sentence, table row and native record."""
    for part in item["fragments"]:
        part["facts"] = list(part["candidates"])
        part["approved"] = list(part["candidates"])
        part["pending"] = []
    return reviewed(item)


def witnessed(item: dict) -> dict:
    """A second reading located the pending facts, but left the decision to a reviewer."""
    reviewed(item)
    for part in item["fragments"]:
        for proof in part["proofs"]:
            if proof["kind"] == "fact" and "manual" not in proof and proof["decision"] == "uncertain":
                lines = part.setdefault("witnesses", {}).setdefault("fact", [])
                value = part["candidates"][proof["index"]]
                proof.update(evidence=len(lines), evidenceDigest=digest(value))
                lines.append(value)
                if part.get("visual"):
                    proof["blindInput"] = digest(["blind", part["location"], lines])
    return item


def pending_reading(vision, enabled):
    """Retain the independent witness but leave alignment uncertain for a human decision."""
    from vastarmorai_service_manager.materials_sync.pipeline.review import _TASKS

    generate = vision.generate

    async def align(probe, operation, cancelled):
        reply = await generate(probe, operation, cancelled)
        if getattr(operation, "purpose", "") != "align" or not enabled():
            return reply
        if _TASKS["fact"] in operation.keywords["prompt"]:
            result = json.loads(reply)
            for row in result["decisions"]:
                if row["decision"] == "supported":
                    row["decision"] = "uncertain"
            return json.dumps(result)
        return reply

    vision.generate = align


def assert_private_witness(repo, item: dict, text: str) -> None:
    """Only the sealed witness list may retain an independent counterreading."""
    parts = item["fragments"]
    assert any(text in part.get("witnesses", {}).get("fact", []) for part in parts)
    remaining = [{key: value for key, value in part.items() if key != "witnesses"} for part in parts]
    assert text not in str({**item, "fragments": remaining})
    snapshot = repo.snapshot()
    assert text not in str((snapshot.documents, snapshot.official, snapshot.official_sources, snapshot.knowledge))
