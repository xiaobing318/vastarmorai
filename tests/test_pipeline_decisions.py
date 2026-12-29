"""Manual decisions refer to the sealed candidate, never a filtered array position."""

from unittest.mock import Mock

import pytest

from vastarmorai_mcp_materials import evidence_projection as evidence

from vastarmorai_service_manager.admin_auth import AdminError
from vastarmorai_service_manager.materials_sync import knowledge_admin, knowledge_store
from vastarmorai_service_manager.materials_sync.pipeline.decisions import proof_for_action


_ORIGINAL = "a" * 64


def _fragment():
    part = {
        "location": "原件第一帧", "witnesses": {"fact": ["乙"]},
        "candidates": ["甲", "乙"],
        "records": [{"value": i} for i in range(3)],
        "observationCandidates": ["图示"], "observations": [],
        "proofs": [
            dict(kind="record", index=0, decision="uncertain", manual="rejected"),
            dict(kind="fact", index=1, decision="supported"),
            dict(kind="record", index=2, decision="conflict"),
            dict(kind="observation", index=0, decision="uncertain", manual="approved"),
            dict(kind="record", index=1, decision="uncertain"),
        ],
        "pending": ["旧下标"],
    }
    for proof in part["proofs"]:
        proof.update(evidence.reference(part, proof["kind"], proof["index"]),
                     origin=evidence.origin(part, _ORIGINAL), stage="verify", input="f" * 64,
                     effort="high", evidence=-1, location=part["location"])
        if proof["decision"] == "supported":
            proof.update(evidence=0, evidenceDigest=evidence.digest("乙"))
    return part


def test_withheld_fact_can_be_refused_but_cannot_be_approved():
    part = _fragment()
    part["proofs"][1]["withheld"] = True
    with pytest.raises(ValueError):
        proof_for_action(part, "approve", "fact", 1, _ORIGINAL)
    assert proof_for_action(part, "reject", "fact", 1, _ORIGINAL) is part["proofs"][1]
    with pytest.raises(ValueError):
        proof_for_action(part, "approve", "fact", 1, "b" * 64)
    with pytest.raises(ValueError):
        proof_for_action(part, "revoke", "fact", 1, _ORIGINAL)


@pytest.mark.parametrize("action,kind,index,position", [
    ("reject", "record", 1, 4), ("reject", "record", 2, 2),
    ("revoke", "fact", 1, 1), ("revoke", "observation", 0, 3),
])
def test_unfiltered_decision_survives_admission(monkeypatch, action, kind, index, position):
    part = _fragment()
    assert proof_for_action(part, action, kind, index, _ORIGINAL) is part["proofs"][position]
    queue = Mock()
    read = Mock(return_value={"skipLayout": _ORIGINAL, "fragments": [part]})
    monkeypatch.setattr(knowledge_store, "entry", read)
    args = dict(kind=kind, fragment=0, fact=index)
    knowledge_admin._action(queue, dict(id="doc", revision="rev", action=action, **args))
    read.assert_called_once_with(queue.repository, "doc", revision="rev")
    queue.enqueue.assert_called_once_with(["doc"], "rev", action, **args)


@pytest.mark.parametrize("action,kind,index", [
    ("approve", "record", 0), ("approve", "record", 1), ("approve", "fact", 1), ("reject", "observation", 0),
    ("revoke", "record", 1), ("revoke", "record", 0), ("revoke", "fact", True),
    ("revoke", "fact", -1), ("approve", "fact", 0), ("approve", "unknown", 0),
    ("reprocess", "record", 1), ("withdraw", "record", 1),
])
def test_reject_wrong_target_before_scheduling(monkeypatch, action, kind, index):
    queue = Mock()
    monkeypatch.setattr(knowledge_store, "entry", Mock(return_value={"skipLayout": _ORIGINAL, "fragments": [_fragment()]}))
    with pytest.raises(AdminError):
        knowledge_admin._action(queue, dict(id="doc", revision="rev", action=action,
                                            kind=kind, fragment=0, fact=index))
    queue.enqueue.assert_not_called()


@pytest.mark.parametrize("damage", ["ambiguous", "missing", "unknown", "wrong-index"])
def test_fail_closed_for_invalid_proof(damage):
    part = _fragment()
    match = part["proofs"][-1]
    if damage == "ambiguous":
        part["proofs"].append(match.copy())
    elif damage == "missing":
        part.pop("records")
    elif damage == "unknown":
        match["decision"] = "missing"
    else:
        match["index"] = True
    with pytest.raises(ValueError):
        proof_for_action(part, "approve", "record", 1, _ORIGINAL)
