"""Reviewable manual claims, images and decisions bound to a revision."""
from hashlib import sha256

from tests.fixtures.manual_inputs import PNG
from tests.fixtures.manual_search import _record
from tests.fixtures.manual_store import _ID, _Publisher, _request
from tests.fixtures.manual_uploads import _item as _video

from vastarmorai_mcp_materials import evidence_projection as proof
from vastarmorai_service_manager.materials_sync import (
    knowledge_files, knowledge_frames, review_guidance, review_manual,
)
from vastarmorai_service_manager.materials_sync.knowledge_projection import layout_id
from vastarmorai_service_manager.materials_sync.pipeline.contracts import Position
from vastarmorai_service_manager.materials_sync.pipeline.decisions import project_facts


_LITERAL = "青岚产品采用主动散热"
_CLAIM = "散热器为双风扇"
_AUTO = "散热器带有金属背板"


def _copy(repo, claims=(_CLAIM, _AUTO), *, uid=_ID, source=_LITERAL, visual=False):
    data = source.encode()
    item = dict(_request(repo, identifier=uid, data=data), name=uid + ".txt", related={})
    candidates = [source, *claims]
    part = dict(location="正文 第 1 段", text=source, visual=visual, records=[_record()] if visual else [],
                literalCount=1, candidates=candidates, rows=[0] * len(candidates), owner=uid, proofs=[],
                safety="allowed", summary="私有理解说明", witnesses={"fact": candidates.copy()})
    item.update(skipLayout=layout_id(item["digest"], [], [part["location"]]), fragments=[part])
    layout = item["skipLayout"]
    part["proofs"].append(proof.manual(part, layout, "fact", 0, "approved"))
    if visual:
        part["proofs"].append(proof.manual(part, layout, "record", 0, "approved"))
    for i, text in enumerate(claims, 1):
        part["proofs"].append(dict(proof.reference(part, "fact", i), kind="fact", location=part["location"],
                                   origin=proof.origin(part, layout), input=proof.digest(["request", i]),
                                   stage="verify", effort="high", evidence=i, evidenceDigest=proof.digest(text),
                                   decision="uncertain" if i % 2 else "supported"))
        if visual:
            part["proofs"][-1]["blindInput"] = proof.digest("blind")
    project_facts(part, layout, {})
    return item


def _apply(repo, decisions, *, head=None, publisher=None, cancelled=lambda: False, **options):
    head = head or repo.head()
    return review_manual.apply(repo, publisher or _Publisher(repo), version=head.active, revision=head.revision,
                               decisions=decisions, cancelled=cancelled, **options)


def _view(repo):
    return list(review_manual.rows(repo))


def _image(repo):
    item = dict(_request(repo, data=PNG), name="样品.png", related={})
    lines = ["白色圆环", "橙色外框"]
    part = dict(location="图片 总览", visual=True, text="", literalCount=0, candidates=[], owner=_ID,
                facts=[], safety="allowed", records=[], observationCandidates=lines, observations=[lines[0]],
                observationModel=item["model"], witnesses={"observation": lines.copy()}, proofs=[],
                unconfirmedObservations=True)
    item.update(skipLayout=layout_id(item["digest"], [], [part["location"]]), fragments=[part])
    for i, text in enumerate(lines):
        part["proofs"].append(dict(proof.reference(part, "observation", i),
                                   kind="observation", location=part["location"],
                                   origin=proof.origin(part, item["skipLayout"]), input=proof.digest(["align", i]),
                                   stage="verify", effort="high", blindInput=proof.digest("blind"),
                                   evidence=i, evidenceDigest=proof.digest(text),
                                   decision="uncertain" if i else "supported"))
    return item


def _graphic(repo, claims=(_CLAIM, _AUTO), *, uid=_ID, movie=False, data=None):
    item = dict(_request(repo, identifier=uid, data=data or (b"synthetic original" if movie else PNG)),
                name=uid + ".png", related={}, hasVisual=True)
    frames = None
    if movie:
        sample = _video()
        item.update(name=sample["name"], frameSet=dict(sample["frameSet"], source=item["digest"]))
        for frame in item["frameSet"]["frames"]:
            frame["digest"] = sha256(PNG).hexdigest()
        frames = item["_frames"] = knowledge_frames.Reader(item["frameSet"], lambda *_: PNG)
    source = (item["name"], item["data"])
    layout = list(knowledge_files.iter_fragments(*source, outline=True, outline_text=True, manual=True, frames=frames))
    tag = item["skipLayout"] = layout_id(item["digest"], [], layout, frames)
    item["fragments"] = []
    for number, view in enumerate(knowledge_files.iter_fragments(*source, manual=True, frames=frames)):
        position = Position("knowledge", tag, number, uid)
        part = dict(location=view["location"], visual=True, text="", records=[], literalCount=0, owner=uid,
                    candidates=list(claims), rows=[0] * len(claims), safety="allowed", proofs=[],
                    actualByStage=dict(validity="low", understand="high", verify="high"),
                    inputDigest=position.fingerprint([view]), channels=dict(image=True, text=False, records=False),
                    witnesses={"fact": list(claims)})
        for i, claim in enumerate(claims):
            part["proofs"].append(dict(
                proof.reference(part, "fact", i), kind="fact", location=part["location"],
                origin=proof.origin(part, tag), stage="verify", input=proof.digest(["align", i]),
                effort="high", blindInput=proof.digest("blind"), evidence=i,
                evidenceDigest=proof.digest(claim), decision="supported" if i % 2 else "uncertain",
            ))
        project_facts(part, tag, {})
        item["fragments"].append(part)
    return item


def _begin(repo, decisions):
    before = repo.head()
    revision, plan = review_manual.begin(repo, version=before.active, revision=before.revision,
                                         decisions=decisions, cancelled=lambda: False)
    assert revision == plan.revision == repo.head().revision
    for uid, position in plan.positions.items():
        position["guideRevision"] = proof.digest([revision, uid, "私有指导标识"])
    return plan


def _suggestion(position, value):
    decision = dict(kind=position["kind"], index=position["index"], digest=proof.digest(value),
                    row=0, origin=position["origin"], stage="verify", location=position["location"],
                    effort="high", evidence=0, evidenceDigest=proof.digest(value), decision="supported",
                    execution=proof.digest("execution"), input=proof.digest("verify"),
                    blindInput=proof.digest("blind"))
    result = dict(model=position["model"], guideRevision=position["guideRevision"], value=value, proof=decision,
                  actualByStage=dict(understand="high", verify="high"), witnesses={position["kind"]: [value]})
    result["seal"] = review_guidance._seal(position, result)
    return result
