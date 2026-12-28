"""Exercise one private review sheet against the normal SQLite publication path."""

from concurrent.futures import CancelledError
from contextlib import nullcontext
from hashlib import sha256
import json

import pytest

from tests.review_responses import response
from tests.test_knowledge_search import _record
from tests.test_knowledge_frames import _item as _video
from tests.test_knowledge_store import _ID, _OTHER, _Publisher, _publish, _request, repo
from tests.test_knowledge_understand import PNG
from vastarmorai_mcp_materials import database, evidence_projection as proof
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_decisions, knowledge_files, knowledge_frames, knowledge_store as store,
    knowledge_worker, preview_continuity, preview_raster, preview_store, review_guidance, review_manual, veto,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.knowledge_projection import layout_id
from vastarmorai_service_manager.materials_sync.pipeline.contracts import Position
from vastarmorai_service_manager.materials_sync.pipeline.decisions import project_facts, proof_for_action
from vastarmorai_service_manager.materials_sync.publisher import Publisher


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


@pytest.mark.parametrize("mixed,verdict", [(False, "supported"), (True, "uncertain")])
async def test_sealed_text_passage_is_not_an_actionable_model_opinion(repo, monkeypatch, mixed, verdict):
    body = f'<p>{_LITERAL}</p><img src="photo.png">' if mixed else _LITERAL
    original = dict(_request(repo, data=body.encode()), name="产品说明.html" if mixed else "产品说明.txt",
                    related={"photo.png": PNG} if mixed else {})

    async def complete(client, slot, prompt, image, **kwargs):
        # A model can return an extra claim when asked about text. It is not a new occurrence.
        return json.dumps(dict(summary="设备散热方式说明", blocked=False, facts=[] if image else [_CLAIM]))

    async def generate(request):
        if request.purpose == "validity":
            return "valid"
        if request.purpose == "align":
            return response((0, 0, verdict))
        if request.purpose == "synthesize":
            return "设备散热方式说明"
        assert request.purpose == "understand"
        return await request(None, 0)

    monkeypatch.setattr(knowledge_worker.understand.vision_model, "deep_complete", complete)
    result = await knowledge_worker.interpret(original, None, {}, dict(text="plain", visual="mixed"),
                                               generate, lambda _: None, lambda: False)
    _publish(repo, {**original, **result})
    head = repo.head()
    item = store.entry(repo, _ID)
    assert item["model"] == ("mixed" if mixed else "plain")
    part = item["fragments"][0]
    assert part["channels"] == dict(text=True, image=False, records=False)
    assert part["literalCount"] == 1 and part["candidates"] == [_LITERAL]
    decision = proof.decisions(part, item["skipLayout"])[0]
    assert decision["decision"] == verdict and decision["stage"] == "verify"
    assert not _view(repo)
    # Even a caller who reconstructs the correct sealed occurrence cannot turn the literal into a choice.
    key = review_manual._Point(item, 0, "fact", 0, _LITERAL, decision).key
    with pytest.raises(catalog.StaleRevision):
        review_manual.locate(repo, version=head.active, revision=head.revision, ids=[key])
    with pytest.raises(catalog.StaleRevision):
        review_manual.preview(repo, head.revision, _ID, 0)
    for choice in ("accept", "original", "guide"):
        with pytest.raises(catalog.StaleRevision):
            _begin(repo, {key: choice})
    assert repo.head() == head and store.entry(repo, _ID) == item


def test_one_mixed_sheet_over_fifty_positions_has_two_preloads_and_one_receipt(repo, monkeypatch):
    claims = [f"此设备具有防护结构 {i} 型" for i in range(62)]
    item = _copy(repo, claims, visual=True)
    _publish(repo, item)
    initial = repo.head()
    before = store.original(repo, _ID)
    rows = _view(repo)
    assert len(rows) == len(set(r["itemId"] for r in rows)) == len(claims)
    assert all(r["original"]["records"] == [_record()] for r in rows)
    assert [r["text"] for r in rows] == claims
    assert all(r["state"] == "automatic" and r["choices"] == ["original"] for r in rows[1::2])
    assert all(r["status"] == "pending" and "accept" in r["choices"] for r in rows[::2])
    assert "私有理解说明" not in json.dumps(rows, ensure_ascii=False)
    assert _view(repo) == rows
    decisions = {r["itemId"]: "original" if i % 2 else "accept" for i, r in enumerate(rows)}
    calls = []
    task, receipt = "a" * 32, "b" * 32
    repo.start(task, "manual")

    def intent(sources, revision, cancelled):
        assert repo.head().revision == revision != initial.revision
        assert repo.head().epoch == initial.epoch + 1 and not cancelled()
        assert len(sources) == 1
        calls.append("intent")
        return lambda: nullcontext(receipt)

    def command(payload):
        if not payload:
            calls.append("capture")
            return object()
        head = payload["head"]
        if "task" not in payload:
            calls.append("confirm")
            return
        assert payload["task"] == task
        with payload["activation"]() as key:
            repo.activate(head.pending, head.active, task=task, report=payload["report"], receipt=key)
        calls.append("activate")

    def preload(targets, head, cancelled, *, final):
        assert head.active == initial.active and head.pending and not cancelled()
        assert store.entry(repo, _ID)["fragments"][0]["facts"] == [_LITERAL]
        calls.append("second" if final else "first")

    publisher = Publisher(repo, command)
    monkeypatch.setattr(publisher, "_wait", preload)
    result = _apply(repo, decisions, intent=intent, task=task, publisher=publisher)
    assert calls == ["capture", "intent", "first", "confirm", "second", "activate"]
    assert result["revision"] == repo.head().revision and result["counts"]["records"] == 1
    assert repo.head().epoch == initial.epoch + 2
    assert repo.knowledge_receipts() == {receipt: repo.head().active}
    assert store.original(repo, _ID) == before
    current = store.entry(repo, _ID)
    part, = current["fragments"]
    assert part["facts"] == [_LITERAL, *claims[::2]]
    assert part["records"] == [_record()] and part["text"] == _LITERAL
    assert not part.get("pending") and not part.get("rejected")
    assert not current.get("reviewPositions")
    assert store.list_entries(repo)[0]["pending"] == 0
    assert [r["itemId"] for r in _view(repo)] == list(decisions)
    assert [r["status"] for r in _view(repo)] == ["approved", "rejected"] * 31
    with database.reader(repo.path) as db:
        assert db.execute("SELECT status FROM tasks WHERE id=?", (task,)).fetchone()[0] == "success"
        assert veto.previews(db) == (set(), frozenset())
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_locate_repeated_text_without_copying_draft_or_accepting_user_text(repo):
    _publish(repo, _graphic(repo, [_CLAIM, _CLAIM]))
    first, other = _view(repo)
    ids = [other["itemId"], first["itemId"]]
    head = repo.head()
    bound = dict(version=head.active, revision=head.revision)
    located = review_manual.locate(repo, **bound, ids=ids)
    assert list(located) == ids and ids[0] != ids[1]
    assert list(located.values()) == [
        dict(document=_ID, fragment=0, location="图片 总览", kind="fact", index=i, digest=proof.digest(_CLAIM))
        for i in (1, 0)]
    for invalid in ([], [*ids, ids[0]], [123], "x"):
        with pytest.raises(ValueError):
            review_manual.locate(repo, **bound, ids=invalid)
    for action in ("guide", "替换正文", {}):
        with pytest.raises(ValueError):
            _apply(repo, {ids[0]: action})
    _apply(repo, {ids[1]: "original"})
    current = store.entry(repo, _ID)
    assert current["fragments"][0]["facts"] == [_CLAIM]
    assert [r["status"] for r in _view(repo)] == ["rejected", "approved"]
    with pytest.raises(catalog.StaleRevision):
        review_manual.locate(repo, **bound, ids=ids)


def test_negative_persists_on_preload_failure_rollback_and_new_reading(repo):
    _publish(repo, _copy(repo))
    older = repo.head()
    _publish(repo, _copy(repo))
    active = repo.head()
    pending, approved = _view(repo)
    choices = {pending["itemId"]: "accept", approved["itemId"]: "original"}
    with pytest.raises(CancelledError):
        _apply(repo, choices, publisher=_Publisher(repo, fail=True))
    assert repo.head().active == active.active and repo.head().pending is None
    assert repo.head().epoch == active.epoch + 1
    assert [r["status"] for r in _view(repo)] == ["pending", "rejected"]
    with pytest.raises(catalog.StaleRevision):
        _apply(repo, choices, head=active)
    repo.rollback(older.active)
    assert store.entry(repo, _ID)["fragments"][0]["facts"] == [_LITERAL]
    _publish(repo, _copy(repo))
    item = store.entry(repo, _ID)
    assert item["fragments"][0]["facts"] == [_LITERAL]
    with pytest.raises(ValueError):
        proof_for_action(item["fragments"][0], "approve", "fact", 2, item["skipLayout"])
    with pytest.raises(catalog.StaleRevision):
        _apply(repo, {approved["itemId"]: "accept"})
    # Another original with the same filename and identical model text owns a different decision.
    _publish(repo, _copy(repo, source="替换原始资料"))
    assert _view(repo)[1]["status"] == "approved"


@pytest.mark.parametrize("missing", ["proof", "witness", "digest", "conflict", "withheld", "empty"])
def test_no_approval_without_sufficient_independent_evidence(repo, missing):
    item = _copy(repo, [_CLAIM])
    part, = item["fragments"]
    decision = part["proofs"][-1]
    if missing == "proof":
        part["proofs"].pop()
    elif missing == "witness":
        part.pop("witnesses")
    elif missing == "digest":
        decision["evidenceDigest"] = "a" * 64
    elif missing == "conflict":
        decision["decision"] = "conflict"
    elif missing == "withheld":
        decision["withheld"] = True
    else:
        decision.update(evidence=-1)
    _publish(repo, item)
    row, = _view(repo)
    assert row["status"] == "blocked" and row["choices"] == ([] if missing == "conflict" else ["original"])
    with pytest.raises(catalog.StaleRevision):
        _apply(repo, {row["itemId"]: "accept"})
    if missing == "conflict":
        with pytest.raises(catalog.StaleRevision):
            _apply(repo, {row["itemId"]: "original"})
        return
    _apply(repo, {row["itemId"]: "original"})
    entry = store.entry(repo, _ID)
    current = entry["fragments"][0]
    refusal = proof.decisions(current, entry["skipLayout"])[1]
    assert proof.opinion_only(refusal) and not proof.supported(refusal)
    assert current["facts"] == [_LITERAL] and not current["pending"]
    assert not store.list_entries(repo)[0]["pending"]


def test_blocked_source_hidden_and_existing_withdrawal_preserved(repo):
    item = _copy(repo, [_CLAIM])
    item["fragments"][0]["safety"] = "blocked"
    _publish(repo, item)
    blocked, = _view(repo)
    assert blocked["status"] == "blocked" and not blocked["choices"]
    assert _CLAIM not in str(blocked) and _LITERAL not in str(blocked)
    with pytest.raises(catalog.StaleRevision):
        _apply(repo, {blocked["itemId"]: "accept"})
    store.withdraw(repo, _Publisher(repo), _ID, repo.head().revision, lambda: False)
    withdrawn, = _view(repo)
    assert withdrawn["status"] == "revoked" and not withdrawn["choices"]
    with pytest.raises(catalog.StaleRevision):
        _apply(repo, {blocked["itemId"]: "original"})


def test_same_dataset_conflicting_proposals_cannot_be_approved(repo):
    _publish(repo, _copy(repo, ["澄海额定功耗为 120 W"]),
             _copy(repo, ["澄海额定功耗为 180 W"], uid=_OTHER))
    first, second = _view(repo)
    assert all(r["status"] == "blocked" and "accept" not in r["choices"] for r in (first, second))
    with pytest.raises(catalog.StaleRevision):
        _apply(repo, {first["itemId"]: "accept"})


def test_scope_and_revision_validated_before_a_single_veto_is_written(repo):
    _publish(repo, _graphic(repo), _graphic(repo, uid=_OTHER))
    before = repo.head()
    first, other, third, last = _view(repo)
    refused = {other["itemId"]: "original"}
    with pytest.raises(ValueError, match="同一份"):
        _apply(repo, {**refused, third["itemId"]: "accept"})
    with pytest.raises(ValueError, match="同一份"):
        review_manual.locate(repo, version=before.active, revision=before.revision,
                             ids=[first["itemId"], last["itemId"]])
    with pytest.raises(catalog.StaleRevision):
        _apply(repo, {**refused, "a" * 64: "accept"})
    with pytest.raises(catalog.StaleRevision):
        review_manual.apply(repo, _Publisher(repo), version=before.previous, revision=before.revision,
                            decisions=refused, cancelled=lambda: False)
    with pytest.raises(CancelledError):
        _apply(repo, refused, cancelled=lambda: True)
    assert repo.head() == before
    with database.reader(repo.path) as db:
        assert not veto.index(db).opinions


def test_strict_review_does_not_rebase_after_unrelated_change(repo, monkeypatch):
    _publish(repo, _copy(repo))
    first = _view(repo)[0]
    publish = store.publish

    def changed(*args, **kwargs):
        monkeypatch.setattr(store, "publish", publish)
        _publish(repo, _copy(repo, uid=_OTHER))
        return publish(*args, **kwargs)

    monkeypatch.setattr(store, "publish", changed)
    with pytest.raises(catalog.StaleRevision):
        _apply(repo, {first["itemId"]: "accept"})
    assert _view(repo)[0]["status"] == "pending"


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


def test_image_only_refusal_does_not_invent_facts_grant_or_ban_pixels(repo):
    _publish(repo, _image(repo))
    first, other = _view(repo)
    assert all(r["original"]["visual"] and "preview" not in r["original"] for r in (first, other))
    _apply(repo, {first["itemId"]: "original", other["itemId"]: "accept"})
    current = store.entry(repo, _ID)
    part, = current["fragments"]
    assert not part.get("unconfirmedObservations")
    assert part["observations"] == ["橙色外框"]
    assert part["observationCandidates"] == ["白色圆环", "橙色外框"]
    _apply(repo, {other["itemId"]: "original"})
    current = store.entry(repo, _ID)
    part, = current["fragments"]
    assert not part["facts"] and not part.get("observations") and not part.get("unconfirmedObservations")
    assert not part.get("rejected") and not current.get("reviewPositions")
    assert not store.list_entries(repo)[0]["pending"]
    assert store.original(repo, _ID)[0] == PNG
    with database.reader(repo.path) as db:
        assert veto.previews(db) == (set(), frozenset())


def test_refusal_never_adds_missing_literal_or_changes_explicit_veto(repo):
    item = _copy(repo)
    part, = item["fragments"]
    part["facts"].remove(_LITERAL)
    part["approved"].remove(_LITERAL)
    part["proofs"][1]["manual"] = "rejected"
    part.update(pending=[], rejected=[_CLAIM], deferred={})
    _publish(repo, item)
    vetoed, eligible = _view(repo)
    assert not vetoed["choices"]
    _apply(repo, {eligible["itemId"]: "original"})
    after = store.entry(repo, _ID)
    part, = after["fragments"]
    assert not part["facts"] and _LITERAL not in database.pair_raw(after)
    assert part["rejected"] == [_CLAIM] and part["proofs"][1]["manual"] == "rejected"


def test_disagreeing_wattage_and_an_unwitnessed_pairing_cannot_be_approved(repo):
    item = _copy(repo, ["澄海额定功耗为 120 W"])
    part = item["fragments"][0]
    part["witnesses"]["fact"][1] = "澄海额定功耗为 180 W"
    part["proofs"][1]["evidenceDigest"] = proof.digest(part["witnesses"]["fact"][1])
    image = _image(repo)
    image["id"] = _OTHER
    image["fragments"][0]["owner"] = _OTHER
    for decision in image["fragments"][0]["proofs"]:
        decision["origin"] = proof.origin(image["fragments"][0], image["skipLayout"])
        decision.pop("blindInput")
    _publish(repo, item, image)
    limited = [r for r in _view(repo) if r["text"] != "白色圆环"]
    assert len(limited) == 2 and all("accept" not in r["choices"] for r in limited)


def test_explicit_position_withdrawal_overrides_opinion_only_on_restore(repo):
    _publish(repo, _copy(repo))
    _apply(repo, {_view(repo)[1]["itemId"]: "original"})
    item = store.entry(repo, _ID)
    part, = item["fragments"]
    denied = proof.decisions(part, item["skipLayout"])[2]
    assert proof.opinion_only(denied)
    key = knowledge_decisions._position(item, denied)
    assert store._remove(item, {key})
    assert store._parts(item)
    assert denied.get("manual") == "rejected" and not proof.opinion_only(denied)
    assert _AUTO not in database.pair_raw(item)
    with database.reader(repo.path) as db:
        assert not review_manual.suppress(item, veto.index(db))


def test_cancel_after_durable_refusal_keeps_negative_and_no_positive(repo):
    _publish(repo, _copy(repo))
    before = repo.head()
    pending, automatic = _view(repo)
    with pytest.raises(CancelledError):
        _apply(repo, {pending["itemId"]: "accept", automatic["itemId"]: "original"},
               cancelled=lambda: repo.head().epoch != before.epoch)
    assert repo.head().active == before.active and not repo.head().pending
    assert [r["status"] for r in _view(repo)] == ["pending", "rejected"]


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


@pytest.mark.parametrize("movie", [False, True])
def test_guided_mixed_sheet_reopens_selected_exact_frame_and_keeps_other_proofs(repo, movie):
    repo.vision_model = "resident"
    raw = _graphic(repo, [_CLAIM, _AUTO, "顶部带有圆形按钮", "背面有散热孔"], movie=movie)
    _publish(repo, raw)
    before = store.entry(repo, _ID)
    index = int(movie)
    rows = _view(repo)
    guide, original, accept, preserved = [row["itemId"] for row in rows[-4:]]
    assert rows[-1]["previewIndex"] == index
    plan = _begin(repo, {guide: "guide", original: "original", accept: "accept"})
    position = plan.positions[guide]
    assert position["number"] == index and position["fragment"] == index
    source = review_manual.fragment(repo, plan, guide)
    origin = review_guidance._position(position, "核对图中风扇")
    checked = review_guidance._reopen(lambda: review_manual.fragment(repo, plan, guide), position, origin)
    assert source == checked and source["image"] and source["text"] == ""
    assert not {"value", "summary", "guide", "proofs"}.intersection(source)
    value = "散热器采用三风扇"
    suggestion = _suggestion(position, value)
    review_manual.finish(repo, _Publisher(repo), plan=plan, guided={guide: suggestion}, cancelled=lambda: False)
    result = store.entry(repo, _ID)
    old, part = before["fragments"][index], result["fragments"][index]
    assert part["facts"] == [value, "顶部带有圆形按钮", "背面有散热孔"]
    assert part["witnesses"]["fact"] == [*old["witnesses"]["fact"], value]
    accepted = proof.decisions(part, result["skipLayout"])
    assert accepted[0]["evidence"] == 4 and proof.supported(accepted[0])
    assert proof.opinion_only(accepted[1]) and accepted[2]["manual"] == "approved"
    assert accepted[3] == old["proofs"][3] and _view(repo)[-1]["itemId"] == preserved
    assert _view(repo)[-1]["previewIndex"] == index
    assert result["fragments"][:index] == before["fragments"][:index]
    assert result.get("frameSet") == before.get("frameSet")
    assert store.original(repo, _ID)[0] == raw["data"]
    for secret in ("私有指导标识", "核对图中风扇", position["guideRevision"], suggestion["seal"]):
        assert secret not in str(result)


@pytest.mark.parametrize("change", [
    "seal", "guide", "candidate", "model", "revision", "position", "source", "missing",
])
def test_guided_submission_fails_closed_on_changed_original_model_or_proof(repo, monkeypatch, change):
    _publish(repo, _graphic(repo))
    uid = _view(repo)[0]["itemId"]
    plan = _begin(repo, {uid: "guide"})
    position = plan.positions[uid]
    proposal = _suggestion(position, "散热器采用三风扇")
    if change == "seal":
        proposal["seal"] = "b" * 64
    elif change == "guide":
        position["guideRevision"] = "a" * 64
    elif change == "candidate":
        proposal["value"] = "改写内容"
    elif change == "model":
        repo.vision_model = "reloaded"
    elif change == "revision":
        _publish(repo, _copy(repo, uid=_OTHER))
    elif change == "position":
        position["index"] += 1
    elif change == "source":
        monkeypatch.setattr(store, "original", lambda *args, **kwargs: (PNG + b"!", {}))
    head = repo.head()
    with pytest.raises(ValueError):
        review_manual.finish(repo, _Publisher(repo), plan=plan, guided={} if change == "missing" else {uid: proposal},
                             cancelled=lambda: False)
    assert repo.head() == head
    assert _view(repo)[0]["status"] == "pending"
    with database.reader(repo.path) as db:
        assert not veto.index(db).opinions


@pytest.mark.parametrize("movie", [False, True])
def test_pending_admin_preview_uses_bounded_image_with_no_public_grant(repo, movie):
    _publish(repo, _graphic(repo, movie=movie))
    before = repo.head()
    row = _view(repo)[-2]
    assert row["status"] == "pending" and row["previewIndex"] == int(movie)
    png = review_manual.preview(repo, before.revision, _ID, row["previewIndex"])
    assert png.startswith(b"\x89PNG") and png.endswith(b"IEND\xaeB`\x82")
    assert not any(k in png for k in (b"tEXt", b"iTXt", b"eXIf"))
    assert repo.head() == before and not Intake(repo).path.exists()
    assert database.serving_pair(store.entry(repo, _ID))["fragments"][-1]["frameBlocked"]
    for owner, index in ((_OTHER, 0), (_ID, True), (_ID, -1), (_ID, 99)):
        with pytest.raises(catalog.StaleRevision):
            review_manual.preview(repo, before.revision, owner, index)


@pytest.mark.parametrize("veto_kind", ["disabled", "private", "alias", "conflict", "continuity", "during"])
def test_admin_preview_retains_denials_and_checks_again_after_render(repo, monkeypatch, veto_kind):
    item = _graphic(repo)
    if veto_kind == "conflict":
        item["fragments"][0]["proofs"][0]["decision"] = "conflict"
    _publish(repo, item)
    revision = repo.head().revision
    if veto_kind == "alias":
        _publish(repo, _graphic(repo, uid=_OTHER))
        store.withdraw(repo, _Publisher(repo), _OTHER, repo.head().revision, lambda: False)
    elif veto_kind in ("private", "continuity"):
        queue = Intake(repo)
        preview_store.targets(queue, revision, item["model"])
        assert _view(repo)[0]["previewIndex"] == 0
        if veto_kind == "private":
            with preview_store.connection(queue, update=True) as db:
                db.execute("INSERT INTO preview_disabled VALUES (?)", (item["digest"],))
        else:
            preview_continuity.path(queue.path).write_text("{}")
    elif veto_kind == "disabled":
        veto.disable_image(repo, revision, item["digest"])
    elif veto_kind == "during":
        overview = preview_raster.overview

        def disable(image):
            result = overview(image)
            veto.disable_image(repo, revision, item["digest"])
            return result

        monkeypatch.setattr(preview_raster, "overview", disable)
    with pytest.raises(catalog.StaleRevision):
        review_manual.preview(repo, repo.head().revision, _ID, 0)
    assert all("previewIndex" not in row for row in _view(repo))


@pytest.mark.parametrize("verdict", ["blocked", "unknown"])
def test_unsafe_guidance_invalidates_exact_frame_and_older_versions_before_any_publication(repo, verdict):
    _publish(repo, _graphic(repo, movie=True))
    older = repo.head()
    _publish(repo, _graphic(repo, movie=True))
    active = repo.head()
    uid, wrong = (r["itemId"] for r in _view(repo)[::2])
    plan = _begin(repo, {uid: "guide"})
    with pytest.raises(ValueError):
        review_manual.unsafe(repo, plan, wrong, verdict)
    with pytest.raises(ValueError):
        review_manual.unsafe(repo, plan, uid, "allowed")
    assert repo.head() == active
    revision = review_manual.unsafe(repo, plan, uid, verdict)
    assert repo.head().revision == revision != plan.revision and repo.head().active == active.active
    with pytest.raises(catalog.StaleRevision):
        review_manual.fragment(repo, plan, uid)
    with pytest.raises(catalog.StaleRevision):
        review_manual.preview(repo, revision, _ID, 0)
    assert review_manual.preview(repo, revision, _ID, 1).startswith(b"\x89PNG")
    repo.rollback(older.active)
    first, second = store.entry(repo, _ID)["fragments"]
    assert first["safety"] == verdict and not first["facts"]
    assert second["safety"] == "allowed" and second["facts"] == [_AUTO]


def test_normal_decisions_cannot_submit_safety_and_approval_preserves_prior_editions(repo):
    _publish(repo, _graphic(repo))
    initial = repo.head()
    draft = store.entry(repo, _ID)
    draft["fragments"][0]["safety"] = "blocked"
    # Neither an unconfirmed candidate nor a legacy review dictionary can create an early safety hold.
    with database.reader(repo.path) as db:
        assert not knowledge_decisions.history(db, [draft]).safety
    _apply(repo, {_view(repo)[0]["itemId"]: "accept"})
    approved, = store.entry(repo, _ID)["fragments"]
    assert approved["safety"] == "allowed" and approved["facts"] == [_CLAIM, _AUTO]
    repo.rollback(initial.active)
    prior, = store.entry(repo, _ID)["fragments"]
    assert prior["safety"] == "allowed" and prior["facts"] == [_AUTO]
    assert review_manual.preview(repo, repo.head().revision, _ID, 0).startswith(b"\x89PNG")


def test_unsafe_cannot_follow_same_name_and_location_to_different_original(repo):
    _publish(repo, _graphic(repo, movie=True, data=b"older video bytes"))
    initial = repo.head()
    _publish(repo, _graphic(repo, movie=True))
    uid = _view(repo)[0]["itemId"]
    plan = _begin(repo, {uid: "guide"})
    review_manual.unsafe(repo, plan, uid, "blocked")
    repo.rollback(initial.active)
    assert all(p["safety"] == "allowed" and p["facts"] == [_AUTO] for p in store.entry(repo, _ID)["fragments"])
    assert review_manual.preview(repo, repo.head().revision, _ID, 0).startswith(b"\x89PNG")


def test_skipped_first_frame_keeps_original_ordinal_during_preview_and_guidance(repo):
    item = _graphic(repo, movie=True)
    omitted = item["fragments"].pop(0)["location"]
    item.update(skipped=[omitted], skipDetails=[dict(location=omitted, reason="missing", attempts=2)])
    _publish(repo, item)
    row = _view(repo)[0]
    assert row["previewIndex"] == 0
    assert review_manual.preview(repo, repo.head().revision, _ID, 0).startswith(b"\x89PNG")
    uid = row["itemId"]
    plan = _begin(repo, {uid: "guide"})
    position = plan.positions[uid]
    assert position["fragment"] == 0 and position["number"] == 1
    source = review_manual.fragment(repo, plan, uid)
    assert source["location"] == row["location"] != omitted
    value = "散热器采用三风扇"
    review_manual.finish(repo, _Publisher(repo), plan=plan, guided={uid: _suggestion(position, value)},
                         cancelled=lambda: False)
    result = store.entry(repo, _ID)
    assert result["fragments"][0]["facts"] == [value, _AUTO]
    assert result["skipped"] == [omitted] and result["skipDetails"] == item["skipDetails"]
