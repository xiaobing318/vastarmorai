"""A private copy and its citable subset use different identities and numbering."""

from copy import deepcopy
import json

import pytest

from tests.fixtures.manual_search import SETTINGS, HEAD, _record
from tests.fixtures.manual_store import repo
from tests.fixtures.manual_vectors import settings
from tests.fixtures.website_review import KEY
from tests.fixtures.website_previews import _approve, _site
from tests.fixtures.manual_preview import _add, _allow, _candidate
from vastarmorai_mcp_materials import (
    database, evidence_projection as evidence, fragment_scope, knowledge, knowledge_metrics,
    knowledge_previews, knowledge_vectors, official_copies,
)
from vastarmorai_service_manager.materials_sync import (
    catalog, preview_refs, preview_store,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


def _partial(*, official=False):
    item = {"id": "a" * 32, "name": "a.png", "dataset": "test", "digest": "b" * 64, "relatedDigests": [],
            "state": "ready", "overview": "秘密总览"}
    marker = "binding" if official else "skipLayout"
    item[marker] = "c" * 64
    part = {"location": "图片 总览", "visual": True, "safety": "allowed", "summary": "秘密摘要",
            "text": "秘密原文", "facts": ["晨星散热"], "approved": ["晨星散热"],
            "candidates": ["晨星散热", "秘密数据"], "pending": ["秘密数据"],
            "records": [_record(1, 991.12), _record(2, 247.08), _record(3, 993.05)]}
    if official:
        part.update(name="a.png", url="https://www.vastarmor.com.cn/a.png", sha256=item["digest"])
        part["pending"] = part["candidates"]
    part["proofs"] = [
        evidence.manual(part, item[marker], "fact", 0, "approved"),
        evidence.manual(part, item[marker], "record", 0, "rejected"),
        evidence.manual(part, item[marker], "record", 1, "approved"),
    ]
    item["fragments"] = [part]
    item["stamp"] = database.pair_stamp(item)
    return item


@pytest.mark.parametrize("official", [False, True])
def test_isolate_private_material_without_renumbering_records(official, settings):
    item = _partial(official=official)
    original = deepcopy(item)
    view = fragment_scope.serving_copy(item, official=official)
    part, = view["fragments"]
    assert part["facts"] == ["晨星散热"]
    assert part["records"] == [_record(2, 247.08)]
    assert part["recordRefs"] == [{"index": 1, "digest": evidence.digest(_record(2, 247.08))}]
    assert not any(secret in json.dumps(view, ensure_ascii=False) for secret in ("秘密", "991.12", "993.05"))
    assert item == original
    assert fragment_scope.serving_copy(view, official=official) is view
    with pytest.raises(ValueError):
        fragment_scope.checked_part(item, 0)
    owner = item["id"]
    for value in ((view,) if official else (item, view)):
        entries = {owner: value}
        assert (owner, 0) in knowledge_previews.blocked(entries)
        assert not knowledge.search(SETTINGS, HEAD, entries, "秘密", 5)["results"]
        rows, = knowledge_metrics.distinct(entries, knowledge_metrics.conditions("R9700 批量总吞吐量")).values()
        assert rows == [_record(2, 247.08)]
        plan = knowledge_vectors.plan("rev", entries, settings.embedding)
        prompts = str(plan.target.prompts)
        assert not plan.images and "晨星散热" in prompts and "秘密" not in prompts
        assert "2卡" in prompts and "1卡" not in prompts and "3卡" not in prompts


@pytest.mark.parametrize("change", [
    {"index": True}, {"digest": "2" * 64}, {"origin": "d" * 64}, {"input": ""}, {"input": "3" * 64}, {"location": "其它"},
    {"kind": "fact"}, {"row": 1}, {"stage": "validity"}, {"manual": "rejected"}, {"manual": "allow"},
])
def test_invalid_approval_fails_closed_without_losing_siblings(change):
    item = _partial()
    item["fragments"][0]["proofs"][-1].update(change)
    part, = database.serving_pair(item)["fragments"]
    assert not part.get("records") and part["facts"] == ["晨星散热"]


def test_same_text_at_different_lines_never_borrows_a_decision():
    item = _partial()
    part, = item["fragments"]
    line = "工位\t温度 (度)\n甲\t17"
    part.update(candidates=[line, line, line], rows=[5, 6, 9], facts=[line], approved=[line], records=[])
    part["proofs"] = [evidence.manual(part, item["skipLayout"], "fact", i, decision)
                      for i, decision in enumerate(("rejected", "approved"))]
    public, = database.serving_pair(item)["fragments"]
    assert public["facts"] == [line] and public["factRefs"] == [
        {"index": 1, "row": 6, "digest": evidence.digest(line)}
    ]
    part["rows"][1] = 7
    assert not database.serving_pair(item)["fragments"][0].get("facts")


def test_reopened_source_must_contain_all_claimed_literal_positions():
    from hashlib import sha256
    from vastarmorai_service_manager.materials_sync.pipeline import projection

    facts = ["可核验原文", "错误的原句编号"]
    original = facts[0].encode()
    item = dict(digest=sha256(original).hexdigest(), relatedDigests=[])
    part = dict(text=facts[0], visual=False, location="正文", candidates=facts, literalCount=2)
    fragment = dict(text=facts[0], image=None, location="正文", records=[])
    payload = dict(query="原文", facts=[evidence.reference(part, "fact", i) for i in range(2)])
    with pytest.raises(ValueError):
        projection.source(item, part, original, {}, fragment, payload, facts, False)


def test_unproven_auto_decisions_and_chart_cannot_enter_search_or_vectors(settings):
    item = _partial()
    part, = item["fragments"]
    del part["proofs"]
    part["automatic"] = part["facts"]
    entries = {item["id"]: item}
    assert not knowledge.search(SETTINGS, HEAD, entries, "", 5)["results"]
    assert not knowledge_vectors.plan("rev", entries, settings.embedding).target.prompts
    assert "秘密" not in database.pair_raw(item)


def test_serialized_view_cannot_reauthorize_itself_as_a_legacy_manual_decision():
    item = _partial()
    view = database.serving_pair(item)
    replay = json.loads(json.dumps(view))
    assert database.pair_stamp(replay) == view["stamp"]
    part, = database.serving_pair(replay)["fragments"]
    assert not part["facts"] and not part["records"] and part["frameBlocked"]


def test_public_stamp_seals_native_records_without_binding_unreviewed_text():
    item = _partial()
    raw = database.pair_raw(item)
    public = database.serving_pair(item)
    assert f'projection = "{public["stamp"]}"' in raw
    part, = item["fragments"]
    part["summary"] = "新的未核准摘要"
    assert item["stamp"] != database.pair_stamp(item) and raw == database.pair_raw(item)
    part["records"][1] = _record(2, 559)
    part["proofs"][-1] = evidence.manual(part, item["skipLayout"], "record", 1, "approved")
    item["stamp"] = database.pair_stamp(item)
    assert raw != database.pair_raw(item)
    with pytest.raises(ValueError):
        database._checked_pair(item, raw)


def test_nearby_paragraph_does_not_authorize_illustration_replay_or_embedding(settings):
    item = _partial()
    part, = item["fragments"]
    part.update(location="网页插图 1 总览", records=[], text="晨星散热", candidates=["晨星散热"],
                pending=[], literalCount=1)
    part["proofs"] = [evidence.manual(part, item["skipLayout"], "fact", 0, "approved")]
    view = database.serving_pair(item)
    assert view["fragments"][0]["facts"] == ["晨星散热"]
    assert not view["fragments"][0]["approved"]
    assert not knowledge_vectors.plan("rev", {item["id"]: view}, settings.embedding).images
    with pytest.raises(ValueError):
        fragment_scope.checked_part(item, 0)


@pytest.mark.parametrize("channel", [{"image": False}, {"image": 1}, {"text": False}, {"records": True}])
def test_incomplete_or_malformed_channel_keeps_only_isolated_approved_text(channel):
    item = _partial()
    part, = item["fragments"]
    part.update(text=part["facts"][0], candidates=part["facts"], pending=[], records=[],
                channels={"image": True, "text": True, "records": False, **channel})
    part["proofs"] = part["proofs"][:1]
    view = database.serving_pair(item)
    assert view["fragments"][0]["facts"] == part["facts"]
    with pytest.raises(ValueError):
        fragment_scope.checked_part(view, 0)


@pytest.mark.parametrize("ranges", [[[0, 5]], [[True, 2]], [[0, 3], [1, 2]], [[2, 2]], [[-1, 2]], [[1]]])
def test_incomplete_ranges_are_bounded_and_cannot_overlap(ranges):
    assert not evidence.valid_inputs(dict(text="已读原文", unreviewedText=ranges))


@pytest.mark.parametrize("change", ["layout", "attempts", "position", "input"])
def test_official_supplemental_pixels_require_the_same_ordered_layout_and_empty_read(repo, change):
    from vastarmorai_service_manager.materials_sync import official_wait

    _site(repo)
    _approve(repo)
    source = repo.sources()[KEY]
    raw = repo.snapshot().documents[KEY]
    links = {u: repo.assets()[u]["sha256"] for u in repo.links()[KEY]}
    copy = source["understanding"]
    part, = copy["fragments"]
    part.update(position=0, textOutcome="empty", textAttempts=1, channels=dict(image=True, text=False, records=False))
    copy["skipOrigin"] = official_wait.layout_key(official_wait.origin(KEY, raw, source, links))
    _, checked = official_copies.publication(KEY, raw, deepcopy(source), links)
    assert fragment_scope.checked_part(checked, 0)["facts"]
    if change == "layout":
        copy["skipOrigin"] = "0" * 64
    elif change == "attempts":
        part["textAttempts"] = 0
    elif change == "position":
        part["position"] = 1
    else:
        part["channels"]["image"] = False
    _, changed = official_copies.publication(KEY, raw, source, links)
    with pytest.raises(ValueError):
        fragment_scope.checked_part(changed, 0)


@pytest.mark.parametrize("change", ["witness", "withheld", "offset", "duplicate", "owner", "layout"])
def test_automated_review_requires_the_exact_independent_reading(change):
    item = _partial()
    part, = item["fragments"]
    part["owner"] = item["id"]
    witness = "独立核读结果"
    proof = dict(evidence.reference(part, "fact", 0), location=part["location"], kind="fact",
                 origin=evidence.origin(part, item["skipLayout"]), input=evidence.digest(["request"]),
                 effort="low", stage="verify", decision="supported", evidence=1, evidenceDigest=evidence.digest(witness))
    part.update(proofs=[proof], witnesses={"fact": ["一", witness]}, automatic=part["facts"])
    view = database.serving_pair(item)
    assert view["fragments"][0]["facts"] == ["晨星散热"] and witness not in str(view)
    if change == "witness":
        part["witnesses"]["fact"][1] += "物品编号不同"
    elif change == "withheld":
        proof["withheld"] = True
    elif change == "offset":
        proof["evidence"] = 0
    elif change == "duplicate":
        part["proofs"].append(proof.copy())
    elif change == "owner":
        item["id"] = "f" * 32
    else:
        item["skipLayout"] = "0" * 64
    assert "晨星散热" not in str(database.serving_pair(item))


@pytest.mark.parametrize("official", [False, True])
def test_skipped_unsafe_crop_is_a_safety_hold_on_its_frame(official):
    item = _partial(official=official)
    part, = item["fragments"]
    gap = dict(location="图片 局部 10,20,30,40", safety="unknown")
    if official:
        gap.update({k: part[k] for k in ("url", "name", "sha256")})
        item["skipped"] = [gap]
    else:
        item.update(skipped=[gap["location"]], skipDetails=[gap])
    view = fragment_scope.serving_copy(item, official=official)
    assert not view["fragments"][0].get("facts") and not view["fragments"][0].get("records")


@pytest.mark.parametrize("change", ["remove", "position", "decision", "candidate", "invalid-origin", "invalid-list"])
def test_public_attachment_revalidates_its_private_approval_before_rendering(repo, change):
    _site(repo)
    row, = _approve(repo)
    source = repo.sources()[KEY]
    raw = repo.snapshot().documents[KEY]
    links = {u: repo.assets()[u]["sha256"] for u in repo.links()[KEY]}
    assert row["text"] in raw
    part, = source["understanding"]["fragments"]
    current, = source["reviewedFacts"]
    if change == "remove":
        source.pop("reviewedFacts")
    elif change == "position":
        current["index"] += 1
    elif change == "decision":
        part["proofs"][0]["manual"] = "rejected"
    elif change == "invalid-origin":
        current["proof"]["origin"] = []
    elif change == "invalid-list":
        part["proofs"] = None
    else:
        part["candidates"][0] += "已变化"
    rendered, view = official_copies.publication(KEY, raw, source, links)
    assert "实际工作环境记录" in rendered and row["text"] not in rendered
    frame, = view["fragments"]
    assert not frame["facts"] and frame["frameBlocked"]


def test_public_review_execution_change_does_not_reactivate_old_approval_on_return(repo):
    queue = _add(repo)
    revision = repo.head().revision

    def bind(execution):
        return preview_store.bind_reasoning(Intake(repo), "model", "high", managed="same", execution=execution)

    first = bind("A")
    _allow(queue)
    candidate = _candidate(repo)
    issued, = preview_refs.register(queue, "reader", "model", revision, [candidate])
    assert bind("A") == first
    second = bind("B")
    late, = preview_store.targets(queue, revision, "model")
    assert len({first, second, bind("A")}) == 3
    assert not preview_refs.register(queue, "reader", "model", revision, [candidate])
    with pytest.raises(catalog.StaleRevision):
        preview_store.save_review(queue, revision, "model", late, 1, "allowed")
    _allow(queue)
    with pytest.raises(catalog.StaleRevision):
        preview_refs.Renderer().read(queue, "reader", "model", issued["ref"], "info", 0, 0)
