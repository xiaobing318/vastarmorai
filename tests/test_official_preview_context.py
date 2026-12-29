"""Bind the selector's private context to the exact official picture and returned lines."""

from tests.fixtures.manual_inputs import _picture
from tests.fixtures.manual_store import repo
from tests.fixtures.website_review import IMAGE, KEY, MODEL, _copy, _publish, _request
from tests.fixtures.website_previews import _approve, _piece, _search, _site
from tests.fixtures.website_sources import package
from vastarmorai_mcp_materials import official_previews
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_service_manager.materials_sync import preview_refs, preview_store
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


_FIRST = "北部站点流量测试图左侧有橙色圆环"
_SECOND = "北部站点流量测试图右侧有蓝色三角形"
_OTHER = "南部站点流量测试图中央有绿色方框"


def test_selector_sees_only_returned_matching_facts_and_revalidates_every_key(repo):
    _site(repo)
    mixed = "北部站点流量测试图显示圆环，南部站点流量测试图显示方框"
    _copy(repo, _FIRST, _SECOND, _OTHER, mixed, "入口标示为白色", name="poster.png", location="图片 总览")
    approved = _approve(repo)
    snapshot = build_snapshot(repo.snapshot())
    items, answer = _search(repo)
    candidate, = items
    body = answer["results"][0]["content"]
    assert all(text in body for text in (_FIRST, _SECOND, _OTHER, mixed))
    lines = official_previews.context(snapshot, candidate)
    assert set(lines) == {_FIRST, _SECOND}
    assert official_previews.caption(snapshot, candidate) == lines[0]
    assert official_previews.resolve(snapshot, candidate) == {}
    proof = candidate["proof"]
    assert len(proof["related"]) == 1
    assert _FIRST not in str(candidate) and _SECOND not in str(candidate)
    for related in ([], ["0" * 64], [proof["key"]], proof["related"] * 2, [None], [{}], "invalid"):
        changed = {**candidate, "proof": {**proof, "related": related}}
        assert official_previews.resolve(snapshot, changed) is None
        assert official_previews.context(snapshot, changed) == []
        assert not official_previews.caption(snapshot, changed)

    intake = Intake(repo)
    revision = repo.head().revision
    target, = preview_store.targets(intake, revision, MODEL)
    preview_store.save_review(intake, revision, MODEL, target, 1, "allowed")
    issued, = preview_refs.register(intake, "reader", MODEL, revision, items)
    statement, = preview_refs.statements(intake, "reader", MODEL, revision, [issued["ref"]])
    assert _FIRST in statement and _SECOND in statement and _OTHER not in statement
    assert issued["caption"] == lines[0] and issued["statement"] == ""

    sibling = next(row for row in approved if row["text"] == lines[1])
    _publish(repo, _request(repo, "revoke", sibling["id"]))
    current = build_snapshot(repo.snapshot())
    assert official_previews.resolve(current, candidate) is None
    assert official_previews.context(current, candidate) == []


def test_cut_off_claim_is_not_restored_and_single_proof_stays_compatible(repo):
    _site(repo)
    _copy(repo, _FIRST, _SECOND, location="图片 总览")
    _approve(repo)
    snapshot = build_snapshot(repo.snapshot())
    items, answer = _search(repo, limit=175)
    assert answer["truncated"]
    candidate, = items
    assert set(candidate["proof"]) == {"key"}
    text, = official_previews.context(snapshot, candidate)
    assert text in (_FIRST, _SECOND) and text in answer["results"][0]["content"]
    assert official_previews.resolve(snapshot, candidate) == {}


def test_long_fact_is_complete_in_selector_but_never_shortened_for_caption(repo):
    claim = _FIRST + "，" + "图例从左至右排列。" * 10 + "仅适用于右侧窗口。"
    assert len(claim) > 96
    _site(repo, claim=claim)
    _approve(repo)
    snapshot = build_snapshot(repo.snapshot())
    candidate, = _search(repo)[0]
    assert official_previews.context(snapshot, candidate) == [claim]
    assert not official_previews.caption(snapshot, candidate)


def test_official_text_does_not_accept_image_proof_extensions(repo):
    _site(repo)
    _approve(repo)
    snapshot = build_snapshot(repo.snapshot())
    candidate, = _search(repo, "实际工作环境记录")[0]
    image, = _search(repo)[0]
    assert candidate["kind"] == "text" and not official_previews.context(snapshot, candidate)
    forged = {**candidate, "proof": {**candidate["proof"], "related": [image["proof"]["key"]]}}
    assert official_previews.resolve(snapshot, forged) is None


def test_archive_members_cannot_splice_proofs_but_crops_share_their_source(repo):
    url = IMAGE.replace(".png", ".zip")
    data = package(("front.png", _picture(width=36)), ("rear.png", _picture(width=54)))
    _site(repo, claim=_FIRST, name="front.png", url=url, data=data)
    copy = repo.sources()[KEY]["understanding"]
    front, = copy["fragments"]
    rear = "北部站点流量测试图底部有红色长条"
    copy["fragments"].extend([
        _piece(copy, front, _SECOND, location="图片 局部 0,0,16,16"),
        _piece(copy, front, rear, name="rear.png"),
    ])
    parent = repo.head().active
    metadata = {**repo.assets()[url], "mime": "application/zip"}
    repo.activate(repo.stage(parent, {}, assets={url: metadata}, understandings={KEY: copy}), parent)
    _approve(repo)
    snapshot = build_snapshot(repo.snapshot())
    first, second = _search(repo)[0]
    assert set(official_previews.context(snapshot, first)) == {_FIRST, _SECOND}
    assert official_previews.context(snapshot, second) == [rear]
    forged = {**first, "proof": {**first["proof"], "related": [second["proof"]["key"]]}}
    assert official_previews.resolve(snapshot, forged) is None
    assert not official_previews.context(snapshot, forged)
