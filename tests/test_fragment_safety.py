"""Exercise safety holds against raw and reloaded copies with their original physical indices."""

from dataclasses import replace
import time

import pytest

from tests import pixel_permissions

from tests.evidence_fixtures import reviewed
from tests.preview_upgrade import _sample_image
from tests.fixtures.pipeline import _page
from tests.fixtures.manual_inputs import _picture
from tests.fixtures.manual_search import SETTINGS, _record
from tests.fixtures.manual_store import _ID, _PATH, _publish, _request, repo
from tests.fixtures.manual_vectors import settings
from tests.fixtures.website_review import IMAGE, MODEL, _copy, _legacy_publish, _prepare, _request as _review, KEY
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from tests.fixtures.worksheets import workbook
from tests.fixtures.website_previews import _approve, _search, _site
from vastarmorai_mcp_materials import (
    database, knowledge, knowledge_previews, knowledge_vectors, official_previews, preview_candidates, vector_store,
)
from vastarmorai_mcp_materials.database_index import build_snapshot, DatabaseIndex
from vastarmorai_service_manager.materials_sync import (
    adapters, catalog, knowledge_embeddings, knowledge_store, knowledge_verify, preview_raster, preview_refs,
    preview_store, reviews,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


_MARKER = "晨星液冷"
_SAFE = "青松风扇"


def _legacy_attachment(repo, method):
    """Restore a historical direct decision without invoking the new proof-based approval API."""
    picture = method == "vision"
    url = IMAGE if picture else ORIGIN + "/static/upload/card.xlsx"
    facts = {"skus": ["AH-01"]}
    if picture:
        facts["description_images"] = [url]
    else:
        facts["downloads"] = [["产品参数", url]]
    record = adapters.Record("Products/AH-01.md", ORIGIN + "/Alloy/01.html", "产品", "product_detail",
                             "# 产品\n\n- 产品编号：AH-01", "product_detail:01", ".product",
                             facts=facts, asset_urls=(url,))
    _prepare(repo, [record], _picture() if picture else workbook())
    path = record.path
    if picture:
        repo.vision_model = MODEL
        reviews.submit_image(repo, reviews.next_image(repo, MODEL), MODEL, "散热方式：涡轮散热")
    row = next(r for r in reviews.listing(repo)["items"] if r["method"] == method and "涡轮散热" in r["text"])
    _legacy_publish(repo, _review(repo, "approve", row["id"]))
    _copy(repo, path=path, name=url.split("/")[-1], url=url, visual=picture,
          location="图片 总览" if picture else "工作表 参数1")
    return path, row


@pytest.mark.parametrize("method", ["vision", "xlsx"])
@pytest.mark.parametrize("safety", ["unknown", "blocked"])
def test_late_attachment_hold_suppresses_historical_direct_approval_everywhere(repo, settings, method, safety):
    path, row = _legacy_attachment(repo, method)
    before = repo.snapshot().documents[path]
    assert row["text"] in before and "reviewed_fields" in before
    copy = repo.sources()[path]["understanding"]
    part, = copy["fragments"]
    part["safety"] = safety
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}, understandings={path: copy}), parent)
    snapshot = repo.snapshot()
    current = snapshot.documents[path]
    assert "产品编号：AH-01" in current and row["text"] not in current and "reviewed_fields" not in current
    assert not snapshot.official_sources[path].get("reviewedFacts")
    view = build_snapshot(snapshot)
    assert "涡轮散热" not in str(vector_store.manifest(snapshot.head.revision, view.documents, settings.embedding).prompts)
    candidates, result = _search(repo, "涡轮散热", "Products")
    assert not candidates and not result["results"]
    if method == "vision":
        with pytest.raises(ValueError, match="未采纳"):
            preview_raster.load(repo, snapshot.head.revision, path, 0)


@pytest.mark.parametrize("safety", [None, False, "invalid"])
def test_malformed_safety_is_not_an_implicit_legacy_allow(safety):
    part = dict(location="正文", text=_MARKER, facts=[_MARKER], approved=[_MARKER], automatic=[_MARKER])
    assert _MARKER not in str(database.serving_pair({"fragments": [part]}))
    malformed = {"fragments": [dict(part, safety=safety)]}
    assert _MARKER not in str(database.serving_pair(malformed))


@pytest.mark.parametrize("safety,visible", [("allowed", True), ("unknown", False), ("blocked", False)])
@pytest.mark.parametrize("fact", ["晨星液冷温度为 17 度", "站点\t温度\n晨星液冷\t17 度"])
def test_raw_verbatim_facts_and_semantic_inputs_require_explicit_safety(repo, settings, safety, visible, fact):
    item = _request(repo, fact=fact, data=fact.encode())
    item.update(name="sample.txt", related={}, overview=_MARKER)
    item["fragments"][0].update(location="正文", safety=safety, text=fact, visual=False, summary=_MARKER, pending=[])
    # Retain the human approval in the sealed source. The serving view must respect the new hold.
    _publish(repo, item)
    raw = repo.sources()[_PATH]["knowledge"]
    snapshot = repo.snapshot()
    assert fact in raw["fragments"][0]["approved"]
    assert (_MARKER in database.pair_raw(raw)) == visible
    assert (_MARKER in str(snapshot.knowledge)) == visible
    assert repo.documents("Knowledge", "")["items"][0]["citable"] == visible
    for entries in ({_ID: raw}, snapshot.knowledge):
        with preview_candidates.capture() as candidates:
            result = knowledge.search(SETTINGS, snapshot.head, entries, _MARKER, 5)
        assert bool(result["results"]) == visible
        assert bool(candidates) == visible
        plan = knowledge_vectors.plan(snapshot.head.revision, entries, settings.embedding)
        assert bool(plan.target.prompts) == visible
        if not visible:
            assert (_ID, 0) in knowledge_previews.blocked(entries)


@pytest.mark.parametrize("safety", ["unknown", "blocked"])
def test_late_hold_blocks_entire_page_but_keeps_an_independent_page_and_original(repo, settings, safety):
    item = _page(repo, page=1)
    item.update(overview=_MARKER)
    page, = item["fragments"]
    page.update(summary=_MARKER, observations=[_MARKER], observationModel="model", safety="allowed")
    item["fragments"].append(dict(page, location="PDF 第 1 页 第 2 段", visual=False, safety=safety))
    item["fragments"].append(dict(location="PDF 第 2 页", visual=True, safety="allowed", text="",
                                  summary=_SAFE, approved=[_SAFE], facts=[_SAFE]))
    _publish(repo, item)
    repo.initialize(repo.path.parent / "unused")
    snapshot = repo.snapshot()
    revision = snapshot.head.revision
    raw = repo.sources()[_PATH]["knowledge"]
    current = snapshot.knowledge[_ID]
    assert current["stamp"] == database.pair_stamp(current) != raw["stamp"]
    assert database.serving_pair(current) == current
    assert _MARKER in str(raw) and _MARKER not in str(current)
    assert knowledge_store.original(repo, _ID) == (item["data"], {})
    index = DatabaseIndex(replace(SETTINGS, database=repo.path))
    assert not index.search_knowledge(_MARKER)["results"]
    assert index.search_knowledge(_SAFE)["results"]
    assert repo.documents("Knowledge", "")["items"][0]["citable"]
    target, = preview_store.targets(Intake(repo), revision, "model")
    assert target["index"] == 2
    for entry in (raw, current):
        permits = pixel_permissions.allowed(revision, {_ID: entry})
        plan = knowledge_vectors.plan(revision, {_ID: entry}, settings.embedding, permits=permits)
        assert list(plan.images.values()) == [(_ID, 2)]
        assert _MARKER not in str(plan.target.prompts)
    for i in (0, 1):
        with pytest.raises(ValueError, match="未采纳"):
            knowledge_verify._prepare(repo, dict(id=_ID, revision=revision, index=i))
        with pytest.raises(ValueError, match="未采纳"):
            preview_raster.load(repo, revision, _ID, i)
        with pytest.raises(ValueError, match="未采纳"):
            knowledge_embeddings._view(repo, revision, raw, i)
    payload = dict(id=_ID, revision=revision, index=2, deadline=time.monotonic() + 15, query=_SAFE,
                   stamp=current["stamp"], facts=current["fragments"][2]["factRefs"])
    prompt, image, _ = knowledge_verify._prepare(repo, payload, permits=permits)
    assert image and _MARKER not in prompt and _SAFE in prompt


def test_vetoed_crop_never_supplies_embedded_chart_records_or_cached_keys(repo, settings):
    item = _sample_image(repo, _picture())
    part, = item["fragments"]
    part.update(safety="allowed", records=[_record()], summary=_MARKER)
    item["fragments"].append(dict(part, location="图片 局部 1,2,4,4", safety="blocked"))
    _publish(repo, item)
    raw = repo.sources()[_PATH]["knowledge"]
    current = repo.snapshot()
    for entry in (raw, current.knowledge[_ID]):
        assert not knowledge.search(SETTINGS, current.head, {_ID: entry}, "R9700 双卡 总吞吐", 5)["results"]
        cache = knowledge_vectors._EntryKeys(100)
        assert not cache.get((), _ID, entry, settings.embedding, knowledge_vectors.CHANNELS, time.monotonic() + 2)
    assert not repo.documents("Knowledge", "")["items"][0]["citable"]
    control = reviewed(dict(raw, fragments=[part]))
    control["stamp"] = database.pair_stamp(control)
    assert knowledge.search(SETTINGS, current.head, {_ID: control}, "R9700 双卡 总吞吐", 5)["results"]


@pytest.mark.parametrize("source", ["manual", "official"])
def test_new_safety_hold_blocks_old_and_new_preview_signatures_but_preserves_verified_body(repo, settings, source):
    data = _picture()
    _site(repo, data=data)
    _approve(repo)
    old = repo.head().revision
    intake = Intake(repo)
    target, = preview_store.targets(intake, old, "model")
    preview_store.save_review(intake, old, "model", target, 1, "allowed")
    candidates, _ = _search(repo)
    signed, = preview_refs.register(intake, "reader", "model", old, candidates)
    if source == "manual":
        # The previously approved picture is now also present in a held upload.
        item = _sample_image(repo, data)
        item["fragments"][0].update(safety="blocked")
        _publish(repo, item)
    else:
        copy = repo.sources()[KEY]["understanding"]
        part, = copy["fragments"]
        part.update(summary=_MARKER, observations=[_MARKER], observationModel="model", safety="allowed")
        copy.update(overview=_MARKER)
        copy["fragments"].append(dict(part, location="图片 局部 0,0,10,10", safety="unknown"))
        parent = repo.head().active
        repo.activate(repo.stage(parent, {}, understandings={KEY: copy}), parent)
    restarted = Intake(repo)
    snapshot = repo.snapshot()
    revision = snapshot.head.revision
    assert "实际工作环境记录" in snapshot.documents[KEY]
    assert not preview_store.targets(restarted, revision, "model")
    assert not preview_refs.register(restarted, "reader", "model", revision, candidates)
    with pytest.raises(catalog.StaleRevision):
        preview_refs.Renderer().read(restarted, "reader", "model", signed["ref"], "info", 0, 0)
    if source == "manual":
        # Website evidence remains independently searchable, but signing the same pixels is still forbidden.
        fresh, result = _search(repo)
        assert fresh and result["results"]
        assert not preview_refs.register(restarted, "reader", "model", revision, fresh)
    else:
        view = build_snapshot(snapshot)
        assert official_previews.resolve(view, candidates[0]) is None
        assert _MARKER not in str(vector_store.manifest(revision, view.documents, settings.embedding).prompts)
        assert not knowledge_vectors.plan(revision, {}, settings.embedding, official=snapshot.official).images
        assert not _search(repo, _MARKER)[0]
        with pytest.raises(ValueError, match="未采纳"):
            preview_raster.load(repo, revision, KEY, 0)
