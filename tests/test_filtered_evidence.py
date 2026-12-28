"""Guard private originals, omitted locations and proofs across real SQLite activations."""

from dataclasses import replace
from copy import deepcopy
import time
from types import SimpleNamespace

import pytest

from tests import pixel_permissions
from tests.knowledge_samples import mock_upload
from tests.preview_upgrade import _sample_image
from tests.test_knowledge_files import _pdf, _picture
from tests.test_knowledge_search import SETTINGS, _record
from tests.test_knowledge_store import _ID, _KEY, _OTHER, _PATH, _publish, _request, _withdraw, repo
from tests.test_knowledge_vectors import settings
from tests.test_official_previews import KEY, ORIGIN, _approve, _search, _site
from vastarmorai_mcp_materials import (
    database, knowledge, knowledge_previews, knowledge_vectors, official_previews, preview_candidates,
    retrieval, vector_store,
)
from vastarmorai_mcp_materials.database_index import DatabaseIndex, build_snapshot
from vastarmorai_mcp_materials.materials import SearchHit
from vastarmorai_mcp_materials.query import _prepare_query
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_embeddings, knowledge_files, knowledge_projection, knowledge_store, knowledge_verify,
    official_store, preview_raster, preview_refs, preview_store, reviews, vector_cache,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


def _publisher(repo):
    def publish(targets, parent, version, cancelled, **kwargs):
        repo.activate(version, parent)
    return SimpleNamespace(capture=lambda: None, publish=publish)


@pytest.mark.parametrize("state,legacy", [("pending", True), ("pending", False), ("skipped", False)])
def test_original_only_database_loads_without_serving_raw_or_old_extractions(repo, settings, state, legacy):
    marker = "朱雀环境温度为三十度"
    item = _request(repo, fact=marker)
    item.update(name="fixture.png", related={}, state=state, model="", overview="", hasVisual=True)
    if legacy:
        item["fragments"][0].update(location="图片 总览", visual=True, pending=[], text=marker, summary="")
    else:
        item["fragments"] = []
    knowledge_store.publish(repo, _publisher(repo), [item], lambda: False)
    parent = repo.head().active
    repo.activate(repo.stage(parent, {_KEY: None}), parent)
    snapshot = repo.snapshot()
    assert not snapshot.documents and not snapshot.knowledge
    assert not repo.documents("Knowledge", "")["items"][0]["citable"]
    assert knowledge_store.original(repo, _ID) == (item["data"], {})
    revision = snapshot.head.revision
    index = DatabaseIndex(replace(SETTINGS, database=repo.path))
    assert not index.search_knowledge("朱雀")["results"]
    entry = knowledge_store.entry(repo, _ID)
    with preview_candidates.capture() as candidates:
        assert not knowledge.search(SETTINGS, snapshot.head, {_ID: entry}, "朱雀", 5)["results"]
    assert not candidates and not knowledge_vectors.plan(revision, {_ID: entry}, settings.embedding).target.prompts
    queue = Intake(repo)
    candidate = dict(owner=_ID, index=0, kind="image", proof={"stamp": entry["stamp"], "fact": 0})
    assert not preview_store.targets(queue, revision, "model")
    assert not preview_refs.register(queue, "A", "model", revision, [candidate])
    with pytest.raises(ValueError, match="原件片段不可用"):
        preview_raster.load(repo, revision, _ID, 0)
    with pytest.raises(ValueError, match="原件片段不可用"):
        knowledge_verify._prepare(repo, dict(id=_ID, revision=revision, index=0))


def _page(repo, *, identifier=_ID, page=2, skipped=(), data=None):
    item = _request(repo, identifier=identifier, data=_pdf() if data is None else data,
                    fact="晨星液冷回路压力为三十千帕")
    # Seal all physical pages before simulating a partial or historical reading.
    item.update(mock_upload(identifier + ".pdf", item["data"]), skipped=list(skipped))
    frames = item["_frames"]
    layout = list(knowledge_files.iter_fragments(item["name"], item["data"], outline=True, outline_text=True,
                                                 manual=True, frames=frames))
    item["skipLayout"] = knowledge_projection.layout_id(item["digest"], [], layout, frames)
    selected = next(part for part in layout if part["location"] == f"PDF 第 {page} 页")
    item["fragments"][0].update(location=selected["location"], visual=True, pending=[], text=selected["text"])
    return item


def test_compressed_page_remains_at_its_original_location_and_rollback_requires_new_proof(repo):
    pytest.importorskip("PySide6.QtPdf")
    _publish(repo, _page(repo, skipped=["PDF 第 1 页"]))
    first = repo.head()
    queue = Intake(repo)
    target, = preview_store.targets(queue, first.revision, "model")
    assert target["index"] == 0
    preview_store.save_review(queue, first.revision, "model", target, 1, "allowed")

    def issue():
        with preview_candidates.capture() as candidates:
            index = DatabaseIndex(replace(SETTINGS, database=repo.path))
            assert index.search_knowledge("晨星液冷")["results"]
        issued, = preview_refs.register(queue, "reader", "model", repo.head().revision, candidates)
        assert issued["page"] == 2
        return issued["ref"]

    ref = issue()
    actual = preview_raster.load(repo, first.revision, _ID, 0)
    assert actual == preview_raster.from_bytes("test.pdf", _pdf(), "PDF 第 2 页")
    assert actual != preview_raster.from_bytes("test.pdf", _pdf(), "PDF 第 1 页")
    current = repo.snapshot().knowledge[_ID]
    payload = dict(id=_ID, revision=first.revision, index=0, deadline=time.monotonic() + 15, query="晨星液冷",
                   stamp=current["stamp"], facts=current["fragments"][0]["factRefs"])
    permits = pixel_permissions.fixture(repo, first.revision)
    prompt, image, _ = knowledge_verify._prepare(repo, payload, permits=permits)
    assert image and "Hello" not in prompt
    _publish(repo, _page(repo, page=1, skipped=["PDF 第 2 页"]))
    with pytest.raises(catalog.StaleRevision):
        knowledge_verify._prepare(repo, payload)
    repo.rollback(first.active)
    assert issue() != ref
    with pytest.raises(catalog.StaleRevision):
        preview_refs.Renderer().read(queue, "reader", "model", ref, "info", 0, 0)


def test_one_skipped_segment_excludes_its_page_but_not_text_or_an_independent_owner(repo, settings):
    mixed = _page(repo, page=1, skipped=["PDF 第 1 页 第 2 段"])
    _publish(repo, mixed, _page(repo, identifier=_OTHER, page=1))
    snapshot = repo.snapshot()
    revision = snapshot.head.revision
    permits = pixel_permissions.allowed(revision, snapshot.knowledge)
    plan = knowledge_vectors.plan(revision, snapshot.knowledge, settings.embedding, permits=permits)
    assert list(plan.images.values()) == [(_OTHER, 0)]
    assert plan.target.documents[f"{_ID}/0"]
    # The English fallback must not combine one valid text hit and an obsolete image hit.
    channels = ("original", "image")
    full = {_ID: deepcopy(snapshot.knowledge[_ID])}
    full[_ID]["skipped"] = []
    old = knowledge_vectors.plan(revision, full, settings.embedding, channels, permits=permits)
    scores = dict.fromkeys(old.owners, 1.0)

    def corroborate(items):
        return knowledge_vectors._corroborated(items, old.owners, scores, settings.embedding,
                                               channels, time.monotonic() + 2, permits)

    assert corroborate(full) == {(_ID, 0): 1.0}
    assert not corroborate(snapshot.knowledge)
    queue = Intake(repo)
    target, = preview_store.targets(queue, revision, "model")
    assert target["owner"] == _OTHER
    with preview_candidates.capture() as candidates:
        assert knowledge.search(SETTINGS, snapshot.head, {_ID: snapshot.knowledge[_ID]}, "晨星液冷", 5)["results"]
    assert not candidates
    with pytest.raises(ValueError, match="未采纳"):
        preview_raster.load(repo, revision, _ID, 0)
    with pytest.raises(ValueError, match="未采纳"):
        knowledge_embeddings._view(repo, revision, snapshot.knowledge[_ID], 0)
    with pytest.raises(ValueError, match="核读|原件"):
        knowledge_verify._prepare(repo, dict(id=_ID, revision=revision, index=0,
                                            stamp=snapshot.knowledge[_ID]["stamp"],
                                            facts=snapshot.knowledge[_ID]["fragments"][0]["factRefs"],
                                            query="晨星液冷", deadline=time.monotonic() + 15))


def test_skipped_official_crop_cannot_reuse_previous_approval_or_observation(repo, settings):
    _site(repo, data=_picture())
    old, = _approve(repo)
    candidate, = _search(repo)[0]
    copy = repo.sources()[KEY]["understanding"]
    part, = copy["fragments"]
    gap = {key: part[key] for key in ("name", "sha256", "url")}
    copy["skipped"] = [dict(gap, location="图片 局部 0,0,10,10")]
    part.update(observations=["桌边放有陶瓷花瓶"], observationModel="model")
    official_store.publish(repo, _publisher(repo), repo.head().revision, {KEY: copy}, lambda: False,
                           proofs={KEY: {old["id"]}})
    source = repo.snapshot()
    snapshot = build_snapshot(source)
    assert old["text"] not in source.documents[KEY] and "实际工作环境记录" in source.documents[KEY]
    assert not any(row["method"] == "understanding" for row in reviews.listing(repo)["items"])
    assert official_previews.resolve(snapshot, candidate) is None
    assert not _search(repo, "花瓶")[0]
    revision = source.head.revision
    assert not knowledge_vectors.plan(revision, {}, settings.embedding, official=source.official).images
    assert not preview_store.targets(Intake(repo), revision, "model")
    with pytest.raises(ValueError, match="未采纳"):
        preview_raster.load(repo, revision, KEY, 0)


def test_incomplete_upload_does_not_veto_an_independent_official_frame_but_withdrawal_does(repo):
    data = _picture()
    _site(repo, data=data)
    _approve(repo)
    official_only = repo.head().active
    _publish(repo, dict(_sample_image(repo, data), skipped=["图片 局部 0,0,10,10"]))
    candidate, = _search(repo)[0]
    first = repo.head()
    queue = Intake(repo)
    target, = preview_store.targets(queue, first.revision, "model")
    assert target["official"]
    preview_store.save_review(queue, first.revision, "model", target, 1, "allowed")
    item, = preview_refs.register(queue, "reader", "model", first.revision, [candidate])
    _withdraw(repo)
    repo.rollback(official_only)
    restarted = Intake(repo)
    revision = repo.head().revision
    assert not preview_store.targets(restarted, revision, "model")
    assert not preview_refs.register(restarted, "reader", "model", revision, [candidate])
    with pytest.raises(catalog.StaleRevision):
        preview_refs.Renderer().read(restarted, "reader", "model", item["ref"], "info", 0, 0)


_MARKER = "nimbustorch"
_FIRST = "PDF 第 1 页 第 1 段"
_GAP = "PDF 第 1 页 第 2 段"


def _manual_partial(repo, *, legacy):
    item = _page(repo, page=1, skipped=[_GAP])
    hint = _MARKER if legacy else "第二页冷却说明"
    item["overview"] = hint
    part, = item["fragments"]
    part.update(location=_FIRST, summary=_MARKER if legacy else "", uncertain=_MARKER if legacy else "")
    item["fragments"].append(dict(part, location="PDF 第 2 页", text="青松冷却", facts=["青松冷却"],
                                  approved=[], summary=hint, uncertain=hint))
    return item


def test_legacy_whole_page_hint_and_its_neighbours_are_isolated_on_read_and_rollback(repo, settings):
    _publish(repo, _manual_partial(repo, legacy=True))
    raw = repo.sources()[_PATH]["knowledge"]
    first = repo.head()
    cache = knowledge_vectors._EntryKeys(100)

    def keys(item):
        return cache.get((first.revision,), _ID, item, settings.embedding, ("copy",), time.monotonic() + 2)

    prior = keys(raw)
    assert prior and _MARKER in str(raw) and _MARKER not in database.pair_raw(raw)

    def verify():
        snapshot = repo.snapshot()
        current = snapshot.knowledge[_ID]
        assert repo.sources()[_PATH]["knowledge"] == raw
        assert current["stamp"] == database.pair_stamp(current) != raw["stamp"]
        assert _MARKER not in str(current)
        assert current["fragments"][0]["approved"] == raw["fragments"][0]["approved"]
        assert current["fragments"][1]["facts"] == ["青松冷却"]
        assert not knowledge._rank(snapshot.knowledge, _MARKER, {})
        index = DatabaseIndex(replace(SETTINGS, database=repo.path))
        assert not index.search_knowledge(_MARKER)["results"]
        with preview_candidates.capture() as candidates:
            assert index.search_knowledge("青松冷却")["results"]
        candidate, = candidates
        assert knowledge_previews.resolve(snapshot.knowledge, candidate) is not None
        old = dict(candidate, proof=dict(candidate["proof"], stamp=raw["stamp"]))
        assert knowledge_previews.resolve(snapshot.knowledge, old) is None
        permits = pixel_permissions.allowed(snapshot.head.revision, snapshot.knowledge)
        plan = knowledge_vectors.plan(snapshot.head.revision, snapshot.knowledge, settings.embedding, permits=permits)
        assert _MARKER not in str(plan.target.prompts)
        assert keys(current) == prior
        assert list(plan.images.values()) == [(_ID, 1)]

    verify()
    _publish(repo, _manual_partial(repo, legacy=False))
    clean = repo.snapshot().knowledge[_ID]
    private = repo.sources()[_PATH]["knowledge"]
    assert clean == database.serving_pair(private)
    assert private["overview"] == private["fragments"][1]["summary"] == "第二页冷却说明"
    assert "第二页冷却说明" not in str(clean)
    repo.rollback(first.active)
    repo.initialize(repo.path.parent / "unused")
    verify()


def test_legacy_official_page_hint_cannot_boost_rank_or_supply_embedding_but_other_pages_survive(repo, settings):
    _site(repo, url=ORIGIN + "/sample.pdf", name="sample.pdf", location=_FIRST, data=_pdf())
    copy = repo.sources()[KEY]["understanding"]
    part, = copy["fragments"]
    part.update(summary=_MARKER, uncertain=_MARKER, pending=[])
    copy["fragments"].append(dict(part, location="PDF 第 2 页", summary="独立风扇说明", uncertain=""))
    gap = {key: part[key] for key in ("name", "sha256", "url")}
    copy.update(overview=_MARKER, skipped=[dict(gap, location=_GAP)])
    # Seal the old, unfiltered copy directly. Current publication sanitizes it before staging.
    head = repo.head()
    record = official_store.read(repo, KEY, head.revision, review=True)
    raw = reviews.render_copy(repo, record, copy, set(), lambda: False)
    version = repo.stage(head.active, {KEY: raw}, sources={KEY: record["source"]},
                         expected_revision=head.revision, understandings={KEY: copy})
    repo.activate(version, head.active)
    snapshot = build_snapshot(repo.snapshot())
    assert repo.sources()[KEY]["understanding"]["overview"] == _MARKER
    doc = next(d for d in snapshot.documents if d.relative_path == KEY)
    assert _MARKER not in doc.interpretation
    assert "独立风扇说明" not in doc.interpretation
    target = vector_store.manifest(repo.head().revision, snapshot.documents, settings.embedding)
    assert _MARKER not in str(target.prompts)
    stale = [replace(d, interpretation=_MARKER) if d is doc else d for d in snapshot.documents]
    old = vector_store.manifest(repo.head().revision, stale, settings.embedding)
    assert _MARKER in str(old.prompts)
    path = vector_store.cache_path(repo.path)
    generation, _ = vector_cache.prepare(path, old)
    for key in old.prompts:
        vector_cache.put(path, old, generation, key, retrieval.checked_vector([1, 0, 0]))
    vector_cache.finish(path, old, generation)
    assert vector_store.load(path, old) and not vector_store.load(path, target)
    initial = [SearchHit(d, 5.0) for d in snapshot.documents]
    ranked = retrieval.rank_interpretations(_prepare_query("环境 " + _MARKER), initial)
    assert next(h.score for h in ranked if h.document.relative_path == KEY) == 5.0


def test_legacy_chart_with_missing_crop_discards_title_from_all_prompts_but_keeps_bound_records(repo, settings):
    item = _request(repo, data=_picture())
    item.update(name="chart.png", related={}, skipped=["图片 局部 3,4,10,12"], overview=_MARKER)
    item["fragments"][0].update(location="图片 总览", text="", visual=True, pending=[], facts=[],
                                approved=[], records=[_record()], summary=_MARKER)
    _publish(repo, item)
    source = repo.snapshot()
    entry = source.knowledge[_ID]
    assert entry["fragments"][0]["records"] == [_record()]
    assert not knowledge._rank(source.knowledge, _MARKER, {})
    plan = knowledge_vectors.plan(source.head.revision, source.knowledge, settings.embedding)
    assert not plan.images and plan.target.prompts
    assert _MARKER not in str(plan.target.prompts)
    assert "Qwen4" in str(plan.target.prompts)
