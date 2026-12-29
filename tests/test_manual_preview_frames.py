"""Manual public reviews must follow the sealed rendering but never shed an original veto."""

from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
import sqlite3
from types import SimpleNamespace

import pytest

from tests.evidence_fixtures import reviewed
from tests.test_knowledge_store import _ID, _PATH, repo
from vastarmorai_mcp_materials import database, knowledge_previews, manual_frames, pixel_access
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_images, knowledge_store, preview_raster as raster, preview_store as store,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


def _png(width=40):
    from PySide6.QtGui import QImage

    canvas = QImage(width, 12, QImage.Format.Format_RGB32)
    canvas.fill(0xFF67102D)
    return knowledge_images.png_bytes(canvas)


def _fixture(ext="mp4", *, width=40):
    # Deliberately undecodable original. No converter may run on a public read.
    raw = b"private-original-" + ext.encode()
    digest = sha256(raw).hexdigest()
    pixels = _png(width)
    png = sha256(pixels).hexdigest()
    if ext in {"pdf", "pptx"}:
        policy = "pdf-page-v1" if ext == "pdf" else "pptx-visible-v1"
        tools = {"qtPdf": "6.10"}
        if ext == "pptx":
            tools["libreoffice"] = "26.2"
        frames = [{"page": page, "digest": png, "location": f"PDF 第 {page} 页" if ext == "pdf"
                   else f"幻灯片 {page} 整页"} for page in (1, 2 if ext == "pdf" else 3)]
        manifest = dict(source=digest, policy=policy, tools=tools, frames=frames)
    else:
        kind = "图片" if ext == "gif" else "视频"
        frames = [{"frame": n, "atUs": us, "digest": png, "location": f"{kind} 第 {n} 帧 总览"}
                  for n, us in ((1, 0), (24, 900000))]
        manifest = dict(source=digest, policy="display-time-v1", tools={"ffmpeg": "8.0"},
                        durationUs=1000000, frames=frames)
    item = dict(id=_ID, dataset="本地", name=f"example.{ext}", digest=digest, relatedDigests=[],
                model="test", state="ready", frameSet=manifest, fragments=[
                    dict(location=f["location"], visual=True, facts=["原画内容"], approved=["原画内容"])
                    for f in frames
                ])
    return reviewed(item), raw, pixels


def _frames(view):
    return store._frames(SimpleNamespace(uid="test"), SimpleNamespace(knowledge={_ID: view}, official={}), "model")


def _install(repo, item, raw, pixels):
    version = repo.head().active
    item["stamp"] = database.pair_stamp(item)
    source = json.dumps({"sourceKind": "manual", "knowledge": item}, ensure_ascii=False, separators=(",", ":"))
    url = f"knowledge:{_ID}:0"
    with closing(sqlite3.connect(repo.path)) as db, db:
        db.execute("INSERT INTO documents VALUES(?,?,?,?,?,?,?,?,?,?)",
                   (version, _PATH, database.pair_raw(item), source, "", "Knowledge", "Synthetic", "",
                    "body_verified", "2026-12-01"))
        db.executemany("INSERT INTO blobs VALUES(?,?)", [(sha256(data).hexdigest(), data) for data in (raw, pixels)])
        db.execute("INSERT INTO assets VALUES(?,?,?,?)", (version, url, item["digest"], "{}"))
        db.execute("INSERT INTO links VALUES(?,?,?,?)", (version, _PATH, 0, url))
        db.executemany("INSERT INTO manual_frames VALUES(?,?,?,?)",
                       [(version, _PATH, label, digest) for label, digest in manual_frames.references(item)])


@pytest.mark.parametrize("ext", ["gif", "mp4", "webm", "pdf", "pptx"])
def test_rendering_changes_retire_positive_keys_but_not_source_vetoes(ext):
    item, _, _ = _fixture(ext)
    first = database.serving_pair(item)
    assert "frameSet" not in first and first["frameSeal"] == manual_frames.seal(item)
    old, sibling = _frames(first).values()
    assert old.key != sibling.key and old.scope != sibling.scope
    source = pixel_access.source(_ID, first, 0)
    assert source == pixel_access.source(_ID, item, 0)
    permits = pixel_access.Permits("revision", "generation", frozenset({source}))
    assert permits.key("revision", _ID, first, 0) and not permits.key("revision", _ID, first, 1)
    for change in ("pixels", "tools"):
        changed = deepcopy(item)
        if change == "pixels":
            changed["frameSet"]["frames"][0]["digest"] = "8" * 64
        else:
            tools = changed["frameSet"]["tools"]
            tools[next(iter(tools))] = "8.1"
        current = database.serving_pair(changed)
        new, second = _frames(current).values()
        assert current["stamp"] != first["stamp"] and new.key != old.key
        assert not permits.key("revision", _ID, current, 0)
        assert old.review_assets == new.review_assets and old.scope == new.scope
        with closing(sqlite3.connect(":memory:")) as db:
            store._initialize(db)
            db.executemany("INSERT INTO preview_revocations VALUES(?)", (
                (key,) for key in knowledge_store.preview_keys(old.review_assets[0][0], old.scope)
            ))
            assert new.rejected(db) and not second.rejected(db)


def test_single_frame_gif_and_animated_first_frame_share_only_the_negative_scope(repo):
    item, _, _ = _fixture("gif")
    first, later = _frames(database.serving_pair(item)).values()
    item["frameSet"]["frames"].pop()
    item["frameSet"]["frames"][0]["location"] = "图片 总览"
    item["fragments"].pop()
    item["fragments"][0]["location"] = "图片 总览"
    still, = _frames(database.serving_pair(reviewed(item))).values()
    assert still.key != first.key
    frames = dict(enumerate((still, first, later)))
    for frame in (still, first):
        held = knowledge_store._preview_veto(item, frame.label)
        assert store._blocked_frames(Intake(repo), repo.head().revision, frames, (), (), held) == {first.key, still.key}
        with closing(sqlite3.connect(":memory:")) as db:
            store._initialize(db)
            db.executemany("INSERT INTO preview_revocations VALUES(?)", (
                (key,) for key in knowledge_store.preview_keys(frame.review_assets[0][0], frame.scope)
            ))
            assert still.rejected(db) and first.rejected(db) and not later.rejected(db)


@pytest.mark.parametrize("reason", ["conflict", "skipped", "safety"])
def test_slide_veto_spans_native_illustrations_and_rendering_only_on_the_same_slide(reason):
    item, _, _ = _fixture("pptx")
    illustration = dict(location="幻灯片 1 插图 2 总览", visual=True, facts=["图像"], approved=["图像"])
    item["fragments"].append(illustration)
    if reason == "safety":
        illustration["safety"] = "blocked"
    if reason == "skipped":
        item["skipped"] = ["幻灯片 1 插图 3 总览"]
    reviewed(item)
    entry = database.serving_pair(item)
    conflicts = {(_ID, 2)} if reason == "conflict" else set()
    assert knowledge_previews.blocked({_ID: entry}, conflicts=conflicts) == {(_ID, 0), (_ID, 2)}
    slide, other, picture = _frames(entry).values()
    assert slide.key != picture.key and slide.scope == picture.scope != other.scope
    retained = knowledge_store._preview_veto(item, picture.label)
    assert knowledge_store.preview_blocked(retained, item["digest"], slide.scope)
    assert not knowledge_store.preview_blocked(retained, item["digest"], other.scope)


@pytest.mark.parametrize("ext", ["gif", "mp4", "webm", "pdf", "pptx"])
def test_sealed_canvas_is_the_only_source_of_public_pixels(repo, monkeypatch, ext):
    item, raw, pixels = _fixture(ext)
    _install(repo, item, raw, pixels)
    revision = repo.head().revision
    monkeypatch.setattr(raster, "iter_fragments", lambda *a, **kw: pytest.fail("original was re-rendered"))
    image = raster.load(repo, revision, _ID, 1)
    assert image.size().toTuple() == (40, 12) and image.pixel(0, 0) == 0xFF67102D
    with closing(sqlite3.connect(repo.path)) as db, db:
        db.execute("UPDATE blobs SET data=? WHERE sha256=?", (_png(32), sha256(pixels).hexdigest()))
    with pytest.raises(ValueError):
        raster.load(repo, revision, _ID, 1)


@pytest.mark.parametrize(("ext", "label"), [
    ("pptx", "幻灯片 2 插图 1 总览"), ("pptx", "幻灯片 2 整页"), ("mp4", "视频 第 2 帧 总览"),
])
def test_unselected_frames_and_hidden_slides_have_no_public_projection(ext, label):
    item, _, _ = _fixture(ext)
    item["fragments"][1]["location"] = label
    with pytest.raises(ValueError, match="位置与封存画面不符"):
        database.serving_pair(reviewed(item))


@pytest.mark.parametrize("ext", ["pdf", "pptx"])
@pytest.mark.parametrize("changed", [False, True])
def test_empty_text_page_binds_its_exact_png_without_opening_the_document(repo, monkeypatch, ext, changed):
    item, raw, pixels = _fixture(ext)
    first = item["fragments"][0]
    first["pixelDigest"] = "e" * 64 if changed else sha256(pixels).hexdigest()
    item["textOnly"] = {first["location"]: 1}
    _install(repo, item, raw, pixels)
    monkeypatch.setattr(raster, "image_at", lambda *a, **kw: pytest.fail("original was reopened"))
    if changed:
        with pytest.raises(ValueError, match="已审画面不符"):
            raster.load(repo, repo.head().revision, _ID, 0)
    else:
        assert raster.load(repo, repo.head().revision, _ID, 0).width() == 40


def test_stored_motion_crop_belongs_to_its_numbered_frame_and_must_exist(repo):
    from vastarmorai_service_manager.materials_sync import knowledge_frames

    item, raw, pixels = _fixture("mp4", width=2050)
    _install(repo, item, raw, pixels)
    with database.reader(repo.path) as db:
        reader = knowledge_frames.read(db, repo.head().active, _PATH, item)
    label = "视频 第 24 帧 局部 514,0,1536,12"
    assert raster.location(label) == "视频 第 24 帧 总览"
    assert raster.from_bytes(item["name"], raw, label, frames=reader).width() == 2050
    for invalid in [label.replace("514", "513"), label.replace("24", "2"), "视频 总览", "视频 第 0 帧 总览"]:
        with pytest.raises(ValueError):
            raster.from_bytes(item["name"], raw, invalid, frames=reader)


def test_stale_publication_after_reopening_pixels_is_rejected(repo, monkeypatch):
    from vastarmorai_service_manager.materials_sync import knowledge_frames

    _install(repo, *_fixture("pptx"))
    decode = knowledge_frames.Reader.image

    def rotate(reader, location):
        image = decode(reader, location)
        with closing(sqlite3.connect(repo.path)) as db, db:
            db.execute("UPDATE publication SET epoch=epoch+1")
        return image

    monkeypatch.setattr(knowledge_frames.Reader, "image", rotate)
    with pytest.raises(catalog.StaleRevision):
        raster.load(repo, repo.head().revision, _ID, 0)


def test_public_refs_cached_canvases_and_vector_permissions_expire_with_the_rendering(repo):
    from vastarmorai_service_manager.materials_sync import pixel_access as access, preview_refs

    item, raw, pixels = _fixture()
    _install(repo, item, raw, pixels)
    intake = Intake(repo)
    model, instance = "test", "instance"
    revision = repo.head().revision
    generation = store.bind_reasoning(intake, model, "high", managed="resident")
    intake.preview_generation = generation
    view = store.view(intake, revision, model)
    entry = view.snapshot.knowledge[_ID]
    candidate = dict(owner=_ID, index=0, kind="image", proof=dict(stamp=entry["stamp"], fact=0))
    assert not preview_refs.register(intake, instance, model, revision, [candidate])
    target = next(t for t in store.targets(intake, revision, model) if t["index"] == 0)
    store.save_review(intake, revision, model, target, 1, "allowed")
    issued, = preview_refs.register(intake, instance, model, revision, [candidate])
    renderer = preview_refs.Renderer()
    assert renderer.read(intake, instance, model, issued["ref"], "info", 0, 0)["width"] == 40
    permits = access.approved(intake, revision, model, generation)
    assert permits.key(revision, _ID, entry, 0) and not permits.key(revision, _ID, entry, 1)

    # Same original bytes and same pixels, regenerated under a different tool version.
    item["frameSet"]["tools"]["ffmpeg"] = "8.1"
    item["stamp"] = database.pair_stamp(item)
    source = json.dumps({"sourceKind": "manual", "knowledge": item}, ensure_ascii=False, separators=(",", ":"))
    with closing(sqlite3.connect(repo.path)) as db, db:
        db.execute("UPDATE documents SET source=?,raw=? WHERE path=?", (source, database.pair_raw(item), _PATH))
        db.execute("UPDATE publication SET epoch=epoch+1")
    changed = repo.head().revision
    assert not preview_refs.register(intake, instance, model, changed, [candidate])
    with pytest.raises(catalog.StaleRevision):
        renderer.read(intake, instance, model, issued["ref"], "preview", 0, 0)
    with pytest.raises(catalog.StaleRevision):
        store.save_review(intake, changed, model, target, 1, "allowed")
    current = store.view(intake, changed, model).snapshot.knowledge[_ID]
    assert not access.approved(intake, changed, model, generation).key(changed, _ID, current, 0)
    assert {t["index"] for t in store.targets(intake, changed, model)} == {0, 1}


@pytest.mark.parametrize(("opinion", "error", "vetoed"), [
    (True, False, False), (False, False, True), (True, True, True), ("false", False, True),
])
def test_opinion_only_never_grants_access_or_clears_a_safety_veto(repo, monkeypatch, opinion, error, vetoed):
    digest = "4" * 64
    row = dict(status="rejected", opinionOnly=opinion, sha256=digest, error=error)
    monkeypatch.setattr(store.cache, "collect", lambda *args: SimpleNamespace(items={"r": row}))
    intake = Intake(repo)
    _, banned, *_ = store._rejections(intake, repo.head().revision)
    assert (digest in banned) is vetoed
    with store.connection(intake) as db:
        assert not db.execute("SELECT 1 FROM preview_reviews").fetchone()
