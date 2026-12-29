"""Exercise sealed manual pages and frames without starting an external converter or model."""

from concurrent.futures import CancelledError
from copy import deepcopy
import struct
from types import SimpleNamespace
import zlib

import pytest

from tests.test_knowledge_files import _pdf, _picture
from tests.test_knowledge_intake import _draft, queue
from tests.test_knowledge_store import _Publisher
from vastarmorai_mcp_materials import database, manual_frames
from vastarmorai_service_manager.materials_sync import (
    backup, knowledge_files, knowledge_frame_queue, knowledge_frames, knowledge_intake, knowledge_motion,
    knowledge_store, knowledge_worker, originals, preview_raster,
)
from vastarmorai_service_manager.materials_sync.schema import encode, fingerprint, writer


def _item(ext="webm", n=2):
    data = b"synthetic original"
    item = {"name": f"目录/示例.{ext}", "digest": fingerprint(data)}
    manifest = item["frameSet"] = {"source": item["digest"], "frames": []}
    if ext in {"pdf", "pptx"}:
        manifest.update(tools={"qtPdf": "6.12.1"}, policy="pdf-page-v1")
        if ext == "pptx":
            manifest["policy"] = "pptx-visible-v1"
            manifest["tools"]["libreoffice"] = "26.2.7.3"
        for i in range(1, n + 1):
            page = i if ext == "pdf" else 2 * i
            location = f"PDF 第 {page} 页" if ext == "pdf" else f"幻灯片 {page} 整页"
            manifest["frames"].append(dict(page=page, location=location, digest="a" * 64))
    else:
        manifest.update(tools={"ffmpeg": "8.1.4"}, policy="display-time-v1", durationUs=300_000_000)
        kind = "图片" if ext == "gif" else "视频"
        for i in range(n):
            frame = 1 + 17 * i
            location = "图片 总览" if ext == "gif" and n == 1 else f"{kind} 第 {frame} 帧 总览"
            manifest["frames"].append(dict(frame=frame, atUs=i * 1000, location=location, digest="b" * 64))
    return item


@pytest.mark.parametrize("ext,limit", [("gif", 8), ("mp4", 8), ("webm", 8), ("pdf", 512), ("pptx", 512)])
def test_complete_manifest_boundaries_and_original_location(ext, limit):
    item = _item(ext, limit)
    assert manual_frames.required(item)
    assert len(manual_frames.references(item)) == limit
    assert len(manual_frames.seal(item)) == 64
    for n in (0, limit + 1):
        with pytest.raises(ValueError):
            manual_frames.references(_item(ext, n))
    item.pop("frameSet")
    with pytest.raises(ValueError):
        manual_frames.references(item)


@pytest.mark.parametrize("name", ["https://example.org/movie.mp4", "original.png", "manual.xlsx", "file.docx"])
def test_only_supported_local_originals_can_claim_frames(name):
    item = {"name": name}
    assert not manual_frames.required(item)
    assert not manual_frames.references(item) and not manual_frames.seal(item)
    with pytest.raises(ValueError):
        manual_frames.references({**_item(), **item})


def test_seal_commits_to_rendering_order_tool_versions_and_timing_only():
    item = _item()
    seal = manual_frames.seal(item)
    assert manual_frames.seal({**item, "fragments": [{"facts": ["新结论"]}]}) == seal
    assert manual_frames.seal({**item, "frameSet": dict(reversed(item["frameSet"].items()))}) == seal
    for update in ({"atUs": 998}, {"digest": "c" * 64}):
        changed = deepcopy(item)
        changed["frameSet"]["frames"][1].update(update)
        assert manual_frames.seal(changed) != seal
    item["frameSet"]["tools"]["ffmpeg"] = "8.1.5"
    assert manual_frames.seal(item) != seal


@pytest.mark.parametrize("update", [
    {"source": "a" * 64}, {"tools": {"ffmpeg": "system"}}, {"tools": {"qtPdf": "6.12.1"}},
    {"policy": "pdf-page-v1"}, {"durationUs": 300_000_001}, {"durationUs": True}, {"durationUs": 1000},
    {"summary": "private"}, {"frames": None},
])
def test_strict_conversion_schema(update):
    item = _item()
    item["frameSet"].update(update)
    with pytest.raises(ValueError):
        manual_frames.seal(item)


@pytest.mark.parametrize("index,update", [
    (0, {"frame": True}), (0, {"frame": 2, "location": "视频 第 2 帧 总览"}), (0, {"atUs": 1}),
    (1, {"atUs": 0}), (1, {"atUs": 1.5}), (1, {"frame": 1, "location": "视频 第 1 帧 总览"}),
    (1, {"location": "视频 第 18 帧 局部 0,0,10,10"}), (1, {"digest": "A" * 64}), (1, {"fact": "private"}),
])
def test_motion_must_start_at_zero_and_follow_source_order(index, update):
    item = _item()
    item["frameSet"]["frames"][index].update(update)
    with pytest.raises(ValueError):
        manual_frames.references(item)


def test_still_gif_and_noncontiguous_slides_are_distinct_from_pdf_pages():
    item = _item("gif", 1)
    item["frameSet"]["durationUs"] = 1
    assert manual_frames.references(item) == (("图片 总览", "b" * 64),)
    assert [key for key, _ in manual_frames.references(_item("pptx"))] == ["幻灯片 2 整页", "幻灯片 4 整页"]
    item = _item("pdf")
    item["frameSet"]["frames"][1].update(page=3, location="PDF 第 3 页")
    with pytest.raises(ValueError):
        manual_frames.references(item)


def _load(queue, name, data):
    uid = _draft(queue)
    queue.upload(uid, "owner", name, data)
    queue.commit(uid, "owner")
    job = queue.next_job()
    return job, queue.load(job, 0)


def test_pdf_is_rendered_once_even_after_private_queue_restart(queue, monkeypatch):
    pytest.importorskip("PySide6.QtPdf")
    data = _pdf()
    job, item = _load(queue, "manual.PDF", data)
    knowledge_frames.prepare(queue, job, 0, item)
    reader = item["_frames"]
    pages = [reader.read(page=p) for p in (1, 2)]
    assert pages[0] != pages[1] and reader.read(page=1, native=True).width() == 180
    with pytest.raises(ValueError):
        reader.read(page=3)
    queue = knowledge_intake.Intake(queue.repository)
    resumed = queue.next_job()
    monkeypatch.setattr(knowledge_files, "_render", lambda *a, **kw: pytest.fail("封存页面被再次渲染"))
    loaded = queue.load(resumed, 0)
    knowledge_frames.prepare(queue, resumed, 0, loaded)
    assert loaded["data"] == data and loaded["frameSet"] == item["frameSet"]
    parts = knowledge_files.iter_fragments(loaded["name"], data, frames=loaded["_frames"])
    assert [part["image"] for part in parts] == pages
    with queue._db() as db:
        db.execute("UPDATE piece_frames SET data=x'00' WHERE location='PDF 第 1 页'")
    with pytest.raises(ValueError):
        loaded["_frames"].read(page=1)


def test_interrupted_conversion_discards_only_unfinished_frames(queue, monkeypatch):
    png = _picture()
    cancelled = False

    def fake(name, data, cancel, *, tools):
        assert tools == queue.path.parent
        yield dict(frame=1, atUs=0, durationUs=700_000, location="视频 第 1 帧", png=png)
        yield dict(frame=9, atUs=650_000, durationUs=700_000, location="视频 第 9 帧", png=png)

    def interrupt(*args):
        nonlocal cancelled
        write(*args)
        cancelled = True

    write = knowledge_frame_queue.write
    monkeypatch.setattr(knowledge_frames, "_tools", lambda *a: queue.path.parent)
    monkeypatch.setattr(knowledge_motion, "iter_frames", fake)
    job, item = _load(queue, "movie.mp4", b"synthetic")
    with monkeypatch.context() as patch:
        patch.setattr(knowledge_frame_queue, "write", interrupt)
        with pytest.raises(CancelledError):
            knowledge_frames.prepare(queue, job, 0, item, lambda: cancelled)
    assert knowledge_frames.queued(queue, job, 0, item) is None and "_frames" not in item
    knowledge_frames.prepare(queue, job, 0, item)
    assert item["frameSet"]["durationUs"] == 700_000
    assert item["_frames"].png("视频 第 9 帧 总览") == png
    with pytest.raises(ValueError):
        item["_frames"].png("视频 第 2 帧 总览")
    with pytest.raises(ValueError):
        knowledge_frame_queue.begin(queue, job, 0)


def test_missing_published_frames_never_trigger_reconversion(monkeypatch):
    item = {**_item(), "data": b"synthetic original"}
    monkeypatch.setattr(knowledge_frames, "_convert", lambda *a: pytest.fail("不得重新转换"))
    with pytest.raises(ValueError):
        knowledge_frames.prepare(None, {"action": "enrich"}, 0, item)
    with pytest.raises(ValueError, match="32 MiB"):
        knowledge_frames.prepare(None, {"action": "import"}, 0, {**item, "related": {"x": bytes(32 << 20)}})
    with pytest.raises(ValueError, match="摘要"):
        knowledge_frames.prepare(None, {"action": "import"}, 0, {**item, "data": b"changed"})


def _stage(db, version, path, item, section="Knowledge"):
    source = encode({"sourceKind": "manual", "knowledge": item})
    db.execute("INSERT INTO versions(id,created) VALUES(?, '')", (version,))
    db.execute("INSERT INTO documents VALUES(?,?,'',?,'',?,'','','','')", (version, path, source, section))
    knowledge_frames.stage(db, version, path, item)


def test_deferred_read_pruning_and_repeated_identical_pixels_across_versions(queue):
    png = _picture()
    digest = fingerprint(png)
    store = queue.repository.path
    path = "Knowledge/" + "a" * 32 + ".md"
    item = _item("pptx")
    for frame in item["frameSet"]["frames"]:
        frame["digest"] = digest
    reader = knowledge_frames.Reader(item["frameSet"], lambda *_: png)
    with pytest.raises(CancelledError):
        knowledge_frames.put(store, {**item, "_frames": reader}, lambda: True)
    knowledge_frames.put(store, {**item, "_frames": reader})
    with writer(store) as db:
        for v in (2, 3):
            _stage(db, v, path, item)
        knowledge_frames.validate(db, full=True)
        assert db.execute("SELECT count(*) FROM manual_frames").fetchone() == (4,)
        assert db.execute("SELECT count(*) FROM blobs WHERE sha256=?", (digest,)).fetchone() == (1,)
    with database.reader(store) as db:
        old, current = [knowledge_frames.read(db, v, path, item) for v in (2, 3)]
    assert old.read(page=2) == current.read(page=4) == png
    with writer(store) as db:
        db.execute("DELETE FROM versions WHERE id=2")
    originals.prune_blobs(store)
    with pytest.raises(ValueError):
        old.read(page=2)
    assert current.read(page=4) == png
    with writer(store) as db:
        db.execute("UPDATE blobs SET data=? WHERE sha256=?", (_picture(width=31), digest))
    with pytest.raises(ValueError, match="摘要"):
        current.read(page=4)
    with writer(store) as db:
        db.execute("DELETE FROM versions WHERE id=3")
    originals.prune_blobs(store)
    assert not originals.has_blob(store, digest)
    with database.reader(store) as db:
        assert db.execute("SELECT 1 FROM blobs WHERE sha256=?", (digest,)).fetchone() is None


def test_extra_missing_swapped_or_official_references_are_rejected(queue):
    item = _item("pdf")
    path = "Knowledge/" + "a" * 32 + ".md"
    with writer(queue.repository.path) as db:
        db.executemany("INSERT INTO blobs VALUES(?,?)", [(c * 64, b"stub") for c in "ab"])
        _stage(db, 2, path, item)
        _stage(db, 3, "Products/x.md", item, "Products")
        knowledge_frames.validate(db, 2)
        with pytest.raises(ValueError):
            knowledge_frames.validate(db)
        db.execute("DELETE FROM manual_frames WHERE version=3")
        with pytest.raises(ValueError):
            knowledge_frames.validate(db, 3)
        for sql in ("UPDATE manual_frames SET digest=? WHERE version=2",
                    "INSERT INTO manual_frames SELECT 2,path,'unexpected',? FROM documents WHERE version=2",
                    "DELETE FROM manual_frames WHERE digest<>? AND version=2"):
            db.execute("SAVEPOINT fault")
            db.execute(sql, ("b" * 64,))
            with pytest.raises(ValueError):
                knowledge_frames.validate(db, 2)
            db.execute("ROLLBACK TO fault")
            db.execute("RELEASE fault")


def test_withdrawn_history_is_available_to_veto_recovery_only(queue):
    png = _picture()
    owner = "c" * 32
    path = f"Knowledge/{owner}.md"
    store = queue.repository.path
    item = {**_item(), "id": owner}
    for frame in item["frameSet"]["frames"]:
        frame["digest"] = fingerprint(png)
    newer = deepcopy(item)
    newer["frameSet"]["tools"]["ffmpeg"] = "8.1.5"
    with writer(store) as db:
        db.execute("INSERT INTO blobs VALUES(?,?)", (fingerprint(png), png))
        _stage(db, 2, path, item)
        _stage(db, 3, path, newer)
        db.execute("UPDATE documents SET restriction='已撤下' WHERE version=2")
        db.execute("UPDATE versions SET confirmed=0 WHERE id=3")
    with database.reader(store) as db:
        assert knowledge_frames.for_pair(db, {"name": "doc.txt"}) is None
        with pytest.raises(ValueError):
            knowledge_frames.for_pair(db, newer)
        with pytest.raises(ValueError, match="撤下"):
            preview_raster._manual(db, 2, owner, 0)
        checked = knowledge_frames.for_pair(db, item)
    assert checked.png("视频 第 1 帧 总览") == png


def _chunk(name, payload):
    return struct.pack(">I", len(payload)) + name + payload + struct.pack(">I", zlib.crc32(name + payload))


def test_full_validation_checks_png_crc_dimension_metadata_and_deflate():
    header = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 3, 8, 2, 0, 0, 0))
    rgb = zlib.compress(bytes(3 * (1 + 4 * 3)))
    pixels = _chunk(b"IDAT", rgb)
    end = _chunk(b"IEND", b"")
    knowledge_frames._validate_png(header + pixels + end, True)
    for content in (pixels[:-1] + bytes([pixels[-1] ^ 1]), _chunk(b"tEXt", b"private") + pixels,
                    _chunk(b"IDAT", rgb[:-2]), _chunk(b"IDAT", zlib.compress(bytes(2048))),
                    _chunk(b"IDAT", zlib.compress(b"\x05" + bytes(38))),
                    _chunk(b"IDAT", rgb + b"extra"), _chunk(b"IDAT", b"invalid")):
        with pytest.raises(ValueError):
            knowledge_frames._validate_png(header + content + end, False)
    with pytest.raises(ValueError):
        knowledge_frames._validate_png(_picture(width=2049), True)
    # A scanline may cross the bounded 1 MiB inflate window.
    knowledge_frames._validate_png(_picture(width=997, height=512), False)


@pytest.mark.parametrize("frozen", [True, False])
@pytest.mark.parametrize("target,platform", [("win32", "windows"), ("linux", "linux")])
def test_converter_root_is_bound_to_packaged_platform_and_versions(tmp_path, monkeypatch, target, platform, frozen):
    monkeypatch.setattr(knowledge_frames, "sys", SimpleNamespace(frozen=frozen, platform=target))
    monkeypatch.setattr(knowledge_frames.state, "application_root", lambda: tmp_path)
    root = (tmp_path if frozen else tmp_path / ".build-tools" / "converters" / platform) / "converters"
    root.mkdir(parents=True)
    manifest = root / "manifest.json"
    with pytest.raises(knowledge_frames.ConversionError):
        knowledge_frames._tools("ffmpeg", "8.1.4")
    manifest.write_text(encode({
        "schemaVersion": 1, "platform": platform, "architecture": "x86_64",
        "dependencies": {f"libreoffice-{platform}": {"version": "26.2.7.3"}, "ffmpeg": {"version": "8.1.4"}},
    }), encoding="utf-8")
    assert knowledge_frames._tools("libreoffice", "26.2.7.3") == root
    assert knowledge_frames._tools("ffmpeg", "8.1.4") == root
    with pytest.raises(knowledge_frames.ConversionError):
        knowledge_frames._tools("ffmpeg", "8.0.0")


@pytest.mark.parametrize("single", [True, False])
def test_portable_database_contains_original_and_exact_pages_without_queue(queue, tmp_path, single):
    pytest.importorskip("PySide6.QtPdf")
    data = _pdf()
    job, item = _load(queue, "manual.pdf", data)
    knowledge_frames.prepare(queue, job, 0, item)
    repo = queue.repository
    request = {**item, **knowledge_worker.initial(item, lambda: False)}
    knowledge_store.publish(repo, _Publisher(repo), [request], lambda: False)
    entry = knowledge_store.entry(repo, item["id"])
    original = knowledge_frames.open_reader(repo, entry)
    assert original.manifest == item["frameSet"]
    exported = tmp_path / "portable.sqlite3"
    backup.export_database(repo.path, exported, version=entry["version"] if single else None)
    with database.reader(exported) as db:
        knowledge_frames.validate(db, full=True)
        path = f"Knowledge/{item['id']}.md"
        copied = knowledge_frames.read(db, entry["version"], path, entry)
        assert db.execute("SELECT data FROM blobs WHERE sha256=?", (item["digest"],)).fetchone() == (data,)
        assert db.execute("SELECT count(*) FROM manual_frames").fetchone() == (2,)
    assert all(copied.read(page=i) == original.read(page=i) for i in (1, 2))
