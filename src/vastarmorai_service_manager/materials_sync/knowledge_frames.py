"""Seal manual originals once, then reuse the same PNGs across readers and versions."""

from collections.abc import Callable
from concurrent.futures import CancelledError
from contextlib import closing
from functools import partial
import json
from pathlib import Path
import sqlite3
import struct
import sys
import zlib

from vastarmorai_mcp_materials import database, manual_frames
from vastarmorai_mcp_runtime.paths import checked_path

from .. import state
from . import catalog, knowledge_images, originals
from .conversion_sandbox import ConversionError
from .schema import fingerprint


def _size(data: bytes, *, page=False) -> tuple[int, int]:
    if (type(data) is not bytes or not 45 <= len(data) <= 16 << 20
            or not data.startswith(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR")
            or not data.endswith(b"\0\0\0\0IEND\xaeB\x60\x82")):
        raise ValueError("封存画面必须是完整的 PNG，大小不能超过 16 MiB")
    w, h = struct.unpack_from(">II", data, 16)
    if not w or not h or w * h > 40_000_000 or max(w, h) > (2048 if page else 32768):
        raise ValueError("封存画面尺寸超限")
    return w, h


def _decode(data: bytes):
    from PySide6.QtGui import QImage

    size = _size(data)
    clean, _ = knowledge_images._png(data)
    with knowledge_images._RASTER:
        decoded = QImage.fromData(clean, "PNG")
    if decoded.isNull() or (decoded.width(), decoded.height()) != size:
        raise ValueError("封存画面无法解码")
    return decoded


def image(data: bytes):
    """Composite one native preview after releasing the originating SQLite transaction."""
    decoded = _decode(data)
    return knowledge_images.opaque(decoded, frame=decoded)


class Reader:
    """Only metadata is retained. The loader is scoped to one original and version or job."""

    def __init__(self, manifest: dict, loader: Callable[[str, str], bytes]):
        self.manifest = manifest
        self._load = loader
        self._digests = {f["location"]: f["digest"] for f in manifest["frames"]}
        self._pages = {f["page"]: f["location"] for f in manifest["frames"] if "page" in f}

    def png(self, location: str) -> bytes:
        if location not in self._digests:
            raise ValueError("原件中没有该封存画面")
        digest = self._digests[location]
        data = self._load(location, digest)
        _size(data, page=bool(self._pages))
        if fingerprint(data) != digest:
            raise ValueError("封存画面摘要不符")
        return data

    def image(self, location: str):
        return image(self.png(location))

    def read(self, *, page: int, native=False):
        if type(page) is not int or page not in self._pages:
            raise ValueError("原件中没有该封存页面")
        location = self._pages[page]
        return self.image(location) if native else self.png(location)


def _tools(name: str, version: str) -> Path:
    platform = "windows" if sys.platform == "win32" else "linux"
    base = state.application_root()
    if not getattr(sys, "frozen", False):
        base = base / ".build-tools" / "converters" / platform
    root = base / "converters"
    key = f"libreoffice-{platform}" if name == "libreoffice" else name
    try:
        manifest = json.loads(checked_path(root / "manifest.json").read_bytes())
        if (manifest["schemaVersion"] != 1 or manifest["platform"] != platform or manifest["architecture"] != "x86_64"
                or manifest["dependencies"][key]["version"] != version):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ConversionError("unavailable") from error
    return root


def _check(cancelled):
    if cancelled and cancelled():
        raise CancelledError


def _pdf(data, cancelled):
    from .knowledge_files import _open_pdf, _render

    with _open_pdf(data, limit=512) as document:
        for index in range(document.pageCount()):
            _check(cancelled)
            yield {"page": index + 1, "png": _render(document, index)}


def _convert(item, ext, cancelled):
    name, data = item["name"], item["data"]
    if ext in manual_frames.MOTION:
        from .knowledge_motion import FFMPEG_VERSION, MOTION_POLICY, iter_frames

        frames = iter_frames(name, data, cancelled, tools=_tools("ffmpeg", FFMPEG_VERSION))
        return MOTION_POLICY, {"ffmpeg": FFMPEG_VERSION}, frames
    from PySide6.QtCore import qVersion

    if ext == ".pdf":
        return "pdf-page-v1", {"qtPdf": qVersion()}, _pdf(data, cancelled)
    from .knowledge_slides import LIBREOFFICE_VERSION, SLIDE_POLICY, iter_frames

    frames = iter_frames(name, data, cancelled, tools=_tools("libreoffice", LIBREOFFICE_VERSION))
    return SLIDE_POLICY, {"qtPdf": qVersion(), "libreoffice": LIBREOFFICE_VERSION}, frames


def queued(intake, job, i, item) -> Reader | None:
    from . import knowledge_frame_queue as queue

    manifest = queue.read(intake, job, i)
    if manifest is None:
        return None
    manual_frames.references({**item, "frameSet": manifest})
    return Reader(manifest, partial(queue.png, intake, job, i))


def _prepare(intake, job, i, item, cancelled) -> Reader:
    from . import knowledge_frame_queue as queue

    ext = manual_frames.suffix(item["name"])
    motion = ext in manual_frames.MOTION
    queue.begin(intake, job, i)
    policy, tools, stream = _convert(item, ext, cancelled)
    frames = []
    manifest = {"source": item["digest"], "policy": policy, "tools": tools, "frames": frames}
    with closing(stream):
        for frame in stream:
            _check(cancelled)
            if len(frames) >= (8 if motion else 512):
                raise ValueError("原件的封存画面数量超限")
            png = frame["png"]
            if motion:
                if manifest.setdefault("durationUs", frame["durationUs"]) != frame["durationUs"]:
                    raise ValueError("封存画面的时长不一致")
                _decode(png)
                location = frame["location"] + " 总览"
                position = {"frame": frame["frame"], "atUs": frame["atUs"]}
            else:
                _size(png, page=True)
                page = frame["page"]
                location = f"PDF 第 {page} 页" if ext == ".pdf" else f"幻灯片 {page} 整页"
                position = {"page": page}
            digest = fingerprint(png)
            queue.write(intake, job, i, location, digest, png)
            frames.append({"location": location, "digest": digest, **position})
    _check(cancelled)
    manual_frames.references({**item, "frameSet": manifest})
    queue.finish(intake, job, i, manifest)
    return Reader(manifest, partial(queue.png, intake, job, i))


def prepare(intake, job, i, item, cancelled=None) -> dict:
    """Only a new import may render. A retry uses a complete private checkpoint as-is."""
    _check(cancelled)
    if not manual_frames.required(item):
        manual_frames.references(item)
        return item
    data = item["data"]
    if (type(data) is not bytes or not data or len(data) + sum(map(len, item.get("related", {}).values())) > 32 << 20
            or fingerprint(data) != item["digest"]):
        raise ValueError("封存原件为空、超过 32 MiB 或与摘要不符")
    reader = item.get("_frames")
    if reader is None and job["action"] == "import" and "frameSet" not in item:
        reader = queued(intake, job, i, item) or _prepare(intake, job, i, item, cancelled)
        item.update(frameSet=reader.manifest, _frames=reader)
    if reader is None or reader.manifest != item.get("frameSet"):
        raise ValueError("录入资料缺少对应的封存画面")
    manual_frames.references(item)
    return item


def _png(store, version, path, location, digest):
    with database.reader(store) as db:
        row = db.execute(
            "SELECT b.data FROM manual_frames f JOIN blobs b ON b.sha256=f.digest "
            "WHERE f.version=? AND f.path=? AND f.location=? AND f.digest=? "
            "AND length(b.data) BETWEEN 1 AND 16777216", (version, path, location, digest),
        ).fetchone()
    if row is None:
        raise ValueError("版本中的封存画面缺失或已变化")
    return row[0]


def read(db: sqlite3.Connection, version: int, path: str, item: dict) -> Reader | None:
    manual_frames.check(db, version, path, item)
    if "frameSet" not in item:
        return None
    store = next(file for _, name, file in db.execute("PRAGMA database_list") if name == "main")
    return Reader(item["frameSet"], partial(_png, Path(store), version, path))


def open_reader(repository, item: dict) -> Reader | None:
    with database.reader(repository.path) as db:
        _, version = catalog.selection(db, item["version"], item["revision"])
        return read(db, version, f"Knowledge/{item['id']}.md", item)


def for_pair(db: sqlite3.Connection, item: dict) -> Reader | None:
    """Internal veto recovery only. Includes withdrawn versions and cannot grant a preview."""
    if "frameSet" not in item:
        return None
    manual_frames.references(item)
    path = f"Knowledge/{item['id']}.md"
    for version, manifest in db.execute(
        "SELECT d.version,json_extract(d.source,'$.knowledge.frameSet') FROM documents d "
        "JOIN versions v ON v.id=d.version WHERE d.path=? AND d.section='Knowledge' "
        "AND v.confirmed=1 AND json_extract(d.source,'$.knowledge.digest')=? "
        "ORDER BY d.version DESC", (path, item["digest"]),
    ):
        if manifest and json.loads(manifest) == item["frameSet"]:
            return read(db, version, path, item)
    raise ValueError("已发布版本中没有对应的封存画面")


def put(store: Path, item: dict, cancelled=None) -> None:
    """Stage one bounded batch of unique PNGs at a time, checking every occurrence."""
    refs = manual_frames.references(item)
    if not refs:
        return
    reader = item.get("_frames")
    if reader is None or reader.manifest != item["frameSet"]:
        raise ValueError("封存画面与发布清单不匹配")

    def blobs():
        seen = set()
        for location, digest in refs:
            _check(cancelled)
            blob = originals.Blob(reader.png(location))
            if blob.digest != digest:
                raise ValueError("封存画面摘要与发布清单不符")
            if digest not in seen:
                seen.add(digest)
                yield blob

    originals.put_blobs(store, blobs(), cancelled)


def stage(db: sqlite3.Connection, version: int, path: str, item: dict) -> None:
    db.executemany("INSERT INTO manual_frames VALUES(?,?,?,?)", (
        (version, path, location, digest) for location, digest in manual_frames.references(item)
    ))


def _validate_png(data: bytes, page: bool) -> None:
    """Verify chunks, CRCs and bounded decompression without loading Qt on a full import."""
    from .knowledge_motion import _pngs

    w, h = _size(data, page=page)
    chunks, = _pngs(data, 1, (w, h), lambda: None)
    # The Qt writer may add a single 9-byte resolution record immediately after IHDR.
    extra = len(data) - sum(map(len, chunks))
    if extra and (extra != 21 or not data.startswith(b"\0\0\0\tpHYs", 33)):
        raise ValueError("封存画面含有多余的数据块")
    stride = 1 + w * (3 if data[25] == 2 else 4)
    remaining = h * stride
    stream = zlib.decompressobj()
    try:
        for block in chunks[2:-1]:
            pending = block[8:-4]
            while pending:
                output = stream.decompress(pending, 1 << 20)
                # Each RGB/RGBA scanline starts with one of the five PNG filter codes.
                if any(code > 4 for code in output[remaining % stride::stride]):
                    raise ValueError("封存画面像素行的过滤方式无效")
                remaining -= len(output)
                if remaining < 0 or stream.unused_data:
                    raise ValueError("封存画面的像素数据超限")
                pending = stream.unconsumed_tail
    except zlib.error as error:
        raise ValueError("封存画面像素损坏") from error
    if remaining or not stream.eof:
        raise ValueError("封存画面的像素数据不完整")


def validate(db: sqlite3.Connection, version: int | None = None, *, full=False) -> None:
    """Validate both directions, including references outside the manual section."""
    selected = " AND version=?" if version is not None else ""
    args = (version,) if version is not None else ()
    if db.execute("SELECT 1 FROM manual_frames LEFT JOIN documents USING(version,path) "
                  "WHERE section IS NOT 'Knowledge'" + selected + " LIMIT 1", args).fetchone():
        raise ValueError("封存画面只能关联录入资料")
    for v, path, section, source in db.execute(
        "SELECT version,path,section,source FROM documents WHERE "
        "(section='Knowledge' OR json_type(source,'$.knowledge.frameSet') IS NOT NULL "
        "OR json_type(source,'$.frameSet') IS NOT NULL)" + selected, args,
    ):
        record = json.loads(source)
        if section != "Knowledge" or record.get("sourceKind") != "manual":
            raise ValueError("官网资料不能包含录入画面声明")
        manual_frames.check(db, v, path, record["knowledge"])
    if full:
        for data, page in db.execute(
            "SELECT b.data,f.page FROM (SELECT digest,max(location NOT LIKE '% 总览') AS page "
            "FROM manual_frames WHERE 1" + selected + " GROUP BY digest) f JOIN blobs b ON b.sha256=f.digest", args,
        ):
            _validate_png(data, page)
