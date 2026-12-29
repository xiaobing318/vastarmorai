"""Manual slide and frame restrictions across layout changes."""
import pytest

from tests.evidence_fixtures import reviewed
from tests.fixtures.export import _export
from tests.fixtures.manual_review import _CLAIM, _begin, _view
from tests.fixtures.manual_store import _DOC, _ID, _KEY, _PATH, _publish, _request
from tests.office_inputs import pptx

from vastarmorai_service_manager.materials_sync import (
    knowledge_files, knowledge_frames, knowledge_images, knowledge_store, portable, review_manual,
)
from vastarmorai_service_manager.materials_sync.knowledge_projection import layout_id
from vastarmorai_service_manager.materials_sync.pipeline.contracts import Position
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.materials_sync.schema import fingerprint


def _deny(repo, verdict):
    first, second = _view(repo)
    assert first["itemId"] != second["itemId"] and "guide" in first["choices"]
    uid = first["itemId"]
    review_manual.unsafe(repo, _begin(repo, {uid: "guide"}), uid, verdict)


def _restricted(repo, verdict, version=None):
    one, two, *duplicates = repo.snapshot(version).knowledge[_ID]["fragments"]
    assert all(not p.get("facts") for p in [one, *duplicates])
    assert two["facts"] == [_CLAIM]
    one, two, *duplicates = repo.sources(version)[_PATH]["knowledge"]["fragments"]
    assert all(p["safety"] == verdict and not p.get("automatic") for p in [one, *duplicates])
    assert two["safety"] == "allowed"


def _refuse_replacement(repo, path):
    files = (repo.path, repo.path.with_suffix(".registration.json"), path)
    before = [p.read_bytes() for p in files]
    with pytest.raises(ValueError, match="无法对应"):
        portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    assert [p.read_bytes() for p in files] == before


def _slides():
    return pptx("", "")


def _issue(repository, widths, first=(_CLAIM,), *, replacement=None, unverified=False, ambiguous=False):
    data = _slides()
    item = dict(_request(repository, data=data), name="两页.pptx", related={}, hasVisual=True, fragments=[])
    if replacement:
        assert replacement["data"] == data
        item.update(replacement)
    pages = {f"幻灯片 {n} 整页": _png(width) for n, width in enumerate(widths, 1)}
    frames = [dict(location=label, page=i, digest=fingerprint(png)) for i, (label, png) in enumerate(pages.items(), 1)]
    manifest = item["frameSet"] = dict(source=item["digest"], policy="pptx-visible-v1",
                                      tools=dict(qtPdf="6.12", libreoffice="26.2"), frames=frames)
    reader = item["_frames"] = knowledge_frames.Reader(manifest, lambda label, _: pages[label])
    source = item["name"], data
    layout = list(knowledge_files.iter_fragments(*source, outline=True, outline_text=True, manual=True, frames=reader))
    binding = item["skipLayout"] = layout_id(item["digest"], [], layout, reader)
    for i, view in enumerate(knowledge_files.iter_fragments(*source, manual=True, frames=reader)):
        assert view["image"] and view["location"] == frames[i]["location"]
        facts = [_CLAIM] if i else list(first)
        item["fragments"].append(dict(location=view["location"], owner=_ID, visual=True, text="", records=[],
                                      literalCount=0, candidates=facts, approved=facts, facts=facts,
                                      automatic=facts, pending=[], rows=[0] * len(facts), safety="allowed",
                                      channels=dict(image=True, text=False, records=False),
                                      inputDigest=Position("knowledge", binding, i, _ID).fingerprint([view])))
    reviewed(item)
    if ambiguous:
        item["fragments"].append(item["fragments"][0].copy())
    if unverified:
        part = item["fragments"][0]
        part.update(facts=[], approved=[], automatic=[], pending=part["candidates"], proofs=[])
        del part["witnesses"]
    _publish(repository, item)
    return knowledge_store.entry(repository, _ID)


def _incoming(tmp_path, widths, single, *, old=None, first=(_CLAIM,)):
    seed = tmp_path / "seed"
    (seed / _KEY).parent.mkdir(parents=True)
    (seed / _KEY).write_text(_DOC, encoding="utf-8")
    source = Repository(tmp_path / "source/materials.sqlite3")
    source.initialize(seed)
    if old:
        _issue(source, old)
    item = _issue(source, widths, first)
    path = _export(source, tmp_path / "stage", source.head().active if single else None)
    return item, path


def _png(width=40):
    from PySide6.QtGui import QImage

    canvas = QImage(width, 12, QImage.Format.Format_RGB32)
    canvas.fill(0xFF67102D)
    return knowledge_images.png_bytes(canvas)
