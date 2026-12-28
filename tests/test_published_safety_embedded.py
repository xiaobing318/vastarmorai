"""Review restrictions follow one XML occurrence across slide renderings."""

from copy import deepcopy

import pytest

from tests.evidence_fixtures import reviewed
from tests.scenario_fixtures_office import _Package, _PNS, _chart, _shape, _tree
from tests.test_knowledge_frames import _item
from tests.test_knowledge_published_safety import _limit
from tests.test_knowledge_store import _ID, _OTHER, _PATH, _publish, _request, repo
from tests.test_manual_preview_frames import _png
from tests.test_materials_portable import _export
from tests.test_review_manual import _begin, _view
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import (
    knowledge_decisions, knowledge_files, knowledge_frames, knowledge_store, portable, review_manual,
)
from vastarmorai_service_manager.materials_sync.knowledge_projection import layout_id
from vastarmorai_service_manager.materials_sync.knowledge_understand import extract
from vastarmorai_service_manager.materials_sync.pipeline.contracts import Position
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.materials_sync.schema import fingerprint


_CLAIM = "散热器为双风扇"
_PICTURE = "幻灯片 1 插图 1 总览"


def _deck(width=40, *, note=False):
    main = "ppt/presentation.xml"
    deck = _Package(main)
    deck.part(main, "presentationml.presentation.main", f'<p:presentation {_PNS}><p:sldIdLst>'
              '<p:sldId id="256" r:id="s1"/><p:sldId id="257" r:id="s2"/></p:sldIdLst>'
              '<p:sldSz cx="9144000" cy="6858000"/></p:presentation>')
    deck.links(main, ("s1", "slide", "slides/slide1.xml"), ("s2", "slide", "slides/slide2.xml"))
    deck.files["ppt/media/fan.png"] = _png(width)
    # One physical PNG is referenced twice on the first slide and once on its sibling.
    for page in (1, 2):
        path = f"ppt/slides/slide{page}.xml"
        pictures = "".join(
            f'<p:pic><p:nvPicPr><p:cNvPr id="{n + 2}" name="风扇"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>'
            '<p:blipFill><a:blip r:embed="fan"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{n * 2000000}" y="0"/><a:ext cx="1500000" cy="1500000"/>'
            '</a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
            for n in range(3 - page))
        links = [("fan", "image", "../media/fan.png")]
        if note and page == 1:
            graphic = _chart(deck, "ppt", "样例设备", 37, 52)
            chart = "ppt/charts/chart1.xml"
            deck.files[chart] = deck.files[chart].replace(b" / FPS", b" FPS")
            links.append(("chart", "chart", "../charts/chart1.xml"))
            pictures = _shape(4, _CLAIM) + pictures + f"<p:graphicFrame>{graphic}</p:graphicFrame>"
        deck.part(path, "presentationml.slide", f'<p:sld {_PNS}>{_tree(pictures)}</p:sld>')
        deck.links(path, *links)
    return deck.finish()


def _issue(repository, width, *, original=None, duplicate=False):
    data = original or _deck()
    item = dict(_request(repository, data=data), name="风扇.pptx", related={}, hasVisual=True, fragments=[])
    pages = {"幻灯片 1 整页": _png(40), "幻灯片 2 整页": _png(width)}
    frames = [dict(page=n, location=label, digest=fingerprint(png)) for n, (label, png) in enumerate(pages.items(), 1)]
    manifest = item["frameSet"] = dict(source=item["digest"], policy="pptx-visible-v1", frames=frames,
                                      tools=dict(qtPdf="6.12", libreoffice="26.2"))
    reader = item["_frames"] = knowledge_frames.Reader(manifest, lambda label, _: pages[label])
    source = item["name"], data
    outline = list(knowledge_files.iter_fragments(*source, outline=True, outline_text=True, manual=True, frames=reader))
    layout = item["skipLayout"] = layout_id(item["digest"], [], outline, reader)
    views = list(knowledge_files.iter_fragments(*source, manual=True, frames=reader))
    images = [part for part in views if part["image"]]
    assert [part["location"] for part in images] == [_PICTURE, "幻灯片 1 插图 2 总览", "幻灯片 1 整页",
                                                     "幻灯片 2 插图 1 总览", "幻灯片 2 整页"]
    assert images[0]["image"] == images[1]["image"] == images[3]["image"]
    for i, view in enumerate(views):
        image = bool(view["image"])
        facts = [_CLAIM] if image else extract(view)["candidates"]
        item["fragments"].append(dict(location=view["location"], owner=_ID, visual=image, text=view["text"], records=[],
                                      literalCount=0 if image else len(facts), candidates=facts, facts=facts, approved=facts,
                                      automatic=facts, rows=[0] * len(facts), pending=[], safety="allowed",
                                      channels=dict(image=image, text=bool(view["text"]), records=False),
                                      inputDigest=Position("knowledge", layout, i, _ID).fingerprint([view])))
    reviewed(item)
    if duplicate:
        item["fragments"].append(deepcopy(item["fragments"][0]))
    _publish(repository, item)
    return knowledge_store.entry(repository, _ID)


def _check(repository, verdict, version=None):
    item = repository.sources(version)[_PATH]["knowledge"]
    assert database.pair_stamp(item) == item["stamp"]
    public = repository.snapshot(version).knowledge[_ID]["fragments"]
    for part, issued in zip(item["fragments"], public, strict=True):
        if part["location"] == _PICTURE:
            assert part["safety"] == verdict and not issued.get("facts")
        else:
            assert part["safety"] == "allowed" and issued["facts"] == [_CLAIM]


@pytest.mark.parametrize("verdict", ["blocked", "unknown"])
@pytest.mark.parametrize("operation", ["query", "rollback", "reread", "single", "duplicate"])
def test_unsafe_picture_does_not_return_when_another_slide_changes(repo, tmp_path, verdict, operation):
    prior = _issue(repo, 42, duplicate=operation == "duplicate")
    version = repo.head().active
    current = _issue(repo, 40)
    assert prior["digest"] == current["digest"] and prior["skipLayout"] != current["skipLayout"]
    assert prior["frameSet"]["frames"][0] == current["frameSet"]["frames"][0]
    first = _view(repo)[0]
    assert "guide" in first["choices"]
    key = first["itemId"]
    plan = _begin(repo, {key: "guide"})
    assert review_manual.fragment(repo, plan, key)["location"] == _PICTURE
    review_manual.unsafe(repo, plan, key, verdict)
    _check(repo, verdict)
    if operation in ("query", "duplicate"):
        return _check(repo, verdict, version)
    if operation == "rollback":
        repo.rollback(version)
    elif operation == "reread":
        _issue(repo, 44)
    else:
        path = _export(repo, tmp_path / "single", version)
        portable.prepare_import(path, None, sha256=portable.inspect_file(path).sha256)
        repo = Repository(path)
        repo.initialize(tmp_path / "unused")
    _check(repo, verdict)
    assert knowledge_store.original(repo, _ID)[0] == _deck()


def test_only_the_same_original_can_inherit_the_issued_picture_limit(repo):
    original = _issue(repo, 40)
    key = _view(repo)[0]["itemId"]
    review_manual.unsafe(repo, _begin(repo, {key: "guide"}), key, "blocked")
    changed = _issue(repo, 42, original=_deck(43))
    assert changed["id"] == original["id"] and changed["digest"] != original["digest"]
    assert all(part["safety"] == "allowed" for part in changed["fragments"])
    _issue(repo, 44)
    _check(repo, "blocked")


def _pair(extension="pptx"):
    # The fixture's slide deck contains only visible slides 2 and 4.
    return dict(_item(extension), id=_ID, dataset="演示资料", relatedDigests=[],
                skipLayout="1" * 64, fragments=[])


def test_issued_crop_covers_one_embedded_animation_frame_and_every_repeat():
    original = _pair()
    picture = "幻灯片 2 插图 1 第 2 帧"
    original["skipDetails"] = [dict(location=picture + " 局部 0,0,20,20", safety="unknown")]
    limits = knowledge_decisions.PublishedSafety(None)
    assert limits.add(original)
    target = _pair()
    target["skipLayout"] = "2" * 64
    target["frameSet"]["frames"][0]["digest"] = "d" * 64
    target["fragments"] = [dict(location=label, safety="allowed") for label in (
        picture + " 总览", picture + " 局部 10,10,30,30", picture + " 总览",
        "幻灯片 2 插图 1 第 1 帧 总览", "幻灯片 2 插图 2 第 2 帧 总览", "幻灯片 2 整页",
        "幻灯片 4 插图 1 第 2 帧 总览")]
    for change in (dict(id=_OTHER), dict(dataset="同名资料"), dict(name="另一份.pptx"),
                   dict(relatedDigests=[dict(name="附件.png", digest="a" * 64)])):
        assert not limits.missing(dict(target, **change))
    assert limits.apply(target)
    assert [part["safety"] for part in target["fragments"]] == ["unknown"] * 3 + ["allowed"] * 4
    original["skipDetails"][0]["safety"] = "blocked"
    assert limits.add(original) and limits.apply(target)
    assert [part["safety"] for part in target["fragments"]] == ["blocked"] * 3 + ["allowed"] * 4
    assert not limits.apply(target)


@pytest.mark.parametrize("extension", ["pptx", "pdf", "gif", "mp4", "webm"])
def test_only_canonical_pictures_on_a_sealed_presentation_page_can_match(extension):
    original = _pair(extension)
    label = "幻灯片 2 插图 1 总览"
    original["fragments"] = [dict(part, safety="blocked") for part in (
        dict(location=_PICTURE), dict(location=label, owner=_OTHER), dict(location=label, url="unrelated"),
        dict(location="幻灯片 2 插图 1"), dict(location="幻灯片 2 插图 0 总览"))]
    if extension != "pptx":
        original["fragments"].append(dict(location=label, safety="blocked"))
    limits = knowledge_decisions.PublishedSafety(None)
    assert limits.add(original)
    target = _pair(extension)
    target.update(skipLayout="2" * 64, fragments=[dict(location=p["location"], safety="allowed")
                                                 for p in original["fragments"]])
    assert not limits.missing(target)


def test_unverified_original_does_not_seed_a_published_limit():
    original = _pair()
    original["fragments"] = [dict(location="幻灯片 2 插图 1 总览", safety="blocked")]
    original["frameSet"]["source"] = "f" * 64
    limits = knowledge_decisions.PublishedSafety(None)
    with pytest.raises(ValueError, match="原件"):
        limits.add(original)
    assert not limits


@pytest.mark.parametrize("label", ["幻灯片 1", "幻灯片 1 图表 3"])
def test_original_slide_text_remains_blocked_across_another_page_rendering(repo, label):
    data = _deck(note=True)
    earlier = _issue(repo, 42, original=data)
    public = repo.snapshot().knowledge[_ID]["fragments"]
    index, = [i for i, row in enumerate(public) if row["location"] == label]
    assert public[index]["facts"] and not public[index]["visual"]
    _issue(repo, 40, original=data)
    held = _limit(repo.sources()[_PATH]["knowledge"], index)
    source = knowledge_store._source(held)
    parent = repo.head().active
    version = repo.stage(parent, {_PATH: database.pair_raw(held)}, sources={_PATH: source})
    repo.activate(version, parent)
    for selected in (version, earlier["version"]):
        parts = repo.snapshot(selected).knowledge[_ID]["fragments"]
        assert not parts[index].get("facts")
        for i, part in enumerate(parts):
            if i != index:
                assert part["facts"] == public[i]["facts"]


def test_only_the_same_verified_slide_text_and_occurrence_inherit_a_limit():
    label = "幻灯片 2 表 1 行 2–4 第 1 段"
    part = dict(location=label, visual=False, text=_CLAIM, owner=_ID, safety="allowed")
    limits = knowledge_decisions.PublishedSafety(None)
    assert limits.add(dict(_pair(), fragments=[dict(part, safety="unknown")]))
    target = dict(_pair(), skipLayout="2" * 64)
    for change in (dict(owner=_OTHER), dict(text="修订后的内容"), dict(visual=True), dict(text="")):
        assert not limits.missing(dict(target, fragments=[dict(part, **change)]))
    target["fragments"] = [dict(part, location=name) for name in (
        label, label.replace("表 1", "表 2"), label.replace("1 段", "2 段"), label.replace("片 2", "片 4"),
        "幻灯片 2", "幻灯片 2 图表 1")]
    assert limits.apply(target)
    assert [p["safety"] for p in target["fragments"]] == ["unknown"] + ["allowed"] * 5
