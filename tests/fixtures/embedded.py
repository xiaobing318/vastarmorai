"""Embedded artwork and its publication restrictions."""
from copy import deepcopy

from tests.evidence_fixtures import reviewed
from tests.fixtures.layout import _png
from tests.fixtures.manual_store import _ID, _PATH, _publish, _request
from tests.office_inputs import chart, pptx

from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_frames, knowledge_store
from vastarmorai_service_manager.materials_sync.knowledge_projection import layout_id
from vastarmorai_service_manager.materials_sync.knowledge_understand import extract
from vastarmorai_service_manager.materials_sync.pipeline.contracts import Position
from vastarmorai_service_manager.materials_sync.schema import fingerprint


_CLAIM = "图片上有一个矩形"
_PICTURE = "幻灯片 1 插图 1 总览"


def _deck(width=40, *, note=False):
    # 两页指向同一图片部件，首页的两次引用必须有各自的位置。
    image = _png(width)
    pictures = {1: (image, image), 2: image}
    if not note:
        return pptx("", "", pictures=pictures)

    def cell(text):
        return f"<a:tc><a:txBody><a:p><a:r><a:t>{text}</a:t></a:r></a:p></a:txBody></a:tc>"

    table = (f'<a:tbl><a:tr>{cell("列名")}{cell("读数")}</a:tr>'
             f'<a:tr>{cell("甲")}{cell("1234 ms")}</a:tr></a:tbl>')
    return pptx(_CLAIM, "", pictures=pictures, tables={1: table}, charts={1: chart(("甲", 1), ("乙", 2))})


def _prepared(repository, width, data):
    item = dict(_request(repository, data=data), name="重复图片.pptx", related={}, hasVisual=True, fragments=[])
    pages = {"幻灯片 1 整页": _png(40), "幻灯片 2 整页": _png(width)}
    frames = [dict(page=n, location=label, digest=fingerprint(png)) for n, (label, png) in enumerate(pages.items(), 1)]
    manifest = item["frameSet"] = dict(source=item["digest"], policy="pptx-visible-v1", frames=frames,
                                      tools=dict(qtPdf="6.12", libreoffice="26.2"))
    item["_frames"] = knowledge_frames.Reader(manifest, lambda label, _: pages[label])
    return item


def _issue(repository, width, *, original=None, duplicate=False, gap=""):
    item = _prepared(repository, width, original or _deck())
    source = item["name"], item["data"]
    reader = item["_frames"]
    outline = list(knowledge_files.iter_fragments(*source, outline=True, outline_text=True, manual=True, frames=reader))
    layout = item["skipLayout"] = layout_id(item["digest"], [], outline, reader)
    views = list(knowledge_files.iter_fragments(*source, manual=True, frames=reader))
    images = [part for part in views if part["image"]]
    assert [part["location"] for part in images] == [_PICTURE, "幻灯片 1 插图 2 总览", "幻灯片 1 整页",
                                                     "幻灯片 2 插图 1 总览", "幻灯片 2 整页"]
    assert images[0]["image"] == images[1]["image"] == images[3]["image"]
    for i, view in enumerate(views):
        if view["location"] == gap:
            item.update(skipped=[gap], skipDetails=[dict(location=gap, reason="missing", attempts=3, safety="blocked")])
            continue
        image = bool(view["image"])
        extracted = extract(view)
        facts = [_CLAIM] if image else extracted["candidates"]
        item["fragments"].append(dict(location=view["location"], owner=_ID, visual=image, text=view["text"], records=[],
                                      literalCount=0 if image else len(facts), candidates=facts, facts=facts, approved=facts,
                                      automatic=facts, rows=[0] if image else extracted["rows"], pending=[], safety="allowed",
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
