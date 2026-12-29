"""Map verified presentation order to offline Impress rasters for one upload."""

from __future__ import annotations

from collections import deque
from concurrent.futures import CancelledError
from io import BytesIO
import json
from pathlib import Path
import posixpath
import re
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree

from . import conversion_sandbox
from .knowledge_files import _MAX_FRAGMENTS, _open_pdf, _render
from .knowledge_images import png_bytes
from .knowledge_ooxml import MIME, PACKAGE, PPT, REL, TYPES, _MAX_PIXELS_TOTAL, crop_box, cropped, require, visible
from .knowledge_office import _MAIN, _REL, open_package


SLIDE_POLICY = "pptx-visible-v1"
LIBREOFFICE_VERSION = "26.2.7.3"
_PRESENTATION = _MAIN[".pptx"]
_FILTER = {k: {"type": "boolean", "value": "false"} for k in ("ExportHiddenSlides", "ExportNotesPages")}
_EXPORT = ("--convert-to", "pdf:impress_pdf_Export:" + json.dumps(_FILTER), "--outdir", "{outdir}", "{input}")
_IMPLICIT = {REL + k for k in ("slideLayout", "slideMaster", "tableStyles", "theme", "themeOverride")}
_SKIP = {PPT + tag for tag in ("notesMasterIdLst", "handoutMasterIdLst", "custShowLst", "extLst")}
_PARTS = {
    "slide": "presentationml.slide",
    "slideLayout": "presentationml.slideLayout",
    "slideMaster": "presentationml.slideMaster",
    "tableStyles": "presentationml.tableStyles",
    "theme": "theme",
    "themeOverride": "themeOverride",
    "chart": "drawingml.chart",
}


def visible_slides(package, root):
    """Assign physical numbers before filtering. Neither ZIP nor part name order is meaningful."""
    require(len(root.findall(PPT + "sldIdLst")) == 1)
    seen, ids, pages = set(), set(), []
    for number, entry in enumerate(root.find(PPT + "sldIdLst"), 1):
        identity = entry.get("id", "")
        path = package.checked.target(_PRESENTATION, entry.get(_REL + "id"), "slide")
        require(entry.tag == PPT + "sldId" and re.fullmatch("[1-9][0-9]{0,9}", identity)
                and 256 <= int(identity) < 2 ** 31 and identity not in ids
                and path.startswith("ppt/slides/") and path not in seen, "演示文稿页码重复或无效")
        ids.add(identity)
        seen.add(path)
        if package.checked.slides[path]:
            pages.append((number, path))
    require(0 < len(pages) <= _MAX_FRAGMENTS, "演示文稿缺少可见页面或超过页数限制")
    return pages


def _xml(root):
    return etree.tostring(root, encoding="UTF-8", xml_declaration=True)


def _links(archive, owner, refs):
    if not refs:
        return
    folder, name = posixpath.split(owner)
    root = etree.Element(PACKAGE + "Relationships", nsmap={None: PACKAGE[1:-1]})
    for key, (role, path) in refs.items():
        etree.SubElement(root, PACKAGE + "Relationship", Id=key, Type=role,
                         Target=posixpath.relpath(path, folder or "."))
    archive.writestr(posixpath.join(folder, "_rels", name + ".rels"), _xml(root))


def _crops(package, owner, part, archive, types):
    """Each use of the same photo can reveal a different rectangle."""
    variants = {}
    for blip in part.iter("{*}blip"):
        if not (cuts := crop_box(blip)):
            continue
        original = package.checked.target(owner, blip.get(_REL + "embed"), "image")
        png = cropped(package.read(original), cuts)
        key = f"vaiCrop{len(archive.filelist)}"
        path = f"ppt/media/{key}.png"
        require(key not in package.checked.relations[owner] and path not in package.checked.types)
        variants[key] = REL + "image", path
        blip.set(_REL + "embed", key)
        parent = blip.getparent()
        parent.remove(parent.find("{*}srcRect"))
        etree.SubElement(types, TYPES + "Override", PartName="/" + path, ContentType="image/png")
        archive.writestr(path, png)
        require(len(archive.filelist) <= 1024 and sum(e.file_size for e in archive.filelist) <= 64 << 20,
                "演示文稿裁切图展开超限")
    return variants


def _dependencies(checked, owner, root, selected, variants):
    """Retain displayed resources and implicit layout dependencies only."""
    refs = checked.relations.get(owner, {})
    required = {key for key, (role, _) in refs.items() if role in _IMPLICIT}
    for node in root.iter():
        for key, value in node.attrib.items():
            if key.startswith(_REL) and value and value not in variants:
                required.add(value)
                if key == _REL + "embed":
                    checked.target(owner, value, "image")
    chosen = {}
    for key in sorted(required):
        role, path = refs[key]
        kind = role.removeprefix(REL)
        if kind == "image":
            require(path in checked.images)
        else:
            require(kind in _PARTS and checked.types[path] == MIME + _PARTS[kind] + "+xml",
                    "演示文稿含不受支持的非静态部件")
            if kind == "slide":
                require(owner == _PRESENTATION and path in selected)
        chosen[key] = role, path
    return chosen


def _visible_copy(package, root, pages):
    # Never pass the original ZIP to Impress. Remove the hidden sources before
    # walking the live graph so their notes, images and caches cannot be loaded.
    selected = {path for _, path in pages}
    group = root.find(PPT + "sldIdLst")
    for entry in list(group):
        if package.checked.target(_PRESENTATION, entry.get(_REL + "id"), "slide") not in selected:
            group.remove(entry)
    for node in list(root):
        if node.tag in _SKIP:
            root.remove(node)

    out = BytesIO()
    types = etree.Element(TYPES + "Types", nsmap={None: TYPES[1:-1]})
    etree.SubElement(types, TYPES + "Default", Extension="rels",
                     ContentType="application/vnd.openxmlformats-package.relationships+xml")
    with ZipFile(out, "w", ZIP_DEFLATED) as archive:
        _links(archive, "", {"main": (REL + "officeDocument", _PRESENTATION)})
        pending = deque([_PRESENTATION])
        seen = set()
        while pending:
            path = pending.popleft()
            if path in seen:
                continue
            seen.add(path)
            etree.SubElement(types, TYPES + "Override", PartName="/" + path,
                             ContentType=package.checked.types[path])
            if path in package.checked.images:
                data = package.read(path)
            else:
                part = root if path == _PRESENTATION else visible(package.xml(path))
                variants = _crops(package, path, part, archive, types)
                refs = _dependencies(package.checked, path, part, selected, variants)
                _links(archive, path, refs | variants)
                pending.extend(target for _, target in refs.values())
                data = _xml(part)
            archive.writestr(path, data)
            require(out.tell() <= 32 << 20, "演示文稿可见内容过大")
        require(selected <= seen)
        archive.writestr("[Content_Types].xml", _xml(types))
        require(len(archive.filelist) <= 1024 and sum(e.file_size for e in archive.filelist) <= 64 << 20,
                "演示文稿可见内容展开超限")
    return out.getvalue()


def iter_frames(name, data, cancelled=None, *, tools: Path):
    """Stream sanitized PNGs. Text and table evidence always come from the source XML."""
    require(name.lower().endswith(".pptx"))
    with open_package(".pptx", data, manual=True, cancelled=cancelled) as package:
        root = package.xml(_PRESENTATION)
        pages = visible_slides(package, root)
        source = _visible_copy(package, root, pages)
    pdf = conversion_sandbox.run_converter("soffice", _EXPORT, source=source, suffix=".pptx",
                                           tools=tools, output="input.pdf", cancelled=cancelled)
    with _open_pdf(pdf, limit=_MAX_FRAGMENTS) as document:
        require(document.pageCount() == len(pages), "演示文稿可见页数与导出页数不符")
        total = 0
        for index, (number, _) in enumerate(pages):
            if cancelled and cancelled():
                raise CancelledError
            image = _render(document, index, native=True)
            total += image.width() * image.height()
            require(total <= _MAX_PIXELS_TOTAL, "演示文稿整页累计像素超限")
            png = png_bytes(image)
            del image
            if cancelled and cancelled():
                raise CancelledError
            yield {"page": number, "png": png}
