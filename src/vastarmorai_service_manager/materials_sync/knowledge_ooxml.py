"""Validate the whole package before interpreting an uploaded Office document."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil
import posixpath
import re
from stat import S_ISLNK
from urllib.parse import unquote

from lxml import etree

from .knowledge_images import _MAX_PIXELS, _RASTER, image_fragments, png_bytes

_BASE = "http://schemas.openxmlformats.org/"
REL = _BASE + "officeDocument/2006/relationships/"
PACKAGE = "{" + _BASE + "package/2006/relationships}"
TYPES = "{" + _BASE + "package/2006/content-types}"
WORD = "{" + _BASE + "wordprocessingml/2006/main}"
SHEET = "{" + _BASE + "spreadsheetml/2006/main}"
PPT = "{" + _BASE + "presentationml/2006/main}"
MIME = "application/vnd.openxmlformats-officedocument."
_MAIN = {
    "word/document.xml": (WORD + "document", "wordprocessingml.document.main"),
    "xl/workbook.xml": (SHEET + "workbook", "spreadsheetml.sheet.main"),
    "ppt/presentation.xml": (PPT + "presentation", "presentationml.presentation.main"),
}
_ACTIVE = re.compile(r"vba|macro|activex|oleobject|external(link|reference)|(?:^|/)embeddings/", re.I)
_BAD_PATH = re.compile(r"[:\\?#%\x00-\x1f]|//|^/|(?:^|/)\.{1,2}(?:/|$)")
_MAX_PIXELS_TOTAL = 256_000_000


def require(valid, message="Office 文件结构或部件引用无效"):
    if not valid:
        raise ValueError(message)


def enabled(value, default=False):
    if value is None:
        return default
    require(value in {"true", "false", "1", "0", "on", "off"})
    return value in {"true", "1", "on"}


def _image_pixels(data, mime):
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QImageReader

    from .assets import _mime
    from .knowledge_images import IMAGE_TYPES, _png

    fmt = _mime("", data)
    require(fmt == mime and fmt.removeprefix("image/") in IMAGE_TYPES.values(),
            "Office 嵌图格式不受支持或与声明不符")
    if fmt == "image/png":
        data, _ = _png(data)
    with _RASTER:
        source = QBuffer()
        source.setData(data)
        source.open(QIODevice.OpenModeFlag.ReadOnly)
        try:
            reader = QImageReader(source, fmt.removeprefix("image/").encode())
            reader.setAutoDetectImageFormat(False)
            size = reader.size()
            area = size.width() * size.height()
            require(not size.isEmpty() and max(size.width(), size.height()) <= 32768 and area <= _MAX_PIXELS,
                    "Office 嵌图尺寸无效或超限")
            require(not reader.supportsAnimation() or reader.imageCount() == 1, "Office 只支持静态嵌图")
            return area
        finally:
            source.close()


def _types(archive, types):
    require(types.tag == TYPES + "Types")
    defaults, overrides = {}, {}
    for entry in types:
        mime = entry.get("ContentType", "")
        require(mime and not _ACTIVE.search(mime), "Office 文档包含宏、控件或外部引用")
        if entry.tag == TYPES + "Default":
            ext = entry.get("Extension", "").lower()
            require(ext and ext not in defaults)
            defaults[ext] = mime
        else:
            part = entry.get("PartName", "")
            require(entry.tag == TYPES + "Override" and part.startswith("/"))
            path = unquote(part[1:], errors="strict")
            require(path in archive.NameToInfo and path not in overrides)
            overrides[path] = mime
    result = {}
    for entry in archive.infolist():
        path = entry.filename
        require(path == entry.orig_filename and not S_ISLNK(entry.external_attr >> 16)
                and not _BAD_PATH.search(path) and not _ACTIVE.search(path),
                "Office 部件路径无效或包含外部引用、嵌入程序")
        if entry.is_dir() or path == "[Content_Types].xml":
            continue
        mime = overrides.get(path, defaults.get(path.rpartition(".")[2].lower()))
        require(mime)
        result[path] = mime
    return result


def _relationships(path, root, types):
    parent, folder = posixpath.split(posixpath.dirname(path))
    require(folder == "_rels" and root.tag == PACKAGE + "Relationships")
    owner = posixpath.join(parent, posixpath.basename(path)[:-5])
    require(owner in types if owner else path == "_rels/.rels")
    refs = {}
    for link in root:
        key, role = link.get("Id"), link.get("Type", "")
        require(link.tag == PACKAGE + "Relationship" and key and key not in refs and role)
        require(link.get("TargetMode", "Internal") == "Internal" and not _ACTIVE.search(role),
                "Office 文档包含宏或外部引用，请移除并核对原件")
        target = unquote(link.get("Target", ""), errors="strict")
        # Resolve '..' relative to the owner. Normalizing an absolute path
        # first would mask an attempted traversal above the package root.
        require(target and not re.search(r"[:\\?#%\x00-\x1f]|//", target))
        candidate = target[1:] if target.startswith("/") else posixpath.join(parent, target)
        resolved = posixpath.normpath(candidate)
        require(not _BAD_PATH.search(resolved) and resolved in types, "Office 内部引用越界或缺少部件")
        refs[key] = (role, resolved)
    return owner, refs


def _passive(root, check):
    for index, node in enumerate(root.iter()):
        if index % 4096 == 0:
            check()
        name = etree.QName(node).localname
        require(name not in {"oleObj", "OLEObject", "control", "altChunk", "externalData", "externalReference",
                             "attachedTemplate", "subDoc", "webQuery", "macroSheet", "macroCommand"}
                and not node.get("macro") and not node.get("action", "").lower().startswith("ppaction://macro")
                and not node.get("{" + REL[:-1] + "}link"), "Office 文档包含控件、外部引用或宏")
        if name in {"instrText", "fldSimple"}:
            command = node.get(WORD + "instr", node.text or "")
            require(not re.search(r"\b(?:INCLUDEPICTURE|INCLUDETEXT|DDE(?:AUTO)?|LINK|HYPERLINK)\b",
                                  command, re.I), "Office 文档包含外部引用域")


def _hidden_styles(root):
    """A hidden style affects only its own users and derived styles."""
    def concealed(node):
        return any(enabled(n.get(WORD + "val"), True)
                   for n in node.iter(WORD + "vanish", WORD + "webHidden", WORD + "specVanish"))

    settings = root.find(WORD + "docDefaults")
    require(settings is None or not concealed(settings), "Word 默认文字被隐藏，请先确认可见内容")
    derived = defaultdict(list)
    hidden, defaults = set(), set()
    for style in root.findall(WORD + "style"):
        key = style.get(WORD + "styleId")
        require(key)
        if enabled(style.get(WORD + "default")):
            defaults.add(key)
        if (parent := style.find(WORD + "basedOn")) is not None:
            derived[parent.get(WORD + "val")].append(key)
        if concealed(style):
            hidden.add(key)
    queue = list(hidden)
    while queue:
        for child in derived[queue.pop()]:
            if child not in hidden:
                hidden.add(child)
                queue.append(child)
    require(hidden.isdisjoint(defaults), "Word 默认样式包含隐藏文字，请先确认可见内容")
    return hidden


def visible(root, styles=()):
    """Apply the same visibility decisions to the XML evidence and the Impress copy."""
    hidden = set()
    if styles:
        for node in root.iter(WORD + "pStyle", WORD + "rStyle", WORD + "tblStyle"):
            if node.get(WORD + "val") in styles:
                target = next(node.iterancestors(WORD + "p", WORD + "r", WORD + "tbl"), None)
                require(target is not None)
                hidden.add(target)
    for node in root.iter("{*}del", "{*}moveFrom", "{*}vanish", "{*}webHidden", "{*}specVanish",
                          "{*}docPr", "{*}cNvPr", "{*}anchor", WORD + "hidden",
                          "{*}extLst", PPT + "notes", PPT + "notesMaster", "{*}comment"):
        name = etree.QName(node).localname
        if name == "hidden":
            if not enabled(node.get(WORD + "val"), True):
                continue
            node = next(node.iterancestors(WORD + "tr"), None)
        elif name == "del" and node.getparent() is not None and node.getparent().tag == WORD + "trPr":
            node = next(node.iterancestors(WORD + "tr"), None)
        elif name in {"vanish", "webHidden", "specVanish"}:
            if not enabled(node.get(WORD + "val"), True):
                continue
            run = next(node.iterancestors(WORD + "r"), None)
            if run is None and next(node.iterancestors(WORD + "pPr"), None) is not None:
                continue  # Formatting of the paragraph mark, not the text of its runs.
            node = run
        elif name in {"docPr", "cNvPr", "anchor"}:
            if not enabled(node.get("hidden")):
                continue
            node = next(node.iterancestors("{*}sp", "{*}pic", "{*}graphicFrame", "{*}grpSp",
                                           "{*}cxnSp", "{*}drawing", "{*}contentPart"), None)
        require(node is not None and node.getparent() is not None, "Office 隐藏对象位置不明确")
        hidden.add(node)
    for node in hidden:
        node.getparent().remove(node)
    require(root.find(".//{*}AlternateContent") is None, "Office 兼容视图的可见内容不明确")
    return root


def crop_box(blip):
    """OOXML stores each cut in thousandths of a percent or as a percentage."""
    parent = blip.getparent()
    crops = parent.findall("{*}srcRect")
    if not crops:
        return None
    require(len(crops) == 1 and len(parent.findall("{*}blip")) == 1)
    cuts = []
    for edge in "ltrb":
        value = crops[0].get(edge, "0")
        require(len(value) <= 24 and re.fullmatch(r"-?[0-9]+(?:(?:\.[0-9]+)?%)?", value),
                "Office 图片裁切比例无效")
        scale = 100 if value.endswith("%") else 100_000
        # Negative values add padding beyond the source. They expose no new pixels.
        cuts.append(max(0, Fraction(value.removesuffix("%")) / scale))
    return cuts if any(cuts) else None


def cropped(data, cuts):
    """Round both edges inward, dropping any pixel partially outside the visible region."""
    _, _, render, _ = next(image_fragments(data, "图片", target="图片 总览", native=True))
    image = render(native=True)
    width, height = image.width(), image.height()
    left, top, right, bottom = (ceil(cut * size) for cut, size in zip(cuts, (width, height, width, height)))
    require(left + right < width and top + bottom < height, "Office 图片裁切后没有完整可见像素")
    return png_bytes(image.copy(left, top, width - left - right, height - top - bottom))


@dataclass
class Inspection:
    types: dict
    relations: dict = field(default_factory=dict)
    images: dict = field(default_factory=dict)
    slides: dict = field(default_factory=dict)
    hidden_styles: set = field(default_factory=set)
    pixels: int = 0

    def target(self, owner, key, kind):
        role, path = self.relations[owner][key]
        require(role == REL + kind)
        if kind == "image":
            self.pixels += self.images[path]
            require(self.pixels <= _MAX_PIXELS_TOTAL, "Office 嵌图累计像素超限")
        return path


def inspect(package, types, main):
    """Account for every part, even an unused relationship or a hidden sheet."""
    checked = Inspection(_types(package.archive, types))
    tag, kind = _MAIN[main]
    require(checked.types[main] == MIME + kind + "+xml")
    total = 0
    for path, mime in checked.types.items():
        if path.endswith(".rels"):
            owner, refs = _relationships(path, package.xml(path), checked.types)
            require(owner not in checked.relations)
            checked.relations[owner] = refs
        elif path.endswith(".xml"):
            root = package.xml(path)
            if path == main:
                require(root.tag == tag)
            if mime == MIME + "presentationml.slide+xml":
                require(root.tag == PPT + "sld" and len(root.findall(PPT + "cSld")) == 1)
                checked.slides[path] = enabled(root.get("show"), True)
            if root.tag == WORD + "styles":
                checked.hidden_styles.update(_hidden_styles(root))
            _passive(root, package.check)
        else:
            data = package.read(path)  # Check decompression and CRC, including unused assets.
            if mime.startswith("image/") and not path.startswith("docProps/"):
                checked.images[path] = _image_pixels(data, mime)
                total += checked.images[path]
                require(total <= _MAX_PIXELS_TOTAL, "Office 嵌图累计像素超限")
    mains = [path for role, path in checked.relations[""].values() if role == REL + "officeDocument"]
    require(mains == [main])
    # Selected parts get a second independently bounded read for extraction.
    package.nodes = package.read_bytes = 0
    return checked
