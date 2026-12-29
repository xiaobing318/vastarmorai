"""Identify product specifications and validate each requested workbook cell."""

from __future__ import annotations

import re

from .documents import _REVIEW_SECTION, _attachment_field, _dated, _explicit_field_values, _field_rows, _string_list
from .records import MaterialDocument, ReviewedField, _MaterialSnapshot, _Query
from .terms import (
    _BOARD_EDITION, _BOARD_SERIES, _CAPACITY, _CAPACITY_FIELD_LABELS, _COLOR, _COLOR_FIELD_LABELS,
    _COMPACT_GPU, _GPU, _PRO_GPU, _SKU, _normalise,
)


_FAN_SIZE_FIELDS = frozenset({"风扇直径", "风扇尺寸"})
_FAN_MEASUREMENT = r"(?:多少|几|\d{1,3}(?:\.\d{1,2})?)\s*(?:毫米|mm|厘米|cm)"
# Require the complete measurement. Match qualifiers within one question, never
# across a conjunction or an independently named clock, size or memory field.
_LINK_MEASURE = re.compile(
    r"(?:(?<![a-z0-9])(?:pci(?:e| +express)|hdmi|displayport|dp|dvi|usb|tbt|thunderbolt)(?![a-z])"
    r"|雷电|(?:显示|视频)?输出|显示(?:器|接口)?|总线|接口|链路)"
    r"(?:(?!还有|并且|\b(?:and|vs)\b|显存|显卡|风扇|(?:游戏|基础|加速|核心|基准)频率)"
    r"[^，,、;；。!?！？和与及]){0,48}?"
    r"(?:带宽|吞吐量?|速度|速率|频率|尺寸|bandwidth\b|throughput\b)"
)
# Consume specific terms first. For example, a memory clock cannot be evidenced
# by a memory size or the chip's boost clock. Labels use _normalise spelling.
_SPECIFICATION_REQUESTS = (
    # A feature name in promotional copy, the dimensions of the whole card
    # or the recommended PSU do not establish these component measurements.
    (re.compile(r"(?:光追|光线追踪|光线|rt)(?:单元|核心|加速器)(?:数量|个数|数)?"),
     frozenset({"光追单元数量", "光线追踪加速器数量", "光追核心数"})),
    (re.compile(r"(?<![a-z0-9])tbp(?![a-z0-9])"), frozenset({"tbp", "典型板卡功耗"})),
    (re.compile(r"(?<![a-z0-9])tdp(?![a-z0-9])"), frozenset({"tdp", "热设计功耗"})),
    (re.compile(r"(?:整卡|板卡|显卡|典型|满载)?功耗"), frozenset({"功耗", "整卡功耗", "板卡功耗", "典型功耗"})),
    (re.compile(rf"风扇的?(?:直径|尺寸|大小|有?多大|(?:是不是|是|有|为)?\s*{_FAN_MEASUREMENT})"
                rf"|(?<![\d.]){_FAN_MEASUREMENT}\s*的?(?:大?直径)?风扇"), _FAN_SIZE_FIELDS),
    (re.compile(r"风扇(?:个数|数量|数)"), frozenset({"风扇数量", "风扇个数"})),
    (re.compile(r"供电相数|几相供电"), frozenset({"供电相数"})),
    (re.compile(r"显存延迟"), frozenset({"显存延迟"})),
    (re.compile(r"显存接口"), frozenset({"显存接口"})),
    (re.compile(r"流处理器(?:数量|个数|数)?|stream processors?"), frozenset({"流处理器"})),
    (re.compile(r"(?:显存)?位宽"), frozenset({"显存位宽"})),
    (re.compile(r"(?:最大)?(?:显存)?带宽"), frozenset({"最大显存带宽"})),
    (re.compile(r"显存(?:类型|种类)"), frozenset({"显存类型"})),
    (re.compile(r"显存(?:频率|时钟|速率)"), frozenset({"显存频率"})),
    (re.compile(r"显存(?!接口)(?:大小|容量|配置)?|vram"), _CAPACITY_FIELD_LABELS),
    (re.compile(r"核心(?:频率|时钟)"), frozenset({"核心频率"})),
    (re.compile(r"基础频率|基准频率|base clock"), frozenset({"基础频率"})),
    (re.compile(r"游戏频率|game clock"), frozenset({"游戏频率"})),
    (re.compile(r"加速频率|boost(?: clock|频率)?"), frozenset({"加速频率"})),
    (re.compile(r"infinity\s*cache|无限缓存"), frozenset({"infinity cache", "infinitycache"})),
    (re.compile(r"总线(?:标准|接口)?|pci(?:e| express)(?:版本|接口)?"), frozenset({"总线标准"})),
    (re.compile(r"direct\s*x|dx\d+"), frozenset({"directx"})),
    (re.compile(r"双\s*bios"), frozenset({"是否支持双bios"})),
    (re.compile(r"风扇(?:不转|停转|启停|温控启停)|温控启停"), frozenset({"是否支持风扇温控启停"})),
    (re.compile(r"尺寸|长度|宽度|厚度|高度|长宽高|多长"), frozenset({"显卡尺寸", "尺寸"})),
    (re.compile(r"(?:外接)?供电(?:接口|插头)?|几针|pin"), frozenset({"供电接口"})),
    (re.compile(r"(?:建议|推荐)?电源(?:功率)?"), frozenset({"建议电源"})),
    (re.compile(r"(?:视频|显示)?输出(?:接口)?|显示接口|(?<![a-z0-9])(?:hdmi|displayport|dp)(?![a-z])(?:接口)?"), frozenset({"输出接口"})),
    (re.compile(r"上行接口"), frozenset({"上行接口"})),
    (re.compile(r"[拓扩]展接口"), frozenset({"拓展接口", "扩展接口"})),
    (re.compile(r"支[援持](?:的)?(?:操作)?系统"), frozenset({"支援系统", "支持系统"})),
    (re.compile(r"材质|材料"), frozenset({"材质"})),
    (re.compile(r"(?:外观)?颜色"), _COLOR_FIELD_LABELS),
)
_COMPARISON_WORDS = re.compile(
    r"请问|请帮我|帮我|请|查询|查一下|列出|说明|给出|比较|对比|区别|差异|不同|一样|分别|详细|具体"
    r"|(?:产品号|型号|编号|sku)\s*为|瀚铠|显卡|产品|型号|编号|参数|规格|版本|系列|详情|两款|这两张|两张|这两款|各自|各项"
    r"|是否|支持|有没有|有哪些|有何|是什么|什么|多少|几个|哪个|多大|以及|[的和与及是有吗呢]"
    r"|vastarmor|radeon|amd|egpu dock|gpu|vs|sku"
)


def _without_identity(text: str) -> str:
    for identity in (_SKU, _GPU, _PRO_GPU, _CAPACITY, _BOARD_EDITION, _BOARD_SERIES, _COLOR):
        text = identity.sub(" ", text)
    return text


def _unbound_parameter_field(text: str) -> bool:
    """A model alone can locate the download, but not attest to an individual cell."""
    text = _COMPACT_GPU.sub(" ", _without_identity(text))
    text = re.sub(r"瀚铠|(?<![a-z0-9])(?:vastarmor|radeon|amd|ai)(?![a-z0-9])", " ", text)
    return bool(_attachment_field(text))


def _requested_specs(text: str, reviews: tuple[ReviewedField, ...] = ()) -> tuple[frozenset[str], ...]:
    for condition in sorted({row.condition for row in reviews if row.condition}, key=len, reverse=True):
        text = text.replace(condition, " ")
    text = re.sub(r"(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff])", "", text)
    text = _without_identity(text)
    requests = [frozenset({m[0]}) for m in _LINK_MEASURE.finditer(text)]
    if requests:
        text = _LINK_MEASURE.sub(" ", text)
    for pattern, labels in _SPECIFICATION_REQUESTS:
        text, matches = pattern.subn(" ", text)
        if matches:
            requests.append(labels)
    # Unqualified terms need all relevant rows, not an arbitrary single match.
    if "频率" in text:
        requests.extend(frozenset({key}) for key in ("基础频率", "游戏频率", "加速频率", "核心频率", "显存频率"))
        text = text.replace("频率", " ")
    if "接口" in text:
        requests.extend((frozenset({"供电接口", "上行接口"}), frozenset({"输出接口", "拓展接口"})))
        text = text.replace("接口", " ")
    # The spreadsheet can name a field not present in the site's HTML template.
    for label in sorted({row.label for row in reviews if len(row.label) > 1}, key=len, reverse=True):
        if label in text:
            requests.append(frozenset({label}))
            text = text.replace(label, " ")
    # A truncated page with only a matching model cannot establish an unknown
    # specification. An empty set means no known field can satisfy this part.
    if re.search(r"\w", _COMPARISON_WORDS.sub(" ", text)):
        requests.append(frozenset())
    return tuple(requests)


_PARAMETER_TABLE = re.compile(
    r"^## 参数附件核验\n\n\[保存的官网原始参数表\]\(((?:\.\./)+_assets/parameters/[a-f0-9]{64}\.xlsx)\)"
    r" · \[官网来源\]\((https://www\.vastarmor\.com(?:\.cn)?/[^()\s]+\.xlsx)\)\n\n"
    r"附件工作表为“([^”\n]+)”，匹配列为 ([A-Z]{1,3})，按完整 SKU 匹配：([^\s。]+)。\n\n"
    r"\| 参数 \| 附件原文 \| 单元格 \| 与本页规格的关系 \|\n\| --- \| --- \| --- \| --- \|\n",
    re.M,
)


_COLUMN_SEPARATOR = re.compile(r"\s*(?:以及|[和与及])\s*|\s+")


def _column_names(text: str, titles: list[str]) -> dict[str, str]:
    """Keep multiword aliases whole. A bilingual annotation must include the actual title."""
    names = {title: title for title in titles if title}
    glosses = set()
    for pattern, labels in _SPECIFICATION_REQUESTS:
        present = labels.intersection(titles)
        if len(present) != 1:
            continue
        title, = present
        for match in pattern.finditer(text):
            alias = match[0]
            if alias.isascii() and " " in alias:
                # An alias alone must still pass the original-title check for new fields.
                names.setdefault(alias, alias)
                if not title.isascii():
                    glosses.add((title, alias))
    if "infinity cache" in titles:
        glosses.add(("infinity cache", "无限缓存"))
    if "tbp" in titles:
        # These descriptions alone cannot establish the attachment-only TBP field.
        glosses.update(("tbp", name) for name in ("总板功耗", "典型板卡功耗"))
    for title, alias in glosses:
        if alias in titles:
            continue
        for left, right in ((title, alias), (alias, title)):
            for spelling in (f"{left} {right}", f"{left}({right})", f"{left} ({right})"):
                names.setdefault(spelling, title)
    return names


def _columns(text: str, titles: list[str]) -> list[str]:
    """Consume whole workbook titles before treating spaces or conjunctions as separators."""
    names = _column_names(text, titles)
    literal = sorted(names, key=len, reverse=True)
    columns = []
    start = 0
    while start < len(text):
        for title in literal:
            end = start + len(title)
            if text.startswith(title, start) and (end == len(text) or _COLUMN_SEPARATOR.match(text, end)):
                break
        else:
            # Ordinary names and aliases still have to resolve to a single workbook column.
            split = _COLUMN_SEPARATOR.search(text, start)
            end = split.start() if split else len(text)
        if end == start:
            return []
        term = text[start:end]
        columns.append(names.get(term, term))
        if end == len(text):
            return columns
        start = _COLUMN_SEPARATOR.match(text, end).end()
    return []


def _same_specification(label: str, names: frozenset[str], page: list[tuple[str, str]],
                        shown: list[tuple[str, str]], cell: list[str]) -> bool:
    """Compare the returned cell with the actual values, including case-sensitive units."""
    ports = cell[3] == "与网页一致（接口分隔符不同）" and label == "输出接口"
    if not ports and cell[3] != "与网页一致（忽略空格和单位排版）":
        return False

    def compact(text: str) -> str:
        text = " ".join(text.split())
        if ports:
            # Only separators between port groups may differ, never decimal commas.
            text = re.sub(r"(?<=\d)\s*[,，、]\s*(?=[A-Za-z])", " ", text)
        text = re.sub(r"(?<!\d) | (?!\d)", "", text)
        return re.sub(r"(?<=\d)MHZ$", "MHz", text) if label.endswith("频率") else text

    value = compact(cell[1])
    if not any(key in names and compact(text) == value for key, text in shown):
        return False
    for key, web in page:
        # A combined memory summary can contradict a size or type, but cannot
        # replace the distinct specification row required above.
        if key in _CAPACITY_FIELD_LABELS and label in ("显存大小", "显存类型"):
            memory = re.fullmatch(r"(\d+\s*GB)(?:\s*(GDDR\d+X?))?", web)
            if not memory:
                return False
            component = memory[1 if label == "显存大小" else 2]
            if component and compact(component) != value:
                return False
            continue
        if key in names and compact(web) != value:
            return False
    return True


def _cell_request(label: str, cells: list[list[str]]) -> str:
    """Accept a request for the original wording of one exact workbook column."""
    field = label.removeprefix("核验 ")
    if field.endswith("原文"):
        field = field[:-2].rstrip().removesuffix("的").rstrip()
    if not field or field == label:
        return label
    # A literal heading takes precedence. Never discard an extra column or qualifier.
    titles = [_normalise(row[0]) for row in cells]
    if any("原文" in title or "核验" in title for title in titles):
        return label
    return field if field in titles else label


def _attachment_rows(document: MaterialDocument, cells: list[list[str]], label: str, content: str,
                     remaining: tuple[frozenset[str], ...] | None = None) -> list[int]:
    """Require a distinct checked cell for each field, including those shared with the page."""
    titles = [_normalise(row[0]) for row in cells]
    fields = _columns(label, titles)
    stale = set(_string_list(document.metadata.get("invalidated_fields")))
    if stale:
        # Only fan diameter can have come solely from a retired image transcript.
        # Never use that measurement or let it justify an attachment-only fact.
        if (not stale <= _FAN_SIZE_FIELDS
                or "介绍图片中的已核验知识" not in document.metadata.get("invalidated_sections", ())
                or document.metadata.get("image_transcription_status") == "verified"):
            return []
    page = [(_normalise(k), v) for k, v in _field_rows(document.content_body or document.body)]
    shown = [(_normalise(k), v) for k, v in _field_rows(content)]
    selected = []
    pending = list(remaining) if remaining is not None else None
    for field in fields:
        groups = _requested_specs(field)
        names = groups[0] if len(groups) == 1 and groups[0] else frozenset({field})
        if pending is not None:
            # Splitting off the unavailable measurement must not discard another
            # column, an unknown qualifier or the user's choice of a workbook.
            if stale and names == _FAN_SIZE_FIELDS:
                continue
            if names not in pending:
                return []
            pending.remove(names)
        matches = [i for i, title in enumerate(titles) if title in names]
        if len(matches) != 1 or any(review.label in names for review in document.reviews):
            return []
        index = matches[0]
        cell = cells[index]
        if stale and (names & _FAN_SIZE_FIELDS or cell[3] == "附件新增字段"):
            return []
        if cell[3] == "附件新增字段":
            if titles[index] != field or _explicit_field_values(document.specification_fields, names):
                return []
        elif not _same_specification(titles[index], names, page, shown, cell):
            return []
        selected.append(index)
    return selected if not pending and len(set(selected)) == len(selected) else []


def _parameter_url(body: str, assets: list[str]) -> str:
    section = body.partition("\n## 产品资料下载\n")[2].partition("\n## ")[0]
    links = re.findall(r"^- \[产品参数\]\(([^)\s]+)\)$", section, re.M)
    return links[0] if len(links) == 1 and links[0] in assets else ""


def _download_returned(document: MaterialDocument, content: str, audit: str) -> bool:
    """A download needs the current product link, never an unrelated URL in the excerpt."""
    url = _parameter_url(document.body, _string_list(document.metadata.get("asset_urls")))
    if not re.fullmatch(r"https://www\.vastarmor\.com(?:\.cn)?/[^()\s]+\.xlsx", url):
        return False
    if f"- [产品参数]({url})" in content.splitlines():
        return True
    # Archived audit links can predate the move to the .cn domain.
    return any(f"[官网来源]({link})" in audit and f"[官网来源]({link})" in content
               for link in (url, url.replace("https://www.vastarmor.com.cn/", "https://www.vastarmor.com/")))


def _attachment_returned(
    document: MaterialDocument, query: _Query, content: str, snapshot: _MaterialSnapshot, label: str,
    remaining: tuple[frozenset[str], ...] | None = None,
) -> bool | tuple[frozenset[str], ...]:
    """Return the web fields to check, True for additional fields or False for incomplete evidence."""
    body = document.body.partition(_REVIEW_SECTION)[0]
    path, meta = document.relative_path, document.metadata
    source = snapshot.official_sources.get(path)
    warned = path in snapshot.warnings
    needs_receipt = warned or bool(meta.get("invalidated_sections"))
    if (path in snapshot.restricted_paths or not _dated(meta)
            or "## 官方来源差异" in body or source and (source.get("conflicts") or source.get("retiredFields"))):
        return False
    # Once the query names a field in an audited attachment, failure to
    # locate its evidence must not fall back to a full-page keyword match.
    table = _PARAMETER_TABLE.search(body)
    if (len(query.skus) != 1 or query.skus != document.skus
            or not table or body.count("## 参数附件核验") != 1):
        return False
    rows = body[table.end():].partition("\n\n")[0].splitlines()
    cells = [[cell.strip() for cell in row[1:-1].split("|")] for row in rows]
    if any(len(row) != 4 for row in cells):
        return False
    label = _cell_request(label, cells)
    selected = _attachment_rows(document, cells, label, content, remaining)
    if not selected:
        return False
    # Sync keeps this section only while the original digest, URL, specifications and SKU agree.
    # Directory baselines also list the archived, content-addressed workbook explicitly.
    archive, url, sheet, column, sku = table.groups()
    assets = _string_list(meta.get("asset_urls"))
    download = _parameter_url(body, assets)
    if (not document.source_url.startswith(("https://www.vastarmor.com/", "https://www.vastarmor.com.cn/"))
            or _normalise(sku) not in query.skus
            or download not in {url, url.replace("https://www.vastarmor.com/", "https://www.vastarmor.com.cn/")}
            or (not document.managed and archive not in assets)
            or (document.managed and (not source or source.get("identityKey") != f"product_detail:{sku}"
                                      or source.get("url") != document.source_url))):
        return False
    if needs_receipt and (not document.managed or source.get("checkedParameters") != (
        snapshot.warnings.get(path, ""), download, archive,
    )):
        return False
    returned = set(content.splitlines())
    for index in selected:
        if (not rows[index].startswith("|") or not rows[index].endswith("|") or rows[index] not in returned
                or cells[index][1] in {"", "官网该字段留空", "未知", "暂无", "-", "—", "/"}
                or not re.fullmatch(re.escape(sheet + "!" + column) + r"[1-9]\d*", cells[index][2])
                or sum(row[2] == cells[index][2] for row in cells) != 1):
            return False
    if table[0] + "\n".join(rows[:max(selected) + 1]) not in content:
        return False
    if any(cells[i][3] == "附件新增字段" for i in selected):
        return True
    return _requested_specs(label, document.reviews)
