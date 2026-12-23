"""Small DOM operations with explicit boundaries for fields, links and page layout."""

from __future__ import annotations

from collections.abc import Iterable
import re
from urllib.parse import urljoin, urlsplit

from lxml.html import HtmlElement

from .contracts import ORIGIN, Record, identify

_BLOCK = frozenset("br div p h1 h2 h3 h4 h5 h6 li pre blockquote section td th tr figure figcaption".split())
_IMAGE = re.compile(r"\.(?:jpe?g|webp|png|bmp|ico|gif|svg|avif)$", re.I)
_BACKGROUND = re.compile(r"""url\(\s*['"]?([^)'"]+)""", re.I)


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def one(node: HtmlElement, name: str) -> HtmlElement:
    matches = node.find_class(name)
    require(len(matches) == 1, f"官网布局变化，无法唯一定位 .{name}")
    return matches[0]


def nodes(node: HtmlElement, expr: str) -> list[HtmlElement]:
    result = node.xpath(expr)
    require(result, f"官网列表缺少条目 {expr}")
    return result


def check_coverage(node: HtmlElement, consumed: Iterable[HtmlElement], *, labels: tuple[str, ...] = ()) -> None:
    """Check tails too. A qualifier outside a known field must not silently disappear."""
    handled = set(consumed)

    def remaining(parent: HtmlElement) -> Iterable[str]:
        if parent.text:
            yield parent.text
        for child in parent:
            if child not in handled:
                yield from remaining(child)
            if child.tail:
                yield child.tail

    rest = "".join("".join(remaining(node)).split())
    require(not rest or rest in labels, f"官网 {node.get('class', node.tag)} 发现未覆盖的正文或限定条件")


def check_body(doc: HtmlElement, *sections: HtmlElement, labels: tuple[str, ...] = ()) -> None:
    require(doc.body is not None, "官网页面缺少 body")
    check_coverage(doc.body, [*doc.find_class("header"), *doc.find_class("footer"),
                              *doc.body.xpath("./header|./footer|./nav"), *sections], labels=labels)


def _fragments(node: HtmlElement) -> Iterable[str]:
    if node.text:
        yield node.text
    for child in node:
        if child.tag in _BLOCK:
            yield "\n"
        yield from _fragments(child)
        if child.tag in _BLOCK:
            yield "\n"
        if child.tail:
            yield child.tail


def lines(node: HtmlElement) -> list[str]:
    # Inline spans can split a word, a number or a unit. Only blocks introduce new lines.
    return [" ".join(line.split()) for line in "".join(_fragments(node)).splitlines() if line.strip()]


def text(node: HtmlElement, *, optional: bool = False) -> str:
    value = " ".join(lines(node))
    require(optional or value, f"缺少官网字段 {node.get('class', node.tag)}")
    return value


def unique(strings: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(strings))


def http_link(url: str, value: str) -> str:
    raw = value.strip()
    require(raw and not raw.startswith("#"), "链接为空或仅指向当前页面")
    result = urljoin(url, raw)
    parsed = urlsplit(result)
    require(parsed.scheme in ("https", "http") and parsed.hostname and "@" not in parsed.netloc
            and not re.search(r"[\x00-\x20\\\x7f<>]", result), "无效的官网链接")
    return result


def link(node: HtmlElement, url: str) -> str:
    return http_link(url, node.get("href", ""))


def links(node: HtmlElement, url: str) -> tuple[str, ...]:
    return unique(link(a, url) for a in node.xpath(".//a[@href]")
                  if not a.get("href", "").strip().lower().startswith(("#", "javascript:", "tel:", "mailto:"))
                  and a.get("href", "").strip())


def assets(node: HtmlElement, url: str, *, images_only: bool = False) -> tuple[str, ...]:
    found = []
    for element in node.iter():
        if not isinstance(element.tag, str) or element.tag == "link":
            continue
        values = [element.get(key) for key in ("src", "_src", "data-img", "data-src", "data-original",
                                              "data-lazy-src", "href", "poster", "background")]
        values.extend(_BACKGROUND.findall(element.get("style", "")))
        for key in ("srcset", "data-srcset"):
            values.extend(part.split()[0] for part in element.get(key, "").split(",") if part.strip())
        for raw in values:
            if not raw:
                continue
            path = urlsplit(raw.strip()).path
            if not _IMAGE.search(path) and (images_only or not path.lower().endswith((".xlsx", ".pdf"))):
                continue
            target = http_link(url, raw)
            if urlsplit(target).netloc in {"www.vastarmor.com.cn", "www.vastarmor.com"}:
                found.append(target)
    return unique(found)


def table(headings: list[str], rows: Iterable[list[str]]) -> str:
    def line(row: list[str]) -> str:
        require(len(row) == len(headings) and not any("|" in value or "\n" in value for value in row),
                "官网表格字段无法无损对应")
        return "| " + " | ".join(row) + " |"

    return "\n".join([line(headings), line(["---"] * len(headings)), *map(line, rows)])


def record(path: str, url: str, title: str, kind: str, content: str, locator: str,
           *, facts: dict | None = None, related: Iterable[str] = (), resources: Iterable[str] = (),
           source_only: bool = False, role: str = "") -> Record:
    body = f"# {title}\n\n{content.strip()}\n"
    metadata = {"source_url": url, "page_type": kind, "catalog_role": role}
    if facts and "applies_to" in facts:
        metadata["applies_to"] = facts["applies_to"]
    key = identify(path, metadata, body)
    require(key and title and (source_only or content.strip()), f"官网条目标识不完整 {path}")
    return Record(path, url, title, kind, body, key, locator, facts or {}, unique(related),
                  unique(resources), source_only)


def pagination(doc: HtmlElement, url: str, section: str) -> tuple[int, tuple[str, ...]]:
    pages = one(doc, "Pages")
    current = one(pages, "page-num-current")
    require(link(current, url) == url, "返回的分页与请求页不一致")
    number = int(text(current))
    result = []
    arrows = {}
    for a in nodes(pages, ".//a"):
        label = text(a)
        disabled = a.get("href", "").lower().startswith("javascript:")
        if "page-num" in a.classes:
            if disabled and label in ("···", "...", "…"):
                continue
            index = int(label)
            require(index == len(result) + 1, "官网分页缺号、重复或顺序变化")
            expected = f"{ORIGIN}/{section}" + (f"_{index}/" if index > 1 else "/")
            if query := urlsplit(url).query:
                expected += "?" + query
            require(link(a, url) == expected, "分页链接与页码不一致")
            result.append(expected)
        else:
            if "a_next" in a.classes or label in (">", "下一页"):
                direction = 1
            elif "a_prev" in a.classes or label in ("<", "上一页"):
                direction = -1
            else:
                raise ValueError("未知的分页入口")
            require(direction not in arrows, "同一方向存在多个分页入口")
            arrows[direction] = None if disabled else link(a, url)
    require(0 < number <= len(result) and result[number - 1] == url, "请求地址与当前分页编号不一致")
    for direction, target in arrows.items():
        index = number + direction
        expected = result[index - 1] if 1 <= index <= len(result) else None
        require(target == expected, "官网分页跳转循环或未指向相邻页")
    return number, tuple(target for target in result if target != url)
