"""Deterministic adapters for Vastarmor's Chinese website."""

import re
from urllib.parse import urljoin, urlsplit

from lxml import etree, html

from . import columns, products, social
from .about import about
from .common import assets, require, unique
from .contracts import ORIGIN, SEEDS, Page, Record, identify, wallpaper_filter
from .drivers import DIRECTORY, drivers
from .sales import network
from .support import policy, wallpapers

__all__ = ["SEEDS", "Page", "Record", "identify", "parse_page", "parse_column", "parse_single"]


def _extract(doc: html.HtmlElement, url: str, path: str) -> Page:
    if path == "/":
        return social.homepage(doc, url)
    if path == "/network/":
        return network(doc, url)
    if DIRECTORY.fullmatch(path):
        return drivers(doc, url)
    if path in {"/policy/", "/Manual/"}:
        return policy(doc, url, manual=path == "/Manual/")
    if path in {"/about/", "/brand/", "/useclause/", "/privacyclause/"}:
        return about(doc, url, path.strip("/"))
    if re.fullmatch(r"/wallpaper(?:_\d+)?/", path):
        return wallpapers(doc, url)
    if re.fullmatch(r"/news(?:_\d+)?/", path):
        return social.news(doc, url)
    if article := social.ARTICLE.fullmatch(path):
        return social.article(doc, url, article[1])
    if (product := products.DETAIL.fullmatch(path)) and products.series_name(product[1]):
        return products.product(doc, url, product[1], product[2])
    if path == "/vga/" or (path == f"/{path.strip('/')}/" and products.series_name(path.strip("/"))):
        return products.catalog(doc, url, path.strip("/"))
    raise ValueError("尚未支持此官网页面结构")


def _references(doc: html.HtmlElement, url: str) -> tuple[str, ...]:
    """Record public page references separately from authoritative catalogue links."""
    found = {}
    for anchor in doc.xpath("//a[@href]"):
        raw = anchor.get("href").strip()
        if not raw or raw.startswith("#"):
            continue
        target = urlsplit(urljoin(url, raw))
        if (target.netloc not in {"www.vastarmor.com.cn", "www.vastarmor.com"}
                or target.scheme not in {"http", "https"} or columns.excluded(target.path)):
            continue
        if target.path == "/" and target.query in {"p=/Do/area&lg=cn", "p=/Do/area&lg=en"}:
            continue
        if target.query and target.path.startswith("/wallpaper"):
            base = ORIGIN + target.path + "?"
            # Combined filter links are intersections of the two independent directories.
            if all(wallpaper_filter(base + part) for part in target.query.split("&")):
                continue
        # Query values can contain transient identifiers, never copy them to a gap report.
        path = target.path or "/"
        require(len(path) <= 1024, "官网导航地址超出长度限制")
        found[ORIGIN + path + ("?…" if target.query else "")] = None
        require(len(found) <= 2000, "单页发现的链接数量超出限制")
    return tuple(found)


def _document(raw: bytes) -> html.HtmlElement:
    require(raw.rstrip().lower().endswith(b"</html>"), "官网页面不完整")
    try:
        doc = html.fromstring(raw.decode("utf-8-sig"),
                              parser=html.HTMLParser(no_network=True, remove_comments=True))
    except etree.Error as error:
        raise ValueError("官网页面无法解析") from error
    for element in doc.xpath("//script|//style|//template|//noscript|//*[@hidden]"):
        element.drop_tree()
    return doc


def _finish(url: str, doc: html.HtmlElement, page: Page) -> Page:
    records = page.records
    require(len({item.key for item in records}) == len(records), "页面存在重复的资料标识")
    attached = unique(resource for item in records for resource in item.asset_urls)
    references = _references(doc, url)
    discovered, singles = columns.navigation(doc, url, page)
    # Shared header and footer images are archived by the homepage.
    if url != ORIGIN + "/":
        for element in doc.find_class("header") + doc.find_class("footer"):
            element.drop_tree()
    # Retain decorative resources for offline inspection without treating
    # them as evidence for the last row on a multi-record page.
    return Page(records, page.links, unique((*attached, *assets(doc, url))), references, discovered, singles)


def parse_page(url: str, raw: bytes) -> Page:
    """Produce no partial rows on ambiguous layout, truncation, challenge or identity collision."""
    path = urlsplit(url).path
    require(url == ORIGIN + path or wallpaper_filter(url), "仅支持中文官网的明确页面地址")
    doc = _document(raw)
    return _finish(url, doc, _extract(doc, url, path))


def parse_column(url: str, raw: bytes, title: str, category: str) -> Page:
    """This route requires a public column binding from the current discovery pass."""
    doc = _document(raw)
    return _finish(url, doc, columns.extract(doc, url, title, category))


def parse_single(url: str, raw: bytes, title: str, category: str, *, from_map: bool = False) -> Page:
    """Require a published map entry or a named navigation link, and an explicit heading."""
    doc = _document(raw)
    return _finish(url, doc, columns.extract(doc, url, title, category, single=True, from_map=from_map))
