"""Deterministic adapters for Vastarmor's Chinese website."""

import re
from urllib.parse import urlsplit

from lxml import etree, html

from . import products, social
from .about import about
from .common import assets, require, unique
from .contracts import ORIGIN, SEEDS, Page, Record, identify
from .drivers import drivers
from .sales import network
from .support import policy, wallpapers

__all__ = ["SEEDS", "Page", "Record", "identify", "parse_page"]


def _extract(doc: html.HtmlElement, url: str, path: str) -> Page:
    if path == "/":
        return social.homepage(doc, url)
    if path == "/network/":
        return network(doc, url)
    if path == "/download/":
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
    if product := products.DETAIL.fullmatch(path):
        return products.product(doc, url, product[1], product[2])
    if path in {f"/{name}/" for name in ("vga", *products.SERIES)}:
        return products.catalog(doc, url, path.strip("/"))
    raise ValueError("尚未支持此官网页面结构")


def parse_page(url: str, raw: bytes) -> Page:
    """Produce no partial rows on ambiguous layout, truncation, challenge or identity collision."""
    path = urlsplit(url).path
    require(url == ORIGIN + path, "仅支持中文官网的明确页面地址")
    require(raw.rstrip().lower().endswith(b"</html>"), "官网页面不完整")
    try:
        doc = html.fromstring(raw.decode("utf-8-sig"),
                              parser=html.HTMLParser(no_network=True, remove_comments=True))
    except etree.Error as error:
        raise ValueError("官网页面无法解析") from error
    for element in doc.xpath("//script|//style|//template|//noscript|//*[@hidden]"):
        element.drop_tree()
    page = _extract(doc, url, path)
    records = page.records
    require(len({item.key for item in records}) == len(records), "页面存在重复的资料标识")
    attached = unique(resource for item in records for resource in item.asset_urls)
    # Shared header and footer images are archived by the homepage.
    if path != "/":
        for element in doc.find_class("header") + doc.find_class("footer"):
            element.drop_tree()
    # Retain decorative resources for offline inspection without treating
    # them as evidence for the last row on a multi-record page.
    return Page(records, page.links, unique((*attached, *assets(doc, url))))
