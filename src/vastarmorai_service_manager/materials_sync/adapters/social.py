"""News items and external entry points. Never request an article on another site."""

from __future__ import annotations

from datetime import date
import re
from urllib.parse import urlsplit

from lxml.html import HtmlElement
from vastarmorai_mcp_materials.support import hotline_value

from .common import (
    assets, check_body, check_coverage, lines, link, links, nodes, one, pagination, record,
    require, table, text, unique,
)
from .contracts import ORIGIN, Page

ARTICLE = re.compile(r"/news/([A-Za-z0-9][A-Za-z0-9_-]*)\.html")


def homepage(doc: HtmlElement, url: str) -> Page:
    header = one(doc, "header")
    records = []
    for endpoint, path, heading, role in (
            ("/service/", "ServiceSupport/index.md", "服务支持", "support"),
            ("/media/", "SocialMedia/index.md", "社群媒体", "media")):
        menus = nodes(header, f".//li[a/@href='{endpoint}']")
        require(len(menus) == 1, "存在多个同名导航目录")
        entries = [{"title": text(a), "url": link(a, url)} for a in nodes(menus[0], ".//dd/a")]
        records.append(record(
            path, url, heading, "catalog",
            "\n".join(f"- [{item['title']}]({item['url']})" for item in entries),
            f".header li a[href='{endpoint}']", facts={"entries": entries},
            related=(item["url"] for item in entries), role=role,
        ))
    footer = one(doc, "footer")
    numbers = [text(node, optional=True) for node in footer.find_class("haoma")]
    phone = numbers[0] if len(numbers) == 1 and hotline_value(numbers[0]) else ""
    codes = []
    box = one(footer, "code_box")
    cards = box.xpath("./div")
    check_coverage(box, cards)
    for card in cards:
        images = assets(card, url, images_only=True)
        codes.append([text(one(card, "txt")), images[0] if len(images) == 1 else ""])
    # Carousel templates can repeat the same slide for seamless scrolling.
    carousel = one(doc, "hoem-banner")
    anchors = nodes(carousel, ".//a")
    check_coverage(carousel, anchors)
    slides = dict.fromkeys((link(a, url), assets(a, url, images_only=True), text(a, optional=True)) for a in anchors)
    banners = [{"url": target, "images": list(images), **({"text": label} if label else {})}
               for target, images, label in slides]
    sections = doc.find_class("index_one")
    check_body(doc, carousel, *sections)
    featured = []
    for section in sections:
        cards = nodes(section, ".//a")
        check_coverage(section, cards, labels=("产品系列",))
        for card in cards:
            featured.append({"title": text(card), "url": link(card, url)})
    contents = [f"官网页脚服务热线：{phone}"] if phone else ["官网页脚服务热线本轮无法确认。"]
    qr_links = set(links(box, url))
    for heading, entries in (("首页产品系列", featured), ("首页横幅", [item for item in banners if item.get("text")])):
        if entries:
            contents.append(f"## {heading}")
            contents.extend(f"- [{entry.get('title') or entry['text']}]({entry['url']})" for entry in entries)
    records.append(record(
        "SocialMedia/OfficialChannels.md", url, "官网社交渠道与联系方式", "official_channels",
        "\n\n".join(contents),
        ".footer, .hoem-banner, .index_one", facts={"phone": phone, "codes": codes,
                                                    **({} if phone else {"conflicts": ["官网页脚缺少唯一可核验的完整服务热线"]}),
                                                    "banners": banners, "featured": featured},
        resources=(*(image for entry in banners for image in entry["images"]), *(image for _, image in codes if image)),
        related=(*(item for item in links(footer, url) if item not in qr_links),
                 *(entry["url"] for entry in (*banners, *featured))),
    ))
    return Page(tuple(records))


def news(doc: HtmlElement, url: str) -> Page:
    number, more = pagination(doc, url, "news")
    directory = one(one(doc, "news-list"), "ul")
    check_body(doc, directory, one(doc, "Pages"), labels=("产品新闻",))
    entries = []
    cards = nodes(directory, "./li")
    check_coverage(directory, cards)
    for item in cards:
        anchors = nodes(item, "./a")
        require(len(anchors) == 1, "单篇新闻存在多个入口")
        anchor = anchors[0]
        target = link(anchor, url)
        require(target == ORIGIN + urlsplit(target).path and ARTICLE.fullmatch(urlsplit(target).path),
                "新闻目录无法识别详情链接")
        title, published = one(anchor, "tit"), one(anchor, "tiem")
        excerpts = anchor.find_class("introd")
        check_coverage(item, [title, published, *excerpts])
        entries.append({"url": target, "title": text(title), "excerpt": [text(n, optional=True) for n in excerpts],
                        "published_date": date.fromisoformat(text(published)).isoformat()})
    leaves = unique(item["url"] for item in entries)
    require(len(leaves) == len(entries), "官网新闻目录存在重复链接")
    stem = "index" if number == 1 else f"page-{number}"
    listing = record(
        f"SocialMedia/ProductNews/{stem}.md", url, f"产品新闻 第 {number} 页", "news_catalog",
        table(["发布日期", "新闻"], [
            [item["published_date"], f"[{item['title']}]({item['url']})"] for item in entries
        ]), ".news-list", facts={"entries": entries}, related=(*leaves, *more),
        resources=assets(directory, url),
    )
    return Page((listing,), (*more, *leaves))


def article(doc: HtmlElement, url: str, stem: str) -> Page:
    detail = one(doc, "news-info")
    heading = one(detail, "info-title")
    title_node, date_node = one(heading, "title"), one(heading, "tiem")
    title = text(title_node)
    published = date.fromisoformat(text(date_node)).isoformat()
    section = one(detail, "info-con")
    check_body(doc, title_node, date_node, section, labels=("产品新闻<返回上一页", "返回"))
    paragraphs = lines(section)
    resources = assets(section, url)
    require(paragraphs or resources, "官网新闻详情缺少正文和原件")
    body = f"发布日期：{published}\n\n" + "\n\n".join(paragraphs)
    return Page((record(
        f"SocialMedia/ProductNews/{stem}.md", url, title, "news_article", body,
        ".news-info .info-con", facts={"published_date": published},
        related=(f"{ORIGIN}/news/", *links(section, url)), resources=resources, source_only=not paragraphs,
    ),))
