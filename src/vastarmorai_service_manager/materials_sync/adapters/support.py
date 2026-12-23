"""Policy, graphic manual and wallpaper downloads. Pixel sizes require separate verification."""

from __future__ import annotations

from hashlib import sha256
import re

from lxml.html import HtmlElement

from .common import (
    assets, check_body, check_coverage, http_link, lines, link, links, nodes, one, pagination, record, require, text,
)
from .contracts import ORIGIN, Page, wallpaper_filter


def policy(doc: HtmlElement, url: str, *, manual: bool) -> Page:
    node = one(doc, "Quality-box")
    heading = one(node, "Quality-title")
    title = text(heading)
    section = one(node, "Quality-con")
    check_body(doc, heading, section)
    body = "\n\n".join(lines(section))
    originals = assets(section, url)
    facts = {"applies_to": "graphics_cards"}
    if manual:
        require("说明" in title, "使用说明入口与页面标题不符")
        require(originals or body, "使用说明页面缺少正文和原件")
        # The bundled transcription stays usable only for an identical original.
        kind, directory = "user_manual", "UserManual"
        facts["manual_images"] = list(assets(section, url, images_only=True))
    else:
        require("显卡" in title and "保" in title and all(w in body for w in ("保修", "送修", "质保")),
                "未找到完整的显卡保修政策")
        kind, directory = "warranty_policy", "WarrantyPolicy"
    return Page((record(
        f"ServiceSupport/{directory}/index.md", url, title, kind, body, ".Quality-con",
        facts=facts, resources=assets(node, url), related=links(section, url), source_only=not body,
    ),))


def wallpapers(doc: HtmlElement, url: str) -> Page:
    number, next_pages = pagination(doc, url, "wallpaper")
    active_filter = wallpaper_filter(url)
    filters = {}
    if doc.find_class("category_pull"):
        menu = one(doc, "category_pull")
        selected = []
        for group in nodes(menu, "./div"):
            field = text(one(group, "name"))
            label = text(one(group, "txt"))
            if label != "全部":
                selected.append((field, label))
            if not active_filter:
                for anchor in nodes(group, ".//a"):
                    target = link(anchor, url)
                    if target == ORIGIN + "/wallpaper/" and text(anchor) == "全部":
                        continue
                    require(wallpaper_filter(target) == (field, text(anchor)) and target not in filters,
                            "壁纸筛选条件与分组入口不一致")
                    filters[target] = text(anchor)
        require(selected == ([active_filter] if active_filter else []), "返回的壁纸分类与请求不符")
    else:
        require(not active_filter, "壁纸筛选页缺少栏目")
    directory = one(doc, "wallpaper-list")
    check_body(doc, directory, one(doc, "Pages"), *doc.find_class("Hd-tit"), *doc.find_class("category_pull"))
    records, entries = [], []
    cards = nodes(directory, "./*")
    check_coverage(directory, cards)
    for index, card in enumerate(cards, start=1):
        require(card.tag == "div" and "item" in card.classes, "出现无法识别的壁纸卡片")
        heading = one(card, "tit")
        title = text(heading)
        downloads = []
        lists = nodes(card, ".//ul")
        require(len(lists) == 1, "壁纸下载列表无法唯一确定")
        options = nodes(lists[0], "./*")
        require(options == card.xpath(".//li | .//*[@data-img] | .//a[@href]"),
                "壁纸下载项存在未识别的入口")
        check_coverage(card, [heading, *options], labels=("尺寸下载",))
        for option in options:
            label = text(option)
            require(option.tag == "li" and re.fullmatch(r"[0-9]+\s*[*×xX]\s*[0-9]+", label),
                    "壁纸下载项的尺寸标注不明确")
            target = http_link(url, option.get("data-img", ""))
            require(target in assets(option, url, images_only=True), "壁纸原图未定位到站内文件")
            downloads.append({"label": label, "url": target})
        body = "\n".join(f"- [官网标注 {item['label']}]({item['url']})" for item in downloads)
        stem = sha256(title.encode()).hexdigest()[:16]
        records.append(record(
            f"ServiceSupport/Wallpapers/{stem}.md", url, title, "wallpaper",
            f"官网条目名称：{title}。\n\n{body}\n\n按钮标注与文件的实际像素尺寸可能不同。",
            f".wallpaper-list > div:nth-child({index})",
            facts={"name": title, "downloads": downloads}, resources=assets(card, url),
        ))
        entries.append(title)
    if active_filter:
        field, label = active_filter
        stem = sha256(url.encode()).hexdigest()[:16]
        records.append(record(
            f"ServiceSupport/Wallpapers/filters/{stem}.md", url,
            f"高清壁纸 {field} {label} 第 {number} 页", "wallpaper_filter_catalog",
            "\n".join(f"- {title}" for title in entries), ".category_pull, .wallpaper-list",
            facts={"entries": entries, "filter": [field, label], "pages": sorted((url, *next_pages))},
            related=next_pages,
        ))
        return Page(tuple(records), next_pages)
    stem = "index" if number == 1 else f"page-{number}"
    records.append(record(
        f"ServiceSupport/Wallpapers/{stem}.md", url, f"高清壁纸 第 {number} 页", "wallpaper_catalog",
        "\n".join(f"- {title}" for title in entries), ".wallpaper-list",
        facts={"entries": entries, "filters": filters}, related=(*next_pages, *filters),
    ))
    return Page(tuple(records), (*next_pages, *filters))
