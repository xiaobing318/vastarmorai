"""Align operating systems and downloads by position, including the multiline Windows 7 name."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

from lxml.html import HtmlElement

from .columns import eligible
from .common import assets, check_body, check_coverage, lines, link, nodes, one, pagination, record, require, table, text
from .contracts import ORIGIN, Page, sku_list

DIRECTORY = re.compile(r"/(download|list_[1-9][0-9]{0,7})(?:_([1-9][0-9]*))?/")


def fields(rows: list[HtmlElement], value_class: str) -> list[list[str]]:
    result = []
    for item in rows:
        key, value = one(item, "name"), one(item, value_class)
        check_coverage(item, (key, value))
        label = text(key).rstrip("：:").strip()
        if label.replace(" ", "") == "型号":
            label = "型号"
        result.append([label, text(value, optional=True)])
    return result


def driver_rows(box: HtmlElement, url: str, *, detail: bool = False) -> tuple[dict, list[dict]]:
    if detail:
        items = nodes(one(box, "drive_box"), ".//li")
        name, first = "tx", "系统类型"
    else:
        items = nodes(box, ".//dl/dt | .//dl/dd")
        name, first = "wz", "型号"
    rows = fields(items, name)
    require([key for key, _ in rows] == [first, "更新时间", "软体语言", "文件大小", "软件描述"],
            "官网驱动卡片字段不完整或顺序变化")
    values = dict(rows)
    buttons = nodes(one(box, "but"), ".//a")
    if detail:
        check_coverage(box, [*items, *buttons], labels=("驱动下载",))
    else:
        check_coverage(box, [one(box, "tit"), *items, *buttons])
    descriptions = lines(one(items[-1], name))
    # The site wraps a shared product name at a comma before the Windows 7 qualifier.
    if (len(descriptions) == len(buttons) + 1 and text(buttons[0]).startswith("Win7")
            and descriptions[0].endswith(",") and descriptions[1].endswith("(Windows 7)")):
        descriptions[:2] = [" ".join(descriptions[:2])]
    dates = values["更新时间"].split("/")
    sizes = values["文件大小"].split("/")
    require(len(buttons) == len(dates) == len(sizes) == len(descriptions),
            "驱动卡片的系统、日期、大小与软件描述未能逐项对应")
    result = []
    for button, date, size, description in zip(buttons, dates, sizes, descriptions, strict=True):
        system = text(button)
        if detail and values[first] == "64位":
            system += " 64"
        require(not any(row["system"] == system for row in result), "驱动卡片出现重复的操作系统")
        require(date.strip() and size.strip(), "驱动卡片缺少对应系统的日期或大小")
        result.append({"system": system, "date": date.strip(), "size": size.strip(),
                       "description": description, "url": link(button, url)})
    return values, result


def drivers(doc: HtmlElement, url: str) -> Page:
    match = DIRECTORY.fullmatch(urlsplit(url).path)
    require(match, "无法识别驱动分组")
    section = match[1]
    base = f"{ORIGIN}/{section}/"
    total = f"{ORIGIN}/download/"
    menus = doc.find_class("download-menu")
    groups = {}
    if menus:
        menu = one(doc, "download-menu")
        anchors = nodes(menu, ".//a")
        check_coverage(menu, anchors)
        for anchor in anchors:
            target = link(anchor, url)
            slug = DIRECTORY.fullmatch(urlsplit(target).path)
            if not slug and target.endswith("/") and eligible(target):
                continue
            require(slug and not slug[2] and target == f"{ORIGIN}/{slug[1]}/" and target not in groups,
                    "驱动分组出现无法识别或重复的目录")
            groups[target] = text(anchor)
        require(total in groups and base in groups and link(one(menu, "active"), url) == base,
                "驱动分组与请求地址不一致")
    else:
        require(url == total and not doc.find_class("header"), "官网驱动分组目录缺失")
    more = ()
    if doc.find_class("Pages"):
        _, more = pagination(doc, url, section)
    else:
        require(not match[2], "缺少驱动分页")
    directory = one(doc, "download-list")
    records, listing = [], []
    seen = set()
    cards = nodes(directory, "./div")
    check_coverage(directory, cards)
    check_body(doc, directory, *menus, *doc.find_class("Pages"))
    for index, card in enumerate(cards, start=1):
        label = text(one(card, "tit"))
        values, items = driver_rows(card, url)
        model = values["型号"]
        codes = sku_list(model)
        require(seen.isdisjoint(codes), "多个驱动卡片使用相同的产品编号")
        seen.update(codes)
        details = table(["字段", "页面记录"], [
            ["显卡型号", label], ["产品编号", model], ["软件语言", values["软体语言"]],
        ])
        systems = table(["操作系统", "页面更新时间", "页面软件描述", "页面文件大小", "下载来源"], [
            [row["system"], row["date"], row["description"], row["size"], f"[官方入口]({row['url']})"]
            for row in items
        ])
        listing.append([label, model, ", ".join(row["system"] for row in items)])
        records.append(record(
            f"ServiceSupport/DriverDownload/{'-'.join(codes)}.md", url, label + " 驱动",
            "driver_entry", f"{details}\n\n## 按操作系统下载\n\n{systems}\n\n"
            "以上为瀚铠官网页面记录，安装前请按产品编号和操作系统核对官方入口。",
            f".download-list > div:nth-child({index})",
            facts={"model": model, "skus": codes, "drivers": items, "language": values["软体语言"]},
            related=(item["url"] for item in items), resources=assets(card, url),
        ))
    facts = {"entries": listing, "groups": groups, "pages": sorted((url, *more)), "directory": base}
    if url == total:
        records.append(record(
            "ServiceSupport/DriverDownload/index.md", url, "驱动下载", "driver_catalog",
            table(["产品", "产品编号", "操作系统"], listing), ".download-list",
            facts=facts, related=(*more, *(u for u in groups if u != total)),
        ))
        # Process every total page before its subgroups to retain stable row ownership.
        return Page(tuple(records), (*more, *(u for u in groups if u != total)))
    label = groups[base]
    records.append(record(
        f"ServiceSupport/DriverDownload/{urlsplit(url).path.strip('/')}.md", url,
        f"{label}驱动下载 第 {match[2] or 1} 页", "driver_group",
        f"[{label}驱动下载]({url})", ".download-menu .active",
        facts=facts, related=(total, *more),
    ))
    return Page(tuple(records), more)
