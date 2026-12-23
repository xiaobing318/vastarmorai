"""Product lists discover official leaves. Specifications come from individual leaves."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

from lxml.html import HtmlElement

from .common import (
    assets, check_body, check_coverage, lines, link, links, nodes, one, record, require, table, text, unique,
)
from .columns import eligible, excluded
from .contracts import ORIGIN, SEEDS, SERIES, Page, sku_list
from .drivers import driver_rows, fields


SERIES_SLUG = re.compile(r"[A-Za-z][A-Za-z0-9-]{0,63}")
DETAIL = re.compile(r"/(" + SERIES_SLUG.pattern + r")/([a-zA-Z0-9][a-zA-Z0-9_-]*)\.html")
ROOT = "Products/GraphicsCards"
_RESERVED = {"login", "logout", "admin", "user", "register", "service", "media", "product", "en",
             "api", "index", "static", "template", "uploadfiles", "whir", "whir-system",
             *(urlsplit(url).path.strip("/").casefold() for url in SEEDS)}


def series_name(slug: str) -> bool:
    return bool(SERIES_SLUG.fullmatch(slug) and slug.casefold() not in _RESERVED and not excluded(slug))


def _directory(name: str) -> str:
    return "SuperAlloy" if name == "superAlloy" else name


def _identity(title: str, overview: list[list[str]]) -> dict:
    labels = [key for key, _ in overview]
    require(len(set(labels)) == len(labels) and {"型号", "显存配置"} <= set(labels), "产品概览不完整")
    model = dict(overview)["型号"]
    return {"model": model, "skus": sku_list(model), "overview": overview, "title": title}


def catalog(doc: HtmlElement, url: str, series: str) -> Page:
    listing = one(doc, "pro-list")
    menu = one(doc, "download-menu")
    anchors = nodes(menu, ".//a")
    series_links = {link(a, url): text(a) for a in anchors}
    require(url in series_links and f"{ORIGIN}/vga/" in series_links
            and len(anchors) == len({address.casefold() for address in series_links}), "官网产品系列目录变化")
    # A new product section need not be a model series. Only a matching product card
    # on the overview (or the series page itself) can grant the specialised route.
    offered = {link(a, url).rsplit("/", 1)[0] + "/" for a in listing.xpath("./div/a[@href]")}
    series_links = {target: label for target, label in series_links.items()
                    if not (eligible(target) and target.endswith("/") and target not in offered)}
    for address in series_links:
        slug = urlsplit(address).path.strip("/")
        require(address == f"{ORIGIN}/{slug}/" and (slug == "vga" or series_name(slug)), "官网产品系列链接异常")
        if slug not in ("vga", *SERIES):
            require(doc.find_class("header"), "新增产品系列未获官网导航印证")
    if doc.find_class("header"):
        menu_links = nodes(one(doc, "header"), ".//li[a/@href='/product/']//dd/a")
        # The product navigation may also have non-series children. The listing itself
        # is the authority for product series and must still be present in navigation.
        advertised = {link(a, url) for a in menu_links}
        known = {f"{ORIGIN}/{folder}/" for folder in ("vga", *SERIES)}
        require(series_links.keys() <= advertised and (advertised & known) <= series_links.keys(),
                "产品系列与官网导航不一致")
        require(link(one(menu, "active"), url) == url, "返回的产品系列与请求页不一致")
    entries = []
    cards = nodes(listing, "./div")
    check_body(doc, menu, listing)
    check_coverage(listing, cards)
    for card in cards:
        anchors = nodes(card, "./a")
        require(len(anchors) == 1, "目录条目关联多个产品详情")
        detail = link(anchors[0], url)
        match = DETAIL.fullmatch(urlsplit(detail).path)
        require(detail == ORIGIN + urlsplit(detail).path and match and f"{ORIGIN}/{match[1]}/" in series_links
                and (series == "vga" or match[1] == series),
                "产品详情链接与系列不一致")
        pairs = nodes(card, ".//dl/dt | .//dl/dd")
        check_coverage(card, [one(card, "tit"), *pairs])
        overview = fields(pairs, "wz")
        entries.append({"url": detail, **_identity(text(one(card, "tit")), overview)})
    destinations = unique(entry["url"] for entry in entries)
    require(len(entries) == len(destinations), "产品目录中发现重复的详情地址")
    codes = [code for entry in entries for code in entry["skus"]]
    require(len(set(codes)) == len(codes), "产品目录中同一产品编号关联多个详情页")
    rows = [[f"[{entry['title']}]({entry['url']})", entry["model"]] for entry in entries]
    records = []
    if series == "vga":
        targets = {address: label for address, label in series_links.items() if address != url}
        require(targets and all(leaf.rsplit("/", 1)[0] + "/" in targets for leaf in destinations),
                "产品详情与目录之间缺少对应关系")
        records.append(record(
            "Products/index.md", url, "产品资料目录", "catalog",
            "\n".join(f"- [{label}]({address})" for address, label in targets.items()),
            ".download-menu", related=targets, facts={"series": targets}, role="products",
        ))
        path, kind, heading = f"{ROOT}/index.md", "catalog", "显卡与扩展坞产品总览"
        destinations = unique((*targets, *destinations))
    else:
        path, kind, heading = f"{ROOT}/{_directory(series)}/index.md", "product_series", series_links[url] + "系列"
    records.append(record(
        path, url, heading, kind, table(["产品", "产品编号"], rows),
        ".pro-list", facts={"entries": entries}, related=destinations, resources=assets(listing, url),
        role="graphics_cards",
    ))
    return Page(tuple(records), destinations)


def picture_archives(facts: dict) -> tuple[str, ...]:
    """Only a specifically labelled product download can authorize a ZIP."""
    downloads = facts.get("downloads", ())
    other = {target.partition("#")[0] for name, target in downloads if name != "产品图片"}
    other.update(row["url"].partition("#")[0] for row in facts.get("drivers", ()))
    return unique(target for name, target in downloads if name == "产品图片" and target.partition("#")[0] not in other
                  and target.startswith((ORIGIN + "/", "https://www.vastarmor.com/"))
                  and urlsplit(target).path.lower().endswith(".zip"))


def product(doc: HtmlElement, url: str, series: str, stem: str) -> Page:
    head, tabs = one(doc, "Pro_con"), one(doc, "Pro-info-two")
    title_node = one(head, "tit_shell")
    title = text(title_node)
    pairs = nodes(one(head, "introd"), ".//li")
    overview = fields(pairs, "wz")
    facts = _identity(title, overview)
    specification_panel = one(tabs, "Tab_onc_two")
    spec_nodes = nodes(specification_panel, ".//li")
    specs = fields(spec_nodes, "txt")
    notices = specification_panel.find_class("tishi")
    check_coverage(specification_panel, [*spec_nodes, *notices])
    disclaimer = "\n\n".join(text(item) for item in notices)
    if disclaimer:
        facts["disclaimer"] = disclaimer
    labels = {label for label, _ in specs}
    required = {"型号", "尺寸", "上行接口"} if series == "eGPU-Dock" else {"显存大小", "显卡尺寸", "建议电源"}
    require(required <= labels and len(labels) == len(specs), "官网产品规格字段不完整或重复")
    if "型号" in labels:
        require(sku_list(dict(specs)["型号"]) == facts["skus"], "产品详情的型号与规格表不一致")
    intro = one(tabs, "Tab_onc_one")
    facts.update(specifications=specs, description_images=list(assets(intro, url, images_only=True)))
    downloads = one(tabs, "Tab_onc_three")
    attachment_rows = []
    for item in downloads.find_class("ol"):
        name = text(one(item, "name"))
        anchors = nodes(item, ".//a")
        require(len(anchors) == 1, "产品附件链接对应不明确")
        a = anchors[0]
        check_coverage(item, (one(item, "name"), a))
        require(text(a) == "下载", "下载按钮包含未覆盖的内容")
        target = link(a, url) if a.get("href", "").strip() else ""
        attachment_rows.append([name, target])
    facts["downloads"] = attachment_rows
    # Do not present the generic driver panel of a dock as a dedicated driver.
    driver = one(downloads, "drive_box").getparent()
    values, items = driver_rows(driver, url, detail=True)
    check_coverage(downloads, [*downloads.find_class("ol"), driver], labels=("产品下载",))
    check_body(doc, title_node, *pairs, intro, specification_panel, downloads,
               labels=("产品介绍产品参数下载",))
    facts["driver"] = values
    facts["drivers"] = [] if series == "eGPU-Dock" else items
    facts["series"] = series
    # Gallery originals belong to this SKU, but their appearance cannot establish a specification.
    facts["gallery_images"] = list(assets(one(doc, "Pro-info-one"), url, images_only=True))
    content = [
        f"## 产品身份\n\n- 产品编号：{facts['model']}\n- 所属系列：{series}",
        "## 官网概览\n\n" + table(["参数", "官网记录"], overview),
        "## 完整规格\n\n" + table(["参数", "官网记录"], specs),
    ]
    if disclaimer:
        content.append("## 官网声明\n\n" + disclaimer)
    paragraphs = lines(intro)
    if paragraphs:
        content.append("## 产品介绍\n\n" + "\n\n".join(paragraphs))
    if attachment_rows:
        content.append("## 产品资料下载\n\n" + "\n".join(
            f"- [{name}]({target})" if target else f"- {name}链接为空"
            for name, target in attachment_rows
        ))
    return Page((record(
        f"{ROOT}/{_directory(series)}/{stem}.md", url, title, "product_detail",
        "\n\n".join(content), ".Pro_con, .Pro-info-two", facts=facts,
        related=(f"{ORIGIN}/{series}/", f"{ORIGIN}/download/", *links(tabs, url)),
        resources=(*facts["gallery_images"], *assets(tabs, url), *picture_archives(facts)),
    ),))
