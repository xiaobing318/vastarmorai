"""Preserve every official listing even when several store URLs have the same missing ID."""

from __future__ import annotations

from urllib.parse import parse_qs, urlsplit

from lxml.html import HtmlElement

from .common import assets, check_body, check_coverage, link, nodes, one, record, require, table, text
from .contracts import Page


def _contacts(node: HtmlElement) -> list[list[str]]:
    tables = nodes(node, ".//table")
    require(len(tables) == 1, "经销商表格结构变化")
    headings = nodes(node, ".//tr/th")
    check_coverage(node, [*headings, *nodes(node, ".//tr/td")])
    header = [text(el) for el in headings]
    require(header == ["负责区域", "负责城市", "负责人", "联系电话"], "经销商表头发生变化")
    area, remaining = "", 0
    result = []
    for row in nodes(node, ".//tr[td]"):
        cells = nodes(row, "./td")
        if not remaining:
            area = text(cells[0])
            remaining = int(cells.pop(0).get("rowspan", 1))
        require(remaining > 0 and len(cells) == 3, "经销商区域与电话无法逐行对应")
        result.append([area, *(text(cell) for cell in cells)])
        remaining -= 1
    require(remaining == 0, "经销商区域存在缺失行")
    return result


def network(doc: HtmlElement, url: str) -> Page:
    stores = one(doc, "Hankai_list")
    dealers = one(doc, "HankaiDealer_list")
    check_body(doc, stores, dealers, labels=("瀚铠合作店铺瀚铠经销商服务",))
    entries, descriptions, conflicts = [], [], []
    groups = nodes(stores, "./div")
    check_coverage(stores, groups)
    for group in groups:
        heading = one(group, "bit")
        items = nodes(group, ".//a")
        check_coverage(group, [heading, *items])
        platform = text(heading)
        descriptions.append("## " + platform)
        for item in items:
            name = text(item)
            raw = item.get("href", "").strip()
            target = link(item, url) if raw and not raw.lower().startswith(("#", "javascript:")) else ""
            entries.append({"platform": platform, "title": name, "url": target})
            if not target:
                note = f"{name}的官网入口为空，暂时无法提供店铺链接。"
                conflicts.append(note)
                descriptions.append(f"- {note}")
                continue
            query = parse_qs(urlsplit(target).query, keep_blank_values=True)
            if "" in query.get("mall_id", []):
                note = f"{name}的官网链接缺少 mall_id，无法据此确定店铺编号。"
                conflicts.append(note)
                descriptions.append(f"- {note} 原始入口 {target}")
            else:
                descriptions.append(f"- [{name}]({target})")
    rows = _contacts(dealers)
    return Page((
        record("SalesNetwork/index.md", url, "销售网络", "catalog",
               "合作店铺与经销商服务", ".SalesNetwork", role="sales"),
        record("SalesNetwork/PartnerStores/index.md", url, "合作店铺", "partner_stores",
               "\n\n".join(descriptions), ".Hankai_list", facts={"stores": entries, "conflicts": conflicts},
               related=(item["url"] for item in entries if item["url"]), resources=assets(stores, url)),
        record("SalesNetwork/DistributorService/index.md", url, "经销商服务", "distributor_contacts",
               table(["区域", "覆盖省市", "联系人", "电话"], rows), ".HankaiDealer_list",
               facts={"contacts": rows}, resources=assets(dealers, url)),
    ))
