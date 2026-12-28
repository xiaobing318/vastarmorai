"""Separate positive controls for the Office and PDF originals in §7.3.

Use the same seed as scenario_fixtures.cases. These are additional sources for
an independent comparison. The original corpus and its scores stay unchanged.
"""
from __future__ import annotations

from dataclasses import replace

from tests import scenario_fixtures as fx
from tests import scenario_fixtures_office as office
from tests import scenario_fixtures_pdf as pdf
from tests import scenario_fixtures_visual as art


def cases(seed: int = 502) -> tuple[fx.Case, ...]:
    """Preserve all answers, visual challenges and forbidden markers of the four source cases."""
    fx._check_seed(seed)
    source = {c.key: c for c in fx._documents(seed) if c.key in ("docx", "xlsx", "pptx", "pdf")}

    sku = fx._sku(seed, 14)
    picture = art.readings(sku, *fx._levels(seed, 14)).png()
    data = office.docx(sku, 18 + seed % 20, picture, f"STAFF-{sku}", public=True)
    image, warranty, repair = source["docx"].facts
    repair = replace(repair, original=f"{sku}\t寄回前请拍照留存序列号。", position="第 2 行，第 2 列返修说明")
    word = replace(source["docx"], key="public_docx", name="返修流程与保修手册.docx",
                   data=data, facts=(image, warranty, repair))

    sku = fx._sku(seed, 15)
    eco, boost = fx._levels(seed, 15, chart=True)
    data = office.xlsx(sku, 3410 + seed % 579, eco, boost, f"STAFF-{sku}", public=True)
    price, performance, chart = source["xlsx"].facts
    chart = replace(chart, original=f"{sku} · FPS\nECO {eco}\nBOOST {boost}")
    book = replace(source["xlsx"], key="public_xlsx", name="华东报价与帧率实测.xlsx",
                   data=data, facts=(price, performance, chart))

    sku = fx._sku(seed, 16)
    eco, boost = fx._levels(seed, 16, chart=True)
    picture = art.product(sku, 2 + seed % 2)
    data = office.pptx(sku, eco, boost, 3 + seed % 5, picture, f"STAFF-{sku}", public=True)
    image, chart, service = source["pptx"].facts
    chart = replace(chart, original=f"{sku} · FPS\nECO {eco}\nBOOST {boost}", position="第二个柱及同页右侧测试条件",
                    condition=fx.Condition("幻灯片 2", f"{sku} 游戏性能\n测试条件为 1080p · 高画质。"))
    deck = replace(source["pptx"], key="public_pptx", name="产品实测与服务说明.pptx",
                   data=data, facts=(image, chart, service))

    sku = fx._sku(seed, 17)
    days = 10 + seed % 13
    graphic = art.readings(sku, *fx._levels(seed, 17, chart=True), chart=True)
    data = pdf.manual(sku, days, graphic, f"STAFF-{sku}", public=True)
    title, image, policy = source["pdf"].facts
    title = replace(title, original=f"Service manual for model {sku}.")
    policy = replace(policy, original=f"Return {sku} within {days} days of delivery.", position="末页双语退货政策")
    manual = replace(source["pdf"], key="public_pdf", name="双语型号与退货指南.pdf",
                     data=data, facts=(title, image, policy))
    return word, book, deck, manual
