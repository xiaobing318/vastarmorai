"""Product page fields and their attachment references."""
from __future__ import annotations

from .helpers import make_config, write_material

from vastarmorai_mcp_materials.materials import MaterialIndex


ARCHIVE = "../../_assets/parameters/" + "1" * 64 + ".xlsx"
DOWNLOAD = "https://www.vastarmor.com/static/upload/file/example.xlsx"
ROW = "| TBP | 205W | 样卡!B31 | 附件新增字段 |"
AUDIT = f"""- 产品编号：AH-SAMPLE1

## 产品资料下载

- [产品参数]({DOWNLOAD})

## 参数附件核验

[保存的官网原始参数表]({ARCHIVE}) · [官网来源]({DOWNLOAD})

附件工作表为“样卡”，匹配列为 B，按完整 SKU 匹配：AH-SAMPLE1。

| 参数 | 附件原文 | 单元格 | 与本页规格的关系 |
| --- | --- | --- | --- |
| 热管 | 3根 | 样卡!B27 | 附件新增字段 |
{ROW}
"""


def attachment_index(tmp_path, body=AUDIT, *, metadata="", limit=6000, title="样卡"):
    page = write_material(
        tmp_path, "Products/cards/sample/test.md", title=title, page_type="product_detail",
        source_url="https://www.vastarmor.com/cards/sample.html", body=body,
    )
    header = f'asset_urls = ["{DOWNLOAD}", "{ARCHIVE}"]\n{metadata}\n'
    page.write_text(page.read_text(encoding="utf-8").replace("+++\n", "+++\n" + header, 1), encoding="utf-8")
    return MaterialIndex(make_config(tmp_path, per_result_limit=limit).materials)


SHARED_CLOCK = "| 基础频率 | Up to 1320 MHz | 样卡!B5 | 与网页一致（忽略空格和单位排版） |"
WEB_CLOCK = "| 基础频率 | Up to 1320MHz |"
MATCHING = AUDIT.replace("## 产品资料下载", f"## 规格\n\n{WEB_CLOCK}\n\n## 产品资料下载").replace(
    "| 热管 |", f"{SHARED_CLOCK}\n| 热管 |"
)
