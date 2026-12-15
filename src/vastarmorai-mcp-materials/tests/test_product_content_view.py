"""Exercise product answers and the full evidence view through material search."""
from __future__ import annotations

from pathlib import Path

import pytest

from vastarmorai_mcp_materials.materials import MaterialIndex

from .helpers import make_config, write_material


PRODUCT_SOURCE = "https://example.com/products/sample"
PRODUCT_BODY = """- 产品编号：AH-SAMPLE1、AH-SAMPLE2

## 规格与机箱兼容性

| 显卡尺寸 | 220 x 98 x 42 mm |

## 新增的散热说明

散热器占用两个扩展槽。

## 参数附件核验

维护记录：附件编号 SAMPLE-SHEET。

### 网页与附件的差异

网页和参数表按不同顺序列出三个方向的尺寸。

### 附件处理记录

这是内部下载记录。

## 驱动下载

本页的驱动下载说明。
"""


def product_index(tmp_path: Path, driver_skus: tuple[str, ...] = ()) -> MaterialIndex:
    write_material(
        tmp_path, "Products/catalogue/new-card.md", title="示例显卡",
        source_url=PRODUCT_SOURCE, page_type="product_detail", body=PRODUCT_BODY,
    )
    for sku in driver_skus:
        write_material(
            tmp_path, f"ServiceSupport/DriverDownload/{sku}.md", title=f"{sku} 驱动下载",
            source_url=f"https://example.com/drivers/{sku}", body=f"- 产品编号：{sku}", page_type="driver_entry",
        )
    return MaterialIndex(make_config(tmp_path).materials)


def test_product_query_keeps_specifications_new_sections_and_attachment_caveats(tmp_path: Path) -> None:
    result, = product_index(tmp_path).search("Products", "AH-SAMPLE1 尺寸", limit=1)["results"]
    assert result["sourceUrl"] == PRODUCT_SOURCE
    assert result["pageType"] == "product_detail"
    assert "220 x 98 x 42 mm" in result["content"]
    assert "散热器占用两个扩展槽" in result["content"]
    assert "按不同顺序列出三个方向的尺寸" in result["content"]
    assert "SAMPLE-SHEET" not in result["content"]
    assert "内部下载记录" not in result["content"]
    assert "参数附件核验" in result["omittedSections"]


@pytest.mark.parametrize(
    ("driver_skus", "driver_block_omitted"),
    [((), False), (("AH-SAMPLE1",), False), (("AH-SAMPLE1", "AH-SAMPLE2"), True)],
)
def test_driver_details_remain_available_until_all_product_skus_have_driver_cards(
    tmp_path: Path, driver_skus: tuple[str, ...], driver_block_omitted: bool,
) -> None:
    result, = product_index(tmp_path, driver_skus).search("Products", "AH-SAMPLE1 尺寸", limit=1)["results"]
    assert ("驱动下载" in result["omittedSections"]) is driver_block_omitted
    assert ("本页的驱动下载说明" in result["content"]) is not driver_block_omitted


@pytest.mark.parametrize("query", ["参数附件", "核验记录", "SHA"])
def test_attachment_or_verification_query_returns_the_full_body(tmp_path: Path, query: str) -> None:
    result, = product_index(tmp_path).search("Products", f"AH-SAMPLE1 {query}", limit=1)["results"]
    assert result["sourceUrl"] == PRODUCT_SOURCE
    assert "omittedSections" not in result
    assert PRODUCT_BODY.strip() in result["content"]
