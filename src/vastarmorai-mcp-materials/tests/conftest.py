"""Shared MCP test configuration. The project test runner isolates artifacts."""

import pytest

from vastarmorai_mcp_materials.materials import MaterialIndex

from .helpers import make_config, write_material


@pytest.fixture(scope="module")
def incomplete_support_index(tmp_path_factory: pytest.TempPathFactory) -> MaterialIndex:
    root = tmp_path_factory.mktemp("incomplete-support")
    for filename, title in (
        ("DropDriver.md", "显卡故障排查--掉驱动篇"),
        ("08.md", "显卡故障排查--点不亮篇"),
        ("10.md", "显卡故障排查--花屏篇"),
        ("01.md", "瀚铠显卡支架安装指南"),
        ("05.md", "AMD显卡驱动安装视频教程"),
    ):
        write_material(
            root, f"ServiceSupport/TechnicalSupport/{filename}", title=title,
            source_url=f"https://example.com/articles/{filename}", page_type="technical_support_article",
            body="正文不可用。", transcription_status="unverified",
        )
    write_material(
        root, "ServiceSupport/WarrantyPolicy/index.md", title="显卡质保政策",
        source_url="https://example.com/warranty", body="测试质保政策。",
    )
    write_material(
        root, "ServiceSupport/UserManual/index.md", title="显卡使用说明",
        source_url="https://example.com/manual", body="如何安装显卡、卸载旧显卡驱动和安装新驱动。",
        page_type="user_manual",
    )
    for gpu in ("9070", "9060"):
        write_material(
            root, f"ServiceSupport/DriverDownload/{gpu}.md", title=f"RX {gpu} XT 驱动下载",
            source_url=f"https://example.com/drivers/{gpu}", page_type="driver_entry",
            body=f"RX {gpu} XT 的驱动记录。",
        )
    return MaterialIndex(make_config(root).materials)

