from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from vastarmorai_mcp_materials import materials
from vastarmorai_mcp_materials.materials import MaterialIndex, _normalise, _truncate

from .helpers import make_config, write_material


def test_product_search_prioritises_exact_model_and_preserves_sources() -> None:
    with TemporaryDirectory(prefix="vastarmor-materials-") as temporary:
        root = Path(temporary)
        write_material(
            root,
            "Products/GraphicsCards/SuperAlloy/product37-1.md",
            title="VASTARMOR Radeon™ RX 9070 XT 超合金ULTRA 升级版",
            source_url="https://www.vastarmor.com.cn/superAlloy/product37-1.html",
            body=(
                "型号 AH-9070XT16TVCCBRG8R，Boost 频率最高 3100 MHz。"
                "显存 16GB GDDR6，位宽 256-bit，流处理器 4096 个。"
            ),
            related_urls=("https://www.vastarmor.com.cn/download/",),
        )
        write_material(
            root,
            "Products/GraphicsCards/Alloy/other.md",
            title="Radeon RX 9060 XT",
            source_url="https://www.vastarmor.com.cn/Alloy/other.html",
            body="另一款显卡。",
        )
        index = MaterialIndex(make_config(root).materials)

        result = index.search("Products", "RX 9070 XT 超合金 ULTRA", limit=2)

        assert result["results"][0]["sourceUrl"].endswith("product37-1.html")
        assert "3100 MHz" in result["results"][0]["content"]
        assert result["results"][0]["relatedUrls"] == ["https://www.vastarmor.com.cn/download/"]


def test_explicit_product_model_and_specifications_outrank_series_catalog() -> None:
    with TemporaryDirectory(prefix="vastarmor-materials-") as temporary:
        root = Path(temporary)
        write_material(
            root,
            "Products/GraphicsCards/SuperAlloy/index.md",
            title="超合金系列",
            source_url="https://www.vastarmor.com.cn/superAlloy/",
            body=(
                "| 产品 | 型号 | 核心频率 | 显存 |\n"
                "| --- | --- | --- | --- |\n"
                "| RX 9070 XT | AH-9070XT16TVCCBRG8R | 3100 MHz | 16GB |"
            ),
        )
        write_material(
            root,
            "Products/GraphicsCards/SuperAlloy/product37-1.md",
            title="VASTARMOR Radeon RX 9070 XT 超合金 ULTRA 升级版",
            source_url="https://www.vastarmor.com.cn/superAlloy/product37-1.html",
            body=(
                "## 识别信息\n\n"
                "- 型号：AH-9070XT16TVCCBRG8R\n\n"
                "## 完整参数\n\n"
                "| 参数 | 值 |\n"
                "| --- | --- |\n"
                "| 加速频率 | Up to 3100 MHz |\n"
                "| 显存大小 | 16GB |"
            ),
        )
        index = MaterialIndex(make_config(root).materials)

        result = index.search("Products", "AH-9070XT16TVCCBRG8R 3100 MHz", limit=2)

        assert "AH-9070XT16TVCCBRG8R" in result["results"][0]["content"]
        assert "完整参数" in result["results"][0]["content"]
        assert result["results"][0]["score"] > result["results"][1]["score"]


def test_exact_driver_leaf_outranks_driver_catalog() -> None:
    with TemporaryDirectory(prefix="vastarmor-materials-") as temporary:
        root = Path(temporary)
        write_material(
            root,
            "ServiceSupport/DriverDownload/index.md",
            title="驱动下载",
            source_url="https://www.vastarmor.com.cn/download/",
            body=(
                "| 序号 | 产品 | 型号 | 页面更新时间 | 页面软件描述 |\n"
                "| ---: | --- | --- | --- | --- |\n"
                "| 13 | RX 9070 XT | AH-9070XT16TVCCBRG8R | 2026-02 | "
                "Adrenalin 26.2.2 (WHQL Recommended) |"
            ),
        )
        write_material(
            root,
            "ServiceSupport/DriverDownload/013-AH-9070XT16TVCCBRG8R.md",
            title="Radeon RX 9070 XT 超合金ULTRA 升级版 驱动",
            source_url="https://www.vastarmor.com.cn/download/",
            body=(
                "| 字段 | 页面记录 |\n"
                "| --- | --- |\n"
                "| 显卡型号 | Radeon RX 9070 XT 超合金ULTRA 升级版 |\n"
                "| 产品编号 | AH-9070XT16TVCCBRG8R |\n"
                "| 软件描述 | Adrenalin 26.2.2 (WHQL Recommended) |"
            ),
        )
        index = MaterialIndex(make_config(root).materials)

        result = index.search(
            "ServiceSupport", "AH-9070XT16TVCCBRG8R 驱动 26.2.2", limit=2
        )

        assert "产品编号 | AH-9070XT16TVCCBRG8R" in result["results"][0]["content"]
        assert result["results"][0]["score"] > result["results"][1]["score"]
        assert "页面记录的确切驱动版本" in result["answerGuidance"]
        assert result["results"][0]["pageType"] == "test_page"
        assert result["results"][0]["collectedAt"] == "2026-08-15"
        assert result["results"][0]["verifiedAt"] == "2026-08-15"
        assert result["results"][0]["transcriptionStatus"] == "not_required"
        assert "responseMode" not in result
        assert "safeAnswer" not in result


def test_categories_are_isolated_and_empty_query_returns_overview() -> None:
    with TemporaryDirectory(prefix="vastarmor-materials-") as temporary:
        root = Path(temporary)
        (root / "README.md").write_text("# Material maintenance notes", encoding="utf-8")
        write_material(
            root,
            "Products/product.md",
            title="产品资料",
            source_url="https://www.vastarmor.com.cn/vga/",
            body="产品正文",
        )
        write_material(
            root,
            "ServiceSupport/driver.md",
            title="驱动下载",
            source_url="https://www.vastarmor.com.cn/download/",
            body="驱动正文",
        )
        index = MaterialIndex(make_config(root).materials)

        product_result = index.search("Products")
        support_result = index.search("ServiceSupport", "产品正文")

        assert [item["title"] for item in product_result["results"]] == ["产品资料"]
        assert support_result["results"] == []
        assert support_result["status"] == "no_results"
        assert "message" in support_result
        assert "warnings" not in product_result


def test_index_hot_reloads_changed_markdown() -> None:
    with TemporaryDirectory(prefix="vastarmor-materials-") as temporary:
        root = Path(temporary)
        document = write_material(
            root,
            "ServiceSupport/TechnicalSupport/article.md",
            title="显卡故障排查",
            source_url="https://mp.weixin.qq.com/s/example",
            body="最初内容",
        )
        index = MaterialIndex(make_config(root).materials)
        assert index.search("ServiceSupport", "新的排查步骤")["results"] == []

        document.write_text(document.read_text(encoding="utf-8") + "\n新的排查步骤：清洁安装驱动。\n", encoding="utf-8")
        stat = document.stat()
        os.utime(document, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

        result = index.search("ServiceSupport", "新的排查步骤")
        assert result["results"][0]["sourceUrl"] == "https://mp.weixin.qq.com/s/example"


@pytest.mark.parametrize("deletion_stage", ["after_scan", "before_read"])
def test_index_tolerates_material_deleted_during_refresh(
    monkeypatch: pytest.MonkeyPatch, deletion_stage: str
) -> None:
    with TemporaryDirectory(prefix="vastarmor-materials-") as temporary:
        root = Path(temporary)
        write_material(
            root, "Products/good.md", title="Good", source_url="https://example.com/good",
            body="Available material",
        )
        removed = write_material(
            root, "Products/removed.md", title="Removed", source_url="https://example.com/removed",
            body="Removed material",
        ).resolve()
        index = MaterialIndex(make_config(root).materials)
        if deletion_stage == "after_scan":
            original_scan = index._safe_markdown_files

            def scan_then_delete() -> list[Path]:
                files = original_scan()
                if removed.exists():
                    removed.unlink()
                return files

            monkeypatch.setattr(index, "_safe_markdown_files", scan_then_delete)
        else:
            original_parse = index._parse_document

            def delete_before_read(path: Path) -> materials.MaterialDocument:
                if removed.exists() and path.samefile(removed):
                    removed.unlink()
                return original_parse(path)

            monkeypatch.setattr(index, "_parse_document", delete_before_read)

        result = index.search("Products")

        assert result["status"] == "ok"
        assert [item["title"] for item in result["results"]] == ["Good"]
        assert "warnings" not in result
        assert index.diagnostic_snapshot() == (1, ())
        assert index.document_count == 1
        assert index.errors == ()


def test_index_retries_transient_read_error_without_metadata_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TemporaryDirectory(prefix="vastarmor-materials-") as temporary:
        root = Path(temporary)
        target = write_material(
            root, "Products/example.md", title="Available", source_url="https://example.com",
            body="Available material",
        ).resolve()
        index = MaterialIndex(make_config(root).materials)
        original_parse = index._parse_document
        attempts = 0

        def fail_first_read(path: Path) -> materials.MaterialDocument:
            nonlocal attempts
            if path.samefile(target):
                attempts += 1
                if attempts == 1:
                    raise PermissionError("private-file-occupation-secret")
            return original_parse(path)

        monkeypatch.setattr(index, "_parse_document", fail_first_read)
        first = index.search("Products")
        second = index.search("Products")

        assert first["status"] == "partial"
        assert first["results"] == []
        assert "PermissionError" in first["warnings"][0]
        assert "private-file-occupation-secret" not in first["warnings"][0]
        assert second["status"] == "ok"
        assert [item["title"] for item in second["results"]] == ["Available"]
        assert "warnings" not in second
        assert attempts == 2


def test_index_detects_atomic_replacement_preserving_size_and_mtime() -> None:
    with TemporaryDirectory(prefix="vastarmor-materials-") as temporary:
        root = Path(temporary)
        target = root / "Products/example.md"
        target.parent.mkdir()
        target.write_text("# Old\n\nshared old\n", encoding="utf-8")
        index = MaterialIndex(make_config(root).materials)
        assert index.search("Products")["results"][0]["title"] == "Old"
        original_stat = target.stat()
        replacement = target.with_suffix(".tmp")
        replacement.write_text("# New\n\nshared new\n", encoding="utf-8")
        os.utime(replacement, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        os.replace(replacement, target)
        assert target.stat().st_mtime_ns == original_stat.st_mtime_ns
        assert target.stat().st_size == original_stat.st_size

        result = index.search("Products")

        assert result["status"] == "ok"
        assert [item["title"] for item in result["results"]] == ["New"]
        assert "shared new" in result["results"][0]["content"]
        assert index.search("Products", "old")["results"] == []


def test_search_uses_one_snapshot_when_refresh_occurs_during_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TemporaryDirectory(prefix="vastarmor-materials-") as temporary:
        root = Path(temporary)
        write_material(
            root, "Products/good.md", title="Original", source_url="https://example.com",
            body="shared material",
        )
        broken = root / "Products/broken.md"
        broken.write_text("+++\ntitle = [broken\n+++\n", encoding="utf-8")
        index = MaterialIndex(make_config(root).materials)
        original_score = materials._score
        refreshed = False

        def refresh_during_score(document: materials.MaterialDocument, query: str) -> float:
            nonlocal refreshed
            if not refreshed:
                refreshed = True
                broken.write_text("# Repaired\n\nshared material\n", encoding="utf-8")
                assert index.refresh_if_changed() is True
                assert index.document_count == 2
                assert index.errors == ()
                assert index.diagnostic_snapshot() == (2, ())
            return original_score(document, query)

        monkeypatch.setattr(materials, "_score", refresh_during_score)
        first = index.search("Products", "shared")
        second = index.search("Products", "shared")

        assert [item["title"] for item in first["results"]] == ["Original"]
        assert first["status"] == "partial"
        assert "Products/broken.md" in first["warnings"][0]
        assert {item["title"] for item in second["results"]} == {"Original", "Repaired"}
        assert second["status"] == "ok"
        assert "warnings" not in second


def test_unverified_transcription_guidance_is_explicit() -> None:
    with TemporaryDirectory(prefix="vastarmor-materials-") as temporary:
        root = Path(temporary)
        write_material(
            root,
            "ServiceSupport/TechnicalSupport/unverified.md",
            title="未核验故障文章",
            source_url="https://mp.weixin.qq.com/s/unverified",
            related_urls=(
                "https://mp.weixin.qq.com/mp/appmsgalbum?album_id=unverified",
                "https://mp.weixin.qq.com/s/unverified",
            ),
            body="正文目前无法读取。",
            transcription_status="unverified",
        )
        index = MaterialIndex(make_config(root).materials)

        result = index.search("ServiceSupport", "未核验故障文章")

        assert result["results"][0]["transcriptionStatus"] == "unverified"
        assert "不推断文章中的具体步骤" in result["answerGuidance"]
        assert result["responseMode"] == "source_unverified"
        assert "未核验" in result["safeAnswer"]
        assert "https://mp.weixin.qq.com/s/unverified" in result["safeAnswer"]
        assert "[原始页面](https://mp.weixin.qq.com/s/unverified)" in result["safeAnswer"]
        assert (
            "[相关页面](https://mp.weixin.qq.com/mp/appmsgalbum?album_id=unverified)"
            in result["safeAnswer"]
        )
        assert result["safeAnswer"].count("https://mp.weixin.qq.com/s/unverified") == 1


def test_complete_troubleshooting_question_recalls_unverified_article() -> None:
    with TemporaryDirectory(prefix="vastarmor-materials-") as temporary:
        root = Path(temporary)
        for index in range(1, 7):
            write_material(
                root,
                f"ServiceSupport/DriverDownload/{index:03d}.md",
                title=f"Radeon RX 9070 XT 超合金ULTRA 升级版 驱动 {index}",
                source_url="https://www.vastarmor.com.cn/download/",
                body=(
                    "| 字段 | 页面记录 |\n"
                    "| --- | --- |\n"
                    "| 显卡型号 | Radeon RX 9070 XT 超合金ULTRA 升级版 |\n"
                    f"| 产品编号 | TEST-{index} |"
                ),
            )
        article_url = "https://mp.weixin.qq.com/s/drop-driver"
        album_url = "https://mp.weixin.qq.com/mp/appmsgalbum?album_id=example"
        write_material(
            root,
            "ServiceSupport/TechnicalSupport/DropDriver.md",
            title="显卡故障排查--掉驱动篇",
            source_url=article_url,
            related_urls=(album_url, article_url),
            body=(
                "正文无法读取。在正文能够由人工验证前，不得把文章标题推断成具体故障处理步骤。"
            ),
            page_type="technical_support_article",
            transcription_status="unverified",
        )
        index = MaterialIndex(make_config(root).materials)

        result = index.search(
            "ServiceSupport",
            "我购买了 VASTARMOR Radeon™ RX 9070 XT 超合金ULTRA 升级版显卡，"
            "但是出现了掉驱动的现象，我应该怎么处理？",
            limit=5,
        )

        article = next(
            item
            for item in result["results"]
            if item["sourceUrl"] == article_url
        )
        assert article["pageType"] == "technical_support_article"
        assert article["transcriptionStatus"] == "unverified"
        assert article["sourceUrl"] == article_url
        assert article["relatedUrls"] == [album_url, article_url]
        assert "引用其精确 sourceUrl 和相关 relatedUrls" in result["answerGuidance"]
        assert "不推断文章中的具体步骤" in result["answerGuidance"]
        assert result["results"].index(article) < 2
        assert result["responseMode"] == "source_unverified"
        assert article_url in result["safeAnswer"]
        assert album_url in result["safeAnswer"]
        assert result["safeAnswer"].count(article_url) == 1


def test_invalid_front_matter_is_reported_without_breaking_search() -> None:
    with TemporaryDirectory(prefix="vastarmor-materials-") as temporary:
        root = Path(temporary)
        target = root / "SocialMedia/ProductNews/broken.md"
        target.parent.mkdir(parents=True)
        target.write_text("+++\ntitle = [broken\n+++\nbody", encoding="utf-8")
        index = MaterialIndex(make_config(root).materials)

        result = index.search("SocialMedia")

        assert result["results"] == []
        assert "warnings" in result
        assert "broken.md" in result["warnings"][0]


def test_symlink_escaping_material_root_is_ignored() -> None:
    with TemporaryDirectory(prefix="vastarmor-materials-") as temporary, TemporaryDirectory(
        prefix="vastarmor-outside-"
    ) as outside_temporary:
        root = Path(temporary)
        outside = Path(outside_temporary) / "secret.md"
        outside.write_text("# 不应读取\nsecret", encoding="utf-8")
        link = root / "Products/escaped.md"
        link.parent.mkdir(parents=True)
        try:
            link.symlink_to(outside)
        except OSError:
            pytest.skip("Creating symlinks is unavailable in this Windows environment")
        index = MaterialIndex(make_config(root).materials)
        assert index.search("Products")["results"] == []


def test_unicode_normalisation_and_truncation_do_not_contain_mojibake() -> None:
    normalised = _normalise("Radeon™ VASTARMOR®")
    truncated, was_truncated = _truncate("显卡参数详细内容", 5)

    assert normalised == "radeon vastarmor"
    assert truncated == "显卡参数…"
    assert was_truncated is True
    assert "â" not in truncated
    assert "�" not in truncated


def test_search_enforces_per_result_and_total_character_budgets() -> None:
    with TemporaryDirectory(prefix="vastarmor-materials-") as temporary:
        root = Path(temporary)
        for index, title in enumerate(("A 产品", "B 产品", "C 产品"), start=1):
            write_material(
                root,
                f"Products/{index}.md",
                title=title,
                source_url=f"https://www.vastarmor.com.cn/product/{index}",
                body="共同匹配词 " + ("长正文" * 30),
            )
        index = MaterialIndex(
            make_config(root, per_result_limit=12, total_limit=20).materials
        )

        result = index.search("Products", "共同匹配词", limit=3)

        assert result["status"] == "ok"
        assert len(result["results"]) == 2
        assert all(len(item["content"]) <= 12 for item in result["results"])
        assert sum(len(item["content"]) for item in result["results"]) <= 20
        assert result["truncated"] is True


def test_manual_and_warranty_aliases_normalise_once() -> None:
    for word in ("使用手册", "使用说明书", "说明书", "手册", "使用说明"):
        assert materials._search_text(word) == "使用说明"
    assert materials._search_text("保修政策") == "质保政策"
    text = materials._search_text("RX 9070 XT 使用手册和使用说明书")
    assert "使用使用说明" not in text
    assert text.count("使用说明") == 2


def test_table_header_rows_are_not_specification_fields() -> None:
    body = (
        "| 参数 | 官网记录 |\n| --- | --- |\n| 显卡尺寸 | 332 x 134 x 51.5 mm |\n\n"
        "| 未登记的表头 | 另一列 |\n\n| :--- | ---: |\n| 建议电源 | 850W |\n\n"
        "| 官网字段 | 页面记录 |\n| 更新时间 | 2025-06 |\n"
    )
    _, specifications = materials._extract_explicit_fields(body)
    assert specifications == ("显卡尺寸 332 x 134 x 51.5 mm", "建议电源 850W", "更新时间 2025-06")


def test_string_coverage_notes_and_related_urls_are_returned_as_lists(tmp_path: Path) -> None:
    target = write_material(tmp_path, "Products/example.md", title="RX 9070 XT",
                            source_url="https://example.com/product", body="已有产品资料")
    raw = target.read_text(encoding="utf-8")
    raw = raw.replace("related_urls = []", 'related_urls = "https://example.com/related"')
    raw = raw.replace('language = "zh-CN"', 'language = "zh-CN"\ncoverage_notes = "单条覆盖说明"')
    target.write_text(raw, encoding="utf-8")

    result = MaterialIndex(make_config(tmp_path).materials).search("Products", "RX 9070 XT")["results"][0]

    assert result["coverageNotes"] == ["单条覆盖说明"]
    assert result["relatedUrls"] == ["https://example.com/related"]


@pytest.mark.parametrize("source_status", ["changed_unverified", "unavailable"])
@pytest.mark.parametrize("category,relative_path,title,query", [
    ("Products", "Products/example.md", "RX 9070 XT", "RX 9070 XT"),
    ("ServiceSupport", "ServiceSupport/TechnicalSupport/black.md", "黑屏怎么办", "黑屏怎么办"),
])
def test_unverified_source_status_requires_safe_answer(
    tmp_path: Path, source_status: str, category: str, relative_path: str, title: str, query: str,
) -> None:
    source_url = "https://example.com/changed"
    target = write_material(tmp_path, relative_path, title=title, source_url=source_url,
                            body="旧正文记录。", transcription_status="not_required")
    raw = target.read_text(encoding="utf-8")
    target.write_text(
        raw.replace('language = "zh-CN"', f'language = "zh-CN"\nsource_status = "{source_status}"'),
        encoding="utf-8",
    )

    response = MaterialIndex(make_config(tmp_path).materials).search(category, query)

    assert response["results"][0]["transcriptionStatus"] == "not_required"
    assert response["results"][0]["sourceStatus"] == source_status
    assert response["responseMode"] == "source_unverified"
    assert [scope["status"] for scope in response["evidenceScopes"]] == ["unverified"]
    assert source_url in response["safeAnswer"]
    assert "不推断文章中的具体步骤" in response["answerGuidance"]


def test_metadata_unchanged_source_remains_usable(tmp_path: Path) -> None:
    target = write_material(tmp_path, "ServiceSupport/SmartQA/index.md", title="智能问答",
                            source_url="https://example.com/qa", body="智能问答入口。")
    raw = target.read_text(encoding="utf-8")
    target.write_text(
        raw.replace('language = "zh-CN"', 'language = "zh-CN"\nsource_status = "metadata_unchanged"'),
        encoding="utf-8",
    )

    response = MaterialIndex(make_config(tmp_path).materials).search("ServiceSupport", "智能问答")

    assert response["results"][0]["sourceStatus"] == "metadata_unchanged"
    assert "responseMode" not in response
    assert "不推断文章中的具体步骤" not in response["answerGuidance"]
    assert "不代表当前来源正文已核验" in response["answerGuidance"]


def test_multi_topic_support_query_without_hits_keeps_each_scope(tmp_path: Path) -> None:
    write_material(tmp_path, "ServiceSupport/Wallpapers/index.md", title="壁纸",
                   source_url="https://example.com/wallpapers", body="壁纸目录", page_type="catalog")
    index = MaterialIndex(make_config(tmp_path).materials)

    response = index.search("ServiceSupport", "质保多久，掉驱动怎么办")

    assert response["status"] == "no_results"
    assert [scope["topic"] for scope in response["evidenceScopes"]] == ["warranty", "drop_driver"]
    assert all(scope["status"] == "no_results" and scope["returned"] is False
               for scope in response["evidenceScopes"])
    assert "responseMode" not in response and "safeAnswer" not in response
    assert response["message"] == "本分类没有找到匹配的瀚铠资料。"
    assert response["recoveryHints"]
    single = index.search("ServiceSupport", "质保多久")
    assert single["status"] == "no_results" and "evidenceScopes" not in single


def test_overview_guidance_does_not_claim_query_relevance(tmp_path: Path) -> None:
    write_material(tmp_path, "Products/index.md", title="产品", source_url="https://example.com/products",
                   body="产品目录", page_type="catalog")
    write_material(tmp_path, "Products/example.md", title="RX 9070 XT", source_url="https://example.com/product",
                   body="显卡参数")
    index = MaterialIndex(make_config(tmp_path).materials)

    for query in ("", "产品目录"):
        guidance = index.search("Products", query)["answerGuidance"]
        assert "分类概览" in guidance and "最相关" not in guidance, query
    guidance = index.search("Products", "RX 9070 XT")["answerGuidance"]
    assert "results[0] 是与 query 最相关的结果" in guidance and "分类概览" not in guidance


@pytest.mark.parametrize("category,query,tool", [
    ("Products", "壁纸下载", "get_service_support_info"),
    ("Products", "官方微博", "get_social_media_info"),
    ("ServiceSupport", "京东旗舰店", "get_sales_network_info"),
    ("ServiceSupport", "隐私条款", "get_about_vastarmor_info"),
    ("SocialMedia", "显卡尺寸参数", "get_products_info"),
])
def test_no_results_recovery_hints_route_to_other_tools(
    tmp_path: Path, category: str, query: str, tool: str,
) -> None:
    write_material(tmp_path, f"{category}/index.md", title="无关资料",
                   source_url="https://example.com", body="无关正文")
    response = MaterialIndex(make_config(tmp_path).materials).search(category, query)

    assert response["status"] == "no_results"
    hints = response["recoveryHints"]
    assert any(tool in hint for hint in hints), hints
    assert not any(materials._CATEGORY_TOOLS[category] in hint for hint in hints), hints
    assert any("空 query" in hint for hint in hints)
