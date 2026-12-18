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
        verified = '+++\nsource_status = "body_verified"\ntranscription_status = "not_required"\n+++\n'
        target.write_text(verified + "# Old\n\nshared old\n", encoding="utf-8")
        index = MaterialIndex(make_config(root).materials)
        assert index.search("Products")["results"][0]["title"] == "Old"
        original_stat = target.stat()
        replacement = target.with_suffix(".tmp")
        replacement.write_text(verified + "# New\n\nshared new\n", encoding="utf-8")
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
    write_material(tmp_path, relative_path, title=title, source_url=source_url,
                   body="旧正文记录。", transcription_status="not_required", source_status=source_status)

    response = MaterialIndex(make_config(tmp_path).materials).search(category, query)

    assert response["results"][0]["transcriptionStatus"] == "not_required"
    assert response["results"][0]["sourceStatus"] == source_status
    assert response["responseMode"] == "source_unverified"
    assert [scope["status"] for scope in response["evidenceScopes"]] == ["unverified"]
    assert source_url in response["safeAnswer"]
    assert "不推断文章中的具体步骤" in response["answerGuidance"]


def test_metadata_unchanged_source_remains_usable(tmp_path: Path) -> None:
    write_material(tmp_path, "ServiceSupport/SmartQA/index.md", title="智能问答",
                   source_url="https://example.com/qa", body="智能问答入口。", source_status="metadata_unchanged")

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


@pytest.mark.parametrize(("key", "value"), [
    ("source_status", None), ("source_status", "unknown"),
    ("transcription_status", None), ("transcription_status", "maybe"),
])
def test_untrusted_metadata_cannot_supply_answer_content(tmp_path: Path, key: str, value: str | None) -> None:
    source = "https://example.com/old"
    path = write_material(tmp_path, "Products/old.md", title="RX 9010 XT", source_url=source, body="失效的旧参数")
    lines = path.read_text(encoding="utf-8").splitlines()
    lines = [line for line in lines if not line.startswith(key + " =")]
    if value is not None:
        lines.insert(1, f'{key} = "{value}"')
    lines.insert(1, 'coverage_notes = ["失效的旧参数"]')
    path.write_text("\n".join(lines), encoding="utf-8")
    write_material(tmp_path, "Products/good.md", title="RX 9020 XT", source_url="https://example.com/good",
                   body="仍有效的参数")
    index = MaterialIndex(make_config(tmp_path).materials)

    single = index.search("Products", "RX9010XT")
    assert single["responseMode"] == "source_unverified" and source in single["safeAnswer"]
    mixed = index.search("Products", "RX9010XT 和 RX9020XT")
    assert mixed["responseMode"] == "partial_evidence"
    assert [scope["status"] for scope in mixed["evidenceScopes"]] == ["unverified", "verified"]
    assert mixed["results"][0]["content"].endswith("仍有效的参数")
    for response in (single, mixed):
        assert "失效的旧参数" not in str(response)
        result = next(item for item in response["results"] if item["sourceUrl"] == source)
        assert result["content"] == result["excerpt"] == ""


@pytest.mark.parametrize("malformed", [
    'page_type = ["article"]', "source_status = 7", "coverage_notes = [{}]", "related_urls = false",
    'transcription_status = ["verified"]', 'title = {x = "title"}',
])
def test_bad_metadata_type_only_quarantines_its_document(tmp_path: Path, malformed: str) -> None:
    write_material(tmp_path, "Products/good.md", title="Good", source_url="https://example.com/good", body="有效")
    (tmp_path / "Products/broken.md").write_text(f"+++\n{malformed}\n+++\n无效", encoding="utf-8")
    response = MaterialIndex(make_config(tmp_path).materials).search("Products")
    assert response["status"] == "partial"
    assert "Products/broken.md" in response["warnings"][0] and "invalid_material" in response["warnings"][0]
    assert [result["title"] for result in response["results"]] == ["Good"]


@pytest.mark.parametrize("replacements", [1, 2])
def test_read_replacement_retries_once_then_recovers(
    tmp_path: Path, replacements: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_material(tmp_path, "Products/source.md", title="Card", source_url="https://example.com/card", body="初始")
    index = MaterialIndex(make_config(tmp_path).materials)
    parse = index._parse_document
    attempts = 0

    def replace_after_read(path: Path) -> materials.MaterialDocument:
        nonlocal attempts
        attempts += 1
        document = parse(path)
        if attempts <= replacements:
            fresh = write_material(tmp_path, "Products/replacement.md", title="Card", source_url="https://example.com/card",
                                   body=f"更新版本 {attempts}")
            fresh.replace(path)
        return document

    monkeypatch.setattr(index, "_parse_document", replace_after_read)
    response = index.search("Products")
    assert attempts == 2
    if replacements == 2:
        assert response["status"] == "partial" and response["results"] == []
        assert "material_io_error" in response["warnings"][0]
        response = index.search("Products")
        assert attempts == 3
    assert response["status"] == "ok"
    assert response["results"][0]["content"].endswith(f"更新版本 {replacements}")


def test_shared_passage_only_covers_shown_support_topic(tmp_path: Path) -> None:
    write_material(tmp_path, "ServiceSupport/guide.md", title="故障指南", source_url="https://example.com/guide",
                   page_type="user_manual", body="安装说明\n" + "拆开包装。\n" * 100 + "卸载步骤\n")
    index = MaterialIndex(make_config(tmp_path, per_result_limit=80).materials)
    response = index.search("ServiceSupport", "安装和卸载")
    shown = response["results"][0]["content"]
    assert response["responseMode"] == "partial_evidence"
    assert [item["returned"] for item in response["evidenceScopes"]] == ["安装" in shown, "卸载" in shown]
    assert sum(item["returned"] for item in response["evidenceScopes"]) == 1


def test_news_uses_only_release_dates_and_matching_products(tmp_path: Path) -> None:
    for title, published in (("RX 7010", ""), ("RX 7020", "2024-02-29"), ("RX 7030", "2026-02-30")):
        write_material(tmp_path, f"SocialMedia/{title}.md", title=title, source_url="https://example.com/article",
                       page_type="news_article", body=f"发布日期：{published}\n示例新闻")
    write_material(tmp_path, "SocialMedia/review.md", title="RX 7020 评测", source_url="https://example.com/review",
                   page_type="product_review_entry", body="发布日期：2026-12-12\n评测")
    index = MaterialIndex(make_config(tmp_path).materials)
    results = index.search("SocialMedia", "最近有哪些新品")["results"]
    assert [item.get("publishedDate") for item in results] == ["2024-02-29", None, None]
    assert {item["pageType"] for item in results} == {"news_article"}
    assert [item["title"] for item in index.search("SocialMedia", "RX7020什么时候发布")["results"]] == ["RX 7020"]
    assert index.search("SocialMedia", "RX7040什么时候发布")["status"] == "no_results"


@pytest.mark.parametrize("category", ["Products", "ServiceSupport"])
def test_attached_board_variant_and_capacity_are_strict_constraints(category: str) -> None:
    root = Path(__file__).resolve().parents[2] / "vastarmorai-materials"
    index = MaterialIndex(make_config(root).materials)
    suffix = " 驱动" if category == "ServiceSupport" else " 参数"
    for model in ("RX 9060XTLP", "RX9060XTLP16GB", "9060XTLP"):
        item, = index.search(category, model + suffix)["results"]
        assert "AH-9060XTLP16TSSB3N" in item["content"]
    for model in ("RX9060XTLP8GB", "RX9070XTLP", "RX9070XT 合金PRO", "RX9070XT 星空 升级版"):
        assert index.search(category, model + suffix)["status"] == "no_results"
    prepared = materials._prepare_query("AH-9060XTLP16GB")
    assert prepared.skus == {"ah-9060xtlp16gb"} and not prepared.gpus and not prepared.capacities


@pytest.mark.parametrize("category", ["Products", "ServiceSupport"])
def test_two_variant_comparisons_with_one_named_gpu(category: str) -> None:
    root = Path(__file__).resolve().parents[2] / "vastarmorai-materials"
    index = MaterialIndex(make_config(root).materials)
    suffix = " 驱动" if category == "ServiceSupport" else " 参数"
    comparison = index.search(category, "RX9070XT Alloy 与 Starry Sky" + suffix)
    first, second = comparison["evidenceScopes"]
    assert first["returned"] and "合金" in first["title"] and "超合金" not in first["title"]
    assert second["returned"] and "星空" in second["title"]
    limited = index.search(category, "RX9060 XT LP 8GB和16GB" + suffix)
    assert limited["responseMode"] == "partial_evidence"
    omitted, returned = limited["evidenceScopes"]
    assert omitted["status"] == "no_results" and not omitted["returned"]
    assert returned["status"] == "verified" and returned["returned"]


def test_support_conversation_selects_one_next_action() -> None:
    root = Path(__file__).resolve().parents[2] / "vastarmorai-materials"
    index = MaterialIndex(make_config(root).materials)
    assert "get_products_info" in index.search("ServiceSupport", "RX 9070 XT 风扇一直不转")["nextStep"]
    change = index.search("ServiceSupport", "RX 9070 XT 驱动更新后有问题")
    assert change["status"] == "no_results" and "异常" in change["clarification"]
    warranty = index.search("ServiceSupport", "RX 9070 XT 如何申请维修")
    assert warranty["results"][0]["pageType"] == "warranty_policy" and "官方表单" in warranty["nextStep"]
    assert index.search("ServiceSupport", "RX 9060 XT 工包驱动")["results"][0]["pageType"] == "driver_entry"
    after_update = index.search("ServiceSupport", "RX 7800 XT 升级驱动后花屏")
    assert "clarification" not in after_update and "不再追问发生阶段" in after_update["nextStep"]
    assert after_update["answerGuidance"].startswith("【排障本轮限制】")
    assert "不得列出其他步骤" in after_update["answerGuidance"]


@pytest.fixture(scope="module")
def comparison_index() -> MaterialIndex:
    root = Path(__file__).resolve().parents[2] / "vastarmorai-materials"
    return MaterialIndex(make_config(root).materials)


@pytest.mark.parametrize("budget", [256, 6000])
def test_product_colour_in_returned_heading_is_evidence(budget: int) -> None:
    root = Path(__file__).resolve().parents[2] / "vastarmorai-materials"
    index = MaterialIndex(make_config(root, per_result_limit=budget).materials)
    reply = index.search("Products", "AH-9060XT16DCBRW3N 的颜色")
    assert "白色" in reply["results"][0]["content"].splitlines()[0]
    assert "responseMode" not in reply and "web_search" not in reply["answerGuidance"]


@pytest.mark.parametrize("field", ["光追单元数量", "板卡功耗", "TDP", "TBP", "供电相数", "显存延迟", "显存接口"])
def test_full_product_page_does_not_prove_unlisted_values(comparison_index: MaterialIndex, field: str) -> None:
    reply = comparison_index.search("Products", f"RX 9060 XT LP 和 RX 9070 XT 星空 {field}对比")
    assert not reply["truncated"] and reply["responseMode"] == "partial_evidence"
    assert [scope["returned"] for scope in reply["evidenceScopes"]] == [False, False]
    assert "web_search" in reply["answerGuidance"]


@pytest.mark.parametrize("question", ["风扇直径", "风扇多少毫米", "风扇是100mm吗"])
def test_explicit_fan_diameter_in_verified_caption(comparison_index: MaterialIndex, question: str) -> None:
    reply = comparison_index.search("Products", f"RX 9070 XT 星空 {question}")
    assert "100mm" in reply["results"][0]["content"]
    assert "responseMode" not in reply and "web_search" not in reply["answerGuidance"]


@pytest.mark.parametrize("separator", ["-", "，", "："])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("repeat_model", [True, False])
def test_one_board_with_different_driver_systems(
    comparison_index: MaterialIndex, separator: str, reverse: bool, repeat_model: bool,
) -> None:
    queries = ["Win7 64 驱动", f"Win10{separator}32位 驱动"]
    step = -1 if reverse else 1
    connector = "，RX 550 探索 " if repeat_model else "和"
    reply = comparison_index.search("ServiceSupport", "RX 550 探索 " + connector.join(queries[::step]))
    assert [scope["returned"] for scope in reply["evidenceScopes"]] == [True, False][::step]
    assert all("rx550探索" in scope["query"].replace(" ", "") for scope in reply["evidenceScopes"])
    assert "web_search" in reply["answerGuidance"]


@pytest.mark.parametrize("category,suffix", [("Products", "参数对比"), ("ServiceSupport", "驱动对比")])
@pytest.mark.parametrize("separator", ["、", "，", ",", "/", " 和 ", " vs "])
def test_variant_lists_report_missing_objects_individually(
    comparison_index: MaterialIndex, category: str, suffix: str, separator: str,
) -> None:
    for query, statuses in (
        (f"RX 9060 XT LP 8G{separator}16G", ["no_results", "verified"]),
        (f"RX 9060 XT 8GB{separator}16GB{separator}32GB", ["verified", "verified", "no_results"]),
        (f"RX 9070 XT PRO{separator}ULTRA", ["verified", "verified"]),
    ):
        response = comparison_index.search(category, query + " " + suffix)
        scopes = response["evidenceScopes"]
        assert [scope["status"] for scope in scopes] == statuses, query
        assert [scope["returned"] for scope in scopes] == [status == "verified" for status in statuses]
        if "no_results" in statuses:
            assert response["responseMode"] == "partial_evidence"
        else:
            assert "PRO" in scopes[0]["title"] and "ULTRA" in scopes[1]["title"]


@pytest.mark.parametrize("query", ["9070和9070XT的区别", "9070XT和9070对比", "9070 16G和9070XT 16G比较"])
def test_bare_gpu_in_comparison_is_a_separate_target(comparison_index: MaterialIndex, query: str) -> None:
    scopes = comparison_index.search("Products", query)["evidenceScopes"]
    assert len(scopes) == 2 and all(scope["returned"] for scope in scopes)
    assert {("XT" in scope["title"]) for scope in scopes} == {True, False}


@pytest.mark.parametrize("symptom", ["没有画面", "不显示", "没显示", "没有输出"])
def test_display_symptom_with_model_uses_a_guide(comparison_index: MaterialIndex, symptom: str) -> None:
    answer = comparison_index.search("ServiceSupport", f"RX 9060 XT LP 开机{symptom}")
    assert "点不亮" in answer["results"][0]["title"]


def test_followup_covers_grouped_support_intents(comparison_index: MaterialIndex) -> None:
    answer = comparison_index.search("ServiceSupport", "RX 9060 XT LP 质保和最新驱动")
    assert "操作系统" in answer["clarification"]
    assert "AMD" in answer["answerGuidance"] and "除外条件" in answer["answerGuidance"]


def test_driver_selection_requires_a_model_and_separates_os_editions(comparison_index: MaterialIndex) -> None:
    for query in ("Windows 11 驱动下载", "RX 9070 XT 非PRO 驱动", "驱动怎么下载"):
        response = comparison_index.search("ServiceSupport", query)
        assert not response["results"] and "型号" in response["clarification"]
        assert "请先追问系统" not in response["answerGuidance"]
    for system in ("Windows 11 Pro", "Win11 Pro", "Win10Pro "):
        lp = comparison_index.search("ServiceSupport", f"RX 9060 XT LP {system}驱动")
        assert "LP" in lp["results"][0]["title"]
        all_boards = comparison_index.search("ServiceSupport", f"RX 9070 XT {system}驱动")
        assert len(all_boards["candidateSkus"]) == 8
        pro = comparison_index.search("ServiceSupport", f"RX 9070 XT PRO {system}驱动")
        assert all("PRO" in result["title"] for result in pro["results"])


def test_missing_driver_model_preserves_other_evidence(incomplete_support_index: MaterialIndex) -> None:
    for question, expected in (("支架怎么安装", "unverified"), ("质保多久", "verified")):
        response = incomplete_support_index.search("ServiceSupport", f"驱动怎么下载，{question}")
        unavailable, other = response["evidenceScopes"]
        assert not unavailable["returned"] and unavailable["status"] == "no_results"
        assert other["returned"] and other["status"] == expected
        assert all(result["pageType"] != "driver_entry" for result in response["results"])
        assert "型号" in response["clarification"]
        if expected == "unverified":
            assert response["clarification"] in response["safeAnswer"]


@pytest.mark.parametrize("verified", [None, "unknown", "2026-02-29", "2026-00-15", "20260105"])
def test_metadata_check_needs_a_real_prior_body_verification(tmp_path: Path, verified: str | None) -> None:
    path = write_material(tmp_path, "Products/card.md", title="RX 9070 XT", source_url="https://example.com/source",
                          body="旧参数 9999MHz", verified_at=verified or "unknown", source_status="metadata_unchanged")
    if verified is None:
        path.write_text(path.read_text(encoding="utf-8").replace('verified_at = "unknown"\n', ""), encoding="utf-8")
    response = MaterialIndex(make_config(tmp_path).materials).search("Products", "RX9070XT")
    assert response["responseMode"] == "source_unverified" and "9999MHz" not in str(response)
    assert "https://example.com/source" in response["safeAnswer"]


def test_news_order_precedes_target_order_when_limited(comparison_index: MaterialIndex) -> None:
    for limit in (1, 2):
        response = comparison_index.search("SocialMedia", "RX 7900 XT 和 RX 7650 GRE 最新发布新闻", limit)
        assert [entry["publishedDate"] for entry in response["results"]] == ["2025-02-14", "2023-02-17"][:limit]
        older, newer = response["evidenceScopes"]
        assert older["returned"] is (limit == 2) and newer["returned"]


def test_low_budget_preserves_exact_variant_fields_instead_of_family_marketing() -> None:
    root = Path(__file__).resolve().parents[2] / "vastarmorai-materials"
    index = MaterialIndex(make_config(root, per_result_limit=256, total_limit=1024).materials)
    response = index.search("Products", "RX 9060 XT 8GB和16GB 显存规格")
    first, second = response["evidenceScopes"]
    assert first["returned"] and second["returned"]
    for capacity, item in zip((8, 16), response["results"][:2], strict=True):
        assert f"| 显存配置 | {capacity}GB" in item["content"]
        assert "最高16GB" not in item["content"] and len(item["content"]) <= 256
    assert sum(len(item["content"]) for item in response["results"]) <= 1024


def test_low_budget_does_not_mark_an_unseen_field_as_available(tmp_path: Path) -> None:
    write_material(tmp_path, "Products/card.md", title="RX 9060 XT 8GB 合金 白色",
                   page_type="product_detail", source_url="https://example.com/gpu",
                   body="- 产品编号：AH-EXAMPLE\n| 显存配置 | 8GB |\n" + "简介\n" * 80 + "| 建议电源 | " + "描述" * 200 + " |")
    index = MaterialIndex(make_config(tmp_path, per_result_limit=256, total_limit=1024).materials)
    response = index.search("Products", "RX 9060 XT 8GB 合金 白色 电源")
    assert response["responseMode"] == "partial_evidence"
    assert "建议电源" not in response["results"][0]["content"]
    assert not response["evidenceScopes"][0]["returned"]


@pytest.mark.parametrize(("category", "suffix"), [("Products", "参数"), ("ServiceSupport", "驱动")])
@pytest.mark.parametrize("models", [
    "RX 9070 XT、9070、9999", "9070 XT, 9070, 9999", "RX 9070 XT/9070/9999",
])
def test_rx_prefix_carries_across_all_compared_cards(
    comparison_index: MaterialIndex, category: str, suffix: str, models: str,
) -> None:
    comparison = comparison_index.search(category, f"{models} {suffix}对比")
    xt, base, missing = comparison["evidenceScopes"]
    assert "9070 XT" in xt["title"] and "9070 " in base["title"] and "XT" not in base["title"]
    assert "9999" in missing["query"] and missing["status"] == "no_results"
    assert comparison["responseMode"] == "partial_evidence"
    single = comparison_index.search(category, f"9070 超合金 {suffix} 供电")
    assert single["results"] and all("9070 超合金" in result["title"] for result in single["results"])


@pytest.mark.parametrize("text", [
    "RX 9070 XT，5999 元，6900元", "RX 9070 XT，6000 W电源", "RX 9070 XT，8000 MHz内存",
    "2026 年的 RX 9070 XT，预算 6999 元", "RX 9070 XT 主机内存 32GB", "RX 9070 XT 内存频率 6400",
    "CPU 7900 搭配 RX 9070 XT", "RX 9070 XT，6000 MT/s 的内存", "RX 9070 XT + 锐龙 7800",
    "RX9070 XT，5999和6999元", "RX9070 XT，5000预算",
])
def test_prices_dates_and_host_numbers_are_not_gpu_models(text: str) -> None:
    query = materials._prepare_query(text)
    assert len(query.targets) == 1 and query.gpus == {"rx:9070:xt"}
    assert not query.capacities


@pytest.mark.parametrize("category,suffix", [("Products", "参数"), ("ServiceSupport", "驱动")])
def test_conversational_and_cross_series_variants_are_separate_targets(
    comparison_index: MaterialIndex, category: str, suffix: str,
) -> None:
    for connector in ("另一张是", "，另外一款是", "，另一个型号为", "另外", " "):
        response = comparison_index.search(category, f"RX 9060 XT 16GB {connector} 8GB，比较一下{suffix}")
        larger, smaller = response["evidenceScopes"]
        assert larger["returned"] and "16gb" in larger["query"]
        assert smaller["returned"] and "8gb" in smaller["query"]
    response = comparison_index.search(category, f"RX 9060 XT LP和星空{suffix}对比")
    lp, stars = response["evidenceScopes"]
    assert lp["returned"] and "LP" in lp["title"]
    assert stars["returned"] and "星空" in stars["title"]


@pytest.mark.parametrize("category,suffix", [("Products", "电源"), ("ServiceSupport", "Windows11 驱动")])
@pytest.mark.parametrize("model", [
    "RX 9070 XT 不是红色的", "RX 9060 XT 不是8GB", "RX 9070 XT 非星空", "RX 9070 XT 不是 PRO 版",
    "RX 9070 XT 不选超合金", "RX 9060 XT 不是 LP",
])
def test_negated_variant_is_not_selected_as_an_affirmative_constraint(
    comparison_index: MaterialIndex, category: str, suffix: str, model: str,
) -> None:
    response = comparison_index.search(category, f"{model}，{suffix}")
    assert response["status"] == "no_results" and response["results"] == []
    assert "型号" in response["clarification"]
