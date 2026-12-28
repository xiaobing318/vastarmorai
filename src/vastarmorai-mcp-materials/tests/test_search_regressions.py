from __future__ import annotations

import os
from pathlib import Path

import pytest

from vastarmorai_mcp_materials import materials, records
from vastarmorai_mcp_materials.materials import MaterialIndex

from .helpers import make_config, write_material


@pytest.fixture(scope="module")
def corpus() -> MaterialIndex:
    root = Path(__file__).resolve().parents[2] / "vastarmorai-materials"
    return MaterialIndex(make_config(root).materials)


def test_all_explicit_product_skus_survive_natural_language_questions(corpus: MaterialIndex) -> None:
    documents = corpus._current_snapshot().documents
    leaves = [document for document in documents if document.metadata.get("page_type") == "product_detail"]
    tested = 0
    for document in leaves:
        for sku in materials._identities(" ".join(document.normalised_models))[0]:
            tested += 1
            for query in (sku, f"请问 {sku} 的显卡长度是多少？"):
                response = corpus.search("Products", query)
                assert response["results"], query
                assert response["results"][0]["relativePath"] == document.relative_path, query
    assert tested > 0


def test_full_news_headline_finds_its_article_before_newer_releases(corpus: MaterialIndex) -> None:
    news = [doc for doc in corpus._current_snapshot().documents if doc.metadata["page_type"] == "news_article"]
    assert news
    for doc in news:
        reply = corpus.search("SocialMedia", doc.title, limit=1)
        assert [item["sourceUrl"] for item in reply["results"]] == [doc.source_url], doc.title


def test_news_headline_keeps_model_groups_and_withdrawals_distinct(tmp_path: Path) -> None:
    headline = "新品发布 RX 7200 和 RX 7300 显卡"
    for name, title, date in (("earlier", headline, "2024-01-02"),
                              ("later", "RX 7300 和 RX 7200 新款显卡上市", "2025-03-04")):
        write_material(tmp_path, f"SocialMedia/{name}.md", title=title, page_type="news_article",
                       source_url=f"https://example.com/{name}", body=f"发布日期：{date}\n{title}")
    index = MaterialIndex(make_config(tmp_path).materials)
    exact = index.search("SocialMedia", headline, limit=1)
    assert exact["results"][0]["title"] == headline
    latest = index.search("SocialMedia", "RX 7200 和 RX 7300 最新发布新闻", limit=1)
    assert latest["results"][0]["publishedDate"] == "2025-03-04"

    write_material(tmp_path, "SocialMedia/earlier.md", title=headline, page_type="news_article",
                   source_url="https://example.com/earlier", source_status="changed_unverified",
                   body="发布日期：2024-01-02\n已撤下的正文")
    withdrawn = index.search("SocialMedia", headline, limit=1)
    assert withdrawn["responseMode"] == "source_unverified"
    assert "已撤下的正文" not in str(withdrawn)


@pytest.mark.parametrize("category,page_type", [("Products", "product_detail"), ("ServiceSupport", "driver_entry")])
def test_leaf_identity_excludes_models_mentioned_in_conflicting_attachments(
    tmp_path: Path, category: str, page_type: str,
) -> None:
    write_material(tmp_path, f"{category}/current.md", title="RX 9070 XT 升级版",
                   source_url="https://example.com/current", page_type=page_type,
                   body="- 产品编号：AH-CURRENT\n\n附件误列 AH-OLDER 和 RX 9060 XT，不能据此替代本产品身份。")
    index = MaterialIndex(make_config(tmp_path).materials)
    assert index.search(category, "AH-CURRENT")["results"]
    assert index.search(category, "AH-OLDER")["results"] == []
    assert index.search(category, "RX 9060 XT")["results"] == []


def test_original_ultra_sku_does_not_match_upgrade_attachment_reference(corpus: MaterialIndex) -> None:
    results = corpus.search("Products", "AH-9070XT16TVCCBR8R", limit=10)["results"]
    assert results
    leaves = [row for row in results if row["pageType"] == "product_detail"]
    assert leaves and all("AH-9070XT16TVCCBR8R" in row["content"] for row in leaves)
    assert all("升级版" not in row["title"] for row in leaves)


@pytest.mark.parametrize("source_status", ["body_verified", "unavailable"])
def test_review_cites_the_verified_publisher_not_an_unread_repost(tmp_path: Path, source_status: str) -> None:
    repost = "https://mp.weixin.qq.com/s?mid=123"
    publisher = "https://example.com/original-review"
    review = write_material(
        tmp_path, "SocialMedia/ProductReviews/review.md", title="RX 9070 超合金评测",
        source_url=repost, body="测试平台使用 Ryzen 7 9800X3D。", page_type="product_review_entry",
        source_status=source_status,
    )
    content = review.read_text(encoding="utf-8")
    review.write_text(content.replace(
        f'source_url = "{repost}"',
        f'source_url = "{repost}"\ncontent_source_url = "{publisher}"',
    ), encoding="utf-8")

    response = MaterialIndex(make_config(tmp_path).materials).search("SocialMedia", "RX 9070 超合金评测")
    result = response["results"][0]
    if source_status == "body_verified":
        assert result["sourceUrl"] == publisher
        assert result["relatedUrls"] == [repost]
        assert "9800X3D" in result["content"]
    else:
        assert result["sourceUrl"] == repost
        assert response["responseMode"] == "source_unverified"


def test_catalogs_and_media_keep_multiple_mentioned_model_identities(tmp_path: Path) -> None:
    for category, page_type in (("Products", "product_series"), ("SocialMedia", "product_review_entry")):
        write_material(tmp_path, f"{category}/comparison.md", title="显卡对比",
                       source_url="https://example.com/comparison", page_type=page_type,
                       body="RX 9070 XT（AH-FIRST）与 RX 9060 XT（AH-SECOND）的区别。")
        index = MaterialIndex(make_config(tmp_path).materials)
        assert index.search(category, "AH-FIRST")["results"]
        assert index.search(category, "AH-SECOND")["results"]


@pytest.mark.parametrize("limit", [1, 2, 5])
def test_verified_directory_does_not_claim_verified_troubleshooting_body(tmp_path: Path, limit: int) -> None:
    write_material(tmp_path, "ServiceSupport/TechnicalSupport/index.md", title="技术支持",
                   source_url="https://example.com/album", page_type="technical_support_catalog",
                   body="已核验目录包含掉驱动排查。仅目录核验，文章正文未取得。", transcription_status="not_required")
    write_material(tmp_path, "ServiceSupport/TechnicalSupport/fault.md", title="显卡故障排查--掉驱动篇",
                   source_url="https://example.com/article", page_type="technical_support_article",
                   body="文章正文未取得。", transcription_status="unverified")
    index = MaterialIndex(make_config(tmp_path).materials)
    response = index.search("ServiceSupport", "RX 9070 XT 掉驱动怎么办", limit=limit)
    assert response["results"][0]["sourceUrl"] == "https://example.com/article"
    assert response["responseMode"] == "source_unverified"
    for query in ("", "技术支持"):
        overview = index.search("ServiceSupport", query, limit=limit)
        assert overview["results"][0]["pageType"] == "technical_support_catalog"


@pytest.mark.parametrize("query", ["RX9070XT", "RX-9070-XT", "ＲＸ ９０７０ ＸＴ", "9070XT"])
def test_equivalent_gpu_spellings_find_same_products(corpus: MaterialIndex, query: str) -> None:
    expected = corpus.search("Products", "RX 9070 XT")
    actual = corpus.search("Products", query)
    assert {item["relativePath"] for item in actual["results"]} == {
        item["relativePath"] for item in expected["results"]
    }


@pytest.mark.parametrize("category, query", [
    ("Products", "RX 9999 XT"),
    ("Products", "RTX 5090"),
    ("Products", "RTX 9070 XT"),
    ("Products", "GTX 9070 XT"),
    ("Products", "RX 9060 XT，32GB"),
    ("Products", "RX 9060 XT 32GB"),
    ("Products", "RX 9060 XT 16GB 蓝色"),
    ("Products", "RX9070XT640GB"),
    ("Products", "AH-9070XT16TVCCBRG8Q 的接口是什么"),
    ("ServiceSupport", "AH-NOT-A-PRODUCT 驱动下载"),
    ("ServiceSupport", "RX 9999 XT 驱动下载"),
])
def test_unknown_product_is_not_substituted(corpus: MaterialIndex, category: str, query: str) -> None:
    result = corpus.search(category, query)
    assert result["status"] == "no_results"
    assert result["results"] == []
    assert "不要用其他型号替代" in result["message"]


def test_gpu_variants_capacity_and_color_are_constraints(tmp_path: Path) -> None:
    for number, (title, capacity) in enumerate((
        ("RX 9070", "16GB"), ("RX 9070 XT", "16GB"), ("RX 9070 GRE", "12GB"),
        ("RX 9060 XT 白色", "8GB"), ("RX 9060 XT 白色", "16GB"), ("RX 9060 XT 黑色", "16GB"),
    )):
        write_material(tmp_path, f"Products/{number}.md", title=title, source_url="https://example.com/product",
                       body=f"| 显存大小 | {capacity} |")
    index = MaterialIndex(make_config(tmp_path).materials)
    assert [item["title"] for item in index.search("Products", "RX9070")["results"]] == ["RX 9070"]
    assert [item["title"] for item in index.search("Products", "RX9070GRE")["results"]] == ["RX 9070 GRE"]
    result = index.search("Products", "RX9060XT 16GB 白色")
    leaf, = result["results"]
    assert leaf["title"] == "RX 9060 XT 白色" and "16GB" in leaf["content"]
    result = index.search("Products", "RX9060XT 白色，16GB")
    leaf, = result["results"]
    assert leaf["title"] == "RX 9060 XT 白色" and "16GB" in leaf["content"]


@pytest.mark.parametrize("color_field", ["- 外观颜色：黑色", "| 外观颜色 | 黑色 |", "- 颜色：黑色"])
def test_explicit_color_field_identifies_product_without_body_color_leakage(tmp_path: Path, color_field: str) -> None:
    write_material(tmp_path, "Products/black.md", title="RX 9070 GRE 合金PRO",
                   source_url="https://example.com/product", page_type="product_detail",
                   body=f"- 产品编号：AH-CURRENT\n{color_field}\n\n另有白色型号，灯光可以呈现红色点缀。\n"
                        "- 灯光颜色：红色\n- 包装颜色：蓝色\n| 对比型号颜色 | 白色 |")
    index = MaterialIndex(make_config(tmp_path).materials)
    assert index.search("Products", "RX 9070 GRE 合金PRO 黑色")["results"]
    for color in ("白色", "红色", "蓝色"):
        assert index.search("Products", f"RX 9070 GRE {color}")["results"] == []


def test_missing_color_is_not_inferred_from_default_product_title(tmp_path: Path) -> None:
    write_material(tmp_path, "Products/unknown.md", title="RX 9070 GRE 合金PRO",
                   source_url="https://example.com/product", page_type="product_detail",
                   body="白色款另外销售，图中背景是黑色。")
    index = MaterialIndex(make_config(tmp_path).materials)
    assert index.search("Products", "RX 9070 GRE 黑色")["results"] == []


def test_dates_and_source_urls_do_not_supply_search_evidence(tmp_path: Path) -> None:
    target = write_material(tmp_path, "Products/example.md", title="超合金目录",
                            source_url="https://example.com/20250903/RTX5090.jpg",
                            body="[图片](https://example.com/20250903/RTX5090.jpg)")
    index = MaterialIndex(make_config(tmp_path).materials)
    assert index.search("Products", "RTX 5090")["results"] == []
    assert index.search("Products", "5090")["results"] == []
    target.write_text(target.read_text(encoding="utf-8").replace("20250903", "20260903"), encoding="utf-8")
    assert index.search("Products", "RTX 5090")["results"] == []


def test_source_check_metadata_is_returned_without_claiming_body_verification(tmp_path: Path) -> None:
    target = write_material(tmp_path, "Products/example.md", title="RX 9070 XT",
                            source_url="https://example.com", body="已有产品资料",
                            source_status="metadata_unchanged", image_transcription_status="unverified")
    raw = target.read_text(encoding="utf-8")
    raw = raw.replace('language = "zh-CN"', 'language = "zh-CN"\nlast_checked_at = "2026-11-16"\n'
                      'coverage_notes = ["本次仅核对目录，图片正文未核验"]')
    target.write_text(raw, encoding="utf-8")
    response = MaterialIndex(make_config(tmp_path).materials).search("Products", "RX9070XT")
    result = response["results"][0]
    assert result["lastCheckedAt"] == "2026-11-16"
    assert result["verifiedAt"] == "2026-08-15"
    assert result["sourceStatus"] == "metadata_unchanged"
    assert result["imageTranscriptionStatus"] == "unverified"
    assert result["coverageNotes"] == ["本次仅核对目录，图片正文未核验"]
    assert "不代表当前来源正文已核验" in response["answerGuidance"]


@pytest.mark.parametrize("query, page_type", [
    ("质保多久", "warranty_policy"), ("保修政策", "warranty_policy"),
    ("RX 9070 XT 质保政策", "warranty_policy"),
    ("RX 9070 XT 手册", "user_manual"), ("如何安装显卡驱动", "user_manual"),
    ("安装 AMD 显卡驱动", "user_manual"), ("使用说明", "user_manual"),
    ("RX 9070 XT 使用手册", "user_manual"), ("显卡使用说明书", "user_manual"),
])
@pytest.mark.parametrize("limit", [1, 2, 5])
def test_support_intent_uses_verified_primary_evidence(corpus: MaterialIndex, query: str, page_type: str, limit: int) -> None:
    response = corpus.search("ServiceSupport", query, limit=limit)
    assert response["results"][0]["pageType"] == page_type
    assert "responseMode" not in response


@pytest.mark.parametrize("query", [
    "RX 9070 XT，掉驱动", "RX 9070 XT 掉驱动怎么办", "9070XT 掉驱动怎么办",
    "RX 9070 XT\n掉驱动怎么办", "RX 9070 XT超合金ULTRA升级版掉驱动怎么办",
])
@pytest.mark.parametrize("limit", [1, 2, 5])
def test_fault_article_keeps_its_verification_boundary(corpus: MaterialIndex, query: str, limit: int) -> None:
    response = corpus.search("ServiceSupport", query, limit=limit)
    assert response["results"][0]["pageType"] == "technical_support_article"
    assert "掉驱动" in response["results"][0]["title"]
    assert (response.get("responseMode") == "source_unverified") == (
        response["results"][0]["transcriptionStatus"] == "unverified"
    )


@pytest.mark.parametrize("query", [
    "AMD显卡驱动安装视频教程", "请介绍《AMD显卡驱动安装视频教程》", "AMD显卡驱动安装视频教程说了什么",
])
def test_explicit_unverified_video_request_is_not_replaced_by_generic_manual(tmp_path: Path, query: str) -> None:
    title = "AMD显卡驱动安装视频教程"
    write_material(tmp_path, "ServiceSupport/TechnicalSupport/video.md", title=title,
                   source_url="https://example.com/video", body="正文无法读取", transcription_status="unverified")
    write_material(tmp_path, "ServiceSupport/UserManual/index.md", title="使用说明",
                   source_url="https://example.com/manual", body="安装驱动的已核验步骤", transcription_status="verified")
    response = MaterialIndex(make_config(tmp_path).materials).search("ServiceSupport", query)
    assert response["results"][0]["title"] == title
    assert response["responseMode"] == "source_unverified"


def test_legacy_wallpaper_preserves_verified_dimensions_and_distinct_button_labels(corpus: MaterialIndex) -> None:
    response = corpus.search("ServiceSupport", "瀚铠合金壁纸第2张的分辨率")
    item, = response["results"]
    assert item["title"] == "合金壁纸 2"
    assert "2048 × 1152 原图（官网按钮标为 2048 × 1080）" in item["content"]
    assert "3840 × 2160 原图（官网按钮标为 4096 × 2160）" in item["content"]


def test_product_video_and_wallpaper_source_only_status_are_distinct(tmp_path: Path) -> None:
    write_material(
        tmp_path, "SocialMedia/clip.md", title="RX 7900 XTX 宣传片", source_url="https://example.com/clip",
        page_type="product_video_entry", body="- 发布日期：2023-06-07", transcription_status="source_only",
        source_status="metadata_unchanged", image_transcription_status="not_required",
    )
    write_material(
        tmp_path, "ServiceSupport/art.md", title="合金壁纸", source_url="https://example.com/art",
        page_type="wallpaper", body="可在来源页面下载壁纸。", transcription_status="source_only",
    )
    corpus = MaterialIndex(make_config(tmp_path).materials)
    video = corpus.search("SocialMedia", "RX 7900 XTX 宣传片", limit=1)
    assert video["responseMode"] == "metadata_only"
    result, = video["results"]
    assert result["bodyStatus"] == "metadata_only" and result["publishedDate"] == "2023-06-07"
    assert result["pageType"] == "product_video_entry" and "7900" in result["title"]
    assert result["content"] == result["excerpt"] == ""
    assert "评测数据" in video["answerGuidance"]

    wallpaper = corpus.search("ServiceSupport", "合金壁纸", limit=1)
    assert "responseMode" not in wallpaper
    result, = wallpaper["results"]
    assert result["transcriptionStatus"] == "source_only" and "bodyStatus" not in result
    assert result["pageType"] == "wallpaper" and "合金" in result["title"]
    assert "下载" in result["content"]


def test_video_with_a_written_promotion_only_supports_page_facts(tmp_path: Path) -> None:
    url = "https://example.com/clip"
    write_material(
        tmp_path, "SocialMedia/promo.md", title="RX 6750 GRE 宣传片", source_url=url,
        page_type="product_video_entry", source_status="body_verified", transcription_status="verified",
        body="视频时长约 50 秒。留言活动 7 月 1 日截止，三名参与者各获一件 T 恤。",
    )
    write_material(
        tmp_path, "SocialMedia/review.md", title="RX 6750 GRE 评测", source_url="https://example.com/review",
        page_type="product_review_entry", source_status="body_verified", body="这篇评测记录的游戏帧率为 120 FPS。",
    )
    index = MaterialIndex(make_config(tmp_path).materials)
    for query in ("RX 6750 GRE 宣传片的活动何时截止，奖品是什么", "RX 6750 GRE 宣传片里游戏跑了多少帧"):
        response = index.search("SocialMedia", query)
        clip = next(row for row in response["results"] if row["sourceUrl"] == url)
        assert "7 月 1 日" in clip["content"] and "T 恤" in clip["content"]
        assert "120 FPS" not in clip["content"] and "bodyStatus" not in clip
        assert "responseMode" not in response and "safeAnswer" not in response
        guidance = response["answerGuidance"]
        assert "随文回答" in guidance and "sourceUrl" in guidance
        assert "不要以活动信息代答" in guidance and "另一篇评测" in guidance


@pytest.mark.parametrize("query, message", [
    ("a" * 4097, "characters"),
    ("".join(chr(0x4e00 + number) for number in range(600)), "tokens"),
    (",".join(f"topic{number}" for number in range(17)), "segments"),
])
def test_query_budget_is_enforced_before_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, query: str, message: str) -> None:
    index = MaterialIndex(make_config(tmp_path).materials)
    monkeypatch.setattr(index, "_current_snapshot", lambda: pytest.fail("invalid query scanned materials"))
    with pytest.raises(ValueError, match=message):
        index.search("Products", query)


def test_repeated_segments_do_not_repeat_document_scoring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_material(tmp_path, "Products/example.md", title="RX 9070 XT", source_url="https://example.com", body="显卡参数")
    index = MaterialIndex(make_config(tmp_path).materials)
    original = materials._score
    calls = 0

    def counted(document: materials.MaterialDocument, query: object) -> float:
        nonlocal calls
        calls += 1
        return original(document, query)

    monkeypatch.setattr(materials, "_score", counted)
    response = index.search("Products", "RX 9070 XT," * 100)
    assert response["results"]
    assert calls == 1


def test_semantic_deadline_starts_once_for_all_subqueries(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = 1.0
    monkeypatch.setattr(records, "monotonic", lambda: clock)
    prepared = materials._prepare_query("RX 9070 XT Win10 驱动，RX 9060 XT Win11 驱动")
    first, second = prepared.support_scopes
    clock = 5.0
    assert first.semantic_deadline == 5.25
    clock = 5.5
    assert second.semantic_deadline == prepared.semantic_deadline == 5.25


def test_snapshot_retry_shares_budget_but_new_request_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter((3.0, 4.0))
    monkeypatch.setattr(records, "monotonic", lambda: next(ticks))
    index = MaterialIndex(make_config(tmp_path).materials)
    current = iter((False, True, True))
    monkeypatch.setattr(index, "_still_current", lambda snapshot: next(current))
    deadlines = []

    def rank(snapshot, candidates, scope):
        deadlines.append(scope.semantic_deadline)
        return []

    monkeypatch.setattr(index, "_rank_single", rank)
    for _ in range(2):
        index.search("AboutVASTARMOR", "你们在哪些城市搞技术开发？")
    assert deadlines == [3.25, 3.25, 4.25]


def test_managed_page_role_survives_an_old_directory_name() -> None:
    path = "ServiceSupport/DriverDownload/index.md"
    raw = '+++\npage_type = "user_manual"\n+++\n# RX 9070 XT 使用说明\n安装显卡。'
    manual = materials.parse_document(path, raw, managed=True)
    moved = materials.parse_document("ServiceSupport/new-section/manual.md", raw, managed=True)
    assert not materials._is_catalog(manual)
    assert materials._score(manual, "RX 9070 XT 驱动") == materials._score(moved, "RX 9070 XT 驱动") == 0
    assert materials._score(manual, "使用说明") == materials._score(moved, "使用说明") > 0
    # An old standalone collection can still indicate a catalog by its directory alone.
    assert materials._is_catalog(materials.parse_document(path, "# 驱动目录"))


def test_directory_uses_scanned_category_while_managed_documents_validate_section(tmp_path: Path) -> None:
    path = "Products/source.md"
    file = write_material(tmp_path, path, title="显卡", source_url="https://example.com", body="详细说明")
    raw = file.read_text(encoding="utf-8").replace("+++\n", '+++\nsection = "ServiceSupport"\n', 1)
    file.write_text(raw, encoding="utf-8")
    assert MaterialIndex(make_config(tmp_path).materials).search("Products")["results"]
    assert materials.parse_document(path, raw, managed=True).category == "ServiceSupport"
    with pytest.raises(ValueError, match="section"):
        materials.parse_document(path, raw.replace("ServiceSupport", "Unknown"), managed=True)
    for unsafe in ("../source.md", "/source.md"):
        with pytest.raises(ValueError, match="path"):
            materials.parse_document(unsafe, raw, managed=True)


@pytest.mark.parametrize("stage", ["resolve", "stat", "directory"])
def test_scan_errors_degrade_then_recover(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    target = write_material(tmp_path, "Products/blocked.md", title="Blocked", source_url="https://example.com/blocked", body="known")
    write_material(tmp_path, "ServiceSupport/good.md", title="Available", source_url="https://example.com/good", body="known")
    index = MaterialIndex(make_config(tmp_path).materials)
    assert index.document_count == 2
    with monkeypatch.context() as patcher:
        if stage in {"resolve", "stat"}:
            original = getattr(Path, stage)

            def fail(path: Path, *args: object, **kwargs: object):
                # This fixture has one blocked.md. Its Windows I/O path can
                # use the extended-length namespace even under a short root.
                if path.name == target.name:
                    raise PermissionError("sensitive diagnostic text")
                return original(path, *args, **kwargs)

            patcher.setattr(Path, stage, fail)
        else:
            original_walk = os.walk

            def fail_walk(top, *args, **kwargs):
                if Path(top).name == "Products":
                    kwargs["onerror"](PermissionError(13, "sensitive diagnostic text", str(top)))
                    return iter(())
                return original_walk(top, *args, **kwargs)

            patcher.setattr(os, "walk", fail_walk)
        response = index.search("ServiceSupport", "known")
        assert response["status"] == "partial"
        assert response["results"]
        assert "Products" in response["warnings"][0]
        assert "sensitive diagnostic text" not in response["warnings"][0]
    assert index.document_count == 2
    assert index.errors == ()


def test_long_document_returns_answering_section_within_budget(tmp_path: Path) -> None:
    write_material(tmp_path, "Products/product.md", title="RX 9070 XT", source_url="https://example.com/product",
                   body="| 型号 | AH-EXAMPLE |\n\n" + "普通产品介绍。\n" * 400
                   + "\n## 产品参数\n\n| 参数 | 值 |\n| --- | --- |\n| 显卡尺寸 | 332 x 134 x 51.5 mm |\n")
    index = MaterialIndex(make_config(tmp_path, per_result_limit=200, total_limit=200).materials)
    result = index.search("Products", "AH-EXAMPLE 的显卡长度是多少")
    assert "332 x 134 x 51.5 mm" in result["results"][0]["content"]
    assert len(result["results"][0]["content"]) <= 200
    assert result["truncated"] is True


def test_overview_covers_branches_before_repeated_leaves(tmp_path: Path) -> None:
    for branch in ("DriverDownload", "TechnicalSupport", "UserManual", "WarrantyPolicy", "Wallpapers"):
        write_material(tmp_path, f"ServiceSupport/{branch}/index.md", title=branch,
                       source_url="https://example.com", body="分类目录", page_type="catalog")
    for number in range(10):
        write_material(tmp_path, f"ServiceSupport/DriverDownload/{number}.md", title=f"AAA driver {number}",
                       source_url="https://example.com", body="驱动详情")
    result = MaterialIndex(make_config(tmp_path).materials).search("ServiceSupport")
    assert len({item["title"] for item in result["results"]}) == 5
    assert all(item["pageType"] == "catalog" for item in result["results"])


@pytest.mark.parametrize("query, expected", [
    ("RX 9070 XT 掉驱动和黑屏怎么办", {"掉驱动", "点不亮"}),
    ("花屏、黑屏、掉驱动怎么办", {"掉驱动", "点不亮", "花屏"}),
    ("RX 9070 XT 视频输出黑屏怎么办", {"点不亮"}),
    ("视频接口点不亮怎么办", {"点不亮"}),
    ("观看视频时黑屏怎么办", {"点不亮"}),
    ("支架安装", {"支架"}),
    ("RX9070XT 支架怎么安装", {"支架"}),
    ("RX9070XT 安装驱动后掉驱动怎么办", {"掉驱动"}),
    ("掉驱动，重新安装驱动能解决吗", {"掉驱动"}),
    ("技术支持目录中的掉驱动文章有什么处理步骤", {"掉驱动"}),
])
@pytest.mark.parametrize("limit", [1, 2, 5])
def test_real_corpus_required_support_article_is_not_replaced_by_catalog_or_generic_manual(
    corpus: MaterialIndex, query: str, expected: set[str], limit: int,
) -> None:
    response = corpus.search("ServiceSupport", query, limit=limit)
    results = response["results"]
    assert all(row["pageType"] == "technical_support_article" for row in results)
    covered = {topic for topic in expected if any(topic in row["title"] for row in results)}
    assert len(covered) == len(results) == min(limit, len(expected)), query


@pytest.mark.parametrize("query", ["", "技术支持", "技术支持目录", "有哪些掉驱动和黑屏支持资料"])
def test_support_directory_requests_keep_verified_directory_scope(corpus: MaterialIndex, query: str) -> None:
    response = corpus.search("ServiceSupport", query)
    assert response["results"][0]["pageType"].endswith("catalog")
    assert response["results"][0]["transcriptionStatus"] != "unverified"
    assert "responseMode" not in response


@pytest.mark.parametrize("limit", [1, 2, 5])
def test_fault_and_warranty_keep_independent_evidence_scope(incomplete_support_index: MaterialIndex, limit: int) -> None:
    response = incomplete_support_index.search("ServiceSupport", "掉驱动怎么办，质保多久", limit=limit)
    assert response["responseMode"] == "partial_evidence"
    assert "safeAnswer" not in response
    assert "status=verified 且 returned=true" in response["answerGuidance"]
    policy = next(scope for scope in response["evidenceScopes"] if scope["topic"] == "warranty")
    assert policy["status"] == "verified"
    assert policy["returned"] is True
    assert response["results"][0]["relativePath"] == policy["relativePath"]


def test_required_evidence_does_not_depend_on_which_topic_ranks_first(tmp_path: Path) -> None:
    write_material(tmp_path, "ServiceSupport/TechnicalSupport/drop.md", title="掉驱动解决办法",
                   source_url="https://example.com/drop", body="已独立核验掉驱动处理方法", transcription_status="verified")
    write_material(tmp_path, "ServiceSupport/TechnicalSupport/black.md", title="黑屏怎么办",
                   source_url="https://example.com/black", body="正文无法读取", transcription_status="unverified")
    index = MaterialIndex(make_config(tmp_path).materials)
    for limit in (1, 2, 5):
        response = index.search("ServiceSupport", "黑屏怎么办，以及掉驱动解决办法", limit=limit)
        assert response["responseMode"] == "partial_evidence"
        assert "safeAnswer" not in response
        assert {scope["status"] for scope in response["evidenceScopes"]} == {"verified", "unverified"}
        assert response["results"][0]["sourceUrl"] == "https://example.com/drop"


@pytest.mark.parametrize("query", ["R9700 640GB显存", "RX 9070 XT 640 GB 显存", "RX9060XT 32GB版能运行AI模型吗", "RX9060XT 我需要32GB显存的版本"])
def test_bandwidth_and_workload_do_not_create_nonexistent_capacity_variants(corpus: MaterialIndex, query: str) -> None:
    assert corpus.search("Products", query)["status"] == "no_results"


@pytest.mark.parametrize("query", [
    "R9700 640GB/s 显存带宽", "R9700 640 GB / s 显存带宽",
    "AI PRO R9700 能运行占用28GB显存的DeepSeek模型吗", "R9700 显存用量28GB",
])
def test_bandwidth_and_workload_questions_retain_known_product(corpus: MaterialIndex, query: str) -> None:
    response = corpus.search("Products", query)
    assert response["results"][0]["pageType"] == "product_detail" and "R9700" in response["results"][0]["title"]
    product = next(document for document in corpus._current_snapshot().documents if document.relative_path == response["results"][0]["relativePath"])
    assert product.capacities == {"32"}
    if "28GB" in query:
        assert "仅凭显存大小不能判断" in response["answerGuidance"]


def test_every_driver_retains_capacity_from_its_unique_product_source(corpus: MaterialIndex) -> None:
    documents = corpus._current_snapshot().documents
    products = {sku: document for document in documents if document.metadata.get("page_type") == "product_detail" for sku in document.skus}
    drivers = [document for document in documents if document.metadata.get("page_type") == "driver_entry"]
    assert drivers
    inherited = 0
    for driver in drivers:
        for sku in driver.skus:
            product = products[sku]
            assert driver.capacities == product.capacities
            for capacity in product.capacities:
                response = corpus.search("ServiceSupport", f"{sku} {capacity}GB 驱动下载")
                assert response["results"][0]["relativePath"] == driver.relative_path
                if driver.identity_source_urls:
                    inherited += 1
                    assert response["results"][0]["identitySourceUrls"] == [product.source_url]
                    assert "唯一完整 SKU 匹配" in response["answerGuidance"]
    assert inherited > 0
    white = corpus.search("ServiceSupport", "RX 9070 XT 16GB 白色驱动下载")
    assert "AH-9070XT16TC5BRW7R" in white["results"][0]["content"]


@pytest.mark.parametrize("case", ["missing", "ambiguous", "different_products"])
def test_driver_attributes_are_not_guessed_without_unique_product(case: str, tmp_path: Path) -> None:
    write_material(tmp_path, "ServiceSupport/DriverDownload/driver.md", title="RX 9070 XT 驱动",
                   source_url="https://example.com/driver", page_type="driver_entry",
                   body="- 产品编号：AH-EXAMPLE" + ("/AH-OTHER" if case == "different_products" else ""))
    if case != "missing":
        for number in range(2):
            sku = "AH-OTHER" if case == "different_products" and number == 1 else "AH-EXAMPLE"
            write_material(tmp_path, f"Products/{number}.md", title="RX 9070 XT",
                           source_url=f"https://example.com/{number}", page_type="product_detail",
                           body=f"- 产品编号：{sku}\n| 显存大小 | 16GB |")
    index = MaterialIndex(make_config(tmp_path).materials)
    assert index.search("ServiceSupport", "AH-EXAMPLE 16GB 驱动下载")["status"] == "no_results"


@pytest.mark.parametrize("separator", ["与", "和", " vs ", "，", "\n", " "])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_comparison_binds_capacity_and_color_to_each_model(corpus: MaterialIndex, separator: str, limit: int) -> None:
    query = f"RX 9060 XT 8GB 合金{separator}RX 9070 XT 16GB 白色的区别"
    response = corpus.search("Products", query, limit=limit)
    documents = {document.relative_path: document for document in corpus._current_snapshot().documents}
    groups: set[str] = set()
    assert response["results"]
    for result in response["results"]:
        document = documents[result["relativePath"]]
        if "rx:9060:xt" in document.gpus:
            assert document.capacities == {"8"}, (query, result["relativePath"])
            groups.add("9060")
        else:
            assert "rx:9070:xt" in document.gpus and document.capacities == {"16"} and "白色" in document.colors
            groups.add("9070")
    if limit >= 2:
        assert groups == {"9060", "9070"}


@pytest.mark.parametrize("query", ["RX9070XT与RX9060XT对比", "RX9070XT 16GB和RX9060XT 8GB的区别", "RX9070XT16GB和RX9060XT8GB的区别"])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_comparison_covers_both_requested_gpus(corpus: MaterialIndex, query: str, limit: int) -> None:
    response = corpus.search("Products", query, limit=limit)
    documents = {document.relative_path: document for document in corpus._current_snapshot().documents}
    found = {gpu for result in response["results"] for gpu in documents[result["relativePath"]].gpus}
    assert found and found <= {"rx:9070:xt", "rx:9060:xt"}
    if limit >= 2:
        assert found == {"rx:9070:xt", "rx:9060:xt"}
    if "8GB" in query:
        for result in response["results"]:
            document = documents[result["relativePath"]]
            assert document.capacities == ({"8"} if "rx:9060:xt" in document.gpus else {"16"})


@pytest.mark.parametrize("query", ["RX9070XT16GB 白色驱动下载", "RX9070XT 16GB 白色驱动下载"])
def test_compact_gpu_capacity_keeps_the_matching_driver(corpus: MaterialIndex, query: str) -> None:
    result = corpus.search("ServiceSupport", query)["results"][0]
    assert "AH-9070XT16TC5BRW7R" in result["content"]


def test_compact_gpu_capacity_normalisation_does_not_split_a_sku() -> None:
    query = materials._prepare_query("AH-RX9070XT16GB")
    assert query.skus == {"ah-rx9070xt16gb"}
    assert not query.gpus and not query.capacities
    assert query.text == "ah-rx9070xt16gb"


@pytest.mark.parametrize("query", ["RX9070XT16GB白色", "RX9060XT 8GB 合金，RX9070XT16GB白色"])
@pytest.mark.parametrize("limit", [1, 2, 5])
def test_compact_capacity_and_color_do_not_lose_the_requested_model(corpus: MaterialIndex, query: str, limit: int) -> None:
    response = corpus.search("Products", query, limit=limit)
    documents = {document.relative_path: document for document in corpus._current_snapshot().documents}
    groups: set[str] = set()
    assert response["results"]
    for result in response["results"]:
        document = documents[result["relativePath"]]
        if "9060" in query and document.gpus == {"rx:9060:xt"}:
            assert document.capacities == {"8"}
            groups.add("9060")
        else:
            assert document.gpus == {"rx:9070:xt"}
            assert document.capacities == {"16"} and "白色" in document.colors
            groups.add("9070")
    if "9060" in query and limit >= 2:
        assert groups == {"9060", "9070"}


def test_unpunctuated_identity_groups_obey_query_budget_before_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = MaterialIndex(make_config(tmp_path).materials)
    monkeypatch.setattr(index, "_current_snapshot", lambda: pytest.fail("oversized identity query scanned materials"))
    with pytest.raises(ValueError, match="segments"):
        index.search("Products", " ".join(f"RX {7000 + number} XT" for number in range(17)))


def test_combined_support_scopes_obey_query_budget_before_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = MaterialIndex(make_config(tmp_path).materials)
    monkeypatch.setattr(index, "_current_snapshot", lambda: pytest.fail("oversized support query scanned materials"))
    with pytest.raises(ValueError, match="segments"):
        index.search("ServiceSupport", " ".join(f"RX {7000 + number} XT 质保多久和支架安装" for number in range(9)))


def test_evidence_scope_does_not_repeat_unbounded_query_text(incomplete_support_index: MaterialIndex) -> None:
    response = incomplete_support_index.search("ServiceSupport", "描述" * 1000 + "掉驱动怎么办")
    assert response["responseMode"] == "source_unverified"
    assert all(len(scope["query"]) <= 256 for scope in response["evidenceScopes"])


def test_product_overview_starts_with_complete_category_catalog(corpus: MaterialIndex) -> None:
    response = corpus.search("Products")
    catalog = response["results"][0]
    assert catalog["pageType"] == "catalog"
    series = [doc.title for doc in corpus._current_snapshot().documents if doc.metadata.get("page_type") == "product_series"]
    assert series and all(title in catalog["content"] for title in series)


@pytest.mark.parametrize("query", [
    "RX9070XT保修多久，RX9060XT掉驱动怎么办",
    "RX9070XT驱动下载，RX9060XT支架安装",
    "质保多久，驱动安装视频教程",
    "RX9070XT质保多久，RX9060XT驱动安装视频教程",
    "RX9070XT驱动怎么下载，支架怎么安装",
])
@pytest.mark.parametrize("limit", [1, 2, 5])
def test_each_support_topic_keeps_its_own_product_and_form(
    incomplete_support_index: MaterialIndex, query: str, limit: int,
) -> None:
    response = incomplete_support_index.search("ServiceSupport", query, limit=limit)
    assert response["responseMode"] == "partial_evidence", query
    assert "safeAnswer" not in response
    scopes = response["evidenceScopes"]
    assert len(scopes) == 2
    assert {scope["status"] for scope in scopes} == {"verified", "unverified"}
    assert sum(scope["returned"] for scope in scopes) == min(limit, 2)
    if "RX9070XT驱动下载" in query:
        driver = next(scope for scope in scopes if scope["topic"] == "driver")
        assert "9070" in driver["title"]
        assert "支架" in next(scope for scope in scopes if scope["topic"] == "bracket_install")["title"]


@pytest.mark.parametrize("limit", [1, 2, 5])
def test_all_unverified_topics_remain_in_safe_answer_even_when_display_is_limited(
    incomplete_support_index: MaterialIndex, limit: int,
) -> None:
    response = incomplete_support_index.search("ServiceSupport", "花屏、黑屏、掉驱动怎么办", limit=limit)
    assert response["responseMode"] == "source_unverified"
    assert len(response["evidenceScopes"]) == 3
    for scope in response["evidenceScopes"]:
        assert scope["status"] == "unverified"
        assert scope["sourceUrl"] in response["safeAnswer"]


@pytest.mark.parametrize("field,value", [("transcription_status", "unverified"), ("source_status", "changed_unverified")])
def test_driver_does_not_inherit_attributes_from_explicitly_unverified_product(tmp_path: Path, field: str, value: str) -> None:
    write_material(tmp_path, "Products/product.md", title="RX 9070 XT",
                   source_url="https://example.com/product", page_type="product_detail",
                   body="- 产品编号：AH-EXAMPLE\n| 显存大小 | 16 GB |", **{field: value})
    write_material(tmp_path, "ServiceSupport/DriverDownload/driver.md", title="RX 9070 XT 驱动",
                   source_url="https://example.com/driver", page_type="driver_entry", body="- 产品编号：AH-EXAMPLE")
    index = MaterialIndex(make_config(tmp_path).materials)
    assert index.search("ServiceSupport", "AH-EXAMPLE 16GB 驱动下载")["status"] == "no_results"


@pytest.mark.parametrize("query,colored", [
    ("16GB的RX9070XT和8GB的RX9060XT的区别", False),
    ("RX9070XT 16GB，8GB RX9060XT", False),
    ("RX9070XT 16GB\n8GB RX9060XT", False),
    ("白色RX9060XT 16GB和红色RX9070XT 16GB的区别", True),
])
@pytest.mark.parametrize("category", ["Products", "ServiceSupport"])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_prefix_attributes_belong_to_the_following_model_phrase(
    corpus: MaterialIndex, query: str, colored: bool, category: str, limit: int,
) -> None:
    response = corpus.search(category, query + (" 驱动下载" if category == "ServiceSupport" else ""), limit=limit)
    documents = {document.relative_path: document for document in corpus._current_snapshot().documents}
    groups: set[str] = set()
    assert response["results"]
    for result in response["results"]:
        document = documents[result["relativePath"]]
        if document.gpus == {"rx:9060:xt"}:
            assert document.capacities == ({"16"} if colored else {"8"})
            if colored:
                assert "白色" in document.colors
            groups.add("9060")
        else:
            assert document.gpus == {"rx:9070:xt"} and document.capacities == {"16"}
            if colored:
                assert "红色" in document.colors
            groups.add("9070")
    if limit >= 2:
        assert groups == {"9060", "9070"}


@pytest.mark.parametrize("category", ["Products", "ServiceSupport"])
def test_adjacent_gpu_and_sku_describe_one_product(corpus: MaterialIndex, category: str) -> None:
    sku = "AH-9070XT16TVCCBRG8R"
    query = f"16GB RX9070XT {sku}" + (" 驱动下载" if category == "ServiceSupport" else " 参数")
    prepared = materials._prepare_query(query)
    assert len(prepared.targets) == 1
    response = corpus.search(category, query)
    documents = {document.relative_path: document for document in corpus._current_snapshot().documents}
    assert response["results"]
    assert all(sku.casefold() in documents[result["relativePath"]].skus for result in response["results"])


@pytest.mark.parametrize("query,gpu,capacity", [
    ("9060XT8GB白色", "rx:9060:xt", "8"),
    ("R970032GB", "pro:r9700", "32"),
])
@pytest.mark.parametrize("category", ["Products", "ServiceSupport"])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_compact_bare_and_pro_models_keep_capacity_constraints(
    corpus: MaterialIndex, query: str, gpu: str, capacity: str, category: str, limit: int,
) -> None:
    response = corpus.search(category, query + ("驱动下载" if category == "ServiceSupport" else "参数"), limit=limit)
    documents = {document.relative_path: document for document in corpus._current_snapshot().documents}
    assert response["results"]
    for result in response["results"]:
        document = documents[result["relativePath"]]
        assert document.gpus == {gpu} and document.capacities == {capacity}
        if "白色" in query:
            assert "白色" in document.colors


@pytest.mark.parametrize("query", ["9070XT8GB参数", "R970064GB参数"])
@pytest.mark.parametrize("category", ["Products", "ServiceSupport"])
def test_unknown_compact_bare_and_pro_capacities_are_rejected(corpus: MaterialIndex, query: str, category: str) -> None:
    assert corpus.search(category, query + (" 驱动下载" if category == "ServiceSupport" else ""))["status"] == "no_results"


@pytest.mark.parametrize("sku", ["AH-9070XT8GB", "AH-R970032GB", "AH-R970032SVCSBR"])
def test_bare_and_pro_capacity_normalisation_keeps_complete_skus(sku: str) -> None:
    query = materials._prepare_query(sku)
    assert query.skus == {sku.casefold()} and not query.gpus and not query.capacities


@pytest.mark.parametrize("query,topic", [
    ("RX9070XT 掉驱动怎么办；另外一台电脑怎样安装显卡驱动", "install"),
    ("另外一台电脑怎样安装显卡驱动；RX9070XT 掉驱动怎么办", "install"),
    ("掉驱动怎么办；另一个问题：如何卸载旧显卡驱动", "uninstall"),
    ("问题一：掉驱动怎么办？问题二：怎样安装显卡？", "install"),
    ("掉驱动资料和独立的显卡安装步骤，请分别回答", "install"),
    ("RX9070XT 掉驱动怎么办，另外请说明如何安装驱动", "install"),
])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_explicit_independent_installation_question_keeps_its_verified_scope(
    incomplete_support_index: MaterialIndex, query: str, topic: str, limit: int,
) -> None:
    response = incomplete_support_index.search("ServiceSupport", query, limit=limit)
    assert response["responseMode"] == "partial_evidence" and "safeAnswer" not in response
    scopes = response["evidenceScopes"]
    assert len(scopes) == 2 and {scope["topic"] for scope in scopes} == {"drop_driver", topic}
    assert next(scope["status"] for scope in scopes if scope["topic"] == topic) == "verified"
    assert next(scope["status"] for scope in scopes if scope["topic"] == "drop_driver") == "unverified"
    if limit >= 2:
        assert all(scope["returned"] for scope in scopes)


@pytest.mark.parametrize("query", [
    "安装驱动后掉驱动怎么办", "掉驱动，重新安装驱动能解决吗",
    "掉驱动，另外请说明重新安装驱动能解决吗",
])
def test_proposed_reinstallation_cure_still_requires_fault_evidence(
    incomplete_support_index: MaterialIndex, query: str,
) -> None:
    response = incomplete_support_index.search("ServiceSupport", query)
    assert response["responseMode"] == "source_unverified"
    assert {scope["topic"] for scope in response["evidenceScopes"]} == {"drop_driver"}


@pytest.mark.parametrize("description", ["出现色块", "打游戏有彩条", "画面出现彩色条纹",
                                        "画面上有彩块", "屏幕闪出彩色小方块", "偶尔出现一片彩块",
                                        "显示器上有彩色的方块", "画面出现了彩色的小方块"])
def test_reported_display_patterns_find_fault_guidance(corpus: MaterialIndex, description: str) -> None:
    response = corpus.search("ServiceSupport", f"我的 9070 XT {description}，怎么处理？", limit=1)
    article, = response["results"]
    assert article["pageType"] == "technical_support_article"
    assert "花屏" in article["content"] and "responseMode" not in response


@pytest.mark.parametrize("query", [
    "瀚铠 9070 XT 打游戏有彩条，更新驱动以后才开始，怎么办？",
    "显卡驱动更新到 25.3.1 后，RX 9070 XT 画面出现彩条，怎样排查？",
])
def test_driver_change_before_display_fault_is_context(corpus: MaterialIndex, query: str) -> None:
    response = corpus.search("ServiceSupport", query)
    assert response["results"] and all(row["pageType"] == "technical_support_article" for row in response["results"])
    assert "花屏" in response["results"][0]["content"]
    assert "collectedAt" not in response["answerGuidance"]


@pytest.mark.parametrize("question", ["能确认是驱动原因吗？", "能确定是驱动版本的问题吗？"])
def test_rollback_follow_up_uses_the_reported_fault_and_limits_the_diagnosis(corpus: MaterialIndex, question: str) -> None:
    query = "我的 RX 9070 XT 有花屏，回滚后就好了，" + question
    response = corpus.search("ServiceSupport", query)
    assert response["results"] and all(row["pageType"] == "technical_support_article" for row in response["results"])
    assert "回滚" in response["results"][0]["content"] and "排查线索" in response["results"][0]["content"]
    assert "判据" in response["answerGuidance"]
    explicit = corpus.search("ServiceSupport", query + "请另给驱动下载链接。", limit=2)
    assert {row["pageType"] for row in explicit["results"]} == {"technical_support_article", "driver_entry"}


@pytest.mark.parametrize("query", [
    "回滚后就好了能确认吗？", "回滚后没了，能确定是驱动吗？", "我回滚驱动后没了，能确定吗？",
    "回滚后好了，是驱动吗？", "换回以前的驱动后正常了，能肯定是驱动的问题吗？",
    "回滚后没好，能确定是驱动吗？",
])
def test_rollback_follow_up_without_the_original_symptom_asks_for_context(corpus: MaterialIndex, query: str) -> None:
    response = corpus.search("ServiceSupport", query)
    assert response["status"] == "no_results" and not response["results"]
    assert any("症状" in hint and "前文" in hint for hint in response["recoveryHints"])


def test_missing_download_link_after_rollback_is_still_a_driver_request(corpus: MaterialIndex) -> None:
    response = corpus.search("ServiceSupport", "RX 9070 XT 回滚后原驱动下载链接没了，请发一下")
    assert response["results"][0]["pageType"] == "driver_entry"


@pytest.mark.parametrize("query", [
    "RX 9070 XT 画面出现彩条，驱动下载",
    "RX 9070 XT 画面出现彩条，更新驱动以后才开始。另请给我驱动下载链接",
    "RX 9070 XT 画面出现彩条，更新驱动以后才开始。目前官网驱动版本是多少？",
])
def test_display_pattern_and_driver_requests_keep_separate_topics(corpus: MaterialIndex, query: str) -> None:
    response = corpus.search("ServiceSupport", query, limit=2)
    assert {row["pageType"] for row in response["results"]} == {"technical_support_article", "driver_entry"}
    limited = corpus.search("ServiceSupport", query, limit=1)
    assert limited["responseMode"] == "partial_evidence"
    assert {scope["topic"] for scope in limited["evidenceScopes"]} == {"artifacts", "driver"}
    assert sum(scope["returned"] for scope in limited["evidenceScopes"]) == 1


@pytest.mark.parametrize("query", ["RX 9070 XT 驱动下载", "彩条风格的壁纸", "红色色块壁纸下载", "彩块风格壁纸"])
def test_driver_and_wallpaper_requests_do_not_imply_a_display_fault(corpus: MaterialIndex, query: str) -> None:
    response = corpus.search("ServiceSupport", query)
    assert all(row["pageType"] != "technical_support_article" for row in response["results"])
    if "驱动" in query:
        assert response["results"][0]["pageType"] == "driver_entry"


@pytest.mark.parametrize("term", ["显卡坞", "显卡扩展坞", "外置显卡盒", "显卡外接盒", "外接显卡盒"])
def test_dock_names_select_the_product_and_exclude_card_warranty(corpus, term):
    reference = corpus.search("Products", "eGPU Dock")["results"][0]
    for query in (f"{term}的外壳用料", f"请问{term}有哪些接口？"):
        rows = corpus.search("Products", query)["results"]
        assert rows and all(row["relativePath"] == reference["relativePath"] for row in rows)
    policy = corpus.search("ServiceSupport", f"{term}的售后送保流程")
    assert not policy["results"] and "扩展坞" in policy["message"]
    assert not corpus.search("Products", f"{term} VST999999 的参数")["results"]


@pytest.mark.parametrize("category,query,gpu", [
    ("Products", "AH-R970032SVCSBR，我的电脑有64GB系统内存，这张显卡尺寸是多少？", "pro:r9700"),
    ("ServiceSupport", "我电脑有32GB内存，RX9070XT驱动下载", "rx:9070:xt"),
])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_explicit_host_ram_does_not_constrain_gpu_capacity(corpus: MaterialIndex, category: str, query: str, gpu: str, limit: int) -> None:
    response = corpus.search(category, query, limit=limit)
    documents = {document.relative_path: document for document in corpus._current_snapshot().documents}
    assert response["results"]
    assert all(gpu in documents[result["relativePath"]].gpus for result in response["results"])
    assert corpus.search("Products", "我电脑的RX9070XT有32GB显存")["status"] == "no_results"


@pytest.mark.parametrize("query,topics", [
    ("RX9070XT驱动下载，RX9060XT驱动下载，RX9070XT掉驱动怎么办", ["driver", "driver", "drop_driver"]),
    ("RX9070XT保修，RX9060XT保修，RX9070XT支架安装", ["warranty", "warranty", "bracket_install"]),
])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_repeated_model_preserves_its_distinct_requested_topics(
    incomplete_support_index: MaterialIndex, query: str, topics: list[str], limit: int,
) -> None:
    response = incomplete_support_index.search("ServiceSupport", query, limit=limit)
    assert response["responseMode"] == "partial_evidence"
    assert [scope["topic"] for scope in response["evidenceScopes"]] == topics
    assert response["evidenceScopes"][-1]["status"] == "unverified"


@pytest.mark.parametrize("category,query,mode,page_type", [
    ("ServiceSupport", "RX9070XT掉驱动排查步骤清单", "source_unverified", "technical_support_article"),
    ("ServiceSupport", "RX9070XT驱动安装步骤清单", None, "user_manual"),
    ("Products", "RX9070XT16GB参数清单", None, "product_detail"),
    ("Products", "AH-9070XT16TVCCBRG8R 参数清单", None, "product_detail"),
])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_content_checklists_use_the_requested_body_evidence(
    corpus: MaterialIndex, incomplete_support_index: MaterialIndex,
    category: str, query: str, mode: str | None, page_type: str, limit: int,
) -> None:
    index = incomplete_support_index if mode else corpus
    response = index.search(category, query, limit=limit)
    assert response["results"][0]["pageType"] == page_type
    assert response.get("responseMode") == mode


@pytest.mark.parametrize("query", ["技术支持目录", "有哪些支持资料", "RX9070XT掉驱动资料目录"])
def test_explicit_material_catalog_requests_still_return_catalogs(corpus: MaterialIndex, query: str) -> None:
    response = corpus.search("ServiceSupport", query)
    assert response["results"][0]["pageType"].endswith("catalog")
    assert "responseMode" not in response


@pytest.mark.parametrize("query,colored", [
    ("RX 9060 XT，8GB；RX 9070 XT，16GB 对比", False),
    ("RX9060XT，8GB，白色；RX9070XT，16GB，红色", True),
    ("RX9060XT，8GB\nRX9070XT，16GB 对比", False),
])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_product_attribute_commas_do_not_override_product_group_boundaries(
    corpus: MaterialIndex, query: str, colored: bool, limit: int,
) -> None:
    response = corpus.search("Products", query, limit=limit)
    documents = {document.relative_path: document for document in corpus._current_snapshot().documents}
    groups: set[str] = set()
    assert response["results"]
    for result in response["results"]:
        document = documents[result["relativePath"]]
        if document.gpus == {"rx:9060:xt"}:
            assert document.capacities == {"8"}
            if colored:
                assert "白色" in document.colors
            groups.add("9060")
        else:
            assert document.gpus == {"rx:9070:xt"} and document.capacities == {"16"}
            if colored:
                assert "红色" in document.colors
            groups.add("9070")
    if limit >= 2:
        assert groups == {"9060", "9070"}


def test_comparison_connector_keeps_multiple_prefix_attributes_together() -> None:
    query = materials._prepare_query("RX9070XT和8GB，白色RX9060XT")
    assert len(query.targets) == 2
    assert query.targets[0].gpus == {"rx:9070:xt"}
    assert not query.targets[0].capacities and not query.targets[0].colors
    assert query.targets[1].gpus == {"rx:9060:xt"}
    assert query.targets[1].capacities == {"8"} and query.targets[1].colors == {"白色"}


@pytest.mark.parametrize("query", [
    "RX9070XT的保修政策和驱动下载，RX9060XT掉驱动怎么办",
    "RX9070XT的保修政策以及驱动下载，RX9060XT掉驱动怎么办",
    "RX9070XT的保修政策和驱动下载；RX9060XT掉驱动怎么办",
    "RX9070XT的保修政策和驱动下载\nRX9060XT掉驱动怎么办",
])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_parallel_support_topics_stay_bound_to_their_own_model(
    incomplete_support_index: MaterialIndex, query: str, limit: int,
) -> None:
    response = incomplete_support_index.search("ServiceSupport", query, limit=limit)
    assert response["responseMode"] == "partial_evidence"
    scopes = response["evidenceScopes"]
    assert [scope["topic"] for scope in scopes] == ["warranty", "driver", "drop_driver"]
    documents = {document.relative_path: document for document in incomplete_support_index._current_snapshot().documents}
    driver_scope = next(scope for scope in scopes if scope["topic"] == "driver")
    assert documents[driver_scope["relativePath"]].gpus == {"rx:9070:xt"}
    for result in response["results"]:
        if result["pageType"] == "driver_entry":
            assert documents[result["relativePath"]].gpus == {"rx:9070:xt"}


@pytest.mark.parametrize("category,query,page_type,subject", [
    ("Products", "超合金系列目录", "product_series", "超合金"),
    ("ServiceSupport", "技术支持目录", "technical_support_catalog", "技术支持"),
    ("SocialMedia", "产品评测目录", "product_review_catalog", "评测"),
    ("ServiceSupport", "壁纸目录", "wallpaper_catalog", "壁纸"),
])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_specific_catalog_request_does_not_become_category_overview(
    corpus: MaterialIndex, category: str, query: str, page_type: str, subject: str, limit: int,
) -> None:
    response = corpus.search(category, query, limit=limit)
    assert response["results"][0]["pageType"] == page_type
    assert subject in response["results"][0]["title"]
    assert "responseMode" not in response


@pytest.mark.parametrize("query", [
    "电脑内存32GB，RX9070XT驱动下载",
    "我的电脑内存为32GB，RX9070XT驱动下载",
    "系统内存：32GB，RX9070XT驱动下载",
])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_host_ram_label_before_the_number_is_not_vram(corpus: MaterialIndex, query: str, limit: int) -> None:
    response = corpus.search("ServiceSupport", query, limit=limit)
    documents = {document.relative_path: document for document in corpus._current_snapshot().documents}
    assert response["results"]
    assert response["results"][0]["pageType"] == "driver_entry"
    for result in response["results"]:
        document = documents[result["relativePath"]]
        if result["pageType"] == "driver_entry":
            assert document.gpus == {"rx:9070:xt"} and document.capacities == {"16"}
        else:
            assert result["pageType"] == "driver_catalog" and "rx:9070:xt" in document.gpus
    assert corpus.search("ServiceSupport", "RX9070XT 显存为32GB 驱动下载")["status"] == "no_results"


@pytest.mark.parametrize("query,first,second", [
    ("如何安装显卡；另一个问题：黑屏文章的链接是什么", "install", "no_display"),
    ("如何卸载旧显卡驱动；另一个问题：掉驱动怎么办", "uninstall", "drop_driver"),
])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_independent_question_boundary_preserves_the_preceding_verified_task(
    incomplete_support_index: MaterialIndex, query: str, first: str, second: str, limit: int,
) -> None:
    response = incomplete_support_index.search("ServiceSupport", query, limit=limit)
    assert response["responseMode"] == "partial_evidence" and "safeAnswer" not in response
    scopes = response["evidenceScopes"]
    assert [scope["topic"] for scope in scopes] == [first, second]
    assert [scope["status"] for scope in scopes] == ["verified", "unverified"]
    assert scopes[0]["returned"] is True
    assert scopes[1]["returned"] is (limit >= 2)


@pytest.mark.parametrize("identity", [
    "RX9070XT，产品编号{sku}",
    "RX9070XT，产品编号：{sku}",
    "RX9070XT，产品编号是{sku}",
    "RX9070XT，SKU: {sku}",
    "RX9070XT，产品型号：{sku}",
    "产品编号{sku}，产品型号：RX9070XT",
    "{sku}，产品型号是RX9070XT",
    "SKU: {sku}，显卡型号是RX9070XT",
])
@pytest.mark.parametrize("category", ["Products", "ServiceSupport"])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_labelled_identity_supplement_keeps_gpu_and_sku_as_joint_constraints(
    corpus: MaterialIndex, identity: str, category: str, limit: int,
) -> None:
    sku = "AH-9070XT16TVCCBRG8R" if category == "Products" else "AH-9070XT16TC5BRW7R"
    query = identity.format(sku=sku) + ("，长度是多少" if category == "Products" else "，驱动下载")
    response = corpus.search(category, query, limit=limit)
    leaf, = response["results"]
    assert leaf["pageType"] == ("product_detail" if category == "Products" else "driver_entry")
    assert sku in leaf["content"]


@pytest.mark.parametrize("identity", [
    "RX9070XT，产品编号是AH-9070XT16TVCCBRG8Q",
    "AH-9070XT16TVCCBRG8Q，产品型号：RX9070XT",
    "RX9060XT，产品编号：AH-9070XT16TVCCBRG8R",
    "AH-9070XT16TVCCBRG8R，产品型号是RX9060XT",
])
@pytest.mark.parametrize("category", ["Products", "ServiceSupport"])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_unknown_or_conflicting_labelled_identity_does_not_fall_back_to_gpu_family(
    corpus: MaterialIndex, identity: str, category: str, limit: int,
) -> None:
    query = identity + ("，参数" if category == "Products" else "，驱动下载")
    response = corpus.search(category, query, limit=limit)
    assert response["status"] == "no_results" and response["results"] == []


@pytest.mark.parametrize("separator", ["和", "与", " vs ", "；另一个问题："])
@pytest.mark.parametrize("category", ["Products", "ServiceSupport"])
@pytest.mark.parametrize("limit", [2, 5, 10])
def test_explicit_comparison_does_not_merge_a_labelled_second_product(
    corpus: MaterialIndex, separator: str, category: str, limit: int,
) -> None:
    sku = "AH-9060XT8DCBRW4N"
    query = f"RX9070XT{separator}产品编号：{sku}" + ("的区别" if category == "Products" else "，驱动下载")
    prepared = materials._prepare_query(query)
    assert len(prepared.targets) == 2
    response = corpus.search(category, query, limit=limit)
    documents = {document.relative_path: document for document in corpus._current_snapshot().documents}
    assert response["results"]
    assert any(documents[result["relativePath"]].gpus == {"rx:9070:xt"} for result in response["results"])
    assert any(sku.casefold() in documents[result["relativePath"]].skus for result in response["results"])


@pytest.mark.parametrize("category,identity,expected_sku", [
    ("ServiceSupport", "RX9070XT，显存：16GB，产品编号：AH-9070XT16TC5BRW7R",
     "AH-9070XT16TC5BRW7R"),
    ("Products", "RX9070XT，显存容量:16GB，颜色:白色，产品编号：AH-9070XT16TC5BRW7R",
     "AH-9070XT16TC5BRW7R"),
    ("ServiceSupport", "RX9070XT，显存为16GB，颜色为白色，产品编号：AH-9070XT16TC5BRW7R",
     "AH-9070XT16TC5BRW7R"),
    ("Products", "RX9070XT，显存容量是16GB，外观颜色是白色，产品编号：AH-9070XT16TC5BRW7R",
     "AH-9070XT16TC5BRW7R"),
    ("ServiceSupport", "RX9070XT，显存大小=16GB，颜色=白色，产品编号：AH-9070XT16TC5BRW7R",
     "AH-9070XT16TC5BRW7R"),
    ("ServiceSupport", "RX9070XT，显存：16GB，产品编号：AH-9070XT16TVCCBRG8Q", None),
    ("Products", "RX9070XT，显存=16GB，颜色=白色，产品编号：AH-9070XT16TVCCBRG8Q", None),
    ("Products", "RX9060XT，显存：16GB，产品编号：AH-9070XT16TVCCBRG8R", None),
    ("ServiceSupport", "RX9060XT，显存为16GB，产品编号：AH-9070XT16TC5BRW7R", None),
    ("ServiceSupport", "RX9070XT，显存是8GB，产品编号：AH-9070XT16TC5BRW7R", None),
    ("Products", "RX9070XT，显存：16GB，颜色：红色，产品编号：AH-9070XT16TC5BRW7R", None),
])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_formatted_attributes_between_gpu_and_sku_remain_joint_constraints(
    corpus: MaterialIndex, category: str, identity: str, expected_sku: str | None, limit: int,
) -> None:
    query = identity + ("，参数" if category == "Products" else "，驱动下载")
    response = corpus.search(category, query, limit=limit)
    if expected_sku is None:
        assert response["status"] == "no_results" and response["results"] == []
    else:
        leaf, = response["results"]
        assert leaf["pageType"] == ("product_detail" if category == "Products" else "driver_entry")
        assert expected_sku in leaf["content"]


@pytest.mark.parametrize("category,separator", [
    ("Products", "和"),
    ("ServiceSupport", " vs "),
    ("Products", "；"),
    ("ServiceSupport", "；另一个问题："),
])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_formatted_attribute_prefix_preserves_explicit_product_boundaries(
    corpus: MaterialIndex, category: str, separator: str, limit: int,
) -> None:
    sku = "AH-9060XT8DCBRW4N"
    query = f"RX9070XT{separator}显存：8GB，颜色是白色，产品编号：{sku}"
    query += "的区别" if category == "Products" else "，驱动下载"
    prepared = materials._prepare_query(query)
    assert len(prepared.targets) == 2
    assert prepared.targets[0].gpus == {"rx:9070:xt"}
    assert prepared.targets[0].capacities == prepared.targets[0].colors == frozenset()
    assert prepared.targets[1].skus == {sku.casefold()}
    assert prepared.targets[1].capacities == {"8"} and prepared.targets[1].colors == {"白色"}
    response = corpus.search(category, query, limit=limit)
    documents = {document.relative_path: document for document in corpus._current_snapshot().documents}
    assert response["results"]
    assert documents[response["results"][0]["relativePath"]].gpus == {"rx:9070:xt"}
    if limit >= 2:
        assert any(sku.casefold() in documents[result["relativePath"]].skus for result in response["results"])


def test_manual_alias_queries_share_one_normalised_form(corpus: MaterialIndex) -> None:
    paths = {
        query: [result["relativePath"] for result in corpus.search("ServiceSupport", query)["results"]]
        for query in ("RX 9070 XT 使用手册", "RX 9070 XT 使用说明书", "RX 9070 XT 使用说明")
    }
    assert len({tuple(value) for value in paths.values()}) == 1, paths
    assert corpus.search("ServiceSupport", "RX 9070 XT 使用手册")["results"][0]["pageType"] == "user_manual"
    assert materials._prepare_query("RX 9070 XT 使用手册").text == "rx 9070 xt 使用说明"


def test_corpus_header_rows_do_not_become_specification_fields(corpus: MaterialIndex) -> None:
    headers = {
        "参数 官网记录", "官网字段 页面记录", "页面标注的操作系统 官网所列入口", "字段 页面记录",
        "系列 产品数", "字段 官网记录", "字段 核验记录",
    }
    leaked = {
        (document.relative_path, field)
        for document in corpus._current_snapshot().documents
        for field in document.specification_fields
        if field in headers
    }
    assert not leaked


@pytest.mark.parametrize("category", ["Products", "ServiceSupport", "SocialMedia", "SalesNetwork", "AboutVASTARMOR"])
def test_coverage_notes_and_related_urls_are_always_lists(corpus: MaterialIndex, category: str) -> None:
    response = corpus.search(category, "", limit=10)
    assert response["results"]
    for result in response["results"]:
        assert isinstance(result["relatedUrls"], list)
        assert all(isinstance(value, str) for value in result["relatedUrls"])
        if "coverageNotes" in result:
            assert isinstance(result["coverageNotes"], list), result["relativePath"]
            assert all(isinstance(value, str) for value in result["coverageNotes"])


def test_smart_qa_entry_provides_its_service_link(corpus: MaterialIndex) -> None:
    response = corpus.search("ServiceSupport", "智能问答")
    result = response["results"][0]
    assert result["pageType"] == "smart_qa_entry"
    assert result["sourceUrl"] in result["content"]
    assert isinstance(result["coverageNotes"], list) and result["coverageNotes"]
    assert "responseMode" not in response


@pytest.mark.parametrize("query,tool,extra", [
    ("RX 9999 XT 价格", "get_sales_network_info", "实时价格"),
    ("RX 9999 XT 驱动", "get_service_support_info", None),
    ("RX 9999 XT 评测", "get_social_media_info", None),
])
def test_unknown_product_no_results_include_recovery_hints(
    corpus: MaterialIndex, query: str, tool: str, extra: str | None,
) -> None:
    response = corpus.search("Products", query)
    assert response["status"] == "no_results"
    assert response["message"] == "资料中没有找到与指定型号或产品编号匹配的内容。不要用其他型号替代。"
    hints = response["recoveryHints"]
    assert any(tool in hint for hint in hints), hints
    assert not any("get_products_info" in hint for hint in hints), hints
    assert any("RX 9070 XT" in hint for hint in hints)
    if extra:
        assert any(extra in hint for hint in hints)


def test_recovery_hints_are_only_returned_without_results(corpus: MaterialIndex) -> None:
    assert "recoveryHints" not in corpus.search("Products", "RX 9070 XT")
    assert "recoveryHints" not in corpus.search("ServiceSupport", "")


@pytest.mark.parametrize("category", ["Products", "ServiceSupport", "SocialMedia", "SalesNetwork", "AboutVASTARMOR"])
def test_empty_query_overview_guidance_is_not_relevance_ranking(corpus: MaterialIndex, category: str) -> None:
    guidance = corpus.search(category)["answerGuidance"]
    assert "分类概览" in guidance
    assert "最相关" not in guidance


def test_excerpt_prefers_the_raw_query_in_the_content_view(corpus: MaterialIndex) -> None:
    result = corpus.search("Products", "AH-9060XT16DCBR4N 显卡尺寸")["results"][0]
    assert "显卡尺寸" in result["excerpt"]
    assert "SHA-256" not in result["excerpt"]
