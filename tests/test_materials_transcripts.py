"""Verify reviewed seed evidence against recorded URLs, identities and byte digests."""

from dataclasses import replace
import json
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from tests.portable_materials import localize
from vastarmorai_mcp_materials.config import MaterialSettings
from vastarmorai_mcp_materials.database_index import DatabaseIndex, build_snapshot
from vastarmorai_mcp_materials.materials import parse_document
from vastarmorai_service_manager.materials_sync import backup, comparison, verification
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN, Record
from vastarmorai_service_manager.materials_sync.repository import Repository

ROOT = Path(__file__).resolve().parents[1] / "src/vastarmorai-materials"


@pytest.fixture(scope="module")
def manifest():
    return json.loads((ROOT / "_maintenance/source-manifest.json").read_bytes())


def document(path):
    return parse_document(path, (ROOT / path).read_text(encoding="utf-8"))


def product(manifest, name):
    row, = (row for row in manifest["products"] if row["document_path"].endswith("/" + name + ".md"))
    seed = document(row["document_path"])
    photos = [ORIGIN + urlsplit(url).path for url in row["description_image_urls"]]
    files = [[d["label"], ORIGIN + urlsplit(d["url"]).path] for d in row["downloads"] if d["url"]]
    assets = (*photos, *(url for label, url in files if label == "产品参数"))
    facts = {"skus": row["model"].split("/"), "description_images": photos, "downloads": files}
    body = seed.body.partition("## 完整规格")[0] + verification._section(seed.body, "完整规格")
    record = Record(seed.relative_path, ORIGIN + urlsplit(row["source_url"]).path, row["title"],
                    "product_detail", body, "key", "locator", facts, asset_urls=assets)
    hashes = {ORIGIN + path: {"sha256": digest} for path, digest in comparison.seed_hashes(manifest).items()}
    return seed, record, hashes


def render(seed, record, assets):
    result = verification.render(seed.relative_path, record, seed, assets, "2026-12-17", [], "")
    return parse_document(seed.relative_path, result.raw)


def published_index(tmp_path, path, result):
    root = tmp_path / "seed"
    target = root / path
    target.parent.mkdir(parents=True)
    target.write_text(result.raw, encoding="utf-8")
    db = Repository(tmp_path / "materials.sqlite3")
    db.initialize(root)
    return DatabaseIndex(MaterialSettings(root, 5, 10, 6000, 24000, database=db.path))


@pytest.mark.parametrize("name", ["News5", "News6"])
def test_news_preserves_reviewed_image_scope_only_for_matching_originals(tmp_path, manifest, name):
    seed = document(f"SocialMedia/ProductNews/{name}.md")
    photos = tuple(ORIGIN + urlsplit(u).path for u in seed.metadata["asset_urls"])
    hashes = comparison.seed_hashes(manifest)
    assets = {u: {"sha256": hashes[urlsplit(u).path]} for u in photos}
    record = Record(seed.relative_path, ORIGIN + urlsplit(seed.source_url).path, seed.title, "news_article",
                    seed.body.partition("## 图片核验与知识转录")[0], "key", ".news-info .info-con",
                    {"published_date": seed.published_date}, asset_urls=photos)
    result = verification.render(seed.relative_path, record, seed, assets, "2026-12-17", [], "")
    index = published_index(tmp_path, seed.relative_path, result)
    item, = index.search("SocialMedia", seed.title)["results"]
    assert item["imageTranscriptionStatus"] == seed.metadata["image_transcription_status"]
    assert "图片核验与知识转录" in result.body

    expanded = replace(record, asset_urls=(*photos, ORIGIN + "/static/new.jpg"))
    assert render(seed, expanded, assets).metadata["image_transcription_status"] == "partial"
    changed = assets | {photos[0]: {"sha256": "0" * 64}}
    for sources, withdrawn in ((changed, frozenset()), (assets, frozenset({photos[0]}))):
        updated = verification.render(seed.relative_path, record, seed, sources, "2026-12-18", [], "",
                                      withdrawn=withdrawn)
        assert "image_transcription_status" not in updated.metadata
        assert "图片核验与知识转录" in updated.metadata["invalidated_sections"]
        assert "图片核验与知识转录" not in updated.body


def test_reviewed_color_depends_on_exact_sku_and_first_introduction_image(manifest):
    seed, record, assets = product(manifest, "product40-1")
    doc = render(seed, record, assets)
    assert "黑色" in doc.colors
    assert "不能据此将该 SKU 识别为红色款" in doc.body
    first = record.asset_urls[0]
    changed = {**assets, first: {"sha256": "0" * 64}}
    assert "外观颜色" not in render(seed, record, changed).body
    redirected = {**assets, first: {**assets[first], "finalUrl": first + "?another"}}
    assert "外观颜色" not in render(seed, record, redirected).body
    for facts in ({"skus": ["AH-OTHER"]}, {"description_images": record.asset_urls[1:]}):
        assert "外观颜色" not in render(seed, replace(record, facts=record.facts | facts), assets).body
    assert "外观颜色" not in render(seed, replace(record, source_url=record.source_url + "?other"), assets).body


@pytest.mark.parametrize("intact", [True, False])
def test_mcp_fan_diameter_requires_the_verified_introduction_images(manifest, tmp_path, intact):
    seed, record, assets = product(manifest, "product40-2")
    if not intact:
        assets[record.facts["description_images"][2]] = {"sha256": "0" * 64}
    result = verification.render(seed.relative_path, record, seed, assets, "2026-12-17", [], "")
    assert "参数附件核验" in result.body and "外观颜色" in result.body
    index = published_index(tmp_path, seed.relative_path, result)
    response = index.search("Products", "AH-9070GRE12TCPRW3RJ 风扇直径")
    item, = response["results"]
    if intact:
        assert item["imageTranscriptionStatus"] == "verified" and "100mm" in item["content"]
        assert "responseMode" not in response and "web_search" not in response["answerGuidance"]
    else:
        assert "风扇直径" in result.metadata["invalidated_fields"]
        assert "介绍图片中的已核验知识" in result.metadata["invalidated_sections"]
        assert "image_transcription_status" not in result.metadata
        assert response["responseMode"] == "source_unverified"
        assert item["content"] == item["excerpt"] == "" and item["sourceStatus"] == "changed_unverified"
        assert record.source_url in response["safeAnswer"] and "100mm" not in str(response)
        assert "web_search" not in response["answerGuidance"]
        valid = index.search("Products", "AH-9070GRE12TCPRW3RJ 显存大小")
        assert "12 GB" in valid["results"][0]["content"] and "responseMode" not in valid
        mixed = index.search("Products", "AH-9070GRE12TCPRW3RJ 显存大小和风扇直径")
        assert mixed["responseMode"] == "partial_evidence" and "100mm" not in str(mixed)
        assert {s["status"] for s in mixed["evidenceScopes"]} == {"verified", "unverified"}
        absent = index.search("Products", "AH-9070GRE12TCPRW3RJ 供电相数")
        assert "web_search" in absent["answerGuidance"]


def test_invalidated_color_survives_rechecks_until_image_is_restored(manifest, tmp_path):
    seed, record, assets = product(manifest, "product40-1")
    changed = assets | {record.asset_urls[0]: {"sha256": "0" * 64}}
    prior = render(seed, record, changed)
    again = verification.render(seed.relative_path, record, seed, changed, "2026-12-18", [], "", prior=prior)
    assert "外观颜色" in again.metadata["invalidated_sections"]
    assert again.metadata["invalidated_fields"] == prior.metadata["invalidated_fields"]
    index = published_index(tmp_path, seed.relative_path, again)
    answer = index.search("Products", "AH-9070GRE12TCPR3RJ 颜色")
    assert answer["responseMode"] == "source_unverified" and "web_search" not in answer["answerGuidance"]
    assert "黑色" not in str(answer)
    restored = verification.render(seed.relative_path, record, seed, assets, "2026-12-19", [], "", prior=prior)
    assert "黑色" in restored.body and "invalidated_fields" not in restored.metadata
    assert "invalidated_sections" not in restored.metadata


def test_expired_xlsx_is_not_a_download_or_evidence_but_detail_stays_searchable(manifest, tmp_path):
    seed, record, assets = product(manifest, "product49")
    url = record.asset_urls[-1]
    record = replace(record, related_urls=(url, ORIGIN + "/download/"),
                     body=record.body + f"\n\n## 产品资料下载\n\n- [产品参数]({url})")
    result = verification.render(seed.relative_path, record, seed, assets, "2026-12-17", [], "",
                                 withdrawn=frozenset({url}))
    assert url in record.body and url not in result.raw
    assert "参数附件核验" not in result.body and not result.restricted
    assert {"产品资料下载", "参数附件核验"} <= set(result.metadata["invalidated_sections"])
    index = published_index(tmp_path, seed.relative_path, result)
    query = index.search("Products", "AH-9060XTLP16TSSB3N 参数表下载")
    assert query["responseMode"] == "source_unverified" and url not in str(query)
    answer = index.search("Products", "AH-9060XTLP16TSSB3N 显卡尺寸")
    assert "186*69.5*41mm" in answer["results"][0]["content"] and url not in str(answer)
    assert ORIGIN + "/download/" in answer["results"][0]["relatedUrls"]


def test_expired_wallpaper_is_source_only_and_does_not_leak_the_mirror(tmp_path):
    url = ORIGIN + "/static/upload/image/cover.jpg"
    old = "https://www.vastarmor.com/static/upload/image/cover.jpg"
    path = "ServiceSupport/Wallpapers/test.md"
    record = Record(path, ORIGIN + "/wallpaper/", "壁纸示例", "wallpaper",
                    f"# 壁纸示例\n\n官网条目名称：壁纸示例。\n- [官网标注 1920×1080]({url})", "wallpaper:壁纸示例",
                    "locator", {"downloads": [{"label": "1920×1080", "url": url}]}, (old,), (url,))
    result = verification.render(path, record, None, {}, "2026-12-17", [], "", withdrawn=frozenset({url}))
    assert result.restricted and url not in result.raw and old not in result.raw
    assert "1920×1080" not in result.raw
    answer = published_index(tmp_path, path, result).search("ServiceSupport", "壁纸示例")
    assert url not in str(answer) and old not in str(answer)


@pytest.mark.parametrize(("old", "new"), [("", "?v=1"), ("?v=1", "?v=10")])
def test_withdrawn_download_does_not_hide_qualifiers_or_another_version(old, new):
    common = ORIGIN + "/static/upload/file/spec(2).xlsx"
    expired, active = common + old, common + new
    text = (f"# 产品\n\n## 产品资料下载\n\n- [产品参数]({expired})\n- [产品参数]({active})\n"
            f"仅限[中国大陆]({expired}#area)，不适用于海外。请参阅[新版]({active})。")
    record = Record("Products/test.md", ORIGIN + "/Alloy/test.html", "产品", "product_detail", text, "key",
                    "locator", {"downloads": [["产品参数", expired], ["产品参数", active]]},
                    (expired, active), (expired, active))
    result = verification.render(record.path, record, None, {}, "2026-12-17", [], "",
                                 withdrawn=frozenset({expired}))
    assert not result.restricted
    assert f"- [产品参数]({expired})" not in result.body
    assert f"- [产品参数]({active})" in result.body
    assert f"仅限中国大陆，不适用于海外。请参阅[新版]({active})。" in result.body
    assert result.metadata["related_urls"] == result.metadata["asset_urls"] == [active]


@pytest.mark.parametrize("target", ["{url}", "[限定范围]({url}"])
def test_ambiguous_withdrawn_reference_is_source_only_and_keeps_the_exception(target):
    url = ORIGIN + "/static/upload/file/spec.xlsx"
    condition = f"保修三年，但以下情形除外：{target.format(url=url)}。工包卡仅保修两年。"
    record = Record("ServiceSupport/WarrantyPolicy/index.md", ORIGIN + "/policy/", "保修政策", "warranty_policy",
                    "# 保修政策\n\n" + condition, "key", "locator", asset_urls=(url,))
    result = verification.render(record.path, record, None, {}, "2026-12-17", [], "",
                                 withdrawn=frozenset({url}))
    assert result.restricted and result.metadata["source_status"] == "changed_unverified"
    assert "但以下情形除外" in result.body and "工包卡仅保修两年" in result.body
    assert url not in result.raw and condition in record.body


@pytest.mark.parametrize(("model", "color"), [("product40-2", "白色"), ("product35-2", "红色")])
def test_color_from_title_requires_the_same_title(manifest, model, color):
    seed, record, assets = product(manifest, model)
    assert color in render(seed, record, assets).colors
    title = record.title.replace(color, "").strip()
    changed = replace(record, title=title, body=record.body.replace(record.title, title))
    assert "外观颜色" not in render(seed, changed, assets).body


@pytest.mark.parametrize(("name", "target", "picture"), [
    ("product49", "/Alloy/product49.html", "20260325/1774425804148354.jpg"),
    ("product35", "/SuperAlloy/product35.html", "20250327/1743042454468422.jpg"),
])
def test_banner_requires_original_homepage_target_and_image(manifest, name, target, picture):
    seed, record, assets = product(manifest, name)
    image = ORIGIN + "/static/upload/image/" + picture
    banner = {"url": ORIGIN + target, "images": [image]}
    home = Record("", ORIGIN + "/", "", "official_channels", "", "", "", {"banners": [banner]})
    joined = verification.bind_banners(home, record)
    assert "官网首页介绍" in render(seed, joined, assets).body
    assert image in joined.asset_urls and ORIGIN + "/" in joined.related_urls
    assert "官网首页介绍" not in render(seed, joined, assets | {image: {"sha256": "0" * 64}}).body
    assert verification.bind_banners(None, record) is record
    for changes in ({"url": ORIGIN + "/Alloy/product40.html"}, {"images": [image + "?version=2"]}):
        moved = replace(home, facts={"banners": [banner | changes]})
        result = verification.bind_banners(moved, record)
        assert "官网首页介绍" not in render(seed, result, assets | {image + "?version=2": assets[image]}).body


def test_product_notice_must_match_visible_source_and_exported_body():
    text = "产品名称规格更改时恕不预先通知。"
    record = Record("", "", "产品名称", "product_detail", "# 产品名称\n\n## 官网声明\n\n规格更改时恕不预先通知。",
                    "key", "locator", {"disclaimer": "规格更改时恕不预先通知。"})
    verification.verify(record, text)
    with pytest.raises(ValueError, match="官网声明"):
        verification.verify(record, text.replace("不", ""))
    with pytest.raises(ValueError, match="官网声明"):
        verification.verify(replace(record, body=record.body.replace("不", "")), text)


def test_dock_compatibility_conflict_requires_both_originals(manifest):
    seed, record, assets = product(manifest, "VST3D01")
    doc = render(seed, record, assets)
    assert "不把图片中的兼容声明扩大为所有 Windows、Linux 或未来系统均已验证" in doc.body
    changed = replace(record, body=record.body.replace("Windows 7/10/11", "Windows 11"))
    assert "官网兼容范围的不同表述" not in render(seed, changed, assets).body
    changed_image = assets | {record.asset_urls[6]: {"sha256": "0" * 64}}
    assert "官网兼容范围的不同表述" not in render(seed, record, changed_image).body


def test_attachment_digest_alone_is_insufficient(manifest):
    seed, record, assets = product(manifest, "product49")
    assert "参数附件核验" in render(seed, record, assets).body
    original = record.asset_urls[-1]
    moved = original + "?version=2"
    changed = replace(record, facts=record.facts | {"downloads": [["产品参数", moved]]},
                      asset_urls=(*record.asset_urls, moved))
    assert "参数附件核验" not in render(seed, changed, assets | {moved: assets[original]}).body
    changed = replace(record, body=record.body.replace("550W以上", "850W以上"))
    assert "参数附件核验" not in render(seed, changed, assets).body


def test_external_form_notes_remain_dated_and_bound_to_exact_scope_and_link():
    seed = document("ServiceSupport/WarrantyPolicy/index.md")
    entry, = seed.metadata["related_urls"]
    record = Record(seed.relative_path, ORIGIN + "/policy/", seed.title, "warranty_policy",
                    "# " + seed.title, "key", "locator", {"applies_to": "graphics_cards"}, (entry,))
    assert "本轮仅核对官网入口" in render(seed, record, {}).body
    for changed in (replace(record, facts={"applies_to": "docks"}), replace(record, related_urls=(entry + "/new",))):
        assert "申请单需要填写" not in render(seed, changed, {}).body


def test_store_history_requires_both_shops_sharing_the_unresolved_url(manifest):
    seed = document("SalesNetwork/PartnerStores/index.md")
    shops = [{"platform": group["platform"], "title": row["label"], "url": row["url"]}
             for group in manifest["shops"] for row in group["entries"]]
    record = Record(seed.relative_path, ORIGIN + "/network/", seed.title, "partner_stores", "# " + seed.title,
                    "key", "locator", {"stores": shops}, tuple(seed.metadata["related_urls"]))
    assert "瀚铠韵博专卖店" in render(seed, record, {}).body
    first, second = (shop for shop in shops if shop["url"].endswith("mall_id="))
    assert first != second
    changed = replace(record, facts={"stores": [s for s in shops if s != second]})
    assert "瀚铠韵博专卖店" not in render(seed, changed, {}).body


def test_manual_cannot_be_verified_by_the_same_digest_at_an_unrelated_link():
    seed = document("ServiceSupport/UserManual/index.md")
    url = ORIGIN + "/static/upload/image/20260319/1773901867323861.jpg"
    image = {"sha256": "8833efbdf1836bdb2be58cc7387b3c3b7a093c9072ceae21d17109236a5fa39a"}
    record = Record(seed.relative_path, ORIGIN + "/Manual/", seed.title, "user_manual", "# " + seed.title,
                    "key", "locator", {"manual_images": [url], "applies_to": "graphics_cards"},
                    asset_urls=(url,), source_only=True)
    manual = render(seed, record, {url: image})
    assert "产品包装" in manual.body and "http://qr.weibo.cn/g/beegpf" in manual.body
    assert "与官网页脚二维码一致" not in manual.body
    other = url + "?another"
    changed = replace(record, facts=record.facts | {"manual_images": [other]}, asset_urls=(other,))
    assert render(seed, changed, {other: image}).metadata["source_status"] == "changed_unverified"


def test_archived_manual_does_not_confirm_current_footer_after_withdrawal(tmp_path):
    path = "ServiceSupport/UserManual/index.md"
    channels = "SocialMedia/OfficialChannels.md"
    repo = Repository(tmp_path / "materials.sqlite3")
    repo.initialize(ROOT)
    repo.activate(repo.stage(1, {}), 1)
    # The footer changed, then the crawl stopped before fetching the manual.
    repo.restrict_versions({v: {channels: "官网页脚二维码已变更"} for v in (1, 2)})
    archive = Repository(tmp_path / "archive.sqlite3")
    backup.export_database(repo.path, archive.path, version=1, revision=repo.head().revision)
    localize(archive.path)
    assert repo.rollback(1) == 1
    for db in (repo, archive):
        view = db.snapshot()
        assert "与官网页脚二维码一致" in view.documents[path]
        manual, = [d for d in build_snapshot(view).documents if d.relative_path == path]
        assert "与官网页脚二维码一致" not in manual.body
        assert "http://qr.weibo.cn/g/beegpf" in manual.body and "产品包装" in manual.body
        index = DatabaseIndex(MaterialSettings(ROOT, 5, 10, 6000, 24000, database=db.path))
        rows = index.search("ServiceSupport", "使用说明 原图二维码")["results"]
        assert any(row["relativePath"] == path and row["content"] for row in rows)
        assert all("与官网页脚二维码一致" not in row["content"] for row in rows)


def test_each_decoded_qr_target_depends_on_its_own_label_source_and_digest():
    seed = document("SocialMedia/OfficialChannels.md")
    weibo, weixin = (ORIGIN + f"/static/upload/uploadfiles/QrCode{i}.png" for i in (2, 1))
    assets = {
        weibo: {"sha256": "295b12fd63ba1039c13d16e942cf95f30a9b892f3c6943d35cb2d3165759d98d"},
        weixin: {"sha256": "e93adc818cb4bc6c0f17c776e1f805e0c36ea6611f50a707a918d010258ee982"},
    }
    codes = [["瀚铠微博二维码", weibo], ["瀚铠微信二维码", weixin]]
    record = Record(seed.relative_path, ORIGIN + "/", seed.title, "official_channels", "# " + seed.title,
                    "key", "locator", {"codes": codes}, asset_urls=(weibo, weixin))
    microblog = "http://qr.weibo.cn/g/beegpf"
    messenger = "http://weixin.qq.com/r/CRLz6_rEorfdra6I90cb"
    for order in (codes, codes[::-1]):
        doc = render(seed, replace(record, facts={"codes": order}), assets)
        assert microblog in doc.body and messenger in doc.body
        assert all(asset["sha256"] in doc.body for asset in assets.values())
        assert doc.metadata["image_transcription_status"] == "verified"
    doc = render(seed, replace(record, facts={"codes": codes[:1]}, asset_urls=(weibo,)), assets)
    assert microblog in doc.body and messenger not in doc.body and "瀚铠微信" not in doc.body
    for changed, originals in (
        ([codes[0], ["微信", weixin]], assets),
        ([codes[0], [codes[1][0], ""]], assets),
        (codes, {weibo: assets[weibo]}),
        (codes, {**assets, weixin: {"sha256": "1" * 64}}),
        (codes, {**assets, weixin: {**assets[weixin], "finalUrl": weibo}}),
        (codes + [codes[1]], assets),
    ):
        partial = render(seed, replace(record, facts={"codes": changed}), originals)
        assert microblog in partial.body and messenger not in partial.body
        assert "待核验" in partial.body and partial.metadata["image_transcription_status"] == "partial"
        assert "官网页脚二维码" not in partial.metadata.get("invalidated_sections", ())
    unbound = replace(seed, body=seed.body.replace(messenger, "https://example.org/fake"))
    doc = render(unbound, record, assets)
    assert microblog in doc.body and messenger not in doc.body and "example.org" not in doc.body
    withdrawn = verification.render(seed.relative_path, record, seed, assets, "2026-12-21", [], "",
                                    withdrawn=frozenset({weibo}))
    assert not withdrawn.restricted and microblog not in withdrawn.body and messenger in withdrawn.body
    assert weibo not in withdrawn.metadata["asset_urls"] and "瀚铠微博二维码的目标待核验" in withdrawn.body
    raw = verification.render(seed.relative_path, record, None, assets, "2026-12-21", [], "")
    assert "待核验" in raw.body and "二维码目标" not in raw.body
    assert raw.metadata["image_transcription_status"] == "unverified"
