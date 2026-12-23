"""Deterministic fixtures for the five official site layouts. No network or files required."""

from __future__ import annotations

from pathlib import Path
import tomllib

import pytest

from vastarmorai_service_manager.materials_sync.adapters import identify, parse_page
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN, business_key
from vastarmorai_service_manager.materials_sync.comparison import conflicts
from vastarmorai_service_manager.materials_sync.verification import fingerprint, verify, visible


def document(body: str, title: str = "瀚铠") -> bytes:
    return f"<html><head><title>{title}-瀚铠 VASTARMOR</title></head><body>{body}</body></html>".encode()


async def test_asset_review_never_reuses_a_redirect_targets_validators():
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock, Mock
    from vastarmorai_service_manager.materials_sync import assets, fetcher

    now = datetime.now(timezone.utc)
    original = ORIGIN + "/static/upload/original.png"
    redirected = ORIGIN + "/static/upload/replacement.png"
    prior = {"finalUrl": redirected, "hashedAt": now.isoformat(), "etag": '"cached"', "sha256": "f" * 64}
    transport = AsyncMock()
    transport.get.return_value = fetcher.Response(original, 200, {}, b"\x89PNG\r\n\x1a\nnew")
    result = await assets.acquire(Mock(), transport, original, prior, now, check=True)
    assert transport.get.await_args.kwargs["conditional"] == {}
    assert result["finalUrl"] == original and result["sha256"] != prior["sha256"]
    transport.get.return_value = fetcher.Response(redirected, 304, {}, b"")
    with pytest.raises(ValueError, match="304"):
        await assets.acquire(Mock(), transport, original, {**prior, "finalUrl": original}, now, check=True)


def test_svg_is_an_opaque_attachment_without_external_resolution():
    from vastarmorai_service_manager.materials_sync import assets, backup, fetcher

    url = fetcher.target(ORIGIN + "/static/upload/product.svg", asset=True)
    svg = b'<svg xmlns="http://www.w3.org/2000/svg"><path d="M1 1L2 2"/></svg>'
    mime = assets._mime(url, svg)
    assert mime == "image/svg+xml" and backup._SUFFIX[mime].endswith(".bin")
    for invalid in (b"<html/>", b"invalid", b"<!DOCTYPE svg>" + svg):
        with pytest.raises(assets.InvalidOriginal):
            assets._mime(url, invalid)


def parse(path: str, body: str, title: str = "瀚铠"):
    raw = document(body, title)
    page = parse_page(ORIGIN + path, raw)
    official = visible(raw)
    for record in page.records:
        verify(record, official)
    return page


def pairs(rows: list[tuple[str, str]], label: str, element: str = "li") -> str:
    return "".join(f'<{element}><div class="name">{name}</div><div class="{label}">{value}</div></{element}>'
                   for name, value in rows)


MODEL = "AH-9070XT16TVCC5BR8NJ"
PRODUCT = "/superAlloy/product35-2.html"
OVERVIEW = [("型　　号：", MODEL), ("显存配置：", "16 GB")]
DETAIL = [
    ("系统类型：", "64位"), ("更新时间：", "2025-08"), ("软体语言：", "中/英"),
    ("文件大小：", "874MB"), ("软件描述：", "Adrenalin 25.8.1"),
]
SPECS = [("显存大小", "16GB"), ("显卡尺寸", "300*130*42mm（不含挡片）"), ("建议电源", "750W以上")]
CARD = f"""
<div class="Pro-info-one">
  <img src="/static/upload/a.jpg"><img data-src="/static/upload/b.jpg">
  <div class="Pro_con"><div class="tit_shell"><div>VASTARMOR</div><div>RX 9070 XT</div></div>
    <div class="introd"><ul>{pairs(OVERVIEW, "wz")}</ul></div></div>
</div>
<div class="Pro-info-two">
  <div class="Tab_onc_one"><p>负载小于<span>50</span>W 时</p><p>不支持此功能</p>
    <img srcset="/static/upload/c.webp 1x, /static/upload/d.webp 2x">
    <img data-original="/static/upload/b.jpg">
    <img src="https://other.example/photo.png"></div>
  <div class="Tab_onc_two"><ul>{pairs(SPECS, "txt")}</ul></div>
  <div class="Tab_onc_three">
    <div class="ol"><div class="name">产品图片</div><a href="/static/upload/a.zip">下载</a></div>
    <div class="ol"><div class="name">产品参数</div><a href="/static/upload/a.xlsx">下载</a></div>
    <div class="item">
      <div class="but"><a href="https://www.amd.com/">Win11</a></div>
      <div class="drive_box"><ul>{pairs(DETAIL, "tx")}</ul></div>
    </div>
  </div>
</div>
"""


def driver(model: str, buttons: list[str], dates: str, sizes: str, descriptions: str) -> str:
    rows = [("型号", model), ("更新时间", dates), ("软体语言", "中/英"),
            ("文件大小", sizes), ("软件描述", descriptions)]
    links = "".join(f'<a href="https://www.amd.com/">{title}</a>' for title in buttons)
    return f"""
    <div class="download-list"><div class="item">
      <div class="tit">RX 9070 XT</div><dl>{pairs(rows, "wz", "dd")}</dl>
      <div class="but">{links}</div>
    </div></div>"""


def pagination(name: str) -> str:
    return f"""<div class="Pages"><a class="page-num page-num-current" href="/{name}/">1</a>
        <a class="page-num" href="/{name}_2/">2</a><a href="/{name}_2/">&gt;</a></div>"""


def test_seed_identity_is_unique_and_does_not_claim_external_articles():
    base = Path(__file__).resolve().parents[1] / "src/vastarmorai-materials"
    found, identities = set(), set()
    for category in ("Products", "ServiceSupport", "SocialMedia", "SalesNetwork", "AboutVASTARMOR"):
        for path in (base / category).rglob("*.md"):
            _, header, body = path.read_text(encoding="utf-8").split("+++", 2)
            info = tomllib.loads(header)
            key = identify(path.relative_to(base).as_posix(), info, body)
            identity = business_key(path.relative_to(base).as_posix(), info, body)
            if "www.vastarmor.com" in info["source_url"]:
                assert key and key not in found
                found.add(key)
                assert identity and identity not in identities
                identities.add(identity)
            else:
                assert key is None and identity is None
    assert "driver_entry:" + MODEL in found
    assert "product_detail:" + PRODUCT in found
    assert "wallpaper:合金1" in found
    assert "driver_entry:AH-79XT20TCBR:Win10 64/Win11 64" in identities


def test_business_identities_use_catalogue_role_and_complete_sku_groups():
    menu = {"source_url": ORIGIN + "/vga/", "page_type": "catalog", "catalog_role": "products"}
    assert business_key("Products/renamed.md", menu, "") == "catalog:products"
    assert business_key("Products/renamed.md", {**menu, "catalog_role": "graphics_cards"}, "") != "catalog:products"
    metadata = {"source_url": ORIGIN + PRODUCT, "page_type": "product_detail"}
    old = business_key("Products/old.md", metadata, "- 产品编号：AH-DEF/AH-ABC")
    moved = {**metadata, "source_url": ORIGIN + "/Alloy/new.html"}
    assert business_key("Products/new.md", moved, "", {"skus": ["AH-ABC", "AH-DEF"]}) == old
    assert business_key("Products/new.md", moved, "", {"skus": ["AH-ABC"]}) != old


def test_products_conserve_units_empty_values_and_parse_only_originals():
    page = parse(PRODUCT, CARD)
    row, = page.records
    assert row.facts["skus"] == [MODEL]
    assert row.facts["specifications"] == [list(pair) for pair in SPECS]
    assert "负载小于50W 时" in row.body and "不支持此功能" in row.body
    assert row.facts["drivers"][0]["description"] == "Adrenalin 25.8.1"
    assert "25.8.1" not in row.body
    assert page.assets == tuple(ORIGIN + "/static/upload/" + name for name in (
        "a.jpg", "b.jpg", "c.webp", "d.webp", "a.xlsx", "a.zip",
    ))
    assert ORIGIN + "/static/upload/a.zip" in row.related_urls
    assert fingerprint(row) == fingerprint(parse(PRODUCT, CARD.replace("750W以上", " 750W以上 ")).records[0])
    assert fingerprint(row) != fingerprint(parse(PRODUCT, CARD.replace("750W以上", "750W以下")).records[0])


def test_dock_does_not_inherit_generic_driver_or_empty_download():
    dock = (CARD.replace(MODEL, "VST3D01").replace("16 GB", "").replace("16GB", "VST3D01")
            .replace("显存大小", "型号").replace("显卡尺寸", "尺寸").replace("建议电源", "上行接口")
            .replace("/static/upload/a.xlsx", ""))
    record, = parse("/eGPU-Dock/VST3D01.html", dock).records
    assert dict(record.facts["overview"])["显存配置"] == ""
    assert record.facts["drivers"] == []
    assert "产品参数链接为空" in record.body
    assert record.source_url not in record.related_urls


def test_links_and_source_priority():
    catalog = f"""
    <div class="download-menu"><a href="/vga/">全部</a><a href="/superAlloy/">超合金</a></div>
    <div class="pro-list"><div><a href="{PRODUCT}">
      <div class="tit">VASTARMOR<br>RX 9070 XT</div>
      <dl>{pairs(OVERVIEW, "wz", "dt")}</dl>
    </a></div></div>"""
    page = parse("/vga/", catalog.replace("16 GB", "8 GB"))
    assert page.links == (ORIGIN + "/superAlloy/", ORIGIN + PRODUCT)
    detail, = parse(PRODUCT, CARD).records
    download = driver(MODEL, ["Win11 64"], "2026-10", "874MB", "Adrenalin 26.10.2")
    entry = parse("/download/", download).records[0]
    report = conflicts({r.key: r for r in (*page.records, detail, entry)})
    assert "16 GB" in report[detail.key][0] and "8 GB" in report[detail.key][0]
    note, = report[entry.key]
    assert "26.10.2" in note and "25.8.1" in note
    assert entry.source_url in note and detail.source_url in note


def test_driver_descriptions_with_continuation_and_shared_sku():
    body = driver("AH-ABC/AH-DEF", ["Win7 64", "Win10 64", "Win11 64"], "A/B/C", "1MB/2MB/3MB",
                  "Adrenalin Edition for Radeon RX 6950 XT,<br>RX 6750 XT (Windows 7)<br>23.5.2<br>25.6")
    row = parse("/download/", body).records[0]
    assert row.facts["skus"] == ["AH-ABC", "AH-DEF"]
    assert row.facts["drivers"][0]["description"].endswith("XT, RX 6750 XT (Windows 7)")
    assert "| Win11 64 | C | 25.6 | 3MB |" in row.body
    for invalid in (body.replace("A/B/C", "B/C"), body.replace("(Windows 7)", "(Windows 11)")):
        with pytest.raises(ValueError):
            parse("/download/", invalid)


def test_warranty_exception_is_verbatim_and_manual_is_source_only():
    body = """<div class="Quality-box"><div class="Quality-title">瀚铠显卡保修政策</div>
        <div class="Quality-con"><p>保修仅限中国大陆</p><p>工包卡为两年质保。</p>
        <p>送修不等于受理。<a href="https://example.org/rma">申请</a></p></div></div>"""
    policy, = parse("/policy/", body).records
    assert policy.facts["applies_to"] == "graphics_cards"
    assert "仅限中国大陆" in policy.body and "工包卡为两年质保" in policy.body
    assert policy.related_urls == ("https://example.org/rma",)
    assert not policy.source_only
    manual, = parse("/Manual/", """<div class="Quality-box"><div class="Quality-title">使用说明</div>
        <div class="Quality-con"><img src="/static/upload/manual.jpg"></div></div>""").records
    assert manual.source_only and manual.asset_urls == (ORIGIN + "/static/upload/manual.jpg",)


def test_wallpaper_buttons_and_page_links_are_scoped():
    body = """<div class="wallpaper-list"><div class="item">
      <figure style="background-image:url(/static/upload/preview.jpg)"></figure>
      <div class="tit">合金1</div><ul><li data-img="/static/upload/original.jpg">4096*2160</li></ul>
      </div></div>""" + pagination("wallpaper")
    page = parse("/wallpaper/", body)
    row = page.records[0]
    assert page.links == (ORIGIN + "/wallpaper_2/",)
    assert page.assets == (ORIGIN + "/static/upload/preview.jpg", ORIGIN + "/static/upload/original.jpg")
    assert "官网标注 4096*2160" in row.body
    assert row.key == "wallpaper:合金1"
    with pytest.raises(ValueError):
        parse("/wallpaper/", body.replace("/wallpaper_2/", "https://other.example/wallpaper_2/"))
    for altered in (
        body.replace('<div class="item">', '<article></article><div class="item">'),
        body.replace("<ul>", "<p>仅供个人使用</p><ul>"),
        body.replace("</ul>", '<button data-img="/static/upload/extra.png"></button></ul>'),
        body.replace("</ul>", '</ul><a href="/static/upload/extra.png"></a>'),
        body.replace("4096*2160", "原图（仅限测试）"),
    ):
        with pytest.raises(ValueError):
            parse("/wallpaper/", altered)


def test_news_preserves_publication_and_ignores_navigation_scripts():
    listing = """<div class="news-list"><ul class="ul"><li><a href="/news/News1.html">
      <div class="tit">发布</div><div class="tiem">2021-08-11</div>
      </a></li></ul></div>""" + pagination("news")
    assert parse("/news/", listing).links == (ORIGIN + "/news_2/", ORIGIN + "/news/News1.html")
    body = """<div class="news-info"><div class="info-title"><div class="title">发布</div>
      <div class="tiem">2021-08-11</div></div><div class="info-con">
      正文<!-- 忽略 --><script>忽略</script><span hidden>忽略</span><p>第二段</p>
      <img src="/static/upload/news.png"></div><div>返回</div></div>"""
    row, = parse("/news/News1.html", body).records
    assert row.facts["published_date"] == "2021-08-11"
    assert "正文" in row.body and "第二段" in row.body
    assert "忽略" not in row.body and "返回" not in row.body


def test_legal_slug_does_not_override_actual_body():
    row, = parse("/useclause/", '<div class="Terms-use"><p>尊重您的个人隐私</p></div>', "使用条款").records
    assert row.title == "使用条款"
    assert "尊重您的个人隐私" in row.body
    assert "隐私政策" in row.facts["conflicts"][0]
    assert row.source_url == ORIGIN + "/useclause/"


def test_duplicate_empty_shop_id_and_rowspan_do_not_fuse_records():
    body = """<div class="SalesNetwork">
      <div class="Hankai_list"><div><div class="bit">拼多多</div>
        <a href="https://example.org/?mall_id=">店 A</a>
        <a href="https://example.org/?mall_id=">店 B</a></div></div>
      <div class="HankaiDealer_list"><table>
        <tr><th>负责区域</th><th>负责城市</th><th>负责人</th><th>联系电话</th></tr>
        <tr><td rowspan="2">华东</td><td>上海</td><td>甲</td><td>000</td></tr>
        <tr><td>浙江</td><td>乙</td><td>001</td></tr></table></div></div>"""
    _, stores, dealers = parse("/network/", body).records
    assert len(stores.facts["stores"]) == len(stores.facts["conflicts"]) == 2
    assert dealers.facts["contacts"][1] == ["华东", "浙江", "乙", "001"]
    with pytest.raises(ValueError):
        parse("/network/", body.replace('rowspan="2"', 'rowspan="3"'))
    for altered in (
        body.replace("店 A</a>", "店 A</a>（已暂停合作）"),
        body.replace("<table>", "<table><caption>仅面向批发客户</caption>"),
        body.replace("</table>", "</table><p>不接受个人咨询</p>"),
        body + "<p>华东地区暂不受理</p>",
    ):
        with pytest.raises(ValueError, match="未覆盖"):
            parse("/network/", altered)


@pytest.mark.parametrize("path,raw", [
    ("/about/", b"<html>blocked</html>"),
    ("/about/", b"<html><div class='about-con'>partial"),
    ("/news/", b"<html><body>challenge</body></html>"),
    ("/download/", document('<div class="download-list"></div>')),
    ("/unknown/", document("unknown")),
    (PRODUCT, document(CARD.replace("显卡尺寸", "未知字段"))),
])
def test_ambiguous_pages_fail_closed(path, raw):
    with pytest.raises(ValueError):
        parse_page(ORIGIN + path, raw)


def test_image_only_news_is_archived_but_no_text_is_inferred():
    body = """<div class="news-info"><div class="info-title"><div class="title">海报</div>
      <div class="tiem">2026-01-25</div></div><div class="info-con">
      <img alt="图片名称不是已核验正文" src="/static/upload/poster.png"></div></div>"""
    row, = parse("/news/Poster.html", body).records
    assert row.source_only
    assert row.asset_urls == (ORIGIN + "/static/upload/poster.png",)
    assert "图片名称" not in row.body


def test_shared_driver_entry_never_overwrites_other_rows_by_sku():
    left = driver("AH-ABC/AH-DEF", ["Win11 64"], "2026-09", "100MB", "新版本")
    right = driver("AH-DEF", ["Win11 64"], "2025-01", "80MB", "旧版本")
    duplicated = left.rsplit("</div>", 1)[0] + right.split('<div class="download-list">')[1]
    with pytest.raises(ValueError, match="相同的产品编号"):
        parse("/download/", duplicated)


def test_homepage_external_navigation_does_not_create_external_crawl_tasks():
    content = """
      <div class="header"><ul>
        <li><a href="/service/">服务支持</a><dl>
          <dd><a href="https://mp.weixin.qq.com/album">技术支持</a></dd>
          <dd><a href="https://chat.vastarmorai.com/">智能小瀚</a></dd>
        </dl></li>
        <li><a href="/media/">社群媒体</a><dl>
          <dd><a href="https://mp.weixin.qq.com/video">视频</a></dd>
        </dl></li>
      </ul></div>
      <div class="hoem-banner"><a href="/Alloy/product49.html">
        <img src="/static/upload/photo.jpg"></a></div>
      <div class="footer"><div class="haoma">400-000-0000</div>
        <div class="code_box"><div>
          <img src="/static/upload/code.png"><div class="txt">二维码</div>
        </div></div>
      </div>"""
    page = parse("/", content)
    assert not page.links
    support, social, channels = page.records
    assert "https://chat.vastarmorai.com/" in support.related_urls
    assert "https://mp.weixin.qq.com/video" in social.related_urls
    assert channels.facts["phone"] == "400-000-0000"
    assert page.assets == (ORIGIN + "/static/upload/photo.jpg", ORIGIN + "/static/upload/code.png")
    banner = '<a href="/Alloy/product49.html">\n        <img src="/static/upload/photo.jpg"></a>'
    repeated = parse("/", content.replace(banner, banner * 2)).records[-1]
    assert fingerprint(repeated) == fingerprint(channels)
    other = parse("/", content.replace(banner, banner + banner.replace("photo.jpg", "other.jpg"))).records[-1]
    assert len(other.facts["banners"]) == 2 and fingerprint(other) != fingerprint(channels)


def test_product_notice_and_unhandled_qualifiers_are_not_silently_discarded():
    section = CARD.replace('</ul></div>\n  <div class="Tab_onc_three">',
                           '</ul><div class="tishi">不保证任何配置与实物规格相同。<br>图片仅供参考。</div>'
                           '</div>\n  <div class="Tab_onc_three">')
    item, = parse(PRODUCT, section).records
    assert item.facts["disclaimer"] == "不保证任何配置与实物规格相同。 图片仅供参考。"
    assert "## 官网声明\n\n" + item.facts["disclaimer"] in item.body
    assert fingerprint(item) != fingerprint(parse(PRODUCT, CARD).records[0])
    for altered in (
        section.replace('<div class="tishi">', '<p>仅适用特定批次</p><div class="tishi">'),
        section.replace("750W以上</div>", "750W以上</div><em>仅限特定电源</em>"),
        section + "<div>只有白色版本适用</div>",
    ):
        with pytest.raises(ValueError, match="未覆盖"):
            parse(PRODUCT, altered)


@pytest.mark.parametrize("mutation", [
    ('href="/news_2/">2', 'href="/news_3/">3'),
    ('href="/news_2/">&gt;', 'href="/news/">&gt;'),
    ('href="/news_2/">&gt;', 'href="/news_3/">&gt;'),
    ('href="/news_2/">2', 'href="/wallpaper_2/">2'),
    ('href="/news_2/">2', 'href="/news/">1'),
    ('href="/news_2/">&gt;', 'href="javascript:;">&gt;'),
])
def test_incomplete_or_looped_pagination_cannot_confirm_removals(mutation):
    body = """<div class="news-list"><ul class="ul"><li><a href="/news/News1.html">
      <div class="tit">发布</div><div class="tiem">2021-08-11</div>
      </a></li></ul></div>""" + pagination("news")
    with pytest.raises(ValueError, match="分页"):
        parse("/news/", body.replace(*mutation))


def test_uncovered_text_or_swapped_entry_does_not_verify_a_different_page():
    article = """<div class="news-info"><div class="info-title"><div class="title">新闻</div>
      <div class="tiem">2026-01-25</div></div><div class="info-con">正文</div>
      <p>上述规则不适用于特定批次。</p></div>"""
    with pytest.raises(ValueError, match="未覆盖"):
        parse("/news/News1.html", article)
    with pytest.raises(ValueError, match="入口"):
        parse("/Manual/", """<div class="Quality-box"><div class="Quality-title">瀚铠显卡保修政策</div>
           <div class="Quality-con">显卡质保与保修送修条款</div></div>""")
    with pytest.raises(ValueError, match="入口"):
        parse("/about/", '<div class="about-title">品牌愿景</div><div class="about-con">愿景正文</div>')
