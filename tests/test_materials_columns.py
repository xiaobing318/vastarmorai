"""Public ezEIP columns are admitted by navigation or a verified parent, never arbitrary links."""

import pytest

from tests.fixtures.website_sources import OVERVIEW, document, driver, pagination, pairs, parse
from vastarmorai_service_manager.materials_sync.adapters import parse_column, parse_page, parse_single
from vastarmorai_service_manager.materials_sync.adapters.columns import eligible, eligible_single, section_for
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.verification import verify, visible


ROOT = ORIGIN + "/list_95/"
ITEM = ROOT + "event-1.html"
SOCIAL = "SocialMedia"


def _parse(body, title="活动公告", url=ROOT):
    raw = document(body)
    page = parse_column(url, raw, title, SOCIAL)
    verify(page.records[0], visible(raw))
    return page


def test_only_public_unclaimed_column_routes_are_eligible():
    for path in ("/campaign/", "/list_95/", "/list_95_2/", "/service/faq-1/", "/service/faq-1/show_3.html"):
        assert eligible(ORIGIN + path)
    for path in ("/", "/news/", "/news_2/", "/news/topic.html", "/Alloy/", "/SuperAlloy/item.html",
                 "/list_19/", "/list_20_2/", "/list_21/", "/list_22/", "/list_69/", "/download/",
                 "/whir_system.php?p=/Index/index", "/en/faq/", "/test/member/", "/admin-sso/",
                 "/test/preview_3/", "/drafts/private.html", "/list_95/?user=1", "/list_95/#id", "//faq/",
                 "/public//", "/public/../brand/", "/%61dmin/", "/service/faq.php", "/event.html"):
        assert not eligible(ORIGIN + path)
    assert not eligible("https://www.vastarmor.com.cn.example.org/campaign/")
    assert not eligible("http://www.vastarmor.com.cn/campaign/")


def test_menu_inherits_the_parent_section_and_filters_private_or_unrelated_navigation():
    page = parse("/brand/", """
      <header><ul>
        <li><a href="/club/">活动中心</a></li>
        <li><a href="/media/">社群媒体</a><dl><dd><a href="/list_95/">活动公告</a></dd></dl></li>
        <li><a href="/en/faq/">English</a><a href="/whir_system.php?p=/Index/index">管理</a></li>
      </ul></header>
      <div class="about-title">品牌愿景</div>
      <div class="about-con">品牌正文<a href="/other/">相关链接</a></div>
      <footer><a href="/list_95/">活动公告</a></footer>""")
    assert set(page.columns) == {(ORIGIN + "/club/", "活动中心", "AboutVASTARMOR"), (ROOT, "活动公告", SOCIAL)}
    assert all("whir" not in url and "/en/" not in url for url in page.references)


@pytest.mark.parametrize(("path", "category"), (
    ("/news/events/", SOCIAL), ("/download/guides/", "ServiceSupport"),
    ("/news/events/partners/", SOCIAL), ("/Alloy/tutorials/intro/", "Products"),
    ("/list_19/guides/", "ServiceSupport"), ("/wallpaper/contests/2026/", "ServiceSupport"),
))
def test_public_subdirectories_do_not_collide_with_the_specialised_parent(path, category):
    url, leaf = ORIGIN + path, ORIGIN + path + "entry.html"
    assert eligible(url) and eligible(leaf) and section_for(url) == category
    page = parse("/brand/", f"""
      <div class="header"><a href="{path}">专题公告</a></div>
      <div class="about-title">品牌愿景</div><div class="about-con">官网品牌正文</div>""")
    assert page.columns == ((url, "专题公告", category),)
    listing = parse_column(url, document("""
      <main><h1>专题公告</h1><ul><li><a href="entry.html">春季专题</a>
      <time>2026年3月1日</time></li></ul></main>"""), "专题公告", category)
    assert listing.columns == ((leaf, "专题公告", category),) and not listing.single_pages
    article = parse_column(leaf, document("""
      <article><h1>春季专题</h1><time>2026-03-01</time><p>活动报名已经开放。</p></article>"""),
                           "专题公告", category)
    entry, = listing.records[0].facts["entries"]
    row, = article.records
    assert row.path.startswith(category + "/Columns/") and row.title == entry["title"] == "春季专题"
    assert row.facts["published_date"] == entry["published_date"] == "2026-03-01"
    assert row.related_urls == (url,) and row.page_type == "site_article"
    with pytest.raises(ValueError, match="不属于当前目录"):
        parse_column(url, document("""<main><h1>专题公告</h1><ul><li>
          <a href="/unrelated/entry.html">春季专题</a></li></ul></main>"""), "专题公告", category)


@pytest.mark.parametrize("path", ("/events/launch.html", "/activity.html", "/news/events/launch.html"))
def test_only_explicit_named_navigation_can_propose_a_standalone_page(path):
    url = ORIGIN + path
    page = parse("/brand/", f"""
        <div class="header"><li><a href="/media/">社群媒体</a><dl>
          <dd><a href="{path}">春季活动</a></dd></dl></li></div>
        <div class="footer"><a href="/unknown.html"><img src="/static/banner.jpg"></a></div>
        <div class="about-title">品牌愿景</div><div class="about-con">
          <a href="/linked.html">站内交叉链接</a></div>""")
    assert {url, ORIGIN + "/unknown.html", ORIGIN + "/linked.html"} <= set(page.references)
    assert not page.columns and page.single_pages == ((url, "春季活动", SOCIAL),)
    raw = document("""<main><h1>春季活动</h1><time>2026年3月1日</time><p>报名已经开放。</p>
                    <img src="/static/upload/activity.png"></main>""")
    item, = parse_single(url, raw, "春季活动", SOCIAL).records
    verify(item, visible(raw))
    assert item.key == "site_column:" + path and item.page_type == "site_column"
    assert item.facts["pages"] == [url] and item.facts["column_kind"] == "page"
    assert item.facts["published_date"] == "2026-03-01" and item.title == "春季活动"
    assert item.facts["text"] == "报名已经开放。" and item.asset_urls == (ORIGIN + "/static/upload/activity.png",)
    for title in ("", "活动", "秋季活动"):
        with pytest.raises(ValueError, match="单页标题"):
            parse_single(url, raw, title, SOCIAL)
    with pytest.raises(ValueError):
        parse_single(url, raw.replace(b"2026", b"2026-13"), "春季活动", SOCIAL)
    with pytest.raises(ValueError):
        parse_single(url, document("""<main><h1>春季活动</h1><ul><li><a href="more.html">其他活动</a>
                     </li></ul></main>"""), "春季活动", SOCIAL)
    with pytest.raises(ValueError):
        parse_single(url, document("""<main><h1>春季活动</h1><a href="more.html">点击进入</a></main>"""),
                     "春季活动", SOCIAL)
    mixed = parse_single(url, document("""<main><h1>春季活动</h1><p>报名已经开放。</p>
        <ul><li><a href="more.html">其他活动</a></li></ul></main>"""), "春季活动", SOCIAL)
    assert not mixed.columns and not mixed.single_pages


def test_specialised_or_private_pages_cannot_be_recovered_through_single_page_navigation():
    paths = ("/news/expired.html", "/news_2/expired.html", "/SuperAlloy/model.html", "/vga/model.html",
             "/list_19/101.html", "/wallpaper/101.html", "/news/EN/events/", "/news/events/admin/hidden.html",
             "/download/guides/member/", "/private.html", "/en/special.html", "/activity.html?draft=1")
    raw = document("<main><h1>示例</h1><p>示例正文</p></main>")
    for path in paths:
        assert not eligible(ORIGIN + path) and not eligible_single(ORIGIN + path)
        with pytest.raises(ValueError):
            parse_single(ORIGIN + path, raw, "示例", SOCIAL)
    menu = "".join(f'<a href="{p}">示例</a>' for p in paths)
    page = _parse(f"""<header>{menu}</header><article><h1>春季活动</h1>
        <nav><a href="/not-a-column.html">返回</a></nav><p>活动已开放</p></article>""", url=ITEM)
    assert not page.columns and not page.single_pages


def test_product_and_driver_specialisations_do_not_claim_unrelated_sections():
    menu = '<a href="/list_95/">活动公告</a>'
    products = parse("/vga/", f"""
      <div class="header"><li><a href="/product/">产品</a><dl><dd><a href="/vga/">全部</a></dd>
        <dd><a href="/Alloy/">合金</a></dd><dd>{menu}</dd></dl></li></div>
      <div class="download-menu"><a href="/vga/" class="active">全部</a><a href="/Alloy/">合金</a>{menu}</div>
      <div class="pro-list"><div><a href="/Alloy/item.html"><div class="tit">合金</div>
        <dl>{pairs(OVERVIEW, "wz", "dt")}</dl></a></div></div>""")
    assert products.columns == ((ROOT, "活动公告", "Products"),)
    assert ROOT not in products.links and ORIGIN + "/Alloy/" in products.links
    drivers = parse("/download/", """
      <div class="download-menu"><a href="/download/" class="active">全部</a>
      <a href="/list_19/">超合金</a><a href="/tips/">常见问题</a></div>"""
                    + driver("AH-111", ["Win11"], "2026-01", "600MB", "26.1"))
    assert drivers.links == (ORIGIN + "/list_19/",)
    assert drivers.columns == ((ORIGIN + "/tips/", "常见问题", "ServiceSupport"),)


def test_listing_title_date_and_pagination_have_explicit_evidence():
    body = """<nav><a href="/list_95_2/">第二页</a></nav>
        <div class="Hd-tit">活动公告</div><div class="news-list"><ul><li>
        <a href="/list_95/event-1.html"><div class="tit">周年活动</div><div class="tiem">2026-10-05</div>
        <div class="introd">限时开放</div></a></li></ul></div>""" + pagination("list_95")
    with pytest.raises(ValueError):
        parse_page(ROOT, document(body))
    page = _parse(body, "")
    row, = page.records
    second = ORIGIN + "/list_95_2/"
    assert row.key == "site_column:/list_95/" and row.path.startswith("SocialMedia/Columns/")
    assert row.facts["pages"] == [ROOT, second] and row.facts["column_kind"] == "list"
    assert row.facts["entries"] == [{"url": ITEM, "title": "周年活动", "published_date": "2026-10-05",
                                     "excerpt": ["限时开放"]}]
    assert set(row.related_urls) == {second, ITEM} and f"[周年活动]({ITEM})" in row.body
    assert page.columns == ((second, "活动公告", SOCIAL), (ITEM, "活动公告", SOCIAL))
    for invalid in (body.replace("list_95_2", "list_95_3"), body.replace("95/event", "96/event"),
                    body.replace("2026-10", "2026-13")):
        with pytest.raises(ValueError):
            _parse(invalid)


def test_article_date_inside_a_card_does_not_change_its_title():
    page = _parse("""<main><h1>活动公告</h1><ul><li><a href="/list_95/event-1.html">周年活动
        <time>2026年10月5日</time><span class="summary">限时开放</span></a></li></ul></main>""")
    entry, = page.records[0].facts["entries"]
    assert entry["title"] == "周年活动" and entry["published_date"] == "2026-10-05"


def test_article_extracts_business_content_but_does_not_reinstate_related_articles():
    page = _parse("""
      <nav><a href="/list_95/">活动公告</a></nav>
      <div class="Hd-tit">活动公告</div><div class="news-info">
      <div class="info-title"><div class="title">周年活动</div><div class="tiem">2026-10-05</div></div>
      <div class="info-con"><p>报名于本周五结束。</p><img src="/static/upload/offer.jpg">
      <a href="/static/upload/form.xlsx">报名表</a>
      <a href="/list_95/expired.html">历史活动</a></div></div>""", url=ITEM)
    row, = page.records
    assert row.key == "site_article:/list_95/event-1.html" and row.title == "周年活动"
    assert row.facts["published_date"] == "2026-10-05" and row.facts["column"] == "活动公告"
    assert "栏目：活动公告" in row.body and "本周五" in row.facts["text"]
    assert ROOT in row.related_urls and not page.columns
    assert set(row.asset_urls) == {ORIGIN + "/static/upload/" + filename for filename in ("offer.jpg", "form.xlsx")}


def test_single_page_names_its_own_children_and_direct_details_only():
    page = _parse("""<main><h1>活动公告</h1><p>年度活动以本页公告为准。</p>
       <a href="/list_95/rules/">活动规则</a><a href="event-1.html">周年活动</a>
       <a href="/elsewhere/item.html">其他活动</a></main>""")
    row, = page.records
    assert row.facts["column_kind"] == "page" and "本页公告" in row.facts["text"]
    assert row.facts["entries"] == [{"url": ITEM, "title": "周年活动"}]
    assert page.columns == ((ROOT + "rules/", "活动规则", SOCIAL), (ITEM, "活动公告", SOCIAL))


@pytest.mark.parametrize("body", (
    "<main><h1>活动公告</h1><p>404 页面未找到</p></main>",
    "<main><h1>活动公告</h1><p>请完成验证</p><form></form></main>",
    "<main><h1>活动公告</h1><script>load()</script></main>",
    "<main><h1>活动公告</h1><p hidden>仅内部展示</p></main>",
    "<main><h1>活动公告</h1><p>正在加载</p></main>",
    "<main><h1>活动公告</h1><p>接待时间</p></main><p>限工作日</p>",
    "<main><h1>其他栏目</h1><p>接待时间</p></main>",
    "<main><h1>活动公告</h1><h1>其他栏目</h1><p>接待时间</p></main>",
    "<main><p>缺少实际栏目标题</p></main>",
    "<div class='column-list'><ul></ul></div>",
))
def test_unverified_templates_never_become_citable(body):
    with pytest.raises(ValueError):
        _parse(body)
