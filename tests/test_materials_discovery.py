"""Public site discovery uses only in-memory HTML and does not contact the website."""

from contextlib import asynccontextmanager
from types import SimpleNamespace

import anyio
import httpcore
import pytest

from tests.fixtures.website_sources import CARD, OVERVIEW, driver, pagination, pairs, parse
from vastarmorai_service_manager.materials_sync.adapters import Page
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.discovery import Discovery
from vastarmorai_service_manager.materials_sync.limits import CrawlLimits
from vastarmorai_service_manager.materials_sync.fetcher import BudgetExceeded, Fetcher, Response, target


def _drivers(slug="download", code="AH-111", version="26.5", pages=""):
    choices = "".join(f'<a href="/{name}/" class="{"active" if name == slug else ""}">{label}</a>'
                      for name, label in (("download", "全部"), ("list_19", "超合金")))
    menu = f'<div class="download-menu">{choices}</div>'
    return menu + driver(code, ["Win11 64"], "2026-05", "600MB", version) + pages


def _accept(crawl, records, slug, body, **kwargs):
    path = f"/{slug}/"
    page = crawl.observe(ORIGIN + path, parse(path, body), **kwargs)
    assert not records.keys() & {r.key for r in page.records}
    records.update({r.key: r for r in page.records})
    return page


@pytest.mark.parametrize("code,version", [("AH-111", "26.5"), ("AH-222", "26.5"), ("AH-111", "26.6"),
                                           ("AH-111/AH-222", "26.5")])
async def test_group_rows_are_merged_by_sku_and_compared_before_publication(code, version):
    crawl, records = Discovery(), {}
    root = _accept(crawl, records, "download", _drivers())
    assert root.links == (ORIGIN + "/list_19/",)
    page = _accept(crawl, records, "list_19", _drivers("list_19", code, version))
    assert page.records[-1].page_type == "driver_group"
    await crawl.finish(None, records)
    report = crawl.report()["drivers"]
    assert report["total"] == 1 and report["groups"][0]["entries"] == 1
    if code == "AH-222":
        assert report["groupOnly"] == ["driver_entry:AH-222"]
        assert report["totalOnly"] == ["driver_entry:AH-111"]
        assert records["driver_entry:AH-222"].source_url == ORIGIN + "/list_19/"
    if version != "26.5" or "/" in code:
        assert "driver_entry:AH-111" in crawl.driver_conflicts
        assert crawl.errors and not crawl.drivers_complete
    else:
        assert not crawl.errors and crawl.drivers_complete
    assert records["driver_entry:AH-111"].source_url == ORIGIN + "/download/"


async def test_driver_group_and_pagination_are_independent_of_total():
    crawl, records = Discovery(), {}
    _accept(crawl, records, "download", _drivers())
    page = _accept(crawl, records, "list_19", _drivers("list_19", pages=pagination("list_19")))
    assert page.links == (ORIGIN + "/list_19_2/",)
    await crawl.finish(None, records)
    assert crawl.errors and not crawl.drivers_complete
    with pytest.raises(ValueError, match="分组"):
        parse("/list_19/", _drivers())
    with pytest.raises(ValueError, match="分页"):
        parse("/list_19/", _drivers("list_19", pages=pagination("list_20")))


def test_only_product_menu_and_header_can_authorize_new_series_for_this_round():
    crawl, records = Discovery(), {}
    fetcher = SimpleNamespace(product_pages=set())
    leaf = "/New-Series/item1.html"
    body = f"""
    <div class="header"><li><a href="/product/">产品</a>
        <dd><a href="/vga/">全部</a></dd><dd><a href="/New-Series/">新系列</a></dd></li></div>
    <div class="download-menu"><a href="/vga/" class="active">全部</a><a href="/New-Series/">新系列</a></div>
    <div class="pro-list"><div><a href="{leaf}"><div class="tit">新系列</div>
    <dl>{pairs(OVERVIEW, 'wz', 'dt')}</dl></a></div></div>"""
    _accept(crawl, records, "vga", body, fetcher=fetcher)
    assert records.keys() == {"catalog:products", "catalog:graphics_cards"}
    assert fetcher.product_pages == {ORIGIN + "/New-Series/", ORIGIN + leaf}
    assert target(ORIGIN + leaf, asset=False, product_pages=fetcher.product_pages) == ORIGIN + leaf
    with pytest.raises(ValueError):
        target(ORIGIN + leaf, asset=False)
    with pytest.raises(ValueError):
        target(ORIGIN + "/New-Series/other.html", asset=False, product_pages=fetcher.product_pages)
    row, = parse(leaf, CARD).records
    assert row.facts["gallery_images"] == [ORIGIN + "/static/upload/" + name for name in ("a.jpg", "b.jpg")]
    assert set(row.facts["gallery_images"]) <= set(row.asset_urls)
    for invalid in (body.replace("New-Series", "login"), body.replace("New-Series", "Other", 1)):
        with pytest.raises(ValueError):
            parse("/vga/", invalid)


def _wallpaper(selected=False, size="1920*1080"):
    path = "/wallpaper/" + ("?ext_date=2024" if selected else "")
    return parse(path, f"""<div class="category_pull"><div class="item"><div class="name">日期</div>
    <div class="txt">{"2024" if selected else "全部"}</div>
    <a href="/wallpaper/">全部</a><a href="/wallpaper/?ext_date=2024">2024</a></div></div>
    <div class="wallpaper-list"><div class="item"><div class="tit">壁纸一</div>
    <ul><li data-img="/static/upload/w.jpg">{size}</li></ul></div></div>
    <div class="Pages"><a class="page-num page-num-current" href="{path}">1</a></div>""")


@pytest.mark.parametrize("size", ["1920*1080", "3840*2160"])
async def test_wallpaper_filter_can_only_corroborate_the_authoritative_list(size):
    crawl = Discovery()
    main = crawl.observe(ORIGIN + "/wallpaper/", _wallpaper())
    url, = main.links
    assert target(url, asset=False) == ORIGIN + "/wallpaper/?ext_date=2024"
    group = crawl.observe(url, _wallpaper(True, size))
    catalog, = group.records
    assert catalog.page_type == "wallpaper_filter_catalog" and catalog.facts["filter"] == ["日期", "2024"]
    await crawl.finish(None, {r.key: r for r in (*main.records, catalog)})
    assert ("wallpaper:壁纸一" in crawl.wallpaper_conflicts) == (size != "1920*1080")
    for invalid in (url + "&page=2", url + "1", url.replace("wallpaper", "download"),
                    url.replace("ext_date=2024", "ext_type=%2F")):
        with pytest.raises(ValueError):
            target(invalid, asset=False)


class _Site:
    limits = CrawlLimits()

    def __init__(self, contents):
        self.contents = contents
        self.calls = []

    async def get(self, url):
        self.calls.append(url)
        if url == ORIGIN + "/sitemap.xml":
            return Response(url, 200, {}, self.contents)
        if url == ORIGIN + "/list_26/":
            return Response(url, 404, {}, b"")
        if url == ORIGIN + "/list_27/":
            raise BudgetExceeded("预算耗尽")
        raise AssertionError(url)


async def test_sitemap_can_report_gaps_without_restoring_unlisted_details_or_fetching_unknown_routes():
    raw = f"""<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
        <url><loc>http://www.vastarmor.com.cn/list_26/</loc></url>
        <url><loc>{ORIGIN}/new/</loc></url><url><loc>{ORIGIN}/news/old.html</loc></url>
        <url><loc>https://other.example.com/new/</loc></url></urlset>""".encode()
    crawl, site = Discovery(), _Site(raw)
    crawl.observe(ORIGIN + "/", Page((), references=(ORIGIN + "/product/", ORIGIN + "/brand-new/")))
    await crawl.finish(site, {})
    assert site.calls == [ORIGIN + "/sitemap.xml", ORIGIN + "/list_26/"]
    report = crawl.report()
    assert report["sitemap"]["numericMissing"] == 1
    assert report["unlisted"] == [ORIGIN + "/news/old.html"]
    assert report["unsupported"] == [ORIGIN + "/brand-new/", ORIGIN + "/new/"]
    assert crawl.errors and ORIGIN + "/news/old.html" not in crawl.urls
    with pytest.raises(BudgetExceeded):
        await crawl.finish(_Site(raw.replace(b"list_26", b"list_27")), {})


async def test_sitemap_rejects_dtd_and_invalid_xml():
    for raw in (b'<!DOCTYPE urlset><urlset/>', b'<broken>'):
        crawl = Discovery()
        crawl.observe(ORIGIN + "/", Page((), references=(ORIGIN + "/product/",)))
        await crawl.finish(_Site(raw), {})
        assert crawl.errors and crawl.report()["sitemap"]["status"] == "unavailable"


async def test_numeric_alias_error_bodies_use_shared_budget_without_becoming_evidence(monkeypatch):
    @asynccontextmanager
    async def missing(*args, **kwargs):
        yield httpcore.Response(404, content=b"missing")

    async with Fetcher(lambda: False) as fetcher:
        monkeypatch.setattr(fetcher.pool, "stream", missing)
        response = await fetcher.get(ORIGIN + "/list_19/28.html")
        assert response.body == b"" and response.status == 404
        assert fetcher.requests == 1 and fetcher.bytes == len(b"missing")


def test_empty_store_link_does_not_suppress_other_rows():
    body = """<div class="SalesNetwork">
      <div class="Hankai_list"><div><div class="bit">商城</div>
        <a href="">缺链接</a><a href="https://example.org/shop">正常店</a>
      </div></div><div class="HankaiDealer_list"><table>
        <tr><th>负责区域</th><th>负责城市</th><th>负责人</th><th>联系电话</th></tr>
        <tr><td>华东</td><td>上海</td><td>甲</td><td>000</td></tr>
      </table></div></div>"""
    _, stores, dealers = parse("/network/", body).records
    assert stores.related_urls == ("https://example.org/shop",)
    assert stores.facts["conflicts"] and "缺链接" in stores.body
    assert dealers.facts["contacts"] == [["华东", "上海", "甲", "000"]]


@pytest.mark.parametrize("delay_first", [True, False])
async def test_sitemap_cache_follows_discovery_order_with_bounded_buffer(delay_first):
    urls = [ORIGIN + f"/list_{i}/" for i in range(50, 53)]
    xml = "<urlset>" + "".join(f"<url><loc>{u}</loc></url>" for u in urls) + "</urlset>"
    second = anyio.Event()
    visits = []

    async def get(url):
        if url.endswith("sitemap.xml"):
            return Response(url, 200, {}, xml.encode())
        visits.append(url)
        if url == urls[0] and delay_first:
            await second.wait()
            assert visits == urls[:2]
        if url == urls[1]:
            second.set()
        size = 5 if url == urls[0] else 4
        return Response(url, 200, {}, b"x" * (size * 1024**2))

    crawl = Discovery()
    crawl.observe(ORIGIN + "/", Page((), references=(ORIGIN + "/product/",)))
    with anyio.fail_after(3):
        await crawl.finish(SimpleNamespace(limits=CrawlLimits(max_in_flight=2), get=get), {})
    assert visits == urls and list(crawl.map_responses) == urls[:1]
    assert crawl.report()["sitemap"]["numericLive"] == urls
