"""Replay public ezEIP navigation through the fetcher, publisher and managed MCP reader."""

from concurrent.futures import CancelledError
from hashlib import sha256

import pytest

from tests.portable_materials import localize
from tests.fixtures.website_engine import BRAND, KEY, PICTURE, brand, site, update
from vastarmorai_mcp_materials.config import MaterialSettings
from vastarmorai_mcp_materials.database_index import DatabaseIndex, build_snapshot
from vastarmorai_service_manager.materials_sync import adapters
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.fetcher import BudgetExceeded, Fetcher


HOME = ORIGIN + "/"
PARENT = ORIGIN + "/insights/"
CHILD = ORIGIN + "/list_95/"
SECOND = ORIGIN + "/list_95_2/"
SPRING = CHILD + "page-1.html"
SUMMER = CHILD + "page-2.html"
ABOUT = "AboutVASTARMOR"
_FETCH = Fetcher.get


def _html(body):
    return f"<html><body>{body}</body></html>".encode()


def _home(*, published=True, extra="", service=""):
    column = '<li><a href="/insights/">活动</a></li>' if published else ""
    return _html(f"""
        <div class="header"><ul>
          <li><a href="/service/">服务支持</a><dl><dd><a href="/brand/">品牌愿景</a></dd>{service}</dl></li>
          <li><a href="/media/">社群媒体</a><dl><dd><a href="/brand/">品牌愿景</a></dd></dl></li>
          {column}{extra}
        </ul></div>
        <div class="hoem-banner"><a href="/brand/"><img src="{PICTURE}"></a></div>
        <div class="footer"><div class="haoma">400-000-0000</div>
          <div class="code_box"><div><img src="{PICTURE}"><div class="txt">二维码</div></div></div>
        </div>""")


def _listing(*articles, page=None):
    cards = "".join(f'<li><a href="{url}">{title}</a><time>2026-12-22</time></li>'
                    for url, title in ((SPRING, "春季沙龙"), (SUMMER, "夏季沙龙")) if url in articles)
    pagination = ""
    if page:
        links = "".join(f'<a class="page-num{" page-num-current" if n == page else ""}" href="{url}">{n}</a>'
                        for n, url in enumerate((CHILD, SECOND), 1))
        pagination = f'<div class="Pages">{links}</div>'
    return _html(f"<main><h1>线下沙龙</h1><ul>{cards}</ul></main>{pagination}")


def _article(title, location):
    return _html(f"<article><h1>{title}</h1><time>2026-12-22</time><p>活动地点为{location}。</p></article>")


def _sitemap(*urls):
    entries = "".join(f"<url><loc>{url}</loc></url>" for url in urls)
    return f"<urlset>{entries}</urlset>".encode()


@pytest.fixture
def columns(site, monkeypatch):
    repo, pages = site
    monkeypatch.setattr(adapters, "SEEDS", (HOME, BRAND))
    # Replay at the transport boundary so the real per-round URL policy is still exercised.
    replay = Fetcher.get
    requested = []

    async def request(self, url, headers, limit, **kwargs):
        requested.append(url)
        assert url in pages, f"目录外请求 {url}"
        return await replay(self, url)

    monkeypatch.setattr(Fetcher, "_request", request)
    monkeypatch.setattr(Fetcher, "get", _FETCH)
    pages.update({
        HOME: _home(published=False), ORIGIN + "/sitemap.xml": 404,
        PARENT: _html('<main><h1>活动</h1><ul><li><a href="/list_95/">线下沙龙</a></li></ul></main>'),
        CHILD: _listing(SPRING, SUMMER),
        SPRING: _article("春季沙龙", "星河展馆"), SUMMER: _article("夏季沙龙", "海滨展馆"),
    })
    assert update(repo)["complete"]
    assert not {PARENT, CHILD, SPRING, SUMMER}.intersection(requested)
    requested.clear()
    pages[HOME] = _home()
    return repo, pages, requested


def _columns(report):
    entries = report["discovery"]["columns"]
    assert len({item["url"] for item in entries}) == len(entries)
    return {item["url"]: item for item in entries}


def _path(repo, url):
    path, = (path for path, source in repo.sources().items() if source["url"] == url)
    return path


def _reader(repo):
    return DatabaseIndex(MaterialSettings(repo.path.parent, 8, 10, 4096, 16000, database=repo.path))


def _content(reader, query="春季沙龙"):
    return "".join(item["content"] for item in reader.search(ABOUT, query)["results"])


def test_new_public_parent_child_pagination_and_article_updates(columns):
    repo, pages, requested = columns
    pages[CHILD] = _listing(SPRING, page=1)
    pages[SECOND] = _listing(SUMMER, page=2)
    before = repo.snapshot()
    preview = update(repo, check=True)
    assert preview["complete"] and preview["candidate"] is None
    assert repo.snapshot() == before and not repo.has_blob(sha256(pages[SPRING]).hexdigest())
    requested.clear()
    result = update(repo)
    assert result["complete"] and result["candidate"]
    assert all(requested.count(url) == 1 for url in (PARENT, CHILD, SECOND, SPRING, SUMMER))
    summary = _columns(result)
    for url, title in ((PARENT, "活动"), (CHILD, "线下沙龙")):
        assert summary[url]["title"] == title and summary[url]["category"] == ABOUT
        assert summary[url]["status"] == "parsed"
    assert summary[CHILD]["pages"] == 2 and summary[CHILD]["articles"] == 2
    sources = repo.sources()
    assert sources[_path(repo, PARENT)]["identityKey"] == "site_column:/insights/"
    path = _path(repo, SPRING)
    identity = repo.identities()[path]
    assert sources[path]["identityKey"] == "site_article:/list_95/page-1.html"
    assert "海滨展馆" in repo.snapshot().documents[_path(repo, SUMMER)]
    reader = _reader(repo)
    assert "星河展馆" in _content(reader)
    assert update(repo)["candidate"] is None
    pages[SPRING] = _article("春季沙龙", "新城展馆")
    assert update(repo)["candidate"]
    assert _path(repo, SPRING) == path and repo.identities()[path] == identity
    assert "新城展馆" in _content(reader) and "星河展馆" not in _content(reader)
    assert path in repo.snapshot(result["candidate"]).restrictions


def test_new_page_under_existing_section_uses_its_category(columns):
    repo, pages, _ = columns
    url = ORIGIN + "/maintenance/"
    pages[HOME] = _home(published=False, service='<dd><a href="/maintenance/">维护公告</a></dd>')
    pages[url] = _html("<main><h1>维护公告</h1><p>在线咨询将在周五恢复服务。</p></main>")
    result = update(repo)
    assert result["complete"] and _columns(result)[url]["category"] == "ServiceSupport"
    path = _path(repo, url)
    assert repo.sources()[path]["identityKey"] == "site_column:/maintenance/"
    reader = _reader(repo)
    hits = reader.search("ServiceSupport", "维护公告")["results"]
    assert any(item["sourceUrl"] == url and "周五恢复服务" in item["content"] for item in hits)
    pages[url] = _html("<main><h1>维护公告</h1><p>在线咨询将在周六恢复服务。</p></main>")
    assert update(repo)["candidate"] and _path(repo, url) == path
    hits = reader.search("ServiceSupport", "维护公告")["results"]
    assert any("周六恢复服务" in item["content"] for item in hits)
    assert not any("周五恢复服务" in item["content"] for item in hits)


@pytest.mark.parametrize("status", (404, 410))
def test_detached_article_cannot_reappear_from_a_live_url_or_an_old_version(columns, status):
    repo, pages, _ = columns
    old = update(repo, max_versions=10)["candidate"]
    path = _path(repo, SPRING)
    reader = _reader(repo)
    assert "星河展馆" in _content(reader)
    pages[CHILD] = _listing(SUMMER)
    pages[SPRING] = _article("春季沙龙", "已撤稿展馆")
    before = repo.snapshot()
    assert update(repo, check=True)["pendingReviewCount"] == 1
    assert repo.snapshot() == before and not repo.missing()
    result = update(repo, max_versions=10)
    assert result["complete"] and result["pendingReviewCount"] == 1
    assert path in repo.snapshot().restrictions and not repo.missing()
    assert not repo.has_blob(sha256(pages[SPRING]).hexdigest())
    assert "星河展馆" not in _content(reader) and "已撤稿展馆" not in _content(reader)
    pages[SPRING] = status
    assert update(repo, max_versions=10)["complete"] and repo.missing() == {path: 1}
    assert update(repo, check=True)["complete"] and repo.missing() == {path: 1}
    assert update(repo, max_versions=10)["complete"] and path not in repo.snapshot().documents
    assert path in build_snapshot(repo.snapshot(old)).restricted_paths
    pages[CHILD] = _listing(SPRING, SUMMER)
    pages[SPRING] = _article("春季沙龙", "重新开放展馆")
    assert update(repo, max_versions=10)["candidate"]
    assert _path(repo, SPRING) == path and "重新开放展馆" in _content(reader)
    assert repo.rollback(old) == old and "星河展馆" not in _content(reader)


def test_incomplete_column_does_not_remove_or_restore_an_article(columns):
    repo, pages, _ = columns
    update(repo)
    path = _path(repo, SPRING)
    pages[CHILD] = _listing(SUMMER, page=1)
    pages[SECOND] = ValueError("分页暂不可用")
    pages[SPRING] = 404
    pages[BRAND] = brand("独立栏目正常更新")
    result = update(repo)
    assert not result["complete"] and _columns(result)[CHILD]["status"] == "incomplete"
    assert not repo.missing() and path in repo.snapshot().documents
    assert "独立栏目正常更新" in repo.snapshot().documents[KEY]
    pages[CHILD] = _listing(SUMMER)
    assert update(repo)["complete"] and repo.missing() == {path: 1}
    pages[CHILD] = _listing(SPRING, page=1)
    pages[SPRING] = _article("春季沙龙", "尚未确认展馆")
    assert not update(repo)["complete"]
    assert repo.missing() == {path: 1} and path in repo.snapshot().restrictions
    assert "尚未确认展馆" not in _content(_reader(repo))
    pages[SECOND] = _listing(SUMMER, page=2)
    assert update(repo)["complete"] and not repo.missing()
    assert path not in repo.snapshot().restrictions and "尚未确认展馆" in _content(_reader(repo))


@pytest.mark.parametrize("gap", ("other_column", "brand"))
def test_independent_gap_does_not_keep_unlisted_article_citable(columns, gap):
    repo, pages, _ = columns
    update(repo)
    path = _path(repo, SPRING)
    pages[CHILD] = _listing(SUMMER)
    if gap == "other_column":
        pages[HOME] = _home(extra='<li><a href="/community/">社区</a></li>')
        pages[ORIGIN + "/community/"] = _html("<div>暂时无法解析该栏目</div>")
    else:
        pages[BRAND] = ValueError("其他栏目访问超时")
    result = update(repo)
    assert not result["complete"] and _columns(result)[CHILD]["status"] == "parsed"
    assert path in repo.snapshot().restrictions and not repo.missing()
    assert "星河展馆" not in _content(_reader(repo))


def test_stale_sitemap_and_live_details_do_not_replace_removed_navigation(columns):
    repo, pages, _ = columns
    update(repo)
    paths = {_path(repo, url) for url in (PARENT, CHILD, SPRING, SUMMER)}
    pages[HOME] = _home(published=False)
    pages[ORIGIN + "/sitemap.xml"] = _sitemap(HOME, PARENT, CHILD, SPRING, SUMMER)
    update(repo)
    assert paths <= repo.snapshot().restrictions.keys()
    assert not repo.missing() and "星河展馆" not in _content(_reader(repo))


def test_sitemap_only_column_requires_a_real_public_body_and_maintains_its_articles(columns):
    repo, pages, requested = columns
    pages[HOME] = _home(published=False)
    info = ORIGIN + "/community/"
    pages[info] = _html("<main><h1>社区公告</h1><p>本月开设交流活动。</p></main>")
    pages[ORIGIN + "/sitemap.xml"] = _sitemap(HOME, PARENT, info, ORIGIN + "/en/events/", "https://example.org/news/")
    result = update(repo)
    assert result["complete"] and result["candidate"]
    summary = _columns(result)
    assert summary[info]["title"] == "社区公告" and summary[info]["status"] == "parsed"
    assert "本月开设交流活动" in repo.snapshot().documents[_path(repo, info)]
    assert summary[PARENT]["title"] == "活动" and summary[CHILD]["articles"] == 2
    assert not any("/en/" in url or "example.org" in url for url in requested)
    assert "星河展馆" in _content(_reader(repo))
    assert update(repo)["candidate"] is None
    pages[SPRING] = _article("春季沙龙", "星月展馆")
    assert update(repo)["candidate"] and "星月展馆" in _content(_reader(repo))
    pages[CHILD] = _listing(SUMMER)
    pages[ORIGIN + "/sitemap.xml"] = _sitemap(HOME, PARENT, info, SPRING)
    update(repo)
    assert "星月展馆" not in _content(_reader(repo))


def test_listing_title_disagreement_does_not_publish_conflicting_details(columns):
    repo, pages, _ = columns
    old = update(repo)["candidate"]
    path = _path(repo, SPRING)
    pages[SPRING] = _article("冬季沙龙", "不一致展馆")
    result = update(repo)
    assert not result["complete"] and _columns(result)[CHILD]["status"] == "incomplete"
    assert path in repo.snapshot(old).restrictions and not repo.missing()
    assert path in build_snapshot(repo.snapshot()).restricted_paths
    assert not any("不一致展馆" in doc.body for doc in build_snapshot(repo.snapshot()).documents)


def test_unknown_column_layout_is_reported_without_following_unpublished_links(columns):
    repo, pages, requested = columns
    pages[HOME] = _home(extra='''
        <li><a href="/whir_system.php?p=/Index/index">管理</a></li>
        <li><a href="/en/insights/">English</a></li>
        <li><a href="https://example.org/insights/">外部活动</a></li>''')
    pages[PARENT] = _html('<div class="unknown">尚未适配的栏目模板</div>')
    result = update(repo)
    assert not result["complete"]
    assert _columns(result)[PARENT]["status"] == "unsupported"
    assert set(requested) <= {HOME, PICTURE, BRAND, PARENT, ORIGIN + "/sitemap.xml"}
    assert not any("尚未适配的栏目模板" in raw for raw in repo.snapshot().documents.values())


def test_column_moves_to_service_and_keeps_its_identity_and_normalized_dates(columns):
    repo, pages, _ = columns
    result = update(repo)
    path = _path(repo, SPRING)
    identity = repo.identities()[path]
    pages[HOME] = _home(published=False, service='<dd><a href="/insights/">活动</a></dd>')
    pages[SPRING] = pages[SPRING].replace(b"2026-12-22", "2026年12月22日".encode())
    moved = update(repo)
    assert moved["complete"] and _columns(moved)[CHILD]["category"] == "ServiceSupport"
    assert _path(repo, SPRING) == path and repo.identities()[path] == identity
    assert path in repo.snapshot(result["candidate"]).restrictions
    assert repo.sources()[path]["facts"]["published_date"] == "2026-12-22"
    reader = _reader(repo)
    assert "星河展馆" not in _content(reader)
    assert any("星河展馆" in item["content"] for item in reader.search("ServiceSupport", "春季沙龙")["results"])
    assert update(repo)["candidate"] is None


@pytest.mark.parametrize("old,new", (("春季沙龙", "春日沙龙"), ("2026-12-22", "2026-12-23")))
@pytest.mark.parametrize("failure", (ValueError, CancelledError, BudgetExceeded))
def test_column_correction_restricts_old_evidence_before_reading_detail(columns, old, new, failure):
    repo, pages, _ = columns
    first = update(repo)["candidate"]
    pages[BRAND] = brand("独立版本")
    latest = update(repo)["candidate"]
    path = _path(repo, SPRING)
    reader = _reader(repo)
    assert "星河展馆" in _content(reader)
    pages[CHILD] = pages[CHILD].replace(old.encode(), new.encode(), 1)
    pages[SPRING] = failure("详情未完成")
    if failure is CancelledError:
        with pytest.raises(CancelledError):
            update(repo)
        assert repo.head().active == latest
    else:
        before = repo.snapshot()
        assert not update(repo, check=True)["complete"] and repo.snapshot() == before
        assert not update(repo, max_versions=10)["complete"]
    assert not repo.missing()
    assert all(path in repo.snapshot(version).restrictions for version in (first, latest, None))
    assert "星河展馆" not in _content(reader)
    assert "海滨展馆" in _content(reader, "夏季沙龙")
    title = "春季沙龙".replace(old, new)
    pages[SPRING] = _article(title, "复核展馆").replace(old.encode(), new.encode())
    result = update(repo, max_versions=10)
    assert result["complete"] and path not in repo.snapshot().restrictions
    assert "复核展馆" in _content(reader, title)
    assert repo.rollback(first) == first and "星河展馆" not in _content(reader)


def test_optional_listing_date_is_not_a_correction_during_an_outage(columns):
    repo, pages, _ = columns
    update(repo)
    path = _path(repo, SPRING)
    pages[CHILD] = pages[CHILD].replace(b"<time>2026-12-22</time>", b"", 1)
    pages[SPRING] = ValueError("详情暂不可访问")
    assert not update(repo)["complete"]
    assert path not in repo.snapshot().restrictions and "星河展馆" in _content(_reader(repo))


def test_cancelled_correction_protects_article_present_only_in_history(columns):
    repo, pages, _ = columns
    baseline = repo.head().active
    old = update(repo)["candidate"]
    path = _path(repo, SPRING)
    assert repo.rollback(baseline) == baseline and path not in repo.snapshot().documents
    pages[CHILD] = pages[CHILD].replace(b"2026-12-22", b"2026-12-23", 1)
    pages[SPRING] = CancelledError()
    with pytest.raises(CancelledError):
        update(repo)
    assert repo.rollback(old) == old and path in repo.snapshot().restrictions
    assert "星河展馆" not in _content(_reader(repo))


def test_first_crawl_title_disagreement_is_blocked_even_when_sitemap_exhausts_budget(columns):
    repo, pages, _ = columns
    pages[SPRING] = _article("冬季沙龙", "冲突展馆")
    pages[ORIGIN + "/sitemap.xml"] = BudgetExceeded("站点地图预算用完")
    result = update(repo)
    assert not result["complete"] and _columns(result)[CHILD]["status"] == "incomplete"
    reader = _reader(repo)
    assert "冲突展馆" not in _content(reader, "冬季沙龙")
    assert not any(doc.source_url in {CHILD, SPRING} and doc.body
                   for doc in build_snapshot(repo.snapshot()).documents)


def test_column_pagination_budget_does_not_publish_the_partial_listing(columns):
    repo, pages, _ = columns
    pages[CHILD] = _listing(SPRING, page=1)
    pages[SECOND] = BudgetExceeded("分页预算用完")
    result = update(repo)
    assert not result["complete"] and _columns(result)[CHILD]["status"] == "incomplete"
    assert not repo.missing()
    assert not any(doc.source_url == CHILD and doc.body for doc in build_snapshot(repo.snapshot()).documents)
    pages[SECOND] = _listing(SUMMER, page=2)
    assert update(repo)["complete"] and "星河展馆" in _content(_reader(repo))


@pytest.mark.parametrize("failure", (BudgetExceeded, CancelledError))
def test_interrupted_sitemap_cannot_delist_its_previously_verified_column(columns, failure):
    repo, pages, _ = columns
    pages[HOME] = _home(published=False)
    pages[ORIGIN + "/sitemap.xml"] = _sitemap(PARENT)
    assert update(repo)["complete"]
    paths = {_path(repo, url) for url in (PARENT, CHILD, SPRING, SUMMER)}
    pages[ORIGIN + "/sitemap.xml"] = failure("站点地图中断")
    if failure is CancelledError:
        with pytest.raises(CancelledError):
            update(repo)
    else:
        assert not update(repo)["complete"]
    view = repo.snapshot()
    assert not repo.missing() and paths <= view.documents.keys()
    assert paths.isdisjoint(view.restrictions) and "星河展馆" in _content(_reader(repo))


@pytest.mark.parametrize("other_entry", (True, False))
def test_parent_removal_checks_remaining_child_routes_despite_unrelated_failure(columns, other_entry):
    repo, pages, _ = columns
    if other_entry:
        pages[HOME] = _home(extra='<li><a href="/list_95/">线下沙龙</a></li>')
    assert update(repo)["complete"]
    paths = {_path(repo, url) for url in (CHILD, SPRING, SUMMER)}
    pages[PARENT] = _html('<main><h1>活动</h1><ul><li><a href="/events/">线上交流</a></li></ul></main>')
    pages[ORIGIN + "/events/"] = _html("<main><h1>线上交流</h1><p>活动地点已改为线上。</p></main>")
    pages[BRAND] = ValueError("品牌页面暂不可用")
    result = update(repo)
    assert not result["complete"] and _columns(result)[PARENT]["status"] == "parsed"
    assert not repo.missing()
    if other_entry:
        assert paths.isdisjoint(repo.snapshot().restrictions)
        assert "星河展馆" in _content(_reader(repo))
    else:
        assert paths <= repo.snapshot().restrictions.keys()
        assert "星河展馆" not in _content(_reader(repo))


@pytest.mark.parametrize("slug", ("/activity.html", "/events/launch.html", "/brand/notice.html"))
def test_named_static_page_has_an_independent_discovery_and_removal_cycle(columns, slug):
    repo, pages, requested = columns
    url = ORIGIN + slug
    pages[HOME] = _home(published=False)
    pages[BRAND] = pages[BRAND].replace(
        b"<html>", f'<html><div class="header"><a href="{slug}">活动说明</a></div>'.encode())
    pages[url] = _html("<main><h1>活动说明</h1><p>参观地点在北展馆。</p></main>")
    first = update(repo)
    assert first["complete"] and requested.count(url) == 1
    assert _columns(first)[url] == {"url": url, "title": "活动说明", "category": ABOUT,
                                    "pages": 1, "articles": 0, "status": "parsed"}
    path = _path(repo, url)
    assert "北展馆" in _content(_reader(repo), "活动说明")
    pages[BRAND] = brand("本次官网导航不再列出活动入口")
    update(repo)
    assert path in repo.snapshot().restrictions and "北展馆" not in _content(_reader(repo), "活动说明")
    pages[url] = 404
    update(repo)
    assert repo.missing() == {path: 1}
    update(repo)
    assert path not in repo.snapshot().documents


def test_new_public_parent_does_not_displace_a_previously_standalone_page(columns):
    repo, pages, _ = columns
    url = ORIGIN + "/events/launch.html"
    menu = '<li><a href="/events/launch.html">活动说明</a></li>'
    pages[HOME] = _home(published=False, extra=menu)
    pages[url] = _html("<main><h1>活动说明</h1><p>参观地点在北展馆。</p></main>")
    assert update(repo)["complete"]
    path = _path(repo, url)
    pages[HOME] = _home(published=False, extra=menu + '<li><a href="/events/">活动</a></li>')
    pages[ORIGIN + "/events/"] = _html("<main><h1>活动</h1><p>年度活动已经开放。</p></main>")
    assert update(repo)["complete"]
    assert path == _path(repo, url) and path not in repo.snapshot().restrictions
    assert "北展馆" in _content(_reader(repo), "活动说明")


def test_map_only_standalone_requires_current_map_and_body(columns):
    repo, pages, _ = columns
    url = ORIGIN + "/activity.html"
    pages[HOME] = _home(published=False)
    pages[ORIGIN + "/sitemap.xml"] = _sitemap(HOME, url)
    pages[url] = _html("<main><h1>活动说明</h1><p>参观地点在北展馆。</p></main>")
    for _ in range(2):
        first = update(repo)
        assert first["complete"] and _columns(first)[url]["title"] == "活动说明"
    path = _path(repo, url)
    assert "北展馆" in _content(_reader(repo), "活动说明")
    pages[ORIGIN + "/sitemap.xml"] = _sitemap(HOME, BRAND)
    update(repo)
    assert path in repo.snapshot().restrictions


def test_local_menu_can_name_a_map_page_without_false_conflict(columns):
    repo, pages, _ = columns
    url = ORIGIN + "/activity.html"
    pages[HOME] = _home(published=False)
    pages[ORIGIN + "/sitemap.xml"] = _sitemap(HOME, PARENT, url)
    pages[PARENT] = _html('<nav><a href="/activity.html">活动说明</a></nav>'
                          '<main><h1>活动</h1><p>本季开放。</p></main>')
    pages[url] = _html("<main><h1>活动说明</h1><p>参观地点在北展馆。</p></main>")
    first = update(repo)
    assert first["complete"] and _columns(first)[url]["title"] == "活动说明"
    assert not repo.sources()[_path(repo, url)]["facts"]["sitemap_only"]


@pytest.mark.parametrize("parent, child", [("/aa.html", "/zz.html"), ("/zz.html", "/aa.html")])
@pytest.mark.parametrize("conflict", (False, True))
@pytest.mark.parametrize("named", (False, True))
def test_simultaneous_map_singles_use_real_menu_in_either_order(columns, parent, child, conflict, named):
    repo, pages, requested = columns
    parent, child = ORIGIN + parent, ORIGIN + child
    pages[HOME] = _home(published=False, extra=f'<li><a href="{parent}">参观说明</a></li>' if named else "")
    pages[ORIGIN + "/sitemap.xml"] = _sitemap(HOME, parent, child)
    pages[parent] = _html(f'<nav><a href="{child}">春季活动</a></nav>'
                          '<main><h1>参观说明</h1><p>本季安排已发布。</p></main>')
    title = "冬季活动" if conflict else "春季活动"
    pages[child] = _html(f"<main><h1>{title}</h1><p>参观地点在北展馆。</p></main>")
    first = update(repo)
    assert requested.count(child) == requested.count(parent) == 1
    if conflict:
        assert not first["complete"] and _columns(first)[child]["status"] != "parsed"
        assert "北展馆" not in _content(_reader(repo), title)
        return
    assert first["complete"]
    path = _path(repo, child)
    assert not repo.sources()[path]["facts"]["sitemap_only"]
    pages[parent] = _html("<main><h1>参观说明</h1><p>本季安排已结束。</p></main>")
    update(repo)
    assert path in repo.snapshot().restrictions


@pytest.mark.parametrize("size", (2, 3))
@pytest.mark.parametrize("suffix", (".html", "/"))
def test_map_peer_ring_keeps_independent_evidence_and_verifies_changes(columns, size, suffix):
    repo, pages, requested = columns
    urls = [ORIGIN + "/" + name + suffix for name in ("aa", "bb", "cc")[:size]]
    pages[HOME] = _home(published=False)
    pages[ORIGIN + "/sitemap.xml"] = _sitemap(HOME, *urls)
    for i, url in enumerate(urls):
        next_page = (i + 1) % size
        pages[url] = _html(f'<nav><a href="{urls[next_page]}">展区{next_page}</a></nav>'
                           f'<main><h1>展区{i}</h1><p>参观地点在北展馆第{i}层。</p></main>')
    result = update(repo)
    assert result["complete"] and set(_columns(result)) == set(urls)
    assert all(requested.count(url) == 1 for url in urls)
    path = _path(repo, urls[0])
    assert "北展馆" in repo.snapshot().documents[path]
    pages[urls[0]] = pages[urls[0]].replace("北展馆".encode(), "南展馆".encode())
    assert update(repo)["complete"] and "南展馆" in repo.snapshot().documents[path]
    pages[urls[-1]] = pages[urls[-1]].replace("展区0".encode(), "其他展区".encode())
    assert not update(repo)["complete"]
    assert path in repo.snapshot().restrictions
    pages[urls[-1]] = _html(f"<main><h1>展区{size - 1}</h1><p>展区调整。</p></main>")
    assert update(repo)["complete"] and path not in repo.snapshot().restrictions


@pytest.mark.parametrize("parent", ("/service/events/", "/service/activities/"))
def test_mapped_child_inherits_section_and_needs_a_live_parent(columns, parent):
    repo, pages, requested = columns
    parent = ORIGIN + parent
    pages[HOME] = _home(published=False)
    pages[ORIGIN + "/sitemap.xml"] = _sitemap(HOME, parent, CHILD)
    pages[parent] = _html('<main><h1>线下活动</h1><nav><a href="/list_95/">线下沙龙</a>'
                          '<a href="notice.html">活动须知</a></nav><p>本季安排已发布。</p></main>')
    notice = parent + "notice.html"
    pages[notice] = _html("<main><h1>活动须知</h1><p>参观地点在北展馆。</p></main>")
    first = update(repo)
    assert first["complete"] and requested.count(CHILD) == requested.count(notice) == 1
    assert _columns(first)[CHILD]["category"] == _columns(first)[notice]["category"] == "ServiceSupport"
    paths = {_path(repo, url) for url in (CHILD, SPRING, SUMMER, notice)}
    assert all(path.startswith("ServiceSupport/") for path in paths)
    pages[parent] = _html("<main><h1>线下活动</h1><p>本季安排已结束。</p></main>")
    update(repo)
    assert paths <= repo.snapshot().restrictions.keys()


def test_interrupted_map_does_not_withdraw_published_single_in_local_menu(columns):
    repo, pages, _ = columns
    url = ORIGIN + "/activity.html"
    pages[PARENT] = _html('<nav><a href="/activity.html">活动说明</a></nav>'
                          '<main><h1>活动</h1><p>本季开放。</p></main>')
    pages[url] = _html("<main><h1>活动说明</h1><p>参观地点在北展馆。</p></main>")
    assert update(repo)["complete"]
    path = _path(repo, url)
    pages[ORIGIN + "/sitemap.xml"] = BudgetExceeded("站点地图预算用完")
    assert not update(repo)["complete"]
    assert path not in repo.snapshot().restrictions and not repo.missing()


def test_page_body_can_withdraw_an_entire_nested_branch_despite_an_unrelated_outage(columns):
    repo, pages, _ = columns
    child = PARENT + "local/"
    article = child + "spring.html"
    pages[PARENT] = _html('<main><h1>活动</h1><p>最新安排见<a href="local/">线下沙龙</a>。</p></main>')
    pages[child] = _html('<main><h1>线下沙龙</h1><ul><li><a href="spring.html">春季沙龙</a></li></ul></main>')
    pages[article] = _article("春季沙龙", "星河展馆")
    assert update(repo)["complete"]
    paths = {_path(repo, url) for url in (child, article)}
    pages[PARENT] = _html("<main><h1>活动</h1><p>本次活动已结束。</p></main>")
    pages[BRAND] = ValueError("品牌页面暂不可用")
    assert not update(repo)["complete"]
    assert paths <= repo.snapshot().restrictions.keys() and not repo.missing()
    assert "星河展馆" not in _content(_reader(repo))


@pytest.mark.parametrize("prune", (False, True))
@pytest.mark.parametrize("map_parent", (False, True))
def test_generic_news_subdirectory_cannot_admit_an_article_from_a_stale_menu(columns, prune, map_parent):
    repo, pages, requested = columns
    baseline = repo.head().active
    root = ORIGIN + "/news/events/"
    article = root + "activity.html"
    menu = '<li><a href="/news/events/activity.html">活动说明</a></li>'
    if map_parent:
        pages[ORIGIN + "/sitemap.xml"] = _sitemap(HOME, root)
    else:
        menu += '<li><a href="/news/events/">新品活动</a></li>'
    pages[HOME] = _home(published=False, extra=menu)
    pages[root] = _html('<main><h1>新品活动</h1><ul><li><a href="activity.html">活动说明</a></li></ul></main>')
    pages[article] = _html("<main><h1>活动说明</h1><p>参观地点在北展馆。</p></main>")
    result = update(repo)
    assert result["complete"] and requested.count(article) == 1
    assert _columns(result)[root]["articles"] == 1 and _columns(result)[root]["category"] == "SocialMedia"
    assert article not in _columns(result)
    path = _path(repo, article)
    original = pages[root]
    pages[root] = _html("<main><h1>新品活动</h1><p>展览已结束。</p></main>")
    if not prune:
        update(repo)
        assert path in repo.snapshot().restrictions
        return
    from vastarmorai_service_manager.materials_sync.backup import export_database
    from vastarmorai_service_manager.materials_sync.repository import Repository

    repo.rollback(baseline)
    update(repo, max_versions=1)
    assert len(repo.confirmed_versions()) == 1
    target = repo.path.parent / "export.sqlite3"
    export_database(repo.path, target, version=repo.head().active)
    localize(target)
    for database in (repo.path, target):
        restored = Repository(database)
        if database == target:
            restored.initialize(target.parent / "unused")
        pages[root] = _html("<main><h1>新品活动</h1><p>展览已结束。</p></main>")
        requested.clear()
        update(restored)
        assert article not in requested
        assert not any(doc.source_url == article and doc.body for doc in build_snapshot(restored.snapshot()).documents)
        assert "北展馆" not in str(_reader(restored).search("SocialMedia", "活动说明"))
        pages[root] = original
        update(restored)
        assert "北展馆" in str(_reader(restored).search("SocialMedia", "活动说明"))


def test_a_new_numeric_sitemap_listing_is_requested_only_once(columns):
    repo, pages, requested = columns
    pages[HOME] = _home(published=False)
    pages[ORIGIN + "/sitemap.xml"] = _sitemap(HOME, CHILD)
    result = update(repo)
    assert result["complete"] and _columns(result)[CHILD]["articles"] == 2
    assert requested.count(CHILD) == 1


@pytest.mark.parametrize("entry", ("map", "menu", "menu-first", "menu-map", "nested", "same-folder"))
@pytest.mark.parametrize("back", (False, True))
def test_mapped_listing_owns_named_shortcut_through_changes_and_rollback(columns, entry, back):
    repo, pages, requested = columns
    menu = '<li><a href="/list_95/page-1.html">春季沙龙</a></li>'
    if entry != "map":
        intro = "/list_95/intro.html" if entry == "same-folder" else "/aa.html"
        parent = f'<li><a href="{intro}">参观说明</a></li>'
        menu = parent + menu if entry == "menu-first" else menu + parent
        listing = '<nav><a href="/list_95/">线下沙龙</a></nav>'
        if entry == "nested":
            pages[ORIGIN + "/bb.html"] = _html(listing + '<main><h1>导览</h1><p>活动导览。</p></main>')
            listing = '<nav><a href="/bb.html">导览</a></nav>'
        pages[ORIGIN + intro] = _html(listing + '<main><h1>参观说明</h1><p>参观安排。</p></main>')
    if back:
        pages[SPRING] = pages[SPRING].replace(
            b"<article>", '<nav><a href="/list_95/">返回列表</a></nav><article>'.encode())
    pages[HOME] = _home(published=False, extra=menu)
    if "map" in entry:
        pages[ORIGIN + "/sitemap.xml"] = _sitemap(HOME, CHILD)
    result = update(repo)
    assert result["complete"] and _columns(result)[CHILD]["articles"] == 2
    assert requested.count(CHILD) == requested.count(SPRING) == 1
    path = _path(repo, SPRING)
    assert repo.sources()[path]["facts"]["column_url"] == CHILD
    pages[SPRING] = _article("春季沙龙", "滨湖展馆")
    latest = update(repo)["candidate"]
    assert latest and "滨湖展馆" in _content(_reader(repo))
    pages[CHILD] = _listing(SUMMER)
    update(repo)
    assert path in repo.snapshot().restrictions
    repo.rollback(latest)
    assert "滨湖展馆" not in _content(_reader(repo))
    pages[CHILD] = _listing(SPRING, SUMMER)
    assert update(repo)["complete"] and "滨湖展馆" in _content(_reader(repo))


@pytest.mark.parametrize("phone", ("400-***-3588", "400-966-", "维护至2027年", "400-123-4567 或 400-345-6789"))
def test_unverifiable_homepage_hotline_does_not_hide_the_rest_of_the_page(columns, phone):
    repo, pages, _ = columns
    pages[HOME] = _home().replace(b"400-000-0000", phone.encode())
    result = update(repo)
    assert result["complete"] and _columns(result)[CHILD]["status"] == "parsed"
    official = repo.snapshot().documents["SocialMedia/OfficialChannels.md"]
    assert phone not in official and "400-000-0000" not in official and "无法确认" in official
