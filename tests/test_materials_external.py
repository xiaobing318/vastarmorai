"""Replay official menu, album, challenge and content changes in an isolated materials store."""
from __future__ import annotations

from concurrent.futures import CancelledError
from datetime import datetime, timedelta
from html import escape
import json
from urllib.parse import parse_qs, urlsplit

import anyio
import pytest

from tests.portable_materials import localize
from tests.fixtures.website_review import _legacy_publish, _publish, _request
from vastarmorai_mcp_materials import database, official_copies
from vastarmorai_mcp_materials.config import MaterialSettings
from vastarmorai_mcp_materials.database_index import DatabaseIndex, build_snapshot
from vastarmorai_mcp_materials.documents import _in_category
from vastarmorai_service_manager.materials_sync import adapters, backup, engine, external, external_wechat as wx, reviews
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.verification import render
from vastarmorai_service_manager.materials_sync.fetcher import BudgetExceeded, Fetcher, Response, WechatWait
from vastarmorai_service_manager.materials_sync.limits import CrawlLimits
from vastarmorai_service_manager.materials_sync.repository import Repository


REVIEW = "abc==|12"
TECHNICAL = "abc==|45"
A = "abc==|111|1|" + "1" * 32
B = "abc==|222|2|" + "2" * 32
IMAGE = "https://mmbiz.qpic.cn/mmbiz_png/abc123/640?wx_fmt=png"
OTHER = IMAGE.replace("abc123", "def456")
THIRD = IMAGE.replace("abc123", "ghi789")
FOURTH = IMAGE.replace("abc123", "jkl012")
PNG = b"\x89PNG\r\n\x1a\nimage"
SEED = """+++
title = "官网"
section = "AboutVASTARMOR"
source_url = "https://www.vastarmor.com.cn/about/"
page_type = "about"
verified_at = "2026-01-01"
source_status = "body_verified"
transcription_status = "not_required"
+++

# 官网
"""


def page(album, key=A, count=1, title="首篇"):
    _, mid, idx, _ = key.split("|")
    url = escape(wx.endpoint(key).replace("https://", "http://"))
    return f"""<html><script>window.cgiData={{albumId:'{album.split('|')[1]}',article_count:'{count}'}}</script>
        <li class="album__list-item js_album_item" data-link="{url}" data-title="{title}"
            data-pos_num="{count}" data-msgid="{mid}" data-itemidx="{idx}">
        <span class="js_article_create_time">1790754382</span></li></html>""".encode()


def article(content="正文", title="首篇"):
    return f"""<html><h1 id="activity-name">{title}</h1><a id="js_name">瀚铠</a>
        <div id="js_content">{content}</div><script>var ct = "1790754382"</script></html>""".encode()


def tail():
    row = dict(msgid="222", itemidx="2", pos_num="1", title="次篇", create_time="1790754382", url=wx.endpoint(B))
    return json.dumps({"base_resp": {"ret": 0}, "getalbum_resp": {"article_list": row}}).encode()


class Site:
    def __init__(self, root, monkeypatch):
        self.repo = Repository(root / "materials.sqlite3")
        seed = root / "seed" / "AboutVASTARMOR"
        seed.mkdir(parents=True)
        (seed / "index.md").write_text(SEED, encoding="utf-8")
        self.repo.initialize(seed.parent)
        self.feeds = {"产品评测": REVIEW, "技术支持": TECHNICAL}
        self.pages = {REVIEW: page(REVIEW), TECHNICAL: page(TECHNICAL), A: article(), B: article("文字", "次篇"),
                      IMAGE: PNG, "tail": tail()}
        self.home = b"<html></html>"
        self.parse_page = adapters.parse_page
        self.visited = []
        self.limit = None
        self.clock = datetime.fromisoformat("2026-12-21T10:00:00+08:00")
        self.offset = 0

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return self.clock.astimezone(tz)

        async def request(fetcher, url, headers, limit, *, attempt=None):
            assert not ({"cookie", "referer", "authorization"} & headers.keys())
            if url == ORIGIN + "/":
                return Response(url, 200, {}, self.home)
            assert url.startswith("https://")
            if self.limit is not None and fetcher.requests >= self.limit:
                raise BudgetExceeded("本轮请求上限")
            key = url if url.startswith("https://mmbiz.qpic.cn/") else wx.identity(url)
            if "begin_msgid" in url:
                params = parse_qs(urlsplit(url).query)
                assert params["begin_msgid"] == ["111"] and params["begin_itemidx"] == ["1"]
                key = "tail"
            self.visited.append(key)
            value = self.pages[key]
            if isinstance(value, list):
                value = value.pop(0)
            if isinstance(value, (BudgetExceeded, WechatWait)):
                raise value
            attempt.sent = True
            fetcher.attempted.add(url)
            fetcher.requests += 1
            if isinstance(value, Exception):
                raise value
            if isinstance(value, int):
                return Response(url, value, {}, b"")
            fetcher.bytes += len(value)
            return Response(url, 200, {}, value)

        def parse(url, data):
            records = []
            for feed in ("support", "media"):
                entries = [{"title": name, "url": wx.endpoint(key)}
                           for name, key in self.feeds.items() if (feed == "support") == (name == "技术支持")]
                entries.append({"title": "主站栏目", "url": ORIGIN + "/"})
                records.append(adapters.Record("index.md", url, "栏目", "catalog", "栏目", f"catalog:{feed}",
                                               ".header", {"entries": entries}))
            return adapters.Page(tuple(records))

        monkeypatch.setattr(engine, "datetime", Clock)
        monkeypatch.setattr(external, "time", lambda: self.clock.timestamp() + self.offset)
        monkeypatch.setattr(Fetcher, "_request", request)
        monkeypatch.setattr(adapters, "parse_page", parse)

    def run(self, commit=True, *, limits=CrawlLimits()):
        self.visited.clear()
        report = engine.run(self.repo, check=False, supplement=True, cancelled=lambda: False, progress=lambda _: None,
                            limits=limits)
        if version := report.get("candidate"):
            self.repo.activate(version, self.repo.head().active)
        if commit:
            external.committed(self.repo, report)
        return report

    def leaf(self, key=A):
        return next(path for path, source in self.repo.sources().items() if source.get("wechatIdentity") == key)

    @property
    def cache(self):
        return external._cache(self.repo, self.repo.head().uuid)


@pytest.fixture
def site(tmp_path, monkeypatch):
    return Site(tmp_path, monkeypatch)


def test_public_pages_verified_once_then_resume_and_block_old_versions(site):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[A] = article(f'<p>正文甲</p><img data-src="{IMAGE}"><script>不可引用</script>')
    rep = site.run()
    assert rep["complete"] and rep["external"]["complete"]
    assert rep["external"]["memberships"] == 3 and rep["external"]["articles"] == 2
    assert rep["external"]["verified"] == 2 and rep["external"]["images"] == 1
    assert site.visited.count(A) == 1
    path, version = site.leaf(), site.repo.head().active
    raw = site.repo.snapshot().documents[path]
    assert "正文甲" in raw and "不可引用" not in raw
    assert site.repo.links()[path] == [IMAGE]
    assert site.repo.has_blob(site.repo.assets()[IMAGE]["sha256"])
    assert len(site.repo.sources()[path]["facts"]["description_images"]) == 1
    assert 'wechat_categories = ["ServiceSupport", "SocialMedia"]' in raw
    site.clock += timedelta(days=1)
    assert site.run()["candidate"] is None
    assert site.repo.sources()[path]["verifiedDate"] == "2026-12-22"
    site.pages[A] = article("正文乙")
    assert site.run()["candidate"] is not None
    assert path in site.repo.snapshot(version).restrictions
    assert "正文乙" in site.repo.snapshot().documents[path]
    assert "正文甲" not in site.repo.snapshot().documents[path]
    assert IMAGE not in site.repo.assets()
    assert not any("正文甲" in doc.body for doc in build_snapshot(site.repo.snapshot(version)).documents)


def test_album_detach_removes_only_its_membership_and_full_detach_restricts(site):
    site.run()
    path = site.leaf()
    identity = site.repo.identities()[path]
    original_version = site.repo.head().active
    del site.feeds["技术支持"]
    site.pages[A] = 302
    assert not site.run()["external"]["complete"]
    assert path not in site.repo.snapshot().restrictions
    assert site.repo.identities()[path] == identity
    raw = site.repo.snapshot().documents[path]
    assert "正文" in raw and 'wechat_categories = ["SocialMedia"]' in raw
    assert wx.endpoint(TECHNICAL) not in raw
    archive = site.repo.path.with_name("historical.sqlite3")
    backup.export_database(site.repo.path, archive, version=original_version)
    site.repo.rollback(original_version)
    for snapshot in (database.snapshot(archive), site.repo.snapshot()):
        doc = next(d for d in build_snapshot(snapshot).documents if d.relative_path == path)
        assert not _in_category(doc, "ServiceSupport") and _in_category(doc, "SocialMedia")
        assert "正文" in doc.body and wx.endpoint(TECHNICAL) not in doc.metadata["related_urls"]
    site.feeds.clear()
    site.run()
    assert path in site.repo.snapshot().restrictions
    assert all(path in site.repo.snapshot(v).restrictions for v in site.repo.confirmed_versions()
               if path in site.repo.snapshot(v).documents)
    assert site.repo.missing() == {}


@pytest.mark.parametrize("challenge", [302, b'<html><div id="js_verify"></div></html>'])
def test_captcha_no_redirection_rotation_backoff_and_no_fictitious_date(site, challenge):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.run()
    path = site.leaf()
    site.clock += timedelta(days=1)
    site.pages[A] = challenge
    rep = site.run()
    assert rep["complete"] and not rep["external"]["complete"]
    assert rep["external"]["blocked"] == 1 and rep["external"]["pending"] == 2
    assert A in site.visited and B not in site.visited
    assert site.repo.sources()[path]["verifiedDate"] == "2026-12-21"
    assert site.repo.snapshot().warnings[path]
    assert "cursor" not in json.dumps(rep)
    site.clock += timedelta(minutes=5)
    site.run()
    assert A not in site.visited and B in site.visited
    assert site.repo.sources()[path]["lastAttemptAt"] == "2026-12-22T10:00:00+08:00"
    site.clock += timedelta(minutes=11)
    site.run()
    assert A in site.visited
    assert site.repo.sources()[site.leaf(B)]["verifiedDate"] == "2026-12-22"


def test_partial_or_changed_album_never_establishes_absence(site):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.run()
    path = site.leaf(B)
    site.pages["tail"] = b'{"base_resp":{"ret":0}}'
    rep = site.run()
    assert not rep["external"]["complete"]
    assert path not in site.repo.snapshot().restrictions
    assert site.repo.sources()[path]["warning"]
    site.pages[REVIEW] = page(REVIEW)
    site.run()
    assert path in site.repo.snapshot().restrictions


def test_budget_exhaustion_no_removals_and_lost_cache_can_repeat(site, monkeypatch):
    site.run(commit=False)
    assert not site.cache.exists()
    assert site.run(commit=False)["candidate"] is None
    path = site.leaf()
    site.pages[TECHNICAL] = site.pages[REVIEW] = BudgetExceeded("无余量")
    with monkeypatch.context() as patch:
        patch.setattr(external.state, "write_json", lambda *_: (_ for _ in ()).throw(OSError("磁盘空间不足")))
        rep = site.run()
    assert rep["complete"] and not rep["external"]["complete"]
    assert "预算" in rep["external"]["issues"][0]["reason"]
    assert not site.repo.snapshot().restrictions.get(path)
    assert not site.cache.exists()
    site.cache.parent.mkdir(exist_ok=True)
    site.cache.write_text('{"cache":"other"}')
    site.run()
    assert site.cache.read_text() == '{"cache":"other"}'


def test_video_metadata_only(site):
    site.pages[A] = article('<video data-duration="39"></video>')
    rep = site.run()
    assert rep["external"]["videos"] == 1 and rep["external"]["verified"] == 0
    doc = next(d for d in build_snapshot(site.repo.snapshot()).documents if d.relative_path == site.leaf())
    assert doc.video_details == {"publisher": "瀚铠", "publishedDate": "2026-09-30", "durationSeconds": 39}
    assert not doc.body


@pytest.mark.parametrize("url", [
    "https://example.org/s?__biz=x&mid=1&idx=1&sn=" + "1" * 32,
    "https://mp.weixin.qq.com:9000/s",
    wx.endpoint(A) + "&mid=222",
    "https://mp.weixin.qq.com/mp/wappoc_appmsgcaptcha",
    "https://mp.weixin.qq.com/s?__biz=x&idx=1&mid=2",
])
def test_only_explicit_public_article_and_album_identities(url):
    with pytest.raises(ValueError):
        wx.identity(url)


def test_preview_does_not_write_images_restrictions_or_private_cursor(site):
    site.run()
    before, original = site.repo.head(), site.repo.snapshot().documents
    site.pages[A] = article(f'<img data-src="{IMAGE}">新内容')
    cursor = site.cache.read_bytes()

    async def check():
        crawl = engine._Round(site.repo, True, lambda _: None)
        crawl.records = {r.key: r for r in adapters.parse_page(ORIGIN + "/", b"").records}
        async with Fetcher(lambda: False) as fetcher:
            return await external.collect(crawl, fetcher)

    preview = anyio.run(check)
    assert preview.changes and preview.report["images"] == 1
    assert site.repo.head() == before and site.repo.snapshot().documents == original
    assert not site.repo.has_blob(external.fingerprint(PNG))
    assert site.cache.read_bytes() == cursor


def test_withdrawn_photo_is_not_restored_from_library_and_other_text_survives(site):
    site.pages[A] = article(f'<p>正文不受影响</p><img data-src="{IMAGE}">')
    site.run()
    path, version = site.leaf(), site.repo.head().active
    site.pages[IMAGE] = 404
    rep = site.run()
    assert rep["external"]["pending"] == 1 and not rep["external"]["complete"]
    assert path in site.repo.snapshot(version).restrictions
    assert IMAGE not in site.repo.assets()
    assert IMAGE not in site.repo.snapshot().documents[path]
    assert "正文不受影响" in site.repo.snapshot().documents[path]
    assert not site.run()["candidate"]


def test_no_new_text_when_album_and_article_disagree(site):
    site.run()
    path = site.leaf()
    site.pages[A] = article("不可采用", title="不同标题")
    rep = site.run()
    assert not rep["external"]["complete"] and rep["external"]["pending"] == 1
    assert path in site.repo.snapshot().restrictions
    assert "不可采用" not in site.repo.snapshot().documents[path]


def test_shared_original_has_no_recursive_traffic_and_preserves_only_identical_historical_source(site):
    path = "SocialMedia/ProductReviews/011.md"
    url = "https://diy.zol.com.cn/1234/12345678.html"
    old = SEED.replace("AboutVASTARMOR", "SocialMedia").replace("官网", "首篇").replace(
        ORIGIN + "/about/", wx.endpoint(A)).replace('page_type = "about"',
        f'page_type = "product_review_entry"\ncontent_source_url = "{url}"\n'
        f'related_urls = ["{wx.endpoint(REVIEW)}"]') + "历史已核验的事实"
    site.repo.activate(site.repo.stage(1, {path: old}), 1)
    del site.feeds["技术支持"]
    site.pages[A] = article(f'<div id="js_share_content"><a href="{url}">原刊</a></div>')
    rep = site.run()
    assert rep["external"]["pending"] == 1 and site.visited == [REVIEW, A]
    assert path not in site.repo.snapshot().restrictions and "2026-01-01" in site.repo.snapshot().documents[path]
    assert site.repo.sources()[path]["publisherEntryCheckedAt"].startswith("2026-12-21")
    assert 'published_date = "2026-09-30"' in site.repo.snapshot().documents[path]
    site.pages[A] = site.pages[A].replace(b"12345678.html", b"12345679.html")
    site.run()
    assert path in site.repo.snapshot().restrictions


def test_image_only_requires_review_and_never_claims_body_automatically(site):
    site.pages[A] = article(f'<img data-src="{IMAGE}">')
    result = site.run()
    path = site.leaf()
    assert not result["external"]["verified"]
    assert site.repo.sources()[path]["reviewableManual"] is True
    assert 'source_status = "changed_unverified"' in site.repo.snapshot().documents[path]
    assert not next(d.body for d in build_snapshot(site.repo.snapshot()).documents if d.relative_path == path)


def test_blocked_album_does_not_permanently_starve_other_feeds(site):
    site.pages[TECHNICAL] = 302
    rep = site.run()
    assert rep["external"]["albums"] == 0 and site.visited == [TECHNICAL]
    assert rep["external"]["pending"] == 2 and rep["external"]["blocked"] == 1
    site.clock += timedelta(seconds=30)
    site.run()
    assert site.visited == [REVIEW, A]
    site.clock += timedelta(minutes=16)
    rep = site.run()
    assert site.visited == [REVIEW, TECHNICAL]
    assert rep["external"]["albums"] == 1 and rep["external"]["verified"] == 0
    site.pages[TECHNICAL] = page(TECHNICAL)
    site.clock += timedelta(seconds=900)
    assert site.run()["external"]["complete"]
    assert site.visited == [REVIEW, TECHNICAL, A]


@pytest.mark.parametrize("page_key", [TECHNICAL, "tail"])
def test_album_challenge_leaves_unvisited_memberships_and_body_dates_intact(site, page_key):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.run()
    a, b = site.leaf(), site.leaf(B)
    before = site.repo.snapshot()
    site.clock += timedelta(days=1)
    site.pages[page_key] = b'<html><div id="js_wx_verify"></div></html>'
    site.pages[A] = site.pages[B] = 404
    report = site.run()["external"]
    assert site.visited == ([TECHNICAL] if page_key == TECHNICAL else [TECHNICAL, REVIEW, "tail"])
    assert report["blocked"] == 1 and not report["verified"]
    assert "人工验证" in report["issues"][0]["reason"]
    current = site.repo.snapshot()
    assert not current.restrictions and not site.repo.withdrawn()
    for path in (a, b):
        assert current.documents[path] == before.documents[path]
        assert current.checked_at[path] == before.checked_at[path]
        assert current.attempted_at[path] == before.attempted_at[path]
        assert path in current.warnings


@pytest.mark.parametrize("failure", [500, TimeoutError(), WechatWait("本次排队超时")])
def test_article_network_failure_or_wait_does_not_pause_the_queue_or_retract_evidence(site, failure):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.run()
    path = site.leaf()
    before = site.repo.snapshot()
    site.clock += timedelta(days=1)
    site.pages[A] = failure
    report = site.run(limits=CrawlLimits(network_retries=0))["external"]
    assert report["pending"] == 1 and not report["blocked"]
    assert site.visited[-2:] == [A, B]
    cursor = json.loads(site.cache.read_bytes())
    assert not cursor["retry"]
    current = site.repo.snapshot()
    assert not current.restrictions and current.checked_at[path] == before.checked_at[path]
    if isinstance(failure, WechatWait):
        assert current.attempted_at[path] == before.attempted_at[path] and cursor["next"] == A
    else:
        assert current.attempted_at[path] == "2026-12-22"


def test_shared_image_replacement_with_an_unreadable_sibling_restricts_stale_copies(site):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[A] = article(f'<img data-src="{IMAGE}">甲')
    site.pages[B] = article(f'<img data-src="{IMAGE}">乙', "次篇")
    site.run()
    first = site.repo.head().active
    a, b = site.leaf(), site.leaf(B)
    site.pages[IMAGE] = PNG + b"changed"
    site.pages[B] = 302
    site.run()
    assert {a, b} <= site.repo.snapshot(first).restrictions.keys()
    assert b in site.repo.snapshot().restrictions and a not in site.repo.snapshot().restrictions


def test_supplement_without_menu_evidence_cannot_claim_completion(site, monkeypatch):
    site.run()
    path = site.leaf()
    monkeypatch.setattr(adapters, "parse_page", lambda *_: adapters.Page(()))
    result = site.run()
    assert not result["external"]["complete"] and result["external"]["issues"]
    assert not site.visited and path not in site.repo.snapshot().restrictions


def test_picture_challenge_stops_dispatch_then_backoff_skips_only_that_picture(site):
    site.pages[IMAGE] = 302
    site.pages[OTHER] = PNG
    site.pages[A] = article(f'<img data-src="{IMAGE}"><img data-src="{OTHER}">甲')
    # Simulate a long first-party crawl before the WeChat phase begins.
    site.offset = 1800
    rep = site.run()
    path = site.leaf()
    assert rep["external"]["images"] == 0 and not site.repo.links().get(path)
    assert site.visited[-1] == IMAGE and OTHER not in site.visited
    cursor = json.loads(site.cache.read_bytes())
    assert cursor["retry"] == {external._fingerprint(IMAGE): int(site.clock.timestamp()) + site.offset + 900}
    assert cursor["photos"][A] == external._fingerprint(OTHER)
    site.clock += timedelta(minutes=10)
    site.offset = 0
    rep = site.run()
    assert OTHER in site.visited and IMAGE not in site.visited
    assert rep["external"]["pending"] == 1 and site.repo.links()[path] == [OTHER]
    assert json.loads(site.cache.read_bytes())["retry"] == cursor["retry"]
    site.clock += timedelta(minutes=36)
    site.run()
    assert site.visited[-2:] == [OTHER, IMAGE]
    site.pages[A] = article(f'<img data-src="{OTHER}">甲')
    assert site.run()["external"]["complete"]


@pytest.mark.parametrize("limit", [1, 2, 24])
def test_same_article_pictures_use_bounded_preparation_and_ordered_saves(site, monkeypatch, limit):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[A] = article("甲" + "".join(f'<img src="{u}">' for u in (IMAGE, OTHER, IMAGE, THIRD)))
    site.pages[B] = article(f'乙<img src="{OTHER}">', "次篇")
    site.pages[OTHER] = PNG + b"other"
    site.pages[THIRD] = PNG + b"third"
    prepare, save = external.assets.prepare, external.assets.Original.save
    started, saved = [], []
    workers = set()
    second_ready = anyio.Event()
    active = peak = 0

    async def observe(repository, client, url, *args, **kwargs):
        nonlocal active, peak
        assert B not in site.visited
        workers.add(anyio.get_current_task().id)
        started.append(url)
        active += 1
        peak = max(peak, active)
        original = await prepare(repository, client, url, *args, **kwargs)
        if url == IMAGE and limit > 1:
            with anyio.fail_after(2):
                await second_ready.wait()
            assert started == [IMAGE, OTHER] and not saved
        elif url == OTHER:
            second_ready.set()
        active -= 1
        return original

    def record(original, repository):
        assert anyio.get_current_task().id not in workers
        saved.append(original.metadata["finalUrl"])
        return save(original, repository)

    monkeypatch.setattr(external.assets, "prepare", observe)
    monkeypatch.setattr(external.assets.Original, "save", record)
    result = site.run(limits=CrawlLimits(max_in_flight=limit, parser_threads=3))
    assert 1 <= result["collection"]["peakParsers"] <= min(limit, 2)
    assert result["external"]["complete"] and result["external"]["images"] == 3
    assert started == saved == site.repo.links()[site.leaf()] == [IMAGE, OTHER, THIRD]
    assert site.visited[-4:] == [IMAGE, OTHER, THIRD, B]
    assert peak == min(limit, 2) and site.repo.links()[site.leaf(B)] == [OTHER]


def _delay_first_picture(monkeypatch):
    """Let the second picture finish before the first response reaches the client."""
    request, prepare = Fetcher._request, external.assets.prepare
    second_ready = anyio.Event()

    async def delayed(fetcher, url, *args, **kwargs):
        try:
            return await request(fetcher, url, *args, **kwargs)
        finally:
            if url == IMAGE:
                with anyio.fail_after(2):
                    await second_ready.wait()

    async def signal(repository, client, url, *args, **kwargs):
        try:
            return await prepare(repository, client, url, *args, **kwargs)
        finally:
            if url == OTHER:
                second_ready.set()

    monkeypatch.setattr(Fetcher, "_request", delayed)
    monkeypatch.setattr(external.assets, "prepare", signal)


@pytest.mark.parametrize("response", [401, 403, 302, 429, 503, b'<html><div id="js_verify"></div></html>'])
def test_second_picture_challenge_stops_new_requests_immediately_then_rotates(site, monkeypatch, response):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[A] = article(f'甲<img src="{IMAGE}"><img src="{OTHER}"><img src="{THIRD}">')
    site.pages[OTHER] = response
    site.pages[THIRD] = PNG + b"third"
    with monkeypatch.context() as patch:
        _delay_first_picture(patch)
        report = site.run()["external"]
    assert site.visited == [TECHNICAL, REVIEW, "tail", A, IMAGE, OTHER]
    assert report["images"] == report["blocked"] == 1 and report["pending"] == 2
    path = site.leaf()
    assert site.repo.links()[path] == [IMAGE]
    assert [g["url"] for g in site.repo.sources()[path]["missingAssets"]] == [OTHER, THIRD]
    cursor = json.loads(site.cache.read_bytes())
    assert cursor["next"] == B and cursor["photos"] == {A: external._fingerprint(THIRD)}
    assert cursor["retry"] == {external._fingerprint(OTHER): int(site.clock.timestamp()) + 900}
    site.pages[OTHER] = PNG + b"other"
    site.clock += timedelta(seconds=899)
    assert not site.run()["external"]["complete"]
    assert site.visited[3:] == [B, A, THIRD, IMAGE]
    assert not site.repo.snapshot().restrictions
    site.clock += timedelta(seconds=1)
    assert site.run()["external"]["complete"]
    assert site.repo.links()[path] == [IMAGE, OTHER, THIRD]
    assert not json.loads(site.cache.read_bytes())["photos"]


@pytest.mark.parametrize("code", [404, 410])
def test_public_article_withdrawal_blocks_all_editions_in_one_transaction(site, code, monkeypatch):
    site.run()
    path = site.leaf()
    site.repo.activate(site.repo.stage(2, {"AboutVASTARMOR/index.md": SEED + "增量"}), 2)
    calls = []
    save = site.repo.restrict_versions

    def capture(versions, **kwargs):
        calls.append({version: set(rows) for version, rows in versions.items()})
        save(versions, **kwargs)

    monkeypatch.setattr(site.repo, "restrict_versions", capture)
    site.pages[A] = code
    assert not site.run()["external"]["complete"]
    blocked = {path, "ServiceSupport/TechnicalSupport/index.md", "SocialMedia/ProductReviews/index.md"}
    assert calls == [{2: blocked, 3: blocked}]
    for version in (2, 3):
        snapshot = site.repo.snapshot(version)
        assert path in snapshot.restrictions
        assert not next(d.body for d in build_snapshot(snapshot).documents if d.relative_path == path)
    assert not site.repo.missing()


@pytest.mark.parametrize("card", [
    '<div id="js_share_card"></div>',
    '<div id="js_share_content"><a href="https://example.com/a">a</a><a href="https://example.com/b">b</a></div>',
    '<div id="js_share_card"><a href="http://example.com/">a</a></div>',
])
def test_unresolved_publisher_card_never_becomes_article_text(site, card):
    site.run()
    path = site.leaf()
    site.pages[A] = article(card + "错误转录")
    assert not site.run()["external"]["complete"]
    assert path in site.repo.snapshot().restrictions
    assert "错误转录" not in site.repo.snapshot().documents[path]


def test_new_album_date_alone_restricts_older_text_on_challenge(site):
    site.run()
    path = site.leaf()
    for root in (REVIEW, TECHNICAL):
        site.pages[root] = site.pages[root].replace(b"1790754382", b"1790954382")
    site.pages[A] = 302
    rep = site.run()
    assert not rep["external"]["complete"]
    for v in (2, 3):
        assert path in site.repo.snapshot(v).restrictions


def test_removed_one_menu_with_other_profile_album_unreachable_keeps_valid_historical_scope(site):
    site.run()
    path = site.leaf()
    del site.feeds["技术支持"]
    site.pages[REVIEW] = 302
    site.run()
    assert path not in site.repo.snapshot().restrictions
    doc = next(d for d in build_snapshot(site.repo.snapshot()).documents if d.relative_path == path)
    assert _in_category(doc, "SocialMedia") and not _in_category(doc, "ServiceSupport")
    assert "正文" in doc.body


def test_retained_share_card_scope_shrinks_without_adding_synthesized_urls_or_changing_dates(site):
    path = "SocialMedia/ProductReviews/011.md"
    url = "https://diy.zol.com.cn/1234/12345678.html"
    old = SEED.replace("AboutVASTARMOR", "SocialMedia").replace("官网", "首篇").replace(
        '"2026-01-01"', "2026-01-01").replace(ORIGIN + "/about/", wx.endpoint(A)).replace(
        'page_type = "about"', f'page_type = "product_review_entry"\ncontent_source_url = "{url}"\n'
        f'wechat_categories = ["SocialMedia","ServiceSupport"]\n'
        f'related_urls = ["{wx.endpoint(REVIEW)}","{wx.endpoint(TECHNICAL)}"]') + "历史已核验的事实"
    site.repo.activate(site.repo.stage(1, {path: old}), 1)
    del site.feeds["技术支持"]
    site.pages[A] = article(f'<div id="js_share_content"><a href="{url}">原刊</a></div>')
    site.run()
    raw = site.repo.snapshot(2).documents[path]
    assert wx.endpoint(TECHNICAL) not in raw and raw.count(wx.endpoint(A)) == 1
    assert "verified_at = 2026-01-01" in raw and path not in site.repo.snapshot(2).restrictions


def _legacy_approved_images(repo):
    repo.vision_model = "offline"
    while item := reviews.next_image(repo, repo.vision_model):
        reviews.submit_image(repo, item, repo.vision_model, "共享图片摘录" if item["url"] == IMAGE else "附图摘录")
    rows = reviews.listing(repo)["items"]
    assert rows and all(row["method"] == "vision" and row["status"] == "pending" for row in rows)
    request = _request(repo, "approve", *(row["id"] for row in rows))
    with pytest.raises(ValueError, match="不符合确认条件"):
        reviews.validate(repo, **request)
    assert _legacy_publish(repo, request)


@pytest.mark.parametrize("interruption", [429, BudgetExceeded("无余量"), CancelledError()])
@pytest.mark.parametrize("later", [404, PNG + b"replacement"])
def test_buffered_picture_can_only_invalidate_old_shared_copies(site, monkeypatch, interruption, later):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[A] = article(f'甲<img src="{IMAGE}"><img src="{OTHER}"><img src="{THIRD}">')
    site.pages[B] = article(f'乙<img src="{OTHER}">', "次篇")
    site.pages[OTHER] = PNG + b"other"
    site.pages[THIRD] = PNG + b"third"
    site.run()
    _legacy_approved_images(site.repo)
    a, b = site.leaf(), site.leaf(B)
    before = site.repo.snapshot()
    assert all("附图摘录" in before.documents[path] for path in (a, b))
    saved = site.cache.read_bytes()
    site.pages[IMAGE] = interruption
    site.pages[OTHER] = later
    with monkeypatch.context() as patch:
        _delay_first_picture(patch)
        if isinstance(interruption, CancelledError):
            with pytest.raises(CancelledError):
                site.run()
            assert site.cache.read_bytes() == saved
            assert site.repo.head().active == before.version
        else:
            result = site.run()["external"]
            assert result["images"] == 0 and result["pending"] == 2
            assert result["blocked"] == int(interruption == 429)
            cursor = json.loads(site.cache.read_bytes())
            # An unstarted first URL retains its turn. An actual challenge
            # yields to the untried third picture, before the buffered second.
            expected = THIRD if interruption == 429 else IMAGE
            assert cursor["photos"] == {A: external._fingerprint(expected)}
            assert cursor["next"] == B
            assert set(cursor["retry"]) == ({external._fingerprint(IMAGE)} if interruption == 429 else set())
            assert OTHER not in site.repo.links().get(a, ())
            assert not any(f["url"] == OTHER for f in site.repo.sources()[a].get("reviewedFacts", ()))
    assert site.visited == [TECHNICAL, REVIEW, "tail", A, IMAGE, OTHER]
    assert not site.repo.has_blob(external.fingerprint(PNG + b"replacement"))
    assert {a, b} <= site.repo.snapshot(before.version).restrictions.keys()
    assert b in site.repo.snapshot().restrictions
    site.clock += timedelta(seconds=901)
    site.pages[IMAGE] = PNG
    site.pages[OTHER] = PNG + b"replacement"
    assert site.run()["external"]["complete"]
    assert not site.repo.snapshot().restrictions
    for path in (a, b):
        assert OTHER in site.repo.links()[path]
        assert not any(f["url"] == OTHER for f in site.repo.sources()[path].get("reviewedFacts", ()))


def test_interrupted_picture_cursor_is_not_persisted_before_publication_succeeds(site):
    site.pages[A] = article(f'甲<img src="{IMAGE}"><img src="{OTHER}">')
    site.pages[OTHER] = PNG + b"other"
    site.run()
    saved = site.cache.read_bytes()
    site.pages[IMAGE] = 403
    result = site.run(commit=False)["external"]
    assert result["blocked"] == 1 and OTHER not in site.visited
    assert site.cache.read_bytes() == saved
    site.pages[IMAGE] = PNG
    assert site.run()["external"]["complete"]
    assert site.visited[-2:] == [IMAGE, OTHER]


def test_cancelling_an_inflight_picture_preserves_cursor_and_revokes_changed_shared_bytes(site, monkeypatch):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[A] = article(f'甲<img src="{IMAGE}"><img src="{OTHER}"><img src="{THIRD}">')
    site.pages[B] = article(f'乙<img src="{OTHER}">', "次篇")
    site.pages[OTHER] = site.pages[THIRD] = PNG
    site.run()
    saved, head = site.cache.read_bytes(), site.repo.head().active
    a, b = site.leaf(), site.leaf(B)
    site.pages[OTHER] = PNG + b"changed"
    cancelled = False
    prepare = external.assets.prepare

    async def hold(repository, client, url, *args, **kwargs):
        nonlocal cancelled
        if url == IMAGE:
            with anyio.fail_after(2):
                await anyio.sleep_forever()
        result = await prepare(repository, client, url, *args, **kwargs)
        if url == OTHER:
            cancelled = True
        return result

    monkeypatch.setattr(external.assets, "prepare", hold)
    site.visited.clear()
    with pytest.raises(CancelledError):
        engine.run(site.repo, check=False, supplement=True, cancelled=lambda: cancelled, progress=lambda _: None)
    assert site.visited[-1] == OTHER and THIRD not in site.visited and B not in site.visited
    assert site.cache.read_bytes() == saved and site.repo.head().active == head
    assert not site.repo.has_blob(external.fingerprint(site.pages[OTHER]))
    assert {a, b} <= site.repo.snapshot().restrictions.keys()


@pytest.mark.parametrize("failure", [TimeoutError(), WechatWait("本次排队超时")])
def test_unavailable_transport_keeps_dated_pictures_without_refreshing_them(site, failure):
    site.pages[A] = article(f'甲<img src="{IMAGE}"><img src="{OTHER}">')
    site.pages[OTHER] = PNG + b"other"
    site.run()
    _legacy_approved_images(site.repo)
    path = site.leaf()
    before = site.repo.snapshot()
    site.clock += timedelta(days=1)
    site.pages[IMAGE] = failure
    result = site.run(limits=CrawlLimits(network_retries=0))["external"]
    assert not result["images"] and result["pending"] == 1 and not result["blocked"]
    assert site.visited[-2:] == [IMAGE, OTHER]
    current = site.repo.snapshot()
    assert current.checked_at[path] == before.checked_at[path]
    assert "共享图片摘录" in current.documents[path] and not current.restrictions
    assert site.repo.links()[path] == [IMAGE, OTHER]
    cursor = json.loads(site.cache.read_bytes())
    assert not cursor["retry"]
    if isinstance(failure, WechatWait):
        assert cursor["photos"] == {A: external._fingerprint(IMAGE)}


@pytest.mark.parametrize("failure", [500, TimeoutError(), WechatWait("本次排队超时")])
def test_temporary_image_gap_defers_later_pictures_but_not_the_next_article(site, failure):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[A] = article(f'甲<img src="{IMAGE}"><img src="{OTHER}"><img src="{THIRD}">')
    site.pages[IMAGE] = failure
    site.pages[OTHER] = PNG + b"other"
    site.pages[THIRD] = PNG + b"third"
    result = site.run(limits=CrawlLimits(network_retries=0))["external"]
    assert result["pending"] == 1 and not result["images"] and not result["blocked"]
    assert site.visited[3:] == [A, IMAGE, OTHER, B]
    path = site.leaf()
    assert not site.repo.links().get(path) and not site.repo.has_blob(external.fingerprint(site.pages[OTHER]))
    assert [gap["url"] for gap in site.repo.sources()[path]["missingAssets"]] == [IMAGE, OTHER, THIRD]
    cursor = json.loads(site.cache.read_bytes())
    first = IMAGE if isinstance(failure, WechatWait) else OTHER
    assert cursor["photos"] == {A: external._fingerprint(first)} and not cursor["retry"]
    site.repo = Repository(site.repo.path)
    site.pages[IMAGE] = PNG
    assert site.run()["external"]["complete"]
    assert site.visited[4] == first and site.repo.links()[path] == [IMAGE, OTHER, THIRD]
    assert not site.repo.sources()[path]["missingAssets"]


@pytest.mark.parametrize("failure", [404, 410, 500])
def test_permanent_picture_failure_cannot_starve_later_images(site, failure):
    site.pages[A] = article(f'甲<img src="{IMAGE}"><img src="{OTHER}"><img src="{THIRD}">')
    site.pages[IMAGE] = failure
    site.pages[OTHER] = PNG + b"other"
    site.pages[THIRD] = PNG + b"third"
    result = site.run()["external"]
    path = site.leaf()
    if failure == 500:
        assert result["images"] == 0 and THIRD not in site.visited
        site.run()
        assert site.visited[3:] == [OTHER, THIRD, IMAGE]
        assert not site.repo.sources()[path]["withdrawn"]
    else:
        assert result["images"] == 2 and site.visited[-3:] == [IMAGE, OTHER, THIRD]
        assert site.repo.sources()[path]["withdrawn"] == [IMAGE]
    assert site.repo.links()[path] == [OTHER, THIRD]


def test_alternating_temporary_failures_cannot_starve_buffered_images_across_restarts(site):
    urls = [IMAGE, OTHER, THIRD, FOURTH]
    site.pages[A] = article("甲" + "".join(f'<img src="{url}">' for url in urls))
    site.pages[IMAGE] = site.pages[THIRD] = 500
    site.pages[OTHER] = PNG + b"second"
    site.pages[FOURTH] = PNG + b"fourth"
    for first in (IMAGE, OTHER, FOURTH):
        site.repo = Repository(site.repo.path)
        result = site.run()["external"]
        assert site.visited[3] == first
        assert result["pending"] == 1 and not result["blocked"]
    path = site.leaf()
    assert site.repo.links()[path] == [OTHER, FOURTH]
    site.pages[IMAGE] = site.pages[THIRD] = PNG
    site.repo = Repository(site.repo.path)
    assert site.run()["external"]["complete"]
    assert site.repo.links()[path] == urls
    assert not json.loads(site.cache.read_bytes())["photos"]


def test_shared_image_between_failures_gets_its_own_turn_across_restarts(site):
    site.pages[TECHNICAL] = page(TECHNICAL, B, title="次篇")
    site.pages[B] = article(f'乙<img src="{OTHER}">', "次篇")
    site.pages[A] = article(f'甲<img src="{IMAGE}"><img src="{OTHER}"><img src="{THIRD}">')
    site.pages[IMAGE] = site.pages[THIRD] = 500
    site.pages[OTHER] = PNG + b"shared"
    for index, marker in enumerate((OTHER, IMAGE, OTHER)):
        site.repo = Repository(site.repo.path)
        report = site.run()["external"]
        assert report["pending"] == 1 and report["images"] == 1 and not report["blocked"]
        assert site.visited[2:5] == [B, OTHER, A] and site.visited.count(OTHER) == 1
        assert json.loads(site.cache.read_bytes())["photos"] == {A: external._fingerprint(marker)}
        assert site.repo.links()[site.leaf(B)] == [OTHER]
        assert site.repo.links().get(site.leaf(), []) == ([OTHER] if index else [])


def test_alternating_slow_rate_limits_prefer_untried_then_rotate_deferred_images(site, monkeypatch):
    urls = [IMAGE, OTHER, THIRD, FOURTH]
    site.pages[A] = article("甲" + "".join(f'<img src="{url}">' for url in urls))
    site.pages[IMAGE] = site.pages[THIRD] = 429
    site.pages[OTHER] = PNG + b"second"
    site.pages[FOURTH] = PNG + b"fourth"
    request = Fetcher._request

    async def slow_limit(fetcher, url, *args, **kwargs):
        result = await request(fetcher, url, *args, **kwargs)
        if result.status == 429:
            await anyio.sleep(0)  # The other request has already started before the 429 is known.
        return result

    monkeypatch.setattr(Fetcher, "_request", slow_limit)
    for index, first in enumerate((IMAGE, THIRD, FOURTH, OTHER)):
        site.repo = Repository(site.repo.path)
        report = site.run()["external"]
        assert report["pending"] == report["blocked"] == 1
        assert site.visited[3] == first
        if index < 2:
            assert site.visited[3:] == urls[index * 2:index * 2 + 2]
            assert not site.repo.links().get(site.leaf())
        cursor = json.loads(site.cache.read_bytes())
        assert len(cursor["retry"]) == 1
        assert next(iter(cursor["retry"].values())) == int(site.clock.timestamp()) + 900
        site.clock += timedelta(seconds=901)
    assert site.repo.links()[site.leaf()] == [OTHER, FOURTH]
    site.pages[IMAGE] = site.pages[THIRD] = PNG
    site.repo = Repository(site.repo.path)
    assert site.run()["external"]["complete"]
    assert site.repo.links()[site.leaf()] == urls


@pytest.mark.parametrize("mode", ["new", "changed", "collected-first"])
def test_shared_success_cannot_jump_a_gap_in_another_article(site, mode):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[A] = article(f'甲<img src="{IMAGE}"><img src="{OTHER}">')
    site.pages[B] = article(f'乙<img src="{OTHER}">', "次篇")
    if mode == "collected-first":
        site.pages[TECHNICAL] = page(TECHNICAL, B, title="次篇")
    if mode == "changed":
        site.pages[OTHER] = PNG + b"old"
        site.run()
        _legacy_approved_images(site.repo)
        old = site.repo.snapshot()
    site.pages[IMAGE] = 500
    site.pages[OTHER] = PNG + b"new"
    report = site.run()["external"]
    a, b = site.leaf(), site.leaf(B)
    assert report["images"] == report["pending"] == 1
    assert site.repo.links()[b] == [OTHER] and not site.repo.links().get(a)
    assert [gap["url"] for gap in site.repo.sources()[a]["missingAssets"]] == [IMAGE, OTHER]
    assert not site.repo.sources()[b]["missingAssets"]
    assert "bodyCheckedAt" not in site.repo.sources()[a]
    if mode == "changed":
        assert {a, b} <= site.repo.snapshot(old.version).restrictions.keys()
        assert all("附图摘录" not in site.repo.snapshot().documents[path] for path in (a, b))
    site.pages[IMAGE] = PNG
    site.repo = Repository(site.repo.path)
    assert site.run()["external"]["complete"]
    assert site.repo.links()[a] == [IMAGE, OTHER]


def test_later_owner_can_fill_the_gap_and_its_deferred_sibling_together(site):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[A] = article(f'甲<img src="{IMAGE}"><img src="{OTHER}">')
    site.pages[B] = article(f'乙<img src="{OTHER}"><img src="{IMAGE}">', "次篇")
    site.pages[IMAGE] = [500, PNG]
    site.pages[OTHER] = PNG + b"other"
    report = site.run()["external"]
    assert report["complete"] and report["images"] == 2
    assert site.repo.links()[site.leaf()] == [IMAGE, OTHER]
    assert site.repo.links()[site.leaf(B)] == [OTHER, IMAGE]
    assert not json.loads(site.cache.read_bytes())["photos"]


@pytest.mark.parametrize("later", [404, 410, PNG + b"changed"])
@pytest.mark.parametrize("change", ["membership", "membership-buffered", "another-picture"])
def test_later_observation_of_shared_bytes_supersedes_early_borrowed_review(site, later, change):
    site.pages[REVIEW] = page(REVIEW, count=2)
    # Only a picture accepted before the temporary failure can supply evidence
    # once the shared image has invalidated the previous article.
    images = (OTHER, IMAGE) if change == "membership" else (IMAGE, OTHER)
    site.pages[A] = article("".join(f'<img data-src="{u}">' for u in images) + "甲")
    site.pages[B] = article(f'<img data-src="{IMAGE}">乙', "次篇")
    site.pages[OTHER] = PNG + b"other"
    site.run()
    _legacy_approved_images(site.repo)
    a, b = site.leaf(), site.leaf(B)
    previous = site.repo.snapshot()
    assert all("共享图片摘录" in previous.documents[path] for path in (a, b))
    if change.startswith("membership"):
        del site.feeds["技术支持"]
    else:
        site.pages[OTHER] = PNG + b"updated"
    site.pages[IMAGE] = [500, later]
    assert site.run()["candidate"]
    assert site.visited.count(IMAGE) == 2
    assert {a, b} <= site.repo.snapshot(previous.version).restrictions.keys()
    current = site.repo.snapshot()
    for path in (a, b):
        assert "共享图片摘录" not in current.documents[path]
        assert not any(row["url"] == IMAGE for row in site.repo.sources()[path].get("reviewedFacts", []))
        assert path not in current.restrictions
        if isinstance(later, int):
            assert IMAGE not in current.documents[path] and IMAGE not in site.repo.links().get(path, [])
        else:
            assert IMAGE in site.repo.links()[path]
            assert site.repo.assets()[IMAGE]["sha256"] == external.fingerprint(later)
    assert ("附图摘录" in current.documents[a]) == (change == "membership")


def test_later_shared_image_succeeds_for_first_seen_article_without_legacy_bindings(site):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[A] = article(f'<img data-src="{IMAGE}">甲')
    site.pages[B] = article(f'<img data-src="{IMAGE}">乙', "次篇")
    site.pages[IMAGE] = [500, PNG]
    rep = site.run()["external"]
    assert rep["complete"] and rep["images"] == 1 and not rep["pending"]
    assert all(site.repo.links()[site.leaf(k)] == [IMAGE] for k in (A, B))


@pytest.mark.parametrize("conflict", ["date", "title"])
@pytest.mark.parametrize("existing", [False, True])
def test_conflict_between_albums_withholds_all_citations_until_reconciled(site, conflict, existing):
    site.pages[REVIEW] = page(REVIEW, count=2)
    if existing:
        site.run()
        first, path = site.repo.head().active, site.leaf()
    if conflict == "date":
        site.pages[REVIEW] = site.pages[REVIEW].replace(b"1790754382", b"1790954382")
    else:
        site.pages[REVIEW] = page(REVIEW, count=2, title="争议标题")
    report = site.run()["external"]
    assert not report["complete"] and report["pending"] == 1 and A not in site.visited
    assert "多专辑" in report["issues"][0]["reason"]
    catalog = "SocialMedia/ProductReviews/index.md"
    other = "ServiceSupport/TechnicalSupport/index.md"
    if existing:
        assert {catalog, other, path} <= site.repo.snapshot(first).restrictions.keys()
    current = build_snapshot(site.repo.snapshot())
    assert all("首篇" not in doc.body and "争议标题" not in doc.body and wx.endpoint(A) not in doc.body
               for doc in current.documents)
    assert any("次篇" in doc.body for doc in current.documents if doc.relative_path == catalog)
    assert site.repo.sources()[catalog]["facts"]["members"] == [B]
    assert site.run()["candidate"] is None
    site.pages[REVIEW] = page(REVIEW, count=2)
    assert site.run()["external"]["complete"]
    assert all(item not in site.repo.snapshot().restrictions for item in (catalog, other, site.leaf()))
    assert wx.endpoint(A) in site.repo.snapshot().documents[catalog]
    assert "正文" in site.repo.snapshot().documents[site.leaf()]


def test_image_html_challenge_keeps_only_dated_review_and_marks_pending(site):
    site.pages[A] = article(f'<img data-src="{IMAGE}">正文')
    site.run()
    _legacy_approved_images(site.repo)
    path = site.leaf()
    previous = site.repo.snapshot()
    site.clock += timedelta(days=1)
    site.pages[IMAGE] = b'<html><div id="js_verify">Verify</div></html>'
    result = site.run()
    assert not result["candidate"] and result["external"]["blocked"] == 1
    assert "人工验证" in result["external"]["issues"][0]["reason"]
    current = site.repo.snapshot()
    assert path not in current.restrictions and path in current.warnings
    assert "共享图片摘录" in current.documents[path]
    assert current.checked_at.get(path) == previous.checked_at.get(path)
    assert site.repo.links()[path] == [IMAGE]


def _retry_image(site, approved=True):
    site.pages[A] = article(f'<img data-src="{IMAGE}">正文')
    site.run()
    if approved:
        _legacy_approved_images(site.repo)
    else:
        site.repo.vision_model = "offline"
        image = reviews.next_image(site.repo, "offline")
        reviews.submit_image(site.repo, image, "offline", "待核的原图摘录")
    row, = reviews.listing(site.repo)["items"]
    site.clock += timedelta(days=1)
    site.pages[IMAGE] = TimeoutError()
    assert site.run(limits=CrawlLimits(network_retries=0))["external"]["pending"] == 1
    return site.leaf(), row


@pytest.mark.parametrize("approved", [True, False])
def test_picture_retry_only_preserves_a_revocable_dated_transcript(site, approved):
    from vastarmorai_service_manager.materials_sync import catalog, preview_store
    from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake

    path, row = _retry_image(site, approved)
    repo = site.repo
    snapshot = repo.snapshot()
    assert (row["text"] in snapshot.documents[path]) == approved
    assert IMAGE not in snapshot.official_sources[path].get("available", {})
    assert not preview_store.targets(Intake(repo), snapshot.head.revision, "offline")
    assert reviews.next_image(repo, "offline") is None
    if not approved:
        assert not reviews.listing(repo)["items"]
        with pytest.raises(catalog.StaleRevision):
            reviews.validate(repo, **_request(repo, "approve", row["id"]))
        return
    assert reviews.listing(repo)["items"] == [row]
    assert _publish(repo, _request(repo, "approve", row["id"])) is None
    assert _publish(repo, _request(repo, "revoke", row["id"]))
    assert row["text"] not in repo.snapshot().documents[path]
    site.pages[IMAGE] = PNG
    site.run()
    assert row["text"] not in repo.snapshot().documents[path]


@pytest.mark.parametrize("change", [
    "owner", "article", "image", "withdrawn", "automatic", "safety", "hold", "unconfirmed", "receipt",
])
def test_dated_transcript_is_scoped_to_the_original_manual_decision(site, change):
    path, row = _retry_image(site)
    raw = site.repo.snapshot().documents[path]
    source = site.repo.sources()[path]
    assert row["text"] in raw
    links = {IMAGE: row["sha256"]}
    if change == "owner":
        source["identityKey"] = "wechat:" + B
    elif change == "article":
        source["fingerprint"] = "f" * 64
    elif change == "image":
        links[IMAGE] = "b" * 64
    elif change == "withdrawn":
        source["withdrawn"] = [IMAGE]
    elif change == "automatic":
        source["reviewedFacts"][0]["automatic"] = True
    elif change == "safety":
        source["understanding"] = {"fragments": [{"sha256": row["sha256"], "safety": "blocked"}]}
    elif change == "hold":
        source["summaryDisposition"] = {"_holds": [
            {"url": IMAGE, "sha256": row["sha256"], "location": "图片 总览", "safety": "unknown"},
        ]}
    elif change == "unconfirmed":
        source["reviewedFacts"][0]["status"] = "pending"
    else:
        source["missingAssets"][0].pop("datedReview")
    public, copy = official_copies.publication(path, raw, source, links)
    assert row["text"] not in public and not copy and not source["available"]


@pytest.mark.parametrize("failure", ["home", "menu", "budget"])
def test_missing_entry_evidence_never_advances_body_attempt_or_writes_preview(site, monkeypatch, failure):
    site.run()
    path = site.leaf()
    prior = site.repo.sources()[path]
    site.clock += timedelta(days=1)
    if failure == "home":
        async def down(self, url, **_):
            return Response(url, 404, {}, b"")
        monkeypatch.setattr(Fetcher, "get", down)
    elif failure == "menu":
        monkeypatch.setattr(adapters, "parse_page", lambda *_: adapters.Page(()))
    else:
        site.pages[A] = BudgetExceeded("无余量")

    async def preview():
        crawl = engine._Round(site.repo, True, lambda _: None)
        async with Fetcher(lambda: False) as fetcher:
            await external.supplement(crawl, fetcher)
            batch = await external.collect(crawl, fetcher)
            assert batch.sources[path]["warning"]

    anyio.run(preview)
    assert site.repo.sources()[path] == prior
    result = site.run()
    assert not result["external"]["complete"]
    now = site.repo.sources()[path]
    assert site.repo.snapshot().warnings[path] and path not in site.repo.snapshot().restrictions
    assert now["lastAttemptAt"] == prior["lastAttemptAt"]
    assert now["checkedAt"] == prior["checkedAt"] and now["verifiedDate"] == prior["verifiedDate"]


@pytest.mark.parametrize("code", [404, 410])
def test_album_withdrawal_removes_only_that_scope_across_export_rollback_and_recovery(site, code):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.run()
    first = site.repo.head().active
    shared, single = site.leaf(), site.leaf(B)
    catalog = "SocialMedia/ProductReviews/index.md"
    site.pages[REVIEW] = code
    result = site.run()
    assert not result["external"]["complete"] and result["external"]["pending"] == 0
    assert "首页已撤下" in result["external"]["issues"][0]["reason"]
    assert A in site.visited and B not in site.visited
    archive = site.repo.path.with_name("withdrawn.sqlite3")
    backup.export_database(site.repo.path, archive, version=first)
    active = site.repo.snapshot()
    site.repo.rollback(first)
    for snapshot in (active, database.snapshot(archive), site.repo.snapshot()):
        assert {catalog, single} <= snapshot.restrictions.keys()
        assert shared not in snapshot.restrictions
        doc = next(d for d in build_snapshot(snapshot).documents if d.relative_path == shared)
        assert _in_category(doc, "ServiceSupport") and not _in_category(doc, "SocialMedia")
        assert wx.endpoint(REVIEW) not in doc.metadata["related_urls"] and "正文" in doc.body
    site.pages[REVIEW] = page(REVIEW, count=2)
    assert site.run()["candidate"]
    snapshot = site.repo.snapshot()
    assert not {catalog, single, shared} & snapshot.restrictions.keys()
    assert wx.endpoint(REVIEW) in snapshot.documents[shared] and "文字" in snapshot.documents[single]
    assert site.run()["candidate"] is None
    assert {catalog, single} <= site.repo.snapshot(first).restrictions.keys()


@pytest.mark.parametrize("failure", [404, 410, 500, TimeoutError(), b'{"base_resp":{"ret":-1}}'])
def test_missing_continuation_is_not_an_album_withdrawal(site, failure):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.run()
    site.pages["tail"] = failure
    result = site.run(limits=CrawlLimits(network_retries=0))
    assert not result["external"]["complete"] and result["external"]["pending"] == 1
    assert not result["external"]["blocked"] and A in site.visited
    assert not result["candidate"]
    snapshot = site.repo.snapshot()
    assert not snapshot.restrictions and site.leaf(B) in snapshot.warnings
    assert wx.endpoint(REVIEW) in snapshot.documents[site.leaf()]


def test_changed_catalog_only_document_is_blocked_before_detail_and_if_new_rows_all_disputed(site, monkeypatch):
    del site.feeds["技术支持"]
    site.pages[A] = 500
    site.run()
    first = site.repo.head().active
    catalog = "SocialMedia/ProductReviews/index.md"
    assert "首篇" in site.repo.snapshot().documents[catalog]
    assert not any(row.get("wechatIdentity") for row in site.repo.sources().values())
    site.pages[REVIEW] = page(REVIEW, key=B, title="新链接")

    async def cancel(batch, entry):
        assert catalog in site.repo.snapshot(first).restrictions
        raise CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(external.Batch, "_article", cancel)
        with pytest.raises(CancelledError):
            site.run()
    assert not site.run()["external"]["complete"]
    snapshot = site.repo.snapshot()
    assert catalog in snapshot.restrictions
    assert not any("首篇" in doc.body for doc in build_snapshot(snapshot).documents)
    site.pages[REVIEW] = page(REVIEW)
    site.pages[A] = article()
    assert site.run()["candidate"]
    assert catalog not in site.repo.snapshot().restrictions
    assert site.run()["candidate"] is None


def test_changed_article_gets_a_bounded_priority_turn_with_one_request_left(site):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.run()
    site.pages["tail"] = tail().replace(b"1790754382", b"1790954382")
    site.pages[B] = article("新日期", "次篇").replace(b"1790754382", b"1790954382")
    site.pages[A] = BudgetExceeded("无余量")
    site.run()
    assert site.visited[-2:] == [B, A]
    assert "新日期" in site.repo.snapshot().documents[site.leaf(B)]
    site.pages["tail"] = tail()
    site.pages[A] = article("普通更新")
    site.pages[B] = BudgetExceeded("无余量")
    site.run()
    assert site.visited[-2:] == [A, B]
    assert "普通更新" in site.repo.snapshot().documents[site.leaf(A)]


@pytest.mark.parametrize("response", [article(), 302])
def test_unrelated_new_menu_cannot_keep_a_membership_removed_by_a_complete_album(site, response):
    site.run()
    path = site.leaf()
    first = site.repo.head().active
    site.repo.activate(site.repo.stage(first, {"AboutVASTARMOR/index.md": SEED + "次版"}), first)
    site.clock += timedelta(days=1)
    site.feeds["新栏目"] = B
    site.pages[REVIEW] = page(REVIEW, key=B, title="次篇")
    site.pages[A] = response
    report = site.run()
    assert any("未识别微信栏目" in issue["reason"] for issue in report["external"]["issues"])
    current = site.repo.snapshot()
    assert (path in current.warnings) == (response == 302)
    archived = site.repo.path.with_name("before-detachment.sqlite3")
    backup.export_database(site.repo.path, archived, version=first)
    snapshots = [site.repo.snapshot(v) for v in site.repo.confirmed_versions()]
    site.repo.rollback(first)
    for snapshot in [*snapshots, database.snapshot(archived), site.repo.snapshot()]:
        doc = next(d for d in build_snapshot(snapshot).documents if d.relative_path == path)
        assert _in_category(doc, "ServiceSupport") and not _in_category(doc, "SocialMedia")
        assert "正文" in doc.body and doc.metadata["related_urls"] == [wx.endpoint(TECHNICAL)]
        if response == 302:
            assert str(doc.metadata["verified_at"]) == "2026-12-21"


def test_partial_menu_retains_only_its_dependent_historical_membership(site, monkeypatch):
    site.run()
    path = site.leaf()
    site.clock += timedelta(days=1)
    site.pages[REVIEW] = page(REVIEW, key=B, title="次篇")
    parse = adapters.parse_page

    def incomplete(url, body):
        records = parse(url, body).records
        return adapters.Page(tuple(r for r in records if r.key != "catalog:support"))

    monkeypatch.setattr(adapters, "parse_page", incomplete)
    site.run()
    snapshot = site.repo.snapshot()
    assert A not in site.visited and path in snapshot.warnings
    doc = next(d for d in build_snapshot(snapshot).documents if d.relative_path == path)
    assert doc.metadata["related_urls"] == [wx.endpoint(TECHNICAL)]
    assert _in_category(doc, "ServiceSupport") and not _in_category(doc, "SocialMedia")
    assert doc.metadata["verified_at"] == "2026-12-21"


def test_failed_album_keeps_its_prior_membership_date_and_warning_until_recovery(site):
    site.run()
    path = site.leaf()
    site.clock += timedelta(days=1)
    site.pages[TECHNICAL] = 500
    assert site.run()["candidate"] is None
    snapshot = site.repo.snapshot()
    assert all(word in snapshot.warnings[path] for word in ("归属", "技术支持", "2026-12-21"))
    assert snapshot.checked_at[path] == "2026-12-22"
    assert wx.endpoint(TECHNICAL) in snapshot.documents[path]
    site.pages[TECHNICAL] = page(TECHNICAL)
    assert not site.run()["candidate"]
    assert path not in site.repo.snapshot().warnings and site.repo.snapshot().checked_at[path] == "2026-12-22"


def test_unrelated_unknown_entry_does_not_keep_a_fully_detached_article(site):
    site.run()
    path = site.leaf()
    site.feeds["新栏目"] = A
    for album in (REVIEW, TECHNICAL):
        site.pages[album] = page(album, key=B, title="次篇")
    site.run()
    assert all(path in site.repo.snapshot(v).restrictions for v in site.repo.confirmed_versions()
               if path in site.repo.snapshot(v).documents)


def test_image_budget_exhaustion_records_unattempted_images_and_retries_them(site):
    site.pages[A] = article(f'<img data-src="{IMAGE}"><img data-src="{OTHER}">甲')
    site.pages[IMAGE] = BudgetExceeded("无余量")
    site.pages[OTHER] = PNG
    assert site.run()["external"]["pending"] == 1
    path = site.leaf()
    gaps = site.repo.sources()[path]["missingAssets"]
    assert [g["url"] for g in gaps] == [IMAGE, OTHER]
    assert OTHER not in site.visited and "预算" in gaps[1]["reason"]
    site.pages[IMAGE] = PNG
    assert site.run()["external"]["complete"]
    assert site.repo.links()[path] == [IMAGE, OTHER]
    assert not site.repo.sources()[path]["missingAssets"]


def test_budget_used_by_last_body_resumes_its_unsent_pictures_across_restarts(site):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[B] = article(f'乙<img src="{IMAGE}"><img src="{OTHER}">', "次篇")
    site.pages[OTHER] = PNG + b"other"
    site.limit = 5  # Three album requests, then two bodies or one body and one picture.
    for expected, marker in (([A, B], IMAGE), ([B, IMAGE], OTHER), ([A, B], OTHER), ([B, OTHER], IMAGE)):
        site.repo = Repository(site.repo.path)
        result = site.run()["external"]
        assert site.visited[3:] == expected and not result["complete"]
        cursor = json.loads(site.cache.read_bytes())
        assert cursor["next"] == (B if expected == [A, B] else A)
        assert cursor["photos"] == {B: external._fingerprint(marker)}
    assert site.repo.links()[site.leaf(B)] == [IMAGE, OTHER]
    site.limit = None
    assert site.run()["external"]["complete"]
    assert not json.loads(site.cache.read_bytes())["photos"]


def test_budget_for_only_one_body_keeps_rotating_even_without_a_picture_request(site):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[A] = article(f'甲<img src="{IMAGE}">')
    site.pages[B] = article(f'乙<img src="{OTHER}">', "次篇")
    site.pages[OTHER] = PNG + b"other"
    site.limit = 4
    for first in (A, B, A, B):
        site.repo = Repository(site.repo.path)
        assert not site.run()["external"]["complete"]
        assert site.visited[3:] == [first]
    assert set(json.loads(site.cache.read_bytes())["photos"]) == {A, B}


def test_photos_resume_across_articles_after_cancellation_and_four_budget_limited_rounds(site):
    other_images = [url.replace("640", "800") for url in (IMAGE, OTHER)]
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[OTHER] = PNG
    site.pages.update({url: PNG for url in other_images})
    site.pages[A] = article(f'甲<img data-src="{IMAGE}"><img data-src="{OTHER}">')
    site.pages[B] = article(f'乙<img data-src="{other_images[0]}"><img data-src="{other_images[1]}">', "次篇")
    site.limit = 5  # Three album requests, one article and one picture.
    sequence = [(A, IMAGE), (B, other_images[0]), (A, OTHER), (B, other_images[1])]
    for index, (key, photo) in enumerate(sequence):
        site.repo = Repository(site.repo.path)
        if index == 2:
            saved = site.cache.read_bytes()
            assert set(json.loads(saved)["photos"]) == {A, B}
            site.pages[photo] = CancelledError()
            with pytest.raises(CancelledError):
                site.run()
            assert site.cache.read_bytes() == saved
            site.pages[photo] = PNG
            site.repo = Repository(site.repo.path)
        assert not site.run()["external"]["complete"]
        assert site.visited[-2:] == [key, photo]
    assert site.repo.links()[site.leaf()] == [IMAGE, OTHER]
    assert site.repo.links()[site.leaf(B)] == other_images
    site.limit = None
    assert site.run()["external"]["complete"]
    assert json.loads(site.cache.read_bytes())["photos"] == {}


def test_photos_drop_detached_articles_and_outdated_image_markers(site):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[A] = article(f'甲<img data-src="{IMAGE}">')
    site.pages[B] = article(f'乙<img data-src="{OTHER}">', "次篇")
    site.pages[IMAGE] = site.pages[OTHER] = 302
    site.run()
    assert set(json.loads(site.cache.read_bytes())["photos"]) == {A}
    assert B not in site.visited
    site.run()
    assert A not in site.visited
    assert set(json.loads(site.cache.read_bytes())["photos"]) == {A, B}
    site.pages[REVIEW] = page(REVIEW)
    site.pages[A] = article("不再附图")
    site.run()
    assert json.loads(site.cache.read_bytes())["photos"] == {}


def test_long_album_cannot_starve_short_album_on_continuation_budget_failure(site):
    site.pages[TECHNICAL] = page(TECHNICAL, count=2)
    site.limit = 1
    for root in (TECHNICAL, REVIEW, TECHNICAL, REVIEW):
        site.repo = Repository(site.repo.path)
        if root == REVIEW:
            prior = site.cache.read_bytes()
            site.pages[root] = CancelledError()
            with pytest.raises(CancelledError):
                site.run()
            assert prior == site.cache.read_bytes()
            site.pages[root] = page(REVIEW)
        report = site.run()["external"]
        assert site.visited == [root]
        assert report["albums"] == int(root == REVIEW)
    assert "SocialMedia/ProductReviews/index.md" in site.repo.snapshot().documents
    site.limit = None
    assert site.run()["external"]["complete"]


def test_membership_warning_uses_the_verified_roster_date_independently_of_body(site):
    site.run()
    path = site.leaf()
    site.clock += timedelta(days=1)
    site.pages[A] = 500
    site.run()
    assert site.repo.snapshot().checked_at[path] == "2026-12-21"
    site.clock += timedelta(days=1)
    site.pages[A] = article("更新后正文")
    site.pages[REVIEW] = 500
    site.run()
    snapshot = site.repo.snapshot()
    assert all(word in snapshot.warnings[path] for word in ("产品评测", "2026-12-22"))
    assert "技术支持" not in snapshot.warnings[path] and "更新后正文" in snapshot.documents[path]
    assert snapshot.checked_at[path] == "2026-12-23"
    site.clock += timedelta(days=1)
    site.pages[A] = 500
    site.run()
    snapshot = site.repo.snapshot()
    assert snapshot.checked_at[path] == "2026-12-23"
    assert "2026-12-22" in snapshot.warnings[path] and "正文" in snapshot.warnings[path]
    assert "bodyCheckedAt" not in site.repo.sources()[path]


def test_membership_without_a_dated_roster_does_not_borrow_the_body_date(site):
    site.run()
    path = site.leaf()
    parent = site.repo.head().active
    site.repo.activate(site.repo.stage(parent, {"ServiceSupport/TechnicalSupport/index.md": None}), parent)
    site.clock += timedelta(days=1)
    site.pages[TECHNICAL] = 500
    site.run()
    snapshot = site.repo.snapshot()
    assert "技术支持" in snapshot.warnings[path] and "日期未知" in snapshot.warnings[path]
    assert "2026-12-21" not in snapshot.warnings[path] and snapshot.checked_at[path] == "2026-12-22"


@pytest.mark.parametrize("failure", ["home", "menu"])
def test_homepage_outage_keeps_separate_album_dates_until_recovery(site, monkeypatch, failure):
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.run()
    path, detached = site.leaf(), site.leaf(B)
    site.pages[REVIEW] = page(REVIEW)
    site.run()
    site.clock += timedelta(days=1)
    site.pages[TECHNICAL] = 500
    site.pages[A] = article("已核验的新正文")
    site.run()
    before = site.repo.snapshot()
    assert detached in before.restrictions and path not in before.restrictions
    assert "技术支持" in before.warnings[path] and "2026-12-21" in before.warnings[path]
    assert before.checked_at[path] == "2026-12-22"
    progress = site.cache.read_bytes()
    site.clock += timedelta(days=1)
    with monkeypatch.context() as patch:
        if failure == "home":
            async def down(self, url, **_):
                return Response(url, 404, {}, b"")
            patch.setattr(Fetcher, "get", down)
        else:
            patch.setattr(adapters, "parse_page", lambda *_: adapters.Page(()))
        for _ in range(2):
            report = site.run()["external"]
            assert not report["complete"] and not site.visited
            snapshot = site.repo.snapshot()
            warning = snapshot.warnings[path]
            assert warning.count("技术支持") == 1 and "技术支持」归属本轮未能核验，上次核验日期为 2026-12-21" in warning
            assert warning.count("产品评测") == 1 and "产品评测」归属本轮未能核验，上次核验日期为 2026-12-22" in warning
            assert "正文" in warning and snapshot.restrictions == before.restrictions
            assert snapshot.checked_at[path] == snapshot.attempted_at[path] == "2026-12-22"
            assert site.cache.read_bytes() == progress
    site.pages[TECHNICAL] = page(TECHNICAL)
    assert site.run()["external"]["complete"]
    current = site.repo.snapshot()
    assert path not in current.warnings and current.checked_at[path] == "2026-12-23"
    assert current.restrictions == before.restrictions


def test_issue_count_includes_hidden_details(site):
    site.feeds.update({f"未知栏目{i}": B for i in range(105)})
    report = site.run()["external"]
    assert not report["complete"] and report["issueCount"] == 105
    assert len(report["issues"]) == 100
    assert "未知栏目99" in report["issues"][-1]["reason"]
    site.feeds = {"技术支持": TECHNICAL, "产品评测": REVIEW}
    assert site.run()["external"]["issueCount"] == 0


@pytest.fixture
def dated_album(site, monkeypatch):
    """Exercise the actual homepage parser, archived menu and MCP latest-publication path."""
    site.home = f"""<html><body>
      <div class="header"><ul>
        <li><a href="/service/">服务支持</a><dl><dd><a href="{escape(wx.endpoint(TECHNICAL))}">技术支持</a></dd></dl></li>
        <li><a href="/media/">社群媒体</a><dl><dd><a href="{escape(wx.endpoint(REVIEW))}">产品评测</a></dd></dl></li>
      </ul></div>
      <div class="hoem-banner"><a href="/brand/"><img src="/static/top.png"></a></div>
      <div class="footer"><div class="haoma">400-000-0000</div>
        <div class="code_box"><div><img src="/static/code.png"><div class="txt">二维码</div></div></div>
      </div></body></html>""".encode()
    monkeypatch.setattr(adapters, "parse_page", site.parse_page)
    menu = next(r for r in adapters.parse_page(ORIGIN + "/", site.home).records if r.key == "catalog:media")
    raw = render(menu.path, menu, None, {}, "2026-12-21", [], "").raw
    site.repo.activate(site.repo.stage(1, {menu.path: raw}), 1)
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[A] = article("较新的评测正文")
    site.pages[B] = article("较早的评测正文", "次篇")
    for key in ("tail", B):
        site.pages[key] = site.pages[key].replace(b"1790754382", b"1790554382")
    return site


def _search(repo, query="官方微信 产品评测 最新一篇文章 正文 核验日期"):
    reader = DatabaseIndex(MaterialSettings(repo.path.parent, 8, 10, 4096, 16000, database=repo.path))
    return reader.search("SocialMedia", query)


def _assert_partial_album(repo):
    result = _search(repo)
    assert not result["results"] and "无法确认" in result["safeAnswer"]
    assert "较早的评测正文" in str(_search(repo, "次篇"))
    assert "目录" in repo.snapshot().warnings["SocialMedia/ProductReviews/index.md"]


@pytest.mark.parametrize("reason", ["conflict", "withdrawn"])
def test_partial_album_cannot_promote_an_older_member_to_latest(dated_album, reason):
    site = dated_album
    if reason == "conflict":
        site.pages[TECHNICAL] = page(TECHNICAL, title="不一致的标题")
    else:
        site.pages[A] = 410
    assert not site.run()["external"]["complete"]
    _assert_partial_album(site.repo)
    first = site.repo.head().active
    site.repo = Repository(site.repo.path)
    site.repo.initialize(site.repo.path.parent / "seed")
    site.clock += timedelta(days=1)
    assert site.run()["candidate"] is None
    _assert_partial_album(site.repo)
    # A transient failure cannot resolve a previous conflict or withdrawal.
    site.pages[TECHNICAL] = page(TECHNICAL)
    site.pages[A] = 500
    assert site.run()["candidate"] is None
    _assert_partial_album(site.repo)
    for name, version in (("edition", first), ("complete", None)):
        copy = Repository(site.repo.path.with_name(name + ".sqlite3"))
        backup.export_database(site.repo.path, copy.path, version=version)
        localize(copy.path)
        copy.initialize(site.repo.path.parent / "seed")
        _assert_partial_album(copy)
    site.pages[A] = article("较新的评测正文")
    assert site.run()["external"]["complete"]
    assert "较新的评测正文" in _search(site.repo)["results"][0]["content"]
    assert "SocialMedia/ProductReviews/index.md" not in site.repo.snapshot().warnings
    site.repo.rollback(first)
    _assert_partial_album(site.repo)


def test_matching_visible_album_digest_does_not_imply_roster_completeness(dated_album):
    site = dated_album
    catalog = "SocialMedia/ProductReviews/index.md"
    # B really is the only entry until A is added to this album.
    only_b = page(REVIEW, key=B, title="次篇").replace(b"1790754382", b"1790554382")
    site.pages[REVIEW] = only_b
    site.run()
    first = site.repo.head().active
    digest = site.repo.sources()[catalog]["fingerprint"]
    assert "较早的评测正文" in _search(site.repo)["results"][0]["content"]
    site.pages[REVIEW] = page(REVIEW, count=2)
    site.pages[TECHNICAL] = page(TECHNICAL, title="标题冲突")
    site.run()
    assert site.repo.sources()[catalog]["fingerprint"] == digest
    assert catalog in site.repo.snapshot(first).restrictions
    _assert_partial_album(site.repo)
    assert not site.run()["candidate"]
    _assert_partial_album(site.repo)
    site.pages[REVIEW] = only_b
    site.pages[TECHNICAL] = page(TECHNICAL)
    site.run()
    assert site.repo.sources()[catalog]["fingerprint"] == digest
    assert catalog not in site.repo.snapshot().warnings
    assert "较早的评测正文" in _search(site.repo)["results"][0]["content"]


def test_legacy_filtered_album_is_limited_even_on_repeated_unchanged_refresh(dated_album):
    site = dated_album
    catalog = "SocialMedia/ProductReviews/index.md"
    site.pages[TECHNICAL] = page(TECHNICAL, title="标题冲突")
    site.run()
    old = site.repo.sources()[catalog]
    old.pop("warning")
    old.pop("excludedMembers")
    parent = site.repo.head().active
    previous = site.repo.stage(parent, {catalog: site.repo.snapshot().documents[catalog]}, sources={catalog: old})
    site.repo.activate(previous, parent)
    # An imported older version can be queried before its first local sync.
    _assert_partial_album(site.repo)
    site.run()
    _assert_partial_album(site.repo)
    assert catalog in site.repo.snapshot(previous).restrictions
    site.repo.rollback(previous)
    result = _search(site.repo)
    assert not result["results"] and "无法确认" in result["safeAnswer"]
    assert "较早的评测正文" in str(_search(site.repo, "次篇"))


def _assert_no_article_link(repo, key=A):
    result = _search(repo)
    assert not result["results"] and wx.endpoint(key) not in str(result)
    for doc in build_snapshot(repo.snapshot()).documents:
        assert wx.endpoint(key) not in doc.body
        assert wx.endpoint(key) not in doc.metadata.get("related_urls", ())


def test_empty_filtered_album_keeps_withdrawal_after_retry_and_restart(dated_album):
    site = dated_album
    site.pages[REVIEW] = page(REVIEW)
    site.pages[A] = 410
    assert not site.run()["external"]["complete"]
    _assert_no_article_link(site.repo)
    site.repo = Repository(site.repo.path)
    site.repo.initialize(site.repo.path.parent / "seed")
    site.pages[A] = 500
    assert not site.run()["external"]["complete"]
    _assert_no_article_link(site.repo)
    assert site.repo.withdrawn() == {wx.endpoint(A)}
    original = site.repo
    for name, version in (("edition", original.head().active), ("complete", None)):
        site.repo = Repository(original.path.with_name(name + ".sqlite3"))
        backup.export_database(original.path, site.repo.path, version=version)
        localize(site.repo.path)
        site.repo.initialize(original.path.parent / "seed")
        assert site.repo.withdrawn() == {wx.endpoint(A)}
        assert not site.run()["external"]["complete"]
        _assert_no_article_link(site.repo)
    site.repo = original
    site.pages[A] = article("重新核验正文")
    assert site.run()["external"]["complete"]
    assert "重新核验正文" in _search(site.repo)["results"][0]["content"]
    assert site.run()["candidate"] is None
    assert not site.repo.withdrawn()


def test_withdrawal_survives_removal_from_all_albums_and_unverified_republication(dated_album):
    site = dated_album
    site.pages[REVIEW] = page(REVIEW)
    site.pages[A] = 410
    site.run()
    first = site.repo.head().active
    for album in (REVIEW, TECHNICAL):
        site.pages[album] = page(album, key=B, title="次篇").replace(b"1790754382", b"1790554382")
    assert site.run()["external"]["complete"]
    assert "较早的评测正文" in _search(site.repo)["results"][0]["content"]
    assert A not in site.visited and site.repo.withdrawn() == {wx.endpoint(A)}
    site.pages[REVIEW] = page(REVIEW)
    site.pages[A] = 500
    assert not site.run()["external"]["complete"]
    _assert_no_article_link(site.repo)
    assert "较早的评测正文" in site.repo.snapshot().documents[site.leaf(B)]
    site.repo.rollback(first)
    assert not site.run()["external"]["complete"]
    _assert_no_article_link(site.repo)
    site.pages[A] = article("再次发布后已核验")
    assert site.run()["external"]["complete"]
    assert "再次发布后已核验" in _search(site.repo)["results"][0]["content"]


def test_empty_album_observations_ignore_preview_and_discarded_publication(dated_album):
    site = dated_album
    site.pages[REVIEW] = page(REVIEW)
    site.pages[A] = 410

    async def preview():
        crawl = engine._Round(site.repo, True, lambda _: None)
        async with Fetcher(lambda: False) as fetcher:
            return await external.supplement(crawl, fetcher)

    first = site.repo.head()
    assert not anyio.run(preview)["external"]["complete"]
    assert site.repo.head() == first and not site.repo.withdrawn()
    site.run()
    withdrawn = site.repo.head()
    site.pages[A] = article("未通过预加载的候选")
    assert anyio.run(preview)["external"]["complete"]
    assert site.repo.head() == withdrawn and site.repo.withdrawn() == {wx.endpoint(A)}
    report = engine.run(site.repo, check=False, supplement=True, cancelled=lambda: False, progress=lambda _: None)
    assert report["candidate"]
    site.repo.discard(report["candidate"])
    site.pages[A] = 500
    site.run()
    assert site.repo.withdrawn() == {wx.endpoint(A)}
    _assert_no_article_link(site.repo)


def test_withdrawal_blocks_republished_album_from_a_prior_edition_and_its_export(dated_album):
    site = dated_album
    site.pages[REVIEW] = page(REVIEW)
    site.run()
    first = site.repo.head().active
    site.repo.activate(site.repo.stage(first, {"AboutVASTARMOR/index.md": SEED + "附注"}), first)
    site.pages[A] = 410
    site.run()
    archive = Repository(site.repo.path.with_name("old.sqlite3"))
    backup.export_database(site.repo.path, archive.path, version=first)
    localize(archive.path)
    archive.initialize(site.repo.path.parent / "seed")
    site.repo.rollback(first)
    site.pages[A] = 500
    for repo in (site.repo, archive):
        site.repo = repo
        assert not site.run()["external"]["complete"]
        assert site.repo.withdrawn() == {wx.endpoint(A)}
        _assert_no_article_link(repo)
