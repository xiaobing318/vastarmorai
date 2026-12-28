"""Full synchronization rounds over an isolated store and replayed official layouts."""

from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock, get_ident

import anyio
import httpcore
import pytest

from vastarmorai_mcp_materials.database import snapshot
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_service_manager.materials_sync import adapters, assets, backup, engine, fetcher, originals
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.fetcher import BudgetExceeded, Fetcher, Response, target
from vastarmorai_service_manager.materials_sync.limits import CrawlLimits
from vastarmorai_service_manager.materials_sync.repository import Repository


BRAND = ORIGIN + "/brand/"
ARTICLE = ORIGIN + "/news/News1.html"
PICTURE = ORIGIN + "/static/upload/poster.png"
KEY = "AboutVASTARMOR/BrandVision/index.md"
LEAF = "SocialMedia/ProductNews/News1.md"
BODY = b"\x89PNG\r\n\x1a\nimage"
DOC = f"""+++
title = "品牌愿景"
section = "AboutVASTARMOR"
source_url = "{BRAND}"
source_status = "body_verified"
verified_at = "2026-10-01"
transcription_status = "not_required"
page_type = "brand_vision"
+++

# 品牌愿景

旧资料
"""


def brand(name="新愿景"):
    return f"""<html><div class="about-title">品牌愿景</div>
        <div class="about-con"><p>{name}</p><img src="{PICTURE}"></div></html>""".encode()


@pytest.fixture
def site(monkeypatch):
    pages = {BRAND: brand(), PICTURE: BODY}

    async def get(self, url, *, asset=False, conditional=None):
        data = pages[url]
        self.requests += 1
        self.attempted.add(url)
        if isinstance(data, Exception):
            raise data
        if isinstance(data, int):
            return Response(url, data, {}, b"")
        self.bytes += len(data)
        return Response(url, 200, {"etag": '"tag"'}, data)

    monkeypatch.setattr(Fetcher, "get", get)
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
    with TemporaryDirectory() as folder:
        seed = Path(folder) / "seed"
        (seed / KEY).parent.mkdir(parents=True)
        (seed / KEY).write_text(DOC, encoding="utf-8")
        repo = Repository(Path(folder) / "materials.sqlite3")
        repo.initialize(seed)
        yield repo, pages


def update(repo, *, check=False, max_versions=3):
    progress = []
    report = engine.run(repo, check=check, cancelled=lambda: False, progress=progress.append)
    assert progress[-1]["phase"] == "compare"
    if version := report["candidate"]:
        assert not check
        assert repo.head().pending == version
        repo.activate(version, repo.head().active, max_versions=max_versions)
    return report


def test_preview_is_report_only_and_unchanged_run_preserves_version(site):
    repo, pages = site
    before = repo.snapshot()
    report = update(repo, check=True)
    assert report["complete"] and report["candidate"] is None
    assert report["collection"]["mainAssets"]["successfulAt45Minutes"] == 1
    assert report["collection"]["peakRssBytes"] > 0
    assert set(report["collection"]["durationMs"]) == {"pages", "assets", "external", "compare"}
    assert "-旧资料" in report["changes"][0]["detail"]
    assert repo.snapshot() == before and not repo.assets()
    assert not repo.has_blob(sha256(BODY).hexdigest())
    result = update(repo)
    assert result["candidate"] == 2
    assert "新愿景" in repo.snapshot().documents[KEY]
    assert repo.links()[KEY] == [PICTURE]
    assert repo.assets()[PICTURE]["sha256"] == sha256(BODY).hexdigest()
    pages[PICTURE] = 304
    pages[BRAND] = brand("  新愿景   ")
    hot = update(repo)
    assert hot["candidate"] is None
    assert hot["collection"]["mainAssets"]["successful"] == 1
    assert hot["collection"]["mainAssets"]["peakBufferedBytes"] == 0
    assert repo.head().active == 2


def test_45_minute_successes_exclude_invalid_late_and_unattempted_originals(site, monkeypatch):
    repo, pages = site
    other = [ORIGIN + f"/static/{i}.png" for i in range(4)]
    tags = "".join(f'<img src="{url}">' for url in other)
    pages[BRAND] = brand().replace(b"</div></html>", (tags + "</div></html>").encode())
    pages.update(zip(other, [b"wrong signature", BODY, BudgetExceeded("测试预算不足"), BODY]))
    get = Fetcher.get

    async def delayed(self, url, **kwargs):
        if url == other[1]:
            self.started_at -= 2701
        return await get(self, url, **kwargs)

    monkeypatch.setattr(Fetcher, "get", delayed)
    report = engine.run(repo, check=True, cancelled=lambda: False, progress=lambda _: None,
                        limits=CrawlLimits(max_in_flight=1, max_round_minutes=120))
    stats = report["collection"]["mainAssets"]
    assert stats["successful"] == 2 and stats["successfulAt45Minutes"] == 1
    assert stats["total"] == 5 and stats["failed"] == 2 and stats["unattempted"] == 1
    assert not report["complete"] and not repo.assets() and repo.head().pending is None


def test_template_change_preserves_original_bytes_and_cleans_up_unused_html(site):
    repo, pages = site
    raw = pages[BRAND]
    digest = sha256(raw).hexdigest()
    update(repo, check=True)
    assert not repo.has_blob(digest)
    update(repo)
    source = repo.sources()[KEY]
    assert source["htmlSha256"] == digest and repo.has_blob(digest)
    assert source["identityKey"] == "official:brand_vision"
    assert repo.identities(1)[KEY] == repo.identities(2)[KEY]
    pages[BRAND] = raw.replace(b"<html>", b"<html><!--template-->")
    repo.start("refresh-only", "update")
    report = update(repo)
    repo.finish("refresh-only", "success", report)
    assert report["candidate"] is None
    after = repo.sources()[KEY]
    assert after["htmlSha256"] == digest and after["capturedAt"] == source["capturedAt"]
    assert after["checkedHtmlSha256"] == sha256(pages[BRAND]).hexdigest()
    assert not repo.has_blob(sha256(pages[BRAND]).hexdigest())
    assert repo.has_blob(digest)


def test_shared_template_asset_is_archived_without_restricting_the_last_document(site):
    repo, pages = site
    icon = PICTURE.replace("poster", "theme")
    pages[icon] = BODY + b"header"
    pages[BRAND] = brand().replace(b"<html>", f'<html><img src="{icon}">'.encode())
    assert update(repo)["candidate"] == 2
    assert repo.links()[KEY] == [PICTURE, icon] and repo.sources()[KEY]["pageAssets"] == [icon]
    assert icon not in repo.snapshot().documents[KEY]
    archived = repo.assets()[icon]["sha256"]
    for replacement in (BODY + b"new-header", 404):
        pages[icon] = replacement
        assert update(repo)["candidate"] is None
        assert repo.assets()[icon]["sha256"] == archived
        assert not repo.snapshot().restrictions and not repo.withdrawn()
    pages[BRAND] = brand()
    assert update(repo)["candidate"] is None and repo.links()[KEY] == [PICTURE, icon]
    pages[BRAND] = brand("内容变化")
    assert update(repo)["candidate"] == 3 and repo.links()[KEY] == [PICTURE]
    assert repo.assets(2)[icon]["sha256"] == archived


def test_recovered_template_asset_keeps_the_archival_gap_until_a_real_publication(site):
    repo, pages = site
    icon = PICTURE.replace("poster", "theme")
    pages[icon] = ValueError("超时")
    pages[BRAND] = brand().replace(b"<html>", f'<html><img src="{icon}">'.encode())
    assert update(repo)["candidate"] == 2
    assert repo.sources()[KEY]["missingAssets"] == [{"url": icon, "reason": "超时"}]
    pages[icon] = BODY + b"header"
    assert update(repo)["candidate"] is None
    gap, = repo.sources()[KEY]["missingAssets"]
    assert gap["url"] == icon and "未归档" in gap["reason"] and icon not in repo.links()[KEY]
    pages[PICTURE] = BODY + b"product"
    assert update(repo)["candidate"] == 3
    assert icon in repo.links()[KEY] and repo.sources()[KEY]["missingAssets"] == []


def test_rollback_never_reopens_replaced_or_unverified_text(site):
    repo, pages = site
    update(repo)
    pages[BRAND] = brand("更新后的愿景")
    result = update(repo)
    assert result["candidate"] == 3
    assert KEY in snapshot(repo.path, 2).restrictions
    assert not repo.snapshot().restrictions
    pages[BRAND] = b"<html>incorrect layout</html>"
    assert not update(repo)["complete"]
    assert KEY in repo.snapshot().restrictions
    pages[BRAND] = brand("更新后的愿景")
    assert update(repo)["candidate"] and not repo.snapshot().restrictions


def test_temporal_failure_retains_dated_evidence_and_does_not_count_as_removal(site):
    repo, pages = site
    update(repo)
    pages[BRAND] = ValueError("network failed")
    for _ in range(2):
        assert not update(repo)["complete"]
    current = repo.snapshot()
    assert current.version == 2 and KEY in current.warnings and KEY not in current.restrictions
    assert "新愿景" in current.documents[KEY]
    pages[BRAND] = brand()
    assert update(repo)["candidate"] is None and not repo.snapshot().warnings


def test_two_full_checks_exclude_preview_and_incomplete_runs(site, monkeypatch):
    repo, pages = site
    pages[ARTICLE] = """<html><div class="news-info"><div class="info-title"><div class="title">新闻</div>
        <div class="tiem">2021-08-11</div></div><div class="info-con">消息</div></div></html>""".encode()
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    assert update(repo)["complete"]
    assert update(repo)["complete"] and LEAF not in repo.snapshot().restrictions
    original = pages[ARTICLE]
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
    pages[ARTICLE] = 410
    assert update(repo, check=True)["candidate"] is None and not repo.snapshot().restrictions
    assert update(repo)["complete"]
    assert LEAF in repo.snapshot().restrictions and repo.sources()[LEAF]["missing"] == 1
    pages[BRAND] = BudgetExceeded("budget")
    assert not update(repo)["complete"] and LEAF in repo.snapshot().documents
    pages[BRAND] = brand()
    pages[ARTICLE] = original
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    assert update(repo)["complete"] and LEAF not in repo.snapshot().restrictions
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
    pages[ARTICLE] = 404
    assert update(repo)["complete"] and LEAF in repo.snapshot().documents
    report = update(repo)
    assert any(c["kind"] == "removed" for c in report["changes"])
    assert LEAF not in repo.snapshot().documents


def test_asset_revalidation_is_conditional_only_for_existing_recent_bytes(site):
    repo, pages = site
    update(repo)
    previous = repo.assets()[PICTURE]
    now = datetime.fromisoformat(previous["hashedAt"])
    assert assets.validators(repo, previous, now + timedelta(days=6)) == {"if-none-match": '"tag"'}
    assert assets.validators(repo, previous, now + timedelta(days=7)) == {}
    assert assets.validators(repo, {**previous, "sha256": "0" * 64}, now) == {}
    pages[PICTURE] = BODY + b"new"
    report = update(repo)
    assert any(row["kind"] == "asset" for row in report["changes"])
    assert repo.assets()[PICTURE]["sha256"] == sha256(pages[PICTURE]).hexdigest()
    assert KEY in snapshot(repo.path, 2).restrictions


def test_stalled_transport_is_cancelled_before_publication(site, monkeypatch):
    repo, _ = site
    stop = Event()

    async def stall(*args, **kwargs):
        stop.set()
        await anyio.sleep(10)

    monkeypatch.setattr(Fetcher, "get", stall)
    with pytest.raises(CancelledError):
        engine.run(repo, check=False, cancelled=stop.is_set, progress=lambda _: None)
    assert not repo.head().pending and not repo.snapshot().restrictions


@pytest.mark.parametrize(("url", "asset"), [
    ("https://www.vastarmor.com.cn@localhost/news/", False),
    ("http://www.vastarmor.com.cn/news/", False),
    ("https://www.vastarmor.com/download/", False),
    (ORIGIN + "/login/", False), (ORIGIN + "/static/upload/driver.zip", True),
    (ORIGIN + "/static/upload/%2e%2e/%2e%2e/private.png", True),
    ("https://www.vastarmor.com.cn.invalid/static/upload/a.png", True),
    ("https://www.vastarmor.com.cn:1234/news/", False),
])
def test_urls_outside_public_materials_are_never_requested(url, asset):
    with pytest.raises(ValueError):
        target(url, asset=asset)


@pytest.mark.asyncio
async def test_redirects_rechecked_and_headers_limited(monkeypatch):
    calls = []

    async def request(self, url, headers, limit, **kwargs):
        calls.append((url, headers.copy()))
        if url == PICTURE:
            return Response(url, 302, {"location": "/static/upload/new.png"}, b"")
        return Response(url, 302, {"location": "https://external.invalid/asset.png"}, b"")

    monkeypatch.setattr(Fetcher, "_request", request)
    async with Fetcher(lambda: False) as transport:
        with pytest.raises(ValueError):
            await transport.get(PICTURE, asset=True, conditional={"authorization": "key", "if-none-match": '"tag"'})
    assert len(calls) == 2 and "authorization" not in calls[0][1]
    assert "if-none-match" in calls[0][1] and "if-none-match" not in calls[1][1]


def test_missing_original_and_network_interruption_are_distinct(site):
    repo, pages = site
    update(repo)
    pages[PICTURE] = ValueError("timeout")
    assert not update(repo)["complete"]
    assert repo.sources()[KEY]["missingAssets"] == [{"url": PICTURE, "reason": "timeout"}]
    assert repo.links()[KEY] == [PICTURE]
    assert KEY in repo.snapshot().warnings
    pages[PICTURE] = 404
    assert not update(repo)["complete"]
    assert PICTURE not in repo.assets() and KEY not in repo.links()
    assert KEY in snapshot(repo.path, 2).restrictions
    pages[PICTURE] = b"<html>access denied</html>"
    assert not update(repo)["complete"]
    assert not repo.assets()
    pages[PICTURE] = BODY
    assert update(repo)["complete"] and repo.links()[KEY] == [PICTURE]
    assert repo.sources()[KEY]["missingAssets"] == []


@pytest.mark.parametrize("status", [404, 410])
def test_missing_original_blocks_seed_without_a_cached_blob(site, monkeypatch, status):
    repo, pages = site
    manifest = {
        "sources": [{"source_url": BRAND, "sha256": sha256(pages[BRAND]).hexdigest()}],
        "image_evidence": {"items": [{"source_urls": [PICTURE], "sha256": sha256(BODY).hexdigest()}]},
    }
    load = repo.maintenance
    monkeypatch.setattr(repo, "maintenance", lambda name: manifest if name == "source-manifest.json" else load(name))
    pages[PICTURE] = status
    assert not update(repo)["complete"]
    assert "原件已失效" in snapshot(repo.path, 1).restrictions[KEY]
    assert update(repo)["candidate"] is None


@pytest.mark.asyncio
async def test_retry_after_and_budget_limits(monkeypatch):
    statuses = iter([429, 503, 200])
    pauses = []

    async def request(self, url, headers, limit, **kwargs):
        pauses.append(self.next_start)
        return Response(url, next(statuses), {"retry-after": "15"}, b"content")

    monkeypatch.setattr(Fetcher, "_request", request)
    async with Fetcher(lambda: False) as transport:
        result = await transport.get(BRAND)
        assert result.status == 200 and len(pauses) == 3 and pauses[1] > 0
        transport.requests = 2000
        with pytest.raises(BudgetExceeded):
            await transport._start()


def test_recovered_original_publishes_without_mutating_the_incomplete_version(site):
    repo, pages = site
    pages[PICTURE] = ValueError("timeout")
    assert update(repo)["candidate"] == 2
    assert repo.head().previous == 1 and not repo.links()
    pages[PICTURE] = BODY
    report = update(repo)
    assert report["complete"] and report["candidate"] == 3
    assert repo.head().active == 3 and repo.head().previous == 2
    assert not repo.links(2) and KEY in repo.snapshot(2).warnings
    assert repo.links()[KEY] == [PICTURE] and KEY not in repo.snapshot().warnings


def test_first_round_cannot_restore_unproven_seed_text_on_rollback(site):
    repo, _ = site
    assert update(repo)["candidate"] == 2
    assert KEY in snapshot(repo.path, 1).restrictions
    assert repo.rollback() == 1 and KEY in repo.snapshot().restrictions


def test_already_seen_redirect_is_not_a_complete_directory(site, monkeypatch):
    repo, _ = site
    download = ORIGIN + "/download/"
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, download))

    async def redirect(self, url, **kwargs):
        if url == PICTURE:
            return Response(url, 200, {}, BODY)
        return Response(BRAND, 200, {}, brand())

    monkeypatch.setattr(Fetcher, "get", redirect)
    for _ in range(2):
        result = update(repo)
        assert not result["complete"]
        assert any(download in error and "重定向" in error for error in result["errors"])


def test_non_contiguous_pagination_and_uncovered_series():
    from types import SimpleNamespace
    from vastarmorai_service_manager.materials_sync.comparison import validate_listing

    urls = {ORIGIN + "/news/", ORIGIN + "/news_3/"}
    assert validate_listing({}, urls)
    urls.add(ORIGIN + "/news_2/")
    assert not validate_listing({}, urls)
    listings = {url: adapters.Record("index.md", url, "新闻", "news_catalog", "", url, ".news-list",
                                     related_urls=tuple(urls - {url})) for url in urls}
    assert not validate_listing(listings, urls)
    del listings[ORIGIN + "/news_3/"]
    assert validate_listing(listings, urls)
    entries = {
        "catalog:products": SimpleNamespace(page_type="catalog", facts={"series": {ORIGIN + "/Alloy/": "合金"}}),
        "catalog:graphics_cards": SimpleNamespace(page_type="catalog", facts={"entries": [{"url": "one"}]}),
    }
    assert validate_listing(entries, urls)


def test_homepage_change_blocks_and_original_identity_restores_linked_material(monkeypatch):
    from vastarmorai_service_manager.materials_sync.comparison import same_entry

    album = "https://mp.weixin.qq.com/mp/appmsgalbum?__biz=x%3D&action=getalbum&album_id=41"
    assert same_entry(album, album.replace("%3D", "=") + "&scene=173&sessionid=test#wechat_redirect")
    assert not same_entry(album, album.replace("=41", "=42"))
    url = "https://chat.vastarmorai.com/"
    path = "ServiceSupport/SmartQA/index.md"
    home = ORIGIN + "/"
    monkeypatch.setattr(adapters, "SEEDS", (home,))
    current = [url]

    async def get(self, address, **kwargs):
        return Response(address, 200, {}, b"<html>dashboard</html>")

    def parse(address, raw):
        return adapters.Page((adapters.Record(
            "ServiceSupport/index.md", address, "Support", "catalog", "# Support\n" + current[0],
            "catalog:support", ".header", {"entries": [{"title": "智能小瀚", "url": current[0]}]},
        ),))

    monkeypatch.setattr(Fetcher, "get", get)
    monkeypatch.setattr(adapters, "parse_page", parse)
    with TemporaryDirectory() as directory:
        seed = Path(directory) / "seed"
        (seed / path).parent.mkdir(parents=True)
        original = DOC.replace(BRAND, url).replace("AboutVASTARMOR", "ServiceSupport").replace(
            "brand_vision", "smart_qa_entry")
        (seed / path).write_text(original, encoding="utf-8")
        repo = Repository(Path(directory) / "materials.sqlite3")
        repo.initialize(seed)
        update(repo)
        assert path not in repo.snapshot().restrictions
        calls = []
        save = repo.restrict_versions

        def capture(versions, **kwargs):
            calls.append(versions)
            save(versions, **kwargs)

        monkeypatch.setattr(repo, "restrict_versions", capture)
        current[0] = url + "different"
        update(repo)
        assert len(calls) == 1 and all(path in calls[0][v] for v in (1, 2))
        assert "ServiceSupport/index.md" in calls[0][2]
        assert path in repo.snapshot().restrictions
        current[0] = url
        update(repo)
        assert path not in repo.snapshot().restrictions
        assert repo.snapshot().documents[path] == original


def test_rollback_cannot_restore_an_old_missing_streak(site, monkeypatch):
    repo, pages = site
    page = """<html><div class="news-info"><div class="info-title"><div class="title">新闻</div>
        <div class="tiem">2021-08-11</div></div><div class="info-con">消息</div></div></html>""".encode()
    pages[ARTICLE] = page
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    update(repo)
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
    pages[ARTICLE] = 404
    pages[PICTURE] = ValueError("network timeout")
    assert not update(repo)["complete"]
    assert LEAF in repo.snapshot().restrictions
    assert not repo.missing()
    pages[PICTURE] = BODY
    assert update(repo)["complete"] and repo.missing() == {LEAF: 1}
    pages[ARTICLE] = page
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    assert update(repo)["complete"] and not repo.missing()
    repo.rollback()
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
    pages[ARTICLE] = 410
    assert update(repo)["complete"]
    assert LEAF in repo.snapshot().documents and repo.missing() == {LEAF: 1}
    update(repo)
    assert LEAF not in repo.snapshot().documents


def test_shared_original_invalidates_the_unreachable_page_too(site, monkeypatch):
    repo, pages = site
    pages[ARTICLE] = f"""<html><div class="news-info"><div class="info-title"><div class="title">新闻</div>
        <div class="tiem">2021-08-11</div></div><div class="info-con">消息<img src="{PICTURE}">
        </div></div></html>""".encode()
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    update(repo)
    assert PICTURE in repo.links()[LEAF]
    pages[ARTICLE] = ValueError("timeout")
    pages[PICTURE] = BODY + b"changed"
    assert not update(repo)["complete"]
    assert LEAF in repo.snapshot().restrictions
    assert {KEY, LEAF} <= snapshot(repo.path, 2).restrictions.keys()


def test_conflict_references_restrict_derived_driver_before_assets_and_on_rollback(site, monkeypatch):
    repo, pages = site
    note = f"以[下载页]({ARTICLE})为准，另见[产品详情]({BRAND})"
    pages[ARTICLE] = """<html><div class="news-info"><div class="info-title"><div class="title">新闻</div>
        <div class="tiem">2021-08-11</div></div><div class="info-con">消息</div></div></html>""".encode()
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    monkeypatch.setattr(engine.comparison, "conflicts", lambda records: {"news_article:/news/News1.html": [note]})
    update(repo)
    assert note in repo.snapshot().documents[LEAF]
    assert repo.sources()[LEAF]["dependencies"] == [BRAND]
    pages[BRAND] = brand("变更")
    monkeypatch.setattr(engine.comparison, "conflicts", lambda records: {})

    def cancel(progress):
        if progress["phase"] == "assets":
            assert LEAF in repo.snapshot().restrictions
            raise CancelledError

    with pytest.raises(CancelledError):
        engine.run(repo, check=False, cancelled=lambda: False, progress=cancel)
    assert LEAF in repo.snapshot().restrictions
    update(repo)
    assert not repo.snapshot().restrictions
    assert note not in repo.snapshot().documents[LEAF]
    repo.rollback()
    assert LEAF in repo.snapshot().restrictions


def test_unversioned_metadata_publication_uses_manager_guard(site):
    repo, pages = site
    update(repo)
    prior = repo.sources()
    pages[BRAND] = ValueError("timeout")

    def reject(parent, **updates):
        assert parent == 2 and updates["sources"][KEY]["warning"]
        raise RuntimeError("topology changed")

    with pytest.raises(RuntimeError, match="topology changed"):
        engine.run(repo, check=False, cancelled=lambda: False, progress=lambda _: None, refresh=reject)
    assert repo.sources() == prior


@pytest.mark.parametrize("interrupt", [False, True])
def test_rolled_back_manual_requires_fresh_bytes_after_withdrawal(site, monkeypatch, interrupt):
    original, pages = site
    root = original.path.parent
    path = "ServiceSupport/UserManual/index.md"
    manual = ORIGIN + "/Manual/"
    seed = root / "manual-seed"
    (seed / path).parent.mkdir(parents=True)
    title = "已核验说明书"
    seed_doc = DOC.replace(BRAND, manual).replace("brand_vision", "user_manual")
    seed_doc = seed_doc.replace("AboutVASTARMOR", "ServiceSupport").replace(
        'transcription_status = "not_required"',
        f'transcription_status = "verified"\napplies_to = "graphics_cards"\nasset_urls = ["{PICTURE}"]')
    (seed / path).write_text(seed_doc + f"{title} [官网原图]({PICTURE}) `{sha256(BODY).hexdigest()}`", encoding="utf-8")
    repo = Repository(root / "manual.sqlite3")
    repo.initialize(seed)
    pages[manual] = f"""<html><div class="Quality-box"><div class="Quality-title">使用说明</div>
        <div class="Quality-con"><img src="{PICTURE}"></div></div></html>""".encode()
    monkeypatch.setattr(adapters, "SEEDS", (manual,))
    update(repo)
    assert title in repo.snapshot().documents[path]
    pages[PICTURE] = BODY + b"updated"
    if interrupt:
        staged = engine.run(repo, check=False, cancelled=lambda: False, progress=lambda _: None)
        repo.discard(staged["candidate"])
    else:
        update(repo)
        repo.rollback()
    assert path in repo.snapshot().restrictions
    pages[PICTURE] = ValueError("timeout")
    for _ in range(2):
        update(repo)
        assert title not in repo.snapshot().documents[path]
        assert "changed_unverified" in repo.snapshot().documents[path]
    pages[PICTURE] = BODY
    update(repo)
    assert title in repo.snapshot().documents[path]


def _news(message):
    return f"""<html><div class="news-info"><div class="info-title"><div class="title">新闻</div>
        <div class="tiem">2021-08-11</div></div><div class="info-con">{message}</div></div></html>""".encode()


NEWS = ORIGIN + "/news/"
OTHER = ORIGIN + "/news/News2.html"
STABLE = ORIGIN + "/news/News3.html"


def _listing(*articles, page=1, total=1):
    cards = "".join(f'<li><a href="{url}"><span class="tit">新闻</span>'
                    '<span class="tiem">2021-08-11</span></a></li>' for url in articles)
    pagination = ""
    for number in range(1, total + 1):
        url = NEWS if number == 1 else f"{ORIGIN}/news_{number}/"
        current = " page-num-current" if page == number else ""
        pagination += f'<a class="page-num{current}" href="{url}">{number}</a>'
    return (f'<html><div class="news-list"><ul class="ul">{cards}</ul></div>'
            f'<div class="Pages">{pagination}</div></html>').encode()


@pytest.fixture
def listed(site, monkeypatch):
    repo, pages = site
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, NEWS))
    pages.update({NEWS: _listing(ARTICLE, OTHER, STABLE), ARTICLE: _news("原始正文"),
                  OTHER: _news("独立文章"), STABLE: _news("保留文章")})
    assert update(repo)["candidate"] == 2
    return repo, pages


def test_live_unlisted_article_is_never_staged_and_does_not_delay_an_independent_removal(listed):
    repo, pages = listed
    other = "SocialMedia/ProductNews/News2.md"
    pages[NEWS] = _listing(STABLE)
    pages[OTHER] = 410
    pages[ARTICLE] = _news('未重新发布的内容<img src="/static/unlisted.png">')
    before = repo.snapshot()
    report = update(repo, check=True)
    assert report["complete"] and report["pendingReviewCount"] == 1
    assert repo.snapshot() == before and not repo.missing()

    report = update(repo)
    assert report["complete"] and report["pendingReviewCount"] == 1
    assert repo.missing() == {other: 1}
    assert {LEAF, other} <= repo.snapshot().restrictions.keys()
    assert "原始正文" in repo.snapshot().documents[LEAF]
    assert not repo.has_blob(sha256(pages[ARTICLE]).hexdigest())
    assert update(repo)["complete"] and other not in repo.snapshot().documents
    assert update(repo)["candidate"] is None
    assert LEAF in build_snapshot(repo.snapshot()).restricted_paths
    old_version = repo.head().active
    pages[NEWS] = _listing(ARTICLE, STABLE)
    pages[ARTICLE] = _news("正式重新发布")
    assert update(repo)["candidate"]
    assert "正式重新发布" in repo.snapshot().documents[LEAF] and LEAF not in repo.snapshot().restrictions
    assert repo.rollback(old_version) == old_version and LEAF in repo.snapshot().restrictions


@pytest.mark.parametrize("history_only", [False, True])
def test_unlisted_page_interrupts_only_its_own_streak_once_across_versions(listed, history_only):
    repo, pages = listed
    repo.activate(repo.stage(2, {}), 2)
    identity = repo.identities()[LEAF]
    if history_only:
        repo.activate(repo.stage(3, {LEAF: None}), 3, max_versions=6)
    pages[NEWS] = _listing(OTHER, STABLE)
    pages[ARTICLE] = 404
    assert update(repo, max_versions=6)["complete"]
    assert repo.missing_by_identity() == {identity: 1}
    pages[ARTICLE] = _news("撤稿后仍存在的页面")
    assert update(repo, check=True)["pendingReviewCount"] == 1
    assert repo.missing_by_identity() == {identity: 1}
    report = update(repo)
    assert report["candidate"] is None and report["pendingReviewCount"] == 1
    assert not repo.missing_by_identity()
    assert sum(change["path"] == LEAF for change in report["changes"]) == 1
    assert (LEAF in repo.snapshot().documents) is not history_only
    for version in (2, 3):
        assert LEAF in repo.snapshot(version).restrictions
    pages[ARTICLE] = 404
    assert update(repo)["complete"] and repo.missing_by_identity() == {identity: 1}


@pytest.mark.parametrize("problem", ["title", "date", "duplicate"])
def test_news_dispute_holds_affected_evidence_and_never_confirms_other_removals(listed, problem):
    repo, pages = listed
    pages[NEWS] = _listing(ARTICLE, STABLE)
    pages[OTHER] = 410
    if problem == "duplicate":
        pages[NEWS] = _listing(ARTICLE, STABLE, total=2)
        pages[ORIGIN + "/news_2/"] = _listing(ARTICLE, page=2, total=2)
    elif problem == "title":
        pages[ARTICLE] = pages[ARTICLE].replace("新闻".encode(), "更正标题".encode())
    else:
        pages[ARTICLE] = pages[ARTICLE].replace(b"2021-08-11", b"2026-12-21")
    report = update(repo)
    assert not report["complete"] and not repo.missing_by_identity()
    assert any(c["kind"] == "conflict" and c["path"] == LEAF for c in report["changes"])
    assert LEAF in repo.snapshot(2).restrictions
    assert repo.sources()[LEAF]["listingConflict"] is True
    unavailable = build_snapshot(repo.snapshot()).restricted_paths
    assert LEAF in unavailable and "SocialMedia/ProductNews/News3.md" not in unavailable
    pages[NEWS] = _listing(ARTICLE, STABLE)
    pages[ARTICLE] = _news("更正后正文")
    assert update(repo)["complete"] and LEAF not in build_snapshot(repo.snapshot()).restricted_paths
    assert "listingConflict" not in repo.sources()[LEAF]


@pytest.mark.parametrize("failure", [ValueError, BudgetExceeded])
def test_confirmed_delisting_restricts_before_probing_even_when_probe_fails(listed, failure):
    repo, pages = listed
    pages[NEWS] = _listing(OTHER, STABLE)
    pages[ARTICLE] = failure("无法复核旧地址")
    report = update(repo)
    assert not report["complete"] and not repo.missing_by_identity()
    assert LEAF in repo.snapshot().restrictions
    assert "SocialMedia/ProductNews/News2.md" not in repo.snapshot().restrictions


def test_sitemap_budget_exhaustion_preserves_delisting_without_advancing_absence(listed, monkeypatch):
    repo, pages = listed
    pages[NEWS] = _listing(OTHER, STABLE)

    async def exhausted(*_):
        raise BudgetExceeded("站点地图预算耗尽")

    monkeypatch.setattr(engine.discovery.Discovery, "finish", exhausted)
    report = update(repo)
    assert not report["complete"] and not repo.missing_by_identity()
    assert LEAF in repo.snapshot().restrictions


def test_news_correction_invalidates_outdated_detail_even_when_detail_times_out(listed):
    repo, pages = listed
    pages[NEWS] = pages[NEWS].replace(b"2021-08-11", b"2021-08-13", 1)
    pages[ARTICLE] = ValueError("正文暂时不可访问")
    report = update(repo)
    assert not report["complete"] and not repo.missing_by_identity()
    assert LEAF in repo.snapshot().restrictions and LEAF in repo.snapshot(2).restrictions
    pages[ARTICLE] = _news("更正后的日期").replace(b"2021-08-11", b"2021-08-13")
    assert update(repo)["complete"] and LEAF not in repo.snapshot().restrictions


def test_unlisted_article_blocks_old_citations_and_cannot_return_through_new_comparison(listed, monkeypatch):
    repo, pages = listed
    note = f"撤销后不能再引用的[旧材料]({ARTICLE})"
    monkeypatch.setattr(engine.comparison, "conflicts", lambda _: {"official:brand_vision": [note]})
    assert update(repo)["candidate"] == 3 and note in repo.snapshot().documents[KEY]
    pages[NEWS] = _listing(OTHER, STABLE)
    assert update(repo)["pendingReviewCount"] == 1
    assert {KEY, LEAF} <= repo.snapshot(3).restrictions.keys()
    assert note not in repo.snapshot().documents[KEY] and not repo.sources()[KEY]["dependencies"]
    assert update(repo)["candidate"] is None


def test_failed_catalogue_cannot_restore_a_suspended_article_through_its_old_address(listed):
    repo, pages = listed
    pages[NEWS] = _listing(OTHER, STABLE)
    assert update(repo)["pendingReviewCount"] == 1
    pages[NEWS] = _listing(OTHER, STABLE, total=2)
    pages[ORIGIN + "/news_2/"] = ValueError("分页访问超时")
    del pages[ARTICLE]
    result = update(repo)
    assert not result["complete"] and not repo.missing()
    assert LEAF in repo.snapshot().restrictions


@pytest.mark.parametrize("history_only", [False, True])
def test_partial_relisting_does_not_restore_article_or_reset_its_streak(listed, history_only):
    repo, pages = listed
    identity = repo.identities()[LEAF]
    pages[NEWS] = _listing(OTHER, STABLE)
    pages[ARTICLE] = 404
    assert update(repo)["complete"] and repo.missing_by_identity() == {identity: 1}
    if history_only:
        assert update(repo)["complete"] and LEAF not in repo.snapshot().documents
    strikes = repo.missing_by_identity()
    pages[NEWS] = _listing(ARTICLE, total=2)
    pages[ARTICLE] = _news("待重新核验的文章")
    pages[ORIGIN + "/news_2/"] = ValueError("分页暂时不可访问")
    pages[BRAND] = brand("其他栏目正常发布")
    result = update(repo, max_versions=6)
    assert not result["complete"] and result["candidate"]
    assert repo.missing_by_identity() == strikes
    assert "其他栏目正常发布" in repo.snapshot().documents[KEY]
    if history_only:
        assert LEAF not in repo.snapshot().documents
    else:
        assert LEAF in repo.snapshot().restrictions
    assert not any("待重新核验的文章" in doc.body for doc in build_snapshot(repo.snapshot()).documents)
    pages[ORIGIN + "/news_2/"] = _listing(OTHER, STABLE, page=2, total=2)
    assert update(repo)["complete"] and not repo.missing_by_identity()
    assert LEAF not in repo.snapshot().restrictions and "待重新核验的文章" in repo.snapshot().documents[LEAF]


def test_archived_external_attempt_time_is_kept_without_refreshing_body_date(site, monkeypatch):
    repo, _ = site
    assert update(repo)["candidate"] == 2
    path = "SocialMedia/ProductReviews/original.md"
    url = "https://mp.weixin.qq.com/s/example"
    raw = (DOC.replace("AboutVASTARMOR", "SocialMedia").replace("brand_vision", "product_review_entry")
           .replace(BRAND, url))
    source = {"url": url, "checkedAt": "2026-10-01T00:00:00+08:00", "htmlSha256": repo.put_blob(b"archived")}
    repo.activate(repo.stage(2, {path: raw}, sources={path: source}), 2)
    prior = repo.sources()[path]
    attempt = "2026-12-21T10:00:00+08:00"

    async def blocked(crawl, fetcher):
        batch = engine.external.Batch(crawl, fetcher)
        batch.when = attempt
        batch._warn(path)
        batch.sources[path]["publisherEntryCheckedAt"] = attempt
        return batch

    monkeypatch.setattr(engine.external, "collect", blocked)
    assert update(repo)["candidate"] is None
    after = repo.sources()[path]
    assert after["lastAttemptAt"] == after["publisherEntryCheckedAt"] == attempt
    assert after["verifiedDate"] == prior["verifiedDate"] == "2026-10-01"
    assert after["htmlSha256"] == prior["htmlSha256"]


def test_fixed_page_never_expires_just_because_it_is_unlinked(site, monkeypatch):
    repo, pages = site
    pages[ARTICLE] = _news("正常采集")
    monkeypatch.setattr(adapters, "SEEDS", (ARTICLE,))
    for _ in range(2):
        assert update(repo)["complete"] and not repo.missing_by_identity()
        assert KEY in repo.snapshot().documents and KEY not in repo.snapshot().restrictions


def test_previous_only_article_is_restricted_before_cancel_and_next_rollback(site, monkeypatch):
    repo, pages = site
    pages[ARTICLE] = _news("旧新闻")
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    update(repo)
    assert repo.rollback() == 1 and LEAF not in repo.snapshot().documents
    pages[ARTICLE] = _news("更正后的新闻")

    def cancel(progress):
        if progress["phase"] == "assets":
            raise CancelledError

    with pytest.raises(CancelledError):
        engine.run(repo, check=False, cancelled=lambda: False, progress=cancel)
    assert repo.rollback() == 2 and LEAF in repo.snapshot().restrictions


def test_confirmation_persists_without_publication_and_requires_two_completed_tasks(site, monkeypatch):
    repo, pages = site
    pages[ARTICLE] = _news("新闻正文")
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    assert update(repo)["candidate"] == 2
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
    pages[ARTICLE] = 410
    for task, status in (("aborted", "cancelled"), ("first", "success")):
        repo.start(task, "update")
        report = update(repo)
        assert report["complete"] and report["candidate"] is None
        assert not repo.missing()
        repo.finish(task, status, report)
        assert repo.missing() == ({LEAF: 1} if status == "success" else {})
    repo = Repository(repo.path)
    repo.initialize(repo.path.parent / "seed")
    assert repo.missing() == {LEAF: 1} and repo.confirmed_versions() == (2, 1)
    assert repo.missing_by_identity() == {repo.identities()[LEAF]: 1}
    assert update(repo)["candidate"] == 3
    assert LEAF not in repo.snapshot().documents


def test_history_only_attachment_cannot_reappear_after_a_rollback(site, monkeypatch):
    repo, pages = site
    original = PICTURE.replace("poster", "article")
    pages[ARTICLE] = _news(f'说明<img src="{original}">')
    pages[original] = BODY
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    assert update(repo)["candidate"] == 2
    repo.activate(repo.stage(2, {LEAF: None}), 2)
    repo.activate(repo.stage(3, {}), 3)
    assert LEAF in repo.snapshot(2).documents and LEAF not in repo.snapshot(3).documents
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
    pages[ARTICLE] = ValueError("timeout")
    pages[original] = 404
    report = update(repo)
    assert not report["complete"] and report["candidate"] is None
    stats = report["collection"]["mainAssets"]
    assert stats["historicalProbes"] == 1
    assert stats["total"] == stats["successfulAt45Minutes"] == 1 and stats["failed"] == 0
    assert original in repo.withdrawn() and original not in repo.assets()
    assert repo.rollback(2) == 2 and LEAF in repo.snapshot().restrictions
    assert repo.assets(2)[original]["sha256"] == sha256(BODY).hexdigest()


@pytest.mark.parametrize("budget", [False, True])
def test_history_only_page_outage_suspends_dependencies_but_not_active_documents(site, monkeypatch, budget):
    repo, pages = site
    pages[ARTICLE] = _news("历史文章")
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    note = f"编号见[文章]({ARTICLE})"
    monkeypatch.setattr(engine.comparison, "conflicts", lambda _: {"official:brand_vision": [note]})
    assert update(repo)["candidate"] == 2
    source = repo.sources()[KEY].copy()
    source.update(conflicts=[], dependencies=[])
    raw = repo.snapshot().documents[KEY].replace("\n\n## 官方来源差异\n\n" + note, "")
    repo.activate(repo.stage(2, {LEAF: None, KEY: raw}, sources={KEY: source}), 2)
    monkeypatch.setattr(engine.comparison, "conflicts", lambda _: {})
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
    if budget:
        pages[BRAND] = BudgetExceeded("耗尽")
    else:
        pages[ARTICLE] = ValueError("超时")
    assert not update(repo)["complete"]
    assert not repo.snapshot().restrictions
    assert repo.rollback(2) == 2
    assert "未完成复核" in repo.snapshot().restrictions[LEAF]
    assert KEY in repo.snapshot().restrictions


@pytest.mark.parametrize("budget", [False, True])
def test_history_only_attachment_outage_is_persisted_before_rollback(site, budget):
    repo, pages = site
    update(repo)
    original = PICTURE.replace("poster", "archived")
    item = {**repo.assets()[PICTURE], "finalUrl": original}
    repo.activate(repo.stage(2, {}, assets={original: item}, links={KEY: [PICTURE, original]}), 2)
    repo.activate(repo.stage(3, {}, links={KEY: [PICTURE]}), 3)
    if budget:
        pages[PICTURE] = BudgetExceeded("耗尽")
    else:
        pages[original] = ValueError("超时")
    report = update(repo)
    assert not report["complete"] and report["candidate"] is None
    assert {"url": original, "reason": "耗尽" if budget else "超时"} in report["missingAssets"]
    assert KEY not in repo.snapshot().restrictions and KEY not in repo.snapshot(2).restrictions
    assert repo.rollback(3) == 3 and "未完成复核" in repo.snapshot().restrictions[KEY]


@pytest.mark.parametrize(("entry", "leaf", "section", "kind"), [
    ("/news/", "/news_2/", "SocialMedia", "news_catalog"),
    ("/wallpaper/", "/wallpaper_2/", "ServiceSupport", "wallpaper_catalog"),
    ("/vga/", "/Alloy/", "Products", "product_series"),
])
@pytest.mark.parametrize("timed_out", [True, False])
def test_unreached_dynamic_page_is_restricted_on_switch_and_export(
        site, monkeypatch, entry, leaf, section, kind, timed_out):
    repo, pages = site
    assert update(repo)["candidate"] == 2
    path = f"{section}/historic/index.md"
    external = "SocialMedia/ProductReviews/001.md"
    old = DOC.replace("AboutVASTARMOR", section).replace(BRAND, ORIGIN + leaf).replace("brand_vision", kind)
    manual = DOC.replace("AboutVASTARMOR", "SocialMedia").replace(BRAND, "https://example.org/manual").replace(
        "brand_vision", "product_review_entry")
    repo.activate(repo.stage(2, {path: old, external: manual}, sources={external: {"key": "legacy"}}), 2)
    repo.activate(repo.stage(3, {path: None, external: None}), 3)
    if timed_out:
        monkeypatch.setattr(adapters, "SEEDS", (BRAND, ORIGIN + entry))
        pages[ORIGIN + entry] = ValueError("入口超时")
    else:
        # No link to the historical page. An unrelated partial failure must not
        # leave that page eligible just because disappearance is unconfirmed.
        pages[PICTURE] = ValueError("原件超时")
    report = update(repo)
    assert not report["complete"] and not report["candidate"] and not repo.snapshot().restrictions
    assert not repo.missing_by_identity()
    archive = Repository(repo.path.parent / "historical.sqlite3")
    backup.export_database(repo.path, archive.path, version=3, revision=repo.head().revision)
    assert repo.rollback(3) == 3
    for view in (archive.snapshot(), repo.snapshot()):
        assert set(view.restrictions) == {path} and "未完成复核" in view.restrictions[path]
        assert view.documents[external] == manual


@pytest.mark.parametrize(("entry", "leaf", "section", "kind"), [
    ("/news/", "/news_2/", "SocialMedia", "news_catalog"),
    ("/wallpaper/", "/wallpaper_2/", "ServiceSupport", "wallpaper_catalog"),
    ("/vga/", "/Alloy/", "Products", "product_series"),
])
@pytest.mark.parametrize("origin", [ORIGIN, None, "https://www.vastarmor.com"])
def test_confirmed_absence_restricts_all_identical_copies_and_dependents(
        site, monkeypatch, entry, leaf, section, kind, origin):
    repo, pages = site
    parse = adapters.parse_page

    def parse_entry(url, raw):
        if url != ORIGIN + entry:
            return parse(url, raw)
        product = kind == "product_series"
        return adapters.Page((adapters.Record(
            f"{section}/index.md", url, "目录", "catalog" if product else kind, "# 目录",
            "catalog:graphics_cards" if product else f"{kind}:{entry}", ".entries", {"entries": []},
        ),))

    monkeypatch.setattr(adapters, "parse_page", parse_entry)
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ORIGIN + entry))
    pages[ORIGIN + entry] = b"<html>Index</html>"
    assert update(repo)["candidate"] == 2
    path = f"{section}/historic/index.md"
    dependent = "SocialMedia/ProductReviews/001.md"
    old = DOC.replace("AboutVASTARMOR", section).replace(BRAND, ORIGIN + leaf).replace("brand_vision", kind)
    manual = DOC.replace("AboutVASTARMOR", "SocialMedia").replace(BRAND, "https://example.org/manual").replace(
        "brand_vision", "product_review_entry")
    sources = {dependent: {"dependencies": [ORIGIN + leaf]}}
    if origin == ORIGIN:
        sources[path] = {"finalUrl": ORIGIN + leaf}
    elif origin:
        old = old.replace(ORIGIN, origin)
    repo.activate(repo.stage(2, {path: old, dependent: manual}, sources=sources), 2)
    repo.activate(repo.stage(3, {}), 3)
    identity = repo.identities()[path]
    assert identity == repo.identities(3)[path]

    # A transient outage leaves the same verified evidence usable in both copies.
    pages[ORIGIN + entry] = ValueError("入口超时")
    assert not update(repo)["complete"] and not repo.missing_by_identity()
    assert not repo.snapshot(3).restrictions and not repo.snapshot(4).restrictions

    commits = []
    restrict = repo.restrict_versions

    def capture(changes, **kwargs):
        commits.append({version: set(rows) for version, rows in changes.items()})
        return restrict(changes, **kwargs)

    monkeypatch.setattr(repo, "restrict_versions", capture)
    pages[ORIGIN + entry] = b"<html>Index</html>"
    report = update(repo)
    assert report["complete"] and not report["candidate"]
    assert repo.missing_by_identity() == {identity: 1}
    assert commits == [{3: {path, dependent}, 4: {path, dependent}}]
    archive = Repository(repo.path.parent / "history.sqlite3")
    backup.export_database(repo.path, archive.path, version=3, revision=repo.head().revision)
    assert repo.rollback(3) == 3
    for view in (archive.snapshot(), repo.snapshot(), repo.snapshot(4)):
        assert set(view.restrictions) == {path, dependent}
        assert view.documents[path] == old and view.documents[dependent] == manual
        assert {path, dependent} <= build_snapshot(view).restricted_paths.keys()


def test_history_only_absence_advances_once_per_round_across_all_retained_revisions(site, monkeypatch):
    repo, pages = site
    pages[ARTICLE] = _news("历史文章")
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    assert update(repo)["candidate"] == 2
    repo.activate(repo.stage(2, {}), 2)
    identity = repo.identities()[LEAF]
    repo.activate(repo.stage(3, {LEAF: None}), 3)
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
    pages[ARTICLE] = 404
    assert update(repo)["candidate"] is None
    assert repo.missing_by_identity() == {identity: 1} and not repo.missing()
    assert LEAF in repo.snapshot(2).documents and LEAF in repo.snapshot(3).documents
    repo.rollback(2)
    assert update(repo)["candidate"] and LEAF not in repo.snapshot().documents
    assert repo.missing_by_identity() == {identity: 2}


@pytest.mark.parametrize("existing_first", [None, True, False])
def test_two_urls_claiming_the_same_complete_sku_set_are_both_held_for_review(site, monkeypatch, existing_first):
    repo, pages = site
    model = "AH-9070XT16TVCC5BR8NJ"
    first, second = (ORIGIN + "/Alloy/" + stem + ".html" for stem in ("one", "two"))
    parse = adapters.parse_page

    def parse_product(url, raw):
        if url == BRAND:
            return parse(url, raw)
        stem = url.rsplit("/", 1)[1].split(".")[0]
        return adapters.Page((adapters.Record(
            f"Products/GraphicsCards/Alloy/{stem}.md", url, "产品", "product_detail",
            f"# 产品\n\n- 产品编号：{model}", "product_detail:" + url.removeprefix(ORIGIN),
            ".Pro_con", {"skus": [model]},
        ),))

    monkeypatch.setattr(adapters, "parse_page", parse_product)
    monkeypatch.setattr(engine.comparison, "conflicts", lambda _: {
        "official:brand_vision": [f"见[产品]({first})"]})
    pages[first] = pages[second] = f"<html>{model}</html>".encode()
    if existing_first is not None:
        monkeypatch.setattr(adapters, "SEEDS", (BRAND, first))
        assert update(repo)["candidate"] == 2
        assert not repo.snapshot().restrictions
    targets = (first, second) if existing_first is not False else (second, first)
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, *targets))
    report = update(repo)
    assert report["candidate"] and not report["complete"]
    products = [path for path in repo.sources() if path != KEY]
    assert len(products) == 2 and len({repo.identities()[path] for path in products}) == 2
    second_id = repo.identities()[next(p for p in products if repo.sources()[p]["url"] == second)]
    assert all(repo.sources()[path]["identityReview"] for path in products)
    assert all("changed_unverified" in raw for raw in repo.snapshot().documents.values())
    assert not update(repo)["candidate"]
    if existing_first is not None:
        path = "Products/GraphicsCards/Alloy/one.md"
        assert repo.sources()[path]["url"] == first
        archive = Repository(repo.path.parent / "prior.sqlite3")
        backup.export_database(repo.path, archive.path, version=2, revision=repo.head().revision)
        assert repo.rollback(2) == 2
        for view in (archive.snapshot(), repo.snapshot()):
            assert {path, KEY} <= view.restrictions.keys()
    else:
        assert repo.rollback(1) == 1

    # A rollback and a later disappearance do not constitute manual review.
    # Only the first URL is advertised. The archived second URL returns 404.
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, first))
    pages[second] = 404
    for _ in range(2):
        assert update(repo)["complete"]
        assert "changed_unverified" in repo.snapshot().documents[KEY]
    versions = repo.confirmed_versions()
    restrictions = {version: repo.snapshot(version).restrictions for version in versions}
    for _ in range(3):
        assert update(repo)["candidate"] is None
        assert repo.confirmed_versions() == versions
        assert {version: repo.snapshot(version).restrictions for version in versions} == restrictions
        assert "changed_unverified" in repo.snapshot().documents[KEY]
    for url in (first, BRAND):
        old = pages[url]
        pages[url] = ValueError("临时断网")
        assert update(repo)["candidate"] is None
        assert "changed_unverified" in repo.snapshot().documents[KEY]
        pages[url] = old

    # An exact return cancels only this URL's missing streak, never the
    # other reviewed document that happens to share its SKU group.
    path = next(p for p, source in repo.sources().items() if source.get("url") == first)
    first_id = repo.identities()[path]
    original = pages[first]
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
    for response, count in ((404, 1), (original, 0), (404, 1)):
        pages[first] = response
        assert update(repo)["complete"]
        assert repo.missing_by_identity().get(first_id, 0) == count
        assert repo.missing_by_identity()[second_id] == 2
        assert repo.sources()[path]["identityReview"]
        assert "changed_unverified" in repo.snapshot().documents[path]
    assert update(repo)["candidate"] and path not in repo.snapshot().documents
    pages[first] = original
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, first))
    assert update(repo)["candidate"] and first_id not in repo.missing_by_identity()
    assert repo.sources()[path]["identityReview"] and "changed_unverified" in repo.snapshot().documents[path]


def test_a_legacy_filename_collision_does_not_replace_an_unrelated_document(site, monkeypatch):
    repo, pages = site
    legacy = DOC.replace("AboutVASTARMOR", "SocialMedia").replace(BRAND, "https://example.org/original")
    repo.activate(repo.stage(1, {LEAF: legacy}), 1)
    identity = repo.identities()[LEAF]
    pages[ARTICLE] = _news("新文章")
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    assert update(repo)["complete"]
    assert repo.snapshot().documents[LEAF] == legacy and repo.identities()[LEAF] == identity
    document, = [path for path, source in repo.sources().items() if source.get("url") == ARTICLE]
    assert document != LEAF and "新文章" in repo.snapshot().documents[document]
    assert update(repo)["candidate"] is None


def test_conflicting_legacy_aliases_do_not_prevent_independent_verified_publication(site, monkeypatch):
    repo, pages = site
    duplicate = "AboutVASTARMOR/BrandVision/duplicate.md"
    repo.activate(repo.stage(1, {duplicate: DOC}), 1)
    pages[ARTICLE] = _news("新文章")
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    report = update(repo)
    assert report["candidate"] == 3 and not report["complete"]
    assert repo.identities()[KEY] != repo.identities()[duplicate]
    assert all(path in repo.snapshot().restrictions for path in (KEY, duplicate))
    assert LEAF not in repo.snapshot().restrictions and "新文章" in repo.snapshot().documents[LEAF]


@pytest.mark.parametrize("changed", [404, BODY + b"altered"])
def test_first_timeout_then_changed_original_closes_only_remaining_seed_evidence(site, monkeypatch, changed):
    repo, pages = site
    manifest = {
        "sources": [{"source_url": BRAND, "sha256": sha256(pages[BRAND]).hexdigest()}],
        "image_evidence": {"items": [{"source_urls": [PICTURE], "sha256": sha256(BODY).hexdigest()}]},
    }
    load = repo.maintenance
    monkeypatch.setattr(repo, "maintenance", lambda name: manifest if name == "source-manifest.json" else load(name))
    pages[PICTURE] = ValueError("timeout")
    assert update(repo)["candidate"] == 2 and KEY not in repo.snapshot(1).restrictions
    pages[PICTURE] = changed
    staged = engine.run(repo, check=False, cancelled=lambda: False, progress=lambda _: None)
    if staged["candidate"]:
        repo.discard(staged["candidate"])
    assert repo.rollback() == 1 and KEY in repo.snapshot().restrictions


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(("missing", "failure"), [(BRAND, ValueError), (ARTICLE, ValueError), (ARTICLE, BudgetExceeded)])
def test_unreachable_peer_preserves_prior_conflicts_and_date(site, monkeypatch, missing, failure, legacy):
    repo, pages = site
    pages[ARTICLE] = _news("型号")
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    note = f"以[下载页]({ARTICLE})为准，另见[产品详情]({BRAND})"
    if legacy:
        note = note.replace(ORIGIN, "https://www.vastarmor.com")

    def conflicts(records):
        return {k: [note] for k in records} if len(records) == 2 else {}

    monkeypatch.setattr(engine.comparison, "conflicts", conflicts)
    update(repo)
    before = repo.snapshot()
    old = pages[missing]
    pages[missing] = failure("timeout")
    assert update(repo)["candidate"] is None
    after = repo.snapshot()
    assert after.documents == before.documents and after.checked_at == before.checked_at
    assert not after.restrictions and set(after.warnings) == {LEAF, KEY}
    pages[missing] = old
    assert update(repo)["candidate"] is None and not repo.snapshot().warnings


def test_official_domain_alias_does_not_link_siblings_on_same_download_page():
    current = ORIGIN + "/download/"
    legacy = "https://www.vastarmor.com/download/"
    source = {"finalUrl": current, "conflicts": [f"[同页]({legacy}) [不同记录]({legacy}?v=2)"]}
    assert engine.comparison.dependencies(source) == [legacy + "?v=2"]
    peer = {"finalUrl": current, "dependencies": [legacy]}
    assert not engine.comparison.dependents({"a": source, "b": peer})
    assert engine.comparison.preserve_unavailable([], [f"[不同记录]({legacy}?v=2)"], {current}) == []


def test_round_trip_product_move_reuses_exact_sku_identity_before_filename_checks(site, monkeypatch):
    repo, pages = site
    original, moved = (ORIGIN + "/Alloy/" + stem + ".html" for stem in ("original", "moved"))
    model = "AH-9070XT16TVCC5BR8NJ"
    parse = adapters.parse_page

    def parse_product(url, raw):
        if url == BRAND:
            return parse(url, raw)
        stem = url.rsplit("/", 1)[1].split(".")[0]
        return adapters.Page((adapters.Record(
            f"Products/GraphicsCards/Alloy/{stem}.md", url, "产品", "product_detail",
            f"# 产品\n\n- 产品编号：{model}", "product_detail:" + url.removeprefix(ORIGIN),
            ".Pro_con", {"skus": [model]},
        ),))

    monkeypatch.setattr(adapters, "parse_page", parse_product)
    monkeypatch.setattr(engine.comparison, "conflicts", lambda _: {
        "official:brand_vision": [f"见[产品]({original})"]})
    identities = set()
    path = "Products/GraphicsCards/Alloy/original.md"
    for address in (original, moved, original):
        if identities:
            repo.set_missing({repo.identities()[path]: 1})
        pages[address] = f"<html>{model}</html>".encode()
        monkeypatch.setattr(adapters, "SEEDS", (BRAND, address))
        report = update(repo)
        assert report["complete"] and report["candidate"] and not repo.snapshot().restrictions
        assert address in repo.snapshot().documents[path]
        identities.add(repo.identities()[path])
        assert not repo.missing_by_identity()
        assert len(repo.snapshot().documents) == 2
    assert len(identities) == 1
    # Reusing a URL with different SKUs does not prove product continuity.
    old = repo.head().active
    model = "AH-907016DC5BRW4R"
    pages[original] = f"<html>{model}</html>".encode()
    assert update(repo)["candidate"]
    assert repo.sources()[path]["identityReview"] is True
    assert repo.identities()[path] not in identities and path in repo.snapshot(old).restrictions
    assert "changed_unverified" in repo.snapshot().documents[path]
    versions = repo.confirmed_versions()
    restrictions = {version: repo.snapshot(version).restrictions for version in versions}
    for _ in range(3):
        assert update(repo)["candidate"] is None
        assert repo.confirmed_versions() == versions
        assert {version: repo.snapshot(version).restrictions for version in versions} == restrictions
    assert "changed_unverified" in repo.snapshot().documents[KEY]


@pytest.fixture
def product_site(site, monkeypatch):
    repo, pages = site
    first, second = (ORIGIN + "/Alloy/" + stem + ".html" for stem in ("one", "two"))
    x, y = "AH-9070XT16TVCC5BR8NJ", "AH-907016DC5BRW4R"
    parse = adapters.parse_page

    def parse_product(url, raw):
        if url not in (first, second):
            return parse(url, raw)
        model = x if x.encode() in raw else y
        stem = url.rsplit("/", 1)[1].split(".")[0]
        return adapters.Page((adapters.Record(
            f"Products/GraphicsCards/Alloy/{stem}.md", url, "产品", "product_detail",
            f"# 产品\n\n- 产品编号：{model}", "product_detail:" + url.removeprefix(ORIGIN),
            ".Pro_con", {"skus": [model]},
        ),))

    def crawl(*rows, max_versions=3):
        for url, value in rows:
            pages[url] = f"<html>{value}</html>".encode() if isinstance(value, str) else value
        seeds = (BRAND, *(url for url, value in rows if value != 404))
        monkeypatch.setattr(adapters, "SEEDS", seeds)
        return update(repo, max_versions=max_versions)

    monkeypatch.setattr(adapters, "parse_page", parse_product)
    return repo, crawl, first, second, x, y


def test_unlisted_product_waits_for_a_verified_move_before_reusing_the_sku(product_site):
    repo, crawl, first, second, x, _ = product_site
    path = "Products/GraphicsCards/Alloy/one.md"
    assert crawl((first, x))["complete"]
    identity = repo.identities()[path]
    assert crawl()["pendingReviewCount"] == 1 and path in repo.snapshot().restrictions
    report = crawl((second, x))
    assert report["complete"] and report["pendingReviewCount"] == 0
    assert repo.identities()[path] == identity and repo.sources()[path]["url"] == second
    assert path not in repo.snapshot().restrictions and path in repo.snapshot(2).restrictions


@pytest.mark.parametrize("max_versions", [1, 3])
@pytest.mark.parametrize("both", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_reused_product_endpoint_does_not_mask_the_original_sku_at_its_new_address(
        product_site, max_versions, both, reverse):
    repo, crawl, first, second, x, y = product_site
    assert crawl((first, x), max_versions=max_versions)["complete"]
    path = "Products/GraphicsCards/Alloy/one.md"
    original = repo.identities()[path]
    assert crawl((first, 404), max_versions=max_versions)["complete"]
    assert repo.missing_by_identity() == {original: 1}
    rows = [(first, y), (second, x)]
    if reverse:
        rows.reverse()
    assert crawl(*rows, max_versions=max_versions)["complete"]
    new = "Products/GraphicsCards/Alloy/two.md"
    assert repo.identities()[new] == original and repo.identities()[path] != original
    assert not repo.missing_by_identity()
    for count in (1, 2):
        rows = [(first, 404 if both else y), (second, 404)]
        if reverse:
            rows.reverse()
        assert crawl(*rows, max_versions=max_versions)["complete"]
        if count == 1:
            assert repo.missing_by_identity()[original] == 1
            assert new in repo.snapshot().documents and path in repo.snapshot().documents
        else:
            assert new not in repo.snapshot().documents
            assert (path not in repo.snapshot().documents) == both


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("rollback", [False, True])
def test_old_address_of_a_moved_sku_cannot_restart_the_active_absence_count(product_site, reverse, rollback):
    repo, crawl, first, second, x, y = product_site
    one, two = "Products/GraphicsCards/Alloy/one.md", "Products/GraphicsCards/Alloy/two.md"
    assert crawl((first, x))["candidate"] == 2
    original = repo.identities()[one]
    moved = [(first, y), (second, x)]
    if reverse:
        moved.reverse()
    assert crawl(*moved)["candidate"] == 3
    assert repo.identities()[two] == original
    for count in (1, 2):
        report = crawl((first, x), (second, 404))
        assert report["complete"] and report["candidate"]
        assert repo.missing_by_identity()[original] == count
        assert repo.identities()[one] != original and repo.sources()[one]["identityReview"]
        assert "changed_unverified" in repo.snapshot().documents[one]
        if count == 1:
            assert repo.identities()[two] == original
            if rollback:
                assert repo.rollback(3) == 3
        else:
            assert two not in repo.snapshot().documents
    assert not crawl((first, x), (second, 404))["candidate"]
    assert repo.missing_by_identity()[original] == 2


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("seed", [True, False])
def test_confirmed_two_way_swap_keeps_both_original_identities(product_site, reverse, seed):
    repo, crawl, first, second, x, y = product_site
    one = "Products/GraphicsCards/Alloy/one.md"
    two = "Products/GraphicsCards/Alloy/two.md"
    if seed:
        def product(url, model):
            return (DOC.replace(BRAND, url.replace(".com.cn/", ".com/")).replace("AboutVASTARMOR", "Products")
                    .replace("brand_vision", "product_detail").replace("旧资料", f"- 产品编号：{model}"))
        repo.activate(repo.stage(1, {one: product(first, x), two: product(second, y)}), 1)
        assert all("key" not in repo.sources()[path] for path in (one, two))
    else:
        assert crawl((first, x), (second, y))["complete"]
    previous = repo.identities()
    if not seed:
        assert crawl((first, 404), (second, 404))["complete"]
        assert repo.missing_by_identity() == {previous[one]: 1, previous[two]: 1}
    rows = [(first, y), (second, x)]
    if reverse:
        rows.reverse()
    assert crawl(*rows)["complete"]
    assert repo.identities()[one] == previous[two] and repo.identities()[two] == previous[one]
    assert not repo.missing_by_identity() and not repo.snapshot().restrictions
    assert {one, two} <= repo.snapshot(2).restrictions.keys()
    assert not crawl(*rows)["candidate"]


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("failure", [ValueError, BudgetExceeded])
@pytest.mark.parametrize("reused", [False, True])
def test_uncertain_product_move_waits_for_all_advertised_details(product_site, failure, reverse, reused):
    repo, crawl, first, second, x, y = product_site
    assert crawl((first, x))["complete"]
    path = "Products/GraphicsCards/Alloy/one.md"
    original = repo.identities()[path]
    assert crawl((first, 404))["complete"]
    rows = ([(first, y), (second, failure("未能复核新地址"))] if reused
            else [(first, failure("未能复核旧地址")), (second, x)])
    report = crawl(*(reversed(rows) if reverse else rows))
    assert not report["complete"] and report["candidate"] is None
    assert repo.missing_by_identity() == {original: 1}
    assert repo.identities()[path] == original and repo.sources()[path]["url"] == first
    assert path in repo.snapshot().restrictions and not repo.sources()[path].get("identityReview")
    if reused:
        assert crawl((first, y), (second, x))["complete"]
        path = "Products/GraphicsCards/Alloy/two.md"
    else:
        assert crawl((second, x))["complete"]
    assert repo.identities()[path] == original and repo.sources()[path]["url"] == second
    assert not repo.missing_by_identity() and not repo.snapshot().restrictions


def _driver_page(*models):
    cards = ""
    for model in models:
        pairs = (("型号", model), ("更新时间", "2026-10"), ("软体语言", "中/英"),
                 ("文件大小", "874MB"), ("软件描述", "Adrenalin 26.10.2"))
        rows = "".join(f'<dd><span class="name">{name}</span><span class="wz">{val}</span></dd>'
                       for name, val in pairs)
        cards += f"""<div class="item"><div class="tit">显卡</div><dl>{rows}</dl>
            <div class="but"><a href="https://www.amd.com/">Win11 64</a></div></div>"""
    return f'<html><body><div class="download-list">{cards}</div></body></html>'.encode()


@pytest.mark.parametrize("split", [False, True])
def test_complete_driver_list_quarantines_removed_or_split_card_even_during_asset_outage(site, monkeypatch, split):
    repo, pages = site
    first, second, third = "AH-907016DC5BRW4R", "AH-907016DC5PRW4R", "AH-9070XT16TVCC5BR8NJ"
    download = ORIGIN + "/download/"
    path = f"ServiceSupport/DriverDownload/{first}-{second}.md"
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, download))
    pages[download] = _driver_page(f"{first}/{second}", third)
    assert update(repo)["complete"] and path in repo.snapshot().documents
    pages[download] = _driver_page(first, second, third) if split else _driver_page(third)
    pages[PICTURE] = ValueError("timeout")
    assert not update(repo)["complete"]
    assert path in repo.snapshot().restrictions and not repo.missing()
    pages[PICTURE] = BODY
    assert update(repo)["complete"] and repo.missing().get(path) == 1
    assert update(repo)["complete"] and path not in repo.snapshot().documents


def test_driver_restoration_waits_for_group_reconciliation(site, monkeypatch):
    repo, pages = site
    model, other = "AH-907016DC5BRW4R", "AH-907016DC5PRW4R"
    path = f"ServiceSupport/DriverDownload/{model}.md"
    download, group = ORIGIN + "/download/", ORIGIN + "/list_19/"
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, download))
    pages[download] = _driver_page(model, other)
    assert update(repo)["complete"]
    pages[download] = _driver_page(other)
    assert update(repo)["complete"] and repo.missing() == {path: 1}
    pages[download] = _driver_page(model, other).replace(b"<body>", """<body><div class="download-menu">
        <a href="/download/" class="active">全部</a><a href="/list_19/">系列</a></div>""".encode())
    pages[group] = ValueError("分组超时")
    report = update(repo)
    assert not report["complete"] and group in str(report["errors"])
    assert path in repo.snapshot().restrictions and repo.missing() == {path: 1}
    pages[download] = _driver_page(model, other)
    assert update(repo)["complete"] and path not in repo.snapshot().restrictions and not repo.missing()


def _wallpaper(title):
    return f"""<html><body><div class="wallpaper-list"><div class="item"><div class="tit">{title}</div>
        <ul><li data-img="{PICTURE}">1920*1080</li></ul></div></div>
        <div class="Pages"><a class="page-num page-num-current" href="/wallpaper/">1</a></div></body></html>""".encode()


@pytest.mark.parametrize("active_has_evidence", [False, True])
def test_incomplete_wallpaper_pagination_protects_unseen_rows_on_a_parsed_page(
        site, monkeypatch, active_has_evidence):
    repo, pages = site
    first, second = ORIGIN + "/wallpaper/", ORIGIN + "/wallpaper_2/"
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, first))
    pages[first] = _wallpaper("旧壁纸")
    assert update(repo)["candidate"] == 2
    path = next(k for k, v in repo.sources().items() if v.get("key") == "wallpaper:旧壁纸")
    if active_has_evidence:
        repo.activate(repo.stage(2, {}), 2)
    else:
        repo.rollback(1)
    pages[first] = _wallpaper("新壁纸").replace(
        b"1</a>", b'1</a><a class="page-num" href="/wallpaper_2/">2</a>')
    pages[second] = ValueError("分页超时")
    report = update(repo)
    assert not report["complete"] and not repo.missing_by_identity()
    assert repo.assets()[PICTURE]["sha256"] == repo.assets(2)[PICTURE]["sha256"]
    if active_has_evidence:
        assert path in repo.snapshot().documents and path not in repo.snapshot().restrictions
    archive = Repository(repo.path.parent / "prior.sqlite3")
    backup.export_database(repo.path, archive.path, version=2, revision=repo.head().revision)
    assert repo.rollback(2) == 2
    for view in (archive.snapshot(), repo.snapshot()):
        assert (path in view.restrictions) is not active_has_evidence


def test_wallpaper_removal_is_independent_of_unrelated_page_failure(site, monkeypatch):
    repo, pages = site
    url = ORIGIN + "/wallpaper/"
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, url))
    pages[url] = _wallpaper("旧壁纸")
    assert update(repo)["complete"]
    path = next(k for k, v in repo.sources().items() if v.get("key") == "wallpaper:旧壁纸")
    pages[url] = _wallpaper("新壁纸")
    pages[BRAND] = ValueError("timeout")
    assert not update(repo)["complete"] and path in repo.snapshot().restrictions
    assert not repo.missing()


@pytest.mark.parametrize("filter_page", [False, True])
def test_wallpaper_restoration_waits_for_complete_pagination(site, monkeypatch, filter_page):
    repo, pages = site
    url = ORIGIN + "/wallpaper/"
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, url))
    pages[url] = _wallpaper("旧壁纸")
    assert update(repo)["complete"]
    path = next(k for k, v in repo.sources().items() if v.get("key") == "wallpaper:旧壁纸")
    pages[url] = _wallpaper("新壁纸")
    assert update(repo)["complete"] and path in repo.snapshot().restrictions
    if filter_page:
        pages[url] = _wallpaper("旧壁纸").replace(b"<body>", """<body><div class="category_pull"><div>
            <div class="name">日期</div><div class="txt">全部</div><a href="/wallpaper/">全部</a>
            <a href="/wallpaper/?ext_date=2024">2024</a></div></div>""".encode())
        pages[url + "?ext_date=2024"] = ValueError("筛选页超时")
    else:
        pages[url] = _wallpaper("旧壁纸").replace(
            b"1</a>", b'1</a><a class="page-num" href="/wallpaper_2/">2</a>')
        pages[ORIGIN + "/wallpaper_2/"] = ValueError("分页超时")
    assert not update(repo)["complete"]
    assert path in repo.snapshot().restrictions and repo.missing() == {path: 1}
    pages[url] = _wallpaper("旧壁纸")
    assert update(repo)["complete"] and path not in repo.snapshot().restrictions


def test_known_dead_wallpaper_url_cannot_return_on_network_failure(site, monkeypatch):
    repo, pages = site
    url = ORIGIN + "/wallpaper/"
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, url))
    pages[url] = _wallpaper("壁纸")
    assert update(repo)["complete"]
    path = next(k for k, v in repo.sources().items() if v.get("key") == "wallpaper:壁纸")
    for bad in (404, ValueError("timeout")):
        pages[PICTURE] = bad
        assert not update(repo)["complete"]
        assert url in repo.snapshot().documents[path] and PICTURE not in repo.snapshot().documents[path]
        assert PICTURE in repo.sources()[path]["officialText"] and "changed_unverified" in repo.snapshot().documents[path]
    pages[PICTURE] = BODY
    assert update(repo)["complete"] and PICTURE in repo.snapshot().documents[path]


def test_dead_wallpaper_survives_unlinked_versions_and_requires_fresh_bytes(site, monkeypatch):
    repo, pages = site
    url = ORIGIN + "/wallpaper/"
    other = PICTURE.replace("poster", "new")
    monkeypatch.setattr(adapters, "SEEDS", (url,))
    pages[url] = _wallpaper("壁纸")
    pages[PICTURE] = 404
    assert not update(repo)["complete"] and repo.withdrawn() == {PICTURE}
    path = next(k for k, v in repo.sources().items() if v.get("key") == "wallpaper:壁纸")
    pages[url] = pages[url].replace(PICTURE.encode(), other.encode())
    pages[other] = BODY
    assert update(repo)["complete"] and other in repo.snapshot().documents[path]
    repo = Repository(repo.path)
    pages[url] = _wallpaper("壁纸")
    for failure in (ValueError("timeout"), 304):
        pages[PICTURE] = failure
        assert not update(repo)["complete"]
        assert PICTURE not in repo.snapshot().documents[path]
        assert "changed_unverified" in repo.snapshot().documents[path]
    pages[PICTURE] = BODY
    assert update(repo, check=True)["complete"] and repo.withdrawn() == {PICTURE}
    assert update(repo)["complete"] and not repo.withdrawn()
    assert PICTURE in repo.snapshot().documents[path]


def test_unchanged_conflict_keeps_old_date_even_when_an_asset_forces_publication(site, monkeypatch):
    repo, pages = site
    pages[ARTICLE] = _news("型号")
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    note = f"以[下载页]({ARTICLE})为准，另见[产品详情]({BRAND})"

    class FixedDate(datetime):
        day_of_month = 14

        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, cls.day_of_month, tzinfo=tz)

    monkeypatch.setattr(engine, "datetime", FixedDate)
    monkeypatch.setattr(engine.comparison, "conflicts", lambda records: {
        "official:brand_vision": [note]} if len(records) == 2 else {})
    assert update(repo)["complete"] and note in repo.snapshot().documents[KEY]
    FixedDate.day_of_month = 17
    pages[ARTICLE] = ValueError("timeout")
    pages[PICTURE] = BODY + b"updated"
    assert update(repo)["candidate"] == 3
    new = repo.snapshot()
    assert note in new.documents[KEY] and KEY in new.warnings
    assert 'verified_at = "2026-12-14"' in new.documents[KEY]


@pytest.mark.parametrize("failure", [404, "redirect", "asset", "derived"])
def test_restrictions_for_both_versions_are_committed_as_one_decision(site, monkeypatch, failure):
    repo, pages = site
    pages[ARTICLE] = _news("不相关")
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    if failure == "derived":
        note = f"以[下载页]({ARTICLE})为准，另见[产品详情]({BRAND})"
        monkeypatch.setattr(engine.comparison, "conflicts", lambda records: {"news_article:/news/News1.html": [note]})
    update(repo)
    repo.activate(repo.stage(2, {}), 2)
    assert repo.head().active == 3 and KEY not in repo.snapshot(2).restrictions
    calls = []
    save = repo.restrict_versions

    def restrict(versions, *, withdrawn=None, memberships=None):
        calls.append((versions, withdrawn))
        save(versions, withdrawn=withdrawn, memberships=memberships)
        raise CancelledError

    monkeypatch.setattr(repo, "restrict_versions", restrict)
    if failure == "redirect":
        async def redirect(self, url, **_):
            return Response(ORIGIN + "/", 200, {}, b"<html>redirected</html>")

        monkeypatch.setattr(Fetcher, "get", redirect)
    elif failure == "derived":
        pages[BRAND] = brand("变更")
    else:
        pages[PICTURE if failure == "asset" else BRAND] = 404
    epoch = repo.head().epoch
    with pytest.raises(CancelledError):
        engine.run(repo, check=False, cancelled=lambda: False, progress=lambda _: None)
    assert len(calls) == 1 and repo.head().epoch == epoch + 1
    expected = {KEY, LEAF} if failure == "derived" else {KEY}
    assert {v: set(rows) for v, rows in calls[0][0].items()} == {2: expected, 3: expected}
    assert KEY in repo.snapshot(2).restrictions and KEY in repo.snapshot(3).restrictions
    if failure == "asset":
        assert calls[0][1] == {PICTURE: True} and PICTURE in repo.withdrawn()


@pytest.mark.parametrize("legacy", [False, True])
def test_fragment_alias_does_not_restore_dead_resource_or_hide_a_different_query(site, monkeypatch, legacy):
    repo, pages = site
    url = ORIGIN + "/wallpaper/"
    first, second = PICTURE + "?v=1", PICTURE + "?v=2"
    monkeypatch.setattr(adapters, "SEEDS", (url,))

    def listing(target):
        return _wallpaper("壁纸").replace(PICTURE.encode(), target.encode())

    pages[url] = listing(first)
    pages[first] = 404
    assert not update(repo)["complete"] and repo.withdrawn() == {first}
    path = next(k for k, v in repo.sources().items() if v.get("key") == "wallpaper:壁纸")
    if legacy:
        # Simulate existing databases whose keys contained the complete href.
        repo.restrict_versions({}, withdrawn={first: False, first + "#old": True, first + "#other": True})
        source = repo.sources()[path]
        source["withdrawn"] = [first + "#old"]
        repo.refresh(repo.head().active, sources={path: source}, assets={})
    pages[url] = listing(first + "#preview")
    pages[first] = ValueError("timeout")
    assert not update(repo)["complete"] and first not in repo.snapshot().documents[path]
    assert first + "#preview" in repo.sources()[path]["officialText"]
    pages[url] = listing(second + "#preview")
    pages[second] = BODY
    assert update(repo)["complete"] and second + "#preview" in repo.snapshot().documents[path]
    assert repo.links()[path] == [second] and repo.withdrawn()
    pages[url] = listing(first + "#download")
    pages[first] = 304
    assert not update(repo)["complete"] and first not in repo.snapshot().documents[path]
    pages[first] = BODY
    assert update(repo)["complete"] and first + "#download" in repo.snapshot().documents[path]
    assert repo.links()[path] == [first] and not repo.withdrawn()


def test_fragment_variants_share_one_fetch_and_keep_external_link_fragments(site):
    repo, pages = site
    external = "https://mp.weixin.qq.com/s/entry#details"
    pages[BRAND] = brand().replace(b"</div></html>", (
        f'<img src="{PICTURE}#preview"><img src="{PICTURE}#full">'
        f'<a href="{external}">外部入口</a></div></html>').encode())
    result = update(repo)
    assert result["complete"] and result["counts"]["assets"] == 1
    assert repo.links()[KEY] == [PICTURE]
    assert external in repo.snapshot().documents[KEY]
    legacy = PICTURE + "#old"
    version = repo.stage(repo.head().active, {}, assets={legacy: repo.assets()[PICTURE]}, links={KEY: [legacy]})
    repo.activate(version, repo.head().active)
    pages[PICTURE] = ValueError("timeout")
    assert not update(repo)["complete"] and repo.links()[KEY] == [legacy]
    pages[PICTURE] = BODY + b"altered"
    report = update(repo)
    assert any(c["kind"] == "asset" for c in report["changes"])
    assert KEY in repo.snapshot(version).restrictions and repo.links()[KEY] == [PICTURE]
    assert external in repo.snapshot().documents[KEY]


def test_seed_asset_keys_keep_query_versions_distinct():
    one, two = PICTURE + "?v=1", PICTURE + "?v=2"
    items = [{"source_urls": [url + "#preview"], "sha256": digest} for url, digest in ((one, "a"), (two, "b"))]
    hashes = engine.comparison.seed_hashes({"image_evidence": {"items": items}})
    assert hashes == {"/static/upload/poster.png?v=1": "a", "/static/upload/poster.png?v=2": "b"}


@pytest.mark.parametrize("retargeted", [True, False])
def test_seed_banner_target_verified_before_detail_or_rollback(site, monkeypatch, retargeted):
    repo, pages = site
    root = Path(__file__).resolve().parents[1] / "src/vastarmorai-materials"
    path = "Products/GraphicsCards/Alloy/product49.md"
    product = (root / path).read_text(encoding="utf-8")
    url = ORIGIN + "/Alloy/product49.html"
    image = ORIGIN + "/static/upload/image/20260325/1774425804148354.jpg"
    home = "SocialMedia/OfficialChannels.md"
    channels = DOC.replace(BRAND, "https://www.vastarmor.com/").replace(
        "brand_vision", "official_channels").replace("AboutVASTARMOR", "SocialMedia")
    # The independent product has the same navigation links but cites no banner.
    other = "Products/GraphicsCards/Alloy/other.md"
    unrelated = product.split("## 官网首页介绍")[0].replace("product49", "other").replace(
        "AH-9060XTLP16TSSB3N", "AH-NAVONLY")
    repo.activate(repo.stage(1, {home: channels, path: product, other: unrelated}), 1)
    repo.activate(repo.stage(2, {}), 2)
    pages[ORIGIN + "/"] = b"<html>Homepage</html>"
    monkeypatch.setattr(adapters, "SEEDS", (ORIGIN + "/", url))
    previous = engine.parse_document(home, channels)
    target_url = url.replace("product49", "other") if retargeted else url
    banner = {"url": target_url, "images": [image]}
    record = adapters.Record(home, ORIGIN + "/", previous.title, "official_channels", previous.body,
                             "official:official_channels", ".footer", {"banners": [banner]}, asset_urls=(image,))
    monkeypatch.setattr(adapters, "parse_page", lambda *_: adapters.Page((record,)))

    def interrupt(progress):
        if progress["phase"] == "pages" and progress["done"] == 1:
            raise CancelledError

    with pytest.raises(CancelledError):
        engine.run(repo, check=False, cancelled=lambda: False, progress=interrupt)
    archive = Repository(repo.path.parent / "history.sqlite3")
    backup.export_database(repo.path, archive.path, version=2, revision=repo.head().revision)
    assert repo.rollback(2) == 2
    for view in (archive.snapshot(), repo.snapshot(), repo.snapshot(3)):
        assert (path in view.restrictions) == retargeted
        assert (path in build_snapshot(view).restricted_paths) == retargeted
        assert other not in view.restrictions


def test_shipped_seed_citations_bind_only_reviewed_targets_and_originals(site):
    folder = site[0].path.parent
    repo = Repository(folder / "shipped.sqlite3")
    repo.initialize(Path(__file__).resolve().parents[1] / "src/vastarmorai-materials")
    evidence = engine.Evidence(repo)
    home, manual = ORIGIN + "/", ORIGIN + "/Manual/"
    hashes = engine.comparison.seed_hashes(repo.maintenance("source-manifest.json"))
    products = {path for path, doc in evidence.docs.items() if "## 官网首页介绍\n" in doc.body}
    assert len(products) == 8 and set(evidence.citations[home]) == products
    assert set(evidence.citations[manual]) == {"SocialMedia/OfficialChannels.md"}

    def current(url):
        return url.replace("https://www.vastarmor.com/", home)

    for url, citations in evidence.citations.items():
        single = {path: image for path, [image] in citations.items()}
        banners = [{"url": current(target), "images": [current(image)]}
                   for target, image, _ in single.values() if target]
        facts = {"banners": banners} if url == home else {
            "manual_images": [current(image) for _, image, _ in single.values()]}
        kind = "official_channels" if url == home else "user_manual"
        record = adapters.Record("index.md", url, "更新导航", kind, "# 更新导航", kind, ".links", facts)
        assert not evidence.changed_citations(url, adapters.Page((record,)))
        for path, (_, image, digest) in single.items():
            assert hashes[engine.asset_key(image)] == digest
            assert not evidence.original(current(image), digest, hashes)[0]
            assert path in evidence.original(current(image), "0" * 64, hashes)[0]
        assert set(evidence.changed_citations(url, adapters.Page(()))) == set(citations)


@pytest.mark.parametrize("change", ["menu", "other_link", "other_bytes", "target", "image", "bytes", "conflict",
                                    "legacy_duplicate"])
def test_structured_banner_only_tracks_its_target_and_originals(site, monkeypatch, change):
    repo, pages = site
    home = ORIGIN + "/"
    url = ORIGIN + "/Alloy/one.html"
    model = "AH-9070XT16TVCC5BR8NJ"
    path = "Products/GraphicsCards/Alloy/one.md"
    key = "product_detail:/Alloy/one.html"
    hero, other = (PICTURE.replace("poster", name) for name in ("hero", "other"))
    banners = [{"url": url, "images": [hero]}, {"url": url.replace("one", "two"), "images": [other]}]
    parse = adapters.parse_page

    def parse_record(address, raw):
        if address == BRAND:
            return parse(address, raw)
        if address == url:
            return adapters.Page((adapters.Record(
                path, url, "产品", "product_detail", f"# 产品\n\n- 产品编号：{model}", key, ".info", {"skus": [model]},
            ),))
        return adapters.Page((
            adapters.Record("ServiceSupport/index.md", home, "菜单", "catalog", "# 菜单\n" + raw.decode(),
                            "catalog:support", ".nav", {"entries": []}),
            adapters.Record("SocialMedia/OfficialChannels.md", home, "渠道", "official_channels", "# 渠道",
                            "official:official_channels", ".footer", {"banners": [row.copy() for row in banners]},
                            asset_urls=tuple(dict.fromkeys(row["images"][0] for row in banners))),
        ))

    monkeypatch.setattr(adapters, "SEEDS", (BRAND, home, url))
    monkeypatch.setattr(adapters, "parse_page", parse_record)
    if change == "conflict":
        monkeypatch.setattr(engine.comparison, "conflicts", lambda _: {key: [f"产品对照见[首页]({home})"]})
    pages[home] = b"support"
    pages[url] = f"<html>{model}</html>".encode()
    pages[hero] = pages[other] = BODY
    if change == "legacy_duplicate":
        # Simulate a pre-upgrade store that hashed cloned homepage slides.
        banners.append(banners[0])
        assert update(repo)["candidate"] == 2
        assert len(repo.sources()[path]["facts"]["banners"]) == 2
        banners.pop()
        assert not update(repo)["candidate"] and not repo.snapshot().restrictions
        banners[0]["images"] = [other]
        assert update(repo)["candidate"] == 3
        assert path in repo.snapshot(2).restrictions
        return
    assert update(repo)["candidate"] == 2
    source = repo.sources()[path]
    assert source["facts"]["banners"] == banners[:1]
    assert source["dependencies"] == ([home] if change == "conflict" else [])
    # Older databases persisted the entire homepage as a dependency.
    repo.activate(repo.stage(2, {}, sources={path: {**source, "dependencies": [home]}}), 2)
    if change in {"menu", "conflict"}:
        pages[home] = b"support update"
    elif change == "other_link":
        banners[1]["url"] = url.replace("one", "three")
    elif change == "target":
        banners[0]["url"] = url.replace("one", "three")
    elif change == "image":
        banners[0]["images"] = [other]
    else:
        pages[hero if change == "bytes" else other] = BODY + b"changed"

    def interrupt(progress):
        if change.endswith("bytes"):
            if progress["phase"] == "compare":
                raise CancelledError
        elif progress["phase"] == "pages" and progress["done"] == 2:
            raise CancelledError

    with pytest.raises(CancelledError):
        engine.run(repo, check=False, cancelled=lambda: False, progress=interrupt)
    assert repo.rollback(2) == 2
    restricted = change in {"target", "image", "bytes", "conflict"}
    for view in (repo.snapshot(), repo.snapshot(3)):
        assert (path in view.restrictions) == restricted
        assert (path in build_snapshot(view).restricted_paths) == restricted


@pytest.mark.parametrize("cap,window", [(4, 4), (5, 10), (12, 24), (16, 24), (24, 24)])
def test_window_includes_buffered_pages_and_originals_and_commits_in_discovery_order(site, monkeypatch, cap, window):
    repo, pages = site
    articles = [ORIGIN + f"/news/News{i}.html" for i in range(window + 1)]
    pictures = [ORIGIN + f"/static/{i}.png" for i in range(window + 1)]
    for i, (url, image) in enumerate(zip(articles, pictures, strict=True)):
        pages[url] = _news(f'新闻 {i}<img src="{image}">')
        pages[image] = BODY + bytes([i])
    articles.append(BRAND)
    pictures.append(PICTURE)
    monkeypatch.setattr(adapters, "SEEDS", tuple(articles))
    main = get_ident()
    writes = []
    lock = Lock()

    def monitor(module, name, size):
        # 等其余位置完成核验。队首返回前，下一项不能进入窗口。
        verify = getattr(module, name)
        pair = Barrier(2, timeout=3)
        ready = Event()
        started = completed = active = 0

        def checked(*args):
            nonlocal started, completed, active
            assert get_ident() != main
            with lock:
                started += 1
                active += 1
                assert active <= 2
                first_pair = started <= 2
            if first_pair:
                pair.wait()
            result = verify(*args)
            with lock:
                active -= 1
                completed += 1
                if completed == size - 1:
                    ready.set()
            return result

        monkeypatch.setattr(module, name, checked)
        return ready

    pages_ready = monitor(adapters, "parse_page", cap)
    images_ready = monitor(assets, "_mime", window)
    get = Fetcher.get
    save = repo.put_blob
    requested = []

    async def delayed(self, url, *, asset=False, conditional=None):
        requested.append(url)
        if url in (articles[0], pictures[0]):
            ready = images_ready if asset else pages_ready
            with anyio.fail_after(5):
                while not ready.is_set():
                    await anyio.sleep(.005)
            assert requested == (articles + pictures[:window] if asset else articles[:cap])
            assert len(writes) == (len(articles) if asset else 0)
        return await get(self, url, asset=asset, conditional=conditional)

    def record(data):
        assert get_ident() == main
        assert isinstance(data, originals.Blob)
        assert data.digest == sha256(data.data).hexdigest()
        writes.append(data.data)
        return save(data)

    monkeypatch.setattr(Fetcher, "get", delayed)
    monkeypatch.setattr(repo, "put_blob", record)
    limits = CrawlLimits(max_in_flight=cap)
    report = engine.run(repo, check=False, cancelled=lambda: False, progress=lambda _: None, limits=limits)
    assert report["complete"]
    stats = report["collection"]
    assert stats["settings"] == limits.as_dict()
    assert stats["peakParsers"] == stats["effectiveThreads"] == 2
    assert 1 <= stats["mainAssets"]["peakBuffered"] <= window
    assert stats["mainAssets"]["peakBufferedBytes"] <= window * (len(BODY) + 1)
    assert writes == [pages[url] for url in articles + pictures]


def test_prepared_original_keeps_its_digest_through_storage(site, monkeypatch):
    repo, _ = site
    calls = []
    digest = sha256(BODY).hexdigest()

    def fingerprint(data):
        calls.append(data)
        return sha256(data).hexdigest()

    monkeypatch.setattr(originals, "fingerprint", fingerprint)
    with pytest.raises(TypeError):
        originals.Blob(bytearray(BODY))
    blob = originals.Blob(BODY)
    assert repo.put_blob(blob) == digest and calls == [BODY]
    assert repo.put_blob(BODY) == digest and calls == [BODY, BODY]


@pytest.mark.parametrize("status", [429, 503])
async def test_oversized_headers_still_trigger_shared_backoff(monkeypatch, status):
    @asynccontextmanager
    async def stream(*args, **kwargs):
        yield httpcore.Response(status, headers={"Retry-After": "15", "X-Pad": "a" * fetcher.HEADER_LIMIT})

    async with Fetcher(lambda: False) as transport:
        monkeypatch.setattr(transport.pool, "stream", stream)
        start = fetcher.monotonic()
        with pytest.raises(ValueError, match="响应头过大"):
            await transport.get(BRAND)
        assert transport.requests_per_second == 1
        assert transport.next_start >= start + 15


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("rate", [1, 2, 4, 8])
async def test_redirects_retries_and_other_requests_share_round_rate(monkeypatch, status, rate):
    now = 100.
    starts = []
    sleep = anyio.sleep

    async def advance(delay):
        nonlocal now
        now += delay
        await sleep(0)

    @asynccontextmanager
    async def stream(method, url, **kwargs):
        starts.append(now)
        if len(starts) == 1:
            yield httpcore.Response(302, headers={"Location": "/news/"})
        elif len(starts) == 2:
            yield httpcore.Response(status, headers={"Retry-After": "7"})
            assert transport.requests_per_second == 1
            assert transport.next_start >= now + 7
        else:
            yield httpcore.Response(200, content=b"ok")

    monkeypatch.setattr(fetcher, "monotonic", lambda: now)
    monkeypatch.setattr(anyio, "sleep", advance)
    async with Fetcher(lambda: False, limits=CrawlLimits(requests_per_second=rate)) as transport:
        monkeypatch.setattr(transport.pool, "stream", stream)
        async with anyio.create_task_group() as group:
            group.start_soon(transport.get, BRAND)
            group.start_soon(transport.get, ARTICLE)
        assert transport.requests_per_second == 1
        assert transport.requests == 4
    step = 1 / rate
    assert starts == pytest.approx([100, 100 + step, 107 + step, 108 + step])
    async with Fetcher(lambda: False) as fresh:
        assert fresh.requests_per_second == 2


@pytest.mark.parametrize("rate", [True, 0, 9, 1.0, "2"])
def test_invalid_request_rate_is_rejected_before_network(site, rate):
    repo, _ = site
    with pytest.raises(ValueError, match="requestsPerSecond"):
        engine.run(repo, check=False, cancelled=lambda: False, progress=lambda _: None, limits=CrawlLimits(requests_per_second=rate))
    assert repo.head().pending is None


def test_streaming_original_updates_bytes_while_waiting_for_ordered_commit(site, monkeypatch):
    repo, pages = site
    received = anyio.Event()
    downloads = []
    fetch = Fetcher.get

    async def stream(self, url, **kwargs):
        if url != PICTURE:
            return await fetch(self, url, **kwargs)
        downloads.append(url)
        self.requests += 1
        self.attempted.add(url)
        self.bytes += 1
        with anyio.fail_after(5):
            await received.wait()
        self.bytes += len(BODY) - 1
        return Response(url, 200, {}, BODY)

    def progress(value):
        if value["phase"] == "assets" and value["bytes"] == len(pages[BRAND]) + 1:
            assert (value["done"], value["total"]) == (0, 1)
            received.set()

    monkeypatch.setattr(Fetcher, "get", stream)
    report = engine.run(repo, check=True, cancelled=lambda: False, progress=progress)
    assert received.is_set() and downloads == [PICTURE]
    assert report["complete"] and not report["candidate"]


def test_cancel_drops_completed_pages_waiting_behind_a_stalled_request(site, monkeypatch):
    repo, pages = site
    stop = Event()
    pages[ARTICLE] = _news("已核验但尚未轮到写入")
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    parse = engine._parse

    def verified(*args):
        page = parse(*args)
        stop.set()
        return page

    async def get(self, url, **kwargs):
        if url == BRAND:
            with anyio.fail_after(3):
                await anyio.sleep_forever()
        return Response(url, 200, {}, pages[url])

    monkeypatch.setattr(Fetcher, "get", get)
    monkeypatch.setattr(engine, "_parse", verified)
    with pytest.raises(CancelledError):
        engine.run(repo, check=False, cancelled=stop.is_set, progress=lambda _: None)
    assert not repo.head().pending and not repo.snapshot().restrictions
    assert not repo.has_blob(sha256(pages[ARTICLE]).hexdigest())


def test_asset_budget_leaves_all_later_originals_unverified(site, monkeypatch):
    repo, pages = site
    second = ORIGIN + "/static/second.png"
    pages[BRAND] = pages[BRAND].replace(b"</div></html>", f'<img src="{second}"></div></html>'.encode())
    pages[second] = BODY + b"second"
    get = Fetcher.get
    buffered = anyio.Event()

    async def delayed(self, url, **kwargs):
        if url == PICTURE:
            with anyio.fail_after(3):
                await buffered.wait()
            raise BudgetExceeded("本轮流量已耗尽")
        if url == second:
            buffered.set()
        return await get(self, url, **kwargs)

    monkeypatch.setattr(Fetcher, "get", delayed)
    report = update(repo)
    assert not report["complete"] and not repo.missing_by_identity()
    assert report["missingAssets"] == [{"url": url, "reason": "本轮流量已耗尽"} for url in (PICTURE, second)]
    assert not repo.assets() and not repo.has_blob(sha256(pages[second]).hexdigest())


@pytest.mark.parametrize("cancelled", [True, False])
def test_buffered_withdrawal_survives_interrupted_predecessor(site, monkeypatch, cancelled):
    repo, pages = site
    second = ORIGIN + "/static/second.png"
    pages[BRAND] = pages[BRAND].replace(b"</div></html>", f'<img src="{second}"></div></html>'.encode())
    pages[second] = BODY + b"second"
    assert update(repo)["complete"]
    version = repo.head().active
    pages[second] = 410
    stop = Event()
    get = Fetcher.get

    async def delayed(self, url, **kwargs):
        if url == PICTURE:
            with anyio.fail_after(3):
                while not stop.is_set():
                    await anyio.sleep(.005)
            raise BudgetExceeded("本轮流量已耗尽")
        response = await get(self, url, **kwargs)
        if url == second:
            stop.set()
        return response

    monkeypatch.setattr(Fetcher, "get", delayed)
    if cancelled:
        with pytest.raises(CancelledError):
            engine.run(repo, check=False, cancelled=stop.is_set, progress=lambda _: None)
        assert repo.head().pending is None
    else:
        report = update(repo)
        assert not report["complete"]
        reasons = {item["url"]: item["reason"] for item in report["missingAssets"]}
        assert "410" in reasons[second] and "流量" in reasons[PICTURE]
    assert second in repo.withdrawn() and PICTURE not in repo.withdrawn()
    assert KEY in snapshot(repo.path, version).restrictions
    assert not repo.missing_by_identity()


def _interrupt_after_verification(repo, monkeypatch, first, buffered, *, cancel, check=False, publish=None):
    """Let the head request fail only after its successor is ready for ordered consumption."""
    ready = anyio.Event()
    stop = Event()
    run = engine._Pending.run
    get = Fetcher.get

    async def signal(self, prepare):
        await run(self, prepare)
        if self.url == buffered:
            ready.set()

    async def delayed(self, url, **kwargs):
        if url != first:
            return await get(self, url, **kwargs)
        with anyio.fail_after(3):
            await ready.wait()
            if cancel:
                stop.set()
                await anyio.sleep_forever()
        raise BudgetExceeded("本轮流量已耗尽")

    with monkeypatch.context() as patch:
        patch.setattr(engine._Pending, "run", signal)
        patch.setattr(Fetcher, "get", delayed)
        if check:
            for name in ("put_blob", "set_missing", "restrict_versions", "refresh", "stage"):
                patch.setattr(repo, name, lambda *args, **kwargs: pytest.fail("检查模式写入了资料库"))
        if cancel:
            with pytest.raises(CancelledError):
                engine.run(repo, check=check, cancelled=stop.is_set, progress=lambda _: None)
        else:
            report = engine.run(repo, check=check, cancelled=stop.is_set, progress=lambda _: None)
            if publish is None:
                assert not report["complete"] and report["candidate"] is None
            else:
                assert not report["complete"] and report["errors"] == ["本轮流量已耗尽"]
                assert report["candidate"] == repo.head().pending == publish
                repo.activate(publish, repo.head().active, report=report)
    assert ready.is_set() and repo.head().pending is None


@pytest.mark.parametrize("asset", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize(("changed", "check"), [(True, False), (False, False), (True, True)])
def test_buffered_change_restricts_all_copies_and_dependents_without_publication(
        site, monkeypatch, asset, cancel, changed, check):
    repo, pages = site
    picture = ORIGIN + "/static/article.png"
    pages[ARTICLE] = _news(f'旧新闻<img src="{picture}">')
    pages[picture] = BODY + b"article"
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    note = f"编号见[文章]({ARTICLE})"
    monkeypatch.setattr(engine.comparison, "conflicts", lambda _: {"official:brand_vision": [note]})
    assert update(repo)["candidate"] == 2
    repo.activate(repo.stage(2, {}), 2)
    before = repo.snapshot()
    first, buffered = (PICTURE, picture) if asset else (BRAND, ARTICLE)
    if changed:
        pages[buffered] = BODY + b"new" if asset else _news(f'更正后的新闻<img src="{picture}">')
    elif not asset:
        pages[ARTICLE] = pages[ARTICLE].replace(b"<html>", b"<html><!--new layout-->")
    _interrupt_after_verification(repo, monkeypatch, first, buffered, cancel=cancel, check=check)
    assert repo.head().active == 3 and not repo.missing_by_identity() and not repo.withdrawn()
    if changed or not asset:
        assert not repo.has_blob(sha256(pages[buffered]).hexdigest())
    expected = {KEY, LEAF} if changed and not check else set()
    for version in (2, 3):
        view = repo.snapshot(version)
        assert view.documents == before.documents and set(view.restrictions) == expected
        assert repo.assets(version)[picture]["sha256"] == sha256(BODY + b"article").hexdigest()


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize(("history", "check"), [(False, False), (True, False), (False, True)])
def test_buffered_reappearance_breaks_streak_without_clearing_restrictions(
        site, monkeypatch, cancel, history, check):
    repo, pages = site
    pages[ARTICLE] = _news("新闻")
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    assert update(repo)["candidate"] == 2
    identity = repo.identities()[LEAF]
    if history:
        repo.activate(repo.stage(2, {LEAF: None}), 2)
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
    pages[ARTICLE] = 404
    assert update(repo)["complete"] and repo.missing_by_identity() == {identity: 1}
    pages[ARTICLE] = _news("新闻重新出现")
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    _interrupt_after_verification(repo, monkeypatch, BRAND, ARTICLE, cancel=cancel, check=check)
    assert repo.missing_by_identity() == ({identity: 1} if check else {})
    assert LEAF in repo.snapshot(2).restrictions
    assert not repo.has_blob(sha256(pages[ARTICLE]).hexdigest())
    if not check:
        if history:
            repo.rollback(2)
        monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
        pages[ARTICLE] = 404
        assert update(repo)["complete"] and repo.missing_by_identity() == {identity: 1}
        assert LEAF in repo.snapshot().documents


@pytest.mark.parametrize("moved", [False, True])
def test_buffered_product_requires_both_original_address_and_identity(site, product_site, monkeypatch, moved):
    repo, crawl, first, second, x, y = product_site
    _, pages = site
    assert crawl((first, x))["complete"]
    identity = repo.identities()["Products/GraphicsCards/Alloy/one.md"]
    assert crawl((first, 404))["complete"]
    url, model = (second, x) if moved else (first, y)
    pages[url] = f"<html>{model}</html>".encode()
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, url))
    _interrupt_after_verification(repo, monkeypatch, BRAND, url, cancel=False)
    assert repo.missing_by_identity() == {identity: 1}


@pytest.mark.parametrize("asset", [False, True])
def test_buffered_recovery_keeps_withdrawals_and_dependent_restrictions(site, monkeypatch, asset):
    repo, pages = site
    picture = ORIGIN + "/static/article.png"
    pages[ARTICLE] = _news(f'新闻<img src="{picture}">')
    pages[picture] = BODY + b"article"
    note = f"编号见[文章]({ARTICLE})"
    monkeypatch.setattr(engine.comparison, "conflicts", lambda _: {"official:brand_vision": [note]})
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    assert update(repo)["candidate"] == 2
    withdrawn = {picture + "#old": True} if asset else {}
    repo.restrict_versions({2: {LEAF: "核验中", KEY: "依赖待核验"}}, withdrawn=withdrawn)
    if asset:
        first, buffered = PICTURE, picture
    else:
        first, buffered = ORIGIN + "/news/", ARTICLE
        monkeypatch.setattr(adapters, "SEEDS", (BRAND, first, ARTICLE))
    _interrupt_after_verification(repo, monkeypatch, first, buffered, cancel=False)
    assert repo.withdrawn() == set(withdrawn)
    assert set(repo.snapshot().restrictions) == {KEY, LEAF}


def test_asset_budget_publishes_independent_change_with_buffered_restrictions(site, monkeypatch):
    repo, pages = site
    article = ORIGIN + "/news/News2.html"
    independent = "SocialMedia/ProductNews/News2.md"
    picture = ORIGIN + "/static/article.png"
    pages[article] = _news("独立新闻初稿")
    pages[ARTICLE] = _news(f'图片新闻<img src="{picture}">')
    pages[picture] = BODY + b"article"
    note = f"编号见[文章]({ARTICLE})"
    monkeypatch.setattr(engine.comparison, "conflicts", lambda _: {"official:brand_vision": [note]})
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE, article))
    assert update(repo)["candidate"] == 2
    before = repo.snapshot()
    assert not before.restrictions and repo.sources()[KEY]["dependencies"] == [ARTICLE]
    pages[article] = _news("独立新闻修订稿")
    pages[picture] = BODY + b"replaced"
    _interrupt_after_verification(repo, monkeypatch, PICTURE, picture, cancel=False, publish=3)
    assert repo.head().active == 3 and not repo.missing_by_identity() and not repo.withdrawn()
    assert "独立新闻初稿" in repo.snapshot(2).documents[independent]
    assert "独立新闻修订稿" in repo.snapshot(3).documents[independent]
    assert set(repo.snapshot(3).restrictions) == {KEY, LEAF}
    for version in (2, 3):
        view = repo.snapshot(version)
        for path in (KEY, LEAF):
            assert path in view.restrictions and view.documents[path] == before.documents[path]
        assert repo.links(version)[LEAF] == [picture]
        assert repo.assets(version)[picture]["sha256"] == sha256(BODY + b"article").hexdigest()
    assert not repo.has_blob(sha256(pages[picture]).hexdigest())


def test_asset_transport_aliases_count_once_and_retain_each_binding(site, monkeypatch):
    repo, pages = site
    first = PICTURE.replace("poster", "测试图片")
    encoded = target(first, asset=True)
    assert encoded != first and target(encoded.lower(), asset=True) == encoded
    pages[BRAND] = brand().replace(PICTURE.encode(), first.encode())
    pages[ARTICLE] = _news(f'说明<img src="{encoded.lower()}">')
    pages[encoded] = BODY
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, ARTICLE))
    get = Fetcher.get
    visited = []

    async def count(self, url, **kwargs):
        if kwargs.get("asset"):
            visited.append(url)
        return await get(self, url, **kwargs)

    monkeypatch.setattr(Fetcher, "get", count)
    stats = update(repo)["collection"]["mainAssets"]
    assert stats["total"] == stats["successfulAt45Minutes"] == 1
    assert visited == [encoded]
    assert repo.links()[KEY] == [first] and repo.links()[LEAF] == [encoded.lower()]
    assert repo.assets()[first]["sha256"] == repo.assets()[encoded.lower()]["sha256"]
    pages[encoded] = 410
    stats = update(repo)["collection"]["mainAssets"]
    assert stats["total"] == stats["failed"] == 1 and not stats["unattempted"]
    assert visited == [encoded, encoded] and {first, encoded.lower()} <= set(repo.withdrawn())
