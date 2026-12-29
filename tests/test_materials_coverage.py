"""Coverage counts must describe what the active tools can actually cite."""

from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier, Event
from types import SimpleNamespace

import pytest
from starlette.requests import Request

from vastarmorai_mcp_materials import database, database_index, official_copies
from vastarmorai_service_manager.admin_auth import AdminError
from vastarmorai_service_manager.materials_sync import catalog, coverage, repository
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN, Record
from vastarmorai_service_manager.materials_sync.admin import MaterialsAdmin


ARTICLE = "SocialMedia/ProductNews/a.md"
INDEX = "SocialMedia/ProductNews/index.md"
URL = ORIGIN + "/news/a.html"
PHOTO = ORIGIN + "/uploadfiles/a.jpg"
TEXT = f"""+++
title = "产品新闻"
section = "SocialMedia"
page_type = "news_article"
source_url = "{URL}"
verified_at = "2026-11-05"
source_status = "body_verified"
transcription_status = "not_required"
+++

# 产品新闻

资料甲
"""


@pytest.fixture
def store(tmp_path):
    seed = tmp_path / "seed"
    (seed / ARTICLE).parent.mkdir(parents=True)
    (seed / ARTICLE).write_text(TEXT, encoding="utf-8")
    listing = (TEXT.replace("news_article", "news_catalog").replace("/a.html", "/")
               .replace("资料甲", "[资料甲](a.md)").replace("2026-11-05", "2026-12-01"))
    (seed / INDEX).write_text(listing, encoding="utf-8")
    db = repository.Repository(tmp_path / "data/test/materials.sqlite3")
    db.initialize(seed)
    return db


def test_status_uses_live_mcp_eligibility_and_excludes_dependent_catalog(store):
    before = store.overview()
    assert before["verifiedCount"] == before["citableCount"] == 2
    assert before["earliestVerifiedAt"] == "2026-11-05" and before["latestVerifiedAt"] == "2026-12-01"
    assert before["lastCheckedAt"] is before["lastCompleteUpdateAt"] is before["pendingReviewCount"] is None
    assert before["lastCoverage"] is None
    store.restrict({ARTICLE: "新闻已撤稿"})
    after = store.overview()
    assert after["verifiedCount"] == after["restrictedCount"] == 2
    assert after["citableCount"] == after["coverage"]["SocialMedia"]["citable"] == 0
    assert after["earliestVerifiedAt"] is after["latestVerifiedAt"] is None
    assert catalog.versions(store.path)["items"][0]["restrictedCount"] == 2
    assert store.documents(status="restricted", page_size=1)["total"] == 2
    assert store.documents(status="citable")["items"] == []
    assert store.document(INDEX)["restricted"] and not store.document(ARTICLE)["citable"]
    with pytest.raises(catalog.StaleRevision):
        store.documents(status="citable", revision=before["revision"], version=1)


def test_status_rechecks_revision_after_snapshot_parse(store, monkeypatch):
    original = database_index.evidence_statuses

    def withdraw(snapshot):
        store.restrict({ARTICLE: "已撤销"})
        return original(snapshot)

    with monkeypatch.context() as change:
        change.setattr(database_index, "evidence_statuses", withdraw)
        with pytest.raises(catalog.StaleRevision):
            store.documents(status="citable", revision=store.head().revision, version=1)
    assert store.overview()["citableCount"] == 0


@pytest.mark.parametrize("reader", [catalog.overview, catalog.versions])
def test_unpinned_poll_restarts_if_withdrawn_during_snapshot_parse(store, monkeypatch, reader):
    original = database_index.evidence_statuses

    def withdraw(snapshot):
        store.restrict({ARTICLE: "已撤销"})
        return original(snapshot)

    monkeypatch.setattr(database_index, "evidence_statuses", withdraw)
    result = reader(store.path)
    assert result["revision"] == store.head().revision
    summary = result["items"][0] if "items" in result else result
    assert summary["citableCount"] == 0


@pytest.mark.parametrize(("module", "name"), [
    (database, "_checked_pair"), (official_copies, "publication"), (database_index, "parse_document"),
])
def test_cold_version_scan_yields_between_expensive_rows_and_rechecks_withdrawal(store, monkeypatch, module, name):
    from tests.fixtures.manual_store import _OTHER, _publish, _request

    _publish(store, _request(store), _request(store, identifier=_OTHER, dataset="第二组", data=b"second"))
    original = getattr(module, name)
    work = []
    pauses = []

    def costly(*args, **kwargs):
        work.append(name)
        return original(*args, **kwargs)

    def pause(delay):
        pauses.append((delay, len(work)))
        if len(pauses) == 1:
            store.restrict({ARTICLE: "新闻已撤稿"})

    # A simulated clock keeps the test independent of CPU and scheduler timing.
    clock = SimpleNamespace(monotonic=lambda: len(work) * .01, sleep=pause)
    monkeypatch.setattr(database, "time", clock)
    monkeypatch.setattr(module, name, costly)
    result = catalog.versions(store.path)
    assert pauses and pauses[0] == (0, 1)
    assert result["revision"] == store.head().revision
    assert all(item["restrictedCount"] == 2 for item in result["items"])
    assert sorted(item["citableCount"] for item in result["items"]) == [0, 2]
    before = len(pauses)
    assert catalog.versions(store.path) == result
    assert len(pauses) == before


def test_parallel_version_lists_share_one_cold_snapshot(store, monkeypatch):
    scan = catalog._eligibility
    parse = database_index.evidence_statuses
    start = Barrier(4, timeout=5)
    reads = []

    def together(*args):
        start.wait()
        return scan(*args)

    def counted(source):
        reads.append(source.head.revision)
        return parse(source)

    monkeypatch.setattr(catalog, "_eligibility", together)
    monkeypatch.setattr(database_index, "evidence_statuses", counted)
    with ThreadPoolExecutor(4) as pool:
        views = list(pool.map(catalog.versions, [store.path] * 4))
    assert reads == [store.head().revision]
    assert all(view == views[0] for view in views)


def test_withdrawal_can_overtake_an_unfinished_cold_scan(store, monkeypatch):
    parse = database_index.evidence_statuses
    scan, snapshot = catalog._eligibility, database.snapshot
    old = store.head().revision
    scanning, resume = Event(), Event()
    start = Barrier(4, timeout=5)
    reads = []

    def together(path, version, revision):
        if revision == old:
            start.wait()
        return scan(path, version, revision)

    def counted(*args, **kwargs):
        source = snapshot(*args, **kwargs)
        reads.append(source.head.revision)
        return source

    def slow(source):
        if source.head.revision == old:
            scanning.set()
            assert resume.wait(10)
        return parse(source)

    monkeypatch.setattr(catalog, "_eligibility", together)
    monkeypatch.setattr(database, "snapshot", counted)
    monkeypatch.setattr(database_index, "evidence_statuses", slow)
    with ThreadPoolExecutor(5) as pool:
        pending = [pool.submit(catalog.versions, store.path) for _ in range(4)]
        try:
            assert scanning.wait(5)
            store.restrict({ARTICLE: "新闻已撤稿"})
            current = pool.submit(catalog.versions, store.path).result(timeout=5)
            assert current["items"][0]["citableCount"] == 0
        finally:
            resume.set()
        assert all(job.result(timeout=5) == current for job in pending)
        assert reads == [old, current["revision"]]


def test_failed_scan_does_not_cache_partial_counts(store, monkeypatch):
    with monkeypatch.context() as change:
        def fail(source):
            raise ValueError("incomplete snapshot")

        change.setattr(database_index, "evidence_statuses", fail)
        with pytest.raises(ValueError, match="incomplete"):
            catalog.versions(store.path)
    assert catalog.versions(store.path)["items"][0]["citableCount"] == 2


def test_independent_update_and_supplement_timestamps(store, monkeypatch):
    def finish(task, kind, when, status="success", **report):
        monkeypatch.setattr(repository, "_now", lambda: when)
        store.start(task, kind)
        store.finish(task, status, report)

    finish("legacy", "update", "2026-12-01T06:00:00+00:00")
    assert store.overview()["lastCompleteUpdateAt"] is None
    finish("full", "scheduled", "2026-12-01T06:01:00+00:00", complete=True, coverage={}, pendingReviewCount=0)
    assert store.overview()["pendingReviewCount"] == 0
    summary = {"SocialMedia": {"discovered": 12, "pages": 11}}
    finish("partial", "update", "2026-12-01T14:02:00+08:00", complete=False, coverage=summary,
           pendingReviewCount=2, discovery={"unsupported": ["new"]}, external={"pending": 2})
    finish("failed", "update", "2026-12-01T06:03:00+00:00", "failed", complete=True)
    finish("preview", "check", "2026-12-01T06:04:00+00:00", complete=True, coverage={}, pendingReviewCount=4)
    finish("more", "supplement", "2026-12-01T06:05:00+00:00", complete=True, external={"pending": 1})
    finish("review", "review", "2026-12-01T06:06:00+00:00", complete=True)
    result = store.overview()
    assert result["lastCheckedAt"] == "2026-12-01T06:04:00+00:00"
    assert result["lastCompleteUpdateAt"] == "2026-12-01T06:01:00+00:00"
    assert result["lastSupplementAt"] == "2026-12-01T06:05:00+00:00"
    assert result["lastCoverageAt"] == "2026-12-01T14:02:00+08:00"
    assert result["lastCoverageKind"] == "update" and result["lastCoverageComplete"] is False
    assert result["lastCoverage"] == summary and result["discovery"]["unsupported"] == ["new"]
    assert result["pendingReviewCount"] == 2 and result["external"] == {"pending": 1}
    history = {item["id"]: item["report"] for item in store.history()["items"]}
    assert "pendingReviewCount" not in history["legacy"] and history["partial"]["pendingReviewCount"] == 2
    assert "coverage" not in history["partial"] and store.report("partial")["report"]["coverage"] == summary
    finish("incomplete", "scheduled", "2026-12-01T06:07:00+00:00", "failed", complete=False,
           coverage={"Products": {"parsed": 0}}, discovery={"unsupported": ["unsupported"]})
    result = store.overview()
    assert result["lastCompleteUpdateAt"] == "2026-12-01T06:01:00+00:00"
    assert result["lastCoverageComplete"] is False and result["lastCoverageKind"] == "scheduled"
    assert result["discovery"]["unsupported"] == ["unsupported"]


def test_history_reports_external_gaps_separately_without_copying_details(store):
    summary = {"complete": False, "pending": 2, "blocked": 1, "verified": 0, "articles": 2}
    detail = {**summary, "issues": [{"url": URL, "reason": "访问受限"}], "bytes": 100}
    for task, kind, report in (("legacy", "update", {}), ("partial", "update", {"external": detail}),
                               ("retry", "supplement", {"external": {"pending": 0}})):
        store.start(task, kind)
        store.finish(task, "success", {"complete": True, **report})
    history = {item["id"]: item for item in store.history()["items"]}
    assert history["partial"]["status"] == "success"
    assert history["partial"]["report"] == {"complete": True, "external": summary}
    assert store.report("partial")["report"]["external"] == detail
    assert store.overview()["lastCompleteUpdateAt"] == history["partial"]["finishedAt"]
    assert "external" not in history["legacy"]["report"]
    assert history["retry"]["report"]["external"] == {"pending": 0}


def test_published_coverage_and_status_source_filters(store):
    icon = ORIGIN + "/favicon.png"
    assets = {url: {"sha256": store.put_blob(url.encode()), "mime": mime}
              for url, mime in ((PHOTO, "image/jpeg"), (icon, "image/png"))}
    store.refresh(1, sources={ARTICLE: {"facts": {"skus": ["XYZ"], "title": "显卡"}, "pageAssets": [icon],
                                        "conflicts": ["标题存疑"]}},
                  assets=assets, links={ARTICLE: [PHOTO, icon], INDEX: [PHOTO]})
    row = store.overview()["coverage"]["SocialMedia"]
    assert row["fields"] == 2 and row["assets"] == row["images"] == row["conflicts"] == 1
    assert store.document(ARTICLE)["conflict"]
    assert store.documents(status="conflict", source="A.HTML", q="新闻")["total"] == 1
    assert store.documents(source="A.html", section="Products")["total"] == 0
    assert store.documents(status="body_verified", page=2, page_size=1)["items"][0]["path"] == INDEX
    assert store.documents(status="unavailable")["total"] == 0
    store.refresh(1, sources={INDEX: {"listingConflict": True, "warning": "标题和日期存在差异"}}, assets={})
    assert store.documents(status="conflict")["total"] == 2
    assert store.documents(status="partial")["total"] == 1 and store.document(INDEX)["partial"]
    assert store.overview()["coverage"]["SocialMedia"]["partial"] == 1
    assert store.documents(status="metadata_only")["total"] == 0
    with pytest.raises(ValueError):
        store.documents(status="invalid")


def test_document_request_filter_validation(store):
    instance = SimpleNamespace(api=SimpleNamespace(controller=SimpleNamespace(
        materials_sync=SimpleNamespace(available=True, repository=store),
    )))

    def read(query):
        return MaterialsAdmin.read(instance, Request({
            "type": "http", "path": "/materials-sync/documents", "query_string": query,
            "headers": [], "server": ("127.0.0.1", 31811),
        }))

    result = read(b"status=citable&source=a.html")
    assert json.loads(result.body)["items"][0]["path"] == ARTICLE
    assert json.loads(read(b"section=Knowledge&origin=manual").body)["total"] == 0
    assert json.loads(read(b"origin=official").body)["total"] == store.documents()["total"]
    for query in (b"origin=invalid", b"origin=manual&origin=official", b"section=Knowledge&section=Products",
                  b"section=unknown", b"status=unexpected", b"source=%00", b"source=" + b"x" * 513,
                  b"status=citable&status=restricted", b"source=ok&source=ignored"):
        with pytest.raises(AdminError) as exc:
            read(query)
        assert exc.value.status == 400


def test_crawl_counts_unread_pages_and_cross_category_assets():
    sheet = ORIGIN + "/uploadfiles/spec.xlsx"
    linked = ORIGIN + "/news/b.html"
    news = Record(ARTICLE, URL, "新闻", "news_article", "新闻内容", "news", ".text",
                  {"published_date": "2026-12-01"}, asset_urls=(PHOTO, PHOTO + "#here", sheet))
    prod = Record("Products/a.md", ORIGIN + "/Alloy/a.html", "显卡", "product_detail", "型号", "prod", ".text",
                  {"skus": ["X", "Y"], "gallery_images": [PHOTO]}, asset_urls=(PHOTO,))
    result = coverage.round_summary(SimpleNamespace(
        records={"news": news, "prod": prod}, destinations={"news": ARTICLE, "prod": prod.path},
        provenance={ARTICLE: {"warning": "原图缺失"}, prod.path: {}},
        discovery=SimpleNamespace(urls={URL, linked, prod.source_url}, columns=SimpleNamespace(routes={})),
        changes=[{"path": ARTICLE, "kind": "conflict"}] * 2 + [
            {"path": "SocialMedia/ProductReviews/001.md", "kind": "restricted", "scope": "external"},
            {"path": ARTICLE, "kind": "restricted"},
        ],
        downloaded={PHOTO: {"mime": "image/jpeg"}},
    ))
    assert result["SocialMedia"]["discovered"] == 2
    assert result["SocialMedia"]["pages"] == result["SocialMedia"]["parsed"] == 1
    assert result["SocialMedia"]["conflicts"] == 1
    assert result["SocialMedia"]["restricted"] == 1
    assert result["SocialMedia"]["expectedAssets"] == 2
    assert result["SocialMedia"]["assets"] == result["Products"]["images"] == 1
    assert result["Products"]["galleryImages"] == result["SocialMedia"]["partial"] == 1
    assert result["Products"]["fields"] == result["Products"]["fieldCounts"]["skus"] == 2
