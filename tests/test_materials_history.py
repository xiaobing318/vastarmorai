"""Keep outage fallbacks bound to a single record and its actual archived evidence."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tests.portable_materials import localize
from vastarmorai_service_manager.materials_sync import adapters, backup, engine
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.fetcher import Fetcher, Response
from vastarmorai_service_manager.materials_sync.history import Evidence, UNCHECKED, asset_key, detail
from vastarmorai_service_manager.materials_sync.repository import Repository


BRAND = ORIGIN + "/brand/"
ABOUT = ORIGIN + "/about/"
IMAGE = ORIGIN + "/static/upload/brand.png"
KEY = "AboutVASTARMOR/BrandVision/index.md"
PEER = "AboutVASTARMOR/About/index.md"
PNG = b"\x89PNG\r\n\x1a\nimage"
DOC = f"""+++
title = "品牌愿景"
section = "AboutVASTARMOR"
source_url = "{BRAND}"
source_status = "body_verified"
verified_at = "2026-10-01"
transcription_status = "not_required"
page_type = "brand_vision"
asset_urls = ["{IMAGE}"]
+++

# 品牌愿景

品牌介绍
"""
OTHER = DOC.replace("brand_vision", "about").replace(BRAND, ABOUT).replace(f'"{IMAGE}"', "")


@pytest.fixture
def store():
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        entry = root / "seed" / KEY
        entry.parent.mkdir(parents=True)
        entry.write_text(DOC, encoding="utf-8")
        repo = Repository(root / "materials.sqlite3")
        repo.initialize(root / "seed")
        yield repo


def publish(store, changes, **kwargs):
    parent = store.head().active
    version = store.stage(parent, changes, **kwargs)
    store.activate(version, parent)
    return version


def test_retained_product_probe_is_scoped_to_its_exact_verified_series_and_url(store):
    path = "Products/GraphicsCards/NewSeries/product.md"
    url = ORIGIN + "/NewSeries/product.html"
    product = (DOC.replace("AboutVASTARMOR", "Products").replace(BRAND, url)
               .replace("brand_vision", "product_detail").replace("品牌介绍", "- 产品编号：VG-9000"))
    source = {"url": url, "finalUrl": url, "key": "product_detail:/NewSeries/product.html",
              "htmlSha256": store.put_blob(b"<html>product</html>"), "fingerprint": "f" * 64,
              "facts": {"series": "NewSeries", "skus": ["VG-9000"]}}
    publish(store, {path: product}, sources={path: source})
    retained = Evidence(store)
    assert retained.retained_product_url(path, url)
    for other in (url + "?preview", url.replace("product.html", "another.html"),
                  url.replace("NewSeries", "admin"), url.replace("NewSeries", "AnotherSeries")):
        assert not retained.retained_product_url(path, other)
    retained.sources[path].pop("fingerprint")
    assert not retained.retained_product_url(path, url)


def test_retained_wallpaper_filter_is_distinct_from_the_main_listing():
    base = ORIGIN + "/wallpaper/"
    assert detail(base + "?ext_date=2024") == base + "?ext_date=2024"
    assert detail(base + "?unknown=2024") == base


def test_declared_url_cannot_vouch_for_a_later_archive_after_rollback_and_export(store, monkeypatch):
    html = f"""<html><div class="about-title">品牌愿景</div>
        <div class="about-con"><p>品牌介绍</p><img src="{IMAGE}"></div></html>""".encode()
    online = False

    async def get(self, url, *, asset=False, conditional=None):
        assert url in {BRAND, IMAGE}
        if asset and not online:
            raise ValueError("原件超时")
        return Response(url, 200, {}, PNG if asset else html)

    monkeypatch.setattr(Fetcher, "get", get)
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))

    def update():
        result = engine.run(store, check=False, cancelled=lambda: False, progress=lambda _: None)
        if version := result["candidate"]:
            store.activate(version, store.head().active)
        return result

    assert update()["candidate"] == 2 and not store.links()
    assert IMAGE in store.snapshot().documents[KEY]
    online = True
    assert update()["candidate"] == 3 and store.links()[KEY] == [IMAGE]
    assert store.identities(2)[KEY] == store.identities(3)[KEY]
    store.rollback(2)
    online = False
    assert not update()["complete"]
    assert KEY not in store.snapshot(2).restrictions
    assert store.snapshot(3).restrictions[KEY] == UNCHECKED
    store.rollback(3)
    assert KEY in store.snapshot().restrictions
    exported = Repository(store.path.parent / "export.sqlite3")
    backup.export_database(store.path, exported.path, version=3, revision=store.head().revision)
    localize(exported.path)
    exported.initialize(Path("absent"))
    assert exported.confirmed_versions() == (3,)
    assert exported.snapshot().restrictions[KEY] == UNCHECKED


@pytest.mark.parametrize("change", ["digest", "record", "query", "restriction", "in_round", "unverified"])
def test_original_requires_same_effective_digest_owner_and_canonical_url(store, change):
    old = {"sha256": store.put_blob(PNG)}
    publish(store, {PEER: OTHER}, links={KEY: [IMAGE]}, assets={IMAGE: old})
    url = IMAGE + "?new" if change == "query" else IMAGE
    item = {"sha256": store.put_blob(PNG + b"new")} if change == "digest" else old
    links = {KEY: [], PEER: [url]} if change == "record" else {KEY: [url]}
    changes = {KEY: DOC.replace("body_verified", "changed_unverified")} if change == "unverified" else {}
    publish(store, changes, links=links, assets={url: item})
    if change == "restriction":
        store.restrict({KEY: "来源撤回"}, version=3)
    active = Evidence(store)
    if change == "in_round":
        active.restrictions({KEY: "来源撤回"})
    history = Evidence(store, 2)
    keys = {asset_key(IMAGE)}
    assert history.unverified_assets(active, keys) == {KEY: UNCHECKED}
    assert active.unverified_assets(active, keys) == {}


@pytest.mark.parametrize("change", ["html", "body", "record", "restriction", "in_round"])
def test_page_requires_the_same_document_url_digest_and_usable_active_evidence(store, change):
    first = {"htmlSha256": store.put_blob(b"<html>original</html>")}
    publish(store, {PEER: OTHER}, sources={KEY: first})
    changes = {}
    source = dict(first)
    if change == "html":
        source["htmlSha256"] = store.put_blob(b"<html>changed</html>")
    if change == "body":
        changes[KEY] = DOC + "另有条款"
    if change == "record":
        changes = {KEY: DOC.replace(BRAND, ABOUT), PEER: OTHER.replace(ABOUT, BRAND)}
    publish(store, changes, sources={KEY: source})
    if change == "restriction":
        store.restrict({KEY: "来源撤回"}, version=3)
    active = Evidence(store)
    if change == "in_round":
        active.restrictions({KEY: "来源撤回"})
    history = Evidence(store, 2)
    assert BRAND in active.page_urls and history.identities[KEY] == active.identities[KEY]
    assert history.unverified_pages(active, {BRAND}) == {KEY: UNCHECKED}
    assert active.unverified_pages(active, {BRAND}) == {}


def test_identical_unrestricted_archives_keep_working_across_legacy_host_aliases(store):
    archived = {"sha256": store.put_blob(PNG)}
    publish(store, {}, links={KEY: [IMAGE]}, assets={IMAGE: archived})
    legacy = IMAGE.replace(".com.cn", ".com") + "#full"
    publish(store, {KEY: DOC.replace(".com.cn", ".com")}, links={KEY: [legacy]}, assets={legacy: archived})
    active = Evidence(store)
    history = Evidence(store, 2)
    assert history.unverified_assets(active, {asset_key(IMAGE)}) == {}
    assert history.unverified_pages(active, {BRAND}) == {}
    assert not active.snapshot.restrictions
