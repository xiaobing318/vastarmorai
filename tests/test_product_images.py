"""First-party PDFs and the one explicitly supported ZIP role, all offline."""

from contextlib import closing
from hashlib import sha256
from io import BytesIO
import stat
from struct import pack
from zipfile import ZipFile, ZipInfo
from zlib import crc32

import pytest

from tests.knowledge_samples import samples
from tests.test_material_adapters import CARD, PRODUCT, document, parse
from tests.test_materials_engine import BODY, site, update
from vastarmorai_service_manager.materials_sync import adapters, assets, fetcher, product_images
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.product_images import iter_product_images, product_image_at


_BASE = ORIGIN + "/static/upload/"
_ZIP = _BASE + "a.zip"
_PDF = _BASE + "manual.pdf"


@pytest.fixture(scope="module")
def originals():
    pytest.importorskip("PySide6.QtPdf")
    return samples()


def package(*entries):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as out:
        for name, data in entries:
            out.writestr(name, data)
    return buffer.getvalue()


def legacy_name(name: str, *, alias: str | None = None):
    """Store a local-codepage name and its CRC-bound Info-ZIP Unicode path."""
    original = name.encode("gbk")
    placeholder = b"X" * len(original)
    if original.endswith(b"/"):
        placeholder = placeholder[:-1] + b"/"
    entry = ZipInfo(placeholder.decode())
    encoded = (name if alias is None else alias).encode()
    entry.extra = pack("<HHBI", 0x7075, 5 + len(encoded), 1, crc32(original)) + encoded
    return entry, placeholder, original


def legacy_archive(image, name, *, alias=None, additional=()):
    entry, placeholder, original = legacy_name(name, alias=alias)
    data = package((entry, image), *additional)
    assert data.count(placeholder) == 2
    return data.replace(placeholder, original)


def test_archive_shares_the_raster_guard_from_header_probe_to_decode(originals, monkeypatch):
    from vastarmorai_service_manager.materials_sync import knowledge_images

    gui = pytest.importorskip("PySide6.QtGui")
    calls = []

    class Reader(gui.QImageReader):
        def size(self):
            assert knowledge_images._RASTER.locked()
            calls.append("size")
            return super().size()

        def read(self):
            assert knowledge_images._RASTER.locked()
            calls.append("read")
            return super().read()

    monkeypatch.setattr(gui, "QImageReader", Reader)
    name, png = "member.png", originals["chart.png"]
    with closing(iter_product_images(package((name, png)))) as members:
        assert next(members) == (name, png)
        assert not knowledge_images._RASTER.locked()
    assert calls == ["size", "read"]


def test_unicode_extra_reopens_the_original_member_by_its_verified_name(originals):
    image = originals["chart.png"]
    name = "测试系列/正面.PNG"
    data = legacy_archive(image, name)
    assert list(iter_product_images(data)) == [(name, image)]
    assert product_image_at(data, name) == image
    assert list(iter_product_images(legacy_archive(b"", "测试系列/", additional=[(name, image)]))) == [(name, image)]
    with pytest.raises(assets.InvalidOriginal):
        product_image_at(data, name.encode("gbk").decode("cp437"))


@pytest.mark.parametrize("name,alias", [
    ("测试/左.png", "测试/右.png"), ("../测试.png", "测试.png"), ("测试.png", "../测试.png"),
    ("测试.png", "测试.png\x00other"), ("测试/../正面.png", None), ("测试\\正面.png", None),
])
def test_legacy_and_unicode_paths_must_agree_and_both_be_safe(originals, name, alias):
    with pytest.raises(assets.InvalidOriginal):
        next(iter_product_images(legacy_archive(originals["chart.png"], name, alias=alias)))


def test_unicode_extra_cannot_hide_a_duplicate_in_either_encoding(originals):
    name = "测试/正面.PNG"
    image = originals["chart.png"]
    for duplicate in (name.lower(), name.encode("gbk").decode("cp437")):
        with pytest.raises(assets.InvalidOriginal):
            next(iter_product_images(legacy_archive(image, name, additional=[(duplicate, image)])))


def test_business_roles_remain_separate():
    extra = '<a href="/static/upload/manual.pdf">说明</a><a href="/static/upload/other.zip">其他</a>'
    card = CARD.replace('<div class="Tab_onc_one">', '<div class="Tab_onc_one">' + extra)
    row, = parse(PRODUCT, card).records
    assert _ZIP in row.asset_urls and _PDF in row.asset_urls and _PDF not in row.facts["description_images"]
    assert _BASE + "other.zip" not in row.asset_urls
    for change in (card.replace("产品图片", "驱动下载"), card.replace("产品图片", "产品图片及驱动"),
                   card.replace("https://www.amd.com/", "/static/upload/a.zip"),
                   card.replace("/static/upload/a.zip", "https://other.example/x.zip")):
        assert not any(u.endswith(".zip") for u in parse(PRODUCT, change).assets)
    assert fetcher.target(_PDF, asset=True) == _PDF
    with pytest.raises(ValueError):
        fetcher.target(_ZIP, asset=True)


@pytest.mark.parametrize("dest", ["/static/upload/driver.zip", "/static/upload/change.jpg",
                                  "https://other.example/static/upload/a.zip", "/admin/a.zip"])
async def test_archive_redirects_must_retain_authorized_path(monkeypatch, dest):
    calls = []

    async def replay(url, headers, limit, **kwargs):
        calls.append(url)
        return fetcher.Response(url, 302, {"location": dest}, b"")

    async with fetcher.Fetcher(lambda: False) as client:
        monkeypatch.setattr(client, "_request", replay)
        client.product_archives.add(_ZIP)
        with pytest.raises(ValueError):
            await client.get(_ZIP, asset=True)
    assert calls == [_ZIP]


async def test_a_regular_asset_may_not_redirect_into_an_archive(monkeypatch):
    calls = []

    async def replay(url, headers, limit, **kwargs):
        calls.append(url)
        return fetcher.Response(url, 302, {"location": _ZIP}, b"")

    async with fetcher.Fetcher(lambda: False) as client:
        monkeypatch.setattr(client, "_request", replay)
        client.product_archives.add(_ZIP)
        with pytest.raises(ValueError):
            await client.get(_PDF, asset=True)
    assert calls == [_PDF]


def test_members_byte_exact_and_accessible_only_by_name(originals):
    entries = [("产品/front.png", originals["chart.png"]), ("产品/right.JPG", originals["rotated.jpg"])]
    data = package(("产品/", b""), *entries)
    assert assets._mime(_ZIP, data) == "application/zip"
    assert list(iter_product_images(data)) == entries
    assert product_image_at(data, entries[1][0]) == entries[1][1]
    with pytest.raises(assets.InvalidOriginal):
        product_image_at(data, "right.JPG")
    assert assets._mime(_PDF, originals["scan.pdf"]) == "application/pdf"
    for invalid in (b"%PDF-1.7\n", b"%PDF-1.7\nnot a document\n%%EOF", data):
        with pytest.raises(assets.InvalidOriginal):
            assets._mime(_PDF, invalid)


@pytest.mark.parametrize("name", ["../escape.jpg", "/absolute.jpg", "a//b.jpg", "./pic.jpg", "C:pic.jpg",
                                  "a\\pic.jpg", "FRONT.PNG", "nested.zip", "other.svg", "hidden.txt"])
def test_no_partial_results_for_bad_zip_member(name, originals):
    data = package(("front.png", originals["chart.png"]), (name, originals["rotated.jpg"]))
    with pytest.raises(assets.InvalidOriginal):
        next(iter_product_images(data))


def test_disallow_nested_animation_links_corruption_and_budget_overruns(originals, monkeypatch):
    image = originals["chart.png"]
    symlink = ZipInfo("sym.png")
    symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
    gif = originals["panel.gif"]
    animated = gif[:-1] + gif[19:]
    for invalid in (
        package(("dir/", b"")), package((symlink, image)), package(("nested.png", package(("a.png", image)))),
        package(("a.png", image), ("b.gif", animated)), package(("a.png", image), ("b.png", image[:-100])),
        package(("a.png", image), ("b.jpg", image)), package(*[(f"{i}.png", image) for i in range(129)]),
        package(("a.png", image)).replace(image, image[:-1] + b"!"),
    ):
        with pytest.raises(assets.InvalidOriginal):
            next(iter_product_images(invalid))
    data = package(("a.png", image), ("b.png", image))
    monkeypatch.setattr(product_images, "_MAX_EXPANDED", 2 * len(image) - 1)
    with pytest.raises(assets.InvalidOriginal, match="64 MiB"):
        next(iter_product_images(data))
    monkeypatch.setattr(product_images, "_MAX_ARCHIVE", len(data) - 1)
    with pytest.raises(assets.InvalidOriginal, match="32 MiB"):
        next(iter_product_images(data))


def test_real_adapters_publish_only_verified_attachment_bytes(site, monkeypatch, originals):
    repo, pages = site
    original_get = fetcher.Fetcher.get

    async def check_authorization(self, url, **kwargs):
        if url == _ZIP:
            assert self.product_archives == {_ZIP}
        return await original_get(self, url, **kwargs)

    monkeypatch.setattr(fetcher.Fetcher, "get", check_authorization)
    monkeypatch.setattr(adapters, "SEEDS", (*adapters.SEEDS, ORIGIN + PRODUCT))
    pages[ORIGIN + PRODUCT] = document(CARD.replace('a.xlsx', 'manual.pdf').replace('产品参数', '使用说明'))
    for name in ("a.jpg", "b.jpg", "c.webp", "d.webp"):
        pages[_BASE + name] = BODY
    pages[_ZIP] = package(("x.png", originals["chart.png"]))
    pages[_PDF] = originals["manual.pdf"]
    assert update(repo, check=True)["candidate"] is None
    assert not repo.assets()
    assert update(repo)["candidate"]
    path, = [key for key in repo.links() if key.startswith("Products/")]
    for key, mime in ((_PDF, "application/pdf"), (_ZIP, "application/zip")):
        digest = sha256(pages[key]).hexdigest()
        assert key in repo.links()[path] and repo.has_blob(digest)
        assert repo.assets()[key]["mime"] == mime and repo.assets()[key]["sha256"] == digest
    pages[_ZIP] = package(("x.png", originals["chart.png"]), ("a.txt", b"wrong"))
    report = update(repo)
    assert _ZIP in {row["url"] for row in report["missingAssets"]}
    assert not repo.has_blob(sha256(pages[_ZIP]).hexdigest())
