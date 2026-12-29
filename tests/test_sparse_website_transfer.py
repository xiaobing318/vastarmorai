"""One website edition may contain only a subset of its attachment's physical positions."""

import pytest

from tests.fixtures.manual_inputs import _pdf, _picture
from tests.fixtures.manual_store import repo
from tests.fixtures.export import _export
from tests.fixtures.website_review import BRAND, IMAGE, KEY, _body, _prepare
from tests.fixtures.website_safety import _merge
from tests.fixtures.website_verification import _CLAIM, _attachment, _read
from tests.fixtures.website_previews import _site
from tests.fixtures.website_sources import package
from tests.fixtures.pending import _one, _refuse, _replace
from vastarmorai_service_manager.materials_sync import adapters, repository, reviews, schema, verification, veto


_PDF = dict(url=IMAGE.replace(".png", ".pdf"), name="poster.pdf")


def _page(repo, page, model, decision="allowed"):
    _read(repo, model, decision, location=f"PDF 第 {page} 页", **_PDF)


def _check(repo, page, verdict, version=None):
    snapshot = repo.snapshot(version)
    assert KEY not in snapshot.restrictions and "实际工作环境记录" in snapshot.documents[KEY]
    part, = repo.sources(version)[KEY]["understanding"]["fragments"]
    assert part["location"] == f"PDF 第 {page} 页" and part["safety"] == verdict
    assert (_CLAIM in snapshot.documents[KEY]) == (verdict == "allowed")


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("pruned", [False, True])
def test_sparse_pdf_preserves_two_decisions_in_their_own_positions(repo, tmp_path, monkeypatch, pruned, single):
    _site(repo, **_PDF, data=_pdf(), location="PDF 第 1 页")
    _page(repo, 1, "reader-A", "unknown")
    one = repo.head().active
    _page(repo, 2, "reader-B", "blocked")
    two = repo.head().active
    saved = repo.maintenance(veto.RECORD)
    path = _export(repo, tmp_path / "stage", one if single else None)
    if pruned:
        _one(repo, monkeypatch)
        _attachment(repo, _picture(width=121))
        assert repo.head().previous is None
    moved = _replace(repo, path)
    assert moved.maintenance(veto.RECORD) == saved
    _check(moved, 1, "unknown", one)
    if not single:
        _check(moved, 2, "blocked", two)
        moved.rollback(one)
    for page, verdict in enumerate(("unknown", "blocked"), 1):
        _page(moved, page, f"reread-{page}")
        _check(moved, page, verdict)


def test_original_only_destination_strengthens_incoming_unknown_on_import_and_reexport(repo, tmp_path):
    _site(repo, **_PDF, data=_pdf(), location="PDF 第 1 页")
    first = repo.head().previous
    _page(repo, 1, "reader-A", "unknown")
    path = _export(repo, tmp_path / "stage")
    _page(repo, 1, "reader-B", "blocked")
    repo.rollback(first)
    repo.activate(repo.stage(first, {}), first, max_versions=1)
    assert "understanding" not in repo.sources()[KEY] and repo.head().previous is None
    moved = _replace(repo, path)
    _check(moved, 1, "blocked")
    again = _replace(moved, _export(moved, tmp_path / "again"))
    _check(again, 1, "blocked")
    _page(again, 2, "reader-C")
    _check(again, 2, "allowed")


@pytest.mark.parametrize("pruned", [False, True])
def test_sparse_approved_page_keeps_its_evidence_but_cannot_reopen_the_other_page(
        repo, tmp_path, monkeypatch, pruned):
    _site(repo, **_PDF, data=_pdf(), location="PDF 第 1 页")
    _page(repo, 2, "reader-B")
    path = _export(repo, tmp_path / "stage", repo.head().active)
    _page(repo, 1, "reader-A", "blocked")
    if pruned:
        _one(repo, monkeypatch)
        _attachment(repo, _picture(width=121))
    moved = _replace(repo, path)
    _check(moved, 2, "allowed")
    again = _replace(moved, _export(moved, tmp_path / "again"))
    _page(again, 1, "reader-C")
    _check(again, 1, "blocked")


@pytest.mark.parametrize("pruned", [False, True])
@pytest.mark.parametrize("single", [False, True])
def test_sparse_archive_members_keep_full_paths_with_the_same_name_and_bytes(
        repo, tmp_path, monkeypatch, pruned, single):
    url = IMAGE.replace(".png", ".zip")
    first, second = "a/left.png", "b/left.png"
    data = package((first, _picture()), (second, _picture()))
    _site(repo, name=first, url=url, data=data)
    _read(repo, "reader-A", "unknown", name=first, url=url)
    sealed = repo.head().active
    _read(repo, "reader-B", name=second, url=url)
    path = _export(repo, tmp_path / "stage", repo.head().active if single else None)
    if pruned:
        _one(repo, monkeypatch)
        _attachment(repo, _picture(width=121))
    moved = _replace(repo, path)
    assert _CLAIM in _body(moved)
    assert moved.sources()[KEY]["understanding"]["fragments"][0]["name"] == second
    if not single:
        moved.rollback(sealed)
        assert _CLAIM not in _body(moved)
    _read(moved, "reader-C", name=first, url=url)
    assert _CLAIM not in _body(moved)
    assert moved.sources()[KEY]["understanding"]["fragments"][0]["safety"] == "unknown"


def test_an_alias_can_only_reuse_the_same_pdf_position(repo, tmp_path):
    data = _pdf()
    _site(repo, **_PDF, data=data, location="PDF 第 1 页")
    alias = IMAGE.replace("poster.png", "other/poster.pdf")
    other = "AboutVASTARMOR/Other/index.md"
    record = adapters.Record(other, BRAND + "other/", "另一页", "brand_vision", "# 另一页\n\n独立原文。",
                             "official:other", ".brand", facts={"description_images": [alias]}, asset_urls=(alias,))
    _prepare(repo, [record], data)
    _read(repo, "reader-B", path=other, url=alias, name="poster.pdf", location="PDF 第 2 页")
    _page(repo, 1, "reader-A", "blocked")
    moved = _replace(repo, _export(repo, tmp_path / "stage"))
    _check(moved, 1, "blocked")
    assert _CLAIM in _body(moved, other)
    _read(moved, "reader-C", path=other, url=alias, name="poster.pdf", location="PDF 第 1 页")
    assert _CLAIM not in _body(moved, other) and "独立原文" in _body(moved, other)


def test_another_attachment_in_the_same_verified_document_can_be_the_only_read_position(repo, tmp_path):
    other = IMAGE.replace("poster", "right")
    record = adapters.Record(KEY, BRAND, "品牌愿景", "brand_vision", "# 品牌愿景\n\n实际工作环境记录。",
                             "official:brand_vision", ".brand", facts={"description_images": [IMAGE, other]},
                             asset_urls=(IMAGE, other))
    assets = {url: {"sha256": repo.put_blob(_picture(width=n)), "mime": "image/png"}
              for url, n in [(IMAGE, 30), (other, 40)]}
    source = dict(identityKey=record.identity_key, fingerprint=verification.fingerprint(record),
                  finalUrl=BRAND, officialText=record.body, facts=record.facts)
    base = verification.render(KEY, record, None, assets, "2026-12-17", [], "")
    result = reviews.merge(repo, KEY, base, {}, source, assets)
    parent = repo.head().active
    version = repo.stage(parent, {KEY: result.raw}, sources={KEY: source}, assets=assets, links={KEY: list(assets)})
    repo.activate(version, parent)
    _read(repo, "reader-A", "blocked")
    _read(repo, "reader-B", name="right.png", url=other)
    moved = _replace(repo, _export(repo, tmp_path / "stage", repo.head().active))
    assert _CLAIM in _body(moved)
    _read(moved, "reader-C")
    assert _CLAIM not in _body(moved)


def test_reapplying_the_same_confirmed_ledger_is_idempotent(repo, tmp_path):
    _site(repo, **_PDF, data=_pdf(), location="PDF 第 1 页")
    _page(repo, 1, "reader-A", "unknown")
    _page(repo, 2, "reader-B", "blocked")
    moved = _replace(repo, _export(repo, tmp_path / "stage"))
    before = moved.head()
    _merge(repo, moved)
    assert moved.head() == before


@pytest.mark.parametrize("fault", ["unrecorded", "hold-location", "claimed-location", "claimed-name"])
def test_sparse_import_proves_both_the_independent_ledger_and_the_edition(
        repo, tmp_path, monkeypatch, fault):
    data = _pdf()
    _site(repo, **_PDF, data=data, location="PDF 第 1 页")
    _read(repo, "reader-B", url=_PDF["url"], name="other.pdf" if fault == "claimed-name" else _PDF["name"],
          location="PDF 第 3 页" if fault == "claimed-location" else "PDF 第 2 页")
    path = _export(repo, tmp_path / "stage", repo.head().active)
    if fault == "unrecorded":
        monkeypatch.setattr(veto, "website_safety", lambda *a, **kw: None)
    _page(repo, 1, "reader-A", "blocked")
    if fault == "hold-location":
        records = {}
        veto.add_unsafe(records, dict(_PDF, sha256=schema.fingerprint(data), location="PDF 第 3 页",
                                      visual=True, safety="unknown"))
        with schema.writer(repo.path) as db:
            repository._update_observations(db, veto.RECORD, records)
    _refuse(repo, path)
