"""Review the same archived evidence through refresh, restart, export, revocation and rollback."""

from concurrent.futures import CancelledError
from pathlib import Path
import shutil

import pytest

from tests.portable_materials import localize
from vastarmorai_mcp_materials import database, vector_store
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_service_manager.materials_sync import adapters, backup, catalog, engine, reviews, verification
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.fetcher import Fetcher, Response
from vastarmorai_service_manager.materials_sync.repository import Repository

KEY = "AboutVASTARMOR/BrandVision/index.md"
BRAND = ORIGIN + "/brand/"
IMAGE = ORIGIN + "/static/upload/poster.png"
PNG = b"\x89PNG\r\n\x1a\nimage"
MODEL = "SmartXH-test"
TRANSCRIPT = "仅在原件出现的测试文字"
CURRENT = "当期官网品牌愿景"


def _brand():
    return f"""<html><div class="about-title">品牌愿景</div>
        <div class="about-con"><p>{CURRENT}</p><img src="{IMAGE}"></div></html>""".encode()


def _run(repo, *, check=False):
    report = engine.run(repo, check=check, cancelled=lambda: False, progress=lambda value: None)
    if report["candidate"]:
        repo.activate(report["candidate"], repo.head().active)
    return report


@pytest.fixture
def site(tmp_path, monkeypatch):
    pages = {BRAND: _brand(), IMAGE: PNG}

    async def get(self, url, *, asset=False, conditional=None):
        data = pages[url]
        self.requests += 1
        self.bytes += len(data)
        return Response(url, 200, {}, data)

    monkeypatch.setattr(Fetcher, "get", get)
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
    seed = tmp_path / "seed"
    (seed / KEY).parent.mkdir(parents=True)
    (seed / KEY).write_text(f'''+++
section = "AboutVASTARMOR"
title = "品牌愿景"
source_url = "{BRAND}"
page_type = "brand_vision"
source_status = "body_verified"
transcription_status = "not_required"
+++

# 品牌愿景

旧版
''', encoding="utf-8")
    repo = Repository(tmp_path / "live/materials.sqlite3")
    repo.initialize(seed)
    repo.vision_model = MODEL
    assert _run(repo)["candidate"] == 2
    return repo, pages


def _image(repo, text=TRANSCRIPT, *, error=""):
    item = reviews.next_image(repo, repo.vision_model)
    assert item["data"] == PNG and item["done"] < item["total"]
    reviews.submit_image(repo, item, repo.vision_model, text, error=error)
    return item


def _request(repo, action, *ids):
    head = repo.head()
    return {"version": head.active, "revision": head.revision, "ids": list(ids), "action": action}


def _publish(repo, request):
    reviews.validate(repo, **request)
    report = reviews.apply(repo, **request)
    candidate = report["candidate"]
    if candidate:
        repo.activate(candidate, repo.head().active)
    return candidate


def _legacy_publish(repo, request):
    """Recreate a pre-pipeline manual decision for rollback, retention and veto tests only."""
    from unittest.mock import patch
    assert request["action"] == "approve"
    check = reviews._approval_errors

    def legacy(db, head, eligibility, items, selected, failure):
        # Historical OCR and spreadsheet rows did not have modern review sheets.
        pending = [row for row in selected if row["method"] not in ("vision", "xlsx") or row.get("error")]
        return check(db, head, eligibility, items, pending, failure)

    with patch.object(reviews, "_approval_errors", legacy):
        return _publish(repo, request)


def _export(repo, tmp_path, version=None):
    dest = tmp_path / ("all" if version is None else str(version))
    dest.mkdir()
    copied = Repository(dest / "materials.sqlite3")
    backup.export_database(repo.path, copied.path, version=version)
    localize(copied.path)
    copied.initialize(Path("no-seed"))
    assert copied.head().uuid != repo.head().uuid
    return copied


def _body(repo, path=KEY):
    return next(doc.body for doc in build_snapshot(repo.snapshot()).documents if doc.relative_path == path)


def test_refresh_reopen_export_and_revoke_without_resurrection(site, tmp_path):
    repo, pages = site
    _image(repo)
    pending, = reviews.listing(repo)["items"]
    assert pending["status"] == "pending" and "matched" not in pending
    assert TRANSCRIPT not in _body(repo)
    assert repo.overview()["reviewCounts"]["pending"] == 1
    assert repo.overview()["reviewCounts"]["unverifiedCount"] == 1
    before = _request(repo, "approve", pending["id"])
    assert _legacy_publish(repo, before) == 3
    assert _body(repo).count(TRANSCRIPT) == 1
    assert reviews.next_image(repo, MODEL) is None
    with pytest.raises(catalog.StaleRevision):
        reviews.validate(repo, **before)
    assert _publish(repo, _request(repo, "approve", pending["id"])) is None
    assert _run(repo)["candidate"] is None
    repo.initialize(Path("no-seed"))
    assert _body(repo).count(TRANSCRIPT) == 1
    assert reviews.listing(repo)["items"][0]["status"] == "approved"
    # Existing sparse refresh callers only send updated observation fields.
    repo.refresh(3, sources={KEY: {"warning": "网络故障"}}, assets={})
    assert _run(repo)["candidate"] is None
    moved = _export(repo, tmp_path)
    assert _body(moved).count(TRANSCRIPT) == 1
    assert reviews.listing(moved)["items"][0]["status"] == "approved"
    assert _run(moved)["candidate"] is None
    assert _publish(moved, _request(moved, "revoke", pending["id"])) == 4
    assert TRANSCRIPT not in _body(moved) and CURRENT in _body(moved)
    assert reviews.listing(moved)["items"][0]["status"] == "revoked"
    historical = _export(moved, tmp_path, 3)
    assert not _body(historical)
    assert historical.maintenance("revokedReviews") == moved.maintenance("revokedReviews")
    moved.rollback(3)
    assert not _body(moved)
    assert _run(moved)["candidate"]
    assert TRANSCRIPT not in _body(moved) and CURRENT in _body(moved)
    assert _run(moved)["candidate"] is None
    assert TRANSCRIPT not in _body(moved)


def test_rejected_candidate_remains_private_but_its_hold_survives_transfer(site, tmp_path):
    repo, _ = site
    _image(repo)
    item, = reviews.listing(repo)["items"]
    request = _request(repo, "reject", item["id"])
    before = repo.head()
    assert _publish(repo, request) is None
    assert repo.head().active == before.active and repo.head().epoch == before.epoch + 1
    with pytest.raises(catalog.StaleRevision):
        _publish(repo, request)
    assert _publish(repo, _request(repo, "reject", item["id"])) is None
    assert repo.head().epoch == before.epoch + 1
    assert reviews.listing(repo)["items"][0]["status"] == "rejected"
    assert _run(repo)["candidate"] is None
    assert not reviews.next_image(repo, MODEL)
    with pytest.raises(catalog.StaleRevision):
        reviews.validate(repo, **_request(repo, "approve", item["id"]))
    moved = _export(repo, tmp_path)
    assert not reviews.listing(moved)["items"]
    assert TRANSCRIPT.encode() not in moved.path.read_bytes()
    moved.vision_model = "other-weights"
    _image(moved)
    assert reviews.listing(moved)["items"][0]["status"] == "rejected"
    repo.vision_model = "new-weights"
    assert reviews.next_image(repo, repo.vision_model)


def test_model_replacement_stale_revision_and_failed_recognition(site):
    repo, pages = site
    item = reviews.next_image(repo, MODEL)
    repo.vision_model = "other"
    reviews.submit_image(repo, item, MODEL, TRANSCRIPT)
    assert not reviews.listing(repo)["items"]
    repo.vision_model = MODEL
    pages[IMAGE] = PNG + b"changed"
    assert _run(repo)["candidate"]
    reviews.submit_image(repo, item, MODEL, TRANSCRIPT)
    assert not reviews.listing(repo)["items"]
    changed = reviews.next_image(repo, MODEL)
    reviews.submit_image(repo, changed, MODEL, "", error="原件过大")
    failed, = reviews.listing(repo)["items"]
    assert failed["error"] and "matched" not in failed
    with pytest.raises(ValueError):
        reviews.validate(repo, **_request(repo, "approve", failed["id"]))
    assert TRANSCRIPT not in _body(repo)


def test_identical_body_and_transcript_still_need_independent_review(site):
    repo, pages = site
    _image(repo, CURRENT)
    pending, = reviews.listing(repo)["items"]
    assert pending["status"] == "pending" and "matched" not in pending
    assert _body(repo).count(CURRENT) == 1 and not repo.sources()[KEY].get("reviewedFacts")
    command = _request(repo, "approve", pending["id"])
    assert "独立复核" in pending["error"]
    with pytest.raises(ValueError):
        reviews.apply(repo, **command)
    assert not repo.head().pending
    _copy(repo, CURRENT, location="图片 总览")
    assessed, = reviews.listing(repo)["items"]
    assert assessed["method"] == "understanding" and assessed["proof"]["stage"] == "verify"
    command = _request(repo, "approve", assessed["id"])
    assert _publish(repo, command)
    approved, = repo.sources()[KEY]["reviewedFacts"]
    assert approved["manual"] == "approved" and not approved.get("automatic")
    pages[BRAND] = _brand().replace(CURRENT.encode(), "品牌愿景已修改".encode())
    assert _run(repo)["candidate"]
    assert CURRENT not in _body(repo)
    assert reviews.next_image(repo, MODEL)
    repo.rollback(command["version"] + 1)
    assert CURRENT not in _body(repo)


def test_candidate_replacement_cancel_and_database_switch(site):
    repo, _ = site
    _copy(repo, TRANSCRIPT)
    one, = reviews.listing(repo)["items"]
    with pytest.raises(CancelledError):
        reviews.apply(repo, **_request(repo, "approve", one["id"]), cancelled=lambda: True)
    assert not repo.head().pending
    assert _publish(repo, _request(repo, "approve", one["id"]))
    with pytest.raises(ValueError):
        reviews.validate(repo, **_request(repo, "revoke", one["id"], one["id"]))
    old = repo.head()
    report = reviews.apply(repo, **_request(repo, "revoke", one["id"]))
    # Simulate failure after the safety observation but before publisher activation.
    assert TRANSCRIPT not in _body(repo)
    repo.discard(report["candidate"])
    assert repo.head().active == old.active and repo.head().revision != old.revision
    assert _run(repo)["candidate"]
    assert TRANSCRIPT not in _body(repo)


def test_cache_loss_and_full_rotation_cannot_clear_a_revocation(site):
    repo, _ = site
    _image(repo, CURRENT)
    command = _request(repo, "approve", reviews.listing(repo)["items"][0]["id"])
    _legacy_publish(repo, command)
    _publish(repo, _request(repo, "revoke", command["ids"][0]))
    # Simulate a new clean publication without any retained review transcripts.
    raw = repo.snapshot().documents[KEY]
    source = repo.sources()[KEY]
    source.pop("reviewedFacts")
    parent = repo.head().active
    repo.activate(repo.stage(parent, {KEY: raw}, sources={KEY: source}), parent, max_versions=1)
    shutil.rmtree(vector_store.cache_path(repo.path).parent)
    _image(repo, CURRENT)
    record, = reviews.listing(repo)["items"]
    assert record["status"] == "revoked" and "matched" not in record


def _prepare(repo, records, data):
    digest = repo.put_blob(data)
    changes, sources, links, assets = {}, {}, {}, {}
    for record in records:
        url, = record.asset_urls
        assets[url] = {"sha256": digest, "mime": "image/png" if url.endswith(".png") else "application/octet-stream"}
        source = {"identityKey": record.identity_key, "fingerprint": verification.fingerprint(record),
                  "finalUrl": record.source_url, "officialText": record.body, "facts": record.facts}
        base = verification.render(record.path, record, None, assets, "2026-12-17", [], "")
        result = reviews.merge(repo, record.path, base, {}, source, assets)
        changes[record.path] = result.raw
        sources[record.path] = source
        links[record.path] = [url]
    parent = repo.head().active
    repo.activate(repo.stage(parent, changes, sources=sources, assets=assets, links=links), parent)


def test_same_image_bound_to_two_skus_is_reviewed_and_revoked_separately(site):
    repo, _ = site
    _image(repo, "")
    records = [adapters.Record(f"Products/{sku}.md", ORIGIN + f"/Alloy/{sku}.html", sku, "product_detail",
                               f"# {sku}\n\n- 产品编号：{sku}", "product_detail:" + sku, ".product",
                               facts={"skus": [sku], "description_images": [IMAGE]}, asset_urls=(IMAGE,))
               for sku in ("AH-01", "AH-02")]
    _prepare(repo, records, PNG)
    _image(repo)
    _image(repo)
    a, b = reviews.listing(repo)["items"]
    assert a["id"] != b["id"] and a["sha256"] == b["sha256"] and a["scope"] != b["scope"]
    assert _legacy_publish(repo, _request(repo, "approve", a["id"], b["id"])) == 4
    assert TRANSCRIPT in _body(repo, a["path"]) and TRANSCRIPT in _body(repo, b["path"])
    assert _publish(repo, _request(repo, "revoke", a["id"])) == 5
    assert TRANSCRIPT not in _body(repo, a["path"]) and TRANSCRIPT in _body(repo, b["path"])
    repo.rollback(4)
    assert TRANSCRIPT not in _body(repo, a["path"]) and TRANSCRIPT in _body(repo, b["path"])


def test_manual_approval_does_not_restore_unverified_material(site):
    repo, _ = site
    _image(repo, "")
    path = "ServiceSupport/UserManual/index.md"
    record = adapters.Record(path, ORIGIN + "/Manual/", "使用说明", "user_manual",
                             "# 使用说明", "user_manual:graphics_cards", ".manual",
                             facts={"manual_images": [IMAGE], "applies_to": "graphics_cards"},
                             asset_urls=(IMAGE,), source_only=True)
    _prepare(repo, [record], PNG)
    _image(repo)
    item, = reviews.listing(repo)["items"]
    assert not _body(repo, path)
    _legacy_publish(repo, _request(repo, "approve", item["id"]))
    assert TRANSCRIPT in _body(repo, path)
    _publish(repo, _request(repo, "revoke", item["id"]))
    assert not _body(repo, path)


def test_xlsx_candidates_require_matching_sku_and_nonconflicting_fields(site):
    from tests.test_materials_xlsx import workbook

    repo, _ = site
    url = ORIGIN + "/static/upload/card.xlsx"
    facts = {"skus": ["AH-01", "AH-02"], "downloads": [["产品参数", url]]}
    record = adapters.Record("Products/AH-01.md", ORIGIN + "/Alloy/01.html", "产品", "product_detail",
                             "# 产品\n\n- 产品编号：AH-01/AH-02", "product_detail:01", ".product",
                             facts=facts, asset_urls=(url,))
    _prepare(repo, [record], workbook())
    assert "涡轮散热" not in _body(repo, record.path)
    ready, missing = reviews.listing(repo)["items"]
    assert ready["scope"] == "AH-01" and ready["locator"] == "参数1!B7"
    assert missing["scope"] == "AH-02" and missing["error"]
    with pytest.raises(ValueError):
        reviews.validate(repo, **_request(repo, "approve", ready["id"], missing["id"]))
    with pytest.raises(ValueError):
        reviews.apply(repo, **_request(repo, "approve", ready["id"]))
    assert not repo.head().pending and "独立复核" in ready["error"]
    _legacy_publish(repo, _request(repo, "approve", ready["id"]))
    assert "AH-01（参数1!B7" in _body(repo, record.path) and "涡轮散热" in _body(repo, record.path)
    with database.reader(repo.path) as db:
        assert reviews.stats(db)["approved"] == 1


def test_unrelated_private_cache_is_preserved_and_cannot_publish(site):
    repo, _ = site
    root = vector_store.cache_path(repo.path).parent
    root.mkdir(exist_ok=True)
    unrelated = root / f"materials-reviews-{repo.head().uuid}.json"
    unrelated.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="缓存"):
        reviews.next_image(repo, MODEL)
    assert repo.overview()["reviewCounts"]["failed"] == 1
    assert not _run(repo)["candidate"]
    assert CURRENT in _body(repo)
    assert unrelated.read_text(encoding="utf-8") == "{}"


def test_visual_claim_must_not_replace_a_product_field(site):
    repo, _ = site
    _image(repo, "")
    record = adapters.Record("Products/AH-01.md", ORIGIN + "/Alloy/01.html", "产品", "product_detail",
                             "# 产品\n\n- 产品编号：AH-01\n\n- 显存大小：16GB",
                             "product_detail:01", ".product", facts={"skus": ["AH-01"],
                             "description_images": [IMAGE], "specifications": [["显存大小", "16GB"]]},
                             asset_urls=(IMAGE,))
    _prepare(repo, [record], PNG)
    _image(repo, "显存大小：1 6GB")
    conflict, = reviews.listing(repo)["items"]
    assert conflict["error"] and "matched" not in conflict
    with pytest.raises(ValueError):
        reviews.apply(repo, **_request(repo, "approve", conflict["id"]))
    assert "16GB" in _body(repo, record.path) and "1 6GB" not in _body(repo, record.path)


def test_pending_image_wrong_model_cannot_be_confirmed(site):
    repo, _ = site
    _image(repo, CURRENT)
    request = _request(repo, "approve", reviews.listing(repo)["items"][0]["id"])
    repo.vision_model = ""
    disabled, = reviews.listing(repo)["items"]
    assert disabled["error"]
    with pytest.raises(ValueError):
        reviews.apply(repo, **request)
    repo.vision_model = "new-weights"
    with pytest.raises(catalog.StaleRevision):
        reviews.apply(repo, **request)


def test_new_attempt_day_refreshes_reader_without_changing_verified_date(site):
    repo, _ = site
    version = repo.head().active
    source = repo.sources()[KEY]
    checked = source["verifiedDate"]
    repository_source = {**source, "warning": "受限", "lastAttemptAt": "2099-05-10T04:00:00+08:00"}
    repo.refresh(version, sources={KEY: repository_source}, assets={})
    first = repo.head().epoch
    repository_source["lastAttemptAt"] = "2099-05-10T20:00:00+08:00"
    repo.refresh(version, sources={KEY: repository_source}, assets={})
    assert repo.head().epoch == first
    repository_source["lastAttemptAt"] = "2099-05-11T01:00:00+08:00"
    repo.refresh(version, sources={KEY: repository_source}, assets={})
    assert repo.head().epoch == first + 1
    assert repo.sources()[KEY]["verifiedDate"] == checked


def test_one_claim_on_two_image_urls_revoke_all_proofs_before_activation(site):
    repo, pages = site
    second = ORIGIN + "/static/upload/second.png"
    pages[second] = PNG
    pages[BRAND] = _brand().replace(b"</div></html>", f'<img src="{second}"></div></html>'.encode())
    assert _run(repo)["candidate"]
    _image(repo)
    _image(repo)
    a, b = reviews.listing(repo)["items"]
    assert a["id"] != b["id"] and a["sha256"] == b["sha256"] and a["url"] != b["url"]
    active = _legacy_publish(repo, _request(repo, "approve", a["id"], b["id"]))
    old_raw, old_source = repo.snapshot().documents[KEY], repo.sources()[KEY]
    assert len({fact["claim"] for fact in old_source["reviewedFacts"]}) == 1
    assert TRANSCRIPT in _body(repo)
    request = _request(repo, "revoke", a["id"])
    result = reviews.apply(repo, **request)
    assert result["counts"]["records"] == 2
    assert not _body(repo)
    repo.activate(result["candidate"], active)
    assert all(row["status"] == "revoked" for row in reviews.listing(repo)["items"])
    assert TRANSCRIPT not in _body(repo) and CURRENT in _body(repo)
    assert _run(repo)["candidate"] is None
    with pytest.raises(ValueError, match="仍引用已撤销"):
        repo.stage(repo.head().active, {KEY: old_raw}, sources={KEY: old_source})
    assert repo.head().pending is None
    repo.rollback(active)
    assert not _body(repo)


def test_image_only_article_approval_cannot_release_other_restrictions(site):
    repo, _ = site
    _image(repo, "")
    path = "SocialMedia/ProductNews/image-only.md"
    news = adapters.Record(path, ORIGIN + "/news/image-only.html", "图文新闻", "news_article",
                           "# 图文新闻\n\n发布日期：2026-11-20", "news_article:/news/image-only.html", ".article",
                           facts={"published_date": "2026-11-20"}, asset_urls=(IMAGE,), source_only=True)
    _prepare(repo, [news], PNG)
    assert not _body(repo, path)
    _image(repo)
    item, = reviews.listing(repo)["items"]
    assert item["status"] == "pending" and item["path"] == path
    assert TRANSCRIPT not in _body(repo, path)
    _legacy_publish(repo, _request(repo, "approve", item["id"]))
    assert TRANSCRIPT in _body(repo, path)
    prior = repo.sources()[path]
    for reason in ("官方目录缺失", "官网标题不一致"):
        source = {k: v for k, v in prior.items() if k not in ("reviewedFacts", "reviewableManual", "reviewBase")}
        blocked = verification.render(path, news, None, repo.assets(), "2026-12-20", [], reason)
        render = reviews.merge(repo, path, blocked, prior, source, repo.assets())
        assert render.restricted and TRANSCRIPT not in render.body and not source.get("reviewableManual")
    _publish(repo, _request(repo, "revoke", item["id"]))
    assert not _body(repo, path)


def test_image_processing_and_status_share_queue_without_rescanning(site, monkeypatch):
    from vastarmorai_service_manager.materials_sync import reviews_cache as index

    repo, pages = site
    urls = [ORIGIN + f"/static/upload/pic-{n}.png" for n in range(21)]
    pages.update(dict.fromkeys(urls, PNG))
    pictures = "".join(f'<img src="{url}">' for url in urls)
    pages[BRAND] = _brand().replace(b"</div></html>", f'{pictures}</div></html>'.encode())
    assert _run(repo)["candidate"]
    writes, scans = [], []
    original_write, original_inputs = index.state.write_json, index.inputs

    def write(path, data):
        writes.append(path.name)
        original_write(path, data)

    def inputs(*args):
        scans.append(len(args[-1]))
        return original_inputs(*args)

    monkeypatch.setattr(index.state, "write_json", write)
    monkeypatch.setattr(index, "inputs", inputs)
    for i in range(22):
        _image(repo, f"图文{i}")
        with database.reader(repo.path) as db:
            assert reviews.stats(db)["done"] == i + 1
    assert scans.count(22) == 1 and scans.count(1) == 22
    assert len(writes) == 2
    assert len(reviews.listing(repo)["items"]) == 22
    assert not reviews.next_image(repo, MODEL)


def test_product_review_scope_and_revoked_label_do_not_republish_old_value(site):
    from vastarmorai_mcp_materials.materials import parse_document
    import json

    repo, _ = site
    _image(repo, "")
    record = adapters.Record("Products/AH-01.md", ORIGIN + "/Alloy/01.html", "产品", "product_detail",
                             "# 产品\n\n- 产品编号：AH-01", "product_detail:01", ".product",
                             facts={"skus": ["AH-01"], "description_images": [IMAGE]}, asset_urls=(IMAGE,))
    _prepare(repo, [record], PNG)
    _image(repo, "风扇直径：108mm")
    row, = reviews.listing(repo)["items"]
    _legacy_publish(repo, _request(repo, "approve", row["id"]))
    doc = parse_document(record.path, repo.snapshot().documents[record.path])
    assert json.loads(doc.metadata["reviewed_fields"][0]) == {"scope": "AH-01", "text": "风扇直径：108mm"}
    _publish(repo, _request(repo, "revoke", row["id"]))
    doc = parse_document(record.path, repo.snapshot().documents[record.path])
    assert "reviewed_fields" not in doc.metadata
    assert json.loads(doc.metadata["revoked_fields"][0]) == {"scope": "AH-01", "label": "风扇直径"}
    assert "108mm" not in repo.snapshot().documents[record.path]


def test_sheet_qualifier_binds_claim_body_metadata_and_cannot_reuse_old_proposal(site):
    from vastarmorai_mcp_materials.materials import parse_document
    from vastarmorai_service_manager.materials_sync import reviews_cache as cache
    from tests.test_materials_xlsx import workbook
    import json

    repo, _ = site
    url = ORIGIN + "/static/upload/variant.xlsx"
    facts = {"skus": ["AH-01"], "downloads": [["产品参数", url]]}
    record = adapters.Record("Products/AH-01.md", ORIGIN + "/Alloy/01.html", "产品", "product_detail",
                             "# 产品\n\n- 产品编号：AH-01", "product_detail:01", ".product",
                             facts=facts, asset_urls=(url,))
    _prepare(repo, [record], workbook(code="AH-01  短背板"))
    item, = reviews.listing(repo)["items"]
    assert item["condition"] == "短背板"
    prior = repo.sources()[record.path]
    original, = cache.inputs(record.path, record.title, prior, repo.assets())
    qualified = cache.candidate(original, item)
    other = cache.candidate(original, {**item, "condition": "长背板"})
    plain = cache.candidate(original, {**item, "condition": ""})
    assert len({row["claim"] for row in (qualified, other, plain)}) == 3
    assert len({row["id"] for row in (qualified, other, plain)}) == 3
    assert qualified["id"] == item["id"]
    with pytest.raises(catalog.StaleRevision):
        reviews.validate(repo, **_request(repo, "approve", plain["id"]))
    # An old parser omitted the qualification even though the attachment bytes were identical.
    legacy = cache.key(record.path, record.identity_key, prior["fingerprint"], record.source_url,
                       [], "xlsx", url, url, original["sha256"])
    assert legacy != original["input"]
    prior["reviewedFacts"] = [{**plain, "input": legacy, "status": "approved", "date": "2026-12-16"}]
    base = verification.render(record.path, record, None, repo.assets(), "2026-12-17", [], "")
    merged = reviews.merge(repo, record.path, base, prior, repo.sources()[record.path], repo.assets())
    assert "涡轮散热" not in merged.raw
    _legacy_publish(repo, _request(repo, "approve", item["id"]))
    doc = parse_document(record.path, repo.snapshot().documents[record.path])
    assert "适用条件【短背板】 散热：涡轮散热" in doc.body
    assert json.loads(doc.metadata["reviewed_fields"][0])["condition"] == "短背板"
    assert repo.sources()[record.path]["reviewedFacts"][0]["condition"] == "短背板"
    _publish(repo, _request(repo, "revoke", item["id"]))
    doc = parse_document(record.path, repo.snapshot().documents[record.path])
    assert "涡轮散热" not in doc.body
    assert json.loads(doc.metadata["revoked_fields"][0])["condition"] == "短背板"


@pytest.mark.parametrize("action", ["listing", "approval"])
def test_status_publication_and_review_readers_obey_delete_lock_order(site, monkeypatch, action):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing, contextmanager
    import sqlite3
    from threading import Event
    from time import monotonic, sleep
    from vastarmorai_service_manager.materials_sync import reviews_cache as cache

    repo, _ = site
    _image(repo)
    row, = reviews.listing(repo)["items"]
    request = _request(repo, "approve", row["id"])
    parent = repo.head().active
    candidate = repo.stage(parent, {})
    entered = Event()
    read = database.reader

    @contextmanager
    def observe(path, **kwargs):
        entered.set()
        with read(path, **kwargs) as db:
            yield db

    with ThreadPoolExecutor(max_workers=2) as threads:
        with read(repo.path) as status:
            assert database.read_head(status).active == parent
            publishing = threads.submit(repo.activate, candidate, parent)
            # Detect PENDING from a separate connection. The writer now needs
            # the open status reader to finish before any new reader can begin.
            deadline = monotonic() + 5
            with closing(sqlite3.connect(repo.path, timeout=0)) as probe:
                while True:
                    try:
                        probe.execute("SELECT active FROM publication").fetchall()
                    except sqlite3.OperationalError as exc:
                        assert exc.sqlite_errorcode == sqlite3.SQLITE_BUSY
                        break
                    assert monotonic() < deadline
                    sleep(0.005)
            monkeypatch.setattr(database, "reader", observe)
            if action == "listing":
                waiting = threads.submit(reviews.listing, repo)
            else:
                waiting = threads.submit(reviews.apply, repo, **request)
            assert entered.wait(2)
            assert cache.lock.acquire(blocking=False)
            try:
                assert reviews.stats(status)["pending"] == 1
            finally:
                cache.lock.release()
        publishing.result(timeout=5)
        if action == "listing":
            assert waiting.result(timeout=5)["version"] == candidate
        else:
            with pytest.raises(catalog.StaleRevision):
                waiting.result(timeout=5)
    assert repo.head().active == candidate and not repo.head().pending


@pytest.mark.parametrize("kind", ("site_article", "site_column"))
def test_dynamic_column_images_require_separate_review_per_owner(kind):
    from vastarmorai_service_manager.materials_sync.reviews_cache import inputs

    source = {"identityKey": kind + ":/activities/", "fingerprint": "current"}
    assets = {IMAGE: {"mime": "image/png", "sha256": "original"}}
    first, = inputs(KEY, "活动说明", source, assets)
    source["identityKey"] = kind + ":/service/"
    second, = inputs(KEY, "服务说明", source, assets)
    assert first["input"] != second["input"] and first["method"] == second["method"] == "vision"
    source["withdrawn"] = [IMAGE]
    assert not list(inputs(KEY, "服务说明", source, assets))


def _witnesses(part):
    """Give each uncertain proposal an independently addressable synthetic observation."""
    from vastarmorai_mcp_materials.evidence_projection import digest

    for proof in part["proofs"]:
        if proof["kind"] == "fact" and proof["stage"] == "verify" and proof["evidence"] == -1:
            value = part["candidates"][proof["index"]]
            lines = part.setdefault("witnesses", {}).setdefault("fact", [])
            proof.update(evidence=len(lines), evidenceDigest=digest(value))
            if part.get("visual"):
                proof["blindInput"] = digest(["blind", part["location"]])
            lines.append(value)


def _copy(repo, *claims, path=KEY, url=IMAGE, processor="test-reader", witnessed=True, **fragment):
    from vastarmorai_mcp_materials import official_copies

    source = repo.sources()[path]
    raw = repo.snapshot().documents[path]
    links = {u: repo.assets()[u]["sha256"] for u in repo.links()[path]}
    source["understanding"] = {
        "processor": processor, "state": "ready", "overview": "仅用于检索",
        "binding": official_copies.binding(path, raw, source, links),
        "fragments": [{"url": url, "sha256": links[url], "name": "image.png", "location": "原件局部", "text": "",
                       "summary": "模型摘要不得直接回答", "visual": True, "uncertain": "",
                       "pending": list(claims), "safety": "allowed", **fragment}],
    }
    if claims and "proofs" not in fragment:
        from tests.evidence_fixtures import reviewed
        reviewed(source["understanding"], official=True)
        if witnessed:
            _witnesses(source["understanding"]["fragments"][0])
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}, understandings={path: source["understanding"]}), parent)


@pytest.mark.parametrize("change", ["bytes", "withdraw", "revoke"])
def test_pdf_only_manual_keeps_review_on_identical_recrawl_only(site, monkeypatch, change):
    from tests.knowledge_samples import _pdf

    repo, pages = site
    page = ORIGIN + "/Manual/"
    url = ORIGIN + "/static/upload/manual.pdf"
    path = "ServiceSupport/UserManual/index.md"
    html = ('<html><div class="Quality-box"><div class="Quality-title">使用说明</div>'
            '<div class="Quality-con">{}</div></div></html>')
    pages[page] = html.format(f'<a href="{url}"></a>').encode()
    pages[url] = _pdf("BT /F 12 Tf 30 80 Td (ECO 25 L/min) Tj ET")
    monkeypatch.setattr(adapters, "SEEDS", (BRAND, page))
    assert _run(repo)["candidate"]
    assert not _body(repo, path)
    _copy(repo, "ECO 25 L/min", path=path, url=url, name="manual.pdf", location="第 1 页")
    row, = (item for item in reviews.listing(repo)["items"] if item["path"] == path)
    _publish(repo, _request(repo, "approve", row["id"]))
    assert row["text"] in _body(repo, path)
    assert _run(repo)["candidate"] is None
    assert row["text"] in _body(repo, path)
    assert any(item["id"] == row["id"] and item["status"] == "approved" for item in reviews.listing(repo)["items"])
    if change == "bytes":
        pages[url] = _pdf("BT /F 12 Tf 30 80 Td (ECO 42 L/min) Tj ET")
    elif change == "withdraw":
        pages[page] = html.format("<p>新版说明暂未提供</p>").encode()
    else:
        _publish(repo, _request(repo, "revoke", row["id"]))
    _run(repo)
    assert row["text"] not in repo.snapshot().documents[path]
    assert not any(item["path"] == path and item["status"] == "approved" for item in reviews.listing(repo)["items"])


def test_interpreted_attachment_explicit_approval_rejection_revoke_and_crawl(site, tmp_path):
    repo, _ = site
    _copy(repo, CURRENT, TRANSCRIPT)
    same, new = reviews.listing(repo)["items"]
    assert same["method"] == new["method"] == "understanding"
    assert not same.get("matched") and TRANSCRIPT not in _body(repo)
    assert _publish(repo, _request(repo, "reject", same["id"])) is None
    _publish(repo, _request(repo, "approve", new["id"]))
    assert TRANSCRIPT in _body(repo) and "模型摘要" not in _body(repo)
    assert _run(repo)["candidate"] is None
    assert [row["status"] for row in reviews.listing(repo)["items"]] == ["rejected", "approved"]
    moved = _export(repo, tmp_path)
    approved = next(row for row in reviews.listing(moved)["items"] if row["status"] == "approved")
    assert approved["id"] == new["id"]
    _publish(moved, _request(moved, "revoke", approved["id"]))
    assert TRANSCRIPT not in _body(moved)
    _copy(moved, TRANSCRIPT, processor="new-processor")
    revoked, = reviews.listing(moved)["items"]
    assert revoked["status"] == "revoked"


def test_interpretation_does_not_inherit_transcription_or_obsolete_binding(site):
    repo, pages = site
    _image(repo, TRANSCRIPT)
    old, = reviews.listing(repo)["items"]
    _legacy_publish(repo, _request(repo, "approve", old["id"]))
    claim = "新理解独有的表述"
    _copy(repo, claim)
    new = next(row for row in reviews.listing(repo)["items"] if row["method"] == "understanding")
    _publish(repo, _request(repo, "approve", new["id"]))
    assert claim in _body(repo) and TRANSCRIPT in _body(repo)
    _copy(repo, claim, processor="updated")
    assert claim not in _body(repo) and TRANSCRIPT in _body(repo)
    pending = next(row for row in reviews.listing(repo)["items"] if row["method"] == "understanding")
    assert pending["id"] != new["id"] and pending["status"] == "pending"
    _publish(repo, _request(repo, "approve", pending["id"]))
    pages[IMAGE] = PNG + b"changed"
    assert _run(repo)["candidate"]
    assert not reviews.listing(repo)["items"] and claim not in _body(repo) and TRANSCRIPT not in _body(repo)


def test_revoking_transcript_revokes_same_interpreted_claim(site):
    repo, _ = site
    _image(repo)
    _copy(repo, TRANSCRIPT)
    proposals = {row["method"]: row["id"] for row in reviews.listing(repo)["items"]}
    assert set(proposals) == {"vision", "understanding"}
    _legacy_publish(repo, _request(repo, "approve", *proposals.values()))
    assert TRANSCRIPT in _body(repo)
    _publish(repo, _request(repo, "revoke", proposals["vision"]))
    assert TRANSCRIPT not in _body(repo)
    assert [row["status"] for row in reviews.listing(repo)["items"]] == ["revoked", "revoked"]


def test_interpretation_excludes_page_only_and_missing_or_unrelated_assets(site):
    from vastarmorai_mcp_materials import official_copies
    from vastarmorai_service_manager.materials_sync.reviews_cache import understanding_rows

    repo, _ = site
    _copy(repo, TRANSCRIPT)
    source = repo.sources()[KEY]
    raw = repo.snapshot().documents[KEY]
    copy = source["understanding"]
    part, = copy["fragments"]
    links = {IMAGE: part["sha256"]}
    for fields in ({"pageAssets": [IMAGE]}, {"withdrawn": [IMAGE]}, {"missingAssets": [{"url": IMAGE}]}):
        changed = {**source, **fields}
        copy["binding"] = official_copies.binding(KEY, raw, changed, links)
        assert not list(understanding_rows(KEY, "", raw, changed, links))
    copy["binding"] = official_copies.binding(KEY, raw, source, links)
    for fields in ({"url": BRAND}, {"url": IMAGE + "x"}, {"sha256": "b" * 64}, {"location": ""}):
        copy["fragments"] = [{**part, **fields}]
        assert not list(understanding_rows(KEY, "", raw, source, links))


@pytest.mark.parametrize("suffix", ["pdf", "zip", "xlsx"])
def test_new_official_file_approval_respects_explicit_product_fields(site, suffix):
    from tests.test_materials_xlsx import workbook

    repo, _ = site
    url = ORIGIN + "/static/upload/panel." + suffix
    name = {"pdf": "产品手册", "zip": "产品图片", "xlsx": "产品参数"}[suffix]
    facts = {"skus": ["AH-01"], "downloads": [[name, url]], "specifications": [["显存大小", "16GB"]]}
    record = adapters.Record("Products/AH-01.md", ORIGIN + "/Alloy/01.html", "产品", "product_detail",
                             "# 产品\n\n- 产品编号：AH-01\n\n- 显存大小：16GB", "product_detail:01", ".product",
                             facts=facts, asset_urls=(url,))
    _prepare(repo, [record], workbook() if suffix == "xlsx" else b"archived")
    _copy(repo, "显存大小：8GB", "显 存大小：32GB", "适配：AH-02", "适配：RX 9070", "显存容量：8GB",
          "特点：显存大小8GB", "散热：双风扇\n三个模式", "散热：\u2028双风扇", "散热：涡轮散热",
          path=record.path, url=url, name="sheet.png")
    rows = [row for row in reviews.listing(repo)["items"] if row["method"] == "understanding"]
    *invalid, ok = rows
    assert len(invalid) == 8
    for item in invalid:
        assert item["error"]
        with pytest.raises(ValueError):
            reviews.validate(repo, **_request(repo, "approve", item["id"]))
    if suffix == "zip":
        assert "sheet.png" in ok["basis"]
    if suffix == "xlsx":
        # Identical wording on an unrelated image does not identify a workbook cell.
        with pytest.raises(ValueError, match="参数表"):
            _publish(repo, _request(repo, "approve", ok["id"]))
        ok, = [row for row in reviews.listing(repo)["items"] if row["method"] == "xlsx"]
        assert ok["locator"] == "参数1!B7"
        with pytest.raises(ValueError):
            _publish(repo, _request(repo, "approve", ok["id"]))
        _legacy_publish(repo, _request(repo, "approve", ok["id"]))
    else:
        _publish(repo, _request(repo, "approve", ok["id"]))
    assert "散热：涡轮散热" in _body(repo, record.path)
    assert "显存大小：16GB" in _body(repo, record.path) and "8GB" not in _body(repo, record.path)
    if suffix == "xlsx":
        _copy(repo, "散热：双风扇", path=record.path, url=url)
        other = next(row for row in reviews.listing(repo)["items"] if row["method"] == "understanding")
        with pytest.raises(ValueError, match="参数表"):
            _publish(repo, _request(repo, "approve", other["id"]))
        assert "双风扇" not in _body(repo, record.path)
