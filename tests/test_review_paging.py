"""Exercise administrator pagination on a bounded, temporary library of synthetic documents."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from types import SimpleNamespace

import pytest

from tests.evidence_fixtures import reviewed
from tests.fixtures.manual_inputs import _picture, PNG
from tests.fixtures.manual_store import repo, _publish, _OTHER
from tests.fixtures.website_review import IMAGE, _prepare, _witnesses
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from tests.fixtures.website_previews import _site
from tests.fixtures.manual_review import _copy, _graphic
from vastarmorai_mcp_materials import database, database_index, evidence_projection as evidence, official_copies
from vastarmorai_service_manager.materials_sync import (
    adapters, catalog, preview_raster, preview_store, review_manual, review_official, review_sheets as sheets,
    reviews_cache,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


def _official(repo, count):
    def record(n):
        sku = f"AH-{n:03}"
        image = IMAGE if n else IMAGE.replace("poster.png", "cover.png")
        return adapters.Record(f"Products/{sku}.md", ORIGIN + f"/Alloy/{sku}.html", sku, "product_detail",
                               f"# {sku}\n\n- 产品编号：{sku}", "product_detail:" + sku, ".product",
                               facts={"skus": [sku], "description_images": [image]}, asset_urls=(image,))

    records = list(map(record, range(count)))
    _prepare(repo, records[1:], _picture())
    _prepare(repo, records[:1], _picture(width=40))
    sources, documents, assets = repo.sources(), repo.snapshot().documents, repo.assets()
    copies = {}
    for r in records:
        url, = r.asset_urls
        digest = assets[url]["sha256"]
        binding = official_copies.binding(r.path, documents[r.path], sources[r.path], {url: digest})
        text = "显存容量：8 GB"
        part = dict(url=url, sha256=digest, name=url.rsplit("/", 1)[1], location="图片 总览", text="",
                    visual=True, summary="插图", uncertain="", pending=[text], safety="allowed")
        item = dict(processor="reader", state="ready", overview="检索", binding=binding, fragments=[part])
        copies[r.path] = reviewed(item, official=True)
        _witnesses(part)
        assert part["proofs"][0]["blindInput"] and part["witnesses"]["fact"] == [text]
    previous = repo.head().active
    repo.activate(repo.stage(previous, {}, understandings=copies), previous)


def _seed(repo, channel, count):
    repo.vision_model = "test"
    if channel == "manual":
        _publish(repo, *(_graphic(repo, uid=f"{i + 1:032x}") for i in range(count)))
    else:
        _official(repo, count)
    preview_store.targets(Intake(repo), repo.head().revision, repo.vision_model)
    return SimpleNamespace(repository=repo, vision=None)


def _counts(monkeypatch):
    calls = Counter()

    def watch(module, name):
        original = getattr(module, name)

        @wraps(original)
        def counted(*args, **kwargs):
            calls[name] += 1
            if name == "collect" and kwargs.get("fresh"):
                calls["fresh"] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)

    for module, name in ((review_manual, "_candidates"), (review_manual, "_points"), (review_official, "_page"),
                         (reviews_cache, "collect"), (database, "snapshot"), (database_index, "build_snapshot"),
                         (evidence, "decisions"), (preview_store, "_blocked_frames")):
        watch(module, name)
    return calls


@pytest.mark.parametrize("channel", ["manual", "official"])
def test_hundreds_of_documents_are_not_reparsed_for_every_request(repo, monkeypatch, channel):
    count = 200
    scheduler = _seed(repo, channel, count)
    head = repo.head()
    bound = head.active, head.revision
    calls = _counts(monkeypatch)
    first = sheets.listing(repo, channel, *bound, state="deferred")
    assert first["total"] == count
    assert first["totals"] == dict(pending=0, conflict=0, deferred=count, restricted=0,
                                   automatic=count if channel == "manual" else 0)
    unit = "_points" if channel == "manual" else "_page"
    assert calls[unit] == count and not calls["_blocked_frames"]
    calls.clear()
    # In the previous queue, all 200 witnessed but uncertain facts occupied the default inbox.
    inbox = sheets.listing(repo, channel, *bound)
    assert inbox["total"] == 0 and inbox["totals"] == first["totals"]
    first["totals"].clear()
    second = sheets.listing(repo, channel, *bound, state="deferred", page=2)
    assert second["totals"] == inbox["totals"]
    assert second["total"] == count and first["items"][0] not in second["items"]
    assert not calls
    uid = first["items"][0]["sheetId"]
    detail = sheets.detail(scheduler, uid, *bound)
    assert calls[unit] == 1 and calls["build_snapshot"] <= 1
    assert detail["counts"] == first["items"][0]["counts"]
    assert [r["queue"] for r in detail["items"] if r["state"] == "pending"] == ["deferred"]
    row = detail["items"][0]
    assert row["original"]["preview"]
    for _ in range(2):
        calls.clear()
        data = sheets.preview(scheduler, uid, *bound, head.epoch, detail["snapshot"], row["itemId"])
        assert data.startswith(b"\x89PNG")
        assert 2 <= calls[unit] <= 4 and calls["decisions"] <= 10
        assert not calls["snapshot"] and not calls["fresh"]


def test_simultaneous_first_pages_are_isolated_and_preserve_cross_document_disputes(repo, monkeypatch):
    _publish(repo, _copy(repo, ["澄海额定功耗为 120 W"]), _copy(repo, ["澄海额定功耗为 180 W"], uid=_OTHER))
    head = repo.head()
    bound = head.active, head.revision
    calls = _counts(monkeypatch)

    def fetch(n):
        return sheets.listing(repo, "manual", *bound, state="conflict", page=n, page_size=1)

    with ThreadPoolExecutor(max_workers=4) as pool:
        first, second, again, other = pool.map(fetch, (1, 2, 1, 2))
    assert first == again and second == other and first["total"] == 2
    inbox = sheets.listing(repo, "manual", *bound)
    assert inbox["total"] == 2 and inbox["totals"]["conflict"] == 2
    assert sheets.listing(repo, "manual", *bound, state="restricted")["total"] == 0
    assert calls["_points"] == 2
    first["items"][0]["counts"]["conflict"] = 0
    assert fetch(1) == again and fetch(1) != first
    scheduler = SimpleNamespace(repository=repo, vision=None)
    for page in (again, second):
        detail = sheets.detail(scheduler, page["items"][0]["sheetId"], *bound)
        assert detail["counts"]["conflict"] == 1
        assert not detail["items"][0]["choices"]
    assert calls["_points"] == 4
    _publish(repo, _copy(repo, ["澄海额定功耗为 120 W"], uid=_OTHER))
    with pytest.raises(catalog.StaleRevision):
        fetch(1)
    active = repo.head()
    assert sheets.listing(repo, "manual", active.active, active.revision, state="deferred")["total"] == 2


def test_manual_witness_is_verified_once_per_point_and_reloaded_on_the_next_read(repo, monkeypatch):
    claim = "散热器为双风扇"
    _publish(repo, _graphic(repo, [claim]))
    verified = []
    witness = review_manual._witness

    def check(point):
        verified.append(point)
        return witness(point)

    monkeypatch.setattr(review_manual, "_witness", check)
    row, = review_manual.rows(repo)
    assert row["basis"] == claim and "accept" in row["choices"] and len(verified) == 1
    assert list(review_manual.rows(repo)) == [row]
    assert len(verified) == 2 and verified[0] is not verified[1]
    updated = _graphic(repo, [claim])
    updated["fragments"][0]["witnesses"]["fact"].clear()
    _publish(repo, updated)
    verified.clear()
    current, = review_manual.rows(repo)
    assert current["itemId"] == row["itemId"] and len(verified) == 1
    assert "basis" not in current and "accept" not in current["choices"]


@pytest.mark.parametrize("private", [True, False])
def test_private_denial_or_policy_change_during_render_invalidates_a_warm_document(repo, monkeypatch, private):
    scheduler = _seed(repo, "manual", 2)
    scheduler.vision = SimpleNamespace(identities={"visual": "test"}, execution={}, _stage_epoch={})
    head = repo.head()
    bound = head.active, head.revision
    first = sheets.listing(repo, "manual", *bound, state="deferred")["items"][0]
    target = scheduler, first["sheetId"], *bound
    detail = sheets.detail(*target)
    item = detail["items"][0]
    request = *target, head.epoch, detail["snapshot"], item["itemId"]
    assert sheets.preview(*request).startswith(b"\x89PNG")
    render = preview_raster.overview

    def change(image):
        data = render(image)
        if private:
            with preview_store.connection(Intake(repo), update=True) as db:
                db.execute("INSERT INTO preview_disabled VALUES (?)", (item["original"]["sha256"],))
        else:
            scheduler.vision._stage_epoch.update(verify=1)
        return data

    monkeypatch.setattr(preview_raster, "overview", change)
    with pytest.raises(catalog.StaleRevision):
        sheets.preview(*request)
    assert repo.head() == head
    latest = sheets.detail(*target)
    assert latest["snapshot"] != detail["snapshot"]
    assert bool(latest["items"][0]["original"].get("preview")) is not private
    with pytest.raises(catalog.StaleRevision):
        sheets.checked(*target, head.epoch, detail["snapshot"])


@pytest.mark.parametrize("replace", [False, True])
def test_current_private_official_rejection_invalidates_counts_and_snapshots_without_a_cutover(repo, replace):
    scheduler = _seed(repo, "official", 2)
    head = repo.head()
    bound = head.active, head.revision
    first = sheets.listing(repo, "official", *bound, state="deferred")["items"][0]
    target = scheduler, first["sheetId"], *bound
    detail = sheets.detail(*target)
    key = detail["items"][0]["itemId"]
    with reviews_cache.reading(repo.path) as (db, current):
        slot = reviews_cache.local(db, current)
        if replace:
            reviews_cache.state.write_json(slot.path, dict(slot.data, rejected={key: "2026-12-28"}))
        else:
            slot.data["rejected"][key] = "2026-12-28"
            slot.queue = None
            slot.save()
    assert repo.head() == head
    assert sheets.listing(repo, "official", *bound, state="deferred")["total"] == 1
    assert sheets.detail(*target)["items"][0]["state"] == "rejected"
    with pytest.raises(catalog.StaleRevision):
        sheets.checked(*target, head.epoch, detail["snapshot"])


def test_cold_and_warm_manual_previews_retain_official_exclusions_for_same_bytes(repo):
    _site(repo, data=PNG)
    _publish(repo, _graphic(repo))
    scheduler = SimpleNamespace(repository=repo, vision=None)
    head = repo.head()
    bound = head.active, head.revision
    row, = sheets.listing(repo, "manual", *bound, state="deferred")["items"]
    for _ in range(2):
        detail = sheets.detail(scheduler, row["sheetId"], *bound)
        assert all("preview" not in entry["original"] for entry in detail["items"])
        with pytest.raises(catalog.StaleRevision):
            review_manual.preview(repo, head.revision, row["entryId"], 0)


def test_direct_official_link_resolves_one_page_without_a_prior_listing(repo, monkeypatch):
    scheduler = _seed(repo, "official", 6)
    head = repo.head()
    key = sheets._target("official", "Products/AH-000.md")
    calls = _counts(monkeypatch)
    detail = sheets.detail(scheduler, key, head.active, head.revision)
    assert calls["_page"] == 1 and detail["items"][0]["original"]["preview"]
    assert sheets.listing(repo, "official", head.active, head.revision, state="deferred")["total"] == 6


def test_reused_imported_frames_are_superseded_by_a_new_private_queue(repo, monkeypatch):
    _publish(repo, _graphic(repo))
    head = repo.head()
    row, = sheets.listing(repo, "manual", head.active, head.revision, state="deferred")["items"]
    target = SimpleNamespace(repository=repo, vision=None), row["sheetId"], head.active, head.revision
    calls = _counts(monkeypatch)
    detail = sheets.detail(*target)
    item, *_ = detail["items"]
    request = *target, head.epoch, detail["snapshot"], item["itemId"]
    assert sheets.preview(*request).startswith(b"\x89PNG")
    queue = Intake(repo)
    assert calls["build_snapshot"] == 1 and not queue.path.exists()
    preview_store.targets(queue, head.revision, "test")
    with preview_store.connection(queue, update=True) as db:
        db.execute("INSERT INTO preview_disabled VALUES (?)", (item["original"]["sha256"],))
    with pytest.raises(catalog.StaleRevision):
        sheets.preview(*request)


@pytest.mark.parametrize("flush", [True, False])
def test_same_revision_private_generation_invalidates_even_an_unchanged_sheet(repo, flush):
    scheduler = _seed(repo, "official", 2)
    head = repo.head()
    bound = head.active, head.revision
    first = sheets.listing(repo, "official", *bound, state="all")["items"][0]
    target = scheduler, first["sheetId"], *bound
    before = sheets.detail(*target)
    with reviews_cache.reading(repo.path) as (db, current):
        slot = reviews_cache.local(db, current)
        # A different original was interpreted. No new denial changes the preview.
        slot.data["images"]["f" * 64] = {"text": "另一个原件的读取结果", "error": ""}
        slot.queue = None
        slot.save(flush=flush)
    assert repo.head() == head
    assert before["items"] == sheets.detail(*target)["items"]
    with pytest.raises(catalog.StaleRevision):
        sheets.checked(*target, head.epoch, before["snapshot"])
    assert sheets.listing(repo, "official", *bound)["totals"]["deferred"] == 2
