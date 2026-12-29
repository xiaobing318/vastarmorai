"""One official publication per reviewed document, with independent, durable viewpoint holds."""

from concurrent.futures import CancelledError

import pytest

from tests.fixtures.manual_store import repo
from tests.fixtures.website_review import CURRENT, IMAGE, KEY, _body, _copy, _export, _image, _request, site
from tests.fixtures.website_previews import _search, _site
from tests.fixtures.website_verification import _apply, _activate, _guide, _automatic
from vastarmorai_mcp_materials import database, evidence_projection as evidence
from vastarmorai_service_manager.materials_sync import (
    catalog, official_store, preview_refs, preview_store, review_official, reviews, veto,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


_witnessed = _copy


def test_one_mixed_candidate_for_more_than_fifty_original_bound_items(site):
    repo, _ = site
    texts = [f"工艺标记{index:03d}" for index in range(70)]
    _witnessed(repo, *texts)
    before = repo.head()
    rows = list(review_official.rows(repo))
    assert len(rows) == len(texts)
    assert all(r["document"] == KEY and "accept" in r["choices"] for r in rows)
    choices = {r["itemId"]: "original" if i % 3 == 0 else "accept" for i, r in enumerate(rows)}
    report = _apply(repo, choices)
    assert report["counts"]["records"] == len(rows) and len(report["changes"]) == 1
    assert repo.head().active == before.active and repo.head().epoch == before.epoch + 1
    assert not any(t in _body(repo) for t in texts)
    _activate(repo, report)
    assert CURRENT in _body(repo)
    assert all((t in _body(repo)) == bool(i % 3) for i, t in enumerate(texts))


def test_only_matching_readings_are_selectable_when_measurements_disagree(site):
    repo, _ = site
    _witnessed(repo, "显存容量：8 GB", "显存容量：16 GB", "颜色：白色")
    first, second, other = review_official.rows(repo)
    assert all(row["status"] == "blocked" and not row["choices"] for row in (first, second))
    assert "accept" in other["choices"]
    with pytest.raises(catalog.StaleRevision):
        _apply(repo, {first["itemId"]: "accept"})
    _blocked_approval(repo, first, other)


def _blocked_approval(repo, row, *others):
    """Admission and execution must reject the entire batch even after a restart."""
    request = _request(repo, "approve", *(r["itemId"] for r in (*others, row)))
    before = repo.head()
    for check in (reviews.validate, reviews.apply):
        with pytest.raises(ValueError):
            check(repo, **request)
        assert repo.head() == before and not repo.sources()[KEY].get("reviewedFacts")
    listed = {r["id"]: r for r in reviews.listing(repo)["items"]}
    assert listed[row["itemId"]]["error"]


def test_mixed_official_queues_are_counted_once_without_expanding_permissions(site):
    from types import SimpleNamespace
    from vastarmorai_service_manager.materials_sync import review_sheets as sheets

    repo, _ = site
    _witnessed(repo, "显存容量：8 GB", "显存容量：16 GB", "颜色：白色")
    before = repo.head()
    bound = before.active, before.revision
    inbox = sheets.listing(repo, "official", *bound)
    sheet, = inbox["items"]
    counts = dict(pending=0, conflict=2, deferred=1, restricted=0, automatic=0)
    assert inbox["totals"] == counts == sheet["counts"]
    for scope in ("all", "deferred", "conflict"):
        assert sheets.listing(repo, "official", *bound, state=scope) == inbox
    scheduler = SimpleNamespace(repository=repo, vision=None)
    pages = [sheets.detail(scheduler, sheet["sheetId"], *bound, page, 1) for page in (1, 2, 3)]
    assert all(p["counts"] == counts and p["snapshot"] == pages[0]["snapshot"] for p in pages)
    first, second, last = [p["items"][0] for p in pages]
    assert all(row["queue"] == "conflict" and row["state"] == "restricted"
               and not row["choices"] for row in (first, second))
    assert last["state"] == "pending" and last["queue"] == "deferred" and "accept" in last["choices"]
    assert before == repo.head()


def test_previously_queued_unwitnessed_approval_cannot_resume_after_restart(site):
    repo, _ = site
    _copy(repo, "未核对证据", witnessed=False)
    row, = review_official.rows(repo)
    assert row["queue"] == "deferred"
    assert row["proof"]["evidence"] == -1 and "accept" not in row["choices"]
    repo.initialize(repo.path.parent / "unused")
    _blocked_approval(repo, row)
    report = reviews.apply(repo, **_request(repo, "reject", row["itemId"]))
    assert report["candidate"] is None and "未核对证据" not in _body(repo)
    assert reviews.listing(repo)["items"][0]["status"] == "rejected"


def test_unfinished_legacy_candidate_does_not_bypass_recovery_checks(site):
    repo, _ = site
    value = "曾开始预载的观点"
    _witnessed(repo, value)
    row, = review_official.rows(repo)
    request = _request(repo, "approve", row["itemId"])
    task = "4" * 32
    repo.start(task, "review", None)
    draft = reviews.apply(repo, **request)["candidate"]
    assert draft and repo.head().pending == draft and value not in _body(repo)
    repo.initialize(repo.path.parent / "unused")
    assert repo.head().pending is None and repo.report(task)["status"] == "interrupted"
    assert value not in _body(repo)
    _copy(repo, value, witnessed=False)
    latest, = review_official.rows(repo)
    assert latest["itemId"] == row["itemId"]
    with pytest.raises(catalog.StaleRevision):
        reviews.apply(repo, **request)
    _blocked_approval(repo, latest)


def test_queued_approval_rechecks_the_current_revision_before_publication(site):
    repo, _ = site
    _witnessed(repo, "首版见证")
    row, = review_official.rows(repo)
    request = _request(repo, "approve", row["itemId"])
    reviews.validate(repo, **request)
    _witnessed(repo, "替换见证")
    repo.rollback(request["version"])
    before = repo.head()
    with pytest.raises(catalog.StaleRevision):
        reviews.apply(repo, **request)
    assert repo.head() == before and "首版见证" not in _body(repo)


@pytest.mark.parametrize("when", ["admission", "execution", "activation"])
def test_a_committed_refusal_preempts_the_old_official_approval_path(site, monkeypatch, when):
    from contextlib import nullcontext
    import logging
    from types import SimpleNamespace
    from uuid import uuid4
    from vastarmorai_service_manager.materials_sync import review_ledger as ledger, review_sheets as sheets
    from vastarmorai_service_manager.materials_sync.scheduler import Scheduler
    from vastarmorai_service_manager.request_gate import Writes

    repo, _ = site
    _witnessed(repo, "待拒绝的观点")
    original = repo.head()
    owner, operation = sheets.digest("administrator"), str(uuid4())
    publisher = SimpleNamespace(capture=lambda: SimpleNamespace(readers=("synthetic",)))
    service = Scheduler(repo, publisher, lambda: {}, logging.getLogger(__name__))
    service._writes = Writes()
    service.intake = Intake(repo)
    service.set_available(True)
    sheet, = sheets.listing(repo, "official", original.active, original.revision, state="deferred")["items"]
    detail = sheets.detail(service, sheet["sheetId"], original.active, original.revision)
    row, = detail["items"]
    key = row["itemId"]
    target = {k: detail[k] for k in ("version", "revision", "epoch", "snapshot", "sheetId")}
    batch = dict(target, operationId=operation, seq=0, last=True, items=[dict(itemId=key, choice="original")])
    stamp = ledger.stage(service, owner, batch)["digest"]
    request = _request(repo, "approve", key)

    def refuse():
        assert ledger.commit(service, owner, operation, stamp)["state"] == "queued"

    if when == "activation":
        stage = repo.stage

        def race(*args, **kwargs):
            refuse()
            return stage(*args, **kwargs)

        def publish(targets, parent, candidate, cancelled, *, task, report, activation=nullcontext):
            with activation():
                repo.activate(candidate, parent, task=task, report=report)

        monkeypatch.setattr(repo, "stage", race)
        publisher.publish = publish
        task = service.submit("review", review=request)
        service._worker.join(5)
        assert not service._worker.is_alive() and repo.report(task)["status"] == "failed"
    else:
        if when == "execution":
            reviews.validate(repo, **request)
        refuse()
        with pytest.raises(catalog.StaleRevision):
            (reviews.validate if when == "admission" else reviews.apply)(repo, **request)
    assert ledger.status(repo, owner, operation)["state"] == "queued"
    assert repo.head().active == original.active and repo.head().pending is None
    assert "待拒绝的观点" not in _body(repo)


def test_one_publication_combines_guide_accept_and_original_on_more_than_fifty_rows(repo):
    _site(repo)
    texts = [f"印刷说明{i:03}" for i in range(55)]
    _witnessed(repo, *texts, name="poster.png", location="图片 总览")
    first, second, *others = review_official.rows(repo)
    key = first["id"]
    choices = {key: "guide", second["id"]: "original", **{r["id"]: "accept" for r in others}}
    _, plan = _guide(repo, choices)
    suggestion = _suggestion(plan, key, "独立核准的新说明")
    report = review_official.finish(repo, plan=plan, guided={key: suggestion}, cancelled=lambda: False)
    assert len(report["changes"]) == 1 and report["counts"]["records"] == 55
    _activate(repo, report)
    body = _body(repo)
    assert texts[0] not in body and texts[1] not in body and "独立核准的新说明" in body
    assert all(t in body for t in texts[2:])


def test_locate_is_pinned_to_the_exact_approved_source(repo):
    _site(repo)
    row, = review_official.rows(repo)
    head = repo.head()
    params = dict(version=head.active, revision=head.revision, ids=[row["itemId"]])
    point = review_official.locate(repo, **params)[row["itemId"]]
    assert (point["document"], point["fragment"], point["index"]) == (KEY, 0, 0)
    assert point["url"] == IMAGE and point["sha256"] == row["original"]["sha256"]
    _activate(repo, _apply(repo, {row["itemId"]: "original"}))
    with pytest.raises(catalog.StaleRevision):
        review_official.locate(repo, **params)


def test_plain_official_attachment_does_not_turn_a_model_reply_into_a_guidable_fact(repo):
    from tests.fixtures.website_review import BRAND, _prepare
    from vastarmorai_service_manager.materials_sync import adapters, knowledge_understand, official_understanding
    from vastarmorai_service_manager.materials_sync.pipeline import analysis

    literal = "北部站点只在双机条件下完成测试。"
    url = IMAGE.replace("poster.png", "conditions.txt")
    article = adapters.Record(KEY, BRAND, "品牌愿景", "brand_vision", "# 品牌愿景\n\n测试条件见附件。",
                              "official:brand_vision", ".brand", asset_urls=(url,))
    _prepare(repo, [article], literal.encode())
    record = official_store.read(repo, KEY, repo.head().revision)
    _, source, view = next(item for item in official_understanding._parts(repo, record, [], {})
                           if item[1]["url"] == url)
    assert view["text"] == literal and not view["image"] and source["sha256"] == record["links"][url]
    reading = knowledge_understand.extract(view)
    reply = '{"summary":"测试条件","facts":["单机也通过测试。"],"blocked":false}'
    knowledge_understand._interpret(reading, reply, sent_text=view["text"])
    part = {"pending": reading["pending"]}
    analysis.propose(part, view)
    assert part["candidates"] == [literal] and part["literalCount"] == 1
    assert not evidence.is_inference(part, "fact", 0)
    _witnessed(repo, *part["pending"], url=url, name=source["name"], location=view["location"],
               visual=False, text=view["text"], rows=part["rows"], literalCount=part["literalCount"])
    row, = review_official.rows(repo)
    assert row["text"] == literal and row["original"]["text"] == literal
    assert row["choices"] == ["accept"]
    before = repo.head()
    with pytest.raises(catalog.StaleRevision):
        _guide(repo, {row["id"]: "guide"})
    assert before == repo.head()


def _suggestion(plan, key, value):
    """Fixture for a sealed, single-position response already checked by the blind review worker."""
    from vastarmorai_service_manager.materials_sync import review_guidance

    point = plan.positions[key]
    point["guideRevision"] = evidence.digest(["operation", key, plan.revision])
    kind = point["kind"]
    decision = dict(index=point["index"], location=point["location"], kind=kind, digest=evidence.digest(value),
                    origin=point["origin"], evidence=0, evidenceDigest=evidence.digest(value), decision="supported",
                    effort="high", execution="visual", stage="verify", blindInput="c" * 64, input="e" * 64)
    result = dict(value=value, guideRevision=point["guideRevision"], model="visual", proof=decision,
                  witnesses={kind: [value]}, actualByStage={"verify": "high"})
    return dict(result, seal=review_guidance._seal(point, result))


def test_guided_replacement_preserves_sibling_and_mixed_negative_decisions(repo):
    _automatic(repo, "旧观点", "独立已核准的内容", "拒绝观点")
    old, sibling, rejected = review_official.rows(repo)
    key = old["itemId"]
    before = repo.head()
    _, plan = _guide(repo, {key: "guide", rejected["itemId"]: "original"})
    assert repo.head().epoch == before.epoch + 1
    replacement = _suggestion(plan, key, "复核支持的新观点")
    report = review_official.finish(repo, plan=plan, guided={key: replacement}, cancelled=lambda: False)
    _activate(repo, report)
    assert "旧观点" not in _body(repo) and "拒绝观点" not in _body(repo)
    assert "复核支持的新观点" in _body(repo) and "独立已核准的内容" in _body(repo)
    source = repo.sources()[KEY]
    assert "guideRevision" not in str(source) and replacement["seal"] not in str(source)
    fresh = {row["text"]: row for row in review_official.rows(repo)}
    assert fresh["独立已核准的内容"]["proof"] == sibling["proof"]
    assert fresh["复核支持的新观点"]["proof"]["evidence"] == 3
    assert fresh["拒绝观点"]["status"] == "rejected"


def test_unsealed_or_unbound_guidance_cannot_replace_an_original(repo):
    _site(repo)
    row, = review_official.rows(repo)
    key = row["id"]
    before = repo.head()
    _, plan = _guide(repo, {key: "guide"})
    suggestion = _suggestion(plan, key, "复核支持的新观点")
    for altered in (dict(suggestion, value="替换文本"), dict(suggestion, seal="0" * 64), {}):
        with pytest.raises((catalog.StaleRevision, ValueError)):
            review_official.finish(repo, plan=plan, guided={key: altered}, cancelled=lambda: False)
        assert before == repo.head()


@pytest.mark.parametrize("verdict", ["blocked", "unknown"])
def test_guidance_unsafe_is_durable_even_before_publication(repo, verdict, monkeypatch):
    _site(repo)
    before = repo.head()
    copy = repo.sources()[KEY]["understanding"]
    row, = review_official.rows(repo)
    key = row["id"]
    _, plan = _guide(repo, {key: "guide"})
    review_official.fragment(repo, plan, key)
    monkeypatch.setattr(review_official, "_read", lambda *_: pytest.fail("不能为已取得的否决重读原件"))
    for identifier, status in (("unknown", verdict), (key, "allowed")):
        with pytest.raises((catalog.StaleRevision, ValueError)):
            review_official.unsafe(repo, plan, identifier, status)
        assert repo.head() == before
    revision = review_official.unsafe(repo, plan, key, verdict)
    after = repo.head()
    assert after.revision == revision and after.epoch == before.epoch + 1 and after.pending is None
    assert repo.sources()[KEY]["understanding"]["fragments"][0]["safety"] == verdict
    with pytest.raises(catalog.StaleRevision):
        review_official.fragment(repo, plan, key)
    with pytest.raises(catalog.StaleRevision):
        review_official.preview(repo, after.revision, KEY, 0)
    with pytest.raises(ValueError):
        repo.stage(after.active, {}, understandings={KEY: copy})
    assert repo.head() == after


def test_guidance_unsafe_invalidates_a_previously_approved_edition(repo):
    _automatic(repo, "首次读取时通过的观点")
    before = repo.head()
    row, = review_official.rows(repo)
    _, plan = _guide(repo, {row["id"]: "guide"})
    review_official.unsafe(repo, plan, row["id"], "blocked")
    assert KEY in repo.snapshot(before.active).restrictions
    assert row["text"] not in _body(repo)


@pytest.mark.parametrize("single", [True, False])
def test_negative_blind_review_cannot_be_dropped_during_transfer(repo, tmp_path, single):
    _automatic(repo, _REJECT)
    row, = review_official.rows(repo)
    _, plan = _guide(repo, {row["id"]: "guide"})
    review_official.unsafe(repo, plan, row["id"], "blocked")
    moved = _export(repo, tmp_path, repo.head().active if single else None)
    assert _REJECT.encode() not in moved.path.read_bytes()
    assert _REJECT not in _body(moved)
    with pytest.raises((ValueError, catalog.StaleRevision)):
        _copy(moved, "不同说法的同图读数", name="poster.png", location="图片 总览", processor="other")
    assert moved.head().pending is None


def test_guide_reopens_an_original_independently_on_every_pass(repo):
    _site(repo)
    row, = review_official.rows(repo)
    key = row["itemId"]
    before = repo.head()
    revision, plan = _guide(repo, {key: "guide"})
    assert before == repo.head() and before.revision == revision
    point = plan.positions[key]
    first = review_official.fragment(repo, plan, key)
    second = review_official.fragment(repo, plan, key)
    assert first is not second and first == second and first["image"]
    assert evidence.origin(first, point["source"]) == point["origin"]
    assert row["text"] not in str(first)
    assert "candidates" not in first and "summary" not in first
    with pytest.raises((catalog.StaleRevision, ValueError)):
        review_official.finish(repo, plan=plan, guided={}, cancelled=lambda: False)
    assert before == repo.head()
    _activate(repo, _apply(repo, {key: "original"}))
    with pytest.raises(catalog.StaleRevision):
        review_official.fragment(repo, plan, key)


def test_failed_positive_work_cannot_reopen_a_negative_opinion(site, monkeypatch):
    repo, _ = site
    _witnessed(repo, "不能恢复的观点", "独立可采纳项")
    old, other = review_official.rows(repo)
    before = repo.head()

    def fail(*args, **kwargs):
        raise OSError("模拟发布中断")

    monkeypatch.setattr(repo, "stage", fail)
    with pytest.raises(OSError):
        _apply(repo, {old["itemId"]: "original", other["itemId"]: "accept"})
    assert repo.head().active == before.active and repo.head().epoch == before.epoch + 1
    assert not repo.head().pending
    current = {r["itemId"]: r for r in review_official.rows(repo)}
    assert current[old["itemId"]]["status"] == "rejected" and not current[old["itemId"]]["choices"]
    assert current[other["itemId"]]["status"] == "pending"
    with pytest.raises(catalog.StaleRevision):
        reviews.validate(repo, **_request(repo, "approve", old["id"]))


def test_ocr_failure_stays_in_the_inbox_without_any_authorization(site):
    from types import SimpleNamespace
    from vastarmorai_service_manager.materials_sync import review_sheets as sheets

    repo, _ = site
    _image(repo, error="原图过大")
    head = repo.head()
    inbox = sheets.listing(repo, "official", head.active, head.revision)
    sheet, = inbox["items"]
    assert inbox["totals"] == sheet["counts"] == dict(pending=1, conflict=0, restricted=0, deferred=0, automatic=0)
    scheduler = SimpleNamespace(repository=repo, vision=None)
    item, = sheets.detail(scheduler, sheet["sheetId"], head.active, head.revision)["items"]
    assert item["state"] == "restricted" and item["queue"] == "pending" and not item["choices"]
    assert "_issue" not in item and "_issue" not in reviews.listing(repo)["items"][0]
    assert not repo.overview()["reviewCounts"]["cacheUnavailable"]


def test_ocr_unverified_and_wrong_targets_cannot_gain_authority(site):
    repo, _ = site
    _image(repo)
    row, = review_official.rows(repo)
    assert row["queue"] == "deferred" and "accept" not in row["choices"]
    before = repo.head()
    with pytest.raises((ValueError, catalog.StaleRevision)):
        _apply(repo, {row["itemId"]: "accept"})
    assert repo.head() == before


@pytest.mark.parametrize("failure", ["missing", "digest", "conflict", "unsafe", "withheld", "blind"])
def test_verify_stage_alone_cannot_authorize_untrusted_or_conflicting_text(repo, failure):
    _site(repo)
    _witnessed(repo, "未核对证据", "独立说明", name="poster.png", location="图片 总览")
    copy = repo.sources()[KEY]["understanding"]
    part, = copy["fragments"]
    proof = part["proofs"][0]
    if failure == "missing":
        proof["evidence"] = -1
    elif failure == "digest":
        part["witnesses"]["fact"][0] = "错配"
    elif failure == "conflict":
        proof["decision"] = "conflict"
    elif failure == "withheld":
        proof["withheld"] = True
    elif failure == "blind":
        proof.pop("blindInput")
    else:
        part["safety"] = "blocked"
    head = repo.head()
    repo.activate(repo.stage(head.active, {}, understandings={KEY: copy}), head.active)
    row, other = review_official.rows(repo)
    assert row["status"] == "blocked" and "accept" not in row["choices"]
    if failure in ("unsafe", "conflict"):
        assert not row["choices"]
        if failure == "unsafe":
            assert "未核对证据" not in str(row)
    else:
        assert "original" in row["choices"] and "guide" in row["choices"]
        assert "accept" in other["choices"]
    with pytest.raises(catalog.StaleRevision):
        _apply(repo, {row["itemId"]: "accept"})
    _blocked_approval(repo, row)


_REJECT = "只在私人候选中出现的模型观点"
_KEEP = "北部站点流量测试为 47 L/min"


def test_original_withdraws_auto_opinion_without_banning_an_independently_allowed_frame(repo):
    _automatic(repo, _REJECT, _KEEP)
    old, other = review_official.rows(repo)
    assert old["state"] == "automatic" and "original" in old["choices"]
    before = repo.head()
    queue = Intake(repo)
    view, = preview_store.targets(queue, before.revision, "model")
    preview_store.save_review(queue, before.revision, "model", view, 1, "allowed")
    issued, = preview_refs.register(queue, "one", "model", before.revision, _search(repo)[0])
    report = _apply(repo, {old["itemId"]: "original"})
    assert KEY in repo.snapshot(before.active).restrictions
    _activate(repo, report)
    after = repo.head()
    with pytest.raises(catalog.StaleRevision):
        preview_refs.Renderer().read(queue, "one", "model", issued["ref"], "info", 0, 0)
    assert _KEEP in _body(repo) and _REJECT not in _body(repo)
    assert _REJECT not in str(repo.snapshot().official)
    with database.reader(repo.path) as db:
        assert veto.previews(db) == (set(), frozenset())
    assert preview_refs.register(queue, "two", "model", after.revision, _search(repo)[0])
    repo.rollback(before.active)
    assert _REJECT not in _body(repo)


def test_original_opinion_survives_cancellation_before_any_publication(repo):
    _automatic(repo, _REJECT)
    row, = review_official.rows(repo)
    before = repo.head()
    with pytest.raises(CancelledError):
        _apply(repo, {row["itemId"]: "original"}, cancelled=lambda: repo.head().epoch != before.epoch)
    assert repo.head().epoch == before.epoch + 1 and repo.head().pending is None
    assert _REJECT not in _body(repo)


def test_no_unbound_opinion_marker_can_open_a_picture(repo):
    _site(repo)
    copy = repo.sources()[KEY]["understanding"]
    copy["fragments"][0]["proofs"][0].update(opinionOnly=True, withheld=True)
    with pytest.raises(ValueError, match="否决记录"):
        repo.stage(repo.head().active, {}, understandings={KEY: copy})
    assert repo.head().pending is None


def test_without_independent_proof_only_refusal_or_rereading_is_possible(site):
    repo, _ = site
    _copy(repo, _REJECT, candidates=[_REJECT], literalCount=0, proofs=[])
    row, = review_official.rows(repo)
    assert row["status"] == "blocked" and row["choices"] == ["original", "guide"]
    _activate(repo, _apply(repo, {row["itemId"]: "original"}))
    again, = review_official.rows(repo)
    assert again["status"] == "rejected" and _REJECT not in _body(repo)
    assert CURRENT in _body(repo)


def test_an_explicit_image_disablement_survives_an_opinion_only_choice(repo):
    _automatic(repo, _REJECT, _KEEP)
    assert all(r["previewIndex"] == 0 for r in review_official.rows(repo))
    queue = Intake(repo)
    head = repo.head()
    image, = preview_store.official_images(queue, head.revision)
    preview_store.disable_official(queue, head.revision, image["key"])
    rejected, _ = review_official.rows(repo)
    assert "previewIndex" not in rejected
    with pytest.raises(catalog.StaleRevision):
        review_official.preview(repo, repo.head().revision, KEY, 0)
    _activate(repo, _apply(repo, {rejected["itemId"]: "original"}))
    assert not preview_store.targets(queue, repo.head().revision, "other")
    assert preview_store.official_images(queue, repo.head().revision)[0]["blocked"]


def test_pending_admin_preview_does_not_publish_the_original(repo):
    _site(repo)
    row, = review_official.rows(repo)
    assert row["previewIndex"] == 0
    before = repo.head()
    png = review_official.preview(repo, before.revision, row["document"], row["previewIndex"])
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert repo.head() == before and not _search(repo)[0]
    for key, index in ((KEY, 1), (KEY, False), ("other", 0)):
        with pytest.raises((catalog.StaleRevision, ValueError)):
            review_official.preview(repo, before.revision, key, index)


def test_an_ambiguous_or_nonexistent_item_aborts_the_entire_sheet(site):
    repo, _ = site
    _witnessed(repo, "重复候选", "重复候选", "独立候选")
    duplicate, other = review_official.rows(repo)
    assert duplicate["status"] == "blocked" and duplicate["choices"] == []
    before = repo.head()
    for identifier in (duplicate["id"], "a" * 64):
        with pytest.raises(catalog.StaleRevision):
            _apply(repo, {other["itemId"]: "original", identifier: "accept"})
        assert repo.head() == before


@pytest.mark.parametrize("single", [True, False])
def test_only_bound_hashes_follow_a_refusal_through_transfer_and_rereading(repo, tmp_path, single):
    _automatic(repo, _REJECT, _KEEP)
    rejected, _ = review_official.rows(repo)
    _activate(repo, _apply(repo, {rejected["itemId"]: "original"}))
    moved = _export(repo, tmp_path, repo.head().active if single else None)
    assert _REJECT.encode() not in moved.path.read_bytes()
    assert _KEEP in _body(moved)
    _copy(moved, _REJECT, _KEEP, name="poster.png", location="图片 总览", processor="other")
    current = next(row for row in review_official.rows(moved) if row["text"] == _REJECT)
    assert current["status"] == "rejected" and not current["choices"]
    with pytest.raises(catalog.StaleRevision):
        _apply(moved, {current["itemId"]: "accept"})
