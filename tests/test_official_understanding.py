"""Official pairing, preemption and recovery on an isolated managed SQLite library."""
import asyncio
from functools import partial
from hashlib import sha256
import threading

import pytest

from tests.document_inputs import _page
from tests.pipeline_responses import staged
from tests.fixtures.manual_store import _KEY, repo
from tests.fixtures.manual_worker import service
from tests.fixtures.website_review import site
from tests.fixtures.website_worker import Publisher, drain, worker
from vastarmorai_service_manager.materials_sync import knowledge_understand, official_understanding as official
from vastarmorai_service_manager.materials_sync.catalog import StaleRevision
from vastarmorai_service_manager.materials_sync.vision import _Pause


_PDF_TEXT = "Page label"


async def test_explicit_backfill_does_not_mutate_or_feed_verified_evidence(worker, repo):
    engine, probe = worker
    assert not await engine.step(probe)
    head = repo.head()
    with pytest.raises(StaleRevision):
        official.request(engine.scheduler, "stale")
    original = repo.snapshot()
    official.request(engine.scheduler, head.revision)
    assert await engine.step(probe)
    assert repo.head().revision == head.revision
    assert await engine.step(probe)
    published = repo.snapshot()
    assert published.documents == original.documents
    copy = repo.sources()[_KEY]["understanding"]
    assert not published.official[_KEY].get("overview")
    assert copy["state"] == "ready" and copy["overview"] == "测试设备运行环境"
    fragment, = copy["fragments"]
    assert not fragment["pending"] and "待核对" not in published.documents[_KEY]
    assert fragment["sha256"] == sha256(fragment["text"].encode()).hexdigest()
    assert not await engine.step(probe)
    assert not await official.OfficialWorker(engine.vision).step(probe)
    assert repo.head().revision == published.head.revision
    engine.vision.identities["text"] += "-new-model"
    renewed = official.OfficialWorker(engine.vision)
    assert await renewed.step(probe)
    assert await renewed.step(probe)
    assert repo.snapshot().official[_KEY]["processor"] != copy["processor"]


async def test_reopen_checkpoint_and_skip_drafts_on_source_change(worker, repo):
    engine, probe = worker
    official.request(engine.scheduler, repo.head().revision)
    assert await engine.step(probe)
    restarted = official.OfficialWorker(engine.vision)
    engine.vision.generate = None
    assert await restarted.step(probe)
    assert await restarted.step(probe)
    assert _KEY in repo.snapshot().official
    assert not await restarted.step(probe)


async def test_damaged_difference_row_does_not_block_other_documents(worker, repo, monkeypatch):
    from tests.fixtures.manual_store import _DOC
    from tests.fixtures.website_store import _edit

    engine, probe = worker
    other = "Products/z.md"
    sources = {_KEY: {"identityKey": "product_detail:sample"}, other: {"identityKey": "product_detail:other"}}
    old = {_KEY: _DOC, other: _DOC.replace("vga/", "other/")}
    _edit(repo, old, sources=sources)
    _edit(repo, {p: text.replace("AH-TEST", "NEW") for p, text in old.items()}, sources=sources)

    async def difference(client, slot, *, prompt):
        assert "AH-TEST" in prompt and "NEW" in prompt
        return "产品编号变化"

    monkeypatch.setattr(official.vision_model, "deep_complete", difference)
    official.request(engine.scheduler, repo.head().revision)
    engine._reset(repo.head().revision, True)
    assert set(engine.comparisons) == set(old)
    with engine.queue._db() as db:
        db.execute("UPDATE official_differences SET data='[]' WHERE path=?", (_KEY,))
        db.executemany("INSERT INTO official_differences VALUES(?,?)",
                       [("broken", "{"), ("partial", official._checkpoint({"epoch": "bad"}))])
    restarted = official.OfficialWorker(engine.vision)
    assert await restarted.step(probe)
    assert restarted.comparisons == engine.comparisons
    with restarted.queue._db() as db:
        assert {p for p, in db.execute("SELECT path FROM official_differences")} == set(old)
    assert await restarted.step(probe) and await restarted.step(probe) and await restarted.step(probe)
    assert all(repo.sources()[p]["understanding"]["difference"] == "产品编号变化" for p in old)


async def test_fragment_recovery_comparison_and_missing_attachments(repo):
    record = {"body": "新设备" * 2000, "previousBody": "旧设备", "url": "https://www.vastarmor.com.cn/",
              "title": "显卡", "source": {"identityKey": "product_detail:new", "htmlSha256": "a"},
              "links": {"https://www.vastarmor.com.cn/test.pdf": "f" * 64}, "archived": False}
    draft = {"fragments": [], "overview": ""}
    calls = []

    @staged
    async def generate(operation):
        if operation.func == knowledge_understand.understand:
            part = operation.keywords["fragment"]
            calls.append(part["location"])
            if len(calls) == 2:
                raise _Pause
            return {**knowledge_understand.extract(part), "summary": "设备信息"}
        if operation.func == knowledge_understand.synthesize:
            return "图文综合"
        assert "旧设备" in operation.keywords["prompt"] and "新设备" in operation.keywords["prompt"]
        return "设备已变更"

    run = partial(official.interpret, repo, record, True, generate, draft, lambda: None)
    with pytest.raises(_Pause):
        await run()
    assert len(draft["fragments"]) == 1
    copy = await run()
    assert len(calls) == 3 and calls[0] != calls[1] == calls[2]
    assert copy["state"] == "partial" and len(copy["errors"]) == 2
    assert copy["overview"] == "图文综合" and copy["difference"] == "设备已变更"


async def test_image_without_projector_remains_private(repo, monkeypatch):
    def images(repository, record, errors, saved, gaps=None):
        yield 0, {"name": "a.png", "url": record["url"], "sha256": "a" * 64}, {
            "text": "", "location": "总览", "image": b"png",
        }

    monkeypatch.setattr(official, "_parts", images)
    record = {"body": "", "title": "图", "source": {}, "url": "https://www.vastarmor.com.cn/"}
    draft = {"fragments": []}
    with pytest.raises(ValueError, match="投影"):
        await official.interpret(repo, record, False, None, draft, lambda: None)
    assert not draft["fragments"] and "state" not in draft


async def test_pdf_checkpoint_skips_rendered_pages_and_rejects_changed_sources(repo, monkeypatch):
    pytest.importorskip("PySide6.QtPdf")
    from tests.fixtures.manual_inputs import _pdf
    from vastarmorai_service_manager.materials_sync import knowledge_files

    pdf = _pdf()
    digest = repo.put_blob(pdf)
    url = "https://www.vastarmor.com.cn/manual.pdf"
    record = {"body": "操作步骤", "title": "手册", "url": "https://www.vastarmor.com.cn/",
              "links": {url: digest}, "source": {}}
    draft = {"fragments": []}
    rendered = []
    render = knowledge_files._render

    def count_render(document, page):
        rendered.append(page)
        return render(document, page)

    monkeypatch.setattr(knowledge_files, "_render", count_render)

    @staged
    async def generate(operation):
        if operation.func == knowledge_understand.synthesize:
            return "图文说明"
        fragment = operation.keywords["fragment"]
        if fragment["location"] == "PDF 第 2 页" and len(rendered) == 2:
            raise _Pause
        return {**knowledge_understand.extract(fragment), "summary": "使用说明"}

    run = partial(official.interpret, repo, record, True, generate, draft, lambda: None)
    with pytest.raises(_Pause):
        await run()
    assert rendered == [0, 1]
    assert [p["text"] for p in draft["fragments"]] == ["操作步骤", "Hello"]
    for links in ({}, {url: repo.put_blob(pdf.replace(b"Hello", b"World"))}):
        record["links"] = links
        with pytest.raises(StaleRevision):
            await run()
    record["links"] = {url: digest}
    result = await run()
    assert rendered == [0, 1, 1]
    assert result["state"] == "ready"
    assert [p["location"] for p in result["fragments"]] == ["正文", "PDF 第 1 页", "PDF 第 2 页"]
    assert (await run())["state"] == "ready" and rendered == [0, 1, 1]


async def test_manual_with_only_pdf_is_understood_privately_until_review(site):
    from tests.fixtures.website_review import _body, _image, _prepare, _publish, _request
    from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
    from vastarmorai_service_manager.materials_sync import adapters, reviews

    repo, _ = site
    _image(repo, "")
    path = "ServiceSupport/UserManual/index.md"
    url = ORIGIN + "/static/upload/manual.pdf"
    record = adapters.Record(path, ORIGIN + "/Manual/", "使用说明", "user_manual",
                             "# 使用说明", "user_manual:graphics_cards", ".manual",
                             facts={"applies_to": "graphics_cards"}, asset_urls=(url,), source_only=True)
    _prepare(repo, [record], _page(_PDF_TEXT))
    revision, paths = official.official_store.pending(repo, "p1")
    assert path in paths and not _body(repo, path)
    record = official.official_store.read(repo, path, revision, review=True)
    draft = {"binding": record["binding"], "processor": "p1", "fragments": [], "overview": ""}

    @staged
    async def generate(operation):
        if operation.func == knowledge_understand.synthesize:
            return "测试说明"
        return {**knowledge_understand.extract(operation.keywords["fragment"]), "summary": "测试"}

    copy = await official.interpret(repo, record, True, generate, draft, lambda: None)
    async def undecided(operation):
        from tests.review_responses import response

        if operation.purpose == "verify":
            return '{"blocked":false,"facts":[]}'
        return response((0, 0, "uncertain"))

    await official._review(repo, record, "v1", undecided, copy, lambda: None)
    private = {key: value for key, value in copy.items() if not key.startswith("_")}
    official.official_store.publish(repo, Publisher(repo), revision, {path: private}, lambda: False)
    assert not _body(repo, path)
    fact = next(f for f in reviews.listing(repo)["items"] if f["path"] == path and _PDF_TEXT in f["text"])
    assert fact["method"] == "understanding" and fact["status"] == "pending"
    assert fact["proof"]["decision"] == "uncertain"
    _publish(repo, _request(repo, "approve", fact["id"]))
    assert _PDF_TEXT in _body(repo, path)
    _publish(repo, _request(repo, "revoke", fact["id"]))
    assert not _body(repo, path)


@pytest.fixture
def manual(worker, repo, monkeypatch):
    """A page with an archived manual but no verified page text or OCR record."""
    import json
    from tests.fixtures.website_review import _prepare
    from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
    from vastarmorai_service_manager.materials_sync import adapters

    repo.restrict({_KEY: "仅测试附件"})
    path = "ServiceSupport/UserManual/index.md"
    url = ORIGIN + "/static/upload/manual.pdf"
    record = adapters.Record(path, ORIGIN + "/Manual/", "使用说明", "user_manual",
                             "# 使用说明", "user_manual:graphics_cards", ".manual",
                             facts={"applies_to": "graphics_cards"}, asset_urls=(url,), source_only=True)
    _prepare(repo, [record], _page(_PDF_TEXT))
    engine, probe = worker
    official.request(engine.scheduler, repo.head().revision)
    calls = []

    generate = engine.vision.generate

    async def reading(probe, operation, cancelled):
        if operation.purpose == "align":
            calls.append("text")
        return await generate(probe, operation, cancelled)

    monkeypatch.setattr(engine.vision, "generate", reading)

    async def read(client, slot, *, prompt, image=None, json_object=False):
        assert image and json_object
        assert "测试设备运行环境" not in prompt and "待核对的附加说明" not in prompt
        calls.append("blind")
        return json.dumps({"blocked": False, "facts": []})

    monkeypatch.setattr(official.vision_model, "deep_complete", read)
    return engine, probe, path, calls


async def test_verified_manual_publication_is_atomic_current_and_revocable(manual, repo):
    from tests.fixtures.website_review import _body, _publish, _request
    from vastarmorai_service_manager.materials_sync import reviews

    engine, probe, path, calls = manual
    original = repo.head()
    assert await engine.step(probe)
    assert calls == ["blind", "text"]
    assert not _body(repo, path) and repo.head() == original
    # A completed verification is resumed from the private queue after a crash.
    engine = official.OfficialWorker(engine.vision)
    assert await engine.step(probe) and await engine.step(probe)
    assert calls == ["blind", "text"]
    assert repo.head().active == original.active + 1
    assert _PDF_TEXT in _body(repo, path) and "待核对" not in _body(repo, path)
    copy = repo.sources()[path]["understanding"]
    assert all(not name.startswith("_") for name in copy)
    fragment, = copy["fragments"]
    assert _PDF_TEXT in fragment["automatic"][0] and fragment["deferred"]["待核对的附加说明"]
    approved, pending = reviews.listing(repo)["items"]
    assert approved["automatic"] and approved["status"] == "approved"
    assert pending["status"] == "pending" and pending["deferred"]
    # A second model generation must independently recheck the same excerpt.
    engine.vision.identities["text"] += "-2"
    assert await engine.step(probe) and await engine.step(probe)
    new = next(row for row in reviews.listing(repo)["items"] if row["status"] == "approved")
    assert new["id"] != approved["id"] and new["automatic"]
    assert calls == ["blind", "text"] * 2
    _publish(repo, _request(repo, "revoke", new["id"]))
    assert not _body(repo, path)
    engine.vision.identities["text"] += "-3"
    assert await engine.step(probe) and await engine.step(probe)
    assert calls == ["blind", "text"] * 2 + ["blind"]
    assert not _body(repo, path)
    assert any(row["status"] == "revoked" for row in reviews.listing(repo)["items"])


@pytest.mark.parametrize("damage", ["[]", "{", "null", "checksum", "fragment", "cursor", "proof"])
async def test_damaged_draft_never_reuses_verification(manual, repo, monkeypatch, damage):
    from tests.fixtures.website_review import _body

    engine, probe, path, calls = manual
    assert await engine.step(probe)
    draft = engine.batch[path]
    assert draft["_proofs"] and calls == ["blind", "text"]
    damaged = {
        "checksum": official._checkpoint(draft).replace(draft["overview"], "过期说明"),
        "fragment": official._checkpoint({**draft, "fragments": [[]]}),
        "cursor": official._checkpoint({**draft, "_cursor": True}),
        "proof": official._checkpoint({**draft, "_proofs": ["a" * 64]}),
    }.get(damage, damage)
    with engine.queue._db() as db:
        db.execute("UPDATE official_drafts SET data=? WHERE path=?", (damaged, path))

    async def defer(part, fragment, model, candidates, generate, **kwargs):
        calls.append("fresh")
        return dict.fromkeys(candidates, "本次独立复核未通过")

    monkeypatch.setattr(official.evidence_review, "verify_part", defer)
    restarted = official.OfficialWorker(engine.vision)
    assert await restarted.step(probe) and await restarted.step(probe)
    assert calls == ["blind", "text", "fresh"] and not _body(repo, path)
    assert repo.sources()[path]["understanding"]["overview"] == draft["overview"]
    assert not await restarted.step(probe)


async def test_review_retry_is_durable_and_preserves_current_edition(manual, repo, monkeypatch):
    from tests.fixtures.website_review import _body

    engine, probe, path, _ = manual
    assert await engine.step(probe) and await engine.step(probe)
    original = repo.head()
    engine.vision.identities["text"] += "-2"
    calls = []

    async def fail(*args, **kwargs):
        calls.append("bad")
        raise ValueError("模型结果截断")

    monkeypatch.setattr(official.vision_model, "deep_complete", fail)
    for _ in range(3):
        engine = official.OfficialWorker(engine.vision)
        assert await engine.step(probe)
    assert calls == ["bad"] * 3
    assert not await engine.step(probe)
    assert _PDF_TEXT in _body(repo, path) and repo.head() == original
    official.request(engine.scheduler, original.revision)
    assert await engine.step(probe)
    assert calls == ["bad"] * 4


async def test_rejection_while_verified_draft_waits_for_publication(manual, repo, monkeypatch):
    from tests.fixtures.website_review import _body, _publish, _request
    from vastarmorai_service_manager.materials_sync import reviews

    engine, probe, path, _ = manual
    with monkeypatch.context() as context:
        async def defer(*args, **kwargs):
            return '{"blocked": true, "facts": []}'

        context.setattr(official.vision_model, "deep_complete", defer)
        assert await engine.step(probe) and await engine.step(probe)
    old = next(row for row in reviews.listing(repo)["items"] if _PDF_TEXT in row["text"])
    engine.vision.identities["text"] += "-2"
    assert await engine.step(probe)
    before = repo.head()
    _publish(repo, _request(repo, "reject", old["id"]))
    assert repo.head().epoch == before.epoch + 1 and repo.head().active == before.active
    # The previous draft cannot cross the changed safety epoch.
    assert await engine.step(probe) and repo.head().active == before.active
    assert await engine.step(probe)
    assert not _body(repo, path)
    new = next(row for row in reviews.listing(repo)["items"] if _PDF_TEXT in row["text"])
    assert new["status"] == "rejected" and new["id"] != old["id"]
    assert new["deferred"] and not new.get("automatic")


@pytest.fixture
def witnessed_manual(manual, monkeypatch):
    async def blind(client, slot, *, prompt, image=None, json_object=False):
        assert image and json_object and "待核对的附加说明" not in prompt
        return '{"blocked":false,"facts":["待核对的附加说明"]}'

    monkeypatch.setattr(official.vision_model, "deep_complete", blind)
    return manual


async def test_omitted_manual_and_pending_proposals_survive_only_on_identical_evidence(
        witnessed_manual, repo, monkeypatch):
    from tests.fixtures.website_review import _body, _publish, _request
    from vastarmorai_service_manager.materials_sync import reviews

    engine, probe, path, _ = witnessed_manual
    assert await engine.step(probe) and await engine.step(probe)
    new = next(row for row in reviews.listing(repo)["items"] if row["status"] == "pending")
    assert not new.get("error") and new["proof"]["evidence"] >= 0
    _publish(repo, _request(repo, "approve", new["id"]))
    engine.vision.identities["text"] += "-2"

    async def no_proposals(client, slot, fragment, context):
        return {**knowledge_understand.extract(fragment), "summary": "没有新的可核对提案"}

    monkeypatch.setattr(knowledge_understand, "understand", no_proposals)
    assert await engine.step(probe) and await engine.step(probe)
    assert "待核对的附加说明" in _body(repo, path)
    retained = next(row for row in reviews.listing(repo)["items"] if row["text"] == new["text"])
    assert retained["id"] != new["id"] and retained["status"] == "approved" and not retained.get("automatic")


async def test_untrusted_labels_cannot_publish_a_candidate(manual, repo):
    from tests.fixtures.website_review import _body
    from vastarmorai_service_manager.materials_sync import reviews

    engine, probe, path, _ = manual
    assert await engine.step(probe)
    copy = {key: value for key, value in engine.batch[path].items() if not key.startswith("_")}
    part, = copy["fragments"]
    part["automatic"] = list(part["pending"])
    official.official_store.publish(repo, Publisher(repo), repo.head().revision, {path: copy}, lambda: False)
    assert not _body(repo, path)
    assert not repo.sources()[path]["understanding"]["fragments"][0].get("automatic")
    assert all(row["status"] == "pending" for row in reviews.listing(repo)["items"])


async def test_crash_after_activation_never_publishes_a_second_time(manual, repo):
    engine, probe, path, calls = manual

    class Interrupted(Publisher):
        def publish(self, *args, **kwargs):
            super().publish(*args, **kwargs)
            raise RuntimeError("lost reply")

    engine.scheduler.publisher = Interrupted(repo)
    assert await engine.step(probe)
    initial = repo.head().active
    assert await engine.step(probe)
    assert repo.head().active == initial + 1
    assert path in repo.snapshot().official
    assert not await engine.step(probe)
    assert calls == ["blind", "text"]


async def test_unavailable_reader_isolated_without_publishing_a_partial(manual, repo):
    engine, probe, path, calls = manual

    class Unavailable(Publisher):
        def publish(self, *args, **kwargs):
            raise RuntimeError("reader unavailable")

    engine.scheduler.publisher = Unavailable(repo)
    original = repo.head()
    for _ in range(3):
        engine = official.OfficialWorker(engine.vision)
        assert await engine.step(probe)
        assert await engine.step(probe)
        assert repo.head().active == original.active and not repo.head().pending
    engine = official.OfficialWorker(engine.vision)
    assert await engine.step(probe)
    assert not await engine.step(probe)
    assert calls == ["blind", "text"]
    assert path not in repo.snapshot().official


async def test_chart_views_share_one_read_and_no_visual_fact_candidates(repo):
    from tests.fixtures.manual_inputs import _picture, _record

    chart = _record(_picture(width=3400, height=900))
    url = "https://www.vastarmor.com.cn/plot.png"
    record = {"url": "https://www.vastarmor.com.cn/", "body": "", "title": "测试图",
              "links": {url: repo.put_blob(chart)}, "source": {}}
    calls = []

    @staged
    async def generate(request):
        if request.func == knowledge_understand.synthesize:
            return "说明"
        assert request.func == knowledge_understand.understand_chart
        top, local = request.keywords["overview"], request.keywords["detail"]
        assert top["records"] and not local["records"]
        calls.append("pair")
        return [{**knowledge_understand.extract(page), "summary": page["location"],
                 "pending": ["图表不能凭局部补出数字"]} for page in (top, local)]

    draft = {"fragments": []}
    run = partial(official.interpret, repo, record, True, generate, draft, lambda: None)
    for _ in range(2):
        result = await run()
        first, second = result["fragments"]
        assert first["summary"] != second["summary"] and not first["pending"] and not second["pending"]
    assert calls == ["pair"]


async def test_review_proofs_cannot_slide_across_empty_columns(manual, repo):
    from tests.fixtures.website_review import _body
    from vastarmorai_service_manager.materials_sync import reviews

    engine, probe, path, _ = manual
    assert await engine.step(probe)
    copy = {k: v for k, v in engine.batch[path].items() if not k.startswith("_")}
    part, = copy["fragments"]
    safe = next(t for t in part["pending"] if _PDF_TEXT in t)
    first = "字段\t甲\t乙\nPage\t\t10"
    second = "字段\t甲\t乙\nPage\t10\t"
    collapsed = "字段 甲 乙 Page 10"
    part["pending"] = [first, second, collapsed, safe, "\tPage\t10", "Page\t10"]
    revision = repo.head().revision
    record = official.official_store.read(repo, path, revision, review=True)
    rows = [row for _, _, row, _, _ in reviews.proposals(record, copy)]
    assert [row["text"] for row in rows] == part["pending"]
    assert len({row["id"] for row in rows}) == len({row["claim"] for row in rows}) == len(rows)
    # A positive proof for the first layout cannot approve the flattened text.
    proofs = {path: {rows[0]["id"], rows[3]["id"]}}
    official.official_store.publish(repo, Publisher(repo), revision, {path: copy}, lambda: False, proofs=proofs)
    fragment, = repo.sources()[path]["understanding"]["fragments"]
    assert fragment["automatic"] == [safe] and fragment["deferred"][first] and fragment["deferred"][second]
    assert [row["text"] for row in reviews.listing(repo)["items"] if row["status"] == "approved"] == [safe]
    assert safe in _body(repo, path) and collapsed not in _body(repo, path)


@pytest.mark.parametrize("when", ["selection", "publication"])
async def test_broken_decision_cache_never_replaces_an_approved_copy(witnessed_manual, repo, when):
    from tests.fixtures.website_review import _body, _publish, _request
    from vastarmorai_service_manager.materials_sync import reviews, reviews_cache

    engine, probe, path, _ = witnessed_manual
    assert await engine.step(probe) and await engine.step(probe)
    pending = next(row for row in reviews.listing(repo)["items"] if row["status"] == "pending")
    _publish(repo, _request(repo, "approve", pending["id"]))
    previous = repo.head()
    approved = repo.sources()[path]["reviewedFacts"]
    assert len(approved) == 2 and pending["text"] in _body(repo, path)
    engine.vision.identities["text"] += "-2"
    if when == "publication":
        assert await engine.step(probe)
        assert engine.batch[path]
    with reviews_cache.reading(repo.path) as (db, head):
        cache = reviews_cache.local(db, head).path
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("{", encoding="utf-8")
    for _ in range(6):
        engine.retry = 0
        if not await engine.step(probe):
            break
    else:
        pytest.fail("未隔离审核缓存异常的官网资料")
    assert engine.failures[engine.stamps[path]] == 3
    assert repo.head() == previous and repo.sources()[path]["reviewedFacts"] == approved
    assert pending["text"] in _body(repo, path)
    cache.unlink()
    official.request(engine.scheduler, repo.head().revision)
    assert await engine.step(probe) and await engine.step(probe)
    assert repo.head().active == previous.active + 1 and pending["text"] in _body(repo, path)


@pytest.mark.parametrize("stage", ["read", "resume", "review"])
async def test_document_sqlite_failures_never_starve_other_paths(worker, repo, monkeypatch, stage):
    import sqlite3
    from tests.fixtures.manual_store import _DOC

    engine, probe = worker
    other = "Products/z.md"
    raw = _DOC.replace("AH-TEST", "AH-Z").replace("vga/", "other/")
    parent = repo.head().active
    repo.activate(repo.stage(parent, {other: raw}), parent)
    official.request(engine.scheduler, repo.head().revision)
    calls = []
    read, resume, review = official.official_store.read, official.OfficialWorker._resume, official._review

    def fail(path):
        if path == _KEY:
            calls.append(path)
            raise sqlite3.OperationalError("injected read error")

    def read_one(repository, path, *args, **kwargs):
        fail(path)
        return read(repository, path, *args, **kwargs)

    def resume_one(worker, path, record):
        fail(path)
        return resume(worker, path, record)

    async def review_one(repository, record, *args):
        fail(record["path"])
        return await review(repository, record, *args)

    if stage == "read":
        monkeypatch.setattr(official.official_store, "read", read_one)
    elif stage == "resume":
        monkeypatch.setattr(official.OfficialWorker, "_resume", resume_one)
    else:
        monkeypatch.setattr(official, "_review", review_one)
    for _ in range(3):
        engine = official.OfficialWorker(engine.vision)
        assert await engine.step(probe)
    assert calls == [_KEY] * 3
    assert await engine.step(probe) and await engine.step(probe)
    assert other in repo.snapshot().official and _KEY not in repo.snapshot().official
    engine = official.OfficialWorker(engine.vision)
    assert await engine.step(probe) and not await engine.step(probe)
    assert calls == [_KEY] * 3
    engine.vision.identities["text"] += "-2"
    assert await engine.step(probe)
    assert calls == [_KEY] * 4


@pytest.fixture
def parallel(worker, monkeypatch):
    engine, probe = worker
    monkeypatch.setattr(type(engine.vision), "parallelism", property(lambda self: 2), raising=False)
    return engine, probe


@pytest.fixture
def pair(parallel, repo):
    from tests.fixtures.manual_store import _DOC

    engine, probe = parallel
    other = "Products/z.md"
    raw = _DOC.replace("AH-TEST", "AH-Z").replace("vga/", "other/")
    parent = repo.head().active
    repo.activate(repo.stage(parent, {other: raw}), parent)
    official.request(engine.scheduler, repo.head().revision)
    return engine, probe, other


@pytest.mark.parametrize("initial", [0, 2])
async def test_zero_quota_keeps_official_documents_in_order_without_charging_attempts(pair, repo, monkeypatch, initial):
    engine, probe, other = pair
    width = initial
    resume = engine._resume

    def drop_quota(*args):
        nonlocal width
        width = 0
        return resume(*args)

    monkeypatch.setattr(type(engine.vision), "parallelism", property(lambda self: width))
    monkeypatch.setattr(engine, "_resume", drop_quota)
    with pytest.raises(_Pause):
        await engine.step(probe)
    assert list(engine.paths) == [_KEY, other] and not engine.failures and not engine.batch
    assert not repo.snapshot().official
    width = 2
    monkeypatch.setattr(engine, "_resume", resume)
    assert await engine.step(probe)
    assert list(engine.batch) == [_KEY, other]


async def test_independent_documents_prepare_at_most_two_waves_in_source_order(parallel, repo):
    from tests.fixtures.manual_store import _DOC

    engine, probe = parallel
    records = {f"Products/z{i}.md": _DOC.replace("AH-TEST", f"AH-Z{i}").replace("vga/", f"z{i}/")
               for i in range(4)}
    parent = repo.head().active
    repo.activate(repo.stage(parent, records), parent)
    before = repo.head()
    official.request(engine.scheduler, before.revision)
    assert await engine.step(probe)
    expected = [_KEY, *records]
    assert list(engine.batch) == expected[:4] and list(engine.paths) == expected[4:]
    assert repo.head() == before
    await drain(engine, probe)
    assert set(repo.snapshot().official) == set(expected)


async def test_oversized_official_source_streams_alone_without_losing_the_tail(pair, repo, monkeypatch):
    engine, probe, other = pair
    with monkeypatch.context() as patch:
        patch.setattr(official.reviews_cache, "MAX_ORIGINAL_BYTES", 1)
        assert await engine.step(probe)
    assert list(engine.batch) == [_KEY] and list(engine.paths) == [other]
    await drain(engine, probe)
    assert set(repo.snapshot().official) == {_KEY, other}


async def test_documents_overlap_but_publish_once_in_source_order(pair, repo, monkeypatch):
    engine, probe, other = pair
    head = repo.head()
    started, done = [], []
    gate = asyncio.Event()
    probes = []

    async def ready(idle):
        assert not started
        probes.append(idle)
        return True

    async def answer(client, slot, fragment, context):
        started.append(fragment["text"])
        if "AH-TEST" in fragment["text"]:
            await gate.wait()
        else:
            gate.set()
        done.append(fragment["text"])
        return {**knowledge_understand.extract(fragment), "summary": fragment["text"]}

    probe.ready = ready
    monkeypatch.setattr(knowledge_understand, "understand", answer)
    async with asyncio.timeout(5):
        assert await engine.step(probe)
    assert len(probes) == 1 and len(started) == 2 and "AH-Z" in done[0]
    assert list(engine.batch) == [_KEY, other] and repo.head() == head
    assert await engine.step(probe)
    assert repo.head().active == head.active + 1
    snapshot = repo.snapshot()
    for path, sku in ((_KEY, "AH-TEST"), (other, "AH-Z")):
        assert sku in repo.sources()[path]["understanding"]["fragments"][0]["summary"]


async def test_sharing_model_keeps_parallel_documents_in_order(pair, repo, monkeypatch):
    engine, probe, other = pair
    head, calls = repo.head(), []
    both = asyncio.Barrier(2)

    async def answer(client, slot, fragment, context):
        calls.append(fragment["text"])
        await both.wait()
        return {**knowledge_understand.extract(fragment), "summary": "配置"}

    monkeypatch.setattr(knowledge_understand, "understand", answer)
    async with asyncio.timeout(5):
        assert await engine.step(probe, interleave=True)
        assert len(calls) == 2 and list(engine.paths) == [_KEY, other]
        assert not engine.batch and not engine.failures and repo.head() == head
        for _ in range(4):
            if not await engine.step(probe, interleave=True):
                break
    assert len(calls) == 2 and repo.head().active == head.active + 1
    assert not engine.paths and not engine.batch and not engine.failures
    assert set(repo.snapshot().official) == {_KEY, other}


@pytest.mark.parametrize("after", [1, 6])
async def test_multiple_readers_keep_their_shares_and_yield_only_displaced_documents(pair, repo, monkeypatch, after):
    from tests.fixtures.manual_store import _DOC

    engine, probe, other = pair
    head = repo.head().active
    long = _DOC + "说明文字" * 2200
    repo.activate(repo.stage(head, {_KEY: long, other: long.replace("AH-TEST", "AH-Z").replace("vga/", "other/")}),
                  head)
    official.request(engine.scheduler, repo.head().revision)
    calls = []
    widths = iter([2])

    async def answer(client, slot, fragment, context):
        calls.append(fragment["text"])
        return {**knowledge_understand.extract(fragment), "summary": "说明"}

    monkeypatch.setattr(type(engine.vision), "parallelism", property(lambda self: next(widths, after)))
    monkeypatch.setattr(knowledge_understand, "understand", answer)
    assert await engine.step(probe, interleave=True)
    assert len(calls) == min(2, after)
    assert sum("AH-TEST" in text for text in calls) == 1
    assert sum("AH-Z" in text for text in calls) == (after > 1)
    assert list(engine.paths) == [_KEY, other] and not engine.failures and not engine.batch


@pytest.mark.parametrize("failure", ["inference", "publish"])
async def test_failed_lane_isolated_and_healthy_copy_published(pair, repo, monkeypatch, failure, caplog):
    caplog.set_level("DEBUG")
    engine, probe, other = pair
    publish = official.official_store.publish
    calls, retries = [], []

    async def answer(client, slot, fragment, context):
        calls.append(fragment["text"])
        if failure == "inference" and "AH-TEST" in fragment["text"]:
            raise ValueError("断流")
        return {**knowledge_understand.extract(fragment), "summary": fragment["text"]}

    def reject(repository, publisher, revision, copies, cancelled, **kwargs):
        if failure == "publish" and _KEY in copies:
            retries.append(list(copies))
            raise ValueError("资料发布故障")
        return publish(repository, publisher, revision, copies, cancelled, **kwargs)

    monkeypatch.setattr(knowledge_understand, "understand", answer)
    monkeypatch.setattr(official.official_store, "publish", reject)
    for _ in range(18):
        engine.retry = 0
        if not await engine.step(probe):
            break
    else:
        pytest.fail("未隔离失败文档")
    assert engine.failures[engine.stamps[_KEY]] == 3
    diagnostics = [m for m in caplog.messages if m.startswith("materials-official failed")]
    stage = "publish" if failure == "publish" else "understand"
    assert any(f"stage={stage} error=ValueError attempt=3" in m for m in diagnostics)
    assert all("AH-TEST" not in m and "断流" not in m and "资料发布故障" not in m for m in diagnostics)
    assert set(repo.snapshot().official) == {other}
    assert sum("AH-Z" in text for text in calls) == 1
    if failure == "publish":
        assert retries == [[_KEY, other], [_KEY], [_KEY], [_KEY]]


async def test_pause_drains_siblings_and_ignores_late_generation(pair, repo, monkeypatch):
    engine, probe, _ = pair
    gate, drained = asyncio.Event(), asyncio.Event()

    async def answer(client, slot, fragment, context):
        if "AH-TEST" in fragment["text"]:
            gate.set()
            try:
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)
                drained.set()
        await gate.wait()
        engine.queue.generation += 1
        return {**knowledge_understand.extract(fragment), "summary": "迟到结果"}

    monkeypatch.setattr(knowledge_understand, "understand", answer)
    async with asyncio.timeout(5):
        with pytest.raises(_Pause):
            await engine.step(probe)
    assert drained.is_set() and not engine.failures and not engine.batch
    with engine.queue._db() as db:
        drafts = [official._restore(data) for data, in db.execute("SELECT data FROM official_drafts")]
        assert drafts and all(d.get("_readings") and not d["fragments"] and not d.get("_ready") for d in drafts)
    assert not repo.snapshot().official


async def test_unsent_document_yields_while_submitted_document_finishes(pair, repo, monkeypatch):
    engine, probe, other = pair
    admitted, paused = asyncio.Event(), asyncio.Event()
    calls = []
    width = 2

    async def answer(client, slot, fragment, context):
        nonlocal width
        sku = "AH-TEST" if "AH-TEST" in fragment["text"] else "AH-Z"
        calls.append(sku)
        if sku == "AH-Z":
            admitted.set()
            await paused.wait()
            await asyncio.sleep(0)
        elif calls.count(sku) == 1:
            await admitted.wait()
            width = 0
            paused.set()
            raise _Pause
        return {**knowledge_understand.extract(fragment), "summary": sku}

    monkeypatch.setattr(knowledge_understand, "understand", answer)
    monkeypatch.setattr(type(engine.vision), "parallelism", property(lambda self: width))
    async with asyncio.timeout(5):
        with pytest.raises(_Pause):
            await engine.step(probe)
    assert not engine.failures and not repo.snapshot().official
    with engine.queue._db() as db:
        draft = official._restore(db.execute("SELECT data FROM official_drafts WHERE path=?", (other,)).fetchone()[0])
    assert draft["fragments"][0]["summary"] == "AH-Z"
    width = 2
    engine = official.OfficialWorker(engine.vision)
    assert await engine.step(probe) and await engine.step(probe)
    assert calls.count("AH-Z") == 1 and calls.count("AH-TEST") == 2
    assert set(repo.snapshot().official) == {_KEY, other}


async def test_wave_failure_counts_only_bad_request_despite_sibling_pause(pair, repo, monkeypatch):
    engine, probe, other = pair
    barrier = asyncio.Barrier(2)

    async def answer(client, slot, fragment, context):
        await barrier.wait()
        if "AH-TEST" in fragment["text"]:
            raise ValueError("技术失败")
        raise _Pause

    with monkeypatch.context() as patch:
        patch.setattr(knowledge_understand, "understand", answer)
        async with asyncio.timeout(5):
            for expected in range(1, 4):
                engine = official.OfficialWorker(engine.vision)
                with pytest.raises(_Pause):
                    await engine.step(probe)
                assert engine.failures == {engine.stamps[_KEY]: expected}
                assert not engine.batch and not repo.snapshot().official
    engine = official.OfficialWorker(engine.vision)
    assert await engine.step(probe) and await engine.step(probe)
    assert set(repo.snapshot().official) == {other}


async def test_parallel_summary_and_difference_wait_for_all_fragments(repo):
    record = {"body": "新条款" * 2200, "previousBody": "旧设备", "url": "https://www.vastarmor.com.cn/",
              "title": "产品", "source": {}, "links": {}}
    fragments = []
    barrier = asyncio.Barrier(2)

    @staged
    async def generate(operation):
        if operation.func == knowledge_understand.understand:
            page = operation.keywords["fragment"]
            await barrier.wait()
            fragments.append(page["location"])
            return {**knowledge_understand.extract(page), "summary": "片段"}
        assert len(fragments) == 2
        await barrier.wait()
        if operation.func == knowledge_understand.synthesize:
            assert [p["location"] for p in operation.keywords["fragments"]] == ["正文 第 1 段", "正文 第 2 段"]
            return "全文"
        assert "旧设备" in operation.keywords["prompt"]
        return "变更"

    async with asyncio.timeout(5):
        result = await official.interpret(repo, record, True, generate, {"fragments": []}, lambda: None, width=2)
    assert result["overview"] == "全文" and result["difference"] == "变更"


def _pdf_manual(engine, repo, content=None):
    from tests.fixtures.manual_inputs import _pdf
    from tests.fixtures.website_review import _prepare
    from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
    from vastarmorai_service_manager.materials_sync import adapters

    repo.restrict({_KEY: "仅测试分页附件"})
    path, url = "ServiceSupport/UserManual/index.md", ORIGIN + "/static/upload/manual.pdf"
    record = adapters.Record(path, ORIGIN + "/Manual/", "使用说明", "user_manual",
                             "# 使用说明", "user_manual:graphics_cards", ".manual",
                             facts={"applies_to": "graphics_cards"}, asset_urls=(url,), source_only=True)
    _prepare(repo, [record], _pdf(content))
    official.request(engine.scheduler, repo.head().revision)
    return path


async def test_single_pdf_expands_both_reading_and_review_on_the_next_window(worker, repo, monkeypatch):
    from vastarmorai_service_manager.materials_sync import knowledge_files

    engine, probe = worker
    path = _pdf_manual(engine, repo, [b"BT /F1 14 Tf 10 40 Td (Page %d) Tj ET" % i for i in range(1, 7)])
    owner = threading.get_ident()
    width = 1
    renders = set()
    render = knowledge_files._render
    verify_part = official.evidence_review.verify_part
    gates = {stage: {n: asyncio.Barrier(n) for n in (1, 2, 3)} for stage in ("read", "review")}
    visits = {"read": [], "review": []}

    def allowance(self):
        assert threading.get_ident() == owner
        return width

    def render_page(document, page):
        renders.add(threading.get_ident())
        return render(document, page)

    async def visit(stage, fragment):
        nonlocal width
        page = int(fragment["location"].split()[2])
        visits[stage].append(page)
        expected = 1 if page == 1 else 2 if page <= 3 else 3
        assert width == expected
        if await gates[stage][expected].wait() == 0:
            width = min(3, expected + 1)

    async def answer(client, slot, fragment, context):
        await visit("read", fragment)
        return {**knowledge_understand.extract(fragment), "summary": fragment["location"]}

    async def synthesize(client, slot, fragments):
        nonlocal width
        width = 1
        return "手册综合"

    async def verify(part, fragment, model, candidates, generate, **kwargs):
        await visit("review", fragment)
        return await verify_part(part, fragment, model, candidates, generate, **kwargs)

    monkeypatch.setattr(type(engine.vision), "parallelism", property(allowance))
    monkeypatch.setattr(knowledge_files, "_render", render_page)
    monkeypatch.setattr(knowledge_understand, "understand", answer)
    monkeypatch.setattr(knowledge_understand, "synthesize", synthesize)
    monkeypatch.setattr(official.evidence_review, "verify_part", verify)
    async with asyncio.timeout(5):
        assert await engine.step(probe) and await engine.step(probe)
    assert len(renders) == 1 and owner not in renders
    for pages in visits.values():
        assert sorted(pages) == list(range(1, 7))
    parts = repo.sources()[path]["understanding"]["fragments"]
    assert [part["summary"] for part in parts] == [f"PDF 第 {n} 页" for n in range(1, 7)]


async def test_decoded_pdf_group_shrinks_before_submission_without_losing_pages(worker, repo, monkeypatch):
    from vastarmorai_service_manager.materials_sync import knowledge_files

    engine, probe = worker
    path = _pdf_manual(engine, repo, [b"BT /F1 14 Tf 10 40 Td (Page %d) Tj ET" % i for i in range(1, 7)])
    render = knowledge_files._render
    decoded = threading.Event()
    rendered = []
    visits = []
    active = 0
    first = asyncio.Barrier(3)

    def render_page(document, page):
        value = render(document, page)
        rendered.append(page)
        if len(rendered) == 6:
            decoded.set()
        return value

    async def answer(client, slot, fragment, context):
        nonlocal active
        assert decoded.is_set()
        page = int(fragment["location"].split()[2])
        visits.append(page)
        active += 1
        try:
            if page <= 3:
                await first.wait()
            else:
                # Let the other coroutines in this window enter before checking its actual width.
                await asyncio.sleep(0)
                assert active == 1
            return {**knowledge_understand.extract(fragment), "summary": fragment["location"]}
        finally:
            active -= 1

    async def synthesize(client, slot, fragments):
        return "手册综合"

    def allowance(self):
        return 6 if not decoded.is_set() else 3 if len(visits) < 3 else 1

    monkeypatch.setattr(type(engine.vision), "parallelism", property(allowance))
    monkeypatch.setattr(knowledge_files, "_render", render_page)
    monkeypatch.setattr(knowledge_understand, "understand", answer)
    monkeypatch.setattr(knowledge_understand, "synthesize", synthesize)
    async with asyncio.timeout(5):
        assert await engine.step(probe) and await engine.step(probe)
    assert sorted(visits[:3]) == [1, 2, 3] and visits[3:] == [4, 5, 6]
    parts = repo.sources()[path]["understanding"]["fragments"]
    assert [part["summary"] for part in parts] == [f"PDF 第 {n} 页" for n in range(1, 7)]


@pytest.mark.parametrize("stage", ["read", "review"])
async def test_zero_between_pdf_windows_preserves_the_last_durable_position(worker, repo, monkeypatch, stage):
    engine, probe = worker
    path = _pdf_manual(engine, repo)
    width = 1
    persist = official._persist
    calls = []
    generate = engine.vision.generate

    async def record(probe, operation, cancelled):
        calls.append(operation.purpose)
        if operation.purpose == "synthesize":
            return "两页综合"
        return await generate(probe, operation, cancelled)

    async def checkpoint(pool, save, draft):
        nonlocal width
        await persist(pool, save, draft)
        position = len(draft["fragments"]) if stage == "read" else draft.get("_cursor")
        if width == 1 and position == 1:
            width = 0

    monkeypatch.setattr(type(engine.vision), "parallelism", property(lambda self: width))
    monkeypatch.setattr(engine.vision, "generate", record)
    monkeypatch.setattr(official, "_persist", checkpoint)
    with pytest.raises(_Pause):
        await engine.step(probe)
    assert list(engine.paths) == [path] and not engine.failures and not engine.batch
    purpose = "understand" if stage == "read" else "verify"
    assert calls.count(purpose) == 1
    width = 2
    restarted = official.OfficialWorker(engine.vision)
    assert await restarted.step(probe) and await restarted.step(probe)
    assert calls.count("understand") == calls.count("verify") == 2
    assert len(repo.sources()[path]["understanding"]["fragments"]) == 2


@pytest.mark.parametrize("new_batch", [False, True])
async def test_sharing_model_resumes_positions_and_proofs_before_publication(worker, repo, monkeypatch, new_batch):
    engine, probe = worker
    path = _pdf_manual(engine, repo)
    head, rounds = repo.head(), []
    generate = engine.vision.generate

    async def record(probe, operation, cancelled):
        rounds[-1].append(operation.purpose)
        if operation.purpose == "synthesize":
            assert len(operation.keywords["fragments"]) == 2
            return "两页综合"
        return await generate(probe, operation, cancelled)

    persist = official._persist

    async def checkpoint(pool, save, draft):
        await persist(pool, save, draft)
        if new_batch and len(rounds) == 1 and draft["fragments"]:
            # A batch arriving while no model request is in flight must get a turn too.
            engine.queue.additions += 1

    monkeypatch.setattr(engine.vision, "generate", record)
    monkeypatch.setattr(official, "_persist", checkpoint)
    for i in range(8):
        rounds.append([])
        assert await engine.step(probe, interleave=not new_batch or i > 0)
        assert not engine.failures and not engine.trials
        if i == 0:
            assert list(engine.paths) == [path] and not engine.batch
        if repo.head() != head:
            break
        assert not repo.sources()[path].get("reviewedFacts")
        if not engine.batch:
            engine = official.OfficialWorker(engine.vision)
    assert repo.head().active == head.active + 1
    assert [r for r in rounds if r][:2] == [["validity", "understand"]] * 2
    assert sum(r.count("understand") for r in rounds) == 2
    assert sum(r.count("synthesize") for r in rounds) == 1
    assert sum(bool("verify" in r) for r in rounds) == 2
    source = repo.sources()[path]
    assert [p["location"] for p in source["understanding"]["fragments"]] == ["PDF 第 1 页", "PDF 第 2 页"]
    assert [(f["locator"], f["text"]) for f in source["reviewedFacts"]] == [("PDF 第 1 页", "Hello")]


@pytest.mark.parametrize("phase", ["read", "review"])
@pytest.mark.parametrize("resume_width", [1, 2])
@pytest.mark.parametrize("pause_before_save", [False, True])
async def test_pdf_out_of_order_checkpoint_resumes_without_repeating_success(
        parallel, repo, monkeypatch, phase, resume_width, pause_before_save):
    from vastarmorai_service_manager.materials_sync import knowledge_files

    engine, probe = parallel
    path = _pdf_manual(engine, repo)
    calls, renders = [], []
    second = asyncio.Event()
    paused = asyncio.Event()
    blocked = True
    render = knowledge_files._render

    def render_page(document, page):
        renders.append(threading.get_ident())
        return render(document, page)

    async def visit(stage, fragment):
        location = fragment["location"]
        calls.append((stage, location))
        if blocked and stage == phase and "第 1 页" in location:
            await second.wait()
            paused.set()
            raise _Pause
        if blocked and stage == phase and pause_before_save and "第 2 页" in location:
            second.set()
            await paused.wait()
            await asyncio.sleep(0)

    persist = official._persist

    async def checkpointed(pool, save, draft):
        await persist(pool, save, draft)
        if "1" in draft.get("_ready" if phase == "read" else "_checked", {}):
            second.set()

    monkeypatch.setattr(official, "_persist", checkpointed)

    async def answer(client, slot, fragment, context):
        await visit("read", fragment)
        return {**knowledge_understand.extract(fragment), "summary": fragment["location"],
                "pending": ["候选来自" + fragment["location"]]}

    verify_part = official.evidence_review.verify_part

    async def verify(part, fragment, model, candidates, generate, **kwargs):
        await visit("review", fragment)
        return await verify_part(part, fragment, model, candidates, generate, **kwargs)

    async def synthesize(client, slot, fragments):
        assert [part["location"] for part in fragments] == ["PDF 第 1 页", "PDF 第 2 页"]
        return "两页综合"

    monkeypatch.setattr(knowledge_files, "_render", render_page)
    monkeypatch.setattr(knowledge_understand, "understand", answer)
    monkeypatch.setattr(knowledge_understand, "synthesize", synthesize)
    monkeypatch.setattr(official.evidence_review, "verify_part", verify)
    async with asyncio.timeout(5):
        with pytest.raises(_Pause):
            await engine.step(probe)
    assert len(set(renders)) == 1 and renders[0] != threading.get_ident()
    assert not engine.batch and not engine.failures and not repo.sources()[path].get("reviewedFacts")
    with engine.queue._db() as db:
        checkpoint = official._restore(db.execute("SELECT data FROM official_drafts WHERE path=?", (path,)).fetchone()[0])
    assert set(checkpoint["_ready" if phase == "read" else "_checked"]) == {"1"}
    assert not checkpoint.get("_cursor") and not checkpoint.get("_proofs")
    blocked = False
    monkeypatch.setattr(type(engine.vision), "parallelism", property(lambda self: resume_width))
    restarted = official.OfficialWorker(engine.vision)
    assert await restarted.step(probe) and await restarted.step(probe)
    assert calls.count((phase, "PDF 第 1 页")) == 2
    assert calls.count((phase, "PDF 第 2 页")) == 1
    source = repo.sources()[path]
    parts = source["understanding"]["fragments"]
    assert [part["summary"] for part in parts] == ["PDF 第 1 页", "PDF 第 2 页"]
    assert [(fact["locator"], fact["text"]) for fact in source["reviewedFacts"]] == [
        ("PDF 第 1 页", "Hello"),
    ]
    assert all("候选来自" + p["location"] in p["deferred"] for p in parts)
    assert not any(key.startswith("_") for key in source["understanding"])
