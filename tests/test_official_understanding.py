"""Official pairing, preemption and recovery on an isolated managed SQLite library."""
from functools import partial
from hashlib import sha256

import pytest

from tests.test_knowledge_store import _KEY, repo
from tests.test_knowledge_worker import service
from tests.test_materials_reviews import site
from vastarmorai_service_manager.materials_sync import knowledge_understand, official_understanding as official
from vastarmorai_service_manager.materials_sync.catalog import StaleRevision
from vastarmorai_service_manager.materials_sync.vision import _Pause


class Publisher:
    def __init__(self, repository):
        self.repository = repository

    def capture(self):
        return self.repository.head()

    def publish(self, targets, parent, version, cancelled, *, task, report):
        assert not cancelled()
        assert targets.active == parent == self.repository.head().active
        self.repository.activate(version, parent, max_versions=5)


@pytest.fixture
def worker(service):
    manual, probe = service
    manual.scheduler.publisher = Publisher(manual.repository)
    return official.OfficialWorker(manual.vision), probe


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
    copy = published.official[_KEY]
    assert copy["state"] == "ready" and copy["overview"] == "测试设备运行环境"
    fragment, = copy["fragments"]
    assert fragment["pending"] and "待核对" not in published.documents[_KEY]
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


async def test_fragment_recovery_comparison_and_missing_attachments(repo):
    record = {"body": "新设备" * 2000, "previousBody": "旧设备", "url": "https://www.vastarmor.com.cn/",
              "title": "显卡", "source": {"identityKey": "product_detail:new", "htmlSha256": "a"},
              "links": {"https://www.vastarmor.com.cn/test.pdf": "f" * 64}, "archived": False}
    draft = {"fragments": [], "overview": ""}
    calls = []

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
    def images(repository, record, errors, completed):
        yield {"name": "a.png", "url": record["url"], "sha256": "a" * 64}, {
            "text": "", "location": "总览", "image": b"png",
        }

    monkeypatch.setattr(official, "_parts", images)
    record = {"body": "", "title": "图", "source": {}, "url": "https://www.vastarmor.com.cn/"}
    result = await official.interpret(repo, record, False, None, {"fragments": []}, lambda: None)
    assert result["state"] == "partial" and "投影" in result["errors"][0]
    assert result["fragments"][0]["pending"] == []


async def test_pdf_checkpoint_skips_rendered_pages_and_rejects_changed_sources(repo, monkeypatch):
    pytest.importorskip("PySide6.QtPdf")
    from tests.test_knowledge_files import _pdf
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
    from tests.knowledge_samples import samples
    from tests.test_materials_reviews import _body, _image, _prepare, _publish, _request, ORIGIN
    from vastarmorai_service_manager.materials_sync import adapters, reviews

    repo, _ = site
    _image(repo, "")
    path = "ServiceSupport/UserManual/index.md"
    url = ORIGIN + "/static/upload/manual.pdf"
    record = adapters.Record(path, ORIGIN + "/Manual/", "使用说明", "user_manual",
                             "# 使用说明", "user_manual:graphics_cards", ".manual",
                             facts={"applies_to": "graphics_cards"}, asset_urls=(url,), source_only=True)
    _prepare(repo, [record], samples()["manual.pdf"])
    revision, paths = official.official_store.pending(repo, "p1")
    assert path in paths and not _body(repo, path)
    record = official.official_store.read(repo, path, revision)
    draft = {"binding": record["binding"], "processor": "p1", "fragments": [], "overview": ""}

    async def generate(operation):
        if operation.func == knowledge_understand.synthesize:
            return "测试说明"
        return {**knowledge_understand.extract(operation.keywords["fragment"]), "summary": "测试"}

    copy = await official.interpret(repo, record, True, generate, draft, lambda: None)
    official.official_store.publish(repo, Publisher(repo), revision, {path: copy}, lambda: False)
    assert not _body(repo, path)
    fact = next(f for f in reviews.listing(repo)["items"] if f["path"] == path and "ECO" in f["text"])
    assert fact["method"] == "understanding" and fact["status"] == "pending"
    _publish(repo, _request(repo, "approve", fact["id"]))
    assert "BIRCH" in _body(repo, path)
    _publish(repo, _request(repo, "revoke", fact["id"]))
    assert not _body(repo, path)
