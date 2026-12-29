"""Official copies follow their own page, attachments, scope and serving revision."""

from concurrent.futures import CancelledError
from hashlib import sha256
from pathlib import Path

import pytest

from tests.portable_materials import localize
from tests.test_knowledge_store import _DOC, _KEY, _PATH, _publish, _request, repo
from tests.test_knowledge_worker import service
from vastarmorai_mcp_materials import official_copies
from vastarmorai_service_manager.materials_sync import backup, catalog, official_store, originals
from vastarmorai_service_manager.materials_sync.repository import Repository


_URL = "https://www.vastarmor.com.cn/vga/"
_IMAGE = _URL + "chart.png"
_PRODUCT = "Products/new.md"


class _Publisher:
    def __init__(self, repo):
        self.repo = repo

    def capture(self):
        return self.repo.head()

    def publish(self, targets, parent, version, cancelled, *, task, report):
        assert not cancelled()
        assert self.repo.head().revision == targets.revision
        assert self.repo.head().pending == version
        assert self.repo.snapshot(version).official
        self.repo.activate(version, parent, max_versions=5, task=task, report=report)


def _read(repo, key=_KEY):
    return official_store.read(repo, key, repo.head().revision)


def _assert_copy(repo, expected):
    assert repo.sources()[_KEY]["understanding"] == expected
    visible = repo.snapshot().official
    assert set(visible) == {_KEY}
    public = visible[_KEY]
    assert public["binding"] == expected["binding"] and public["processor"] == expected["processor"]
    assert "overview" not in public
    for part, raw in zip(public["fragments"], expected["fragments"], strict=True):
        assert all(part[key] == raw[key] for key in ("url", "name", "sha256", "location"))
        assert not {"summary", "text", "deferred", "witnesses", "proofs"} & part.keys()


def _copy(repo, *, state="ready", processor="P1"):
    record = _read(repo)
    return {"binding": record["binding"], "state": state, "processor": processor,
            "overview": "仅用于检索", "fragments": [
                {"url": record["url"], "name": "正文.md", "location": "第一段",
                 "sha256": sha256(record["body"].encode()).hexdigest(), "summary": "理解正文", "visual": False}
            ]}


def _install(repo, copy, cancelled=lambda: False):
    return official_store.publish(repo, _Publisher(repo), repo.head().revision, {_KEY: copy}, cancelled)


def _asset(repo, data):
    return {"sha256": originals.put_blob(repo.path, data), "mime": "image/png", "size": len(data)}


def _edit(repo, changes, **kwargs):
    parent = repo.head().active
    repo.activate(repo.stage(parent, changes, **kwargs), parent, max_versions=5)


def test_copy_is_derived_evidence_without_editing_or_recursively_reading_original(repo, tmp_path):
    _publish(repo, _request(repo))
    private = repo.snapshot().knowledge
    before = _read(repo)
    assert not before["archived"] and not before["previousBody"]
    assert official_store.pending(repo, "P1") == (repo.head().revision, [_KEY])
    copy = _copy(repo)
    _install(repo, copy)
    _assert_copy(repo, copy)
    assert repo.snapshot().knowledge == private
    assert repo.snapshot().documents == {_KEY: _DOC}
    assert _read(repo) == before
    assert official_store.pending(repo, "P1")[1] == []
    assert official_store.pending(repo, "P1", retry=True)[1] == []
    assert official_store.pending(repo, "P2")[1] == [_KEY]
    with pytest.raises(catalog.StaleRevision):
        _read(repo, _PATH)
    dest = Repository(tmp_path / "export.sqlite3")
    backup.export_database(repo.path, dest.path)
    localize(dest.path)
    dest.initialize(Path("missing"))
    assert dest.snapshot().official == repo.snapshot().official
    assert dest.sources()[_KEY]["understanding"]["overview"] == ""
    assert all(value.encode() not in dest.path.read_bytes() for value in ("仅用于检索", "理解正文"))
    assert dest.snapshot().knowledge == private
    dest.rollback()
    assert not dest.snapshot().official
    assert dest.snapshot().documents == {_KEY: _DOC}


@pytest.mark.parametrize("state", ["missing", "partial"])
def test_implicit_loop_skip_and_explicit_retry(repo, state):
    _install(repo, _copy(repo, state=state))
    assert not official_store.pending(repo, "P1")[1]
    assert official_store.pending(repo, "P1", retry=True)[1] == [_KEY]


def test_reverification_review_and_clock_are_not_new_primary_evidence(repo):
    source = {"identityKey": "product_detail:sample", "checkedAt": "2026-01-01", "fingerprint": "A"}
    repo.refresh(1, sources={_KEY: source}, assets={})
    captured = _read(repo)
    original = _copy(repo)
    _install(repo, original)
    dated = _DOC.replace("2026-12-17", "2026-12-20")
    _edit(repo, {_KEY: dated}, sources={_KEY: {**source, "checkedAt": "2026-12-20"}})
    _assert_copy(repo, original)
    assert _read(repo)["previousBody"] == ""
    reviewed = dated.rstrip() + "\n\n## 官网原件核验摘录\n\n- 核准后的文本"
    assert official_copies.page(reviewed)[1] == captured["body"]
    assert official_copies.binding(_KEY, reviewed, dict(source, reviewedFacts=["x"]), {}) == captured["binding"]
    for field in ("identityKey", "htmlSha256", "fingerprint", "officialText"):
        changed = {**source, field: "B"}
        assert official_copies.binding(_KEY, dated, changed, {}) != original["binding"]
    new = dated.replace("AH-TEST", "AH-TEST-2")
    _edit(repo, {_KEY: new}, sources={_KEY: source})
    assert not repo.snapshot().official and "understanding" not in repo.sources()[_KEY]
    assert _read(repo)["previousBody"] == captured["body"]
    _edit(repo, {_KEY: new + "另一个来源"}, sources={_KEY: dict(source, identityKey="product_detail:other")})
    assert not _read(repo)["previousBody"]


def test_usable_link_order_verification_and_shared_asset_update(repo):
    plain = _copy(repo)
    _install(repo, plain)
    rev = repo.head().revision
    images = [_IMAGE, _URL + "a.png", _URL + "logo.png"]
    assets = {url: _asset(repo, url.encode()) for url in images}
    repo.refresh(repo.head().active, sources={_KEY: {"pageAssets": [images[2]]}},
                 assets=assets, links={_KEY: images})
    assert repo.head().revision != rev and not repo.snapshot().official
    record = _read(repo)
    assert list(record["links"]) == images[:2]
    original = _copy(repo)
    original["fragments"].append(
        {"url": _IMAGE, "location": "图表", "visual": True, "name": "chart.png", "sha256": assets[_IMAGE]["sha256"]}
    )
    for edits in ({"sha256": "a" * 64}, {"name": ""}, {"location": ""}, {"url": images[2]}):
        invalid = {**original, "fragments": [{**original["fragments"][1], **edits}]}
        with pytest.raises(catalog.StaleRevision):
            _install(repo, invalid)
    _install(repo, original)
    _edit(repo, {}, assets={images[2]: _asset(repo, b"other logo")})
    _assert_copy(repo, original)
    _edit(repo, {}, assets={_IMAGE: _asset(repo, b"new bytes")})
    assert not repo.snapshot().official and "understanding" not in repo.sources()[_KEY]
    assert official_store.pending(repo, "P1")[1] == [_KEY]


def test_priority_no_external_documents_and_no_restricted_pairs(repo):
    _edit(repo, {_PRODUCT: _DOC.replace("/vga/", "/other/").replace("AH-TEST", "AH-2"),
                 "Products/external.md": _DOC.replace("www.vastarmor.com.cn", "example.org")},
          assets={_IMAGE: _asset(repo, b"image")}, links={_PRODUCT: [_IMAGE]})
    assert official_store.pending(repo, "P1")[1] == [_PRODUCT, _KEY]
    _install(repo, _copy(repo))
    repo.restrict({_KEY: "已下线"})
    assert not repo.snapshot().official
    assert official_store.pending(repo, "P1")[1] == [_PRODUCT]
    with pytest.raises(catalog.StaleRevision):
        _read(repo)
    with pytest.raises(catalog.StaleRevision):
        _read(repo, "Products/external.md")


def test_late_cancel_stale_revision_and_mismatched_body_preserve_current(repo):
    revision = repo.head().revision
    original = _copy(repo)
    with pytest.raises(CancelledError):
        _install(repo, original, lambda: repo.head().pending is not None)
    assert not repo.head().pending and repo.head().revision == revision
    _edit(repo, {_KEY: _DOC.replace("AH-TEST", "new-vga")})
    with pytest.raises(catalog.StaleRevision):
        official_store.publish(repo, _Publisher(repo), revision, {_KEY: original}, lambda: False)
    with pytest.raises(catalog.StaleRevision):
        _install(repo, original)
    with pytest.raises(catalog.StaleRevision):
        _install(repo, {**original, "binding": _read(repo)["binding"]})
    assert not repo.head().pending and not repo.snapshot().official


def test_comparisons_skip_unrelated_editions_and_survive_batch_retention(repo):
    from vastarmorai_service_manager.materials_sync import official_understanding as official

    source = {"identityKey": "product_detail:sample", "fingerprint": "old"}
    _edit(repo, {_KEY: _DOC}, sources={_KEY: source})
    before = _read(repo)
    _edit(repo, {_KEY: _DOC.replace("AH-TEST", "NEW")}, sources={_KEY: {**source, "fingerprint": "new"}})
    comparisons = official_store.comparisons(repo, repo.head().revision, [_KEY], {})
    assert comparisons[_KEY]["excerpt"] == before["body"]
    for sequence in range(3):
        parent = repo.head().active
        repo.activate(repo.stage(parent, {}), parent, max_versions=3)
        if not sequence:
            assert _read(repo)["previousBody"] == before["body"]
        comparisons = official_store.comparisons(repo, repo.head().revision, [_KEY], comparisons)
        assert comparisons[_KEY]["excerpt"] == before["body"]
    assert comparisons[_KEY]["version"] not in repo.confirmed_versions()
    assert official._valid_comparison(comparisons[_KEY])
    for missing in ("origin", "previousOrigin", "previousBinding", "previousPath", "url"):
        partial = dict(comparisons[_KEY])
        partial.pop(missing)
        assert not official._valid_comparison(partial)
    assert not _read(repo)["previousBody"]
    _install(repo, _copy(repo))
    assert not official_store.comparisons(repo, repo.head().revision, [_KEY], comparisons)
    repo.rollback()
    assert not official_store.comparisons(repo, repo.head().revision, [_KEY], comparisons)


def test_comparisons_stop_on_withdrawn_or_reassigned_original(repo):
    source = {"identityKey": "product_detail:sample"}
    _edit(repo, {_KEY: _DOC}, sources={_KEY: source})
    _edit(repo, {_KEY: _DOC.replace("AH-TEST", "NEW")}, sources={_KEY: source})
    saved = official_store.comparisons(repo, repo.head().revision, [_KEY], {})
    repo.restrict({_KEY: "旧文已撤下"}, version=saved[_KEY]["version"])
    assert not official_store.comparisons(repo, repo.head().revision, [_KEY], saved)
    assert not _read(repo)["previousBody"]
    _edit(repo, {_KEY: _DOC}, sources={_KEY: {"identityKey": "product_detail:replacement"}})
    assert not official_store.comparisons(repo, repo.head().revision, [_KEY], saved)


def test_a_pruned_comparison_requires_the_same_ordered_attachments(repo):
    source = {_KEY: {"identityKey": "product_detail:sample"}}
    links = [_IMAGE, _URL + "a.png"]
    _edit(repo, {_KEY: _DOC}, sources=source)
    _edit(repo, {_KEY: _DOC.replace("AH-TEST", "NEW")}, sources=source,
          links={_KEY: links}, assets={url: _asset(repo, url.encode()) for url in links})
    before = _read(repo)
    saved = official_store.comparisons(repo, repo.head().revision, [_KEY], {})
    assert "AH-TEST" in saved[_KEY]["excerpt"]
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}, links={_KEY: links[::-1]}), parent, max_versions=1)
    after = _read(repo)
    assert after["binding"] == before["binding"] and after["origin"] != before["origin"]
    assert not official_store.comparisons(repo, repo.head().revision, [_KEY], saved)


def test_unverified_manual_can_only_receive_private_copies_of_its_own_attachments(repo):
    from tests.test_materials_reviews import _prepare
    from vastarmorai_service_manager.materials_sync import adapters

    key = "ServiceSupport/UserManual/index.md"
    url = _URL + "manual.pdf"
    record = adapters.Record(key, _URL + "docs", "使用说明", "user_manual", "# 使用说明",
                             "user_manual:graphics_cards", ".manual", facts={"manual_images": [],
                             "applies_to": "graphics_cards"}, asset_urls=(url,), source_only=True)
    _prepare(repo, [record], b"PDF")
    assert key in official_store.pending(repo, "P1")[1]
    active = _read(repo, key)
    assert not active["body"] and not active["previousBody"] and list(active["links"]) == [url]
    copy = {"binding": active["binding"], "state": "ready", "processor": "P1", "overview": "未核对",
            "fragments": [{"url": url, "sha256": active["links"][url], "name": "manual.pdf",
                           "location": "第一页", "visual": True, "pending": ["必须复核"]}]}

    class PrivatePublisher(_Publisher):
        def publish(self, targets, parent, version, cancelled, *, task, report):
            assert key not in self.repo.snapshot(version).official
            self.repo.activate(version, parent)

    official_store.publish(repo, PrivatePublisher(repo), repo.head().revision, {key: copy}, lambda: False)
    expected = {**copy["fragments"][0], "deferred": {"必须复核": "尚无与本条原件对应的独立复核确认证明"}}
    assert repo.sources()[key]["understanding"] == {**copy, "fragments": [expected]}
    assert key not in repo.snapshot().official
    assert key not in official_store.pending(repo, "P1")[1]
    assert "必须复核" not in repo.snapshot().documents[key]
    repo.restrict({key: "官网原件撤下"})
    with pytest.raises(catalog.StaleRevision):
        _read(repo, key)
    assert key not in official_store.pending(repo, "P2")[1]


async def test_automatic_comparisons_survive_worker_restart_without_copying_old_text_to_source(repo, service, monkeypatch):
    from vastarmorai_service_manager.materials_sync import official_understanding as official

    runner, probe = service

    class ThreeEditions(_Publisher):
        def publish(self, targets, parent, version, cancelled, *, task, report):
            self.repo.activate(version, parent, max_versions=3)

    sources, old = {}, {}
    for number in range(4):
        path = f"Products/{number}.md"
        sources[path] = {"identityKey": f"product_detail:{number}"}
        old[path] = _DOC.replace("vga/", f"vga{number}/").replace("AH-TEST", f"OLD-{number}")
    _edit(repo, old, sources=sources)
    original_version = repo.head().active
    _edit(repo, {p: body.replace("OLD-", "NEW-") for p, body in old.items()}, sources=sources)

    async def difference(client, slot, *, prompt):
        assert "OLD-" in prompt and "NEW-" in prompt
        return "产品编号变化"

    runner.scheduler.publisher = ThreeEditions(repo)
    monkeypatch.setattr(official.vision_model, "deep_complete", difference)
    monkeypatch.setattr(official, "_BATCH", 1)
    official.request(runner.scheduler, repo.head().revision)
    for _ in range(12):
        # Simulate a restart between finishing the draft and publishing each batch.
        if not await official.OfficialWorker(runner.vision).step(probe):
            break
        publication = official.OfficialWorker(runner.vision)
        assert await publication.step(probe)
        assert await publication.step(probe)
    assert original_version not in repo.confirmed_versions()
    for path in old:
        copy = repo.sources()[path]["understanding"]
        assert "difference" not in repo.snapshot().official[path]
        assert copy["difference"] == "产品编号变化"
        assert copy["comparison"]["version"] == original_version
        assert "OLD-" not in str(copy)
    with runner.queue._db() as db:
        assert not db.execute("SELECT path FROM official_differences").fetchall()


async def test_changed_text_after_first_4000_characters_uses_same_window_in_both_editions(repo, monkeypatch):
    from vastarmorai_service_manager.materials_sync import official_understanding as official

    source = {"identityKey": "product_detail:sample"}
    old = _DOC + "相同段落" * 1500 + "旧配置" + "其他条款" * 1100
    new = old.replace("旧配置", "新配置")
    _edit(repo, {_KEY: old}, sources={_KEY: source})
    _edit(repo, {_KEY: new}, sources={_KEY: source})
    record = _read(repo)
    assert record["comparisonOffset"] > 4000
    assert len(record["previousBody"]) == 4000
    saved = official_store.comparisons(repo, repo.head().revision, [_KEY], {})
    assert saved[_KEY]["offset"] == record["comparisonOffset"]
    monkeypatch.setattr(official, "_parts", lambda *_: (_ for _ in ()))

    async def generate(operation):
        prompt = operation.keywords["prompt"]
        assert "旧配置" in prompt and "新配置" in prompt
        assert str(record["comparisonOffset"]) in prompt
        return "配置有变化"

    # The main part has already been checkpointed. Only the comparison remains.
    draft = {"overview": "说明", "fragments": [{"summary": "已理解"}]}
    result = await official.interpret(repo, record, True, generate, draft, lambda: None)
    assert result["difference"] == "配置有变化"
