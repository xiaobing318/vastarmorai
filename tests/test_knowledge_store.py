"""Check pairing, normal publication, rebase and withdrawal across portable backups."""

from __future__ import annotations

from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import pytest

from tests.evidence_fixtures import reviewed
from tests.portable_materials import localize
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import backup, catalog, history, knowledge_store as store
from vastarmorai_service_manager.materials_sync import knowledge_retained, ownership, veto
from vastarmorai_service_manager.materials_sync.repository import Repository


_KEY = "Products/sample.md"
_DOC = """+++
title = "样例"
section = "Products"
source_url = "https://www.vastarmor.com.cn/vga/"
source_status = "body_verified"
verified_at = 2026-12-17
transcription_status = "not_required"
page_type = "product_detail"
+++

# 样例

- 产品编号：AH-TEST
"""
_ID = "1" * 32
_OTHER = "2" * 32
_PATH = f"Knowledge/{_ID}.md"


@pytest.fixture
def repo():
    with TemporaryDirectory() as folder:
        base = Path(folder)
        seed = base / "seed"
        (seed / _KEY).parent.mkdir(parents=True)
        (seed / _KEY).write_text(_DOC, encoding="utf-8")
        repository = Repository(base / "user/materials.sqlite3")
        repository.initialize(seed)
        yield repository


def _request(repo, *, identifier=_ID, dataset="第一组", data=b"original", fact="核准事实"):
    current = next((r for r in store.list_entries(repo) if r["id"] == identifier), {})
    return {"id": identifier, "dataset": dataset, "name": "https://www.vastarmor.com.cn/vga/",
            "data": data, "digest": sha256(data).hexdigest(), "related": {"../image.png": b"picture"},
            "expected": current.get("digest", ""), "baseRevision": repo.head().revision,
            "expectedStamp": current.get("stamp", ""), "model": "test", "state": "ready",
            "fragments": [{"location": "第一段", "text": "网页", "facts": [fact, "保留"], "approved": [fact],
                           "pending": ["建议"], "summary": "理解副本"}]}


class _Publisher:
    def __init__(self, repo, fail=False):
        self.repo = repo
        self.fail = fail

    def capture(self):
        return self.repo.head()

    def publish(self, targets, parent, version, cancelled, *, task, report, activation=nullcontext):
        assert targets.active == parent == self.repo.head().active
        assert version == self.repo.head().pending
        if not self.repo.snapshot(version).knowledge and activation is nullcontext:
            staged = [source["knowledge"] for source in self.repo.sources(version).values()
                      if source.get("sourceKind") == "manual"]
            assert staged and all(item["state"] in ("pending", "skipped") for item in staged)
        if self.fail:
            raise CancelledError
        with activation() as receipt:
            self.repo.activate(version, parent, task=task, report=report, max_versions=5, receipt=receipt)


def _publish(repo, *items, fail=False):
    items = [deepcopy(item) for item in items]
    for item in items:
        parts = item["fragments"]
        if parts and all("proofs" not in p and "candidates" not in p for p in parts):
            reviewed(item)
    return store.publish(repo, _Publisher(repo, fail), items, lambda: False)


def _withdraw(repo):
    return store.withdraw(repo, _Publisher(repo), _ID, repo.head().revision, lambda: False)


def test_manual_catalog_searches_titles_and_scopes_same_names_by_dataset(repo):
    name = "渲染组 A/速度_%+01.PNG"
    one = dict(_request(repo, dataset="Alpha 组"), name=name)
    two = dict(_request(repo, identifier=_OTHER, dataset="Beta 组", data=b"second"), name=name)
    _publish(repo, one, two)
    published = repo.head()
    for historical in (False, True):
        if historical:
            _withdraw(repo)
            third = _request(repo, identifier="3" * 32, dataset="另一组", data=b"third")
            _publish(repo, dict(third, name=name))
            assert repo.documents(q=name, origin="manual")["total"] == 3
        params = dict(origin="manual", version=published.active, revision=repo.head().revision)
        assert repo.documents(q=name.lower(), **params)["total"] == 2
        assert repo.documents(q="速度XX+01", **params)["total"] == 0
        assert repo.documents(q="核准事实", **params)["total"] == 2
        for hidden in ("manual", one["id"], two["digest"], "projection ="):
            assert repo.documents(q=hidden, **params)["total"] == 0
        assert repo.documents(q="source_status", origin="official")["total"] == 0
        assert repo.documents(q="AH-TEST", origin="official")["total"] == 1
        row, = repo.documents(q="速度_%+", source="bETA", **params)["items"]
        assert row["title"] == name and row["dataset"] == "Beta 组" and not row["sourceUrl"]
        assert not repo.documents(q=name, source="other", **params)["items"]
        assert not repo.documents(q=name, origin="official")["items"]
        assert repo.documents(q=".png", page_size=1, page=2, **params)["items"] == [row]
        assert repo.documents(q=name, status="restricted", **params)["total"] == int(historical)
        assert repo.documents(q=name, status="unverified", **params)["total"] == 0
        assert repo.documents(q=name, status="citable", **params)["total"] == 2 - int(historical)


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_catalog_body_uses_complete_delimiters(ending):
    raw = '+++\ntitle = "A+++B"\nsource_kind = "manual"\n+++\n\n内容+++记录'
    assert catalog._body(raw.replace("\n", ending)) == "内容+++记录"
    assert catalog._body("正文+++示例+++末尾") == "正文+++示例+++末尾"
    assert catalog._body("+++\ndigest = \"hidden\"\n+++") == ""


def test_manual_pair_does_not_enter_official_pipeline(repo):
    item = _request(repo)
    report = _publish(repo, item)
    assert report["published"] == 2 and "dataset" not in str(report)
    assert repo.snapshot().documents == {_KEY: _DOC}
    assert repo.snapshot().knowledge[_ID]["digest"] == item["digest"]
    assert repo.identities()[_PATH] == _ID
    old = history.Evidence(repo)
    assert list(old.sources) == list(old.identities) == [_KEY]
    assert old.originals == old.links == {}
    overview = repo.overview()
    assert overview["coverage"]["Knowledge"]["documents"] == 1
    assert repo.documents("Knowledge", "核准事实")["items"][0]["citable"]
    assert "理解副本" in store.entry(repo, _ID)["fragments"][0]["summary"]
    assert "理解副本" not in str(repo.snapshot().knowledge)
    detail = repo.document(_PATH)
    assert detail["source"]["sourceKind"] == "manual"
    assert detail["metadata"]["dataset"] == item["dataset"]
    assert len(detail["assets"]) == 2
    assert store.original(repo, _ID) == (item["data"], item["related"])
    summary, = store.list_entries(repo)
    assert summary["fragments"] == summary["pending"] == 1 and summary["stamp"]
    assert summary["state"] == "ready"
    assert store.entry(repo, _ID)["stamp"] == summary["stamp"]
    repo.initialize(Path("missing"))
    exported = repo.path.parent / "page"
    assert backup.export_asset(repo.path, item["digest"], exported).endswith(".html.bin")
    assert exported.read_bytes() == item["data"]


def test_unrelated_update_rebases_but_same_pair_or_cutover_requires_new_preview(repo):
    first = _request(repo)
    _publish(repo, first)
    replacement = _request(repo, data=b"new")
    _publish(repo, _request(repo, identifier=_OTHER, dataset="第二组"))
    _publish(repo, replacement)
    assert store.original(repo, _ID)[0] == b"new"
    assert store.original(repo, _OTHER)[0] == b"original"
    stale = _request(repo)
    _publish(repo, _request(repo, data=b"new", fact="不同事实"))
    with pytest.raises(catalog.StaleRevision):
        _publish(repo, stale)
    stale = _request(repo)
    repo.rollback()
    repo.rollback()
    with pytest.raises(catalog.StaleRevision):
        _publish(repo, stale)
    with pytest.raises(catalog.StaleRevision):
        store.original(repo, _ID, revision=first["baseRevision"])


def test_invalid_pair_or_cancel_never_replaces_old_content(repo):
    _publish(repo, _request(repo))
    item = _request(repo, data=b"new")
    before = repo.head()
    with pytest.raises(ValueError):
        _publish(repo, dict(item, data=b"wrong bytes"))
    with pytest.raises(ValueError):
        _publish(repo, _request(repo, identifier=_OTHER))
    with pytest.raises(ValueError):
        repo.stage(before.active, {_PATH: _DOC})
    with pytest.raises(ValueError):
        repo.stage(before.active, {_PATH: None})
    with pytest.raises(ValueError):
        repo.refresh(before.active, sources={}, assets={}, links={_KEY: [f"knowledge:{_ID}:0"]})
    with pytest.raises(ValueError):
        repo.stage(before.active, {}, links={_KEY: [f"knowledge:{_ID}:0"]})
    with pytest.raises(CancelledError):
        _publish(repo, item, fail=True)
    assert repo.head().pending is None and repo.head().revision == before.revision
    assert not repo.has_blob(item["digest"])
    assert store.original(repo, _ID)[0] == b"original"


@pytest.mark.parametrize("single", [False, True])
def test_withdrawal_applies_to_retained_versions_and_restored_backup(repo, single):
    item = _request(repo)
    _publish(repo, item)
    _publish(repo, _request(repo, data=b"new"), _request(repo, identifier=_OTHER, dataset="第二组"))
    old_export = repo.path.parent / "old"
    backup.export_database(repo.path, old_export, version=repo.head().active if single else None)
    stale = _request(repo)
    revision = _withdraw(repo)["revision"]
    assert revision != stale["baseRevision"] and repo.document(_PATH)["restricted"]
    assert set(repo.snapshot().knowledge) == {_OTHER}
    with pytest.raises(catalog.StaleRevision):
        _publish(repo, stale)
    with pytest.raises(ValueError):
        store.original(repo, _ID)
    assert store.original(repo, _ID, allow_restricted=True)[0] == b"new"
    repo.rollback(2)
    assert not repo.snapshot().knowledge
    assert repo.maintenance("lastRollback") == {"epoch": repo.head().epoch}
    backup.export_database(repo.path, repo.path.parent / "after", version=2)
    portable = Repository(repo.path.parent / "after")
    localize(portable.path)
    portable.initialize(Path("missing"))
    assert not portable.maintenance("lastRollback")
    assert not portable.snapshot().knowledge and store.entry(portable, _ID)["digest"] == item["digest"]
    assert not portable.has_blob(sha256(b"new").hexdigest())
    if single:
        # Only a sibling still has the old bytes. Its identical digest cannot
        # bind the withdrawal of the earlier original under this entry ID.
        incoming_repo = Repository(old_export)
        assert store.entry(incoming_repo, _ID)["digest"] == sha256(b"new").hexdigest()
        assert store.entry(incoming_repo, _OTHER)["digest"] == item["digest"]
        prior = repo.snapshot()
        marker = ownership.registration(repo.path)
        original, incoming = repo.path.read_bytes(), old_export.read_bytes()
        with pytest.raises(ValueError, match="安全限制无法对应"):
            localize(old_export, target=repo.path)
        assert repo.path.read_bytes() == original and old_export.read_bytes() == incoming
        assert ownership.registration(repo.path) == marker and ownership.registered(repo.path, marker)
        assert repo.snapshot() == prior and repo.head() == prior.head
        assert store.original(repo, _ID, allow_restricted=True)[0] == item["data"]
        return
    localize(old_export, target=repo.path)
    old_export.replace(repo.path)
    repo.initialize(Path("missing"))
    assert set(repo.snapshot().knowledge) == {_OTHER}
    assert store.entry(repo, _ID)["restriction"]
    _publish(repo, _request(repo))
    assert set(repo.snapshot().knowledge) == {_ID, _OTHER}


def test_fact_revocation_survives_discard_and_restore_without_blocking_siblings(repo):
    _publish(repo, _request(repo))
    earlier = repo.path.parent / "before"
    backup.export_database(repo.path, earlier)
    _publish(repo, _request(repo, identifier=_OTHER, dataset="第二组"))
    current = _request(repo)
    current["revoke"] = [{"location": "第一段", "fact": "核准事实"}]
    current["fragments"][0].update(facts=["保留"], approved=[], rejected=["核准事实"])
    with pytest.raises(CancelledError):
        _publish(repo, current, fail=True)
    assert repo.snapshot().knowledge[_OTHER]["fragments"][0]["facts"] == ["核准事实", "保留"]
    assert repo.snapshot().knowledge[_ID]["fragments"][0]["facts"] == ["保留"]
    repo.rollback()
    assert repo.snapshot().knowledge[_ID]["fragments"][0]["facts"] == ["保留"]
    localize(earlier, target=repo.path)
    earlier.replace(repo.path)
    repo.initialize(Path("missing"))
    entry = store.entry(repo, _ID)
    fragment, = entry["fragments"]
    assert fragment["facts"] == ["保留"] and fragment["approved"] == [] and "核准事实" not in str(fragment)
    with database.reader(repo.path) as db:
        assert store._claims(entry, "第一段", "核准事实") <= veto.index(db).manual[knowledge_retained._original(entry)]


def test_case_alias_race_repeated_rebuild_and_name_reuse(repo):
    # Two upload previews initially see an empty collection.
    initial = dict(_request(repo), name="目录/É.TXT")
    alias = dict(_request(repo, identifier=_OTHER), name="目录/e\u0301.txt")
    _publish(repo, initial)
    with pytest.raises(catalog.StaleRevision):
        _publish(repo, alias)
    separate = dict(_request(repo, identifier=_OTHER, dataset="第二组"), name=initial["name"])
    _publish(repo, separate)
    revoked = dict(_request(repo), name=initial["name"],
                   revoke=[{"location": "第一段", "fact": "核准事实"}])
    _publish(repo, revoked)
    regenerated = dict(_request(repo), name=initial["name"])
    _publish(repo, regenerated)
    first = store.entry(repo, _ID)["fragments"][0]
    assert first["facts"] == ["保留"] and first["rejected"] == ["核准事实"]
    assert store.entry(repo, _OTHER)["fragments"][0]["facts"] == ["核准事实", "保留"]
    replacement = dict(_request(repo, data=b"another revision"), name=initial["name"])
    _publish(repo, replacement)
    assert store.entry(repo, _ID)["fragments"][0]["facts"] == ["核准事实", "保留"]


def test_derived_summary_mutation_does_not_modify_shared_revision(repo):
    _publish(repo, _request(repo))
    row, = store.list_entries(repo)
    row["relatedDigests"].clear()
    row["restricted"] = True
    same, = store.list_entries(repo)
    assert same["relatedDigests"] and "restricted" not in same


def test_bulk_commits_keep_short_mcp_head_reads_available(repo):
    """Continuously read the same 180 ms probe as MCP during repeated bulk imports."""
    stop, ready = Event(), Event()

    def probe():
        versions = set()
        while not stop.is_set():
            versions.add(repo.head().active)
            ready.set()
            stop.wait(0.002)
        return versions

    with ThreadPoolExecutor(max_workers=2) as readers:
        futures = [readers.submit(probe) for _ in range(2)]
        try:
            assert ready.wait(5)
            for n in range(3):
                items = [dict(_request(repo, identifier=f"{i:032x}", data=bytes((n, i)) * 65536),
                              name=f"item-{i}.txt") for i in range(70)]
                _publish(repo, *items)
        finally:
            stop.set()
        for future in futures:
            assert len(future.result()) > 1
    assert len(repo.snapshot().knowledge) == 70


def test_rebuild_uses_real_sizes_and_reuses_active_originals(repo, monkeypatch):
    _publish(repo, _request(repo), dict(_request(repo, identifier=_OTHER), name="second.png"))
    revision = repo.head().revision
    # Each pair has an eight-byte page and a seven-byte image, even when the BLOBs deduplicate.
    ids = [_ID, _OTHER]
    assert store.batches(repo, ids, revision, max_bytes=29) == [[_ID], [_OTHER]]
    assert store.batches(repo, ids, revision, max_bytes=30) == [ids]
    assert store.batches(repo, ids, revision, max_count=1) == [[_ID], [_OTHER]]
    with pytest.raises(ValueError):
        store.batches(repo, ids, revision, max_bytes=14)
    saved = store.original(repo, _ID)
    item = _request(repo, fact="新理解")
    del item["data"], item["related"]
    item["relatedDigests"] = []
    monkeypatch.setattr(store.originals, "Blob", lambda *_: pytest.fail("重建不能重新载入原件"))
    _publish(repo, item)
    assert store.original(repo, _ID) == saved
    assert store.entry(repo, _ID)["fragments"][0]["facts"] == ["新理解", "保留"]
    with pytest.raises(catalog.StaleRevision):
        store.batches(repo, ids, revision)


def test_rebase_review_and_withdraw_only_for_unmodified_pairs(repo):
    _publish(repo, _request(repo))
    item = _request(repo)
    del item["data"], item["related"]
    item["revoke"] = [{"location": "第一段", "fact": "核准事实"}]
    item["fragments"][0].update(facts=["保留"], approved=[], rejected=["核准事实"])
    _publish(repo, _request(repo, identifier=_OTHER, dataset="第二组"))
    withdrawal = _request(repo, identifier=_OTHER, dataset="第二组")
    assert store.rebase(repo, item) == repo.head().revision
    _publish(repo, item)
    assert store.entry(repo, _ID)["fragments"][0]["facts"] == ["保留"]
    with pytest.raises(catalog.StaleRevision):
        store.rebase(repo, item)
    with pytest.raises(catalog.StaleRevision):
        store.rebase(repo, dict(withdrawal, digest="0" * 64))
    revision = store.rebase(repo, withdrawal)
    store.withdraw(repo, _Publisher(repo), _OTHER, revision, lambda: False)
    with pytest.raises(catalog.StaleRevision):
        store.rebase(repo, withdrawal)
    stale = _request(repo)
    repo.rollback()
    repo.rollback()
    with pytest.raises(catalog.StaleRevision):
        store.rebase(repo, stale)


def test_automatic_review_metadata_requires_a_matching_decision(repo):
    source = _request(repo)
    part = source["fragments"][0]
    part["automatic"] = ["建议"]
    with pytest.raises(ValueError, match="不匹配"):
        _publish(repo, source)
    part.update(automatic=["核准事实"], deferred={"保留": "待复核"})
    with pytest.raises(ValueError, match="不匹配"):
        _publish(repo, source)
    part.update(deferred={"建议": "待复核"})
    _publish(repo, source)
    current = _request(repo)
    current["revoke"] = [{"location": "第一段", "fact": value} for value in ("核准事实", "建议")]
    current["fragments"] = [part]
    _publish(repo, current)
    for inspect in (lambda: None, repo.rollback):
        inspect()
        stored, = store.entry(repo, _ID)["fragments"]
        assert not stored["approved"] and not stored["automatic"] and not stored["deferred"]
        assert set(stored["rejected"]) == {"核准事实", "建议"}


@pytest.mark.parametrize("state", ["pending", "skipped"])
def test_staged_original_is_downloadable_without_business_content(repo, state):
    item = dict(_request(repo), state=state, model="", overview="", fragments=[], hasVisual=True)
    _publish(repo, item)
    assert store.original(repo, _ID) == (item["data"], item["related"])
    staged = store.entry(repo, _ID)
    assert staged["fragments"] == [] and staged["state"] == state
    row, = repo.documents(origin="manual", status="unverified")["items"]
    assert row["analysisState"] == state and not row["restricted"] and not row["citable"]
    assert not repo.documents(origin="manual", status="restricted")["items"]
    assert not repo.documents(origin="manual", status="citable")["items"]
    assert not repo.snapshot().knowledge
    assert store.list_entries(repo)[0]["fragments"] == 0


@pytest.mark.parametrize("changes", [
    {"state": "ready"}, {"model": "model"}, {"overview": "summary"}, {"facts": ["not verified"]},
    {"skipped": "one"}, {"skipped": [""]}, {"state": "skipped", "model": "model"},
])
def test_empty_fragments_cannot_convey_evidence(repo, changes):
    item = dict(_request(repo), state="pending", model="", overview="", fragments=[], hasVisual=True)
    with pytest.raises(ValueError, match="不匹配"):
        _publish(repo, item | changes)
    assert not store.list_entries(repo)
