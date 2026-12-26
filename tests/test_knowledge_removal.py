"""Deletion and batch rollback exercise real staged editions and supervisor cutovers."""

from contextlib import nullcontext
from functools import partial
import logging
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from tests.test_knowledge_store import repo, _ID, _KEY, _OTHER, _PATH, _publish, _request, _withdraw
from vastarmorai_service_manager import state
from vastarmorai_service_manager.materials_sync import backup, catalog, knowledge_removal as removal
from vastarmorai_service_manager.materials_sync import knowledge_store as store, publisher, runtime
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.repository import Repository, RECEIPTS
from vastarmorai_service_manager.materials_sync.scheduler import Scheduler
from vastarmorai_service_manager.request_gate import Writes


@pytest.fixture
def service(repo, monkeypatch):
    path = repo.path.with_name("配置 文件.json")
    state.write_json(path, state.read_json(Path(__file__).resolve().parents[1] / "vastarmorai.json"))
    scheduler = Scheduler(repo, None, lambda: {}, logging.getLogger("removal"))
    scheduler._writes = Writes()
    scheduler.intake = Intake(repo)
    scheduler.set_available(True)
    manager = SimpleNamespace(
        config=SimpleNamespace(path=path), run_id="test", route_generation=1, stop_event=Event(),
        preparation=SimpleNamespace(writes=scheduler._writes), materials_sync=scheduler,
        store=SimpleNamespace(_locked=nullcontext),
    )
    monkeypatch.setattr(runtime, "_readers", lambda manager: ("reader",))
    scheduler.publisher = publisher.Publisher(repo, partial(runtime.publication_command, manager))
    monkeypatch.setattr(scheduler.publisher, "_wait", lambda *a, **kw: None)
    yield scheduler
    scheduler.stop()
    assert not scheduler._writes.materials_busy and not scheduler._writes.active


def _body(repo, *, dataset="第一组", uid=None):
    target = {"scope": "entry", "id": uid} if uid else {"scope": "dataset"}
    return {**target, "dataset": dataset, "revision": repo.head().revision}


def test_remove_entry_and_restore_version_keep_shared_originals_and_unrelated_documents(repo, service):
    first = _request(repo)
    others = [_request(repo, identifier=_OTHER, dataset="第一组 2"),
              dict(_request(repo, identifier="3" * 32), name="another.txt")]
    _publish(repo, first, *others)
    previous = repo.head().active
    body = _body(repo, uid=_ID)
    assert removal.remove(service, body, preview=True) == {**body, "count": 1}
    with pytest.raises(ValueError, match="撤下"):
        repo.stage(previous, {_PATH: None})
    assert removal.remove(service, body, preview=False) == {"ok": True, "count": 1, "revision": repo.head().revision}
    assert set(repo.snapshot().knowledge) == {item["id"] for item in others}
    assert _KEY in repo.snapshot().documents and _PATH not in repo.links()
    assert store.original(repo, _OTHER) == (first["data"], first["related"])
    assert _ID in repo.snapshot(previous).knowledge
    with pytest.raises(catalog.StaleRevision):
        removal.remove(service, body, preview=False)
    repo.rollback(previous)
    assert store.original(repo, _ID) == (first["data"], first["related"])


def test_remove_dataset_spans_upload_limit_and_includes_restricted_pairs(repo, service):
    item = _request(repo)
    _publish(repo, item, *(dict(item, id=f"{i:032x}", name=f"sample {i}.txt") for i in range(512)))
    _withdraw(repo)
    previous = repo.head().active
    body = _body(repo)
    assert removal.remove(service, body, preview=True)["count"] == 513
    assert removal.remove(service, body, preview=False)["count"] == 513
    assert not store.list_entries(repo)
    repo.rollback(previous)
    assert len(store.list_entries(repo)) == 513 and store.entry(repo, _ID)["restriction"]


def test_prune_unreferenced_manual_blob_but_keep_identical_official_attachment(repo, service):
    path = repo.path.with_name("配置 文件.json")
    config = state.read_json(path)
    config["materialsSync"]["maxVersions"] = 1
    state.write_json(path, config)
    item = _request(repo)
    shared = repo.put_blob(item["related"]["../image.png"])
    repo.refresh(1, sources={}, assets={"image": {"sha256": shared}}, links={_KEY: ["image"]})
    _publish(repo, item)
    removal.remove(service, _body(repo), preview=False)
    assert not repo.has_blob(item["digest"])
    assert repo.has_blob(shared) and repo.links() == {_KEY: ["image"]}


def test_invalid_scope_cannot_broaden_deletion(repo, service):
    _publish(repo, _request(repo), _request(repo, identifier=_OTHER, dataset="第二组"))
    head = repo.head()
    body = _body(repo)
    for invalid in (dict(body, dataset="第一"), dict(body, dataset=""), dict(body, scope="entry"),
                    dict(body, id=_ID), dict(body, scope="entry", id=_OTHER), dict(body, scope="official"),
                    dict(body, scope="entry", id=_KEY), dict(body, revision=""), dict(body, count=1)):
        for preview in (True, False):
            with pytest.raises(ValueError):
                removal.remove(service, invalid, preview=preview)
    assert repo.head() == head


@pytest.mark.parametrize("race", ["first", "last", "job"])
def test_reader_failure_or_new_conflicting_job_discards_candidate(repo, service, monkeypatch, race):
    _publish(repo, _request(repo))
    body = _body(repo)

    def wait(targets, head, cancelled, *, final):
        assert head.pending and head.revision == body["revision"]
        if final == (race != "first"):
            if race == "job":
                service.intake.enqueue([_ID], head.revision, "reprocess")
            else:
                raise RuntimeError("reader unavailable")

    monkeypatch.setattr(service.publisher, "_wait", wait)
    with pytest.raises(removal.Conflict if race == "job" else RuntimeError):
        removal.remove(service, body, preview=False)
    assert repo.head().pending is None and repo.head().revision == body["revision"]
    assert store.original(repo, _ID)[0] == b"original"
    if race == "job":
        with pytest.raises(removal.Conflict):
            removal.remove(service, body, preview=True)


def _before(repo):
    data, related = store.original(repo, _ID, allow_restricted=True)
    return {**store.entry(repo, _ID), "data": data, "related": related}


def _restore(service, before, expected):
    return removal.restore(service.repository, service.publisher, before, expected, lambda: False,
                           activation=partial(nullcontext, "a" * 32), intake=service.intake)


@pytest.mark.parametrize("restricted", [True, False])
def test_compensation_preserves_original_timestamp_and_safety_after_history_pruning(repo, service, restricted):
    _publish(repo, _request(repo))
    if restricted:
        _withdraw(repo)
    previous = _before(repo)
    path = repo.path.with_name("配置 文件.json")
    config = state.read_json(path)
    config["materialsSync"]["maxVersions"] = 1
    state.write_json(path, config)
    with service.knowledge_work(publish=True):
        store.publish(repo, service.publisher, [_request(repo, data=b"new"),
                      _request(repo, identifier=_OTHER, dataset="第二组", data=b"other")], lambda: False)
        assert len(repo.confirmed_versions()) == 1 and not repo.has_blob(previous["digest"])
        expected = {r["id"]: r["stamp"] for r in store.list_entries(repo)}
        _restore(service, {_ID: previous, _OTHER: None}, expected)
    assert len(repo.confirmed_versions()) == 1
    current, = store.list_entries(repo)
    assert current["id"] == _ID
    for key in ("stamp", "publishedAt", "restriction", "relatedDigests", "digest"):
        assert current[key] == previous[key]
    assert store.original(repo, _ID, allow_restricted=True) == (previous["data"], previous["related"])
    assert repo.knowledge_receipts() == {"a" * 32: repo.head().active}


@pytest.mark.parametrize("change", ["withdraw", "replace", "corrupt"])
def test_compensation_conflict_never_partially_removes_an_addition(repo, service, change):
    _publish(repo, _request(repo))
    previous = _before(repo)
    _publish(repo, _request(repo, data=b"new"), _request(repo, identifier=_OTHER, dataset="第二组"))
    expected = {r["id"]: r["stamp"] for r in store.list_entries(repo)}
    if change == "withdraw":
        _withdraw(repo)
    elif change == "replace":
        _publish(repo, _request(repo, data=b"new", fact="第三方修订"))
    else:
        previous["related"] = {"../image.png": b"wrong"}
    head = repo.head()
    with pytest.raises(ValueError if change == "corrupt" else removal.Conflict):
        _restore(service, {_OTHER: None, _ID: previous}, expected)
    assert repo.head() == head and not repo.knowledge_receipts()
    assert store.entry(repo, _OTHER)


def test_old_snapshot_cannot_restore_a_later_veto(repo, service):
    _publish(repo, _request(repo))
    previous = _before(repo)
    _publish(repo, _request(repo, data=b"different"))
    expected = {_ID: store.entry(repo, _ID)["stamp"]}
    store._record(repo, repo.head().revision, store._claims(previous, "第一段", "核准事实"))
    _restore(service, {_ID: previous}, expected)
    restored = store.entry(repo, _ID)
    assert restored["publishedAt"] == previous["publishedAt"]
    part, = restored["fragments"]
    assert "核准事实" in part["rejected"] and not part["approved"] and part["facts"] == ["保留"]
    repo.initialize(Path("missing"))
    assert store.entry(repo, _ID) == restored


def test_receipt_survives_pruning_and_damage_never_signals_success(repo):
    from vastarmorai_service_manager.materials_sync.schema import writer

    receipt = "b" * 32
    version = repo.stage(1, {})
    repo.activate(version, 1, receipt=receipt)
    latest = repo.stage(version, {})
    repo.activate(latest, version, max_versions=1)
    assert repo.confirmed_versions() == (latest,)
    repo.initialize(Path("missing"))
    assert repo.knowledge_receipts() == {receipt: version}
    with writer(repo.path) as db:
        db.execute("UPDATE maintenance SET content='{}' WHERE name=?", (RECEIPTS,))
    with pytest.raises(ValueError, match="摘要"):
        repo.knowledge_receipts()


def test_local_receipt_atomicity_recovery_and_portable_exports(repo):
    receipt = "f" * 32
    version = repo.stage(repo.head().active, {})
    with pytest.raises(RuntimeError, match="任务不存在"):
        repo.activate(version, 1, receipt=receipt, task="not-running")
    assert not repo.knowledge_receipts() and repo.head().active == 1
    repo.activate(version, 1, receipt=receipt)
    repo.initialize(Path("missing"))
    assert repo.knowledge_receipts() == {receipt: version}
    for selected in (None, version):
        output = repo.path.with_name(f"isolated-{selected}.sqlite3")
        backup.export_database(repo.path, output, version=selected)
        assert not Repository(output).maintenance(RECEIPTS)
        assert receipt.encode() not in output.read_bytes()
    duplicate = repo.stage(version, {})
    with pytest.raises(ValueError, match="回执"):
        repo.activate(duplicate, version, receipt=receipt)
    repo.discard(duplicate)
    repo.clear_receipts({receipt})
    repo.clear_receipts({receipt})
    repo.initialize(Path("missing"))
    assert not repo.knowledge_receipts()
