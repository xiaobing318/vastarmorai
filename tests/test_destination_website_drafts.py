"""Only verified, parked destination holds may cross a stopped website replacement."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from tests.test_import_materials import _files, profile
from tests.test_knowledge_files import _picture
from tests.test_materials_portable import _export
from tests.test_materials_reviews import BRAND, IMAGE, KEY, _body, _prepare
from tests.test_official_pending_safety import _CLAIM, _read, _site
from tests.test_official_understanding import Publisher
from tests.test_product_images import package
from tests.test_pruned_transfer_safety import _refuse, _replace
from vastarmorai_service_manager.materials_sync import (
    adapters, import_idle, official_store, official_understanding as worker, official_wait,
    portable, reviews_cache, veto,
)
from vastarmorai_service_manager.materials_sync.import_materials import import_materials, inspect_import
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.repository import Repository


_PRIVATE = "未完成的官网候选不得迁入"


def _checkpoint(repo, *, verdict="unknown", parked=True):
    record = official_store.read(repo, KEY, repo.head().revision, review=True)
    copy = repo.sources()[KEY]["understanding"]
    part = dict(deepcopy(copy["fragments"][0]), safety=verdict if parked else "allowed", summary=_PRIVATE)
    draft = dict(binding=record["binding"], _origin=record["origin"], _layout=3,
                 _layoutKey=worker._layout_key(record), _round="", _gaps={}, _holds=[],
                 processor="reader-B", executionProcessor="reader-B",
                 _stamp=record["stamp"], _ready={"1": [part]}, fragments=[], overview=_PRIVATE)
    assert worker._valid_draft(draft, record)
    raw = worker._checkpoint(draft)
    if parked:
        raw = worker._park(raw, (record["origin"], record["binding"]))
        assert raw and _PRIVATE not in raw and worker._restore(raw)["_holds"][0]["safety"] == verdict
    return raw


def _save(repo, raw):
    queue = Intake(repo)
    with queue._db() as db:
        db.execute("CREATE TABLE IF NOT EXISTS official_drafts(path TEXT PRIMARY KEY,data TEXT) STRICT")
        db.execute("INSERT OR REPLACE INTO official_drafts VALUES(?,?)", (KEY, raw))
    return queue


@pytest.mark.parametrize("single", [False, True])
def test_stopped_replacement_keeps_a_parked_website_hold_without_copying_its_checkpoint(profile, tmp_path, single):
    config, repo, _, seed = profile
    repo.initialize(seed)
    _site(repo)
    _read(repo, "reader-A")
    assert _CLAIM in _body(repo) and not repo.maintenance(veto.RECORD)
    raw = _checkpoint(repo)
    queue = _save(repo, raw)
    assert not import_idle.busy(repo.path, repo.head().uuid)
    path = _export(repo, tmp_path / "stage", repo.head().active if single else None)
    assert raw.encode() not in path.read_bytes()
    result = import_materials(inspect_import(config, path), replace=True)
    assert result.backup and (result.backup / queue.path.name).is_file()
    assert not Intake(repo).path.exists()
    repo.initialize(seed)
    assert _CLAIM not in _body(repo)
    assert repo.sources()[KEY]["understanding"]["fragments"][0]["safety"] == "unknown"
    _read(repo, "reader-B")
    assert _CLAIM not in _body(repo)


@pytest.mark.parametrize("route", ["install", "staged"])
def test_unfinished_private_website_work_blocks_install_and_localization(profile, tmp_path, route):
    config, repo, _, seed = profile
    repo.initialize(seed)
    _site(repo)
    _save(repo, _checkpoint(repo, parked=False))
    path = _export(repo, tmp_path / "stage")
    assert _PRIVATE.encode() not in path.read_bytes()
    before, original = _files(repo.path.parent), path.read_bytes()
    with pytest.raises((ValueError, RuntimeError), match="未完成|处理|无法对应"):
        if route == "install":
            import_materials(inspect_import(config, path), replace=True)
        else:
            portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    assert _files(repo.path.parent) == before and path.read_bytes() == original


@pytest.mark.parametrize("case", ["working", "receipt", "paused", "stale_failure"])
def test_running_import_waits_for_the_website_worker_before_requesting_stop(profile, monkeypatch, case):
    config, repo, _, seed = profile
    repo.initialize(seed)
    _site(repo)
    revision = repo.head().revision
    trial = dict(official_wait._trial(official_store.read(repo, KEY, revision)["origin"]),
                 state="waiting", attempts=3, location="图片 总览")
    if case == "receipt":
        queue = Intake(repo)
        with queue._db() as db:
            official_wait._create(db)
            official_wait._write(db, trial)
    else:
        draft = _checkpoint(repo, parked=False)
        queue = _save(repo, draft)
        if case in ("paused", "stale_failure"):
            stamp = reviews_cache.key("reader-B", trial["binding"], "", [], [])
            with queue._db() as db:
                db.execute("CREATE TABLE official_failures(path TEXT PRIMARY KEY,stamp TEXT,attempts INTEGER) STRICT")
                db.execute("INSERT INTO official_failures VALUES(?,?,3)", (KEY, stamp if case == "paused" else "old"))
    calls = []

    def advance(_):
        assert not calls and case != "paused"
        calls.append("wait")
        if case == "receipt":
            official_store.publish(repo, Publisher(repo), revision, {}, lambda: False,
                                   dispositions={KEY: official_wait.outcome(trial)})
        else:
            _read(repo, "reader-B")
            official_wait.settle(queue, [], published=[
                (KEY, trial["binding"], "reader-B", worker._restore(draft)["_stamp"])])

    plan = SimpleNamespace(config=config, run_id="a" * 32, target=repo.path, target_uuid=queue.uid)
    monkeypatch.setattr(import_idle, "running", lambda _: {"runId": plan.run_id})
    monkeypatch.setattr(import_idle, "time", SimpleNamespace(sleep=advance))
    monkeypatch.setattr(import_idle, "_request_stop", lambda *_: calls.append("stop"))
    if case == "paused":
        with pytest.raises(RuntimeError, match="处理"):
            import_idle.wait(plan, lambda _: None, lambda: None)
        assert not calls
    else:
        import_idle.wait(plan, lambda _: None, lambda: None)
        assert calls == ["wait", "stop"]
        assert not import_idle.busy(repo.path, queue.uid)


def test_rollback_requires_backfill_before_the_worker_can_resume_a_dormant_checkpoint(profile):
    _, repo, _, seed = profile
    repo.initialize(seed)
    _site(repo)
    queue = _save(repo, _checkpoint(repo, parked=False))
    repo.rollback(repo.head().previous)
    assert not worker._enabled(repo, queue)
    with pytest.raises(RuntimeError, match="处理"):
        import_idle.busy(repo.path, queue.uid)
    worker.enable(SimpleNamespace(intake=queue), repo.head().epoch)
    assert worker._enabled(repo, queue)
    assert import_idle.busy(repo.path, queue.uid)


@pytest.mark.parametrize("field", ["checksum", "binding", "_origin", "_layoutKey", "_round",
                                   "name", "location", "sha256", "url"])
def test_unverifiable_parked_checkpoint_stops_replacement_and_keeps_both_files(profile, tmp_path, field):
    _, repo, _, seed = profile
    repo.initialize(seed)
    _site(repo)
    path = _export(repo, tmp_path / "stage")
    raw = _checkpoint(repo)
    value = worker._restore(raw)
    if field == "checksum":
        raw = raw.replace("unknown", "blocked")
    else:
        target = value if field in value else value["_holds"][0]
        target[field] = "a" * 64
        raw = worker._checkpoint(value)
    queue = _save(repo, raw)
    before = queue.path.read_bytes()
    _refuse(repo, path)
    assert queue.path.read_bytes() == before


def test_a_parked_member_cannot_be_released_by_rollback_or_applied_to_a_sibling(profile, tmp_path):
    _, repo, _, seed = profile
    repo.initialize(seed)
    url = IMAGE.replace(".png", ".zip")
    first, second = "a/image.png", "b/image.png"
    data = package((first, _picture()), (second, _picture()))
    _site(repo, name=first, data=data, url=url)
    unprocessed = repo.head().previous
    _read(repo, "reader-A", name=first, url=url)
    raw = _checkpoint(repo, verdict="blocked")
    _read(repo, "reader-B", name=second, url=url)
    _save(repo, raw)
    moved = _replace(repo, _export(repo, tmp_path / "stage"))
    assert _CLAIM in _body(moved)
    moved.rollback(unprocessed)
    _read(moved, "reader-C", name=first, url=url)
    assert _CLAIM not in _body(moved)
    assert moved.sources()[KEY]["understanding"]["fragments"][0]["safety"] == "blocked"


def test_a_private_hold_does_not_export_or_attach_to_a_different_article_with_the_same_image(profile, tmp_path):
    _, repo, _, seed = profile
    repo.initialize(seed)
    _site(repo)
    first = repo.head().previous
    _read(repo, "reader-A")
    _save(repo, _checkpoint(repo))
    path = _export(repo, tmp_path / "new-machine")
    portable.prepare_import(path, None, sha256=portable.inspect_file(path).sha256)
    empty = Repository(path)
    empty.initialize(seed)
    assert _CLAIM in _body(empty) and not empty.maintenance(veto.RECORD)
    other = Repository(tmp_path / "other-site" / "materials.sqlite3")
    other.initialize(seed)
    record = adapters.Record(KEY, BRAND, "品牌愿景", "brand_vision", "# 品牌愿景\n\n不同正文。",
                             "official:brand_vision", ".brand", facts={"description_images": [IMAGE]},
                             asset_urls=(IMAGE,))
    _prepare(other, [record], _picture())
    _refuse(repo, _export(other, tmp_path / "different"))
    restored = _replace(repo, _export(repo, tmp_path / "unprocessed", first))
    _read(restored, "reader-C")
    assert _CLAIM not in _body(restored) and "实际工作环境记录" in _body(restored)


@pytest.mark.parametrize("state", ["unsettled", "retry", "published", "historical"])
def test_only_unfinished_rounds_and_unsettled_dispositions_stop_replacement(profile, tmp_path, state):
    _, repo, _, seed = profile
    repo.initialize(seed)
    _site(repo)
    revision = repo.head().revision
    origin = official_store.read(repo, KEY, revision)["origin"]
    trial = dict(official_wait._trial(origin), state="waiting", attempts=3, location="图片 总览")
    if state in ("published", "retry"):
        official_store.publish(repo, Publisher(repo), revision, {}, lambda: False,
                               dispositions={KEY: official_wait.outcome(trial)})
        if state == "retry":
            trial = official_wait._trial(origin, reviews_cache.key(trial["id"], 0))
    elif state == "historical":
        trial = dict(official_wait._trial("1" * 64), attempts=1)
    intake = Intake(repo)
    with intake._db() as db:
        official_wait._create(db)
        official_wait._write(db, trial)
        db.execute("CREATE TABLE official_failures(path TEXT PRIMARY KEY,stamp TEXT,attempts INTEGER) STRICT")
        db.execute("INSERT INTO official_failures VALUES(?,?,3)", (KEY, "old"))
    path = _export(repo, tmp_path / "stage")
    if state in ("unsettled", "retry"):
        assert import_idle.busy(repo.path, intake.uid)
        with pytest.raises(ValueError, match="未完成"):
            portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    else:
        assert not import_idle.busy(repo.path, intake.uid)
        _replace(repo, path)


@pytest.mark.parametrize("case", ["counter", "body-counter", "attachment", "wrong-position", "unknown-body"])
def test_gap_counters_never_stand_in_for_an_exact_website_position(profile, tmp_path, case):
    _, repo, _, seed = profile
    repo.initialize(seed)
    _site(repo)
    _read(repo, "reader-A")
    record = official_store.read(repo, KEY, repo.head().revision, review=True)
    parts = list(worker._parts(repo, record, [], {}))
    body = case in ("body-counter", "unknown-body")
    position, source, view = next(row for row in parts if (row[1]["name"] == "正文.md") == body)
    if case == "wrong-position":
        position += 1
    gap = dict(source, location=view["location"], position=position, reason="missing", attempts=1, attempt=1)
    if not case.endswith("counter"):
        gap["safety"] = "unknown"
    draft = worker._restore(_checkpoint(repo))
    draft.update(_holds=[], _gaps={str(position): gap})
    raw = worker._park(worker._checkpoint(draft), (record["origin"], record["binding"]))
    assert raw
    _save(repo, raw)
    path = _export(repo, tmp_path / "stage")
    if case in ("wrong-position", "unknown-body"):
        _refuse(repo, path)
    else:
        moved = _replace(repo, path)
        assert "实际工作环境记录" in _body(moved)
        assert (_CLAIM in _body(moved)) == case.endswith("counter")
        assert bool(moved.maintenance(veto.RECORD)) == (case == "attachment")
