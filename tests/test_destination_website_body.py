"""A published website article hold must be proved by its article, never an attachment."""

from concurrent.futures import CancelledError
from hashlib import sha256

import pytest

from tests.test_import_materials import profile
from tests.test_knowledge_worker import service
from tests.test_materials_portable import _export
from tests.test_materials_repository import DOC, KEY
from tests.test_official_understanding import Publisher, worker
from tests.test_official_wait import drain
from tests.test_pruned_transfer_safety import _refuse, _replace
from vastarmorai_mcp_materials import official_copies
from vastarmorai_service_manager.materials_sync import (
    import_idle, official_history, official_store, official_understanding as official, official_wait,
    portable, publisher, review_safety, veto, website_drafts,
)
from vastarmorai_service_manager.materials_sync.import_materials import import_materials, inspect_import
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.materials_sync.summary_policy import MissingSummary


@pytest.fixture
def repo(profile):
    _, target, _, seed = profile
    target.initialize(seed)
    return target


async def _hold(repo, worker, monkeypatch):
    engine, probe = worker
    calls = []

    async def blocked(probe, operation, cancelled):
        if operation.purpose == "validity":
            return "valid"
        part = operation.keywords["fragment"]
        calls.append(part["location"])
        raise MissingSummary(part["location"], blocked=True)

    with monkeypatch.context() as patch:
        patch.setattr(engine.vision, "generate", blocked)
        official.request(engine.scheduler, repo.head().revision)
        await drain(engine, probe)
    marker = repo.sources()[KEY]["summaryDisposition"]
    assert marker["state"] == "waiting" and marker["attempts"] == 3
    assert len(calls) == 3 * len(marker["_holds"])
    with engine.queue._db() as db:
        saved = official._restore(website_drafts.read(db).parked[KEY])
    assert saved["_holds"] == marker["_holds"] and saved["_gaps"]["0"]["safety"] == "blocked"
    assert saved["_holds"][0]["name"] == "正文.md"
    assert not import_idle.busy(repo.path, engine.queue.uid)
    return saved


async def _completed(repo, worker, monkeypatch, verdict, *, skip=False):
    engine, probe = worker
    original = official.understand.understand

    async def answer(client, slot, fragment, context):
        if skip and fragment["location"].endswith("第 1 段"):
            raise MissingSummary(fragment["location"], blocked=True)
        result = await original(client, slot, fragment, context)
        return dict(result, safety="allowed" if skip else verdict)

    first = repo.head().active
    with monkeypatch.context() as patch:
        patch.setattr(official.understand, "understand", answer)
        official.request(engine.scheduler, repo.head().revision)
        await drain(engine, probe)
    source = repo.sources()[KEY]
    assert "summaryDisposition" not in source
    copy = source["understanding"]
    assert copy["state"] == "ready" and copy["fragments"][0]["summary"]
    denied = copy["skipped" if skip else "fragments"][0]
    assert denied["name"] == "正文.md" and denied["safety"] == verdict
    if verdict != "allowed":
        assert copy["skipOrigin"]
    return first, review_safety.restrictions(copy)


@pytest.mark.parametrize("route", ["rollback", "pruned", "single", "all", "weaker"])
@pytest.mark.parametrize("verdict,skip", [("blocked", False), ("unknown", False), ("blocked", True)])
async def test_completed_article_retains_its_exact_safety_decision(
        repo, worker, monkeypatch, tmp_path, profile, route, verdict, skip):
    raw = DOC + "可靠正文。\n" * 1100 if skip else DOC
    if skip:
        version = repo.head().active
        repo.activate(repo.stage(version, {KEY: raw}), version)
    first, saved = await _completed(repo, worker, monkeypatch, verdict, skip=skip)
    if route == "weaker":
        source = Repository(tmp_path / "weaker" / "materials.sqlite3")
        source.initialize(profile[3])
        if skip:
            version = source.head().active
            source.activate(source.stage(version, {KEY: raw}), version)
        if verdict == "blocked":
            _issue(source, "unknown")
        _refuse(repo, _export(source, tmp_path / "replacement"))
        return
    if route in ("single", "all"):
        repo = _replace(repo, _export(repo, tmp_path / "move", first if route == "single" else None))
    if route != "single":
        repo.rollback(first)
    if route == "pruned":
        repo.activate(repo.stage(first, {}), first, max_versions=1)
    record = official_store.read(repo, KEY, repo.head().revision, review=True)
    assert review_safety.restrictions(record) == saved
    assert repo.snapshot().documents[KEY] == raw


@pytest.mark.parametrize("decision", ["blocked", "unknown", "waiting"])
async def test_older_article_interpretations_cannot_be_reenabled_by_a_rollback_or_late_candidate(
        repo, worker, monkeypatch, tmp_path, decision):
    await _completed(repo, worker, monkeypatch, "allowed")
    issued = repo.head().active
    previous = repo.sources()[KEY]["understanding"]
    assert previous["overview"] and previous["fragments"][0]["safety"] == "allowed"
    engine, probe = worker
    engine.vision.identities["text"] += "-next"
    verdict = "blocked" if decision == "waiting" else decision
    if decision == "waiting":
        _issue(repo, verdict)
    else:
        await _completed(repo, (official.OfficialWorker(engine.vision), probe), monkeypatch, verdict)
    later = repo.head().active
    repo.rollback(issued)
    historic = repo.sources()[KEY]["understanding"]
    assert historic["fragments"][0]["safety"] == verdict and not historic["overview"]
    assert repo.snapshot().documents[KEY] == DOC
    assert repo.sources(later)[KEY]["understanding"]["fragments"][0]["safety"] == verdict
    staged = repo.stage(issued, {}, understandings={KEY: previous})
    assert repo.sources(staged)[KEY]["understanding"]["fragments"][0]["safety"] == verdict
    repo.activate(staged, issued, max_versions=1)
    moved = _replace(repo, _export(repo, tmp_path / "sealed"))
    assert moved.sources()[KEY]["understanding"]["fragments"][0]["safety"] == verdict


@pytest.mark.parametrize("field", ["location", "position", "skipOrigin", "inputDigest", "channels", "text", "gap"])
async def test_a_completed_article_cannot_register_a_forged_position(repo, worker, monkeypatch, field):
    if field == "gap":
        first = repo.head().active
        repo.activate(repo.stage(first, {KEY: DOC + "可靠正文。\n" * 1100}), first)
    first, _ = await _completed(repo, worker, monkeypatch, "blocked", skip=field == "gap")
    copy = repo.sources()[KEY]["understanding"]
    repo.rollback(first)
    before = repo.head(), repo.maintenance(veto.RECORD)
    if field == "gap":
        copy["skipped"][0]["position"] = 1
    elif field == "channels":
        copy["fragments"][0]["channels"]["image"] = True
    elif field == "skipOrigin":
        copy[field] = "d" * 64
    else:
        copy["fragments"][0][field] = 1 if field == "position" else "d" * 64
    with pytest.raises(ValueError, match="不匹配"):
        repo.stage(first, {}, understandings={KEY: copy})
    assert (repo.head(), repo.maintenance(veto.RECORD)) == before


@pytest.mark.parametrize("held", ["article", "attachment"])
async def test_completed_identical_markdown_sources_respect_only_their_own_position(
        repo, worker, monkeypatch, tmp_path, held):
    engine, probe = worker
    record = official_store.read(repo, KEY, repo.head().revision)
    link, body = record["url"] + "正文.md", record["body"].encode()
    parent = repo.head().active
    assets = {link: {"sha256": repo.put_blob(body), "mime": "text/markdown", "size": len(body)}}
    repo.activate(repo.stage(parent, {}, links={KEY: [link]}, assets=assets), parent)
    first = repo.head().active
    original = official.understand.understand
    sequence = iter(("article", "attachment"))

    async def answer(client, slot, fragment, context):
        result = await original(client, slot, fragment, context)
        return dict(result, safety="blocked" if next(sequence) == held else "allowed", pending=[])

    monkeypatch.setattr(official.understand, "understand", answer)
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    expected = {record["url"]: "allowed", link: "allowed"}
    expected[record["url"] if held == "article" else link] = "blocked"
    for current in (repo, _replace(repo, _export(repo, tmp_path / "identical"))):
        copy = current.sources()[KEY]["understanding"]
        assert {p["url"]: p["safety"] for p in copy["fragments"]} == expected
        current.rollback(first)
        after = official_store.read(current, KEY, current.head().revision, review=True)
        assert bool(after["_holds"]) == (held == "article")
        for part in copy["fragments"]:
            part["safety"] = "allowed"
        official_store.publish(current, Publisher(current), current.head().revision, {KEY: copy}, lambda: False)
        parts = current.sources()[KEY]["understanding"]["fragments"]
        assert {p["url"]: p["safety"] for p in parts} == expected


@pytest.mark.parametrize("strong_first", [False, True])
async def test_waiting_and_completed_decisions_keep_the_strongest_verdict_across_repeated_reads(
        repo, worker, monkeypatch, tmp_path, strong_first):
    first, _ = await _completed(repo, worker, monkeypatch, "blocked" if strong_first else "unknown")
    completed = repo.head().active
    _issue(repo, "unknown" if strong_first else "blocked")
    moved = _replace(repo, _export(repo, tmp_path / "mixed"))
    assert moved.sources(completed)[KEY]["understanding"]["fragments"][0]["safety"] == "blocked"
    moved.rollback(first)
    record = official_store.read(moved, KEY, moved.head().revision, review=True)
    assert list(review_safety.restrictions(record).values()) == ["blocked"]
    copy = repo.sources(completed)[KEY]["understanding"]
    copy["fragments"][0]["safety"] = "allowed"
    official_store.publish(moved, Publisher(moved), moved.head().revision, {KEY: copy}, lambda: False)
    assert moved.sources()[KEY]["understanding"]["fragments"][0]["safety"] == "blocked"


@pytest.mark.parametrize("single", [False, True])
async def test_restoring_the_published_article_hold_to_its_own_library(profile, repo, worker, monkeypatch,
                                                                      tmp_path, single):
    saved = await _hold(repo, worker, monkeypatch)
    path = _export(repo, tmp_path / "stage", repo.head().active if single else None)
    assert b"_gaps" not in path.read_bytes()
    result = import_materials(inspect_import(profile[0], path), replace=True)
    assert result.backup
    repo.initialize(profile[3])
    assert {row[0] for row in repo.maintenance(veto.RECORD).values()} == {"articleBlocked"}
    record = official_store.read(repo, KEY, repo.head().revision, review=True)
    assert review_safety.restrictions(record) == review_safety.restrictions(saved)


@pytest.mark.parametrize("prune", [False, True])
async def test_first_unprocessed_article_does_not_release_a_later_safety_hold(
        repo, worker, monkeypatch, tmp_path, prune):
    first = repo.head().active
    saved = await _hold(repo, worker, monkeypatch)
    path = _export(repo, tmp_path / "new-machine")
    portable.prepare_import(path, None, sha256=portable.inspect_file(path).sha256)
    moved = Repository(path)
    moved.initialize(tmp_path / "unused")
    moved.rollback(first)
    if prune:
        moved.activate(moved.stage(first, {}), first, max_versions=1)
        assert moved.head().previous is None
    record = official_store.read(moved, KEY, moved.head().revision, review=True)
    assert review_safety.restrictions(record) == review_safety.restrictions(saved)
    restored = _replace(repo, _export(moved, tmp_path / "first-only", moved.head().active))
    assert not restored.sources()[KEY].get("summaryDisposition")
    record = official_store.read(restored, KEY, restored.head().revision, review=True)
    assert review_safety.restrictions(record) == review_safety.restrictions(saved)
    part = dict(saved["_holds"][0], text=record["body"], visual=False, pending=[], summary="另一理解",
                safety="allowed")
    copy = dict(binding=record["binding"], processor="new", overview="", state="ready", fragments=[part])
    official_store.publish(restored, Publisher(restored), restored.head().revision, {KEY: copy}, lambda: False)
    assert restored.sources()[KEY]["understanding"]["fragments"][0]["safety"] == "blocked"
    assert restored.snapshot().documents[KEY] == DOC


def _issue(repo, verdict, driver=None, *, at=0):
    revision = repo.head().revision
    record = official_store.read(repo, KEY, revision, review=True)
    sites = veto.article_sites(record["origin"], record["url"], record["body"])
    site = list(sites)[at]
    marker = dict(official_wait._trial(record["origin"]), state="waiting", attempts=3, location=site[-1],
                  _holds=review_safety.pack({site: verdict}), skipOrigin=official_wait.layout_key(record["origin"]))
    official_store.publish(repo, driver or Publisher(repo), revision, {}, lambda: False,
                           dispositions={KEY: official_wait.outcome(marker)})


def _edition(repo, raw, *, path=KEY, keep=5, **kwargs):
    parent = repo.head().active
    changes = {path: raw} if path == KEY else {KEY: None, path: raw}
    sources = {path: {"identityKey": "product_detail:article"}}
    version = repo.stage(parent, changes, sources=sources, **kwargs)
    repo.activate(version, parent, max_versions=keep)
    return version


@pytest.mark.parametrize("held", ["previous", "current"])
def test_an_article_hold_survives_rollback_on_either_side_of_a_comparison(repo, held):
    first = _edition(repo, DOC)
    _issue(repo, "blocked")
    repo.rollback(first)
    assert "summaryDisposition" not in repo.sources()[KEY]
    assert official_store.read(repo, KEY, repo.head().revision, review=True)["_holds"]
    changed = DOC.replace("AH-TEST", "NEW")
    for raw in ([changed, DOC] if held == "current" else [changed]):
        _edition(repo, raw)
    record = official_store.read(repo, KEY, repo.head().revision, review=True)
    assert repo.identities()[KEY] == repo.identities(repo.head().previous)[KEY]
    assert bool(record["_holds"]) == (held == "current")
    assert record["previousBody"] == ""
    assert not official_store.comparisons(repo, repo.head().revision, [KEY], {})


@pytest.mark.parametrize("decision", ["waiting", "skipped", "allowed"])
async def test_renamed_page_checks_the_original_path_and_order_before_sending_a_diff(
        repo, worker, monkeypatch, decision):
    async def overview(client, slot, fragments):
        return "设备资料"

    monkeypatch.setattr(official.understand, "synthesize", overview)
    engine, probe = worker
    links = [f"https://www.vastarmor.com.cn/{name}.txt" for name in ("b", "a")]
    assets = {url: {"sha256": repo.put_blob(url.encode()), "mime": "text/plain", "size": len(url)} for url in links}
    raw = DOC + "可靠正文。\n" * 1100
    first = _edition(repo, raw, assets=assets, links={KEY: links})
    if decision == "waiting":
        _issue(repo, "unknown", at=-1)
        assert len(repo.sources()[KEY]["summaryDisposition"]["_holds"]) == 1
        repo.rollback(first)
    elif decision == "skipped":
        await _completed(repo, worker, monkeypatch, "blocked", skip=True)
        repo.rollback(first)
    path = "Products/renamed.md"
    _edition(repo, raw.replace("AH-TEST", "NEW"), path=path)
    assert repo.identities()[path] == repo.identities(first)[KEY]
    assert repo.links(first)[KEY] == links
    calls = []

    async def difference(client, slot, *, prompt):
        assert "AH-TEST" in prompt and "NEW" in prompt
        calls.append(prompt)
        return "产品编号变化"

    monkeypatch.setattr(official.vision_model, "deep_complete", difference)
    official.request(engine.scheduler, repo.head().revision)
    await drain(official.OfficialWorker(engine.vision), probe)
    copy = repo.sources()[path]["understanding"]
    assert len(calls) == (decision == "allowed")
    assert ("difference" in copy) == (decision == "allowed")
    assert ("comparison" in copy) == (decision == "allowed")


@pytest.mark.parametrize("held", ["previous", "current"])
def test_a_pruned_comparison_window_is_checked_against_later_article_holds(repo, held):
    changed = DOC.replace("AH-TEST", "NEW")
    original = _edition(repo, DOC)
    _edition(repo, changed)
    saved = official_store.comparisons(repo, repo.head().revision, [KEY], {})
    assert saved[KEY]["version"] == original and "AH-TEST" in saved[KEY]["excerpt"]
    if held == "previous":
        _edition(repo, DOC)
    _issue(repo, "blocked")
    _edition(repo, changed, keep=1)
    assert original not in repo.confirmed_versions()
    assert not official_store.comparisons(repo, repo.head().revision, [KEY], saved)


@pytest.mark.parametrize("state", ["draft", "parked", "renamed", "unresolved", "allowed"])
async def test_a_prior_private_article_hold_is_checked_before_sending_a_diff(repo, worker, monkeypatch, state):
    engine, probe = worker
    first = _edition(repo, DOC)
    original = official.understand.understand

    async def answer(client, slot, fragment, context):
        if state == "unresolved":
            raise MissingSummary(fragment["location"])
        result = await original(client, slot, fragment, context)
        return dict(result, safety="allowed" if state == "allowed" else "blocked")

    with monkeypatch.context() as patch:
        patch.setattr(official.understand, "understand", answer)
        official.request(engine.scheduler, repo.head().revision)
        assert await engine.step(probe) and first == repo.head().active
        with engine.queue._db() as db:
            row = db.execute("SELECT data FROM official_drafts WHERE path=?", (KEY,)).fetchone()
            draft = official._restore(row[0])
        if state == "unresolved":
            assert draft["_gaps"]["0"]["reason"] == "missing" and not review_safety.restrictions(draft)
        else:
            assert bool(review_safety.restrictions(draft)) == (state != "allowed")
    if state == "parked":
        with engine.queue._db() as db:
            official.park_saved(db, KEY, (draft["_origin"], draft["binding"]), draft["_round"])
            assert KEY in website_drafts.read(db).parked
    path = "Products/renamed.md" if state == "renamed" else KEY
    _edition(repo, DOC.replace("AH-TEST", "NEW"), path=path)
    calls = []

    async def difference(client, slot, *, prompt):
        calls.append(prompt)
        return "产品编号变化"

    monkeypatch.setattr(official.vision_model, "deep_complete", difference)
    resumed = official.OfficialWorker(engine.vision)
    assert await resumed.step(probe)
    assert len(calls) == (state == "allowed")
    with engine.queue._db() as db:
        assert bool(db.execute("SELECT 1 FROM official_differences").fetchone()) == (state == "allowed")
        if state != "allowed":
            assert (KEY, draft["_origin"]) in website_drafts.read(db).archived
    await drain(official.OfficialWorker(engine.vision), probe)
    assert len(calls) == (state == "allowed")
    assert ("difference" in repo.sources()[path]["understanding"]) == (state == "allowed")


@pytest.mark.parametrize("when", ["previous", "current", "parked"])
@pytest.mark.parametrize("held", ["article", "attachment"])
@pytest.mark.parametrize("skip", [False, True])
async def test_same_named_attachment_and_article_do_not_share_a_diff_hold(repo, worker, monkeypatch, when, held, skip):
    engine, probe = worker
    changed = DOC.replace("AH-TEST", "NEW")
    if when == "current":
        _edition(repo, DOC)
    raw = changed if when == "current" else DOC
    _, body = official_copies.page(raw)
    url = "https://www.vastarmor.com.cn/vga/正文.md"
    data = body.encode()
    assets = {url: {"sha256": repo.put_blob(data), "mime": "text/markdown", "size": len(data)}}
    _edition(repo, raw, links={KEY: [url]}, assets=assets)
    original = official.understand.understand
    sequence = iter(("article", "attachment"))
    calls = []

    async def answer(client, slot, fragment, context):
        selected = next(sequence, None) == held
        if selected and skip:
            raise official.EmptyMaterial
        result = await original(client, slot, fragment, context)
        return dict(result, safety="blocked" if selected else "allowed", pending=[])

    async def difference(client, slot, *, prompt):
        calls.append(prompt)
        return "型号变化"

    monkeypatch.setattr(official.understand, "understand", answer)
    monkeypatch.setattr(official.vision_model, "deep_complete", difference)
    official.request(engine.scheduler, repo.head().revision)
    if when == "parked":
        assert await engine.step(probe)
        copy = engine.batch[KEY]
        with engine.queue._db() as db:
            official.park_saved(db, KEY, (copy["_origin"], copy["binding"]), copy["_round"])
            assert KEY in website_drafts.read(db).parked
    else:
        await drain(engine, probe)
        copy = repo.sources()[KEY]["understanding"]
    parts = copy["fragments"]
    if skip:
        gap, = copy["skipped"]
        part, = parts
        assert gap["name"] == part["name"] == "正文.md"
        assert gap["sha256"] == part["sha256"] and gap["reason"] == "empty"
        assert (gap["url"] == url) == (held == "attachment")
    else:
        assert len(parts) == 2 and parts[0]["sha256"] == parts[1]["sha256"]
        assert parts[1 if held == "attachment" else 0]["safety"] == "blocked"
    if when != "current":
        _edition(repo, changed, links={KEY: []})
        await drain(official.OfficialWorker(engine.vision), probe)
    copy = repo.sources()[KEY]["understanding"]
    assert len(calls) == (held == "attachment")
    assert ("difference" in copy) == (held == "attachment")
    assert ("comparison" in copy) == (held == "attachment")


@pytest.mark.parametrize("failure", ["first", "second", "activation"])
def test_preload_or_activation_failure_leaves_no_independent_article_decision(repo, monkeypatch, failure):
    head = repo.head()
    rounds = []

    def command(payload):
        if not payload:
            return object()
        if "task" in payload:
            repo.activate(payload["head"].pending, head.active, task="unregistered")

    def inspect(targets, staged, cancelled, *, final):
        rounds.append("second" if final else "first")
        assert staged.active == head.active and not repo.maintenance(veto.RECORD)
        if failure == rounds[-1]:
            raise CancelledError

    driver = publisher.Publisher(repo, command)
    monkeypatch.setattr(driver, "_wait", inspect)
    with pytest.raises(RuntimeError if failure == "activation" else CancelledError):
        _issue(repo, "blocked", driver)
    assert rounds == (["first"] if failure == "first" else ["first", "second"])
    assert repo.head().revision == head.revision and not repo.head().pending
    assert not repo.maintenance(veto.RECORD) and "summaryDisposition" not in repo.sources()[KEY]


@pytest.mark.parametrize("incoming", ["unconfirmed", "weaker", "changed", "different-source", "stronger"])
def test_article_replacement_requires_the_same_source_and_an_equally_strong_published_decision(
        profile, repo, tmp_path, incoming):
    _issue(repo, "unknown" if incoming == "stronger" else "blocked")
    source = Repository(tmp_path / "alternative" / "materials.sqlite3")
    source.initialize(profile[3])
    if incoming in ("changed", "different-source"):
        raw = DOC.replace("AH-TEST", "OTHER") if incoming == "changed" else DOC.replace("vga/", "vga-new/")
        before = source.head().active
        source.activate(source.stage(before, {KEY: raw}), before)
    if incoming != "unconfirmed":
        _issue(source, "unknown" if incoming == "weaker" else "blocked")
    path = _export(source, tmp_path / "stage", source.head().active)
    if incoming != "stronger":
        _refuse(repo, path)
    else:
        moved = _replace(repo, path)
        record = official_store.read(moved, KEY, moved.head().revision, review=True)
        assert list(review_safety.restrictions(record).values()) == ["blocked"]


def test_another_article_cannot_export_a_pruned_or_unrelated_body_hold(repo, tmp_path):
    _issue(repo, "blocked")
    before = repo.head().active
    candidate = repo.stage(before, {KEY: DOC.replace("AH-TEST", "NEW")}, sources={KEY: {}})
    repo.activate(candidate, before)
    for single, expected in [(True, False), (False, True)]:
        path = _export(repo, tmp_path / str(single), candidate if single else None)
        portable.prepare_import(path, None, sha256=portable.inspect_file(path).sha256)
        moved = Repository(path)
        moved.initialize(tmp_path / "unused")
        assert bool(moved.maintenance(veto.RECORD)) == expected
        assert not official_store.read(moved, KEY, moved.head().revision, review=True)["_holds"]
    repo.activate(repo.stage(candidate, {}), candidate, max_versions=1)
    path = _export(repo, tmp_path / "pruned")
    assert b"articleBlocked" not in path.read_bytes()


def test_matching_article_and_position_are_both_required(repo, profile, tmp_path):
    other = Repository(tmp_path / "alternative" / "materials.sqlite3")
    other.initialize(profile[3])
    raw = DOC + ("第一行。\n" * 1200)
    for i, library in enumerate((repo, other)):
        parent = library.head().active
        library.activate(library.stage(parent, {KEY: raw}), parent)
        _issue(library, "blocked", at=i)
    _refuse(repo, _export(other, tmp_path / "wrong-position"))


def test_replacing_the_source_capture_cannot_bind_the_old_article_decision_to_it(repo, tmp_path):
    _issue(repo, "blocked")
    first = repo.head().active
    original = _export(repo, tmp_path / "original", first)
    source = dict(repo.sources()[KEY], fingerprint="c" * 64)
    second = repo.stage(first, {}, sources={KEY: source})
    repo.activate(second, first)
    assert not official_store.read(repo, KEY, repo.head().revision, review=True)["_holds"]
    path = _export(repo, tmp_path / "replacement", second)
    assert b"articleBlocked" not in path.read_bytes()
    repo.rollback(first)
    assert official_store.read(repo, KEY, repo.head().revision, review=True)["_holds"]
    repo.rollback(second)
    latest = repo.stage(second, {}, sources={KEY: dict(source, fingerprint="b" * 64)})
    repo.activate(latest, second, max_versions=1)
    assert repo.head().previous is None
    assert b"articleBlocked" not in _export(repo, tmp_path / "pruned").read_bytes()
    moved = _replace(repo, original)
    record = official_store.read(moved, KEY, moved.head().revision, review=True)
    assert list(review_safety.restrictions(record).values()) == ["blocked"]


@pytest.mark.parametrize("fault", ["round", "unregistered", "location", "layout"])
def test_only_an_unchanged_registered_suspension_can_survive_a_source_refresh(repo, monkeypatch, fault):
    _issue(repo, "blocked")
    first = repo.head()
    source = repo.sources()[KEY]
    marker = source["summaryDisposition"]
    if fault in ("round", "unregistered"):
        source["fingerprint"] = "b" * 64
        if fault == "round":
            marker["id"] = "f" * 32
        else:
            read = veto._read
            monkeypatch.setattr(veto, "_read",
                                lambda db, name=veto.RECORD: {} if name == veto.RECORD else read(db, name))
    elif fault == "location":
        marker["_holds"][0]["location"] = "正文二"
    else:
        marker["skipOrigin"] = "f" * 64
    with pytest.raises(ValueError, match="不匹配"):
        repo.stage(first.active, {}, sources={KEY: source})
    assert repo.head() == first


@pytest.mark.parametrize("field", ["location", "sha256", "position"])
async def test_published_article_cannot_confirm_a_mismatched_parked_position(
        field, repo, worker, monkeypatch, tmp_path):
    saved = await _hold(repo, worker, monkeypatch)
    gap = saved["_gaps"]["0"]
    if field == "position":
        saved["_gaps"] = {"1": dict(gap, position=1)}
    else:
        gap[field] = saved["_holds"][0][field] = "c" * 64
    with worker[0].queue._db() as db:
        db.execute("UPDATE official_drafts SET data=? WHERE path=?", (official._checkpoint(saved), KEY))
    _refuse(repo, _export(repo, tmp_path / "mismatch"))


async def test_same_named_markdown_link_has_an_independent_ledger_entry(repo, worker, monkeypatch, tmp_path):
    url = "https://www.vastarmor.com.cn/vga/正文.md"
    data = b"separate attachment"
    version = repo.head().active
    assets = {url: {"sha256": repo.put_blob(data), "mime": "text/markdown", "size": len(data)}}
    repo.activate(repo.stage(version, {}, links={KEY: [url]}, assets=assets), version)
    saved = await _hold(repo, worker, monkeypatch)
    assert {p["name"] for p in saved["_holds"]} == {"正文.md"}
    assert len(saved["_holds"]) == 2
    restored = _replace(repo, _export(repo, tmp_path / "both"))
    entries = restored.maintenance(veto.RECORD).values()
    assert {(k, v) for k, v, _ in entries} == {
        ("articleBlocked", saved["_origin"]), ("unsafe", sha256(data).hexdigest()),
    }


def test_identical_linked_markdown_bytes_are_not_a_denied_article_position(repo, tmp_path):
    url = "https://www.vastarmor.com.cn/vga/正文.md"
    body = official_store.read(repo, KEY, repo.head().revision)["body"].encode()
    version = repo.head().active
    assets = {url: {"sha256": repo.put_blob(body), "mime": "text/markdown", "size": len(body)}}
    repo.activate(repo.stage(version, {}, links={KEY: [url]}, assets=assets), version)
    _issue(repo, "blocked")
    moved = _replace(repo, _export(repo, tmp_path / "same-bytes"))
    assert [row[0] for row in moved.maintenance(veto.RECORD).values()] == ["articleBlocked"]
    record = official_store.read(moved, KEY, moved.head().revision, review=True)
    assert record["links"][url] == record["_holds"][0]["sha256"]
    assert [part["url"] for part in record["_holds"]] == [record["url"]]


def test_archived_gap_counter_without_a_hold_is_not_a_disclosure_decision(repo, profile, tmp_path):
    record = official_store.read(repo, KEY, repo.head().revision, review=True)
    digest = sha256(record["body"].encode()).hexdigest()
    gap = dict(name="正文.md", location="正文", url=record["url"], sha256=digest, position=0,
               reason="missing", attempts=1, attempt=1)
    draft = dict(_origin=record["origin"], _layoutKey=official_wait.layout_key(record["origin"]),
                 binding=record["binding"], _round="", _holds=[], _gaps={"0": gap})
    queue = Intake(repo)
    with queue._db() as db:
        db.execute("CREATE TABLE official_drafts(path TEXT PRIMARY KEY,data TEXT) STRICT")
        db.execute("INSERT INTO official_drafts VALUES(?,?)", (KEY, official._checkpoint(draft)))
        official_history.select(db, KEY, None)
        assert website_drafts.read(db).archived
    source = Repository(tmp_path / "different" / "materials.sqlite3")
    source.initialize(profile[3])
    first = source.head().active
    source.activate(source.stage(first, {KEY: DOC.replace("AH-TEST", "CHANGE")}), first, max_versions=1)
    moved = _replace(repo, _export(source, tmp_path / "fresh"))
    assert not moved.maintenance(veto.RECORD)


@pytest.mark.parametrize("route", ["rollback", "renamed", "pruned", "unrelated"])
async def test_prior_article_hold_removes_historical_differences(repo, worker, monkeypatch, tmp_path, route):
    engine, probe = worker
    original = _edition(repo, DOC)
    path = "Products/new-name.md" if route == "renamed" else KEY
    _edition(repo, DOC.replace("AH-TEST", "NEW"), path=path)
    marker = "HISTORIC-MARKER-AH-TEST"

    async def difference(client, slot, *, prompt):
        assert "AH-TEST" in prompt and "NEW" in prompt
        return marker

    monkeypatch.setattr(official.vision_model, "deep_complete", difference)
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    historical = repo.head().active
    before = repo.document(path, version=historical)["source"]["understanding"]
    assert before["difference"] == marker and before["comparison"]["version"] == original
    assert "difference" not in repo.snapshot().official[path]
    if route == "pruned":
        historical = _edition(repo, DOC.replace("AH-TEST", "NEW"), keep=1)
        assert original not in repo.confirmed_versions()
        assert repo.document(path)["source"]["understanding"]["difference"] == marker
        _edition(repo, DOC)
    else:
        repo.rollback(original)
    if route == "unrelated":
        link = "https://www.vastarmor.com.cn/unrelated.txt"
        assets = {link: {"sha256": repo.put_blob(b"other"), "mime": "text/plain", "size": 5}}
        _edition(repo, DOC, links={KEY: [link]}, assets=assets)
    _issue(repo, "blocked")
    assert repo.maintenance(veto.RECORD)
    assert marker.encode() not in _export(repo, tmp_path / "export", historical).read_bytes()
    copy = repo.document(path, version=historical)["source"]["understanding"]
    assert ("difference" in copy) == (route == "unrelated")
    assert ("comparison" in copy) == (route == "unrelated")
    repo.rollback(historical)
    assert repo.document(path)["source"]["understanding"] == copy
