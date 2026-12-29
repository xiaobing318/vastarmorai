"""Manual denials survive changing views and skipped pages, never a bare hash or another original."""

from copy import deepcopy
import json

import pytest

from tests.evidence_fixtures import pending_reading
from tests.test_knowledge_files import _pdf
from tests.test_knowledge_projection import _EXTRA, _PAGE, _resume
from tests.test_knowledge_readings import _blind, _proposal, _reading
from tests.test_knowledge_search import SETTINGS
from tests.test_knowledge_store import repo
from tests.test_knowledge_transfer import _migrate
from tests.test_knowledge_worker import drain, service, submit
from tests.test_understanding_policy import _select
from vastarmorai_mcp_materials import database, knowledge, preview_candidates
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_decisions, knowledge_store as store, knowledge_understand, preview_refs, preview_store, vision_model,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.knowledge_understand import understand, visual_fact


_FULL = _reading()
_LABEL = visual_fact(_FULL)
_FIRST = "PDF 第 1 页"


def _search(repo):
    with preview_candidates.capture() as refs:
        answer = knowledge.search(SETTINGS, repo.head(), repo.snapshot().knowledge, "ORIOLE 排量", 5)
    return [r["content"] for r in answer["results"]], list(refs)


@pytest.mark.parametrize("action", ["reject", "revoke"])
@pytest.mark.parametrize("route", ["supplement", "skip", "no-projection", "legacy", "one"])
async def test_recheck_original_after_a_gap_and_two_exports(repo, monkeypatch, tmp_path, action, route):
    candidate = _FULL
    phase = "offer"

    async def complete(client, slot, prompt, image=None, **kw):
        if "noInformation" in prompt:
            view = json.loads(prompt.rsplit("\n", 1)[1])
            if view.get("位置") == "PDF 第 2 页":
                return _proposal()
            if not image or phase == "skip":
                return '{"noInformation":true,"summary":""}'
            return _proposal(candidate)
        if not kw.get("json_object") and not image:
            return "设备说明"
        assert "ORIOLE" not in prompt
        return _blind() if phase == "offer" and action == "reject" else _blind(candidate)

    def start(repository):
        worker, probe = service.__wrapped__(repository, monkeypatch)
        worker.vision.identities["visual"] = "A"
        _select(worker.vision, "low")
        pending_reading(worker.vision, lambda: phase == "offer" and action == "revoke")
        monkeypatch.setattr(knowledge_understand, "understand", understand)
        monkeypatch.setattr(vision_model, "deep_complete", complete)
        return worker, probe

    runner, probe = start(repo)
    data = _pdf([_PAGE] if route == "supplement" else [_PAGE, _EXTRA])
    submit(runner.queue, data, "设备 说明.pdf")
    if route == "supplement":
        runner = await _resume(runner, probe, "")
    runner = await _resume(runner, probe, "A")
    row, = store.list_entries(repo)
    uid = row["id"]

    async def run(action):
        options = {}
        if action in ("approve", "reject", "revoke"):
            part = store.entry(repo, uid)["fragments"][0]
            options = dict(fragment=0, kind="fact", fact=part["candidates"].index(_LABEL))
        runner.queue.enqueue([uid], repo.head().revision, action, **options)
        await drain(runner, probe)
        return store.entry(repo, uid)

    if action == "revoke":
        await run("approve")
        text, old_candidates = _search(repo)
        assert any(_LABEL in line for line in text)
        rev = repo.head().revision
        for target in preview_store.targets(runner.queue, rev, "A"):
            preview_store.save_review(runner.queue, rev, "A", target, 1, "allowed")
        ticket, = preview_refs.register(runner.queue, "test", "A", rev, old_candidates)
    prior = await run(action)
    assert prior["fragments"][0]["rejected"] == [_LABEL]
    if action == "revoke":
        with pytest.raises(catalog.StaleRevision):
            preview_refs.Renderer().read(runner.queue, "test", "A", ticket["ref"], "info", 0, 0)

    if route == "supplement":
        page, = prior["fragments"]
        assert not page["text"] and page["pixelDigest"]
    else:
        if route == "one":
            activate = repo.activate

            def one(*args, **kwargs):
                return activate(*args, **{**kwargs, "max_versions": 1})

            monkeypatch.setattr(repo, "activate", one)
        if route == "no-projection":
            runner.vision.identities["visual"] = ""
            _select(runner.vision, "low")
        phase = "skip"
        current = await run("reprocess")
        assert [part["location"] for part in current["fragments"]] == ["PDF 第 2 页"]
        assert current["reviewVetoes"] == [dict(location=_FIRST, visual=True, records=False, rejected=[_LABEL])]
        assert _LABEL not in database.pair_raw(current)
        if route == "one":
            assert repo.head().previous is None
        if route == "legacy":
            # Recreate a sealed pre-upgrade skipped edition. Only retained history
            # can explain an absent page to a machine without a local registration.
            path = store._path(uid)
            doc = repo.sources()[path]
            del doc["knowledge"]["reviewVetoes"]
            doc = store._source(doc["knowledge"])
            parent = prior["version"]
            repo.rollback(parent)
            version = repo.stage(parent, {path: database.pair_raw(doc["knowledge"])}, sources={path: doc})
            repo.activate(version, parent, max_versions=2)
            assert set(repo.confirmed_versions()) == {parent, version}

    repo = _migrate(repo, tmp_path / "first", version=repo.head().active if route == "skip" else None)
    assert "reviewVetoes" not in store.entry(repo, uid)
    assert _LABEL.encode() not in repo.path.read_bytes()
    repo = _migrate(repo, tmp_path / "second", version=repo.head().active)
    assert store.original(repo, uid) == (data, {})
    start_version = repo.head().active
    runner, probe = start(repo)
    phase = "read"
    for candidate in (_reading(condition=""), _reading(unit=""), _FULL):
        item = await run("reprocess")
        part = item["fragments"][0]
        assert part["location"] == _FIRST and part["text"] == "1"
        assert "reviewVetoes" not in item
        if candidate != _FULL:
            assert _LABEL not in str(part)
            assert visual_fact(candidate) in part["pending"] and part["automatic"] == ["1"]
        else:
            assert _LABEL in part["rejected"] and _LABEL not in part["pending"]
        assert not _search(repo)[0]
        assert _LABEL not in database.pair_raw(item)

    repo.rollback(start_version)
    repo.initialize(tmp_path / "unused")
    runner, probe = start(repo)
    candidate = _reading(condition="FAST")
    result = await run("reprocess")
    assert visual_fact(candidate) in result["fragments"][0]["automatic"]
    assert _search(repo)[0]
    assert not _search(repo)[1]
    view = preview_store.view(Intake(repo), repo.head().revision, "A")
    assert view.frames[uid, 0].key in view.blocked
    if action == "revoke":
        assert not preview_refs.register(runner.queue, "test", "A", repo.head().revision, old_candidates)
    if route == "supplement":
        # A layout or pixel mismatch cannot be used to join the two views.
        prior["fragments"][0]["pixelDigest"] = "0" * 64
        result["fragments"][0].pop("rejected", None)
        with pytest.raises(ValueError, match="像素"):
            knowledge_decisions.inherit(repo, result, prior)


def test_missing_page_rejects_unrelated_evidence_or_extra_metadata(repo):
    links = [{"name": name, "digest": c * 64} for name, c in (("a", "a"), ("b", "b"))]
    old = dict(id="1" * 32, name="manual.pdf", dataset="one", digest="3" * 64,
               relatedDigests=links, skipLayout="4" * 64, fragments=[
                   dict(location=_FIRST, visual=True, rejected=[_LABEL], approved=["独立核准"], text="旧正文")])
    candidate = {**old, "fragments": [], "skipped": [_FIRST]}
    for change in (dict(id="2" * 32), dict(dataset="other"), dict(name="other.pdf"), dict(digest="5" * 64),
                   dict(relatedDigests=links[::-1]), dict(skipLayout="6" * 64), dict(skipped=["PDF 第 2 页"])):
        other = {**candidate, **change}
        knowledge_decisions.inherit(repo, other, old)
        assert "reviewVetoes" not in other
    knowledge_decisions.inherit(repo, candidate, old)
    assert knowledge_decisions.valid(candidate)
    for change in (dict(text="旧正文"), dict(approved=["独立核准"]), dict(location="PDF 第 2 页"), dict(rejected=[])):
        broken = deepcopy(candidate)
        broken["reviewVetoes"][0].update(change)
        assert not knowledge_decisions.valid(broken)
