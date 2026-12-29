"""A skipped passage may veto a proof. It cannot supply a new one."""

from collections import Counter
import json

import pytest

from tests.evidence_fixtures import reviewed
from tests.review_responses import response
from tests.fixtures.manual_inputs import _pdf, _picture
from tests.fixtures.manual_store import repo
from tests.fixtures.manual_worker import service
from tests.fixtures.website_review import IMAGE, KEY, _body, _copy, _export, _prepare, _publish, _request
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from tests.fixtures.website_store import _MANUAL
from tests.fixtures.website_previews import _site
from tests.fixtures.website_worker import Publisher, worker
from tests.fixtures.website_sources import package
from vastarmorai_service_manager.materials_sync import (
    adapters, catalog, knowledge_files, official_store, official_understanding as official, reviews,
)
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


_ECO = "BIRCH ECO flow: 26 L/min"
_OPPOSITE = "BIRCH ECO flow = 76 L/min"
_BOOST = "BIRCH BOOST flow: 76 L/min"


def _reviewed(repo):
    copy = repo.sources()[KEY]["understanding"]
    copy["fragments"][0].update(facts=[_ECO], automatic=[_ECO])
    return reviewed(copy, official=True)


def _aligned(prompt):
    payload = json.loads(prompt.splitlines()[-1])
    # A grouped PDF passage does not authorize its separate readings.
    offset = payload.get("盲读起始编号", 0)
    return response(*((int(number), offset + [_ECO, _BOOST].index(text))
                      for number, text in payload["候选"].items() if text in (_ECO, _BOOST)))


def _prepare_manual(repo, reverse):
    pytest.importorskip("PySide6.QtPdf")
    pages = [f"BT /F1 5 Tf 2 45 Td ({_ECO}) Tj 0 -15 Td ({_BOOST}) Tj ET".encode(),
             f"BT /F1 5 Tf 2 45 Td ({_OPPOSITE}) Tj ET".encode()]
    data = _pdf(pages[::-1] if reverse else pages)
    url = ORIGIN + "/static/upload/labels.pdf"
    record = adapters.Record(_MANUAL, ORIGIN + "/Manual/", "使用说明", "user_manual", "# 使用说明",
                             "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                             asset_urls=(url,), source_only=True)
    _prepare(repo, [record], data)
    revision = repo.head().revision
    record = official_store.read(repo, _MANUAL, revision, review=True)
    draft = {"binding": record["binding"], "processor": "reader", "fragments": [], "overview": ""}
    return revision, record, draft


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("missing", [False, True])
async def test_same_original_conflict_after_checkpoint_restore_and_publication(repo, reverse, missing, monkeypatch,
                                                                           tmp_path, caplog):
    revision, record, draft = _prepare_manual(repo, reverse)
    calls = Counter()

    async def generate(operation):
        if getattr(operation, "purpose", "") == "validity":
            return "valid"
        if getattr(operation, "purpose", "") == "align":
            return _aligned(operation.keywords["prompt"])
        if getattr(operation, "purpose", "") == "verify":
            calls["verify"] += 1
            assert operation.keywords["image"] and _OPPOSITE not in operation.keywords["prompt"]
            return json.dumps({"blocked": False, "facts": [_ECO, _BOOST]})
        if operation.func is official.understand.synthesize:
            assert _OPPOSITE not in str(operation.keywords)
            return "设备说明"
        page = operation.keywords["fragment"]
        if _OPPOSITE in page["text"]:
            calls["counter"] += 1
            if missing:
                raise MissingSummary(page["location"])
            raise EmptyMaterial
        assert _ECO in page["text"] and _BOOST in page["text"]
        calls["positive"] += 1
        return {"summary": "设备说明", "pending": [_ECO, _BOOST], "safety": "allowed"}

    for attempt in (1, 2, 3):
        try:
            await official.interpret(repo, record, True, generate, draft, lambda: None, attempt=attempt)
            break
        except MissingSummary:
            assert missing and attempt < 3
            draft = official._restore(official._checkpoint(draft))
            assert official._valid_draft(draft, record)
    await official._review(repo, record, True, generate, draft, lambda: None)
    assert calls == {"positive": 1, "counter": 3 if missing else 1, "verify": 1}
    draft = official._restore(official._checkpoint(draft))
    assert official._valid_draft(draft, record) and len(draft["_proofs"]) >= 2
    proofs = {_MANUAL: set(draft["_proofs"])}
    copy = {k: v for k, v in draft.items() if not k.startswith("_")}
    copies = {_MANUAL: copy}
    monkeypatch.setattr(knowledge_files, "_render", lambda *_: pytest.fail("反证不得再次渲染原件"))
    vetted = official_store.counterchecks(repo, revision, copies, proofs, lambda: False)
    assert _OPPOSITE not in str(vetted)
    altered = copy["fragments"][0] | {"pending": [_ECO]}
    for changed in ({"skipped": []}, {"processor": "stale"}, {"fragments": [altered]}):
        with pytest.raises(catalog.StaleRevision):
            official_store.publish(repo, Publisher(repo), revision, {_MANUAL: copy | changed}, lambda: False,
                                   proofs=proofs, vetted=vetted)
        assert repo.head().revision == revision
    missing_gap = copy["skipped"][0] | {"location": "PDF 第 90 页"}
    with pytest.raises(catalog.StaleRevision):
        official_store.counterchecks(repo, revision, {_MANUAL: copy | {"skipped": [missing_gap]}}, proofs,
                                     lambda: False)
    official_store.publish(repo, Publisher(repo), revision, copies, lambda: False, proofs=proofs, vetted=vetted)
    repo.initialize(repo.path.parent / "no-seed")
    assert _OPPOSITE not in caplog.text
    for current in (repo, _export(repo, tmp_path, repo.head().active if reverse else None)):
        source = current.sources()[_MANUAL]
        part, = source["understanding"]["fragments"]
        assert part["automatic"] == [_BOOST]
        if current is repo:
            assert "冲突" in part["deferred"][_ECO]
        else:
            assert _ECO not in part["pending"] and not part.get("deferred") and part["frameBlocked"]
            assert _ECO not in str(reviews.listing(current))
        assert _OPPOSITE not in str(source) and _OPPOSITE not in str(reviews.listing(current))
        body = _body(current, _MANUAL)
        assert _BOOST in body and _ECO not in body and _OPPOSITE not in body
    # A conflict remains a veto even when an earlier model located a witness.
    row, = [row for row in reviews.listing(repo)["items"] if row["text"] == _ECO]
    unchanged = repo.head()
    with pytest.raises(ValueError):
        _publish(repo, _request(repo, "approve", row["id"]))
    assert repo.head() == unchanged
    copy = repo.sources()[_MANUAL]["understanding"]
    official_store.publish(repo, Publisher(repo), repo.head().revision, {_MANUAL: copy}, lambda: False, proofs=proofs)
    assert all(row["text"] != _ECO for row in repo.sources()[_MANUAL]["reviewedFacts"])
    assert _ECO not in _body(repo, _MANUAL) and _BOOST in _body(repo, _MANUAL)


@pytest.mark.parametrize("same", [False, True])
def test_zip_member_must_match_before_a_skipped_crop_can_affect_a_proof(repo, same):
    data = package(("front.png", _picture()), ("rear.png", _picture(width=100)))
    _site(repo, _ECO, url=IMAGE.replace(".png", ".zip"), name="front.png", data=data)
    revision = repo.head().revision
    record = official_store.read(repo, KEY, revision, review=True)
    copy = _reviewed(repo)
    proof, = [row["id"] for _, _, row, _, _ in reviews.proposals(record, copy)]
    part, = copy["fragments"]
    copy["skipped"] = [dict(url=part["url"], sha256=part["sha256"], name="front.png" if same else "rear.png",
                            location="图片 局部 0,0,10,10")]
    official_store.publish(repo, Publisher(repo), revision, {KEY: copy}, lambda: False, proofs={KEY: {proof}})
    assert (_ECO in _body(repo)) == (not same)
    stored = repo.sources()[KEY]["understanding"]
    assert bool(stored["overview"]) == bool(stored["fragments"][0]["summary"]) == (not same)


@pytest.mark.parametrize("skip", [False, True])
def test_same_filename_on_an_independent_attachment_cannot_veto_a_reading(repo, skip):
    pytest.importorskip("PySide6.QtPdf")
    url = ORIGIN + "/static/upload/test.pdf"
    other = ORIGIN + "/static/upload/independent/test.pdf"
    _site(repo, _ECO, url=url, name="test.pdf", data=_pdf())
    second = _pdf([f"BT /F1 5 Tf 2 45 Td ({_OPPOSITE}) Tj ET".encode()])
    digest = repo.put_blob(second)
    repo.refresh(repo.head().active, links={KEY: [url, other]}, sources={}, assets={other: {"sha256": digest}})
    _copy(repo, _ECO, url=url, name="test.pdf", location="PDF 第 1 页")
    revision = repo.head().revision
    record = official_store.read(repo, KEY, revision, review=True)
    copy = _reviewed(repo)
    proof, = [row["id"] for _, _, row, _, _ in reviews.proposals(record, copy)]
    another = dict(url=other, sha256=digest, name="test.pdf", location="PDF 第 1 页")
    if skip:
        copy["skipped"] = [another]
    else:
        copy["fragments"].append(copy["fragments"][0] | another | {"text": _OPPOSITE, "pending": []})
    official_store.publish(repo, Publisher(repo), revision, {KEY: copy}, lambda: False, proofs={KEY: {proof}})
    assert _ECO in _body(repo) and _OPPOSITE not in _body(repo)


async def test_worker_rechecks_omitted_pages_before_the_publication_gate(repo, worker, monkeypatch):
    engine, probe = worker
    _prepare_manual(repo, False)
    seen = []
    iterate = reviews.iter_fragments

    def checked(*args, **kwargs):
        assert kwargs["outline"] and kwargs["outline_text"] and not engine.scheduler._writes.materials_busy
        seen.append(args[0])
        return iterate(*args, **kwargs)

    async def answer(client, slot, fragment, context):
        if _OPPOSITE in fragment["text"]:
            raise EmptyMaterial
        if _ECO in fragment["text"]:
            return {"summary": "设备说明", "pending": [_ECO, _BOOST], "safety": "allowed"}
        return {"summary": "样例", "safety": "allowed"}

    async def verify(client, slot, **request):
        return json.dumps({"blocked": False, "facts": [_ECO, _BOOST]})

    prior = engine.vision.generate

    async def send(probe, operation, cancelled):
        if getattr(operation, "purpose", "") == "align":
            return _aligned(operation.keywords["prompt"])
        return await prior(probe, operation, cancelled)

    monkeypatch.setattr(engine.vision, "generate", send)
    monkeypatch.setattr(reviews, "iter_fragments", checked)
    monkeypatch.setattr(official.understand, "understand", answer)
    monkeypatch.setattr(official.vision_model, "deep_complete", verify)
    official.request(engine.scheduler, repo.head().revision)
    for _ in range(10):
        engine.retry = 0
        if not await engine.step(probe):
            break
    assert seen == ["labels.pdf"]
    body = _body(repo, _MANUAL)
    assert _BOOST in body and _ECO not in body
