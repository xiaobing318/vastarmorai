"""Observe real website worker dispatches under durable attachment holds, using synthetic replies."""

import json

import pytest

from tests.review_responses import supported
from tests.fixtures.manual_inputs import _pdf, _picture, _record
from tests.fixtures.manual_store import _KEY, repo
from tests.fixtures.manual_worker import service
from tests.fixtures.website_review import IMAGE, KEY, _body
from tests.fixtures.website_verification import _INPUT, _attachment, _interpret_text, _read, _text_attachment
from tests.fixtures.website_previews import _search, _site
from tests.fixtures.website_worker import worker
from tests.fixtures.website_sources import package
from vastarmorai_service_manager.materials_sync import official_understanding as official, preview_store
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments


_PRIVATE = "被限制的附件内容"
_SAFE = "官网独立正文"
_OLD = "旧私有解读"
_PUBLIC = "新版本的工位指示牌"


def _observe(engine, monkeypatch, *, private=_PRIVATE, other=None):
    seen = []

    async def generate(probe, operation, cancelled):
        assert not cancelled()
        kind, data = operation.purpose, operation.keywords
        if kind in ("validity", "understand", "confirm"):
            fragment = data.get("fragment") or data["overview"]
            # Each independent reading can see its own original, never a previous interpretation.
            assert _PRIVATE not in str(data) and _OLD not in str(data)
            label = private if fragment["image"] or _INPUT in fragment["text"] else _SAFE
            if other and fragment["image"] == other:
                label = _PUBLIC
            seen.append((kind, fragment["location"]))
            if kind == "validity":
                return "valid"
            if "overview" in data:
                return [dict(summary=label, safety="allowed") for _ in range(2)]
            assert _PRIVATE not in data["context"]
            return dict(summary=label, pending=[label], safety="allowed")
        if kind == "synthesize":
            summaries = [part["summary"] for part in data["fragments"]]
            seen.extend((kind, label) for label in summaries)
            return "，".join(summaries)
        if kind == "verify":
            label = _PUBLIC if other and data.get("image") == other else private
            seen.append((kind, label if data.get("image") else data["prompt"]))
            return json.dumps(dict(blocked=False, facts=[label]))
        assert kind == "align"
        seen.append((kind, data["prompt"]))
        return supported(operation)

    monkeypatch.setattr(engine.vision, "generate", generate)
    return seen


@pytest.mark.parametrize("route", ["rollback", "reattach", "text", "checkpoint", "upgrade", "chart"])
async def test_earlier_denial_prevents_secondary_use_and_reuse_of_an_old_draft(worker, repo, monkeypatch, route):
    repo.restrict({_KEY: "只处理合成资料"})
    engine, probe = worker
    if route == "text":
        attachment = _text_attachment(repo, "txt")
        first = repo.head().active
        assert not _interpret_text(repo, attachment, "unknown")
    else:
        _site(repo, data=_record(_picture(width=3400, height=900)) if route == "chart" else None)
        first = repo.head().previous
        if route in ("checkpoint", "upgrade"):
            if route == "upgrade":
                _read(repo, "undecided", "unknown")
            repo.rollback(first)
            _observe(engine, monkeypatch, private=_OLD)
            official.request(engine.scheduler, repo.head().revision)
            assert await engine.step(probe)
            prior = engine.batch[KEY]
            assert (_OLD in prior["overview"]) == (route == "checkpoint")
            assert _OLD in str(prior)
        _read(repo, "earlier", "blocked")
    if route == "reattach":
        _attachment(repo, _picture(width=111))
        _attachment(repo, _picture())
    else:
        repo.rollback(first)
    assert "understanding" not in repo.sources()[KEY]
    official.request(engine.scheduler, repo.head().revision)
    engine = official.OfficialWorker(engine.vision)
    seen = _observe(engine, monkeypatch)
    assert await engine.step(probe)
    draft = engine.batch[KEY]
    assert any(kind == "understand" for kind, _ in seen)
    assert not any(kind in ("verify", "align") for kind, _ in seen)
    assert not [(kind, label) for kind, label in seen if _PRIVATE in label or _INPUT in label]
    assert draft["overview"] == _SAFE and _OLD not in str(draft)
    if route in ("checkpoint", "upgrade"):
        assert prior["_stamp"] != draft["_stamp"]
    held = [p for p in draft["fragments"] if p["summary"] == _PRIVATE]
    assert len(held) == (2 if route == "chart" else 1)
    assert all(p["safety"] == ("unknown" if route == "text" else "blocked") for p in held)
    assert not any(p.get("proofs") for p in held) and not draft.get("_proofs")
    seen.clear()
    engine = official.OfficialWorker(engine.vision)
    assert await engine.step(probe) and not seen
    assert await engine.step(probe)
    assert _PRIVATE not in _body(repo)
    assert _PRIVATE not in str(repo.snapshot().official)
    assert not repo.sources()[KEY].get("reviewedFacts")
    previews, response = _search(repo, _PRIVATE)
    assert not previews and response["results"] == []
    assert not preview_store.targets(engine.queue, repo.head().revision, "model")


@pytest.mark.parametrize("kind", ["pdf", "zip", "replaced"])
async def test_a_different_page_member_or_replacement_remains_independently_reviewable(
        worker, repo, monkeypatch, kind):
    repo.restrict({_KEY: "只处理合成资料"})
    engine, probe = worker
    monkeypatch.setattr(type(engine.vision), "parallelism", 3)
    data = _picture(width=111)
    other = next(iter_fragments("poster.png", data))["image"]
    if kind == "pdf":
        original = _pdf()
        other = list(iter_fragments("poster.pdf", original))[1]["image"]
        fields = dict(url=IMAGE.replace(".png", ".pdf"), name="poster.pdf", location="PDF 第 1 页")
    elif kind == "zip":
        original = package(("a/poster.png", _picture()), ("b/poster.png", data))
        fields = dict(url=IMAGE.replace(".png", ".zip"), name="a/poster.png")
    else:
        original = _picture()
        fields = {}
    _site(repo, data=original, **fields)
    first = repo.head().previous
    _read(repo, "earlier", "blocked", **fields)
    if kind == "replaced":
        _attachment(repo, data)
    else:
        repo.rollback(first)
    seen = _observe(engine, monkeypatch, other=other)
    official.request(engine.scheduler, repo.head().revision)
    assert await engine.step(probe)
    assert not any(_PRIVATE in label for _, label in seen)
    assert ("synthesize", _PUBLIC) in seen and ("verify", _PUBLIC) in seen
    assert await engine.step(probe)
    assert _PUBLIC in _body(repo) and _PRIVATE not in _body(repo)
