"""Durable holds must reach inference before the final publication check."""

import pytest

from tests import test_published_safety_embedded as embedded
from tests.test_knowledge_batch import restart
from tests.test_knowledge_markdown import _read_edition, _write_edition
from tests.test_knowledge_published_safety import _limit
from tests.test_knowledge_store import _ID, _withdraw, repo
from tests.test_knowledge_worker import drain, service
from tests.test_review_manual import _begin, _view
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.fragment_scope import frame_key
from vastarmorai_service_manager.materials_sync import (
    knowledge_decisions, knowledge_files, knowledge_frames, knowledge_projection, knowledge_retained,
    knowledge_store, knowledge_worker, review_manual, veto,
)


def _deny(repo, verdict):
    original = embedded._issue(repo, 40)
    first = _view(repo)[0]["itemId"]
    review_manual.unsafe(repo, _begin(repo, {first: "guide"}), first, verdict)
    with database.reader(repo.path) as db:
        anchor = knowledge_retained._original(original)
        assert list(veto.index(db).safety[anchor].values()) == [verdict]
    return original


def _replace(queue, original, data):
    job = queue.create("owner", original["dataset"], queue.repository.head().revision)
    queue.upload(job, "owner", original["name"], data)
    queue.commit(job, "owner")


def _record(runner, monkeypatch, *, first="allowed"):
    def convert(item, ext, cancelled):
        assert ext == ".pptx"
        stream = (dict(page=i, png=embedded._png(size)) for i, size in enumerate((40, 42), 1))
        return "pptx-visible-v1", dict(qtPdf="6.12", libreoffice="26.2"), stream

    contexts, syntheses = {}, []
    reply = runner.vision.generate

    async def generate(probe, request, cancelled):
        assert not cancelled()
        if request.purpose == "validity":
            return "valid"
        if request.purpose == "synthesize":
            syntheses.append([p["summary"] for p in request.keywords["fragments"]])
            return "演示文稿"
        if request.purpose != "understand":
            return await reply(probe, request, cancelled)
        fragment = request.keywords["fragment"]
        label = fragment["location"]
        contexts[label] = request.keywords["context"]
        verdict = first if label == embedded._PICTURE else "allowed"
        return dict(knowledge_worker.understand.extract(fragment), summary=label, safety=verdict)

    monkeypatch.setattr(knowledge_frames, "_convert", convert)
    monkeypatch.setattr(runner.vision, "generate", generate)
    return contexts, syntheses


def _prune(repo, original, monkeypatch):
    activate = repo.activate
    monkeypatch.setattr(repo, "activate", lambda *a, **kw: activate(*a, **{**kw, "max_versions": 1}))
    embedded._issue(repo, 43, original=embedded._deck(43))
    with database.reader(repo.path) as db:
        assert all(p["digest"] != original["digest"] for p in knowledge_decisions.confirmed(db))


@pytest.mark.parametrize("verdict", ["blocked", "unknown"])
@pytest.mark.parametrize("route", ["withdraw", "prune", "reprocess"])
async def test_a_new_allow_cannot_put_a_persisted_denial_in_context(repo, service, monkeypatch, route, verdict):
    runner, probe = service
    original = _deny(repo, verdict)
    contexts, syntheses = _record(runner, monkeypatch)
    if route == "reprocess":
        runner.queue.enqueue([_ID], repo.head().revision, "reprocess")
    else:
        if route == "prune":
            _prune(repo, original, monkeypatch)
        else:
            _withdraw(repo)
        _replace(runner.queue, original, embedded._deck())
    await drain(runner, probe)
    order = [p["location"] for p in original["fragments"]]
    assert list(contexts) == order
    assert contexts[order[1]] == ""
    assert contexts[order[2]] == order[1]
    assert all(order[0] not in text for text in contexts.values())
    assert syntheses == [order[1:]]
    item = knowledge_store.entry(repo, _ID)
    assert item["digest"] == original["digest"]
    assert [p["safety"] for p in item["fragments"]] == [verdict] + ["allowed"] * 4


@pytest.mark.parametrize("permanent,private,model", [
    ("unknown", "blocked", "allowed"), ("blocked", "unknown", "allowed"),
    ("unknown", "unknown", "blocked"), ("blocked", "unknown", "unknown"),
])
async def test_published_private_and_new_verdict_use_the_strongest_hold(
        repo, service, monkeypatch, permanent, private, model):
    runner, probe = service
    original = _deny(repo, permanent)
    _prune(repo, original, monkeypatch)
    contexts, syntheses = _record(runner, monkeypatch, first=model)
    _replace(runner.queue, original, embedded._deck())
    job = runner.queue.next_job()
    reading = knowledge_frames.prepare(runner.queue, job, 0, runner.queue.load(job, 0))
    outline = list(knowledge_files.iter_fragments(reading["name"], reading["data"], frames=reading["_frames"],
                                                  outline=True, outline_text=True, manual=True))
    layout = knowledge_projection.layout_id(reading["digest"], [], outline, reading["_frames"])
    anchor = knowledge_retained._original(original)
    token = knowledge_retained._frame(layout, frame_key(original["fragments"][0]))
    with runner.queue._db() as db:
        knowledge_retained.store(db, [(anchor, token, private)])
    await drain(runner, probe)
    assert len(contexts) == 5 and all(embedded._PICTURE not in text for text in contexts.values())
    assert len(syntheses) == 1 and embedded._PICTURE not in syntheses[0]
    item = knowledge_store.entry(repo, _ID)
    assert item["skipLayout"] == layout != original["skipLayout"]
    assert [p["safety"] for p in item["fragments"]] == ["blocked"] + ["allowed"] * 4


async def test_matching_bytes_under_another_owner_do_not_inherit_a_hold(repo, service, monkeypatch):
    runner, probe = service
    original = _deny(repo, "blocked")
    _prune(repo, original, monkeypatch)
    contexts, syntheses = _record(runner, monkeypatch)
    _replace(runner.queue, dict(original, dataset="第二组"), embedded._deck())
    await drain(runner, probe)
    other, = [row for row in knowledge_store.list_entries(repo) if row["id"] != _ID]
    assert other["digest"] == original["digest"] and other["dataset"] == "第二组"
    order = [p["location"] for p in original["fragments"]]
    assert contexts[order[1]] == order[0]
    assert syntheses == [order]
    assert all(p["safety"] == "allowed" for p in knowledge_store.entry(repo, other["id"])["fragments"])


async def test_a_revision_change_after_the_bulk_read_pauses_before_the_first_request(repo, service, monkeypatch):
    runner, probe = service
    stale = knowledge_retained.history(repo, [_ID])
    original = _deny(repo, "blocked")
    _prune(repo, original, monkeypatch)
    contexts, syntheses = _record(runner, monkeypatch)
    _replace(runner.queue, original, embedded._deck())
    with monkeypatch.context() as patch:
        patch.setattr(knowledge_retained, "history", lambda *_: stale)
        with pytest.raises(knowledge_worker._Pause):
            await runner.step(probe)
        assert not contexts and not syntheses
    await drain(runner, probe)
    assert len(contexts) == 5 and embedded._PICTURE not in syntheses[0]


async def _pause_after_first(runner, probe, contexts, monkeypatch):
    reply = runner.vision.generate

    async def pause(probe, request, cancelled):
        if request.purpose == "understand" and contexts:
            raise knowledge_worker._Pause
        return await reply(probe, request, cancelled)

    with monkeypatch.context() as patch:
        patch.setattr(runner.vision, "generate", pause)
        with pytest.raises(knowledge_worker._Pause):
            await runner.step(probe)


async def test_paused_reader_reuses_the_verified_frame_outline_and_rechecks_denials(repo, service, monkeypatch):
    runner, probe = service
    original = _deny(repo, "unknown")
    _prune(repo, original, monkeypatch)
    contexts, syntheses = _record(runner, monkeypatch)
    _replace(runner.queue, original, embedded._deck())
    iterate = knowledge_files.iter_fragments
    outlines = []

    def count(*args, **kwargs):
        if kwargs.get("outline"):
            outlines.append(args[0])
        return iterate(*args, **kwargs)

    monkeypatch.setattr(knowledge_worker, "iter_fragments", count)
    monkeypatch.setattr(knowledge_files, "iter_fragments", count)
    await _pause_after_first(runner, probe, contexts, monkeypatch)
    assert list(contexts) == [embedded._PICTURE]
    await drain(restart(runner), probe)
    assert len(contexts) == 5 and embedded._PICTURE not in syntheses[0]
    assert all(embedded._PICTURE not in text for text in contexts.values())
    assert outlines == [original["name"]]


async def test_missing_slide_text_requires_the_original_occurrence_when_resuming(repo, service, monkeypatch):
    runner, probe = service
    data = embedded._deck(note=True)
    label = "幻灯片 1"
    original = embedded._issue(repo, 40, original=data, gap=label)
    _prune(repo, original, monkeypatch)
    with database.reader(repo.path) as db:
        assert list(veto.index(db).safety[knowledge_retained._original(original)].values()) == ["blocked"]
    contexts, syntheses = _record(runner, monkeypatch)
    _replace(runner.queue, original, data)
    await _pause_after_first(runner, probe, contexts, monkeypatch)
    assert list(contexts) == [label]
    await drain(restart(runner), probe)
    assert all(label not in text.splitlines() for text in contexts.values())
    assert syntheses == [list(contexts)[1:]]
    item = knowledge_store.entry(repo, _ID)
    assert item["digest"] == original["digest"]
    assert [p["location"] for p in item["fragments"] if p["safety"] != "allowed"] == [label]


async def test_pruned_unsealed_text_matches_by_layout_and_position(repo, service, monkeypatch):
    runner, probe = service
    text = ("同文异处的原件记录" * 12 + "。\n") * 90
    original = _write_edition(repo, _limit(await _read_edition(text)))
    order = [p["location"] for p in original["fragments"]]
    assert len(order) >= 3
    activate = repo.activate
    monkeypatch.setattr(repo, "activate", lambda *a, **kw: activate(*a, **{**kw, "max_versions": 1}))
    _write_edition(repo, await _read_edition("其他原件"))
    contexts, syntheses = _record(runner, monkeypatch)
    _replace(runner.queue, original, text.encode())
    await drain(runner, probe)
    assert contexts[order[1]] == ""
    assert contexts[order[2]] == order[1]
    assert syntheses == [order[1:]]
