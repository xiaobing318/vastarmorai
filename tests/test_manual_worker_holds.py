"""A private manual restriction stops the next evidence request at the worker boundary."""

import json

import pytest

from tests.evidence_fixtures import reviewed
from tests.review_responses import supported
from tests.test_knowledge_batch import restart
from tests.test_knowledge_files import _picture, _record
from tests.test_knowledge_readings import _blind, _reading
from tests.test_knowledge_store import _ID, _publish, _request, repo
from tests.test_knowledge_worker import drain, service, submit
from vastarmorai_mcp_materials.fragment_scope import frame_key
from vastarmorai_service_manager.materials_sync import (
    knowledge_files, knowledge_projection, knowledge_retained, knowledge_store, knowledge_understand, review_safety,
)
from vastarmorai_service_manager.materials_sync.vision import _Pause


def _watch(runner, monkeypatch, *, first="allowed", blind="allowed", align="allowed"):
    events = []

    async def generate(probe, operation, cancelled):
        assert not cancelled()
        purpose, values = operation.purpose, operation.keywords
        events.append(purpose)
        if purpose == "validity":
            return "valid"
        if purpose == "understand":
            fragment = values.get("fragment") or values["overview"]
            assert "首段私有说明" not in values.get("context", "")
            head = events.count("understand") == 1
            result = knowledge_understand.extract(fragment)
            result.update(summary="首段私有说明" if head else "后文说明", safety=first if head else "allowed")
            if "detail" in values:
                result["chart"] = True
                return [result, dict(knowledge_understand.extract(values["detail"]), summary="图表局部",
                                     safety=result["safety"])]
            if fragment["image"] and not fragment["records"]:
                result["pending"].append(knowledge_understand.visual_fact(_reading()))
            return result
        if purpose == "verify":
            assert values["image"]
            return _blind(_reading(), blocked=blind == "blocked")
        if purpose == "align":
            reply = json.loads(supported(operation))
            reply["blocked"] = align == "blocked"
            return json.dumps(reply)
        assert purpose == "synthesize"
        assert all(p["summary"] != "首段私有说明" for p in values["fragments"])
        return "后文综合"

    monkeypatch.setattr(runner.vision, "generate", generate)
    return events


def _only(repo):
    row, = knowledge_store.list_entries(repo)
    return knowledge_store.entry(repo, row["id"])


@pytest.mark.parametrize("verdict", ["unknown", "blocked"])
@pytest.mark.parametrize("kind", ["image", "native", "text"])
async def test_held_first_read_stops_before_blind_or_alignment(repo, service, monkeypatch, verdict, kind):
    runner, probe = service
    events = _watch(runner, monkeypatch, first=verdict)
    if kind == "text":
        data, name = b"Source passage.", "note.txt"
    elif kind == "image":
        data, name = _picture(), "source.png"
    else:
        data, name = _record(_picture(width=3400, height=900)), "chart.png"
    submit(runner.queue, data, name)
    await drain(runner, probe)
    assert events == ["validity", "understand"]
    item = _only(repo)
    assert knowledge_store.original(repo, item["id"])[0] == data
    assert not item["overview"] and item["fragments"][0]["summary"] == "首段私有说明"
    for part in item["fragments"]:
        assert part["safety"] == verdict and not part["proofs"] and not part["facts"]
        assert "_review" not in part and not part.get("automatic")
    first = item["fragments"][0]
    if kind == "native":
        assert len(item["fragments"]) == 2 and first["records"][0]["median"] == 42
    else:
        assert first["pending"] and all(first["deferred"][s] == review_safety.REASON for s in first["pending"])


async def test_an_alignment_refusal_stops_remaining_batches(repo, service, monkeypatch):
    runner, probe = service
    events = _watch(runner, monkeypatch, align="blocked")
    data = "\n\n".join(f"Report {i}." for i in range(66)).encode()
    submit(runner.queue, data)
    await drain(runner, probe)
    part, = _only(repo)["fragments"]
    assert len(part["candidates"]) == 66 and part["safety"] == "blocked"
    assert events == ["validity", "understand", "align"]
    assert not part["facts"] and not part.get("automatic")
    assert "verify" in part["actualByStage"] and "_review" not in part
    assert [p["index"] for p in part["proofs"]] == list(range(32))
    assert all(p["decision"] == "uncertain" and p["input"] for p in part["proofs"])


@pytest.mark.parametrize("verdict", ["blocked", "unknown"])
async def test_a_newly_held_verifying_checkpoint_skips_the_first_unsent_call(repo, service, monkeypatch, verdict):
    runner, probe = service
    events = _watch(runner, monkeypatch)
    submit(runner.queue, _picture(), "sample.png")
    assert await runner.step(probe) and await runner.step(probe)
    item = _only(repo)
    generate = runner.vision.generate

    async def pause(probe, operation, cancelled):
        if operation.purpose == "verify":
            raise _Pause
        return await generate(probe, operation, cancelled)

    with monkeypatch.context() as patch:
        patch.setattr(runner.vision, "generate", pause)
        with pytest.raises(_Pause):
            await runner.step(probe)
    draft = runner.queue.read(runner.queue.next_job(), 0)
    assert draft["verifying"]["safety"] == "allowed"
    token = knowledge_retained._frame(draft["skipLayout"], frame_key(draft["verifying"]))
    with runner.queue._db() as db:
        knowledge_retained.store(db, [(knowledge_retained._original(item), token, verdict)])
    await drain(restart(runner), probe)
    assert events == ["validity", "understand"]
    part, = _only(repo)["fragments"]
    assert part["safety"] == verdict and part["pending"] and not part["proofs"]


async def test_private_text_never_enters_alignment_or_neighbour_context(repo, service, monkeypatch):
    runner, probe = service
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 8)
    events = _watch(runner, monkeypatch, first="unknown")
    submit(runner.queue, b"First.\nNext.\nEnd.")
    await drain(runner, probe)
    assert events == ["validity", "understand", "validity", "understand", "align",
                      "validity", "understand", "align", "synthesize"]
    item = _only(repo)
    assert item["overview"] == "后文综合"
    assert [p["facts"] for p in item["fragments"]] == [[], ["Next."], ["End."]]


async def test_blind_refusal_checkpoint_restarts_without_repeating_or_aligning(repo, service, monkeypatch):
    runner, probe = service
    events = _watch(runner, monkeypatch, blind="blocked")
    submit(runner.queue, _picture(), "sample.png")
    assert await runner.step(probe) and await runner.step(probe)
    save = runner.queue.save

    def stop_after_saving(job, i, draft, **options):
        save(job, i, draft, **options)
        if draft.get("verifying", {}).get("_review"):
            raise _Pause

    with monkeypatch.context() as patch:
        patch.setattr(runner.queue, "save", stop_after_saving)
        with pytest.raises(_Pause):
            await runner.step(probe)
    draft = runner.queue.read(runner.queue.next_job(), 0)
    saved = draft["verifying"]
    assert saved["safety"] == "blocked" and len(saved["_review"]["replies"]) == 1
    assert "verify" in saved["actualByStage"]
    await drain(restart(runner), probe)
    part, = _only(repo)["fragments"]
    assert events == ["validity", "understand", "verify"]
    assert part["actualByStage"] == saved["actualByStage"] and "_review" not in part
    assert part["safety"] == "blocked" and part["summary"] == saved["summary"]
    assert part["pending"] == saved["pending"] and not part["facts"]


async def test_manual_decision_keeps_its_occurrence_on_a_newly_blocked_read(repo, service, monkeypatch):
    runner, probe = service
    data = b"First.\n\nNext."
    item = dict(_request(repo, data=data), name="sample.txt", related={})
    view, = knowledge_files.iter_fragments(item["name"], data)
    part = knowledge_understand.extract(view)
    part.update(owner=_ID, facts=["First."], approved=["First."], pending=["Next."], safety="allowed")
    outline = list(knowledge_files.iter_fragments(item["name"], data, outline=True, outline_text=True))
    item.update(fragments=[part], skipLayout=knowledge_projection.layout_id(item["digest"], [], outline))
    _publish(repo, reviewed(item))
    prior = _only(repo)["fragments"][0]["proofs"][0]
    assert prior["manual"] == "approved"
    events = _watch(runner, monkeypatch, first="blocked")
    runner.queue.enqueue([_ID], repo.head().revision, "reprocess")
    await drain(runner, probe)
    part, = _only(repo)["fragments"]
    assert events == ["validity", "understand"]
    assert part["safety"] == "blocked" and part["facts"] == ["First."] and part["pending"] == ["Next."]
    assert part["proofs"] == [prior] and part["deferred"]["Next."] == review_safety.REASON
