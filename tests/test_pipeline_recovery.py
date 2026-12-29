"""Resume exact source evidence after a policy change, partial reading or transfer."""

import json

import pytest

from tests.fixtures.manual_store import repo
from tests.fixtures.website_review import site
from vastarmorai_service_manager.materials_sync import knowledge_understand, knowledge_worker
from vastarmorai_service_manager.materials_sync import official_understanding as official
from vastarmorai_service_manager.materials_sync.vision import _Pause


@pytest.mark.parametrize("single", [True, False])
async def test_migrated_manual_approval_does_not_hide_an_identical_pending_row(repo, monkeypatch, tmp_path, single):
    from tests.review_responses import response
    from tests.fixtures.manual_store import _migrate
    from tests.fixtures.manual_worker import service, submit, drain
    from vastarmorai_mcp_materials import evidence_projection
    from vastarmorai_service_manager.materials_sync import knowledge_store as store

    windows = []

    def start(repository):
        runner, probe = service.__wrapped__(repository, monkeypatch)

        async def generate(probe, operation, cancelled):
            if operation.purpose == "validity":
                return "valid"
            if operation.purpose == "understand":
                return {**knowledge_understand.extract(operation.keywords["fragment"]),
                        "summary": "现场压力上限", "safety": "allowed"}
            assert operation.purpose == "align"
            payload = json.loads(operation.keywords["prompt"].rsplit("\n", 1)[1])
            indices = payload["原序号"]
            windows.append(indices)
            assert payload["原行号"] == [index + 2 for index in indices]
            assert payload["候选"] == payload["证据"]
            # Each row has its own reopened witness, even when its text is identical.
            return response(*((i, i, "uncertain") for i in range(len(indices))))

        monkeypatch.setattr(runner.vision, "generate", generate)
        return runner, probe

    async def complete(worker, probe, action, **review):
        revision = worker.repository.head().revision
        job = worker.queue.enqueue([uid], revision, action, **review)
        await drain(worker, probe)
        result, = [row for row in worker.queue.status() if row["id"] == job]
        assert result["status"] == "completed", result["message"]
        assert worker.repository.head().revision != revision

    def published(repository):
        refs = repository.snapshot().knowledge[uid]["fragments"][0]["factRefs"]
        item = store.entry(repository, uid)
        approvals = evidence_projection.approved(item["fragments"][0], item["skipLayout"])
        assert set(approvals) == {ref["index"] for ref in refs}
        assert all(proof.get("manual") == "approved" for proof in approvals.values())
        return [(ref["index"], ref["row"]) for ref in refs]

    runner, probe = start(repo)
    batch = submit(runner.queue, "工位,压力(Pa)\n甲,10\n甲,10".encode(), "压力.csv")
    await drain(runner, probe)
    assert runner.queue.batch_status(batch)[0]["status"] == "completed"
    row, = store.list_entries(repo)
    uid = row["id"]
    await complete(runner, probe, "approve", fragment=0, fact=0, kind="fact")
    assert published(repo) == [(0, 2)]
    copied = _migrate(repo, tmp_path / "新库", version=repo.head().active if single else None)
    assert published(copied) == [(0, 2)]
    runner, probe = start(copied)
    await complete(runner, probe, "reprocess")
    assert windows == [[0, 1], [1]]
    part, = store.entry(copied, uid)["fragments"]
    first, second = part["candidates"]
    assert first == second and part["facts"] == [first] and part["pending"] == [second]
    assert published(copied) == [(0, 2)]
    await complete(runner, probe, "approve", fragment=0, fact=1, kind="fact")
    assert published(copied) == [(0, 2), (1, 3)]


def _manual(repo, data):
    from tests.fixtures.manual_store import _KEY
    from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
    from tests.fixtures.website_review import _prepare
    from tests.fixtures.website_store import _MANUAL, _PDF
    from vastarmorai_service_manager.materials_sync import adapters

    repo.restrict({_KEY: "仅测试附件"})
    record = adapters.Record(_MANUAL, ORIGIN + "/Manual/", "说明", "user_manual", "# 说明",
                             "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                             asset_urls=(_PDF,), source_only=True)
    _prepare(repo, [record], data)


@pytest.mark.parametrize("source", ["official", "knowledge"])
async def test_changing_only_interpretation_mid_review_preserves_earlier_batches(repo, monkeypatch, source):
    import struct
    import zlib

    from tests.pipeline_responses import matching
    from tests.fixtures.manual_inputs import _picture, _record
    from tests.fixtures.manual_store import _KEY
    from tests.fixtures.manual_worker import service, submit, drain
    from tests.fixtures.website_store import _attach
    from tests.fixtures.website_store import _IMAGE
    from tests.fixtures.website_worker import worker
    from tests.fixtures.reasoning import _select
    from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_store as store

    png = _picture()
    row, = next(knowledge_files.iter_fragments("image.png", _record(png)))["records"]
    rows = [dict(row, concurrency=i + 1) for i in range(47)]
    chunk = b"tEXtRecords\0" + json.dumps(rows).encode()
    png = png[:-12] + struct.pack(">I", len(chunk) - 4) + chunk + struct.pack(">I", zlib.crc32(chunk)) + png[-12:]
    test_service = service.__wrapped__(repo, monkeypatch)
    runner, probe = worker.__wrapped__(test_service) if source == "official" else test_service
    vision = runner.vision
    _select(vision, "low")
    vision._effective["verify"] = "high"
    reads, approvals = [], []
    paused = False

    async def generate(probe, operation, cancelled):
        nonlocal paused
        if operation.purpose == "validity":
            return "valid"
        if operation.purpose == "understand":
            view = operation.keywords["fragment"]
            reads.append(view["location"])
            return {**knowledge_understand.extract(view), "summary": "测试图表", "safety": "allowed"}
        if operation.purpose == "synthesize":
            return "测试说明"
        if operation.purpose == "verify":
            return '{"blocked":false,"facts":[]}'
        assert operation.purpose == "align"
        payload = json.loads(operation.keywords["prompt"].rsplit("\n", 1)[1])
        if approvals and not paused:
            paused = True
            raise _Pause
        approvals.extend(payload["原序号"])
        return matching(operation)

    monkeypatch.setattr(vision, "generate", generate)
    if source == "official":
        _attach(repo, _IMAGE, png)
        official.request(runner.scheduler, repo.head().revision)
    else:
        submit(runner.queue, png, "data.png")
        assert await runner.step(probe) and await runner.step(probe)
    with pytest.raises(_Pause):
        await runner.step(probe)
    assert approvals and len(approvals) < len(rows)
    _select(vision, "high")
    if source == "official":
        restarted = official.OfficialWorker(vision)
        assert await restarted.step(probe) and await restarted.step(probe)
        item = repo.sources()[_KEY]["understanding"]
    else:
        await drain(knowledge_worker.KnowledgeWorker(vision), probe)
        row, = store.list_entries(repo)
        item = store.entry(repo, row["id"])
    assert approvals == list(range(len(rows)))
    assert reads.count("图片 总览") == 1
    chart, = [p for p in item["fragments"] if p.get("records")]
    assert item["reasoningEffort"] == "high"
    assert chart["actualByStage"]["understand"] == "low" and chart["actualByStage"]["verify"] == "high"


@pytest.mark.parametrize("source", ["official", "knowledge"])
@pytest.mark.parametrize("case", ["missing-projection", "incomplete-first", "incomplete-sibling"])
async def test_unseen_pixels_or_truncated_ranges_block_the_frame_but_not_verified_text(repo, monkeypatch, source, case):
    from tests.fixtures.manual_inputs import _pdf
    from tests.fixtures.manual_worker import service, submit, drain
    from tests.fixtures.website_store import _MANUAL
    from tests.fixtures.website_worker import worker
    from tests.fixtures.website_worker import drain as finish
    from vastarmorai_mcp_materials.fragment_scope import checked_part, frame_key, unavailable_frames
    from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_store as store

    test_service = service.__wrapped__(repo, monkeypatch)
    runner, probe = worker.__wrapped__(test_service) if source == "official" else test_service
    if case == "missing-projection":
        runner.vision.identities["visual"] = ""
        data = _pdf([b"BT /F1 4 Tf 3 44 Td (Read ok.) Tj ET"])
    else:
        monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 24 if case == "incomplete-first" else 16)
        data = _pdf([b"BT /F1 4 Tf 3 44 Td (Read ok. 123456789012345678901234567 kg) Tj ET"])

    async def answer(client, slot, fragment, context):
        return {**knowledge_understand.extract(fragment), "summary": "测试文字"}

    async def overview(client, slot, fragments):
        return "测试说明"

    monkeypatch.setattr(knowledge_understand, "understand", answer)
    monkeypatch.setattr(knowledge_understand, "synthesize", overview)
    if source == "official":
        _manual(repo, data)
        official.request(runner.scheduler, repo.head().revision)
        await finish(runner, probe)
        item = repo.sources()[_MANUAL]["understanding"]
        view = repo.snapshot().official[_MANUAL]
    else:
        submit(runner.queue, data, "图文.pdf")
        await drain(runner, probe)
        row, = store.list_entries(repo)
        item = store.entry(repo, row["id"])
        view = repo.snapshot().knowledge[row["id"]]
    parts = item["fragments"]
    assert parts[0]["channels"] == dict(text=True, image=case != "missing-projection", records=False)
    if case == "missing-projection":
        assert not parts[0]["unreviewedText"]
    else:
        assert parts[0]["unreviewedText"] == ([[9, 24]] if case == "incomplete-first" else [])
        assert all(p["unreviewedText"] == [[0, len(p["text"])]] for p in parts[1:])
    spans = [(i, part["location"], *span) for i, part in enumerate(parts) for span in part["unreviewedText"]]
    revision = repo.head().revision
    queue = store.text_gaps(repo, revision, 1, 1)
    assert queue["total"] == queue["manual" if source == "knowledge" else "official"] == len(spans)
    if source == "knowledge":
        assert row["unreviewedTextCount"] == len(spans)
        assert not row["pending"]
    for n, (index, location, start, end) in enumerate(spans, 1):
        gap, = store.text_gaps(repo, revision, n, 1)["items"]
        assert (gap["fragment"], gap["location"], gap["start"], gap["end"]) == (index, location, start, end)
        assert "text" not in gap and gap["path"] == (_MANUAL if source == "official" else f"Knowledge/{row['id']}.md")
    visible = view["fragments"][0]
    assert visible["facts"] == ["Read ok."]
    assert frame_key(visible) in unavailable_frames(view)
    with pytest.raises(ValueError):
        checked_part(view, 0)


async def test_skipped_frame_automatic_claim_cannot_reappear_after_another_decision_or_transfer(
        repo, monkeypatch, tmp_path):
    from tests.fixtures.manual_inputs import _pdf
    from tests.fixtures.manual_store import _migrate
    from tests.fixtures.manual_worker import service, submit, drain
    from vastarmorai_mcp_materials import evidence_projection
    from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_store as store
    from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial

    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 20)
    data = _pdf([b"BT /F1 5 Tf 3 44 Td (Alpha unit blue. Hidden cell.) Tj ET"])
    first, second = knowledge_files.iter_fragments("sample.pdf", data)
    excluded = second["text"].strip()
    manual = "色标含义待复核"

    async def answer(client, slot, fragment, context):
        if fragment["location"] == second["location"]:
            raise EmptyMaterial
        return {**knowledge_understand.extract(fragment), "summary": "同一页设备信息",
                "pending": [excluded, manual], "safety": "allowed"}

    async def blind(client, slot, *, prompt, image, json_object):
        assert image and excluded not in prompt
        return json.dumps({"blocked": False, "facts": [excluded]})

    def start(repository):
        runner, probe = service.__wrapped__(repository, monkeypatch)
        monkeypatch.setattr(knowledge_understand, "understand", answer)
        monkeypatch.setattr(knowledge_worker.evidence_review.vision_model, "deep_complete", blind)
        return runner, probe

    def check(repository):
        item = store.entry(repository, uid)
        part, = item["fragments"]
        index = part["candidates"].index(excluded)
        proof = evidence_projection.decisions(part, item["skipLayout"])[index]
        assert proof["decision"] == "supported" and proof["withheld"]
        assert index not in evidence_projection.approved(part, item["skipLayout"])
        assert part["facts"] == [first["text"].strip()] and excluded in part["pending"]
        view = repository.snapshot().knowledge[uid]["fragments"][0]
        assert view["facts"] == part["facts"] and excluded not in str(view)
        return part

    runner, probe = start(repo)
    submit(runner.queue, data, "mixed.pdf")
    await drain(runner, probe)
    row, = store.list_entries(repo)
    uid = row["id"]
    part = check(repo)
    runner.queue.enqueue([uid], repo.head().revision, "reject", fragment=0,
                         kind="fact", fact=part["candidates"].index(manual))
    await drain(runner, probe)
    assert manual in check(repo)["rejected"]
    copied = _migrate(repo, tmp_path / "迁入", version=repo.head().active)
    sealed, = store.entry(copied, uid)["fragments"]
    assert sealed["facts"] == [first["text"].strip()] and sealed["frameBlocked"]
    assert manual not in str(sealed) and excluded not in sealed["candidates"]
    assert copied.snapshot().knowledge == repo.snapshot().knowledge
    runner, probe = start(copied)
    runner.queue.enqueue([uid], copied.head().revision, "reprocess")
    await drain(runner, probe)
    check(copied)


async def test_reordering_related_originals_cannot_reuse_a_screened_position():
    from copy import deepcopy
    from tests.fixtures.manual_inputs import _picture

    source = dict(name="page.html", data=b'<p>Text</p><img src="a.png"><img src="b.png">',
                  related={"a.png": _picture(), "b.png": _picture(width=80)})
    stages, snapshots = [], []

    async def generate(operation):
        stages.append(operation.purpose)
        if operation.purpose == "validity":
            return "valid"
        raise _Pause

    for _ in range(2):
        with pytest.raises(_Pause):
            await knowledge_worker.interpret(source, {}, snapshots[-1] if snapshots else None,
                                             dict(text="m", visual="v"), generate,
                                             lambda value: snapshots.append(deepcopy(value)), lambda: False)
        source["related"] = dict(reversed(list(source["related"].items())))
    assert stages == ["validity", "understand"] * 2
    assert snapshots[0]["skipLayout"] != snapshots[1]["skipLayout"]


async def test_changed_revision_after_delivery_rechecks_the_original_before_saving(repo, monkeypatch):
    from tests.fixtures.manual_store import _KEY
    from tests.fixtures.manual_worker import service, submit

    runner, probe = service.__wrapped__(repo, monkeypatch)
    submit(runner.queue)
    assert await runner.step(probe) and await runner.step(probe)
    generate = runner.vision.generate

    async def switch(probe, operation, cancelled):
        result = await generate(probe, operation, cancelled)
        if operation.purpose == "validity":
            repo.restrict({_KEY: "修改版面"})
        return result

    monkeypatch.setattr(runner.vision, "generate", switch)
    with pytest.raises(_Pause):
        await runner.step(probe)
    job = runner.queue.next_job()
    assert not (runner.queue.read(job, 0) or {}).get("_readings")


@pytest.mark.parametrize("source", ["official", "knowledge"])
@pytest.mark.parametrize("restricted", [False, True])
async def test_excluded_pdf_segment_keeps_verified_original_but_never_exposes_its_frame(
        repo, monkeypatch, source, restricted):
    from tests.fixtures.manual_inputs import _pdf
    from tests.fixtures.manual_worker import service, submit, drain
    from tests.fixtures.website_store import _MANUAL
    from tests.fixtures.website_worker import worker
    from tests.fixtures.website_worker import drain as finish
    from vastarmorai_mcp_materials.fragment_scope import checked_part, frame_key, unavailable_frames
    from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_store as store
    from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary

    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 20)
    data = _pdf([b"BT /F1 5 Tf 3 44 Td (Alpha unit blue. Hidden cell.) Tj ET"])
    first, second = knowledge_files.iter_fragments("sample.pdf", data)
    excluded = second["text"].strip()
    test_service = service.__wrapped__(repo, monkeypatch)
    runner, probe = worker.__wrapped__(test_service) if source == "official" else test_service

    async def answer(client, slot, fragment, context):
        if fragment["location"] == second["location"]:
            if restricted:
                raise MissingSummary(fragment["location"], blocked=True)
            raise EmptyMaterial
        return {**knowledge_understand.extract(fragment), "summary": excluded,
                "pending": [excluded], "safety": "allowed"}

    async def blind(client, slot, *, prompt, image, json_object):
        assert image and excluded not in prompt
        return json.dumps({"blocked": False, "facts": [excluded]})

    monkeypatch.setattr(knowledge_understand, "understand", answer)
    monkeypatch.setattr(knowledge_worker.evidence_review.vision_model, "deep_complete", blind)
    if source == "official":
        _manual(repo, data)
        official.request(runner.scheduler, repo.head().revision)
        await finish(runner, probe)
        item = repo.sources()[_MANUAL]["understanding"]
        view = repo.snapshot().official.get(_MANUAL, {})
    else:
        submit(runner.queue, data, "图文.pdf")
        await drain(runner, probe)
        row, = store.list_entries(repo)
        item = store.entry(repo, row["id"])
        view = repo.snapshot().knowledge.get(row["id"], {})
    part, = item["fragments"]
    assert part["summary"] == "" and not item.get("overview")
    assert excluded not in str(view)
    if restricted:
        assert part["safety"] == "blocked"
        assert not any(p.get("facts") for p in view.get("fragments", ()))
    else:
        visible, = view["fragments"]
        assert visible["facts"] == [first["text"].strip()]
        assert frame_key(visible) in unavailable_frames(view)
        with pytest.raises(ValueError):
            checked_part(view, 0)


@pytest.mark.parametrize(("source", "interrupted"), [
    ("official", "verify"), ("knowledge", "verify"), ("knowledge", "understand"),
    ("official", "synthesize"), ("knowledge", "synthesize"),
])
async def test_changing_interpretation_during_following_page_does_not_reopen_finished_review(
        repo, monkeypatch, source, interrupted):
    from tests.pipeline_responses import matching
    from tests.fixtures.manual_inputs import _pdf
    from tests.fixtures.manual_worker import service, submit, drain
    from tests.fixtures.website_store import _MANUAL
    from tests.fixtures.website_worker import worker
    from tests.fixtures.website_worker import drain as finish
    from tests.fixtures.reasoning import _select
    from vastarmorai_service_manager.materials_sync import knowledge_store as store

    data = _pdf([b"BT /F1 5 Tf 3 44 Td (First sheet) Tj ET", b"BT /F1 5 Tf 3 44 Td (Second sheet) Tj ET"])
    test_service = service.__wrapped__(repo, monkeypatch)
    runner, probe = worker.__wrapped__(test_service) if source == "official" else test_service
    vision = runner.vision
    _select(vision, "low")
    vision._effective["verify"] = "high"
    reads, approvals, calls = [], [], []
    paused = False

    async def generate(probe, operation, cancelled):
        nonlocal paused
        calls.append((operation.purpose, vision.effort(operation.purpose)))
        if not paused and operation.purpose == interrupted and (approvals or interrupted == "synthesize"):
            paused = True
            raise _Pause
        if operation.purpose == "validity":
            return "valid"
        if operation.purpose == "understand":
            view = operation.keywords["fragment"]
            reads.append(view["text"].strip())
            return {**knowledge_understand.extract(view), "summary": "设备说明", "safety": "allowed"}
        if operation.purpose == "synthesize":
            return "双页说明"
        if operation.purpose == "verify":
            return '{"blocked":false,"facts":[]}'
        assert operation.purpose == "align"
        payload = json.loads(operation.keywords["prompt"].rsplit("\n", 1)[1])
        approvals.extend(payload["候选"].values())
        return matching(operation)

    monkeypatch.setattr(vision, "generate", generate)
    if source == "official":
        _manual(repo, data)
        official.request(runner.scheduler, repo.head().revision)
    else:
        submit(runner.queue, data, "图文.pdf")
        assert await runner.step(probe) and await runner.step(probe)
    with pytest.raises(_Pause):
        await runner.step(probe)
    if interrupted == "synthesize":
        # Website synthesis precedes attachment checks. Manual intake reviews each page first.
        assert approvals == ([] if source == "official" else ["First sheet", "Second sheet"])
    else:
        assert approvals == ["First sheet"]
    _select(vision, "high")
    if source == "official":
        await finish(official.OfficialWorker(vision), probe)
        item = repo.sources()[_MANUAL]["understanding"]
    else:
        await drain(knowledge_worker.KnowledgeWorker(vision), probe)
        row, = store.list_entries(repo)
        item = store.entry(repo, row["id"])
    assert item["reasoningEffort"] == "high"
    if source == "official":
        assert item["executionProcessor"] == official._processor(vision.execution)
    assert approvals == ["First sheet", "Second sheet"]
    assert reads == ["First sheet", "Second sheet"]
    if interrupted == "synthesize":
        assert [level for stage, level in calls if stage == "synthesize"] == ["low", "high"]
        for stage in ("validity", "understand", "verify", "align"):
            assert sum(name == stage for name, _ in calls) == 2
        assert item["overview"] == "双页说明"
    first, second = item["fragments"]
    assert first["actualByStage"]["understand"] == "low"
    assert second["actualByStage"]["understand"] == ("high" if interrupted == "understand" else "low")
    assert first["actualByStage"]["verify"] == second["actualByStage"]["verify"] == "high"


async def test_late_official_transcription_updates_publication_level_only(site, monkeypatch):
    import asyncio

    from tests.pipeline_responses import matching
    from tests.fixtures.manual_inputs import _picture
    from tests.fixtures.manual_worker import service
    from tests.fixtures.website_review import IMAGE, KEY, MODEL, TRANSCRIPT, _run
    from tests.fixtures.website_worker import worker
    from tests.fixtures.website_worker import drain
    from tests.fixtures.reasoning import _select
    from vastarmorai_service_manager.materials_sync import reviews

    repo, pages = site
    pages[IMAGE] = _picture()
    await asyncio.to_thread(_run, repo)
    engine, probe = worker.__wrapped__(service.__wrapped__(repo, monkeypatch))
    vision = engine.vision
    _select(vision, "low")
    calls = []

    async def generate(probe, operation, cancelled):
        calls.append(operation.purpose)
        if operation.purpose == "validity":
            return "valid"
        if operation.purpose == "understand":
            return {**knowledge_understand.extract(operation.keywords["fragment"]),
                    "summary": "品牌资料", "safety": "allowed"}
        if operation.purpose in ("synthesize", "diff"):
            return "本期品牌说明"
        if operation.purpose == "verify":
            return json.dumps({"blocked": False, "facts": [TRANSCRIPT]})
        assert operation.purpose == "align"
        return matching(operation)

    monkeypatch.setattr(vision, "generate", generate)
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    before = repo.sources()[KEY]["understanding"]
    assert before["reasoningEffort"] == "low"
    reviews.submit_image(repo, reviews.next_image(repo, MODEL), MODEL, TRANSCRIPT)
    _select(vision, "high")
    calls.clear()
    await drain(official.OfficialWorker(vision), probe)
    assert calls == ["verify", "align"]
    after = repo.sources()[KEY]["understanding"]
    assert after["reasoningEffort"] == "high" and after["executionProcessor"] == official._processor(vision.execution)
    picture, = (part for part in after["fragments"] if part["visual"])
    assert picture["actualByStage"]["understand"] == "low" and picture["actualByStage"]["verify"] == "high"


async def test_synthesis_resume_rechecks_original_layout_model_and_proofs():
    from copy import deepcopy
    from hashlib import sha256

    from tests.pipeline_responses import staged
    from tests.fixtures.manual_inputs import _pdf
    from vastarmorai_service_manager.materials_sync.pipeline import progress

    data = _pdf([b"BT /F1 5 Tf 3 44 Td (First sheet) Tj ET", b"BT /F1 5 Tf 3 44 Td (Second sheet) Tj ET"])
    source = dict(name="notes.pdf", data=data, digest=sha256(data).hexdigest(), related={})
    saved = []

    @staged
    async def generate(operation):
        if operation.purpose == "synthesize":
            raise _Pause
        if operation.purpose == "verify":
            return '{"blocked":false,"facts":[]}'
        assert operation.purpose == "understand"
        return {**knowledge_understand.extract(operation.keywords["fragment"]), "summary": "设备说明"}

    identities = dict(text="text", visual="image")
    with pytest.raises(_Pause):
        await knowledge_worker.interpret(source, {}, None, identities, generate,
                                         lambda value: saved.append(deepcopy(value)), lambda: False,
                                         execution=dict(text="low", visual="low"))
    completed = saved[-1]
    assert len(completed["fragments"]) == 2 and completed.get("_synthesis")

    def resume(checkpoint, item=source, models=identities):
        return knowledge_worker._resume(item, checkpoint, dict(text="high", visual="high"), lambda: False, {}, models)

    restored = resume(completed)
    assert restored["fragments"] == completed["fragments"]
    assert progress.valid_synthesis(restored, completed["skipLayout"])
    assert not resume(completed, models=dict(text="text", visual="other"))["fragments"]
    damaged = deepcopy(completed)
    damaged["fragments"][0]["proofs"][0]["evidenceDigest"] = "0" * 64
    damaged["_synthesis"] = progress.synthesis_key(damaged)
    assert not resume(damaged)["fragments"]
    damaged = deepcopy(completed)
    damaged["fragments"][0]["summary"] = "不匹配的说明"
    assert not resume(damaged)["fragments"]
    damaged = deepcopy(completed)
    damaged["layout"].reverse()
    with pytest.raises(ValueError, match="布局"):
        resume(damaged)
    with pytest.raises(ValueError, match="原件"):
        resume(completed, item=dict(source, data=data + b"\n"))


@pytest.mark.parametrize("complete_sentence", [False, True])
async def test_uncovered_replacement_requires_more_than_a_summary(repo, monkeypatch, complete_sentence):
    from tests.fixtures.manual_worker import service, submit, drain
    from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_store as store

    runner, probe = service.__wrapped__(repo, monkeypatch)
    submit(runner.queue, b"old")
    await drain(runner, probe)
    previous, = store.list_entries(repo)
    revision = repo.head().revision
    seen = []
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 16)

    async def answer(client, slot, fragment, context):
        seen.append(fragment["location"])
        return {**knowledge_understand.extract(fragment), "summary": "未取得完整原句", "safety": "allowed"}

    async def overview(client, slot, fragments):
        assert complete_sentence
        return "部分文字可核对"

    monkeypatch.setattr(knowledge_understand, "understand", answer)
    monkeypatch.setattr(knowledge_understand, "synthesize", overview)
    data = (b"Seen. " if complete_sentence else b"") + b"123456789012345678901234567890123 kg"
    job = submit(runner.queue, data)
    await drain(runner, probe)
    assert seen and len(seen) == len(set(seen))
    if complete_sentence:
        assert store.original(repo, previous["id"]) == (data, {})
        part = repo.snapshot().knowledge[previous["id"]]["fragments"][0]
        assert part["facts"] == ["Seen."]
        return
    assert repo.head().revision == revision and store.list_entries(repo) == [previous]
    assert store.original(repo, previous["id"]) == (b"old", {})
    state = next(row for row in runner.queue.status() if row["id"] == job)
    assert state["status"] == "failed" and "保留旧资料" in state["message"]
    assert not runner.queue.next_job()
