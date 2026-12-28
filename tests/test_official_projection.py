"""Projection recovery reads unseen pixels without replaying a concluded text input."""

import json
import struct
import zlib

import pytest

from tests.test_knowledge_files import _pdf, _picture, _record
from tests.test_knowledge_store import _KEY, repo
from tests.test_knowledge_worker import service
from tests.test_materials_reviews import ORIGIN, _prepare, site
from tests.test_official_batch_review import _MANUAL
from tests.test_official_gaps import _PDF, _attach
from tests.test_official_store import _IMAGE, _asset, _edit, _install
from tests.test_official_understanding import worker
from tests.test_official_wait import drain, restart
from vastarmorai_service_manager.materials_sync import (
    adapters, backup, knowledge_files, official_store, official_understanding as official,
)
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


def _columns(changed=False):
    # Only the page number is extractable. Three bars are drawn directly on the PDF page.
    drawing = b"0 g 10 15 20 25 re f 40 15 20 40 re f 70 15 20 55 re f"
    if changed:
        drawing += b" 100 15 12 33 re f"
    return _pdf([drawing + b" BT /F1 6 Tf 55 4 Td (1) Tj ET"])


def _page(repo, mixed):
    data = _columns()
    fragment, = knowledge_files.iter_fragments("chart.pdf", data)
    assert fragment["image"] and fragment["text"] == "1"
    if mixed:
        _attach(repo, _PDF, data)
        return _KEY
    record = adapters.Record(_MANUAL, ORIGIN + "/Manual/", "使用说明", "user_manual", "# 使用说明",
                             "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                             asset_urls=(_PDF,), source_only=True)
    _prepare(repo, [record], data)
    assert not official_store.read(repo, _MANUAL, repo.head().revision)["body"]
    return _MANUAL


def _replies(monkeypatch, responses):
    sent = []

    async def reply(client, slot, fragment, context):
        if not fragment["location"].startswith("PDF"):
            return {"summary": "设备正文"}
        sent.append((fragment["text"], bool(fragment["image"])))
        if responses:
            raise responses.pop(0)
        return {**official.understand.extract(fragment), "summary": "三列柱图"}

    async def describe(client, slot, fragments):
        return "设备说明"

    monkeypatch.setattr(official.understand, "understand", reply)
    monkeypatch.setattr(official.understand, "synthesize", describe)
    return sent


@pytest.mark.parametrize("mixed", [True, False])
async def test_unseen_pixels_are_not_a_completed_empty_position(repo, worker, monkeypatch, mixed):
    engine, probe = worker
    path = _page(repo, mixed)
    sent = _replies(monkeypatch, [EmptyMaterial])
    engine.vision.identities["visual"] = ""
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    source = repo.sources()[path]
    assert "summaryDisposition" not in source
    if mixed:
        copy = source["understanding"]
        gap, = copy["skipped"]
        assert copy["state"] == "partial" and gap["reason"] == "unsupported"
        assert gap["textOutcome"] == "empty" and gap["textAttempts"] == gap["attempts"] == 1
        assert gap["imageAttempts"] == 0
    else:
        assert "understanding" not in source
    official.request(engine.scheduler, repo.head().revision)
    await drain(restart(engine), probe)
    assert sent == [("1", False)]
    original = repo.head().active
    engine.vision.identities["visual"] = "projector"
    await drain(restart(engine), probe)
    assert sent == [("1", False), ("", True)]
    rebuilt = repo.sources()[path]["understanding"]
    assert rebuilt["state"] == "ready" and not rebuilt.get("skipped")
    page, = [p for p in rebuilt["fragments"] if p["url"] == _PDF]
    assert page["summary"] == "三列柱图" and page["text"] == "" and page["textAttempts"] == 1
    assert official._original(repo, page, True)["text"] == ""
    if mixed:
        engine.vision.identities["visual"] = "another"
        await drain(restart(engine), probe)
        assert sent[-1] == ("", True)
        repo.rollback(original)
        official.request(engine.scheduler, repo.head().revision)
        await drain(restart(engine), probe)
        assert sent == [("1", False), ("", True), ("", True), ("", True)]
        _attach(repo, _PDF, _columns(changed=True))
        await drain(restart(engine), probe)
        assert sent[-1] == ("1", True)


@pytest.mark.parametrize("projected,answer,count", [(True, EmptyMaterial, 1), (True, MissingSummary, 3),
                                                     (False, MissingSummary, 3)])
@pytest.mark.parametrize("mixed", [False, True])
async def test_neither_exhaustion_nor_a_seen_page_reopens(repo, worker, monkeypatch, projected, answer, count, mixed):
    engine, probe = worker
    _page(repo, mixed)
    sent = _replies(monkeypatch, [answer] * count)
    engine.vision.identities["visual"] = "projection" if projected else ""
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    engine.vision.identities["visual"] = "new"
    official.request(engine.scheduler, repo.head().revision)
    await drain(restart(engine), probe)
    assert sent == [("1", projected)] * count


async def test_unseen_pixels_have_their_own_cursor_across_projection_loss(repo, worker, monkeypatch):
    engine, probe = worker
    _page(repo, True)
    sent = _replies(monkeypatch, [MissingSummary, EmptyMaterial, MissingSummary, MissingSummary, MissingSummary])
    engine.vision.identities["visual"] = ""
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    engine.vision.identities["visual"] = "projector"
    assert await engine.step(probe)
    engine.vision.identities["visual"] = ""
    await drain(restart(engine), probe)
    assert sent == [("1", False)] * 2 + [("", True)]
    engine.vision.identities["visual"] = "projector"
    await drain(restart(engine), probe)
    gap, = repo.sources()[_KEY]["understanding"]["skipped"]
    assert gap["reason"] == "missing" and gap["attempts"] == gap["imageAttempts"] == 3
    assert gap["textAttempts"] == 2 and gap["textOutcome"] == "empty"
    assert sent == [("1", False)] * 2 + [("", True)] * 3


async def test_unseen_pair_sends_both_images_without_repeating_record_text(repo, worker, monkeypatch):
    engine, probe = worker
    _attach(repo, _IMAGE, _record(_picture(width=3400, height=900)))
    sent = []

    async def reply(client, slot, fragment, context):
        if fragment["records"]:
            assert not fragment["image"]
            sent.append("records")
            raise EmptyMaterial
        return {"summary": "设备正文"}

    async def pair(client, slot, overview, detail, *, pixels_only):
        assert pixels_only and all(p["image"] and not p["records"] and not p["text"] for p in (overview, detail))
        sent.append("pixels")
        return [{"summary": "总览要点"}, {"summary": "独立局部"}]

    async def describe(client, slot, fragments):
        return "设备说明"

    monkeypatch.setattr(official.understand, "understand", reply)
    monkeypatch.setattr(official.understand, "understand_chart", pair)
    monkeypatch.setattr(official.understand, "synthesize", describe)
    engine.vision.identities["visual"] = ""
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    first, second = repo.sources()[_KEY]["understanding"]["skipped"]
    assert first["textAttempts"] == first["attempts"] == 1 and second["attempts"] == 0
    engine.vision.identities["visual"] = "projector"
    await drain(restart(engine), probe)
    assert sent == ["records", "pixels"]
    copy = repo.sources()[_KEY]["understanding"]
    assert copy["state"] == "ready"
    chart, = [part for part in copy["fragments"] if part.get("records")]
    assert chart["channels"] == dict(text=False, image=True, records=True)
    proof, = [p for p in chart["proofs"] if p["kind"] == "record"]
    assert proof["index"] == proof["evidence"] == 0 and proof["decision"] == "supported"


def _multi_record_chart(paired):
    from tests.test_knowledge_search import _record as measurement

    rows = [measurement(concurrency=i, median=10 * i + .0625) for i in range(1, 36)]
    png = _picture(width=3400 if paired else 800, height=900)
    chunk = b"tEXtRecords\0" + json.dumps(rows).encode()
    data = png[:-12] + struct.pack(">I", len(chunk) - 4) + chunk + struct.pack(">I", zlib.crc32(chunk)) + png[-12:]
    return data, rows


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("recover", [False, True])
async def test_empty_pixel_supplement_cannot_exclude_unreviewed_native_rows(
        repo, worker, monkeypatch, paired, recover):
    from tests.pipeline_responses import matching

    engine, probe = worker
    data, rows = _multi_record_chart(paired)
    _attach(repo, _IMAGE, data)
    readings, screens, reviewed = [], [], []

    async def generate(probe, operation, cancelled):
        purpose, kwargs = operation.purpose, operation.keywords
        if purpose == "synthesize":
            return "设备说明"
        if purpose == "verify":
            assert "concurrency" not in kwargs["prompt"] and b"Records" not in kwargs["image"]
            return '{"blocked":false,"facts":[]}'
        if purpose == "align":
            payload = json.loads(kwargs["prompt"].splitlines()[-1])
            indices = payload["原序号"]
            assert list(payload["证据"].values()) == [rows[i] for i in indices]
            reviewed.extend(indices)
            return matching(operation)
        first = kwargs.get("fragment") or kwargs["overview"]
        chart = first["location"] == "图片 总览"
        if purpose == "validity":
            if chart:
                screens.append((len(first["records"]), bool(first["image"])))
            return "valid"
        assert purpose == "understand"
        if not chart:
            return {"summary": "设备正文", "safety": "allowed"}
        if not first["image"]:
            assert first["records"] == rows
            readings.append("records")
            raise EmptyMaterial
        assert not first["text"] and not first["records"] and b"Records" not in first["image"]
        if paired:
            detail = kwargs["detail"]
            assert kwargs["pixels_only"] and detail["image"] and not detail["records"] and not detail["text"]
        readings.append("pixels")
        if not recover or readings.count("pixels") < 3:
            raise EmptyMaterial
        result = {"summary": "图表说明", "safety": "allowed"}
        return [result, dict(result, summary="局部刻度")] if paired else result

    monkeypatch.setattr(engine.vision, "generate", generate)
    engine.vision.identities["visual"] = ""
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    first = repo.sources()[_KEY]["understanding"]["skipped"][0]
    assert first["reason"] == "unsupported" and first["textOutcome"] == "empty" and first["imageAttempts"] == 0
    assert readings == ["records"] and not reviewed
    engine.vision.identities["visual"] = "projector"
    assert await restart(engine).step(probe)
    await drain(restart(engine), probe)
    assert readings == ["records"] + ["pixels"] * 3
    assert screens == [(len(rows), False), (0, True)]
    copy = repo.sources()[_KEY]["understanding"]
    if recover:
        assert not copy.get("skipped") and reviewed == list(range(len(rows)))
        chart, = [part for part in copy["fragments"] if part.get("records")]
        assert chart["records"] == rows
        assert [p["index"] for p in chart["proofs"] if p["decision"] == "supported"] == reviewed
    else:
        assert not reviewed and len(copy["skipped"]) == 1 + paired
        for gap in copy["skipped"]:
            assert gap["reason"] == "missing" and gap["attempts"] == gap["imageAttempts"] == 3
        assert copy["skipped"][0]["textOutcome"] == "empty" and copy["skipped"][0]["textAttempts"] == 1
        await drain(restart(engine), probe)
        assert readings == ["records"] + ["pixels"] * 3


@pytest.mark.parametrize("partial", [False, True])
async def test_recovered_chart_frame_requires_every_original_record_and_separate_public_review(
        site, monkeypatch, partial):
    import asyncio
    from copy import deepcopy

    from tests.review_responses import response
    from tests.test_materials_reviews import IMAGE, KEY, _publish, _request, _run
    from vastarmorai_mcp_materials import evidence_projection, official_copies
    from vastarmorai_mcp_materials.fragment_scope import checked_part
    from vastarmorai_service_manager.materials_sync import preview_raster, preview_store, public_review, reviews

    repo, pages = site
    pages[IMAGE], rows = _multi_record_chart(True)
    await asyncio.to_thread(_run, repo)
    engine, probe = worker.__wrapped__(service.__wrapped__(repo, monkeypatch))
    audited = []

    async def generate(probe, operation, cancelled):
        purpose, kwargs = operation.purpose, operation.keywords
        if purpose == "public_review":
            audited.append(operation.location[-1])
            return '{"decision":"allowed"}'
        if purpose == "validity":
            return "valid"
        if purpose in ("synthesize", "diff"):
            return "本期说明"
        if purpose == "verify":
            return '{"blocked":false,"facts":[]}'
        if purpose == "align":
            indices = json.loads(kwargs["prompt"].splitlines()[-1])["原序号"]
            return response(*((i, -1, "uncertain") if partial and n == 1 else (i, i) for i, n in enumerate(indices)))
        assert purpose == "understand"
        if "overview" in kwargs:
            assert kwargs["pixels_only"] and not kwargs["overview"]["records"]
            return [{"summary": "图表总览", "safety": "allowed"}, {"summary": "局部刻度", "safety": "allowed"}]
        if kwargs["fragment"]["records"]:
            assert not kwargs["fragment"]["image"]
            raise EmptyMaterial
        return {"summary": "设备正文", "safety": "allowed"}

    monkeypatch.setattr(engine.vision, "generate", generate)
    engine.vision.identities["visual"] = ""
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    model = engine.vision.identities["visual"] = "projector"
    engine = restart(engine)
    await drain(engine, probe)
    queue = engine.queue
    source = repo.sources()[KEY]
    index, = [i for i, part in enumerate(source["understanding"]["fragments"]) if part.get("records")]
    item = repo.snapshot().official[KEY]
    projected = item["fragments"][index]
    expected = [i for i in range(len(rows)) if not (partial and i == 1)]
    assert projected["records"] == [rows[i] for i in expected]
    assert projected["recordRefs"] == [{"index": i, "digest": evidence_projection.digest(rows[i])} for i in expected]
    revision = repo.head().revision
    targets = preview_store.targets(queue, revision, model)
    decisions = {row["index"]: row["id"] for row in reviews.listing(repo)["items"] if row.get("kind") == "record"}
    if partial:
        assert not targets and projected["frameBlocked"]
        with pytest.raises(ValueError):
            checked_part(item, index)
        _publish(repo, _request(repo, "approve", decisions[1]))
        assert not preview_store.targets(queue, repo.head().revision, model)
        return

    assert checked_part(item, index) == projected
    target, = targets
    assert (target["owner"], target["index"]) == (KEY, index)
    assert preview_store.stats(queue, model)["allowed"] == 0
    original = preview_raster.load(repo, revision, KEY, index)
    assert original.width() == 3400 and original.height() == 900
    assert await public_review.PublicReviewWorker(engine.vision).step(probe, revision)
    assert audited == list(range(1 + len(preview_raster.review_tiles(3400, 900))))
    assert preview_store.stats(queue, model)["allowed"] == 1

    record = official_store.read(repo, KEY, revision)
    raw = repo.snapshot().documents[KEY]
    for change in ("position", "layout", "channel", "text", "omission", "safety", "row", "proof", "tail"):
        altered = deepcopy(source)
        copy = altered["understanding"]
        part = copy["fragments"][index]
        if change == "position":
            part["position"] += 1
        elif change == "layout":
            copy["skipOrigin"] = "0" * 64
        elif change == "channel":
            part["channels"]["records"] = False
        elif change == "text":
            part["text"] = "其他原文"
            part["channels"]["text"] = True
        elif change == "omission":
            part["unreviewedText"] = [[0, 1]]
        elif change == "safety":
            part["safety"] = "unknown"
        elif change == "row":
            part["records"][0] = rows[1]
        elif change == "proof":
            part["proofs"][0]["evidence"] = 1
        elif change == "tail":
            part["records"].pop()
            part["proofs"].pop()
            altered["reviewedFacts"] = [r for r in altered["reviewedFacts"] if r["index"] != len(rows) - 1]
        _, damaged = official_copies.publication(KEY, raw, altered, record["links"])
        with pytest.raises(ValueError):
            checked_part(damaged, index)

    _publish(repo, _request(repo, "revoke", decisions[1]))
    revoked = repo.snapshot().official[KEY]
    with pytest.raises(ValueError):
        checked_part(revoked, index)
    assert [r["index"] for r in revoked["fragments"][index]["recordRefs"]] == [i for i in expected if i != 1]
    assert preview_store.stats(queue, model)["allowed"] == 0


async def test_manual_chart_defers_rows_until_projection_and_rechecks_all_after_blank_readings(
        repo, service, monkeypatch):
    from tests.test_knowledge_projection import _resume
    from tests.test_knowledge_worker import submit
    from vastarmorai_service_manager.materials_sync import knowledge_store

    runner, probe = service
    data, rows = _multi_record_chart(True)
    attempts = []

    async def pair(client, slot, overview, detail):
        assert overview["image"] and detail["image"] and overview["records"] == rows
        attempts.append(overview["location"])
        if len(attempts) < 3:
            raise EmptyMaterial
        return [{**official.understand.extract(p), "summary": "图表说明"} for p in (overview, detail)]

    monkeypatch.setattr(official.understand, "understand_chart", pair)
    submit(runner.queue, data, "图表.png")
    runner = await _resume(runner, probe, "")
    assert not attempts
    await _resume(runner, probe, "projector")
    row, = knowledge_store.list_entries(repo)
    item = knowledge_store.entry(repo, row["id"])
    chart, = [part for part in item["fragments"] if part.get("records")]
    assert attempts == ["图片 总览"] * 3 and not item["skipped"]
    assert chart["records"] == rows
    assert [p["index"] for p in chart["proofs"] if p["decision"] == "supported"] == list(range(len(rows)))


@pytest.mark.parametrize("single", [True, False])
async def test_four_field_legacy_copy_does_not_authorize_replay(repo, worker, monkeypatch, tmp_path, single):
    engine, probe = worker
    alternate = _PDF.replace("two.pdf", "second.pdf")
    asset = _asset(repo, _columns())
    _edit(repo, {}, links={_KEY: [_PDF, alternate]}, assets={_PDF: asset, alternate: asset})
    sent = _replies(monkeypatch, [EmptyMaterial])
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    raw = repo.sources()[_KEY]["understanding"]
    # A compatibility fixture, not a claim about which released build produced the record.
    legacy = {**raw, "skipped": [{k: g[k] for k in ("url", "sha256", "name", "location")} for g in raw["skipped"]]}
    legacy.pop("skipOrigin")
    _install(repo, legacy)
    assert repo.sources()[_KEY]["understanding"] == legacy
    original = repo.head().active
    sent.clear()
    engine.vision.identities["visual"] = "changed"
    official.request(engine.scheduler, repo.head().revision)
    await drain(restart(engine), probe)
    assert not sent and repo.head().active == original
    _edit(repo, {}, links={_KEY: [alternate, _PDF]})
    assert not official_store.pending(repo, "changed", retry=True)[1]
    repo.rollback(original)
    assert not official_store.pending(repo, "changed", retry=True)[1]
    assert repo.sources()[_KEY]["understanding"] == legacy

    restored = Repository(tmp_path / "迁入 旧资料.sqlite3")
    backup.export_database(repo.path, restored.path, version=original if single else None)
    restored.initialize(tmp_path / "unused")
    projected = restored.sources()[_KEY]["understanding"]
    assert projected["skipped"] == legacy["skipped"] and "skipOrigin" not in projected
    assert not projected["overview"] and all(not part.get("summary") for part in projected["fragments"])
    expected = repo.snapshot().official
    for part in expected[_KEY]["fragments"]:
        if part.get("literals") == []:
            # An omitted proposal no longer contributes to literalCount.
            part.pop("literals")
    assert restored.snapshot().official == expected
    assert not official_store.pending(restored, "changed", retry=True)[1]
    _edit(restored, {}, assets={_PDF: _asset(restored, _columns(changed=True))})
    assert official_store.pending(restored, "changed", retry=True)[1] == [_KEY]
