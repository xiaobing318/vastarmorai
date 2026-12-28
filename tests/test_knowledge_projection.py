"""A PDF footer is not evidence that the corresponding picture is empty."""

import pytest

from tests.test_knowledge_batch import restart
from tests.test_knowledge_files import _pdf, _picture, _record
from tests.test_knowledge_store import repo
from tests.test_knowledge_worker import drain, service, submit
from tests.test_understanding_policy import _select
from vastarmorai_service_manager.materials_sync import knowledge_store as store, knowledge_worker as worker
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


_PAGE = b"0 g 10 15 20 25 re f 40 15 20 40 re f 70 15 20 55 re f BT /F1 6 Tf 55 4 Td (1) Tj ET"
_EXTRA = b"BT /F1 6 Tf 5 4 Td (Second page) Tj ET"


async def _resume(runner, ready, projector):
    runner.vision.identities["visual"] = projector
    _select(runner.vision, "low")
    runner = restart(runner)
    for _ in range(3):
        await drain(runner, ready)
    return runner


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("outcome,count,projector", [(EmptyMaterial, 1, ""), (EmptyMaterial, 1, "seen"),
                                                      (MissingSummary, 3, "")])
async def test_text_only_empty_is_the_only_automatic_supplement(repo, service, monkeypatch, mixed, outcome, count, projector):
    pytest.importorskip("PySide6.QtPdf")
    runner, ready = service
    sent = []

    async def reply(client, slot, fragment, context):
        if fragment["location"] == "PDF 第 1 页":
            sent.append((fragment["text"], bool(fragment["image"])))
            if len(sent) <= count:
                raise outcome
        return {**worker.understand.extract(fragment), "summary": "柱状图"}

    async def describe(client, slot, fragments):
        return "设备资料"

    monkeypatch.setattr(worker.understand, "understand", reply)
    monkeypatch.setattr(worker.understand, "synthesize", describe)
    data = _pdf([_PAGE, _EXTRA] if mixed else [_PAGE])
    submit(runner.queue, data, "柱状图.pdf")
    runner = await _resume(runner, ready, projector)
    runner = await _resume(runner, ready, projector)
    assert sent == [("1", bool(projector))] * count
    row, = store.list_entries(repo)
    assert store.original(repo, row["id"])[0] == data
    if outcome is EmptyMaterial and not projector:
        assert row["state"] == ("partial" if mixed else "pending")
        if mixed:
            gap, = store.entry(repo, row["id"])["skipDetails"]
            assert gap["reason"] == "unsupported" and gap["attempts"] == 1
    runner = await _resume(runner, ready, "new")
    rebuilt = store.entry(repo, row["id"])
    if outcome is EmptyMaterial and not projector:
        assert sent == [("1", False), ("", True)]
        assert rebuilt["state"] == "ready" and rebuilt["fragments"][0]["text"] == ""
        await _resume(runner, ready, "next")
        assert sent == [("1", False), ("", True), ("", True)]
    else:
        assert sent == [("1", bool(projector))] * count


async def test_no_image_or_crop_is_sent_until_projection_is_available(repo, service, monkeypatch):
    runner, ready = service
    seen = []

    async def pair(client, slot, overview, detail):
        assert overview["image"] and detail["image"] and overview["records"]
        seen.append("pair")
        return [{**worker.understand.extract(p), "summary": "画面说明"} for p in (overview, detail)]

    monkeypatch.setattr(worker.understand, "understand_chart", pair)
    submit(runner.queue, _record(_picture(width=3400, height=900)), "图表.png")
    runner = await _resume(runner, ready, "")
    assert not seen
    await _resume(runner, ready, "new")
    assert seen == ["pair"]
    entry, = store.list_entries(repo)
    assert entry["state"] == "ready"


def _copy(repo, tmp_path, mode):
    from vastarmorai_service_manager.materials_sync import backup
    from vastarmorai_service_manager.materials_sync.repository import Repository

    copy = Repository(tmp_path / "新目录 测试.sqlite3")
    backup.export_database(repo.path, copy.path, version=repo.head().active if mode == "single" else None)
    copy.initialize(tmp_path / "unused")
    return copy


async def _interrupt(runner, probe, sent, count):
    runner.vision.identities["visual"] = "A"
    _select(runner.vision, "low")
    runner = restart(runner)
    for _ in range(12):
        runner.retry_at = 0
        await runner.step(probe)
        if len(sent) == count:
            return runner
    pytest.fail("未到达预定画面次数")


@pytest.mark.parametrize("cut,mode,outcome,footer", [
    (1, "single", "missing", True),
    (2, "full", "missing", False),
    (2, "rollback", "success", True),
    (1, "restart", "empty", True),
    (2, "restart", "missing", True),
    (1, "split", "missing", True),
])
async def test_projector_round_trip_charges_only_sent_images(
        repo, service, monkeypatch, tmp_path, cut, mode, outcome, footer):
    from tests import test_knowledge_worker as harness
    from tests.test_knowledge_summary_queue import _waiting

    pytest.importorskip("PySide6.QtPdf")
    runner, ready = service
    page = _PAGE if footer else _PAGE.split(b" BT ")[0]
    data = _pdf([page] if mode == "split" else [page, _EXTRA])
    pixels, text = [], []
    location = "PDF 第 1 页"

    async def reply(client, slot, fragment, context):
        if fragment["location"] == location:
            if not fragment["image"]:
                text.append(fragment["text"])
                raise EmptyMaterial
            pixels.append(fragment["text"])
            if outcome == "empty" and len(pixels) == 2:
                raise EmptyMaterial
            if outcome != "success" or len(pixels) != 3:
                raise MissingSummary(location)
        return {**worker.understand.extract(fragment), "summary": "柱状图"}

    async def describe(client, slot, fragments):
        return "设备资料"

    def install():
        monkeypatch.setattr(worker.understand, "understand", reply)
        monkeypatch.setattr(worker.understand, "synthesize", describe)

    install()
    batch = runner.queue.create("owner", "one", repo.head().revision)
    runner.queue.upload(batch, "owner", "插图.pdf", data)
    if mode == "split":
        runner.queue.upload(batch, "owner", "同批.txt", b"text")
    runner.queue.commit(batch, "owner")
    runner = await _resume(runner, ready, "")
    uid = next(row["id"] for row in store.list_entries(repo) if row["name"] == "插图.pdf")
    runner = await _interrupt(runner, ready, pixels, cut)
    runner = await _resume(runner, ready, "")
    assert len(pixels) == cut
    if mode != "split":
        partial = store.entry(repo, uid)
        assert partial["state"] == "partial" and partial["imageAttempts"] == {location: cut}
        assert partial.get("textOnly", {}) == ({location: 1} if footer else {})
    if mode in ("single", "full"):
        repo = _copy(repo, tmp_path, mode)
        runner, ready = harness.service.__wrapped__(repo, monkeypatch)
        install()
    elif mode == "rollback":
        saved = repo.head().active
        submit(runner.queue, b"other", "其他.txt")
        runner = await _resume(runner, ready, "")
        assert repo.head().active != saved
        repo.rollback(saved)
    runner = await _resume(runner, ready, "A" if mode == "restart" else "B")
    count = 2 if outcome == "empty" else 3
    assert pixels == [""] * count and text == (["1"] if footer else [])
    assert store.original(repo, uid)[0] == data
    entry = store.entry(repo, uid)
    if mode == "split":
        assert entry["state"] == "pending"
        assert next(row for row in store.list_entries(repo) if row["name"] == "同批.txt")["state"] == "ready"
        job, wait = _waiting(runner.queue)
        assert job["batchId"] == batch and wait["entryId"] == uid
        runner.queue.control(job["id"], "", "retry", revision=repo.head().revision, wait_id=wait["id"])
        await _resume(runner, ready, "B")
        assert pixels == [""] * 3 + ["1"] * 3
        return
    assert entry["state"] == "ready" and "imageAttempts" not in entry
    if outcome == "success":
        assert not entry["skipped"] and entry["fragments"][0]["text"] == ""
    else:
        assert entry["skipDetails"] == [{"location": location, "reason": outcome, "attempts": count}]
        await _resume(runner, ready, "next")
        assert pixels == [""] * count


@pytest.mark.parametrize("kind,cut,mode,success", [
    ("docx", 1, "restart", True), ("html", 2, "single", True), ("docx", 1, "full", False)])
async def test_unsupported_count_never_strips_a_paired_chart(repo, service, monkeypatch, tmp_path, kind, cut, mode, success):
    from tests import test_knowledge_worker as harness
    from tests.test_knowledge_files import _office, _R
    from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments

    runner, ready = service
    chart = _record(_picture(width=3400, height=900))
    name = "资料." + kind
    assets = {}
    if kind == "docx":
        data = _office({
            "word/document.xml": f'<document {_R}><p><t>正文</t></p><p><blip r:embed="r1"/></p></document>',
            "word/_rels/document.xml.rels": '<rl><Relationship Id="r1" Target="media/pic.png"/></rl>',
            "word/media/pic.png": chart,
        })
        submit(runner.queue, data, name)
    else:
        data = '<p>正文</p><img src="chart.png" alt="图表">'.encode()
        assets = {"chart.png": chart}
        job = runner.queue.create("owner", "one", repo.head().revision)
        runner.queue.upload(job, "owner", name, data, web=assets)
        runner.queue.commit(job, "owner")
    _, first, second = iter_fragments(name, data, assets)
    labels = [first["location"], second["location"]]
    seen = []

    async def pair(client, slot, overview, detail):
        assert (overview, detail) == (first, second)
        assert len(overview["records"]) == 1 and not detail["records"]
        seen.append([overview["location"], detail["location"]])
        if not success or len(seen) <= cut:
            raise MissingSummary(labels[0])
        return [{**worker.understand.extract(p), "summary": "已读图表"} for p in (overview, detail)]

    async def answer(client, slot, fragment, context):
        assert not fragment["image"] and fragment["text"].startswith("正文")
        return {**worker.understand.extract(fragment), "summary": "正文说明"}

    async def describe(client, slot, fragments):
        return "带图文档"

    def install():
        monkeypatch.setattr(worker.understand, "understand_chart", pair)
        monkeypatch.setattr(worker.understand, "understand", answer)
        monkeypatch.setattr(worker.understand, "synthesize", describe)

    install()
    runner = await _interrupt(runner, ready, seen, cut)
    runner = await _resume(runner, ready, "")
    row, = store.list_entries(repo)
    partial = store.entry(repo, row["id"])
    assert partial["imageAttempts"] == dict.fromkeys(labels, cut) and "textOnly" not in partial
    if mode != "restart":
        repo = _copy(repo, tmp_path, mode)
        runner, ready = harness.service.__wrapped__(repo, monkeypatch)
        install()
    await _resume(runner, ready, "A")
    assert store.original(repo, row["id"]) == (data, assets)
    result = store.entry(repo, row["id"])
    assert result["state"] == "ready" and "textOnly" not in result
    assert seen == [labels] * (cut + 1 if success else 3)
    if success:
        assert not result["skipped"]
        assert result["fragments"][1]["records"] == first["records"]
        assert [p["location"] for p in result["fragments"][1:]] == labels
    else:
        assert result["skipDetails"] == [
            {"location": label, "reason": "missing", "attempts": 3} for label in labels]


@pytest.mark.parametrize("kind,proof", [("footer", True), ("footer", False), ("records", False), ("unseen", False)])
async def test_legacy_partial_reopens_only_verified_input_roles(kind, proof):
    from tests.test_knowledge_summary import Reading

    pytest.importorskip("PySide6.QtPdf")
    if kind == "footer":
        item = {"name": "旧.pdf", "data": _pdf([_PAGE, _EXTRA]), "related": {}}
    else:
        item = {"name": "旧.html", "data": b'<p>text</p><img src="chart.png" alt="chart">',
                "related": {"chart.png": _record(_picture())}}

    def decide(label, count):
        if kind == "footer" and label == "PDF 第 1 页" and count == 1:
            raise EmptyMaterial
        return "可用"

    reader = Reading(item, decide)
    partial = await reader.read(1, visual="")
    gap, = partial["skipDetails"]
    label = gap["location"]
    if not proof:
        partial.pop("textOnly", None)
        if kind != "unseen":
            gap["attempts"] = 1
    before = reader.seen[label]
    reader.saved, reader.initial = None, partial
    result = await reader.read(1)
    assert any(p["location"] != label for p in result["fragments"])
    if proof or kind == "unseen":
        assert reader.seen[label] == before + 1
        restored, = [p for p in result["fragments"] if p["location"] == label]
        assert not restored["text"]
        if kind == "unseen":
            assert restored["records"][0]["median"] == 42
    else:
        assert reader.seen[label] == before and "textOnly" not in result
        assert result["skipDetails"] == [gap]
        reader.saved = None
        replay = await worker.interpret(item, result, None, {"text": "new", "visual": "new"},
                                        reader.generate, reader.save, lambda: False, reprocess=True)
        assert not replay["skipped"] and reader.seen[label] == before + 1


@pytest.mark.parametrize("footer", [False, True])
async def test_legacy_private_missing_reply_is_evidence_of_a_pixel_attempt(footer):
    from tests.test_knowledge_summary import Reading

    pytest.importorskip("PySide6.QtPdf")
    page = _PAGE if footer else _PAGE.split(b" BT ")[0]
    item = {"name": "原件.pdf", "data": _pdf([page, _EXTRA]), "related": {}}
    location = "PDF 第 1 页"

    def decide(label, n):
        if label == location:
            if footer and n == 1:
                raise EmptyMaterial
            raise MissingSummary(label)
        return "独立可用"

    reader = Reading(item, decide)
    reader.initial = await reader.read(1, visual="")
    reader.saved = None
    with pytest.raises(MissingSummary):
        await reader.read(1)
    del reader.saved["projector"], reader.saved["imageAttempts"]
    partial = await reader.read(2, visual="")
    assert partial["imageAttempts"] == {location: 1}
    reader.saved, reader.initial = None, partial
    with pytest.raises(MissingSummary):
        await reader.read(1)
    result = await reader.read(2)
    assert result["skipDetails"] == [{"location": location, "reason": "missing", "attempts": 3}]
    assert reader.seen[location] == 3 + int(footer)


async def test_partial_text_failure_was_not_a_pixel_send():
    from tests.test_knowledge_summary import Reading

    pytest.importorskip("PySide6.QtPdf")
    location = "PDF 第 1 页"

    def decide(label, n):
        if label == location:
            raise MissingSummary(label)
        return "独立可用"

    item = {"name": "原件.pdf", "data": _pdf([_PAGE, _EXTRA]), "related": {}}
    reader = Reading(item, decide)
    with pytest.raises(MissingSummary):
        await reader.read(1, visual="")
    for turn in (2, 3):
        with pytest.raises(MissingSummary):
            await reader.read(turn)
    result = await reader.read(4)
    assert result["skipDetails"] == [{"location": location, "reason": "missing", "attempts": 3}]
    assert reader.seen[location] == 4 and "textOnly" not in result


@pytest.mark.parametrize("rounds", [1, 2, 3])
async def test_retired_picture_attempts_resume_only_the_correct_input(repo, service, monkeypatch, rounds):
    pytest.importorskip("PySide6.QtPdf")
    runner, ready = service
    location = "PDF 第 1 页"
    sent = []

    async def reply(client, slot, fragment, context):
        if fragment["location"] == location:
            sent.append((fragment["text"], bool(fragment["image"])))
            if not fragment["image"]:
                raise EmptyMaterial
            if runner.vision.identities["visual"] != "A":
                raise MissingSummary(location)
        return {**worker.understand.extract(fragment), "summary": "柱状图"}

    async def describe(client, slot, fragments):
        return "设备资料"

    monkeypatch.setattr(worker.understand, "understand", reply)
    monkeypatch.setattr(worker.understand, "synthesize", describe)
    submit(runner.queue, _pdf([_PAGE, _EXTRA]), "周期.pdf")
    runner = await _resume(runner, ready, "A")
    before = repo.head()
    assert sent == [("1", True)]
    runner.vision.identities["visual"] = ""
    _select(runner.vision, "low")
    assert not await runner.step(ready)
    assert await runner.step(ready)
    assert sent[-1] == ("1", False)
    runner = await _resume(runner, ready, "A")
    assert repo.head() == before and len(sent) == 2
    runner.vision.identities["visual"] = "B"
    _select(runner.vision, "low")
    assert not await runner.step(ready)
    for _ in range(rounds):
        runner.retry_at = 0
        assert await runner.step(ready)
    runner = await _resume(runner, ready, "A")
    assert repo.head() == before and sent[2:] == [("", True)] * rounds
    await _resume(runner, ready, "C")
    assert sent == [("1", True), ("1", False)] + [("", True)] * 3
    item, = repo.snapshot().knowledge.values()
    assert item["skipDetails"] == [{"location": location, "reason": "missing", "attempts": 3}]
