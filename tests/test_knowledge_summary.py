"""Only model-understood, source-bound positions become business fragments."""

from collections import Counter
from copy import deepcopy
import json

import httpx
import pytest

from tests.document_inputs import document, mock_upload, scan_pdf
from tests.pipeline_responses import staged
from tests.test_knowledge_files import _mixed_pdf, _picture, _record
from tests.test_knowledge_understand import _stream
from vastarmorai_service_manager.materials_sync import knowledge_worker as worker
from vastarmorai_service_manager.materials_sync.knowledge_files import SUPPORTED_SUFFIXES, _MAX_TEXT
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary
from vastarmorai_service_manager.materials_sync.vision import _Pause


class Reading:
    """Reopen only durable checkpoint data between attempts, as a restarted worker would."""

    def __init__(self, item, decide):
        self.item = item
        self.initial = worker.initial(item, lambda: False)
        assert self.initial["state"] == "pending" and self.initial["fragments"] == []
        self.decide = decide
        self.seen = Counter()
        self.saved = None

    def save(self, checkpoint):
        self.saved = deepcopy(checkpoint)

    @staged
    async def generate(self, request):
        if request.purpose == "verify":
            return '{"blocked":false,"facts":[]}'
        if request.func is worker.understand.synthesize:
            return "综合说明"
        part = request.keywords.get("fragment") or request.keywords["overview"]
        label = part["location"]
        self.seen[label] += 1
        summary = self.decide(label, self.seen[label])
        result = {**worker.understand.extract(part), "summary": summary}
        return [result] if request.func is worker.understand.understand_chart else result

    async def read(self, attempt, *, model="v1", visual="v1"):
        return await worker.interpret(self.item, self.initial, deepcopy(self.saved),
                                      {"text": model, "visual": visual}, self.generate,
                                      self.save, lambda: False, attempt=attempt)


def _text():
    data = b"".join(letter * _MAX_TEXT for letter in (b"A", b"B", b"C")) + b"D"
    return {"name": "测试.txt", "data": data, "related": {}}


@pytest.mark.parametrize("suffix", [*sorted(SUPPORTED_SUFFIXES), "scan", "url"])
async def test_all_formats_use_one_model_decision_even_when_the_source_contains_text(suffix):
    pytest.importorskip("PySide6.QtPdf")
    if suffix == "url":
        name, data = "https://example.invalid/article", b"<p>text</p>"
    elif suffix == "scan":
        name, data = "scan.pdf", scan_pdf()
    else:
        name = "输入" + suffix
        data = b"   " if suffix == ".markdown" else document(suffix, "Text")
    item = mock_upload(name, data)
    sent = []

    def respond(request):
        body = json.loads(request.content)
        assert body["response_format"] == {"type": "json_object"} and body["reasoning_effort"] == "low"
        content = body["messages"][0]["content"]
        assert "noInformation" in content[0]["text"]
        sent.append(any(p["type"] == "image_url" for p in content))
        return httpx.Response(200, text=_stream('{"noInformation":true,"summary":""}'))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://unit",
                                 params={"model": "test"}) as client:
        @staged
        async def generate(request):
            return await request(client, 0)

        with worker.understand.vision_model.reasoning("low"):
            pending = worker.initial(item, lambda: False)
            assert not pending["fragments"]
            with pytest.raises(EmptyMaterial) as empty:
                await worker.interpret(item, pending, {}, {"text": "t", "visual": "v"},
                                       generate, lambda _: None, lambda: False)
    if suffix == ".pptx":
        assert empty.value.skipped == ["幻灯片 1", "幻灯片 1 整页"]
        assert sent == [False, True] and pending["hasVisual"]
    else:
        assert len(empty.value.skipped) == 1 and sent == [pending["hasVisual"]]


@pytest.mark.parametrize("recover", [True, False])
async def test_missing_middle_retried_while_later_fragments_are_retained_in_source_order(recover):
    def decide(label, n):
        if label == "正文 第 2 段" and (not recover or n < 3):
            raise MissingSummary
        if label == "正文 第 3 段":
            raise EmptyMaterial
        if label == "正文 第 4 段" and n == 1:
            raise _Pause
        return "模型说明"

    reader = Reading(_text(), decide)
    with pytest.raises(_Pause):
        await reader.read(1)
    for attempt in (1, 2):
        with pytest.raises(MissingSummary) as missing:
            await reader.read(attempt)
        assert missing.value.location == "正文 第 2 段"
    result = await reader.read(3)
    labels = [f"正文 第 {i} 段" for i in range(1, 5)]
    assert reader.seen == dict(zip(labels, (1, 3, 1, 2), strict=True))
    assert result["state"] == "ready"
    assert result["skipped"] == ([labels[2]] if recover else labels[1:3])
    assert [p["location"] for p in result["fragments"]] == [p for p in labels if p not in result["skipped"]]
    assert "CCC" not in str(result) and (recover or "BBB" not in str(result))


@pytest.mark.parametrize("unresolved", [True, False])
async def test_explicit_skip_is_distinct_from_an_unresolved_page(unresolved):
    def decide(label, n):
        if unresolved and label.endswith("2 段"):
            raise MissingSummary
        raise EmptyMaterial

    reader = Reading(_text(), decide)
    if unresolved:
        for attempt in (1, 2, 3):
            with pytest.raises(MissingSummary):
                await reader.read(attempt)
        assert reader.seen["正文 第 2 段"] == 3
    else:
        with pytest.raises(EmptyMaterial) as skipped:
            await reader.read(1)
        assert not skipped.value.has_visual and skipped.value.skipped == list(reader.seen)
    assert reader.saved["fragments"] == []
    assert reader.seen["正文 第 1 段"] == 1


async def test_pdf_blank_page_is_sent_once_and_only_the_gap_is_rerendered(monkeypatch):
    pytest.importorskip("PySide6.QtPdf")
    from vastarmorai_service_manager.materials_sync import knowledge_files

    def decide(label, n):
        if label == "PDF 第 1 页":
            raise EmptyMaterial
        if label == "PDF 第 2 页" and n == 1:
            raise MissingSummary
        return "模型说明"

    reader = Reading({"name": "文档.pdf", "data": _mixed_pdf(), "related": {}}, decide)
    rendered = []
    monkeypatch.setattr(knowledge_files, "_render", lambda doc, page: rendered.append(page) or b"scan")
    with pytest.raises(MissingSummary):
        await reader.read(1)
    result = await reader.read(2)
    assert rendered == [0, 1, 2, 1]
    assert result["skipped"] == ["PDF 第 1 页"]
    assert [part["location"] for part in result["fragments"]] == ["PDF 第 2 页", "PDF 第 3 页"]


async def test_chart_uses_one_paired_decision_and_excludes_an_unexplained_crop():
    image = _record(_picture(width=2600, height=300))
    reader = Reading({"name": "chart.png", "data": image, "related": {}}, lambda *_: "总览说明")
    result = await reader.read(1)
    assert list(reader.seen.values()) == [1]
    part, = result["fragments"]
    assert part["summary"] == result["overview"] == "总览说明" and part["records"]
    assert result["skipDetails"] == [{"location": result["skipped"][0], "reason": "detail", "attempts": 1}]
    assert len(result["skipped"]) == 1 and "局部" in result["skipped"][0]


async def test_missing_projector_is_not_a_model_skip():
    reader = Reading({"name": "图.png", "data": _picture(), "related": {}}, lambda *_: pytest.fail())
    with pytest.raises(ValueError, match="视觉投影"):
        await reader.read(1, visual="")
    assert not reader.seen


def test_skipped_passage_vetoes_conflicts_but_cannot_supply_a_positive_fact():
    label = "功耗：30 W"
    approved = {"automatic": [label], "approved": [label], "facts": [label], "pending": [], "text": ""}
    worker._defer_conflicts([approved], ["功耗：20 W"])
    assert approved["pending"] == [label]
    assert not approved["approved"] and not approved["facts"]


def test_a_skipped_region_invalidates_machine_readings_of_the_same_frame_only():
    part = {"location": "PDF 第 1 页 第 1 段", "visual": True, "observations": ["局部信息"], "observationModel": "v1",
            "automatic": ["机器推断"], "approved": ["机器推断", "人工核准"], "pending": ["候选"],
            "facts": ["原文", "机器推断", "人工核准"], "deferred": {"候选": "请核查"}}
    other = dict(part, location="PDF 第 2 页")
    unchanged = deepcopy(other)
    worker._exclude_frame_readings([part, other], ["PDF 第 1 页 第 2 段"])
    assert part["facts"] == ["原文", "人工核准"] and part["approved"] == ["人工核准"]
    assert not part["pending"] and not {"observations", "observationModel", "deferred"}.intersection(part)
    assert other == unchanged


async def test_policy_change_rechecks_generated_content_but_keeps_explicit_skips_for_the_bound_source():
    def decide(label, n):
        if label.endswith("1 段"):
            raise EmptyMaterial
        if label.endswith("2 段") and n == 1:
            raise MissingSummary
        return f"第{n}次模型摘要"

    reader = Reading(_text(), decide)
    with pytest.raises(MissingSummary):
        await reader.read(1)
    result = await reader.read(2, model="v2")
    assert result["skipped"] == ["正文 第 1 段"] and reader.seen["正文 第 1 段"] == 1
    assert all(part["summary"] == "第2次模型摘要" for part in result["fragments"])


@pytest.mark.parametrize("gap", [EmptyMaterial, MissingSummary])
async def test_incomplete_pdf_frame_is_never_context_or_synthesis_input(monkeypatch, gap):
    from tests.test_knowledge_files import _pdf
    from vastarmorai_service_manager.materials_sync import knowledge_files

    pytest.importorskip("PySide6.QtPdf")
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 3)
    data = _pdf([b"BT /F1 14 Tf 10 40 Td (Hello) Tj ET", b"", b""])
    item = {"name": "多段.pdf", "data": data, "related": {}}
    sent = Counter()
    checkpoints, combined = [], []
    first, second = ("PDF 第 1 页 第 1 段", "PDF 第 1 页 第 2 段")

    @staged
    async def generate(op):
        if op.purpose == "verify":
            return '{"blocked":false,"facts":[]}'
        assert "污染" not in str(op.keywords)
        if op.func is worker.understand.synthesize:
            combined.extend(p["location"] for p in op.keywords["fragments"])
            return "可信综合"
        page = op.keywords["fragment"]
        location = page["location"]
        sent[location] += 1
        if location == second:
            raise gap
        if location == first:
            assert page["image"] and page["text"] == "Hel"
            return {**worker.understand.extract(page), "summary": "整幅画面污染", "uncertain": "污染"}
        return {**worker.understand.extract(page), "summary": "独立说明"}

    async def read(attempt):
        return await worker.interpret(item, worker.initial(item, lambda: False),
                                      deepcopy(checkpoints[-1]) if checkpoints else {}, {"visual": "v1"},
                                      generate, lambda v: checkpoints.append(deepcopy(v)), lambda: False,
                                      attempt=attempt)
    limit = 3 if gap is MissingSummary else 1
    for n in range(1, limit):
        with pytest.raises(MissingSummary):
            await read(n)
    result = await read(limit)
    assert sent[first] == 1 and sent[second] == limit
    assert combined == ["PDF 第 2 页", "PDF 第 3 页"]
    assert "污染" not in str(result)
    assert result["fragments"][0]["text"] == "Hel" and not result["fragments"][0]["summary"]
    assert result["skipDetails"] == [{"location": second, "reason": "empty" if limit == 1 else "missing",
                                       "attempts": limit}]


@pytest.mark.parametrize("legacy", [False, True])
async def test_partial_missing_projector_is_recoverable_on_the_identical_source(legacy):
    from tests.test_knowledge_files import _pdf

    pytest.importorskip("PySide6.QtPdf")
    reader = Reading({"name": "部分.pdf", "data": _pdf(), "related": {}}, lambda *_: "可读")
    partial = await reader.read(1, model="t", visual="")
    assert partial["state"] == "partial"
    assert partial["skipDetails"] == [{"location": "PDF 第 2 页", "reason": "unsupported", "attempts": 0}]
    reader.saved = None
    if legacy:
        del partial["skipDetails"], partial["skipLayout"]
    reader.initial = partial
    result = await reader.read(1)
    assert len(result["fragments"]) == 2 and result["skipDetails"] == []
    assert reader.seen == {"PDF 第 1 页": 2, "PDF 第 2 页": 1}


async def test_unknown_old_reason_does_not_authorize_a_replay_or_guess_a_count():
    item = _text()
    reader = Reading(item, lambda *_: "可读")
    reader.initial.update(state="ready", skipped=["正文 第 2 段"])
    result = await reader.read(1)
    assert result["skipped"] == ["正文 第 2 段"] and result["skipDetails"] == []
    assert "正文 第 2 段" not in reader.seen


async def test_changed_segmentation_does_not_borrow_a_skip_from_an_adjacent_location(monkeypatch):
    from vastarmorai_service_manager.materials_sync import knowledge_files

    def decide(label, _):
        if label.endswith("2 段"):
            raise EmptyMaterial
        return "可读"

    reader = Reading(_text(), decide)
    reader.initial = await reader.read(1)
    reader.saved = None
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", _MAX_TEXT - 1)
    with pytest.raises(ValueError, match="布局"):
        await reader.read(1, model="v2")
    assert all(c == 1 for c in reader.seen.values())
