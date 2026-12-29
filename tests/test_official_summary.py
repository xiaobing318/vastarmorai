"""Check official summary outcomes against physical positions and original bytes."""

from collections import Counter
from hashlib import sha256

import pytest

from tests.pipeline_responses import staged

from tests.fixtures.manual_inputs import _pdf
from tests.fixtures.manual_store import repo, _KEY
from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_understand as model
from vastarmorai_service_manager.materials_sync import official_understanding as official
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


def _page(repo, data):
    url = "https://www.vastarmor.com.cn/说明.pdf"
    digest = repo.put_blob(data)
    repo.refresh(1, sources={}, assets={url: {"sha256": digest}}, links={_KEY: [url]})
    record = official.official_store.read(repo, _KEY, repo.head().revision, review=True)
    record["previousBody"] = "旧版原文"
    draft = {"binding": record["binding"], "processor": "test", "fragments": [], "overview": ""}
    return record, draft


@pytest.mark.parametrize("valid_on_third", [False, True])
async def test_sparse_retry_keeps_empty_and_successful_positions_across_resume(repo, monkeypatch, valid_on_third):
    pytest.importorskip("PySide6.QtPdf")
    data = _pdf([b"q Q", b"0.99 g 10 10 60 60 re f"])
    record, draft = _page(repo, data)
    calls = Counter()
    renders = []
    render = knowledge_files._render

    def rendered(document, page):
        renders.append(page)
        return render(document, page)

    monkeypatch.setattr(knowledge_files, "_render", rendered)

    @staged
    async def generate(operation):
        if operation.func is model.synthesize:
            assert "AH-TEST" not in str(operation.keywords["fragments"])
            return "已核对的图示"
        assert operation.func is model.understand
        page = operation.keywords["fragment"]
        location = page["location"]
        calls[location] += 1
        if location == "正文":
            raise EmptyMaterial
        assert page["image"] and "AH-TEST" not in operation.keywords["context"]
        if location == "PDF 第 1 页" and not (valid_on_third and calls[location] == 3):
            raise MissingSummary(location)
        return {"summary": "图示说明"}

    for attempt in (1, 1, 2):
        with pytest.raises(MissingSummary) as exc:
            await official.interpret(repo, record, True, generate, draft, lambda: None, width=2, attempt=attempt)
        assert "PDF 第 1 页" in exc.value.location
        draft = official._restore(official._checkpoint(draft))
        assert official._valid_draft(draft, record)
    result = await official.interpret(repo, record, True, generate, draft, lambda: None, attempt=3)
    assert calls == {"正文": 1, "PDF 第 1 页": 3, "PDF 第 2 页": 1}
    assert renders == [0, 1, 0, 0]
    assert result["state"] == "ready" and not result.get("difference")
    assert [p["location"] for p in result["fragments"]] == (
        ["PDF 第 1 页", "PDF 第 2 页"] if valid_on_third else ["PDF 第 2 页"])
    assert [p["location"] for p in result["skipped"]] == (
        ["正文"] if valid_on_third else ["正文", "PDF 第 1 页"])
    assert all(p["sha256"] == sha256(data).hexdigest() for p in result["fragments"])
    assert repo.has_blob(sha256(data).hexdigest())


@pytest.mark.parametrize("empty", [False, True])
async def test_official_no_valid_result_never_builds_a_copy(repo, empty):
    record = official.official_store.read(repo, _KEY, repo.head().revision, review=True)
    draft = {"fragments": [], "overview": ""}
    calls = []

    @staged
    async def generate(operation):
        calls.append(operation)
        if empty:
            raise EmptyMaterial
        return model.extract(operation.keywords["fragment"])

    for attempt in (1, 2, 3):
        with pytest.raises(EmptyMaterial if empty else MissingSummary):
            await official.interpret(repo, record, True, generate, draft, lambda: None, attempt=attempt)
        assert not draft["fragments"] and not draft["overview"] and "state" not in draft
        assert not official._valid_draft({**draft, "state": "ready", "_gaps": {}}, record)
    assert len(calls) == (1 if empty else 3)


@pytest.mark.parametrize("missing", [True, False])
async def test_skipped_segment_never_reopens_full_frame_or_reuses_prior_claim(repo, monkeypatch, missing):
    pytest.importorskip("PySide6.QtPdf")
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 3)
    record, draft = _page(repo, _pdf())
    record["body"] = ""

    calls = Counter()

    @staged
    async def generate(operation):
        if operation.func is model.synthesize:
            assert [part["location"] for part in operation.keywords["fragments"]] == ["PDF 第 2 页"]
            assert "局部推断" not in str(operation.keywords)
            return "有效页说明"
        page = operation.keywords["fragment"]
        calls[page["location"]] += 1
        if page["location"] == "PDF 第 1 页 第 2 段":
            if missing:
                raise MissingSummary(page["location"])
            raise EmptyMaterial
        part = {**model.extract(page), "summary": "有效内容"}
        if "第 1 页" in page["location"]:
            assert page["image"]
            part.update(summary="局部推断", uncertain="局部推断", pending=["局部推断"])
        return part

    for attempt in (1, 2, 3):
        try:
            result = await official.interpret(repo, record, True, generate, draft, lambda: None, attempt=attempt)
            break
        except MissingSummary:
            assert missing and attempt < 3
            draft = official._restore(official._checkpoint(draft))
            assert official._valid_draft(draft, record)
    first, second = result["fragments"]
    assert first["location"] == "PDF 第 1 页 第 1 段" and second["location"] == "PDF 第 2 页"
    assert calls == {first["location"]: 1, second["location"]: 1, "PDF 第 1 页 第 2 段": 3 if missing else 1}
    assert first["text"] == "Hel" and not first["summary"] and "局部推断" not in str(result)
    assert second["summary"] and result["overview"] == "有效页说明"
    for altered in ({"pending": ["局部推断"]}, {"summary": "局部推断"}, {"uncertain": "局部推断"}):
        assert not official._valid_draft({**result, "_cursor": 1, "fragments": [first | altered, second]}, record)
    record["prior"][official.reviews.location(first)] = ["旧证据"]
    monkeypatch.setattr(official, "_original", lambda *args: pytest.fail("不应核读包含跳过位置的整页"))
    await official._review(repo, record, True, generate, result, lambda: None)
    assert not result["fragments"][0]["pending"] and not result.get("_proofs")
    assert official._valid_draft(result, record)


async def test_optional_difference_can_be_empty_but_stream_errors_propagate(repo):
    record = official.official_store.read(repo, _KEY, repo.head().revision, review=True)
    record["previousBody"] = "前一版"
    draft = {"fragments": [], "overview": ""}

    @staged
    async def generate(operation):
        if operation.func is model.synthesize:
            return "设备资料"
        if operation.func is model.understand:
            return {**model.extract(operation.keywords["fragment"]), "summary": "设备"}
        raise error

    error = ValueError("损坏响应")
    with pytest.raises(ValueError, match="损坏响应"):
        await official.interpret(repo, record, True, generate, draft, lambda: None)
    error = official.vision_model.EmptyResponse("空正文")
    result = await official.interpret(repo, record, True, generate, draft, lambda: None)
    assert result["overview"] == "设备资料" and not result.get("difference")


async def test_same_location_in_distinct_attachments_retries_only_the_unresolved_original(repo):
    files = {"https://www.vastarmor.com.cn/" + name + ".txt": text
             for name, text in (("a", "排除甲"), ("b", "重试乙"), ("c", "保留丙"))}
    record = {"body": "", "title": "产品", "source": {}, "url": "https://www.vastarmor.com.cn/",
              "links": {url: repo.put_blob(text.encode()) for url, text in files.items()}}
    draft = {"fragments": [], "overview": ""}
    calls = Counter()

    @staged
    async def generate(operation):
        if operation.func is model.synthesize:
            assert [p["text"] for p in operation.keywords["fragments"]] == ["重试乙", "保留丙"]
            return "合并说明"
        fragment = operation.keywords["fragment"]
        assert fragment["location"] == "正文"
        text = fragment["text"]
        calls[text] += 1
        if text == "排除甲":
            raise EmptyMaterial
        if text == "重试乙" and calls[text] == 1:
            raise MissingSummary
        return {"summary": text}

    with pytest.raises(MissingSummary, match="有效"):
        await official.interpret(repo, record, True, generate, draft, lambda: None, width=3)
    recovered = official._restore(official._checkpoint(draft))
    result = await official.interpret(repo, record, True, generate, recovered, lambda: None, attempt=2)
    assert calls == {"排除甲": 1, "重试乙": 2, "保留丙": 1}
    assert [p["url"] for p in result["fragments"]] == list(files)[1:]
    assert [p["url"] for p in result["skipped"]] == list(files)[:1]
    assert "排除甲" not in str(result)


async def test_chart_missing_only_the_optional_detail_preserves_its_independent_overview(repo):
    from tests.fixtures.manual_inputs import _picture, _record

    chart = _record(_picture(width=3400, height=900))
    url = "https://www.vastarmor.com.cn/plot.png"
    record = {"url": "https://www.vastarmor.com.cn/", "body": "", "title": "测试图",
              "links": {url: repo.put_blob(chart)}, "source": {}}

    @staged
    async def generate(request):
        if request.func is model.synthesize:
            return request.keywords["fragments"][0]["summary"]
        assert request.func is model.understand_chart
        return [{"summary": "仅由总览得出的说明"}]

    result = await official.interpret(repo, record, True, generate, {"fragments": []}, lambda: None)
    first, = result["fragments"]
    assert first["chart"] and first["summary"] == result["overview"] == "仅由总览得出的说明"
    assert result["skipped"][0]["reason"] == "detail"
    assert "局部" in result["skipped"][0]["location"]
