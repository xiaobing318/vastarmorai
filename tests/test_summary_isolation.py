"""Filtering is complete only when something independent remains in the edition."""

from collections import Counter

import pytest

from tests.test_knowledge_files import _picture, _record
from tests.test_knowledge_store import _KEY, repo
from tests.test_knowledge_summary import Reading
from tests.test_knowledge_worker import drain, service, submit
from tests.test_official_gaps import _attach
from tests.test_official_store import _IMAGE
from tests.test_official_understanding import worker
from tests.test_official_wait import drain as finish, restart
from vastarmorai_mcp_materials.fragment_scope import checked_part, isolated_copy
from vastarmorai_service_manager.materials_sync import (
    knowledge_files, knowledge_store as store, knowledge_understand as model, official_store,
    official_understanding as official, official_wait,
)
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


def _large(width):
    data = _picture(width=width, height=512)
    pages = list(knowledge_files.iter_fragments("example.png", data, outline=True))
    return data, pages[-1]["location"]


@pytest.mark.parametrize("width", [2700, 3072])
@pytest.mark.parametrize("failure,attempts", [(EmptyMaterial, 1), (MissingSummary, 3)])
async def test_both_sources_require_a_real_result_after_the_last_crop_is_omitted(repo, width, failure, attempts):
    data, last = _large(width)

    def verdict(label, _):
        if label == last:
            raise failure
        return "仅存于隔离前的整帧说明"

    reader = Reading({"name": "source.png", "data": data, "related": {}}, verdict)
    url = "https://www.vastarmor.com.cn/source.png"
    record = {"url": url, "body": "", "title": "纯附件", "source": {}, "links": {url: repo.put_blob(data)}}
    draft = {"fragments": [], "overview": ""}
    for n in range(1, attempts + 1):
        for task in (reader.read(n), official.interpret(repo, record, True, reader.generate, draft, lambda: None, attempt=n)):
            with pytest.raises(MissingSummary) as caught:
                await task
            assert caught.value.terminal == (n == attempts)
            if caught.value.terminal:
                assert caught.value.location.endswith(last)
                assert caught.value.attempts == attempts
        draft = official._restore(official._checkpoint(draft))
    assert reader.seen[last] == attempts * 2
    assert sum(reader.seen.values()) == 4 + attempts * 2
    assert "state" not in draft


def _isolate_last(monkeypatch, last):
    seen = Counter()

    async def read(client, slot, fragment, context):
        label = fragment["location"]
        seen[label] += 1
        if label == last or label == "正文":
            raise EmptyMaterial
        return {**model.extract(fragment), "summary": "隔离前的位置说明"}

    monkeypatch.setattr(model, "understand", read)
    return seen


@pytest.mark.parametrize("action", ["new", "replace", "reprocess"])
async def test_manual_empty_result_waits_with_original_or_preserves_serving_pair(repo, service, monkeypatch, action):
    runner, probe = service
    data, last = _large(3072)

    async def overview(client, slot, fragments):
        return "原有可用的说明"

    monkeypatch.setattr(model, "synthesize", overview)
    if action != "new":
        submit(runner.queue, data if action == "reprocess" else _picture(), "new.png")
        await drain(runner, probe)
        old, = store.list_entries(repo)
        assert old["state"] == "ready" and old["overview"]
    seen = _isolate_last(monkeypatch, last)
    if action == "reprocess":
        runner.queue.enqueue([old["id"]], repo.head().revision, "reprocess")
    else:
        submit(runner.queue, data, "new.png")
    await drain(runner, probe)
    await drain(runner, probe)
    current, = store.list_entries(repo)
    if action == "new":
        assert current["state"] == "pending" and not repo.snapshot().knowledge
    else:
        assert current["stamp"] == old["stamp"]
    job, = [job for job in runner.queue.status() if job.get("summaryWait")]
    wait = job["summaryWait"]
    assert wait["reason"] == "isolated" and wait["attempts"] == 1 and wait["location"] == last
    assert runner.queue.waiting_original(job["id"], wait["id"], repo.head().revision) == ("new.png", data)
    assert seen[last] == 1


@pytest.mark.parametrize("old", [True, False])
async def test_official_isolation_wait_survives_restart_and_does_not_overwrite_valid_copy(repo, worker, monkeypatch, old):
    engine, probe = worker
    data, last = _large(3072)
    digest = _attach(repo, _IMAGE, data)

    async def overview(client, slot, fragments):
        return "上版可用说明"

    monkeypatch.setattr(model, "synthesize", overview)
    if old:
        official.request(engine.scheduler, repo.head().revision)
        await finish(engine, probe)
        assert repo.sources()[_KEY]["understanding"]["overview"]
        engine.vision.identities["text"] = "new-model"
    before = repo.snapshot()
    seen = _isolate_last(monkeypatch, last)
    official.request(engine.scheduler, repo.head().revision)
    await finish(restart(engine), probe)
    active = repo.head().revision
    assert repo.snapshot().official == before.official and repo.has_blob(digest)
    wait, = official_wait.status(engine.scheduler, active)["items"]
    assert wait["reason"] == "isolated" and wait["attempts"] == 1 and wait["location"].endswith(last)
    assert not wait["skipped"] and not official_store.pending(repo, "different", retry=True)[1]
    official.request(engine.scheduler, active)
    await finish(restart(engine), probe)
    assert seen[last] == 1 and repo.head().revision == active


async def test_only_the_optional_paired_chart_detail_keeps_summary_but_never_reopens_pixels(repo):
    data = _record(_picture(width=3072, height=512))
    item = {"name": "chart.png", "data": data, "related": {}}
    reader = Reading(item, lambda *_: "单独核过总览的说明")
    result = await reader.read(1)
    assert isolated_copy(result) is result and result["fragments"][0]["records"]
    with pytest.raises(ValueError, match="未采纳"):
        checked_part(result, 0)
    detail, = result["skipDetails"]
    for changes in ({"skipDetails": []}, {"skipDetails": [dict(detail, reason="empty")]},
                    {"skipDetails": [dict(detail, reason="missing", attempts=3)]},
                    {"skipped": [*result["skipped"], "图片 局部 0,0,8,8"]}):
        view = isolated_copy(dict(result, **changes))
        assert not view["overview"] and not view["fragments"][0]["summary"]
        assert view["fragments"][0]["records"]


async def test_real_mcp_keeps_independent_pdf_text_without_the_mixed_page_summary(repo, service, monkeypatch):
    from tests.test_knowledge_files import _pdf
    from tests.test_knowledge_search import CONFIG
    from vastarmorai_mcp_materials.config import load_server_config
    from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, create_mcp

    pytest.importorskip("PySide6.QtPdf")
    runner, probe = service
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 20)
    pdf = _pdf([b"BT /F1 5 Tf 3 44 Td (Alpha unit blue. Hidden cell.) Tj ET"])
    first, second = knowledge_files.iter_fragments("document.pdf", pdf)
    assert "Alpha" in first["text"] and "Hidden" in second["text"]

    async def read(client, slot, fragment, context):
        if fragment["location"] == second["location"]:
            raise EmptyMaterial
        return {**model.extract(fragment), "summary": "Nimbustorch"}

    monkeypatch.setattr(model, "understand", read)
    submit(runner.queue, pdf, "document.pdf")
    await drain(runner, probe)
    row, = repo.snapshot().knowledge.values()
    assert row["state"] == "ready" and not row.get("overview") and "Nimbustorch" not in str(row)
    with pytest.raises(ValueError, match="未采纳"):
        checked_part(row, 0)
    mcp, _ = create_mcp(load_server_config(CONFIG, database=repo.path))

    async def search(term):
        result = await mcp.call_tool(KNOWLEDGE_TOOL, {"query": term})
        return result.structuredContent["results"]

    alpha = await search("Alpha")
    assert alpha and "Alpha" in str(alpha) and "Hidden" not in str(alpha)
    assert not await search("Nimbustorch")
