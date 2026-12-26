"""Exercise standalone refusals through the real first-read parser and both summary queues."""

from collections import Counter
import json

import pytest

from tests.pipeline_responses import staged

from tests.test_knowledge_store import repo
from tests.test_knowledge_summary_queue import _waiting
from tests.test_knowledge_worker import service, submit, drain
from tests.test_official_store import _copy, _install
from tests.test_official_understanding import worker
from tests.test_official_wait import drain as drain_official
from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_store, knowledge_understand
from vastarmorai_service_manager.materials_sync import official_understanding as official, official_wait
from vastarmorai_service_manager.materials_sync.knowledge_understand import understand
from vastarmorai_service_manager.materials_sync.summary_policy import MissingSummary


@pytest.fixture
def first_reads(service, monkeypatch):
    """Keep the queue fixture's review stub and substitute only the first model reply."""
    calls = Counter()
    previous = knowledge_understand.vision_model.deep_complete

    async def complete(client, slot, prompt, *args, **kwargs):
        if "noInformation" not in prompt:
            return await previous(client, slot, prompt=prompt, **kwargs)
        source = json.loads(prompt.splitlines()[-1])["原文"].strip()
        calls[source] += 1
        if source == "valid":
            return json.dumps({"summary": "标签注明流量，读数不确定。"})
        return json.dumps({"summary": "I cannot answer." if source == "refuse" else "不能作答。",
                           "noInformation": False})

    monkeypatch.setattr(knowledge_understand, "understand", understand)
    monkeypatch.setattr(knowledge_understand.vision_model, "deep_complete", complete)
    return calls


async def test_refused_replacement_waits_after_three_and_keeps_old_entry(service, repo, first_reads):
    runner, probe = service
    submit(runner.queue, b"valid")
    await drain(runner, probe)
    old, = knowledge_store.list_entries(repo)
    assert old["state"] == "ready"
    submit(runner.queue, b"refuse")
    await drain(runner, probe)
    assert first_reads == {"valid": 1, "refuse": 3}
    _waiting(runner.queue)
    assert knowledge_store.list_entries(repo) == [old]


async def test_mixed_manual_source_keeps_only_the_answered_position(service, repo, first_reads, monkeypatch):
    runner, probe = service
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 8)
    submit(runner.queue, b"refuse\nvalid")
    await drain(runner, probe)
    assert first_reads == {"refuse": 3, "valid": 1}
    row, = knowledge_store.list_entries(repo)
    pair = knowledge_store.entry(repo, row["id"])
    fragment, = pair["fragments"]
    assert fragment["text"].strip() == "valid" and pair["skipped"] == ["正文 第 1 段"]


async def test_refused_official_reread_waits_after_three_and_keeps_old_copy(worker, repo, first_reads):
    engine, probe = worker
    _install(repo, _copy(repo, processor=official._processor(engine.vision.identities)))
    before = repo.snapshot()
    engine.vision.identities["text"] = "another-model"
    official.request(engine.scheduler, repo.head().revision)
    await drain_official(engine, probe)
    assert list(first_reads.values()) == [3]
    assert repo.snapshot().official == before.official
    item, = official_wait.status(engine.scheduler, repo.head().revision)["items"]
    assert item["attempts"] == 3 and not item["skipped"]


async def test_mixed_official_source_keeps_only_the_answered_attachment(repo, first_reads):
    urls = ["https://www.vastarmor.com.cn/" + stem + ".txt" for stem in ("a", "b")]
    record = {"body": "", "title": "产品", "source": {}, "url": "https://www.vastarmor.com.cn/",
              "links": {url: repo.put_blob(data) for url, data in zip(urls, (b"refuse", b"valid"), strict=True)}}
    draft = {"fragments": [], "overview": ""}

    @staged
    async def generate(operation):
        return await operation(None, 0)

    for attempt in (1, 2):
        with pytest.raises(MissingSummary):
            await official.interpret(repo, record, True, generate, draft, lambda: None, attempt=attempt)
    result = await official.interpret(repo, record, True, generate, draft, lambda: None, attempt=3)
    assert first_reads == {"refuse": 3, "valid": 1}
    assert [p["url"] for p in result["fragments"]] == urls[1:]
    assert [p["url"] for p in result["skipped"]] == urls[:1]
