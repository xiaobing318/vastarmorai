"""Manual intake and review with controlled model responses."""
import json
import logging
from collections import Counter
from types import SimpleNamespace

import pytest

from tests.fixtures.manual_store import _Publisher
from tests.pipeline_responses import staged
from tests.review_responses import response

from vastarmorai_service_manager.materials_sync import knowledge_worker as worker
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.scheduler import Scheduler
from vastarmorai_service_manager.materials_sync.vision import VisionRuntime
from vastarmorai_service_manager.request_gate import Writes


@pytest.fixture
def service(repo, monkeypatch):
    scheduler = Scheduler(repo, _Publisher(repo), lambda: {"idleSeconds": 5}, logging.getLogger("knowledge"))
    scheduler._writes = Writes()
    scheduler.intake = Intake(repo)
    scheduler.set_available(True)
    vision = VisionRuntime(None, scheduler)
    monkeypatch.setattr(VisionRuntime, "parallelism", 1, raising=False)
    vision.writes = scheduler._writes
    vision.identities = {"text": "text-v1", "visual": "visual-v1"}
    vision.ready_for_model = True

    async def ready(_duration):
        return vision.ready_for_model

    @staged
    async def generate(_probe, operation, cancelled):
        assert not cancelled()
        assert not scheduler._writes.materials_busy
        return await operation(None, 0)

    async def generate_with_witness(probe, operation, cancelled):
        if getattr(operation, "purpose", "") == "align":
            data = json.loads(operation.keywords["prompt"].rsplit("\n", 1)[1])
            if data["候选"] == {"0": "待核对的附加说明"} and data["证据"]:
                # The synthetic reviewer located the reopened passage but deferred its interpretation.
                return response((0, 0, "uncertain"))
        return await generate(probe, operation, cancelled)

    async def prepare(probe):
        return vision.identities

    async def defer(client, slot, **request):
        return '{"blocked": false, "facts": []}'

    async def answer(client, slot, fragment, context):
        return {**worker.understand.extract(fragment), "summary": "测试设备运行环境",
                "pending": ["待核对的附加说明"]}

    monkeypatch.setattr(worker.understand, "understand", answer)
    monkeypatch.setattr(worker.evidence_review.vision_model, "deep_complete", defer)
    monkeypatch.setattr(vision, "prepare", prepare)
    monkeypatch.setattr(vision, "current", lambda *_: True)
    monkeypatch.setattr(vision, "generate", generate_with_witness)
    scheduler.vision = vision
    return worker.KnowledgeWorker(vision), SimpleNamespace(ready=ready)


def submit(queue, data=b"system", name="readme.txt"):
    job = queue.create("owner", "one", queue.repository.head().revision)
    queue.upload(job, "owner", name, data)
    queue.commit(job, "owner")
    return job


async def drain(runner, probe):
    for i in range(10):
        runner.retry_at = 0
        if not await runner.step(probe):
            assert not runner.vision.writes.materials_busy and runner.vision.writes.active == 0
            return
    pytest.fail("任务未完成")


def _answers(monkeypatch, results):
    calls = Counter()
    answer = worker.understand.understand

    async def infer(client, slot, fragment, context):
        key = fragment["text"].strip()
        calls[key] += 1
        if error := results.get(key):
            raise error()
        return await answer(client, slot, fragment, context)

    monkeypatch.setattr(worker.understand, "understand", infer)
    return calls


def _waiting(queue):
    job, = [job for job in queue.status() if job.get("summaryWait")]
    assert job["status"] == "failed"
    wait = job["summaryWait"]
    assert wait["attempts"] == 3 and wait["location"]
    return job, wait
