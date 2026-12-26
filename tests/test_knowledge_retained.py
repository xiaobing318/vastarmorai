"""Keeping an older edition does not discard the model's newer non-authorizing decisions."""

from collections import deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
import json
import time

import pytest

from tests import pixel_permissions

from tests.test_knowledge_batch import cancel, restart
from tests.test_knowledge_files import _picture
from tests.test_knowledge_readings import _reading, _blind
from tests.test_knowledge_store import repo
from tests.test_knowledge_transfer import _migrate
from tests.test_knowledge_vectors import _worker, settings
from tests.test_knowledge_worker import service, submit, drain
from tests.test_preview_store import _allow
from tests.test_review_overlap import _visible
from vastarmorai_mcp_materials import embedding_client, evidence_projection, knowledge_vectors, retrieval, vector_store
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_retained as retained, knowledge_store as store, knowledge_understand,
    knowledge_verify, preview_refs, preview_store, vision_model,
)
from vastarmorai_service_manager.materials_sync.knowledge_understand import understand, visual_fact
from vastarmorai_service_manager.materials_sync.publisher import Publisher


_NAME = "信息 图.png"
_CLAIM = visual_fact(_reading())


def _controlled(monkeypatch, replies):
    candidate = ()

    async def generate(client, slot, prompt, image=None, **kwargs):
        nonlocal candidate
        if "blocked" not in prompt:
            return "综合说明"
        if "noInformation" not in prompt:
            return _blind(*candidate)
        state = replies.popleft()
        if state == "absent":
            raise vision_model.EmptyResponse
        if state in ("empty", "veto", "missing"):
            return json.dumps({"blocked": state == "veto", "summary": "", "noInformation": state == "empty"})
        candidate = (_reading(condition="") if state == "short" else _reading(),)
        row = {"summary": "首读说明", "facts": [_reading(subject="PIGEON")] if state == "other" else candidate}
        if state == "unconfirmed":
            candidate = ()
        if state != "unknown":
            row["blocked"] = state == "blocked"
        return json.dumps(row)

    monkeypatch.setattr(knowledge_understand, "understand", understand)
    monkeypatch.setattr(vision_model, "deep_complete", generate)


async def _read_again(worker, probe, owner, action="reprocess"):
    options = {}
    if action in ("approve", "reject", "revoke"):
        item = store.entry(worker.repository, owner)
        part = item["fragments"][0]
        text = part["approved" if action == "revoke" else "pending"][0]
        number, = [i for i, value in enumerate(part["candidates"]) if value == text]
        options = dict(fragment=0, kind="fact", fact=number)
    worker.queue.enqueue([owner], worker.repository.head().revision, action, **options)
    await drain(worker, probe)


@pytest.mark.parametrize("source,first,transfer", [
    ("empty", "veto", None), ("allowed", "veto", "single"), ("allowed", "veto", "all"),
    ("other", "veto", "again"), ("allowed", "missing", None), ("allowed", "absent", "single"),
])
async def test_retained_verdict_is_independent_of_disposition_and_review_stamp(
        service, repo, tmp_path, monkeypatch, source, first, transfer):
    from tests.test_knowledge_worker import service as create_worker

    worker, probe = service
    replies = deque([source, first, "empty", "allowed"])
    _controlled(monkeypatch, replies)
    data = _picture()
    batch = submit(worker.queue, data, _NAME)
    await drain(worker, probe)
    row, = store.list_entries(repo)
    owner = row["id"]
    await _read_again(worker, probe, owner)
    old = store.entry(repo, owner)
    assert old["stamp"] == row["stamp"] and store.original(repo, owner)[0] == data
    assert (await _visible(repo, "manual", _CLAIM)) == (source == "allowed")
    with worker.queue._db() as db:
        assert not db.execute("SELECT 1 FROM pieces").fetchone()
        assert db.execute("SELECT count(*) FROM retained_safety").fetchone()[0] == (first == "veto")
    if source == "other":
        await _read_again(worker, probe, owner, "reject")
        assert store.entry(repo, owner)["stamp"] != row["stamp"]
    if transfer:
        version = repo.head().active if transfer == "single" else None
        repo = _migrate(repo, tmp_path / "第一 库", version=version)
        if transfer == "again":
            repo = _migrate(repo, tmp_path / "第二 库", version=repo.head().active)
        assert bool(repo.maintenance(retained.RECORD)) == (first == "veto")
        assert batch.encode() not in repo.path.read_bytes()
        worker, probe = create_worker.__wrapped__(repo, monkeypatch)
        _controlled(monkeypatch, replies)
    repo.initialize(repo.path.parent / "seed")
    worker = restart(worker)
    assert not await worker.step(probe)
    await _read_again(worker, probe, owner)
    part, = store.entry(repo, owner)["fragments"]
    assert not replies and part["summary"] == "首读说明"
    assert part["safety"] == ("blocked" if first == "veto" else "allowed")
    assert (await _visible(repo, "manual", _CLAIM)) == (first != "veto")


async def test_reprocessing_rechecks_holds_before_cutover_even_for_ready_private_results(service, repo, monkeypatch):
    worker, probe = service
    _controlled(monkeypatch, deque(["allowed", "veto", "empty", "allowed"]))
    submit(worker.queue, _picture(), _NAME)
    await drain(worker, probe)
    row, = store.list_entries(repo)
    await _read_again(worker, probe, row["id"])
    worker.queue.enqueue([row["id"]], repo.head().revision, "reprocess")
    # Emulate an old private result generated before the independent check was introduced.
    with monkeypatch.context() as patch:
        patch.setattr(retained, "read", lambda *_: {})
        assert await worker.step(probe)
    staged = worker.queue.read(worker.queue.next_job(), 0)
    assert staged["fragments"][0]["automatic"] == [_CLAIM]
    await drain(restart(worker), probe)
    part, = store.entry(repo, row["id"])["fragments"]
    assert part["safety"] == "blocked" and not part["facts"]
    assert not await _visible(repo, "manual", _CLAIM)


def _vectors(worker, repo, settings):
    for _ in range(4):
        if worker.due():
            worker.advance(lambda: True)
    assert not worker.due() and worker.revision == repo.head().revision
    manifest = knowledge_vectors.plan(worker.revision, repo.snapshot().knowledge, settings.embedding,
                                      permits=worker._access).target
    return vector_store.load(knowledge_vectors.cache_path(repo.path), manifest)


async def test_retained_edition_keeps_its_service_until_reread_then_retires_vectors_and_previews(
        service, repo, settings, monkeypatch):
    worker, probe = service
    _controlled(monkeypatch, deque(["allowed", "veto", "empty", "allowed"]))
    submit(worker.queue, _picture(), _NAME)
    await drain(worker, probe)
    row, = store.list_entries(repo)
    owner = row["id"]
    vector = retrieval.checked_vector([1, 0, 0])
    monkeypatch.setattr(embedding_client, "request_embeddings", lambda s, p, **k: [vector] * len(p))
    monkeypatch.setattr(embedding_client, "request_image", lambda *a, **k: vector)
    index = _worker(repo, settings, [])
    assert _vectors(index, repo, settings)
    assert index.progress["imageDone"] and index.progress["textDone"]
    _allow(worker.queue)

    def register():
        proof = {"stamp": repo.snapshot().knowledge[owner]["stamp"], "fact": 0}
        return preview_refs.register(worker.queue, "instance", "model", repo.head().revision,
                                     [dict(owner=owner, index=0, kind="image", proof=proof)])

    def read():
        return preview_refs.Renderer().read(worker.queue, "instance", "model", ticket["ref"], "info", 0, 0)

    ticket, = register()
    assert read()
    await _read_again(worker, probe, owner)
    assert read() and not index.due()
    await _read_again(worker, probe, owner)
    assert not _vectors(index, repo, settings)
    assert not register() and not preview_store.targets(worker.queue, repo.head().revision, "model")
    with pytest.raises(catalog.StaleRevision):
        read()
    with pytest.raises(ValueError):
        knowledge_verify._prepare(repo, dict(revision=repo.head().revision, id=owner, index=0, query="核读",
                                             deadline=time.monotonic() + 30))


@pytest.mark.parametrize("change", ["none", "replace", "reorder"])
@pytest.mark.parametrize("source", ["blocked", "unknown", "retained"])
async def test_confirmation_lifts_only_the_withdrawal_for_matching_ordered_attachments(
        service, repo, tmp_path, monkeypatch, change, source):
    worker, probe = service
    queue = worker.queue
    html = b'<img src="first.png"><img src="second.png">'
    links = {"first.png": _picture(width=40), "second.png": _picture(width=44)}
    responses = deque(["allowed" if source == "retained" else source, "allowed"])
    _controlled(monkeypatch, responses)

    def send():
        batch = queue.create("owner", "one", repo.head().revision)
        preview = queue.upload(batch, "owner", "sample.html", html, web=links)
        queue.commit(batch, "owner")
        return preview

    assert send()["change"] == "new"
    await drain(worker, probe)
    row, = store.list_entries(repo)
    owner = row["id"]
    if source == "retained":
        responses.extend(["veto", "empty", "empty"])
        await _read_again(worker, probe, owner)
        assert retained.read(queue, store.entry(repo, owner))
    await _read_again(worker, probe, owner, "withdraw")
    if change == "replace":
        links["second.png"] = _picture(width=55)
    elif change == "reorder":
        links = dict(reversed(links.items()))
    responses.extend(["allowed", "allowed"])
    assert send()["restricted"]
    await drain(restart(worker), probe)
    current = store.entry(repo, owner)
    assert not current["restriction"] and not responses
    assert [link["name"] for link in current["relatedDigests"]] == list(links)
    first, second = current["fragments"]
    expected = "allowed" if change != "none" else "unknown" if source == "unknown" else "blocked"
    assert first["safety"] == expected and second["safety"] == "allowed"
    assert bool(first["facts"]) == (expected == "allowed") and second["facts"]
    if source == "retained":
        copy = _migrate(repo, tmp_path / "当前", version=repo.head().active)
        assert bool(copy.maintenance(retained.RECORD)) == (change == "none")


async def test_mixed_replacement_undo_never_attaches_unpublished_holds_to_a_different_original(
        service, repo, tmp_path, monkeypatch):
    worker, probe = service
    queue = worker.queue
    data = _picture()
    responses = deque(["allowed", "veto", "empty", "veto", "empty", "allowed"])
    _controlled(monkeypatch, responses)
    submit(queue, data, _NAME)
    await drain(worker, probe)
    old, = store.list_entries(repo)
    owner = old["id"]
    submit(queue, _picture(width=45), _NAME)
    await drain(worker, probe)
    assert not retained.read(queue, store.entry(repo, owner))
    assert not _migrate(repo, tmp_path / "保旧未替换").maintenance(retained.RECORD)
    await _read_again(worker, probe, owner)
    assert retained.read(queue, store.entry(repo, owner))
    await _read_again(worker, probe, owner, "withdraw")
    activate = repo.activate
    monkeypatch.setattr(repo, "activate", lambda *a, **kw: activate(*a, **{**kw, "max_versions": 1}))
    batch = queue.create("owner", "one", repo.head().revision)
    assert queue.upload(batch, "owner", _NAME, _picture(width=52))["restricted"]
    queue.upload(batch, "owner", "other.txt", b"other")
    queue.commit(batch, "owner")
    for _ in range(4):
        assert await worker.step(probe)
    assert not responses and not repo.head().previous
    assert store.entry(repo, owner)["fragments"][0]["safety"] == "allowed"
    assert not _migrate(repo, tmp_path / "已换件").maintenance(retained.RECORD)
    cancel(queue, batch)
    assert await worker.step(probe)
    assert queue.batch_status(batch)[0]["status"] == "cancelled"
    restored = store.entry(repo, owner)
    assert restored["stamp"] == old["stamp"] and restored["restriction"]
    assert _migrate(repo, tmp_path / "补偿").maintenance(retained.RECORD)
    responses.append("allowed")
    submit(queue, data, _NAME)
    await drain(restart(worker), probe)
    assert store.entry(repo, owner)["fragments"][0]["safety"] == "blocked"


@pytest.mark.parametrize("interrupt", ["before", "initial", "final", "none"])
async def test_replacement_revalidates_withdrawal_and_holds_across_reader_acknowledgements(
        service, repo, monkeypatch, interrupt):
    worker, probe = service
    data = _picture()
    queue = worker.queue
    _controlled(monkeypatch, deque(["blocked", "allowed"]))
    submit(queue, data, _NAME)
    await drain(worker, probe)
    old, = store.list_entries(repo)
    owner = old["id"]
    await _read_again(worker, probe, owner, "withdraw")
    batch = submit(queue, data, _NAME)
    assert await worker.step(probe)
    before = repo.head()
    seen = []

    def command(payload):
        if "activation" in payload:
            with payload["activation"]() as receipt:
                repo.activate(payload["head"].pending, before.active, receipt=receipt)
        return before

    with ThreadPoolExecutor(max_workers=1) as pool:
        def wait(targets, head, cancelled, *, final):
            stage = "final" if final else "initial"
            seen.append(stage)
            assert head == repo.head() and head.active == before.active
            staged = repo.sources(head.pending)[store._path(owner)]["knowledge"]
            part, = staged["fragments"]
            assert part["safety"] == "blocked" and not part["facts"]
            if interrupt == stage:
                pool.submit(cancel, queue, batch).result(timeout=5)
                assert cancelled()

        if interrupt == "before":
            stage = repo.stage

            def renew(*a, **kw):
                pool.submit(store._record, repo, before.revision, {store._hash(owner)}).result(timeout=5)
                assert repo.head().revision == before.revision
                return stage(*a, **kw)

            monkeypatch.setattr(repo, "stage", renew)
        publisher = Publisher(repo, command)
        monkeypatch.setattr(publisher, "_wait", wait)
        monkeypatch.setattr(worker.scheduler, "publisher", publisher)
        if interrupt in ("initial", "final"):
            with pytest.raises(CancelledError):
                await worker.step(probe)
        else:
            assert await worker.step(probe)
    assert seen == ([] if interrupt == "before" else ["initial"] if interrupt == "initial" else ["initial", "final"])
    assert repo.head().pending is None
    item = store.entry(repo, owner)
    assert (item["stamp"] == old["stamp"]) == bool(item["restriction"]) == (interrupt != "none")
    assert item["fragments"][0]["safety"] == "blocked"


@pytest.mark.parametrize("first,action", [
    ("unconfirmed", "reject"), ("allowed", "revoke"), ("blocked", "reject"), ("unknown", "reject")
])
@pytest.mark.parametrize("later", ["allowed", "short"])
async def test_confirming_same_bytes_does_not_restore_a_denied_manual_claim(
        service, repo, monkeypatch, first, action, later):
    from vastarmorai_service_manager.materials_sync.knowledge_worker import review

    worker, probe = service
    data = _picture()
    _controlled(monkeypatch, deque([first, later]))
    submit(worker.queue, data, _NAME)
    await drain(worker, probe)
    row, = store.list_entries(repo)
    owner = row["id"]
    if first == "blocked":
        item = store.entry(repo, owner)
        part, = item["fragments"]
        assert part["candidates"] == [_CLAIM] and not evidence_projection.decisions(part, item["skipLayout"])
        with pytest.raises(ValueError):
            review(item, dict(action="approve", fragment=0, kind="fact", fact=0))
    await _read_again(worker, probe, owner, action)
    if first == "blocked":
        item = store.entry(repo, owner)
        part, = item["fragments"]
        proof = evidence_projection.decisions(part, item["skipLayout"])[0]
        assert proof["stage"] == "manual" and proof["manual"] == "rejected"
        assert _CLAIM in part["rejected"] and not part["facts"]
    await _read_again(worker, probe, owner, "withdraw")
    submit(worker.queue, data, _NAME)
    await drain(restart(worker), probe)
    item = store.entry(repo, owner)
    assert not item["restriction"] and item["stamp"] != row["stamp"]
    part, = item["fragments"]
    assert _CLAIM in part["rejected"] and not part["facts"]
    assert part["safety"] == (first if first in ("blocked", "unknown") else "allowed")
    if later == "short":
        assert visual_fact(_reading(condition="")) in part["pending"]
    assert not await _visible(repo, "manual", _CLAIM)
    assert not await _visible(repo, "manual", visual_fact(_reading(condition="")))


async def test_upgrade_of_retained_private_result_before_cleanup(service, repo, monkeypatch):
    worker, probe = service
    _controlled(monkeypatch, deque(["allowed", "veto", "empty", "allowed"]))
    submit(worker.queue, _picture(), _NAME)
    await drain(worker, probe)
    row, = store.list_entries(repo)
    owner = row["id"]
    worker.queue.enqueue([owner], repo.head().revision, "reprocess")
    for _ in range(2):
        worker.retry_at = 0
        assert await worker.step(probe)
    job = worker.queue.next_job()
    assert worker.queue.read(job, 0)["state"] == "retained"
    with worker.queue._db() as db:
        db.execute("DROP TABLE retained_safety")
    worker = restart(worker)
    await drain(worker, probe)
    assert retained.read(worker.queue, store.entry(repo, owner))
    await _read_again(worker, probe, owner)
    assert store.entry(repo, owner)["fragments"][0]["safety"] == "blocked"


async def test_retained_transfer_does_not_follow_equal_bytes_into_another_dataset(
        service, repo, tmp_path, monkeypatch):
    from tests.test_knowledge_worker import service as create_worker

    worker, probe = service
    replies = deque(["allowed", "veto", "empty", "allowed", "allowed", "allowed"])
    _controlled(monkeypatch, replies)
    data = _picture()
    submit(worker.queue, data, _NAME)
    await drain(worker, probe)
    before, = store.list_entries(repo)
    await _read_again(worker, probe, before["id"])
    batch = worker.queue.create("owner", "独立资料集", repo.head().revision)
    worker.queue.upload(batch, "owner", _NAME, data)
    worker.queue.commit(batch, "owner")
    await drain(worker, probe)
    other, = [entry for entry in store.list_entries(repo) if entry["id"] != before["id"]]
    selected = _migrate(repo, tmp_path / "单版", version=repo.head().active)
    target = _migrate(selected, tmp_path / "整库")
    assert len(target.maintenance(retained.RECORD)) == 1
    worker, probe = create_worker.__wrapped__(target, monkeypatch)
    _controlled(monkeypatch, replies)
    await _read_again(worker, probe, other["id"])
    await _read_again(worker, probe, before["id"])
    assert not replies
    assert store.entry(target, other["id"])["fragments"][0]["safety"] == "allowed"
    assert store.entry(target, before["id"])["fragments"][0]["safety"] == "blocked"
