"""Separate withheld readings from allowed evidence that failed only the public visual review."""
from __future__ import annotations

import base64
from dataclasses import replace
import json

from mcp import types
import pytest

from tests import materials_evidence, materials_visuals, preview_protocol, preview_samples
from tests.test_knowledge_search import SETTINGS
from tests.test_knowledge_store import repo
from tests.test_knowledge_vectors import settings
from tests.test_knowledge_worker import drain, service
from tests.test_understanding_policy import _select
from vastarmorai_mcp_materials import embedding_client, preview_candidates, retrieval
from vastarmorai_mcp_materials.database_index import DatabaseIndex
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_embeddings, knowledge_store, knowledge_understand, preview_refs, preview_store, vision_model,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.knowledge_understand import understand as _interpret
from vastarmorai_service_manager.request_gate import Writes


def _indexed(repo, settings):
    from tests import pixel_permissions

    worker = knowledge_embeddings.KnowledgeIndex(
        repo, settings.embedding, Writes(), lambda: False, lambda _: None,
        permits=lambda revision: pixel_permissions.current(repo.path, revision))
    for _ in range(10):
        if worker.due():
            worker.advance(lambda: True)
    assert not worker.due()
    return worker


class _Session:
    """Use the real index, review store and renderer. Only the MCP wire is in process."""

    def __init__(self, repo, queue):
        self.repo, self.queue = repo, queue
        self.index = DatabaseIndex(replace(SETTINGS, database=repo.path))
        self.renderer = preview_refs.Renderer()

    async def call_tool(self, name, arguments):
        assert name == preview_protocol.KNOWLEDGE_TOOL
        with preview_candidates.capture() as candidates:
            result = self.index.search_knowledge(arguments["query"])
        refs = preview_refs.register(self.queue, "reader", "model", self.repo.head().revision, candidates)
        items = [{k: v for k, v in row.items() if k in ("ref", "kind", "source", "caption")} for row in refs]
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(result))], structuredContent=result,
            _meta={"vastarmorai/previews": {"version": 1, "items": items}} if items else None,
        )

    async def read_resource(self, uri):
        ref, view, *coordinates = str(uri).removeprefix("vastarmorai://preview/").split("/")
        x, y = map(int, coordinates or (0, 0))
        value = self.renderer.read(self.queue, "reader", "model", ref, view, x, y)
        if view == "info":
            item = types.TextResourceContents(uri=uri, mimeType="application/json", text=json.dumps(value))
        else:
            item = types.BlobResourceContents(uri=uri, mimeType="image/png", blob=base64.b64encode(value).decode())
        return types.ReadResourceResult(contents=[item])


@pytest.mark.parametrize("held", [True, False])
async def test_public_pair_reissues_only_after_review_and_negative_has_the_right_evidence(
        repo, service, settings, monkeypatch, held):
    from tests import materials_hybrid
    from vastarmorai_mcp_materials.database_index import build_snapshot
    pytest.importorskip("PySide6.QtPdf")
    runner, probe = service
    _select(runner.vision, "low")
    files = {k: v for k, v in preview_samples.samples().items() if k in {"baseline.png", "staff.png"}}

    async def answer(client, slot, prompt, *args, **kwargs):
        assert kwargs["json_object"]
        if prompt.endswith("\n{}"):
            assert kwargs["image"] and "R830" not in prompt
            return json.dumps({"facts": [], "blocked": False})
        return json.dumps({"summary": "不同卡数下的批量性能测试", "blocked": held and "R8302" in prompt})

    monkeypatch.setattr(knowledge_understand, "understand", _interpret)
    monkeypatch.setattr(vision_model, "deep_complete", answer)
    job = runner.queue.create("owner", "sample", repo.head().revision)
    for name, data in files.items():
        runner.queue.upload(job, "owner", name, data)
    runner.queue.commit(job, "owner")
    await drain(runner, probe)
    head = repo.head()
    for entry in knowledge_store.list_entries(repo):
        item = knowledge_store.entry(repo, entry["id"])
        args = (item["digest"], files[item["name"]], files, item["reasoningEffort"])
        materials_visuals.verify_copy(item, {item["id"]: item["digest"]}, *args)
        part, = item["fragments"]
        assert not part["facts"] and len(part["records"]) == 2
        damaged = dict(item, fragments=[dict(part, records=[])])
        with pytest.raises(AssertionError, match="records"):
            materials_visuals.verify_copy(damaged, {item["id"]: item["digest"]}, *args)
        if item["name"] == "baseline.png":
            with pytest.raises(AssertionError, match="overview"):
                materials_visuals.verify_copy(dict(item, overview=""), {item["id"]: item["digest"]}, *args)

    unit = retrieval.checked_vector([1, 0, 0])
    monkeypatch.setattr(embedding_client, "request_embeddings", lambda _, prompts, **kwargs: [unit] * len(prompts))
    monkeypatch.setattr(embedding_client, "request_image", lambda *_args, **kwargs: unit)
    monkeypatch.setattr(materials_visuals, "_embedding", lambda *_args: settings.embedding)
    positive, _, negative, *_ = preview_samples.cases()
    prior = old = None
    for level in ("low", "high"):
        queue = Intake(repo)
        preview_store.bind_reasoning(queue, "model", level, managed="identity")
        assert _indexed(repo, settings).progress["imageTotal"] == 0
        waiting = materials_visuals.review_state(repo.path, head.revision, set(files))
        assert not waiting["baseline.png"][0]["public"]
        assert waiting["baseline.png"][0]["records"] == waiting["baseline.png"][0]["originals"] == 2
        session = _Session(repo, queue)
        if old:
            for view in ("info", "preview", "tile"):
                with pytest.raises(catalog.StaleRevision):
                    session.renderer.read(queue, "reader", "model", old, view, 0, 0)
            with pytest.raises(AssertionError, match="缺少"):
                await preview_protocol.check(session, positive, files, head)
        allowed = denied = 0
        for target in preview_store.targets(queue, head.revision, "model"):
            public = knowledge_store.entry(repo, target["owner"])["name"] == positive.name
            preview_store.save_review(queue, head.revision, "model", target, 1, "allowed" if public else "denied")
            allowed += public
            denied += not public
        assert allowed == 1 and denied == int(not held and not old)
        rebuilt = _indexed(repo, settings)
        assert rebuilt.progress["imageTotal"] == rebuilt.progress["imageDone"] == 1
        reviews = materials_visuals.review_state(repo.path, head.revision, set(files))
        assert reviews["baseline.png"][0]["public"]
        assert not reviews["staff.png"][0]["public"]
        assert reviews["staff.png"][0]["excluded"]
        assert "private-test-bench" not in json.dumps(reviews)
        assert materials_visuals.index_ready(repo.path, head, rebuilt.progress)
        assert not materials_visuals.index_ready(repo.path, head, dict(rebuilt.progress, imageTotal=2))
        current = materials_evidence.private(repo.path, head, "unused")
        assert materials_visuals.review_pair(repo.path, head, files, hybrid=True, repeated=bool(old)) == held
        source = repo.snapshot()
        plan = materials_visuals.plan_for(repo.path, source, build_snapshot(source), settings.embedding)
        monkeypatch.setattr(materials_hybrid, "request_embeddings", lambda *_a, **_kw: [unit])
        materials_hybrid.image_recall(repo.path, head, settings.embedding, plan)
        weak = retrieval.checked_vector([1, 2, 0])
        monkeypatch.setattr(materials_hybrid, "request_embeddings", lambda *_a, **_kw: [weak])
        with pytest.raises(AssertionError, match="相似度"):
            materials_hybrid.image_recall(repo.path, head, settings.embedding, plan)
        materials_evidence.check_review(prior, current, preview_store.stats(queue, "model"), held=held)
        item = await preview_protocol.check(session, positive, files, head)
        assert item and item["ref"] != old
        assert await preview_protocol.check(session, negative, files, head, held=held) is None
        with pytest.raises(AssertionError):
            await preview_protocol.check(session, negative, files, head, held=not held)
        old, prior = item["ref"], current


def test_equal_pixels_and_duplicate_records_still_require_the_original_approved_index(
        repo, settings, monkeypatch, tmp_path):
    pytest.importorskip("PySide6.QtPdf")
    from hashlib import sha256
    from zlib import crc32

    from tests import materials_migration, materials_versions
    from tests.evidence_fixtures import accepted
    from tests.test_knowledge_store import _request, _publish
    from vastarmorai_mcp_materials import database
    from vastarmorai_service_manager.materials_sync import backup, knowledge_files

    baseline = preview_samples.chart("R8301")
    records = materials_visuals._records(baseline)
    copies = [records[0], records[1], records[0]]
    packet = b"tEXtRecords\0" + json.dumps(copies).encode()
    prefix = baseline[:baseline.index(b"tEXtRecords\0") - 4]
    changed = prefix + (len(packet) - 4).to_bytes(4) + packet + crc32(packet).to_bytes(4) + baseline[-12:]
    assert sha256(changed).digest() != sha256(baseline).digest()
    source, = knowledge_files.iter_fragments("baseline.png", changed)
    original, = knowledge_files.iter_fragments("baseline.png", baseline)
    assert source["image"] == original["image"] and source["records"] == copies
    item = _request(repo, data=changed)
    item.update(name="baseline.png", related={}, overview="测试概览",
                fragments=[knowledge_understand.extract(source) | dict(summary="测试图表")])
    accepted(item)
    old = database.serving_pair(item)
    part, = item["fragments"]
    proofs = [r for r in part["proofs"] if r["kind"] == "record"]
    assert len(proofs) == 3
    proofs[0].update(manual="rejected")
    part["proofs"].remove(proofs[2])
    assert materials_visuals.reviewed_records(item) == 1
    _publish(repo, item)
    published = database.snapshot(repo.path)
    view, = published.knowledge[item["id"]]["fragments"]
    assert materials_visuals.record_positions(view, copies) == [1]
    ref, = view["recordRefs"]
    for broken in (dict(index=0), dict(index=True), dict(digest="f" * 64)):
        with pytest.raises(AssertionError):
            materials_visuals.record_positions(dict(view, recordRefs=[ref | broken]), copies)
    with pytest.raises(AssertionError, match="原图"):
        materials_visuals.record_positions(dict(view, frameBlocked=False), copies)

    unit = retrieval.checked_vector([1, 0, 0])
    monkeypatch.setattr(embedding_client, "request_embeddings", lambda _, prompts, **kwargs: [unit] * len(prompts))
    monkeypatch.setattr(materials_visuals, "_embedding", lambda *_args: settings.embedding)
    assert _indexed(repo, settings).progress["imageTotal"] == 0
    materials_migration._partial(repo.path, published, item["id"], changed, old)
    for selected in (None, repo.head().active):
        target = tmp_path / f"export-{selected}.sqlite3"
        backup.export_database(repo.path, target, version=selected)
        materials_versions.validate_export(repo.path, target, selected)
        migrated = database.snapshot(target).knowledge[item["id"]]
        assert materials_visuals.record_positions(migrated["fragments"][0], copies) == [1]
