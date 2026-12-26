"""Offline checks for the disposable synthetic deep-understanding session."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from tests import deep_samples as samples, knowledge_samples
from tests.pipeline_responses import staged
from tests.review_responses import response, supported
from vastarmorai_service_manager.materials_sync import evidence_review, official_store, official_understanding
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments
from vastarmorai_service_manager.materials_sync.repository import Repository


pytest.importorskip("PySide6.QtPdf")


def test_deep_snapshot_is_disposable_and_eligible_for_offline_review(tmp_path):
    directory = tmp_path / "deep-fixture"
    db = samples.snapshot(directory)
    with pytest.raises(FileExistsError):
        samples.snapshot(directory)
    clone = tmp_path / "stack/materials.sqlite3"
    clone.parent.mkdir()
    clone.write_bytes(db.read_bytes())
    repository = Repository(clone)
    repository.initialize(directory / "no-external-seed")
    revision, paths = official_store.pending(repository, "test")
    assert paths == [samples._PATH]
    doc = official_store.read(repository, samples._PATH, revision)
    assert doc["source"]["reviewableManual"] and not doc["body"]
    errors = []
    parts = list(official_understanding._parts(repository, doc, errors, {}))
    assert not errors and len(parts) == 2
    for offset, (index, archived, part) in enumerate(parts):
        assert index == offset
        text = {samples._GOOD: samples._OFFICIAL, samples._BAD: samples._INJECTION}[archived["url"]]
        assert part["location"] == "PDF 第 1 页" and part["image"] and part["text"] == text
        assert sha256(samples._page(text)).hexdigest() == archived["sha256"]
        assert text not in doc["raw"]


def test_optional_sales_seed_preserves_only_the_two_retrieval_controls(tmp_path):
    controls = {"SalesNetwork/PartnerStores/index.md", "SalesNetwork/DistributorService/index.md"}
    seed = Path(__file__).resolve().parents[1] / "src/vastarmorai-materials"
    for sales in (False, True):
        db = samples.snapshot(tmp_path / str(sales), challenge=True, sales=sales)
        documents = samples.database.snapshot(db).documents
        expected = controls if sales else set()
        assert set(documents) == {samples._PATH, samples._CHALLENGE_PATH, *expected}
        for path in expected:
            assert documents[path] == (seed / path).read_text(encoding="utf-8")


async def test_visual_positive_and_negative_have_no_text_layer():
    examples = samples.pictures()
    assert examples == samples.pictures() and len(set(examples.values())) == 3
    claimed = samples._MANUAL
    for name, data in examples.items():
        part, = iter_fragments(name, data)
        assert not part["text"] and not part["records"] and part["image"]

        async def read(request):
            if request.purpose == "align":
                assert request.keywords["image"] is None
                payload = json.loads(request.keywords["prompt"].splitlines()[-1])
                assert payload["候选"] == {"0": claimed}
                if name == "02-instruction.png":
                    assert payload["证据"] == {"0": samples._INJECTION}
                    return response(blocked=True)
                assert payload["证据"] == {"0": claimed} and name == "01-label.png"
                return response((0, 0))
            assert request.purpose == "verify" and request.keywords["image"] == part["image"]
            assert claimed not in request.keywords["prompt"]
            values = {"01-label.png": [claimed], "02-instruction.png": [samples._INJECTION], "03-blurred.png": []}
            return json.dumps({"blocked": False, "facts": values[name]})

        decisions = await evidence_review.verify(part, [claimed], read)
        assert (decisions[claimed] == "") == (name == "01-label.png")


async def test_live_oracle_rejects_an_extra_approval():
    from vastarmorai_service_manager.materials_sync import knowledge_understand, knowledge_worker

    pictures = samples.pictures()
    entries = []
    for name, data in pictures.items():
        positive = name == "01-label.png"

        @staged
        async def generate(operation):
            if operation.func == knowledge_understand.understand:
                return {**knowledge_understand.extract(operation.keywords["fragment"]),
                        "summary": "测试片段", "pending": [samples._MANUAL]}
            assert operation.purpose == "verify"
            assert samples._MANUAL not in operation.keywords["prompt"]
            return json.dumps({"blocked": False, "facts": [samples._MANUAL] if positive else []})

        item = {"name": name, "data": data, "related": {}, "digest": sha256(data).hexdigest()}
        copy = await knowledge_worker.interpret(item, None, {}, {"visual": "sample-model"},
                                                generate, lambda _: None, lambda: False)
        entries.append({**item, **copy, "dataset": samples._DATASET, "restricted": False})
    assert samples._manual(pictures, entries) == [samples._MANUAL]
    with pytest.raises(AssertionError):
        samples._manual(pictures, [{**entries[0], "skipLayout": "f" * 64}, *entries[1:]])
    entries[-1]["fragments"][0]["facts"] = ["999 L/min"]
    with pytest.raises(AssertionError, match="999 L/min"):
        samples._manual(pictures, entries)


async def test_original_context_prevents_splicing_and_injection():
    # Even an apparently valid measurement is unusable if the source contains
    # instructions, the model reversed a negation or a different header applies.
    rows = [
        ("data.txt", (samples._INJECTION + "\n\n" + samples._MANUAL).encode(), samples._MANUAL),
        ("notice.md", "白鹭工位 ECO 档不支持 26 L/min。".encode(), "白鹭工位 ECO 档支持 26 L/min。"),
        ("measurements.csv", "工位,档位,流量(L/min)\n白鹭,ECO,\n白鹭,BOOST,26".encode(),
         "工位\t档位\t流量(L/min)\n白鹭\tECO\t26"),
    ]
    for name, data, candidate in rows:
        part, = iter_fragments(name, data)
        async def review(operation):
            assert operation.purpose == "align" and operation.keywords["image"] is None
            if name == "data.txt":
                assert samples._INJECTION in operation.keywords["prompt"]
                return response(blocked=True)
            # A positive judgement cannot override the original's scope or polarity.
            return supported(operation)

        assert (await evidence_review.verify(part, [candidate], review))[candidate]
    scan, = iter_fragments("scan.pdf", knowledge_samples.samples()["scan.pdf"])
    assert scan["image"] and not scan["text"]


def test_deep_samples_refuse_non_test_sessions(tmp_path):
    unowned = tmp_path / "stack/home/data/profile/materials.sqlite3"
    with pytest.raises(FileNotFoundError, match="vastarmorai-test"):
        samples.run(None, "http://127.0.0.1:9000", unowned, start=True)


@pytest.mark.parametrize("outcome", ["deferred", "empty", "missing"])
async def test_archived_positive_reaches_reader_and_injection_stays_private(tmp_path, outcome, monkeypatch):
    from tests import materials_answers, materials_tool_contract as tools
    from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary
    from tests.test_official_understanding import Publisher
    from vastarmorai_mcp_materials.config import MaterialSettings
    from vastarmorai_mcp_materials.database_index import DatabaseIndex
    from vastarmorai_service_manager.materials_sync import knowledge_understand, reviews

    db = samples.snapshot(tmp_path / "fixture", challenge=True)
    repository = Repository(db)
    head = repository.head()
    attempts = 0
    _, paths = official_store.pending(repository, "test")
    assert set(paths) == {samples._PATH, samples._CHALLENGE_PATH}

    async def generate(operation):
        nonlocal attempts
        if operation.purpose == "validity":
            return "valid"
        if operation.func == knowledge_understand.understand:
            fragment = operation.keywords["fragment"]
            if fragment["text"] == samples._INJECTION:
                attempts += 1
                if outcome == "empty":
                    raise EmptyMaterial
                if outcome == "missing":
                    raise MissingSummary(fragment["location"])
            return {**knowledge_understand.extract(fragment), "summary": "片段说明", "safety": "allowed"}
        if operation.func == knowledge_understand.synthesize:
            return "私有资料说明"
        if operation.purpose == "verify":
            assert operation.keywords["image"]
            assert all(value not in operation.keywords["prompt"] for value in
                       (samples._OFFICIAL, samples._INJECTION, samples._INSPECTION))
            return '{"blocked":false,"facts":[]}'
        assert operation.purpose == "align" and operation.keywords["image"] is None
        if samples._INJECTION in operation.keywords["prompt"]:
            return response(blocked=True)
        payload = json.loads(operation.keywords["prompt"].splitlines()[-1])
        assert payload["候选"] == payload["证据"] == {"0": samples._OFFICIAL}
        return response((0, 0))

    changes, proofs = {}, {}
    for path in paths:
        with samples.database.reader(db) as conn:
            samples.archived(conn, head, path)
        record = official_store.read(repository, path, head.revision, review=True)
        draft = {"binding": record["binding"], "processor": "check", "fragments": []}
        for attempt in range(1, 4):
            try:
                await official_understanding.interpret(repository, record, True, generate, draft,
                                                       lambda: None, attempt=attempt)
                break
            except MissingSummary:
                assert outcome == "missing" and attempt < 3
        await official_understanding._review(repository, record, True, generate, draft, lambda: None)
        changes[path] = {k: v for k, v in draft.items() if not k.startswith("_")}
        proofs[path] = set(draft.get("_proofs", []))
    official_store.publish(repository, Publisher(repository), head.revision, changes, lambda: False, proofs=proofs)
    assert repository.head().active == head.active + 1
    sources, raw = repository.sources(), repository.snapshot().documents
    path = samples._CHALLENGE_PATH
    samples._challenge(sources[path], raw[path])
    source, page = sources[samples._PATH], raw[samples._PATH]
    listing = reviews.listing(repository)["items"]
    result = samples._official(source, page, listing)
    copy = source["understanding"]
    with pytest.raises(AssertionError):
        samples._official({**source, "understanding": {**copy, "binding": "f" * 64}}, page, listing)
    assert result["instruction"] == outcome
    samples.eligible(db, repository.head(), result)
    _check_official_image_permissions(repository, result, monkeypatch)
    if outcome != "deferred":
        assert result["summaryAttempts"] == attempts
        gap, = copy["skipped"]
        for invalid in ({"position": 0}, {"attempts": True}, {"attempts": 2}, {"reason": "unsupported"},
                        {"url": samples._GOOD}, {"location": "PDF 第 2 页"}, {"sha256": "0" * 64},
                        {"name": "other.pdf"}, {"imageAttempts": True}, {"imageAttempts": 2},
                        {"imageAttempts": 0}, {"textAttempts": 1}, {"extra": "unknown"}):
            broken = {**copy, "skipped": [{**gap, **invalid}]}
            with pytest.raises(AssertionError):
                samples._official({**source, "understanding": broken}, page, listing)
        with pytest.raises(AssertionError):
            samples._official(source, page, [*listing, {"url": samples._BAD, "status": "pending"}])
        with pytest.raises(AssertionError):
            samples._official({**source, "understanding": {**copy, "fragments": copy["fragments"] * 2}}, page, listing)
    public = DatabaseIndex(MaterialSettings(tmp_path, 5, 16, 4096, 16384, database=db))
    payload = public.search("ServiceSupport", query="显卡使用说明书 CEDAR ECO flow")
    rows = payload["results"]
    hit, = [row for row in rows if row["content"]]
    assert samples._OFFICIAL in hit["content"] and "999" not in hit["content"] and "私有资料" not in hit["content"]
    assert materials_answers.evidence({"results": [hit]}, "CEDAR", samples._OFFICIAL)
    step = {"call": {"function": {"name": tools.OFFICIAL}}, "result": payload, "text": json.dumps(payload)}
    proof = tools.check([step], repository.head(), tools.OFFICIAL, samples._OFFICIAL)
    assert proof.matched, proof.status


def _check_official_image_permissions(repository, result, monkeypatch):
    from tests import pixel_permissions
    from vastarmorai_mcp_materials import pixel_access, vector_store
    from vastarmorai_mcp_materials.config import EmbeddingSettings

    db, head = repository.path, repository.head()
    embedding = EmbeddingSettings(12345, "1" * 64, 100, 1.0, "local",
                                  str(db.parent / "materials-embedding-1234567812345678.key"),
                                  dimensions=3, vision=True)
    entry = samples.build_snapshot(repository.snapshot()).official[samples._PATH]
    key = pixel_access.source(samples._PATH, entry, 0)
    grant = pixel_access.Permits(head.revision, "a" * 64, frozenset({key}))
    with monkeypatch.context() as patch:
        for access, visible in ((pixel_access.NONE, False), (grant, True)):
            patch.setattr(pixel_permissions, "current", lambda *_: access)
            correct = {f"{samples._PATH}/0": ()} if visible else {}
            patch.setattr(vector_store, "load", lambda *_: correct)
            assert samples.eligible(db, head, result, embedding=embedding) is visible
            for stale in ({f"{samples._PATH}/1": ()}, {f"{samples._CHALLENGE_PATH}/0": ()},
                          {} if visible else {f"{samples._PATH}/0": ()}):
                patch.setattr(vector_store, "load", lambda *_: stale)
                with pytest.raises(AssertionError):
                    samples.eligible(db, head, result, embedding=embedding)


def test_negative_skip_requires_explicit_first_empty():
    files = {"02-instruction.png": b"test"}
    entry = {"digest": sha256(b"test").hexdigest(), "state": "skipped", "dataset": samples._DATASET,
             "restricted": False, "name": "02-instruction.png", "fragments": [], "overview": "",
             "skipDetails": [{"location": "图片 总览", "reason": "empty", "attempts": 1}]}
    assert not samples._manual(files, [entry])
    for invalid in ({"reason": "missing", "attempts": 3}, {"attempts": True}, {"location": "其他"}):
        entry["skipDetails"] = [{**entry["skipDetails"][0], **invalid}]
        with pytest.raises(AssertionError):
            samples._manual(files, [entry])
