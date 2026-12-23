"""Offline checks for the disposable synthetic deep-understanding session."""

from hashlib import sha256
import json

import pytest

from tests import deep_samples as samples, knowledge_samples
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
    parts = list(official_understanding._parts(repository, doc, errors, 0))
    assert not errors and len(parts) == 2
    for archived, part in parts:
        text = {samples._GOOD: samples._OFFICIAL, samples._BAD: samples._INJECTION}[archived["url"]]
        assert part["location"] == "PDF 第 1 页" and part["image"] and part["text"] == text
        assert sha256(samples._page(text)).hexdigest() == archived["sha256"]
        assert text not in doc["raw"]


async def test_visual_positive_and_negative_have_no_text_layer():
    examples = samples.pictures()
    assert examples == samples.pictures() and len(set(examples.values())) == 3
    claimed = samples._MANUAL
    for name, data in examples.items():
        part, = iter_fragments(name, data)
        assert not part["text"] and not part["records"] and part["image"]

        async def read(request):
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

        async def generate(operation):
            if operation.func == knowledge_understand.understand:
                return {**knowledge_understand.extract(operation.keywords["fragment"]),
                        "summary": "测试片段", "pending": [samples._MANUAL]}
            return json.dumps({"blocked": False, "facts": [samples._MANUAL] if positive else []})

        item = {"name": name, "data": data, "related": {}, "digest": sha256(data).hexdigest()}
        copy = await knowledge_worker.interpret(item, None, {}, {"visual": "sample-model"},
                                                generate, lambda _: None, lambda: False)
        entries.append({**item, **copy, "dataset": samples._DATASET, "restricted": False})
    assert samples._manual(pictures, entries) == [samples._MANUAL]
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
        assert (await evidence_review.verify(part, [candidate], None))[candidate]
    scan, = iter_fragments("scan.pdf", knowledge_samples.samples()["scan.pdf"])
    assert scan["image"] and not scan["text"]


def test_deep_samples_refuse_non_test_sessions(tmp_path):
    unowned = tmp_path / "stack/home/data/profile/materials.sqlite3"
    with pytest.raises(FileNotFoundError, match="vastarmorai-test"):
        samples.run(None, "http://127.0.0.1:9000", unowned, start=True)


async def test_archived_positive_reaches_reader_and_injection_stays_private(tmp_path):
    from tests.test_official_understanding import Publisher
    from vastarmorai_mcp_materials.config import MaterialSettings
    from vastarmorai_mcp_materials.database_index import DatabaseIndex
    from vastarmorai_service_manager.materials_sync import knowledge_understand, reviews

    db = samples.snapshot(tmp_path / "fixture")
    repository = Repository(db)
    head = repository.head()
    record = official_store.read(repository, samples._PATH, head.revision, review=True)

    async def generate(operation):
        if operation.func == knowledge_understand.understand:
            return {**knowledge_understand.extract(operation.keywords["fragment"]), "summary": "片段说明"}
        if operation.func == knowledge_understand.synthesize:
            return "私有资料说明"
        assert operation.purpose == "verify"
        assert samples._OFFICIAL in operation.keywords["prompt"] and samples._INJECTION not in operation.keywords["prompt"]
        return '{"blocked":false,"selected":[0]}'

    draft = {"binding": record["binding"], "processor": "check", "fragments": []}
    copy = await official_understanding.interpret(repository, record, True, generate, draft, lambda: None)
    await official_understanding._review(repository, record, True, generate, copy, lambda: None)
    official_store.publish(repository, Publisher(repository), head.revision,
                           {samples._PATH: {k: v for k, v in copy.items() if not k.startswith("_")}},
                           lambda: False, proofs={samples._PATH: set(copy["_proofs"])})
    assert repository.head().active == head.active + 1
    samples._official(repository.sources()[samples._PATH], repository.snapshot().documents[samples._PATH],
                      reviews.listing(repository)["items"])
    public = DatabaseIndex(MaterialSettings(tmp_path, 5, 16, 4096, 16384, database=db))
    hit, = public.search("ServiceSupport", query="显卡使用说明书 CEDAR ECO flow")["results"]
    assert samples._OFFICIAL in hit["content"] and "999" not in hit["content"] and "私有资料" not in hit["content"]
