"""Only issued evidence may enter the bytes of a portable edition."""

import asyncio
from contextlib import closing
import json
import sqlite3

import pytest

from tests.evidence_fixtures import reviewed
from tests.portable_materials import localize
from tests.review_responses import response
from tests.test_knowledge_files import _picture
from tests.test_knowledge_store import _ID, _PATH, _publish, _request, repo
from tests import test_materials_reviews as website
from tests.test_materials_reviews import site
from tests.test_official_understanding import Publisher
from vastarmorai_mcp_materials import database, evidence_projection as evidence
from vastarmorai_service_manager.materials_sync import (
    backup, export_projection, knowledge_store, knowledge_transfer, knowledge_worker, official_store,
    official_understanding, reviews,
)
from vastarmorai_service_manager.materials_sync.repository import Repository


_PUBLIC = "已核验的独立读数"
_PRIVATE = "私有候选不得出现在备份文件中"
_NOTE = "未公开的模型内部说明"


def _manual(repo):
    item = _request(repo)
    item.update(overview=_NOTE, prompt=_NOTE)
    part, = item["fragments"]
    part.update(visual=True, summary=_NOTE, uncertain=_NOTE, candidates=[_PRIVATE, _PUBLIC],
                pending=[_PRIVATE], deferred={_PRIVATE: _NOTE}, facts=[_PUBLIC], approved=[_PUBLIC],
                automatic=[_PUBLIC], literalCount=0)
    reviewed(item)
    part["witnesses"].update(pixels=[_NOTE])
    part["witnesses"]["fact"].append(_PRIVATE)
    part["proofs"][1]["prompt"] = _NOTE
    _publish(repo, item)


def _export(repo, target, single):
    before = repo.sources()
    head = repo.head()
    backup.export_database(repo.path, target, version=head.active if single else None)
    assert repo.head() == head and repo.sources() == before
    data = target.read_bytes()
    assert _PRIVATE.encode() not in data
    assert _NOTE.encode() not in data
    restored = Repository(target)
    localize(restored.path)
    restored.initialize(target.parent / "unused")
    return restored


def _project(repo, path):
    with database.reader(repo.path) as db:
        row = db.execute("SELECT * FROM documents WHERE version=? AND path=?",
                         (database.read_head(db).active, path)).fetchone()
        assert _PRIVATE in row[3]
        stamps = {}
        result = export_projection.document(db, row, stamps)
        assert _PRIVATE not in str(result) and _NOTE not in str(result)
        assert export_projection.document(db, result, {}) == result
        return json.loads(result[3]), stamps


def test_manual_row_replay_preserves_evidence_and_cannot_approve_a_gap(repo):
    _manual(repo)
    expected = repo.sources()[_PATH]["knowledge"]
    data, stamps = _project(repo, _PATH)
    item = data["knowledge"]
    assert stamps == {expected["stamp"]: (_ID, item["stamp"])}
    assert item["stamp"] != expected["stamp"] and item["stamp"] == database.pair_stamp(item)
    assert database.serving_pair(item) == database.serving_pair(expected)
    part, = item["fragments"]
    receipt, = part["proofs"]
    assert part["candidates"] == [None, _PUBLIC] and evidence.valid_inputs(part)
    assert not evidence.valid_inputs({**part, "proofs": [receipt, dict(receipt, index=0)]})
    assert not evidence.valid_inputs({**part, "frameBlocked": False})
    assert not evidence.valid_inputs({**part, "proofs": []})
    for action in ("approve", "reject", "revoke"):
        with pytest.raises(ValueError):
            knowledge_worker.review(item, dict(action=action, kind="fact", fragment=0, fact=0))
    knowledge_worker.review(item, dict(action="revoke", kind="fact", fragment=0, fact=1))
    assert not database.serving_pair(item)["fragments"][0].get("facts")


def test_official_row_replay_retains_only_the_issued_occurrence(site):
    repo, _ = site
    website._copy(repo, _PRIVATE, _PUBLIC, location="图片 总览", summary=_NOTE)
    issued = next(row for row in reviews.listing(repo)["items"] if row["text"] == _PUBLIC)
    website._publish(repo, website._request(repo, "approve", issued["id"]))
    data, stamps = _project(repo, website.KEY)
    assert not stamps
    row, = data["reviewedFacts"]
    assert row["id"] == issued["id"]
    part, = data["understanding"]["fragments"]
    assert part["pending"] == [_PUBLIC] and part["proofs"] == [row["proof"]]
    assert part["frameBlocked"] and row["index"] == row["proof"]["index"] == 1


def test_official_independent_observation_survives_without_a_text_excerpt(site):
    repo, _ = site
    line = "画面中央有蓝色圆形标记"
    website._copy(repo, _PRIVATE, location="图片 总览", observations=[line], observationModel="reader")
    expected, = repo.snapshot().official[website.KEY]["fragments"]
    assert expected["observations"] == [line] and not expected["facts"]
    data, _ = _project(repo, website.KEY)
    part, = data["understanding"]["fragments"]
    proof, = part["proofs"]
    assert proof["kind"] == "observation" and proof["manual"] == "approved"
    assert part["observations"] == [line] and not part["pending"] and part["frameBlocked"]


def test_revoke_sparse_literal_on_an_official_page_with_a_skipped_segment(site, tmp_path):
    repo, _ = site
    website._copy(repo, _PRIVATE, _PUBLIC, location="PDF 第 1 页 第 1 段", literalCount=2)
    issued = next(row for row in reviews.listing(repo)["items"] if row["text"] == _PUBLIC)
    website._publish(repo, website._request(repo, "approve", issued["id"]))
    copy = repo.sources()[website.KEY]["understanding"]
    part, = copy["fragments"]
    sibling = {key: part[key] for key in ("url", "name", "sha256")}
    copy["skipped"] = [dict(sibling, location="PDF 第 1 页 第 2 段", reason="missing", position=1, attempts=3)]
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}, understandings={website.KEY: copy}), parent)
    # A later gap cannot authorize another line or prevent revoking the earlier one.
    pending = next(row for row in reviews.listing(repo)["items"] if row["text"] == _PRIVATE)
    with pytest.raises(ValueError):
        website._publish(repo, website._request(repo, "approve", pending["id"]))
    restored = website._export(repo, tmp_path)
    copy = restored.sources()[website.KEY]["understanding"]
    sparse, = copy["fragments"]
    with pytest.raises(ValueError, match="同帧原文"):
        official_store.isolate([dict(sparse, pending=[_PRIVATE, _PUBLIC])], copy["skipped"])
    official_store.publish(restored, Publisher(restored), restored.head().revision,
                           {website.KEY: copy}, lambda: False)
    assert restored.snapshot().official[website.KEY]["fragments"][0]["frameBlocked"]
    only, = reviews.listing(restored)["items"]
    assert only["id"] == issued["id"] and only["index"] == 1
    website._publish(restored, website._request(restored, "revoke", only["id"]))
    assert _PUBLIC not in restored.snapshot().documents[website.KEY]


async def test_late_attachment_after_export_does_not_replace_an_issued_occurrence(site, tmp_path):
    repo, pages = site
    pages[website.IMAGE] = _picture()
    await asyncio.to_thread(website._run, repo)
    website._copy(repo, _PRIVATE, _PUBLIC, location="图片 总览", name="poster.png")
    issued = next(row for row in reviews.listing(repo)["items"] if row["text"] == _PUBLIC)
    website._publish(repo, website._request(repo, "approve", issued["id"]))
    restored = website._export(repo, tmp_path)
    restored.vision_model = website.MODEL
    previous, = restored.sources()[website.KEY]["reviewedFacts"]
    second = "团体访客须预约"
    item = reviews.next_image(restored, website.MODEL)
    reviews.submit_image(restored, item, website.MODEL, second)
    revision = restored.head().revision
    record = official_store.read(restored, website.KEY, revision, review=True)
    draft = record["supplement"] | {"_supplement": [1]}

    async def answer(operation):
        if operation.purpose == "verify":
            return json.dumps({"blocked": False, "facts": [second]})
        payload = json.loads(operation.keywords["prompt"].splitlines()[-1])
        assert payload["候选"] == {"0": second}
        return response((0, 0))

    await official_understanding._review(restored, record, website.MODEL, answer, draft, lambda: None)
    ready = {k: v for k, v in draft.items() if not k.startswith("_")}
    official_store.publish(restored, Publisher(restored), revision, {website.KEY: ready},
                           lambda: False, proofs={website.KEY: set(draft["_proofs"])})
    original, added = restored.sources()[website.KEY]["reviewedFacts"]
    assert previous["proof"] == original["proof"] and original["index"] == 1 and original["id"] == issued["id"]
    assert added["text"] == second and added["index"] == 2
    assert _PRIVATE not in str(restored.sources())


def test_manual_claim_with_no_proof_cannot_be_reissued(repo):
    _manual(repo)
    with database.reader(repo.path) as db:
        row = list(db.execute("SELECT * FROM documents WHERE version=? AND path=?",
                              (database.read_head(db).active, _PATH)).fetchone())
        source = json.loads(row[3])
        item = source["knowledge"]
        part, = item["fragments"]
        for key in ("proofs", "candidates", "automatic", "witnesses"):
            part.pop(key)
        item["stamp"] = database.pair_stamp(item)
        row[2], row[3] = database.pair_raw(item), json.dumps(source)
        with pytest.raises(ValueError, match="核验证据"):
            export_projection.document(db, row, {})


@pytest.mark.parametrize("first,second", [("waiting", "retained"), ("retained", "waiting")])
def test_projected_stamps_preserve_the_stricter_disposition(repo, tmp_path, first, second):
    _manual(repo)
    restored = _export(repo, tmp_path / "copy.sqlite3", True)
    before = repo.sources()[_PATH]["knowledge"]["stamp"]
    after = restored.sources()[_PATH]["knowledge"]["stamp"]
    sibling, omitted = "a" * 64, "b" * 64
    outcomes = json.dumps({before: first, sibling: second, omitted: "retained"})
    stamps = {sibling: (_ID, after), before: (_ID, after)}
    with closing(sqlite3.connect(restored.path)) as db:
        transfer = knowledge_transfer.transfer
        with pytest.raises(ValueError, match="不匹配"):
            transfer(db, repo.path, repo.head().uuid, outcomes, "{}", stamps={**stamps, sibling: ("other", after)})
        transfer(db, repo.path, repo.head().uuid, outcomes, "{}", stamps=stamps)
        raw, = db.execute("SELECT content FROM maintenance WHERE name=?", (knowledge_transfer.RECORD,)).fetchone()
        assert json.loads(raw) == {after: "waiting"}


@pytest.mark.parametrize("single", [True, False])
def test_manual_projection_keeps_occurrence_and_seals_pixels(repo, tmp_path, single):
    _manual(repo)
    expected = repo.snapshot().knowledge[_ID]
    restored = _export(repo, tmp_path / "copy.sqlite3", single)
    item = restored.sources()[_PATH]["knowledge"]
    part, = item["fragments"]
    proof, = part["proofs"]
    assert proof["stage"] == "verify" and "manual" not in proof
    assert proof["index"] == 1 and evidence.approved(part, item["skipLayout"]) == {1: proof}
    assert item["stamp"] == database.pair_stamp(item)
    assert restored.snapshot().knowledge[_ID] == expected
    assert expected["fragments"][0]["frameBlocked"]
    assert knowledge_store.original(restored, _ID) == knowledge_store.original(repo, _ID)


@pytest.mark.parametrize("single", [True, False])
def test_official_projection_uses_published_rows_and_allows_later_revoke(site, tmp_path, single):
    repo, _ = site
    website._copy(repo, _PRIVATE, _PUBLIC, location="图片 总览", summary=_NOTE)
    issued = next(row for row in reviews.listing(repo)["items"] if row["text"] == _PUBLIC)
    website._publish(repo, website._request(repo, "approve", issued["id"]))
    expected = repo.snapshot()
    restored = _export(repo, tmp_path / "copy.sqlite3", single)
    visible = restored.snapshot()
    assert visible.documents == expected.documents
    assert visible.official == expected.official
    assert visible.official[website.KEY]["fragments"][0]["frameBlocked"]
    only, = reviews.listing(restored)["items"]
    assert only["id"] == issued["id"] and only["index"] == 1 and only["status"] == "approved"
    website._publish(restored, website._request(restored, "revoke", only["id"]))
    assert _PUBLIC not in restored.snapshot().documents[website.KEY]
