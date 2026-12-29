"""Attack only synthetic portable copies. A fresh version digest is not a release decision."""

from contextlib import closing, contextmanager
import json
import sqlite3
from types import SimpleNamespace

import pytest

from tests import test_export_projection as sample, test_materials_reviews as website
from tests.test_knowledge_store import _ID, _PATH, _publish, _request, repo
from tests.test_materials_reviews import site
from vastarmorai_mcp_materials import database, evidence_projection as evidence, manual_frames, official_copies
from vastarmorai_service_manager.materials_sync import (
    backup, export_check, export_projection, knowledge_retained, knowledge_transfer, repository, reviews,
)
from vastarmorai_service_manager.materials_sync.schema import encode


@contextmanager
def _portable(store, tmp_path, *, single=False):
    path = tmp_path / "portable.sqlite3"
    backup.export_database(store.path, path, version=store.head().active if single else None)
    with closing(sqlite3.connect(path)) as db:
        db.execute("BEGIN")
        before = db.total_changes
        export_check.validate(db)
        assert db.total_changes == before
        yield db
        db.rollback()


def _modify(db, version, path, mutate):
    raw, encoded = db.execute("SELECT raw,source FROM documents WHERE version=? AND path=?",
                              (version, path)).fetchone()
    source = json.loads(encoded)
    mutate(source)
    if item := source.get("knowledge"):
        item["stamp"] = database.pair_stamp(item)
        raw = database.pair_raw(item)
    db.execute("UPDATE documents SET raw=?,source=? WHERE version=? AND path=?", (raw, encode(source), version, path))
    repository._seal(db, version)
    repository._check_version(db, version)


@pytest.mark.parametrize("single", [True, False])
def test_private_sparse_slot_and_extra_witness_are_checked_in_each_edition(repo, tmp_path, single):
    sample._manual(repo)
    target = repo.head().active
    if not single:
        _publish(repo, _request(repo, data=b"later"))
    with _portable(repo, tmp_path, single=single) as db:
        def edit(source):
            part, = source["knowledge"]["fragments"]
            assert part["frameBlocked"] and part["candidates"][0] is None
            part["candidates"][0] = sample._PRIVATE
            part["witnesses"]["fact"].append(sample._NOTE)
        _modify(db, target, _PATH, edit)
        with pytest.raises(ValueError):
            export_check.validate(db)


@pytest.mark.parametrize("change", [
    lambda item, part: item.update(overview=sample._PRIVATE),
    lambda item, part: item.update(guidance=sample._NOTE),
    lambda item, part: item.update(textOnly={"other-location": 1}),
    lambda item, part: item.update(state=sample._NOTE),
    lambda item, part: part.update(summary=sample._PRIVATE),
    lambda item, part: part.update(imageAttempts=sample._NOTE),
    lambda item, part: part.update(url=sample._NOTE),
    lambda item, part: part.update(pending=[sample._PRIVATE]),
    lambda item, part: part.update(records=[{"prompt": sample._NOTE}]),
    lambda item, part: part["proofs"][0].update(prompt=sample._NOTE),
    lambda item, part: part["proofs"][0].update(blindInput=sample._NOTE),
    lambda item, part: part["proofs"][0].update(effort=sample._NOTE),
])
def test_private_manual_fields_cannot_be_resealed(repo, tmp_path, change):
    sample._manual(repo)
    with _portable(repo, tmp_path) as db:
        def edit(source):
            item = source["knowledge"]
            change(item, item["fragments"][0])
        _modify(db, repo.head().active, _PATH, edit)
        with pytest.raises(ValueError):
            export_check.validate(db)


@pytest.mark.parametrize("change", [
    lambda data: data.update(draft={}),
    lambda data: data.update(warning=[sample._PRIVATE]),
    lambda data: data.update(relatedUrls=[[sample._NOTE]]),
    lambda data: data.update(facts=sample._PRIVATE),
    lambda data: data["facts"].update(prompt=sample._NOTE),
    lambda data: data["facts"].update(groups={website.BRAND: [sample._PRIVATE]}),
    lambda data: data["reviewedFacts"][0].update(status="pending"),
    lambda data: data["reviewedFacts"][0].update(automatic=True),
    lambda data: data["reviewedFacts"][0]["proof"].update(private=sample._NOTE),
    lambda data: data["reviewedFacts"][0]["proof"].update(row=False),
    lambda data: data["understanding"]["fragments"][0].update(deferred={sample._PRIVATE: sample._NOTE}),
    lambda data: data["understanding"]["fragments"][0]["pending"].append(sample._PRIVATE),
    lambda data: data["understanding"].update(skipOrigin=sample._NOTE),
])
def test_official_review_data_replayed_against_only_the_published_occurrence(site, tmp_path, change):
    store, _ = site
    website._copy(store, sample._PRIVATE, sample._PUBLIC, location="图片 总览")
    row = next(r for r in reviews.listing(store)["items"] if r["text"] == sample._PUBLIC)
    website._publish(store, website._request(store, "approve", row["id"]))
    with _portable(store, tmp_path) as db:
        _modify(db, store.head().active, website.KEY, change)
        with pytest.raises(ValueError):
            export_check.validate(db)


def test_transfer_dispositions_bind_to_actual_exported_editions_only(repo, tmp_path):
    sample._manual(repo)
    with _portable(repo, tmp_path) as db:
        raw, = db.execute("SELECT source FROM documents WHERE section='Knowledge'").fetchone()
        item = json.loads(raw)["knowledge"]
        original, frame = knowledge_retained._original(item), "f" * 64
        for name, valid, invalid in (
            (knowledge_transfer.RECORD, {item["stamp"]: "waiting"}, {"0" * 64: "waiting"}),
            (knowledge_transfer.RECORD, {item["stamp"]: "retained"}, {item["stamp"]: "approved"}),
            (knowledge_retained.RECORD, {original: {frame: "unknown"}}, {"0" * 64: {frame: "blocked"}}),
            (knowledge_retained.RECORD, {original: {frame: "blocked"}}, {original: {frame: "allowed"}}),
            (knowledge_transfer.REVIEWS, None, {"0" * 64: [_ID, item["stamp"], 3]}),
        ):
            if valid:
                db.execute("INSERT INTO maintenance VALUES(?,?)", (name, encode(valid)))
                export_check.validate(db)
            db.execute("INSERT OR REPLACE INTO maintenance VALUES(?,?)", (name, encode(invalid)))
            with pytest.raises(ValueError):
                export_check.validate(db)
            db.execute("DELETE FROM maintenance WHERE name=?", (name,))


def test_duplicate_source_key_and_hidden_publication_section_are_rejected(repo, tmp_path):
    with _portable(repo, tmp_path) as db:
        version, path, source = db.execute("SELECT version,path,source FROM documents").fetchone()
        db.execute("UPDATE documents SET source=?", ('{"facts":{"prompt":"secret"},"facts":{}}',))
        repository._seal(db, version)
        with pytest.raises(ValueError):
            export_check.validate(db)
        db.execute("UPDATE documents SET source=?,raw=raw||? WHERE path=?",
                   (source, "\n\n## 官网原件核验摘录\n\n" + sample._PRIVATE, path))
        repository._seal(db, version)
        with pytest.raises(ValueError):
            export_check.validate(db)


def test_private_frame_set_survives_projection_only_as_seal_in_serving_view(repo):
    sample._manual(repo)
    item = repo.sources()[_PATH]["knowledge"]
    item["name"] = "pages.pdf"
    item["fragments"][0]["location"] = "PDF 第 1 页"
    item.pop("skipLayout")
    sample.reviewed(item)
    item["frameSet"] = dict(source=item["digest"], policy="pdf-page-v1", tools={"qtPdf": "6.8.3"},
                            frames=[dict(location="PDF 第 1 页", page=1, digest="7" * 64)])
    item["stamp"] = database.pair_stamp(item)
    stamps = {}
    _, result, _ = export_projection._manual(_PATH, item, stamps)
    projected = result["knowledge"]
    assert projected["frameSet"] == item["frameSet"]
    assert stamps[item["stamp"]] == (_ID, database.pair_stamp(projected))
    public = database.serving_pair(projected)
    assert "frameSet" not in public and public["frameSeal"] == manual_frames.seal(item)
    item["frameSet"]["frames"][0]["prompt"] = sample._NOTE
    with pytest.raises(ValueError):
        export_projection._manual(_PATH, item, {})
    del item["frameSet"]
    with pytest.raises(ValueError):
        export_projection._manual(_PATH, item, {})


def test_transition_cannot_carry_a_decision_to_a_different_render():
    head = SimpleNamespace(active=1, revision="same", epoch=2)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE documents(version,path,section,source)")
        for version in (1, 2):
            frame = dict(location="PDF 第 1 页", page=1, digest=str(version) * 64)
            frames = dict(source="0" * 64, policy="pdf-page-v1", tools={"qtPdf": "6.8.3"}, frames=[frame])
            item = dict(id=_ID, dataset="册", name="pages.pdf", digest=frames["source"], relatedDigests=[],
                        frameSet=frames, stamp=str(version) * 64)
            db.execute("INSERT INTO documents VALUES(?,?,'Knowledge',?)",
                       (version, _PATH, encode({"knowledge": item})))
        review = knowledge_transfer.Review("sample", head.revision, {_PATH: item["stamp"]})
        with pytest.raises(ValueError, match="原件或附件已变化"):
            knowledge_transfer.reviewed(db, head, version, review)


def test_workbook_projection_does_not_copy_a_private_neighbouring_cell():
    from tests.test_knowledge_product_sheets import _book
    from vastarmorai_service_manager.materials_sync import xlsx

    cells = [cell for group in xlsx.local_fields(_book())["参数1"].values() for cell in group]
    selected = cells[2]["text"]
    part = dict(location="工作表 参数1", safety="allowed", worksheet=cells, candidates=[c["text"] for c in cells],
                rows=[c["row"] for c in cells], facts=[selected], approved=[selected])
    item = sample.reviewed(dict(fragments=[part], skipLayout="1" * 64))
    view = evidence.project(part, item["skipLayout"], official=False, denied=False)
    result = export_projection._fragment(part, view, item["skipLayout"])
    assert result["worksheet"] == [None, None, part["worksheet"][2]]
    export_check._fragment(result, item["skipLayout"])
    result["worksheet"][2]["value"] = sample._PRIVATE
    with pytest.raises(ValueError):
        export_check._fragment(result, item["skipLayout"])


def _refuse(part, original, kind, index):
    proof = evidence.manual(part, original, kind, index, "rejected")
    proof.pop("manual")
    proof.update(opinionOnly=True, withheld=True)
    part["proofs"].append(proof)
    return proof


@pytest.mark.parametrize("kind,index", [("fact", 0), ("fact", 1), ("observation", 0)])
def test_opinion_denial_is_not_pixel_authority_or_a_publishable_candidate(kind, index):
    original = "9" * 64
    part = dict(visual=True, location="图片 总览", safety="allowed", text="", candidates=[sample._PUBLIC],
                pending=[], literalCount=0, proofs=[], facts=[sample._PUBLIC], approved=[sample._PUBLIC])
    accepted = 0
    if kind == "fact":
        part["candidates"].insert(index, sample._PRIVATE)
        part["pending"].append(sample._PRIVATE)
        accepted = 1 - index
    else:
        part["observationCandidates"] = [sample._PRIVATE]
    part["proofs"].append(evidence.manual(part, original, "fact", accepted, "approved"))
    proof = _refuse(part, original, kind, index)
    assert evidence.opinion_only(proof) and not evidence.supported(proof)
    with pytest.raises(ValueError):
        evidence.manual(part, original, kind, index, "approved")
    view = evidence.project(part, original, official=False, denied=False)
    assert view["facts"] == [sample._PUBLIC] and not view.get("frameBlocked")
    assert not evidence.project(part, original, official=False, denied=True).get("facts")
    released = export_projection._fragment(part, view, original)
    assert released["opinionVetoes"] == {kind: {str(index): evidence.digest(sample._PRIVATE)}}
    assert sample._PRIVATE not in encode(released)
    assert evidence.valid_inputs(released) and evidence.values(released, kind)[index] is None
    assert evidence.project(released, original, official=False, denied=False) == view
    assert export_projection._fragment(released, view, original) == released
    with pytest.raises(ValueError):
        evidence.manual(released, original, kind, index, "approved")
    released["opinionVetoes"][kind][str(index)] = "not-a-digest"
    assert not evidence.valid_inputs(released)
    del released["opinionVetoes"]
    assert not evidence.valid_inputs(released)


def test_literal_and_explicit_withdrawals_still_block_pixels():
    original = "9" * 64
    part = dict(visual=True, location="图片 总览", safety="allowed", text="", candidates=[sample._PUBLIC],
                pending=[], literalCount=1, rows=[1], proofs=[])
    proof = _refuse(part, original, "fact", 0)
    assert not evidence.decisions(part, original)
    assert evidence.project(part, original, official=False, denied=False)["frameBlocked"]
    part.update(literalCount=0, rows=[0])
    proof["manual"] = "approved"
    assert not evidence.supported(proof) and not evidence.decisions(part, original)
    part["proofs"] = [evidence.manual(part, original, "fact", 0, "rejected")]
    assert evidence.project(part, original, official=False, denied=False)["frameBlocked"]


def test_official_publication_keeps_the_refusal_separate_from_an_independent_approval(site):
    store, _ = site
    website._copy(store, sample._PRIVATE, sample._PUBLIC, location="图片 总览")
    row = next(r for r in reviews.listing(store)["items"] if r["text"] == sample._PUBLIC)
    website._publish(store, website._request(store, "approve", row["id"]))
    source = store.sources()[website.KEY]
    raw = store.snapshot().documents[website.KEY]
    copy = source["understanding"]
    part, = copy["fragments"]
    part["proofs"] = [p for p in part["proofs"] if p["index"] != 0]
    part.pop("deferred", None)
    _refuse(part, copy["binding"], "fact", 0)
    with database.reader(store.path) as db:
        head = database.read_head(db)
        links = database.link_digests(db, head.active, website.KEY)
        _, visible = official_copies.publication(website.KEY, raw, source.copy(), links)
        assert not visible["fragments"][0].get("frameBlocked")
        restored, issued = export_projection._official(db, head.active, website.KEY, raw, source, "")
        assert sample._PRIVATE not in encode(issued)
        _, replay = official_copies.publication(website.KEY, restored, issued.copy(), links)
        assert replay == visible


def test_bundled_seed_has_no_unclassified_private_fields(tmp_path):
    from tests.test_materials_repository import SEED

    store = repository.Repository(tmp_path / "user" / "materials.sqlite3")
    store.initialize(SEED)
    with _portable(store, tmp_path) as db:
        assert db.execute("SELECT count(*) FROM documents").fetchone()[0] > 0
