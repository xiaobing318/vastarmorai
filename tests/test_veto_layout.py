"""A changed rendering of another slide cannot lift an opinion hold."""

import pytest

from tests.evidence_fixtures import reviewed
from tests.scenario_fixtures_office import _Package, _PNS, _tree
from tests.test_knowledge_reapply import _review
from tests.test_knowledge_store import _DOC, _ID, _KEY, _PATH, _publish, _request, _withdraw, repo
from tests.test_manual_preview_frames import _png
from tests.test_materials_portable import _export
from tests.test_review_manual import _apply, _view
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_frames, knowledge_store, portable
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.knowledge_projection import layout_id
from vastarmorai_service_manager.materials_sync.pipeline.contracts import Position
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.materials_sync.schema import fingerprint


_CLAIM = "散热器为双风扇"


def _slides():
    main = "ppt/presentation.xml"
    deck = _Package(main)
    deck.part(main, "presentationml.presentation.main", f'<p:presentation {_PNS}><p:sldIdLst>'
              '<p:sldId id="256" r:id="s1"/><p:sldId id="257" r:id="s2"/></p:sldIdLst>'
              '<p:sldSz cx="9144000" cy="6858000"/></p:presentation>')
    deck.links(main, ("s1", "slide", "slides/slide1.xml"), ("s2", "slide", "slides/slide2.xml"))
    for i in (1, 2):
        deck.part(f"ppt/slides/slide{i}.xml", "presentationml.slide", f'<p:sld {_PNS}>{_tree("")}</p:sld>')
    return deck.finish()


def _issue(repository, widths, first=(_CLAIM,), *, replacement=None, unverified=False, ambiguous=False):
    data = _slides()
    item = dict(_request(repository, data=data), name="两页.pptx", related={}, hasVisual=True, fragments=[])
    if replacement:
        assert replacement["data"] == data
        item.update(replacement)
    pages = {f"幻灯片 {n} 整页": _png(width) for n, width in enumerate(widths, 1)}
    frames = [dict(location=label, page=i, digest=fingerprint(png)) for i, (label, png) in enumerate(pages.items(), 1)]
    manifest = item["frameSet"] = dict(source=item["digest"], policy="pptx-visible-v1",
                                      tools=dict(qtPdf="6.12", libreoffice="26.2"), frames=frames)
    reader = item["_frames"] = knowledge_frames.Reader(manifest, lambda label, _: pages[label])
    source = item["name"], data
    layout = list(knowledge_files.iter_fragments(*source, outline=True, outline_text=True, manual=True, frames=reader))
    binding = item["skipLayout"] = layout_id(item["digest"], [], layout, reader)
    for i, view in enumerate(knowledge_files.iter_fragments(*source, manual=True, frames=reader)):
        assert view["image"] and view["location"] == frames[i]["location"]
        facts = [_CLAIM] if i else list(first)
        item["fragments"].append(dict(location=view["location"], owner=_ID, visual=True, text="", records=[],
                                      literalCount=0, candidates=facts, approved=facts, facts=facts,
                                      automatic=facts, pending=[], rows=[0] * len(facts), safety="allowed",
                                      channels=dict(image=True, text=False, records=False),
                                      inputDigest=Position("knowledge", binding, i, _ID).fingerprint([view])))
    reviewed(item)
    if ambiguous:
        item["fragments"].append(item["fragments"][0].copy())
    if unverified:
        part = item["fragments"][0]
        part.update(facts=[], approved=[], automatic=[], pending=part["candidates"], proofs=[])
        del part["witnesses"]
    _publish(repository, item)
    return knowledge_store.entry(repository, _ID)


def _incoming(tmp_path, widths, single, *, old=None, first=(_CLAIM,)):
    seed = tmp_path / "seed"
    (seed / _KEY).parent.mkdir(parents=True)
    (seed / _KEY).write_text(_DOC, encoding="utf-8")
    source = Repository(tmp_path / "source/materials.sqlite3")
    source.initialize(seed)
    if old:
        _issue(source, old)
    item = _issue(source, widths, first)
    path = _export(source, tmp_path / "stage", source.head().active if single else None)
    return item, path


@pytest.mark.parametrize("single", [True, False])
def test_second_slide_rendering_change_cannot_restore_first_slide_opinion(repo, tmp_path, single):
    target = _issue(repo, (40, 40))
    first, second = _view(repo)
    assert first["text"] == second["text"] == _CLAIM and first["itemId"] != second["itemId"]
    _apply(repo, {first["itemId"]: "original"})
    assert [r["status"] for r in _view(repo)] == ["rejected", "approved"]
    incoming, path = _incoming(tmp_path, (40, 42), single)
    assert target["digest"] == incoming["digest"] and target["skipLayout"] != incoming["skipLayout"]
    assert target["frameSet"]["frames"][0] == incoming["frameSet"]["frames"][0]
    before = repo.path.read_bytes()
    portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    assert before == repo.path.read_bytes()
    restored = Repository(path)
    restored.initialize(tmp_path / "unused")
    one, two = restored.snapshot().knowledge[_ID]["fragments"]
    assert _CLAIM not in one["facts"] and two["facts"] == [_CLAIM]


@pytest.mark.parametrize("old", [None, (43, 40)])
def test_a_changed_denied_page_blocks_replacement_even_in_a_rollback_version(repo, tmp_path, old):
    _issue(repo, (40, 40))
    first, _ = _view(repo)
    _apply(repo, {first["itemId"]: "original"})
    _, path = _incoming(tmp_path, (40, 42) if old else (43, 40), False, old=old)
    before, original = repo.path.read_bytes(), path.read_bytes()
    with pytest.raises(ValueError, match="无法对应"):
        portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    assert repo.path.read_bytes() == before and path.read_bytes() == original


def test_rebinding_preserves_the_ordinal_of_duplicate_claims_on_one_page(repo, tmp_path):
    repeated = (_CLAIM, _CLAIM)
    _issue(repo, (40, 40), repeated)
    _apply(repo, {_view(repo)[0]["itemId"]: "original"})
    _, path = _incoming(tmp_path, (40, 42), True, first=repeated)
    portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    restored = Repository(path)
    restored.initialize(tmp_path / "unused")
    one, two = knowledge_store.entry(restored, _ID)["fragments"]
    assert one["candidates"] == [None, _CLAIM] and one["facts"] == [_CLAIM]
    assert list(one["opinionVetoes"]["fact"]) == ["0"] and two["facts"] == [_CLAIM]


def test_another_ordinal_with_matching_text_is_not_a_substitute(repo, tmp_path):
    _issue(repo, (40, 40))
    _apply(repo, {_view(repo)[0]["itemId"]: "original"})
    _, path = _incoming(tmp_path, (40, 42), True, first=("散热器带有金属背板", _CLAIM))
    with pytest.raises(ValueError, match="无法对应"):
        portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)


def test_explicit_withdrawal_remains_stronger_than_an_opinion_hold(repo, tmp_path):
    _issue(repo, (40, 40))
    _publish(repo, _review(repo, "revoke", _CLAIM))
    _, path = _incoming(tmp_path, (40, 42), True)
    portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    restored = Repository(path)
    restored.initialize(tmp_path / "unused")
    item = knowledge_store.entry(restored, _ID)
    one, two = item["fragments"]
    assert item["reviewPositions"][one["location"]] and not one["facts"] and not one.get("opinionVetoes")
    assert two["facts"] == [_CLAIM]


def test_remapped_sparse_denial_survives_a_second_import_and_rollback(repo, tmp_path):
    _issue(repo, (40, 40))
    first, _ = _view(repo)
    _apply(repo, {first["itemId"]: "original"})
    for i, width in enumerate((41, 42)):
        _, path = _incoming(tmp_path / f"step{i}", (40, width), False, old=(40, width + 2))
        portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
        repo = Repository(path)
        repo.initialize(tmp_path / "unused")
        for version in (2, 3):
            one, two = repo.snapshot(version).knowledge[_ID]["fragments"]
            assert _CLAIM not in one["facts"] and two["facts"] == [_CLAIM]
        repo.rollback(2)
        assert _CLAIM not in repo.snapshot().knowledge[_ID]["fragments"][0]["facts"]


def _replacement(repo, *, explicit=False):
    original = _issue(repo, (40, 40))
    if explicit:
        _publish(repo, _review(repo, "revoke", _CLAIM))
    else:
        _apply(repo, {_view(repo)[0]["itemId"]: "original"})
    _withdraw(repo)
    queue = Intake(repo)
    uid = queue.create("owner", original["dataset"], repo.head().revision, mode="append")
    preview = queue.upload(uid, "owner", original["name"], _slides())
    assert preview["restricted"] and preview["change"] == "replace"
    queue.commit(uid, "owner")
    job = queue.next_job()
    assert job["replacement"]
    upload = queue.load(job, 0)
    assert upload["restrictionGuard"] and upload["expected"] == original["digest"]
    knowledge_store.rebase(repo, upload, replacement=True)
    return original, upload


@pytest.mark.parametrize("explicit", [True, False])
def test_local_confirmed_replacement_cannot_restore_denied_first_slide(repo, tmp_path, monkeypatch, explicit):
    original, upload = _replacement(repo, explicit=explicit)
    activate = repo.activate
    monkeypatch.setattr(repo, "activate", lambda *a, **kw: activate(*a, **{**kw, "max_versions": 1}))
    replacement = _issue(repo, (40, 42), replacement=upload)
    assert replacement["skipLayout"] != original["skipLayout"] and repo.head().previous is None
    one, two = repo.snapshot().knowledge[_ID]["fragments"]
    assert _CLAIM not in one["facts"] and two["facts"] == [_CLAIM]
    path = _export(repo, tmp_path / "next", repo.head().active)
    portable.prepare_import(path, None, sha256=portable.inspect_file(path).sha256)
    restored = Repository(path)
    restored.initialize(tmp_path / "unused")
    _issue(restored, (40, 43))
    one, two = restored.snapshot().knowledge[_ID]["fragments"]
    assert _CLAIM not in one["facts"] and two["facts"] == [_CLAIM]


@pytest.mark.parametrize("ambiguous", [False, True])
def test_unknown_or_ambiguous_replacement_preserves_withdrawal(repo, ambiguous):
    _, upload = _replacement(repo)
    head = repo.head()
    with pytest.raises(ValueError, match="无法对应"):
        _issue(repo, (40, 42) if ambiguous else (41, 40), replacement=upload, ambiguous=ambiguous)
    assert repo.head() == head and knowledge_store.entry(repo, _ID)["restriction"]


def test_refusal_updates_sibling_layouts_and_blocks_direct_stage(repo):
    _issue(repo, (40, 42))
    source = repo.sources()[_PATH]
    earlier = repo.head().active
    _issue(repo, (40, 40))
    _apply(repo, {_view(repo)[0]["itemId"]: "original"})
    one, two = repo.snapshot(earlier).knowledge[_ID]["fragments"]
    assert _CLAIM not in one["facts"] and two["facts"] == [_CLAIM]
    with pytest.raises(ValueError, match="已撤销或拒绝"):
        repo.stage(repo.head().active, {_PATH: database.pair_raw(source["knowledge"])}, sources={_PATH: source})
    assert repo.head().pending is None


def test_proposal_without_witness_cannot_reappear_as_approved_in_another_layout(repo):
    _issue(repo, (40, 40), unverified=True)
    row = _view(repo)[0]
    assert row["status"] == "blocked" and "original" in row["choices"] and "accept" not in row["choices"]
    _apply(repo, {row["itemId"]: "original"})
    _issue(repo, (40, 42))
    one, two = repo.snapshot().knowledge[_ID]["fragments"]
    assert _CLAIM not in one["facts"] and two["facts"] == [_CLAIM]
