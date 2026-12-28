"""Keep physical website attachment holds through publication, replacement and rollback."""

from concurrent.futures import CancelledError
from hashlib import sha256

import pytest

from tests.evidence_fixtures import reviewed
from tests.knowledge_samples import workbook
from tests.test_import_materials import profile
from tests.test_knowledge_files import _pdf, _picture
from tests.test_materials_reviews import BRAND, ORIGIN, _body, _export, _prepare
from tests.test_materials_veto import _merge
from tests.test_official_understanding import Publisher
from tests.test_product_images import package
from tests.test_review_official import IMAGE, KEY, _copy, _guide, _site, repo
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import (
    adapters, backup, official_store, publisher, repository, review_official, reviews, reviews_cache, veto, veto_merge,
)
from vastarmorai_service_manager.materials_sync.import_materials import import_materials, inspect_import
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments
from vastarmorai_service_manager.materials_sync.pipeline import analysis
from vastarmorai_service_manager.materials_sync.repository import Repository


@pytest.mark.parametrize("decision", ["automatic", "blocked", "unknown"])
def test_website_safety_survives_replacement_and_rereading_the_unprocessed_edition(profile, tmp_path, decision):
    config, repo, _, seed = profile
    repo.initialize(seed)
    _site(repo)
    first = repo.head().previous
    assert "understanding" not in repo.sources(first)[KEY]
    if decision == "automatic":
        _copy(repo, name="poster.png", location="图片 总览", safety="blocked")
    else:
        row, = review_official.rows(repo)
        key = row["itemId"]
        _, plan = _guide(repo, {key: "guide"})
        review_official.unsafe(repo, plan, key, decision)
    export = tmp_path / "website.sqlite3"
    backup.export_database(repo.path, export)
    before = repo.head()
    result = import_materials(inspect_import(config, export), replace=True)
    assert result.uuid != before.uuid and result.backup
    repo.initialize(seed)
    assert repo.head().active == before.active
    repo.rollback(first)
    repo.initialize(seed)
    assert KEY not in repo.snapshot().restrictions and "understanding" not in repo.sources()[KEY]
    with pytest.raises(ValueError, match="撤销或拒绝"):
        _copy(repo, "不同说法的同图读数", name="poster.png", location="图片 总览", processor="other")
    assert repo.head().pending is None


def test_pending_only_archive_carries_the_member_hold_but_not_a_sibling_hold(profile, tmp_path):
    config, repo, _, seed = profile
    repo.initialize(seed)
    url = IMAGE.replace(".png", ".zip")
    image = _picture()
    data = package(("a/left.png", image), ("b/left.png", image))
    _site(repo, name="a/left.png", url=url, data=data)
    first = repo.head().previous
    _copy(repo, name="a/left.png", url=url, location="图片 总览", safety="blocked")
    export = tmp_path / "pending.sqlite3"
    backup.export_database(repo.path, export, version=first)
    import_materials(inspect_import(config, export), replace=True)
    repo.initialize(seed)
    with pytest.raises(ValueError, match="撤销或拒绝"):
        _copy(repo, name="a/left.png", url=url, location="图片 总览")
    _copy(repo, name="b/left.png", url=url, location="图片 总览")
    assert repo.sources()[KEY]["understanding"]["fragments"][0]["name"] == "b/left.png"


@pytest.mark.parametrize("fault", ["page", "filename", "member", "bytes", "other-copy"])
def test_unverifiable_hold_keeps_the_original_database(profile, tmp_path, monkeypatch, fault):
    config, repo, _, seed = profile
    repo.initialize(seed)
    archive = fault in ("member", "other-copy")
    url = IMAGE.replace(".png", ".zip") if archive else IMAGE
    data = package(("a.png", _picture()), ("b.png", _picture())) if archive else _picture()
    _site(repo, url=url, data=data, name="b.png" if archive else "poster.png")
    first = repo.head().previous
    name = {"member": "missing.png", "filename": "other.png", "other-copy": "a.png"}.get(fault, "poster.png")
    label = "PDF 第 3 页" if fault == "page" else "图片 总览"
    if fault not in ("bytes", "other-copy"):
        before = repo.head()
        with pytest.raises(ValueError, match="无法对应"):
            _copy(repo, name=name, location=label, safety="blocked", url=url)
        assert repo.head() == before
    # Recreate a destination published before the independent website ledger.
    with monkeypatch.context() as old:
        old.setattr(veto, "website_safety", lambda *a, **kw: None)
        _copy(repo, name=name, location=label, safety="blocked", url=url)
    source = repo
    if fault == "bytes":
        source = Repository(tmp_path / "other-source" / "materials.sqlite3")
        source.initialize(seed)
        _site(source, data=_picture(width=121))
        first = source.head().previous
    export = tmp_path / "pending.sqlite3"
    backup.export_database(source.path, export, version=None if fault == "other-copy" else first)
    before = repo.path.read_bytes()
    with pytest.raises(ValueError, match="无法对应"):
        import_materials(inspect_import(config, export), replace=True)
    assert repo.path.read_bytes() == before


_CLAIM = "图中名称为青岚系列"


def _read(repo, model, verdict="allowed", *, path=KEY, url=IMAGE, name="poster.png",
          location="图片 总览", coordinator=None):
    revision = repo.head().revision
    record = official_store.read(repo, path, revision, review=True)
    facts = [_CLAIM] if verdict == "allowed" else []
    part = dict(name=name, url=url, sha256=record["links"][url], location=location,
                text="", visual=True, uncertain="", safety=verdict, summary="", literalCount=0,
                facts=facts, automatic=facts, pending=facts, candidates=facts)
    copy = dict(processor=model, state="ready", overview="", binding=record["binding"], fragments=[part])
    reviewed(copy, official=True)
    part.pop("facts")
    verified = {row["id"] for _, _, row, *_ in reviews.proposals(record, copy)}
    official_store.publish(repo, coordinator or Publisher(repo), revision, {path: copy},
                           lambda: False, proofs={path: verified})


def _attachment(repo, data):
    record = adapters.Record(KEY, BRAND, "品牌愿景", "brand_vision", "# 品牌愿景\n\n实际工作环境记录。",
                             "official:brand_vision", ".brand", facts={"description_images": [IMAGE]},
                             asset_urls=(IMAGE,))
    _prepare(repo, [record], data)


@pytest.mark.parametrize("path", [
    "control", "model", "prune", "pending", "previous", "pending-pruned", "single", "reattached",
])
def test_automatic_website_safety_follows_the_exact_image_without_human_review(repo, tmp_path, path):
    _site(repo)
    before = repo.head()
    if path == "control":
        _read(repo, "reader-A")
        assert _CLAIM in _body(repo)
        return
    _read(repo, "reader-A", "blocked")
    assert repo.sources()[KEY]["understanding"]["fragments"][0]["safety"] == "blocked"
    assert _CLAIM not in _body(repo)
    if path in ("pending", "pending-pruned", "previous"):
        repo.rollback(before.active if path == "previous" else before.previous)
    elif path == "single":
        repo = _export(repo, tmp_path, before.previous)
    elif path == "reattached":
        _attachment(repo, _picture(width=121))
        _read(repo, "reader-B")
        assert _CLAIM in _body(repo)
        _attachment(repo, _picture())
    if path in ("prune", "pending-pruned"):
        parent = repo.head().active
        repo.activate(repo.stage(parent, {}), parent, max_versions=1)
        assert len(repo.confirmed_versions()) == 1
    _read(repo, "reader-B")
    assert _CLAIM not in _body(repo)
    assert repo.sources()[KEY]["understanding"]["fragments"][0]["safety"] == "blocked"
    _read(repo, "reader-A")
    assert _CLAIM not in _body(repo)


@pytest.mark.parametrize("verdict", ["unknown", "blocked"])
def test_repeat_safety_decision_reseals_history_once_and_keeps_the_epoch_in_step(repo, monkeypatch, verdict):
    _site(repo)
    _read(repo, "reader-A")
    approved = repo.head()
    assert _CLAIM in _body(repo)
    calls = []
    seal = repository._seal

    def observe(db, version):
        calls.append(version)
        seal(db, version)

    monkeypatch.setattr(repository, "_seal", observe)
    _read(repo, "reader-B", verdict)
    assert repo.head().epoch == approved.epoch + 1 and calls.count(approved.active) == 1
    previous = repo.snapshot(approved.active)
    assert KEY not in previous.restrictions
    assert _CLAIM not in previous.documents[KEY] and "实际工作环境记录" in previous.documents[KEY]
    assert _CLAIM not in _body(repo)
    assert repo.sources()[KEY]["understanding"]["fragments"][0]["safety"] == verdict
    saved = repo.maintenance(veto.RECORD)
    assert len(saved) == 2
    calls.clear()
    _read(repo, "reader-C", verdict)
    assert repo.head().epoch == approved.epoch + 2 and set(calls) == {repo.head().active}
    assert repo.maintenance(veto.RECORD) == saved
    assert repo.sources()[KEY]["understanding"]["fragments"][0]["safety"] == verdict
    repo.rollback(approved.active)
    assert _CLAIM not in _body(repo)
    assert repo.sources()[KEY]["understanding"]["fragments"][0]["safety"] == verdict


@pytest.mark.parametrize("later", ["allowed", "unknown", "blocked"])
def test_website_unknown_is_neither_forgotten_nor_strengthened_without_evidence(repo, tmp_path, later):
    _site(repo)
    _read(repo, "reader-A", "unknown")
    original = repo.head().active
    _read(repo, "reader-B", later)
    expected = "blocked" if later == "blocked" else "unknown"
    for version in (original, repo.head().active):
        assert repo.sources(version)[KEY]["understanding"]["fragments"][0]["safety"] == expected
    # Importing an exact copy should not disable its separately verified website body.
    incoming = _export(repo, tmp_path)
    _merge(repo, incoming)
    for version in (original, incoming.head().active):
        assert incoming.sources(version)[KEY]["understanding"]["fragments"][0]["safety"] == expected
        assert KEY not in incoming.snapshot(version).restrictions
    incoming.rollback(original)
    assert _CLAIM not in _body(incoming) and "实际工作环境记录" in _body(incoming)


@pytest.mark.parametrize("member", ["missing", "first", "second"])
def test_denial_only_applies_to_the_exact_pdf_page_and_suppresses_unlocatable_claims(repo, member):
    url = IMAGE.replace(".png", ".pdf")
    common = dict(url=url, name="poster.pdf")
    _site(repo, **common, data=_pdf(), location="PDF 第 1 页")
    _read(repo, "reader-A", "blocked", **common, location="PDF 第 1 页")
    if member == "missing":
        before = repo.head()
        for location in ("PDF 第 3 页", "无法定位"):
            with pytest.raises(ValueError, match="无法对应"):
                _read(repo, "reader-B", **common, location=location)
            assert repo.head() == before
    else:
        page = 1 if member == "first" else 2
        _read(repo, "reader-B", **common, location=f"PDF 第 {page} 页")
        assert (_CLAIM in _body(repo)) == (page == 2)


@pytest.mark.parametrize("first,second", [("unknown", "blocked"), ("blocked", "unknown")])
def test_website_distinguishes_strength_per_page_even_when_an_alias_denies_the_whole_pdf(repo, first, second):
    common = dict(url=IMAGE.replace(".png", ".pdf"), name="poster.pdf")
    _site(repo, **common, data=_pdf(), location="PDF 第 1 页")
    for page, decision in enumerate((first, second), 1):
        _read(repo, f"reader-{page}", decision, **common, location=f"PDF 第 {page} 页")
    for page, expected in enumerate((first, second), 1):
        _read(repo, f"reader-retry-{page}", **common, location=f"PDF 第 {page} 页")
        assert repo.sources()[KEY]["understanding"]["fragments"][0]["safety"] == expected
        assert _CLAIM not in _body(repo)


@pytest.mark.parametrize("same", [False, True])
def test_another_directory_follows_only_the_same_physical_image(repo, monkeypatch, same):
    _site(repo)
    other = "AboutVASTARMOR/Other/index.md"
    url = IMAGE.replace("poster.png", "other/poster.png")
    record = adapters.Record(other, BRAND + "other/", "另一页", "brand_vision", "# 另一页\n\n独立原文。",
                             "official:other", ".brand", facts={"description_images": [url]}, asset_urls=(url,))
    _prepare(repo, [record], _picture(width=30 if same else 127))
    _read(repo, "reader-A", path=other, url=url)
    approved = repo.head().active
    assert _CLAIM in _body(repo, other)
    rounds = []

    def command(payload):
        if not payload:
            return object()
        if "task" in payload:
            repo.activate(payload["head"].pending, approved)

    def inspect(targets, staged, cancelled, *, final):
        rounds.append(final)
        assert staged.active == approved and _CLAIM in _body(repo, other)
        candidate = repo.snapshot(staged.pending)
        assert (_CLAIM in candidate.documents[other]) == (not same)
        assert "独立原文" in candidate.documents[other] and other not in candidate.restrictions
        assert not repo.maintenance(veto.RECORD)

    driver = publisher.Publisher(repo, command)
    monkeypatch.setattr(driver, "_wait", inspect)
    _read(repo, "reader-B", "unknown", coordinator=driver)
    assert rounds == [False, True]
    assert (_CLAIM in _body(repo, other)) == (not same)
    previous = repo.snapshot(approved)
    assert other not in previous.restrictions and "独立原文" in _body(repo, other)
    assert (_CLAIM in previous.documents[other]) == (not same)
    assert "实际工作环境记录" in _body(repo)


@pytest.mark.parametrize("failure", ["first", "second", "activation"])
def test_aborted_publication_leaves_previous_decisions_and_history_untouched(repo, monkeypatch, failure):
    _site(repo)
    _read(repo, "reader-A")
    head = repo.head()
    original = {version: repo.sources(version) for version in repo.confirmed_versions()}
    rounds = []

    def command(payload):
        if not payload:
            return object()
        if "task" in payload:
            # This fails after updating the ledger, retention and safety seals.
            repo.activate(payload["head"].pending, head.active, task="unregistered")

    def inspect(targets, staged, cancelled, *, final):
        rounds.append("second" if final else "first")
        assert staged.active == head.active and _CLAIM in _body(repo)
        assert repo.sources(staged.pending)[KEY]["understanding"]["fragments"][0]["safety"] == "blocked"
        assert not repo.maintenance(veto.RECORD)
        if failure == rounds[-1]:
            raise CancelledError

    driver = publisher.Publisher(repo, command)
    monkeypatch.setattr(driver, "_wait", inspect)
    if failure == "activation":
        with pytest.raises(RuntimeError, match="任务不存在"):
            _read(repo, "reader-B", "blocked", coordinator=driver)
    else:
        with pytest.raises(CancelledError):
            _read(repo, "reader-B", "blocked", coordinator=driver)
    assert rounds == (["first"] if failure == "first" else ["first", "second"])
    repo.initialize(repo.path.parent / "unused")
    assert repo.head().revision == head.revision and not repo.head().pending
    assert _CLAIM in _body(repo) and not repo.maintenance(veto.RECORD)
    assert {version: repo.sources(version) for version in repo.confirmed_versions()} == original


_PROSE = "独立的官网原文。"
_TEXT_CLAIM = "AH-01 采用涡轮散热"
_INPUT = "型号 AH-01，散热方式为涡轮散热。"


def _text_attachment(repo, kind, *, data=None, product=False):
    name = "card." + kind
    url = IMAGE.replace("poster.png", name)
    if data is None:
        if kind == "xlsx":
            data = workbook(("散热方案", [["型号", "散热方式"], ["AH-01", "涡轮散热"]]))
        elif kind == "csv":
            data = "型号,散热方式\nAH-01,涡轮散热\n".encode()
        else:
            data = _INPUT.encode()
    facts = {"downloads": [["产品参数", url]]}
    if product:
        record = adapters.Record("Products/AH-01.md", ORIGIN + "/Alloy/01.html", "产品", "product_detail",
                                 "# 产品\n\n- 产品编号：AH-01", "product_detail:01", ".product",
                                 facts=dict(facts, skus=["AH-01"]), asset_urls=(url,))
    else:
        record = adapters.Record(KEY, BRAND, "品牌愿景", "brand_vision", "# 品牌愿景\n\n" + _PROSE,
                                 "official:brand_vision", ".brand", facts=facts, asset_urls=(url,))
    _prepare(repo, [record], data)
    return record.path, url, name, data


def test_shared_frame_checks_are_local_to_the_same_candidate_and_still_verify_each_owner(repo, monkeypatch):
    url = IMAGE.replace("poster.png", "poster.pdf")
    data = _pdf()
    digest = sha256(data).hexdigest()
    _site(repo, url=url, data=data, name="poster.pdf", location="PDF 第 1 页")
    other = "AboutVASTARMOR/Other/index.md"
    other_url = url.replace("poster.pdf", "other/poster.pdf")
    record = adapters.Record(other, BRAND + "other/", "另一页", "brand_vision", "# 另一页\n\n独立原文。",
                             "official:other", ".brand", facts={"downloads": [["资料", other_url]]},
                             asset_urls=(other_url,))
    _prepare(repo, [record], data)
    reads = []
    original = reviews_cache.original

    def read(db, key):
        reads.append(key)
        return original(db, key)

    monkeypatch.setattr(reviews_cache, "original", read)
    version = repo.head().active
    verified = set()
    with database.reader(repo.path) as db:
        def check(path, link, page=1, *, cache=verified):
            veto_merge.check_official_frames(db, version, path, {(link, "poster.pdf", digest, f"PDF 第 {page} 页")},
                                             verified=cache)

        check(KEY, url)
        check(other, other_url)
        with pytest.raises(ValueError, match="无法对应"):
            check(other, url)
        assert reads == [digest]
        check(other, other_url, 2)
        with pytest.raises(ValueError, match="无法对应"):
            check(KEY, url, 3)
        assert len(verified) == 2 and reads == [digest] * 3
        check(KEY, url, cache=set())
        assert reads == [digest] * 4


def test_reused_attachment_does_not_skip_validation_of_the_supplied_text(repo):
    path, url, name, data = _text_attachment(repo, "txt")
    fragment = next(iter_fragments(name, data))
    digest = sha256(data).hexdigest()
    position = fragment["location"]
    part = dict(url=url, name=name, sha256=digest, location=position, visual=False, text=fragment["text"])
    verified = set()
    with database.reader(repo.path) as db:
        args = db, repo.head().active, path, {(url, name, digest, position)}
        veto_merge.check_official_frames(*args, [part], verified=verified)
        with pytest.raises(ValueError, match="无法对应"):
            veto_merge.check_official_frames(*args, [dict(part, text="另一条内容")], verified=verified)


def _interpret_text(repo, attachment, verdict="allowed", *, number=0, position=None):
    path, url, name, data = attachment
    revision = repo.head().revision
    record = official_store.read(repo, path, revision, review=True)
    fragment = list(iter_fragments(name, data))[number]
    assert not fragment["image"] and _TEXT_CLAIM not in fragment["text"]
    part = dict(name=name, url=url, sha256=sha256(data).hexdigest(), visual=False, uncertain="",
                safety=verdict, summary="", pending=[_TEXT_CLAIM])
    analysis.propose(part, fragment)
    if position:
        part["location"] = position
    assert part["candidates"].index(_TEXT_CLAIM) >= part["literalCount"]
    model = "reader-B" if verdict == "allowed" else "reader-A"
    copy = dict(processor=model, state="ready", overview="", binding=record["binding"], fragments=[part])
    part.update(facts=[_TEXT_CLAIM], automatic=[_TEXT_CLAIM])
    reviewed(copy, official=True)
    part.pop("facts")
    verified = {row["id"] for _, text, row, *_ in reviews.proposals(record, copy) if text == _TEXT_CLAIM}
    official_store.publish(repo, Publisher(repo), revision, {path: copy}, lambda: False, proofs={path: verified})
    source = repo.sources()[path]
    exposed = any(r["text"] == _TEXT_CLAIM and r["method"] == "understanding" and r.get("automatic")
                  for r in source.get("reviewedFacts", ()))
    assert exposed == (_TEXT_CLAIM in _body(repo, path))
    return exposed


@pytest.mark.parametrize("kind", ["txt", "csv", "xlsx"])
@pytest.mark.parametrize("verdict", ["blocked", "unknown"])
@pytest.mark.parametrize("route", ["rollback", "replace", "empty"])
def test_nonvisual_website_attachment_holds_survive_a_second_reading(profile, tmp_path, kind, verdict, route):
    config, target, _, seed = profile
    repo = Repository(tmp_path / "source" / "materials.sqlite3") if route == "empty" else target
    repo.initialize(seed)
    attachment = _text_attachment(repo, kind)
    original = repo.head().active
    assert not _interpret_text(repo, attachment, verdict)
    assert not _interpret_text(repo, attachment)
    if route == "rollback":
        repo.rollback(original)
    else:
        export = tmp_path / "unprocessed.sqlite3"
        backup.export_database(repo.path, export, version=original)
        plan = inspect_import(config, export)
        assert plan.exists == (route == "replace")
        import_materials(plan, replace=plan.exists)
        repo = target
        repo.initialize(seed)
    assert "understanding" not in repo.sources()[KEY]
    assert not _interpret_text(repo, attachment)
    assert _PROSE in _body(repo)


def test_a_text_hold_does_not_follow_equal_claims_to_other_originals_or_positions(repo):
    data = (_INPUT + "\n" + ("风扇参数说明。\n" * 550) + _INPUT).encode()
    attachment = _text_attachment(repo, "txt", data=data)
    original = repo.head().active
    assert not _interpret_text(repo, attachment, "blocked")
    repo.rollback(original)
    assert _interpret_text(repo, attachment, number=1)
    before = repo.head()
    for invalid in ("正文 第 3 段", "正文 第 2 段"):
        with pytest.raises(ValueError, match="无法对应"):
            _interpret_text(repo, attachment, position=invalid)
        assert repo.head() == before
    changed = _text_attachment(repo, "txt", data=data + "补充材料。".encode())
    assert _interpret_text(repo, changed)
    _text_attachment(repo, "txt", data=data)
    assert not _interpret_text(repo, attachment)
    assert _PROSE in _body(repo)


def test_website_body_and_product_field_rules_do_not_publish_freeform_model_claims(repo):
    attachment = _text_attachment(repo, "xlsx")
    assert _interpret_text(repo, attachment)
    body = official_store.read(repo, KEY, repo.head().revision, review=True)["body"]
    original = (KEY, BRAND, "正文.md", body.encode())
    assert not _interpret_text(repo, original, "unknown")
    assert not _interpret_text(repo, original)
    assert _PROSE in _body(repo) and not repo.maintenance(veto.RECORD)
    product = _text_attachment(repo, "xlsx", product=True)
    assert not _interpret_text(repo, product)
    assert "产品编号：AH-01" in _body(repo, product[0])
