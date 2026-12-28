"""Generate official publications and test only source-bound projections, including private vetoes."""
import time

import pytest

from tests import pixel_permissions
from tests.evidence_fixtures import reviewed
from tests.test_knowledge_files import _pdf, _picture
from tests.test_knowledge_store import _DOC, _KEY, repo
from tests.test_knowledge_vectors import _worker
from tests.test_materials_reviews import (
    BRAND, IMAGE, KEY, MODEL, ORIGIN, _copy, _legacy_publish, _prepare, _publish, _request, _witnesses,
)
from tests.test_materials_xlsx import workbook
from tests.test_product_images import package
from vastarmorai_mcp_materials import knowledge_vectors, official_previews, preview_candidates, retrieval
from vastarmorai_mcp_materials.config import EmbeddingSettings, MaterialSettings
from vastarmorai_mcp_materials.database_index import DatabaseIndex, build_snapshot
from vastarmorai_service_manager.materials_sync import adapters, catalog, preview_refs, preview_store, reviews
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


def _site(repo, claim="北部站点流量测试为 47 L/min", url=IMAGE, name="poster.png", location="图片 总览", data=None):
    repo.vision_model = MODEL
    record = adapters.Record(KEY, BRAND, "品牌愿景", "brand_vision", "# 品牌愿景\n\n实际工作环境记录。",
                             "official:brand_vision", ".brand", facts={"description_images": [url]},
                             asset_urls=(url,))
    _prepare(repo, [record], data or _picture())
    _copy(repo, claim, name=name, url=url, location=location)


def _piece(copy, source, *claims, **fields):
    """Bind a pending assessment to the exact page, crop or archive member."""
    part = dict(source, pending=list(claims), candidates=list(claims), proofs=[], witnesses={}, **fields)
    reviewed({"binding": copy["binding"], "fragments": [part]}, official=True)
    _witnesses(part)
    return part


def _approve(repo):
    rows = [row for row in reviews.listing(repo)["items"] if row["method"] == "understanding"]
    assert rows and all(not row.get("error") and row["proof"]["stage"] == "verify" for row in rows)
    _publish(repo, _request(repo, "approve", *(r["id"] for r in rows)))
    return repo.sources()[KEY]["reviewedFacts"]


def _search(repo, query="北部站点流量测试", category="AboutVASTARMOR", limit=4096):
    index = DatabaseIndex(MaterialSettings(repo.path.parent, 5, 10, limit, limit, database=repo.path))
    with preview_candidates.capture() as items:
        result = index.search(category, query)
    assert index.search(category, query) == result
    return items, result


def test_rejection_invalidates_issued_reference_without_a_new_edition(repo):
    _site(repo)
    assert not _search(repo)[0]
    row, = _approve(repo)
    items, result = _search(repo)
    candidate, = items
    assert row["text"] in result["results"][0]["content"]
    assert candidate["index"] == 0 and candidate["kind"] == "image"
    snapshot = build_snapshot(repo.snapshot())
    assert official_previews.resolve(snapshot, candidate) == {}
    assert official_previews.caption(snapshot, candidate) == row["text"]
    for changed in ({"owner": _KEY}, {"index": -1}, {"index": False}, {"kind": "text"}, {"proof": {}}):
        assert official_previews.resolve(snapshot, {**candidate, **changed}) is None
    for rejected in (row["claim"], row["id"], row["sha256"]):
        assert (KEY, 0) in official_previews.blocked(snapshot, {rejected})
    intake = Intake(repo)
    revision = repo.head().revision

    def register(model):
        return preview_refs.register(intake, "reader", model, revision, items)

    assert not register("model-1")
    refused, = preview_store.targets(intake, revision, "model-1")
    preview_store.save_review(intake, revision, "model-1", refused, 1, "denied")
    assert not register("model-1")
    target, = preview_store.targets(intake, revision, "model-2")
    preview_store.save_review(intake, revision, "model-2", target, 1, "allowed")
    issued, = register("model-2")
    assert set(issued) == {"ref", "kind", "source", "caption", "observation", "statement", "frame"} and issued["source"] == "official"
    renderer = preview_refs.Renderer()

    def read():
        return renderer.read(intake, "reader", "model-2", issued["ref"], "info", 0, 0)

    assert read()["width"] == 30
    # A distinct OCR decision can be rejected without replacing the publication.
    original = reviews.next_image(repo, MODEL)
    reviews.submit_image(repo, original, MODEL, "未核准的另一条记录")
    pending, = [r for r in reviews.listing(repo)["items"] if r["status"] == "pending"]
    _publish(repo, _request(repo, "reject", pending["id"]))
    assert repo.head().revision != revision
    with pytest.raises(catalog.StaleRevision):
        register("model-2")
    revision = repo.head().revision
    assert not register("model-2")
    with pytest.raises(catalog.StaleRevision):
        read()


def test_scoped_truncation_revocation_and_overview(repo):
    _site(repo)
    row, = _approve(repo)
    candidate, = _search(repo)[0]
    for query in ("", "资料目录", "设备散热条件", "实际工作环境记录", "南部站点流量测试"):
        assert not any(i["kind"] == "image" for i in _search(repo, query)[0])
    assert not _search(repo, limit=25)[0]
    text, = _search(repo, "实际工作环境记录")[0]
    assert official_previews.resolve(build_snapshot(repo.snapshot()), text) == {"text": "实际工作环境记录。"}
    _publish(repo, _request(repo, "revoke", row["id"]))
    snapshot = build_snapshot(repo.snapshot())
    assert official_previews.resolve(snapshot, candidate) is None
    assert (KEY, 0) in official_previews.blocked(snapshot, set())
    assert not _search(repo)[0]


def test_table_keeps_headers_units_and_empty_cells_and_cannot_cross_restriction(repo):
    raw = _DOC + "\n| 参数 | 条件 | 取值 |\n| --- | --- | --- |\n| 额定转速 |  | 2100 rpm |\n| 其他工况 | X | 700 rpm |\n"
    parent = repo.head().active
    repo.activate(repo.stage(parent, {_KEY: raw}), parent)
    items, _ = _search(repo, "AH-TEST 额定转速", "Products")
    candidate, = items
    assert candidate["index"] == -1
    assert official_previews.resolve(build_snapshot(repo.snapshot()), candidate) == {
        "columns": ["参数", "条件", "取值"], "rows": [["额定转速", "", "2100 rpm"]],
    }
    assert not _search(repo, "AH-OTHER 额定转速", "Products")[0]
    repo.restrict({_KEY: "已撤下"})
    assert not _search(repo, "AH-TEST 额定转速", "Products")[0]
    assert official_previews.resolve(build_snapshot(repo.snapshot()), candidate) is None


def test_approved_worksheet_projects_only_returned_column_and_condition(repo):
    url = ORIGIN + "/static/upload/test.xlsx"
    facts = {"skus": ["AH-01", "AH-02"], "downloads": [["产品参数", url]]}
    record = adapters.Record("Products/AH-01.md", ORIGIN + "/Alloy/01.html", "产品", "product_detail",
                             "# 产品\n\n- 产品编号：AH-01/AH-02", "product_detail:01", ".product",
                             facts=facts, asset_urls=(url,))
    _prepare(repo, [record], workbook(code="AH-01  长背板\nAH-02  短背板"))
    ready = [row for row in reviews.listing(repo)["items"] if row["scope"] == "AH-02"]
    assert len(ready) == 1 and ready[0]["method"] == "xlsx"
    request = _request(repo, "approve", ready[0]["id"])
    with pytest.raises(ValueError):
        _publish(repo, request)
    _legacy_publish(repo, request)
    candidate, = _search(repo, "AH-02 短背板 散热", "Products")[0]
    assert official_previews.resolve(build_snapshot(repo.snapshot()), candidate) == {
        "columns": ["产品编号", "适用条件", "散热"], "rows": [["AH-02", "短背板", "涡轮散热"]],
    }
    for model in ("AH-02 长背板", "AH-01 短背板"):
        assert not _search(repo, model + " 散热", "Products")[0]


def test_pdf_second_piece_matches_only_its_page_and_respects_sibling_veto(repo, monkeypatch):
    from vastarmorai_service_manager.materials_sync import knowledge_files

    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 3)
    data = _pdf().replace(b"/Kids [3 0 R 4 0 R]", b"/Kids [4 0 R 3 0 R]")
    _site(repo, url=IMAGE.replace(".png", ".pdf"), name="poster.pdf", location="PDF 第 2 页 第 2 段", data=data)
    copy = repo.sources()[KEY]["understanding"]
    hit, = copy["fragments"]
    first = _piece(copy, hit, location="PDF 第 1 页")
    sibling = _piece(copy, hit, location="PDF 第 2 页 第 1 段")
    copy["fragments"] = [first, sibling, _piece(copy, hit, *hit["pending"], visual=False)]
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}, understandings={KEY: copy}), parent)
    _approve(repo)
    candidate, = _search(repo)[0]
    assert candidate["kind"] == "pdf" and candidate["index"] == 2
    intake = Intake(repo)
    revision = repo.head().revision
    targets = preview_store.targets(intake, revision, MODEL)
    assert [target["index"] for target in targets] == [0, 1]
    for target in targets:
        preview_store.save_review(intake, revision, MODEL, target, 1, "allowed")
    issued, = preview_refs.register(intake, "reader", MODEL, revision, [candidate])
    assert issued["page"] == 2
    assert preview_refs.Renderer().read(intake, "reader", MODEL, issued["ref"], "info", 0, 0)["page"] == 2

    copy = repo.sources()[KEY]["understanding"]
    copy["fragments"][1] = _piece(copy, sibling, "独立记录", deferred={"独立记录": "存在冲突"})
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}, understandings={KEY: copy}), parent)
    view = preview_store.view(intake, repo.head().revision, MODEL)
    assert view.frames[KEY, 2].key in view.blocked
    assert view.frames[KEY, 0].key not in view.blocked


def test_archive_member_and_fragment_vector_scores_keep_distinct_identities(repo, monkeypatch):
    from vastarmorai_mcp_materials import embedding_client
    from PySide6.QtGui import QImage

    data = package(("front.png", _picture(width=36)), ("rear.png", _picture(width=54)))
    url = IMAGE.replace(".png", ".zip")
    _site(repo, url=url, name="rear.png", data=data)
    copy = repo.sources()[KEY]["understanding"]
    hit, = copy["fragments"]
    copy["fragments"].insert(0, _piece(copy, hit, "南部站点流量测试为 38 L/min", name="front.png"))
    parent = repo.head().active
    metadata = {**repo.assets()[url], "mime": "application/zip"}
    repo.activate(repo.stage(parent, {}, assets={url: metadata}, understandings={KEY: copy}), parent)
    _approve(repo)
    source = repo.snapshot()
    revision = source.head.revision
    root = repo.path.parent
    model = EmbeddingSettings(12345, "1" * 64, 101, 1.0, "local",
                              str(root / "materials-embedding-1234567812345678.key"), dimensions=3, vision=True)
    settings = MaterialSettings(root, 3, 12, 2000, 6000, repo.path, model)
    a, b = retrieval.checked_vector([1, 0, 0]), retrieval.checked_vector([0, 1, 0])
    monkeypatch.setattr(embedding_client, "request_image",
                        lambda _, payload, **kwargs: a if QImage.fromData(payload).width() == 36 else b)
    pixel_permissions.peer(monkeypatch, repo)
    _worker(repo, settings, []).advance(lambda: True)
    with preview_candidates.capture():
        scores = knowledge_vectors.official_scores(settings, revision, a, [KEY], source.official, time.monotonic() + 2)
        assert scores == {KEY: 1}
        assert preview_candidates.scores() == {(KEY, 0): 1}
    assert not preview_candidates.scores()
    candidate, = _search(repo)[0]
    assert candidate["index"] == 1
    intake = Intake(repo)
    for target in preview_store.targets(intake, revision, MODEL):
        preview_store.save_review(intake, revision, MODEL, target, 1, "allowed")
    issued, = preview_refs.register(intake, "reader", MODEL, revision, [candidate])
    assert preview_refs.Renderer().read(intake, "reader", MODEL, issued["ref"], "info", 0, 0)["width"] == 54


def test_historical_product_transcript_requires_exact_image_link_and_digest(repo, monkeypatch):
    data = _picture()
    digest = repo.put_blob(data)
    raw = _DOC.replace('page_type =', 'image_transcription_status = "verified"\npage_type =')
    raw += (f"\n## 介绍图片中的已核验知识\n\n### 介绍图 1\n\n[官网原图]({IMAGE})\n\n"
            f"原图 SHA-256：`{digest}`\n\n支持 ARGB 灯效同步。\n")
    source = {"identityKey": "product_detail:sample", "fingerprint": "sample"}
    asset = {"sha256": digest, "size": len(data), "mime": "image/png"}
    parent = repo.head().active
    repo.activate(repo.stage(parent, {_KEY: raw}, sources={_KEY: source}, links={_KEY: [IMAGE]},
                             assets={IMAGE: asset}), parent)
    _copy(repo, path=_KEY, name="poster.png", location="图片 总览")
    candidate, = _search(repo, "AH-TEST ARGB灯效", "Products")[0]
    assert candidate["kind"] == "image"
    assert official_previews.caption(build_snapshot(repo.snapshot()), candidate) == "支持 ARGB 灯效同步。"
    assert not _search(repo, "AH-TEST 显存带宽", "Products")[0]
    changed = raw.replace(IMAGE, IMAGE.replace("poster.png", "other.png"))
    parent = repo.head().active
    repo.activate(repo.stage(parent, {_KEY: changed}), parent)
    _copy(repo, path=_KEY, name="poster.png", location="图片 总览")
    assert official_previews.resolve(build_snapshot(repo.snapshot()), candidate) is None
    assert not any(c["kind"] == "image" for c in _search(repo, "AH-TEST ARGB灯效", "Products")[0])

    def fail(*_):
        raise ValueError("optional projection unavailable")

    monkeypatch.setattr(official_previews, "collect", fail)
    items, answer = _search(repo, "AH-TEST ARGB灯效", "Products")
    assert not items and "ARGB" in answer["results"][0]["content"]
