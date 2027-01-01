"""Exercise the managed MCP reader against a real, isolated materials database."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
import json
import logging
from pathlib import Path
import sqlite3
from threading import Event
import time
from types import SimpleNamespace

import httpx
import pytest
from starlette.testclient import TestClient

from vastarmorai_mcp_materials import database_index, embedding_client, records, retrieval, semantic_activity
from vastarmorai_mcp_materials import vector_store, wechat
from vastarmorai_mcp_materials.config import EmbeddingSettings, load_server_config
from vastarmorai_mcp_materials.database_index import DatabaseIndex
from vastarmorai_mcp_materials.materials import invalidated_product_fields, parse_document
from vastarmorai_mcp_materials.query import _prepare_query
from vastarmorai_mcp_materials.server import create_mcp
from vastarmorai_mcp_runtime.activity import BusinessActivity
from vastarmorai_service_manager.materials_sync import vector_cache
from vastarmorai_service_manager.materials_sync.repository import Repository

from .helpers import make_config, write_material
from .protocol import _initialize_session, _sse_json


P = "Products/card.md"
S = "ServiceSupport/WarrantyPolicy/index.md"
URL = "https://www.vastarmor.com.cn/policy/"


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "seed"
    for path, title, page_type, body in (
        (P, "RX 9070 XT", "product_detail",
         "- 产品编号：AH-TEST\n| 显卡尺寸 | 999mm |\n## 驱动下载\n禁止引用旧驱动 22.2.2\n## 参数附件核验\n参数表"),
        (S, "显卡质保政策旧标题", "warranty_policy", "质保旧期限。"),
    ):
        file = write_material(root, path, title=title, source_url=URL if path == S else URL + "card",
                              related_urls=("https://example.com/旧链接",), page_type=page_type, body=body)
        text = file.read_text(encoding="utf-8")
        file.write_text(text.replace("+++\n", f'+++\nsection = "{path.split("/")[0]}"\n', 1), encoding="utf-8")
    store = Repository(tmp_path / "materials.sqlite3")
    store.initialize(root)
    return store


def config_for(store: Repository):
    config = make_config(store.path.parent / "no-seed")
    return replace(config, materials=replace(config.materials, database=store.path))


def eventually(condition):
    deadline = time.monotonic() + 5
    while not condition():
        if time.monotonic() >= deadline:
            pytest.fail("The managed instance did not observe publication")
        time.sleep(0.025)


def test_managed_classification_and_order_survive_logical_path_changes(store):
    raw = store.snapshot().documents[P]
    catalog = raw.replace("product_detail", "catalog").replace("RX 9070 XT", "产品资料目录")
    series = raw.replace("product_detail", "product_series").replace("RX 9070 XT", "合金系列")
    original = {
        "Products/index.md": catalog,
        "Products/GraphicsCards/Alloy/index.md": series,
        P: raw,
        "Products/z.md": raw.replace(URL + "card", URL + "other").replace("AH-TEST", "AH-DEMO"),
    }
    version = store.stage(1, original)
    store.activate(version, 1)
    index = DatabaseIndex(config_for(store).materials)

    def results(query):
        return [(item["pageType"], item["title"], item["sourceUrl"])
                for item in index.search("Products", query)["results"]]

    baseline = {query: results(query) for query in ("", "产品目录", "RX 9070 XT")}
    assert [item[0] for item in baseline[""]] == ["catalog", "product_series", "product_detail", "product_detail"]
    assert [item[2] for item in baseline["RX 9070 XT"][:2]] == [URL + "card", URL + "other"]
    hits = index.search("Products", "RX 9070 XT")["results"]
    assert hits[0]["score"] == hits[1]["score"] and all(item["content"] for item in hits[:2])
    moved = dict(zip(
        ("archive/old/group/overview.md", "series.md", "ServiceSupport/z.md", "ServiceSupport/a.md"),
        original.values(), strict=True,
    ))
    next_version = store.stage(version, {**dict.fromkeys(original), **moved})
    store.activate(next_version, version)
    assert results("") == baseline[""]
    assert results("产品目录") == baseline["产品目录"]
    assert results("RX 9070 XT") == baseline["RX 9070 XT"]
    hits_after = index.search("Products", "RX 9070 XT")["results"]
    assert hits_after[0]["score"] == hits_after[1]["score"] == hits[0]["score"]
    assert all(item["content"] for item in hits_after[:2])
    assert {item["relativePath"] for item in index.search("Products")["results"]} == moved.keys()
    assert not index.search("ServiceSupport", "RX 9070 XT")["results"]


def test_managed_config_has_no_dependency_on_seed(tmp_path, store):
    path = tmp_path / "config.json"
    raw = json.loads((Path(__file__).parents[1] / "vastarmorai-mcp-materials.json").read_text(encoding="utf-8"))
    raw["materials"]["root"] = "old-machine"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_server_config(path, database=store.path)
    _, index = create_mcp(config)
    assert index.document_count == 2
    with pytest.raises(ValueError, match="Materials root"):
        load_server_config(path)
    store.path.unlink()
    with pytest.raises(sqlite3.Error):
        index.search("ServiceSupport", "质保")
    assert not store.path.exists()


def test_preload_does_not_block_queries_and_acknowledges_only_ready_versions(store, monkeypatch):
    config = config_for(store)
    mcp, index = create_mcp(config)
    entered, release = Event(), Event()
    compile_index = database_index.build_snapshot

    def delayed(source):
        if source.version == 2:
            entered.set()
            assert release.wait(5)
        return compile_index(source)

    monkeypatch.setattr(database_index, "build_snapshot", delayed)
    with TestClient(mcp.streamable_http_app()) as client:
        try:
            version = store.stage(1, {S: store.snapshot().documents[S].replace("旧期限", "新期限")})
            assert entered.wait(5)
            health = client.get("/health").json()
            assert health["materialsVersion"] == 1 and health["materialsPrepared"] is None
            assert "旧期限" in index.search("ServiceSupport", "质保")["results"][0]["content"]
        finally:
            release.set()
        eventually(lambda: client.get("/health").json()["materialsPrepared"] == version)
        store.activate(version, 1)
        eventually(lambda: client.get("/health").json()["materialsVersion"] == version)
        result = index.search("ServiceSupport", "质保")
        assert result["materialsVersion"] == version and "新期限" in result["results"][0]["content"]
        store.rollback()
        assert "旧期限" in index.search("ServiceSupport", "质保")["results"][0]["content"]


def test_safety_change_during_query_rechecks_status_and_suppresses_old_data(store, monkeypatch):
    index = DatabaseIndex(config_for(store).materials)
    original = index._search_snapshot

    def while_scoring(*args):
        result = original(*args)
        store.restrict({S: "来源已变化"})
        return result

    monkeypatch.setattr(index, "_search_snapshot", while_scoring)
    result = index.search("ServiceSupport", "质保")
    assert result["responseMode"] == "source_unverified" and URL in result["safeAnswer"]
    assert result["results"][0]["verifiedAt"] == "unknown"
    assert result["results"][0]["relativePath"] == result["evidenceScopes"][0]["relativePath"] != S
    assert result["results"][0]["content"] == result["results"][0]["excerpt"] == ""
    assert "旧" not in json.dumps(result, ensure_ascii=False)
    mixed = index.search("ServiceSupport", "质保和安装")
    assert "旧" not in json.dumps(mixed, ensure_ascii=False)


def test_slow_epoch_rebuild_does_not_block_health_or_republish_old_evidence(store, monkeypatch):
    mcp, index = create_mcp(config_for(store))
    entered, release = Event(), Event()
    compile_index = database_index.build_snapshot
    builds = []

    def delayed(source):
        builds.append(source.head.epoch)
        if source.head.epoch == 1:
            entered.set()
            assert release.wait(5)
        return compile_index(source)

    monkeypatch.setattr(database_index, "build_snapshot", delayed)
    with TestClient(mcp.streamable_http_app()) as client, ThreadPoolExecutor(max_workers=6) as pool:
        try:
            store.restrict({P: "产品页变化"})
            refresh = pool.submit(index.refresh_if_changed)
            assert entered.wait(5)
            searches = [pool.submit(index.search, "ServiceSupport", "质保") for _ in range(4)]
            health = pool.submit(client.get, "/health").result(timeout=0.95).json()
            assert health["status"] == "degraded"
            assert health["materialsVersion"] is None and health["materialsPrepared"] is None
            assert not any(task.done() for task in searches)
            # Invalidate a second source while a now-obsolete index is being built.
            store.restrict({S: "政策变化"})
        finally:
            release.set()
        refresh.result(timeout=5)
        for task in searches:
            result = task.result(timeout=5)
            assert result["responseMode"] == "source_unverified"
            assert "旧" not in json.dumps(result, ensure_ascii=False)
        assert builds == [1, 2]
        assert client.get("/health").json()["status"] == "ok"


def test_restriction_invalidates_preparation_and_survives_rollback(store):
    index = DatabaseIndex(config_for(store).materials)
    version = store.stage(1, {P: store.snapshot().documents[P].replace("999mm", "888mm")})
    index.refresh_if_changed()
    assert index.health()["materialsPrepared"] == version
    store.restrict({P: "参数变化"})
    assert index.health()["materialsPrepared"] is None
    index.refresh_if_changed()
    store.activate(version, 1)
    for expected in (2, 1):
        result = index.search("Products", "AH-TEST 参数")
        assert result["materialsVersion"] == expected
        assert result["responseMode"] == "source_unverified"
        assert "mm" not in result["safeAnswer"]
        assert "下一条与资料有关" not in result["answerGuidance"]
        if expected == 2:
            store.rollback()


@pytest.mark.parametrize("policy", ["质保期限以售后审核为准。", "质保申请在三个工作日内答复。", "质保申请在48小时内答复。"])
def test_warranty_timing_guidance_never_introduces_a_fixed_deadline(store, policy):
    version = store.stage(1, {S: store.snapshot().documents[S].replace("质保旧期限。", policy)})
    store.activate(version, 1)
    index = DatabaseIndex(config_for(store).materials)
    reply = index.search("ServiceSupport", "质保")
    assert policy in reply["results"][0]["content"]
    assert "原文以小时计且含工作日限定时" in reply["answerGuidance"]
    assert "工作日是适用条件" not in reply["answerGuidance"]
    store.restrict({S: "政策原文变化"})
    index.refresh_if_changed()
    limited = index.search("ServiceSupport", "质保")
    assert limited["responseMode"] == "source_unverified"
    assert "原文以小时计" not in limited["answerGuidance"]


def test_warning_refresh_and_driver_duplicate_handling(store):
    index = DatabaseIndex(config_for(store).materials)
    initial = index.search("Products", "AH-TEST 核验")["results"][0]
    assert "参数表" in initial["content"] and "22.2.2" not in initial["content"]
    store.refresh(1, sources={S: {"checkedAt": "2026-11-29T03:00:00+08:00"}}, assets={})
    checked = index.search("ServiceSupport", "质保")["results"][0]
    assert checked["lastCheckedAt"] == checked["verifiedAt"] == "2026-11-29"
    store.refresh(1, sources={S: {"warning": "网络异常"}}, assets={})
    result = index.search("ServiceSupport", "质保")
    assert result["materialsVersion"] == 1
    assert "旧期限" in result["results"][0]["content"]
    assert "网络异常" in result["warnings"][0] and "2026-11-29" in result["warnings"][0]
    assert "上次核验日期" in result["answerGuidance"]
    assert "下一条与资料有关" in result["answerGuidance"]
    assert "对应资料工具重新核实" in result["answerGuidance"]
    assert "本轮已核实的内容不用重复查询" in result["answerGuidance"]
    for day in ("2026-11-30", "2026-12-01"):
        store.refresh(1, sources={S: {"warning": "网络异常", "checkedAt": "2026-11-29T03:00:00+08:00",
                                      "lastAttemptAt": day + "T03:00:00+08:00"}}, assets={})
        historical = index.search("ServiceSupport", "质保")["results"][0]
        assert historical["lastCheckedAt"] == day
        assert historical["verifiedAt"] == "2026-11-29"
    assert "warnings" not in index.search("Products", "AH-TEST")
    store.refresh(1, sources={S: {}}, assets={})
    assert "warnings" not in index.search("ServiceSupport", "质保")


def test_front_page_policy_outranks_an_associated_article_even_when_restricted(store):
    article = store.snapshot().documents[S].replace(URL, "https://mp.weixin.qq.com/s/review").replace(
        "warranty_policy", "technical_support_article",
    ).replace("显卡质保政策旧标题", "质保多久").replace("质保旧期限", "评测声称无限期质保")
    store.activate(store.stage(1, {"ServiceSupport/article.md": article}), 1)
    index = DatabaseIndex(config_for(store).materials)
    response = index.search("ServiceSupport", "质保多久")
    assert response["results"][0]["sourceUrl"] == URL
    assert "无限期" not in str(response)
    assert "官网当前公开的对应业务页面为准" in response["answerGuidance"]
    store.restrict({S: "官网正在修订政策"})
    blocked = index.search("ServiceSupport", "质保多久")
    assert blocked["materialsEpoch"] > response["materialsEpoch"]
    assert blocked["responseMode"] == "source_unverified"
    assert "无限期" not in str(blocked) and "web_search" not in str(blocked)
    store.activate(store.stage(2, {S: None}), 2)
    absent = index.search("ServiceSupport", "质保多久")
    assert absent["status"] == "no_results" and "无限期" not in str(absent)


def test_external_note_dates_survive_excerpt_selection_and_entry_refresh(store):
    body = (
        "送保须知。\n\n以下外部页面内容于 2026-08-15 人工核验，本轮仅核对官网入口。"
        + "\n\n附加说明。" * 100 + "\n\n送保表单上传凭证要求。"
    )
    store.activate(store.stage(1, {S: store.snapshot().documents[S].replace("质保旧期限。", body)}), 1)
    store.refresh(2, sources={S: {"checkedAt": "2026-11-29T03:00:00+08:00"}}, assets={})
    index = DatabaseIndex(replace(config_for(store).materials, per_result_character_limit=90))
    response = index.search("ServiceSupport", "送保表单上传凭证要求")
    entry = response["results"][0]
    assert response["truncated"] and "2026-08-15" not in entry["content"]
    assert entry["historicalNoteVerifiedAt"] == "2026-08-15"
    assert entry["verifiedAt"] == "2026-11-29"
    assert "historicalNoteVerifiedAt" in response["answerGuidance"]
    store.restrict({S: "送保入口已变更"})
    assert "historicalNoteVerifiedAt" not in index.search("ServiceSupport", "送保")["results"][0]


def test_article_routes_follow_memberships_and_keep_original_publication_attribution(store):
    path = "SocialMedia/article.md"
    article = store.snapshot().documents[S].replace(
        URL, "https://mp.weixin.qq.com/s/review",
    ).replace("warranty_policy", "product_review_entry").replace("ServiceSupport", "SocialMedia").replace(
        "显卡质保政策旧标题", "蓝光样例评测",
    ).replace("body_verified", "metadata_unchanged").replace(
        "+++\n", '+++\nwechat_categories = ["SocialMedia", "ServiceSupport"]\n'
        'content_source_url = "https://example.org/original"\npublished_date = "2026-02-10"\n', 1,
    )
    assert parse_document(path, article, managed=True).metadata["source_url"] == "https://mp.weixin.qq.com/s/review"
    store.activate(store.stage(1, {path: article}), 1)
    index = DatabaseIndex(config_for(store).materials)
    for category in ("SocialMedia", "ServiceSupport"):
        result = index.search(category, "蓝光样例评测")["results"][0]
        assert result["sourceUrl"] == "https://example.org/original"
        assert result["publishedDate"] == "2026-02-10"
        assert result["publishedDateSourceUrl"] == "https://mp.weixin.qq.com/s/review"
        assert result["verifiedAt"] == "2026-08-15"
        assert "https://mp.weixin.qq.com/s/review" in result["relatedUrls"]
    store.activate(store.stage(2, {path: article.replace('"SocialMedia", ', "")}), 2)
    assert not index.search("SocialMedia", "蓝光样例评测")["results"]
    assert index.search("ServiceSupport", "蓝光样例评测")["results"][0]["relativePath"] == path


@pytest.mark.parametrize(("name", "published"), [
    ("CommunityService/index", "2023-12-11"),
    ("ProductReviews/001", "2022-07-07"),
    ("ProductReviews/040", "2026-07-16"),
    ("ProductReviews/045", "2026-09-30"),
    ("ProductReviews/028", None),  # The review text only dates the third-party publication.
])
def test_legacy_article_date_requires_an_explicit_wechat_attribution(name, published):
    path = f"SocialMedia/{name}.md"
    raw = (Path(__file__).parents[2] / "vastarmorai-materials" / path).read_text(encoding="utf-8")
    assert parse_document(path, raw, managed=True).published_date == published
    assert parse_document(path, raw, managed=True, restricted=True).published_date is None


@pytest.mark.parametrize("legacy_source", [True, False])
def test_shared_wechat_catalogs_follow_stable_identity_and_original_only(store, legacy_source):
    source = store.snapshot()
    article = "SocialMedia/article.md"
    share = "https://mp.weixin.qq.com/s?__biz=ABC%3D%3D&mid=21&idx=1&sn=" + "a" * 32
    tracked = share.replace("%3D", "=") + "&chksm=abc#rd"
    body_url, catalog_url = (tracked, share) if legacy_source else (share, tracked)
    original = "https://example.org/article"
    template = source.documents[S].split("+++\n\n")[0]
    source.documents[article] = template.replace(
        URL, body_url,
    ).replace("warranty_policy", "product_review_entry").replace("ServiceSupport", "SocialMedia") + (
        f'wechat_categories = ["SocialMedia", "ServiceSupport"]\ncontent_source_url = "{original}"\n+++\n\n历史正文'
    )
    catalog = template.replace("warranty_policy", "technical_support_catalog") + "+++\n\n"
    source.documents.update({
        "ServiceSupport/linked.md": catalog + f"[旧目录标题]({catalog_url})",
        "SocialMedia/original.md": catalog.replace("ServiceSupport", "SocialMedia") + f"[原刊]({original})",
        "ServiceSupport/other.md": catalog + catalog_url.replace("idx=1", "idx=2"),
        "ServiceSupport/ambiguous.md": catalog + catalog_url.replace("mid=21", "mid=21&mid=22"),
        "ServiceSupport/unrelated.md": catalog + catalog_url.replace("mp.weixin.qq.com", "example.org"),
    })
    assert set(database_index.evidence_statuses(source).values()) == {"verified"}
    source.restrictions[article] = "原刊变化"
    blocked = {article, "ServiceSupport/linked.md", "SocialMedia/original.md"}
    snapshot = database_index.build_snapshot(source)
    assert set(snapshot.restricted_paths) == blocked
    for doc in snapshot.documents:
        if doc.relative_path in blocked:
            assert not doc.body and not list(retrieval.document_keys(doc))


def _reviewed_product(store, approved, revoked=()):
    from vastarmorai_service_manager.materials_sync import reviews_cache

    raw = store.snapshot().documents[P].replace("AH-TEST", "AH-01 / AH-02")
    metadata = {"reviewed_fields": [], "revoked_fields": []}
    lines = []
    for name, rows in (("reviewed_fields", approved), ("revoked_fields", revoked)):
        for sku, text, *conditions in rows:
            item = {"scope": sku, "text" if name == "reviewed_fields" else "label": text}
            if conditions:
                item["condition"] = conditions[0]
            metadata[name].append(json.dumps(item, ensure_ascii=False))
            if name == "reviewed_fields":
                qualifier = f"适用条件【{conditions[0]}】 " if conditions else ""
                lines.append(f"- {sku}（A1，2026-08-13 核验） {qualifier}{text} [官网原件]({URL}card.xlsx)")
    fields = "".join(f"{key} = {json.dumps(value, ensure_ascii=False)}\n" for key, value in metadata.items())
    raw = raw.replace("+++\n", "+++\n" + fields, 1)
    raw += "\n\n## 产品介绍\n\n" + "图文说明。" * 80 + "\n\n## 官网原件核验摘录\n\n"
    raw += "\n".join(lines)
    # Recreate the bound manual decisions behind these legacy attachment excerpts.
    url = URL + "card.xlsx"
    digest = store.put_blob("\n".join(lines).encode())
    assets = {url: {"sha256": digest}}
    source = {"identityKey": "product_detail:card", "fingerprint": digest,
              "facts": {"downloads": [["产品参数", url]], "skus": ["AH-01", "AH-02"]}, "reviewedFacts": []}
    original, = reviews_cache.inputs(P, "RX 9070 XT", source, assets)
    for encoded in metadata["reviewed_fields"]:
        item = reviews_cache.candidate(original, dict(json.loads(encoded), locator="A1", basis="人工核验"))
        source["reviewedFacts"].append(dict(item, status="approved", date="2026-08-13", manual="approved"))
    store.activate(store.stage(1, {P: raw}, sources={P: source}, links={P: [url]}, assets=assets), 1)
    return DatabaseIndex(config_for(store).materials)


def test_reviewed_specifications_follow_each_sku_and_actual_passage(store):
    index = _reviewed_product(store, [("AH-01", "风扇数量：2"), ("AH-02", "风扇数量：3")])
    for sku, expected, other in (("AH-01", 2, 3), ("AH-02", 3, 2)):
        response = index.search("Products", sku + " 风扇数量")
        assert "web_search" not in str(response) and "evidenceScopes" not in response
        assert f"风扇数量：{expected}" in response["results"][0]["content"]
        assert "原文是简写时按原标签回答" in response["answerGuidance"]
        assert "摘录同行的官网原件" in response["answerGuidance"]
        assert "保留适用条件" in response["answerGuidance"]
        assert "页面地址取该条结果的 sourceUrl" in response["answerGuidance"]
        assert f"风扇数量：{other}" not in str(response)
    query = "AH-01 和 AH-02 风扇数量"
    comparison = index.search("Products", query)
    assert [scope["returned"] for scope in comparison["evidenceScopes"]] == [True, True]
    short = DatabaseIndex(replace(config_for(store).materials, per_result_character_limit=130)).search("Products", query)
    assert short["truncated"] and short["responseMode"] == "partial_evidence"
    assert [scope["returned"] for scope in short["evidenceScopes"]] == [True, False]
    assert "风扇数量：2" in short["results"][0]["content"] and "风扇数量：3" not in str(short)
    assert "web_search" not in str(short)


def test_audit_request_does_not_hide_a_verified_row_for_a_second_board(store):
    index = _reviewed_product(store, [("AH-02", "热管：3根")])
    response = index.search("Products", "AH-01 完整参数附件核验记录；AH-02 的热管？")
    assert [s["returned"] for s in response["evidenceScopes"]] == [True, True]
    assert "热管：3根" in response["results"][0]["content"]
    assert "该型号的官网参数表" not in response["answerGuidance"]


def test_revoking_one_sku_preserves_the_other_and_current_official_text(store):
    index = _reviewed_product(store, [("AH-01", "风扇数量：2")], [("AH-02", "风扇数量"), ("AH-02", "显卡尺寸")])
    revoked = index.search("Products", "AH-02 风扇数量")
    assert revoked["responseMode"] == "source_unverified"
    assert "风扇数量：2" not in str(revoked) and "web_search" not in str(revoked)
    assert "风扇数量：2" in index.search("Products", "AH-01 风扇数量")["results"][0]["content"]
    assert "999mm" in index.search("Products", "AH-02 显卡尺寸")["results"][0]["content"]


def test_reviewed_shared_scope_and_single_board_scope_are_not_interchangeable(store):
    index = _reviewed_product(store, [("AH-01 / AH-02", "风扇数量：2"), ("AH-01", "供电相数：12")])
    evidence = index.search("Products", "AH-02 风扇数量")
    assert "风扇数量：2" in evidence["results"][0]["content"] and "供电相数：12" not in str(evidence)
    assert "web_search" not in str(evidence)
    missing = index.search("Products", "AH-02 供电相数")
    assert missing["responseMode"] == "partial_evidence" and not missing["evidenceScopes"][0]["returned"]
    assert "供电相数：12" not in str(missing)


def test_conditions_are_not_lost_when_rendering_or_shortening_scoped_specs(store):
    index = _reviewed_product(store, [
        ("AH-01", "散热：涡轮散热", "短背板"), ("AH-01", "散热：被动散热", "长背板"),
    ])
    all_options = index.search("Products", "AH-01 散热")
    assert "evidenceScopes" not in all_options and "按条件分别列出" in all_options["answerGuidance"]
    content = all_options["results"][0]["content"]
    assert "适用条件【短背板】 散热：涡轮散热" in content and "适用条件【长背板】 散热：被动散热" in content
    short = DatabaseIndex(replace(config_for(store).materials, per_result_character_limit=145))
    partial = short.search("Products", "AH-01 散热")
    assert partial["truncated"] and not partial["evidenceScopes"][0]["returned"]
    assert "web_search" not in str(partial)
    selected = short.search("Products", "AH-01 长背板 散热")
    assert selected["truncated"] and "evidenceScopes" not in selected
    assert "适用条件【长背板】 散热：被动散热" in selected["results"][0]["content"]
    assert "短背板" not in str(selected) and "涡轮散热" not in str(selected)


def test_revoked_condition_cannot_borrow_its_siblings_values(store):
    index = _reviewed_product(store, [("AH-01", "风扇数量：2", "短背板")], [("AH-01", "风扇数量", "长背板")])
    valid = index.search("Products", "AH-01 短背板 风扇数量")
    assert "适用条件【短背板】 风扇数量：2" in valid["results"][0]["content"]
    blocked = index.search("Products", "AH-01 长背板 风扇数量")
    assert blocked["responseMode"] == "source_unverified"
    assert "风扇数量：2" not in str(blocked) and "web_search" not in str(blocked)


def test_a_single_conditional_claim_does_not_prove_other_qualifiers(store):
    index = _reviewed_product(store, [("AH-01", "散热：涡轮散热", "短背板")])
    result = index.search("Products", "AH-01 长背板 散热")
    assert result["responseMode"] == "partial_evidence" and not result["evidenceScopes"][0]["returned"]
    assert "涡轮散热" not in str(result)


def test_evidence_statuses_share_transitive_catalog_limits_with_vector_and_lexical_paths(store):
    source = store.snapshot()
    template = source.documents[P].split("+++\n\n")[0].replace("product_detail", "catalog") + "+++\n\n"
    source.documents.update({
        "Products/series.md": template + "[显卡尺寸](card.md)",
        "Products/index.md": template + "[系列尺寸](series.md)",
        "Products/unrelated.md": template + f"其他可用资料 [链接]({URL}card2)",
        "Products/alias.md": template + "[历史链接](https://www.vastarmor.com/policy/card)",
        "Products/unknown.md": template.replace("body_verified", "unavailable") + "未能核验",
        "SocialMedia/video.md": template.replace("catalog", "product_video_entry").replace(
            "Products", "SocialMedia",
        ).replace("body_verified", "metadata_unchanged").replace(
            'transcription_status = "not_required"', 'transcription_status = "source_only"\n'
            'image_transcription_status = "not_required"',
        ) + "仅有元数据",
    })
    source.restrictions[P] = "已撤回"
    statuses = database_index.evidence_statuses(source)
    assert statuses == {
        P: "restricted", S: "verified", "Products/series.md": "restricted", "Products/index.md": "restricted",
        "Products/unrelated.md": "verified", "Products/alias.md": "restricted",
        "Products/unknown.md": "unverified", "SocialMedia/video.md": "metadata_only",
    }
    snapshot = database_index.build_snapshot(source)
    assert {doc.relative_path for doc in snapshot.documents if list(retrieval.document_keys(doc))} == {
        S, "Products/unrelated.md",
    }


def test_undated_warning_cannot_reuse_an_unconfirmed_body(store):
    source = store.snapshot()
    source.documents[S] = source.documents[S].replace('verified_at = "2026-08-15"', 'verified_at = "unknown"')
    source.warnings[S] = "本次没有取得官网内容"
    source.attempted_at[S] = "2026-12-01"
    assert database_index.evidence_statuses(source)[S] == "restricted"
    source.checked_at[S] = "2026-08-20"
    assert database_index.evidence_statuses(source)[S] == "verified"


def test_malformed_candidate_is_not_acknowledged(store):
    index = DatabaseIndex(config_for(store).materials)
    version = store.stage(1, {})
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute("UPDATE documents SET raw='+++' || char(10) WHERE version=?", (version,))
    with pytest.raises(ValueError):
        index.refresh_if_changed()
    assert index.health()["materialsPrepared"] is None
    assert index.search("ServiceSupport", "质保")["materialsVersion"] == 1


def embedding_settings(store):
    key = store.path.with_name("materials-embedding-0123456789abcdef.key")
    return EmbeddingSettings(1234, "a" * 64, 123, 10, "example", str(key), 2)


def ready_cache(store, index):
    vector = (1.0, 0.0)
    path = vector_store.cache_path(store.path)
    target = vector_store.manifest(store.head().revision, index._current_snapshot().documents,
                                   index.settings.embedding)
    generation, _ = vector_cache.prepare(path, target)
    for key in target.prompts:
        vector_cache.put(path, target, generation, key, vector)
    index.refresh_if_changed()
    assert index._ready is None  # All rows are present but the generation is not confirmed.
    assert not index.vector_token()
    vector_cache.finish(path, target, generation)
    index.refresh_if_changed()
    assert index._ready
    assert index.vector_token() == vector_store.ready_token(target.revision, target.model, vector_store.stamp(path))
    return vector


def _site_record(section, url, title, body, *, kind="", column="青年共创", parent=""):
    metadata = dict(section=section, title=title, source_url=f"https://www.vastarmor.com.cn/{url}",
                    page_type="site_column" if kind else "site_article", column=column,
                    verified_at="2026-08-15", transcription_status="not_required", source_status="body_verified",
                    related_urls=[parent] if parent else [])
    if kind:
        metadata["column_kind"] = kind
    else:
        metadata["published_date"] = "2026-07-14"
    fields = "\n".join(f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in metadata.items())
    return f"+++\n{fields}\n+++\n\n# {title}\n\n{body}"


@pytest.mark.parametrize("section", ["AboutVASTARMOR", "Products", "ServiceSupport", "SocialMedia", "SalesNetwork"])
def test_site_article_keeps_its_column_and_tool_when_vectors_are_ready(store, monkeypatch, section):
    path = section + "/Columns/community.md"
    raw = _site_record(section, "co/52.html", "山海绘画征集", "作品须使用森林绿色调。")
    store.activate(store.stage(1, {path: raw}), 1)
    index = DatabaseIndex(replace(config_for(store).materials, embedding=embedding_settings(store)))
    for query in ("山海绘画征集", "青年共创", "森林绿色调"):
        result = index.search(section, query)["results"][0]
        assert result["relativePath"] == path and result["column"] == "青年共创"
        assert result["publishedDate"] == "2026-07-14"
    doc = next(doc for doc in index._current_snapshot().documents if doc.relative_path == path)
    assert any("青年共创" in prompt for _, prompt in retrieval.document_keys(doc))
    vector = ready_cache(store, index)
    calls = []

    def score(settings, prompts, *, timeout):
        calls.extend(prompts)
        return [vector]

    monkeypatch.setattr(database_index, "request_embeddings", score)
    assert index.search(section, "山海绘画征集")["results"][0]["relativePath"] == path
    assert calls
    other = "AboutVASTARMOR" if section != "AboutVASTARMOR" else "Products"
    assert index.search(other, "山海绘画征集")["results"] == []
    store.restrict({path: "官网撤稿"})
    blocked = index.search(section, "山海绘画征集")
    assert blocked["responseMode"] == "source_unverified" and "森林绿色调" not in str(blocked)
    assert "column" not in blocked["results"][0]
    assert not index.search(section, "森林绿色调")["results"]


def test_nested_site_catalog_restrictions_propagate_upward_and_across_versions(store):
    section = "AboutVASTARMOR"
    root, sub, entry, page = (f"{section}/Columns/{name}.md" for name in ("root", "sub", "entry", "page"))
    records = {
        root: _site_record(section, "co/", "创作计划", "[青年共创](/studio/)", kind="list", column="创作计划"),
        sub: _site_record(section, "studio/", "青年共创", "[水彩招募](52.html#entry)", kind="list"),
        entry: _site_record(section, "studio/52.html", "水彩招募", "滨江广场签到"),
        page: _site_record(section, "rules/", "优秀作品", "版画倡议", kind="page", column="优秀作品",
                           parent="https://www.vastarmor.com.cn/co/"),
    }
    store.activate(store.stage(1, records), 1)
    index = DatabaseIndex(config_for(store).materials)
    assert index.search(section, "创作计划目录")["results"][0]["relativePath"] == root
    assert index.search(section, "官网创作计划栏目")["results"][0]["relativePath"] == root
    assert index.search(section, "青年共创目录")["results"][0]["columnKind"] == "list"
    assert index.search(section, "版画倡议")["results"][0]["columnKind"] == "page"
    assert index.search(section, "水彩招募")["results"][0]["relativePath"] == entry
    assert {d.relative_path for d in index._current_snapshot().documents
            if d.category == section and list(retrieval.document_keys(d))} == {page, entry}
    store.activate(store.stage(2, {entry: records[entry].replace("滨江广场", "市民中心")}), 2)
    store.restrict({entry: "官网撤回"})
    for version in (3, 2):
        snapshot = index._current_snapshot()
        assert snapshot.version == version and set(snapshot.restricted_paths) == {root, sub, entry}
        assert index.search(section, "青年共创目录")["responseMode"] == "source_unverified"
        assert index.search(section, "版画倡议")["results"][0]["relativePath"] == page
        assert "水彩招募" not in str(index.search(section))
        if version == 3:
            store.rollback()


@pytest.mark.parametrize(("section", "query"), [
    ("Products", "AH-TEST 显卡尺寸"), ("Products", "显卡尺寸"), ("ServiceSupport", "质保期限"),
    ("ServiceSupport", "AH-TEST 驱动版本"), ("AboutVASTARMOR", "隐私条款"),
    ("SalesNetwork", "经销商"), ("SocialMedia", "新品发布"),
])
def test_general_column_cannot_replace_business_evidence(store, section, query):
    path = section + "/Columns/copy.md"
    raw = _site_record(section, "archive/52.html", query, "错误转载值")
    store.activate(store.stage(1, {path: raw}), 1)
    index = DatabaseIndex(config_for(store).materials)
    assert "错误转载值" not in str(index.search(section, query))
    doc = next(d for d in index._current_snapshot().documents if d.relative_path == path)
    assert not retrieval.hybrid_hits([doc], _prepare_query(query), [], {path: 1.0})
    store.restrict({P: "产品撤回", S: "政策变更"})
    assert "错误转载值" not in str(index.search(section, query))


def test_hotline_requires_a_complete_current_homepage_field_even_with_vectors(store, monkeypatch):
    path = "SocialMedia/OfficialChannels.md"
    seed = (Path(__file__).parents[2] / "vastarmorai-materials" / path).read_text(encoding="utf-8")
    line, = (line.removeprefix("- ") for line in seed.splitlines() if line.startswith("- 官网页脚服务热线"))
    old = line.split("：")[1]
    current = old[:-1] + str((int(old[-1]) + 1) % 10)
    body = seed.replace(old, current)
    duplicate = _site_record("SocialMedia", "archive/old.html", "客服电话", line)
    store.activate(store.stage(1, {path: body, "SocialMedia/Columns/old.md": duplicate}), 1)
    settings = replace(config_for(store).materials, embedding=embedding_settings(store))
    index = DatabaseIndex(settings)
    ready_cache(store, index)
    monkeypatch.setattr(database_index, "request_embeddings", lambda *_a, **_kw: pytest.fail("不应扩展电话来源"))
    result = index.search("SocialMedia", "客服电话")
    assert current in result["results"][0]["content"] and old not in str(result)
    tiny = DatabaseIndex(replace(settings, per_result_character_limit=len(line) - 1))
    short = tiny.search("SocialMedia", "客服电话")
    assert short["truncated"] and short["results"][0]["content"] == ""
    assert not short["evidenceScopes"][0]["returned"]
    store.restrict({path: "页脚变化"})
    limited = index.search("SocialMedia", "服务热线")
    assert limited["responseMode"] == "source_unverified" and "web_search" not in str(limited)
    assert old not in str(limited) and current not in str(limited)


@pytest.mark.parametrize("value", [
    "400-***-1234", "400-", "维护至2027年", "400-123-4567 / 800-123-4567",
    "400-123-4567\n官网页脚服务热线：800-123-4567",
])
def test_invalid_legacy_hotlines_are_unavailable_and_not_searchable(store, value):
    path = "SocialMedia/OfficialChannels.md"
    seed = (Path(__file__).parents[2] / "vastarmorai-materials" / path).read_text(encoding="utf-8")
    line, = (line for line in seed.splitlines() if line.startswith("- 官网页脚服务热线"))
    raw = seed.replace(line, "官网页脚服务热线：" + value)
    store.activate(store.stage(1, {path: raw}), 1)
    index = DatabaseIndex(config_for(store).materials)
    result = index.search("SocialMedia", "官网号码")
    assert result["responseMode"] == "source_unverified" and not result["results"][0]["content"]
    doc = next(doc for doc in index._current_snapshot().documents if doc.relative_path == path)
    assert "官网页脚服务热线" not in doc.body
    assert all("官网页脚服务热线" not in prompt for _, prompt in retrieval.document_keys(doc))


@pytest.mark.parametrize("section", ["AboutVASTARMOR", "Products", "SocialMedia"])
def test_event_board_names_bind_to_events_but_never_to_business_facts(store, section):
    path, other = section + "/Columns/event.md", section + "/Columns/other.md"
    article = _site_record(section, "expo/1.html", "RX 9070 XT 线下体验日", "活动地点是星河展馆。", column="体验活动")
    different = article.replace("9070", "9060").replace("星河", "海滨").replace("1.html", "2.html")
    store.activate(store.stage(1, {path: article, other: different}), 1)
    index = DatabaseIndex(config_for(store).materials)
    question = "RX 9070 XT 线下体验日在哪里举行？"
    result = index.search(section, question)["results"]
    assert [entry["relativePath"] for entry in result] == [path]
    assert "星河展馆" in result[0]["content"]
    documents = [doc for doc in index._current_snapshot().documents if doc.category == section]
    scores = {path: 1.0, other: 1.0}
    query = _prepare_query(question)
    lexical = index._rank_single(index._current_snapshot(), documents, query)
    assert retrieval.hybrid_hits(documents, query, lexical, scores) == lexical
    assert all(hit.document.relative_path != other for hit in lexical)
    broad = retrieval.hybrid_hits(documents, _prepare_query("体验活动地点"), [], scores)
    assert {hit.document.relative_path for hit in broad} == {path, other}
    for topic in ("显卡尺寸", "产品参数", "驱动版本", "质保政策", "风扇数量"):
        assert "星河展馆" not in str(index.search(section, "RX 9070 XT 线下体验日 " + topic))
        assert not retrieval.hybrid_hits(documents, _prepare_query("线下体验日 " + topic), [], scores)
    store.restrict({path: "活动撤回"})
    blocked = index.search(section, question)
    assert blocked["responseMode"] == "source_unverified" and "星河展馆" not in str(blocked)


def test_album_entrance_uses_only_the_confirmed_current_navigation(store):
    path = "SocialMedia/index.md"
    url = "https://mp.weixin.qq.com/mp/appmsgalbum?__biz=ABC%3D%3D&action=getalbum&album_id="
    first, video, latest = url + "123", url + "456", url + "789"
    raw = store.snapshot().documents[S].replace("ServiceSupport", "SocialMedia").replace("warranty_policy", "catalog")
    raw = raw.replace(URL, "https://www.vastarmor.com.cn/").replace("显卡质保政策旧标题", "社群媒体")
    raw = raw.replace('["https://example.com/旧链接"]', json.dumps([video, first]))
    raw = raw.replace("质保旧期限。", f"- [产品评测]({first})\n- [产品视频]({video})")
    article = _site_record("SocialMedia", "blog/1.html", "产品评测专辑入口", f"旧入口 {first}")
    store.activate(store.stage(1, {path: raw, "SocialMedia/Columns/card.md": article}), 1)
    index = DatabaseIndex(config_for(store).materials)
    request = "官方微信 产品评测 入口"
    assert index.search("SocialMedia", request)["results"][0]["relatedUrls"] == [first]
    assert index.search("SocialMedia", "最新产品评测专辑入口")["results"][0]["relatedUrls"] == [first]
    assert index.search("SocialMedia", "最新产品视频专辑入口")["results"][0]["relatedUrls"] == [video]
    for query in ("官网最新新闻文章", "最新一篇的链接", "最新文章"):
        assert not wechat.latest_request(query)
    for query in ("官方微信最新文章", "微信专辑最新一篇的链接"):
        assert "请指定" in index.search("SocialMedia", query)["safeAnswer"]
    store.activate(store.stage(2, {path: raw.replace(first, latest)}), 2)
    current = index.search("SocialMedia", request)
    assert current["results"][0]["relatedUrls"] == [latest] and first not in str(current)
    assert index.search("SocialMedia", "微信 产品视频 入口")["results"][0]["relatedUrls"] == [video]
    assert index.search("SocialMedia", "官网产品评测和产品视频专辑入口")["results"][0]["relatedUrls"] == [latest, video]
    store.restrict({path: "导航关联已撤销"})
    for version in (3, 2):
        result = index.search("SocialMedia", request)
        assert result["materialsVersion"] == version and result["responseMode"] == "source_unverified"
        assert latest not in str(result) and first not in str(result) and video not in str(result)
        if version == 3:
            store.rollback()


def test_hybrid_unavailability_keeps_lexical_results_and_respects_restrictions(store, monkeypatch):
    settings = embedding_settings(store)
    index = DatabaseIndex(replace(config_for(store).materials, embedding=settings))
    baseline = index.search("Products", "显卡尺寸")
    assert baseline["results"]
    calls = []

    def unavailable(settings, prompts, *, timeout):
        calls.append(prompts)
        raise TimeoutError

    monkeypatch.setattr(database_index, "request_embeddings", unavailable)
    assert index.search("Products", "显卡尺寸") == baseline
    assert not calls
    ready_cache(store, index)
    assert index.search("Products", "显卡尺寸") == baseline
    assert len(calls) == 1
    index.search("Products", "AH-TEST 显卡尺寸")
    store.restrict({P: "待核验"})
    assert not index.search("Products", "AH-TEST")["results"][0]["content"]
    index.search("Products", "显卡尺寸")
    assert len(calls) == 1


def test_managed_index_refuses_another_database_with_the_same_version(store):
    index = DatabaseIndex(config_for(store).materials)
    assert index.search("Products", "AH-TEST")["results"]
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute("UPDATE publication SET uuid=?", ("0" * 32,))
    with pytest.raises(RuntimeError, match="已被替换"):
        index.search("Products", "AH-TEST")


def test_restricted_product_also_invalidates_its_catalog_row(store):
    index = DatabaseIndex(config_for(store).materials)
    raw = store.snapshot().documents[P].replace("product_detail", "catalog")
    version = store.stage(1, {"Products/index.md": raw + "\n[旧标题](card.md)"})
    store.activate(version, 1)
    assert "999mm" in index.search("Products", "")["results"][0]["content"]
    store.restrict({P: "规格已更新"})
    for query in ("", "AH-TEST", "产品目录"):
        result = index.search("Products", query)
        assert result["results"]
        assert all(not item["content"] and not item["excerpt"] for item in result["results"])
        assert "旧标题" not in json.dumps(result, ensure_ascii=False)


def test_real_product_colour_and_derived_driver_identity_follow_restrictions(store):
    seed = Path(__file__).resolve().parents[2] / "vastarmorai-materials"
    product = "Products/GraphicsCards/Alloy/product40-1.md"
    driver = "ServiceSupport/DriverDownload/064-AH-9070GRE12TCPR3RJ.md"
    sku = "AH-9070GRE12TCPR3RJ"
    version = store.stage(1, {path: (seed / path).read_text(encoding="utf-8") for path in (product, driver)})
    store.activate(version, 1)
    index = DatabaseIndex(config_for(store).materials)
    verified = index.search("Products", sku + " 颜色")["results"][0]
    assert "黑色" in verified["content"]
    driver_hit = index.search("ServiceSupport", sku + " 黑色 驱动下载")["results"][0]
    assert driver_hit["identitySourceUrls"] == [verified["sourceUrl"]]

    store.restrict({product: "官网图片更新"})
    restricted = index.search("Products", sku + " 颜色")
    assert restricted["responseMode"] == "source_unverified"
    assert verified["sourceUrl"] in restricted["safeAnswer"]
    encoded = json.dumps(restricted, ensure_ascii=False)
    assert all(token not in encoded for token in ("黑色", "深灰", "1793949648185501.png", "d38f9db8"))
    qualified = index.search("Products", sku + " 黑色")
    assert not qualified["results"] and qualified["responseMode"] == "source_unverified"
    assert not qualified["evidenceScopes"][0]["returned"]
    assert "web_search" not in str(qualified) and "web_open" not in str(qualified)
    driver = index.search("ServiceSupport", sku + " 黑色 驱动下载")
    assert not driver["results"] and driver["responseMode"] == "source_unverified"
    assert "web_search" not in str(driver)
    remaining = index.search("ServiceSupport", sku + " 驱动下载")["results"][0]
    assert remaining["content"] and "identitySourceUrls" not in remaining


def test_invalidated_measurements_persist_until_verified_without_blocking_other_specs(store):
    before = store.snapshot().documents[P]
    for key in ("invalidated_fields", "invalidated_sections"):
        with pytest.raises(ValueError, match=key):
            parse_document(P, before.replace("+++\n", f"+++\n{key} = 1\n", 1))
    reviewed = parse_document(P, before.replace("+++\n", '+++\nimage_transcription_status = "verified"\n', 1)
                              + "\n\n## 介绍图片中的已核验知识\n\n100mm的大直径风扇")
    current = parse_document(P, before)
    missing = invalidated_product_fields(reviewed, current.body, current.metadata)
    assert missing == ["风扇直径"]
    current.metadata["invalidated_fields"] = missing
    assert invalidated_product_fields(current, current.body, current.metadata) == missing
    assert invalidated_product_fields(current, reviewed.body, reviewed.metadata) == []
    restored = current.body + "\n\n## 产品规格\n\n| 风扇尺寸 | 90mm |"
    assert invalidated_product_fields(current, restored, current.metadata) == []


def test_mcp_wire_separates_stale_fields_from_answerable_and_never_recorded_fields(store):
    raw = store.snapshot().documents[P].replace(
        "+++\n", '+++\ninvalidated_fields = ["风扇直径", "外观颜色", "显存大小"]\ninvalidated_sections = ["官网首页介绍"]\n', 1,
    )
    store.activate(store.stage(1, {P: raw}), 1)
    mcp, _ = create_mcp(config_for(store))
    with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:8383") as client:
        headers = _initialize_session(client)

        def ask(query):
            result = _sse_json(client.post("/mcp", headers=headers, json={
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "get_products_info", "arguments": {"query": "AH-TEST " + query}},
            }))["result"]
            assert not result["isError"]
            return result["structuredContent"], result["content"][0]["text"]

        for question in ("风扇直径", "风扇尺寸", "风扇有多大", "风扇多少毫米", "风扇是100mm吗",
                         "风扇是不是 100 MM", "100毫米的风扇吗", "风扇有几厘米", "官网首页介绍", "是黑色吗", "是16GB吗"):
            response, text = ask(question)
            assert response["responseMode"] == "source_unverified"
            assert URL + "card" in response["safeAnswer"] and response["safeAnswer"] in text
            assert response["results"][0]["sourceStatus"] == "changed_unverified"
            assert response["results"][0]["excerpt"] == response["results"][0]["content"] == ""
            assert "100mm" not in text
            assert all(word not in text + json.dumps(response, ensure_ascii=False)
                       for word in ("999mm", "旧链接", "web_search", "web_open"))

        response, text = ask("风扇的直径和显卡尺寸")
        assert response["responseMode"] == "partial_evidence"
        assert "999mm" in response["results"][0]["content"]
        assert {(s["topic"], s["status"], s["returned"]) for s in response["evidenceScopes"]} == {
            ("风扇直径", "unverified", True), ("显卡尺寸", "verified", True),
        }
        assert "web_search" not in text and "web_open" not in text
        assert "unverified 主题仅给可用来源" in text
        response, text = ask("显卡尺寸")
        assert "responseMode" not in response and "999mm" in text and "web_search" not in text
        for question in ("显存延迟", "风扇数量", "风扇温控启停"):
            response, text = ask(question)
            assert "web_search" in response["answerGuidance"] and "web_open" in text
        response, text = ask("显卡尺寸和 AH-ABSENT 显卡尺寸")
        assert any(scope["status"] == "no_results" for scope in response["evidenceScopes"])
        assert "no_results 的缺项" in text and "web_search" in text
        assert client.delete("/mcp", headers=headers).status_code == 200


def test_verified_semantic_result_is_removed_on_revision_change(store, monkeypatch):
    settings = embedding_settings(store)
    index = DatabaseIndex(replace(config_for(store).materials, embedding=settings))
    query = "普通主机机壳里面空间不大，要看看这块卡的尺寸"
    assert index.search("Products", query)["status"] == "no_results"
    vector = ready_cache(store, index)
    monkeypatch.setattr(database_index, "request_embeddings", lambda *args, **kwargs: [vector])
    assert "999mm" in index.search("Products", query)["results"][0]["content"]
    version = store.stage(1, {P: store.snapshot().documents[P].replace("999mm", "888mm")})
    store.activate(version, 1)
    assert index.search("Products", query)["status"] == "no_results"


async def test_revision_retry_shares_probe_and_retains_discarded_attempt(store, monkeypatch, caplog):
    model = replace(embedding_settings(store), parallel=8, worker_port=1235, worker_pid=124, worker_started=11)
    config = config_for(store)
    mcp, index = create_mcp(replace(config, materials=replace(config.materials, embedding=model)))
    vector = ready_cache(store, index)
    monkeypatch.setattr(embedding_client, "check_generation", lambda _: None)
    probes = []

    def probe(*args):
        probes.append(args)
        return 0, 1

    def infer(*args, **kwargs):
        observer = embedding_client._REQUEST_OBSERVER.get()
        observer("sent")
        observer("headers")
        return [vector]

    search = index.search

    def stale_once(*args, **kwargs):
        result = search(*args, **kwargs)
        monkeypatch.setattr(index, "search", search)
        return dict(result, materialsEpoch=result["materialsEpoch"] + 1)

    monkeypatch.setattr(embedding_client, "resident_pressure", probe)
    monkeypatch.setattr(database_index, "request_embeddings", infer)
    monkeypatch.setattr(index, "search", stale_once)
    caplog.set_level(logging.INFO, logger="vastarmorai.mcp")
    await mcp.call_tool("get_products_info", {"query": "普通主机机壳里面空间不大，要看看这块卡的尺寸"})
    rows = {e["event"]: e for row in caplog.records if row.name == "vastarmorai.mcp"
            and (e := json.loads(row.message))["event"].startswith("mcp_semantic")}
    final, stale = rows["mcp_semantic"], rows["mcp_semantic_discarded"]
    assert len(probes) == 1 and final["returnedMatches"] == 1 and "returnedMatches" not in stale
    for key in ("mcpPid", "mcpStarted", "activitySequence", "startedNs"):
        assert final[key] == stale[key]
    initial, retry = stale["calls"][0], final["calls"][0]
    assert initial["probeStatus"] == "busy" and retry["probeStatus"] == "shared" and not retry["probeNs"]
    assert (retry["processing"], retry["deferred"]) == (0, 1)
    assert initial["enteredNs"] <= retry["probeStartNs"] <= retry["probeEndNs"] <= initial["sentNs"]
    for key in ("probeStartNs", "probeEndNs", "probeResult", "budgetStartNs", "originalDeadlineNs", "deadlineNs"):
        assert initial[key] == retry[key]


def test_managed_query_only_scores_eligible_documents(store, monkeypatch):
    raw = store.snapshot().documents[P]
    store.activate(store.stage(1, {
        "Products/list.md": raw.replace(URL + "card", URL + "list").replace("product_detail", "catalog"),
        "Products/driver.md": raw.replace(URL + "card", URL + "driver").replace("product_detail", "driver_entry"),
        "Products/other.md": raw.replace(URL + "card", URL + "other").replace(
            "AH-TEST", "AH-OTHER").replace("显卡尺寸", "建议功率"),
    }), 1)
    index = DatabaseIndex(replace(config_for(store).materials, embedding=embedding_settings(store)))
    vector = ready_cache(store, index)
    assert {P, "Products/list.md", "Products/driver.md", "Products/other.md"} <= index._ready.vectors.keys()
    requests, scored = [], []
    original_scores = retrieval.vector_scores

    def embed(settings, prompts, *, timeout):
        requests.extend(prompts)
        return [vector]

    def score(query, paths, vectors, *, deadline):
        scored.append(list(paths))
        return original_scores(query, scored[-1], vectors, deadline=deadline)

    monkeypatch.setattr(database_index, "request_embeddings", embed)
    monkeypatch.setattr(retrieval, "vector_scores", score)
    assert index.search("Products", "显卡尺寸")["results"]
    assert not index.search("Products", "天气预报")["results"]
    assert requests == [retrieval.query_prompt("显卡尺寸")]
    assert scored == [[P]]


def test_image_and_text_scores_are_qualified_before_website_fusion(store, monkeypatch):
    settings = replace(embedding_settings(store), vision=True, min_similarity=0.73, image_min_similarity=0.52)
    index = DatabaseIndex(replace(config_for(store).materials, embedding=settings))
    query = "普通主机机壳里面空间不大，要看看这块卡的尺寸"
    vector = ready_cache(store, index)
    index._snapshot = replace(index._current_snapshot(), official={P: {}})
    monkeypatch.setattr(database_index, "request_embeddings", lambda *_a, **_kw: [vector])
    text, images = {}, {}
    monkeypatch.setattr(retrieval, "vector_scores", lambda *_a, **_kw: text)
    monkeypatch.setattr(database_index.knowledge_vectors, "official_scores", lambda *_: images)
    for original, image, expected in (
        (0.80, 0.60, 0.80), (0.68, 0.60, 0.60), (0.80, 0.40, 0.80),
        (0.60, 0.40, None), (0.73, 0.52, 0.73), (0.68, 0.52, 0.52), (0.68, None, None),
    ):
        text[P] = original
        images.clear()
        if image is not None:
            images[P] = image
        assert retrieval.qualified_scores(text, {**images, "unrelated": 1}, settings) == (
            {} if expected is None else {P: expected})
        assert bool(index.search("Products", query)["results"]) is (expected is not None)
    assert retrieval.qualified_scores({P: 0.1}, {P: 0}, replace(settings, image_min_similarity=0)) == {P: 0}
    assert not retrieval.qualified_scores({P: 0.1}, {P: 0.6}, replace(settings, image_min_similarity=None))


def test_live_descriptor_cannot_mix_models_or_thresholds_in_a_query(store, monkeypatch):
    settings = replace(embedding_settings(store), query_template="检索《{query}》", min_similarity=0.5)
    descriptor = store.path.with_name("materials-embedding.json")

    def publish(service):
        descriptor.write_text(json.dumps(asdict(service)), encoding="utf-8")

    publish(settings)
    index = DatabaseIndex(replace(config_for(store).materials, embedding=settings, embedding_state=descriptor))
    ready_cache(store, index)
    query = "普通主机机壳里面空间不大，要看看这块卡的尺寸"
    calls = []
    replacement = replace(settings, model="other-encoder")

    def embed(service, prompts, *, timeout):
        assert service.model == settings.model and 0 < timeout <= 0.250
        calls.extend(prompts)
        if len(calls) == 3:
            publish(replacement)
        return [retrieval.checked_vector([3, 4])]

    monkeypatch.setattr(database_index, "request_embeddings", embed)
    assert "999mm" in index.search("Products", query)["results"][0]["content"]
    assert calls == ["检索《普通主机机壳里面空间不大,要看看这块卡的尺寸》"]
    # A threshold change reuses the vectors but affects the next query.
    publish(replace(settings, min_similarity=0.7))
    assert index.search("Products", query)["status"] == "no_results"
    publish(settings)
    # The old response is discarded if a same-width model takes over mid-query.
    assert index.search("Products", query)["status"] == "no_results"
    assert index.search("Products", query)["status"] == "no_results"
    assert len(calls) == 3
    index.refresh_if_changed()
    assert index._ready is None


async def test_parallel_follows_live_descriptor_and_only_semantic_queries_count(store, monkeypatch, caplog):
    descriptor = store.path.with_name("materials-embedding.json")
    settings = replace(embedding_settings(store), parallel=8, query_batch_tokens=32768)
    descriptor.write_text(json.dumps(asdict(settings)), encoding="utf-8")
    config = config_for(store)
    config = replace(config, materials=replace(config.materials, embedding=settings, embedding_state=descriptor))
    mcp, index = create_mcp(config)
    vector = ready_cache(store, index)
    release = Event()

    def embed(service, prompts, *, timeout):
        assert service == settings and 0 < timeout <= 0.25
        assert release.wait(5)
        return [vector] * len(prompts)

    monkeypatch.setattr(database_index, "request_embeddings", embed)
    transport = httpx.ASGITransport(app=mcp.streamable_http_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8383") as client:
        async def activity():
            return (await client.get("/health/activity")).json()

        await mcp.call_tool("get_products_info", {"query": ""})
        assert not (await activity())["embeddingEvents"]
        query = "普通主机机壳里面空间不大，要看看这块卡的尺寸"
        tasks = [asyncio.create_task(mcp.call_tool("get_products_info", {"query": query})) for _ in range(8)]
        try:
            async with asyncio.timeout(3):
                while (sample := await activity())["embeddingDemand"] != 8:
                    await asyncio.sleep(0.005)
            assert [e[2] for e in sample["embeddingEvents"]] == list(range(1, 9))
            assert sample["active"] == 8
            assert sample["embeddingWaiting"] == 8
        finally:
            release.set()
            await asyncio.gather(*tasks)
        done = await activity()
        assert done["embeddingDemand"] == done["embeddingWaiting"] == 0
        assert [e[2] for e in done["embeddingEvents"][8:]] == list(range(7, -1, -1))

        # A replacement with a different width reuses the same vector cache.
        settings = replace(settings, parallel=2, pid=456)
        descriptor.write_text(json.dumps(asdict(settings)), encoding="utf-8")
        index.refresh_if_changed()
        assert index._ready is not None
        caplog.set_level(logging.INFO, logger="vastarmorai.mcp")
        await mcp.call_tool("get_products_info", {"query": query})
        assert mcp.search_limiter.total_tokens == 2
        assert retrieval.model_key(settings) == index._ready.model

        def fail(*args, **kwargs):
            raise TimeoutError

        monkeypatch.setattr(database_index, "request_embeddings", fail)
        await mcp.call_tool("get_products_info", {"query": query})
        assert (await activity())["embeddingDemand"] == 0
        descriptor.write_text("{}", encoding="utf-8")
        index.refresh_if_changed()
        await mcp.call_tool("get_products_info", {"query": query})
        assert mcp.search_limiter.total_tokens == 4
        success, timeout, skipped = [event for row in caplog.records if row.name == "vastarmorai.mcp"
                                     and (event := json.loads(row.message))["event"] == "mcp_semantic"]
        assert success["status"] == "scored" and success["scored"] == success["matches"] == success["resultCount"] == 1
        assert success["returnedMatches"] == 1
        assert success["mcpPid"] > 0 and success["mcpStarted"] > 0
        call, = success["calls"]
        assert call["pid"] == 456 and call["status"] == "ok"
        assert success["startedNs"] <= call["enteredNs"] <= call["endedNs"] <= call["scoredNs"] <= success["endedNs"]
        assert timeout["status"] == "timeout" and not timeout["scored"]
        assert skipped["status"] == "skipped" and not skipped["calls"]
        assert query not in caplog.text and settings.api_key_file not in caplog.text


def test_prepared_rollback_is_bound_to_operation_and_promoted_without_reparse(store, monkeypatch):
    index = DatabaseIndex(config_for(store).materials)
    version = store.stage(1, {S: store.snapshot().documents[S].replace("旧期限", "新期限")})
    store.activate(version, 1)
    store.prepare_rollback(1)
    index.refresh_if_changed()
    health = index.health()
    assert health["materialsVersion"] == version and health["materialsPrepared"] == 1
    assert (health["materialsUuid"], health["materialsOperation"], health["materialsEpoch"]) == (
        store.head().uuid, store.head().operation, store.head().epoch)
    store.discard(1)
    store.prepare_rollback(1)
    assert index.health()["materialsPrepared"] is None
    index.refresh_if_changed()
    assert index.health()["materialsOperation"] != health["materialsOperation"]
    store.activate(1, version)
    monkeypatch.setattr(database_index, "build_snapshot", lambda *_: pytest.fail("unnecessary rebuild"))
    assert "旧期限" in index.search("ServiceSupport", "质保")["results"][0]["content"]


def test_vector_cache_is_disposable_even_after_loading(store, monkeypatch):
    settings = embedding_settings(store)
    index = DatabaseIndex(replace(config_for(store).materials, embedding=settings))
    ready_cache(store, index)
    monkeypatch.setattr(database_index, "request_embeddings", lambda *_a, **_kw: pytest.fail("stale cache"))
    vector_store.cache_path(store.path).unlink()
    assert index.search("Products", "显卡尺寸")["results"]
    index.refresh_if_changed()
    assert not index._ready


@pytest.mark.parametrize("filter_time,expected", [(0, [0.25, 0.10]), (0.02, [0.23, 0.06]), (0.25, [])])
def test_semantic_deadline_shared_across_scopes(store, monkeypatch, filter_time, expected):
    from vastarmorai_mcp_materials import materials, records
    settings = embedding_settings(store)
    index = DatabaseIndex(replace(config_for(store).materials, embedding=settings))
    vector = ready_cache(store, index)
    snapshot = index._current_snapshot()
    candidates = [doc for doc in snapshot.documents if doc.relative_path == P]
    scope = materials._prepare_query("显卡尺寸")
    now = [100.0]
    calls = []
    is_catalog = materials._is_catalog

    def classify(doc):
        now[0] += filter_time
        return is_catalog(doc)

    def generate(*args, timeout):
        calls.append(timeout)
        now[0] += 0.15
        return [vector]

    monkeypatch.setattr(records, "monotonic", lambda: now[0])
    monkeypatch.setattr(materials, "_is_catalog", classify)
    monkeypatch.setattr(database_index, "time", type("Clock", (), {"monotonic": lambda: now[0]}))
    monkeypatch.setattr(retrieval, "time", database_index.time)
    monkeypatch.setattr(semantic_activity, "time", database_index.time)
    monkeypatch.setattr(database_index, "request_embeddings", generate)
    for _ in range(3):
        index._rank_single(snapshot, candidates, replace(scope))
    assert calls == pytest.approx(expected)


@pytest.mark.parametrize("busy,elapsed,expected", [
    (True, .35, "scored"), (False, .35, "timeout"), (True, 2.01, "timeout"),
])
def test_busy_website_search_shares_extended_deadline_through_ranking(store, monkeypatch, busy, elapsed, expected):
    model = replace(embedding_settings(store), parallel=8, worker_port=1235, worker_pid=124, worker_started=11)
    index = DatabaseIndex(replace(config_for(store).materials, embedding=model))
    vector = ready_cache(store, index)
    now = 100.0
    clock = SimpleNamespace(monotonic=lambda: now, monotonic_ns=lambda: int(now * 1e9))
    monkeypatch.setattr(records, "monotonic", clock.monotonic)
    for module in (retrieval, database_index, semantic_activity):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(embedding_client, "check_generation", lambda _: None)
    monkeypatch.setattr(embedding_client, "resident_pressure", lambda *_: (int(busy), 0))

    def send(settings, prompts, *, timeout):
        nonlocal now
        assert timeout == (2 if busy else .25)
        now += elapsed
        return [vector]

    monkeypatch.setattr(database_index, "request_embeddings", send)
    activity = BusinessActivity(role="embedding")
    with semantic_activity.capture(activity) as trace:
        result = index.search("Products", "普通主机机壳里面空间不大，要看看这块卡的尺寸")
    report = trace.report(result["results"])
    assert report["status"] == expected
    assert report["scored"] == report["returnedMatches"] == int(expected == "scored")
    assert not activity.snapshot()["embeddingWaiting"] and not activity.snapshot()["embeddingDemand"]


@pytest.mark.parametrize(("name", "kind"), [("产品评测", "product_review"), ("产品视频", "product_video")])
@pytest.mark.parametrize("native_date", ["neither", "catalog", "article"])
def test_latest_album_uses_every_dated_entry_and_not_top_k(store, monkeypatch, name, kind, native_date):
    root = "https://mp.weixin.qq.com/mp/appmsgalbum?__biz=ABC%3D%3D&action=getalbum&album_id=123"
    urls = [f"https://mp.weixin.qq.com/s?__biz=ABC%3D%3D&mid={n}&idx=1&sn={'a' * 32}" for n in range(1, 9)]
    path = "SocialMedia/Album/index.md"
    leaf = "ServiceSupport/shared.md"
    template = store.snapshot().documents[S]

    def record(page_type, url, links, title, body):
        raw = template.replace("ServiceSupport", "SocialMedia").replace("warranty_policy", page_type)
        raw = raw.replace(URL, url).replace('["https://example.com/旧链接"]', json.dumps(links))
        return raw.replace("显卡质保政策旧标题", title).replace("质保旧期限。", body)

    menu = record("catalog", "https://www.vastarmor.com.cn/", [root], "社群媒体", f"- [{name}]({root})")
    rows = [f"- 2026-03-0{min(i, 6)} [第{i}篇]({url})" for i, url in enumerate(urls, 1)]
    album = record(kind + "_catalog", root, urls, name, "\n".join(rows)).replace("2026-03-02", "2025-12-02")
    article = record("technical_support_article", urls[-1] + "&extra=1", [], "第8篇", "仅已核验正文")
    article = article.replace("SocialMedia", "ServiceSupport").replace(
        "+++\n", '+++\nwechat_categories = ["SocialMedia", "ServiceSupport"]\npublished_date = "2026-03-06"\n', 1,
    )
    if native_date == "catalog":
        album = album.replace('verified_at = "2026-08-15"', 'verified_at = 2026-08-15')
    elif native_date == "article":
        article = article.replace('verified_at = "2026-08-15"', 'verified_at = 2026-08-15').replace(
            'published_date = "2026-03-06"', 'published_date = 2026-03-06',
        )
    store.activate(store.stage(1, {"SocialMedia/index.md": menu, leaf: article, path: album}), 1)
    index = DatabaseIndex(config_for(store).materials)
    monkeypatch.setattr(index, "_rank_single", lambda *_: pytest.fail("latest must bypass lexical and hybrid ranking"))
    query = f"官方微信 {name} 最新一篇文章 正文 核验日期"

    link = f"官方微信{name}专辑最新一篇文章的链接"

    def search(text=query):
        return index.search("SocialMedia", text, limit=1)

    tied = search()
    assert tied["responseMode"] == "source_unverified"
    assert "3 条" in tied["safeAnswer"] and "无法确认唯一" in tied["safeAnswer"]
    assert tied["results"][0]["relatedUrls"] == urls[-3:]
    assert "仅已核验正文" not in str(tied) and "第1篇" not in str(tied)
    prior = search("2025 年" + query)
    assert "2025-12-02" in prior["safeAnswer"] and prior["results"][0]["relatedUrls"] == [urls[1]]
    for period in ("2024年", "2025 至 2026 年", "2025年以前", "去年", "2026-04", "2026年3月"):
        assert not search(period + query)["results"]
    for text in (link, f"{name}专辑最新一篇的链接", f"{name}合集最新文章"):
        assert search(text)["safeAnswer"] == tied["safeAnswer"]
    if name == "产品视频":
        for text in ("产品视频专辑最新视频链接", "产品视频专辑中最新上传的视频链接", "产品视频专辑最近发布的链接"):
            assert search(text)["safeAnswer"] == tied["safeAnswer"]
    unique = album.replace("2026-03-06", "2026-03-05", 2)
    store.activate(store.stage(2, {path: unique}), 2)
    verified = search(link)
    assert "仅已核验正文" in verified["results"][0]["content"]
    assert verified["results"][0]["publishedDate"] == "2026-03-06"
    assert "专辑入口只原样引用" not in verified["answerGuidance"]
    for qualifier in ("合金系列", "星空", "16GB", "白色", "RX 9070 XT", "9070", "AH-TEST", "eGPU Dock"):
        scoped = search(f"微信{name}专辑最新一篇{qualifier}文章")
        assert scoped["responseMode"] == "source_unverified" and not scoped["results"]
        assert "限定范围" in scoped["safeAnswer"]
        assert "仅已核验正文" not in str(scoped) and urls[-1] not in str(scoped)
    if name == "产品视频":
        assert "限定范围" in search("产品视频专辑中最新上传的白色合金视频链接")["safeAnswer"]
        assert search("产品视频专辑最新视频链接")["results"] == verified["results"]
    store.activate(store.stage(3, {leaf: article}, sources={leaf: {"warning": "正文未能复核"}}), 3)
    stale = search()
    assert "本轮未重新核验正文" in stale["safeAnswer"] and "仅已核验正文" not in str(stale)
    assert urls[-1] in search(link)["safeAnswer"]
    store.activate(store.stage(4, {path: unique}, sources={path: {"warning": "目录访问受限"}}), 4)
    assert not search()["results"] and "无法确认" in search()["safeAnswer"]
    assert not search(link)["results"] and urls[-1] not in search(link)["safeAnswer"]
    store.activate(store.stage(5, {path: unique.replace("2026-03-01", "未知日期")}), 5)
    assert not search()["results"]
    store.activate(store.stage(6, {path: None}), 6)
    assert not search()["results"] and "仅已核验正文" not in str(search())
    store.activate(store.stage(7, {path: unique, leaf: article}), 7)
    store.restrict({leaf: "撤销"})
    assert not search()["results"] and "仅已核验正文" not in str(search())


def test_wallpaper_filters_join_to_verified_downloads_before_ranking(store, monkeypatch):
    template = store.snapshot().documents[S]
    root = "https://www.vastarmor.com.cn/wallpaper/"

    def record(page_type, title, body, url=root):
        return (template.replace("warranty_policy", page_type).replace("显卡质保政策旧标题", title)
                .replace(URL, url).replace("质保旧期限。", body))

    def card(title):
        return record("wallpaper", title, f"官网条目名称：{title}。\n\n- [官网标注 2048*1080]({root}image.jpg)")

    leaf = "ServiceSupport/b.md"
    docs = {
        "ServiceSupport/a.md": card("合金1"), leaf: card("合金2"),
        "ServiceSupport/c.md": card("星空2"), "ServiceSupport/d.md": card("瀚铠2"),
        "ServiceSupport/e.md": card("合金3"),
        "ServiceSupport/list.md": record("wallpaper_catalog", "高清壁纸 第 1 页", "- 合金1\n- 星空2"),
        "ServiceSupport/other.md": record("user_manual", "说明书", "瀚铠 壁纸下载 分辨率"),
    }
    for index, (field, name, page, entries) in enumerate((
        ("分类", "合金", 1, "- 合金1"), ("分类", "合金", 2, "- 合金2"),
        ("分类", "星空", 1, "- 星空2"), ("分类", "瀚铠", 1, "- 瀚铠2"),
        ("日期", "2025", 1, "- 合金2\n- 星空2"), ("日期", "2024", 1, "- 合金1"),
    )):
        docs[f"ServiceSupport/{index}.md"] = record(
            "wallpaper_filter_catalog", f"高清壁纸 {field} {name} 第 {page} 页", entries,
            root + ("?ext_type=" if field == "分类" else "?ext_date=") + name,
        )
    store.activate(store.stage(1, docs), 1)
    index = DatabaseIndex(config_for(store).materials)
    monkeypatch.setattr(index, "_rank_single", lambda *_: pytest.fail("should join the download entries directly"))

    def search(query):
        return index.search("ServiceSupport", query)

    for query in ("瀚铠 合金 壁纸 分辨率", "Wallpapers 高清壁纸 合金 Alloy 下载", "合金壁纸 4K",
                  "合金 壁纸 2048*1080", "合金壁纸 16:9", "合金壁纸 16：10"):
        response = search(query)
        assert [row["title"] for row in response["results"]] == ["合金1", "合金2"]
        assert all("官网标注 2048*1080" in row["content"] for row in response["results"])
        assert "实际像素" in response["answerGuidance"] and "1152" not in str(response)
    assert {row["pageType"] for row in search("壁纸下载 分辨率")["results"]} == {"wallpaper"}
    assert {row["pageType"] for row in search("合金壁纸目录")["results"]} == {"wallpaper_filter_catalog"}
    assert [row["title"] for row in search("2025年瀚铠合金壁纸")["results"]] == ["合金2"]
    assert [row["title"] for row in search("2025年合金壁纸目录")["results"]] == ["合金2"]
    assert not search("2023年合金壁纸目录")["results"]
    assert {row["title"] for row in search("2024年和2025年合金壁纸目录")["results"]} == {"合金1", "合金2"}
    for text in ("2024年和2025年壁纸目录", "2024 年与 2025 年的壁纸目录", "2024、2025壁纸目录"):
        assert {row["title"] for row in search(text)["results"]} == {
            "高清壁纸 日期 2024 第 1 页", "高清壁纸 日期 2025 第 1 页",
        }
    assert {row["title"] for row in search("2025年瀚铠官网有哪些壁纸")["results"]} == {"合金2", "星空2"}
    assert {row["title"] for row in search("瀚铠官网有哪些壁纸")["results"]} == {
        "合金1", "合金2", "合金3", "星空2", "瀚铠2",
    }
    for query in ("瀚铠极光壁纸", "瀚铠极光系列高清壁纸", "瀚铠壁纸分类：极光", "瀚铠极光系列的壁纸", "极光的高清壁纸"):
        assert not search(query)["results"]
    for query in ("瀚铠分类壁纸", "瀚铠2 壁纸", "壁纸 分类：瀚铠", "瀚铠壁纸第2张"):
        assert [row["title"] for row in search(query)["results"]] == ["瀚铠2"]
    assert [row["title"] for row in search("星空壁纸第2张")["results"]] == ["星空2"]
    assert [row["title"] for row in search("合金壁纸第二张4K下载")["results"]] == ["合金2"]
    assert not search("合金壁纸3")["results"] and not search("超合金壁纸")["results"]
    store.restrict({leaf: "原件已撤销"})
    blocked = search("合金2壁纸分辨率")
    assert blocked["responseMode"] == "source_unverified" and "2048*1080" not in str(blocked)
