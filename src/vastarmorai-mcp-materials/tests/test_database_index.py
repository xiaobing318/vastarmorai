"""Exercise the managed MCP reader against a real, isolated materials database."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
import json
from pathlib import Path
import sqlite3
from threading import Event
import time

import pytest
from starlette.testclient import TestClient

from vastarmorai_mcp_materials import database_index, retrieval, vector_store
from vastarmorai_mcp_materials.config import EmbeddingSettings, load_server_config
from vastarmorai_mcp_materials.database_index import DatabaseIndex
from vastarmorai_mcp_materials.materials import invalidated_product_fields, parse_document
from vastarmorai_mcp_materials.server import create_mcp
from vastarmorai_service_manager.materials_sync import vector_cache
from vastarmorai_service_manager.materials_sync.repository import Repository

from .helpers import make_config, write_material
from .test_mcp_server import _initialize_session, _sse_json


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
    assert "warnings" not in index.search("Products", "AH-TEST")
    store.refresh(1, sources={S: {}}, assets={})
    assert "warnings" not in index.search("ServiceSupport", "质保")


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
    vector_cache.finish(path, target, generation)
    index.refresh_if_changed()
    assert index._ready
    return vector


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
    assert not index.search("Products", sku + " 黑色")["results"]
    assert not index.search("ServiceSupport", sku + " 黑色 驱动下载")["results"]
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
    monkeypatch.setattr(database_index, "request_embeddings", generate)
    for _ in range(3):
        index._rank_single(snapshot, candidates, replace(scope))
    assert calls == pytest.approx(expected)
