"""An attachment has a stable physical position, separate from its review decision."""

import asyncio
import json
import struct

import pytest

from tests.review_responses import response
from tests.fixtures.manual_inputs import _picture, _record
from tests.fixtures.website_review import (
    BRAND, CURRENT, IMAGE, KEY, MODEL, _body, _copy, _export, _image, _legacy_publish, _prepare, _publish,
    _request, _run, site,
)
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from tests.fixtures.worksheets import workbook
from tests.fixtures.website_worker import Publisher
from vastarmorai_service_manager.materials_sync import (
    adapters, knowledge_images, knowledge_understand, official_store, official_understanding, reviews,
)
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments


def test_ocr_raster_uses_same_visible_pixels_as_blind_review():
    data = _picture("JPEG")
    from PySide6.QtGui import QImage

    exif = b"Exif\0\0II" + struct.pack("<HIHHHIHI", 42, 8, 1, 0x112, 3, 1, 6, 0) + bytes(2)
    rotated = data[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + data[2:]
    for name, original in (("a.jpg", rotated), ("b.png", _record(_picture(width=2120)))):
        raster = knowledge_images.raster(original)
        assert raster == next(iter_fragments(name, original))["image"]
        assert b"Records" not in raster
        image = QImage.fromData(raster)
        if name.endswith(".png"):
            assert image.width() == 1536 and image.pixelColor(0, 0).name() == "#ffffff"
        else:
            assert image.size().toTuple() == (20, 30)


def test_late_ocr_reopens_only_the_same_original_for_review(site):
    repo, _ = site
    _copy(repo, location="图片 总览", name="poster.png")
    assert not official_store.pending(repo, "test-reader")[1]
    _image(repo, CURRENT)
    revision, paths = official_store.pending(repo, "test-reader")
    assert paths == [KEY]
    record = official_store.read(repo, KEY, revision, review=True)
    part, = record["supplement"]["fragments"]
    assert reviews.attachment_candidates(record, part) == [CURRENT]
    for fields in ({"url": ORIGIN + "/other.png"}, {"sha256": "b" * 64}, {"location": "图片 局部 0,0,42,42"},
                   {"visual": False}, {"safety": "blocked"}):
        assert not reviews.attachment_candidates(record, {**part, **fields})
    _copy(repo, CURRENT, location=part["location"], name=part["name"])
    assert not official_store.pending(repo, "test-reader")[1]
    assert CURRENT in _body(repo) and not repo.sources()[KEY].get("reviewedFacts")


async def test_supplement_preserves_the_original_proof_and_only_reviews_the_transcription(site):
    repo, pages = site
    pages[IMAGE] = _picture()
    await asyncio.to_thread(_run, repo)
    first = "张贴时间为周一"
    second = "团体访客须预约"
    _copy(repo, first, location="图片 总览", name="poster.png")
    pending = [first, second]

    async def answer(operation):
        if operation.purpose == "verify":
            return json.dumps({"blocked": False, "facts": [pending[0]]})
        payload = json.loads(operation.keywords["prompt"].splitlines()[-1])
        assert payload["候选"] == {"0": pending.pop(0)}
        return response((0, 0))

    await _approve_copy(repo, KEY, answer)
    previous, = repo.sources()[KEY]["reviewedFacts"]
    item = reviews.next_image(repo, MODEL)
    reviews.submit_image(repo, item, MODEL, second)
    revision = repo.head().revision
    record = official_store.read(repo, KEY, revision, review=True)
    draft = record["supplement"] | {"_supplement": [1]}
    await official_understanding._review(repo, record, MODEL, answer, draft, lambda: None)
    ready = {k: v for k, v in draft.items() if not k.startswith("_")}
    official_store.publish(repo, Publisher(repo), revision, {KEY: ready},
                           lambda: False, proofs={KEY: set(draft["_proofs"])})
    original, added = repo.sources()[KEY]["reviewedFacts"]
    assert previous == original and added["text"] == second and not pending
    assert not official_store.pending(repo, "test-reader")[1]


def test_ocr_rejection_is_rechecked_before_queuing_automatic_review(site):
    repo, _ = site
    _image(repo, CURRENT)
    proposal, = reviews.listing(repo)["items"]
    _publish(repo, _request(repo, "reject", proposal["id"]))
    _copy(repo, location="图片 总览", name="poster.png")
    assert not official_store.pending(repo, "test-reader")[1]
    assert not official_store.read(repo, KEY, repo.head().revision, review=True)["supplement"]


def test_workbook_scope_and_value_cell_bind_the_candidate(site):
    repo, _ = site
    path = "Products/AH-01.md"
    url = ORIGIN + "/static/upload/board.xlsx"
    facts = {"skus": ["AH-01"], "downloads": [["产品参数", url]]}
    record = adapters.Record(path, ORIGIN + "/Alloy/01.html", "产品", "product_detail",
                             "# 产品\n\n- 产品编号：AH-01", "product_detail:01", ".product",
                             facts=facts, asset_urls=(url,))
    data = workbook(code="AH-01 短背板")
    _prepare(repo, [record], data)
    source = official_store.read(repo, path, repo.head().revision, review=True)
    fragment, = iter_fragments("board.xlsx", data)
    part = dict(fragment, url=url, sha256=source["links"][url], name="board.xlsx", visual=False)
    candidate, = reviews.attachment_candidates(source, part)
    assert "AH-01" in candidate and "短背板" in candidate and "涡轮散热" in candidate
    for fields in ({"location": "工作表 参数2"}, {"text": part["text"].replace("B7=", "B17=")},
                   {"sha256": "a" * 64}, {"url": IMAGE}):
        assert not reviews.attachment_candidates(source, {**part, **fields})
    assert "涡轮散热" not in _body(repo, path)

    _copy(repo, path=path, url=url, name=part["name"], location=part["location"],
          text=part["text"], visual=False, safety="blocked")
    held, = [r for r in reviews.listing(repo)["items"] if r["path"] == path]
    assert held["method"] == "xlsx" and held.get("error")
    with pytest.raises(ValueError):
        _publish(repo, _request(repo, "approve", held["id"]))


def test_legacy_manual_worksheet_decision_still_controls_the_qualified_field(site):
    from vastarmorai_service_manager.materials_sync import reviews_cache as cache

    repo, _ = site
    path = "Products/AH-01.md"
    url = ORIGIN + "/static/upload/board.xlsx"
    record = adapters.Record(path, ORIGIN + "/Alloy/01.html", "产品", "product_detail",
                             "# 产品\n\n- 产品编号：AH-01", "product_detail:01", ".product",
                             facts={"skus": ["AH-01"], "downloads": [["产品参数", url]]}, asset_urls=(url,))
    _prepare(repo, [record], workbook(code="AH-01 短背板"))
    row, = reviews.listing(repo)["items"]
    _legacy_publish(repo, _request(repo, "approve", row["id"]))
    source = repo.sources()[path]
    legacy, = source["reviewedFacts"]
    legacy.pop("fieldIndex")
    legacy.pop("manual")
    legacy["claim"] = cache.key(legacy["owner"], legacy["sha256"], legacy["scope"],
                                cache.visual_key(legacy["text"]), legacy["condition"])
    legacy["id"] = cache.key(legacy["input"], legacy["claim"], legacy["model"], legacy["locator"])
    parent = repo.head().active
    repo.activate(repo.stage(parent, {path: repo.snapshot().documents[path]}, sources={path: source}), parent)
    assert legacy["text"] in _body(repo, path)
    item, = reviews.listing(repo)["items"]
    assert item["status"] == "approved" and item["id"] == legacy["id"]
    _publish(repo, _request(repo, "revoke", item["id"]))
    assert legacy["text"] not in _body(repo, path)
    assert {row["status"] for row in reviews.listing(repo)["items"]} == {"revoked"}


def test_unverified_proposal_id_and_display_flag_do_not_publish(site):
    repo, _ = site
    text = "新产品额定压力 10 Pa"
    _copy(repo, text, automatic=[text])
    copy = repo.sources()[KEY]["understanding"]
    row, = reviews.listing(repo)["items"]
    official_store.publish(repo, Publisher(repo), repo.head().revision, {KEY: copy},
                           lambda: False, proofs={KEY: {row["id"]}})
    assert text not in _body(repo) and not repo.sources()[KEY].get("reviewedFacts")
    assert reviews.listing(repo)["items"][0]["status"] == "pending"


async def _approve_copy(repo, path, generate):
    revision = repo.head().revision
    record = official_store.read(repo, path, revision, review=True)
    draft = repo.sources()[path]["understanding"]
    await official_understanding._review(repo, record, MODEL, generate, draft, lambda: None)
    ready = {k: v for k, v in draft.items() if not k.startswith("_")}
    official_store.publish(repo, Publisher(repo), revision, {path: ready}, lambda: False,
                           proofs={path: set(draft.get("_proofs", ()))})


@pytest.mark.parametrize("decision", ["supported", "uncertain", "conflict"])
async def test_same_website_words_do_not_supply_an_ocr_witness(site, decision):
    repo, pages = site
    pages[IMAGE] = _picture()
    await asyncio.to_thread(_run, repo)
    _copy(repo, location="图片 总览", name="poster.png")
    item = reviews.next_image(repo, MODEL)
    reviews.submit_image(repo, item, MODEL, CURRENT)
    calls = []
    witness = "本期品牌愿景"
    assert official_store.pending(repo, "test-reader")[1] == [KEY]

    async def answer(operation):
        calls.append(operation.purpose)
        prompt = operation.keywords["prompt"]
        if operation.purpose == "verify":
            assert operation.keywords["image"] and CURRENT not in prompt
            return json.dumps({"blocked": False, "facts": [witness]})
        assert operation.purpose == "align" and not operation.keywords["image"]
        payload = json.loads(prompt.splitlines()[-1])
        assert payload["候选"] == {"0": CURRENT} and payload["证据"] == {"0": witness}
        operation.effort = "low"
        return response((0, 0, decision))

    await _approve_copy(repo, KEY, answer)
    assert calls == ["verify", "align"]
    assert not official_store.pending(repo, "test-reader")[1]
    reviewed, = reviews.listing(repo)["items"]
    assert reviewed["method"] == "understanding" and reviewed["proof"]["effort"] == "low"
    assert reviewed["proof"]["decision"] == decision
    approved = decision == "supported"
    assert reviewed["status"] == ("approved" if approved else "pending")
    assert _body(repo).count(CURRENT) == 1 + approved
    if approved:
        _publish(repo, _request(repo, "revoke", reviewed["id"]))
        assert _body(repo).count(CURRENT) == 1
        proof, = repo.sources()[KEY]["understanding"]["fragments"][0]["proofs"]
        assert proof["manual"] == "rejected"


async def test_vertical_worksheet_fields_need_individual_numbered_decisions(site):
    repo, _ = site
    path = "Products/AH-01.md"
    url = ORIGIN + "/static/upload/board.xlsx"
    facts = {"skus": ["AH-01", "AH-02"], "downloads": [["产品参数", url]]}
    record = adapters.Record(path, ORIGIN + "/Alloy/01.html", "产品", "product_detail",
                             "# 产品\n\n- 产品编号：AH-01/AH-02", "product_detail:01", ".product",
                             facts=facts, asset_urls=(url,))
    data = workbook(code="AH-01 短背板\nAH-02 长背板")
    _prepare(repo, [record], data)
    fragment, = iter_fragments("board.xlsx", data)
    _copy(repo, path=path, url=url, name="board.xlsx", location=fragment["location"],
          text=fragment["text"], visual=False)
    calls = []

    async def answer(operation):
        calls.append(operation.purpose)
        payload = json.loads(operation.keywords["prompt"].splitlines()[-1])
        assert payload["候选"] == payload["证据"] and payload["原行号"] == [7, 7]
        assert "短背板" in payload["候选"]["0"] and "长背板" in payload["候选"]["1"]
        return response((0, 0, "uncertain"), (1, 1))

    await _approve_copy(repo, path, answer)
    assert calls == ["align"]
    pending, approved = [item for item in reviews.listing(repo)["items"] if item["path"] == path]
    assert pending["scope"] == "AH-01" and pending["status"] == "pending"
    assert approved["scope"] == "AH-02" and approved["status"] == "approved"
    assert approved["proof"]["row"] == 7 and approved["locator"] == "参数1!B7"
    assert "短背板" not in _body(repo, path) and "长背板" in _body(repo, path)


async def test_equal_rows_are_managed_by_physical_position(site):
    repo, _ = site
    path = "ServiceSupport/UserManual/index.md"
    url = ORIGIN + "/static/upload/device.csv"
    record = adapters.Record(path, ORIGIN + "/Manual/", "使用说明", "user_manual", "# 使用说明",
                             "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                             asset_urls=(url,), source_only=True)
    data = ("型号,流量(L/min),状态\n" + "K2,18,正常\n" * 3).encode()
    _prepare(repo, [record], data)
    fragment, = iter_fragments("device.csv", data)
    extracted = knowledge_understand.extract(fragment)
    _copy(repo, *extracted["pending"], path=path, url=url, name="device.csv",
          location=fragment["location"], text=fragment["text"], visual=False, rows=extracted["rows"])

    async def answer(operation):
        payload = json.loads(operation.keywords["prompt"].splitlines()[-1])
        assert payload["原行号"] == [2, 3, 4] and len(set(payload["候选"].values())) == 1
        return response((0, 0, "uncertain"), (1, 1), (2, 2, "uncertain"))

    await _approve_copy(repo, path, answer)
    rows = {r["row"]: r for r in reviews.listing(repo)["items"] if r["path"] == path}
    assert {n: r["status"] for n, r in rows.items()} == {2: "pending", 3: "approved", 4: "pending"}
    assert "流量(L/min)：18" in _body(repo, path) and "原始行 3" in _body(repo, path)
    _publish(repo, _request(repo, "reject", rows[2]["id"]))
    _publish(repo, _request(repo, "revoke", rows[3]["id"]))
    assert not _body(repo, path)
    status = {r["row"]: r["status"] for r in reviews.listing(repo)["items"] if r["path"] == path}
    assert status == {2: "rejected", 3: "revoked", 4: "pending"}


async def _native_chart(site, records):
    import zlib

    repo, pages = site
    png = _picture()
    chunk = b"tEXtRecords\0" + json.dumps(records).encode()
    pages[IMAGE] = png[:-12] + struct.pack(">I", len(chunk) - 4) + chunk + struct.pack(">I", zlib.crc32(chunk)) + png[-12:]
    await asyncio.to_thread(_run, repo)
    _copy(repo, location="图片 总览", name="poster.png", records=records, chart=True)
    return repo


async def test_native_records_use_original_occurrences_and_never_the_preview_sample(site, tmp_path):
    from tests.fixtures.manual_search import CONFIG, _record as measurement
    from vastarmorai_mcp_materials.config import load_server_config
    from vastarmorai_mcp_materials.server import create_mcp

    records = [measurement(concurrency=i, median=10 * i + .0625) for i in (1, 2, 3)]
    repo = await _native_chart(site, records)

    async def answer(operation):
        prompt = operation.keywords["prompt"]
        if operation.purpose == "verify":
            assert "concurrency" not in prompt and b"Records" not in operation.keywords["image"]
            return json.dumps({"blocked": False, "facts": []})
        payload = json.loads(prompt.splitlines()[-1])
        assert list(payload["证据"].values()) == records
        return response((0, 0, "uncertain"), (1, 1), (2, 2, "uncertain"))

    await _approve_copy(repo, KEY, answer)
    items = {row["index"]: row for row in reviews.listing(repo)["items"]}
    assert {i: item["status"] for i, item in items.items()} == {0: "pending", 1: "approved", 2: "pending"}
    assert all(item["kind"] == "record" for item in items.values())
    assert not any("concurrency" in line for line in _body(repo).splitlines())
    part, = repo.snapshot().official[KEY]["fragments"]
    assert part["records"] == [records[1]] and part["recordRefs"][0]["index"] == 1

    def tools(current):
        return create_mcp(load_server_config(CONFIG, database=current.path))[0]

    async def query(mcp, concurrency, *, match, device="R9700"):
        arguments = {"query": f"{device} 双卡 Qwen4-35B-A3B Q6_K 输入2048 生成128 并发{concurrency} 批量总吞吐量"}
        reply = await mcp.call_tool("get_about_vastarmor_info", arguments)
        data = reply.structuredContent
        assert data and json.loads(reply.content[0].text) == data
        if match:
            row, = data["results"]
            assert row["sourceUrl"] == BRAND and row["relativePath"] == KEY
            assert f"原生记录 {concurrency}" in row["content"]
            assert f"并发 {concurrency}" in row["content"] and f"{10 * concurrency}.0625 tokens/s" in row["content"]
            assert "concurrency" not in row["content"] and not data.get("safeAnswer")
            assert IMAGE not in reply.model_dump_json()
            manual = await mcp.call_tool("get_knowledge_info", arguments)
            assert manual.structuredContent["results"] == []
        for i in (1, 2, 3):
            if not match or i != concurrency:
                assert str(records[i - 1]["median"]) not in reply.model_dump_json()

    live = tools(repo)
    await query(live, 2, match=True)
    await query(live, 1, match=False)
    await query(live, 3, match=False)
    await query(live, 2, device="H100", match=False)
    await query(tools(_export(repo, tmp_path)), 2, match=True)
    _publish(repo, _request(repo, "reject", items[0]["id"]))
    latest = next(row for row in reviews.listing(repo)["items"] if row["id"] == items[2]["id"])
    assert not latest.get("error") and latest["proof"]["evidence"] == 2
    _publish(repo, _request(repo, "approve", items[2]["id"]))
    _publish(repo, _request(repo, "revoke", items[1]["id"]))
    part, = repo.snapshot().official[KEY]["fragments"]
    assert part["records"] == [records[2]] and part["recordRefs"][0]["index"] == 2
    assert part["frameBlocked"]
    await query(live, 2, match=False)
    await query(live, 3, match=True)
    moved = tools(_export(repo, tmp_path, repo.head().active))
    await query(moved, 2, match=False)
    await query(moved, 3, match=True)
    repo.restrict({KEY: "官网原件撤下"})
    await query(live, 3, match=False)


async def test_official_measurements_keep_their_citation_under_condition_and_budget_limits(site):
    from dataclasses import replace

    from tests.review_responses import supported
    from tests.fixtures.manual_search import SETTINGS, _record as measurement
    from vastarmorai_mcp_materials.database_index import DatabaseIndex

    records = [measurement(concurrency=i, median=n) for i, n in ((7, 151), (7, 152), (8, 153), (8, 153), (9, 154))]
    records.append(measurement(gpu="RX 9070 XT", concurrency=8, median=155))
    records.append(measurement(gpu="8060S", median=156))
    records.extend([measurement(gpu="8060S", metric="latency_s", median=8060),
                    measurement(metric="latency_s", median=8060)])
    repo = await _native_chart(site, records)

    async def answer(operation):
        if operation.purpose == "verify":
            return json.dumps({"blocked": False, "facts": []})
        return supported(operation)

    await _approve_copy(repo, KEY, answer)
    category = "AboutVASTARMOR"
    query = "R9700 双卡批量总吞吐量"
    settings = replace(SETTINGS, database=repo.path)
    index = DatabaseIndex(settings)
    result, = index.search(category, query)["results"]
    first, last = result["content"].splitlines()
    assert "原生记录 3" in first and "153 tokens/s" in first
    assert "原生记录 5" in last and "154 tokens/s" in last
    for lookup, expected in [
        (query + "为153 tokens/s", {153}), (query + "为154 tokens/s", {154}),
        (query + "是不是23 tps", set()), (query + "是不是23", set()),
        (query + "等于153 tokens/s", {153}), ("153 tokens/s 是不是 R9700 的总吞吐量", {153}),
        ("8060S 双卡批量总吞吐量", {156}), ("8060S 双卡批量总吞吐量为153 tokens/s", set()),
        ("型号为8060S 双卡批量总吞吐量", {156}), ("设备是8060S 双卡批量总吞吐量", {156}),
        ("设备 135，" + query + "为153 tokens/s", set()), ("订单编号 135 " + query, set()),
        ("显卡型号 R9700 和 RX 9070 XT 双卡批量总吞吐量为155 tokens/s", {155}),
        ("R9700 和 RX 9070 XT 模型 Cedar-V5 双卡批量总吞吐量为153 tokens/s", set()),
        ("RX 9070 XT 和 R9700 双卡 模型 Cedar3 批量总吞吐量为155 tokens/s", set()),
        ("R9700 和 RX 9070 XT 双卡 模型 Qwen4 批量总吞吐量为153 tokens/s", {153}),
        ("R9700 和 RX 9070 XT 双卡 不含 Q6_K 的批量总吞吐量为153 tokens/s", set()),
        ("模型 晨光，" + query + "为153 tokens/s", set()),
        ("设备 R9700甲，双卡批量总吞吐量为153 tokens/s", set()),
        ("显卡型号 RX 9070 XT乙，双卡批量总吞吐量为155 tokens/s", set()),
        ("GPU 型号 Qwen4，" + query, set()),
        ("工位 135，" + query, set()), ("订单编号 2026-001 " + query, set()),
        ("R9700，工位 甲泵，双卡批量总吞吐量", set()), ("R9700，工位：甲泵，双卡批量总吞吐量", set()),
        ("显卡型号 Qwen4，" + query, set()), ("模型 R9700，" + query, set()),
        ("模型 Qwen4，显卡型号 " + query + "为153 tokens/s", {153}),
        ("请核读原件，156 tokens/s 是 8060S 的总吞吐量吗", {156}),
        (query + "的最高值是多少", set()), (query + "为153 tps", set()),
        (query + "为153 W", set()), (query + "为23 tokens/s", set()),
        ("R9700 和 RX 9070 XT 双卡批量总吞吐量为155 tokens/s", {155}),
        ("R9700 和 RX 9070 XT 双卡批量总吞吐量为153 tokens/s", {153}),
        ("R9700 双卡批量总吞吐量为153 tokens/s 和 RX 9070 XT 双卡批量总吞吐量为155 tokens/s", {153, 155}),
    ]:
        for reader in (index, DatabaseIndex(settings)):
            found = reader.search(category, lookup)
            assert {n for n in range(151, 157) if f"{n} tokens/s" in str(found["results"])} == expected, lookup
    for device in ("8060S", "R9700"):
        row, = index.search(category, f"{device} 双卡延迟为8060s")["results"]
        assert f"{device} × 2" in row["content"] and row["content"].count("8060 秒") == 1
    for other in ("R9700 质保", "R9700 并发7 批量总吞吐量", "R9700 三卡批量总吞吐量"):
        assert "tokens/s" not in str(index.search(category, other))
    short = DatabaseIndex(replace(settings, per_result_character_limit=len(first) + 5))
    result = short.search(category, query)
    assert result["truncated"] and result["results"][0]["content"] == first
    assert "154 tokens/s" not in str(result)
    comparison = index.search(category, "R9700 和 RX 9070 XT 双卡 并发8 批量总吞吐量")
    content = comparison["results"][0]["content"]
    assert "153 tokens/s" in content and "155 tokens/s" in content and "154 tokens/s" not in content
    assert all(scope["returned"] for scope in comparison["evidenceScopes"])
    truncated = short.search(category, comparison["query"])
    assert [scope["returned"] for scope in truncated["evidenceScopes"]] == [True, False]


async def test_original_record_must_match_the_occurrence_before_manual_approval(site):
    from vastarmorai_mcp_materials import evidence_projection

    repo, pages = site
    pages[IMAGE] = data = _record(_picture())
    await asyncio.to_thread(_run, repo)
    _, (record,) = knowledge_images._png(data)
    _copy(repo, location="图片 总览", name="poster.png", records=[record], chart=True)

    async def answer(operation):
        if operation.purpose == "verify":
            return json.dumps({"blocked": False, "facts": []})
        return response((0, 0, "uncertain"))

    await _approve_copy(repo, KEY, answer)
    draft = repo.sources()[KEY]["understanding"]
    part, = draft["fragments"]
    part["records"][0]["concurrency"] = 47
    part["proofs"][0]["digest"] = evidence_projection.digest(part["records"][0])
    # A matching digest on the altered copy still cannot replace the archived native record.
    part["proofs"][0]["evidenceDigest"] = part["proofs"][0]["digest"]
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}, understandings={KEY: draft}), parent)
    row, = reviews.listing(repo)["items"]
    revision = repo.head().revision
    with pytest.raises(ValueError, match="原生记录"):
        _publish(repo, _request(repo, "approve", row["id"]))
    assert repo.head().revision == revision and not repo.sources()[KEY].get("reviewedFacts")


async def test_manual_observation_decision_rebuilds_only_the_verified_visual_description(site):
    repo, pages = site
    pages[IMAGE] = _picture()
    await asyncio.to_thread(_run, repo)
    scene = dict(subject="白色花盆", relation="位置", value="下方", reference="绿色窗台")
    observation = knowledge_understand.observation(scene)
    _copy(repo, location="图片 总览", name="poster.png", _observations=[scene])

    async def answer(operation):
        if operation.purpose == "verify":
            return json.dumps({"blocked": False, "facts": [], "observations": [scene]})
        assert operation.purpose == "align"
        return response((0, 0, "uncertain"))

    await _approve_copy(repo, KEY, answer)
    item, = reviews.listing(repo)["items"]
    assert item["kind"] == "observation" and item["status"] == "pending"
    _publish(repo, _request(repo, "approve", item["id"]))
    part, = repo.snapshot().official[KEY]["fragments"]
    assert part["observations"] == [observation] and observation not in _body(repo)
    copy = repo.sources()[KEY]["understanding"]
    copy["processor"] = "next-reader"
    current, = copy["fragments"]
    for key in ("observationCandidates", "observationModel", "observations", "proofs"):
        current.pop(key, None)
    official_store.publish(repo, Publisher(repo), repo.head().revision, {KEY: copy}, lambda: False)
    item, = reviews.listing(repo)["items"]
    assert item["manual"] == "approved" and item["text"] == observation
    _publish(repo, _request(repo, "revoke", item["id"]))
    part, = repo.snapshot().official[KEY]["fragments"]
    assert not part.get("observations")
