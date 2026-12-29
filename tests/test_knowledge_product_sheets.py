"""Vertical product tables must retain the reviewed cell and its own SKU through publication."""

from copy import deepcopy
from hashlib import sha256
import json
import time

import pytest

from tests.document_inputs import workbook
from tests.review_responses import response, supported
from tests.test_knowledge_search import _entry, _search
from tests.test_knowledge_store import repo
from tests.test_knowledge_worker import drain, service, submit
from vastarmorai_mcp_materials import database, evidence_projection
from vastarmorai_service_manager.materials_sync import (
    knowledge_files, knowledge_store, knowledge_understand, knowledge_verify, knowledge_worker, xlsx,
)
from vastarmorai_service_manager.materials_sync.vision import _Pause


def _columns(*columns):
    """Each tuple holds a title, a model header and alternating names and values."""
    return workbook(("参数1", zip(*columns, strict=True)))


def _book():
    return _columns(
        ("Radeon RX 6500 XT", "型号：\nAH-51XT", "显卡尺寸", "225 mm", "游戏频率", "2500 MHz"),
        ("Radeon RX 6600 XT", "型号：\nAH-51XT2", "显卡尺寸", "316 mm", "游戏频率", "2500 MHz"),
    )


def _reply(read, request):
    if request.purpose == "validity":
        return "valid"
    if request.purpose == "understand":
        fragment = request.keywords["fragment"]
        return {**knowledge_understand.extract(fragment), "summary": "规格记录", "safety": "allowed"}
    if request.purpose == "synthesize":
        return "参数概览"
    assert request.purpose == "align"
    return read(request)


async def _read(data, read=supported, previous=None, checkpoint=None, save=lambda _: None):
    async def generate(request):
        return _reply(read, request)

    item = dict(name="设备 表.XLSX", data=data, digest=sha256(data).hexdigest(), related={})
    result = await knowledge_worker.interpret(item, previous, checkpoint, dict(text="v1", visual="image"),
                                              generate, save, lambda: False)
    return dict(result, name=item["name"], digest=item["digest"], relatedDigests=[], dataset="设备")


async def test_same_workbook_column_requires_fresh_decisions_and_retains_original_row():
    data = _book()
    pending = xlsx.candidates(data, {"skus": ["AH-51XT2"], "specifications": [("显卡尺寸", "316 mm")]})
    assert pending[0]["status"] == "matched"
    sent = []

    def selective(request):
        payload = json.loads(request.keywords["prompt"].rsplit("\n", 1)[1])
        sent.append(payload["原行号"])
        assert payload["证据"] == payload["候选"]
        return response((0, 1), (2, 2), (3, 3, "uncertain"))

    item = await _read(data, selective)
    assert sent == [[4, 4, 6, 6]]
    part, = item["fragments"]
    assert [f["locator"] for f in part["worksheet"]] == ["参数1!A4", "参数1!B4", "参数1!A6", "参数1!B6"]
    approved = evidence_projection.approved(part, item["skipLayout"])
    assert list(approved) == [2] and approved[2]["row"] == 6
    assert not _search({"item": item}, "AH-51XT2 的显卡尺寸")
    assert not _search({"item": item}, "AH-51XT2 的游戏频率")
    assert "2500 MHz" in _search({"item": item}, "AH-51XT 的游戏频率")
    assert not _search({"item": item}, "AH-51XT99 的游戏频率")
    assert not _search({"item": item}, "AH-51XT2 RX 6500 XT 游戏频率")


async def test_board_condition_and_separate_fields_survive_a_combined_query():
    data = _columns(("Radeon AI PRO R9700", "型号：\nAH-924X 长背板\nAH-924Y 短背板",
                     "基础频率", "1580 MHz", "最大显存带宽", "600 GB/s", "TBP", "278 W"))
    item = await _read(data)
    result = _search({"item": item}, "AH-924X 的基础频率和最大显存带宽分别多少")
    assert "1580 MHz" in result and "600 GB/s" in result and "278 W" not in result
    assert "长背板" in result and "短背板" not in result and "AH-924Y" not in result
    assert not _search({"item": item}, "AH-924X 短背板 TBP")
    assert not _search({"item": item}, "R9700 显存占用率")
    assert not _search({"item": item}, "AH-924Y 的保修期限")
    assert "278 W" in _search({"item": item}, "R9700 短背板 TBP")


async def test_row_numbers_alone_do_not_entitle_unrelated_products():
    rows = _entry(["A46=TBP", "A47=280W", "A27=显卡尺寸\tB27=显卡尺寸", "A28=125 mm\tB28=348 mm"])
    for query in ("AH-897X TBP", "AH-85W 显卡尺寸"):
        assert not _search({"held": rows}, query)


@pytest.mark.parametrize("value", ["-", "—", "/"])
async def test_placeholders_and_disagreements_remain_ineligible(value):
    data = _columns(("板卡", "型号：\nAH-21X\nTBP：\n40W", "输出接口", value, "TBP", "50W", "显存类型", "GDDR6"))
    result = await _read(data)
    part, = result["fragments"]
    assert len(part["facts"]) == 1 and "GDDR6" in part["facts"][0]
    assert not _search({"sheet": result}, "AH-21X TBP")
    assert not _search({"sheet": result}, "AH-21X 输出接口")
    with pytest.raises(ValueError, match="没有可核准"):
        knowledge_worker.proof_for_action(part, "approve", "fact", 0, result["skipLayout"])


@pytest.mark.parametrize("cols", [
    (("甲", "型号：\nAH-001", "灯效", "常亮"), ("乙", "型号：\nAH-001", "灯效", "关闭")),
    (("甲", "型号：\nAH-001/AH-002", "灯效", "常亮"),),
    (("甲", "型号：\nAH-001 AH-002", "灯效", "常亮"),),
    (("甲", "型号：\nAH-001", "灯效", "常亮", "灯效", "关闭"),),
    (("甲", "型号：\nAH-001", "灯效", "", "尺寸", "2 mm"),),
    (("甲", "型号：\nAH-001", "灯效", "误导\nA4=常亮"),),
])
def test_ambiguous_sheets_keep_conservative_horizontal_reader(cols):
    data = _columns(*cols)
    raw = list(knowledge_files.iter_fragments("表.xlsx", data))
    assert list(knowledge_files.iter_fragments("表.xlsx", data, product_columns=True)) == raw
    assert not any(f.get("productCells") for f in raw)


async def test_local_reread_confirms_only_one_address_and_revocation_survives_restart(repo, service, monkeypatch):
    runner, probe = service

    async def generate(_probe, request, cancelled):
        return _reply(supported, request)

    monkeypatch.setattr(runner.vision, "generate", generate)
    data = _book()
    submit(runner.queue, data, "录入 表.xlsx")
    await drain(runner, probe)
    entry, = knowledge_store.list_entries(repo)
    uid = entry["id"]
    visible = repo.snapshot().knowledge[uid]
    ref = visible["fragments"][0]["factRefs"][1]
    assert ref["index"] == 1 and ref["row"] == 4
    payload = dict(id=uid, revision=repo.head().revision, stamp=visible["stamp"], facts=[ref],
                   index=0, query="AH-51XT2 尺寸", deadline=time.monotonic() + 15)
    prompt, image, count = knowledge_verify._prepare(repo, payload)
    assert image is None and count == 1
    raw = json.loads(prompt.rsplit("\n", 1)[1])["原文"]
    assert "316 mm" in raw and "225 mm" not in raw and "2500" not in raw
    for change in (dict(index=0), dict(row=6), dict(digest="f" * 64)):
        with pytest.raises(ValueError):
            knowledge_verify._prepare(repo, dict(payload, facts=[dict(ref, **change)]))
    runner.queue.enqueue([uid], repo.head().revision, "revoke", fragment=0, fact=1, kind="fact")
    await drain(runner, probe)
    with pytest.raises(ValueError):
        knowledge_verify._prepare(repo, payload)
    previous = knowledge_store.entry(repo, uid)
    assert not _search({uid: previous}, "AH-51XT2 尺寸")
    item = await _read(data, previous=previous)
    assert not _search({uid: item}, "AH-51XT2 尺寸")
    assert "225 mm" in _search({uid: item}, "AH-51XT 尺寸")


async def test_later_chunks_keep_the_same_sku_but_never_replay_completed_votes():
    count = 128
    pairs = [item for i in range(count) for item in (f"额定参数{i}", f"指标{i} " + "量" * 23)]
    data = _columns(("产品甲", "型号：\nAH-367X", *pairs))
    saved, reviewed = [], []

    def step(request):
        payload = json.loads(request.keywords["prompt"].rsplit("\n", 1)[1])
        if reviewed:
            raise _Pause()
        reviewed.extend(payload["原行号"])
        return supported(request)

    def resume(request):
        payload = json.loads(request.keywords["prompt"].rsplit("\n", 1)[1])
        assert not set(reviewed).intersection(payload["原行号"])
        reviewed.extend(payload["原行号"])
        return supported(request)

    with pytest.raises(_Pause):
        await _read(data, step, save=lambda part: saved.append(deepcopy(part)))
    result = await _read(data, resume, checkpoint=saved[-1])
    assert len(result["fragments"]) > 1
    assert sorted(reviewed) == list(range(4, count * 2 + 3, 2))
    view = database.serving_pair(result)
    assert sum(len(p["facts"]) for p in view["fragments"]) == count
    assert all("AH-367X" in text for p in view["fragments"] for text in p["facts"])


@pytest.mark.parametrize("code", [
    "BAH-51XT2", "AH-51XT2.9", "AH-51XT2_50", "AH-51XT2-A", "AH-51XT29", "ah-51xt2x",
])
async def test_nearby_sku_or_suffix_does_not_inherit_the_approved_cell(code):
    records = {"item": await _read(_book())}
    assert not _search(records, code + " 的显卡尺寸")


async def test_sku_digit_is_not_a_card_count_and_each_question_keeps_its_field():
    entries = {"item": await _read(_book())}
    for q in ("ah-51xt2 显卡尺寸", "ＡＨ－５１ＸＴ２显卡尺寸", "AH-51XT2. 显卡尺寸"):
        answer = _search(entries, q)
        assert "316 mm" in answer and "225 mm" not in answer
    assert not _search(entries, "AH-51XT2 两张显卡的显卡尺寸")
    result = _search(entries, "AH-51XT 的尺寸和 AH-51XT2 游戏频率")
    assert "225 mm" in result and "316 mm" not in result
    assert "AH-51XT2" in result and result.count("2500 MHz") == 1
    assert "尺寸" not in _search(entries, "AH-51XT 和 AH-51XT2 的游戏频率")


async def test_unrelated_service_questions_do_not_get_performance_conditions_or_board_dimensions():
    intro = "显卡配置 Radeon RX 6600 XT × 1\t处理器 白桦 2600\t系统内存 48 GiB"
    entries = {"item": await _read(_book()), "system": _entry([intro, "显卡测试概览，共 3 种板卡。"])}
    for query in ("RX 6600 XT 显卡的免费保修期多长", "显卡驱动是什么版本", "哪里能购买显卡"):
        assert not _search(entries, query)
    result = _search(entries, "RX 6600 XT 显卡尺寸")
    assert "316 mm" in result and "48 GiB" not in result
    assert "48 GiB" in _search(entries, "RX 6600 XT 的系统内存")
    entries["policy"] = _entry(["显卡提供四年质保。"])
    assert "四年质保" in _search(entries, "显卡的免费保修期多长")


async def test_capacity_filter_is_bound_to_a_confirmed_field_in_the_same_copy():
    def make(capacity, power):
        return _columns(("Radeon RX 6700 XT", "型号：\nAH-676A", "显存大小", capacity, "TBP", power,
                         "显卡尺寸", "225 mm"))

    first = await _read(make("12 GB", "232 W"))
    second = await _read(make("8 GB", "198 W"))
    same_set = {"first": first, "second": second}
    assert not _search(same_set, "AH-676A 12GB 的显卡尺寸")
    assert not _search(same_set, "AH-676A 12GB 的 TBP")
    mixed = {"first": first, "second": dict(second, dataset="另一批资料")}
    for prefix in ("AH-676A", "RX 6700 XT"):
        answer = _search(mixed, prefix + " 12GB 的 TBP")
        assert "232 W" in answer and "198 W" not in answer
        assert not _search(mixed, prefix + " 16G TBP")
        assert not _search(mixed, prefix + " 包装尺寸")
    # A matching SKU alone or a private candidate for capacity cannot qualify a different copy.
    hidden = await _read(make("12 GB", "198 W"), read=lambda _: response((1, 1), (2, 2)))
    assert "198 W" in _search({"third": hidden}, "AH-676A TBP")
    answer = _search({"first": first, "third": dict(hidden, dataset="容量未审")}, "AH-676A 12GB TBP")
    assert "232 W" in answer and "198 W" not in answer


def _specimens():
    return _columns(
        ("Radeon RX 6900 XT", "型号：\nAH-810P", "显存大小", "16 GB", "显卡尺寸", "225 mm",
         "最大显存带宽", "512 GB/s", "总线标准", "PCIe 4.0"),
        ("Radeon RX 7600", "型号：\nAH-730P", "显存大小", "8 GB", "显卡尺寸", "316 mm",
         "最大显存带宽", "256 GB/s", "总线标准", "PCIe 4.0"),
        ("Radeon AI PRO R9700", "型号：\nAH-321R", "显存大小", "32 GB", "显卡尺寸", "301 mm",
         "最大显存带宽", "640 GB/s", "TBP", "300 W"),
    )


async def test_product_claim_cannot_drop_an_identifier(monkeypatch):
    from tests.test_knowledge_previews import _library, _search as preview
    from vastarmorai_mcp_materials import knowledge

    entries = _library(await _read(_specimens()))
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, **k: pytest.fail("wrong identifier"))
    for field in ("型号 X135", "设备 135 R9700", "订单编号 135 R9700", "型号 AH-810P"):
        for prefix in ("", "请核读原件，"):
            answer, refs = preview(entries, prefix + field + " TBP 为300 W")
            assert not answer["results"] and not refs, field
    for field in ("型号 R9700", "型号 AH-321R", "产品编号 AH-321R"):
        answer, refs = preview(entries, field + " TBP 为300 W")
        assert len(answer["results"]) == len(refs) == 1, field


@pytest.mark.parametrize("field", ["产品编号", "型号", "SKU"])
@pytest.mark.parametrize("reverse", [False, True])
async def test_shared_product_identifier_preserves_each_binding(field, reverse, monkeypatch):
    from tests.test_knowledge_previews import _library, _search as preview

    from vastarmorai_mcp_materials import knowledge, knowledge_previews

    book = await _read(_specimens())
    entries = _library(book)
    checked = []

    def verify(settings, revision, entry, index, query, *, facts):
        checked.extend(entry["fragments"][index]["facts"][n] for n in facts)
        return checked

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", verify)
    codes = ["AH-810P", "AH-730P"]
    sizes = ["225 mm", "316 mm"]
    if reverse:
        codes.reverse()
        sizes.reverse()
    for prefix in ("", field + " "):
        pair = f"{field} {codes[0]} 和 {prefix}{codes[1]} 的显卡尺寸分别为 "
        query = pair + " 和 ".join(sizes)
        rows = _search({"book": book}, query).splitlines()
        assert len(rows) == 2
        assert all(any(code in row and size in row for row in rows) for code, size in zip(codes, sizes))
        checked.clear()
        reply, previews = preview(entries, "请核读原件，" + query)
        assert reply["results"] and len(checked) == len(previews) == 2
        rows = [knowledge_previews.resolve(entries, p)["rows"][0] for p in previews]
        assert {(row[0], row[-1]) for row in rows} == set(zip(codes, sizes))
        assert not _search({"book": book}, pair + " 和 ".join(reversed(sizes)))


@pytest.mark.parametrize("pair", [
    "型号 RX 6900 XT 和 RX 7600 的显卡尺寸",
    "产品编号 AH-810P 16G 和 AH-730P 8G 的显卡尺寸",
    "产品编号 AH-810P 的显卡尺寸 225 mm 和 AH-730P 的显卡尺寸 316 mm",
])
async def test_shared_product_identifier_keeps_separate_conditions(pair):
    rows = _search({"book": await _read(_specimens())}, pair).splitlines()
    assert len(rows) == 2
    assert {row.split()[1] for row in rows} == {"AH-810P", "AH-730P"}


@pytest.mark.parametrize("pair", ["AH-810P", "AH-810P和AH-730P", "AH-730P、AH-810P"])
async def test_product_number_stops_at_the_requested_property(pair):
    from tests.test_knowledge_previews import _library, _search as preview
    from vastarmorai_mcp_materials import knowledge_previews

    entries = _library(await _read(_specimens()))
    ids = {code for code in ("AH-810P", "AH-730P") if code in pair}
    for prefix in ("产品编号 ", "产品编号为", "SKU: "):
        reply, refs = preview(entries, prefix + pair + "的显卡尺寸")
        assert reply["results"]
        assert {knowledge_previews.resolve(entries, ref)["rows"][0][0] for ref in refs} == ids


async def test_each_product_question_keeps_its_own_measurement():
    entries = {"book": await _read(_specimens())}
    for query in ("显卡尺寸为 225.0mm", "显卡尺寸，225 mm", "225 mm 是 AH-810P 的尺寸吗",
                  "AH-810P 16G 和 AH-730P 8GB 的尺寸是 225 mm"):
        line, = _search(entries, query).splitlines()
        assert "AH-810P" in line and "225 mm" in line
    for query in ("显卡尺寸 225 cm", "显卡尺寸 225 ft", "RX 7600 显卡尺寸是 225 mm",
                  "AH-730P 显卡尺寸为 8 GB", "R9700 最大显存带宽 640 Gb/s", "R9700 TBP 250 W"):
        assert not _search(entries, query)
    result = _search(entries, "AH-321R 的 TBP 为 300 瓦和显卡尺寸 225 mm，以及 AH-810P 的最大显存带宽")
    assert len(result.splitlines()) == 2 and "300 W" in result and "512 GB/s" in result
    result = _search(entries, "AH-810P 的显卡尺寸 316 mm 和 AH-730P 的显卡尺寸 316 mm")
    assert "AH-730P" in result and "AH-810P" not in result
    pair = "AH-810P 和 AH-730P 的显卡尺寸分别为 "
    assert len(_search(entries, pair + "225 mm 和 316 mm").splitlines()) == 2
    assert not _search(entries, pair + "316 mm 和 225 mm")


async def test_declared_capacity_is_ordered_and_cannot_change_a_product_variant(monkeypatch):
    from tests.test_knowledge_previews import _library, _search as preview
    from vastarmorai_mcp_materials import knowledge, knowledge_previews

    entries = _library(await _read(_specimens()))
    owner, = entries
    checked = []

    def verify(settings, revision, entry, index, query, *, facts):
        checked.extend(entry["fragments"][index]["facts"][n] for n in facts)
        return checked

    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *_: {(owner, 0): 1.0})
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", verify)
    for pair in ("AH-810P 和 AH-730P", "RX 6900 XT 和 RX 7600", "RX 6900 XT 16GB 和 RX 7600 8GB"):
        prefix = "请核读原件，" + pair + " 的显存大小分别为 "
        answer, refs = preview(entries, prefix + "8 GB 和 16 GB")
        assert answer["status"] == "no_results" and not refs and not checked
        answer, refs = preview(entries, prefix + "16 G 和 8 GB")
        assert answer["status"] == "ok" and len(checked) == len(refs) == 2
        rows = [knowledge_previews.resolve(entries, ref)["rows"][0] for ref in refs]
        assert {(row[0], row[-1]) for row in rows} == {("AH-810P", "16 GB"), ("AH-730P", "8 GB")}
        checked.clear()
        line, = _search(entries, pair + " 的显存容量分别为 16 GiB 和 8 GB").splitlines()
        assert "AH-730P" in line
    assert not _search(entries, "AH-810P 8GB 版的显存大小是 16 GB")
    line, = _search(entries, "AH-810P 16GB 版的显存大小是 8 GB 和显卡尺寸").splitlines()
    assert "225 mm" in line


@pytest.mark.parametrize("reading", ["225 ft", "225"])
async def test_unusable_separated_reading_blocks_its_own_field_in_either_order(reading):
    entries = {"book": await _read(_book())}
    for question in ("显卡尺寸，" + reading, reading + "，显卡尺寸"):
        assert not _search(entries, question)
        for query in ("AH-51XT " + question + " 和游戏频率", "AH-51XT 游戏频率和 " + question,
                      "AH-51XT2 " + question + " 和 AH-51XT 游戏频率"):
            line, = _search(entries, query).splitlines()
            assert line.startswith("产品编号 AH-51XT\t") and "2500 MHz" in line
        line, = _search(entries, question.replace(reading, "225 mm")).splitlines()
        assert "225 mm" in line


async def test_product_reading_requires_a_complete_value_and_consistent_unit():
    data = _columns(("板卡", "型号：\nAH-301 长背板\nAH-302 短背板", "TBP(W)", "75",
                     "基础频率(MHz)", "18 GHz", "游戏频率", "约 20 MHz", "显卡尺寸", "90",
                     "风扇直径", "80 mm", "缓存容量", "64 MB"))
    entries = {"book": await _read(data)}
    line, = _search(entries, "短背板的 TBP 是 75 W").splitlines()
    assert "AH-302" in line and "短背板" in line
    assert len(_search(entries, "板卡 TBP 75 W").splitlines()) == 2
    for subject in ("短背板工位", "另一设备", "其他板卡"):
        assert not _search(entries, subject + " TBP 75 W")
    for spec in ("长背板 TBP 75 W", "TBP 75 mW", "基础频率 18 MHz", "基础频率 18 GHz",
                 "游戏频率 20 MHz", "显卡尺寸 90 mm", "90 mm 风扇", "缓存容量 64 Mb"):
        assert not _search(entries, "AH-302 " + spec)
    assert "90" in _search(entries, "AH-302 的显卡尺寸")
    assert "80 mm" in _search(entries, "AH-302 的 80 mm 风扇")
    assert "64 MB" in _search(entries, "AH-302 的缓存容量 64 MB")


async def test_product_value_filters_semantic_hits_before_reread_and_preview(monkeypatch):
    from tests.test_knowledge_previews import _library, _search as preview
    from vastarmorai_mcp_materials import knowledge, knowledge_previews

    entries = _library(await _read(_specimens()))
    owner, = entries
    checked = []

    def verify(settings, revision, entry, index, query, *, facts):
        checked.extend(entry["fragments"][index]["facts"][n] for n in facts)
        return checked

    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *_: {(owner, 0): 1.0})
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", verify)
    prefix = "请核读原件，AH-810P 16GB 和 AH-730P 8GB 的显卡尺寸是不是 "
    answer, refs = preview(entries, prefix + "301 mm")
    assert answer["status"] == "no_results" and not refs and not checked
    answer, refs = preview(entries, prefix + "225 mm")
    assert answer["status"] == "ok" and len(checked) == len(refs) == 1
    assert "AH-810P" in checked[0] and "225 mm" in checked[0]
    row, = knowledge_previews.resolve(entries, refs[0])["rows"]
    assert row[0] == "AH-810P" and row[-1] == "225 mm"


@pytest.mark.parametrize(("first", "second", "join"), [
    ("AH-810P 16GB", "AH-730P", "和"),
    ("AH-810P", "AH-730P 8GB", "以及"),
    ("AH-730P 8GB", "AH-810P 16GB", "与"),
    ("RX 7600", "RX 6900 XT", "、"),
    ("RX 6900 XT 16GB", "AH-730P 8GB", "和"),
])
async def test_joint_questions_use_the_same_field_and_each_own_conditions(first, second, join):
    entries = {"books": await _read(_specimens())}
    query = first + " " + join + " " + second
    answer = _search(entries, query + " 的显卡尺寸分别是多少")
    assert len(answer.splitlines()) == 2 and "225 mm" in answer and "316 mm" in answer
    assert not _search(entries, query + " 的 TBP")
    assert not _search(entries, query + " 的保修期多长")
    assert len(_search(entries, query + " 的尺寸和显存位宽").splitlines()) == 2


async def test_product_conditions_never_move_a_field_to_a_different_device():
    entries = {"books": await _read(_specimens())}
    for identifier in ("R9600D", "R9700S", "RX 7600 XT", "MI300X"):
        assert not _search(entries, identifier + " 的 TBP 和尺寸")
        result = _search(entries, "R9700 的 TBP 和 " + identifier + " 的尺寸")
        assert "300 W" in result and "尺寸" not in result
    result = _search(entries, "AH-321R 和 AH-810P 的 16GB 版显卡尺寸")
    assert "225 mm" in result and len(result.splitlines()) == 1
    result = _search(entries, "AH-321R 32GB 的 TBP 和 AH-810P 16GB 的最大显存带宽")
    assert "300 W" in result and "512 GB/s" in result and len(result.splitlines()) == 2
    result = _search(entries, "AH-321R 32GB 和 AH-810P 16GB 的 TBP")
    assert "300 W" in result and len(result.splitlines()) == 1


async def test_capacity_units_cannot_silently_widen_a_product_match():
    entries = {"books": await _read(_specimens())}
    for unit in ("GiB", "MiB", "TB"):
        assert not _search(entries, "RX 7600 8 " + unit + " 显存版 显卡尺寸")
    for unit in ("G", "GB", "gb"):
        result = _search(entries, "RX 7600 8 " + unit + " 显存版 显卡尺寸")
        assert "316 mm" in result and "显存大小" not in result
    custom = {"a": await _read(_columns(("扩展卡", "型号：\nAH-339", "显存大小", "8 GiB", "TBP", "60 W")))}
    assert "60 W" in _search(custom, "AH-339 8 GiB 的 TBP")
    assert not _search(custom, "AH-339 8 GB 的 TBP")


@pytest.mark.parametrize("field", [
    "显存使用率", "显存利用率", "显存负载率", "显存占用率", "PCIe 读写带宽", "PCIe 4.0 的理论带宽",
    "总线带宽", "PCIe 链路的最大带宽", "显存使用量", "PCIe read bandwidth", "VRAM usage",
])
async def test_runtime_rates_and_bus_throughput_are_not_memory_specs(field):
    entries = {"books": await _read(_specimens())}
    assert not _search(entries, "AH-810P " + field)
    result = _search(entries, "AH-810P 的总线标准和最大显存带宽")
    assert "PCIe 4.0" in result and "512 GB/s" in result


@pytest.mark.parametrize("modifier", ("版", "版本", "显存版", "显存版本"))
async def test_joint_question_attaches_version_words_to_the_capacity(modifier):
    entries = {"books": await _read(_specimens())}
    first, second = f"AH-810P 16GB{modifier}", f"AH-321R 32 GB {modifier}"
    for pair in (first + "和" + second, second + " 以及 " + first):
        result = _search(entries, pair + "的显卡尺寸")
        assert len(result.splitlines()) == 2 and "225 mm" in result and "301 mm" in result
        result = _search(entries, pair + " 的 TBP")
        assert len(result.splitlines()) == 1 and "300 W" in result and "AH-321R" in result
        assert not _search(entries, pair.replace("32 GB", "4 GB") + " 的 TBP")


@pytest.mark.parametrize("missing", [
    "PCIe 读带宽", "PCIe 写带宽", "PCIe 读取带宽", "PCIe 写入带宽", "PCIe 读写带宽", "PCIe 总吞吐量",
    "显存使用率", "显存温度", "显存电压", "显存负载率", "主机内存带宽", "显存延迟", "保修期多长",
])
async def test_unsupported_attribute_cannot_change_a_sibling_or_supply_a_stand_in(missing):
    entries = {"books": await _read(_specimens())}
    for subject in ("AH-321R", "R9700"):
        assert not _search(entries, subject + " 的 " + missing)
        for pair in ("TBP 和 " + missing, missing + " 以及 TBP"):
            result = _search(entries, subject + " 的 " + pair)
            assert len(result.splitlines()) == 1 and "300 W" in result
        result = _search(entries, subject + " 的 " + missing + "、显卡尺寸")
        assert len(result.splitlines()) == 1 and "301 mm" in result


@pytest.mark.parametrize(("intent", "subject"), [
    ("请核读原件", "AH-321R"), ("请核读原件，", "AI PRO R9700"), ("请核对", "R9700"),
    ("请复核", "VASTARMOR Radeon™ AI PRO R9700"), ("根据后台录入的原件核对", "AH-321R"),
    ("原件中写明的", "R9700"),
])
async def test_verification_retains_the_original_question_and_exact_approved_cells(monkeypatch, intent, subject):
    from vastarmorai_mcp_materials import knowledge

    entries = {"cards": await _read(_specimens())}
    requests = []

    def check(settings, revision, entry, index, query, *, facts):
        approved = [entry["fragments"][index]["facts"][i] for i in facts]
        requests.append((query, approved))
        return approved

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", check)
    for labels, expected in [("最大显存带宽", ["640 GB/s"]), ("显存容量", ["32 GB"]),
                             ("尺寸和显存带宽", ["301 mm", "640 GB/s"]),
                             ("显存带宽和尺寸", ["301 mm", "640 GB/s"])]:
        query = f"{intent} {subject} 的{labels}"
        result = _search(entries, query)
        (sent, approved), = requests
        assert sent == query and len(approved) == len(expected)
        assert all("AH-321R" in fact for fact in approved)
        assert all(value in result and any(value in fact for fact in approved) for value in expected)
        requests.clear()
    for field in ("PCIe 读带宽", "显存使用率", "显存温度", "显存写入速率"):
        assert not _search(entries, f"{intent} {subject} 的{field}") and not requests


async def test_reading_a_document_and_measuring_interface_performance_are_distinct():
    entries = {"cards": await _read(_specimens())}
    for request in ("请读取", "请查阅资料库中的"):
        assert "640 GB/s" in _search(entries, request + " AI PRO R9700 的最大显存带宽")
        assert not _search(entries, request + " AI PRO R9700 的 PCIe 读取带宽")


@pytest.mark.parametrize("indices", [(), (0,), (1,), (0, 1)])
async def test_display_fields_never_widen_the_set_sent_to_verification(indices, monkeypatch):
    from vastarmorai_mcp_materials import knowledge

    sheet = _columns(("Radeon RX 6500 XT", "型号：\nAH-582P", "供电接口", "8 pin", "输出接口", "DP x 3",
                      "显卡尺寸", "202 mm", "最大显存带宽", "320 GB/s", "游戏频率", "2180 MHz"))
    item = await _read(sheet, read=lambda _: response(*((i, i) for i in (*indices, 2, 3, 4))))
    calls = []

    def check(settings, revision, entry, index, query, *, facts):
        part = entry["fragments"][index]
        calls.append((query, {part["factRefs"][i]["index"] for i in facts}))
        return [part["facts"][i] for i in facts]

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", check)
    for intro in ("", "请核读原件，列出", "原件中所显示的"):
        for field, wanted in [
            ("显示接口", {1}), ("显示 接口", {1}), ("显示输出接口", {1}), ("视频输出", {1}),
            ("供电接口", {0}), ("接口", {0, 1}), ("供电接口与显示接口", {0, 1}),
            ("显示带宽", set()), ("显示频率", set()), ("显示尺寸", set()), ("显示接口带宽", set()),
            ("显示频率以及显示接口", {1}), ("供电接口与显示带宽", {0}),
            ("DP 支持的带宽", set()), ("DVI 带宽", set()), ("显示接口支持的最大带宽", set()),
            ("显示接口的最大带宽", set()), ("DP 带宽", set()), ("显示接口和 PCIe 带宽", {1}),
        ]:
            q = f"{intro} AH-582P 的{field}"
            result = _search({"item": item}, q)
            expected = wanted.intersection(indices)
            assert len(result.splitlines()) == len(expected)
            assert all(value in result for i, value in enumerate(("8 pin", "DP x 3")) if i in expected)
            assert calls == ([(q, expected)] if intro and expected else [])
            calls.clear()


async def test_revoking_a_display_port_never_substitutes_a_power_connector(repo, service, monkeypatch):
    runner, probe = service

    async def generate(_probe, request, cancelled):
        return _reply(supported, request)

    monkeypatch.setattr(runner.vision, "generate", generate)
    data = _columns(("Radeon RX 6500 XT", "型号：\nAH-582P", "供电接口", "8 pin", "输出接口", "DP x 3"))
    submit(runner.queue, data, "接口.xlsx")
    await drain(runner, probe)
    item, = knowledge_store.list_entries(repo)
    uid = item["id"]
    assert "DP x 3" in _search(repo.snapshot().knowledge, "AH-582P 显示接口")
    runner.queue.enqueue([uid], repo.head().revision, "revoke", fragment=0, fact=1, kind="fact")
    await drain(runner, probe)
    updated = repo.snapshot().knowledge
    assert not _search(updated, "AH-582P 显示接口")
    assert "8 pin" in _search(updated, "AH-582P 接口")


async def test_unknown_sheet_header_blocks_its_own_later_chunks_only():
    pairs = [entry for n in range(116) for entry in (f"规格{n}", "量" * 31)]
    item = await _read(_columns(("设备", "型号：\nAH-123X", *pairs)))
    assert len(item["fragments"]) > 1
    assert all(part.get("facts") for part in database.serving_pair(item)["fragments"])
    for state in ("blocked", "unknown", "skipped"):
        altered = deepcopy(item)
        first = altered["fragments"][0]
        if state == "skipped":
            altered["skipped"] = [first["location"]]
            altered["fragments"].pop(0)
        else:
            first["safety"] = state
        assert not any(part.get("facts") for part in database.serving_pair(altered)["fragments"])
    independent = deepcopy(item)
    independent["skipped"] = ["工作表 附注 行 1–3"]
    assert all(part.get("facts") for part in database.serving_pair(independent)["fragments"])


async def test_legacy_veto_keeps_its_layout_and_stale_checkpoint_cannot_change_it():
    data = _book()
    first = next(knowledge_files.iter_fragments("数据.xlsx", data))
    entry = knowledge_understand.extract(first)
    entry["rejected"] = [entry["candidates"][-1]]
    prior = dict(fragments=[entry], digest=sha256(data).hexdigest())
    item = dict(data=data, name="数据.xlsx", digest=prior["digest"], related={})
    stale = {"columnReader": True, "binding": ["other"]}
    assert not knowledge_worker._column_reader(item, stale, prior, None)
    assert not knowledge_worker._column_reader(item, None, None, prior)
    assert knowledge_worker._column_reader(item, {}, dict(prior, digest="f" * 64), None)


@pytest.mark.parametrize(("label", "value", "unit", "wrong"), [
    ("显存大小（GB）", "16", "G", "GiB"), ("显存容量[GiB]", "16", "GiB", "GB"),
    ("显存大小(G)", "16 GB", "GB", "Gb"), ("显存大小", "16 Gb", "Gb", "GB"),
    ("显存大小", "16 GB", "GB", "Gb"),
])
async def test_capacity_reading_uses_its_own_heading_and_unit(label, value, unit, wrong):
    data = _columns(("板卡", "型号：\nAH-312", label, value, "TBP", "60 W"))
    entries = {"item": await _read(data)}
    assert label in _search(entries, "AH-312 显存大小为 16 " + unit)
    assert "60 W" in _search(entries, f"AH-312 16 {unit} 版 TBP")
    assert not _search(entries, "AH-312 显存大小为 16 " + wrong)
    assert not _search(entries, f"AH-312 16 {wrong} 版 TBP")


@pytest.mark.parametrize(("heading", "value"), [
    ("显存大小(GiB)", "16 GB"), ("显存大小(GB)", "16 GiB"), ("显存大小(GB)", "8"),
    ("显存大小(GB)", "16 W"), ("显存大小(Gb)", "16 GB"),
    ("显存大小", "8 W"), ("显存大小", "8"), ("显存大小", "16"), ("显存大小", "8、16"),
])
async def test_capacity_disagreement_within_one_column_does_not_affect_its_neighbor(heading, value):
    data = _columns(
        ("板卡 16 GB", "型号：\nAH-313 长背板", heading, value, "TBP", "65 W"),
        ("板卡 16 GB", "型号：\nAH-314 短背板", "显存大小(GB)", "16.0 G", "TBP", "70 W"),
    )
    entries = {"item": await _read(data)}
    for query in ("16G TBP", "16 GiB TBP", "8GB TBP", "显存大小", "显存大小 16 GB", "显存大小 16 GiB"):
        assert not _search(entries, "AH-313 " + query)
    assert "65 W" in _search(entries, "AH-313 TBP")
    line, = _search(entries, "AH-313 和 AH-314 的 16GB 版 TBP").splitlines()
    assert "70 W" in line and "短背板" in line
    assert "16.0 G" in _search(entries, "AH-314 显存大小 16 GB")


@pytest.mark.parametrize("value", ["-", "未知"])
async def test_missing_capacity_reading_needs_independent_variant_evidence(value):
    data = _columns(
        ("板卡 16 GB", "型号：\nAH-313", "显存大小", value, "TBP", "65 W"),
        ("板卡", "型号：\nAH-314", "显存大小", value, "TBP", "70 W"),
    )
    entries = {"item": await _read(data)}
    assert not _search(entries, "AH-313 显存大小 16 GB")
    line, = _search(entries, "AH-313 和 AH-314 的 16G 版 TBP").splitlines()
    assert "65 W" in line
    assert "70 W" in _search(entries, "AH-314 TBP")


async def test_capacity_condition_stays_with_its_own_sku_and_never_consumes_a_reading():
    data = _columns(
        ("板卡", "型号：\nAH-315 16 GB\nAH-316 16 GiB", "显存大小(GB)", "16", "缓存容量", "8 GB"),
        ("板卡", "型号：\nAH-317", "显存大小", "16 GB", "缓存容量", "8 GB"),
    )
    entries = {"item": await _read(data)}
    assert "16 GB" in _search(entries, "AH-317 显存大小为 16 GB")
    assert "8 GB" in _search(entries, "AH-315 16 GB 版缓存容量")
    assert not _search(entries, "AH-316 16 GiB 版缓存容量")
    assert not _search(entries, "AH-317 8GB 版缓存容量")
    assert "8 GB" in _search(entries, "AH-316 缓存容量")
