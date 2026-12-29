"""Preview only the approved Markdown cells retained by the knowledge search."""

from copy import deepcopy

import pytest

from tests.evidence_fixtures import accepted
from tests.fixtures.manual_preview import _library, _search
from tests.fixtures.manual_search import _entry
from tests.fixtures.manual_store import repo
from tests.fixtures.manual_worker import drain, service, submit
from vastarmorai_mcp_materials import database, knowledge_previews as previews
from vastarmorai_service_manager.materials_sync import catalog, knowledge_files, knowledge_understand, preview_refs


def _table(text):
    parts = [knowledge_understand.extract(part) for part in knowledge_files.iter_fragments("notes.md", text.encode())]
    return accepted({"dataset": "本机", "fragments": parts})


@pytest.mark.parametrize("table, query, columns, values", [
    ("| 模型 | B501 × 1 | B502 × 2 | B502 × 3 |\n| --- | :---: | :---: | :---: |\n"
     "| Gemma-7B | 可用 | 无数据 | — |\n| Gemma-8B | 其他 | | 故障 |",
     "Gemma-7B 在 B502 双卡有实测吗", ["模型", "B502 × 2"], ["Gemma-7B", "无数据"]),
    ("设备 | Gemma-7B Q8_0 | Gemma-8B Q4_K_M\n--- | --- | ---\nB771 × 2 | 有 | 未测",
     "Gemma-8B Q4_K_M 在 B771 双卡有吗", ["设备", "Gemma-8B Q4_K_M"], ["B771 × 2", "未测"]),
    ("设备配置 | 频率(MHz) | 显存(GiB) | 功耗(W)\n--- | --- | --- | ---\nB551 × 2 | 2222 | | 237.5",
     "B551 双卡的功耗", ["设备配置", "功耗(W)"], ["B551 × 2", "237.5"]),
], ids=["device-matrix", "model-matrix", "sparse-units"])
def test_markdown_preview_matches_only_returned_cells(table, query, columns, values):
    entries = _library(_table(table))
    answer, (item,) = _search(entries, query)
    assert item["kind"] == "table"
    assert previews.resolve(entries, item) == {"columns": columns, "rows": [values]}
    assert answer["results"] == [{"content": "\t".join(f"{k} {v}" for k, v in zip(columns, values, strict=True))}]


def test_markdown_preview_does_not_reopen_an_identical_image_caption_or_a_plain_text_selector():
    raw = "显卡配置 | 处理器 | 系统内存\n--- | --- | ---\nB551 × 2 | 示例 88 核 | 96 GiB"
    entries = _library(_table(raw), _entry([raw], approved=[raw]))
    answer, (item,) = _search(entries, "B551 双卡处理器")
    assert "96 GiB" not in str(answer)
    assert previews.resolve(entries, item) == {"columns": ["显卡配置", "处理器"], "rows": [["B551 × 2", "示例 88 核"]]}
    proof = {"stamp": item["proof"]["stamp"], "fact": 0, "parts": [2]}
    assert previews.resolve(entries, dict(item, kind="text", proof=proof)) is None


def test_equal_markdown_rows_keep_the_approved_occurrence_after_projection():
    entry = _table("工位 | 模式 | 功耗(W)\n--- | --- | ---\nA1 | ECO | 20\nA1 | ECO | 20")
    first, second = entry["fragments"][0]["proofs"]
    first["manual"] = "rejected"
    entries = _library(entry)
    query = "A1 工位 ECO 模式的功耗"
    _, (item,) = _search(entries, query)
    assert item["proof"]["fact"] == 0 and item["proof"]["rows"] == [4]
    second["digest"] = "0" * 64
    entry["stamp"] = database.pair_stamp(entry)
    assert not _search(entries, query)[1]
    assert previews.resolve(entries, item) is None


async def test_markdown_preview_binds_source_line_column_selection_and_active_approval(repo, service):
    runner, probe = service
    raw = ("设备配置 | 处理器 | 系统内存 | 单 GPU 显存\n--- | --- | --- | ---\n"
           "B551 × 1 | 示例 33 核 | 77 GiB | 21 GiB\nB551 × 2 | 示例 88 核 | 96 GiB | 32 GiB")
    submit(runner.queue, raw.encode(), "device.markdown")
    await drain(runner, probe)
    revision = repo.head().revision
    entries = repo.snapshot().knowledge
    query = "B551 双卡处理器"
    _, (item,) = _search(entries, query)
    ticket, = preview_refs.register(runner.queue, "reader", "model", revision, [item])
    reader = preview_refs.Renderer()
    info = reader.read(runner.queue, "reader", "model", ticket["ref"], "info", 0, 0)
    assert info["kind"] == "table" and info["columns"] == ["设备配置", "处理器"]
    assert info["rows"] == [["B551 × 2", "示例 88 核"]]
    assert item["proof"]["rows"] == [4]
    for key, value in (("rows", [3]), ("fact", 0), ("columns", [0, 1, 2]), ("columns", [0, True])):
        changed = deepcopy(item)
        changed["proof"][key] = value
        assert not preview_refs.register(runner.queue, "reader", "model", revision, [changed])
    changed = deepcopy(entries)
    entry = changed[item["owner"]]
    entry["digest"] = "0" * 64
    entry["stamp"] = database.pair_stamp(entry)
    assert previews.resolve(changed, item) is None
    runner.queue.enqueue([item["owner"]], revision, "revoke", fragment=0, fact=1, kind="fact")
    await drain(runner, probe)
    with pytest.raises(catalog.StaleRevision):
        reader.read(runner.queue, "reader", "model", ticket["ref"], "info", 0, 0)
    assert not preview_refs.register(runner.queue, "reader", "model", repo.head().revision, [item])
    assert not _search(repo.snapshot().knowledge, query)[1]
