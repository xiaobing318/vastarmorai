"""Public readings and previews must agree with the active evidence."""

import asyncio
from pathlib import Path

from lxml import etree
import pytest

from tests.evidence_fixtures import accepted
from tests.fixtures.manual_store import _DOC, _ID, _KEY, _OTHER, _publish, _request, _withdraw, repo
from vastarmorai_mcp_materials import database, evidence_projection, knowledge_previews, preview_candidates
from vastarmorai_mcp_materials.config import MaterialSettings, load_server_config
from vastarmorai_mcp_materials.database_index import DatabaseIndex
from vastarmorai_mcp_materials.server import create_mcp
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_files, knowledge_office, knowledge_understand, preview_refs,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


async def test_two_mcp_readers_follow_publication_and_rollback_without_stale_results(repo):
    config = Path(__file__).resolve().parents[1] / "src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.json"
    readers = [create_mcp(load_server_config(config, database=repo.path)) for _ in range(2)]

    async def check(expected, absent):
        head = repo.head()
        replies = await asyncio.gather(*(mcp.call_tool("get_products_info", {"query": "样例"}) for mcp, _ in readers))
        for reply in replies:
            result = reply.structuredContent
            assert (result["materialsVersion"], result["materialsEpoch"]) == (head.active, head.epoch)
            assert expected in result["results"][0]["content"] and absent not in reply.model_dump_json()

    first = repo.head()
    old, new = "AH-TEST", "AH-UPDATED"
    await check(old, new)
    second = repo.stage(first.active, {_KEY: _DOC.replace(old, new)}, expected_revision=first.revision)
    for current, target, visible, hidden in ((first.active, second, old, new), (second, first.active, new, old)):
        if target == first.active:
            repo.prepare_rollback(target)
        head = repo.head()
        for _, index in readers:
            index.refresh_if_changed()
            health = index.health()
            assert (health["materialsVersion"], health["materialsPrepared"]) == (current, target)
            assert health["materialsOperation"] == head.operation
        await check(visible, hidden)
        repo.activate(target, current, generation=head.operation, expected_epoch=head.epoch)
        await check(hidden, visible)
    assert repo.head().active == first.active and repo.head().epoch == first.epoch + 2
    with pytest.raises(catalog.StaleRevision):
        repo.stage(first.active, {_KEY: _DOC}, expected_revision=first.revision)
    assert repo.head().pending is None
    await check(old, new)


def _original(repo, owner, name, text):
    item = _request(repo, identifier=owner, data=text.encode())
    views = knowledge_files.iter_fragments(name, item["data"], manual=True)
    item.update(name=name, related={}, fragments=[knowledge_understand.extract(view) for view in views])
    return accepted(item)


def test_two_readers_return_only_the_original_with_the_requested_measurement(repo):
    text = "甲泵 静音 功率为 9 W"
    _publish(repo, _original(repo, _ID, "a.txt", text + "\n丙泵 内存 16 GB"),
             _original(repo, _OTHER, "b.csv", "型号,工况,功率(W)\n乙泵,静音,12"))
    settings = MaterialSettings(repo.path.parent, 5, 10, 6000, 24000, database=repo.path)
    readers = (DatabaseIndex(settings), DatabaseIndex(settings))
    for query, owner in (("功率为9瓦的型号", _ID), ("功率为12 W 的型号", _OTHER),
                         ("甲泵在静音模式下功率是多少", _ID), ("乙泵在静音模式下功率是多少", _OTHER),
                         ("甲泵 功率为9 W", _ID), ("乙泵 功率为12 W", _OTHER),
                         ("乙泵 功率为9 W", None), ("丙泵 功率为12 W", None),
                         ("型号 9 功率为9 W", None), ("甲泵的功率为9 W", _ID),
                         ("功率为11 W 的型号", None), ("丙泵在静音模式下功率是多少", None)):
        for index in readers:
            with preview_candidates.capture() as candidates:
                result = index.search_knowledge(query)
            assert [ref["owner"] for ref in candidates] == ([owner] if owner else [])
            assert len(result["results"]) == len(candidates)
            if owner == _ID:
                assert result["results"][0]["content"] == text


def test_both_readers_retire_duplicate_previews_when_a_conflict_returns(repo):
    reading = "A1 · 低速 · 流量: 3 mL/s"
    disputed = "对象,档位,流量(mL/s)\nA1,低速,6"

    duplicate = "3" * 32
    _publish(repo, _original(repo, _OTHER, "a.txt", reading), _original(repo, duplicate, "b.md", "\n" + reading))
    settings = MaterialSettings(repo.path.parent, 5, 10, 6000, 24000, database=repo.path)
    readers = {key: DatabaseIndex(settings) for key in ("left", "right")}
    intake = Intake(repo)
    renderer = preview_refs.Renderer()
    issued = []

    def check(conflict):
        head = repo.head()
        entries = repo.snapshot().knowledge
        assert set(entries) == ({_OTHER, duplicate, _ID} if conflict else {_OTHER, duplicate})
        for owner in (_OTHER, duplicate):
            assert entries[owner]["fragments"][0]["facts"] == [reading]
        assert knowledge_previews.blocked(entries) == ({(owner, 0) for owner in entries} if conflict else set())
        for key, ref in issued:
            with pytest.raises(catalog.StaleRevision):
                renderer.read(intake, key, "", ref, "info", 0, 0)
        for key, index in readers.items():
            with preview_candidates.capture() as candidates:
                result = index.search_knowledge("A1 低速 流量")
            assert (result["materialsVersion"], result["materialsEpoch"]) == (head.active, head.epoch)
            if conflict:
                assert not result["results"] and not candidates
            else:
                assert result["results"] == [{"content": reading}]
                item, = preview_refs.register(intake, key, "", head.revision, candidates)
                assert renderer.read(intake, key, "", item["ref"], "info", 0, 0)["text"] == reading
                assert (key, item["ref"]) not in issued
                issued.append((key, item["ref"]))

    check(conflict=False)
    _publish(repo, _original(repo, _ID, "c.csv", disputed))
    check(conflict=True)
    _withdraw(repo)
    check(conflict=False)
    _publish(repo, _original(repo, _ID, "c.csv", disputed))
    check(conflict=True)


@pytest.mark.parametrize("separator,public", [(" · ", True), (" / ", False), (" 目录/内部/ ", False)])
def test_supported_native_chart_keeps_its_title_and_points_together(separator, public):
    title = f"读数{separator}秒"
    chart = etree.fromstring(
        f"<chartSpace><title><t>{title}</t></title><ser>"
        '<cat><pt idx="0"><v>A</v></pt><pt idx="1"><v>B</v></pt></cat>'
        '<val><pt idx="0"><v>2</v></pt><pt idx="1"><v>5</v></pt></val></ser></chartSpace>'
    )
    text = knowledge_office._chart(chart)
    assert text.splitlines() == [title, "系列 1 cat 0=A 1=B", "系列 1 val 0=2 1=5"]
    part = knowledge_understand.extract(dict(location="工作表 1 绘图 1 图表 1", text=text))
    part["automatic"] = [text]
    item = accepted(dict(fragments=[part]))
    assert evidence_projection.approved(part, item["skipLayout"])[0]["decision"] == "supported"
    projected, = database.serving_pair(item)["fragments"]
    assert projected["facts"] == projected["approved"] == ([text] if public else [])
