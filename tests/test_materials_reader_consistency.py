"""Public readings and previews must agree with the active evidence."""

from lxml import etree
import pytest

from tests.evidence_fixtures import accepted
from tests.test_knowledge_store import _ID, _OTHER, _publish, _request, _withdraw, repo
from vastarmorai_mcp_materials import database, evidence_projection, knowledge_previews, preview_candidates
from vastarmorai_mcp_materials.config import MaterialSettings
from vastarmorai_mcp_materials.database_index import DatabaseIndex
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_files, knowledge_office, knowledge_understand, preview_refs,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


def test_both_readers_retire_duplicate_previews_when_a_conflict_returns(repo):
    reading = "A1 · 低速 · 流量: 3 mL/s"
    disputed = "对象,档位,流量(mL/s)\nA1,低速,6"

    def original(owner, name, text):
        item = _request(repo, identifier=owner, data=text.encode())
        views = knowledge_files.iter_fragments(name, item["data"], manual=True)
        item.update(name=name, related={}, fragments=[knowledge_understand.extract(view) for view in views])
        return accepted(item)

    duplicate = "3" * 32
    _publish(repo, original(_OTHER, "a.txt", reading), original(duplicate, "b.md", "\n" + reading))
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
    _publish(repo, original(_ID, "c.csv", disputed))
    check(conflict=True)
    _withdraw(repo)
    check(conflict=False)
    _publish(repo, original(_ID, "c.csv", disputed))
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
