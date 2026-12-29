"""Markdown fragments and publication of revised documents."""
from hashlib import sha256

from tests.evidence_fixtures import accepted
from tests.fixtures.manual_store import _publish
from tests.pipeline_responses import staged

from vastarmorai_service_manager.materials_sync import (
    knowledge_files, knowledge_store, knowledge_understand, knowledge_worker,
)


def _read(text, name="notes.md"):
    return list(knowledge_files.iter_fragments(name, text.encode()))


def _items(parts):
    return {"data": accepted({"dataset": "环境", "fragments": parts})}


@staged
async def _confirm(request):
    return {**knowledge_understand.extract(request.keywords["fragment"]), "summary": "记录说明"}


_CR_TABLE = "\r".join(["甲" * 4000, "", "| 设备 | 结论 |", "|---|---|", "| B601 | 第一。已验证。 |",
                        "| B602 | 第二。已通过。 |", "", "后文" + "丙" * 90])


async def _read_edition(text, *, legacy=False, omit_first=False, **kwargs):
    name = "notes.txt" if legacy else "notes.md"
    data = text.encode()
    item = dict(name=name, id="4" * 32, dataset="one", data=data, related={}, digest=sha256(data).hexdigest())
    ids = dict(text="m", visual="v")

    async def confirm(request):
        if (omit_first and request.purpose in ("understand", "confirm")
                and request.keywords["fragment"]["location"] == "正文 第 1 段"):
            raise knowledge_worker.EmptyMaterial
        return "综合" if request.purpose == "synthesize" else await _confirm(request)

    result = await knowledge_worker.interpret(item, kwargs.pop("previous", None), {}, ids, confirm,
                                              lambda _: None, lambda: False, **kwargs)
    return {**item, **result, "name": "notes.md", "relatedDigests": []}


def _write_edition(repo, item):
    current = next(iter(knowledge_store.list_entries(repo)), {})
    _publish(repo, dict(item, baseRevision=repo.head().revision, expected=current.get("digest", ""),
                        expectedStamp=current.get("stamp", "")))
    return knowledge_store.entry(repo, item["id"])
