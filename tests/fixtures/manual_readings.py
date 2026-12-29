"""Visual observations, numbered evidence and independent review replies."""
import json

from tests.fixtures.manual_search import SETTINGS

from vastarmorai_mcp_materials import knowledge, preview_candidates
from vastarmorai_service_manager.materials_sync.knowledge_understand import visual_fact


def _reading(**changes):
    return {"subject": "ORIOLE", "condition": "QUIET", "metric": "排量", "value": "+18.60", "unit": "L/min", **changes}


def _source(**changes):
    return {"location": "图片 总览", "image": b"synthetic visual", "text": "", "records": [], **changes}


def _proposal(*facts):
    return json.dumps({"summary": "未核实的解释不得作为独立证据", "blocked": False,
                       "facts": facts, "uncertain": ""}, ensure_ascii=False)


def _blind(*facts, blocked=False):
    return json.dumps({"blocked": blocked, "facts": facts}, ensure_ascii=False)


_FULL = _reading()
_LABEL = visual_fact(_FULL)


def _search(repo):
    with preview_candidates.capture() as refs:
        answer = knowledge.search(SETTINGS, repo.head(), repo.snapshot().knowledge, "ORIOLE 排量", 5)
    return [r["content"] for r in answer["results"]], list(refs)
