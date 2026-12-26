"""Explicit numbered review replies for controlled inference tests."""

import json


def official_draft(monkeypatch, part, original, binding):
    """Exercise the official review cursor with a supplied original and eligible numbered proposals."""
    from vastarmorai_service_manager.materials_sync import official_understanding as official

    def proposals(record, draft):
        for fragment in draft["fragments"]:
            for i, text in enumerate(fragment["pending"]):
                yield fragment, text, {"id": str(i), "index": i}, "", False

    monkeypatch.setattr(official.reviews, "proposals", proposals)
    monkeypatch.setattr(official, "_original", lambda *_: original)
    return {"_layout": 3, "binding": binding, "fragments": [part], "overview": "", "state": "ready"}


def response(*pairs, blocked=False):
    """Pairs of candidate and evidence ids may include a third field for a veto."""
    decisions = [{"candidate": i, "evidence": j, "decision": status[0] if status else "supported"}
                 for i, j, *status in pairs]
    return json.dumps({"blocked": blocked, "decisions": decisions})


def supported(request):
    """Simulate a reviewer independently supporting each entry in the same order."""
    prompt = request if isinstance(request, str) else request.keywords["prompt"]
    payload = json.loads(prompt.rsplit("\n", 1)[-1])
    return response(*((i, i) for i in range(min(len(payload["候选"]), len(payload["证据"])))))


def paired(blind, *pairs):
    """First read pixels without hints, then return only the stipulated numbered decisions."""
    from unittest.mock import AsyncMock

    return AsyncMock(side_effect=lambda request: (
        response(*pairs) if pairs else supported(request)
    ) if request.purpose == "align" else blind)
