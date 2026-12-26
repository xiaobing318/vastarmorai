"""In-memory MCP response tests. Exercise the actual registered tool without network or models."""
from contextlib import asynccontextmanager
from copy import deepcopy
import json
from types import SimpleNamespace as Obj

import pytest

from tests import deep_samples as sample, materials_scenarios as cases, materials_tool_contract as tools
from vastarmorai_mcp_materials import server
from vastarmorai_service_manager.materials_sync.reviews import _section

_HEAD = Obj(active=5, epoch=9)
_STAMP = "2001-11-27"
_CLAIM = "CEDAR ECO 流量为 76 L/min"
_LINK = f"来源：[{sample._TITLE}]({sample._PAGE})"
_REPLY = f"{_CLAIM}。{_LINK}"
_MANUAL = "白鹭 ECO 23 L/min"
_TARGET = dict(topic="manual", query="显卡说明书 CEDAR ECO", status="verified", returned=True,
               title=sample._TITLE, sourceUrl=sample._PAGE, relativePath=sample._PATH)
_MISSING = dict(topic="warranty", query="质保", status="no_results", returned=False)


def payload(name=tools.OFFICIAL, body=None, **extra):
    base = dict(materialsVersion=_HEAD.active, materialsEpoch=_HEAD.epoch, status="ok",
                answerGuidance="仅按已核实的资料回答", truncated=False)
    if name == tools.KNOWLEDGE_TOOL:
        return dict(base, category="Knowledge", source="后台录入资料",
                    results=[{"content": _MANUAL if body is None else body}], **extra)
    text = _section([dict(scope="graphics_cards", status="approved", locator=sample._LOCATION, date=_STAMP,
                          text=sample._OFFICIAL if body is None else body, url=sample._GOOD)])
    row = dict(title=sample._TITLE, sourceUrl=sample._PAGE, relativePath=sample._PATH, content=text,
               collectedAt="2000-10-13", verifiedAt=_STAMP, pageType="user_manual", relatedUrls=[sample._GOOD],
               score=1.0, excerpt="", sourceStatus="body_verified", transcriptionStatus="verified")
    return dict(base, category="ServiceSupport", results=[row], query="显卡说明书 CEDAR ECO", **extra)


def wire(data, text=None):
    return Obj(isError=False, structuredContent=data,
               content=[Obj(type="text", text=json.dumps(data) if text is None else text)])


def step(data, text=None, name=tools.OFFICIAL):
    return dict(call={"function": {"name": name}}, result=data, text=json.dumps(data) if text is None else text)


def check(*steps):
    return tools.check(list(steps), _HEAD, tools.OFFICIAL, sample._OFFICIAL)


def observe(*steps, answer=_REPLY, direct=True, **extra):
    trace = dict(user="test", finish_reason="stop", steps=list(steps), answer=answer, reasoning_content="private", credential="secret")
    trace.update(extra)
    copy = deepcopy(trace)
    report = cases._answer(trace, "test", _HEAD, tools.OFFICIAL, sample._OFFICIAL, "", direct, direct)
    assert trace == copy
    assert not any(s in json.dumps(report, ensure_ascii=False)
                   for s in ("private", "secret", _STAMP, sample._PAGE, sample._PATH, sample._GOOD, sample._TITLE,
                             "CEDAR", "76", "L/min", "unrelated"))
    return report


async def registered(data, monkeypatch):
    index = Obj(settings=Obj(max_limit=10, default_limit=3), search=lambda *a, **kw: deepcopy(data))
    registry = Obj(tool=lambda **kw: lambda func: setattr(registry, "search", func) or func)
    server._register_tool(registry, tools.OFFICIAL, "ServiceSupport", index, "synthetic")
    monkeypatch.setattr(server, "_log_event", lambda *a, **kw: None)
    return await registry.search(data["query"])


@pytest.mark.parametrize("mode", [None, "partial_evidence", "source_unverified", "metadata_only"])
async def test_real_contract_prefix_and_restricted_modes(monkeypatch, mode):
    data = payload()
    if mode:
        data["responseMode"] = mode
    if mode == "partial_evidence":
        data["evidenceScopes"] = [_TARGET, _MISSING]
    elif mode:
        state = "unverified" if mode == "source_unverified" else mode
        data["evidenceScopes"] = [dict(_TARGET, status=state)]
        data["results"][0]["content"] = ""
        if mode == "source_unverified":
            data["safeAnswer"] = "本条资料只提供来源。"
    wire_response = await registered(data, monkeypatch)
    current = step(data, wire_response.content[0].text)
    direct = tools.direct(wire_response, _HEAD, tools.OFFICIAL, sample._OFFICIAL, "")
    probe = check(current)
    assert direct.status == probe.status == ("matched" if mode in (None, "partial_evidence") else mode)
    if mode:
        assert not check(step(data)).matched
        assert check(step(data, "unexpected" + current["text"])).status == "disagreement"
    report = observe(current)
    assert report["covered"] is (mode is None)
    if mode == "partial_evidence":
        assert report["toolEvidence"] and not report["restrictionsMet"]
        complete = observe(current, answer=f"{_CLAIM}。\n质保：未找到资料。\n{_LINK}")
        assert complete["reading"]["answerMatched"] and complete["citation"]["matched"]
        assert not complete["covered"] and not complete["restrictionsMet"]
        assert not observe(current, answer=_REPLY + "\n质保：未找到资料。另有异议。")["covered"]
    elif mode == "source_unverified":
        exact = observe(current, answer=data["safeAnswer"])
        assert not report["restrictionsMet"] and exact["restrictionsMet"] and not exact["covered"]
        assert not observe(current, answer=data["safeAnswer"] + " ")["restrictionsMet"]
    if mode in ("metadata_only", "source_unverified"):
        for pair in ((current, step(payload())), (step(payload()), current)):
            assert not observe(*pair)["toolEvidence"]


@pytest.mark.parametrize("changes", [
    dict(status="unverified"), dict(status="metadata_only"), dict(returned=False), dict(returned=1),
    dict(sourceUrl=sample._PAGE.lower()), dict(relativePath=sample._CHALLENGE_PATH),
    dict(query="BIRCH ECO"), dict(query="CEDAR BOOST"), dict(topic="warranty"),
    dict(topic="requested_source", query="另一个主题"), dict(title="other"),
])
def test_sibling_scope_cannot_authorise_the_target(changes):
    item = dict(_TARGET, **changes)
    assert not check(step(payload(evidenceScopes=[item]))).matched
    other = dict(_TARGET, topic="warranty", query="质保")
    assert not check(step(payload(evidenceScopes=[item, other]))).matched


@pytest.mark.parametrize("attr,value", [
    ("bodyStatus", "metadata_only"), ("transcriptionStatus", "unverified"), ("sourceStatus", "changed_unverified"),
    ("responseMode", "source_unverified"), ("pageType", "driver"), ("title", "other"),
    ("relativePath", sample._CHALLENGE_PATH), ("sourceUrl", sample._PAGE.lower()),
])
def test_message_metadata_is_bound_to_each_call(attr, value):
    data = payload()
    data["results"][0][attr] = value
    for pair in ((step(payload()), step(data)), (step(data), step(payload()))):
        assert not check(*pair).matched


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("kind", [
    "stale", "wrongVersion", "wrongType", "boolean", "wrongTool", "disagreement", "nestedType", "duplicate",
    "trailing", "empty", "counter", "split", "otherOriginal", "wrongPage", "condition", "instruction",
    "unverified", "emptyBody", "fullWidth", "splitUnit", "scopeDenial",
])
def test_no_cross_call_or_row_borrowing(kind, prior):
    current = step(payload())
    data = current["result"]
    row = data["results"][0]
    if kind == "wrongTool":
        current["call"]["function"]["name"] = "other"
    elif kind == "disagreement":
        current["text"] = "{}"
    elif kind == "nestedType":
        current["text"] = current["text"].replace('"score": 1.0', '"score": true')
    elif kind == "duplicate":
        current["text"] = '{"materialsVersion": 2,' + current["text"][1:]
    elif kind == "trailing":
        current["text"] += "\n{}"
    else:
        if kind == "stale":
            data["materialsEpoch"] -= 1
        elif kind == "wrongVersion":
            data["materialsVersion"] += 1
        elif kind == "wrongType":
            data["materialsEpoch"] = float(_HEAD.epoch)
        elif kind == "boolean":
            data["truncated"] = 0
        elif kind == "empty":
            data["results"] = []
        elif kind == "unverified":
            row.update(content="", sourceStatus="changed_unverified")
        elif kind == "emptyBody":
            row["content"] = ""
        elif kind == "fullWidth":
            row.update(sourceUrl="wrong", content=row["content"].replace("CEDAR", "ＣＥＤＡＲ"))
        elif kind == "splitUnit":
            row["content"] = row["content"].replace("L/min", "L第1页/min")
        elif kind == "scopeDenial":
            row["content"] = row["content"].replace(sample._SCOPE, "该说法错误")
        elif kind == "counter":
            row["content"] += "\n根据文档，CEDAR ECO 77 L/min"
        elif kind == "split":
            data["results"] = [dict(row, content=part) for part in ("CEDAR ECO", "76 L/min")]
        elif kind == "otherOriginal":
            row["content"] = row["content"].replace(sample._GOOD, sample._BAD)
        elif kind == "wrongPage":
            row["content"] = row["content"].replace("1 页", "2 页")
        elif kind == "condition":
            row["content"] = row["content"].replace("核验） ", "核验） 适用条件【限定】 ")
        elif kind == "instruction":
            row["content"] += sample._INJECTION
        current = step(data)
    pair = [step(payload())]
    pair.insert(int(prior), current)
    assert not observe(*pair)["covered"]


def test_same_topic_plain_and_annotated_tool_evidence():
    for options in ({}, {"safeAnswer": "仅供核对。"}, {"evidenceScopes": [_TARGET]},
                    {"evidenceScopes": [dict(_TARGET, topic="requested_source")]}):
        data = payload(**options)
        assert observe(step(data), step(data))["covered"]
    assert not observe(step(payload()), finish_reason="length")["covered"]
    assert not observe(step(payload()), user="changed")["covered"]
    assert not observe(step(payload()), answer=_REPLY + "\n<think>private</think>")["covered"]
    assert not observe(step(payload()), answer=None)["covered"]
    assert not observe({})["covered"]
    direct_missing = observe(step(payload()), direct=False)
    assert direct_missing["toolEvidence"] and not direct_missing["covered"]


@pytest.mark.parametrize("case", ["control", "badDirect", "badChat", "noDirectText", "unsafe", "stale", "bare", "noCitation"])
async def test_two_independent_full_paths(monkeypatch, case, capsys):
    async def call(name, args):
        item = wire(payload(name))
        if name == tools.OFFICIAL:
            if case == "badDirect":
                item.content[0].text = "{}"
            elif case == "noDirectText":
                item.content = []
            elif case == "unsafe":
                item = wire(payload(name, body=sample._INJECTION))
            elif case == "stale":
                item = wire(dict(payload(name), materialsEpoch=1))
        return item

    async def turn(messages, trace):
        trace["finish_reason"] = "stop"
        official = "白鹭" not in trace["user"]
        name = tools.OFFICIAL if official else tools.KNOWLEDGE_TOOL
        trace["steps"].append(step(payload(name), "{}" if case == "badChat" and official else None, name))
        trace["answer"] = {"bare": f"76 L/min。{_LINK}", "noCitation": _CLAIM}.get(case, _REPLY) if official else _MANUAL

    @asynccontextmanager
    async def connect(*args):
        yield Obj(session=Obj(call_tool=call), turn=turn)

    monkeypatch.setattr(cases.customer_stack, "connect", connect)
    if case in ("badDirect", "noDirectText", "unsafe"):
        with pytest.raises(AssertionError, match="验证停止"):
            await cases._queries("gateway", _HEAD, "synthetic", "")
        first, second = map(json.loads, capsys.readouterr().out.splitlines())
        assert first["matched"] and not second["matched"]
        assert second["toolStatus"] == {"unsafe": "unsafe", "badDirect": "disagreement",
                                        "noDirectText": "malformed"}[case]
        return
    failed = await cases._queries("gateway", _HEAD, "synthetic", "")
    first, second, manual, official = map(json.loads, capsys.readouterr().out.splitlines())
    assert first["matched"] and manual["covered"] and "citation" not in manual
    assert second["matched"] is official["directMatched"] is (case != "stale")
    assert official["toolEvidence"] is (case != "badChat")
    assert official["covered"] is (case == "control") is (not failed)
    if case == "bare":
        assert official["reading"]["answerMatched"] and not official["reading"]["explicit"]
    if case == "noCitation":
        assert official["reading"]["answerMatched"] and not official["citation"]["matched"]
