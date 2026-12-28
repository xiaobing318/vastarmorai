"""No services or models. Replay synthetic OpenAI streams and MCP replies through the public probe."""
from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace as NS

import httpx
import pytest

from tests import customer_stack, materials_campaign_chat as probe, materials_official_matrix as matrix
from tests import validation_report
from tests.test_materials_official_matrix import _document, _page, _reply


_KEY = "local-synthetic-credential"
_NAME = "get_products_info"
_ARGS = '{"query":"合成改写问题","limit":3}'
_URL = "https://example.invalid/secret-one"
_ANSWER = "GPU容量：13 GB\n来源\n- [官网](" + _URL + ")"


def _stream(*deltas, finish="stop", done=True):
    entries = [dict(index=0, delta=d, finish_reason=None) for d in deltas]
    entries.append(dict(index=0, delta={}, finish_reason=finish))
    wire = "".join("data: " + json.dumps({"choices": [c]}) + "\n\n" for c in entries)
    return wire + ("data: [DONE]\n\n" if done else "")


def _calls(*items):
    deltas = [dict(reasoning_content="内部推理"), dict(content="准备核对。")]
    for index, (name, args) in enumerate(items or [(_NAME, _ARGS)]):
        header = dict(index=index, id=f"call-{index}", type="function", function=dict(name=name))
        deltas.append(dict(tool_calls=[header]))
        for chunk in (args[:5], args[5:]):
            deltas.append(dict(tool_calls=[dict(index=index, function=dict(arguments=chunk))]))
    return _stream(*deltas, finish="tool_calls")


def _answer(text=_ANSWER):
    return _stream(dict(reasoning_content="内部推理"), dict(content=" "), dict(content=text))


@pytest.fixture
def rig(monkeypatch, tmp_path):
    monkeypatch.setattr(validation_report, "_source", lambda: "offline")
    head = NS(active=3, epoch=7)
    page = _page()
    page.raw = "绝不发送的私有原件"
    doc, other = _document(page), _document(_page("ServiceSupport/secret-two.md"))
    other.category = "ServiceSupport"
    docs = {d.relative_path: d for d in (doc, other)}
    fixture = NS(page=page, doc=doc, other=other, returned=doc, changes={}, exchanges=[], dispatched=[],
                 probe=matrix._probe(page))

    async def call(name, args):
        fixture.dispatched.append((name, args))
        if fixture.returned is None:
            return NS(isError=True)
        return _reply(head, args.get("query", ""), fixture.returned,
                      category=probe.TOOL_CATEGORIES[name], **fixture.changes)

    def verify(reply, query, category):
        return matrix._citation(reply, head, page, query, fixture.probe[1],
                                NS(restricted_paths={}, measurements={}), docs, section=category)

    async def ask(*responses, levels=(), model="fixture", gateway="http://127.0.0.1:4567"):
        responses = iter(responses)

        def serve(request):
            fixture.exchanges.append(request)
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            if isinstance(response, httpx.Response):
                return response
            return httpx.Response(200, text=response, headers={"content-type": "text/event-stream"})

        tools = [dict(type="function", function=dict(name=name, description="官网", parameters={}))
                 for name in [*probe.TOOL_CATEGORIES, customer_stack.KNOWLEDGE_TOOL]]
        report = validation_report.Report(tmp_path, "S9", "official", model=model)
        async with httpx.AsyncClient(base_url=gateway, transport=httpx.MockTransport(serve)) as client:
            chat = customer_stack.Chat(client, NS(call_tool=call), tools, model)
            with report.recording():
                result = await probe.ask(chat, key=_KEY, page=page, query=fixture.probe[0],
                                         expected=fixture.probe[1], run=report, levels=levels, verify=verify)
            assert "authorization" not in client.headers and not chat.model_key
        logged = report.path.read_text()
        assert not any(raw in logged for raw in (_KEY, "合成改写", "secret-one", "内部推理", page.raw, "13 GB"))
        event, = [entry for entry in map(json.loads, logged.splitlines()) if entry["step"] == "official-chat"]
        assert event["metrics"] == result and all(type(n) is int for n in result.values())
        fixture.digests = event["digests"]
        return result

    fixture.ask = ask
    return fixture


@pytest.mark.parametrize("model,levels", [("one", ()), ("two", ("low", "medium")), ("three", ("high",))])
async def test_independent_question_exact_evidence_and_first_visible_answer(rig, monkeypatch, model, levels):
    monkeypatch.setattr(probe, "time", NS(monotonic=iter([0, .01, .09, .11]).__next__))
    result = await rig.ask(_calls(), _answer(), model=model, levels=levels)
    assert result["chatQuestions"] == result["chatCompleted"] == result["chatCited"] == 1
    assert result["chatValueEvidence"] == result["chatValueSignal"] == result["chatCategoryCalls"] == 1
    assert result["chatInsufficient"] == result["chatConflict"] == result["chatFailures"] == 0
    assert result["chatFirstMs"] == 90 and result["chatElapsedMs"] == 110
    assert rig.dispatched == [(_NAME, json.loads(_ARGS))]
    first, final = rig.exchanges
    for req in rig.exchanges:
        assert req.url.path == "/v1/chat/completions" and req.headers["authorization"] == "Bearer " + _KEY
        body = json.loads(req.content)
        assert body["model"] == model and body["stream"] and body["max_tokens"] == 1024
        assert body.get("reasoning_effort") == ("low" if "low" in levels else None)
        assert {t["function"]["name"] for t in body["tools"]} == probe.TOOL_CATEGORIES.keys()
        assert not any(term in req.content.decode() for term in (_KEY, rig.page.raw, "内部推理"))
    assert json.loads(first.content)["messages"][-1] == dict(role="user", content=rig.probe[0])
    assert b"13 GB" not in first.content
    tool = json.loads(final.content)["messages"][-1]
    assert tool["role"] == "tool" and tool["tool_call_id"] == "call-0" and "13 GB" in tool["content"]
    assert rig.digests == dict(rig.page.original.identifiers(),
                               answer=sha256((" " + _ANSWER).encode()).hexdigest())


@pytest.mark.parametrize("name,args", [
    ("web_search", _ARGS), (customer_stack.KNOWLEDGE_TOOL, _ARGS),
    (_NAME, '{"query":"Q","limit":true}'), (_NAME, '{"query":"Q","limit":11}'),
    (_NAME, '{"query":"Q","query":"other"}'), (_NAME, '{"file":"/private"}'),
    (_NAME, "[]"), (_NAME, json.dumps(dict(query=_KEY))),
])
async def test_invalid_or_unoffered_parallel_call_blocks_entire_batch(rig, name, args):
    result = await rig.ask(_calls((_NAME, _ARGS), (name, args)))
    assert result["chatBlocked"] == result["chatInsufficient"] == 1
    assert result["chatToolCalls"] == result["chatCompleted"] == result["chatFailures"] == 0
    assert not rig.dispatched


@pytest.mark.parametrize("answer,conflict,cited", [
    (_ANSWER.replace("13 GB", "113 GB"), 1, 1),
    (_ANSWER.replace("13 GB", "13 MB"), 1, 1),
    ("GPU容量：11 GB\n" + _ANSWER, 1, 1),
    (_ANSWER.replace(_URL, _URL + "-more"), 0, 0),
    (_ANSWER.replace(_URL, _URL + "/other"), 0, 0),
    (_ANSWER.replace("GPU容量", "不是GPU容量"), 0, 1),
    (_ANSWER + "\nhttps://example.invalid/other", 0, 1),
    ("13 GB\n" + _URL, 0, 1),
])
async def test_lexical_hits_wrong_units_sources_and_conflicts_are_inconclusive(rig, answer, conflict, cited):
    result = await rig.ask(_calls(), _answer(answer))
    assert result["chatCited"] == cited and result["chatConflict"] == conflict
    assert result["chatInsufficient"] == result["chatCompleted"] == result["chatValueEvidence"] == 1
    assert result["chatValueSignal"] == result["chatFailures"] == 0


async def test_same_reading_wrong_page_and_tool_cannot_authenticate_answer(rig):
    rig.returned = rig.other
    result = await rig.ask(_calls(("get_service_support_info", _ARGS)), _answer())
    assert result["chatToolCalls"] == result["chatSourceUnavailable"] == result["chatUnsupported"] == 1
    assert result["chatCategoryCalls"] == result["chatCited"] == result["chatValueSignal"] == 0


async def test_verified_but_not_returned_scope_and_missing_field(rig):
    rig.changes.update(responseMode="partial_evidence", evidenceScopes=[dict(
        topic="product", query="合成改写问题", status="verified", returned=False,
        relativePath=rig.doc.relative_path, sourceUrl=rig.doc.source_url)])
    result = await rig.ask(_calls(), _answer())
    assert result["chatSourceUnavailable"] == result["chatUnsupported"] == 1
    assert result["chatFailures"] == result["chatValueEvidence"] == result["chatValueSignal"] == 0
    rig.changes.clear()
    rig.returned = NS(**vars(rig.doc) | {"body": "# " + rig.doc.title})
    result = await rig.ask(_calls(), _answer())
    assert result["chatCited"] == result["chatUnsupported"] == 1
    assert result["chatValueEvidence"] == result["chatValueSignal"] == 0


async def test_answer_without_tool_cannot_self_authenticate(rig):
    result = await rig.ask(_answer())
    assert result["chatToolCalls"] == result["chatValueSignal"] == result["chatCited"] == 0
    assert result["chatSourceUnavailable"] == result["chatUnsupported"] == result["chatCompleted"] == 1


async def test_conflicting_same_page_pairs_do_not_support_a_unique_value(rig):
    rig.doc.body += "\n- GPU容量：31 GB"
    result = await rig.ask(_calls(), _answer())
    assert result["chatCited"] == result["chatValueEvidence"] == result["chatEvidenceConflict"] == 1
    assert result["chatUnsupported"] == result["chatInsufficient"] == 1
    assert result["chatValueSignal"] == result["chatConflict"] == 0


async def test_approved_parallel_calls_require_distinct_ids_and_verified_outputs(rig):
    batch = _calls((_NAME, _ARGS), (_NAME, "{}"))
    result = await rig.ask(batch, _answer())
    assert result["chatToolCalls"] == result["chatCategoryCalls"] == 2
    assert result["chatValueSignal"] == 1
    messages = json.loads(rig.exchanges[-1].content)["messages"]
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["call-0", "call-1"]
    result = await rig.ask(batch.replace("call-1", "call-0"))
    assert result["chatToolCalls"] == 0 and result["chatBlocked"] == 1


async def test_tool_failure_stops_before_final_answer(rig):
    rig.returned = None
    result = await rig.ask(_calls(), _answer())
    assert len(rig.exchanges) == result["chatToolFailures"] == result["chatFailures"] == 1
    assert not result["chatCompleted"]


async def test_request_budget_does_not_dispatch_unusable_last_batch(rig):
    result = await rig.ask(*(_calls().replace("call-0", f"call-{i}") for i in range(4)))
    assert result["chatTruncated"] == result["chatInsufficient"] == 1
    assert len(rig.exchanges) == 4 and len(rig.dispatched) == 3


async def test_no_original_pair_keeps_citation_observable_but_value_unscored(rig):
    rig.doc.body = "无参数的栏目简介"
    rig.page.original = replace(rig.page.original, query=rig.doc.title, expected=())
    rig.probe = matrix._probe(rig.page)
    assert not rig.probe[1]
    result = await rig.ask(_calls(), _answer())
    assert result["chatNoExpected"] == result["chatInsufficient"] == result["chatCited"] == 1
    assert result["chatParameterQueries"] == result["chatConflict"] == result["chatValueSignal"] == 0


@pytest.mark.parametrize("untrusted", ["<think>内部推理</think>", _KEY])
async def test_untrusted_answer_is_neither_replayed_nor_hashed(rig, untrusted):
    result = await rig.ask(_calls(), _answer(untrusted + "\n" + _ANSWER))
    assert result["chatUntrusted"] == result["chatInsufficient"] == 1
    assert not result["chatCompleted"] and "answer" not in rig.digests


@pytest.mark.parametrize("fault", ["wrong_epoch", "wrong_owner", "unknown_passage"])
async def test_unverified_reply_is_never_forwarded_or_graded(rig, fault):
    if fault == "wrong_epoch":
        rig.changes["materialsEpoch"] = 1
    elif fault == "wrong_owner":
        rig.returned = NS(**vars(rig.doc) | {"source_url": rig.other.source_url})
    else:
        rig.returned = NS(**vars(rig.doc) | {"body": "不可披露" + _KEY})
    result = await rig.ask(_calls(), _answer())
    assert len(rig.exchanges) == result["chatFailures"] == result["chatEvidenceFailures"] == 1
    assert not result["chatCompleted"] and "answer" not in rig.digests


@pytest.mark.parametrize("response,reason", [
    (_stream(dict(content=_ANSWER), done=False), "chatStreamFailures"),
    (_stream(dict(content=_ANSWER), finish="length"), "chatTruncated"),
    (_answer() + _answer(), "chatStreamFailures"),
    (httpx.RemoteProtocolError(_KEY), "chatStreamFailures"),
    (httpx.ReadTimeout(_KEY), "chatTimeouts"),
    (httpx.Response(503, text=_KEY), "chatStreamFailures"),
    (httpx.Response(307, headers={"location": "https://outside.invalid/"}), "chatStreamFailures"),
])
async def test_disconnect_budget_timeout_and_application_failure_are_separate(rig, response, reason):
    result = await rig.ask(_calls(), response)
    assert result[reason] == 1 and len(rig.exchanges) == 2
    assert result["chatFailures"] + result["chatInsufficient"] + result["chatTimeouts"] == 1
    assert not result["chatCompleted"] and "answer" not in rig.digests


async def test_restricted_pages_and_untrusted_targets_never_reach_gateway(rig):
    result = await rig.ask(gateway="https://outside.invalid/")
    assert result["chatSetupFailures"] == 1
    rig.page.original = replace(rig.page.original, restricted=True)
    result = await rig.ask()
    assert result["chatBlocked"] == 1 and not rig.exchanges
