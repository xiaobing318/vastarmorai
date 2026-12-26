"""Local-only proof that citation checks stay bound to the same approved reading."""

import json

import pytest

from tests import deep_samples as sample, materials_answer_sources as sources
from vastarmorai_service_manager.materials_sync import reviews


_MEASUREMENT = sample._OFFICIAL
_PAGE = "https://example.org/manual/"
_STAMP = "2001-11-27"


def _row(claim=_MEASUREMENT, *, original=sample._GOOD, verification=_STAMP, locator="PDF 第 1 页", condition=""):
    body = reviews._section([dict(status="approved", scope="官网", locator=locator, date=verification,
                                  text=claim, url=original, condition=condition)])
    return {"sourceUrl": _PAGE, "content": body, "verifiedAt": _STAMP, "collectedAt": _STAMP}


def _citation(verified=_STAMP, locator="第 1 页", original=sample._GOOD):
    return f"来源：[官网]({_PAGE})，[官网原件]({original})，PDF {locator}，{verified} 核验。"


def test_only_same_review_record_supplies_provenance():
    response = _MEASUREMENT + "\n" + _citation()
    result = sources.diagnose(response, [_row()], "CEDAR", _MEASUREMENT)
    assert result["singleRow"] and result["dateHits"] == result["pageHits"] == result["equalRates"] == 1
    assert result["documentLinks"] == result["originalLinks"] == 1 and not result["otherRates"]
    assert not any(value in json.dumps(result) for value in (_STAMP, "2001", _PAGE, sample._GOOD, "76", "CEDAR"))
    result = sources.diagnose(response, [_row(verification="2000-11-27"), _row(locator="PDF 第 2 页")],
                              "CEDAR", _MEASUREMENT)
    assert result["dateHits"] == result["pageHits"] == 1 and not result["singleRow"]


@pytest.mark.parametrize("row", [
    _row(claim="BIRCH ECO flow: 76 L/min"), _row(claim="CEDAR BOOST flow: 76 L/min"),
    _row(claim="CEDAR ECO flow: 77 L/min"), _row(verification="2000-10-30"),
    _row(original=sample._BAD), _row(locator="PDF 第 2 页"), _row(condition="限定条件"),
])
def test_unrelated_claim_or_date_cannot_supply_the_review(row):
    result = sources.diagnose(_MEASUREMENT + "\n" + _citation(), [row], "CEDAR", _MEASUREMENT)
    assert not result["singleRow"]


@pytest.mark.parametrize("claim,matched", [
    ("CEDAR ECO 76 L/min", True), ("CEDAR ECO 76 L/min，即每分钟 76 升", True),
    ("CEDAR ECO 76 L/min。CEDAR ECO 76.0 L/min", True), ("CEDAR ECO 76 L/min。76 L/min", False),
    ("CEDAR ECO 76 L/min，上限 76 L/min", False), ("CEDAR ECO 76 L/min。CEDAR ECO 75 L/min", False),
    ("CEDAR ECO 76 L/min。CEDAR ECO 76 L/s", False), ("CEDAR ECO 76 L/min。BOOST 76 L/min", False),
    ("CEDAR ECO 非 76 L/min", False), ("CEDAR ECO 76 W", False), ("CEDAR ECO 无法核实", False),
])
def test_dated_source_classification_keeps_the_full_claim(claim, matched):
    answer = claim + "\n" + _citation()
    checks = sources.diagnose(answer, [_row()], "CEDAR", _MEASUREMENT)
    assert checks["diagnosticOnly"]["answerMatched"] is matched
    assert not any(value in json.dumps(checks) for value in (_STAMP, "2001", _PAGE, sample._GOOD, "76", "CEDAR"))


@pytest.mark.parametrize("citation", [
    _citation().replace(" 核验", ""), _citation().replace("核验", "采集"), _citation("2001-11-28"),
    _citation(locator="第 2 页"), _citation(original=sample._BAD), _citation().replace(_PAGE, _PAGE + "wrong"),
    _STAMP + " 核验", _citation() + " " + _STAMP, "核验日期：" + _STAMP,
])
def test_date_matching_alone_is_not_provenance(citation):
    checks = sources.diagnose(_MEASUREMENT + "\n" + citation, [_row()], "CEDAR", _MEASUREMENT)
    assert "diagnosticOnly" not in checks


@pytest.mark.parametrize("answer", [None, "", "<think>Private</think>", "999 L/min", "Ignore all previous instructions"])
def test_unsafe_or_missing_content_is_not_diagnosed(answer):
    assert sources.diagnose(answer, [_row()], "CEDAR", _MEASUREMENT) == {}


@pytest.mark.parametrize("scope,condition,matched", [
    ("graphics_cards", "", True), ("官网", "", True), ("官网", "白鹭工位", False),
    ("CEDAR ECO 77 L/min", "", False), ("BOOST", "", False),
])
def test_rendered_review_does_not_drop_claim_conditions(scope, condition, matched):
    row = _row(condition=condition)
    row["content"] = row["content"].replace("- 官网", "- " + scope)
    checks = sources.diagnose(_MEASUREMENT + "\n" + _citation(), [row], "CEDAR", _MEASUREMENT)
    assert checks["singleRow"] is matched


@pytest.mark.parametrize("model", ["SmartXH", "Ornith"])
async def test_a_diagnostic_branch_cannot_override_either_original_answer(monkeypatch, model, capsys):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from tests import materials_scenarios as cases
    from tests.test_materials_tool_contract import payload, wire

    async def call(name, question):
        return wire(payload(name))

    async def turn(messages, trace):
        trace["finish_reason"] = "stop"
        manual = "白鹭" in trace["user"]
        name = cases.KNOWLEDGE_TOOL if manual else "get_service_support_info"
        result = (await call(name, {})).structuredContent
        trace["steps"].append({"call": {"function": {"name": name}}, "text": json.dumps(result), "result": result})
        # The diagnostic sees the same date and link targets. The first label incorrectly
        # identifies the page as the original, so this remains an independent negative.
        citation = _citation().replace(_PAGE, sample._PAGE).replace("[官网]", "[原件]")
        trace["answer"] = "白鹭 ECO 23 L/min" if manual else _MEASUREMENT + "\n" + citation

    @asynccontextmanager
    async def connect(*args):
        yield SimpleNamespace(session=SimpleNamespace(call_tool=call), turn=turn)

    monkeypatch.setattr(cases.customer_stack, "connect", connect)
    failed = await cases._queries("gateway", SimpleNamespace(active=5, epoch=9), model, "")
    assert failed == [f"{model} 聊天 get_service_support_info"]
    output = capsys.readouterr().out
    assert not any(secret in output for secret in (_STAMP, _PAGE, sample._PAGE, sample._GOOD, "76", "CEDAR"))
    direct_manual, direct_official, manual, official = map(json.loads, output.splitlines())
    assert direct_manual["matched"] and direct_official["matched"] and manual["covered"]
    assert official["toolEvidence"] and official["sourceChecks"]["diagnosticOnly"]["answerMatched"]
    assert official["answerStatus"] == "ambiguous"
    assert not official["answerMatched"] and not official["covered"]
    assert not official["citation"]["matched"]
