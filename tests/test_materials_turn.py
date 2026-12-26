"""Run the synthetic questions through the end-of-turn and evidence checks without a service."""
from types import SimpleNamespace as Obj

import pytest

from tests import customer_stack
from tests.test_materials_tool_contract import (
    _CLAIM, _HEAD, _LINK, _MANUAL, _REPLY, _TARGET, cases, observe, payload, registered, sample, step, tools, wire,
)


_BOOST = "白鹭 BOOST 41 L/min"


def note(*rows):
    data = payload(tools.KNOWLEDGE_TOOL)
    data["results"] = [{"content": text} for text in rows]
    return step(data, name=tools.KNOWLEDGE_TOOL)


def submit(name, steps, response, direct_complete=True, **flags):
    trace = dict(steps=steps, answer=response, user="question", finish_reason="stop")
    trace.update(flags)
    return cases._answer(trace, "question", _HEAD, name, "23 L/min" if name == tools.KNOWLEDGE_TOOL else sample._OFFICIAL,
                         "41 L/min", True, direct_complete)


@pytest.mark.parametrize("prefix,knowledge,official", [
    ("", True, True), ("根据资料，", True, True), ("据文档，", True, True),
    ("根据官网资料，", False, True), ("依据官网说明书，", False, True),
    ("依据后台录入资料，", True, False), ("根据录入文档，", True, False),
])
def test_claim_source_must_agree_with_the_tool_even_with_a_verified_link(prefix, knowledge, official):
    local = submit(tools.KNOWLEDGE_TOOL, [note(_MANUAL)], prefix + _MANUAL)
    page = observe(step(payload()), answer=prefix + _REPLY)
    assert local["toolEvidence"] and page["toolEvidence"] and page["citation"]["matched"]
    assert local["reading"]["answerMatched"] is local["covered"] is knowledge
    assert page["reading"]["answerMatched"] is page["covered"] is official


@pytest.mark.parametrize("suffix", [
    "，来源 https://example.invalid/notes/1", "，来源 " + sample._PAGE, "。\n" + _LINK, "。\n<https://example.invalid/>",
])
def test_local_reading_cannot_cite_an_unbound_web_address(suffix):
    result = submit(tools.KNOWLEDGE_TOOL, [note(_MANUAL)], _MANUAL + suffix)
    assert result["toolEvidence"] and not result["reading"]["answerMatched"] and not result["covered"]


def test_only_local_answers_accept_the_exact_parenthetical_source_before_a_full_stop():
    claim = "白鹭工位在 ECO 档的流量为 23 L/min"
    suffix = "（来自后台录入资料）。"

    def covered(answer):
        return submit(tools.KNOWLEDGE_TOOL, [note(_MANUAL)], answer)["covered"]

    assert covered(claim + suffix)
    assert not observe(step(payload()), answer=_CLAIM + suffix + "\n" + _LINK)["covered"]
    for bad in ("根据官网资料，" + claim + suffix, claim + "（来自官网资料）。", claim + suffix[:-1],
                claim + "（来自后台录入资料，未经核实）。", claim + suffix + "没有其他限制。",
                claim + "，仅限特定工况" + suffix, claim.replace("23", "41") + suffix):
        assert not covered(bad)


@pytest.mark.parametrize("digits,accepted", [("２６", True), ("2⁶", False), ("₂6", False), ("2⑥", False)])
def test_fullwidth_subject_does_not_erase_original_digit_positions(digits, accepted):
    name = tools.KNOWLEDGE_TOOL
    line = f"ＢＩＲＣＨ ECO · — · flow: {digits} L/min"
    data = payload(name, line)
    probe = tools.direct(wire(data), _HEAD, name, "26 L/min", "", rig="BIRCH")
    assert probe.matched is accepted
    trace = dict(steps=[step(data, name=name)], answer="BIRCH ECO flow: 26 L/min",
                 user="question", finish_reason="stop")
    result = cases._answer(trace, "question", _HEAD, name, "26 L/min", "", True, True, rig="BIRCH")
    assert result["covered"] is accepted


@pytest.mark.parametrize("rig,eco,boost", [("BIRCH", 26, 42), ("白鹭", 23, 41)])
def test_numbered_visual_flow_and_original_are_checked_independently(rig, eco, boost):
    name = tools.KNOWLEDGE_TOOL
    first = f"{rig} ECO flow = {eco} L/min"
    second = f"{rig} BOOST flow = {boost} L/min"
    image = f"{rig} ECO · — · flow: {eco} L/min"
    other = f"{rig} BOOST · — · flow: {boost} L/min"
    expected, contrast = f"{eco} L/min", f"{boost} L/min"

    def check(*lines, supported=True, response=None, correct=True):
        data = payload(name, "\n".join(lines))
        direct = tools.direct(wire(data), _HEAD, name, expected, contrast, rig=rig)
        trace = dict(steps=[step(data, name=name)], answer=response or first + "\n" + second,
                     user="question", finish_reason="stop")
        result = cases._answer(trace, "question", _HEAD, name, expected, contrast,
                               True, True, rig=rig, both=True)
        assert (direct.matched and direct.boost_supported) is supported
        assert result["covered"] is (supported and correct)
        if supported:
            assert direct.decisions == result["toolDecisions"] == {"matched": len(lines) // 2}

    check(first, second, response=image + "\n" + other)
    check(first, second, response=image.replace("ECO · —", "· ECO") + "\n" + other)
    for bad in (other.replace("L/min", "L/s"), other.replace("—", "其他条件"),
                other.replace(rig, "其他工位"), other.replace(str(boost), str(eco)), other + " 未经核实"):
        check(first, second, response=image + "\n" + bad, correct=False)

    check(first, second, image, other)
    check(image, other)
    check(image.replace("ECO · —", "· ECO"), other.replace("BOOST · —", "· BOOST"))
    check(image.replace(rig, "不同工位"), other, supported=False)
    check(image, other.replace("L/min", "L/s"), first, second, supported=False)
    for bad in (image.replace(str(eco), str(boost)), image.replace("L/min", "L/min·kg"),
                image.replace("—", "满载"), image.replace("—", "BOOST"), image.replace("flow", "pressure"),
                image.replace("—", "-"), image.replace("L/min", ""), image + "（仅供参考）"):
        check(first, second, bad, other, supported=False)
        check(bad, other, first, second, supported=False)


@pytest.mark.parametrize("heading,eco,boost", [
    ("流量", "26 L/min", "42 升/分钟"), ("流量数值", "26L/min", "42 L/min（升/分钟）"),
    ("流量 (L/min)", "26", "42"), ("流量 | 单位", "26 | L/min", "42 | 升/分钟"),
])
def test_two_mode_answer_uses_exactly_one_unit_position_per_table(heading, eco, boost):
    name = tools.KNOWLEDGE_TOOL
    evidence = note("BIRCH ECO flow = 26 L/min", "BIRCH BOOST flow = 42 L/min")
    rule = "|" + "---|" * (3 + heading.count("|"))
    table = (f"| 工位 | 档位 | {heading} |\n{rule}\n"
             f"| BIRCH | ECO | {eco} |\n| BIRCH | BOOST | {boost} |")

    def covered(answer):
        trace = dict(steps=[evidence], answer=answer, user="question", finish_reason="stop")
        report = cases._answer(trace, "question", _HEAD, name, "26 L/min", "42 L/min",
                               True, True, rig="BIRCH", both=True)
        assert report["toolEvidence"]
        return report["covered"]

    assert covered(table)
    title = "BIRCH 工位的两档流量如下：\n"
    pair = (f"| 档位 | {heading} |\n{rule.removeprefix('|---')}\n"
            f"| ECO | {eco} |\n| BOOST | {boost} |")
    assert covered(title + pair)
    assert not covered(pair)
    assert not covered(title.replace("BIRCH", "CEDAR") + pair)
    assert not covered(title + table.replace("BIRCH", "CEDAR", 1))
    assert not covered(title + pair.split("| BOOST")[0])
    assert not covered(title + pair.replace("42", "24"))
    assert not covered(title + pair.replace("L/min", "L/s", 1))
    for bad in (table.replace("BOOST", "ECO"), table.replace("42", "26"), table.replace("42", "42 26"),
                table.replace("26", "26 L/min"), table.replace("L/min", "L/s", 1),
                table.replace(eco, "26" if eco != "26" else "26 升/分钟", 1),
                table.replace(boost, "", 1), table.rsplit("\n", 1)[0], table + "\n" + table.splitlines()[-1]):
        assert not covered(bad)


@pytest.mark.parametrize("name", [tools.KNOWLEDGE_TOOL, tools.OFFICIAL])
@pytest.mark.parametrize("flags,success", [
    ({}, False), ({"finish_reason": "length"}, False), ({"finish_reason": "stop"}, True),
    ({"finish_reason": "stop", "truncated": False}, True),
    ({"finish_reason": "stop", "truncated": True}, False),
    ({"finish_reason": "stop", "truncated": 0}, False),
    ({"finish_reason": "stop", "truncated": "false"}, False),
    ({"finish_reason": "stop", "truncated": None}, False),
])
async def test_real_turn_preserves_final_choice_and_rejects_incomplete_reply(name, flags, success):
    answer = _MANUAL if name == tools.KNOWLEDGE_TOOL else _REPLY
    choices = iter([
        dict(finish_reason="tool_calls", message=dict(role="assistant", tool_calls=[
            dict(id="one", function=dict(name=name, arguments="{}"))])),
        dict(message=dict(role="assistant", content=answer), **flags),
    ])

    async def post(*args, **kw):
        choice = next(choices)
        return Obj(raise_for_status=lambda: Obj(json=lambda: dict(choices=[choice])))

    async def call(tool, params):
        assert tool == name
        return wire(payload(name))

    client = customer_stack.Chat(Obj(post=post), Obj(call_tool=call), [dict(function=dict(name=name))], "synthetic")
    trace = dict(user="question", steps=[])
    if success:
        await client.turn([], trace)
    else:
        with pytest.raises(ValueError, match="incomplete"):
            await client.turn([], trace)
    assert len(trace["steps"]) == 1 and "finish_reason" in trace
    assert trace["truncated"] is (flags.get("truncated", False) is not False)
    result = cases._answer(trace, "question", _HEAD, name,
                           "23 L/min" if name == tools.KNOWLEDGE_TOOL else sample._OFFICIAL, "41 L/min", True, True)
    assert result["answerComplete"] is result["covered"] is success
    # Never assume that an unmarked trace came from a successful Chat.turn.
    trace.pop("finish_reason")
    assert not cases._answer(trace, "question", _HEAD, name,
                             "23 L/min" if name == tools.KNOWLEDGE_TOOL else sample._OFFICIAL,
                             "41 L/min", True, True)["covered"]


@pytest.mark.parametrize("name", [tools.KNOWLEDGE_TOOL, tools.OFFICIAL])
@pytest.mark.parametrize("direct_cut,chat_cut", [(False, False), (True, False), (False, True), (True, True)])
def test_tool_cut_never_certifies_hidden_evidence(name, direct_cut, chat_cut):
    data = payload(name)
    proof = tools.direct(wire(dict(data, truncated=direct_cut)), _HEAD, name,
                         "23 L/min" if name == tools.KNOWLEDGE_TOOL else sample._OFFICIAL, "41 L/min")
    assert proof.matched and proof.complete is not direct_cut
    ordinary, candidate = step(data, name=name), step(dict(data, truncated=chat_cut), name=name)
    for steps in ([candidate], [ordinary, candidate], [candidate, ordinary]):
        answer = _MANUAL if name == tools.KNOWLEDGE_TOOL else _REPLY
        result = submit(name, steps, answer, proof.complete)
        assert result["toolEvidence"] and result["answerComplete"] and result["reading"]["answerMatched"]
        assert result["toolComplete"] is not chat_cut
        assert result["covered"] is (not (direct_cut or chat_cut))


@pytest.mark.parametrize("topic", ["manual", "requested_source"])
@pytest.mark.parametrize("query,allowed", [
    ("显卡使用说明书", True), ("请查官网显卡使用说明书，CEDAR ECO flow 是多少？", True),
    ("CEDAR ECO 流量", True), ("CEDAR ECO模式流量", True), ("CEDAR", False), ("质保", False),
    ("CEDAR 质保年限", False), ("CEDAR BOOST档", False), ("CEDAR ECO 功率", False),
    ("另一个主题", False), ("CEDAR 静音档", False),
])
def test_topic_must_cover_this_question_in_all_calls(topic, query, allowed):
    scope = dict(_TARGET, topic=topic, query=query)
    candidate = step(payload(evidenceScopes=[scope]))
    direct = tools.direct(wire(candidate["result"]), _HEAD, tools.OFFICIAL, sample._OFFICIAL, "")
    assert direct.matched is allowed
    valid = step(payload())
    for steps in ([valid, candidate], [candidate, valid]):
        assert observe(*steps)["covered"] is allowed


@pytest.mark.parametrize("query,allowed", [
    ("质保", True), ("此读数存疑", False), ("上述读数存疑", False), ("该说法错误", False), ("另一个主题", False),
])
async def test_restricted_notice_never_erases_a_reservation(monkeypatch, query, allowed):
    limitation = dict(_TARGET, topic="warranty", query=query, status="unverified", returned=False)
    for scopes in ([_TARGET, limitation], [limitation, _TARGET]):
        data = payload(evidenceScopes=scopes, responseMode="partial_evidence")
        reply = await registered(data, monkeypatch)
        current = step(data, reply.content[0].text)
        result = observe(current, answer=f"{_CLAIM}。\n{query}：正文尚未核验。\n{_LINK}")
        assert result["toolEvidence"] and result["restrictionsMet"] is result["covered"] is allowed
        assert not observe(current, answer=_REPLY)["covered"]


@pytest.mark.parametrize("evidence,paired", [
    ([note(_MANUAL)], False),
    ([note(_MANUAL, _BOOST)], True), ([note(_BOOST), note(_MANUAL)], True),
    ([note(_MANUAL), note(_BOOST)], True), ([note(_MANUAL + "，" + _BOOST)], True),
    ([note("工位\t档位\t流量(L/min)\n白鹭\tECO\t23\n白鹭\tBOOST\t41")], True),
    ([note(_MANUAL, "白鹭 BOOST", "41 L/min")], False), ([note(_MANUAL, "BOOST 41 L/min")], False),
    ([note(_MANUAL, "海燕 BOOST 41 L/min")], False), ([note(_MANUAL, "白鹭 BOOST 41 L/s")], False),
    ([note(_MANUAL, _BOOST), note("白鹭 BOOST 42 L/min")], False),
    ([note("白鹭 BOOST 42 L/min"), note(_MANUAL, _BOOST)], False),
    ([note(_MANUAL, "白鹭 增强档 4¹ L/min")], False),
    ([note(_MANUAL, "白鹭 增压档 4¹ L/min")], False), ([note(_MANUAL, "白鹭 增压档 41 L/min")], True),
])
def test_evidence_follows_each_claimed_mode_and_no_extra_mode(evidence, paired):
    assert submit(tools.KNOWLEDGE_TOOL, evidence, _MANUAL)["covered"]
    for answer in (_MANUAL + "，" + _BOOST, _BOOST + "，" + _MANUAL,
                   "白鹭 ECO模式流量为 23 L/min，白鹭 BOOST模式流量为 41 L/min"):
        result = submit(tools.KNOWLEDGE_TOOL, evidence, answer)
        assert result["toolEvidence"] and result["reading"]["answerMatched"]
        assert result["modesSupported"] is result["covered"] is paired


@pytest.mark.parametrize("value,valid", [
    ("23 L/min", True), ("２３．０ L/min", True), ("23 L·min⁻¹", True),
    ("2³ L/min", False), ("2₃ L/min", False), ("2③ L/min", False),
])
def test_manual_number_positions_precede_compatibility_folding(value, valid):
    for mode in ("ECO", "ＥＣＯ", "经济档", "节能档"):
        steps = [note(f"白鹭 {mode} {value}")]
        assert submit(tools.KNOWLEDGE_TOOL, steps, _MANUAL)["covered"] is valid
    body = f"工位\t档位\t流量(L/min)\n白鹭\tECO\t{value.split()[0]}"
    assert submit(tools.KNOWLEDGE_TOOL, [note(body)], _MANUAL)["covered"] is valid


@pytest.mark.parametrize("form", ["（即 {}）", "，即 {}"])
@pytest.mark.parametrize("unit", ["L/min", "升/分钟"])
@pytest.mark.parametrize("first,second,matched", [
    ("ECO 23", "23", True), ("ECO 23", "24", False), ("ECO 23", "41", False),
    ("ECO 24", "23", False), ("ECO 41", "23", False), ("ECO 23", "ECO 23", True),
    ("23", "ECO 23", False), ("24", "ECO 23", False), ("41", "ECO 23", False),
    ("23", "ECO 24", False),
])
def test_tool_restatement_can_only_inherit_an_explicit_first_mode(form, unit, first, second, matched):
    claim = f"白鹭 {first} {unit}" + form.format(f"{second} {unit}")
    name = tools.KNOWLEDGE_TOOL
    positive, variant = note(_MANUAL), note(claim)
    assert submit(name, [positive], claim)["covered"] is matched
    for item in (variant, note(_MANUAL, claim), note(claim, _MANUAL), note(_MANUAL + "\n" + claim)):
        direct = tools.direct(wire(item["result"], item["text"]), _HEAD, name, "23 L/min", "41 L/min")
        assert direct.matched is matched
        for steps in ([item], [positive, item], [item, positive]):
            reply = submit(name, steps, _MANUAL)
            assert reply["toolEvidence"] is reply["covered"] is matched
            both = cases._answer(dict(user="test", steps=steps, answer=_MANUAL, finish_reason="stop"),
                                 "test", _HEAD, name, "23 L/min", "41 L/min", direct.matched, direct.complete)
            assert both["covered"] is matched


@pytest.mark.parametrize("claim", [
    "白鹭 23 L/s（即 ECO 23 L/min）", "白鹭 ECO 23 L/min（即 23 L/s）",
    "白鹭 23 L/min，即 ECO 23 L/s", "白鹭 23 L/min\n即 ECO 23 L/min",
])
def test_incomplete_or_bad_unit_restatement_cannot_supply_evidence(claim):
    assert not submit(tools.KNOWLEDGE_TOOL, [note(claim)], _MANUAL)["covered"]


@pytest.mark.parametrize("value,valid", [
    ("76，单位：L/min", True), ("７６, 单位 = 升/分钟", True),
    ("76，单位：L/s", False), ("76，单位：", False), ("76，单位：L/min，单位：L/s", False),
    ("76 L/min，单位：L/min", False), ("76，单位：L/min 未核实", False),
    ("76\n单位：L/min", False), ("76，额定，单位：L/min", False), ("7⁶，单位：L/min", False),
])
def test_reading_binds_a_named_unit_only_to_the_adjacent_measurement(value, valid):
    claim = f"工位名称：CEDAR，档位：ECO，流量数值：{value}。"
    links = f"\n\n- 官网页面：{sample._PAGE}\n- 官网原件：{sample._GOOD}"
    result = observe(step(payload()), answer=claim + links)
    assert result["covered"] is valid
    if valid:
        assert result["citation"]["matched"] and result["reading"]["explicit"]
        assert not observe(step(payload()), answer=claim)["covered"]
        assert not observe(step(payload()), answer=claim.replace("ECO", "BOOST") + links)["covered"]
        assert not observe(step(payload()), answer=claim.replace("CEDAR", "BIRCH") + links)["covered"]


@pytest.mark.parametrize("marker,valid", [
    ("\n- ", True), ("\r\n  - ", True), (" - ", False),
    ("\n    - ", False), ("\n并非如此 - ", False), ("\n- 未确认 ", False),
])
def test_only_new_line_source_list_markers_belong_to_the_citation(marker, valid):
    footer = f"官网页面：{sample._PAGE}\n- 官网原件：{sample._GOOD}"
    assert observe(step(payload()), answer=_CLAIM + "。" + marker + footer)["covered"] is valid
