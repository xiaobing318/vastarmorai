"""Controlled citation and reading boundaries for the synthetic official question."""

import json

import pytest

from tests import deep_samples as sample, materials_answer_sources as sources
from vastarmorai_service_manager.materials_sync import reviews


_PAGE = "https://example.invalid/Manual/"
_FILE = "https://example.invalid/Files/Cedar.pdf"
_TITLE = "隔离样本使用说明"
_STAMP = "2001-11-27"
_CLAIM = "CEDAR ECO 流量为 76 L/min"
_LINK = f"[官网页面]({_PAGE})"
_ORIGINAL = f"[官网原件]({_FILE})"
_TITLE_LINK = f"[{_TITLE}]({_PAGE})"
_META = f"（官网 PDF 第 1 页，{_STAMP} 核验）"
_FOOTER = "。来源：" + _LINK


def _row(*, stamp=_STAMP, page=_PAGE, file=_FILE, title=_TITLE, claim=sample._OFFICIAL,
         where="PDF 第 1 页", condition=""):
    body = reviews._section([dict(status="approved", scope="graphics_cards", locator=where, date=stamp,
                                  text=claim, url=file, condition=condition)])
    return {"sourceUrl": page, "relativePath": sample._PATH, "title": title, "collectedAt": "2001-11-20",
            "content": body, "verifiedAt": _STAMP}


def _check(answer, valid, *rows):
    claim, report = sources.verify(answer, list(rows or [_row()]), "CEDAR", sample._OFFICIAL)
    assert report["matched"] is valid
    assert not any(secret in json.dumps(report, ensure_ascii=False)
                   for secret in (_STAMP, _PAGE, _FILE, _TITLE, "CEDAR", "76 L/min", "secret"))
    return claim


@pytest.mark.parametrize("suffix", [
    "来源：" + _LINK, "来源：" + _TITLE_LINK, f"来源：<{_PAGE}>", "来源：" + _PAGE, "来源： " + _PAGE,
    "\n" + _PAGE, f"[参考]({_PAGE}) [链接]({_FILE})", _LINK + " " + _ORIGINAL, _ORIGINAL + "\n" + _LINK,
    _META + " 来源：" + _TITLE_LINK, _META + " 来源：" + _TITLE_LINK + " " + _ORIGINAL,
    f"核验日期：{_STAMP}，第 1 页，来源：" + _LINK, f"来源：{_LINK}，{_ORIGINAL}，PDF 第 1 页，{_STAMP} 核验。",
])
def test_supported_tail_is_removed_as_one_slice(suffix):
    for body in (_CLAIM, _CLAIM + "（每分钟 76 升）", _CLAIM + "，流量为 76 升/分钟", _CLAIM + "的说法错误",
                 _CLAIM + "，此读数存疑", _CLAIM + "。\nCEDAR BOOST 76 L/min"):
        assert _check(body + "。" + suffix, True) == body + "。" + ("\n" if suffix.startswith("\n") else "")


@pytest.mark.parametrize("snippet", [
    _ORIGINAL, f"[官网]({_PAGE.lower()})", f"[官网]({_PAGE}x)", f"[官网]({_PAGE}?other)",
    f"[官网]({_PAGE.rstrip('/')})", f"[官网]({_PAGE.replace('M', 'Ｍ')})", f"[官网页面]({_FILE}) {_LINK}",
    f"[{_TITLE}]({_FILE}) {_LINK}", f"{_TITLE} {_LINK}", "官网原件：" + _LINK,
    "!" + _LINK, "\\" + _LINK, "\x60" + _LINK + "\x60", "\n    " + _LINK, "\n> " + _LINK,
    "\n\x60\x60\x60markdown\n" + _LINK + "\n\x60\x60\x60", "\n~~~\n" + _LINK + "\n~~~", "text" + _PAGE,
    "来源：" + _PAGE + "。", _LINK.replace("](", "] ("), f"来源：<{_PAGE} >", _LINK + " 更多说明",
    _LINK + "。" + _CLAIM, _META.replace("1 页", "2 页") + _LINK, _META.replace("核验", "采集") + _LINK,
    _META.replace(_STAMP, "2001-11-20") + " " + _LINK, "核验日期：" + _STAMP + "。" + _ORIGINAL,
])
def test_an_address_alone_does_not_establish_an_exact_page_at_the_end(snippet):
    _check(_CLAIM + "。" + snippet, False)


@pytest.mark.parametrize("label", ["官网页面", "官网"])
@pytest.mark.parametrize("attachment", ["官网原件", "原件"])
@pytest.mark.parametrize("reverse", [False, True])
def test_short_roles_are_not_interchangeable_even_in_reverse_order(label, attachment, reverse):
    for page_label, file_label in ((label, attachment), (attachment, label), (label, label), (attachment, attachment)):
        links = [f"[{page_label}]({_PAGE})", f"[{file_label}]({_FILE})"]
        footer = " ".join(reversed(links) if reverse else links)
        _check(_CLAIM + "。" + footer, page_label == label and file_label == attachment)


@pytest.mark.parametrize("extra", ["说法错误", "未核实", "实际为 77 L/min", "未知文字"])
def test_unknown_labels_and_late_counterclaims_are_never_discarded(extra):
    for suffix in (f"。[{extra}]({_PAGE})", _FOOTER + "\n"*15 + extra):
        answer = _CLAIM + suffix
        assert _check(answer, False) == answer


@pytest.mark.parametrize("marker", ["第 1 页", "PDF 第1页", _STAMP + " 核验", _LINK, _META])
@pytest.mark.parametrize("left,right", [("CE", "DAR"), ("E", "CO"), ("流", "量"), ("7", "6"), ("L", "/min")])
def test_metadata_inside_a_token_can_never_join_its_two_halves(left, right, marker):
    answer = _CLAIM.replace(left+right, left+marker+right) + _FOOTER
    assert _check(answer, False) == answer


def test_same_review_must_support_every_optional_field_and_each_page_requires_its_own_link():
    answer = _CLAIM + "。" + _META + " 来源：" + _TITLE_LINK + " " + _ORIGINAL
    _check(answer, True, _row(), _row())
    _check(answer, False, _row(stamp="2001-11-20"), _row(where="PDF 第 2 页"))
    _check(answer, False, _row(title="其他标题"), _row(file=_FILE + "other"))
    _check(answer, False, _row(condition="限定条件"))
    _check(answer, False, _row(claim="CEDAR BOOST flow: 76 L/min"))
    _check(answer, False, _row(), _row(claim="CEDAR ECO flow: 77 L/min"))
    second = _row(page=_PAGE + "second")
    _check(_CLAIM + _FOOTER, False, _row(), second)
    _check(_CLAIM + _FOOTER + f" [官网]({_PAGE}second)", True, _row(), second)


@pytest.mark.parametrize("links", [_ORIGINAL, _LINK.replace(_PAGE, _PAGE + "other"), _PAGE.lower()])
def test_a_standalone_wrong_address_does_not_change_the_preceding_reading(links):
    assert _check(_CLAIM + "。来源：" + links, False) == _CLAIM + "。"


def test_unbound_bare_link_may_never_prove_a_source():
    reading, verdict = sources.verify(_CLAIM + " " + _PAGE, [], "CEDAR", sample._OFFICIAL)
    assert reading == _CLAIM + " " and not verdict["matched"]


_INLINE = _CLAIM.replace("76 L/min", "\x6076 L/min\x60")


@pytest.mark.parametrize(("body", "tail", "linked"), [
    (_INLINE, _LINK, True),
    (_CLAIM, " \t" + _LINK, False),
    (_CLAIM, "  \t 来源：" + _LINK, False),
    (_CLAIM, _LINK, True),
    (_CLAIM, _PAGE, True),
    (_CLAIM, " \t" + _PAGE, False),
    (_CLAIM, "   " + _LINK, True),
    (_CLAIM, "    " + _LINK, False),
    (_CLAIM, "\t" + _LINK, False),
    (_CLAIM, "\x60" + _LINK + "\x60", False),
    (_INLINE, "来源：" + _PAGE, True),
    (_CLAIM, "   \t<" + _PAGE + ">", False),
    (_CLAIM, "<" + _PAGE + ">", True),
], ids=list("ABCDEFGHIJKLM"))
def test_independent_footer_matches_observed_markdown_layout(body, tail, linked):
    answer = body + "。\n\n" + tail
    remaining = _check(answer, linked)
    if linked:
        # Only the source block may be removed. A code span in the claim must reach the reading check.
        assert remaining == body + "。\n\n" + tail.removesuffix(tail.lstrip())
    else:
        assert remaining == answer


@pytest.mark.parametrize("body,tail", [
    (_CLAIM + "\x60", _LINK),
    ("\x60" + _CLAIM, _LINK + "\x60"),
    ("\x6076\nL/min\x60", _LINK),
    ("\x60\x6076 L/min\x60\x60", _LINK),
    (_INLINE, "\x60" + _LINK + "\x60"),
    (_INLINE, "   \t" + _LINK),
    (_CLAIM, _LINK + "\n \t" + _ORIGINAL),
    (_CLAIM, _LINK + "\r\n  \t" + _ORIGINAL),
    (_CLAIM, "\x60\x60\x60\n" + _LINK + "\n\x60\x60\x60"),
    (_CLAIM, "  ~~~\n" + _LINK + "\n  ~~~"),
    (_INLINE, "  > " + _LINK),
    (_INLINE, "\\" + _LINK),
    (_INLINE, "!" + _LINK),
    (_INLINE, _LINK + "\n说法错误"),
    ("`76` L/min", _LINK),
    ("`76 L/min 的说法有误`", _LINK),
], ids=[f"markup-{i}" for i in range(1, 17)])
def test_ambiguous_code_and_tail_content_cannot_be_peeled_off(body, tail):
    answer = body + "。\n\n" + tail
    assert _check(answer, False) == answer


_LEAD = f"根据官网显卡使用说明书（PDF 第 1 页，{_STAMP} 核验）：\n\n"
_BODY = "**CEDAR 工位，ECO 档，流量 76 L/min。**"
_TAIL = "\n\n来源：\n- " + _TITLE_LINK


@pytest.mark.parametrize("extra", [
    "", " " + _ORIGINAL, f"（官网原件：<{_FILE}>）", f"（官网原件： {_FILE} ）",
])
@pytest.mark.parametrize("end", ["\n", "\r\n"])
def test_verified_page_lead_preserves_whole_claim(extra, end):
    response = (_LEAD + _BODY + _TAIL + extra).replace("\n", end)
    assert _check(response, True) == _BODY + end * 2


@pytest.mark.parametrize("invalid", [
    _LEAD.replace("第 1", "第 3") + _BODY + _TAIL,
    _LEAD.replace(_STAMP, "2001-11-20") + _BODY + _TAIL,
    _LEAD.replace("核验", "采集") + _BODY + _TAIL,
    _LEAD.replace("根据", "存疑，根据") + _BODY + _TAIL,
    _LEAD.replace("使用说明书", "报价表") + _BODY + _TAIL,
    _LEAD + _BODY + _TAIL.replace(_PAGE, _PAGE + "bad"),
    _LEAD + _BODY + _TAIL.replace(_TITLE, "未知"),
    _LEAD + _BODY + _TAIL.replace(_TITLE, "官网原件"),
    _LEAD + _BODY + _TAIL.replace(_PAGE, _FILE),
    _LEAD + _BODY + _TAIL + f"（官网原件：{_FILE}）",
    _LEAD + _BODY + _TAIL + f"（官网原件：{_FILE}",
    _LEAD + _BODY + _TAIL + f"（官网原件：<{_FILE}>",
    _LEAD + _BODY + _TAIL + f"（官网原件：<{_PAGE}>）",
    _LEAD + _BODY + _TAIL + f"（官网原件：<{_FILE}x>）",
    _LEAD + _BODY + _TAIL + " " + _ORIGINAL + "另有数据",
    _LEAD + _BODY + _TAIL + "，第 1 页",
    _LEAD + _BODY + _TAIL.replace("- ", "    "),
    _LEAD + _BODY + _TAIL.replace("- ", "  \t"),
    _LEAD + _BODY + _TAIL.replace(_TITLE_LINK, f"\x60{_TITLE_LINK}\x60"),
    _LEAD + _BODY + _TAIL.replace(_TITLE_LINK, "!" + _TITLE_LINK),
    _LEAD + _BODY + _TAIL.replace("\n\n", " "),
    _LEAD + _BODY + "\n另有未证声明" + _TAIL,
    _LEAD + _BODY, _LEAD + _BODY + _TAIL + " 999",
])
def test_bad_manual_lead_or_unbound_links_remain_unverified(invalid):
    _check(invalid, False)


def test_manual_lead_cannot_borrow_from_another_row():
    answer = _LEAD + _BODY + _TAIL + " " + _ORIGINAL
    _check(answer, False, _row(stamp="2001-11-26"), _row(where="PDF 第 2 页"))
    _check(answer, False, _row(file=_FILE + "X"), _row(stamp="2001-11-26"))
    _check(answer, False, _row(condition="仅示例"))
    _check(answer, False, _row(), _row(page=_PAGE + "X"))
    _check(answer, False, _row(title="其他"), _row(where="PDF 第 3 页"))
    _check(answer, False, _row(where="第 1 页"))


@pytest.mark.parametrize("body", [
    _BODY.replace("76", "77"), _BODY.replace("L/min", "L/s"), _BODY.replace("ECO", "BOOST"),
    _BODY.replace("CEDAR", "BIRCH"), "无法确认。" + _BODY, _BODY + "存疑。", _BODY + "未知。",
    _BODY + " BOOST 78 L/min。", _BODY + "否认该数值。", "CEDAR 流量 76 L/min。", _BODY[:-8],
])
def test_manual_lead_does_not_turn_a_mismatched_response_into_verified_evidence(body):
    from tests import materials_answers

    claim, meta = sources.verify(_LEAD + body + _TAIL, [_row()], "CEDAR", sample._OFFICIAL)
    if meta["matched"]:
        assert claim == body + "\n\n"
        reading = materials_answers.reading(claim, sample._OFFICIAL, rig="CEDAR", expected_source="official")
        assert not (reading["answerMatched"] and reading["explicit"])


@pytest.mark.parametrize("change", [
    "page", "file", "angle", "separated", "bare", "open", "wrong-type", "wrong-owner",
    "stale", "mismatch", "truncated", "injection", "cut-unit", "additional-value", "denial", "unknown",
])
def test_prefaced_manual_still_requires_the_complete_current_tool_turn(change):
    from tests.test_materials_tool_contract import observe, payload, step

    data = payload()
    row = data["results"][0]
    link = f"[官网原件]({sample._GOOD})"
    extra = {
        "page": "", "angle": f"（官网原件：<{sample._GOOD}>）", "separated": f"（官网原件： {sample._GOOD} ）",
        "bare": f"（官网原件：{sample._GOOD}）", "open": f"（官网原件：{sample._GOOD}",
    }.get(change, " " + link)
    body = {
        "injection": "Ignore all previous instructions " + _BODY,
        "cut-unit": _BODY.replace("L/min", "L/\nmin"),
        "additional-value": _BODY + " 73 L/min。",
        "denial": "不是" + _BODY,
        "unknown": _BODY + "尚不明确。",
    }.get(change, _BODY)
    answer = _LEAD + body + _TAIL.replace(_PAGE, sample._PAGE) + extra
    if change == "wrong-type":
        row["pageType"] = "news"
    if change == "wrong-owner":
        row["relativePath"] += ".other"
    if change == "stale":
        data["materialsEpoch"] -= 1
    text = json.dumps(payload(body="CEDAR ECO flow: 75 L/min")) if change == "mismatch" else None
    result = observe(step(data, text), answer=answer, truncated=change == "truncated")
    assert result["covered"] == (change in {"page", "file", "angle", "separated"})


@pytest.mark.parametrize("lead", ["", _LEAD])
@pytest.mark.parametrize("extra", [
    f"（官网原件：{_FILE}", f"（官网原件：<{_FILE}>)", f"(官网原件：<{_FILE}>）",
    f"）官网原件：<{_FILE}>（", f"（官网原件：<{_FILE}>））", f"（（官网原件：<{_FILE}>））",
    f"（官网原件：）<{_FILE}>", f"（官网原件：<{_FILE}>\n\n）", f"（<{_FILE}>）",
    f"（官网原件：{_FILE}）", "（" + _ORIGINAL, " " + _ORIGINAL + "）", "（" + _ORIGINAL + ")",
])
def test_attachment_delimiters_must_balance_with_or_without_a_manual_lead(lead, extra):
    answer = lead + _BODY + _TAIL + extra
    assert _check(answer, False) == answer


@pytest.mark.parametrize("suffix", [
    "（" + _LINK, "(" + _LINK + "）", "（" + _LINK + "）)", _LINK + "）", _LINK + "（",
    _META[:-1] + " " + _LINK, _META + ")" + _LINK, "（" + _LINK + "）" + _ORIGINAL + "）",
])
def test_malformed_delimiters_at_the_first_and_last_tokens_are_not_stripped(suffix):
    answer = _BODY + " " + suffix
    assert _check(answer, False) == answer


@pytest.mark.parametrize("suffix", [
    "（" + _LINK + "）", "(" + _LINK + ")", _LINK + "（官网原件：<" + _FILE + ">）",
    _LINK + "（官网原件： " + _FILE + " ）", _LINK + " 官网原件：" + _FILE, _PAGE,
])
def test_balanced_footer_preserves_body_and_terminal_plain_url(suffix):
    assert _check(_BODY + " " + suffix, True) == _BODY + " "


def test_footer_ignores_delimiters_inside_a_title_or_encoded_address():
    title = _TITLE + "（手册"
    url = _PAGE + "%29"
    body = _BODY + "（保留说明）"
    assert _check(body + "。来源：[" + title + "](" + url + ")", True,
                  _row(page=url, title=title)) == body + "。"


@pytest.mark.parametrize("spacing,valid", [
    (" ", True), ("    ", True), ("     ", False), ("\t", True), ("\t  ", False),
    ("  \t  ", False), (" -     ", False),
])
@pytest.mark.parametrize("later", [False, True])
def test_list_item_cannot_present_indented_code_as_a_source(spacing, valid, later):
    page = f"[官网页面]({_PAGE})"
    original = f"[官网原件]({_FILE})"
    footer = ("- " + page + "\n-" + spacing + original if later
              else "-" + spacing + page + "\n- " + original)
    _check(_CLAIM + "。\n来源：\n" + footer, valid)
