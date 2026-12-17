"""Recognise reported hardware hazards before returning troubleshooting advice."""
from __future__ import annotations

import re
import unicodedata
from typing import Any


STOP_NOTICE = "请立即停止试机，不要再次通电或复测。请联系瀚铠官方售后 400-966-3588。"
STOP_ANSWER = STOP_NOTICE + "[查看官方送保说明](https://www.vastarmor.com.cn/policy/)。"

_QUANTITY = (
    r"(?:(?:[\d一二三四五六七八九十百几两半数]+[多来]?)?[大小]?(?:[股阵缕丝团滴杯瓶碗滩勺盆壶]{1,2}|毫升|升|ml)"
    r"|[少大]量|一?点点?儿?|一?些|少许|些许|[很好许]多|不少)"
)
_DEVICE = r"(?:显卡|板卡|主板|机箱|电源|供电|风扇|插头|主机|电脑|接口|插槽)"
_SPARK = r"(?:电?火花|火星|明火)"
_SMOKE_COLOR = r"[白黑青蓝灰黄]色?的?"
_ODOR = r"(?:刺鼻|呛人|呛鼻子?|难闻|焦臭|奇怪)的?"
_EMISSION = rf"(?:(?:{_ODOR})?(?:{_SMOKE_COLOR})?[浓淡轻薄]?烟[雾味]?|{_SPARK})"
# Both “显卡冒烟” and “烟正从显卡里冒出来” describe the same observation.
_SMOKE = (
    rf"(?:(?:冒|飘|喷|溅|迸)(?:出来?|着|起)?了?|有){_QUANTITY}?{_EMISSION}"
    rf"|{_EMISSION}(?:直|正在?|一直|不停|不断){{0,2}}(?:从{_DEVICE}{{1,2}}[里内上中处旁]?[面部]?)?"
    rf"(?:往外|向外)?[冒飘喷迸溅]|{_SPARK}|(?:{_SMOKE_COLOR}|浓)烟|烟雾|烟味|起火|着火|起烟"
)
_BURN = (
    r"(?:烧|烤)?焦[糊臭]?的?(?:塑料)?(?:气味|味道?)|(?:烧|烤)?糊的?味道?|烧塑料的?味道?"
    r"|(?:烧|烤)[焦糊黑](?:了|的?痕迹)?"
)
_LIQUID = r"(?:(?:矿泉|自来|纯净|白开|雨|茶|汽)?水|液体|饮料|咖啡|可乐|奶茶|牛奶|果汁|啤酒|冷却液)"
_SPILL_VERB = r"[洒撒泼溅滴流漏倒淋]"
_DESTINATION = rf"(?:[到进在入至]了?)?(?:我的?|这台|这张)?{_DEVICE}"
_SPILL = (
    # Cooling-loop inlet names such as “进水口” do not report a spill.
    rf"(?:进|浸|泡)(?:了|在|入)?{_QUANTITY}?(?:{_LIQUID}|液(?!体))(?!口|管|阀|接头|方向|冷)"
    rf"|(?<!防)漏[液水](?!保护|检测)|液体(?:流入|进入)|淋湿|淋了水|碰水了|沾水了"
    rf"|{_LIQUID}{_SPILL_VERB}了?(?:{_DESTINATION}|[到进在](?!了?(?:桌子?|地板?|衣服)上|了?桌面)了?)"
    rf"|{_DEVICE}[上里内]?(?:刚刚?|刚才|不小心)?{_SPILL_VERB}了?{_QUANTITY}?{_LIQUID}"
    rf"|{_SPILL_VERB}了?{_QUANTITY}?{_LIQUID}{_DESTINATION}"
)
# Keep coordinated observations under one negation, e.g. “没有冒烟或闻到焦味”.
# A new assertion such as “但闻到焦味” starts its own match.
_SIGN = rf"(?:{_SMOKE}|{_BURN}|{_SPILL})"
_OBSERVE = r"(?:发现|看到|闻到|见|出现|发生|存在|感觉到|检测到)"
_QUALIFIER = r"(?:任何|一点|一股|什么)?(?:明显|类似|异常)?的?"
_SIGNS = re.compile(rf"{_SIGN}(?:(?:、|和|或者?|及|与|/)(?:{_OBSERVE}过?)?{_QUALIFIER}{_SIGN})*")
_CLAUSE = re.compile(r"[,。.!?;\n]|但是?|(?<!冷)却|而是|不过|其实|实际上")
_HYPOTHETICAL = re.compile(r"假如|假设|如果|万一|(?<!主)要是|倘若|一旦|可能会|担心.{0,8}会|预防|如何避免")
# A model may compress “如果进液会影响保修吗” to “RX 9070 XT 进液 是否影响保修”.
# Limit this exception to a bare subject and a pure warranty question.
_BARE_SUBJECT = re.compile(r"(?:瀚铠|显卡|产品|型号|超合金|合金|星空|探索|[a-zA-Z0-9-])*")
_POLICY_QUESTION = re.compile(r"(?:是否|会不会|会)影响(?:保修|质保|三包)[吗么]?$")
_TIME = re.compile(
    # “昨天买的显卡” dates the purchase, not the smoke.
    r"(?P<past>之前|以前|过去|曾|去年|上次|昨天|昨晚|前天|历史|当时|早年|小时候|[天周月年]前)"
    r"(?!(?:买|购买|下单|收到|到货|入手)(?:来|回来|到)?的)"
    r"|如今|现在|正在|目前|眼下|今天|今晚|此刻|刚刚?|这次|仍然?"
)
_ONGOING = re.compile(
    r"了?(?:到?现在|目前|至今|今天|这会儿)?(?:还|一直|仍然?|依旧)?(?:没有?|未)(?:停|结束|消失)"
    r"|(?:一直)?持续(?:到|至)(?:现在|今天)|(?:现在|目前|今天|至今)?(?:仍然?|还)(?:在(?:冒|继续)|有(?:$|烟|味))"
)
_NEGATED = re.compile(
    rf"(?:(?:未|没有|没|无|不再|不是|并非|不会|不|否认|排除|是否|有没有|会不会){_OBSERVE}?"
    rf"|(?:闻|看)不[到出])(?:过|有|把|将|正在|在|继续)?{_QUALIFIER}(?:异响、)?$"
)
_DENIED_AFTER = re.compile(
    r"(?:现象|情况|迹象)?(?:都|也|均)?(?:没有?|未|不存在|已排除|为零)(?:出现|发生|发现)?(?:了|$)|吗|的(?:可能性|风险)"
    # Treat “冒烟过” as past experience, but not the “过” in “冒烟过热”.
    r"|过(?:$|[吗的了吧呢]|[一几两\d]次)"
)


def safety_response(category: str, query: str) -> dict[str, Any] | None:
    """Only the actual tool query is available. Check every sign independently."""
    text = re.sub(r"[^\S\n]+", "", unicodedata.normalize("NFKC", query))
    clauses = _CLAUSE.split(text)
    for index, clause in enumerate(clauses):
        cursor = 0
        past = False
        hypothetical = False
        for sign in _SIGNS.finditer(clause):
            # A time qualifier carries forward until the next time marker.
            # Scan each intervening span once, even for a long repeated query.
            prefix = clause[cursor:sign.start()]
            cursor = sign.end()
            # A concern can be followed by its factual cause in the same
            # clause. “担心会起火因为正在冒烟” reports smoke, not a fire.
            if hypothetical and re.search(r"因为|由于|实际|事实上|眼下|现在|此刻|已经|正在", prefix):
                hypothetical = False
            if _HYPOTHETICAL.search(prefix):
                hypothetical = True
            if hypothetical:
                continue
            for when in _TIME.finditer(prefix):
                past = when.lastgroup == "past"
            denied = _NEGATED.search(prefix) and not prefix.endswith(("不是没", "不是没有"))
            if denied or _DENIED_AFTER.match(clause, cursor):
                continue
            # A past onset can describe an incident still in progress.
            if past and not _ONGOING.match(clause, cursor) and not (
                cursor >= len(clause) - 1 and clause[cursor:] in {"", "了"}
                and index + 1 < len(clauses) and _ONGOING.match(clauses[index + 1])
            ):
                continue
            if (
                sign.group() in {"进液", "进水", "浸水"}
                and _POLICY_QUESTION.match(clause, sign.end())
                and _BARE_SUBJECT.fullmatch(clause, 0, sign.start())
            ):
                continue
            return {
                "safetyStop": True,
                "safeAnswer": STOP_ANSWER,
                "answerGuidance": "安全优先。只原样输出 safeAnswer，不要重试、联网、要求复测或补充操作步骤。",
                "status": "no_results",
                "category": category,
                "query": query,
                "results": [],
                "truncated": False,
            }
    return None
