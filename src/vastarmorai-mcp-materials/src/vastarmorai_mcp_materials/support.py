"""Customer-support intents and follow-up guidance for the materials tools."""
from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any, NamedTuple

from .terms import _GPU, _PRO_GPU, _SKU, _identities


DOCK_TITLE = re.compile(r"扩展坞|显卡坞|egpu\s*dock|(?<![a-z0-9])vst3d01(?![a-z0-9])")
DOCK = re.compile(DOCK_TITLE.pattern + r"|外(?:接|置)显卡盒|显卡(?:外接|外置|扩展)盒")
_BITNESS = r"(?:x86[_-]64|x86|x64|x32|amd64|(?:32|64)(?:\s*(?:位|-?bit))?)"
_OS_SEPARATOR = r"\s*(?:[,:/-]\s*)?"
_DRIVER_OS = re.compile(
    rf"(?<![a-z0-9_])(?:(?:({_BITNESS}){_OS_SEPARATOR}的?\s*)?win(?:dows)?\s*(\d+(?:\.\d+)?|xp|vista)?"
    r"(?:\s*(?:专业版|家庭版|企业版|教育版|旗舰版|pro|home|enterprise))?"
    rf"(?:{_OS_SEPARATOR}\(?({_BITNESS})\)?)?|(linux|ubuntu|mac\s*os|debian|fedora|arch linux|android|freebsd)\d*)(?![a-z0-9_])"
)
OFFICIAL_PRIORITY = (
    "瀚铠事实以官网当前公开的对应业务页面为准。"
    "同级官网证据冲突时注明各自出处和差异，暂停断言争议项。"
    "不得用外站、历史会话或已有知识覆盖官网结论或补答受限内容。"
)
WEB_FALLBACK = (
    "本地资料未覆盖、型号缺失、资料服务不可用或需要最新信息时，先用 web_search 检索问题和完整型号，"
    "再用 web_open 核对瀚铠官网当前原文，已知准确网址可直接打开。"
    "仅核对未受限的缺项或更新，标注官方来源和日期。未能核实时说明限制，建议向官方人工客服确认，不猜测。"
)
WARRANTY_TERMS = (
    "质保", "三包", "售后", "送修", "送保", "返修", "返厂", "报修", "维修", "保多久", "保几年", "保多长",
    "能保吗", "能不能保", "在保", "过保", "查保", "运费", "寄修", "寄回", "寄送", "防拆贴", "审核通知",
)
FAULT_TERMS = {
    "drop_driver": ("掉驱动",),
    "artifacts": ("花屏",),
    "no_display": (
        "黑屏", "点不亮", "不亮", "无显示", "不显示", "没显示", "没有显示", "无信号", "没信号", "没有信号",
        "无画面", "没画面", "没有画面", "无输出", "没输出", "没有输出", "不出画面", "不出图像",
    ),
    "stutter": ("掉帧", "卡顿"),
    "fan": ("风扇不转", "风扇停转", "风扇异常", "风扇温控", "风扇启停", "风扇一直不转", "风扇怎么不转", "风扇不动"),
    "lighting": ("argb", "神光同步", "灯光同步"),
}
# A colour pattern can also describe a wallpaper or product design. Only route
# these descriptions to the artifact guide when the user reports a symptom.
_DISPLAY_ARTIFACT = re.compile(
    r"(?:出现|冒出|闪出|闪现|(?:屏幕|显示器|画面|开机|游戏)(?:上|中|时|后)?(?:突然|偶尔)?有)"
    r"(?:了|很多|一片|一些|大片|随机|闪烁的|彩色的?){0,3}(?:色块|彩块|彩色的?小?方块|彩条|彩色条纹)"
)
_DRIVER_CHANGE = r"(?:更新|升级|更换|重装|回退|回滚)"
_DRIVER_CHANGE_BEFORE_FAULT = re.compile(
    rf"(?:{_DRIVER_CHANGE}[^驱,，。!?！？;；]{{0,12}}驱动|驱动(?:程序|版本)?\s*{_DRIVER_CHANGE})"
    r"[^驱,，。!?！？;；]{0,18}?(?:之后|以后|后|才开始)"
)
_DRIVER_AS_CAUSE = re.compile(
    r"(?:是|确诊|归因于)(?:显卡)?驱动(?:程序|版本)?(?=[吗么嘛呢的,，。!?！？;；]|$)"
    r"|驱动(?:程序)?(?:版本)?(?:导致|引起|造成|的?(?:原因|问题|故障))"
)
ROLLBACK_OUTCOME = re.compile(
    r"(?:驱动(?:程序)?(?:版本)?\s*)?(?:回滚|回退|退回|换回)"
    r"[^,，。!?！？;；]{0,18}(?:好了|没好|没了|好转|恢复|正常|消失|不再)"
)


_LOCAL_CONTACT = re.compile(
    r"经销|代理|分销|零售商|销售方|商家|卖家|京东|天猫|店方|店家|店铺|"
    r"(?:旗舰|自营|专营|实体|[这那]家|该|此|门|网)店|维修中心|维修点|维修网点|服务网点|售后网点"
)
_OTHER_CONTACT = re.compile(
    _LOCAL_CONTACT.pattern + r"|收件|寄件|送修地址|寄修地址|申请表|隐私|条款|协议|质保政策|售后政策|电话会议"
)
_HOTLINE = re.compile(
    r"(?:客服|客户服务|人工服务|售后|官方).{0,4}(?:电话|号码|热线)|服务热线"
    r"|(?:官网|首页|页脚|瀚铠).{0,8}(?:电话|热线|号码)|电话.{0,6}(?:客服|售后)"
    r"|联系.{0,4}客服|客服.{0,4}联系|^(?:热线|客服电话|服务电话|客服电话号码|客服|官方客服)$"
)
_HOURS = re.compile(
    r"(?:咨询|接听|接线|工作|上班|办公|值班|服务)(?:的)?(?:时间|时段)"
    r"|几点|周几|星期几|哪几天|(?:何时|什么时候).{0,6}(?:打|咨询|接听|接通|上班|下班)"
    r"|(?:周[六日末]|星期[六日天]|假期|节假日).{0,8}(?:接听|有人接|接通|上班|值班)"
)
_CONTACT_SEPARATOR = re.compile(r"(以及|还有|另外|[，,；;。！？!?、和与及])")
_PHONE_REQUEST = re.compile(r"电话|热线|号码")
_PURCHASE = re.compile(r"购买|买[的了到过来下]?|下单|购入|购得|购卡|入手")
_OWNER_END = re.compile(
    rf"(?:显卡|{DOCK.pattern}|(?:{_LOCAL_CONTACT.pattern})(?:商|自营)?|{_GPU.pattern}|{_PRO_GPU.pattern}|{_SKU.pattern})"
    r"\s*的?$"
)
_WARRANTY_QUESTION = re.compile("|".join(map(re.escape, WARRANTY_TERMS)) + r"|(?<![a-z0-9])rma(?![a-z0-9])")


class _ContactClause(NamedTuple):
    text: str
    subject: str
    card_policy: bool
    hotline: bool
    separator: str


class PolicyRequest(NamedTuple):
    text: str
    topic: str
    allowed: bool


def _seller_subject(text: str) -> bool:
    """A purchase location does not make a card warranty question about the store."""
    sellers = list(_LOCAL_CONTACT.finditer(text))
    if not sellers:
        return False
    # Both "在门店买的显卡" and "显卡在门店买的" name the card. When
    # the verb comes first, require the product *after* the store too.
    # "购买显卡的门店" and "购买前询问门店" still name the seller.
    end = sellers[-1].end()
    purchase = _PURCHASE.search(text, end)
    if purchase:
        product = text
    else:
        purchase = _PURCHASE.search(text, 0, sellers[0].start())
        product = text[end:]
    if not purchase or re.match(r"(?:之前|以后|前|后)", text[purchase.end():]):
        return True
    return "显卡" not in product and not any(_identities(product))


def _contact_clauses(text: str) -> Iterator[_ContactClause]:
    """Bind each request before removing phone clauses or deduplicating topics."""
    subject = ""
    local = card_policy = local_number = False
    clauses = iter(_CONTACT_SEPARATOR.split(text))
    for raw in clauses:
        separator = next(clauses, "")
        if not (part := raw.strip()):
            continue
        if _seller_subject(part):
            subject, local, card_policy, local_number = part, True, False, False
        elif DOCK.search(part):
            subject, local, card_policy = part, False, False
        elif re.search(r"官网|官方|瀚铠|显卡", part) or any(_identities(part)):
            subject, local, card_policy = part, False, True
        # Two distinct numbers can be requested, e.g. a regional distributor
        # phone followed by the company hotline. Hours do not introduce a number.
        hotline = bool(_HOTLINE.search(part) and not _OTHER_CONTACT.search(part))
        if local and local_number and hotline and not _HOURS.search(part):
            subject, local, card_policy = part, False, True
        if local and _PHONE_REQUEST.search(part):
            local_number = True
        yield _ContactClause(part, subject, card_policy, hotline and not local, separator)


def _needs_owner(text: str) -> bool:
    if DOCK.search(text):
        return True
    return bool(_LOCAL_CONTACT.search(text) and (
        _HOURS.search(text) or _PHONE_REQUEST.search(text) or _policy_terms(text, contact=True)
    ) and any(_seller_subject(part) for part in _CONTACT_SEPARATOR.split(text)[::2]))


def _continues_owner_list(part: _ContactClause) -> bool:
    """A comma can separate names or close a purchase statement."""
    if part.separator in (",", "，"):
        if _PURCHASE.search(part.text):
            return False
    elif part.separator not in ("、", "和", "与", "及", "以及", "还有"):
        return False
    return bool(_OWNER_END.search(part.text) and not _PHONE_REQUEST.search(part.text))


def separate_policy_requests(text: str) -> tuple[PolicyRequest, ...]:
    """Keep distinct owners even when both questions refer to the same page."""
    if not _needs_owner(text):
        return ()
    requests = {}
    owners = {}
    listing = False
    for part in _contact_clauses(text):
        questions = []
        if hours := _HOURS.search(part.text):
            questions.append(("consultation_hours", hours.start()))
        cleaned = _LOCAL_CONTACT.sub(lambda m: " " * len(m[0]), part.text)
        if warranty := _policy_terms(cleaned, contact=True):
            questions.append(("warranty", warranty.start()))
        # Bare names form a list. Keep it for every shared question, including
        # those following a phone clause. A new subject starts a new list once
        # the previous list has begun asking questions.
        if part.text == part.subject or not owners:
            if not listing:
                owners.clear()
            owners[part.subject] = part
        listing = not questions and _continues_owner_list(part)
        for topic, start in questions:
            for owner in owners.values():
                key = (topic, owner.subject, owner.card_policy)
                if key in requests:
                    continue
                label = part.text
                if owner.subject and owner.subject != part.text:
                    label = owner.subject + "，" + part.text[start:]
                requests[key] = PolicyRequest(label, topic, owner.card_policy)
    return tuple(requests.values())


def card_policy_allowed(text: str, *, hours: bool = False) -> bool:
    if not _needs_owner(text):
        return True
    return any(r.allowed and (not hours or r.topic == "consultation_hours") for r in separate_policy_requests(text))


def consultation_hours(text: str) -> bool:
    """The card policy documents consultation hours independently of the footer number."""
    return bool(_HOURS.search(text) and re.search(r"售后|客服|热线|人工服务|客户服务", text)
                and card_policy_allowed(text, hours=True))


def consultation_line(body: str) -> str:
    """Keep the published schedule intact, including its days and qualifications."""
    rows = [line.strip() for line in body.splitlines()
            if re.match(r"^\s*(?:-\s+)?(?:咨询|接听)时间\s*[:：]", line)]
    return rows[0] if len(rows) == 1 and re.search(r"[:：]\s*\S", rows[0]) else ""


def hotline_topics(text: str) -> tuple[str, str]:
    """Identify the hotline within its own clause, never by another party's phone request."""
    if not _HOTLINE.search(text) and not re.search(r"热线|电话|客服", text):
        return "", text
    phone, rest = [], []
    for part in _contact_clauses(text):
        (phone if part.hotline else rest).append(part.text)
    return "，".join(phone), "，".join(rest) if phone else text


def official_hotline(text: str) -> bool:
    return bool(hotline_topics(text)[0])


def local_phone_only(text: str) -> bool:
    """A shop number cannot be answered with the company's footer."""
    return bool(_LOCAL_CONTACT.search(text) and _PHONE_REQUEST.search(text) and not official_hotline(text))


_PHONE = re.compile(
    r"(?:400|800)(?:[0-9]{7}|[ -][0-9]{3}[ -][0-9]{4}|[ -][0-9]{4}[ -][0-9]{3})"
    r"|(?:\+86[ -]?)?1[3-9][0-9](?:[0-9]{8}|[ -][0-9]{4}[ -][0-9]{4})"
    r"|(?:0(?:10|2[0-9])|\(0(?:10|2[0-9])\))[ -]?[1-9][0-9]{7}"
    r"|(?:0[3-9][0-9]{2}|\(0[3-9][0-9]{2}\))[ -]?[1-9][0-9]{6,7}"
)
_HOTLINE_FIELD = re.compile(r"(?:-\s+)?(官网页脚服务热线[：:]\s*(.*))")


def hotline_value(value: str) -> bool:
    """Accept one complete service, mobile or area-coded landline number."""
    return bool(_PHONE.fullmatch(value.strip()))


def hotline_line(body: str) -> str:
    """Validate the unique footer field without changing its spelling or separators."""
    rows = [item for line in body.splitlines() if (item := _HOTLINE_FIELD.fullmatch(line.strip()))]
    return rows[0][1] if len(rows) == 1 and hotline_value(rows[0][2]) else ""


def verified_footer(body: str, *, allow_number: bool = True) -> str:
    """Do not index or expose a broken footer via an unrelated banner or QR query."""
    if allow_number and hotline_line(body):
        return body
    return "\n".join(line for line in body.splitlines() if not _HOTLINE_FIELD.fullmatch(line.strip()))


def needs_driver_symptom(text: str) -> bool:
    """A vague change report needs the symptom before selecting a guide."""
    return bool(
        _DRIVER_CHANGE_BEFORE_FAULT.search(text)
        and re.search(r"有问题|异常|不正常|有故障|出问题|不能用", text)
        and not re.search(r"下载|驱动版本|驱动链接", text)
    )


def _policy_terms(text: str, *, contact: bool) -> re.Match[str] | None:
    # The location of the schedule is not itself another request for coverage.
    policy = re.sub(r"质保政策(?:中|里|上)|售后", lambda m: " " * len(m[0]), text) if contact else text
    return _WARRANTY_QUESTION.search(policy)


def support_intents(text: str, *, fault_context: bool = False, contact_context: bool = False) -> tuple[str, ...]:
    intents = [name for name, terms in FAULT_TERMS.items() if any(term in text for term in terms)]
    if "artifacts" not in intents and _DISPLAY_ARTIFACT.search(text):
        intents.append("artifacts")
    has_fault = bool(intents)
    if consultation_hours(text):
        intents.append("consultation_hours")
    if (
        _policy_terms(text, contact=contact_context or bool(_HOURS.search(text)) or official_hotline(text))
        or "工包" in text and "驱动" not in text and not has_fault
    ):
        intents.append("warranty")
    if "使用说明" in text:
        intents.append("manual")
    if "支架" in text and ("安装" in text or "装" in text):
        intents.append("bracket_install")
    if not has_fault and "卸载" in text:
        intents.append("uninstall")
    if not has_fault and "bracket_install" not in intents and ("安装" in text or "装显卡" in text or "装驱动" in text):
        intents.append("install")
    # A driver change dating the onset of a fault is not a request for a driver.
    driver_text = _DRIVER_AS_CAUSE.sub("", ROLLBACK_OUTCOME.sub("", text))
    if has_fault or fault_context:
        driver_text = _DRIVER_CHANGE_BEFORE_FAULT.sub("", driver_text)
    driver_request = "驱动版本" in driver_text or any(term in text for term in ("下载驱动", "驱动下载", "驱动链接"))
    if driver_request or ("驱动" in driver_text and not intents):
        intents.append("driver")
    return tuple(intents)


def driver_system_labels(text: str) -> list[str]:
    """Return the user's OS labels, including architecture, for separate evidence scopes."""
    return [match[0].strip() for match in _DRIVER_OS.finditer(text)]


def driver_systems(text: str) -> list[tuple[str, str, str]]:
    """Keep OS releases and architectures in mention order for version pairing."""
    systems = []
    for prefix, release, suffix, platform in _DRIVER_OS.findall(text):
        architecture = prefix or suffix
        bits = ""
        if architecture:
            bits = "64" if "64" in architecture else "32"
        systems.append((release, bits, platform.replace(" ", "")))
    return systems


def apply_customer_guidance(
    response: dict[str, Any], text: str, intents: tuple[str, ...], *, releases: bool,
) -> None:
    """Give the model a bounded next action without overriding restricted answers."""
    if response.get("responseMode") in {"source_unverified", "metadata_only"}:
        return
    category = response["category"]
    if official_hotline(text):
        if category == "SocialMedia":
            response["answerGuidance"] = (
                "只原样引用本轮 official_channels 正文中的完整官网页脚服务热线，并附 sourceUrl。"
                "缺少完整号码时说明无法确认，禁止猜测或沿用历史号码。"
                + response["answerGuidance"]
            )
            if re.search(r"经销|代理|分销", text):
                response["nextStep"] = "经销商电话另用 get_sales_network_info 按地区查询，不能用官网客服热线代替。"
        else:
            redirect = "官网客服电话请调用 get_social_media_info，query 填“服务热线”。不要用其他资料中的电话代替。"
            response["answerGuidance"] = redirect + response["answerGuidance"]
            response["nextStep"] = redirect
    if consultation_hours(text):
        if category == "ServiceSupport":
            response["answerGuidance"] = (
                "接听时段只按本轮显卡政策中完整的咨询时间及适用范围回答，不推断节假日安排或保证有人接听。"
                "只问时间时不必提供号码。" + response["answerGuidance"]
            )
        elif category == "SocialMedia":
            step = "咨询时间另用 get_service_support_info 查询“售后咨询时间”，不能从页脚号码推断。"
            response["nextStep"] = step
            response["answerGuidance"] = step + response["answerGuidance"]
    elif category == "ServiceSupport" and _HOURS.search(text) and not card_policy_allowed(text, hours=True):
        response["answerGuidance"] += "不能用显卡政策中的咨询时间推断其他产品、门店或网点的服务时间。"
    if response.get("candidateSkus"):
        response["clarification"] = "请提供显卡标签上的完整产品编号（SKU），以便区分同一芯片的不同版本。"
        response["answerGuidance"] += (
            "candidateSkus 是待确认的候选编号。按实际返回的版本分别列出影响结论的差异，再追问完整型号。"
            "不要从同芯片的其他型号借用参数，未返回的版本需单独检索。"
        )
    if category in {"Products", "SocialMedia"} and releases:
        response["nextStep"] = (
            "用 get_social_media_info 查产品新闻，用 get_products_info 核对产品目录。"
            "发布日期、采集日期、官网收录和当前在售状态应分开说明。"
            "需要最新信息时用 WebSearch 核对官网，联网失败时只说明本地快照范围，不把最新一篇新闻当作最新产品。"
        )
    if category == "Products" and re.search(r"机箱|挡片|能装|装得下|尺寸|电源|供电", text):
        response["answerGuidance"] = (
            "机箱兼容性只能给条件核对结果。未核实长宽厚、挡片和走线空间、建议电源与供电接口时，"
            "第一句明确说暂不能确定，不能因长度或瓦数达标就承诺能装，不能编造机箱常见尺寸。"
            "保留原始尺寸的测量口径。“不含挡片”无法说明安装后会增加多少长度，不据此断言一定变长或装不下。"
            + response["answerGuidance"]
        )
    if category in {"Products", "ServiceSupport"} and "fan" in intents:
        response["nextStep"] = "用 get_products_info 核对具体型号的风扇温控启停规格，不凭停转现象判定正常或损坏。"
    if category != "ServiceSupport":
        return
    if "warranty" in intents:
        if DOCK.search(text):
            boundary = "现有显卡政策不足以确定扩展坞的质保期限或送保条件。"
            response["answerGuidance"] += boundary
            if not response["results"]:
                response["message"] = boundary
                response.pop("recoveryHints", None)
            response["nextStep"] = "请准备产品编号和购买凭证，通过已核验的官方售后渠道确认扩展坞政策。"
        else:
            response["answerGuidance"] += (
                "区分地区、显卡类别、销售日期及除外条件，不承诺个案资格。"
                "问到具体产品能否保修时，首句先说明个案的实际认定由售后核实，再引用适用条款和除外条件。"
                "区分用户自述和售后已确认的事实，全文不得直接判定个案能保或不能保。"
                "区分审核通知、送修到货期限与实际维修时间，各期限的起算点须以本次返回的原文为准。"
                "分别说明寄送和寄回运费。若不同来源的表单要求存在冲突，列出差异和各自出处。"
            )
            if re.search(r"进度|维修状态|查保|在保|代办|帮我申请", text):
                response["nextStep"] = "无法代办、查保或查询实时进度。提供资料中的官方入口与联系方式，并生成可复制的人工交接摘要。"
            elif re.search(r"送修|送保|报修|寄修|rma|返修|申请维修", text):
                response["nextStep"] = "只列出正文明确给出的申请材料、官方表单、包装及送修编号要求，由用户自行申请。"
    if "driver" in intents:
        response["answerGuidance"] += (
            "逐项对应操作系统和版本，不把 Windows 的快照用于其他系统。需要当前版本时用 WebSearch 核对瀚铠驱动页，"
            "AMD 官方页面仅供核对厂商发布情况，不能代替瀚铠的型号适用记录。"
            "未核实时只提供带日期的快照和官方入口。"
        )
        if "clarification" not in response and not any(release or os for release, _, os in driver_systems(text)):
            response["clarification"] = "你使用的操作系统及其版本是什么？"
            response["answerGuidance"] = "请先追问系统和版本，暂不推荐任何具体下载包。" + response["answerGuidance"]
            if any(row.get("pageType") == "driver_entry" for row in response["results"]):
                response["answerGuidance"] += (
                    "尚未核验系统兼容性。用户补充或改用其他操作系统的下一轮，"
                    "先调用 get_service_support_info，query 同时写入此前型号、新系统和“驱动”，"
                    "保留用户已指定的驱动版本及其他筛选条件。"
                    "只引用重新匹配的系统记录，不推测驱动包格式、系统内置组件或安装方法。"
                )
    if any(intent in FAULT_TERMS for intent in intents):
        response["answerGuidance"] = (
            "【排障本轮限制】先核对整段会话中用户已说明的现象、发生阶段、最近变化、已试操作及结果。"
            "通用文章不能证明具体供电条件。禁止按 LP 或芯片名推断是否需要外接供电，"
            "只有 get_products_info 已返回该具体型号的参数才可提及供电规格。"
            "本次排障回复只能追问一个尚未说明且影响判断的关键问题，或仅给一个有依据、可逆且未试过的步骤并附来源。"
            "不得同时追问和给操作。不得列出其他步骤、后续方案或整篇指南，不要重复已知问题或已试操作。完成本轮后等待用户反馈。"
            "下一轮用户反馈结果时，先用原型号、原症状和新反馈重新调用 get_service_support_info，再判断下一步。"
            "症状消失只能作为线索，不能据此确诊或排除硬件故障。"
            "若无法继续，停止排障，给出官方入口和交接摘要，按已有信息整理型号、现象、阶段、已试操作、结果和下一步。"
            + response["answerGuidance"]
        )
        if _DRIVER_CHANGE_BEFORE_FAULT.search(text) or ROLLBACK_OUTCOME.search(text):
            response.setdefault("nextStep", "用户已提供驱动变更线索，不再追问发生阶段。仅选择一项未试过的可逆检查，不预告后续步骤。")
        elif not re.search(r"开机|启动|进系统|进入系统|桌面|游戏|满载|负载|待机|已经|试过|仍然|之后", text):
            response.setdefault("clarification", "仅在整段会话均未说明时追问异常是在开机、进入系统后还是高负载时出现。")
