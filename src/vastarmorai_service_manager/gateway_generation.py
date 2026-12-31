"""Observe completion metadata on the tagged WebUI stream without retaining chat text."""

from __future__ import annotations

import json
import re
from collections import OrderedDict

from starlette.requests import Request
from vastarmorai_mcp_materials.knowledge_metrics import TEST_MATERIAL, inference_query
from vastarmorai_mcp_materials.knowledge_readings import manual_source_references
from vastarmorai_mcp_materials.query import MAX_QUERY_CHARACTERS
from vastarmorai_mcp_materials.support import FAULT_TERMS, OFFICIAL_PRIORITY, driver_system_labels, support_intents
from vastarmorai_mcp_materials.terms import _BOARD_SERIES, _SKU, _identities, _normalise, _search_text


TASK_HEADER = "x-vastarmor-task"
TURN_HEADER = "x-vastarmor-turn"
TOKEN = re.compile(r"[0-9a-f]{64}")
TURN = re.compile(r"[0-9a-f]{32}")
MAX_EVENT_BYTES = 256 * 1024


# SmartXH clients can send the tool schemas without the MCP server's instructions.
_MATERIALS = {"get_products_info", "get_service_support_info", "get_sales_network_info",
              "get_social_media_info", "get_about_vastarmor_info"}
_KNOWLEDGE = "get_knowledge_info"
_OFFICIAL = re.compile(r"官网|官方网站|官方(?:资料|参数|规格|文档|信息|数据)")
_MANUAL = re.compile(
    rf"录入\s*(?:(?:的\s*)?(?:资料|数据|文档)|的\s*{TEST_MATERIAL})|后台(?:资料|数据|录入)|本地资料|知识库"
)
_KNOWLEDGE_QUERY = re.compile(
    r"资料库|测试环境|性能(?:测试|数据|实测|对比)|大模型推理|推理性能|"
    r"并发推理|推理速度|tokens?\s*/\s*s|speed[- ]?bench", re.I,
)
_DOCUMENT_QUERY = re.compile(r"(?:根据|查询|查看|检索).{0,10}(?:资料|文档|表格|图表|报告|照片|图片|示意图|截图)")
_KNOWLEDGE_FOLLOW = re.compile(r"卡|并发|配置|模型|量化|差距|实测|延迟|速度|性能|测试|数据|提速|图表|核对|详细|复核|原件|更快")
_PICTURE_REFERENCE = re.compile(
    r"(?:[这那该](?:些|[一二两三四五六七八九十\d]*[张幅个])?|[上前第][一二两三四五六七八九十\d]*[张幅个])"
    r"(?:图|照片|画面|示意图|截图)|图中|画面[里中上]|图里|图上|照片[里中上]|"
    r"\b(?:this|that|the previous) (?:picture|image|photo|diagram|screenshot)\b", re.I,
)
_PICTURE_ATTRIBUTE = re.compile(
    r"(?:它|这个|那个|上述|刚才).{0,15}(?:型号|身份|用途|做什么|用来|干什么|什么用|性能)|"
    r"^\s*(?:请问|那么?)?[两二三四五六七八九十\d]+[幅张](?:图片?|照片|示意图|截图).{0,15}(?:用途|身份|型号|性能)|"
    r"^\s*(?:请问|那么?|还有|具体)?(?:仅凭外观)?(?:(?:能否?|可以)(?:确认|确定|看出|判断)?)?(?:设备的?)?(?:有什么|有|是什么|什么|实际)?"
    r"(?:用途|型号|身份|性能|用来做什么|做什么用|干什么用|什么用)(?:是?什么|如何|怎样|怎么样|多少)?[啊呢吗呀的？?。！! ]*$|"
    r"\b(?:its|it is|is it|it's|it be)\b.{0,32}\b(?:model|purpose|used|use|performance|identity|for)\b", re.I,
)
_KNOWLEDGE_RULE = (
    "录入资料和实测数据用 get_knowledge_info，每轮补全硬件、模型及要求的测试条件重新查证。"
    "只用本轮返回的 content，区分后台录入资料和官网信息。录入资料不附链接、文件名或内部标识。"
    "直接给出对应条件、精确数值、单位和原文明确的样本限制。所问读数齐全时，一组用一句，多组用一张表。"
    "每个读数只列一次，表内数值后紧跟原单位。仅问录入读数且已完整作答时表后结束。"
    "对照官网时分别标明两类来源，在末尾列出已用的官网链接。未提及的附加条件和限制无需评价。"
    "比较时说明比较依据，区分实测与推断。不同对象只在用户要求时比较。"
    "画面观察只描述直接可见的内容，不据此猜测型号、身份、性能或用途。"
    "所问条件没有数据时明确说明缺项。资料预览由界面单独核验和展示，不能从工具文字判断有无图片。"
    "用户要求看图时，可提示查看回答下方的相关资料（如有）。不生成图片链接，不断言图片已展示或无法展示。"
)
_LOOKUP = (
    "你只负责检索。立即为最后一个用户问题调用最匹配的资料工具，用上下文补齐主语，保留本轮条件。"
    "即使预计查不到也要检索。只输出工具调用，禁止生成答复正文、链接、建议或示例。"
)
_RECHECK = (
    "你只负责检索。用上下文补全最后一个问题，对图表、实测和文档保留对象、条件和所问指标。"
    "查找先前照片或示意图时，保留用户指定的位置、方向、连接关系等限定，不要改换视角或新增限定。"
    "若询问仅凭外观能否做推断，只用上次回答中各物体的数量、颜色和名称作为检索线索。"
    "多幅图用‘请分别找出并比较……和……这几张图片’，分开描述每幅图，禁止把不同图的特征合并到一张图。"
    "单幅图才用‘请找出同时包含……的图片’。"
    "不要补充用户未指定的方向，不要加入待推断的问题。"
    "立即调用资料工具，即使预计查不到也要检索。不得提前回答或举例，只输出工具调用。"
)
_LOCATE_PICTURE = (
    "请查找与上次回答相符的图片。检索时只写上次回答中各物体的具体名称、颜色和数量，保留用户指定的关系。"
    "多幅图分别描述。不要加入用户想推断的内容。若查的是图表或文档，请照常查询对应对象、条件和所问指标。"
    "原问题仅供定位所指对象："
)
_FOLLOWUP_LIMITS = (
    "仅凭外观不能确认型号、身份、性能或用途。遇到这类追问，只用一句话说明无法确认用户所问的哪些属性和缺少的依据，"
    "不要复述外观、检索过程或另加建议。"
    "禁止猜测，包括在否定回答中举例或列举可能的答案。"
)
_LOOKUP_LIMIT = 1024
_WEB_CHECK = "完整型号在本轮资料中查无记录时，只用联网工具核对官网原文，不再并行重复检索同一缺项。"
_GROUNDING = (
    "凡是关于瀚铠或其官网、产品、服务的问题和追问，必须先调用对应的资料工具，拿到本轮结果后再回答。"
    "用上下文补全型号和问题，官网页脚、热线号码和官方社交账号用 get_social_media_info，说明书和售后咨询时间用 "
    "get_service_support_info。不能以旧对话中的工具结果代替本轮核验。"
    "只引用本轮工具返回的有效正文、链接和核验日期，明确区分历史记录和当期核验。"
    "用户要求简短引用说明书读数时，按原顺序抄录匹配的整条读数和适用条件，另列出处。"
    "原文与问题相同的简写标签可直接引用，不要一边引用标签一边否认原文有该标签。"
    "没有依据就明确说明无法确认。若确有未收录的资料且有联网工具，可再核对官网当前原文。"
    + OFFICIAL_PRIORITY
)


_BRAND = re.compile(r"瀚铠|瀚鎧|vastarmor", re.I)
_TOPIC_SWITCH = re.compile(r"换(?:一)?个(?:话题|问题)|题外话|另外问|无关")
_ORDINAL = r"第\s*[一二三四五六七八九十0-9]+\s*"
_ORDINAL_MODEL = re.compile(_ORDINAL + r"(?:个\s*(?:型号|产品)|款显卡|张卡|块卡)")
_ORDINAL_SHORT = re.compile(r"前者|后者|" + _ORDINAL + r"(?:个|款|张卡|块卡)")
_MODEL_ORDER = (
    "用户按序号或前后顺序追问时，优先按用户原问题中列出的型号和顺序逐一查询，包括未收录的型号。"
    "不要把上次答复中展开的某一型号下的多个版本替代原比较对象。"
    "若用户明确指向上次表格则以表格为准，指代不清时先确认，缺少依据不能判定高低。"
)
_OTHER_VENDOR = re.compile(
    r"其他品牌|其它品牌|别家|友商|华硕|蓝宝石|技嘉|撼讯|讯景|迪兰|华擎|微星|盈通|七彩虹|"
    r"英伟达|英特尔|微软|苹果公司|华为|小米|联想|"
    r"(?<![a-z])(?:asus|sapphire|gigabyte|powercolor|xfx|asrock|msi|nvidia|geforce|gtx|rtx|intel|iphone)(?![a-z])"
)
_BOARD_TOPIC = re.compile(r"显卡|显存|板卡|供电|功耗|频率|接口|驱动|gpu|radeon|ai\s*pro|专业卡|系列型号")
_PERSONAL_REPAIR = re.compile(
    r"^(?:(?:请问|请教|想问|我想|一下|如何|怎样|怎么|办理|申请|可以|支持|是否|能否|显卡)[\s，,]*)*"
    r"(?:个人(?:用户)?\s*(?:可以|支持|能否|如何|怎么|办理|申请)*(?:送保|送修|报修|寄修|返修|质保|rma)|工包卡|rma(?![a-z0-9]))"
)
_BOARD_DETAIL = re.compile(
    r"供电|电源|机箱|挡片|显存|卡长|卡厚|插槽|频率|功耗|流处理器|散热器|风扇|"
    r"质保|送保|保(?:多久|几年|多长|[一二两三四五六七八九十\d]+年)"
)
_MEASURE_UNIT = r"(?:毫米|厘米|瓦|mm|cm|w|pin)(?![a-z])"
_MEASURE = re.compile(rf"\d\s*{_MEASURE_UNIT}", re.I)
_FIT = re.compile(
    r"限长|限高|限厚|余量|兼容|带得动|带不动|够不够|够用|够[吗么不]|"
    r"(?:放|装|塞)(?:得|不)(?:下|进)|能否?(?:放|装|塞)(?:下|进)"
)
_SHORT_MEASURE = re.compile(
    rf"(?:那(?:么)?|如果|只有|还剩|剩余|换成)?\s*\d+(?:\.\d+)?\s*{_MEASURE_UNIT}"
    r"\s*(?:呢|行吗|行不行|可以吗|怎么样)[?？。!！\s]*"
)
_CALCULATION = re.compile(
    r"换算|折合|周长|面积|体积|单位转换|(?:等于|折算|转换成|换成)\s*(?:多少|几)?\s*(?:毫米|厘米|米|英寸|瓦|千瓦|mm|cm|kw|w)",
    re.I,
)
_REPAIR_DETAIL = re.compile(r"申请|审核|进度|转人工|人工客服|代办|寄出|寄到|修好|修完|修复|到货|凭证|发票")
_FAULT_FEEDBACK = re.compile(r"回滚|回退|输入源|换线|复现|游戏|还是这样|没用|依旧|仍然|不再|恢复|解决|转人工")
_FOLLOW = re.compile(
    r"[这那][篇份款项条]|它的|上述|刚才|之前|上面|"
    r"^\s*(?:请问|那么?|还有|[这那]个|能否?)?(?:从|确认|查到|核对|查一下|逐字复述)?"
    r"(?:最新一篇|第一段|个人|各地)?(?:官网|官方|专辑|商品|店铺|网店|型号|驱动|视频|文章|手册|送保|售后|经销|"
    r"技术团队|条款|分辨率|链接|发布日期|核验日期|附件|原图|下载|壁纸|说明书|显存|显卡|新闻|售价|库存|"
    r"客服|质保|报名|活动|时间|地点|地址|电话|微信|入口|详情)"
)


def _question(last: dict) -> str:
    text = last.get("content")
    if last.get("role") != "user":
        return ""
    if isinstance(text, list):
        text = " ".join(part["text"] for part in text if part.get("type") == "text")
    return text if isinstance(text, str) else ""


def _customer_subject(text: str) -> bool:
    # Use the materials index's normalization of compact model numbers and board variants.
    if _PERSONAL_REPAIR.search(text) or re.search(r"(?<![a-z])egpu\s*dock(?![a-z])", text):
        return True
    _, gpus = _identities(text)
    return (any(gpu.startswith("rx:") for gpu in gpus)
            or bool(_BOARD_TOPIC.search(text) and (_BOARD_SERIES.search(text)
                    or any(gpu.startswith("pro:") for gpu in gpus))))


def _new_topic(text: str) -> bool:
    return bool(_TOPIC_SWITCH.search(text) or
                (_MEASURE.search(text) and _CALCULATION.search(text) and not _FIT.search(text)))


def _board_followup(text: str, called: set[str]) -> bool:
    if "get_products_info" not in called:
        return False
    return bool(_ORDINAL_MODEL.search(text) or _ORDINAL_SHORT.search(text) and _BOARD_TOPIC.search(text) or
                _BOARD_DETAIL.search(text) or _SHORT_MEASURE.fullmatch(text) or
                _MEASURE.search(text) and (_FIT.search(text) or re.search(r"显卡|板卡|[这那][张块]卡", text)))


def _customer_followup(text: str, previous: str, called: set[str]) -> bool:
    if _board_followup(text, called):
        return True
    if "get_service_support_info" not in called:
        return False
    prior = set(support_intents(_search_text(previous)))
    if "warranty" in prior and ("warranty" in support_intents(text) or _REPAIR_DETAIL.search(text)):
        return True
    if prior.intersection(FAULT_TERMS) and (
            _FAULT_FEEDBACK.search(text) or set(support_intents(text)).intersection(FAULT_TERMS)):
        return True
    if "driver" in prior and (systems := driver_system_labels(text)):
        for system in systems:
            text = text.replace(system, "", 1)
        return bool(re.search(r"驱动|版本|兼容|下载|通用|适用|支持|能用", text)
                    or re.fullmatch(r"(?:我用的?是?|系统是?|换成|那)?[\d.\s，,?？呢吗]*", text))
    return False


# An imported copy of a website file is one source. Keep a separate mention
# of the live catalogue when the user explicitly compares the two.
_SITE = rf"(?:(?:{_BRAND.pattern})\s*)?(?:{_OFFICIAL.pattern})"
_IMPORT = r"(?:录入|上传|导入)(?:\s*(?:[到至]\s*)?(?:后台|本地|资料库|知识库))?\s*的"
_IMPORTED_WEBSITE = re.compile(
    rf"(?<!没有)(?<![未不]){_IMPORT}\s*{_SITE}"
    rf"|(?:从|自)\s*{_SITE}\s*(?:下载(?:后|并|再)\s*)?{_IMPORT}(?:\s*{_SITE})?", re.I,
)
_EXCLUDED_SOURCE = re.compile(
    r"(?:(?<![未不])排除掉?|(?:不(?:[要用必能可得应]|需要|允许)?|无[需须]|禁止|别|勿)\s*"
    r"(?:(?:再|改为?|直接|另外)\s*)?"
    r"(?:从|去|到|拿|补?查(?:询|看)?|看|[使引采]?用|参考|访问|检索|对[照比]|考虑|包含))\s*"
    rf"(?:(?:后台|本地)\s*)?(?:已经?\s*)?(?:{_SITE}|{_MANUAL.pattern})", re.I,
)


def _sources(text: str) -> tuple[bool, bool]:
    """Return the requested website and knowledge sources without modifying the model prompt."""
    # Collapse only adjacent provenance words. A separate catalogue after
    # a conjunction is a second source, unless that lookup is negated.
    references = _IMPORTED_WEBSITE.sub("录入资料", " ".join(text.split()))
    references = _EXCLUDED_SOURCE.sub(" ", references)
    manual = bool(_MANUAL.search(references))
    if manual and "官网" in references and "用量" in references:
        references = manual_source_references(references)
    return bool(_OFFICIAL.search(references)), manual


def _requires_materials(messages: list[dict], called: set[str]) -> bool:
    """Only the first generation of an identifiable brand enquiry needs a mandatory lookup."""
    text = _question(messages[-1])
    if (re.search(r"翻译|润色|改写|写首|写一首|写一篇|设计一个|创作(?:一|个|首|篇)|写代码", text)
            and not re.search(r"核实|查证|核对", text)):
        return False
    if not text or re.search(r"(?:不是|并非|非)\s*(?:瀚铠|瀚鎧|vastarmor)", text, re.I):
        return False
    official, manual = _sources(text)
    if manual and not official:
        return False
    if _BRAND.search(text) or _SKU.search(_normalise(text)):
        return True
    text = _search_text(text)
    if _OTHER_VENDOR.search(text):
        return False
    if (_customer_subject(text)
            or re.match(r"^\s*请?(?:根据|检索|对照|[只仅]?查[询看]?|[只仅]看)\s*(?:官网|官方网站|官方资料)", text)
            or official and manual):
        return True
    if _new_topic(text):
        return False
    # 'called' comes from the last user turn alone, never the entire conversation.
    if _FOLLOW.search(text) and (_MATERIALS & called or official and _KNOWLEDGE in called):
        return True
    previous = next((_question(m) for m in reversed(messages[:-1]) if m.get("role") == "user"), "")
    return bool(previous and _customer_followup(text, previous, called))


def _knowledge_query(text: str) -> bool:
    return bool(_KNOWLEDGE_QUERY.search(text) or len(text) <= MAX_QUERY_CHARACTERS and inference_query(text))


def _requires_knowledge(messages: list[dict], called: set[str]) -> bool:
    last = messages[-1]
    content = last.get("content")
    if isinstance(content, list) and any(part.get("type") != "text" for part in content):
        return False
    text = _question(last)
    official, manual = _sources(text)
    if official or re.search(r"翻译|润色|改写|写代码|写一?篇|写一?首|创作", text):
        return False
    if manual or _knowledge_query(text):
        return True
    document = _DOCUMENT_QUERY.search(text)
    if not document and (_KNOWLEDGE not in called or _new_topic(text)
                         or not (_FOLLOW.search(text) or _KNOWLEDGE_FOLLOW.search(text))):
        return False
    # A fresh product enquiry takes precedence over generic words such as 卡 or 配置
    # inherited from a previous knowledge lookup. Explicit data requests won above.
    subject = _search_text(text)
    if _BRAND.search(text) or _SKU.search(subject) or _customer_subject(subject) or _OTHER_VENDOR.search(subject):
        return False
    if document:
        return True
    return not (_board_followup(subject, called) or re.search(r"官网|驱动|售后|质保|客服|经销商", text))


def _picture_history(history: list[dict]) -> tuple[set[str], set[str], set[str]]:
    """Use the tool call, never a source name supplied by the model, for follow-up routing."""
    from vastarmorai_mcp_materials.preview_observations import OBSERVATION_PREFIX

    called, pictures, earlier, returned = set(), set(), set(), set()
    pending = {}
    escaped = json.dumps(OBSERVATION_PREFIX)[1:-1]
    for message in history:
        if message.get("role") == "user":
            # Charts, tables and PDF pages have ordinary result text. Their
            # references are intentionally absent from the model's history.
            earlier.update((pictures | returned) or called)
            called.clear()
            pictures.clear()
            returned.clear()
            pending.clear()
        elif message.get("role") == "assistant":
            pending = {}
            for call in message.get("tool_calls") or ():
                name = call.get("function", {}).get("name")
                if name in _MATERIALS or name == _KNOWLEDGE:
                    called.add(name)
                    if call.get("id"):
                        pending[call["id"]] = name
        elif message.get("role") == "tool" and (name := pending.get(message.get("tool_call_id"))):
            content = message.get("content")
            if isinstance(content, list):
                content = "\n".join(p.get("text", "") for p in content if p.get("type") == "text")
            if isinstance(content, str) and (OBSERVATION_PREFIX in content or escaped in content):
                pictures.add(name)
            elif isinstance(content, str) and re.search(r'"results"\s*:\s*\[\s*\{', content):
                returned.add(name)
    # When there is a visual observation, other results in the same turn
    # may also have a card, even though their text has no observation prefix.
    return called, (pictures | returned if pictures else pictures), earlier


def _picture_lookup(message: dict, called: set[str], pictures: set[str], earlier: set[str]) -> set[str]:
    """Only resolve the source. The managed model selects the pictures and their relationships."""
    text = _question(message)
    content = message.get("content")
    if (isinstance(content, list) and any(p.get("type") != "text" for p in content)
            or _TOPIC_SWITCH.search(text) or any(_sources(text))
            or _BRAND.search(text) or _SKU.search(_normalise(text))
            or re.search(r"翻译|润色|改写|写代码|写一?篇|写一?首|创作|如何截图|怎么截图", text)):
        return set()
    if _PICTURE_REFERENCE.search(text):
        # For explicit references across turns let the model disambiguate
        # among previously observed sources without passing stale evidence.
        sources = earlier | (pictures or called)
        if sources and _knowledge_query(text):
            sources.add(_KNOWLEDGE)
        return sources
    return pictures if _PICTURE_ATTRIBUTE.search(text) else set()


def _needs_supplement(messages: list[dict], latest: int) -> bool:
    """An explicit two-source question starts with the website, then requests local evidence once."""
    text = _question(messages[latest])
    if not all(_sources(text)):
        return False
    called = {call.get("function", {}).get("name")
              for message in messages[latest + 1:] if message.get("role") == "assistant"
              for call in message.get("tool_calls") or ()}
    return bool(called & _MATERIALS and _KNOWLEDGE not in called)


def _bound_lookup(request: dict) -> None:
    """Bound the tool selector only, leaving the subsequent answer's budget intact."""
    template = request.get("chat_template_kwargs", {})
    if (isinstance(template, dict) and "enable_thinking" not in template and "reasoning_effort" not in template
            and "thinking_budget_tokens" not in request and "reasoning_budget_tokens" not in request):
        request.setdefault("reasoning_effort", "low")
    # llama-server accepts three spellings. Never raise an explicit lower limit, including zero.
    keys = ("n_predict", "max_completion_tokens", "max_tokens")
    if not any(key in request for key in keys):
        request["max_tokens"] = _LOOKUP_LIMIT
    for key in keys:
        value = request.get(key)
        if type(value) is int and (value == -1 or value > _LOOKUP_LIMIT):
            request[key] = _LOOKUP_LIMIT


def _omit_previous_evidence(messages: list[dict]) -> None:
    """Keep conversation references and call arguments, not stale payloads, in the selector prompt."""
    pending = set()
    for message in messages:
        if message.get("role") == "assistant":
            pending = {
                call["id"] for call in message.get("tool_calls") or ()
                if isinstance(call.get("id"), str) and call["id"]
                and call.get("function", {}).get("name") in _MATERIALS | {_KNOWLEDGE}
            }
        elif message.get("role") == "tool":
            if message.get("tool_call_id") in pending:
                message["content"] = "上一轮资料结果已过期，请按当前问题重新查询。"
        else:
            pending.clear()


def _product_miss(messages: list[dict]) -> bool:
    """Recognise a single completed local miss before looking up other sources."""
    if len(messages) < 2 or messages[-2].get("role") != "assistant":
        return False
    calls = messages[-2].get("tool_calls") or ()
    last = messages[-1]
    if (len(calls) != 1 or calls[0].get("function", {}).get("name") != "get_products_info"
            or not last.get("tool_call_id") or last["tool_call_id"] != calls[0].get("id")):
        return False
    content = last.get("content")
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict) and content[0].get("type") == "text":
        content = content[0].get("text")
    try:
        result = json.loads(content)
    except (ValueError, TypeError, RecursionError):
        return False
    return (isinstance(result, dict) and result.get("category") == "Products" and result.get("status") == "no_results"
            and not result.get("responseMode") and not result.get("clarification"))


def grounded_chat(body: bytes, limit: int) -> bytes | None:
    """Scope the first automatic tool choice without changing explicit choices."""
    if b'"tools"' not in body or (b'get_social_media_info' not in body and b'get_knowledge_info' not in body):
        return None
    try:
        request = json.loads(body)
        if (not isinstance(request, dict) or request.get("model") != "SmartXH"
                or request.get("tool_choice", "auto") != "auto"):
            return None
        tools, messages = request.get("tools"), request.get("messages")
        if not isinstance(tools, list) or not isinstance(messages, list) or not messages:
            return None
        names = {item["function"]["name"] for item in tools if item.get("type") == "function"}
        official = _MATERIALS <= names
        if not official and _KNOWLEDGE not in names:
            return None
        latest = next((i for i in reversed(range(len(messages))) if messages[i].get("role") == "user"), 0)
        called, pictures, earlier = _picture_history(messages[:latest])
        picture = _picture_lookup(messages[latest], called, pictures, earlier) & names
        recheck = bool(picture)
        supplement = official and messages[-1].get("role") == "tool" and _needs_supplement(messages, latest)
        knowledge = _KNOWLEDGE in names and (supplement or _requires_knowledge(messages, called))
        repeat = picture if latest == len(messages) - 1 else set()
        if ((repeat or knowledge or official and _requires_materials(messages, called)) and not request.get("response_format")
                and not request.get("grammar") and not request.get("json_schema")):
            # An explicit two-source comparison gets one lookup per source
            # before returning to the normal catalogue, including web fallback.
            offered = repeat or ({_KNOWLEDGE} if knowledge else _MATERIALS)
            request["tools"] = [tool for tool in tools
                                if tool.get("type") == "function" and tool["function"]["name"] in offered]
            request["tool_choice"] = "required"
            _bound_lookup(request)
            _omit_previous_evidence(messages[:latest])
            instruction = _RECHECK if repeat else _LOOKUP
            question = _question(messages[latest])
            if repeat and pictures and (re.search(r"仅凭|凭借|单凭|外观", question) or _PICTURE_ATTRIBUTE.search(question)):
                # In the selector request alone, keep the unsupported inference out of the search criteria.
                # Quote the question at user priority. The answer request receives the original unchanged.
                messages[latest]["content"] = _LOCATE_PICTURE + json.dumps(question, ensure_ascii=False)
            if not repeat and re.search(r"照片|图片|示意图|截图", question):
                instruction += "查询图片时保留用户描述可见内容的完整自然语言问句，不要压缩成关键词。"
        else:
            instruction = (_GROUNDING if official else "") + (_KNOWLEDGE_RULE if _KNOWLEDGE in names else "")
            if recheck:
                instruction += _FOLLOWUP_LIMITS
            if earlier or pictures or recheck or _KNOWLEDGE in names and messages[-1].get("role") == "tool":
                # Tool selection and answer generation are separate requests.
                # Earlier payloads may belong to entries that have since been withdrawn.
                _omit_previous_evidence(messages[:latest])
            if official and "web_search" in names and messages[-1].get("role") == "tool":
                instruction += _WEB_CHECK
                if _product_miss(messages):
                    request.setdefault("parallel_tool_calls", False)
        if (official and "get_products_info" in called and not (repeat or knowledge)
                and _ORDINAL_SHORT.search(_question(messages[latest]))
                and _requires_materials(messages[:latest + 1], called)):
            instruction += _MODEL_ORDER
        first = messages[0]
        content = first.get("content")
        if first.get("role") != "system":
            messages.insert(0, {"role": "system", "content": instruction})
        elif isinstance(content, str) and instruction not in content:
            first["content"] = content + "\n\n" + instruction
        elif isinstance(content, list) and content and all(
                part.get("type") == "text" and isinstance(part.get("text"), str)
                and instruction not in part["text"] for part in content):
            content.append({"type": "text", "text": instruction})
        elif instruction not in (_LOOKUP, _RECHECK):
            return None
        encoded = json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        return encoded if len(encoded) <= limit else None
    except (ValueError, RecursionError, KeyError, TypeError, AttributeError):
        # Invalid or unsupported requests are still the model server's responsibility.
        return None


class StreamBindings:
    """A replay can attest only the most recent tagged POST for that stream identity."""

    def __init__(self):
        self.tokens: OrderedDict[str, tuple[str, str, bool]] = OrderedDict()

    @staticmethod
    def valid_turn(request: Request) -> bool:
        turns = request.headers.getlist(TURN_HEADER)
        if not turns:
            return True
        if len(turns) != 1 or not TURN.fullmatch(turns[0]) or TASK_HEADER not in request.headers:
            return False
        if request.method == "POST" and request.url.path == "/v1/chat/completions":
            streams = request.headers.getlist("x-conversation-id")
        elif request.method == "GET" and request.url.path == "/v1/stream":
            streams = request.query_params.getlist("conv_id")
        else:
            return False
        return len(streams) == 1 and 0 < len(streams[0]) <= 512

    def token_for(self, request: Request) -> str | None:
        token = request.headers.get(TASK_HEADER, "")
        turn = request.headers.get(TURN_HEADER, "")
        valid = bool(TOKEN.fullmatch(token))
        if request.method == "POST" and request.url.path == "/v1/chat/completions":
            identity = request.headers.get("x-conversation-id", "")
            if identity and len(identity) <= 512:
                self.tokens.pop(identity, None)
                if valid:
                    self.tokens[identity] = (token, turn, False)
                    if len(self.tokens) > 2048:
                        self.tokens.popitem(last=False)
            return token if valid else None
        if valid and request.method == "GET" and request.url.path == "/v1/stream":
            if self.tokens.get(request.query_params.get("conv_id", "")) == (token, turn, True):
                return token
        return None

    def pending(self, request: Request, token: str) -> bool:
        turn = request.headers.get(TURN_HEADER, "")
        return bool(turn) and self.tokens.get(request.query_params.get("conv_id", "")) == (token, turn, False)

    def accepted(self, request: Request, token: str) -> None:
        if request.method != "POST":
            return
        identity = request.headers.get("x-conversation-id", "")
        turn = request.headers.get(TURN_HEADER, "")
        if self.tokens.get(identity) == (token, turn, False):
            self.tokens[identity] = (token, turn, True)

    def discard_pending(self, request: Request, token: str) -> None:
        identity = request.headers.get("x-conversation-id", "")
        if self.tokens.get(identity) == (token, request.headers.get(TURN_HEADER, ""), False):
            self.tokens.pop(identity)


class GenerationProof:
    def __init__(self, *, sse: bool):
        self.sse = sse
        self.pending = bytearray()
        self.skip = False
        self.observed = False
        self.finished = False
        self.completion_id = ""
        self.terminal = self.done = False

    def _observe_choices(self, body: bytes) -> bool:
        try:
            response = json.loads(body)
        except (ValueError, RecursionError):
            return False
        choices = response.get("choices") if isinstance(response, dict) else None
        if not isinstance(choices, list):
            return False
        identifier = response.get("id")
        if self.sse and isinstance(identifier, str) and 0 < len(identifier) <= 128:
            if not self.completion_id:
                self.completion_id = identifier
            if (identifier == self.completion_id and len(choices) == 1 and isinstance(choices[0], dict)
                    and choices[0].get("finish_reason") in ("stop", "length", "tool_calls")):
                self.terminal = True
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            reason = choice.get("finish_reason")
            if isinstance(reason, str) or isinstance(choice.get("delta"), dict) or isinstance(choice.get("message"), dict):
                self.observed = True
            if reason == "stop":
                return True
        return False

    def feed(self, chunk: bytes) -> bool:
        if not self.sse:
            if len(self.pending) + len(chunk) > MAX_EVENT_BYTES:
                self.pending.clear()
                self.skip = True
            elif not self.skip:
                self.pending.extend(chunk)
            return False
        # Never aggregate a whole SSE response. Oversize events are ignored,
        # then parsing resumes at the next newline.
        start = 0
        while start < len(chunk):
            end = chunk.find(b"\n", start)
            stop = len(chunk) if end < 0 else end
            if not self.skip:
                if len(self.pending) + stop - start <= MAX_EVENT_BYTES:
                    self.pending.extend(memoryview(chunk)[start:stop])
                else:
                    self.pending.clear()
                    self.skip = True
            if end < 0:
                break
            if not self.skip and self.pending.startswith(b"data:"):
                line = self.pending[5:].strip()
                if line == b"[DONE]":
                    self.done = self.terminal
                    return self.finished
                terminal = b'"stop"' in line or b'"tool_calls"' in line or b'"length"' in line
                if (not self.observed or terminal) and self._observe_choices(line):
                    self.finished = True
            self.pending.clear()
            self.skip = False
            start = end + 1
        return False

    def complete(self) -> bool:
        return not self.sse and not self.skip and self._observe_choices(self.pending)
