"""Observe completion metadata on the tagged WebUI stream without retaining chat text."""

from __future__ import annotations

import json
import re
from collections import OrderedDict

from starlette.requests import Request
from vastarmorai_mcp_materials.support import OFFICIAL_PRIORITY
from vastarmorai_mcp_materials.terms import _SKU, _normalise


TASK_HEADER = "x-vastarmor-task"
TOKEN = re.compile(r"[0-9a-f]{64}")
MAX_EVENT_BYTES = 256 * 1024


# SmartXH clients can send the tool schemas without the MCP server's instructions.
_MATERIALS = {"get_products_info", "get_service_support_info", "get_sales_network_info",
              "get_social_media_info", "get_about_vastarmor_info"}
_KNOWLEDGE = "get_knowledge_info"
_OFFICIAL = re.compile(r"官网|官方网站|官方(?:资料|参数|规格|文档|信息|数据)")
_MANUAL = re.compile(r"录入的?(?:资料|数据|文档)|后台(?:资料|数据|录入)|本地资料|知识库")
_KNOWLEDGE_QUERY = re.compile(
    r"资料库|测试环境|性能(?:测试|数据|实测|对比)|大模型推理|推理性能|"
    r"吞吐量|并发推理|推理速度|tokens?\s*/\s*s|speed[- ]?bench", re.I,
)
_DOCUMENT_QUERY = re.compile(r"(?:根据|查询|查看|检索).{0,10}(?:资料|文档|表格|图表|报告)")
_KNOWLEDGE_FOLLOW = re.compile(r"卡|并发|配置|模型|量化|差距|实测|延迟|速度|性能|测试|数据|提速|图表|核对|详细|复核|原件|更快")
_KNOWLEDGE_RULE = (
    "录入资料和实测数据用 get_knowledge_info，每轮补全硬件、模型及要求的测试条件重新查证。"
    "只用本轮返回的 content，区分后台录入资料和官网信息。录入资料不附链接、文件名或内部标识。"
    "所问条件没有数据时明确说明缺项。"
)
_LOOKUP = "为最后一个用户问题调用最匹配的资料工具。请用上下文补齐主语，保留本轮条件，直接发出工具调用。"
_LOOKUP_LIMIT = 1024
_WEB_CHECK = "完整型号在本轮资料中查无记录时，只用联网工具核对官网原文，不再并行重复检索同一缺项。"
_GROUNDING = (
    "凡是关于瀚铠或其官网、产品、服务的问题和追问，必须先调用对应的资料工具，拿到本轮结果后再回答。"
    "用上下文补全型号和问题，官网页脚、客服热线和官方社交账号用 get_social_media_info，说明书用 "
    "get_service_support_info。不能以旧对话中的工具结果代替本轮核验。"
    "只引用本轮工具返回的有效正文、链接和核验日期，明确区分历史记录和当期核验。"
    "没有依据就明确说明无法确认。若确有未收录的资料且有联网工具，可再核对官网当前原文。"
    + OFFICIAL_PRIORITY
)


_BRAND = re.compile(r"瀚铠|瀚鎧|vastarmor", re.I)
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


def _requires_materials(messages: list[dict]) -> bool:
    """Only the first generation of an identifiable brand enquiry needs a mandatory lookup."""
    text = _question(messages[-1])
    if (re.search(r"翻译|润色|改写|写首|写一首|写一篇|设计一个|创作(?:一|个|首|篇)|写代码", text)
            and not re.search(r"核实|查证|核对", text)):
        return False
    if (_BRAND.search(text) or _SKU.search(_normalise(text))
            or re.match(r"^\s*(?:请)?(?:根据|查询|查看|检索|对照)\s*(?:官网|官方资料)", text)
            or _OFFICIAL.search(text) and _MANUAL.search(text)):
        return True
    if not _FOLLOW.search(text):
        return False
    # A new topic without a materials call breaks the preceding question's scope.
    for message in reversed(messages[:-1]):
        if message.get("role") == "user":
            return False
        if message.get("role") == "assistant" and any(
                call.get("function", {}).get("name") in _MATERIALS
                or _OFFICIAL.search(text) and call.get("function", {}).get("name") == _KNOWLEDGE
                for call in message.get("tool_calls") or ()):
            return True
    return False


def _requires_knowledge(messages: list[dict]) -> bool:
    last = messages[-1]
    content = last.get("content")
    if isinstance(content, list) and any(part.get("type") != "text" for part in content):
        return False
    text = _question(last)
    if _OFFICIAL.search(text) or re.search(r"翻译|润色|改写|写代码|写一篇|写首|创作", text):
        return False
    if _MANUAL.search(text) or _KNOWLEDGE_QUERY.search(text):
        return True
    if _DOCUMENT_QUERY.search(text) and not (_BRAND.search(text) or _SKU.search(_normalise(text))):
        return True
    if not (_FOLLOW.search(text) or _KNOWLEDGE_FOLLOW.search(text)):
        return False
    if re.search(r"官网|驱动|售后|质保|客服|经销商", text):
        return False
    for message in reversed(messages[:-1]):
        if message.get("role") == "user":
            break
        if message.get("role") == "assistant" and any(
                call.get("function", {}).get("name") == _KNOWLEDGE for call in message.get("tool_calls") or ()):
            return True
    return False


def _needs_supplement(messages: list[dict], latest: int) -> bool:
    """An explicit two-source question starts with the website, then requests local evidence once."""
    text = _question(messages[latest])
    if not (_OFFICIAL.search(text) and _MANUAL.search(text)):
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
        supplement = official and messages[-1].get("role") == "tool" and _needs_supplement(messages, latest)
        knowledge = _KNOWLEDGE in names and (supplement or _requires_knowledge(messages))
        if ((knowledge or official and _requires_materials(messages)) and not request.get("response_format")
                and not request.get("grammar") and not request.get("json_schema")):
            # An explicit two-source comparison gets one lookup per source
            # before returning to the normal catalogue, including web fallback.
            offered = {_KNOWLEDGE} if knowledge else _MATERIALS
            request["tools"] = [tool for tool in tools
                                if tool.get("type") == "function" and tool["function"]["name"] in offered]
            request["tool_choice"] = "required"
            _bound_lookup(request)
            _omit_previous_evidence(messages[:latest])
            instruction = _LOOKUP
        else:
            instruction = (_GROUNDING if official else "") + (_KNOWLEDGE_RULE if _KNOWLEDGE in names else "")
            if _KNOWLEDGE in names and messages[-1].get("role") == "tool":
                # Tool selection and answer generation are separate requests.
                # Earlier payloads may belong to entries that have since been withdrawn.
                _omit_previous_evidence(messages[:latest])
            if official and "web_search" in names and messages[-1].get("role") == "tool":
                instruction += _WEB_CHECK
                if _product_miss(messages):
                    request.setdefault("parallel_tool_calls", False)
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
        elif instruction != _LOOKUP:
            return None
        encoded = json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        return encoded if len(encoded) <= limit else None
    except (ValueError, RecursionError, KeyError, TypeError, AttributeError):
        # Invalid or unsupported requests are still the model server's responsibility.
        return None


class StreamBindings:
    """A replay can attest only the most recent tagged POST for that stream identity."""

    def __init__(self):
        self.tokens: OrderedDict[str, tuple[str, bool]] = OrderedDict()

    def token_for(self, request: Request) -> str | None:
        token = request.headers.get(TASK_HEADER, "")
        valid = bool(TOKEN.fullmatch(token))
        if request.method == "POST" and request.url.path == "/v1/chat/completions":
            identity = request.headers.get("x-conversation-id", "")
            if identity and len(identity) <= 512:
                self.tokens.pop(identity, None)
                if valid:
                    self.tokens[identity] = (token, False)
                    if len(self.tokens) > 2048:
                        self.tokens.popitem(last=False)
            return token if valid else None
        if valid and request.method == "GET" and request.url.path == "/v1/stream":
            if self.tokens.get(request.query_params.get("conv_id", "")) == (token, True):
                return token
        return None

    def accepted(self, request: Request, token: str) -> None:
        if request.method != "POST":
            return
        identity = request.headers.get("x-conversation-id", "")
        if self.tokens.get(identity) == (token, False):
            self.tokens[identity] = (token, True)


class GenerationProof:
    def __init__(self, *, sse: bool):
        self.sse = sse
        self.pending = bytearray()
        self.skip = False
        self.observed = False
        self.finished = False

    def _observe_choices(self, body: bytes) -> bool:
        try:
            response = json.loads(body)
        except (ValueError, RecursionError):
            return False
        choices = response.get("choices") if isinstance(response, dict) else None
        if not isinstance(choices, list):
            return False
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
                    return self.finished
                if (not self.observed or b'"stop"' in line) and self._observe_choices(line):
                    self.finished = True
            self.pending.clear()
            self.skip = False
            start = end + 1
        return False

    def complete(self) -> bool:
        return not self.sse and not self.skip and self._observe_choices(self.pending)
