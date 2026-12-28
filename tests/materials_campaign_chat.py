"""Independent, bounded official-tool conversations. Record evidence signals without grading prose."""
from __future__ import annotations

import asyncio
from hashlib import sha256
import json
import re
import time

import httpx

from tests.materials_tool_contract import _unique
from vastarmorai_mcp_materials.query import _prepare_query
from vastarmorai_mcp_materials.server import TOOL_CATEGORIES


_SECONDS = 240
_REQUESTS = 4
_CALLS = 6
_SYSTEM = (
    "请查询官网资料工具，遵守工具的回答约束，仅据本轮已核验正文简短作答。"
    "若能核实具体参数，请将字段名和带单位的原值用全角冒号分隔，独立成行。"
    "在末尾的来源部分逐行列出所用结果的完整 sourceUrl。无法确认时说明限制。"
)


class _Gap(Exception):
    """Incomplete or unusable generation. The reason is always a fixed local metric name."""


def _part(calls, delta):
    """llama.cpp emits the call header and argument fragments in separate SSE deltas."""
    index = delta["index"]
    if type(index) is not int or not 0 <= index <= len(calls) or index >= _CALLS:
        raise _Gap("chatBlocked")
    if index == len(calls):
        calls.append(dict(id="", type="function", function=dict(name="", arguments="")))
    call = calls[index]
    function = delta.get("function", {})
    if (("id" in delta or "type" in delta) and delta.get("type") != "function"
            or delta.get("truncated", False) is not False or function.get("truncated", False) is not False
            or (call["id"] and "id" in delta) or (call["function"]["name"] and "name" in function)):
        raise _Gap("chatBlocked")
    call["id"] += delta.get("id", "")
    for field in ("name", "arguments"):
        call["function"][field] += function.get(field, "")


async def _stream(chat, key, body):
    calls, parts = [], []
    first = finish = None
    done = False
    # The HTTP client is shared with MCP. Never install a default model credential.
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with chat.client.stream("POST", "/v1/chat/completions", params={"autoload": "false"},
                                  headers=headers, json=body, follow_redirects=False) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if done or response.num_bytes_downloaded > 4 * 1024 * 1024:
                raise ValueError
            if data == "[DONE]":
                done = True
                continue  # Drain the response before using any result.
            frame = json.loads(data, object_pairs_hook=_unique)
            if "error" in frame or frame.get("truncated", False) is not False:
                raise ValueError
            if frame["choices"] == [] and finish and "usage" in frame:
                continue
            choice, = frame["choices"]
            delta = choice["delta"]
            if (finish is not None or choice.get("index", 0) != 0 or delta.get("role", "assistant") != "assistant"
                    or any(obj.get("truncated", False) is not False for obj in (choice, delta))):
                raise ValueError
            finish = choice.get("finish_reason")
            if delta.get("function_call") or delta.get("refusal"):
                raise _Gap("chatBlocked")
            if (text := delta.get("content")) is not None:
                if first is None and text.strip():
                    first = time.monotonic()
                parts.append(text)
            for piece in delta.get("tool_calls") or ():
                _part(calls, piece)
    if not done or not finish:
        raise ValueError
    if finish == "length":
        raise _Gap("chatTruncated")
    if finish != ("tool_calls" if calls else "stop") or (not calls and first is None):
        raise _Gap("chatNoAnswer")
    content = "".join(parts)
    if (key and key in content) or re.search(r"<\s*/?\s*(?:think|analysis|reasoning)\b|<\|channel\|>", content, re.I):
        raise _Gap("chatUntrusted")
    return content, calls, first


def _batch(calls, offered, seen, key):
    """Validate the entire batch before forwarding even its first call."""
    if len(seen) + len(calls) > _CALLS:
        raise _Gap("chatBlocked")
    requests = []
    for call in calls:
        uid, function = call["id"], call["function"]
        name = function["name"]
        if (name not in offered or not uid.strip() or uid in seen
                or key and (key in uid or key in function["arguments"])):
            raise _Gap("chatBlocked")
        seen.add(uid)
        try:
            args = json.loads(function["arguments"], object_pairs_hook=_unique)
            if not isinstance(args, dict) or args.keys() - {"query", "limit"}:
                raise _Gap("chatBlocked")
            query, limit = args.get("query", ""), args.get("limit")
            _prepare_query(query, products=TOOL_CATEGORIES[name] == "Products")
            if (key and key in query) or (limit is not None and (type(limit) is not int or not 1 <= limit <= 10)):
                raise _Gap("chatBlocked")
        except (ValueError, RecursionError):
            raise _Gap("chatBlocked") from None
        requests.append((uid, name, args))
    return requests


def _values(lines, expected):
    from tests.materials_cohort import _parameter

    return {pair[1] for line in lines if expected and (pair := _parameter(line)) and pair[0] == expected[0]}


def _signals(answer, expected, sources, evidence_conflict):
    """Exact observable coincidences, never a correctness or error verdict."""
    links = set(re.findall(r"https?://[^\s)>\]]+", answer))
    cited = False
    values = _values(answer.splitlines(), expected)
    for line in answer.splitlines():
        reference = re.fullmatch(r"(?:[-*+] )?(?:来源[：:]\s*)?(?:\[[^\]]+\]\((https?://\S+)\)"
                                 r"|<(https?://\S+)>|(https?://\S+))", line.strip())
        if reference and next(filter(None, reference.groups())) in sources:
            cited = True
    conflict = bool(values and values != {expected[1]})
    supported = cited and len(links) == 1 and sources.get(next(iter(links)), False)
    signal = bool(supported and values and not conflict and not evidence_conflict)
    return dict(chatCited=int(cited), chatSourceMissing=int(not cited), chatConflict=int(conflict),
                chatUnsupported=int(bool(values) and not signal), chatValueSignal=int(signal),
                chatInsufficient=int(not signal))


async def ask(chat, *, key, page, query, expected, run, levels, verify) -> dict[str, int]:
    """Ask one frozen question with fresh history and verify every MCP result before model feedback."""
    started = time.monotonic()
    original = page.original
    digests = original.identifiers()
    counts = dict(chatQuestions=1, chatParameterQueries=int(bool(expected)), chatNoExpected=int(not expected),
                  chatRequests=0, chatToolCalls=0, chatCategoryCalls=0, chatCompleted=0,
                  chatTimeouts=0, chatFailures=0, chatInsufficient=0, chatCited=0, chatConflict=0,
                  chatEvidenceConflict=0, chatUnsupported=0, chatValueSignal=0, chatLow=int("low" in levels))
    sources = {}
    seen = set()
    phase = "chatSetupFailures"
    try:
        if (not original.eligible or original.restricted or (query, expected) != (original.query, original.expected)
                or not query or expected and expected[1] in query
                or key and key in query):
            raise _Gap("chatBlocked")
        tools = [tool for tool in chat.tools if tool["function"]["name"] in TOOL_CATEGORIES]
        offered = {tool["function"]["name"] for tool in tools}
        if (len(tools) != len(TOOL_CATEGORIES) or offered != TOOL_CATEGORIES.keys()
                or chat.client.base_url.host not in {"127.0.0.1", "::1", "localhost"}):
            raise ValueError
        messages = [dict(role="system", content=_SYSTEM), dict(role="user", content=query)]
        body = dict(model=chat.model, messages=messages, tools=tools, temperature=0, stream=True, max_tokens=1024)
        if counts["chatLow"]:
            body["reasoning_effort"] = "low"
        async with asyncio.timeout(_SECONDS):
            for _ in range(_REQUESTS):
                phase = "chatStreamFailures"
                counts["chatRequests"] += 1
                text, calls, first = await _stream(chat, key, body)
                if not calls:
                    counts.update(_signals(text, expected, sources, counts["chatEvidenceConflict"]))
                    counts.update(chatCompleted=1, chatFirstMs=round((first - started) * 1000))
                    digests["answer"] = sha256(text.encode()).hexdigest()
                    break
                if counts["chatRequests"] == _REQUESTS:
                    raise _Gap("chatTruncated")
                requests = _batch(calls, offered, seen, key)
                messages.append(dict(role="assistant", content=text, tool_calls=calls))
                for uid, name, args in requests:
                    phase = "chatToolFailures"
                    category = TOOL_CATEGORIES[name]
                    counts["chatToolCalls"] += 1
                    counts["chatCategoryCalls"] += int(category == original.section)
                    reply = await chat.session.call_tool(name, args)
                    if reply.isError:
                        raise ValueError
                    phase = "chatEvidenceFailures"
                    checked = verify(reply, args.get("query", ""), category)
                    wire = reply.content[0].text
                    if key and key in wire:
                        raise ValueError
                    if checked["cited"]:
                        rows = [row for row in reply.structuredContent["results"]
                                if row["relativePath"] == original.path and row["content"]]
                        url, = {row["sourceUrl"] for row in rows}
                        lines = (line.strip(" …") for row in rows for line in row["content"].splitlines())
                        values = _values(lines, expected)
                        if values and values != {expected[1]}:
                            counts["chatEvidenceConflict"] = 1
                        sources[url] = sources.get(url, False) or bool(checked["matched"])
                    messages.append(dict(role="tool", tool_call_id=uid, content=wire))
    except _Gap as gap:
        counts.update(chatInsufficient=1)
        counts[gap.args[0]] = 1
    except (TimeoutError, httpx.TimeoutException):
        counts["chatTimeouts"] = 1
    except Exception:
        # MCP, HTTP and validation errors can include credentials or full source passages.
        counts["chatFailures"] = counts[phase] = 1
    counts.update(chatRetrieved=int(bool(sources)), chatSourceUnavailable=int(not sources),
                  chatValueEvidence=int(any(sources.values())),
                  chatElapsedMs=round((time.monotonic() - started) * 1000))
    run.event("official-chat", digests=digests, **counts)
    return counts
