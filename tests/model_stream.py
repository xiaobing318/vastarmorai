"""Measure a complete streamed answer while retaining the existing Chat tool loop."""
from __future__ import annotations

from dataclasses import replace
import json
import math
import time

import httpx


class StreamTrace:
    """Adapt Chat's post to SSE. Keep the native timing of each model call, including selectors."""

    def __init__(self, client: httpx.AsyncClient):
        self.client = client
        self.started = time.monotonic()
        self.calls: list[dict] = []
        self.replies: list[dict] = []

    async def post(self, path, *, json, headers) -> httpx.Response:
        start = time.monotonic()
        async with self.client.stream("POST", path, json={**json, "stream": True}, headers=headers) as stream:
            stream.raise_for_status()
            payload, metrics = await _read(stream, self.started)
            metrics["elapsedMs"] = round(1000 * (time.monotonic() - start), 2)
            self.calls.append(metrics)
            self.replies.append(payload)
            return httpx.Response(stream.status_code, json=payload, request=stream.request)


async def replay(chat, replies, trace):
    """Replay only the recorded model replies against the same read-only MCP tools."""
    if not replies:
        return "no_complete_frames"
    remaining = iter(replies)

    def respond(request):
        frame = next(remaining, None)
        if frame is None:
            raise ValueError("没有下一段可回放的模型回复")
        return httpx.Response(200, json=frame)

    repeated = {"user": trace["user"], "steps": []}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://replay.invalid") as fixed:
        try:
            await replace(chat, client=fixed).turn([], repeated)
        except (ValueError, KeyError, TypeError, httpx.HTTPError) as exc:
            return "failed_" + type(exc).__name__
    return "same" if repeated == trace and next(remaining, None) is None else "different"


async def _read(stream, started):
    # Use the first nonblank piece of the final answer, excluding reasoning and tool preambles.
    done = False
    finish = None
    text, tools = [], []
    metrics = {}
    async for line in stream.aiter_lines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if done:
            raise ValueError("流式结束后仍收到数据")
        if data == "[DONE]":
            done = True
            continue
        frame = json.loads(data)
        if frame.get("truncated") or frame.get("error"):
            raise ValueError("推理回复截断或异常")
        if timing := frame.get("timings"):
            rate = timing.get("predicted_per_second")
            if type(rate) in (float, int) and math.isfinite(rate) and rate >= 0:
                metrics["tokensPerSecond"] = rate
        for choice in frame["choices"]:
            if choice.get("index", 0) != 0 or finish or choice.get("truncated"):
                raise ValueError("单路推理收到额外输出或截断标记")
            delta = choice["delta"]
            if content := delta.get("content"):
                if content.strip() and "firstAnswerMs" not in metrics:
                    metrics["firstAnswerMs"] = round(1000 * (time.monotonic() - started), 2)
                text.append(content)
            for piece in delta.get("tool_calls") or ():
                index = piece["index"]
                if type(index) is not int or not 0 <= index <= len(tools) or index >= 8:
                    raise ValueError("工具分片编号无效")
                if index == len(tools):
                    tools.append({"type": "function", "id": "", "function": {"name": "", "arguments": ""}})
                call = tools[index]
                call["id"] += piece.get("id") or ""
                for field in ("name", "arguments"):
                    call["function"][field] += piece.get("function", {}).get(field) or ""
            finish = choice.get("finish_reason")
    if (not done or finish != ("tool_calls" if tools else "stop")
            or any(not t["id"] or not t["function"]["name"] for t in tools)
            or len({t["id"] for t in tools}) != len(tools)):
        raise ValueError("缺少完整工具或问答终态")
    message = {"role": "assistant", "content": "".join(text)}
    if tools:
        message["tool_calls"] = tools
        metrics.pop("firstAnswerMs", None)
    metrics["finish"] = finish
    return {"choices": [{"message": message, "finish_reason": finish}]}, metrics
