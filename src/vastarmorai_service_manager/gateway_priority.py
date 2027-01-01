"""Bound the handoff from a verified background inference wave to foreground requests."""

import asyncio
import hashlib
from io import BytesIO
import json
import re
import time

from starlette.requests import Request

from .gateway_slots import SlotCoordinator


_SLOT = b',"id_slot":0'
_CHAT = {"/v1/chat/completions", "/chat/completions"}
_FIELDS = {
    "model", "messages", "stream", "n", "temperature", "top_p", "max_tokens", "max_completion_tokens",
    "presence_penalty", "frequency_penalty", "chat_template_kwargs",
}
_HEADERS = {
    "accept", "accept-encoding", "accept-language", "connection", "content-length", "content-type",
    "host", "origin", "referer", "user-agent", "authorization", "x-api-key", "cookie",
    "sec-fetch-site", "sec-fetch-mode", "sec-fetch-dest", "sec-ch-ua", "sec-ch-ua-mobile", "sec-ch-ua-platform",
}
# The bundled WebUI sends conversation and sampling options for a single
# templated history. Never accept alternate prompts or child task counts.
_UI_FIELDS = _FIELDS | {
    "return_progress", "sse_ping_interval", "tools", "tool_choice", "parallel_tool_calls", "stream_options",
    "reasoning_format", "reasoning_control", "reasoning_effort", "thinking_budget_tokens", "continue_final_message",
    "add_generation_prompt", "dynatemp_range", "dynatemp_exponent", "top_k", "min_p", "xtc_probability",
    "xtc_threshold", "typ_p", "repeat_last_n", "repeat_penalty", "dry_multiplier", "dry_base", "dry_allowed_length",
    "dry_penalty_last_n", "samplers", "backend_sampling", "timings_per_token", "seed", "stop", "response_format",
}
_UI_HEADERS = _HEADERS | {
    "x-conversation-id", "x-vastarmor-task", "x-vastarmor-turn", "priority", "cache-control", "pragma",
    "sec-gpc", "dnt", "x-request-id", "x-forwarded-for", "x-forwarded-proto", "x-real-ip", "cf-connecting-ip",
    "cf-ipcountry", "cf-ray", "cf-visitor", "cdn-loop",
}


def _unique(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def _message(item: object) -> bool:
    if (not isinstance(item, dict) or item.keys() != {"role", "content"}
            or item["role"] not in ("system", "user", "assistant")):
        return False
    content = item["content"]
    if isinstance(content, str):
        return bool(content.encode())
    return isinstance(content, list) and bool(content) and all(
        isinstance(part, dict) and part.keys() == {"type", "text"} and part["type"] == "text"
        and isinstance(part["text"], str) and part["text"].encode() for part in content
    )


def _candidate(request: Request, body: BytesIO, limit: int, *, shared: bool = False) -> str | None:
    """The chat endpoint renders one text history. Exclude child tasks and all alternate inputs."""
    scope, headers = request.scope, request.headers
    if (request.method != "POST" or scope["path"] not in _CHAT or scope.get("query_string")
            or scope.get("raw_path") != scope["path"].encode()
            or body.tell() + len(_SLOT) + (3 if shared else 0) > min(limit, 1024 * 1024)
            or not set(headers) <= (_UI_HEADERS if shared else _HEADERS) or len(set(headers)) != len(headers)
            or headers.get("content-length") != str(body.tell())
            or headers.get("connection", "keep-alive").lower() not in ("keep-alive", "close")
            or not re.fullmatch(r'application/json(?:\s*;\s*charset\s*=\s*(?:utf-8|"utf-8"))?',
                                headers.get("content-type", "").lower())):
        return None
    try:
        data = json.loads(body.getvalue().decode(), object_pairs_hook=_unique)
        if not isinstance(data, dict) or not data.keys() <= (_UI_FIELDS if shared else _FIELDS):
            return None
        model, messages = data.get("model"), data.get("messages")
        if (not isinstance(model, str) or not model.strip()
                or not isinstance(messages, list) or not messages or type(data.get("stream", False)) is not bool
                or type(data.get("n", 1)) is not int or data.get("n", 1) != 1):
            return None
        if shared:
            if not all(isinstance(m, dict) and m.get("role") in ("system", "user", "assistant", "tool")
                       for m in messages):
                return None
        elif not all(map(_message, messages)) or messages[-1]["role"] != "user":
            return None
        if "chat_template_kwargs" in data:
            options = data["chat_template_kwargs"]
            if (not isinstance(options, dict) or options.keys() != {"enable_thinking"}
                    or type(options["enable_thinking"]) is not bool):
                return None
        if "max_tokens" in data and "max_completion_tokens" in data:
            return None
        maximum = data.get("max_tokens", data.get("max_completion_tokens", 1))
        if type(maximum) is not int or not (0 < maximum < 2**31 or shared and maximum == -1):
            return None
        for name, low, high in (("temperature", 0, 2), ("top_p", 0, 1),
                                ("presence_penalty", -2, 2), ("frequency_penalty", -2, 2)):
            value = data.get(name, 0)
            if type(value) not in (int, float) or not low <= value <= high:
                return None
        return hashlib.sha256(model.encode()).hexdigest()
    except (ValueError, RecursionError):
        return None


class InferenceHandoff:
    """A single worker renews one lease. Only the gateway event loop accesses it."""

    # Only the older single-slot protocol waits for a supervisor offer.
    MAX_WAIT = 1.0
    LEASE = 1.1

    def __init__(self) -> None:
        self.slots = SlotCoordinator()
        self._wave = 0
        self._until = 0.0
        self._released = asyncio.Event()
        self._released.set()
        self._waiters: dict[asyncio.Event, str] = {}
        self._offered = False

    def _end(self) -> None:
        self._released.set()
        for waiting in self._waiters:
            waiting.set()
        self._waiters.clear()

    def observe(self, value: int) -> None:
        """Wave IDs use this machine's monotonic clock. A negative ID ends only that wave."""
        self.slots.observe(value, time.monotonic() + self.LEASE)
        if value < 0:
            if -value == self._wave:
                self._end()
            return
        if value < self._wave or value == self._wave and self._released.is_set():
            return
        if value != self._wave:
            self._end()
            self._released = asyncio.Event()
            self._wave = value
            self._offered = False
        elif time.monotonic() >= self._until:
            self._offered = True  # A renewal cannot restore continuity after a lapsed lease.
        self._until = time.monotonic() + self.LEASE

    def lease(self, wave: int, lease: dict) -> dict:
        if wave and (wave < self._wave or wave == self._wave and self._released.is_set()):
            return {}
        result = self.slots.command(wave, lease, time.monotonic() + self.LEASE)
        if (lease.get("abandon") is True or wave and lease.get("invalidate") is True) and not self.slots.wave:
            self.observe(-self._wave)
        elif wave and self.slots.wave == wave:
            self.observe(wave)
        return result

    def offer(self, wave: int, model_digest: str) -> None:
        """Spend a verified slot-zero observation once, even on a miss or cancellation."""
        if (type(wave) is not int or wave != self._wave or self._released.is_set() or self._offered
                or time.monotonic() >= self._until or not isinstance(model_digest, str)
                or not re.fullmatch("[0-9a-f]{64}", model_digest)):
            return
        self._offered = True
        for waiting, digest in self._waiters.items():
            if digest == model_digest:
                waiting.set()
                break

    async def before_generation(self, request: Request | None = None, body: BytesIO | None = None,
                                limit: int = 0) -> None:
        event = self._released
        now = time.monotonic()
        if request is not None and body is not None and hasattr(request.state, "mainStartNs"):
            shared = self.slots.sharing
            digest = _candidate(request, body, limit, shared=True) if shared else None
            slot = self.slots.chat(request, digest)
            if shared or self.slots.wave:
                if slot is not None:
                    raw = body.getvalue()
                    end = len(raw.rstrip()) - 1
                    body.seek(end)
                    body.write(f',"id_slot":{slot}'.encode("ascii"))
                    body.write(raw[end:])
                return
        deadline = min(now + self.MAX_WAIT, self._until)
        if event.is_set() or now >= deadline:
            return
        waiting = event
        if not self._offered and request is not None and body is not None:
            if digest := _candidate(request, body, limit):
                waiting = asyncio.Event()
                self._waiters[waiting] = digest
        try:
            async with asyncio.timeout(deadline - time.monotonic()):
                await waiting.wait()
        except TimeoutError:
            return
        finally:
            self._waiters.pop(waiting, None)
        # Release, replacement or expiry between notification and wake-up invalidates the offer.
        if (waiting is not event and not event.is_set() and body is not None
                and time.monotonic() < min(deadline, self._until)):
            raw = body.getvalue()
            end = len(raw.rstrip()) - 1
            body.seek(end)
            body.write(_SLOT)
            body.write(raw[end:])
