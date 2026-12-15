"""Observe completion metadata on the tagged WebUI stream without retaining chat text."""

from __future__ import annotations

import json
import re
from collections import OrderedDict

from starlette.requests import Request


TASK_HEADER = "x-vastarmor-task"
TOKEN = re.compile(r"[0-9a-f]{64}")
MAX_EVENT_BYTES = 256 * 1024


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
