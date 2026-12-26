"""Volatile, generation-scoped WebUI previews shared by the gateway's HTTP handlers."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import json
import re
import secrets
import struct
import time
from dataclasses import dataclass, field

from .session_archive import ArchiveError, _string as archive_string


MAX_LIVE_SESSIONS = 128
_CURSOR = struct.Struct(">9Q")
_SHA = re.compile("[0-9a-f]{64}")
_BLOCK_UNITS = 8192
_TOOL_UNITS = 256 * 1024
_STRUCTURE_BYTES = 1024 * 1024


def _invalid() -> ArchiveError:
    return ArchiveError(400, "invalid_live_event")


def _integer(value: object, minimum: int = 0) -> int:
    if type(value) is not int or not minimum <= value <= 2**53 - 1:
        raise _invalid()
    return value


def _identifier(value: object) -> str:
    if not isinstance(value, str) or not 0 < len(value) <= 256 or "\x00" in value or any(
        0xD800 <= ord(character) <= 0xDFFF for character in value
    ):
        raise _invalid()
    return value


def _units(value: object) -> bytes:
    if not isinstance(value, str):
        raise _invalid()
    # JavaScript offsets count UTF-16 code units. In particular, an SSE parser may
    # deliver the two halves of a surrogate pair on opposite sides of a callback.
    return value.encode("utf-16-le", "surrogatepass")


def _text(value: bytes | bytearray) -> str:
    return value.decode("utf-16-le", "surrogatepass")


def _metadata(frame: dict) -> dict:
    node = frame.get("node")
    if not isinstance(node, dict) or node.get("id") != frame["messageId"]:
        raise _invalid()
    role = node.get("role")
    if role not in ("user", "assistant", "system", "tool"):
        raise _invalid()
    result = {"id": _identifier(node["id"]), "role": role, "parent": None}
    for key in ("parent", "type", "toolCallId", "toolOwner"):
        if node.get(key) is not None:
            result[key] = _identifier(node[key])
    if node.get("model") is not None:
        try:
            result["model"] = archive_string(node["model"], 2048, empty=True)
        except ArchiveError as exc:
            raise _invalid() from exc
    if "timestamp" in node:
        result["timestamp"] = _integer(node["timestamp"])
    if node.get("toolCallIndex") is not None:
        result["toolCallIndex"] = _integer(node["toolCallIndex"])
    return result


def validate_start(frame: dict) -> None:
    if not isinstance(frame, dict) or frame.get("op") != "start" or _integer(frame.get("seq")) != 0:
        raise _invalid()
    _identifier(frame.get("messageId"))
    _integer(frame.get("generation"), 1)
    _metadata(frame)
    if not isinstance(frame.get("title", ""), str) or type(frame.get("current", True)) is not bool:
        raise _invalid()


class _Pulse:
    """A captured Event cannot miss a signal between computing a reply and awaiting it."""

    def __init__(self):
        self.event = asyncio.Event()

    def wake(self):
        previous, self.event = self.event, asyncio.Event()
        previous.set()


@dataclass(slots=True)
class _Body:
    content: bytearray = field(default_factory=bytearray)
    reasoning: bytearray = field(default_factory=bytearray)
    tools: str = ""
    tool_bytes: int = 0

    @property
    def size(self):
        return len(self.content) + len(self.reasoning) + self.tool_bytes


@dataclass(slots=True)
class _Node:
    meta: dict
    generation: int
    seen: float
    body: _Body = field(default_factory=_Body)
    staged: _Body | None = None
    seq: int = 0
    status: str = "streaming"
    sha: str | None = None
    serial: int = 0
    structural: int = 0
    version: int = 0
    tool_serial: int = 0
    reset_needed: bool = False
    timed_out: bool = False
    incomplete: bool = False
    slot: int = 0
    withdrawn_through: int = 0

    @property
    def size(self):
        return self.body.size + (self.staged.size if self.staged is not None else 0)

    def descriptor(self):
        text = self.body.content or self.body.reasoning
        preview = _text(text[:240])
        # A preview may end mid-pair at either a stream or a display boundary.
        # Retain the original code unit in the body so the next fragment can complete it.
        if preview and 0xD800 <= ord(preview[-1]) <= 0xDBFF:
            preview = preview[:-1]
        result = {**self.meta, "preview": preview, "labelTruncated": len(text) > 240,
                  "generation": self.generation, "status": self.status}
        if self.sha:
            result["sha256"] = self.sha
        return result


@dataclass(slots=True)
class _Session:
    source: str
    conv: str
    epoch: int
    title: str
    stamp: int
    seen: float
    nodes: dict[str, _Node] = field(default_factory=dict)
    current: str | None = None
    serial: int = 0
    structural: int = 0
    removed: int = 0
    next_final_scan: float = 0
    pulse: _Pulse = field(default_factory=_Pulse)

    @property
    def active(self):
        return any(n.status in ("streaming", "finishing") for n in self.nodes.values())


class LiveHub:
    """One instance per gateway event loop. All mutations run without an await point."""

    def __init__(self, *, max_sessions=MAX_LIVE_SESSIONS, max_nodes=2048, max_bytes=64 * 1024**2,
                 page_units=_BLOCK_UNITS, lease_seconds=30, retention_seconds=300, clock=time.monotonic,
                 run_id: str = ""):
        self.run = run_id or secrets.token_hex(16)
        self._key = secrets.token_bytes(32)
        self._sessions: dict[str, _Session] = {}
        self._max_sessions, self._max_nodes, self._max_bytes = max_sessions, max_nodes, max_bytes
        self._page = max(1, page_units)
        self._lease, self._retention, self._clock = lease_seconds, retention_seconds, clock
        self._used = self._count = self._serial = self._catalog = 0
        self._next_sweep = 0.0
        self._catalog_pulse = _Pulse()

    def matches(self, archive_id, source, conv, epoch):
        session = self._sessions.get(archive_id)
        return bool(session and (session.source, session.conv, session.epoch) == (source, conv, epoch))

    def epoch(self, archive_id):
        session = self._sessions.get(archive_id)
        return session.epoch if session else None

    def _wake(self, session, node=None, *, catalog=False, structural=True):
        self._serial += 1
        session.serial = self._serial
        if node:
            node.serial = self._serial
        if structural:
            session.structural = self._serial
            if node:
                node.structural = self._serial
        session.pulse.wake()
        if catalog:
            self._catalog = self._serial
            self._catalog_pulse.wake()

    def forget(self, archive_id):
        session = self._sessions.pop(archive_id, None)
        if session:
            self._used -= sum(node.size for node in session.nodes.values())
            self._count -= len(session.nodes)
            self._wake(session, catalog=True)

    def _sweep(self):
        now = self._clock()
        if now < self._next_sweep:
            return
        self._next_sweep = now + min(1, self._lease)
        for aid, session in list(self._sessions.items()):
            for mid, node in list(session.nodes.items()):
                age = now - node.seen
                if age >= self._retention:
                    self._used -= node.size
                    self._count -= 1
                    del session.nodes[mid]
                    if mid == session.current:
                        session.current = None
                    self._wake(session, catalog=True)
                    session.removed = session.serial
                elif age >= self._lease and node.status == "streaming":
                    node.status, node.timed_out = "interrupted", True
                    self._wake(session, node, catalog=True)
            if not session.nodes:
                self.forget(aid)

    def final_hashes(self, archive_id):
        session = self._sessions.get(archive_id)
        return {mid: n.sha for mid, n in session.nodes.items() if n.sha and n.status != "archived"} if session else {}

    def read_finals(self, archive_id, message_id, *, include_session):
        """An offline writer can leave finals behind; one reader reconciles the tree at most once a second."""
        session = self._sessions.get(archive_id)
        if not session:
            return []
        now = self._clock()
        if include_session and now >= session.next_final_scan:
            session.next_final_scan = now + 1
            return list(self.final_hashes(archive_id))
        node = session.nodes.get(message_id)
        return [message_id] if node and node.sha and node.status != "archived" else []

    def current_final(self, archive_id, message_id, generation):
        """A database result for an earlier writer must never be handed to its replacement."""
        session = self._sessions.get(archive_id)
        node = session.nodes.get(message_id) if session else None
        return node.sha if node and node.generation == generation else None

    def confirm(self, archive_id, hashes):
        session = self._sessions.get(archive_id)
        if session:
            for mid, digest in hashes.items():
                node = session.nodes.get(mid)
                if node and node.status != "archived" and node.sha is not None and node.sha == digest:
                    node.status = "archived"
                    node.seen = self._clock()
                    self._wake(session, node, catalog=True)

    def _ack(self, aid, node=None, *, reset=False, superseded=False):
        return {"archiveId": aid, "run": self.run, "seq": node.seq if node else 0,
                "resetRequired": reset or bool(node and node.reset_needed), "superseded": superseded,
                "archived": bool(node and node.status == "archived"),
                "contentLength": len(node.body.content) // 2 if node else 0,
                "reasoningLength": len(node.body.reasoning) // 2 if node else 0,
                "toolLength": node.body.tool_bytes // 2 if node else 0}

    def _mismatch(self, aid, session, node):
        if not node.reset_needed:
            node.reset_needed, node.status = True, "gap"
            self._wake(session, node, catalog=True)
        return self._ack(aid, node, reset=True)

    def publish(self, archive_id: str, source: str, conv: str, epoch: int, frame: dict):
        self._sweep()
        if not isinstance(frame, dict):
            raise _invalid()
        mid, gen = _identifier(frame.get("messageId")), _integer(frame.get("generation"), 1)
        op, seq = frame.get("op"), _integer(frame.get("seq"))
        if op not in ("start", "patch", "reset", "ping", "finish", "interrupt", "remove", "gap"):
            raise _invalid()
        if frame.get("archiveId", archive_id) != archive_id:
            raise ArchiveError(410, "archive_deleted")
        if frame.get("run", self.run) != self.run:
            return self._ack(archive_id, reset=True)
        now = self._clock()
        session = self._sessions.get(archive_id)
        if session and not self.matches(archive_id, source, conv, epoch):
            raise ArchiveError(410, "archive_deleted")
        node = session.nodes.get(mid) if session else None
        if node and (gen < node.generation or gen <= node.withdrawn_through):
            return self._ack(archive_id, node, superseded=True)
        if node and gen == node.generation and node.status == "removed":
            return self._ack(archive_id, node, superseded=True)
        allocate = op == "start" or (op == "remove" and seq == 0)
        if allocate and ((not node and self._count >= self._max_nodes)
                         or (not session and len(self._sessions) >= self._max_sessions)):
            raise ArchiveError(429, "live_capacity")
        if not node and op == "remove" and seq == 0:
            # A native edit may delete an originally archived node this gateway run
            # has never streamed. The bridge verifies its existing archive identity.
            if not session:
                session = _Session(source, conv, epoch, "", 0, now)
                self._sessions[archive_id] = session
            node = session.nodes[mid] = _Node({"id": mid}, gen, now, status="removed", slot=self._serial + 1)
            self._count += 1
            self._wake(session, node, catalog=True)
            session.removed = node.version = node.serial
            return self._ack(archive_id, node, superseded=True)
        if node and op == "remove" and (gen > node.generation and seq == 0 or
                                        gen == node.generation and seq == node.seq + 1 and not node.sha):
            if node.status == "archived":
                # Browser deletion withdraws a preview, not the historical record.
                # Fence the in-flight starts without publishing a node removal.
                node.withdrawn_through = gen
                return self._ack(archive_id, node, superseded=True)
            # Keep the generation fence after making a deleted node unselectable.
            self._used -= node.size
            node = session.nodes[mid] = _Node({"id": mid}, gen, now, seq=seq, status="removed", slot=node.slot)
            if session.current == mid:
                session.current = None
            self._wake(session, node, catalog=True)
            session.removed = node.version = node.serial
            return self._ack(archive_id, node, superseded=True)
        if op == "start":
            validate_start(frame)
            if node and gen == node.generation:
                return self._ack(archive_id, node)
            meta = _metadata(frame)
            stamp = meta.get("timestamp", int(time.time() * 1000))
            if not session:
                session = _Session(source, conv, epoch, "", stamp, now)
                self._sessions[archive_id] = session
            if frame.get("title"):
                session.title = frame["title"][:512]
            session.stamp = max(session.stamp, stamp)
            session.seen = now
            self._used -= node.size if node else 0
            self._count += int(node is None)
            node = session.nodes[mid] = _Node(meta, gen, now, slot=node.slot if node else self._serial + 1)
            if frame.get("current", True):
                session.current = mid
            self._wake(session, node, catalog=True)
            node.version = node.serial
            return self._ack(archive_id, node)
        if not node or node.generation != gen:
            return self._ack(archive_id, reset=True)
        session.seen = node.seen = now
        if op == "ping":
            if node.timed_out:
                node.timed_out, node.status = False, "streaming"
                self._wake(session, node, catalog=True)
            return self._ack(archive_id, node)
        if seq <= node.seq:
            return self._ack(archive_id, node)
        if node.sha:
            # Once the native writer identified this generation's final record,
            # only a higher generation can publish another body or final hash.
            return self._ack(archive_id, node, superseded=True)
        if seq != node.seq + 1:
            return self._mismatch(archive_id, session, node)
        if op == "remove":
            return self._ack(archive_id, node, superseded=True)
        if op == "reset":
            return self._write(archive_id, session, node, frame, resetting=True)
        if op == "gap":
            if node.staged is not None:
                self._used -= node.staged.size
                node.staged = None
            node.reset_needed, node.incomplete, node.status = False, True, "gap"
        elif node.reset_needed:
            return self._ack(archive_id, node)
        elif op == "patch":
            return self._write(archive_id, session, node, frame, resetting=False)
        elif op == "finish":
            digest = frame.get("sha256")
            if not isinstance(digest, str) or not _SHA.fullmatch(digest):
                raise _invalid()
            node.sha, node.status = digest, "gap" if node.incomplete else "finishing"
        else:
            node.status = "interrupted"
        node.seq, node.timed_out = seq, False
        self._wake(session, node, catalog=True)
        return self._ack(archive_id, node)

    def _write(self, aid, session, node, frame, *, resetting):
        first, last = frame.get("resetStart", False), frame.get("resetEnd", False)
        if type(first) is not bool or type(last) is not bool or (first or last) and not resetting:
            raise _invalid()
        payload = _Body() if first else node.staged if resetting else node.body
        if payload is None:
            return self._mismatch(aid, session, node)
        delta = _units(frame.get("content", ""))
        reasoning = _units(frame.get("reasoningContent", ""))
        if len(delta) + len(reasoning) > 2 * _BLOCK_UNITS:
            raise ArchiveError(413, "live_frame_too_large")
        for fieldname, offsetname, buf in (("content", "contentOffset", payload.content),
                                           ("reasoningContent", "reasoningOffset", payload.reasoning)):
            if fieldname in frame and _integer(frame.get(offsetname)) * 2 != len(buf):
                return self._mismatch(aid, session, node)
        tools = frame.get("toolCalls", payload.tools)
        tool_bytes = len(_units(tools)) if "toolCalls" in frame else payload.tool_bytes
        if tool_bytes > 2 * _TOOL_UNITS:
            raise ArchiveError(413, "live_frame_too_large")
        difference = len(delta) + len(reasoning) + tool_bytes - payload.tool_bytes
        if first and node.staged is not None:
            difference -= node.staged.size
        if self._used + difference > self._max_bytes:
            if node.status != "gap":
                node.status = "gap"
                self._wake(session, node, catalog=True)
            raise ArchiveError(429, "live_capacity")
        self._used += difference
        preview = bytes((node.body.content or node.body.reasoning)[:242])
        payload.content.extend(delta)
        payload.reasoning.extend(reasoning)
        payload.tools, payload.tool_bytes = tools, tool_bytes
        node.seq = frame["seq"]
        if resetting:
            node.staged = payload
            if not last:
                return {**self._ack(aid, node), "resetRequired": False}
            if not (payload.content.startswith(node.body.content) and payload.reasoning.startswith(node.body.reasoning)):
                # A replay may be behind the previous writer in the same generation.
                # Retain the known text; a real edit or Continue claims a new generation.
                self._used -= payload.size
                node.staged = None
                return self._mismatch(aid, session, node)
            self._used -= node.body.size
            node.body, node.staged, node.reset_needed, node.incomplete = payload, None, False, False
        old_status = node.status
        node.timed_out = False
        node.status = "gap" if node.incomplete else "streaming"
        different_preview = preview != (node.body.content or node.body.reasoning)[:242]
        self._wake(session, node, catalog=node.status != old_status,
                   structural=resetting or different_preview or node.status != old_status)
        if resetting:
            node.version = node.serial
        if resetting or "toolCalls" in frame:
            node.tool_serial = node.serial
        return self._ack(aid, node)

    def _encode(self, scope, values):
        packed = _CURSOR.pack(*values)
        mac = hmac.digest(self._key, scope + packed, "sha256")[:12]
        return base64.urlsafe_b64encode(packed + mac).decode().rstrip("=")

    def _decode(self, scope, cursor):
        if not isinstance(cursor, str) or len(cursor) > 160:
            return None
        try:
            raw = base64.b64decode(cursor + "===", altchars=b"-_", validate=False)
        except (ValueError, binascii.Error):
            return None
        if len(raw) != _CURSOR.size + 12:
            return None
        data, signature = raw[:-12], raw[-12:]
        if not hmac.compare_digest(signature, hmac.digest(self._key, scope + data, "sha256")[:12]):
            return None
        return _CURSOR.unpack(data)

    async def read(self, archive_id: str | None, message_id: str | None = None, cursor: str | None = None,
                   *, wait: float = 10, body_only: bool = False):
        # Length-prefix the tuple: even opaque message IDs containing punctuation
        # cannot move a cursor from one archive or selected message to another.
        aid = archive_id.encode("utf-8") if archive_id is not None else b""
        mid = _identifier(message_id).encode("utf-8") if message_id is not None else b""
        scope = struct.pack(">I?", len(aid), body_only) + aid + mid
        previous = self._decode(scope, cursor)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0, min(20, wait))
        while True:
            self._sweep()
            session = self._sessions.get(archive_id)
            node = session.nodes.get(message_id) if session else None
            if node and node.status == "removed":
                node = None
            if archive_id is None:
                known = self._catalog
            elif body_only:
                known = node.serial if node else 0
            else:
                known = max(session.structural, node.serial if node else 0) if session else 0
            event = session.pulse.event if session else self._catalog_pulse.event
            left = deadline - loop.time()
            if (not previous or previous[0] != known or previous[2:4] != previous[4:6] or previous[7]
                    or left <= 0):
                break
            try:
                # Lease expiry is a real change even when a crashed producer never pings.
                await asyncio.wait_for(event.wait(), min(left, max(.05, self._lease)))
            except TimeoutError:
                pass
        if archive_id is None:
            catalog = [{"id": key, "title": s.title, "updatedAt": s.stamp, "epoch": s.epoch, "active": s.active}
                       for key, s in self._sessions.items() if any(n.status != "removed" for n in s.nodes.values())]
            catalog.sort(key=lambda row: (row["updatedAt"], row["id"]), reverse=True)
            return {"sessions": catalog, "cursor": self._encode(scope, (known, 0, 0, 0, 0, 0, 0, 0, 0))}
        version = node.version if node else 0
        reset = (not previous or previous[1] != version or known < previous[0]
                 or bool(not body_only and session and previous[0] < session.removed and not previous[7]))
        serial, cpos, rpos, cend, rend, tool = known, 0, 0, 0, 0, 0
        pending = not reset and (previous[2:4] != previous[4:6] or bool(previous[7]))
        after = since = 0
        if not reset:
            previous_serial, _, cpos, rpos, cend, rend, tool, after, since = previous
            if pending:
                serial = previous_serial
            else:
                since = previous_serial
        # A paged reader first finishes its previously advertised extent. Newly
        # appended text and structural changes are observed by its very next poll.
        nodes, removed, next_slot = [], [], 0
        if not body_only and session and (reset or after or not pending and session.structural > since):
            nodes, removed, next_slot = self._structure_page(session, since, after, serial)
        body = None
        if node:
            if not pending:
                cend, rend = len(node.body.content) // 2, len(node.body.reasoning) // 2
            if not (0 <= cpos <= cend <= len(node.body.content)//2 and
                    0 <= rpos <= rend <= len(node.body.reasoning)//2):
                raise RuntimeError("A live body changed without a new generation or reset")
            chunk_end = min(cend, cpos + self._page)
            reasoning_end = min(rend, rpos + self._page - (chunk_end - cpos))
            body = {"id": message_id, "generation": node.generation, "status": node.status,
                    "contentOffset": cpos, "content": _text(node.body.content[2*cpos:2*chunk_end]),
                    "reasoningOffset": rpos, "reasoningContent": _text(node.body.reasoning[2*rpos:2*reasoning_end])}
            if not pending and (reset or tool != node.tool_serial):
                body["toolCalls"] = node.body.tools
                tool = node.tool_serial
            if node.sha:
                body["sha256"] = node.sha
            cpos, rpos = chunk_end, reasoning_end
        next_values = (serial, version, cpos, rpos, cend, rend, tool, next_slot, since)
        return {"cursor": self._encode(scope, next_values), "reset": bool(reset), "nodes": nodes, "removed": removed,
                "currNode": session.current if session and not body_only else None, "body": body, "structureMore": bool(next_slot),
                "more": bool(next_slot) or (cpos, rpos) != (cend, rend)}

    @staticmethod
    def _structure_page(session, since, after, through):
        """Bound the actual ASCII JSON bytes, including a 12-byte escaped astral character."""
        nodes, removed = [], []
        size = 0
        last = 0
        for mid, node in session.nodes.items():
            # Slots stay in insertion order across resets, removes and new generations.
            # New arrivals after 'through' will be picked up by the next regular poll.
            if not after < node.slot <= through or node.structural <= since:
                continue
            value = mid if node.status == "removed" else node.descriptor()
            encoded_size = len(json.dumps(value, ensure_ascii=True, separators=(",", ":"))) + 1
            if last and size + encoded_size > _STRUCTURE_BYTES:
                return nodes, removed, last
            (removed if node.status == "removed" else nodes).append(value)
            size += encoded_size
            last = node.slot
        return nodes, removed, 0
