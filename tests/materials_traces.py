"""Follow the private supervisor stream for one synthetic intake batch."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time

from tests import materials_evidence as evidence
from vastarmorai_mcp_runtime.paths import checked_path
from vastarmorai_service_manager.materials_sync import reasoning_policy


@dataclass
class Policy:
    model: str
    library: str
    budgets: dict
    inputs: dict
    generations: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Call:
    purpose: str
    request: int
    start: int
    end: int
    position: str
    wire: str
    effort: str
    execution: str
    revision: str

    def proof(self):
        return self.purpose, self.position, self.wire, self.effort or "webui-max", self.execution


_KEY = re.compile(r"wave=(\d+) request=(\d+) slot=(\d+)")
_PHASES = ("validity", "understand", "confirm", "verify", "align")


def _file(path):
    info = checked_path(path).stat()
    assert path.is_file() and info.st_nlink == 1 and info.st_ino, "隔离日志来源不符"
    return (info.st_dev, info.st_ino), info.st_size


def _tail(stream, offset):
    # Protect against a truncated log growing past our offset or a recycled inode.
    stream.seek(max(0, offset - 256))
    return sha256(stream.read(min(offset, 256))).digest()


class Batch:
    """Read from immediately before commit. Keep only correlators and digest metadata.

    A moved cursor must survive in the rotation chain. Gaps invalidate this
    batch even if the surviving tail contains all the expected gold answers.
    """

    def __init__(self, directory: Path, policy: Policy, revision: str):
        self.directory = checked_path(directory)
        self.policy = policy
        self.initial = revision
        self.sent, self.done, self.discarded = {}, {}, set()
        self.broken = self.partial = False
        current = self.directory / "supervisor.log"
        try:
            self.cursor, self.offset = _file(current)
            with current.open("rb") as stream:
                self.tail = _tail(stream, self.offset)
        except FileNotFoundError:
            self.broken = True
        self.start = time.monotonic_ns()

    def _lines(self):
        # Only follow the current file and its numbered predecessors in this run.
        chain = []
        self.partial = False
        for index in range(6):
            path = self.directory / ("supervisor.log" + (f".{index}" if index else ""))
            identity, size = _file(path)
            chain.append((path, identity, size))
            if identity == self.cursor:
                break
        assert identity == self.cursor and size >= self.offset, "后台日志不连续"
        for path, identity, size in reversed(chain):
            with path.open("rb") as stream:
                info = os.fstat(stream.fileno())
                assert (info.st_dev, info.st_ino) == identity and info.st_nlink == 1
                if identity == self.cursor:
                    assert _tail(stream, self.offset) == self.tail, "后台日志已被替换"
                while stream.tell() < size:
                    line = stream.readline()
                    assert line, "后台日志已截断"
                    if not line.endswith(b"\n"):
                        assert path == chain[0][0]
                        stream.seek(-len(line), 1)
                        self.partial = True
                        break
                    if b"materials-vision" in line:
                        yield line.decode("utf-8")
                self.cursor, self.offset = identity, stream.tell()
                self.tail = _tail(stream, self.offset)

    def _record(self, line):
        if match := evidence._OUT.search(line):
            name, purpose, level, stamp, wave, request, slot, field = match.groups()
            if int(request) < self.start:
                return
            key = wave, request, slot
            assert key not in self.sent and self.start <= int(wave) <= int(request) <= int(stamp)
            meta = evidence._metadata(line[match.end():], purpose, self.policy.library)
            stage = meta["stage"]
            assert name == self.policy.model and level == self.policy.budgets[stage]
            assert field == ("omitted" if level == "webui-max" else "present")
            assert self.policy.generations.setdefault(stage, meta["generation"]) == meta["generation"]
            effort = level if field == "present" else ""
            if purpose != "ocr":
                expected = reasoning_policy.execution(self.policy.inputs, effort, purpose=purpose)
                assert meta["execution"] in expected.values()
            self.sent[key] = purpose, int(stamp), effort, meta
        elif match := evidence._DONE.search(line):
            stamp, purpose, wave, request, slot = match.groups()
            if int(request) < self.start:
                return
            key = wave, request, slot
            assert key not in self.done and key in self.sent
            kind, start, effort, meta = self.sent[key]
            assert purpose == kind and start <= int(stamp) <= time.monotonic_ns()
            self.done[key] = Call(kind, int(request), start, int(stamp), meta["position"], meta["input"], effort,
                                  meta["execution"], meta["revision"])
        elif "materials-vision-policy" in line and "resultDiscarded=1" in line:
            match = _KEY.search(line)
            assert match
            self.discarded.add(match.groups())
        else:
            assert "materials-vision outbound " not in line and "materials-vision complete " not in line

    def poll(self):
        if not self.broken:
            try:
                for line in self._lines():
                    self._record(line)
            except (AssertionError, OSError, ValueError, KeyError):
                self.broken = True
        counts = Counter(call.purpose for key, call in self.done.items() if key not in self.discarded)
        return dict(traceIncomplete=self.broken or self.partial, discardedCalls=len(self.discarded),
                    **{kind + "Calls": counts[kind] for kind in _PHASES})

    def digest(self):
        """Bind the phase totals to this exact dispatch window without emitting any log lines."""
        rows = [(key, row, self.done[key].end if key in self.done else None, key in self.discarded)
                for key, row in sorted(self.sent.items())]
        return sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()

    def completed(self):
        assert not self.broken and not self.partial, "实发日志不完整"
        positions = defaultdict(list)
        for key, call in self.done.items():
            if key not in self.discarded and call.purpose in _PHASES:
                positions[call.position].append(call)
        for calls in positions.values():
            calls.sort(key=lambda event: event.request)
            assert all(a.end <= b.request for a, b in zip(calls, calls[1:])), "同一位置的阶段交叠"
        return positions
