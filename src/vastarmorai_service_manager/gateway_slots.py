"""Atomic foreground and background grants on the gateway event loop."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
import re
import time

from starlette.requests import Request
from vastarmorai_mcp_runtime.activity import BusinessActivity

from .materials_sync.slot_policy import background_limit

_MAX_PENDING = 128


@dataclass(frozen=True, slots=True)
class _Pool:
    worker: tuple[int, int, float]
    model: str
    total: int


@dataclass(slots=True)
class _Pending:
    model: str | None
    worker: tuple | None
    total: int | None
    replay: bytes | None
    after: int
    sampled: int
    task: int | None = None
    idle: bool = False
    pool_idle: bool = False


def _replay(identity: str, proof) -> bytes | None:
    if identity and proof and proof.completion_id:
        return sha256((identity + "\0" + proof.completion_id).encode()).digest()
    return None


def _indices(values: list, total: int) -> set[int]:
    if (not isinstance(values, list) or any(type(i) is not int or not 0 <= i < total for i in values)
            or len(set(values)) != len(values)):
        raise ValueError("Invalid slot set")
    return set(values)


def _snapshot(lease: dict) -> tuple[_Pool, set[int]]:
    worker, model, total = lease["worker"], lease["model"], lease["total"]
    if (not isinstance(worker, list) or len(worker) != 3
            or not all(type(n) is int and n > 0 for n in worker[:2])
            or type(worker[2]) not in (float, int) or not math.isfinite(worker[2]) or worker[2] <= 0
            or not isinstance(model, str) or not re.fullmatch("[0-9a-f]{64}", model)
            or type(total) is not int or not 1 <= total <= 4096):
        raise ValueError("Invalid inference worker")
    return _Pool(tuple(worker), model, total), _indices(lease["free"], total)


class SlotCoordinator:
    """Only the private supervisor may attest free slots or return a wave.

    Requests own distinct keys even when the same conversation is replaced.
    No await may separate checking a free slot and recording its new owner.
    """

    def __init__(self):
        self._activity = BusinessActivity(role="main")
        self._pool: _Pool | None = None
        self._front: dict[int, int | None] = {}
        self._waiting: set[int] = set()
        self._next = 0
        self._pending: dict[int, _Pending] = {}
        self._excess = 0
        self._background: set[int] = set()
        self._authorized: set[int] = set()
        self._free: set[int] = set()
        self._stale = False
        self._invalidated_ns = 0
        self._native: set[int] = set()
        self._wave = self._last_wave = 0
        self._verified: dict[int, float] = {}
        self._blocked = False
        self._draining = False
        self._until = 0.

    @property
    def sharing(self) -> bool:
        self._expire()
        return self._pool is not None and not (
            self._stale or self._blocked or self._draining or self._pending or self._native)

    @property
    def wave(self) -> int:
        return self._wave

    @property
    def _occupied(self) -> set[int]:
        return {slot for slot in self._front.values() if slot is not None}

    def _expire(self):
        # On loss of contact, discard the free list as well as the grant.
        # A later grant requires a fresh supervisor snapshot of the whole pool.
        now = time.monotonic()
        if self._wave and now >= self._until:
            self._wave = 0
            self._background.clear()
            self._authorized.clear()
            self._invalidate()
            self._discard_unused_pool()
        for key, expires in tuple(self._verified.items()):
            if expires <= now:
                if key in self._front:
                    self._invalidate()
                    self._leave(key, confirmed=False)
                del self._verified[key]

    def _discard_unused_pool(self):
        if not self._wave and not self._occupied:
            self._pool = None
            self._free.clear()

    def _seal(self):
        # Automatic allocation and disconnected native producers can reuse
        # slots behind our back. Even their eventual completion cannot make
        # an earlier free list trustworthy again.
        self._draining = bool(self._wave)
        self._free.clear()

    def _invalidate(self):
        # Keep the watermark even after recovery. A second caller can still
        # be carrying a snapshot begun before the pool became untrustworthy.
        self._invalidated_ns = time.monotonic_ns()
        self._stale = True
        self._seal()

    def _may_assign(self) -> bool:
        return (not self._waiting and not self._blocked and not self._draining and not self._pending
                and not self._native and None not in self._front.values())

    def _enter(self, key: int) -> int:
        for pending in self._pending.values():
            pending.pool_idle = False
        self._front[key] = None
        self._waiting.add(key)
        return self._activity.demand(1)[0]

    def _leave(self, key: int, *, confirmed: bool = True) -> int:
        slot = self._front.pop(key)
        self._waiting.discard(key)
        self._native.discard(key)
        if slot is not None and confirmed and not (self._stale or self._draining or self._native):
            self._free.add(slot)
        self._discard_unused_pool()
        return self._activity.demand(-1)[0]

    def enter(self, request: Request):
        # A pending native producer can outlive the Python Request object.
        self._next -= 1
        request.state.mainTicket = self._next
        # A pass-through request can outlive the grant it asked to drain.
        # Retain the verified pool, independently of eligibility for pinning.
        request.state.mainPool = self._pool
        request.state.mainStartNs = self._enter(self._next)
        request.state.mainDemand = len(self._front) + self._excess

    def submitted(self, request: Request):
        # Native admission and generation may still be pending upstream.
        self._waiting.discard(request.state.mainTicket)
        if self._pool:
            request.state.mainPool = self._pool
        request.state.mainPinned = self._front[request.state.mainTicket] is not None
        request.state.mainSubmitted = True

    def leave(self, request: Request, *, confirmed: bool):
        key = getattr(request.state, "mainTicket", None)
        proof = getattr(request.state, "nativeStream", None)
        if key not in self._front:
            if (request.method == "GET" and proof and proof.done
                    and len(ids := request.query_params.getlist("conv_id")) == 1
                    and (replay := _replay(ids[0], proof))):
                for ticket, pending in self._pending.items():
                    if pending.replay == replay:
                        self._retire(ticket)
                        break
            return
        if key in self._pending:
            return
        identity = request.headers.get("x-conversation-id", "")
        accepted = getattr(request.state, "mainAccepted", None)
        if (not confirmed and accepted is not False and getattr(request.state, "mainSubmitted", False)
                and (identity or self._front[key] is not None or key in self._native)
                and not (proof and proof.done)):
            # Never unpin on a broken transport. Retain no request, credentials
            # or generated text. A replay needs the original completion ID.
            pool = request.state.mainPool
            now = time.monotonic_ns()
            # Without a grant, only a verified supervisor report can establish
            # the resident instance. A model string supplied by a client cannot.
            pending = _Pending(
                pool.model if pool else None, pool.worker if pool else None, pool.total if pool else None,
                _replay(identity, proof),
                now if accepted else now + 1_000_000_000, now)
            if self._excess or len(self._pending) >= _MAX_PENDING:
                # Ticket zero aggregates overflow. Preserve demand and the
                # latest admission deadline, never use one replay for a group.
                other = 0 if self._excess else next(reversed(self._pending))
                previous = self._pending.pop(other)
                pending.after = max(previous.after, pending.after)
                pending.replay = None
                if (pending.worker, pending.model, pending.total) != (previous.worker, previous.model, previous.total):
                    pending.worker = pending.model = pending.total = None
                for ticket in (key, other):
                    self._native.discard(ticket)
                    self._front.pop(ticket)
                self._excess += 1
                key = 0
                self._front[key] = None
            self._pending[key] = pending
            self._seal()
            self._discard_unused_pool()
            return
        request.state.mainEndNs = self._leave(key, confirmed=confirmed)

    def _retire(self, key: int) -> None:
        if key == 0:
            # Bound work per proof even after a prolonged upstream outage.
            for _ in range(min(self._excess, _MAX_PENDING)):
                self._activity.demand(-1)
                self._excess -= 1
            if self._excess:
                return
        del self._pending[key]
        self._leave(key, confirmed=False)

    def _reconcile(self, sample: dict) -> None:
        """Reclaim only after a verified generation change or two idle reads."""
        at, rows = sample["at"], sample["rows"]
        pool, _ = _snapshot(dict(worker=sample["worker"], model=sample["model"], total=sample["total"], free=[]))
        if (type(at) is not int or not 0 <= time.monotonic_ns() - at <= 2_000_000_000
                or not isinstance(rows, list) or len(rows) != pool.total
                or type(sample["deferred"]) is not bool
                or any(not isinstance(r, list) or len(r) != 2 or type(r[0]) is not int or type(r[1]) is not bool
                       or not (0 if r[1] else -1) <= r[0] < 2**53 for r in rows)
                or len({task for task, busy in rows if busy}) != sum(busy for _, busy in rows)):
            raise ValueError("Invalid native slot proof")
        for key, pending in self._pending.items():
            slot = self._front[key]
            if (pending.worker == pool.worker and (pending.total != pool.total or
                                                  slot is not None and not 0 <= slot < pool.total)):
                raise ValueError("Native pool width changed")
        all_idle = (not self._wave and len(self._front) == len(self._pending)
                    and not any(r[1] for r in rows)
                    and all(at >= pending.after for pending in self._pending.values()))
        for key, pending in tuple(self._pending.items()):
            if pending.model not in (None, pool.model) or at <= pending.sampled:
                continue
            if pending.worker and pending.worker != pool.worker:
                self._retire(key)
                continue
            pending.worker, pending.model, pending.total = pool.worker, pool.model, pool.total
            pending.sampled = at
            slot = self._front[key]
            if slot is not None and rows[slot][1] and pending.task is None:
                pending.task = rows[slot][0]
            # A reused slot retains its latest task ID even when idle.
            # Never combine one exact read with a single full-pool read.
            ready = at >= pending.after and not sample["deferred"]
            idle = ready and pending.task is not None and rows[slot] == [pending.task, False]
            pool_idle = ready and all_idle
            if (pending.idle and idle) or (pending.pool_idle and pool_idle):
                self._retire(key)
            else:
                pending.idle = idle
                pending.pool_idle = pool_idle

    def snapshot(self) -> dict:
        self._expire()
        data = self._activity.snapshot()
        return dict(mainDemand=data["mainDemand"], mainWaiting=len(self._waiting), mainEvents=data["mainEvents"],
                    mainDrain=self._blocked or self._draining or bool(self._pending or self._native),
                    mainPending=bool(self._pending), mainOverflow=bool(self._excess),
                    foregroundSlots=sorted(self._occupied),
                    leaseWave=self._wave, backgroundSlots=sorted(self._background, reverse=True))

    def observe(self, wave: int, until: float):
        self._expire()
        if self._wave and wave == -self._wave:
            if not (self._draining or self._pending or self._native):
                self._free.update(self._background)
            self._background.clear()
            self._authorized.clear()
            self._wave = 0
            self._draining = False
            self._discard_unused_pool()
        elif self._wave and wave == self._wave:
            self._until = until

    def _available(self, pool: _Pool, free: set[int], sampled_ns: int) -> set[int]:
        if type(sampled_ns) is not int or not self._invalidated_ns < sampled_ns <= time.monotonic_ns():
            return set()
        if self._blocked or self._draining or self._pending or self._native or self._pool and pool != self._pool:
            return set()
        owned = self._occupied | self._background
        # Refuse to infer ownership from a slot number or a previous task.
        if len(free | owned) != pool.total:
            return set()
        return free - owned

    def command(self, wave: int, lease: dict, until: float) -> dict:
        self._expire()
        if not isinstance(lease, dict) or wave < 0:
            raise ValueError("Invalid inference grant")
        if not wave:
            if lease.keys() == {"retired"}:
                self._reconcile(lease["retired"])
                return {}
            return {"verifySlot": self._verify(lease)}
        if lease.keys() == {"abandon"} and lease["abandon"] is True:
            if self._wave == wave:
                self._block()
            return {}
        if lease.keys() == {"invalidate"} and lease["invalidate"] is True:
            if self._wave == wave:
                self._invalidate()
                self.observe(-wave, until)
            return {}
        if lease.keys() == {"authorize"}:
            slot = lease["authorize"]
            if type(slot) is not int or slot < 0:
                raise ValueError("Invalid slot authorization")
            # A reservation is not permission to send. This decision shares
            # the foreground event loop and cannot be replayed within a wave.
            if (wave == self._wave and slot in self._background and slot not in self._authorized
                    and self._may_assign()
                    and len(self._authorized) < background_limit(self._pool.total, len(self._front))):
                self._authorized.add(slot)
                # Return the actual renewal boundary, including any time
                # spent on IPC. Later heartbeats cannot extend this ticket.
                return {"authorizedNs": time.monotonic_ns(), "leaseUntilNs": int(until * 1e9)}
            return {"authorizedNs": 0}
        if lease.keys() == {"release"}:
            if wave == self._wave:
                returned = _indices(lease["release"], self._pool.total)
                if not returned <= self._background:
                    raise ValueError("Invalid partial return")
                self._background.difference_update(returned)
                self._authorized.difference_update(returned)
                if not (self._draining or self._pending or self._native):
                    self._free.update(returned)
            return {}
        if lease.keys() != {"model", "worker", "total", "free", "width"}:
            raise ValueError("Invalid wave")
        pool, free = _snapshot(lease)
        width = lease["width"]
        if type(width) is not int or not 1 <= width <= pool.total:
            raise ValueError("Invalid wave width")
        if wave <= self._last_wave or self._wave:
            return {}
        self._last_wave = wave
        width = min(width, background_limit(pool.total, len(self._front)))
        # The supervisor starts this wave ID before reading the native pool.
        available = self._available(pool, free, wave)
        if width and available and self._may_assign():
            self._pool, self._wave, self._until = pool, wave, until
            self._background = set(sorted(available, reverse=True)[:width])
            self._free = available - self._background
            self._stale = False
        return {}

    def _block(self):
        # An owner failed its native release proof. This run may still pass
        # through foreground requests, but must never issue another pinned id.
        self._blocked = True
        self._free.clear()
        self._background.clear()
        self._authorized.clear()
        self._wave = 0
        self._draining = False
        self._discard_unused_pool()

    def _verify(self, lease: dict) -> int:
        from vastarmorai_mcp_materials.knowledge_verify import BUDGET

        key = lease.get("verify")
        if type(key) is not int or not key:
            raise ValueError("Invalid verification request")
        if key < 0:
            abandon = lease.keys() == {"verify", "abandon"} and lease["abandon"] is True
            invalidate = lease.keys() == {"verify", "invalidate"} and lease["invalidate"] is True
            if lease.keys() != {"verify"} and not (abandon or invalidate):
                raise ValueError("Invalid verification return")
            self._verified[-key] = time.monotonic() + BUDGET
            if -key in self._front:
                if abandon:
                    self._block()
                elif invalidate:
                    # The reader never submitted. Let the current wave
                    # finish, then require fresh pool evidence. Another
                    # reader returning its own slot cannot restore this list.
                    self._invalidate()
                self._leave(-key, confirmed=not (abandon or invalidate))
            return -1
        fields = {"verify", "model", "worker", "total", "free"}
        if lease.keys() not in (fields, fields | {"sampledNs"}):
            raise ValueError("Invalid verification grant")
        pool, free = _snapshot(lease)
        if key not in self._front:
            # Independent readers can arrive out of order. Reject replays
            # within their entire deadline, including a return racing a retry.
            if key in self._verified or not 0 <= time.monotonic_ns() - key <= BUDGET * 1e9:
                return -1
            self._enter(key)
            self._verified[key] = time.monotonic() + BUDGET
        if self._front[key] is not None:
            return self._front[key] if self._pool == pool else -1
        # The original ticket predates the first scan. Repeated scans for
        # that same waiter carry their own newer observation time.
        if available := self._available(pool, free, lease.get("sampledNs", key)):
            slot = min(available)
            self._pool, self._front[key] = pool, slot
            self._waiting.discard(key)
            self._free = available - {slot}
            self._stale = False
            return slot
        return -1

    def chat(self, request: Request, digest: str | None) -> int | None:
        """Use a verified free slot immediately or let llama-server queue the original request."""
        key = request.state.mainTicket
        request.state.mainNativeQueue = False
        if self.sharing and self._pool.model == digest and self._free:
            slot = min(self._free)
            self._free.remove(slot)
            self._front[key] = slot
            self._waiting.discard(key)
            return slot
        # Automatic assignment can reuse any completed lane, even between
        # two activity samples. Seal the whole wave until its owner returns it.
        self._native.add(key)
        self._seal()
        request.state.mainNativeQueue = self._draining
        return None
