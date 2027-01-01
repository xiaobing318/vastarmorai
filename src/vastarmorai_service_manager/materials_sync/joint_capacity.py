"""Account for two independent slot pools that can share host and GPU resources.

Sampler threads publish immutable observations. All decisions under the ledger
lock operate on those observations only, never on a live worker or repository.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import TYPE_CHECKING

from .slot_policy import background_limit

if TYPE_CHECKING:
    from .vision_resources import Profile, Sample


_PEER = {"vision": "embedding", "embedding": "vision"}
_MIB = 1024 ** 2
_FRESH = 1_000_000_000
_TURN = 1_500_000_000  # More than two ordinary retries, expires if the waiter leaves.


@dataclass(frozen=True, slots=True)
class _Observation:
    identity: tuple
    pci: tuple[str, ...]
    reserve: tuple[int, ...]
    sample: Sample


@dataclass(slots=True, eq=False)
class _Grant:
    role: str
    width: int
    base: _Observation | None
    tier: dict | None
    mixed: bool = False
    revoked: bool = False
    pool_accounted: float = 0.0


def _free(observations: dict[str, _Observation]) -> dict[str, float]:
    free = {}
    for obs in observations.values():
        for key, value in (("cpu", obs.sample.cpu_free), ("ram", obs.sample.ram_free),
                           *zip(obs.pci, obs.sample.vram_free, strict=True)):
            free[key] = min(free.get(key, value), value)
    return free


def _fits(start, current, grants) -> bool:
    """Keep both the initial budget and a live lower bound after outstanding costs.

    A rise in system usage is not evidence that *our* grant was charged.
    Keep the full CPU commitment on the host. Inside a disjoint CPU partition
    remove only the part already attributed to this grant's background work.
    """
    if len(start) != 2 or len(current) != 2:
        return False
    initial, available = _free(start), _free(current)
    floor = {"cpu": 1, "ram": 2048 * _MIB}
    foreground = {}
    for role, grant in grants.items():
        obs, base, tier = current[role], grant.base, grant.tier
        if not base or not tier or obs.identity != base.identity or obs.identity != start[role].identity:
            return False
        pool_cost = tier.get("poolCpu", tier["cpu"])
        if (not start[role].sample.pool_room(pool_cost)
                or not obs.sample.pool_room(pool_cost, accounted=grant.pool_accounted)):
            return False
        before, after = base.sample.worker, obs.sample.worker
        if not before or not after:
            return False
        extra = {"ram": tier["ram"], "cpu": tier["cpu"]}
        reflected = {"ram": max(0, after.rss - before.rss)}
        for card, cost, margin, reserve, old, new in zip(
                obs.pci, tier["vram"], tier["foreground"], obs.reserve,
                before.vram, after.vram, strict=True):
            extra[card] = cost
            reflected[card] = max(0, new - old)
            foreground[card] = foreground.get(card, 0) + max(margin, 256 * _MIB)
            floor[card] = max(floor.get(card, 0), reserve, 256 * _MIB + foreground[card])
        for key, cost in extra.items():
            initial[key] -= cost
            available[key] -= max(0, cost - reflected.get(key, 0))
    return all(min(initial[key], available[key]) >= margin for key, margin in floor.items())


class JointCapacity:
    def __init__(self):
        self._lock = threading.Lock()
        self._samples: dict[str, _Observation] = {}
        self._identity = {}
        self._maximum = dict.fromkeys(_PEER, 1)
        self._start: dict[str, _Observation] = {}
        self._active: dict[str, _Grant] = {}
        self._uncertain: dict[str, int] = {}
        self._solo_until = 0
        self._revision = dict.fromkeys(_PEER, None)
        self._waiting = dict.fromkeys(_PEER, 0)
        self._last = None
        self._reason = ""
        self._reset()

    def _reset(self):
        self._width = dict.fromkeys(_PEER, 1)
        self._success = set()
        self._next = "vision"
        self._stable = 0
        self._stamp = 0

    def _fresh(self, now):
        return len(self._samples) == 2 and all(
            0 <= now - obs.sample.sampled_ns < _FRESH and obs.sample.worker for obs in self._samples.values())

    def _invalidate(self, role):
        self._samples.pop(role, None)
        self._reset()
        # Do not return a possibly occupied slot on an identity change.
        for grant in self._active.values():
            if grant.role == role or grant.mixed:
                grant.revoked = True

    def clear(self, role):
        with self._lock:
            self._invalidate(role)
            self._waiting = dict.fromkeys(_PEER, 0)
            self._solo_until = 0

    def quarantine(self, role: str):
        """A transport failure can outlive its owner. Keep both pools sealed."""
        with self._lock:
            if role in self._active:
                self._uncertain[role] = self._active[role].width
            else:
                self._uncertain.setdefault(role, 1)
            self._waiting = dict.fromkeys(_PEER, 0)
            self._reset()

    def retired(self, role: str):
        """Only the lifecycle owner can certify that the old process exited."""
        with self._lock:
            self._uncertain.pop(role, None)

    def blocked(self):
        with self._lock:
            return bool(self._uncertain)

    def withdraw(self, role):
        """Drop a cancelled wait, as distinct from yielding a batch to retry."""
        with self._lock:
            self._waiting[role] = 0

    def foreground(self, role: str):
        with self._lock:
            if grant := self._active.get(role):
                grant.pool_accounted = 0.0

    def pin(self, role: str, revision: str | None):
        with self._lock:
            if self._revision[role] != revision and role in self._active:
                self._active[role].revoked = True
            self._revision[role] = revision

    def refresh(self, role: str, profile: Profile, worker, sample: Sample | None, *, pool_accounted=0.0):
        pci = tuple(getattr(profile, "pci", ()))
        reserve = tuple(getattr(profile, "reserve", ())) or (0,) * len(pci)
        identity = (worker, pci, getattr(profile, "card_fingerprint", ""), getattr(profile, "vram_total", ()))
        with self._lock:
            old = self._samples.get(role)
            if self._identity.get(role, identity) != identity:
                self._invalidate(role)
                old = None
            self._identity[role] = identity
            self._maximum[role] = background_limit(getattr(profile, "parallel", 1), 0)
            if (not sample or not worker or not getattr(sample, "worker", None) or len(set(pci)) != len(pci)
                    or any(len(row) != len(pci) for row in (reserve, sample.vram_free, sample.worker.vram))):
                self._stable = 0
                self._samples.pop(role, None)
                return
            if old and old.sample.sampled_ns >= sample.sampled_ns:
                return
            if grant := self._active.get(role):
                grant.pool_accounted = min(pool_accounted, sample.worker_cores) if old else 0.0
            self._samples[role] = _Observation(identity, pci, reserve, sample)
            if not self._fresh(time.monotonic_ns()):
                self._stable = 0
                return
            stamp = min(obs.sample.sampled_ns for obs in self._samples.values())
            if stamp - self._stamp < 200_000_000:
                return
            if stamp - self._stamp >= _FRESH:
                self._stable = 0
            self._stamp = stamp
            if len(self._active) == 2 and not _fits(self._start, self._samples, self._active):
                self._stable = 0
                return
            self._stable = min(3, self._stable + 1)
            self._grow()

    def _grow(self):
        if len(self._success) == 2 and self._stable == 3:
            for role in (self._next, _PEER[self._next]):
                if self._width[role] < self._maximum[role]:
                    self._width[role] += 1
                    self._next = _PEER[role]
                    break
            self._success.clear()
            self._stable = 0

    def _limit(self, role, now):
        peer = _PEER[role]
        if self._uncertain:
            return 0
        if role in self._active:
            return self._active[role].width if self._active[role].mixed else None
        if now < self._solo_until:
            # The next exclusive turn may use its own full measured width.
            # Retry a small joint admission only after the cool-down.
            return 0 if peer in self._active and self._waiting[role] > now else None
        if peer in self._active or self._waiting[peer] > now or self._revision[peer]:
            return self._width[role]
        return None

    def limit(self, role):
        with self._lock:
            return self._limit(role, time.monotonic_ns())

    def reserve(self, role: str, count: int, tier: dict | None) -> _Grant | None:
        with self._lock:
            if self._uncertain or role in self._active or count < 1:
                return None
            now = time.monotonic_ns()
            peer = _PEER[role]
            grant = _Grant(role, count, self._samples.get(role), tier)
            if peer in self._active:
                other = self._active[peer]
                if not self._revision[role] or self._revision[role] != self._revision[peer]:
                    self._reason = "revision"
                elif now < self._solo_until:
                    self._reason = "resource"
                elif (other.revoked or not self._fresh(now) or not tier or not other.tier
                      or self._stable < 3 and not other.mixed and not self._success and max(self._width.values()) == 1):
                    self._reason = "sampling"
                elif (count > self._width[role] or other.width > self._width[peer]
                      or not _fits(self._start, self._samples, {role: grant, peer: other})):
                    self._reason = "resource"
                    if count <= self._width[role] and other.width <= self._width[peer]:
                        self._reset()
                        self._solo_until = now + 2 * _TURN
                else:
                    self._reason = ""
                    grant.mixed = other.mixed = True
                if not grant.mixed:
                    self._waiting[role] = now + _TURN
                    return None
            else:
                if self._last == role and self._waiting[peer] > now:
                    return None
                self._start = dict(self._samples) if self._fresh(now) else {}
                self._reason = ""
            self._waiting[role] = 0
            self._active[role] = grant
            return grant

    def valid(self, grant: _Grant) -> bool:
        with self._lock:
            if self._uncertain or grant.revoked or self._active.get(grant.role) is not grant:
                return False
            return (len(self._active) < 2 or self._fresh(time.monotonic_ns())
                    and _fits(self._start, self._samples, self._active))

    def release(self, grant: _Grant, success: bool | None) -> bool:
        """None means admission was withdrawn before send, with no failed inference."""
        with self._lock:
            if self._active.get(grant.role) is not grant:
                return True
            del self._active[grant.role]
            self._last = grant.role
            if grant.mixed and success and not grant.revoked:
                if grant.role not in self._success:
                    self._success.add(grant.role)
                    if len(self._success) == 2:
                        # Idle observations made before completion cannot qualify a wider pair.
                        self._stable = 0
                        self._stamp = time.monotonic_ns()
            elif grant.mixed and success is None and not grant.revoked:
                # A partial wave neither qualifies a wider pair nor invalidates
                # either model's previously proven capacity.
                self._success.discard(grant.role)
                self._stable = 0
                self._stamp = time.monotonic_ns()
            elif grant.mixed:
                self._reset()
            return grant.mixed or grant.revoked

    def snapshot(self) -> dict:
        with self._lock:
            if self._uncertain:
                return dict(mode="blocked", reason="unreleased",
                            **{key: self._active[key].width if key in self._active else self._uncertain.get(key, 0)
                               for key in _PEER})
            rotating = any(t > time.monotonic_ns() for t in self._waiting.values())
            mode = "shared" if len(self._active) == 2 else "rotation" if rotating else "solo"
            return dict(mode=mode, reason=self._reason if rotating else "",
                        **{key: self._active[key].width if key in self._active else 0 for key in _PEER})
