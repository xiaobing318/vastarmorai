"""Two real admission owners share a ledger, never a model slot or a result."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from vastarmorai_service_manager.materials_sync import joint_capacity as joint
from vastarmorai_service_manager.materials_sync.vision_resources import Sample, WorkerUsage


MIB = 1024**2


def cost(n=1, *, cards=1, cpu=None):
    return dict(cpu=cpu or n, ram=256 * MIB * n, vram=[128 * MIB * n] * cards, foreground=[256 * MIB] * cards)


@pytest.fixture
def pair(monkeypatch):
    ledger = joint.JointCapacity()
    now = 10**10
    monkeypatch.setattr(joint, "time", SimpleNamespace(monotonic_ns=lambda: now))

    def tick(*, vision=("a",), embedding=("a",), free=None, ram=8192, cpu=12,
             charged=0, worker=1, reserve=512, delay=250_000_000, pools=None, attributed=0, measured=0):
        nonlocal now
        now += delay
        for role, cards in (("vision", vision), ("embedding", embedding)):
            profile = SimpleNamespace(pci=cards, reserve=(reserve * MIB,) * len(cards), parallel=8)
            allocated = charged if role == "vision" else 0
            usage = WorkerUsage((allocated * MIB,) * len(cards), 1024 * MIB, 0)
            vram = tuple((free or {}).get(card, 4096) * MIB for card in cards)
            ledger.refresh(role, profile, (role, worker if role == "vision" else 2),
                           Sample(now, vram, ram * MIB, 16, cpu, usage, worker_cores=measured,
                                  pool_cores=7 if pools else 0, pool_free=(pools or {}).get(role, 0)),
                           pool_accounted=attributed)

    ledger.pin("vision", "revision")
    ledger.pin("embedding", "revision")
    return ledger, tick


def test_first_measured_pair_starts_at_one_then_grows_after_both_succeed(pair):
    ledger, tick = pair
    for _ in range(3):
        tick()
    assert ledger.limit("vision") == ledger.limit("embedding") == 1
    first = ledger.reserve("vision", 1, cost())
    assert not ledger.reserve("embedding", 2, cost(2))
    second = ledger.reserve("embedding", 1, cost())
    assert ledger.snapshot() == dict(mode="shared", vision=1, embedding=1, reason="")
    assert ledger.valid(first) and ledger.valid(second)
    assert ledger.release(second, True)
    assert ledger.limit("embedding") == 1
    assert ledger.release(first, True)
    for _ in range(2):
        tick()
    assert ledger.limit("vision") == ledger.limit("embedding") == 1
    tick()
    assert ledger.limit("vision") == 2 and ledger.limit("embedding") == 1
    first = ledger.reserve("vision", 2, cost(2))
    second = ledger.reserve("embedding", 1, cost())
    assert ledger.release(second, True) and ledger.release(first, True)
    for _ in range(2):
        tick()
    assert ledger.limit("embedding") == 1
    tick()
    assert ledger.limit("embedding") == 2
    assert not ledger.valid(first)
    assert ledger.release(first, False)
    assert ledger.snapshot()["mode"] == "solo"


@pytest.mark.parametrize("busy", ["vision", "embedding"])
def test_disjoint_cpu_budgets_never_borrow_or_charge_the_peer_twice(pair, busy):
    ledger, tick = pair
    for _ in range(3):
        tick(pools={"vision": 4, "embedding": 3})
    main = ledger.reserve("vision", 1, cost(cpu=4))
    index = ledger.reserve("embedding", 1, cost(cpu=3))
    assert main and index and ledger.valid(index)
    tick(pools={"vision": 7, "embedding": 7, busy: 0})
    assert not ledger.valid(index)
    ledger.release(index, None)
    ledger.release(main, None)
    first = ledger.reserve("vision", 1, cost())
    tick(pools={"vision": 7, "embedding": 7})
    assert first and not ledger.reserve("embedding", 1, cost())


@pytest.mark.parametrize("measured,attributed,cpu,admit", [(3, 3, 12, True), (1, 3, 12, False),
                                                         (3, 0, 12, False), (3, 3, 6, False)])
def test_shared_cpu_credit_is_local_measured_and_expires_with_the_grant(pair, measured, attributed, cpu, admit):
    ledger, tick = pair
    for _ in range(3):
        tick(pools={"vision": 7, "embedding": 7})
    main = ledger.reserve("vision", 1, cost(cpu=5))
    tick(pools={"vision": 2, "embedding": 6}, measured=measured, attributed=attributed, cpu=cpu)
    other = ledger.reserve("embedding", 1, cost(cpu=2))
    assert bool(other) == admit
    if other:
        assert ledger.valid(main)
        ledger.release(main, True)
        assert not ledger.reserve("vision", 1, cost(cpu=5))


@pytest.mark.parametrize("shortage", ["cpu", "ram", "gpu", "reserve", "stale", "unmeasured", "revision"])
def test_unsafe_pair_rotates_without_discarding_the_first_owner(pair, shortage):
    ledger, tick = pair
    changes = dict(cpu=dict(cpu=2), ram=dict(ram=2500), gpu=dict(free={"a": 1023}),
                   reserve=dict(reserve=4000))
    for _ in range(3):
        tick(**changes.get(shortage, {}))
    if shortage == "revision":
        ledger.pin("embedding", "other")
    first = ledger.reserve("vision", 1, None if shortage == "unmeasured" else cost())
    if shortage == "stale":
        ledger.refresh("embedding", None, None, None)
    assert not ledger.reserve("embedding", 1, cost())
    assert ledger.valid(first)
    assert ledger.snapshot()["mode"] == "rotation"
    ledger.release(first, True)
    assert ledger.reserve("vision", 1, cost()) is None
    next_owner = ledger.reserve("embedding", 1, cost())
    assert ledger.valid(next_owner)
    assert not ledger.release(next_owner, True)
    assert ledger.reserve("vision", 1, cost())


def test_pinned_worker_keeps_full_host_commitment_and_checks_each_pool(pair):
    ledger, tick = pair
    for _ in range(3):
        tick(cpu=12, pools={"vision": 5, "embedding": 4})
    main = ledger.reserve("vision", 1, dict(cost(cpu=8), poolCpu=5))
    other = ledger.reserve("embedding", 1, cost(cpu=3))
    assert main and other and ledger.valid(main)
    tick(cpu=11, pools={"vision": 5, "embedding": 4})
    assert not ledger.valid(main)
    tick(cpu=12, pools={"vision": 4, "embedding": 4})
    assert not ledger.valid(other)


def test_reversed_devices_are_merged_by_pci_and_partial_allocation_is_not_charged_twice(pair):
    ledger, tick = pair
    cards = dict(vision=("a", "b"), embedding=("b", "a"))
    for _ in range(3):
        tick(**cards, free={"a": 1024})
    vision = ledger.reserve("vision", 1, cost(cards=2))
    tick(**cards, free={"a": 960}, charged=64)
    other = ledger.reserve("embedding", 1, cost(cards=2))
    assert other and ledger.valid(vision)
    tick(**cards, free={"a": 959}, charged=64)
    assert not ledger.valid(other)  # One MiB of unaccounted pressure.
    ledger.release(vision, True)
    ledger.release(other, True)


def test_host_only_embedding_uses_no_gpu_and_cannot_escape_a_generation_fence(pair):
    ledger, tick = pair
    for _ in range(3):
        tick(embedding=(), free={"a": 640})
    first = ledger.reserve("embedding", 1, cost(cards=0))
    second = ledger.reserve("vision", 1, cost())
    assert ledger.valid(first) and ledger.valid(second)
    tick(embedding=(), worker=3)
    assert first.revoked and second.revoked
    assert not ledger.valid(first) and not ledger.valid(second)
    assert ledger.reserve("vision", 1, cost()) is None
    assert ledger.release(first, True) and ledger.release(second, True)
    assert ledger.limit("vision") == 1


def test_concurrent_claims_cannot_duplicate_a_role_or_overcommit(pair):
    ledger, tick = pair
    for _ in range(3):
        tick(cpu=2)
    barrier = Barrier(8)

    def reserve(role):
        barrier.wait(timeout=5)
        return ledger.reserve(role, 1, cost())

    with ThreadPoolExecutor(max_workers=8) as pool:
        owner, = filter(None, pool.map(reserve, ["vision", "embedding"] * 4))
    assert ledger.valid(owner)
    ledger.release(owner, True)
    assert ledger.reserve(owner.role, 1, cost()) is None
    for _ in range(7):
        tick()
    assert ledger.reserve(owner.role, 1, cost())  # A vanished waiter has a bounded hold.


@pytest.mark.parametrize("owner", ["vision", "embedding"])
def test_unconfirmed_release_seals_both_pools_until_actual_retirement(pair, owner):
    ledger, tick = pair
    for _ in range(3):
        tick()
    grant = ledger.reserve(owner, 1, cost())
    peer = "vision" if owner == "embedding" else "embedding"
    other = ledger.reserve(peer, 1, cost())
    ledger.quarantine(owner)
    assert ledger.snapshot()["mode"] == "blocked" and ledger.snapshot()["reason"] == "unreleased"
    assert not ledger.valid(other)
    ledger.release(grant, False)
    ledger.release(other, True)
    ledger.clear(owner)
    assert ledger.blocked() and ledger.snapshot()[owner] == 1
    assert ledger.limit(peer) == 0 and ledger.reserve(peer, 1, cost()) is None
    ledger.retired(peer)
    assert ledger.blocked()
    ledger.retired(owner)
    assert not ledger.blocked()
    assert ledger.reserve(peer, 1, cost())


def test_rotation_uses_full_measured_solo_width_and_withdrawn_waiters_do_not_block(pair):
    ledger, tick = pair
    for _ in range(3):
        tick(cpu=8)
    first = ledger.reserve("vision", 1, cost(cpu=5))
    assert not ledger.reserve("embedding", 1, cost(cpu=3))
    ledger.release(first, True)
    assert ledger.limit("embedding") is None
    assert not ledger.reserve("vision", 6, cost(6))
    other = ledger.reserve("embedding", 6, cost(6))
    assert other and not ledger.reserve("vision", 1, cost())
    ledger.withdraw("vision")
    ledger.release(other, True)
    assert ledger.reserve("embedding", 6, cost(6))
