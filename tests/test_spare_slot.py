"""A spare assignment must not serve as release of any occupied slot."""
import asyncio
from hashlib import sha256
import logging
from types import SimpleNamespace as NS

import httpx
import pytest

from tests.fixtures.gateway import MCP_URLS, _root_config
from vastarmorai_service_manager import gateway, session_live_ipc as ipc
from vastarmorai_service_manager.materials_sync import activity, vision_model as model, vision_wave as wave

_HEADER = "X-Vastarmor-Idle-Slot-Model"


async def test_offer_requires_the_existing_private_protocol_and_cannot_issue_a_wave(tmp_path):
    raw = {**_root_config(), "usageDb": str(tmp_path / "usage.sqlite3")}
    app = gateway.create_gateway_app(raw, "http://127.0.0.1:8201", MCP_URLS, live_key="only-local")
    calls = []
    app.state.proxy.handoff = NS(offer=lambda *a: calls.append(a), observe=lambda *a: pytest.fail("renewed"))
    digest = sha256("模型".encode()).hexdigest()
    headers = {ipc.LIVE_KEY_HEADER: "only-local", ipc.WAVE_HEADER: "29", _HEADER: digest}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://localhost") as client:
        for extra in ({"Origin": "null"}, {ipc.LIVE_KEY_HEADER: "invalid"}, {"Forwarded": "yes"}):
            assert (await client.post(ipc.ACTIVITY_PATH, headers=headers | extra)).status_code == 403
        for extra in ({_HEADER: " "}, {_HEADER: ""}, {_HEADER: "Z" * 64}, {_HEADER: digest[:-1]},
                      {ipc.WAVE_HEADER: "-29"}, {ipc.WAVE_HEADER: "0"}):
            assert (await client.post(ipc.ACTIVITY_PATH, headers=headers | extra)).status_code == 400
        assert (await client.post(ipc.ACTIVITY_PATH, headers=[*headers.items(), (_HEADER, digest)])).status_code == 400
        assert (await client.post(ipc.ACTIVITY_PATH, headers=headers, content=b"x")).status_code == 400
        assert not calls
        assert (await client.post(ipc.ACTIVITY_PATH, headers=headers)).status_code == 200
        assert calls == [(29, digest)]


async def test_bound_peer_only_sends_digest_over_the_verified_gateway(monkeypatch):
    calls = []

    async def capture(client, url, verify, *, headers, method):
        calls.append((url.path, method, headers))
        return {}

    monkeypatch.setattr(ipc, "read_health", capture)
    record = dict(pid=99, createTime=0, executablePath="fixture")
    peer = ipc.LivePeer("127.0.0.1", 8234, record, "run-secret")
    mcp = ipc.LivePeer("127.0.0.1", 8235, record, "")
    try:
        probe = activity.ActivityProbe(None)
        probe._sampled_targets = (1, 2)
        probe._peers = {1: peer, 2: mcp}
        probe.business_observed, probe.wave = True, 21
        digest = sha256("模型".encode()).hexdigest()
        await probe.offer_wave(20, "模型")
        await probe.offer_wave(21, "模型")
        assert calls == [(ipc.ACTIVITY_PATH, "POST",
                          {ipc.LIVE_KEY_HEADER: "run-secret", ipc.WAVE_HEADER: "21", _HEADER: digest})]
        assert probe.wave == 21
        for endpoint, number in ((peer, 0), (peer, -1), (mcp, 1)):
            with pytest.raises(ValueError):
                await endpoint.business_activity(wave=number, spare=digest)
        await probe.release_wave(21)
        assert probe.wave == 0 and len(calls) == 2 and calls[1][2] == {
            ipc.LIVE_KEY_HEADER: "run-secret", ipc.WAVE_HEADER: "-21"}
    finally:
        await asyncio.gather(peer.close(), mcp.close())


@pytest.mark.parametrize("fault", ["none", "unknown", "fault", "short", "other", "owned-zero",
                                    "process", "invalidated", "policy", "wrong-model", "changed", "slow"])
async def test_only_offer_a_free_slot_on_two_verified_rounds_and_keep_draining(fault, monkeypatch):
    readings, events = [], []
    probe = activity.ActivityProbe(None)
    probe.business_observed = fault != "unknown"
    target = NS(name="A")
    params = {"model": "B" if fault == "wrong-model" else "A"}
    worker = (4, 5, 6.)
    vision = NS(target=target, scheduler=NS(log=logging.getLogger("spare")))
    sample = wave._Wave(vision, probe, NS(params=params), worker, "revision", [], lambda rows: True)
    sample.trigger = "policy" if fault == "policy" else "activity"
    sample.invalidated = fault == "invalidated"
    sample.slots = [2, 1, 0]
    sample.cancel_ns = 1
    slot = 0 if fault == "owned-zero" else 2
    lane = wave._Lane(0, slot, None, 9, None, observed=42, accepted_ns=1, submitted=True, signalled=True)
    sample.lanes[slot] = lane
    probe._sampled_targets = (1,)
    probe.wave = sample.wave

    async def signal(*, wave, spare=""):
        assert wave in (sample.wave, -sample.wave)
        events.append(("spare" if spare else "release", len(readings)))
        if spare:
            assert spare == sha256(b"A").hexdigest()
            if fault == "fault":
                raise httpx.ReadTimeout("gateway unavailable")

    async def resident(actual):
        assert actual is target
        if fault == "slow" and len(readings) == 2:
            await asyncio.sleep(.3)
            pytest.fail("The optional resident probe delayed the release proof")
        return None if fault == "process" else worker

    async def read(_):
        readings.append(1)
        busy = len(readings) <= (1 if fault == "short" else 4)
        rows = {k: dict(is_processing=False) for k in sample.slots}
        rows[slot] = dict(is_processing=busy, id_task=43 if fault == "changed" and len(readings) >= 2 else 42)
        if fault == "other":
            rows[1].update(is_processing=True, id_task=79)
        return rows

    probe._peers[1] = NS(business_activity=signal)
    monkeypatch.setattr(model, "slot_snapshot", read)
    monkeypatch.setattr(model, "observe_slots", lambda *a: None)
    monkeypatch.setattr(model, "alive", lambda current: current == worker)
    monkeypatch.setattr(model, "resident", resident)
    if fault in ("changed", "process"):
        with pytest.raises(wave._Unreleased):
            await sample.released([lane], 999.)
        assert not any(signal == "spare" for signal, _ in events)
        return
    await sample.released([lane], 999.)
    expected = [("spare", 2)] if fault in ("none", "fault") else []
    expected.append(("release", 3 if fault == "short" else 6))
    assert events == expected and sample.quiet == 2 and sample.residency == "confirmed"
