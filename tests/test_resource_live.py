"""The live probe covers stream completion and history independently of its optional browser."""
import sys
from types import SimpleNamespace

import httpx
import pytest

from tests import resource_live


def test_resource_probe_waits_for_main_model_even_when_embedding_uses_its_name():
    common = {"name": "same", "status": "loaded"}
    report = {"stale": False, "requests": [], "samples": [{"models": [
        {**common, "role": "embedding"}, {**common, "role": "main"},
    ]}]}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, headers={"cache-control": "no-store"}, json=report))
    with httpx.Client(base_url="http://test.invalid", transport=transport) as client:
        _, _, model = resource_live._wait(client, "same", lambda *_: True, timeout=0)
    assert model["role"] == "main"


def test_api_only_observes_configured_window_without_a_browser(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    monkeypatch.setattr(resource_live.model_presets, "expected", lambda *a: {"ctx-size": "8192", "parallel": "1"})
    monkeypatch.setattr(resource_live, "_request", lambda *a: {"streamMs": 300})
    args = SimpleNamespace(model="demo", models_root=tmp_path / "models", llama_install=tmp_path / "llama",
                           api_only=True, history=True, gpus=None)
    events = {}
    run = SimpleNamespace(event=lambda step, **stats: events.update({step: stats}))
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        times = [1] if calls == 1 else [11.5 + i / 2 for i in range(120)]
        model = {"role": "main", "name": args.model, "at": times[-1], "status": "loaded",
                 "context": 8192, "slots": 1, "generationTps": 8}
        sample = {"gpus": [], "volumes": [], "logicalCpus": 1, "models": [model]}
        report = {"samples": [dict(sample, at=t) for t in times], "cursor": str(calls),
                  "windowMinutes": 1, "intervalSeconds": .5, "services": [{}],
                  "requests": [{"route": "llama_completion", "outcome": "complete", "status": 200}],
                  "stale": False, "requestsStale": False, "servicesStale": False}
        return httpx.Response(200, headers={"cache-control": "no-store"}, json=report)

    with httpx.Client(base_url="http://test.invalid", transport=httpx.MockTransport(respond)) as client:
        resource_live._exercise(args, client, "unused", "hidden-password", "private-key", run)
    assert events["resources"]["browser"] is False
    assert events["history"]["samples"] == 120 and events["history"]["evicted"]
    assert events["stream"]["peakWindowTps"] == 8


@pytest.mark.parametrize("ending", [b"data: [DONE]\n\n", b"", b"data: [DONE]\n\ndata: {}\n\n"])
def test_resource_probe_requires_done_and_consumes_http_tail(monkeypatch, ending):
    drained = []

    def stream():
        yield b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n'
        yield ending
        drained.append(True)

    real_client = httpx.Client
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=stream()))
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=transport, **kw))
    if ending == b"data: [DONE]\n\n":
        assert resource_live._request("http://test.invalid", "sample", "secret", "case")["frames"] == 1
        assert drained
    else:
        with pytest.raises(AssertionError):
            resource_live._request("http://test.invalid", "sample", "secret", "case")
