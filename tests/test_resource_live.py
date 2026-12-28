"""A logical SSE end marker can precede the last HTTP chunk."""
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
