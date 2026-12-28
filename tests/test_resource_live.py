"""A logical SSE end marker can precede the last HTTP chunk."""
import httpx
import pytest

from tests import resource_live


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
