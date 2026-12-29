"""Check the 11-minute acceptance gates without sleeping or spawning services."""
from types import SimpleNamespace

import httpx
import pytest

from tests import resource_stress as stress


def test_admin_reader_advances_only_by_cursor_and_rejects_repeated_samples():
    def respond(request):
        cursor = request.url.params["cursor"]
        assert cursor in ("old", "next")
        return httpx.Response(200, headers={"cache-control": "no-store"}, json={
            "cursor": "next", "reset": False, "stale": False, "requests": [],
            "intervalSeconds": .1, "windowMinutes": 10, "samples": [{"at": 100}],
            "storage": {"state": "ok", "dropped": 0},
        })

    with httpx.Client(base_url="http://test.invalid", transport=httpx.MockTransport(respond)) as client:
        reader = stress._Reader(client, "old")
        reader.poll()
        assert reader.cursor == "next" and reader.stamps == [100]
        with pytest.raises(AssertionError, match="时间戳"):
            reader.poll()


@pytest.fixture
def measurement():
    readers = [SimpleNamespace(stamps=[n / 10 for n in range(6600)],
                               elapsed=[1] * 6270 + [101] * 330) for _ in range(2)]
    rss = [32 * 2**20] * 30 + [64 * 2**20] * 30
    full = {"samples": [{"at": n / 10} for n in range(600, 6600)], "storage": {"state": "ok", "dropped": 0}}
    return readers, rss, full


def test_accept_exact_sampling_and_rss_limits_with_independent_percentiles(measurement):
    readers, rss, full = measurement
    for reader in readers:
        del reader.stamps[:66]
    readers[1].elapsed[0] = 99
    report = stress._summary(readers, rss, 660, full)
    assert report["missed"] == 66 and report["p95Ms"] == [1, 99] and report["rssGrowthMiB"] == 32


@pytest.mark.parametrize("problem", ["missed", "p95", "rss", "unshared", "unbounded", "dropped", "history"])
def test_detect_monitor_and_reader_regressions(measurement, problem):
    readers, rss, full = measurement
    if problem == "missed":
        for reader in readers:
            del reader.stamps[:67]
    elif problem == "p95":
        readers[1].elapsed[0] = 100
    elif problem == "rss":
        rss[30:] = [65 * 2**20] * 30
    elif problem == "unshared":
        readers[1].stamps[5] += .01
    elif problem == "unbounded":
        full["samples"][0]["at"] = 0
    elif problem == "dropped":
        full["storage"]["dropped"] = 1
    elif problem == "history":
        del full["samples"][:100]
    with pytest.raises(AssertionError):
        stress._summary(readers, rss, 660, full)
