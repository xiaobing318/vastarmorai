import pytest

from vastarmorai_mcp_websearch import engines
from vastarmorai_mcp_websearch.search import SearchEngine
from vastarmorai_mcp_websearch.serp import Candidate


def test_release_order_is_a_valid_selection():
    assert set(engines.DEFAULT_AUTO_ORDER) == set(engines.ENGINE_CATALOG)
    if engines.DEFAULT_AUTO_ORDER:
        engines.validate_auto_engine_order(list(engines.DEFAULT_AUTO_ORDER))


def test_instance_order_selects_only_registered_anonymous_engines(monkeypatch):
    catalog = {
        "alpha": {"id": "alpha", "label": "Alpha", "scope": "general"},
        "beta": {"id": "beta", "label": "Beta", "scope": "general"},
        "wikipedia-en": {"id": "wikipedia-en", "label": "Wikipedia (en)", "scope": "encyclopedia"},
    }
    monkeypatch.setattr(engines, "ENGINE_CATALOG", catalog)
    order = ["beta", "wikipedia-en", "alpha"]
    engines.validate_auto_engine_order(order)
    assert order == ["beta", "wikipedia-en", "alpha"]
    for invalid in ([], "alpha", [None], ["unknown"], ["alpha", "alpha"], ["wikipedia-en"], ["perplexity"]):
        with pytest.raises(ValueError):
            engines.validate_auto_engine_order(invalid)
    assert engines.applies_to("alpha", {"language": "zh-cn", "domains": []})
    assert engines.applies_to("wikipedia-en", {"language": "en", "domains": ["en.wikipedia.org"]})
    assert not engines.applies_to("wikipedia-en", {"language": "en", "domains": []})
    assert not engines.applies_to("wikipedia-en", {"language": "zh-cn", "domains": ["wikipedia.org"]})


async def test_registered_adapter_is_used_by_the_normal_search_entrypoint(monkeypatch):
    async def lookup(args):
        assert args["query"] == "tides"
        return [Candidate("https://oceanservice.noaa.gov/facts/tides.html", "Ocean tides", "Ocean tides")], []

    monkeypatch.setattr(engines, "ENGINE_CATALOG", {
        "ocean-test": {"id": "ocean-test", "label": "Test", "scope": "general", "search": lookup},
    })
    service = SearchEngine(("ocean-test",))
    reply = await service.search({"query": "tides", "limit": 1}, "auto", None)
    assert reply["status"] == "ok"
    assert reply["provider"] == "ocean-test"
    assert reply["results"][0]["sources"] == ["ocean-test"]


@pytest.mark.parametrize("engine_id", ["duckduckgo", "bing-cn", "bing-intl"])
async def test_explicit_adapter_overrides_a_legacy_engine_once(monkeypatch, engine_id):
    from vastarmorai_mcp_websearch import search

    calls = []

    async def lookup(args):
        calls.append(args["query"])
        return [], ["registered adapter"]

    async def unexpected(*args, **kwargs):
        pytest.fail("A registered replacement must not access a legacy endpoint")

    monkeypatch.setattr(search, "legacy_variant", unexpected)
    monkeypatch.setattr(engines, "ENGINE_CATALOG", {
        engine_id: {"id": engine_id, "label": "Replacement", "scope": "general", "search": lookup},
    })
    result = await SearchEngine((engine_id,)).search({"query": "tides"}, "auto", None)
    assert calls == ["tides"] and result["status"] == "ok" and result["warnings"] == ["registered adapter"]
