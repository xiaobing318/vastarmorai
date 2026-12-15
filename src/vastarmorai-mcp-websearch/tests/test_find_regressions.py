import pytest

from vastarmorai_mcp_websearch import pages, payload
from vastarmorai_mcp_websearch.network import Response, WebError
from vastarmorai_mcp_websearch.service import WebService


def snapshot(text):
    return pages.parse_page(Response("https://example.org/guide", 200,
                                     {"content-type": "text/plain; charset=utf-8"}, text.encode()))


def test_find_preserves_original_lines_for_canonical_equivalents():
    page = snapshot("Cafe\u0301 保修 Straße\nCAFÉ 保修\nCAFE\n另起一行")
    opened = page.read("p")["lines"]
    assert page.find("p", "CAFÉ")["matches"] == opened[:2]
    assert page.find("p", "CAFE")["matches"] == opened[2:3]
    assert page.find("p", "CAFÉ", case_sensitive=True)["matches"] == opened[1:2]
    assert page.find("p", "STRASSE")["matches"] == opened[:1]
    assert not page.find("p", "CAFE\n另起一行")["matches"]


def test_find_reports_unsearched_suffix_independently_of_result_pagination(monkeypatch):
    monkeypatch.setattr(pages, "_TEXT_LIMIT", 10)
    page = snapshot("hit\nhit\nend of source")
    first = page.find("p", "hit", max_matches=1)
    assert first["snapshot_truncated"] and first["truncated"] and first["next_start_line"] == 2
    last = page.find("p", "hit", start_line=first["next_start_line"])
    assert last["snapshot_truncated"] and not last["truncated"] and last["next_start_line"] is None
    unseen = page.find("p", "source")
    assert unseen["snapshot_truncated"] and unseen["matches"] == []


def test_sparse_multi_byte_matches_resume_after_payload_clipping(monkeypatch):
    page = snapshot("\n".join(("保修" * 60 if n % 3 == 1 else "其他") for n in range(19)))
    expected = [row for row in page.read("p")["lines"] if "保修" in row["text"]]
    monkeypatch.setattr(payload, "PAYLOAD_LIMIT", 700)
    collected = []
    next_line = 1
    while next_line is not None:
        found = page.find("p", "保修", start_line=next_line, max_matches=100)
        assert payload.payload_size(found) <= 700
        assert found["matches"] and not found["snapshot_truncated"]
        collected.extend(found["matches"])
        next_line = found["next_start_line"]
        assert found["truncated"] == (next_line is not None)
        if next_line is not None:
            assert next_line > collected[-1]["line"]
    assert collected == expected


@pytest.mark.asyncio
async def test_find_rejects_cross_session_and_disposed_snapshots(monkeypatch):
    async def open_page(url):
        return snapshot("首行\n保修条款")

    monkeypatch.setattr(pages, "open_page", open_page)
    service = WebService("auto", None)
    owner, other = object(), object()
    opened = await service.call(owner, "web_open", {"url": "https://example.org/guide"})
    args = {"page_id": opened["page_id"], "pattern": "保修"}
    assert (await service.call(owner, "web_find", args))["matches"] == opened["lines"][1:]
    assert (await service.call(owner, "web_find", {**args, "start_line": 10_000}))["matches"] == []
    with pytest.raises(WebError) as cross:
        await service.call(other, "web_find", args)
    service.close_session(owner)
    with pytest.raises(WebError) as closed:
        await service.call(owner, "web_find", args)
    assert cross.value.code == closed.value.code == "page_unavailable"
