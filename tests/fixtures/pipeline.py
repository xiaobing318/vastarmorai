"""Bound document positions and controlled chart inputs."""
import json
import struct
import zlib
from types import SimpleNamespace

from tests.document_inputs import mock_upload
from tests.fixtures.manual_inputs import _pdf, _picture, _record
from tests.fixtures.manual_store import _ID, _request

from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_projection, vision_model


def part(fragment, candidates, **more):
    return {k: fragment[k] for k in ("location", "text", "records")} | {
        "safety": "allowed", "summary": "私有说明", "pending": candidates, "candidates": candidates, **more,
    }


def read(request):
    assert request.purpose == "align" and request.func is vision_model.deep_complete
    assert request.keywords.get("image") is None and "max_tokens" not in request.keywords
    prompt = request.keywords["prompt"]
    assert "私有说明" not in prompt
    return json.loads(prompt.rsplit("\n", 1)[1])


def chart(size):
    png = _picture()
    doc = next(knowledge_files.iter_fragments("chart.png", _record(png)))
    native, = doc["records"]
    records = [dict(native, concurrency=i + 1) for i in range(size)]
    chunk = b"tEXtRecords\0" + json.dumps(records).encode()
    png = png[:-12] + struct.pack(">I", len(chunk) - 4) + chunk + struct.pack(">I", zlib.crc32(chunk)) + png[-12:]
    doc = next(knowledge_files.iter_fragments("chart.png", png))
    assert doc["records"] == records
    return doc


def _publisher(repo):
    def publish(targets, parent, version, cancelled, **kwargs):
        repo.activate(version, parent)
    return SimpleNamespace(capture=lambda: None, publish=publish)


def _page(repo, *, identifier=_ID, page=2, skipped=(), data=None):
    item = _request(repo, identifier=identifier, data=_pdf() if data is None else data,
                    fact="晨星液冷回路压力为三十千帕")
    # Seal all physical pages before simulating a partial or historical reading.
    item.update(mock_upload(identifier + ".pdf", item["data"]), skipped=list(skipped))
    frames = item["_frames"]
    layout = list(knowledge_files.iter_fragments(item["name"], item["data"], outline=True, outline_text=True,
                                                 manual=True, frames=frames))
    item["skipLayout"] = knowledge_projection.layout_id(item["digest"], [], layout, frames)
    selected = next(part for part in layout if part["location"] == f"PDF 第 {page} 页")
    item["fragments"][0].update(location=selected["location"], visual=True, pending=[], text=selected["text"])
    return item
