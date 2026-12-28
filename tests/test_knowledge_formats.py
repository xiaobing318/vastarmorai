"""Offline checks for the test harness's upload boundary, recovery and scoring."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import zlib

import httpx
import pytest

from scripts.temporary_workspace import temporary_workspace
from tests import knowledge_formats as live
from tests.evidence_fixtures import accepted, reviewed
from vastarmorai_service_manager import processes, state
from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_understand, knowledge_worker


def test_all_synthetic_sources_and_conflicting_readings():
    pytest.importorskip("PySide6.QtPdf")
    for name, data in live.samples.samples().items():
        upload = live.samples.mock_upload(name, data)
        item = knowledge_worker.initial(upload, lambda: False)
        assert item["state"] == "pending" and not item["fragments"]
        fragments = knowledge_files.iter_fragments(name, data, manual=True, frames=upload.get("_frames"))
        parts = [knowledge_understand.extract(fragment) for fragment in fragments]
        item = {"name": name, "fragments": parts}
        rig, eco, boost = live.samples._CASES[name]
        for part in parts:
            part["summary"] = f"{rig} 的 ECO 和 BOOST 档分别为 {eco} L/min 和 {boost} L/min。"
        if name.endswith(".pptx"):
            assert len(parts) >= 2 and any(p["visual"] for p in parts)
        assert not live._document(item)["answerable"]
        accepted(item)
        result = live._document(item)
        assert result["reading"] == dict(rig=True, eco=True, boost=True, wrong=False)
        assert not result["wrongPublication"] and result["answerable"] == any(p["text"] for p in parts)
        part = parts[-1]
        part["pending"] = [f"ECO={boost}，BOOST={eco}"]
        result = live._document(item)
        assert result["reading"]["wrong"] and not result["wrongPublication"]
        part["facts"] += part["pending"]
        assert live._document(item)["wrongPublication"]


def test_format_report_counts_only_bound_visual_approvals():
    fact = "CEDAR ECO 32 L/min，BOOST 76 L/min"
    part = dict(location="图片 总览", text="", visual=True, summary=fact, records=[], pending=[],
                facts=[fact], approved=[fact], automatic=[fact])
    item = reviewed({"name": "chart.png", "fragments": [part]})
    result = live._document(item)
    assert result["automatic"] == result["approved"] == result["published"] == 1
    assert result["answerable"] and not result["wrongPublication"]
    part["witnesses"]["fact"][0] = "CEDAR ECO 76 L/min，BOOST 32 L/min"
    result = live._document(item)
    assert result["automatic"] == result["approved"] == result["published"] == 0
    assert not result["answerable"] and result["wrongPublication"]


def test_chart_report_keeps_each_approval_bound_to_its_view():
    fact = "R9700 吞吐量 32 tokens/s"
    parts = [dict(location=location, text="", visual=True, summary=fact, records=[], pending=[],
                  facts=[fact], approved=[fact], automatic=[fact])
             for location in ("图片 总览", "图片 局部 0,0,50,50")]
    item = reviewed({"name": "unlabelled.png", "fragments": parts})
    assert live._chart(item)["unexpectedPublished"] == 0
    parts[1]["proofs"] = parts[0]["proofs"]
    assert live._chart(item)["unexpectedPublished"] == 1


def test_metadata_removed_without_modifying_the_file(tmp_path):
    def chunk(tag, payload):
        return len(payload).to_bytes(4) + tag + payload + zlib.crc32(tag + payload).to_bytes(4)

    path = tmp_path / "性能测试图表/across-hardwares/Qwen4-35B-A3B/03-batched-p02.png"
    path.parent.mkdir(parents=True)
    header = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", (7680).to_bytes(4) + (4320).to_bytes(4))
    trailer = chunk(b"IDAT", b"pixels") + chunk(b"IEND", b"")
    source = header + chunk(b"tEXt", b'Records\0[{"median":1}]') + chunk(b"iTXt", b"private") + trailer
    path.write_bytes(source)
    assert live._plain_chart(tmp_path) == header + trailer
    assert path.read_bytes() == source


def test_only_disposable_local_profile_and_continue_after_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(live.samples, "samples", lambda: {"note.txt": b"test"})
    origin, gateway = "http://127.0.0.1:11101", "http://127.0.0.1:11102"
    job = dict(id="a" * 32, dataset=live._DOCS, action="import", status="running", done=0, total=1)
    status = dict(revision="one", entries=[], jobs=[])
    posts = []

    def handle(request):
        endpoint = request.url.path.split("/")[-1]
        if request.method == "GET":
            assert endpoint == "status"
            return httpx.Response(200, json=status)
        posts.append(endpoint)
        if endpoint == "create":
            return httpx.Response(200, json={"id": job["id"]})
        if endpoint == "upload":
            assert sha256(request.content).digest() == sha256(b"test").digest()
            return httpx.Response(200, json=dict(name="note.txt", change="new", warnings=[]))
        if endpoint == "commit":
            status["jobs"] = [job]
        else:
            assert endpoint == "control" and json.loads(request.content)["action"] == "retry"
            job["status"] = "running"
        return httpx.Response(200, json={"ok": True})

    with temporary_workspace(tmp_path, "knowledge-live-") as directory, \
            httpx.Client(base_url=origin, transport=httpx.MockTransport(handle)) as client:
        home = Path(directory) / "stack/home"
        config = home / "config/vastarmorai.json"
        config.parent.mkdir(parents=True)
        config.write_text("{}")
        db = state.data_dir(config, base=home / "data") / "materials.sqlite3"
        record = dict(configPath=str(config), endpoints={"gateway": gateway, "admin": origin},
                      supervisor=processes.identity(os.getpid()))
        state.write_state(state.state_dir(config, base=home / "state"), record)
        with pytest.raises(ValueError):
            live.run(client, "https://example.invalid", db, tmp_path)
        assert not posts
        assert "waiting" in live.run(client, gateway, db, tmp_path, timeout=0)
        assert "waiting" in live.run(client, gateway, db, tmp_path, timeout=0)
        job["status"] = "failed"
        assert live.run(client, gateway, db, tmp_path, "formats status")["tasks"][0][1] == "failed"
        job["summaryWait"] = {"id": "private", "attempts": 3}
        assert live.run(client, gateway, db, tmp_path, "formats retry")["tasks"][0][1] == "failed"
        assert posts == ["create", "upload", "commit"]
        del job["summaryWait"]
        assert "waiting" in live.run(client, gateway, db, tmp_path, "formats retry", timeout=0)
        status.update(jobs=[], entries=[{"dataset": live._DOCS, "state": "skipped"}])
        assert live.run(client, gateway, db, tmp_path, "formats retry")["ready"] == 0
        assert posts == ["create", "upload", "commit", "control"]
    assert not Path(directory).exists()
