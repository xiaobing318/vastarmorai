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
from vastarmorai_service_manager import processes, state
from vastarmorai_service_manager.materials_sync import knowledge_worker


def test_all_synthetic_sources_and_conflicting_readings():
    pytest.importorskip("PySide6.QtPdf")
    for name, data in live.samples.samples().items():
        item = knowledge_worker.initial({"name": name, "data": data, "related": {}}, lambda: False)
        item["name"] = name
        part, = item["fragments"]
        rig, eco, boost = live.samples._CASES[name]
        part["summary"] = f"{rig} 的 ECO 和 BOOST 档分别为 {eco} L/min 和 {boost} L/min。"
        result = live._document(item)
        assert result["reading"] == dict(rig=True, eco=True, boost=True, wrong=False)
        assert not result["wrongPublication"] and result["answerable"] == bool(part["text"])
        part["pending"] = [f"ECO={boost}，BOOST={eco}"]
        result = live._document(item)
        assert result["reading"]["wrong"] and not result["wrongPublication"]
        part["facts"] += part["pending"]
        assert live._document(item)["wrongPublication"]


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
        assert "waiting" in live.run(client, gateway, db, tmp_path, "formats retry", timeout=0)
        assert posts == ["create", "upload", "commit", "control"]
    assert not Path(directory).exists()
