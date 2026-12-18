"""Exchange a synthetic offline database between native Linux and Windows jobs."""

from __future__ import annotations

import argparse
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import anyio

from vastarmorai_mcp_materials.config import load_server_config
from vastarmorai_mcp_materials.server import create_mcp
from vastarmorai_service_manager.materials_sync.backup import export_asset, export_database
from vastarmorai_service_manager.materials_sync.ownership import is_owned
from vastarmorai_service_manager.materials_sync.repository import Repository


_CONFIG = Path(__file__).resolve().parents[1] / "src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.json"
_PLATFORM = "windows" if os.name == "nt" else "linux"
_SAMPLE = "materials.sqlite3"
_KEY = "Products/参数.md"
_DOCUMENT = """+++
section = "Products"
title = "AH-CI 测试卡"
page_type = "product_detail"
source_url = "https://example.test/ci"
source_status = "body_verified"
transcription_status = "not_required"
verified_at = 2026-12-17
asset_urls = ["图.png"]
+++

# AH-CI 测试卡

- 产品编号：AH-CI
- 尺寸：198 mm
"""
_IMAGE = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")


def _manifest(blob: bytes, platform: str, commit: str) -> dict:
    return {"sha256": sha256(blob).hexdigest(), "platform": platform, "commit": commit}


def create(folder: Path, commit: str) -> None:
    """Only publish the two generated files. Never open an operator's profile."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        seed = root / "seed"
        (seed / _KEY).parent.mkdir(parents=True)
        (seed / _KEY).write_text(_DOCUMENT, encoding="utf-8")
        (seed / "Products/图.png").write_bytes(_IMAGE)
        repository = Repository(root / _SAMPLE)
        repository.initialize(seed)
        target = root / "export.sqlite3"
        export_database(repository.path, target)
        blob = target.read_bytes()
        folder.mkdir()
        (folder / _SAMPLE).write_bytes(blob)
        (folder / "exchange.json").write_text(json.dumps(_manifest(blob, _PLATFORM, commit)), encoding="utf-8")


def verify(folder: Path, producer: str, commit: str) -> None:
    blob = (folder / _SAMPLE).read_bytes()
    if json.loads((folder / "exchange.json").read_bytes()) != _manifest(blob, producer, commit):
        raise ValueError("Materials sample checksum, source platform or commit mismatch")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        target = root / "迁入库" / _SAMPLE
        target.parent.mkdir()
        target.write_bytes(blob)
        repository = Repository(target)
        repository.initialize(root / "absent")
        if is_owned(target) or repository.snapshot().documents != {_KEY: _DOCUMENT}:
            raise ValueError("Unexpected materials ownership or document contents")
        attachment = root / "export.png"
        export_asset(target, sha256(_IMAGE).hexdigest(), attachment)
        if attachment.read_bytes() != _IMAGE or repository.links() != {_KEY: ["Products/图.png"]}:
            raise ValueError("Imported materials image or link differs")
        mcp, _ = create_mcp(load_server_config(_CONFIG, database=target))
        result = anyio.run(mcp.call_tool, "get_products_info", {"query": "AH-CI 规格", "limit": 1})
        row, = result.structuredContent["results"]
        if (result.isError or row["relativePath"] != _KEY or row["sourceUrl"] != "https://example.test/ci"
                or "198 mm" not in row["content"] or row["verifiedAt"] != "2026-12-17"):
            raise ValueError("MCP returned different evidence after migration")
    print(f"Verified {producer} -> {_PLATFORM} materials exchange and MCP evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["create", "verify"])
    directory = Path(os.environ["RUNNER_TEMP"]) / "materials-exchange"
    source_commit = os.environ["SOURCE_COMMIT"]
    if parser.parse_args().action == "create":
        create(directory, source_commit)
    else:
        verify(directory, "linux" if _PLATFORM == "windows" else "windows", source_commit)
