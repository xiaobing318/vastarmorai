"""Exchange only synthetic single-edition and full exports between native package jobs."""

from __future__ import annotations

import argparse
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import anyio

_PROJECT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(_PROJECT))

from scripts.temporary_workspace import temporary_workspace
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.config import load_server_config
from vastarmorai_mcp_materials.server import create_mcp
from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path
from vastarmorai_service_manager import __version__, state, update_package
from vastarmorai_service_manager.materials_sync import ownership, portable
from vastarmorai_service_manager.materials_sync.backup import export_asset, export_database
from vastarmorai_service_manager.materials_sync.repository import Repository


_CONFIG = Path(__file__).resolve().parents[1] / "src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.json"
_PLATFORM = "windows" if os.name == "nt" else "linux"
_SAMPLE = "materials.sqlite3"
_SINGLE = "edition.sqlite3"
_EXPORTS = {_SINGLE: (3,), _SAMPLE: (1, 2, 3)}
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


def _manifest(folder: Path, platform: str, commit: str) -> dict:
    digests = {}
    for name in _EXPORTS:
        file = checked_path(folder / name)
        if not file.is_file() or file.stat().st_size > 2 << 20:
            raise ValueError("Unexpected synthetic export")
        digests[name] = sha256(file.read_bytes()).hexdigest()
    return {"sha256": digests, "platform": platform, "commit": commit}


def _verify_files(folder: Path, producer: str, commit: str) -> None:
    from tests import materials_exchange_fixture as fixture

    manifest = checked_path(folder / "exchange.json")
    if (not re.fullmatch("[0-9a-f]{40}", commit) or producer not in ("linux", "windows")
            or {p.name for p in folder.iterdir()} != {*_EXPORTS, manifest.name}
            or manifest.stat().st_size > 1024 or json.loads(manifest.read_bytes()) != _manifest(folder, producer, commit)):
        raise ValueError("Materials sample checksum, source platform or commit mismatch")
    for name, versions in _EXPORTS.items():
        source = folder / name
        metadata = portable.inspect_file(source)
        if (metadata.versions != versions or metadata.active != versions[-1]
                or metadata.complete != (name == _SAMPLE) or fixture._DENIED.encode() in source.read_bytes()):
            raise ValueError("Unexpected synthetic versions or a private candidate in the export")


def initialize(root: Path) -> Repository:
    """A single source file with one linked pixel, before review or conversion."""
    seed = root / "seed"
    (seed / _KEY).parent.mkdir(parents=True)
    (seed / _KEY).write_text(_DOCUMENT, encoding="utf-8", newline="")
    (seed / "Products/图.png").write_bytes(_IMAGE)
    repository = Repository(root / _SAMPLE)
    repository.initialize(seed)
    return repository


def create(folder: Path, commit: str) -> None:
    from tests import materials_exchange_fixture as fixture

    with temporary_workspace(folder.parent, "exchange-producer-", strict=True) as tmp:
        root = Path(tmp)
        repository = initialize(root)
        fixture.publish(repository)
        folder.mkdir(mode=0o700)
        for name in _EXPORTS:
            export_database(repository.path, folder / name, version=repository.head().active if name == _SINGLE else None)
        (folder / "exchange.json").write_text(json.dumps(_manifest(folder, _PLATFORM, commit)), encoding="utf-8")
    _verify_files(folder, _PLATFORM, commit)


def _check_import(target: Path, versions: tuple, incoming: str, attachment: Path) -> None:
    from tests import materials_exchange_fixture as fixture

    repo = Repository(target)
    marker = ownership.registration(target) or {}
    with database.reader(target) as db:
        stored = tuple(row[0] for row in db.execute("SELECT id FROM versions ORDER BY id"))
        head = database.read_head(db)
        if (stored != versions or head.active != versions[-1] or head.pending is not None
                or db.execute("SELECT 1 FROM transfer_manifest").fetchone()
                or db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
                or db.execute("PRAGMA foreign_key_check").fetchall()):
            raise ValueError("Imported editions or database integrity differ")
    if (marker.get("uuid") != head.uuid or incoming == head.uuid or not ownership.registered(target, marker)
            or marker.get("owned") is not False):
        raise ValueError("Unexpected materials ownership")
    for version in versions:
        if repo.snapshot(version).documents != {_KEY: _DOCUMENT} or repo.links(version).get(_KEY) != ["Products/图.png"]:
            raise ValueError(f"Documents or image links differ in imported version {version}")
    export_asset(target, sha256(_IMAGE).hexdigest(), attachment)
    if attachment.read_bytes() != _IMAGE:
        raise ValueError("Imported materials image differs")
    fixture.verify_copy(repo)
    mcp, _ = create_mcp(load_server_config(_CONFIG, database=target))
    result = anyio.run(mcp.call_tool, "get_products_info", {"query": "AH-CI 规格", "limit": 1})
    row, = result.structuredContent["results"]
    if (result.isError or row["relativePath"] != _KEY or row["sourceUrl"] != "https://example.test/ci"
            or "198 mm" not in row["content"] or row["verifiedAt"] != "2026-12-17"
            or result.structuredContent["materialsVersion"] != head.active):
        raise ValueError("MCP returned different evidence after migration")
    fixture.verify_reread(repo)


def _exercise(folder: Path, root: Path, invoke) -> None:
    home = root / "迁入库"
    config = home / "config/vastarmorai.json"
    if ordinary_path(Path(invoke(["--Initialize"]).strip())) != ordinary_path(config):
        raise ValueError("Unexpected exchange profile")
    target = state.data_dir(config, base=home / "data") / _SAMPLE
    if target.exists():
        raise ValueError("Expected an empty material profile")
    for name, versions in _EXPORTS.items():
        incoming = root / name
        incoming.write_bytes((folder / name).read_bytes())
        transfer = portable.inspect_file(incoming)
        args = ["--ImportMaterials", str(incoming)]
        if name == _SAMPLE:
            before = target.read_bytes()
            if "--Replace" not in invoke(args, refused=True) or target.read_bytes() != before:
                raise ValueError("The CLI did not refuse an unconfirmed replacement")
            args.append("--Replace")
        output = invoke(args)
        if transfer.sha256 not in output or portable.inspect_file(incoming) != transfer:
            raise ValueError("Source file changed during import")
        incoming.unlink()
        if name == _SAMPLE:
            backup, = target.parent.glob("materials-backup-*")
            if (backup / _SAMPLE).read_bytes() != before or str(ordinary_path(backup)) not in output:
                raise ValueError("Replacement did not retain the original database")
        _check_import(target, versions, transfer.uuid, root / (name + ".png"))


def verify(folder: Path, producer: str, commit: str) -> None:
    from scripts.package_validation import verified_bundle
    from tests import frozen_smoke

    _verify_files(folder, producer, commit)
    package = _PROJECT / "dist" / update_package.filename(__version__, _PLATFORM)
    digest = os.environ["BUILT_PACKAGE_SHA256"]
    tag = os.environ.get("RELEASE_TAG") or None
    with (verified_bundle(package, digest, tag, work_root=folder.parent) as bundle,
          temporary_workspace(folder.parent, "exchange-reader-", strict=True) as tmp):
        root = Path(tmp)
        program = root / "app"
        program.mkdir()
        binary = frozen_smoke.isolated_launcher(bundle, program)
        env = frozen_smoke.profile_environment(root / "profile")
        env.update({k: os.environ[k] for k in ("SystemRoot", "WINDIR", "SystemDrive") if k in os.environ})
        env.update(VASTARMORAI_HOME=str(root / "迁入库"), PYINSTALLER_RESET_ENVIRONMENT="1", PYTHONUTF8="1",
                   TMPDIR=tmp, TEMP=tmp, TMP=tmp, PATH=str(Path(os.environ["SystemRoot"]) / "System32") if os.name == "nt" else "")
        cli = frozen_smoke.verify_installation_gate(binary, env)

        def invoke(args, *, refused=False):
            reply = subprocess.run([cli, *args], cwd=root, env=env, timeout=90, stdin=subprocess.DEVNULL,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
            if reply.returncode != int(refused):
                raise RuntimeError(f"Unexpected {args[0]} exit {reply.returncode}. {reply.stderr}")
            return reply.stderr if refused else reply.stdout

        _exercise(folder, root, invoke)
    print(f"Verified {producer} -> {_PLATFORM} single and full imports, replacement, sealed frame, veto and MCP")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["create", "verify"])
    directory = Path(os.environ["RUNNER_TEMP"]) / "materials-exchange"
    source_commit = os.environ["SOURCE_COMMIT"]
    if parser.parse_args().action == "create":
        create(directory, source_commit)
    else:
        verify(directory, "linux" if _PLATFORM == "windows" else "windows", source_commit)
