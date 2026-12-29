"""In-memory release metadata and package responses for updater tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from vastarmorai_service_manager import update_delta, update_package, updater
from vastarmorai_service_manager.update_package import filename, native_platform


SYSTEM = native_platform()
CURRENT, NEW = "0.12.0", "0.12.1"
OLD_NAME, NEW_NAME = filename(CURRENT, SYSTEM), filename(NEW, SYSTEM)
PATCH_NAME = filename(NEW, SYSTEM, base=CURRENT)
OLD_BYTES = b"0.12.0\n" + bytes(range(256)) * 1024
NEW_BYTES = b"0.12.1\n" + OLD_BYTES[7:] + b"v2"
PATCH_BYTES = b"simulated patch"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def release(version: str, **kwargs) -> dict:
    return {"tag_name": updater.TAG + version, "draft": False, "prerelease": False, **kwargs}


class Releases:
    """GitHub asset bytes, metadata and their digest sources may fail independently."""

    def __init__(self):
        self.files = {filename(NEW, platform): NEW_BYTES for platform in ("windows", "linux")}
        self.files[PATCH_NAME] = PATCH_BYTES
        self.manifest = {
            "formatVersion": 1, "product": "vastarmorai", "version": NEW,
            "packages": {
                system: {"filename": filename(NEW, system), "architecture": "x86_64",
                         "size": len(NEW_BYTES), "sha256": sha(NEW_BYTES)}
                for system in ("windows", "linux")
            },
        }
        self.manifest["packages"][SYSTEM]["delta"] = {
            "algorithm": update_delta.ALGORITHM,
            "filename": PATCH_NAME, "size": len(PATCH_BYTES), "sha256": sha(PATCH_BYTES),
            "baseVersion": CURRENT, "baseSize": len(OLD_BYTES), "baseSha256": sha(OLD_BYTES),
        }
        self.latest = release(NEW, body="新功能与修复")
        self.pages = [[release("0.11.0"), self.latest, release(CURRENT)]]
        self.redirect = None
        self.requests = []
        self.publish()

    def publish(self):
        self.files["update.json"] = json.dumps(self.manifest).encode()
        self.files["SHA256SUMS"] = "".join(
            f"{sha(data)}  {name}\n" for name, data in self.files.items() if name != "SHA256SUMS"
        ).encode()
        self.latest["assets"] = [
            {"name": name, "state": "uploaded", "size": len(data), "digest": "sha256:" + sha(data)}
            for name, data in self.files.items()
        ]

    def respond(self, request: httpx.Request):
        url = request.url
        if url.host == "api.github.com":
            assert str(url).startswith(updater.RELEASES + "?per_page=100&page=")
            return httpx.Response(200, json=self.pages[int(url.params["page"]) - 1])
        if url.host == "release-assets.githubusercontent.com":
            return httpx.Response(200, content=NEW_BYTES)
        assert str(url).startswith(updater.DOWNLOADS + NEW + "/")
        name = url.path.split("/")[-1]
        self.requests.append(name)
        if self.redirect and name == NEW_NAME:
            return httpx.Response(302, headers={"location": self.redirect})
        return httpx.Response(200, content=self.files[name])


@pytest.fixture
def github(tmp_path, monkeypatch):
    github = Releases()
    monkeypatch.setattr(updater, "__version__", CURRENT)
    monkeypatch.setattr(updater, "_client", lambda: httpx.Client(transport=httpx.MockTransport(github.respond)))
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "缓存 目录"))
    monkeypatch.setattr(updater.psutil, "virtual_memory", lambda: SimpleNamespace(available=4 * 1024**3))

    def metadata(path: Path):
        with path.open("rb") as source:
            return source.readline().strip().decode()

    monkeypatch.setattr(update_package, "_deb_version", metadata)
    monkeypatch.setattr(update_package, "_msi_version", metadata)
    return github
