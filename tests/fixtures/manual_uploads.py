"""Upload queue, draft requests and synthetic frame manifests."""
from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest

from vastarmorai_service_manager import admin, admin_auth, state
from vastarmorai_service_manager.materials_sync import knowledge_intake as intake
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.materials_sync.schema import fingerprint


_ROOT = admin_auth.API_PATH + "/materials-sync/knowledge/"
_ORIGIN = "http://127.0.0.1:31811"
_PASSWORD = "local knowledge test"
_BINARY = {"Content-Type": "application/octet-stream"}

_SEED = """+++
title = "样例"
section = "Products"
source_url = "https://www.vastarmor.com.cn/vga/"
source_status = "body_verified"
verified_at = 2026-12-17
transcription_status = "not_required"
page_type = "product_detail"
+++

# 样例
"""


@pytest.fixture
def queue(tmp_path):
    seed = tmp_path / "seed"
    (seed / "Products").mkdir(parents=True)
    (seed / "Products/sample.md").write_text(_SEED, encoding="utf-8")
    repo = Repository(tmp_path / "user/materials.sqlite3")
    repo.initialize(seed)
    return intake.Intake(repo)


def _draft(queue):
    return queue.create("owner", "资料集", queue.repository.head().revision)


@asynccontextmanager
async def _client(app):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=_ORIGIN,
                                 headers={"Origin": _ORIGIN}) as client:
        assert (await client.get(_ROOT + "status")).status_code == 401
        login = await client.post(admin_auth.API_PATH + "/login", json={"password": _PASSWORD})
        client.headers["X-CSRF-Token"] = login.json()["csrfToken"]
        yield client


@pytest.fixture
async def app(service, tmp_path, monkeypatch):
    directory = tmp_path / "管理 服务"
    monkeypatch.setattr(admin_auth, "PASSWORD_ITERATIONS", 25)
    state.write_json(directory / "admin-auth.json", admin_auth.Credential.create(_PASSWORD.encode()).serialize())
    server = admin.create_admin_app(SimpleNamespace(materials_sync=service), state.default_config_path(),
                                    directory, 31811, tmp_path)
    async with server.router.lifespan_context(server):
        yield server


def _item(ext="webm", n=2):
    data = b"synthetic original"
    item = {"name": f"目录/示例.{ext}", "digest": fingerprint(data)}
    manifest = item["frameSet"] = {"source": item["digest"], "frames": []}
    if ext in {"pdf", "pptx"}:
        manifest.update(tools={"qtPdf": "6.12.1"}, policy="pdf-page-v1")
        if ext == "pptx":
            manifest["policy"] = "pptx-visible-v1"
            manifest["tools"]["libreoffice"] = "26.2.7.3"
        for i in range(1, n + 1):
            page = i if ext == "pdf" else 2 * i
            location = f"PDF 第 {page} 页" if ext == "pdf" else f"幻灯片 {page} 整页"
            manifest["frames"].append(dict(page=page, location=location, digest="a" * 64))
    else:
        manifest.update(tools={"ffmpeg": "8.1.4"}, policy="display-time-v1", durationUs=300_000_000)
        kind = "图片" if ext == "gif" else "视频"
        for i in range(n):
            frame = 1 + 17 * i
            location = "图片 总览" if ext == "gif" and n == 1 else f"{kind} 第 {frame} 帧 总览"
            manifest["frames"].append(dict(frame=frame, atUs=i * 1000, location=location, digest="b" * 64))
    return item


def _load(queue, name, data):
    uid = _draft(queue)
    queue.upload(uid, "owner", name, data)
    queue.commit(uid, "owner")
    job = queue.next_job()
    return job, queue.load(job, 0)
