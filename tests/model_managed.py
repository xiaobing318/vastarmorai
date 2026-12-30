"""Attest the default GPU embedding path through a real isolated supervisor."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import asdict
import json
import math
from pathlib import Path
import secrets
import time
from urllib.parse import urlsplit

import httpx

from tests import customer_stack, model_presets
from tests.materials_installed import AdminClient, _loopback_ports
from tests.materials_versions import status
from vastarmorai_mcp_materials import embedding_client, retrieval
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_service_manager import state
from vastarmorai_service_manager.admin_auth import API_PATH
from vastarmorai_service_manager.analytics_sampler import loaded_workers
from vastarmorai_service_manager.materials_sync import vision_resources

CHAT = "Qwen3.8-27B"
EMBEDDING = "Qwen3-VL-Embedding-8B"


async def _materials(gateway: str) -> None:
    # connect verifies the live materials MCP tool catalog through the gateway.
    async with asyncio.timeout(45), customer_stack.connect(gateway, CHAT):
        pass


def _workers(runtime: dict, folder: Path, settings: EmbeddingSettings):
    current = state.read_state(folder.parent)
    if (not current or current["status"] != "running" or current["runId"] != runtime["runId"]
            or current["configPath"] != runtime["configPath"]
            or state.read_json(folder / "materials-embedding.json") != {
                key: value for key, value in asdict(settings).items() if value is not None}):
        raise ValueError("受管服务所属实例或嵌入描述已更换")
    routers = current["processes"]
    for old, new in ((runtime["supervisor"], current["supervisor"]),
                     (runtime["processes"]["llama"], routers["llama"])):
        if any(old[k] != new[k] for k in ("pid", "createTime")):
            raise ValueError("监管器或聊天路由器已更换")
    router = routers["embedding"]
    if (Path(settings.api_key_file).parent != folder
            or (settings.pid, settings.started) != (router["pid"], router["createTime"])):
        raise ValueError("嵌入路由器已更换")
    origin = runtime["endpoints"]["llama"]
    listing = httpx.get(origin + "/models", timeout=5, trust_env=False).raise_for_status().json()
    chat = loaded_workers(routers["llama"], urlsplit(origin).port, listing)
    listing = embedding_client.router_request(settings, "GET", "/models", timeout=5)
    embedding = loaded_workers(router, settings.port, listing, private=True)
    if chat.keys() != {CHAT} or embedding.keys() != {EMBEDDING}:
        raise ValueError("主模型或嵌入模型未稳定驻留")
    return chat[CHAT], embedding[EMBEDDING]


def _placement(options: dict, report: dict, usage: tuple[int, ...]) -> None:
    visible = {f"ROCm{i}": size for i, size in enumerate(usage)}
    devices = options["device"].split(",")
    projector = options["mmproj-device"]
    if not set(devices) <= visible.keys() or projector not in {*visible, "none"}:
        raise ValueError("受管嵌入服务回退 CPU 或使用了未选中的显卡")
    # A projector or a zero-weight device cannot stand in for a missing model allocation.
    split = tuple(map(int, options["tensor-split"].split(",")))
    active = [d for d, weight in zip(devices, split, strict=True) if weight > 0]
    if not active or min(split) < 0 or any(visible[d] <= 0 for d in active):
        raise ValueError("嵌入模型正权重显卡缺少 KFD 显存占用")
    if projector != "none" and visible[projector] <= 0:
        raise ValueError("嵌入投影所在显卡无 KFD 显存占用")
    layers = options["n-gpu-layers"]
    if layers != "all" and int(layers) <= 0:
        raise ValueError("受管嵌入模型未卸载正数层")
    label = "全部" if layers == "all" else layers
    expected = f"{options['device']}（{label}层，投影 {'CPU' if projector == 'none' else projector}）"
    if (report["embeddingModel"] != EMBEDDING or report["embeddingDimensions"] != 4096
            or report["embeddingDevice"] != expected):
        raise ValueError("后台嵌入模型、设备或维度与实际服务不一致")


def _query(settings: EmbeddingSettings) -> float:
    prompt = retrieval.query_prompt("显卡的显存容量是多少？", settings)
    payload = embedding_client.text_payload(settings, [prompt])
    result = embedding_client.router_request(settings, "POST", "/v1/embeddings", payload,
                                             timeout=settings.background_timeout_seconds)
    row, = result["data"]
    vector = row["embedding"]
    retrieval.checked_vector(vector, 4096)
    norm = math.hypot(*vector)
    if result.get("model") != EMBEDDING or abs(norm - 1) >= 0.001:
        raise ValueError("受管嵌入返回的模型或原始向量范数无效")
    return norm


def run(install: Path, models: Path, pci: tuple[str, ...], *, observe: Callable[[dict], None] | None = None) -> None:
    """Run after the matrix driver has verified and masked the two R9700s."""
    if len(set(pci)) != 2 or len(pci) != 2:
        raise ValueError("受管双卡验证需要两张不同的显卡")
    with customer_stack.running_stack(model_paths=(install, models), model_name=CHAT) as (root, runtime):
        if observe is not None:
            observe(runtime["supervisor"])
        config = root / "home/config/vastarmorai.json"
        raw = state.read_json(config)
        if (not raw["materialsSync"]["hybrid"] or raw["embeddingServer"]["device"] != "gpu"
                or Path(raw["embeddingServer"]["modelsPreset"]).stem != EMBEDDING):
            raise ValueError("隔离配置未使用随包 GPU 混合检索预设")
        folder = state.state_dir(config, base=root / "home/state") / runtime["runId"]
        setup = folder / "admin-setup.code"
        if Path(runtime["adminSetupCodePath"]) != setup:
            raise ValueError("隔离管理设置码不属于本次运行")

        def owner():
            model_presets.owned_runtime(config, runtime, root / "profile")

        owner()
        with AdminClient(runtime["endpoints"]["admin"], owner) as client:
            password = secrets.token_urlsafe(24)
            client.post(API_PATH + "/setup", json={"code": setup.read_text().strip(),
                                                     "password": password}).raise_for_status()
            client.login(password)
            asyncio.run(_materials(runtime["endpoints"]["gateway"]))
            deadline = time.monotonic() + raw["startup"]["llamaReadyTimeoutSeconds"]
            while not (descriptor := state.read_json(folder / "materials-embedding.json")):
                if time.monotonic() >= deadline:
                    raise TimeoutError("未等到受管嵌入服务完成预热")
                time.sleep(.25)
            settings = EmbeddingSettings(**descriptor)
            workers = _workers(runtime, folder, settings)
            model_presets.verify_embedding(config, models.resolve(), runtime["runId"])
            options = model_presets.options((folder / "materials-embedding.ini").read_text(), EMBEDDING)
            norm = _query(settings)
            main, embedding = (vision_resources.allocation(worker, pci) for worker in workers)
            owner()
            _placement(options, status(client), embedding)
            if _workers(runtime, folder, settings) != workers:
                raise ValueError("查询期间主模型或嵌入子进程已更换")
    if root.parent.exists():
        raise RuntimeError("受管验收临时目录未清理")
    ports = {urlsplit(origin).port for origin in runtime["endpoints"].values()}
    _loopback_ports(list(ports | {settings.port, workers[0][0], workers[1][0]}))
    print(json.dumps(dict(managed=runtime["runId"], cards=pci, mainBytes=main, embeddingBytes=embedding,
                          device=options["device"], requestedLayers=options["n-gpu-layers"], norm=norm,
                          cleaned=True)), flush=True)
