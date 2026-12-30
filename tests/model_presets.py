"""Pin an isolated acceptance run to one checkout preset and its resident llama worker."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.parse import urlsplit

import httpx
import psutil

from tests import frozen_smoke as smoke
from vastarmorai_mcp_runtime.paths import checked_path
from vastarmorai_service_manager import processes
from vastarmorai_service_manager.analytics_sampler import loaded_workers
from vastarmorai_service_manager.materials_sync.embedding_model import _weights
from vastarmorai_service_manager.materials_sync.vision_model import preset_name
from vastarmorai_service_manager.preset import PRESET_LINE, portable_preset, render_preset


_DEFAULTS = json.loads((smoke.PROJECT / "vastarmorai.json").read_bytes())
DEFAULT = Path(_DEFAULTS["llamaServer"]["modelsPreset"]).stem
EMBEDDING = Path(_DEFAULTS["embeddingServer"]["modelsPreset"]).stem
EMBEDDING_DIMENSIONS = {"Qwen3-VL-Embedding-8B": 4096, "embeddinggemma-2": 768}
_PATHS = ("model", "mmproj", "spec-draft-model")
_REPORT_FIELDS = {
    "load-on-startup", "sleep-idle-seconds", "spec-type", "spec-draft-n-max", "spec-draft-ngl",
    "n-gpu-layers", "split-mode", "parallel", "kv-unified", "ctx-size", "batch-size", "ubatch-size",
    "fit", "fit-target", "flash-attn", "jinja",
}
_ALIASES = {
    "m": "model", "mm": "mmproj", "c": "ctx-size", "np": "parallel", "b": "batch-size", "ub": "ubatch-size",
    "ngl": "n-gpu-layers", "gpu-layers": "n-gpu-layers", "sm": "split-mode", "kvu": "kv-unified",
    "fa": "flash-attn", "md": "spec-draft-model", "model-draft": "spec-draft-model",
    "gpu-layers-draft": "spec-draft-ngl", "n-gpu-layers-draft": "spec-draft-ngl", "ngld": "spec-draft-ngl",
    "embeddings": "embedding", "dev": "device", "mmdev": "mmproj-device", "kvo": "kv-offload",
    "ts": "tensor-split", "fitt": "fit-target",
}


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=DEFAULT, help="configure 下的单模型预设名称，省略 .ini")
    parser.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()),
                        help="本次隔离服务和安装包解压使用的绝对目录")


def reference(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("模型名称必须是单个预设名称")
    return checked_path(smoke.PROJECT / "configure" / (name + ".ini"))


def packaged(config: Path, name: str) -> Path:
    original = reference(name)
    copy = checked_path(config.parent / "configure" / original.name)
    if copy.read_text(encoding="utf-8-sig") != portable_preset(original).replace("\r\n", "\n"):
        raise ValueError(f"安装包预设与候选预设不一致 {name}")
    if name in EMBEDDING_DIMENSIONS:
        local = checked_path(copy.with_suffix(".embedding.json"))
        if json.loads(local.read_bytes()) != json.loads(original.with_suffix(".embedding.json").read_bytes()):
            raise ValueError(f"安装包嵌入模板与候选模板不一致 {name}")
    return original


def options(settings: str, name: str) -> dict[str, str]:
    if preset_name(settings) != name:
        raise ValueError(f"预设必须只包含所选模型 {name}")
    result = {}
    for raw in settings.splitlines():
        line = re.split(r"[#;]", raw, maxsplit=1)[0].strip()
        if not line or line == f"[{name}]":
            continue
        match = PRESET_LINE.fullmatch(line)
        if not match or not match[3] or match[1] in result:
            raise ValueError(f"{name} 预设参数重复或缺失")
        result[match[1]] = match[3]
    if result.pop("version", "") != "1" or "model" not in result:
        raise ValueError(f"{name} 缺少版本或模型文件")
    return result


def expected(source: Path, root: Path, name: str) -> dict[str, str]:
    """Expand every declared GGUF, including a projector and an optional external draft."""
    portable_preset(source)
    values = options(render_preset(source, root), name)
    for field in _PATHS:
        if field in values:
            for part in _weights(Path(values[field])):
                with part.open("rb") as stream:
                    if stream.read(4) != b"GGUF":
                        raise ValueError(f"权重文件不是 GGUF {part}")
    return values


def preflight(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    name = args.model
    try:
        if getattr(args, "cli", None):
            args.cli = checked_path(args.cli.absolute())
            if not args.cli.is_file() or not os.access(args.cli, os.X_OK):
                raise ValueError("--cli 需要可执行的本地启动器")
        if not checked_path(args.work_root).is_dir():
            raise ValueError("--work-root 需要已存在、无链接的绝对目录")
        args.llama_install = args.llama_install.resolve()
        args.models_root = args.models_root.resolve()
        binary = args.llama_install / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server")
        if not binary.is_file() or not args.models_root.is_dir():
            raise ValueError(f"请核对 --llama-install 和 --models-root，缺少 {binary} 或模型目录")
        for name in (args.model, getattr(args, "switch_model", None)):
            if name is not None:
                if name in EMBEDDING_DIMENSIONS:
                    raise ValueError("嵌入预设不能作为聊天模型")
                expected(reference(name), args.models_root, name)
        if getattr(args, "hybrid", False):
            name = EMBEDDING
            expected(reference(name), args.models_root, name)
            if getattr(args, "switch_embedding", False):
                name = "embeddinggemma-2"
                expected(reference(name), args.models_root, name)
    except (OSError, ValueError) as exc:
        parser.error(f"{name} 未验证，{exc}")


def verify_args(command: list[str], values: dict[str, str]) -> None:
    """Compare only known flags. Never include argv, API keys or a model's template in diagnostics."""
    wanted = {k: v for k, v in values.items() if k != "load-on-startup"}
    actual = {}
    for i, token in enumerate(command):
        if not token.startswith("-"):
            continue
        flag, sep, value = token.lstrip("-").partition("=")
        flag = flag.replace("_", "-")
        negative = flag.startswith("no-")
        flag = flag.removeprefix("no-")
        field = _ALIASES.get(flag, flag)
        if field not in wanted and field not in (*_PATHS, "spec-type", "spec-draft-ngl", "spec-draft-n-max"):
            continue
        if field in actual or field not in wanted:
            raise ValueError(f"模型进程存在额外或重复参数 {field}")
        if negative and (sep or wanted[field] not in ("true", "false")):
            raise ValueError(f"模型进程与预设参数不符 {field}")
        if not sep:
            if wanted[field] in ("true", "false"):
                value = "false" if negative else "true"
            elif i + 1 < len(command):
                value = command[i + 1]
        actual[field] = value
    for field, value in wanted.items():
        if actual.get(field) != value:
            raise ValueError(f"模型进程与预设参数不符 {field}")


def verify_props(props: dict, name: str, values: dict[str, str]) -> None:
    context = int(values["ctx-size"])
    slots = int(values["parallel"])
    if values["kv-unified"] == "false":
        context //= slots
    if (props.get("model_alias") != name or props.get("model_path") != values["model"]
            or props.get("total_slots") != slots or props.get("default_generation_settings", {}).get("n_ctx") != context
            or "mmproj" in values and props.get("modalities", {}).get("vision") is not True):
        raise ValueError(f"{name} 实际模型、投影、上下文或槽数与预设不符")


def verify_chat(runtime: dict, name: str, source: Path, root: Path, rendered: Path, key: str,
                timeout: int) -> tuple[int, float]:
    """The router can become ready before preload finishes. Only accept the owned, resident worker."""
    values = expected(source, root, name)
    if options(checked_path(rendered).read_text(encoding="utf-8-sig"), name) != values:
        raise ValueError(f"实际运行的 {name} 模型或参数与候选预设不同")
    router = runtime["processes"]["llama"]
    origin = runtime["endpoints"]["llama"]
    port = urlsplit(origin).port
    if (origin != f"http://127.0.0.1:{port}" or not port
            or processes.listener_ownership("127.0.0.1", port, router, expected_pid=router["pid"]) != "owned"):
        raise ValueError("无法确认私有模型路由器归属")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    deadline = time.monotonic() + timeout
    with httpx.Client(base_url=origin, headers=headers, timeout=10, trust_env=False) as client:
        while True:
            listing = client.get("/models").raise_for_status().json()
            workers = loaded_workers(router, port, listing)
            if workers:
                if workers.keys() != {name}:
                    raise ValueError("驻留模型与所选预设不同")
                _, pid, created = workers[name]
                break
            if any(row["status"].get("failed") for row in listing["data"]):
                raise RuntimeError(f"{name} 预载失败")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"未等到 {name} 预载完成")
            time.sleep(.5)
        worker = psutil.Process(pid)
        if worker.create_time() != created:
            raise ValueError("模型子进程已更换")
        verify_args(worker.cmdline(), values)
        props = client.get("/props", params={"model": name, "autoload": "false"}).raise_for_status().json()
        verify_props(props, name, values)
        if not worker.is_running():
            raise ValueError("模型子进程已退出")
    files = {k: [part.name for part in _weights(Path(values[k]))] for k in _PATHS if k in values}
    tuning = {k: v for k, v in values.items() if k in _REPORT_FIELDS}
    print(json.dumps(dict(run=runtime["runId"], model=name, preset=source.name, workerPid=pid,
                          files=files, verifiedParameters=tuning), ensure_ascii=False), flush=True)
    return pid, created


def environment(profile: Path) -> dict[str, str]:
    """Allow only loader, locale and accelerator settings into a private deployment."""
    keep = {
        "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "LD_LIBRARY_PATH", "OMP_NUM_THREADS",
        "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "CUDA_VISIBLE_DEVICES",
        "GGML_VK_VISIBLE_DEVICES", "ROCM_PATH", "HIP_PATH", "HSA_OVERRIDE_GFX_VERSION",
        "HSA_ENABLE_SDMA", "HSA_XNACK", "HIP_FORCE_DEV_KERNARG", "MTMD_BACKEND_DEVICE",
        "SYSTEMROOT", "WINDIR", "PATHEXT", "COMSPEC",
    }
    return smoke.profile_environment(profile) | {k: os.environ[k] for k in keep if k in os.environ}


def _supervisor(config: Path, runtime: dict, profile: Path) -> None:
    from tests import materials_watch

    root = checked_path(config).parents[2]
    marker = checked_path(root.parent / ".vastarmorai-test")
    if profile != root / "profile" or not materials_watch._owned(runtime, config, marker.stat().st_mtime):
        raise ValueError("验收服务管理进程与私有配置不符")


def owned_runtime(config: Path, runtime: dict, profile: Path) -> None:
    _supervisor(config, runtime, profile)
    for name, owner in (("admin", runtime["supervisor"]), ("gateway", runtime["processes"]["gateway"])):
        origin = runtime["endpoints"][name]
        port = urlsplit(origin).port
        if (not port or origin != f"http://127.0.0.1:{port}"
                or processes.listener_ownership("127.0.0.1", port, owner) != "owned"):
            raise ValueError(f"无法确认本次验收服务 {name} 端口归属")


def stop_private(config: Path, profile: Path, tracked: dict, stop) -> None:
    """Use normal shutdown only. A stale state file must never authorize killing a process."""
    from vastarmorai_service_manager import state

    current = state.read_state(state.state_dir(config, base=config.parent.parent / "state"))
    if current:
        run = current["runId"]
        if tracked and (run not in tracked or any(
                current["supervisor"][key] != tracked[run]["supervisor"][key]
                for key in ("pid", "createTime", "executablePath"))):
            raise ValueError("运行实例已变化，无法确认验收停机目标")
        _supervisor(config, current, profile)
        smoke.remember_runtime(current, tracked)
        stop(run)
    smoke.require_stopped(list(tracked.values()))


def verify_placement(rendered: dict[str, str], values: dict[str, str], mode: str) -> None:
    """A GPU request can fall back to CPU, but a CPU request must never offload."""
    device = rendered.get("device", "")
    if device == "none":
        placement = {"device": "none", "split-mode": "none", "n-gpu-layers": "0", "mmproj-device": "none",
                     "mmproj-offload": "false", "kv-offload": "false", "op-offload": "false"}
    else:
        devices = device.split(",")
        projector = rendered.get("mmproj-device", "")
        layers = rendered.get("n-gpu-layers", "")
        split = rendered.get("tensor-split", "").split(",")
        if (mode != "gpu" or not all(re.fullmatch("ROCm[0-9]+", card) for card in devices)
                or len(set(devices)) != len(devices) or not re.fullmatch("none|ROCm[0-9]+", projector)
                or not re.fullmatch(r"all|[1-9][0-9]*", layers)
                or len(split) != len(devices) or not all(re.fullmatch("[0-9]+", s) for s in split)
                or not any(map(int, split))):
            raise ValueError("嵌入服务设备、投影或分层配置无效")
        placement = {"device": device, "split-mode": "layer" if len(devices) > 1 else "none",
                     "n-gpu-layers": layers, "tensor-split": ",".join(split), "mmproj-device": projector,
                     "mmproj-offload": "false" if projector == "none" else "true",
                     "kv-offload": "true", "op-offload": "true"}
    if rendered != values | {"fit": "off"} | placement:
        raise ValueError("嵌入服务参数与候选预设不同")


def verify_embedding(config: Path, root: Path, run: str) -> None:
    """Check the selected embedding weights, projector and worker before retiring a hybrid run."""
    from vastarmorai_mcp_materials.config import EmbeddingSettings
    from vastarmorai_mcp_materials.embedding_client import router_request
    from vastarmorai_service_manager import state
    from vastarmorai_service_manager.materials_sync.embedding_profile import read_profile

    selected = state.read_json(config)["embeddingServer"]
    name = Path(selected["modelsPreset"]).stem
    if name not in EMBEDDING_DIMENSIONS:
        raise ValueError("验收不包含该嵌入预设")
    source = packaged(config, name)
    profile = read_profile(source, name)
    directory = state.state_dir(config, base=config.parent.parent / "state")
    runtime = state.read_state(directory)
    if not runtime or runtime["configPath"] != str(config) or runtime["runId"] != run:
        raise ValueError("验收期间嵌入服务所属实例已更换")
    router = runtime["processes"]["embedding"]
    folder = directory / run
    settings = EmbeddingSettings(**state.read_json(folder / "materials-embedding.json"))
    if (settings.model != name or settings.pid != router["pid"] or settings.started != router["createTime"]
            or checked_path(Path(settings.api_key_file)).parent != folder
            or not settings.vision or settings.dimensions != EMBEDDING_DIMENSIONS[name]
            or settings.query_template != profile["queryTemplate"]
            or settings.document_template != profile["documentTemplate"]
            or settings.image_template != profile["imageTemplate"] or settings.input_bytes != profile["inputBytes"]
            or settings.min_similarity != profile["minSimilarity"]
            or settings.image_threshold != profile["imageMinSimilarity"]
            or settings.background_timeout_seconds != profile["backgroundTimeoutSeconds"]):
        raise ValueError("嵌入服务的模型、模板、投影、向量维数或身份不符")
    values = expected(source, root, name)
    rendered = options(checked_path(folder / "materials-embedding.ini").read_text(encoding="utf-8-sig"), name)
    verify_placement(rendered, values, selected["device"])
    listing = router_request(settings, "GET", "/models", timeout=5)
    workers = loaded_workers(router, settings.port, listing, private=True)
    if workers.keys() != {name}:
        raise ValueError("嵌入服务未驻留所选模型")
    _, pid, created = workers[name]
    worker = psutil.Process(pid)
    if worker.create_time() != created:
        raise ValueError("嵌入模型子进程已更换")
    verify_args(worker.cmdline(), rendered)
    print(json.dumps(dict(run=run, embedding=settings.model, workerPid=pid, dimensions=settings.dimensions,
                          device=rendered["device"], files=[Path(values[k]).name for k in ("model", "mmproj")],
                          context=int(values["ctx-size"]), slots=int(values["parallel"]))), flush=True)
