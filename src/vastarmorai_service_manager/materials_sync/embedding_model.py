"""Validate one local embedding preset and place its model on a single device."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path

from vastarmorai_mcp_materials.config import MODEL_NAME, SPECIAL_TOKEN_RESERVE, validate_embedding_options
from vastarmorai_mcp_runtime.paths import checked_path

from ..config import LauncherConfig
from ..preset import PRESET_LINE, render_preset

_LOG = logging.getLogger(__name__)
_MIB = 1024 * 1024
_MARGIN_MIB = 1536
_FIXED = {"embedding": "true", "load-on-startup": "true", "sleep-idle-seconds": "-1", "fit": "off"}
_CAPACITY = {"ctx-size": "16384", "batch-size": "2048", "ubatch-size": "2048", "parallel": "8"}
_OPTIONS = {"model", "mmproj", "pooling", "embd-normalize", "kv-unified", "n-gpu-layers", *_FIXED, *_CAPACITY}
_DEVICE = re.compile(r"([A-Za-z][A-Za-z0-9_.-]*): .*\(([0-9]+) MiB, ([0-9]+) MiB free\)")


@dataclass(frozen=True, slots=True)
class Preset:
    name: str
    model_files: tuple[Path, ...]
    projection_files: tuple[Path, ...]
    options: dict[str, str]
    input_bytes_limit: int

    @property
    def model(self) -> Path:
        return self.model_files[0]

    @property
    def mmproj(self) -> Path | None:
        return self.projection_files[0] if self.projection_files else None

    @property
    def files(self) -> tuple[Path, ...]:
        return self.model_files + self.projection_files


def _weights(path: Path) -> tuple[Path, ...]:
    if not path.is_absolute() or path.suffix.lower() != ".gguf":
        raise ValueError("嵌入模型与投影必须为本地 GGUF 文件")
    # llama_split_path expands the first shard into this exact sequence.
    match = re.fullmatch(r"(.+)-([0-9]{5})-of-([0-9]{5})", path.stem)
    parts: Iterable[Path] = (path,)
    if match:
        prefix, index, count = match.groups()
        if index != "00001" or not 1 <= int(count) <= 65535:
            raise ValueError("嵌入模型必须指定首个 GGUF 分片")
        parts = (path.with_name(f"{prefix}-{i:05d}-of-{count}{path.suffix}") for i in range(1, int(count) + 1))
    files = []
    for part in parts:
        if not part.is_file():
            raise FileNotFoundError(f"缺少嵌入模型或投影文件：{part}")
        if not part.resolve().is_relative_to(path.parent):
            raise ValueError(f"嵌入分片超出模型所在目录：{part}")
        files.append(part)
    return tuple(files)


def read_preset(config: LauncherConfig) -> Preset:
    """Read only path metadata for diagnostics. Never forward unvalidated INI lines."""
    if not config.embedding_models_dir.is_dir():
        raise FileNotFoundError(f"缺少嵌入模型扫描目录：{config.embedding_models_dir}")
    rendered = render_preset(config.embedding_preset, config.models_root, validate_files=False)
    name = ""
    version = False
    supplied = {}
    for number, line in enumerate(rendered.splitlines(), 1):
        line = re.split(r"[#;]", line, maxsplit=1)[0].rstrip()
        if not line:
            continue
        if not name and line.startswith("[") and line.endswith("]") and MODEL_NAME.fullmatch(line[1:-1]):
            name = line[1:-1]
            continue
        match = PRESET_LINE.fullmatch(line)
        if not match:
            raise ValueError(f"嵌入预设只能包含一个有效的模型节，第 {number} 行无效")
        key, value = match[1], match[3]
        if not name and not version and key == "version" and value == "1":
            version = True
            continue
        if not name or key not in _OPTIONS or key in supplied or not value:
            raise ValueError(f"嵌入预设第 {number} 行参数不受支持、重复或为空：{key}")
        supplied[key] = value
    if not name or "model" not in supplied:
        raise ValueError("嵌入预设必须指定一个 model")
    # A same-name subdirectory may silently merge auto-discovered draft/projector files.
    if (config.embedding_models_dir / name).is_dir():
        raise ValueError("嵌入预设名称与扫描目录下的子目录冲突，请更改模型节名称")
    # Accept the old shipped GPU hint for migration, but placement always wins.
    if supplied.pop("n-gpu-layers", "all") != "all" or any(
        supplied.get(key, value) != value for key, value in _FIXED.items()
    ):
        raise ValueError("嵌入预设不能覆盖受管的预载、休眠、嵌入及设备策略")
    model = Path(supplied.pop("model"))
    projection = Path(supplied.pop("mmproj")) if "mmproj" in supplied else None
    options = {**_FIXED, **_CAPACITY, "kv-unified": "true", "embd-normalize": "2", **supplied}
    if options["kv-unified"] not in {"true", "false"} or options.get("pooling") not in {None, "mean", "cls", "last"}:
        raise ValueError("嵌入预设的 kv-unified 或 pooling 参数无效")
    for key in (*_CAPACITY, "embd-normalize"):
        minimum = -1 if key == "embd-normalize" else 1
        if not re.fullmatch(r"-?[0-9]{1,10}", options[key]) or not minimum <= int(options[key]) < 2**31:
            raise ValueError(f"嵌入预设参数无效：{key}")
        options[key] = str(int(options[key]))
    # llama-server clamps the logical batch in embedding mode. Apply that
    # adjustment before passing the same capacities to llama-fit-params.
    batch = min(int(options["batch-size"]), int(options["ubatch-size"]))
    options["batch-size"] = str(batch)
    slot = int(options["ctx-size"])
    if options["kv-unified"] == "false":
        slot //= int(options["parallel"])
    # Budget one UTF-8 byte per token before the worker reports its actual
    # (potentially smaller) training context. Leave room for special tokens.
    input_bytes_limit = min(slot, batch) - SPECIAL_TOKEN_RESERVE
    settings = config.raw["embeddingServer"]
    if input_bytes_limit < settings["inputBytes"]:
        try:
            validate_embedding_options(
                settings["queryTemplate"], settings["documentTemplate"], settings["minSimilarity"],
                input_bytes_limit, effective=True,
            )
        except ValueError as exc:
            raise ValueError("嵌入预设的单槽上下文或批次过小，无法容纳输入模板和正文") from exc
    return Preset(name, _weights(model), _weights(projection) if projection else (), options, input_bytes_limit)


def _file_digest(path: Path, cancelled: Callable[[], bool]) -> str:
    if cancelled():
        raise CancelledError
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError(f"嵌入权重不是 GGUF 文件：{path}")
        digest = hashlib.sha256(b"GGUF")
        while block := stream.read(2 * _MIB):
            if cancelled():
                raise CancelledError
            digest.update(block)
    return digest.hexdigest()


def fingerprint(config: LauncherConfig, preset: Preset, cancelled: Callable[[], bool]) -> str:
    """Content identity is independent of deployment paths, GPU placement and score filtering."""
    settings = config.raw["embeddingServer"]
    weights = [_file_digest(path, cancelled) for path in preset.model_files]
    projections = [_file_digest(path, cancelled) for path in preset.projection_files]
    identity = [preset.name, preset.options, weights, projections,
                settings["queryTemplate"], settings["documentTemplate"], settings["inputBytes"]]
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def clean_environment(env: dict[str, str]) -> dict[str, str]:
    """Keep visibility masks intact for both device discovery and child execution."""
    remove = {"LLAMA_API_KEY", "LLAMA_API_KEY_FILE", "LLAMA_CACHE", "MTMD_BACKEND_DEVICE",
              "HF_TOKEN", "VASTARMORAI_SESSION_LIVE_KEY"}
    return {k: v for k, v in env.items() if not k.upper().startswith("LLAMA_ARG_") and k.upper() not in remove}


def _probe(argv: list[str], cancelled: Callable[[], bool]) -> str:
    if cancelled():
        raise CancelledError
    env = clean_environment(os.environ.copy())
    if getattr(sys, "frozen", False) and os.name != "nt":
        env.pop("LD_LIBRARY_PATH", None)
        if original := env.get("LD_LIBRARY_PATH_ORIG"):
            env["LD_LIBRARY_PATH"] = original
    with tempfile.TemporaryDirectory() as cache:
        env["LLAMA_CACHE"] = cache
        with subprocess.Popen(argv, cwd=Path(argv[0]).parent, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
            deadline = time.monotonic() + 30
            try:
                while True:
                    if cancelled():
                        raise CancelledError
                    if time.monotonic() >= deadline:
                        raise TimeoutError("嵌入设备探测超时")
                    try:
                        output, _ = process.communicate(timeout=0.2)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
            if process.returncode:
                raise ValueError(f"{Path(argv[0]).name} 退出码 {process.returncode}")
            return output.decode("utf-8", errors="replace")


def _estimate(executable: Path, preset: Preset, device: str, cancelled: Callable[[], bool]) -> int:
    fit = executable.with_name("llama-fit-params" + executable.suffix)
    # This tool cannot accept server-only options, including embedding, kv-unified and mmproj.
    argv = [str(fit), "--fit-print", "on", "--offline", "--model", str(preset.model),
            "--device", device, "--split-mode", "none", "--n-gpu-layers", "all"]
    for key in _CAPACITY:
        argv.extend(["--" + key, preset.options[key]])
    rows = [line.split() for line in _probe(argv, cancelled).splitlines() if line.strip()]
    estimates = [row for row in rows if row[0] != "Host"]
    if len(estimates) != 1 or len(estimates[0]) != 4 or estimates[0][0] != device:
        raise ValueError("无法确认目标设备的显存估算")
    values = estimates[0][1:]
    if not all(v.isdecimal() for v in values) or not int(values[0]):
        raise ValueError("无效的显存估算")
    return sum(map(int, values))


def choose_device(config: LauncherConfig, preset: Preset, cancelled: Callable[[], bool]) -> str | None:
    """Try visible devices in descending free-memory order. None always means full CPU."""
    if config.raw["embeddingServer"]["device"] == "cpu":
        return None
    try:
        listing = _probe([str(config.executable), "--list-devices"], cancelled)
        devices = {}
        for line in listing.splitlines():
            if match := _DEVICE.fullmatch(line.strip()):
                device, total, free = match.groups()
                if device in devices or int(free) > int(total):
                    raise ValueError("可用设备列表无效")
                devices[device] = int(free)
        projection = sum(p.stat().st_size for p in preset.projection_files)
        reserve = _MARGIN_MIB + (projection + _MIB - 1) // _MIB
        for device in sorted(devices, key=devices.get, reverse=True):
            if devices[device] <= reserve:
                break
            required = _estimate(config.executable, preset, device, cancelled) + reserve
            _LOG.info("嵌入设备 %s 可用 %d MiB，含预留需 %d MiB", device, devices[device], required)
            if devices[device] >= required:
                return device
        _LOG.info("没有可用显存充足的设备，嵌入服务使用 CPU")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        _LOG.warning("嵌入设备估算失败，使用 CPU：%s", exc)
    return None


def server_args(config: LauncherConfig, preset: Preset, port: int, destination: Path, device: str | None) -> list[str]:
    """Write a fresh managed INI for each GPU or CPU launch, leaving the supplied file intact."""
    values = {"model": preset.model.as_posix(), **preset.options}
    if preset.mmproj:
        values["mmproj"] = preset.mmproj.as_posix()
    offload = "true" if device else "false"
    projection_device = device if preset.mmproj else None
    values.update({
        "device": device or "none", "split-mode": "none", "n-gpu-layers": "all" if device else "0",
        "mmproj-device": projection_device or "none", "mmproj-offload": "true" if projection_device else "false",
        "kv-offload": offload, "op-offload": offload,
    })
    contents = f"version = 1\n\n[{preset.name}]\n" + "".join(f"{k} = {v}\n" for k, v in values.items())
    checked_path(destination).write_text(contents, encoding="utf-8", newline="\n")
    args = [str(config.executable), "--host", "127.0.0.1", "--port", str(port),
            "--models-dir", str(config.embedding_models_dir), "--models-preset", str(destination),
            "--models-max", "1", "--no-models-autoload", "--offline", "--no-ui", "--no-ui-mcp-proxy"]
    if not preset.mmproj:
        args.append("--no-mmproj")
    return args
