"""Validate one local embedding preset and render a fixed placement."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from vastarmorai_mcp_materials.config import (
    MODEL_NAME, SPECIAL_TOKEN_RESERVE, EmbeddingSettings, validate_embedding_options,
)
from vastarmorai_mcp_runtime.paths import checked_path

from ..config import LauncherConfig
from ..preset import PRESET_LINE, render_preset
from .embedding_profile import read_profile

if TYPE_CHECKING:
    from .embedding_placement import Placement

_MIB = 1024 * 1024
_FIXED = {"embedding": "true", "load-on-startup": "true", "sleep-idle-seconds": "-1", "fit": "off"}
_CAPACITY = {"ctx-size": "16384", "batch-size": "2048", "ubatch-size": "2048", "parallel": "8"}
_OPTIONS = {"model", "mmproj", "pooling", "embd-normalize", "kv-unified", "n-gpu-layers", *_FIXED, *_CAPACITY}
_DEVICE = re.compile(r"([A-Za-z][A-Za-z0-9_.-]*): .*\(([0-9]+) MiB, ([0-9]+) MiB free\)")


class WeightsChanged(ValueError):
    """Re-read the preset and re-fit if a shard changed while the worker was loading."""


def _stamp(path: Path) -> tuple[int, ...]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True, slots=True)
class Preset:
    name: str
    model_files: tuple[Path, ...]
    projection_files: tuple[Path, ...]
    options: dict[str, str]
    input_bytes_limit: int
    profile: dict

    def settings(self, port: int, digest: str | tuple[str, str], pid: int, created: float,
                 key: Path) -> EmbeddingSettings:
        full, text = (digest, None) if isinstance(digest, str) else digest
        options = self.profile
        return EmbeddingSettings(
            port, full, pid, created, self.name, str(key), text_digest=text,
            parallel=int(self.options["parallel"]), query_batch_tokens=int(self.options["ctx-size"]),
            query_template=options["queryTemplate"], document_template=options["documentTemplate"],
            image_template=options["imageTemplate"], min_similarity=options["minSimilarity"],
            image_min_similarity=options["imageMinSimilarity"],
            input_bytes=min(options["inputBytes"], self.input_bytes_limit),
            background_timeout_seconds=options["backgroundTimeoutSeconds"],
        )

    @property
    def model(self) -> Path:
        return self.model_files[0]

    @property
    def mmproj(self) -> Path | None:
        return self.projection_files[0] if self.projection_files else None

    @property
    def files(self) -> tuple[Path, ...]:
        return self.model_files + self.projection_files

    def watch_files(self) -> Callable[[], None]:
        before = {path: _stamp(path) for path in self.files}

        def verify() -> None:
            try:
                if any(_stamp(path) != stamp for path, stamp in before.items()):
                    raise WeightsChanged("嵌入权重或投影已更改")
            except OSError as exc:
                raise WeightsChanged("无法复核嵌入权重或投影") from exc

        return verify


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
    settings = read_profile(config.embedding_preset, name)
    if input_bytes_limit < settings["inputBytes"]:
        try:
            validate_embedding_options(
                settings["queryTemplate"], settings["documentTemplate"], settings["minSimilarity"],
                input_bytes_limit, effective=True, image_template=settings["imageTemplate"],
            )
        except ValueError as exc:
            raise ValueError("嵌入预设的单槽上下文或批次过小，无法容纳输入模板和正文") from exc
    return Preset(name, _weights(model), _weights(projection) if projection else (), options, input_bytes_limit, settings)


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


def fingerprint(config: LauncherConfig, preset: Preset, cancelled: Callable[[], bool],
                include_text: bool = False) -> str | tuple[str, str]:
    """Preserve the full content identity. Optionally derive a text identity in the same pass."""
    settings = preset.profile
    verify = preset.watch_files()
    weights = [_file_digest(path, cancelled) for path in preset.model_files]
    projections = [_file_digest(path, cancelled) for path in preset.projection_files]
    verify()

    def identity(projectors: list[str]) -> str:
        fields = [preset.name, preset.options.get("pooling"), preset.options.get("embd-normalize"),
                  weights, projectors, settings["queryTemplate"], settings["documentTemplate"],
                  min(settings["inputBytes"], preset.input_bytes_limit)]
        if projectors:
            fields.append(settings["imageTemplate"])
        return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    full = identity(projections)
    return (full, identity([])) if include_text and projections else full


def clean_environment(env: dict[str, str]) -> dict[str, str]:
    """Keep visibility masks intact for both device discovery and child execution."""
    remove = {"LLAMA_API_KEY", "LLAMA_API_KEY_FILE", "LLAMA_CACHE", "MTMD_BACKEND_DEVICE",
              "HF_TOKEN", "VASTARMORAI_SESSION_LIVE_KEY"}
    return {k: v for k, v in env.items() if not k.upper().startswith("LLAMA_ARG_") and k.upper() not in remove}


def server_args(config: LauncherConfig, preset: Preset, port: int, destination: Path, device: Placement | None) -> list[str]:
    """Write a fresh managed INI for each GPU or CPU launch, leaving the supplied file intact."""
    values = {"model": preset.model.as_posix(), **preset.options}
    if preset.mmproj:
        values["mmproj"] = preset.mmproj.as_posix()
    values.update(device.ini_options() if device else {
        "device": "none", "split-mode": "none", "n-gpu-layers": "0",
        "mmproj-device": "none", "mmproj-offload": "false",
        "kv-offload": "false", "op-offload": "false",
    })
    values["fit"] = "off"
    contents = f"version = 1\n\n[{preset.name}]\n" + "".join(f"{k} = {v}\n" for k, v in values.items())
    checked_path(destination).write_text(contents, encoding="utf-8", newline="\n")
    args = [str(config.executable), "--host", "127.0.0.1", "--port", str(port),
            "--models-preset", str(destination),
            "--models-max", "1", "--metrics", "--no-models-autoload", "--offline", "--no-ui", "--no-ui-mcp-proxy"]
    if not preset.mmproj:
        args.append("--no-mmproj")
    return args
