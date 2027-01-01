from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path
from vastarmorai_mcp_runtime.runtime import ServerSettings

QUERY_TEMPLATE = "task: search result | query: {query}"
DOCUMENT_TEMPLATE = "title: {title} | text: {text}"
IMAGE_TEMPLATE = "{image}"
MIN_SIMILARITY = 0.70
INPUT_BYTES = 2000
MAX_DIMENSIONS = 16384
SPECIAL_TOKEN_RESERVE = 4
MIN_CONTENT_BYTES = 4  # One arbitrary UTF-8 code point.
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_MAX_DESCRIPTOR = 16384


def validate_dimensions(dimensions: int) -> None:
    if type(dimensions) is not int or not 1 <= dimensions <= MAX_DIMENSIONS:
        raise ValueError("嵌入向量维度无效")


def validate_embedding_options(
    query_template: str, document_template: str, min_similarity: float, input_bytes: int,
    *, image_template: str = IMAGE_TEMPLATE, image_min_similarity: float | None = None,
    background_timeout_seconds: int = 2, effective: bool = False,
) -> None:
    """Validate the same literal placeholders in the supervisor and the MCP reader."""
    if type(min_similarity) not in (float, int) or not 0 <= min_similarity <= 1:
        raise ValueError("minSimilarity 必须在 0 至 1 之间")
    if image_min_similarity is not None and (
            type(image_min_similarity) not in (float, int) or not 0 <= image_min_similarity <= 1):
        raise ValueError("imageMinSimilarity 必须在 0 至 1 之间")
    if type(background_timeout_seconds) is not int or not 1 <= background_timeout_seconds <= 60:
        raise ValueError("backgroundTimeoutSeconds 必须是 1 至 60 之间的整数")
    # A small batch or context may lower the runtime limit below the config minimum.
    minimum = MIN_CONTENT_BYTES if effective else 128
    if type(input_bytes) is not int or not minimum <= input_bytes <= 8192:
        raise ValueError(f"inputBytes 必须是 {minimum} 至 8192 之间的整数")
    for name, template, required in (("queryTemplate", query_template, "{query}"),
                                     ("documentTemplate", document_template, "{text}"),
                                     ("imageTemplate", image_template, "{image}")):
        if not isinstance(template, str) or len(template) > 512 or template.count(required) != 1:
            raise ValueError(f"{name} 最多 512 个字符，必须包含一个 {required}")
        fixed = template.replace(required, "")
        if required == "{text}" and template.count("{title}") == 1:
            fixed = fixed.replace("{title}", "", 1)
        if re.search(r"[{}\x00]", fixed):
            raise ValueError(f"{name} 包含无效占位符或字符")
        if len(fixed.encode()) + (0 if required == "{image}" else MIN_CONTENT_BYTES) > input_bytes:
            raise ValueError(f"{name} 超出 inputBytes 的输入预算")


@dataclass(frozen=True, slots=True)
class EmbeddingSettings:
    port: int
    digest: str
    pid: int
    started: float
    model: str
    api_key_file: str
    dimensions: int | None = None  # Only the initial runtime probe may infer the width.
    query_template: str = QUERY_TEMPLATE
    document_template: str = DOCUMENT_TEMPLATE
    min_similarity: float = MIN_SIMILARITY
    input_bytes: int = INPUT_BYTES
    vision: bool = False  # Detected from the resident worker, not from a filename.
    text_digest: str | None = None  # Omitted for older descriptors and unprojected models.
    image_template: str = IMAGE_TEMPLATE
    image_min_similarity: float | None = None
    background_timeout_seconds: int = 2
    parallel: int | None = None  # Live model capacity, independent of the vector cache key.
    query_batch_tokens: int | None = None
    worker_port: int | None = None
    worker_pid: int | None = None
    worker_started: float | None = None

    @property
    def image_threshold(self) -> float:
        return self.min_similarity if self.image_min_similarity is None else self.image_min_similarity

    def __post_init__(self) -> None:
        if (type(self.vision) is not bool or type(self.port) is not int or not 0 < self.port < 65536
                or not isinstance(self.digest, str) or not re.fullmatch("[0-9a-f]{64}", self.digest)
                or self.text_digest is not None and (
                    not isinstance(self.text_digest, str) or not re.fullmatch("[0-9a-f]{64}", self.text_digest))
                or not isinstance(self.model, str) or not MODEL_NAME.fullmatch(self.model)
                or type(self.pid) is not int or self.pid <= 0
                or type(self.started) not in (float, int) or not 0 < self.started <= sys.float_info.max):
            raise ValueError("无效的受管嵌入服务身份")
        if any(v is not None for v in (self.worker_port, self.worker_pid, self.worker_started)) and (
                type(self.worker_port) is not int or not 0 < self.worker_port < 65536 or self.worker_port == self.port
                or type(self.worker_pid) is not int or self.worker_pid <= 0 or self.worker_pid == self.pid
                or type(self.worker_started) not in (float, int)
                or not self.started <= self.worker_started <= sys.float_info.max):
            raise ValueError("无效的驻留嵌入模型进程身份")
        key = Path(self.api_key_file) if isinstance(self.api_key_file, str) else Path()
        if (not key.is_absolute() or ".." in key.parts
                or not re.fullmatch(r"materials-embedding-[a-f0-9]{16}\.key", key.name)):
            raise ValueError("嵌入服务密钥文件路径无效")
        if self.dimensions is not None:
            validate_dimensions(self.dimensions)
        if self.parallel is not None and (type(self.parallel) is not int or not 1 <= self.parallel < 2**31):
            raise ValueError("受管嵌入模型槽数无效")
        if self.query_batch_tokens is not None and (
                type(self.query_batch_tokens) is not int or not 1 <= self.query_batch_tokens < 2**31):
            raise ValueError("受管嵌入查询上下文预算无效")
        validate_embedding_options(
            self.query_template, self.document_template, self.min_similarity, self.input_bytes, effective=True,
            image_template=self.image_template, image_min_similarity=self.image_min_similarity,
            background_timeout_seconds=self.background_timeout_seconds,
        )


@dataclass(frozen=True, slots=True)
class MaterialSettings:
    root: Path
    default_limit: int
    max_limit: int
    per_result_character_limit: int
    total_character_limit: int
    database: Path | None = None
    embedding: EmbeddingSettings | None = None
    embedding_state: Path | None = None


def current_embedding(settings: MaterialSettings) -> EmbeddingSettings | None:
    """Resolve each supervised generation independently of MCP startup or restart."""
    if settings.embedding_state is None:
        return settings.embedding if settings.embedding and settings.embedding.dimensions else None
    try:
        with checked_path(settings.embedding_state).open("rb") as stream:
            raw = stream.read(_MAX_DESCRIPTOR + 1)
        if len(raw) > _MAX_DESCRIPTOR:
            return None
        identity = json.loads(raw)
        if identity:
            service = EmbeddingSettings(**identity)
            if (service.dimensions is not None
                    and ordinary_path(Path(service.api_key_file).parent) == ordinary_path(settings.embedding_state.parent)):
                return service
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        pass  # A revoked or unreadable descriptor disables only semantic expansion.
    return None


@dataclass(frozen=True, slots=True)
class AppConfig:
    path: Path
    protocol_version: str
    server: ServerSettings
    materials: MaterialSettings


def material_io_path(path: Path) -> Path:
    """Use extended Windows paths while walking even a short root's long descendants."""
    if os.name != "nt":
        return path
    absolute = os.path.abspath(path)
    if absolute.startswith(("\\\\?\\", "\\\\.\\")):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise ValueError(f"Configuration file does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Configuration root must be an object: {path}")
    return value


def _validate_json(instance: dict[str, Any], schema_path: Path) -> None:
    schema = _read_json(schema_path)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(instance), key=lambda item: list(item.path))
    if errors:
        details = " | ".join(error.message for error in errors)
        raise ValueError(f"Configuration does not match {schema_path.name}: {details}")


def load_server_config(
    path: str | Path, *, database: Path | None = None, embedding: EmbeddingSettings | None = None,
    embedding_state: Path | None = None,
) -> AppConfig:
    config_path = Path(path).resolve()
    raw = _read_json(config_path)
    schema_name = "vastarmorai-mcp-materials.schema.json"
    schema_path = config_path.with_name(schema_name)
    if not schema_path.is_file():
        if getattr(sys, "frozen", False):
            schema_path = Path(sys._MEIPASS) / schema_name
        else:
            schema_path = Path(__file__).with_name(schema_name)
            if not schema_path.is_file():
                schema_path = Path(__file__).resolve().parents[2] / schema_name
    _validate_json(raw, schema_path)

    server = ServerSettings.from_config(raw["server"])
    materials = raw["materials"]
    if materials["defaultLimit"] > materials["maxLimit"]:
        raise ValueError("materials.defaultLimit must not exceed materials.maxLimit")

    root_value = Path(materials["root"])
    if not root_value.is_absolute():
        root_value = config_path.parent / root_value
    material_root = root_value.resolve()
    if database is None and not material_io_path(material_root).is_dir():
        raise ValueError(f"Materials root does not exist or is not a directory: {material_root}")

    return AppConfig(
        path=config_path,
        protocol_version=raw["protocolVersion"],
        server=server,
        materials=MaterialSettings(
            root=material_root,
            default_limit=int(materials["defaultLimit"]),
            max_limit=int(materials["maxLimit"]),
            per_result_character_limit=int(materials["perResultCharacterLimit"]),
            total_character_limit=int(materials["totalCharacterLimit"]),
            database=database,
            embedding=embedding,
            embedding_state=embedding_state,
        ),
    )
