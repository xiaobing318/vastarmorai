"""Pair a local embedding INI with a profile validated by the shipped schema."""

from __future__ import annotations

import sys
from pathlib import Path

from jsonschema import Draft202012Validator
from vastarmorai_mcp_materials.config import validate_embedding_options

from ..config import read_json


def _schema_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "embedding.schema.json"
    package = Path(__file__).resolve().parents[1]
    packaged = package / "embedding.schema.json"
    return packaged if packaged.is_file() else package.parents[1] / "configure/embedding.schema.json"


def validate_profile(raw: dict, model: str) -> dict:
    """Ignore editor metadata when deriving the effective retrieval settings."""
    validator = Draft202012Validator(read_json(_schema_path()))
    for error in validator.iter_errors(raw):
        if error.validator == "required":
            missing = [key for key in error.validator_value if key not in raw]
            raise ValueError(f"检索配置缺少必填字段 {'、'.join(missing)}")
        field = ".".join(map(str, error.path)) or "检索配置"
        raise ValueError(f"{field} 未通过校验（{error.validator}）")
    if raw["model"] != model:
        raise ValueError(f"检索配置的 model 必须与嵌入预设节名 {model} 一致")
    profile = raw.copy()
    profile.pop("$schema", None)
    profile.setdefault("imageMinSimilarity", profile["minSimilarity"])
    # JSON Schema accepts integral values written with a decimal point.
    for field in ("inputBytes", "backgroundTimeoutSeconds"):
        profile[field] = int(profile[field])
    validate_embedding_options(
        profile["queryTemplate"], profile["documentTemplate"], profile["minSimilarity"], profile["inputBytes"],
        image_template=profile["imageTemplate"], image_min_similarity=profile["imageMinSimilarity"],
        background_timeout_seconds=profile["backgroundTimeoutSeconds"],
    )
    return profile


def read_profile(path: Path, model: str) -> dict:
    profile = path.with_suffix(".embedding.json")
    try:
        if not profile.is_file():
            raise ValueError("找不到检索配置文件")
        return validate_profile(read_json(profile), model)
    except (ValueError, RecursionError, OSError) as exc:
        raise ValueError(f"无法使用检索配置 {profile}（{exc}）") from exc
