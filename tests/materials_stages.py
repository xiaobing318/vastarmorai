"""Independent oracle for the four native reasoning selections in the live profile."""

from __future__ import annotations

from collections.abc import Mapping

FIELDS = {"validity": "validityEffort", "understand": "reasoningEffort",
          "verify": "reviewEffort", "public_review": "previewEffort"}
_AUTO = dict.fromkeys(FIELDS, "auto")
_ALIASES = {"align": "verify", "ocr": "understand", "synthesize": "understand", "diff": "understand"}


def stage(purpose: str) -> str:
    result = _ALIASES.get(purpose, purpose)
    assert result in FIELDS or result == "confirm", f"未识别的后台推理阶段 {purpose}"
    return result


def selections(value: str | Mapping[str, str]) -> dict[str, str]:
    if isinstance(value, str):
        return {**_AUTO, "understand": value}
    assert value.keys() == FIELDS.keys()
    return dict(value)


def effective(levels: list[str], requested: str | Mapping[str, str]) -> dict[str, str]:
    """Keep this calculation independent of the settings resolver being tested."""
    result = selections(requested)
    for purpose, level in result.items():
        assert level == "auto" or level in levels, "手选档位未获模型支持"
        if level == "auto":
            if purpose == "validity":
                result[purpose] = "low" if "low" in levels else next(iter(levels), "")
            else:
                result[purpose] = levels[-1] if levels else ""
    return result


def outbound(levels: list[str], requested: str | Mapping[str, str]) -> dict[str, str]:
    resolved = effective(levels, requested)
    resolved["confirm"] = levels[-1] if levels else ""
    return {k: level or "webui-max" for k, level in resolved.items()}


def settings(requested: str | Mapping[str, str], identity: str) -> dict[str, str]:
    result = {FIELDS[k]: v for k, v in selections(requested).items()}
    result["reasoningModel"] = identity if any(v != "auto" for v in result.values()) else ""
    return result


def mixed(levels: list[str]) -> dict[str, str]:
    if not levels:
        return _AUTO.copy()
    return {"validity": levels[-1], "understand": levels[0], "verify": levels[-1], "public_review": levels[0]}
