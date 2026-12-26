"""Resolve only native template levels, independently of completed document identities."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from hashlib import sha256
import re


FIELDS = {
    "validity": "validityEffort",
    "understand": "reasoningEffort",
    "verify": "reviewEffort",
    "public_review": "previewEffort",
}


def stage(purpose: str) -> str:
    """Map a request to its preference. Empty-page confirmation always uses the highest level."""
    if purpose in FIELDS or purpose == "confirm":
        return purpose
    if purpose == "align":
        return "verify"
    if purpose in ("", "ocr", "synthesize", "diff"):
        return "understand"
    raise ValueError("未知的资料推理阶段")


def saved(settings: dict) -> dict[str, str]:
    return {name: settings.get(field, "auto") for name, field in FIELDS.items()}


def has_manual(settings: dict) -> bool:
    return any(settings.get(field, "auto") != "auto" for field in FIELDS.values())


def invalid(settings: dict, identity: str, levels: Sequence[str]) -> dict[str, str]:
    """Return the exact saved values to compare before clearing unsupported preferences."""
    replaced = settings.get("reasoningModel") != identity
    return {FIELDS[name]: value for name, value in saved(settings).items()
            if value != "auto" and (replaced or value not in levels)}


def effective(settings: dict, levels: Sequence[str]) -> dict[str, str]:
    """Resolve the current model's ordered levels. An empty string omits reasoning_effort."""
    if not levels:
        return dict.fromkeys(FIELDS, "")
    result = dict.fromkeys(FIELDS, levels[-1])
    result["validity"] = "low" if "low" in levels else levels[0]
    result.update((name, value) for name, value in saved(settings).items() if value in levels)
    return result


def levels(props: dict) -> tuple[str, ...]:
    """The template has already merged equivalent renders. Keep its order."""
    if (not isinstance(props, dict) or props.get("role") == "router" or props.get("is_sleeping")
            or "error" in props):
        raise ValueError("模型属性无效")
    if "chat_template_caps" not in props:
        # Older llama.cpp workers advertise no native levels.
        if isinstance(props.get("default_generation_settings"), dict) and props.get("model_alias"):
            return ()
        raise ValueError("缺少模型属性")
    caps = props["chat_template_caps"]
    if not isinstance(caps, dict):
        raise ValueError("模板能力无效")
    supported = caps.get("reasoning_effort_levels", [])
    rejected = caps.get("reasoning_effort_rejected", [])
    for values in (supported, rejected):
        if (not isinstance(values, list) or len(values) > 128
                or any(not isinstance(v, str) or not re.fullmatch("[a-z0-9_-]{1,32}", v) for v in values)):
            raise ValueError("推理档位无效")
    disabled = {"none", "off", "default", "disabled", "auto", *rejected}
    return tuple(v for v in dict.fromkeys(supported) if v not in disabled)


def execution(identities: dict[str, str], level: str, *, purpose: str = "") -> dict[str, str]:
    """Bind each execution to its purpose and effort. Empty purpose matches historical copies."""
    result = identities.copy()
    suffix = f":stage:{purpose}:reasoning:{level}" if purpose else ":reasoning:" + level
    channels = ("text", "visual", "transcription") if purpose else ("text", "visual")
    for key in channels:
        if result.get(key):
            result[key] = sha256((result[key] + suffix).encode()).hexdigest()
    return result


def compatible(identities: dict[str, str], levels: Iterable[str] = ()) -> tuple[dict[str, str], ...]:
    """Match old automatic hashes even when this worker advertises different levels."""
    # Historical llama.cpp probes from common/jinja/caps.cpp. Never offer these
    # values as choices unless the running worker actually advertises them.
    historical = ("", "minimal", "low", "medium", "high", "xhigh", "max")
    return (identities, *(execution(identities, level) for level in dict.fromkeys((*historical, *levels))))
