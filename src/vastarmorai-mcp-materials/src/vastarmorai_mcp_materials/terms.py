"""Shared spelling and product identity rules for source documents and queries."""
from __future__ import annotations

import re
import unicodedata


_MODEL_FIELD_LABELS = frozenset(
    {
        "型号",
        "产品型号",
        "产品编号",
        "产品编码",
        "显卡型号",
        "model",
        "model number",
        "part number",
        "sku",
    }
)
_COLOR_FIELD_LABELS = frozenset({"颜色", "外观颜色", "color", "colour"})
_CAPACITY_FIELD_LABELS = frozenset({"显存大小", "显存容量", "显存配置", "vram", "memory size", "memory capacity"})
_URL = re.compile(r"https?://[^\s<>\[\]()]+", re.IGNORECASE)
_SKU = re.compile(r"(?<![a-z0-9])(?:ah-[a-z0-9]+(?:-[a-z0-9]+)*|vst\d[a-z0-9]+)(?![a-z0-9])")
_GPU = re.compile(r"(?<![a-z0-9])(rx|rtx|gtx)[\s-]*(\d{3,4})[\s-]*(xtx|xt|gre)?(?![a-z0-9])")
_GPU_WITH_ATTACHED_MODIFIER = re.compile(
    r"(?<![a-z0-9_-])((?:rx|rtx|gtx)[\s-]*\d{3,4}[\s-]*(?:xtx|xt|gre)?"
    r"|[5-9]\d{3}[\s-]*(?:xtx|xt|gre)|r[\s-]*\d{4})"
    r"(?=(?:lp|pro|ultra)?\d{1,3}\s*g(?:b)?(?![a-z0-9])|(?:lp|pro|ultra)(?![a-z0-9]))"
)
_VARIANT_WITH_CAPACITY = re.compile(r"(?<![a-z0-9_-])(lp|pro|ultra)(?=\d{1,3}\s*g(?:b)?(?![a-z0-9]))")
_COMPACT_GPU = re.compile(r"(?<![a-z0-9])([5-9]\d{3})[\s-]*(xtx|xt|gre)(?![a-z0-9])")
_PRO_GPU = re.compile(r"(?<![a-z0-9])r[\s-]*(\d{4})(?![a-z0-9])")
_BOARD_SERIES = re.compile(r"超合金|合金|星空|探索")
_BOARD_EDITION = re.compile(r"升级版|(?<![a-z0-9])(?:lp|pro|ultra)(?![a-z0-9])")
_ENGLISH_SERIES = re.compile(r"(?<![a-z0-9_-])(super\s*alloy|alloy|starry\s*sky|explorer)(?![a-z0-9_-])")
_SERIES_NAMES = {"superalloy": "超合金", "alloy": "合金", "starrysky": "星空", "explorer": "探索"}
_COLOR = re.compile(r"[白黑红蓝绿银金粉紫]色")
_CAPACITY = re.compile(r"(?<![a-z0-9])(\d{1,3})\s*g(?:b)?(?![a-z0-9]|\s*/\s*[a-z])")
_DRIVER_VERSION = re.compile(r"(?<![\d.])\d{2}\.\d{1,2}\.\d{1,2}(?![\d.])")
_ALIASES = {
    "使用说明书": "使用说明",
    "使用手册": "使用说明",
    "说明书": "使用说明",
    "手册": "使用说明",
    "保修": "质保",
}
# One longest-first pass keeps an alias from rewriting the canonical text of
# another alias (for example 使用手册 must not become 使用使用说明).
_ALIAS_PATTERN = re.compile("|".join(re.escape(alias) for alias in sorted(_ALIASES, key=len, reverse=True)))


def _normalise(value: str) -> str:
    text = value.replace("™", " ").replace("®", " ")
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split())


def _search_text(value: str) -> str:
    text = _normalise(_URL.sub(" ", value))
    # Insert a boundary only for a complete GPU token followed by a board modifier.
    # The leading guard keeps hyphenated SKU components intact.
    text = _GPU_WITH_ATTACHED_MODIFIER.sub(r"\1 ", text)
    text = _VARIANT_WITH_CAPACITY.sub(r"\1 ", text)
    text = _ENGLISH_SERIES.sub(lambda match: _SERIES_NAMES[match[1].replace(" ", "")], text)
    text = _COMPACT_GPU.sub(
        lambda match: match[0] if re.search(r"(?:rx|rtx|gtx)[\s-]*$", text[:match.start()])
        else f"rx {match[1]} {match[2]}",
        text,
    )
    text = _GPU.sub(lambda match: " ".join(part for part in match.groups() if part), text)
    return _ALIAS_PATTERN.sub(lambda match: _ALIASES[match[0]], text)


def _identities(text: str) -> tuple[frozenset[str], frozenset[str]]:
    skus = frozenset(_SKU.findall(text))
    gpus = {":".join(part or "" for part in match.groups()) for match in _GPU.finditer(text)}
    gpus.update(
        f"rx:{match[1]}:{match[2]}" for match in _COMPACT_GPU.finditer(text)
        if not re.search(r"(?:rx|rtx|gtx)[\s-]*$", text[:match.start()])
    )
    gpus.update(f"pro:r{match[1]}" for match in _PRO_GPU.finditer(text))
    return skus, frozenset(gpus)


def _colors(text: str) -> frozenset[str]:
    return frozenset(_COLOR.findall(text))


def _variants(text: str) -> frozenset[str]:
    return frozenset((*_BOARD_SERIES.findall(text), *_BOARD_EDITION.findall(_SKU.sub(" ", text))))
