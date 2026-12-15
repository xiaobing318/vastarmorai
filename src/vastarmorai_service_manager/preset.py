"""Lossless model-path translation for llama.cpp's case-sensitive INI format."""
from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path, PurePosixPath, PureWindowsPath


# common/preset.cpp accepts argument names without dashes and their env aliases.
MODEL_PATH_KEYS = frozenset({
    "model", "m", "mmproj", "mm", "spec-draft-model", "model-draft", "md",
    "LLAMA_ARG_MODEL", "LLAMA_ARG_MMPROJ", "LLAMA_ARG_SPEC_DRAFT_MODEL",
})
PRESET_LINE = re.compile(r"^([a-zA-Z_][a-zA-Z0-9_.-]*)([ \t]*=[ \t]*)([^\r\n]*)(\r\n|\r|\n)?$")


def _translate(path: Path, transform: Callable[[str, int], str]) -> str:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        original = stream.read()
    result = []
    for number, line in enumerate(original.splitlines(keepends=True), 1):
        match = PRESET_LINE.fullmatch(line)
        if match is None or match.group(1) not in MODEL_PATH_KEYS:
            result.append(line)
            continue
        value_and_comment = match.group(3)
        # llama.cpp starts a comment at either marker, even without whitespace.
        comment_start = min(
            (index for index in (value_and_comment.find("#"), value_and_comment.find(";")) if index >= 0),
            default=len(value_and_comment),
        )
        value = value_and_comment[:comment_start].rstrip(" \t")
        if not value:
            result.append(line)
            continue
        suffix = value_and_comment[len(value):]
        result.append(
            f"{match.group(1)}{match.group(2)}{transform(value, number)}{suffix}{match.group(4) or ''}"
        )
    return "".join(result)


def _relative_model_path(value: str, path: Path, number: int) -> str:
    windows_path = PureWindowsPath(value)
    normalized = value.replace("\\", "/")
    if windows_path.drive or windows_path.root or PurePosixPath(normalized).is_absolute() or value.startswith("~"):
        raise ValueError(f"Portable preset requires model paths relative to modelsRoot: {path}:{number}")
    parts: list[str] = []
    for part in normalized.split("/"):
        if part in {"", "."}:
            continue
        if part == "..":
            if not parts:
                raise ValueError(f"Preset path escapes modelsRoot: {path}:{number}")
            parts.pop()
        else:
            parts.append(part)
    return "/".join(parts) or "."


def portable_preset(path: Path) -> str:
    """Return portable paths without changing tuning, comments or line endings."""
    return _translate(path, lambda value, number: _relative_model_path(value, path, number))


def render_preset(path: Path, models_root: Path, *, validate_files: bool = True) -> str:
    """Resolve model paths against the model root, allowing explicit absolute paths."""
    root = models_root.resolve()

    def resolve(value: str, number: int) -> str:
        windows_path = PureWindowsPath(value)
        if windows_path.drive and not windows_path.root:
            raise ValueError(f"Drive-relative preset paths are not supported: {path}:{number}")
        if os.name != "nt" and windows_path.is_absolute():
            raise ValueError(f"Windows preset path is not valid on this platform: {path}:{number}")
        candidate = Path(value.replace("\\", "/")).expanduser()
        if candidate.is_absolute():
            resolved = candidate.resolve()
        else:
            normalized = _relative_model_path(value, path, number)
            resolved = (root / normalized).resolve()
            if not resolved.is_relative_to(root):
                raise ValueError(f"Preset path escapes modelsRoot: {path}:{number}")
        rendered = resolved.as_posix()
        if any(character in rendered for character in "#;\r\n"):
            raise ValueError(
                f"Resolved preset path contains comment or newline characters unsupported by llama.cpp: {path}:{number}"
            )
        if validate_files and not resolved.is_file():
            raise ValueError(f"Missing preset file at {path}:{number}: {resolved}")
        return rendered

    return _translate(path, resolve)
