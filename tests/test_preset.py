from __future__ import annotations

import configparser
import json
import os
from pathlib import Path

import pytest

from vastarmorai_service_manager.preset import MODEL_PATH_KEYS, portable_preset, render_preset


def test_configured_preset_renders_model_aliases_and_tuning(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    raw = json.loads((root / "vastarmorai.json").read_text(encoding="utf-8"))
    selected = root / raw["llamaServer"]["modelsPreset"]
    original = configparser.ConfigParser(allow_unnamed_section=True, interpolation=None)
    rendered = configparser.ConfigParser(allow_unnamed_section=True, interpolation=None)
    for parser in (original, rendered):
        parser.optionxform = str  # llama.cpp options are case sensitive.
    original.read_string(selected.read_text(encoding="utf-8-sig"))
    rendered.read_string(render_preset(selected, tmp_path, validate_files=False))
    assert any(isinstance(section, str) and section.strip() for section in original.sections())
    assert rendered.sections() == original.sections()
    for section in original.sections():
        assert rendered[section].keys() == original[section].keys()
        for key, value in original[section].items():
            if key not in MODEL_PATH_KEYS:
                assert rendered[section][key] == value


def preset(tmp_path: Path, text: str, *, bom: bool = False) -> Path:
    path = tmp_path / "models.ini"
    path.write_bytes(text.encode("utf-8-sig" if bom else "utf-8"))
    return path


def test_inline_comments_and_mixed_line_endings_are_preserved(tmp_path):
    original = (
        "; heading\r\n[Model X]\nmmproj\t=  图片\\projection.gguf \t# keep\r"
        "model = MainModels/model.gguf;adjacent\r\n"
        "spec-draft-model = draft.gguf\t\t\r\n"
        "parallel = 8 # tuning\nctx-size = 0\nmodel-draft = ; empty path\n"
    )
    path = preset(tmp_path, original, bom=True)
    expected = original.replace("图片\\projection.gguf", "图片/projection.gguf")
    assert portable_preset(path) == expected
    runtime = render_preset(path, tmp_path, validate_files=False)
    for value in ("图片/projection.gguf", "MainModels/model.gguf", "draft.gguf"):
        expected = expected.replace(value, (tmp_path / value).as_posix())
    assert runtime == expected
    assert path.read_bytes() == original.encode("utf-8-sig")


@pytest.mark.parametrize("key", sorted(MODEL_PATH_KEYS))
def test_llama_cpp_path_aliases_are_translated(tmp_path, key):
    path = preset(tmp_path, f"[test]\n{key}=模型\\model.gguf # keep\n")
    assert portable_preset(path) == f"[test]\n{key}=模型/model.gguf # keep\n"
    assert render_preset(path, tmp_path, validate_files=False) == (
        f"[test]\n{key}={(tmp_path / '模型/model.gguf').as_posix()} # keep\n"
    )


def test_unrelated_and_case_sensitive_keys_remain_unchanged(tmp_path):
    original = "[test]\nModel=C:/unchanged.gguf\nmodel-url=https://host/model.gguf#part\nparallel=8\n"
    path = preset(tmp_path, original)
    assert portable_preset(path) == original
    assert render_preset(path, tmp_path, validate_files=False) == original


@pytest.mark.parametrize("value", [
    "C:/models/model.gguf", "C:relative.gguf", "/models/model.gguf", "\\rooted.gguf",
    "\\\\server\\share\\model.gguf", "../outside.gguf", "a/../../outside.gguf", "~/model.gguf",
])
def test_portable_preset_rejects_nonportable_paths(tmp_path, value):
    path = preset(tmp_path, f"[test]\nmodel = {value}\n")
    with pytest.raises(ValueError, match="relative to modelsRoot|escapes modelsRoot"):
        portable_preset(path)


def test_portable_preset_normalizes_relative_segments(tmp_path):
    path = preset(tmp_path, "model = ./folder/../MainModels\\model.gguf\n")
    assert portable_preset(path) == "model = MainModels/model.gguf\n"


@pytest.mark.parametrize("value", ["C:relative.gguf", "../outside.gguf", "folder/../../outside.gguf"])
def test_runtime_rejects_ambiguous_or_escaping_relative_paths(tmp_path, value):
    path = preset(tmp_path, f"model = {value}\n")
    with pytest.raises(ValueError, match="Drive-relative|escapes modelsRoot"):
        render_preset(path, tmp_path, validate_files=False)


def test_runtime_allows_explicit_external_absolute_path(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    external = tmp_path / "外部 模型.gguf"
    external.write_bytes(b"test")
    path = preset(tmp_path, f"model = {external.as_posix()} # external\n")
    assert render_preset(path, models) == f"model = {external.as_posix()} # external\n"


def test_runtime_validates_value_without_inline_comment(tmp_path):
    model = tmp_path / "模型 gguf.gguf"
    model.write_bytes(b"test")
    path = preset(tmp_path, "model = 模型 gguf.gguf;comment\n")
    assert render_preset(path, tmp_path) == f"model = {model.as_posix()};comment\n"


@pytest.mark.parametrize("directory", ["models#backup", "models;backup"])
def test_runtime_rejects_root_that_cannot_be_expressed_in_llama_ini(tmp_path, directory):
    path = preset(tmp_path, "model = weights.gguf\n")
    with pytest.raises(ValueError, match="comment or newline characters unsupported by llama.cpp"):
        render_preset(path, tmp_path / directory, validate_files=False)


@pytest.mark.skipif(os.name == "nt", reason="POSIX rejects Windows absolute model paths")
def test_runtime_rejects_foreign_windows_absolute_path(tmp_path):
    path = preset(tmp_path, "model=C:/models/model.gguf\n")
    with pytest.raises(ValueError, match="Windows preset path"):
        render_preset(path, tmp_path, validate_files=False)


def test_runtime_rejects_symlink_escape(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    external = tmp_path / "outside.gguf"
    external.write_bytes(b"test")
    try:
        (models / "linked.gguf").symlink_to(external)
    except OSError:
        pytest.skip("Creating symlinks is not available to this user")
    path = preset(tmp_path, "model=linked.gguf\n")
    with pytest.raises(ValueError, match="escapes modelsRoot"):
        render_preset(path, models)
