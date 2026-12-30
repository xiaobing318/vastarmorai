"""Only generated GGUF fixtures, never the configured model store."""
from concurrent.futures import CancelledError
from pathlib import Path
import re
from unittest.mock import Mock

import pytest

from vastarmorai_service_manager.materials_sync import knowledge_understand, vision_model
from vastarmorai_service_manager.preset import MODEL_PATH_KEYS, portable_preset, render_preset


def _shards(root: Path, role: str) -> tuple[Path, Path]:
    first, second = [root / f"{role}-{i:05d}-of-00002.gguf" for i in (1, 2)]
    for path in first, second:
        path.write_bytes(b"GGUF" + path.name.encode())
    return first, second


def _fingerprints(preset: Path):
    return knowledge_understand.fingerprints(preset, lambda: False)


def test_fit_and_placement_only_change_execution_not_archived_readings(tmp_path):
    main, _ = _shards(tmp_path, "main")
    projection, _ = _shards(tmp_path, "projection")
    preset = tmp_path / "models.ini"
    content = f"[test]\nmodel={main.as_posix()}\nmmproj={projection.as_posix()}\n"
    preset.write_text(content + "fit=off\nn-gpu-layers=all\n")
    before = _fingerprints(preset)
    for value in ("fit=on\nn-gpu-layers=auto", "fit-target=3072", "tensor-split=3,2", "mmproj-device=ROCm1"):
        preset.write_text(content + value + "\n")
        after = _fingerprints(preset)
        assert {key for key in before if before[key] != after[key]} == {"preset"}


@pytest.mark.parametrize("source", sorted((Path(__file__).resolve().parents[1] / "configure").glob("*.ini")),
                         ids=lambda source: source.stem)
def test_managed_presets_hash_each_configured_part_once(tmp_path, monkeypatch, source):
    files = {}
    for line in portable_preset(source).splitlines():
        key, _, value = re.split(r"[#;]", line, maxsplit=1)[0].partition("=")
        if key.strip() not in MODEL_PATH_KEYS:
            continue
        first = tmp_path / value.strip()
        assert first.resolve().is_relative_to(tmp_path.resolve())
        first.parent.mkdir(parents=True, exist_ok=True)
        split = re.fullmatch(r"(.+)-00001-of-(\d{5})", first.stem)
        files[key.strip()] = ({first.with_name(f"{split[1]}-{i:05d}-of-{split[2]}{first.suffix}")
                               for i in range(1, int(split[2]) + 1)} if split else {first})
        for path in files[key.strip()]:
            path.write_bytes(b"GGUF" + path.name.encode())
    preset = tmp_path / "models.ini"
    preset.write_text(render_preset(source, tmp_path), encoding="utf-8")
    digest = Mock(wraps=vision_model._file_digest)
    monkeypatch.setattr(vision_model, "_file_digest", digest)
    before = _fingerprints(preset)
    expected = set.union(*files.values())
    assert digest.call_count == len(expected) and {c.args[0] for c in digest.call_args_list} == expected
    projectors = {"mmproj", "mm", "LLAMA_ARG_MMPROJ"}
    drafts = {"spec-draft-model", "model-draft", "md", "LLAMA_ARG_SPEC_DRAFT_MODEL"}
    for changed in sorted(expected):
        roles = {role for role, parts in files.items() if changed in parts}
        original = changed.read_bytes()
        changed.write_bytes(b"GGUFnew weights")
        after = _fingerprints(preset)
        changed.write_bytes(original)
        affected = {"model"}
        if roles - projectors:
            affected.update({"text", "textExecution"})
        if files.keys() & projectors:
            affected.update({"visual", "transcription", "visualExecution", "transcriptionExecution"})
        if roles & drafts:
            affected.add("preset")
        assert {k for k in before if before[k] != after[k]} == affected


@pytest.mark.parametrize("missing", ["mmproj", "spec-draft-model"])
def test_incomplete_sidecars_fail_before_hashing_large_weights(tmp_path, monkeypatch, missing):
    main, _ = _shards(tmp_path, "main")
    sidecar, second = _shards(tmp_path, "sidecar")
    preset = tmp_path / "models.ini"
    preset.write_text(f"[test]\nmodel={main.as_posix()}\n{missing}={sidecar.as_posix()}\n", encoding="utf-8")
    second.unlink()
    digest = Mock(wraps=vision_model._file_digest)
    monkeypatch.setattr(vision_model, "_file_digest", digest)
    for _ in range(3):
        with pytest.raises(FileNotFoundError):
            _fingerprints(preset)
    digest.assert_not_called()


def test_draft_aliases_bind_all_shards_by_content_and_never_reuse_a_stale_digest(tmp_path, monkeypatch):
    main, _ = _shards(tmp_path, "main")
    draft, second = _shards(tmp_path, "draft")
    preset = tmp_path / "models.ini"

    def select(key, path):
        preset.write_text(f"[test]\nmodel={main.as_posix()}\n{key}={path.as_posix()}\n", encoding="utf-8")
        return _fingerprints(preset)

    base = select("spec-draft-model", draft)
    folder = tmp_path / "新目录"
    folder.mkdir()
    draft, second = (p.rename(folder / p.name) for p in (draft, second))
    for key in ("md", "model-draft", "LLAMA_ARG_SPEC_DRAFT_MODEL"):
        assert select(key, draft) == base
    second.write_bytes(b"GGUFchanged")
    changed = _fingerprints(preset)
    assert all(changed[k] != base[k] for k in ("text", "textExecution", "preset", "model"))
    with pytest.raises(ValueError, match="重复"):
        select(f"md={draft.as_posix()}\nmodel-draft", draft)
    digest = Mock(wraps=vision_model._file_digest)
    monkeypatch.setattr(vision_model, "_file_digest", digest)
    select("md", main)
    assert digest.call_count == 2
    with pytest.raises(CancelledError):
        vision_model.identities(preset, lambda: True)


@pytest.mark.parametrize("changed", ["model", "preset"])
def test_replaced_file_during_scan_cannot_bind_a_mixed_identity(tmp_path, monkeypatch, changed):
    first, second = _shards(tmp_path, "main")
    preset = tmp_path / "models.ini"
    preset.write_text(f"[test]\nmodel={first.as_posix()}\n", encoding="utf-8")
    original = vision_model._file_digest

    def replace(path, cancelled):
        if path == second:
            target = first if changed == "model" else preset
            new = tmp_path / "replacement"
            new.write_bytes(target.read_bytes())
            new.replace(target)
        return original(path, cancelled)

    monkeypatch.setattr(vision_model, "_file_digest", replace)
    with pytest.raises(ValueError, match="已变化"):
        _fingerprints(preset)
