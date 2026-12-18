"""Discover and load standalone Markdown files with consistent diagnostics."""
from __future__ import annotations

import os
import stat
import tomllib
import traceback
from pathlib import Path
from threading import RLock

from .config import MaterialSettings, material_io_path
from .documents import (
    _UnterminatedFrontMatterError, _finalise_content_views, _inherit_driver_attributes, parse_document,
)
from .records import (
    CATEGORY_DIRECTORIES, MaterialDiagnostic, MaterialDocument, _FileFingerprint, _MaterialSnapshot,
)


def _material_diagnostic(
    relative_path: str, error: Exception, *, stage: str | None = None
) -> MaterialDiagnostic:
    line: int | None = None
    column: int | None = None
    error_type = type(error).__name__
    error_stage = "parse_document"
    error_code = "invalid_material"
    if isinstance(error, tomllib.TOMLDecodeError):
        error_stage = "parse_front_matter"
        error_code = "invalid_front_matter"
        # TOML starts after the opening +++ line. Python 3.14 supplies structured positions.
        source_line = getattr(error, "lineno", None)
        source_column = getattr(error, "colno", None)
        if isinstance(source_line, int) and source_line > 0:
            line = source_line + 1
        if isinstance(source_column, int) and source_column > 0:
            column = source_column
    elif isinstance(error, UnicodeDecodeError):
        error_stage = "read_document"
        error_code = "invalid_encoding"
        prefix = error.object[:error.start].decode(error.encoding, errors="replace")
        line = prefix.count("\n") + 1
        column = len(prefix.rsplit("\n", 1)[-1]) + 1
    elif isinstance(error, _UnterminatedFrontMatterError):
        error_type = "ValueError"
        error_stage = "parse_front_matter"
        error_code = "unterminated_front_matter"
        line = 1
    elif isinstance(error, OSError):
        error_stage = "read_document"
        error_code = "material_io_error"
    return MaterialDiagnostic(
        relative_path, error_type, line, column, stage or error_stage, error_code,
        str(error), "".join(traceback.format_exception(error)),
    )


class DirectoryIndex:
    """Publish complete read snapshots and diagnostics for a standalone directory."""

    def __init__(self, settings: MaterialSettings):
        self.settings = settings
        self.root = settings.root.resolve()
        self._io_root = material_io_path(self.root).resolve()
        self._lock = RLock()
        self._snapshot = _MaterialSnapshot()
        self._scan_diagnostics: list[MaterialDiagnostic] = []

    def _current_snapshot(self) -> _MaterialSnapshot:
        with self._lock:
            self.refresh_if_changed()
            return self._snapshot

    @property
    def errors(self) -> tuple[str, ...]:
        return self._current_snapshot().errors

    @property
    def document_count(self) -> int:
        return len(self._current_snapshot().documents)

    def diagnostic_snapshot(self) -> tuple[int, tuple[MaterialDiagnostic, ...]]:
        """Return consistent diagnostics containing text, never exception objects or frames."""
        snapshot = self._current_snapshot()
        return len(snapshot.documents), snapshot.diagnostics

    def _file_fingerprint(self, path: Path) -> _FileFingerprint:
        stat = path.stat()
        return (
            path.relative_to(self._io_root).as_posix(),
            stat.st_mtime_ns,
            stat.st_size,
            stat.st_ctime_ns,
            stat.st_ino,
        )

    def refresh_if_changed(self) -> bool:
        with self._lock:
            files = self._safe_markdown_files()
            candidates: list[tuple[Path, _FileFingerprint]] = []
            diagnostics = list(self._scan_diagnostics)
            retry_required = bool(diagnostics)
            for path in files:
                try:
                    candidates.append((path, self._file_fingerprint(path)))
                except FileNotFoundError:
                    # Removed files are normal during hot updates, not invalid materials.
                    continue
                except OSError as exc:
                    diagnostics.append(
                        _material_diagnostic(
                            path.relative_to(self._io_root).as_posix(), exc, stage="scan_document"
                        )
                    )
                    retry_required = True
            fingerprint = tuple(signature for _, signature in candidates)
            if not retry_required and fingerprint == self._snapshot.fingerprint:
                return False

            documents: list[MaterialDocument] = []
            for index, (path, signature) in enumerate(candidates):
                try:
                    document, signature = self._read_stable(path, signature)
                    candidates[index] = (path, signature)
                    documents.append(document)
                except FileNotFoundError:
                    retry_required = True
                except (OSError, UnicodeError, ValueError, tomllib.TOMLDecodeError) as exc:
                    relative = path.relative_to(self._io_root).as_posix()
                    diagnostics.append(_material_diagnostic(relative, exc))
                    retry_required = retry_required or isinstance(exc, OSError)
            self._snapshot = _MaterialSnapshot(
                fingerprint=None if retry_required else tuple(signature for _, signature in candidates),
                documents=tuple(_finalise_content_views(_inherit_driver_attributes(documents))),
                diagnostics=tuple(diagnostics),
                errors=tuple(diagnostic.summary() for diagnostic in diagnostics),
            )
            return True

    def _read_stable(
        self, path: Path, signature: _FileFingerprint,
    ) -> tuple[MaterialDocument, _FileFingerprint]:
        """Retry one replacement, including an interrupted front matter write."""
        for _ in range(2):
            if path.resolve(strict=True) != path:
                raise OSError("material path changed after scan")
            try:
                document = self._parse_document(path)
            except (OSError, ValueError):
                after = self._file_fingerprint(path)
                if after == signature:
                    raise
            else:
                after = self._file_fingerprint(path)
                if after == signature:
                    return document, after
            signature = after
        raise OSError("material changed during both reads")

    def _safe_markdown_files(self) -> list[Path]:
        self._scan_diagnostics = []
        root = self._io_root
        files: list[Path] = []

        def record(error: OSError, path: Path) -> None:
            if isinstance(error, FileNotFoundError):
                return
            try:
                relative = path.relative_to(root).as_posix()
            except ValueError:
                relative = "."
            self._scan_diagnostics.append(_material_diagnostic(relative, error, stage="scan_document"))

        for category_directory in CATEGORY_DIRECTORIES.values():
            category_root = root / category_directory
            try:
                resolved_root = category_root.resolve(strict=True)
                resolved_root.relative_to(root)
                if not stat.S_ISDIR(resolved_root.stat().st_mode):
                    continue
            except ValueError:
                continue
            except OSError as exc:
                record(exc, category_root)
                continue
            # Path.rglob can silently suppress scan errors. os.walk exposes
            # failures through onerror and does not follow directory symlinks.
            def onerror(error: OSError) -> None:
                record(error, Path(error.filename) if error.filename else category_root)

            for directory, _, names in os.walk(resolved_root, onerror=onerror, followlinks=False):
                for name in names:
                    if not name.lower().endswith(".md"):
                        continue
                    path = Path(directory) / name
                    try:
                        resolved = path.resolve(strict=True)
                        resolved.relative_to(root)
                        if stat.S_ISREG(resolved.stat().st_mode):
                            files.append(resolved)
                    except ValueError:
                        continue
                    except OSError as exc:
                        record(exc, path)
        return sorted(set(files), key=lambda item: item.relative_to(root).as_posix())

    def _parse_document(self, path: Path) -> MaterialDocument:
        relative = path.relative_to(self._io_root).as_posix()
        return parse_document(relative, path.read_text(encoding="utf-8-sig"), directory=True)
