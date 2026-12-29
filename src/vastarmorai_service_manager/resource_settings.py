"""Profile-local monitoring preferences shared by the running supervisor's admin sessions."""
from __future__ import annotations

import os
import secrets
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from vastarmorai_mcp_runtime.paths import checked_path

from . import state
from .admin_settings import RevisionConflict


_DEFAULTS = {"windowMinutes": 5, "intervalMs": 500}
_RANGES = {
    "windowMinutes": {"min": 1, "max": 10, "step": 1},
    "intervalMs": {"min": 100, "max": 5000, "step": 100},
}


class ResourceSettingsUnavailable(RuntimeError):
    """An invalid file must be preserved for the operator."""


def _validate(settings: object) -> dict[str, int]:
    if not isinstance(settings, dict) or settings.keys() != _RANGES.keys():
        raise ValueError("Invalid monitoring settings")
    for name, limits in _RANGES.items():
        value = settings[name]
        if (type(value) is not int or not limits["min"] <= value <= limits["max"]
                or (value - limits["min"]) % limits["step"]):
            raise ValueError(f"Invalid {name}")
    return settings.copy()


@dataclass(frozen=True)
class _File:
    stamp: tuple[int, ...] | None
    values: dict[str, int] | None = None
    invalid: bool = False


def _stamp(path: Path) -> tuple[int, ...]:
    info = checked_path(path).stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read(path: Path) -> _File:
    stamp = None
    try:
        stamp = _stamp(path)
        values = _validate(state.read_json(path))
        if stamp == _stamp(path):
            return _File(stamp, values)
    except FileNotFoundError:
        if stamp is None:
            return _File(None)
    except (OSError, ValueError, RecursionError):
        pass
    return _File(stamp, invalid=True)


class ResourceSettings:
    def __init__(self, data_dir: Path):
        self._path = data_dir.absolute() / "resource-monitor.json"
        self._lock = threading.Lock()
        self._file = _File(None)
        self._active = _DEFAULTS
        self._active_revision: str | None = None
        self._revision = secrets.token_hex(16)

    def _refresh(self) -> None:
        current = _read(self._path)
        if self._active_revision is None:
            # The monitor starts with the exact values returned by its first snapshot.
            self._file = current
            self._active = current.values or _DEFAULTS
            self._active_revision = self._revision
        elif current != self._file:
            self._file = current
            self._revision = secrets.token_hex(16)

    def _check(self, revision: str) -> None:
        self._refresh()
        if revision != self._revision:
            raise RevisionConflict("Monitoring settings changed")
        if self._file.invalid:
            raise ResourceSettingsUnavailable

    def _view(self) -> dict:
        # External edits can be inspected and confirmed without changing the running sampler.
        values = self._active if self._file.invalid else self._file.values or _DEFAULTS
        return {
            "settings": values.copy(),
            "defaults": _DEFAULTS.copy(),
            "ranges": {name: limits.copy() for name, limits in _RANGES.items()},
            "revision": self._revision,
            "activeRevision": self._active_revision,
            "invalid": self._file.invalid,
        }

    def snapshot(self) -> dict:
        with self._lock:
            self._refresh()
            return self._view()

    def save(self, body: dict) -> dict:
        revision = body.get("revision")
        if not isinstance(revision, str) or not revision:
            raise ValueError("Invalid monitoring revision")
        settings = _validate(body.get("settings"))
        with self._lock:
            self._check(revision)
            self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            try:
                with tempfile.TemporaryDirectory(prefix=".monitor-", dir=self._path.parent) as directory:
                    staged = Path(directory) / self._path.name
                    state.write_json(staged, settings)
                    # Check again after fsync. Never replace a file created during the first save.
                    self._check(revision)
                    if self._file.stamp is None:
                        state.publish_new(checked_path(staged), checked_path(self._path))
                    else:
                        os.replace(checked_path(staged), checked_path(self._path))
            except FileExistsError:
                self._refresh()
                raise RevisionConflict("Monitoring settings created on disk") from None
            except RevisionConflict:
                raise
            except ValueError:
                raise ResourceSettingsUnavailable from None
            self._refresh()
            if self._file.invalid:
                raise ResourceSettingsUnavailable
            if self._file.values != settings:
                raise RevisionConflict("Monitoring settings changed after publication")
            self._active = settings
            self._active_revision = self._revision = secrets.token_hex(16)
            return self._view()
