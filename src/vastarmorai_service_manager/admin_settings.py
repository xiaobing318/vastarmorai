"""Persist manager edits to the launch configuration and installation-wide provider keys."""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from contextlib import contextmanager
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vastarmorai_mcp_runtime.paths import checked_path, home_lease
from vastarmorai_mcp_websearch.config import installation_key_file, valid_provider_key
from vastarmorai_mcp_websearch.references import load_reference_template

from . import state
from .config import (
    GATEWAY_CAPACITY_FIELDS, gateway_capacity, gateway_ranges,
    child_settings, read_json, validate_configuration_data,
)
from .materials_sync import reasoning_policy
from .materials_sync.limits import CrawlLimits

if TYPE_CHECKING:
    from .materials_sync.vision import VisionRuntime


PAID_PROVIDERS = ("brave", "tavily", "exa", "perplexity", "deepseek")
_REVISION_KEY = secrets.token_bytes(32)


class RevisionConflict(ValueError):
    """An administrator or file editor has changed the displayed configuration."""


class CrawlLimitsConflict(RuntimeError):
    """A materials task is running and its crawl limits cannot be changed."""


def _encode(document: object) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _digest(document: object) -> str:
    return hashlib.sha256(_encode(document)).hexdigest()


def _revision(config: dict, secrets_file: dict) -> str:
    # An opaque token avoids exposing an offline verifier for short operator keys.
    return hmac.digest(_REVISION_KEY, _encode([config, secrets_file]), "sha256").hex()


def _instance_edit(document: dict) -> dict:
    """Keep implicit crawl settings out of unrelated MCP edits and their recovery journal."""
    config = validate_configuration_data(document)
    if "materialsSync" in document:
        config["materialsSync"] = document["materialsSync"]
    else:
        del config["materialsSync"]
    return config


def _check_reasoning(vision: VisionRuntime | None, changes: dict, previous: dict,
                     updated: dict) -> frozenset[str] | None:
    """Return the stages to cancel, an empty set for equivalent edits, or None for unrelated edits."""
    if changes.keys().isdisjoint(reasoning_policy.FIELDS.values()):
        if "reasoningModel" in changes:
            raise ValueError("materialsSync.reasoningModel requires an effort field")
        return None
    before, after = reasoning_policy.saved(previous), reasoning_policy.saved(updated)
    identity = updated["reasoningModel"]
    if previous["reasoningModel"] and identity and previous["reasoningModel"] != identity:
        raise ValueError("Cannot rebind materialsSync preferences to another model")
    edited = frozenset(stage for stage in after if before[stage] != after[stage])
    if not edited:
        return None
    manual = {after[stage] for stage in edited if after[stage] != "auto"}
    if manual:
        if vision is None or "reasoningModel" not in changes:
            raise ValueError("Select a native materialsSync effort on the current managed model")
        for effort in manual:
            vision.validate_reasoning(identity, effort)
    if vision is None:
        return None
    capabilities = vision.reasoning()
    if capabilities["ready"]:
        levels = capabilities["levels"]
        current = capabilities["effectiveByStage"]
    else:
        if manual:
            raise ValueError("Model capabilities changed during materialsSync edit")
        # Another stage may still be draining on this verified worker.
        levels = vision.live_levels()
        if levels is None:
            return edited
        current = reasoning_policy.effective(previous, levels)
    target = reasoning_policy.effective(updated, levels)
    return frozenset(stage for stage in edited if target[stage] != current[stage])


class AdminSettings:
    def __init__(self, config_path: Path):
        self.path = state.require_managed_config(config_path)
        self.secrets_path = installation_key_file()
        self.lock_dir = state.io_directory(self.secrets_path.parent / ".settings")
        self.pending = checked_path(self.lock_dir / "pending.json")

    @contextmanager
    def _locked(self) -> Iterator[None]:
        # Use the same lock order for every profile and for installation refresh.
        state.require_managed_config(self.path)
        with home_lease(), state.LauncherLock(checked_path(self.lock_dir)):
            state.require_managed_config(self.path)
            checked_path(self.secrets_path)
            checked_path(self.pending)
            self.recover_locked()
            yield

    def _secrets(self) -> dict:
        try:
            document = json.loads(self.secrets_path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return {"keys": {}}
        except (OSError, ValueError, UnicodeError):
            raise ValueError("Cannot read the installation provider key file") from None
        if not isinstance(document, dict) or not isinstance(document.get("keys"), dict):
            raise ValueError("Invalid installation provider key file")
        return document

    def recover_locked(self) -> None:
        """Resume an edit while holding the shared installation settings lock."""
        # The journal contains only the public config and hashes. It is written before
        # changing keys. If the process stopped after that change, finish the config write.
        pending = state.read_json(self.pending)
        if pending is None:
            return
        if not isinstance(pending.get("configPath"), str) or not isinstance(pending.get("after"), dict):
            raise ValueError("设置恢复记录损坏")
        destination = state.require_managed_config(Path(pending["configPath"]))
        # Never apply or discard an edit across configuration formats.
        document = read_json(destination)
        validate_configuration_data(document)
        validate_configuration_data(pending["after"])
        if _digest(self._secrets()) == pending.get("keysDigest"):
            current = _digest(document)
            if current == pending["before"]:
                state.write_json(destination, pending["after"])
            elif current != _digest(pending["after"]):
                # Never overwrite an operator's intervening edit.
                self.pending.unlink()
                raise RevisionConflict("The configuration changed while applying the previous update")
        self.pending.unlink()

    def recover_pending(self) -> None:
        """Complete an interrupted edit before the supervisor reads its launch config."""
        if self.pending.is_file():
            with self._locked():
                pass

    def launch_snapshot(self) -> tuple[dict, str]:
        """Allow the desktop to repair path values before a strict launcher preflight."""
        with self._locked():
            document = read_json(self.path)
            return document, _revision(document, self._secrets())

    def save_paths(self, revision: str, changes: dict[str, str], *,
                   embedding: dict[str, str] | None = None, hybrid: bool | None = None) -> None:
        """Save the desktop model settings together, preserving tuning and schedule fields."""
        sections = {"llamaServer": (changes, {"installDirectory", "modelsRoot", "modelsPreset"})}
        if embedding is not None:
            sections["embeddingServer"] = (embedding, {"modelsPreset", "device"})
        for name, (values, allowed) in sections.items():
            if (not isinstance(values, dict) or not values.keys() <= allowed
                    or not all(isinstance(value, str) for value in values.values())):
                raise ValueError(f"Invalid {name} path settings")
        with self._locked():
            document = read_json(self.path)
            keys = self._secrets()
            if _revision(document, keys) != revision:
                raise RevisionConflict("Settings changed. Refresh before saving.")
            for name, (values, _) in sections.items():
                section = document.setdefault(name, {})
                if not isinstance(section, dict):
                    raise ValueError(f"Invalid {name} configuration")
                section.update(values)
            if hybrid is not None:
                schedule = document.setdefault("materialsSync", {})
                if not isinstance(schedule, dict):
                    raise ValueError("Invalid materialsSync configuration")
                schedule["hybrid"] = hybrid
            validate_configuration_data(document)
            if _revision(document, keys) != revision:
                state.write_json(self.path, document)

    @staticmethod
    def _gateway_view(effective: dict, document: dict, keys: dict) -> dict[str, Any]:
        running = gateway_capacity(effective)
        gateway = validate_configuration_data(document)["gateway"]
        saved = {key: gateway[key] for key in GATEWAY_CAPACITY_FIELDS}
        return {
            "revision": _revision(document, keys),
            "effective": running, "saved": saved, "restartRequired": running != saved,
            "defaults": gateway_capacity({}), "ranges": gateway_ranges(),
        }

    def gateway_snapshot(self, effective: dict) -> dict[str, Any]:
        """Compare the launch-time gateway with the configuration on disk."""
        with self._locked():
            return self._gateway_view(effective, read_json(self.path), self._secrets())

    def save_gateway(self, effective: dict, revision: str, settings: dict) -> dict[str, Any]:
        """Save the four editable fields and return their revision under the same lock."""
        if not isinstance(settings, dict) or settings.keys() != set(GATEWAY_CAPACITY_FIELDS):
            raise ValueError("Expected the complete gateway capacity settings")
        with self._locked():
            document = read_json(self.path)
            keys = self._secrets()
            if _revision(document, keys) != revision:
                raise RevisionConflict("Settings changed. Refresh before saving.")
            if not isinstance(document.get("gateway"), dict):
                raise ValueError("Invalid gateway configuration")
            document["gateway"].update(gateway_capacity(settings))
            result = self._gateway_view(effective, document, keys)
            if result["revision"] != revision:
                state.write_json(self.path, document)
            return result

    @staticmethod
    def _materials_view(document: dict, keys: dict) -> dict[str, Any]:
        return {
            "revision": _revision(document, keys),
            "settings": validate_configuration_data(document)["materialsSync"],
        }

    def materials_snapshot(self) -> dict[str, Any]:
        with self._locked():
            return self._materials_view(read_json(self.path), self._secrets())

    def reset_reasoning(self, identity: str, stale: dict[str, str], *, current: Callable[[], bool]) -> bool:
        """Clear only the unsupported stages observed before taking the config lock."""
        with self._locked():
            document = read_json(self.path)
            settings = validate_configuration_data(document)["materialsSync"]
            if (not stale or settings["reasoningModel"] != identity
                    or any(field not in reasoning_policy.FIELDS.values() or effort == "auto"
                           or settings[field] != effort for field, effort in stale.items())):
                return False
            section = document["materialsSync"]
            section.update(dict.fromkeys(stale, "auto"))
            if not reasoning_policy.has_manual(section):
                section["reasoningModel"] = ""
            if not current():
                return False
            state.write_json(self.path, document)
            return True

    def save_materials(self, revision: str, settings: dict, *, busy: bool = False,
                       vision: VisionRuntime | None = None) -> dict[str, Any]:
        """Merge a partial edit and verify the result without writing omitted defaults."""
        with self._locked():
            document = read_json(self.path)
            keys = self._secrets()
            if _revision(document, keys) != revision:
                raise RevisionConflict("Settings changed. Refresh before saving.")
            if not isinstance(settings, dict) or not settings:
                raise ValueError("Expected a nonempty materialsSync edit")
            section = document.setdefault("materialsSync", {})
            if not isinstance(section, dict):
                raise ValueError("Invalid materialsSync configuration")
            previous = validate_configuration_data(document)["materialsSync"]
            section.update(settings)
            if (previous["reasoningModel"] and "reasoningModel" not in settings
                    and not reasoning_policy.has_manual(section)):
                section["reasoningModel"] = ""
            result = self._materials_view(document, keys)
            updated = result["settings"]
            recheck = _check_reasoning(vision, settings, previous, updated)
            if busy and CrawlLimits.from_settings(updated) != CrawlLimits.from_settings(previous):
                raise CrawlLimitsConflict("资料任务结束后才能修改采集参数")
            if result["revision"] != revision:
                if updated["enabled"] and (
                        not previous["enabled"] or previous["dailyAt"] != updated["dailyAt"]):
                    from .materials_sync.scheduler import save_activation

                    try:
                        save_activation(self.path, updated["dailyAt"],
                                        previous_at=previous["dailyAt"] if previous["enabled"] else None)
                    except ValueError as exc:
                        raise RuntimeError("自动更新记录无法安全保存") from exc
                if recheck and "public_review" in recheck:
                    from .materials_sync import preview_continuity, preview_store

                    # Freeze before publishing the new setting. Even a failed save needs a fresh binding.
                    saved = False
                    try:
                        preview_store.invalidate_reasoning(vision.scheduler.intake)
                        state.write_json(self.path, document)
                        saved = True
                    except preview_continuity.Unavailable as exc:
                        raise RuntimeError("公开预览审核记录无法核验") from exc
                    finally:
                        if not saved:
                            vision.reasoning_changed(frozenset({"public_review"}), settings=previous)
                else:
                    state.write_json(self.path, document)
                if recheck is not None:
                    vision.reasoning_changed(recheck, settings=updated)
            return result

    def snapshot(self) -> dict[str, Any]:
        with self._locked():
            document = read_json(self.path)
            config = validate_configuration_data(document)
            keys = self._secrets()
            instances = []
            for service in config["mcpServers"]:
                instance = {field: service[field] for field in ("id", "type", "enabled", "preferredPort")}
                instance["settings"] = service["settings"] if service["type"] in ("materials", "websearch") else {}
                instances.append(instance)
            return {
                "revision": _revision(document, keys),
                "instances": instances,
                "configuredKeys": {provider: valid_provider_key(keys["keys"].get(provider)) for provider in PAID_PROVIDERS},
            }

    @staticmethod
    def _find(config: dict, service_id: str) -> dict:
        for service in config["mcpServers"]:
            if service["id"] == service_id:
                return service
        raise ValueError("Unknown MCP instance")

    def set_enabled(self, service_id: str, enabled: bool, *, expected_type: str | None = None) -> None:
        if type(enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        with self._locked():
            config = _instance_edit(read_json(self.path))
            service = self._find(config, service_id)
            if expected_type is not None and service["type"] != expected_type:
                if enabled:
                    raise RuntimeError("实例类型已修改，请重启整套服务")
                # Stopping the old process must preserve the replacement's saved intent.
                return
            if service["enabled"] != enabled:
                service["enabled"] = enabled
                state.write_json(self.path, config)

    def apply(self, service_id: str, revision: str, settings: dict, key: str = "",
              *, expected_type: str | None = None) -> list[str]:
        with self._locked():
            document = read_json(self.path)
            old_keys = self._secrets()
            if _revision(document, old_keys) != revision:
                raise RevisionConflict("Settings changed. Refresh before saving.")
            config = _instance_edit(document)
            service = self._find(config, service_id)
            if expected_type is not None and service["type"] != expected_type:
                raise RuntimeError("实例类型已修改，请重启整套服务")
            if service["type"] not in ("materials", "websearch") or not isinstance(settings, dict):
                raise ValueError("Unsupported MCP settings")
            settings = dict(settings)
            if service["type"] == "websearch" and settings.get("referencesFile") == "":
                settings.pop("referencesFile")
            original_settings = service["settings"]
            service["settings"] = settings
            validate_configuration_data(config)
            provider = settings.get("provider", "auto") if service["type"] == "websearch" else None
            if not isinstance(key, str) or (key and (provider not in PAID_PROVIDERS or not valid_provider_key(key))):
                raise ValueError("Invalid provider key")
            child = child_settings(self.path, service, validate_files=True)
            if service["type"] == "websearch" and "referencesFile" in child["websearch"]:
                load_reference_template(Path(child["websearch"]["referencesFile"]))

            changed_key = bool(key) and old_keys["keys"].get(provider) != key
            changed_config = settings != original_settings
            if changed_key:
                new_keys = {**old_keys, "keys": {**old_keys["keys"], provider: key}}
                if changed_config:
                    state.write_json(self.pending, {
                        "configPath": str(self.path), "before": _digest(document),
                        "after": config, "keysDigest": _digest(new_keys),
                    })
                state.write_json(self.secrets_path, new_keys)
            if changed_config:
                try:
                    state.write_json(self.path, config)
                except OSError:
                    if changed_key:
                        state.write_json(self.secrets_path, old_keys)
                        self.pending.unlink(missing_ok=True)
                    raise
            if changed_config and changed_key:
                self.pending.unlink()
            return [
                item["id"] for item in config["mcpServers"]
                if (item["id"] == service_id and changed_config) or (
                    changed_key and item["type"] == "websearch" and item["settings"].get("provider") == provider
                )
            ]
