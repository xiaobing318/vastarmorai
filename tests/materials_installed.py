"""Exercise a verified Linux DEB with a selected chat model, portable materials and private profiles.

Run python -B -m tests.materials_installed PACKAGE SHA256 --llama-install DIR
--models-root DIR. Supply --database FILE to import a
single-edition or full v3 export into an empty test profile before startup.
--probe-update starts and cancels a real update. The separate --full-update
mode runs one scheduled catch-up from the offline seed. --manual-update uses
the admin's Update Now action for the same full crawl. Only these update modes
ask the private supervisor to contact the official site. Add --check-migration
or a migration option such as --hybrid to continue with version checks,
export and sequential migration after the crawl.
--hybrid also requires the Qwen3-VL-Embedding-8B Q8_0 weights and projector under models-root.
--latency compares 20 warm chat requests to 20 live index interruptions.
--latency-sample isolates this comparison on a fixed subset of the packaged product pages.
--probe-timeout stalls only the private embedding child just beyond its profile timeout.
--missing-embedding tests a selected-version transfer without access to the embedder.
--switch-embedding restarts the same profile with Gemma on GPU and CPU after testing Qwen.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, ExitStack
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
import re
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import httpx

from scripts.linux_package import stage_test_launchers
from scripts.package_validation import verified_bundle
from scripts.temporary_workspace import _directory_id, _local, profile_environment, temporary_workspace
from tests import customer_stack, frozen_smoke as smoke, materials_latency, materials_watch, model_presets
from tests.materials_rebuild import Rebuild
from tests.materials_versions import API, catalog, imported_snapshot, save_snapshot, status, validate_import, verify_admin
from vastarmorai_mcp_materials import database, materials, retrieval, vector_store
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_mcp_materials.embedding_client import request_embeddings
from vastarmorai_mcp_runtime import paths as runtime_paths
from vastarmorai_service_manager import processes, state
from vastarmorai_service_manager.admin_auth import API_PATH, SESSION_SECONDS
from vastarmorai_service_manager.config import startup_timeout
from vastarmorai_service_manager.deployment_paths import CONFIGURATION_VERSION
from vastarmorai_service_manager.materials_sync.limits import CrawlLimits, crawl_options
from vastarmorai_service_manager.preset import render_preset


def _check_crawl_defaults(sync: dict, *, legacy: bool) -> None:
    limits = CrawlLimits.from_settings(sync).as_dict()
    if legacy:
        assert limits == CrawlLimits().as_dict()
        return
    template = json.loads((smoke.PROJECT / "vastarmorai.json").read_bytes())["materialsSync"]
    assert limits == crawl_options()["presets"]["balanced"]
    # Require all six keys in both artifacts, even those with a legacy fallback.
    assert all(sync[k] == template[k] == value for k, value in limits.items())


def sync_settings(client: httpx.Client) -> dict:
    data = client.get(API + "/settings").raise_for_status().json()
    return {"revision": data["revision"], "settings": data["settings"]}


class AdminClient(httpx.Client):
    """Renew a private session before building the next request, even after a long console pause."""

    def __init__(self, origin: str, verify_owner, *, transport=None):
        if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", origin):
            raise ValueError("管理接口必须属于本机隔离服务")
        super().__init__(base_url=origin, headers={"Origin": origin}, trust_env=False, timeout=60, transport=transport)
        self._origin = self.base_url
        self._verify_owner = verify_owner
        self._password = None
        self._renewal = threading.Lock()

    def login(self, password: str) -> None:
        if self.base_url != self._origin:
            raise ValueError("隔离管理地址已更换")
        self._verify_owner()
        # Bypass our hook for this one login. Never replay an upload, update or any other user action.
        request = super().build_request("POST", API_PATH + "/login", json={"password": password})
        reply = self.send(request).raise_for_status()
        body = reply.json()
        if not reply.cookies or body.get("authenticated") is not True or not body.get("csrfToken"):
            raise ValueError("隔离管理会话未建立")
        if self._password is None:
            assert self.post(API + "/export", json={}).status_code == 403
        self.headers["X-CSRF-Token"] = body["csrfToken"]
        self._password = password
        self._renew_at = time.monotonic() + SESSION_SECONDS * 3 / 4

    def build_request(self, method, url, **kwargs):
        with self._renewal:
            if self._password and time.monotonic() >= self._renew_at:
                self.login(self._password)
            return super().build_request(method, url, **kwargs)


def wait_minutes(settings: dict) -> int:
    """Leave time for comparison and publication after the actual crawl budget."""
    return CrawlLimits.from_settings(settings["settings"]).max_round_minutes + 15


def _test_preset(config: Path, server: dict, name: str, context: int | None) -> Path:
    """Point a private stack at a packaged model. Only override context in a separate copy."""
    reference = model_presets.packaged(config, name)
    server["modelsPreset"] = "./configure/" + reference.name
    if context is None:
        return reference
    original = (config.parent / server["modelsPreset"]).read_text(encoding="utf-8-sig")
    updated, count = re.subn(r"(?m)^ctx-size[ \t]*=[ \t]*\d+(?=[ \t]*([#;]|$))", f"ctx-size = {context}", original)
    if count != 1 or context <= 0:
        raise ValueError("需要唯一的预设上下文及正数 --context")
    test = config.parent / f"{name}-acceptance-{context}.ini"
    if not test.exists():
        with test.open("x", encoding="utf-8") as stream:
            stream.write(updated)
    assert test.read_text(encoding="utf-8") == updated
    server["modelsPreset"] = str(test)
    print(f"Private {name} ctx-size = {context}", flush=True)
    return test


def _command(cli: Path, args: list[str], root: Path, env: dict, **kwargs) -> str:
    try:
        return smoke.command(cli, args, root, env, **kwargs)
    except RuntimeError:
        raise RuntimeError(f"隔离测试 CLI {args[0]} 执行失败") from None


def _drain_diagnostics(logs: Path) -> None:
    """Keep only timing and lane identity metadata from this run on a failed interruption."""
    pattern = re.compile(r"materials-vision-drain event=(?:start|confirmed|failed|retry) stage=(?:cancel|slots|resident)"
                         r" error=[_A-Za-z]\w* wave=\d+ request=\d+ slot=\d+ submitted=\d signalled=\d accepted=\d"
                         r" identity=[a-z-]+ resident=[a-z-]+ quiet=\d+ remainingMs=-?\d+"
                         r"(?: trigger=[a-z-]+ purpose=\w+ streaming=\d signalNs=\d+ sampleNs=\d+ sampledNs=\d+"
                         r" samples=\d+ acceptedNs=\d+ cancelNs=\d+ lateBusy=\d lastQueue=[a-z]+"
                         r"(?: releaseReads=\d+ firstQuietNs=\d+ bothQuietNs=\d+)? eventNs=\d+)?")
    for path in logs.glob("supervisor.log*"):
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if event := pattern.search(line):
                    print(json.dumps({"drain": event[0]}), flush=True)


def _drain_log(home: Path, runtime: dict) -> None:
    """Only report the owned run's scheduling evidence, never the model or MCP payload."""
    run = runtime.get("runId")
    if isinstance(run, str) and re.fullmatch("[0-9a-f]{32}", run):
        _drain_diagnostics(home / "state/logs" / run)


# Reuse is restricted to the same private directories initialized in this process.
_INITIALIZED: dict[Path, tuple] = {}
_PRIMARY = "vastarmorai-mcp-materials"
_SECOND = _PRIMARY + "-2"
DIAGNOSTIC_FAILURE = "资料验收诊断读取失败 "
CLEANUP_FAILURE = "隔离环境清理核对失败 "


@contextmanager
def workspace(parent: Path, prefix: str):
    """Keep restart authority local to a single verified and fully reclaimed test workspace."""
    # Recover interrupted runs in this namespace without claiming previous experiments.
    runtime_paths.checked_path(parent)
    with temporary_workspace(parent, prefix + "p3_", strict=True, recover=materials_watch.recover) as folder:
        root = Path(folder)
        try:
            yield root
        finally:
            for profile in tuple(_INITIALIZED):
                if profile.parent == root:
                    _INITIALIZED.pop(profile, None)
    assert not root.exists()


def _offline_services(raw: dict, home: Path, *, restart: bool, dual: bool) -> None:
    """Accept only this package's built-in readers. Do not enable any network tools."""
    services = raw["mcpServers"]
    expected = [(_PRIMARY, "materials")]
    if not restart:
        expected.append(("vastarmorai-mcp-websearch", "websearch"))
    elif dual:
        expected.append((_SECOND, "materials"))
    if [(s["id"], s["type"]) for s in services] != expected:
        raise ValueError("隔离验收的 MCP 实例清单不符")
    readers = [s for s in services if s["type"] == "materials"]
    for service in readers:
        path = runtime_paths.checked_path(Path(service["settings"]["root"]))
        if path != home / "data/src/vastarmorai-materials":
            raise ValueError("资料实例未指向当前测试目录中的内置资料")
    if dual and not restart:
        readers.append(dict(deepcopy(readers[0]), id=_SECOND))
    raw["mcpServers"] = readers


def _loopback_ports(ports: list[int]) -> None:
    if len(ports) != len(set(ports)) or any(type(p) is not int or not 1024 <= p <= 65535 for p in ports):
        raise ValueError("复用端口不符合隔离部署要求")
    with ExitStack() as probes:
        for port in ports:
            probe = probes.enter_context(socket.socket())
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))
            probe.listen()


def _workspace(root: Path) -> str:
    parent = runtime_paths.checked_path(root).parent
    marker = parent / ".vastarmorai-test"
    _local(marker)
    owner = json.loads(marker.read_bytes())
    if (not isinstance(owner, dict) or owner.get("path") != str(parent)
            or owner.get("directory") != _directory_id(parent)
            or owner.get("process") != processes.identity(os.getpid())
            or not re.fullmatch("[0-9a-f]{32}", str(owner.get("id", "")))):
        raise ValueError("Unverified installed-test workspace")
    return owner["id"]


def _check_tree(directory: Path) -> None:
    for child in directory.iterdir():
        runtime_paths.checked_path(child)
        try:
            if os.name == "posix" and child.lstat().st_uid != os.geteuid():
                raise ValueError("Unexpected owner in installed-test profile")
            if child.is_dir():
                _check_tree(child)
        except FileNotFoundError:
            # An active stack can retire journals between listing and lstat.
            # Required directories are independently pinned below.
            if runtime_paths.checked_path(child).exists():
                raise


_AREAS = ("profile", "home", "home/config", "home/data", "home/state", "home/cache")


def _identity(root: Path) -> tuple:
    owner = _workspace(root)
    _check_tree(root)
    if (root / "profile/.config/vastarmorai/vastarmorai.conf").exists():
        raise ValueError("Installed-test profile contains a fixed HOME registration")
    return owner, _directory_id(root), *(_directory_id(root / area) for area in _AREAS)


def _prepare_profile(root: Path, restart: bool) -> tuple:
    owner = _workspace(root)
    if restart and root not in _INITIALIZED:
        raise ValueError("Unrecognized restart profile")
    if not restart:
        root.mkdir(mode=0o700)
        for area in _AREAS:
            runtime_paths.checked_path(root / area).mkdir(mode=0o700)
    identity = _identity(root)
    if owner != identity[0] or restart and _INITIALIZED.pop(root, None) != identity:
        raise ValueError("Unrecognized or replaced restart profile")
    return identity


# Run the production resolver without importing the application, site hooks or
# the parent interpreter's cached binding. The launcher receives this exact env.
_PROBE = """
import os, runpy, sys
from pathlib import Path
root = Path(sys.argv[2])
api = runpy.run_path(sys.argv[1])
if (Path.cwd() != root or Path.home() != root / "profile"
        or "_VASTARMORAI_HOME_HANDOFF" in os.environ
        or api["linux_home_file"]() != root / "profile/.config/vastarmorai/vastarmorai.conf"
        or api["checked_path"](api["linux_home_file"]()).exists()):
    sys.exit(1)
expected = api["paths"](root / "home")
areas = api["UserPaths"](*(root / "home" / name for name in ("config", "data", "state", "cache")))
if expected != areas or api["paths"]() != expected:
    sys.exit(1)
with api["bind_home"]() as bound:
    if bound != expected or api["paths"]() != expected:
        sys.exit(1)
print("verified")
"""


def _check_profile(root: Path, env: dict[str, str], identity: tuple, *, probe: bool = False) -> Path:
    expected = profile_environment(root)
    expected.update(VASTARMORAI_HOME=str(root / "home"), XDG_RUNTIME_DIR=str(root / "profile/runtime"),
                    LLAMA_CACHE=str(root / "profile/llama-cache"), TMPDIR=str(root), TMP=str(root), TEMP=str(root))
    config = root / "home/config/vastarmorai.json"

    def validate() -> None:
        if (not expected.items() <= env.items() or "_VASTARMORAI_HOME_HANDOFF" in env
                or smoke.profile_config(env) != config or _identity(root) != identity):
            raise ValueError("Installed-test profile changed")

    validate()
    if probe:
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-S", "-c", _PROBE, runtime_paths.__file__, str(root)],
            cwd=root, env=env, capture_output=True, timeout=15,
        )
        if result.returncode or result.stdout.strip() != b"verified":
            raise ValueError("Installed-test child resolved an unexpected profile")
        validate()
    return config


def _import_snapshot(cli: Path, root: Path, env: dict, identity: tuple, source: Path, target: Path,
                     *, frozen_sha256: str | None = None, complete: bool | None = None) -> None:
    """Run exactly the selected CLI against this newly initialized, still empty profile."""
    from tests import materials_capture
    from vastarmorai_service_manager.materials_sync import portable

    source = runtime_paths.checked_path(source.expanduser().absolute())
    _check_profile(root, env, identity, probe=True)
    if source.is_relative_to(root) or target.exists() or target.with_suffix(".registration.json").exists():
        raise ValueError("迁入需要独立导出文件和全新的测试配置")
    transfer = portable.inspect_file(source)
    if ((frozen_sha256 is not None and transfer.sha256 != frozen_sha256)
            or (complete is not None and transfer.complete != complete)):
        raise ValueError("冻结原件摘要或导出范围不匹配")
    original = materials_capture.inventory(source) if frozen_sha256 is not None else None
    _check_profile(root, env, identity)
    output = _command(cli, ["--ImportMaterials", str(source)], root, env, timeout=600)
    _check_profile(root, env, identity)
    if (transfer.sha256 not in output or vector_store.cache_path(target).exists()
            or any(target.parent.glob("knowledge-intake-*")) or any(target.parent.glob("materials-backup-*"))):
        raise ValueError("迁入摘要不匹配或新资料库含有本地处理记录")
    validate_import(source, target, transfer)
    if original is not None and materials_capture.inventory(target) != original:
        raise ValueError("迁入后冻结原件的内容或处理状态不符")


def _matrix_settings(raw, *, reference):
    """Match gateway admission and leave CPU placement to the same engine on both sides."""
    if reference:
        if "partitionCpu" in raw["llamaServer"]:
            raise ValueError("f95b8ee 对照配置包含未知的 CPU 分配选项")
        raw["gateway"]["maxConcurrentModelRequests"] = 16
    else:
        raw["llamaServer"]["partitionCpu"] = False


@contextmanager
def deployment(cli: Path, root: Path, args: argparse.Namespace, snapshot: Path | None, *,
               key: str = "", missing: bool = False, restart: tuple[str, str | None] | None = None,
               model_name: str | None = None):
    """Use independently enrolled profiles and the launchers from the authenticated payload."""
    if snapshot is not None and restart is not None:
        raise ValueError("重启时不能再次导入测试资料")
    identity = _prepare_profile(root, restart is not None)
    previews = getattr(args, "preview_suite", False)
    env = model_presets.environment(root / "profile")
    if key:
        env["LLAMA_API_KEY"] = key
    home = root / "home"
    env.update(VASTARMORAI_HOME=str(home), TMPDIR=str(root), TEMP=str(root), TMP=str(root),
               PYINSTALLER_RESET_ENVIRONMENT="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("_VASTARMORAI_HOME_HANDOFF", None)
    legacy = legacy_limits = False
    if getattr(args, "live", False):
        _check_profile(root, env, identity, probe=True)
        version = _command(cli, ["--Version"], root, env).strip()
        print(version, flush=True)
        release = tuple(map(int, version.split()[-1].split(".")))
        legacy = args.installed and release < (0, 18, 1)
        legacy_limits = args.installed and release < (0, 18, 2)
    config = _check_profile(root, env, identity, probe=True)
    initialized = _command(cli, ["--Initialize"], root, env)
    if initialized.rstrip("\r\n") != str(config):
        raise ValueError("Unexpected --Initialize result")
    _check_profile(root, env, identity)
    raw = json.loads(config.read_bytes())
    _INITIALIZED[root] = identity
    offline = previews or getattr(args, "materials_only", False)
    if offline:
        assert not args.full_update
        _offline_services(raw, home, restart=restart is not None, dual=previews or getattr(args, "dual_mcp", False))
    if (previews or getattr(args, "same_origin", False)) and restart:
        # IndexedDB belongs to the original browser origin.
        chat, admin = raw["gateway"]["port"], raw["admin"]["port"]
        model = raw["llamaServer"]["preferredPort"]
        ports = [service["preferredPort"] for service in raw["mcpServers"]]
    else:
        chat, admin, model, *ports = smoke.deployment_ports(3 + len(raw["mcpServers"]))
    data = state.data_dir(config, base=home / "data")
    if (runtime_paths.ordinary_path(data.parent) != runtime_paths.ordinary_path(home / "data")
            or data != state.state_dir(config, base=home / "data")):
        raise ValueError("Unexpected installed-test data directory")
    db = state.checked_database(data / "materials.sqlite3")
    _loopback_ports([chat, admin, model, *ports])
    raw["startup"]["llamaPortSearchLimit"] = 1
    if previews:
        raw["gateway"]["maxConcurrentMcpRequests"] = 1
    gateway = f"http://127.0.0.1:{chat}"
    origin = f"http://127.0.0.1:{admin}"
    raw["publicUrl"] = gateway + "/"
    raw["gateway"].update(host="127.0.0.1", port=chat, enableCorsProxy=False)
    if getattr(args, "matrix", False):
        _matrix_settings(raw, reference=args.reference)
    raw["admin"].update(host="127.0.0.1", port=admin)
    model_name = model_name if model_name is not None else args.model
    sync = raw["materialsSync"]
    assert not sync["enabled"] and sync["dailyAt"] == "03:00"
    assert sync["maxVersions"] == 3 and sync["idleSeconds"] == (materials_latency.IDLE_SECONDS if restart else 30)
    assert raw["configurationVersion"] == CONFIGURATION_VERSION
    assert sync["hybrid"] == (args.hybrid if restart else True)
    _check_crawl_defaults(sync, legacy=legacy_limits)
    sync["hybrid"] = missing or args.hybrid
    if sync["hybrid"] or getattr(args, "materials_only", False):
        sync["idleSeconds"] = materials_latency.IDLE_SECONDS
    if (comparison := getattr(args, "comparison_effort", None)) is not None:
        from tests import materials_stages

        if (restart or not args.live or not args.materials_only or not args.hybrid or args.full_update
                or not snapshot or not args.frozen_sha256 or args.capture_originals or args.frozen_complete
                or comparison["model"] != model_name or not comparison["ready"] or not comparison["levels"]
                or comparison["savedByStage"] != dict.fromkeys(materials_stages.FIELDS, comparison["levels"][0])
                or comparison["savedByStage"] != comparison["effectiveByStage"]
                or not re.fullmatch("[a-f0-9]{64}", comparison["identity"])):
            raise ValueError("对照档位仅允许在同模型新建的隔离分层副本中设置")
        # Apply only the verified preferences before startup. No database, credentials or private state cross over.
        sync.update(materials_stages.settings(comparison["savedByStage"], comparison["identity"]))
    if getattr(args, "capture_originals", False):
        from tests import materials_capture

        materials_capture.prepare(sync, args, snapshot, restart=restart is not None)
    if (args.latency or getattr(args, "live", False)) and not missing:
        raw["logging"]["level"] = "DEBUG"
    if args.full_update and not args.manual_update and snapshot is None and not restart:
        last = datetime.now(ZoneInfo("Asia/Shanghai")) - timedelta(minutes=2)
        sync.update(enabled=True, dailyAt=last.strftime("%H:%M"))
    for service, port in zip(raw["mcpServers"], ports, strict=True):
        service.update(enabled=True, preferredPort=port)
        service["portSearchLimit"] = 1
    raw["llamaServer"].update(installDirectory=str(args.llama_install.resolve()),
                              modelsRoot=str(args.models_root.resolve()), preferredPort=model)
    _check_profile(root, env, identity)
    context = getattr(args, "context", None)
    if getattr(args, "worktree_preset", False):
        assert args.installed and not args.package and context is None
        reference = model_presets.reference(model_name)
        preset = config.parent / f"{model_name}-comparison.ini"
        with reference.open("rb") as source, preset.open("xb") as out:
            shutil.copyfileobj(source, out)
        raw["llamaServer"]["modelsPreset"] = str(preset)
        print(f"Old installed release with isolated worktree {model_name} preset", flush=True)
    else:
        reference = _test_preset(config, raw["llamaServer"], model_name, context)
    model_presets.expected(reference, args.models_root, model_name)
    standard_embedding = sync["hybrid"] and not missing
    name = model_presets.EMBEDDING
    if restart:
        password, device = restart
        if device is not None:
            name = "embeddinggemma-2"
            raw["embeddingServer"].update(modelsPreset="./configure/" + name + ".ini", device=device)
    if standard_embedding:
        embedding = model_presets.packaged(config, name)
        assert raw["embeddingServer"]["modelsPreset"] == "./configure/" + embedding.name
        model_presets.expected(embedding, args.models_root, name)
        if getattr(args, "latency_sample", False):
            from vastarmorai_service_manager.materials_sync.embedding_profile import read_profile
            # A whole in-flight wave must fit in the observation window. This
            # affects only the wait between trials, never the measured request.
            timeout = read_profile(embedding, name)["backgroundTimeoutSeconds"]
            sync["idleSeconds"] = max(materials_latency.IDLE_SECONDS, timeout + 1)
    if missing:
        # Refer to the original chat weights by absolute path from a private
        # rendered preset. The model root itself contains no embedding pair.
        empty = root / "empty-models"
        empty.mkdir()
        preset = root / "chat-only.ini"
        llama = raw["llamaServer"]
        preset.write_text(render_preset(config.parent / llama["modelsPreset"], args.models_root), encoding="utf-8")
        llama.update(modelsRoot=str(empty), modelsPreset=str(preset))
    _check_profile(root, env, identity)
    smoke.write_json(config, raw)
    assert vector_store.cache_path(db).exists() == bool(restart and sync["hybrid"])
    if snapshot is not None:
        _import_snapshot(cli, root, env, identity, snapshot, db, frozen_sha256=getattr(args, "frozen_sha256", None),
                         complete=getattr(args, "frozen_complete", None))
    _check_profile(root, env, identity, probe=True)
    tracked = {}
    runtime = {}
    if not restart:
        password = secrets.token_urlsafe(24)
    try:
        # Observe loading before the blocking launcher and admin setup can miss the interval.
        observe = sync["hybrid"] and args.latency and not missing and not restart
        with ThreadPoolExecutor(max_workers=1) as pool:
            stop = threading.Event()
            if observe:
                probe = pool.submit(materials_latency.probe_model_start, gateway, key, home, stop, model_name)
            try:
                _command(cli, ["--Start", "--Detach"], root, env, timeout=startup_timeout(raw) + 60)
                if observe:
                    args.start_request = probe.result(timeout=120)
            finally:
                stop.set()
        runtime = json.loads(_command(cli, ["--Status", "--Json"], root, env))
        smoke.remember_runtime(runtime, tracked)
        assert runtime["status"] == "running" and Path(runtime["configPath"]) == config
        assert runtime["endpoints"]["gateway"] == gateway and runtime["endpoints"]["admin"] == origin
        assert all((s["id"] in runtime["endpoints"]) == s["enabled"] for s in raw["mcpServers"])
        expected = {"llama": model, **{s["id"]: s["preferredPort"] for s in raw["mcpServers"]}}
        assert set(runtime["endpoints"]) == {"gateway", "admin", "public", *expected}
        assert runtime["endpoints"]["public"] == gateway + "/"
        for name, port in expected.items():
            address = urlsplit(runtime["endpoints"][name])
            assert address.hostname == "127.0.0.1" and address.port == port
        model_presets.owned_runtime(config, runtime, root / "profile")
        setup = state.state_dir(config, base=home / "state") / runtime["runId"] / "admin-setup.code"
        pid, created = model_presets.verify_chat(runtime, model_name, reference, args.models_root,
                                                  setup.parent / "models.ini", key,
                                                  raw["startup"]["llamaReadyTimeoutSeconds"])
        worker = processes.identity(pid)
        if worker["createTime"] != created:
            raise RuntimeError("预设核验后模型进程已更换")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        with httpx.Client(base_url=gateway, headers=headers, trust_env=False, timeout=15) as chat:
            items = chat.get("/models").raise_for_status().json()["data"]
        names = [entry["id"] for entry in items]
        if legacy:
            assert model_name in names
            print("Legacy chat model list:", names, flush=True)
        else:
            assert names == [model_name], "聊天模型列表与所选预设不一致"
            print("Verified preset-only chat model list:", model_name, flush=True)
        if getattr(args, "live", False):
            print("Verified runtime preset", reference.name, flush=True)
        with AdminClient(origin, lambda: model_presets.owned_runtime(config, runtime, root / "profile")) as client:
            assert client.get(API + "/status").status_code == 401
            if restart:
                assert not setup.exists()
            else:
                assert Path(runtime["adminSetupCodePath"]) == setup
                client.post(API_PATH + "/setup", json={"code": setup.read_text().strip(),
                                                       "password": password}).raise_for_status()
            client.login(password)
            print(f"Private {model_name} {gateway} and admin {origin} ready", flush=True)
            from tests import materials_resources

            with materials_watch.watching(root, env, runtime), materials_resources.monitor(runtime, worker=worker) as peaks:
                yield client, gateway, db, password
                if standard_embedding and (not getattr(args, "browser", False) or status(client)["hybridStatus"] == "ready"):
                    model_presets.verify_embedding(config, args.models_root, runtime["runId"])
            if sink := getattr(args, "record_peaks", None):
                sink(peaks)
    except Exception as exc:
        # Never echo raw command output, gateway credentials or private request logs.
        try:
            _drain_log(home, runtime)
        except OSError as failure:
            exc.add_note(f"{DIAGNOSTIC_FAILURE}{type(failure).__name__}")
        raise
    finally:
        original = sys.exception()
        try:
            _check_profile(root, env, identity)
            model_presets.stop_private(config, root / "profile", tracked,
                                       lambda run: _command(cli, ["--Stop", "--RunId", run], root, env, timeout=90))
            _check_profile(root, env, identity)
            _check_cleanup(home, db, runtime, key)
            if runtime and db.is_file():
                from tests import materials_resources

                print(json.dumps(materials_resources.audit(db, home / "state/logs", runtime["runId"])), flush=True)
        except Exception as exc:
            if original is None:
                raise
            original.add_note(f"{CLEANUP_FAILURE}{type(exc).__name__}: {exc}")


def _check_cleanup(home: Path, db: Path, runtime: dict, key: str) -> None:
    for endpoint in runtime.get("endpoints", {}).values():
        address = urlsplit(endpoint)
        assert address.hostname == "127.0.0.1" and address.port
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((address.hostname, address.port))
    assert not any(db.with_name(db.name + suffix).exists() for suffix in ("-journal", "-shm", "-wal"))
    assert not list((home / "state").rglob("materials-embedding*"))
    assert not list((home / "state").rglob("embedding-cache-*"))
    assert not list((home / "state").rglob("llama-cache"))
    if key:
        logs = list((home / "state/logs").glob("*/*.log*"))
        if not logs or any(key.encode() in path.read_bytes() for path in logs):
            raise RuntimeError("Missing private logs or model credential appeared in logs")


def pause_for_browser(client: httpx.Client, root: Path, password: str) -> None:
    """A disposable private login. Removing the marker ends the interactive test."""
    marker = root / "browser-login"
    with open(marker, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
        stream.write(password)
    try:
        print(f"Temporary login in {marker} for ten minutes. Remove this file to resume.", flush=True)
        deadline = time.monotonic() + 600
        while marker.exists() and time.monotonic() < deadline:
            time.sleep(0.5)
    finally:
        marker.unlink(missing_ok=True)
    client.post(API_PATH + "/password", json={"currentPassword": password,
                                              "newPassword": secrets.token_urlsafe(24)}).raise_for_status()


def verify_auth(gateway: str, key: str, *, model: str = model_presets.DEFAULT) -> None:
    request = {"model": model, "messages": [{"role": "user", "content": "你好"}], "max_tokens": 8}
    with httpx.Client(base_url=gateway, trust_env=False, timeout=120) as chat:
        assert chat.get(API + "/status").status_code == 404
        assert chat.post("/v1/chat/completions", json=request).status_code in (401, 403)
        response = chat.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=request)
        assert response.raise_for_status().json()["choices"]


def _reader_document(db: Path, head: database.Head, *, official: bool = False) -> materials.MaterialDocument:
    """Use a citable title from the publication under test without exposing private or restricted rows."""
    source = database.snapshot(db)
    if source.head != head:
        raise ValueError("Publication changed before the reader check")
    prefix = "https://www.vastarmor.com.cn/" if official else "https://"
    for doc in build_snapshot(source).documents:
        if (doc.body and doc.title and len(doc.title) <= materials.MAX_QUERY_CHARACTERS
                and doc.source_url.startswith(prefix) and not materials._is_catalog(doc)
                and materials._evidence_status(doc.metadata) == "verified"):
            return doc
    raise ValueError("No verified document available for the reader check")


async def check_reader(gateway: str, model: str, *, head: database.Head | None = None,
                       document: materials.MaterialDocument | None = None) -> None:
    tool = materials._CATEGORY_TOOLS[document.category] if document else "get_products_info"
    async with customer_stack.connect(gateway, model) as chat:
        reply = await chat.session.call_tool(tool, {"query": document.title if document else ""})
    data = reply.structuredContent
    assert not reply.isError and data and data["status"] in ("ok", "partial", "no_results")
    if document is None:
        # During a crawl the publication can change in flight. Check only that the reader remains available.
        assert head is None
        return
    assert head is not None and data["status"] != "no_results"
    revision = data.get("materialsVersion"), data.get("materialsEpoch")
    if any(type(n) is not int for n in revision) or revision != (head.active, head.epoch):
        raise ValueError("Retrieval came from a different materials publication")
    assert any(row["relativePath"] == document.relative_path and row["sourceUrl"] == document.source_url
               and row["content"].strip() for row in data["results"]), "Missing verified source"


def _index_ready(client: httpx.Client, gateway: str, db: Path) -> tuple[str, int]:
    """Status polls and gateway health probes must not keep the worker busy."""
    cache = vector_store.cache_path(db)
    started = time.monotonic()
    last = None
    # A full CPU rebuild can take longer than ten minutes. Only new durable
    # progress extends the wait, never a retry or an alternating state.
    deadline, high_water = started + 600, 0
    with httpx.Client(base_url=gateway, trust_env=False, timeout=5) as chat:
        while time.monotonic() < deadline:
            current = status(client)
            phase, progress = current["hybridStatus"], current["indexProgress"]
            if progress["done"] > high_water:
                deadline, high_water = time.monotonic() + 600, progress["done"]
            if phase != last:
                print(f"Index {phase} at {time.monotonic() - started:.2f} s", progress, flush=True)
                last = phase
            if phase == "ready" and cache.exists():
                break
            if phase in ("disabled", "unavailable"):
                raise RuntimeError(f"Embedding service {phase}, {progress}")
            assert chat.get("/vastarmorai/health").raise_for_status().json()["materialsStatus"] == "ok"
            time.sleep(0.5)
        else:
            raise TimeoutError(f"No hybrid index progress for ten minutes, last status {last}, indexed {high_water}")
    assert cache == db.parents[2] / "cache" / db.parent.name / vector_store.FILENAME
    uri = runtime_paths.ordinary_path(database.checked_file(cache)).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        vector_store.check_format(connection)
        row = connection.execute("SELECT generation,revision,total,ready FROM metadata WHERE id=1").fetchone()
        generation, revision, total, ready = row
        assert ready and revision == current["revision"] == database.head(db).revision
        assert total == progress["done"] == progress["total"] > 0
        assert connection.execute("SELECT count(*) FROM vectors").fetchone()[0] == total
    print(f"{total} cached vectors, {cache.stat().st_size} bytes", flush=True)
    return generation, total


def _wait_review_policy(client: httpx.Client, *, latency_sample: bool = False) -> None:
    """Let the first model binding finish before pinning the private review proof."""
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        current = status(client)
        phase = current.get("visionStatus")
        reasoning = current.get("reasoning", {})
        preview = current.get("publicPreview", {})
        if reasoning.get("ready") is True and not preview.get("refreshing"):
            if (phase == "unavailable" and reasoning.get("multimodal") is False
                    and current.get("visionProgress", {}).get("reasonCode") == "no_projection"):
                return
            # Ordinary libraries can have a long review backlog. Only the
            # dedicated latency sample needs a quiet vision queue.
            if (preview.get("unavailable") is False and phase != "unavailable"
                    and (not latency_sample or phase == "ready")):
                return
        time.sleep(0.5)
    raise TimeoutError("The review policy did not finish initializing before the rebuild")


def rebuild_target(client: httpx.Client, gateway: str, db: Path, *, latency_sample: bool = False) -> Rebuild:
    def profile() -> tuple:
        home = runtime_paths.ordinary_path(db.parents[2])
        root = home.parent
        if root not in _INITIALIZED or root / "home" != home or _identity(root) != _INITIALIZED[root]:
            raise ValueError("Unverified rebuild profile")
        return _INITIALIZED[root]

    profile()
    ready = _index_ready(client, gateway, db)
    _wait_review_policy(client, latency_sample=latency_sample)
    return Rebuild(db, gateway, str(client.base_url).rstrip("/"), profile, lambda: status(client), ready)


def verify_hybrid(client: httpx.Client, gateway: str, db: Path, document: materials.MaterialDocument,
                  key: str, args: argparse.Namespace) -> int:
    home = db.parents[2]
    latency_sample = getattr(args, "latency_sample", False)
    window = rebuild_target(client, gateway, db, latency_sample=latency_sample)
    settings = window.target.settings
    asyncio.run(check_reader(gateway, args.model, head=window.target.head, document=document))
    snapshot = status(client)
    assert snapshot["embeddingModel"] == settings.model and snapshot["embeddingDimensions"] == settings.dimensions
    assert snapshot["embeddingDevice"] and settings.dimensions
    print("Loaded", settings.model, snapshot["embeddingDevice"], settings.dimensions, snapshot["embeddingReason"],
          flush=True)
    prompt = retrieval.query_prompt("test", settings)
    with httpx.Client(base_url=f"http://127.0.0.1:{settings.port}", trust_env=False, timeout=5) as embedding:
        request = {"model": settings.model, "input": prompt}
        assert embedding.post("/v1/embeddings", json=request).status_code in (401, 403)
    vector, = request_embeddings(settings, [prompt], timeout=2)
    assert len(vector) == settings.dimensions
    replacement = None
    failed = 0
    if args.latency:
        logs = home / "state/logs"
        failed |= int(not materials_latency.startup_verified(logs, args.start_request, settings.pid))
        idle_seconds = materials_latency.IDLE_SECONDS
        if latency_sample:
            idle_seconds = sync_settings(client)["settings"]["idleSeconds"]
        _, observed = materials_latency.preemption(client, gateway, key, window, logs, model=args.model,
                                                  idle_seconds=idle_seconds)
        failed |= int(not observed)
        if args.probe_timeout:
            from tests.materials_recovery import probe_timeout

            replacement = probe_timeout(home, window.runtime, settings)
            if not replacement:
                return 1
    else:
        window.remove()
    ready = _index_ready(client, gateway, db)
    window.verify(ready, replacement)
    asyncio.run(check_reader(gateway, args.model, head=window.target.head, document=document))
    window.verify(ready, replacement)
    mode = "Embedding fault recovery" if replacement else "Same-runtime cache rebuild"
    print(f"{mode} and same-publication MCP retrieval verified", flush=True)
    return failed


def _placement(client: httpx.Client, db: Path) -> tuple[str, str]:
    from tests.embedding_models import vram_mib
    import psutil

    home = runtime_paths.ordinary_path(db.parents[2])
    directory = state.state_dir(home / "config/vastarmorai.json", base=home / "state")
    runtime = state.read_state(directory)
    settings = EmbeddingSettings(**state.read_json(directory / runtime["runId"] / "materials-embedding.json"))
    info = status(client)
    assert processes.is_alive(runtime["processes"]["llama"]) and processes.is_alive(runtime["processes"]["embedding"])
    assert info["embeddingDimensions"] == settings.dimensions == model_presets.EMBEDDING_DIMENSIONS[settings.model]
    # Exercise a full input before measuring the resident model and its buffers.
    vector, = request_embeddings(settings, ["A" * settings.input_bytes], timeout=settings.background_timeout_seconds)
    assert len(vector) == settings.dimensions
    process = psutil.Process(settings.pid)
    rss = sum(proc.memory_info().rss for proc in [process, *process.children(recursive=True)])
    usage = vram_mib(settings.pid)
    print(f"Embedding {info['embeddingDevice']} RSS {rss / 2**20:.1f} MiB, KFD VRAM MiB {usage}", flush=True)
    if info["embeddingDevice"] == "CPU":
        assert not usage
    return settings.digest, info["embeddingDevice"]


def verify_missing(client: httpx.Client, gateway: str, db: Path, selected: Path, *,
                   model: str = model_presets.DEFAULT) -> None:
    imported_snapshot(selected, db)
    assert len(catalog(client)["items"]) == 1 and status(client)["previousVersion"] is None
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        current = status(client)
        if current["hybridStatus"] == "unavailable":
            assert "缺少" in current["indexProgress"]["reason"]
            break
        time.sleep(0.25)
    else:
        raise TimeoutError("Missing model did not report a fallback reason")
    assert not vector_store.cache_path(db).exists()
    head = database.head(db)
    asyncio.run(check_reader(gateway, model, head=head, document=_reader_document(db, head)))
    with httpx.Client(base_url=gateway, trust_env=False, timeout=120) as chat:
        request = {"model": model, "messages": [{"role": "user", "content": "你好"}], "max_tokens": 8}
        response = chat.post("/v1/chat/completions", json=request)
        assert response.raise_for_status().json()["choices"]
    print(f"Single-version migration, missing-model fallback, {model} and lexical MCP verified", flush=True)


def begin_update(client: httpx.Client, gateway: str) -> str:
    task = client.post(API + "/update", json={})
    assert task.status_code == 202
    task_id = task.json()["taskId"]
    assert client.post(API + "/check", json={}).status_code == 409
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        progress = status(client)
        assert progress["taskId"] == task_id, progress["error"]
        if progress["progress"]:
            break
        time.sleep(0.2)
    else:
        raise TimeoutError("Update did not report progress")
    with httpx.Client(base_url=gateway, trust_env=False, timeout=5) as chat:
        health = chat.get("/vastarmorai/health").raise_for_status().json()
        assert health["materialsStatus"] == "ok"
    return task_id


def _publication(report: dict, current: dict, original: int) -> bool:
    """A complete crawl may refresh observations without creating a new edition."""
    assert report["complete"] and not report["errors"]
    if report["candidate"] is None:
        assert report.get("published") is None and current["version"] == original
        assert report["counts"]["requests"] > 0 and report["counts"]["pages"] > 0
        return False
    assert current["version"] == report["published"] == report["candidate"] > original
    assert current["previousVersion"] == original
    return True


async def full_update(client: httpx.Client, gateway: str, db: Path, *, manual: bool,
                      model: str = model_presets.DEFAULT) -> None:
    """Exercise exactly one real crawl, initiated by the selected trigger."""
    from vastarmorai_service_manager.materials_sync.repository import Repository

    started = time.monotonic()
    task_id = begin_update(client, gateway) if manual else None
    settings = sync_settings(client)
    budget = wait_minutes(settings)
    if manual:
        settings["settings"]["requestsPerSecond"] = 1
        response = client.put(API + "/settings", json=settings)
        assert response.status_code == 409 and response.json()["error"] == "materials_busy"
    next_probe = started
    with httpx.Client(base_url=gateway, trust_env=False, timeout=5) as chat:
        while time.monotonic() - started < budget * 60:
            current = status(client)
            assert current["hybridStatus"] == "disabled"
            if task_id is None and current["running"]:
                assert current["version"] == 1 and current["action"] == "update"
                task_id = current["taskId"]
                last_slot = datetime.fromisoformat(Repository(db).last_slot())
                assert last_slot.utcoffset() == timedelta(hours=8)
                assert last_slot + timedelta(days=1) == datetime.fromisoformat(current["nextAt"])
            if task_id and not current["running"]:
                break
            if task_id:
                assert current["taskId"] == task_id
            elif time.monotonic() - started > 30:
                raise TimeoutError("No scheduled catch-up after startup")
            if time.monotonic() >= next_probe:
                print("Update progress", current["progress"], flush=True)
                assert chat.get("/vastarmorai/health").raise_for_status().json()["materialsStatus"] == "ok"
                await check_reader(gateway, model)
                next_probe = time.monotonic() + 60
            await asyncio.sleep(2)
        else:
            raise TimeoutError(f"Update exceeded the {budget} minute test budget")
    task = client.get(API + "/report", params={"id": task_id}).raise_for_status().json()
    report = task["report"]
    print(f"Update result after {time.monotonic() - started:.2f}s", task["status"], report.get("counts"), report.get("errors", [])[:8],
          "version", current["versionName"], "documents", current["documentCount"], "assets", current["assetCount"],
          "bytes", current["assetBytes"], flush=True)
    assert task["id"] == task_id and task["status"] == "success"
    published = _publication(report, current, 1)
    head = database.head(db)
    assert head.active == current["version"] and head.pending is None
    if not published:
        assert current["previousVersion"] is None and len(catalog(client)["items"]) == 1
    with database.reader(db) as connection:
        archived = connection.execute("SELECT count(DISTINCT digest) FROM source_pages WHERE version=?",
                                      (current["version"],)).fetchone()[0]
        if published:
            assert archived > 0, "No original HTML archived"
        print(f"Distinct HTML originals {archived}", flush=True)
    await check_reader(gateway, model, head=head, document=_reader_document(db, head, official=published))
    await asyncio.sleep(3)  # Observe another scheduler tick after completion.
    tasks = client.get(API + "/history").raise_for_status().json()["items"]
    assert len(tasks) == 1 and tasks[0]["id"] == task_id and not status(client)["running"]

    print("Single update and live MCP reads verified, published", published, flush=True)


def _latency_snapshot(root: Path) -> Path:
    """Use the same first 23 Alloy product pages and original attachments for every trial."""
    from vastarmorai_service_manager.materials_sync import backup, repository

    products = smoke.PROJECT / "src/vastarmorai-materials/Products"
    sample = root / "seed/Products"
    pages = sample / "GraphicsCards/Alloy"
    pages.mkdir(parents=True)
    for page in sorted((products / "GraphicsCards/Alloy").glob("product*.md"))[:23]:
        shutil.copyfile(runtime_paths.checked_path(page), pages / page.name)
    shutil.copytree(products / "_assets", sample / "_assets", symlinks=True)
    repo = repository.Repository(root / "sample/materials.sqlite3")
    repo.initialize(sample.parent)
    assert len(repo.snapshot().documents) == 23
    target = root / "latency.sqlite3"
    backup.export_database(repo.path, target, version=repo.head().active)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("--llama-install", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, required=True)
    model_presets.arguments(parser)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--check-migration", action="store_true", help="Continue with migration after a full update")
    parser.add_argument("--hybrid", action="store_true", help="Run Qwen3-VL-Embedding-8B alongside chat after migration")
    parser.add_argument("--switch-embedding", action="store_true", help="Verify Gemma rebuild and CPU cache reuse")
    parser.add_argument("--latency", action="store_true", help="Compare 20+20 chat first-token samples")
    parser.add_argument("--latency-sample", action="store_true", help="Only measure indexing on a fixed product sample")
    parser.add_argument("--probe-timeout", action="store_true",
                        help="With --latency, briefly suspend the test embedder and verify safe retirement")
    parser.add_argument("--missing-embedding", action="store_true",
                        help="Migrate the selected version to a profile without the embedding model")
    parser.add_argument("--pause", action="store_true", help="Pause for an interactive browser check")
    parser.add_argument("--probe-update", action="store_true", help="Start a real official update before shutdown")
    trigger = parser.add_mutually_exclusive_group()
    trigger.add_argument("--manual-update", action="store_true", help="Run a full update using the admin API")
    trigger.add_argument("--full-update", action="store_true", help="Run a full scheduled official update from the seed")
    parser.add_argument("--save-database", type=Path, help="New export path for a successful --full-update")
    args = parser.parse_args()
    args.full_update |= args.manual_update
    if sys.platform != "linux" or not __debug__:
        parser.error("Requires native Linux with assertions enabled")
    if args.latency and not args.hybrid:
        parser.error("--latency requires --hybrid")
    if args.latency_sample and (not args.latency or args.database or args.full_update or args.probe_update
                                or args.missing_embedding or args.switch_embedding or args.pause):
        parser.error("--latency-sample requires --hybrid --latency without other scenarios")
    if args.switch_embedding and (not args.hybrid or args.probe_update):
        parser.error("--switch-embedding requires --hybrid and a stable database without --probe-update")
    if args.probe_timeout and not args.latency:
        parser.error("--probe-timeout requires --latency")
    if args.full_update and args.database:
        parser.error("--full-update must start from the bundled seed")
    if args.check_migration and not args.full_update:
        parser.error("--check-migration only applies to --full-update or --manual-update")
    if args.save_database and (not args.full_update or not args.save_database.parent.is_dir()
                               or os.path.lexists(args.save_database)):
        parser.error("--save-database requires --full-update and a new file under an existing directory")
    model_presets.preflight(parser, args)
    with (workspace(args.work_root, "materials-installed-") as root,
          verified_bundle(args.package.absolute(), args.sha256, work_root=root) as bundle):
        stage_test_launchers(bundle, (bundle / "VERSION.txt").read_text().strip())
        cli = bundle / "bin/vastarmorai-cli"
        if args.latency_sample:
            args.materials_only = True
            key = secrets.token_urlsafe(24)
            with deployment(cli, root / "stack", args, _latency_snapshot(root), key=key) as (client, gateway, db, _):
                document = _reader_document(db, database.head(db))
                return verify_hybrid(client, gateway, db, document, key, args)
        failed = 0
        exported = root / "export.sqlite3"
        selected = root / "selected.sqlite3"
        # Select the lexical control explicitly, independently of any model credential.
        control = argparse.Namespace(**(vars(args) | {"hybrid": False}))
        with deployment(cli, root / "source", control, args.database) as (client, gateway, db, password):
            if args.full_update:
                asyncio.run(full_update(client, gateway, db, manual=args.manual_update, model=args.model))
                if args.save_database:
                    save_snapshot(client, db, args.save_database)
                if not any((args.check_migration, args.hybrid, args.pause, args.probe_update, args.missing_embedding)):
                    return 0
                settings = API + "/settings"
                current = sync_settings(client)
                current["settings"].update(enabled=False, dailyAt="03:00")
                client.put(settings, json=current).raise_for_status()
            original = verify_admin(client, root, db)
            assert original["hybridStatus"] == "disabled"
            items = catalog(client)["items"]
            selected_id = next((row["version"] for row in reversed(items)
                                if row["version"] != original["version"]), original["version"])
            save_snapshot(client, db, selected, selected=selected_id)
            save_snapshot(client, db, exported)
            assert not vector_store.cache_path(db).exists()
            if args.hybrid:
                head = database.head(db)
                document = _reader_document(db, head)
                asyncio.run(check_reader(gateway, args.model, head=head, document=document))
            if args.pause:
                pause_for_browser(client, root, password)
        key = secrets.token_urlsafe(24)
        with deployment(cli, root / "destination", args, exported, key=key) as (client, gateway, db, password):
            imported_snapshot(exported, db)
            migrated = status(client)
            assert catalog(client)["items"] == items
            for field in ("version", "previousVersion", "documentCount", "assetCount", "assetBytes", "sections"):
                assert migrated[field] == original[field], field
            verify_auth(gateway, key, model=args.model)
            if args.hybrid:
                failed |= verify_hybrid(client, gateway, db, document, key, args)
            if args.probe_update:
                task_id = begin_update(client, gateway)
            if args.switch_embedding:
                generation, count = _index_ready(client, gateway, db)
                digest, _ = _placement(client, db)
        if args.switch_embedding:
            for mode in ("gpu", "cpu"):
                with deployment(cli, root / "destination", args, None, key=key,
                                restart=(password, mode)) as (client, gateway, db, _):
                    verify_auth(gateway, key, model=args.model)
                    current, total = _index_ready(client, gateway, db)
                    model, device = _placement(client, db)
                    if mode == "gpu":
                        assert generation != current and digest != model
                        # The new template can change the effective body capacity and chunk count.
                        generation, digest, count = current, model, total
                    else:
                        assert device == "CPU" and generation == current and digest == model and total == count
                    asyncio.run(check_reader(gateway, args.model, head=database.head(db), document=document))
            print("Same-profile model switch, automatic rebuild and CPU cache reuse verified", flush=True)
        assert database.head(db).pending is None
        if args.probe_update:
            from vastarmorai_service_manager.materials_sync.repository import Repository
            assert Repository(db).report(task_id)["status"] == "cancelled"
        if args.missing_embedding:
            with deployment(cli, root / "missing", args, selected, missing=True) as (client, gateway, db, _):
                verify_missing(client, gateway, db, selected, model=args.model)
        print("Single-file transfer, model auth, private logs and process cleanup verified", flush=True)
        return failed


if __name__ == "__main__":
    for signum in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda sig, _: sys.exit(128 + sig))
    raise SystemExit(main())
