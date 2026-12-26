"""Exercise a verified Linux DEB with real SmartXH, portable materials and private profiles.

Run python -B -m tests.materials_installed PACKAGE SHA256 --llama-install DIR
--models-root DIR --check-routing. Supply --database FILE to start with a
stopped or exported official snapshot instead of a fresh offline seed.
--probe-update starts and cancels a real update. The separate --full-update
mode runs one scheduled catch-up from the offline seed. --manual-update uses
the admin's Update Now action for the same full crawl. Pair --full-update
with --check-routing to run both customer cases and routing while the scheduler
updates, followed by version checks, export and sequential migration.
Only these modes ask the private supervisor to contact the official site.
--hybrid also requires the verified EmbeddingGemma 2 F16 pair under models-root.
Pair it with --check-routing to repeat customer and routing checks after indexing.
--latency compares 20 warm SmartXH requests to 20 live index interruptions
and measures the same retrieval suite via the two deployed MCP profiles.
--probe-timeout additionally stalls only the private embedding child for 2.2 s.
--missing-embedding tests a selected-version transfer without access to the embedder.
--switch-embedding restarts the same profile with Q8_0 on auto and CPU after testing F16.
Use --skip-conversations for a separate candidate run without the customer suite.
The customer cases emit their original JSON lines for semantic review.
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
from tests import customer_stack, frozen_smoke as smoke, materials_latency, materials_watch
from tests.materials_rebuild import Rebuild
from tests.materials_versions import API, catalog, save_snapshot, status, verify_admin
from vastarmorai_mcp_materials import database, retrieval, vector_store
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.embedding_client import request_embeddings
from vastarmorai_mcp_runtime import paths as runtime_paths
from vastarmorai_service_manager import processes, state
from vastarmorai_service_manager.admin_auth import API_PATH
from vastarmorai_service_manager.config import startup_timeout
from vastarmorai_service_manager.materials_sync.limits import CrawlLimits, crawl_options
from vastarmorai_service_manager.preset import portable_preset, render_preset


PROBES = {
    "我在东北，想找负责这边卖卡的人。": "SalesNetwork/DistributorService/index.md",
    "从哪些网购平台能下单？": "SalesNetwork/PartnerStores/index.md",
    "抖音卖货的那个号是多少？": "SalesNetwork/PartnerStores/index.md",
}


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


def wait_minutes(settings: dict) -> int:
    """Leave time for comparison and publication after the actual crawl budget."""
    return CrawlLimits.from_settings(settings["settings"]).max_round_minutes + 15


def _test_preset(config: Path, server: dict, name: str, context: int | None) -> Path:
    """Point a private stack at a packaged model. Only override context in a separate copy."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("模型名称必须是单个预设名称")
    reference = smoke.PROJECT / "configure" / (name + ".ini")
    server["modelsPreset"] = "./configure/" + reference.name
    if context is None:
        return reference
    original = (config.parent / server["modelsPreset"]).read_text(encoding="utf-8-sig")
    assert original == portable_preset(reference).replace("\r\n", "\n"), "安装包预设与候选预设不一致"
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


def _drain_log(home: Path, runtime: dict) -> None:
    """Only report the owned run's scheduling evidence, never the model or MCP payload."""
    from tests.materials_evidence import drain_diagnostics

    run = runtime.get("runId")
    if isinstance(run, str) and re.fullmatch("[0-9a-f]{32}", run):
        drain_diagnostics(home / "state/logs" / run)


# Reuse is restricted to the same private directories initialized in this process.
_INITIALIZED: dict[Path, tuple] = {}
_PRIMARY = "vastarmorai-mcp-materials"
_SECOND = _PRIMARY + "-2"


@contextmanager
def workspace(parent: Path, prefix: str):
    """Keep restart authority local to a single verified and fully reclaimed test workspace."""
    with temporary_workspace(parent, prefix, strict=True, recover=materials_watch.recover) as folder:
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


@contextmanager
def deployment(cli: Path, root: Path, args: argparse.Namespace, snapshot: Path | None, *,
               key: str = "", missing: bool = False, restart: tuple[str, str | None] | None = None,
               model_name: str | None = None):
    """Use independently enrolled profiles and the launchers from the authenticated payload."""
    identity = _prepare_profile(root, restart is not None)
    previews = getattr(args, "preview_suite", False)
    if previews or getattr(args, "materials_only", False):
        # Only inherit settings needed by the Linux loader, locale and local accelerators.
        # Agent sockets and cloud credentials need not have any predictable suffix.
        keep = {
            "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "LD_LIBRARY_PATH", "OMP_NUM_THREADS",
            "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "CUDA_VISIBLE_DEVICES",
            "GGML_VK_VISIBLE_DEVICES", "ROCM_PATH", "HIP_PATH", "HSA_OVERRIDE_GFX_VERSION",
            "HSA_ENABLE_SDMA", "HSA_XNACK", "HIP_FORCE_DEV_KERNARG", "MTMD_BACKEND_DEVICE",
        }
        env = smoke.profile_environment(root / "profile")
        env.update({name: os.environ[name] for name in keep if name in os.environ})
    else:
        env = smoke.isolated_environment(root / "profile")
        for name in tuple(env):
            if name.startswith("LLAMA_ARG_") or name == "LLAMA_API_KEY_FILE":
                env.pop(name)
    if key:
        env["LLAMA_API_KEY"] = key
    elif getattr(args, "browser", False):
        env.pop("LLAMA_API_KEY", None)
    home = root / "home"
    env.update(VASTARMORAI_HOME=str(home), TMPDIR=str(root), TEMP=str(root), TMP=str(root),
               PYINSTALLER_RESET_ENVIRONMENT="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("_VASTARMORAI_HOME_HANDOFF", None)
    legacy = legacy_limits = False
    if getattr(args, "live", False):
        _check_profile(root, env, identity, probe=True)
        version = smoke.command(cli, ["--Version"], root, env).strip()
        print(version, flush=True)
        release = tuple(map(int, version.split()[-1].split(".")))
        legacy = args.installed and release < (0, 18, 1)
        legacy_limits = args.installed and release < (0, 18, 2)
    config = _check_profile(root, env, identity, probe=True)
    initialized = smoke.command(cli, ["--Initialize"], root, env)
    if initialized.rstrip("\r\n") != str(config):
        raise ValueError("Unexpected --Initialize result")
    _check_profile(root, env, identity)
    raw = json.loads(config.read_bytes())
    _INITIALIZED[root] = identity
    offline = previews or getattr(args, "materials_only", False)
    strict = offline or getattr(args, "strict_cleanup", False)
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
    if offline:
        _loopback_ports([chat, admin, model, *ports])
        raw["startup"]["llamaPortSearchLimit"] = 1
    if previews:
        raw["gateway"]["maxConcurrentMcpRequests"] = 1
    gateway = f"http://127.0.0.1:{chat}"
    origin = f"http://127.0.0.1:{admin}"
    raw["publicUrl"] = gateway + "/"
    raw["gateway"].update(host="127.0.0.1", port=chat, enableCorsProxy=False)
    raw["admin"].update(host="127.0.0.1", port=admin)
    sync = raw["materialsSync"]
    assert not sync["enabled"] and sync["dailyAt"] == "03:00"
    assert sync["maxVersions"] == 3 and sync["idleSeconds"] == (materials_latency.IDLE_SECONDS if restart else 30)
    assert raw["configurationVersion"] == 5 and sync["hybrid"] == (args.hybrid if restart else True)
    _check_crawl_defaults(sync, legacy=legacy_limits)
    # Keep the control lexical even if the final package defaults to hybrid.
    sync["hybrid"] = missing or bool((key or getattr(args, "browser", False)) and args.hybrid)
    if sync["hybrid"] or getattr(args, "materials_only", False):
        sync["idleSeconds"] = materials_latency.IDLE_SECONDS
    if (args.latency or getattr(args, "live", False)) and not missing:
        raw["logging"]["level"] = "DEBUG"
    if args.full_update and not args.manual_update and snapshot is None and not restart:
        last = datetime.now(ZoneInfo("Asia/Shanghai")) - timedelta(minutes=2)
        sync.update(enabled=True, dailyAt=last.strftime("%H:%M"))
    for service, port in zip(raw["mcpServers"], ports, strict=True):
        service.update(enabled=True, preferredPort=port)
        if offline:
            service["portSearchLimit"] = 1
    raw["llamaServer"].update(installDirectory=str(args.llama_install.resolve()),
                              modelsRoot=str(args.models_root.resolve()), preferredPort=model)
    _check_profile(root, env, identity)
    if model_name is not None:
        reference = _test_preset(config, raw["llamaServer"], model_name, args.context)
    else:
        model_name = "SmartXH"
        reference = smoke.PROJECT / "configure/SmartXH.ini"
    if getattr(args, "worktree_preset", False):
        assert model_name == "SmartXH" and args.installed and not args.package
        assert config.resolve().is_relative_to(home.resolve())
        preset = config.parent / "SmartXH-comparison.ini"
        with reference.open("rb") as source, preset.open("xb") as out:
            shutil.copyfileobj(source, out)
        raw["llamaServer"]["modelsPreset"] = str(preset)
        print("Old installed release with isolated worktree SmartXH preset", flush=True)
    if restart:
        from tests.embedding_models import weight_pair

        password, device = restart
        options = raw["embeddingServer"]
        if device == "auto":
            options["modelsPreset"] = str(weight_pair(root, args.models_root,
                                                      config.parent / options["modelsPreset"], False))
        if device is not None:
            options["device"] = device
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
    data = state.data_dir(config, base=home / "data")
    if data.parent != home / "data" or data != state.state_dir(config, base=home / "data"):
        raise ValueError("Unexpected installed-test data directory")
    db = state.checked_database(data / "materials.sqlite3")
    smoke.write_json(config, raw)
    assert vector_store.cache_path(db).exists() == bool(restart and sync["hybrid"])
    if snapshot:
        if any(snapshot.with_name(snapshot.name + suffix).exists() for suffix in ("-journal", "-wal", "-shm")):
            raise ValueError("Supply a stopped or exported database without sidecars")
        _check_profile(root, env, identity)
        runtime_paths.checked_path(db).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with snapshot.open("rb") as source, db.open("xb") as target:
            shutil.copyfileobj(source, target)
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
                probe = pool.submit(materials_latency.probe_model_start, gateway, key, home, stop)
            try:
                smoke.command(cli, ["--Start", "--Detach"], root, env, timeout=startup_timeout(raw) + 60)
                if observe:
                    args.start_request = probe.result(timeout=120)
            finally:
                stop.set()
        runtime = json.loads(smoke.command(cli, ["--Status", "--Json"], root, env))
        smoke.remember_runtime(runtime, tracked)
        assert runtime["status"] == "running" and Path(runtime["configPath"]) == config
        assert runtime["endpoints"]["gateway"] == gateway and runtime["endpoints"]["admin"] == origin
        assert all((s["id"] in runtime["endpoints"]) == s["enabled"] for s in raw["mcpServers"])
        if offline:
            expected = {"llama": model, **{s["id"]: s["preferredPort"] for s in raw["mcpServers"]}}
            assert set(runtime["endpoints"]) == {"gateway", "admin", "public", *expected}
            assert runtime["endpoints"]["public"] == gateway + "/"
            for name, port in expected.items():
                address = urlsplit(runtime["endpoints"][name])
                assert address.hostname == "127.0.0.1" and address.port == port
        setup = state.state_dir(config, base=home / "state") / runtime["runId"] / "admin-setup.code"
        rendered = (setup.parent / "models.ini").read_text(encoding="utf-8-sig")
        expected = render_preset(reference, args.models_root)
        def effective(text: str) -> list[str]:
            return [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith(("#", ";"))]

        assert effective(rendered) == effective(expected), f"实际运行的 {model_name} 模型或参数与候选预设不同"
        if model_name == "SmartXH":
            assert all((args.models_root / file).is_file() for file in customer_stack.SMARTXH_FILES)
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
        with httpx.Client(base_url=origin, headers={"Origin": origin}, trust_env=False, timeout=60) as client:
            assert client.get(API + "/status").status_code == 401
            if restart:
                assert not setup.exists()
            else:
                assert Path(runtime["adminSetupCodePath"]) == setup
                client.post(API_PATH + "/setup", json={"code": setup.read_text().strip(),
                                                       "password": password}).raise_for_status()
            login = client.post(API_PATH + "/login", json={"password": password}).raise_for_status().json()
            assert client.post(API + "/export", json={}).status_code == 403
            client.headers["X-CSRF-Token"] = login["csrfToken"]
            print(f"Private {model_name} {gateway} and admin {origin} ready", flush=True)
            if strict:
                from tests import materials_resources

                with materials_watch.watching(root, env, runtime), materials_resources.monitor(runtime):
                    yield client, gateway, db, password
            else:
                yield client, gateway, db, password
    except Exception as exc:
        if getattr(args, "materials_only", False) and getattr(args, "model", None):
            try:
                _drain_log(home, runtime)
            except OSError as failure:
                exc.add_note(f"资料验收诊断读取失败 {type(failure).__name__}")
            raise
        # Leave a brief diagnostic before the temporary profile is removed.
        for log in (home / "state/logs").glob("*/*.log"):
            failures = [
                line for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
                if any(label in line.upper() for label in ("ERROR", "WARN", "失败", "不可用"))
                and password not in line and (not key or key not in line)
            ]
            if failures:
                print(log.name, "\n".join(failures[-3:])[-1200:], file=sys.stderr)
        raise
    finally:
        original = sys.exception()
        try:
            def stop(run):
                if strict:
                    _check_profile(root, env, identity)
                    assert not runtime or run == runtime["runId"], "运行实例已变化，无法确认验收停机目标"
                smoke.command(cli, ["--Stop", "--RunId", run], root, env, timeout=90)
                if strict:
                    smoke.require_stopped([tracked[run]])

            smoke.cleanup_stack(config, tracked, stop)
            _check_cleanup(home, db, runtime, key)
            if strict and runtime and db.is_file():
                from tests import materials_resources

                print(json.dumps(materials_resources.audit(db, home / "state/logs", runtime["runId"])), flush=True)
        except Exception as exc:
            if original is None:
                raise
            original.add_note(f"隔离环境清理核对失败 {type(exc).__name__}: {exc}")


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


def verify_auth(gateway: str, key: str) -> None:
    request = {"model": "SmartXH", "messages": [{"role": "user", "content": "你好"}], "max_tokens": 8}
    with httpx.Client(base_url=gateway, trust_env=False, timeout=120) as chat:
        assert chat.get(API + "/status").status_code == 404
        assert chat.post("/v1/chat/completions", json=request).status_code in (401, 403)
        response = chat.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=request)
        assert response.raise_for_status().json()["choices"]


async def probe_search(gateway: str, *, head: database.Head | None = None, model: str = "SmartXH",
                       reader: str = "") -> set[str]:
    found = set()
    async with customer_stack.connect(gateway, model, **({"reader": reader} if reader else {})) as chat:
        for question, path in PROBES.items():
            reply = await chat.session.call_tool("get_sales_network_info", {"query": question})
            assert not reply.isError
            if head is not None:
                data = reply.structuredContent
                revision = data.get("materialsVersion"), data.get("materialsEpoch")
                if any(type(n) is not int for n in revision) or revision != (head.active, head.epoch):
                    raise ValueError("Retrieval came from a different materials publication")
            if any(r["relativePath"] == path and r["content"] for r in reply.structuredContent["results"]):
                found.add(question)
    return found


def _index_ready(client: httpx.Client, gateway: str, db: Path) -> tuple[str, int]:
    """Status polls and gateway health probes must not keep the worker busy."""
    cache = vector_store.cache_path(db)
    started = time.monotonic()
    last = None
    with httpx.Client(base_url=gateway, trust_env=False, timeout=5) as chat:
        while time.monotonic() - started < 600:
            current = status(client)
            phase, progress = current["hybridStatus"], current["indexProgress"]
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
            raise TimeoutError(f"No usable hybrid index, last status {last}")
    assert cache == db.parents[2] / "cache" / db.parent.name / vector_store.FILENAME
    uri = database.checked_file(cache).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        vector_store.check_format(connection)
        row = connection.execute("SELECT generation,revision,total,ready FROM metadata WHERE id=1").fetchone()
        generation, revision, total, ready = row
        assert ready and revision == current["revision"] == database.head(db).revision
        assert total == progress["done"] == progress["total"] > 0
        assert connection.execute("SELECT count(*) FROM vectors").fetchone()[0] == total
    print(f"{total} cached vectors, {cache.stat().st_size} bytes", flush=True)
    return generation, total


def _probe_hybrid(gateway: str, lexical: set[str], *, head: database.Head | None = None) -> set[str]:
    # Each managed MCP refreshes independently after the ready transaction.
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        semantic = asyncio.run(probe_search(gateway, head=head))
        if semantic > lexical:
            print(f"Same-database retrieval probes: lexical {len(lexical)}, hybrid {len(semantic)}", flush=True)
            return semantic
        time.sleep(0.5)
    raise AssertionError(f"No retrieval gain over {len(lexical)} lexical hits on the frozen deployment")


def rebuild_target(client: httpx.Client, gateway: str, db: Path) -> Rebuild:
    def profile() -> tuple:
        root = db.parents[3]
        if root not in _INITIALIZED or root / "home" != db.parents[2] or _identity(root) != _INITIALIZED[root]:
            raise ValueError("Unverified rebuild profile")
        return _INITIALIZED[root]

    profile()
    return Rebuild(db, gateway, str(client.base_url).rstrip("/"), profile, lambda: status(client),
                   _index_ready(client, gateway, db))


def verify_hybrid(client: httpx.Client, gateway: str, db: Path, lexical: set[str], key: str,
                  args: argparse.Namespace) -> int:
    home = db.parents[2]
    window = rebuild_target(client, gateway, db)
    settings = window.target.settings
    hits = _probe_hybrid(gateway, lexical, head=window.target.head)
    snapshot = status(client)
    assert snapshot["embeddingModel"] == settings.model and snapshot["embeddingDimensions"] == settings.dimensions
    assert snapshot["embeddingDevice"] and settings.dimensions
    print("Loaded", settings.model, snapshot["embeddingDevice"], settings.dimensions, snapshot["embeddingReason"],
          flush=True)
    prompt = retrieval.query_prompt(next(iter(PROBES)), settings)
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
        increment, observed = materials_latency.preemption(client, gateway, key, window, logs)
        failed |= int(not observed)
        if increment > 300:
            print(f"SmartXH first-token P95 increase {increment:.2f} ms exceeds 300 ms", file=sys.stderr)
            failed = 1
        if args.probe_timeout:
            from tests.materials_recovery import probe_timeout

            replacement = probe_timeout(home, window.runtime)
            if not replacement:
                return 1
    else:
        window.remove()
    ready = _index_ready(client, gateway, db)
    window.verify(ready, replacement)
    current = _probe_hybrid(gateway, lexical, head=window.target.head)
    assert current >= hits, "Missing original retrieval hits"
    window.verify(ready, replacement)
    mode = "Embedding fault recovery" if replacement else "Same-runtime cache rebuild"
    print(f"{mode} and same-publication hybrid MCP retrieval verified", flush=True)
    return failed


def _placement(client: httpx.Client, db: Path) -> tuple[str, str]:
    from tests.embedding_models import vram_mib
    import psutil

    home = db.parents[2]
    directory = state.state_dir(home / "config/vastarmorai.json", base=home / "state")
    runtime = state.read_state(directory)
    settings = EmbeddingSettings(**state.read_json(directory / runtime["runId"] / "materials-embedding.json"))
    info = status(client)
    assert processes.is_alive(runtime["processes"]["llama"]) and processes.is_alive(runtime["processes"]["embedding"])
    assert info["embeddingDimensions"] == settings.dimensions == 768
    # Exercise a full input before measuring the resident model and its buffers.
    vector, = request_embeddings(settings, ["A" * settings.input_bytes], timeout=2)
    assert len(vector) == 768
    process = psutil.Process(settings.pid)
    rss = sum(proc.memory_info().rss for proc in [process, *process.children(recursive=True)])
    usage = vram_mib(settings.pid)
    print(f"Embedding {info['embeddingDevice']} RSS {rss / 2**20:.1f} MiB, KFD VRAM MiB {usage}", flush=True)
    if info["embeddingDevice"] == "CPU":
        assert not usage
    return settings.digest, info["embeddingDevice"]


def verify_missing(client: httpx.Client, gateway: str, db: Path, selected: Path) -> None:
    assert database.snapshot(selected) == database.snapshot(db)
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
    asyncio.run(check_reader(gateway, published=True, official=False))
    with httpx.Client(base_url=gateway, trust_env=False, timeout=120) as chat:
        request = {"model": "SmartXH", "messages": [{"role": "user", "content": "你好"}], "max_tokens": 8}
        response = chat.post("/v1/chat/completions", json=request)
        assert response.raise_for_status().json()["choices"]
    print("Single-version migration, missing-model fallback, SmartXH and lexical MCP verified", flush=True)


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


async def check_reader(gateway: str, *, published: bool, official: bool = True) -> None:
    sku = "AH-9060XTLP16TSSB3N"
    async with customer_stack.connect(gateway, "SmartXH") as chat:
        reply = await chat.session.call_tool("get_products_info", {"query": sku})
        assert not reply.isError and reply.structuredContent["status"] in ("ok", "partial", "no_results")
        if published:
            prefix = "https://www.vastarmor.com.cn/" if official else "https://"
            assert any(sku in result["content"] and result["sourceUrl"].startswith(prefix)
                       for result in reply.structuredContent["results"])


async def full_update(client: httpx.Client, gateway: str, db: Path, *, manual: bool) -> None:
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
                await check_reader(gateway, published=False)
                next_probe = time.monotonic() + 60
            await asyncio.sleep(2)
        else:
            raise TimeoutError(f"Update exceeded the {budget} minute test budget")
    task = client.get(API + "/report", params={"id": task_id}).raise_for_status().json()
    report = task["report"]
    print(f"Update result after {time.monotonic() - started:.2f}s", task["status"], report.get("counts"), report.get("errors", [])[:8],
          "version", current["versionName"], "documents", current["documentCount"], "assets", current["assetCount"],
          "bytes", current["assetBytes"], flush=True)
    assert task["status"] == "success" and report["complete"] and not report["errors"]
    assert current["version"] == report["published"] == report["candidate"] > 1
    assert current["previousVersion"] == 1 and database.head(db).pending is None
    with database.reader(db) as connection:
        archived = connection.execute("SELECT count(DISTINCT digest) FROM source_pages WHERE version=?",
                                      (current["version"],)).fetchone()[0]
        assert archived > 0, "No original HTML archived"
        print(f"Distinct HTML originals {archived}", flush=True)
    await check_reader(gateway, published=True)
    await asyncio.sleep(3)  # Observe another scheduler tick after completion.
    tasks = client.get(API + "/history").raise_for_status().json()["items"]
    assert len(tasks) == 1 and tasks[0]["id"] == task_id and not status(client)["running"]

    print("Single update, publication and live MCP reads verified", flush=True)


async def conversations(gateway: str, args: argparse.Namespace, *, key: str = "") -> int:
    failed = 0
    mode = "hybrid" if key else "lexical"
    print(f"Starting {mode} customer audit", flush=True)
    checks = [("customer", lambda: customer_stack.audit(gateway, args.concurrency, model_key=key))]
    if args.check_routing:
        checks.append(("routing", lambda: customer_stack.audit_routing(gateway, model_key=key)))
    for label, check in checks:
        try:
            result = await check()
        except Exception as exc:
            print(f"{label} audit error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            result = 1
        print(f"{mode} {label} audit exit status {result}", flush=True)
        failed |= result
    return failed


async def scheduled_run(client: httpx.Client, gateway: str, db: Path, args: argparse.Namespace) -> int:
    # One SmartXH stack serves the customer probes and the live update checks.
    audit = asyncio.create_task(conversations(gateway, args)) if args.check_routing else None
    await full_update(client, gateway, db, manual=args.manual_update)
    return await audit if audit else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("--llama-install", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, required=True)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--concurrency", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--check-routing", action="store_true")
    parser.add_argument("--hybrid", action="store_true", help="Run EmbeddingGemma alongside SmartXH after migration")
    parser.add_argument("--switch-embedding", action="store_true", help="Verify Q8_0 rebuild and CPU placement")
    parser.add_argument("--skip-conversations", action="store_true", help="Omit the 15 customer cases")
    parser.add_argument("--latency", action="store_true", help="Compare 20+20 SmartXH first-token samples")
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
    parser.set_defaults(strict_cleanup=True)
    args = parser.parse_args()
    args.full_update |= args.manual_update
    if sys.platform != "linux" or not __debug__:
        parser.error("Requires native Linux with assertions enabled")
    if args.skip_conversations and args.check_routing:
        parser.error("--check-routing includes customer cases and cannot be paired with --skip-conversations")
    if args.latency and not args.hybrid:
        parser.error("--latency requires --hybrid")
    if args.switch_embedding and (not args.hybrid or args.probe_update):
        parser.error("--switch-embedding requires --hybrid and a stable database without --probe-update")
    if args.probe_timeout and not args.latency:
        parser.error("--probe-timeout requires --latency")
    if args.full_update and args.database:
        parser.error("--full-update must start from the bundled seed")
    if (args.full_update and not args.check_routing
            and any((args.hybrid, args.pause, args.probe_update, args.missing_embedding))):
        parser.error("Add --check-routing to include interactive and migration tests after --full-update")
    if args.save_database and (not args.full_update or not args.save_database.parent.is_dir()
                               or os.path.lexists(args.save_database)):
        parser.error("--save-database requires --full-update and a new file under an existing directory")
    for path in (args.llama_install / "bin/llama-server",
                 *(args.models_root / name for name in customer_stack.SMARTXH_FILES)):
        if not path.is_file():
            parser.error(f"Real model test requires {path}")
    with (workspace(smoke.PROJECT / "build", "materials-installed-") as root,
          verified_bundle(args.package.absolute(), args.sha256) as bundle):
        stage_test_launchers(bundle, (bundle / "VERSION.txt").read_text().strip())
        cli = bundle / "bin/vastarmorai-cli"
        failed = 0
        exported = root / "export.sqlite3"
        selected = root / "selected.sqlite3"
        with deployment(cli, root / "source", args, args.database) as (client, gateway, db, password):
            if args.full_update:
                failed = asyncio.run(scheduled_run(client, gateway, db, args))
                if args.save_database:
                    save_snapshot(client, db, args.save_database)
                if not args.check_routing:
                    return failed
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
                lexical = asyncio.run(probe_search(gateway))
            if args.latency:
                from tests.materials_benchmark import compare, measure

                before = asyncio.run(measure(gateway, db))
            if not args.full_update and not args.skip_conversations:
                failed = asyncio.run(conversations(gateway, args))
            if args.pause:
                pause_for_browser(client, root, password)
        key = secrets.token_urlsafe(24)
        with deployment(cli, root / "destination", args, exported, key=key) as (client, gateway, db, password):
            assert database.snapshot(exported) == database.snapshot(db)
            migrated = status(client)
            assert catalog(client)["items"] == items
            for field in ("version", "previousVersion", "documentCount", "assetCount", "assetBytes", "sections"):
                assert migrated[field] == original[field], field
            verify_auth(gateway, key)
            if args.hybrid:
                failed |= verify_hybrid(client, gateway, db, lexical, key, args)
                if args.latency:
                    after = asyncio.run(measure(gateway, db))
                    failed |= compare(before, after)
                if args.check_routing:
                    assert status(client)["hybridStatus"] == "ready"
                    failed |= asyncio.run(conversations(gateway, args, key=key))
                    assert status(client)["hybridStatus"] == "ready"
            if args.probe_update:
                task_id = begin_update(client, gateway)
            if args.switch_embedding:
                generation, count = _index_ready(client, gateway, db)
                digest, _ = _placement(client, db)
        if args.switch_embedding:
            for mode in ("auto", "cpu"):
                with deployment(cli, root / "destination", args, None, key=key,
                                restart=(password, mode)) as (client, gateway, db, _):
                    verify_auth(gateway, key)
                    current, total = _index_ready(client, gateway, db)
                    model, device = _placement(client, db)
                    assert total == count
                    if mode == "auto":
                        assert generation != current and digest != model
                        generation, digest = current, model
                    else:
                        assert device == "CPU" and generation == current and digest == model
                    _probe_hybrid(gateway, lexical)
            print("Same-profile model switch, automatic rebuild and CPU cache reuse verified", flush=True)
        assert database.head(db).pending is None
        if args.probe_update:
            from vastarmorai_service_manager.materials_sync.repository import Repository
            assert Repository(db).report(task_id)["status"] == "cancelled"
        if args.missing_embedding:
            with deployment(cli, root / "missing", args, selected, missing=True) as (client, gateway, db, _):
                verify_missing(client, gateway, db, selected)
        print("Single-file transfer, model auth, private logs and process cleanup verified", flush=True)
        return failed


if __name__ == "__main__":
    for signum in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda sig, _: sys.exit(128 + sig))
    raise SystemExit(main())
