"""Verify a native bundle's full lifecycle with an isolated, simulated llama service."""

from __future__ import annotations

import argparse
import base64
import errno
import hashlib
import json
import os
import random
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import tomllib
import uuid
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

import httpx

from vastarmorai_service_manager import processes, state
from vastarmorai_service_manager.config import read_json, resolve_path, validate_configuration_data
from vastarmorai_service_manager.preset import portable_preset
from vastarmorai_mcp_materials.config import MaterialSettings, material_io_path
from vastarmorai_mcp_materials.materials import MaterialIndex
from vastarmorai_mcp_websearch.network import WebError
from vastarmorai_mcp_websearch.references import load_reference_template, normalize_reference_url


PROJECT = Path(__file__).resolve().parents[1]
REFERENCE_HEADING = "\n\n可选参考网址（按问题选用）\n"


def verify_default_references(bundle: Path, configured: str) -> str:
    relative = Path("configure/websearch-references.json")
    source = PROJECT / relative
    packaged = bundle / relative
    obsolete = {"websearch-references.ini", "websearch-references.txt"}
    if (Path(configured) != relative
            or any(path.name.casefold() in obsolete and path.is_file() for path in bundle.rglob("*"))):
        raise ValueError("The default release must include the editable JSON references template only")
    source_bytes, entries = load_reference_template(source)
    with packaged.open("rb") as stream:
        packaged_bytes = stream.read(len(source_bytes) + 1)
    if packaged_bytes != source_bytes:
        raise ValueError("The packaged JSON references differ from the source template")

    # Assemble the expectation from validated source rows, independently of the
    # server's renderer. Do not pin an operator-editable release to a fixed list.
    groups: dict[str, list[str]] = {}
    seen: set[str] = set()
    url_characters = 0
    expected = ""
    for group, description, raw_url, _ in entries:
        try:
            url = normalize_reference_url(raw_url)
        except (ValueError, WebError):
            continue
        if url in seen:
            continue
        seen.add(url)
        if url_characters + len(url) > 2048:
            continue
        rows = groups.setdefault(group, [])
        rows.append(f"{description} = {url}")
        candidate = REFERENCE_HEADING + "\n\n".join(
            f"[{heading}]\n" + "\n".join(items) for heading, items in groups.items()
        )
        if len(candidate) <= 4096:
            expected = candidate
            url_characters += len(url)
        else:
            rows.pop()
            if not rows:
                del groups[group]
    return expected


def verify_default_models(bundle: Path, raw: dict) -> None:
    """Check both release presets before introducing any simulated model files."""
    expected = {
        "llamaServer": {
            "installDirectory": "../llama.cpp-bin",
            "modelsRoot": "../ModelsData/TransformerModels",
            "modelsPreset": "./configure/SmartXH.ini",
        },
        "embeddingServer": {
            "modelsPreset": "./configure/embeddinggemma-2.ini",
            "device": "auto",
            "queryTemplate": "task: search result | query: {query}",
            "documentTemplate": "title: {title} | text: {text}",
            "minSimilarity": 0.7,
            "inputBytes": 2000,
        },
    }
    for name, settings in expected.items():
        for key, value in settings.items():
            if raw[name].get(key) != value:
                raise ValueError(f"Standard release requires {name}.{key} = {value}")
        relative = Path(settings["modelsPreset"])
        if (bundle / relative).read_bytes() != portable_preset(PROJECT / relative).encode("utf-8"):
            raise ValueError(f"Packaged {name} preset differs from the source preset")


def verify_bundle_resources(bundle: Path) -> dict:
    """Check actual deployment resources before substituting the isolated smoke data."""
    config_path = bundle / "vastarmorai.json"
    # A release template must pass the current schema before any user migration.
    raw = validate_configuration_data(read_json(config_path))
    total_documents = 0
    warning_count = 0
    for service in raw["mcpServers"]:
        if service["type"] != "materials":
            continue
        settings = service["settings"]
        materials = resolve_path(settings["root"], config_path.parent)
        if not materials.is_relative_to(bundle.resolve()) or not material_io_path(materials).is_dir():
            raise RuntimeError(f"Bundled configuration does not locate its materials directory: {materials}")
        index = MaterialIndex(MaterialSettings(
            root=materials, default_limit=settings["defaultLimit"], max_limit=settings["maxLimit"],
            per_result_character_limit=settings["perResultCharacterLimit"],
            total_character_limit=settings["totalCharacterLimit"],
        ))
        count, diagnostics = index.diagnostic_snapshot()
        if not count:
            raise RuntimeError(f"Bundled materials for {service['id']} contain no usable MCP documents")
        total_documents += count
        warning_count += len(diagnostics)
    packages = ("vastarmorai-mcp-materials", "vastarmorai-mcp-websearch")
    schemas = [f"src/{name}/{name}.schema.json" for name in packages]
    for relative in ["vastarmorai.schema.json", *schemas]:
        schema = json.loads((bundle / relative).read_text(encoding="utf-8-sig"))
        if not isinstance(schema, dict):
            raise RuntimeError(f"Bundled schema is not a JSON object: {relative}")
    for name in ("llamaServer", "embeddingServer"):
        preset = resolve_path(raw[name]["modelsPreset"], config_path.parent)
        if not preset.is_relative_to((bundle / "configure").resolve()) or not preset.is_file():
            raise RuntimeError(f"Bundled {name} does not locate its model preset: {preset}")
    docs = [f"src/{name}/{name}.md" for name in packages]
    if (bundle / "configure/README.md").is_file():
        docs.append("configure/README.md")
    for relative in [
        "README.md", "docs/development.md", "docs/environment.md",
        "docs/materials-sync.md", "docs/materials-retrieval.md", *docs,
    ]:
        document = bundle / relative
        text = document.read_text(encoding="utf-8")
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
            link = urlsplit(target)
            if link.scheme or link.netloc or not link.path:
                continue
            destination = (document.parent / unquote(link.path)).resolve()
            if not destination.is_relative_to(bundle.resolve()) or not destination.exists():
                raise RuntimeError(f"Broken bundled documentation link in {relative}: {target}")
    print(f"Frozen smoke resources: {total_documents} packaged documents, {warning_count} parse warnings, "
          "schemas and relative documentation links verified", flush=True)
    return raw


def deployment_ports(count: int) -> range:
    # These listeners start in other processes, after the probes have closed.
    # A bind(0) block can be reused immediately by outgoing connections, especially
    # on Windows. Stay below the default Windows/Linux ephemeral and product ports.
    for _ in range(50):
        base = random.randint(16_384, 31_810 - count)
        ports = range(base, base + count)
        with ExitStack() as probes:
            for port in ports:
                probe = probes.enter_context(socket.socket())
                if os.name == "nt":
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                try:
                    probe.bind(("127.0.0.1", port))
                except OSError as exc:
                    if exc.errno not in {errno.EADDRINUSE, errno.EACCES, getattr(errno, "WSAEACCES", errno.EACCES)}:
                        raise
                    break
            else:
                return ports
    raise RuntimeError(f"Could not reserve {count} consecutive loopback ports for the test deployment")


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def command(
    executable: Path, arguments: list[str], directory: Path, environment: dict[str, str], *, timeout: float = 30,
    input_text: str | None = None,
) -> str:
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    result = subprocess.run(
        [str(executable), *arguments], cwd=directory, env=environment, input=input_text,
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, **options,
    )
    if result.returncode:
        raise RuntimeError(f"Frozen command failed ({result.returncode}): {arguments}\n{result.stdout}{result.stderr}")
    return result.stdout


def rpc_payload(response: httpx.Response) -> dict:
    response.raise_for_status()
    if "application/json" in response.headers.get("content-type", ""):
        return response.json()
    for line in response.text.splitlines():
        if line.startswith("data:"):
            return json.loads(line[5:].strip())
    raise RuntimeError("Frozen MCP response has no JSON-RPC payload")


def install_posix_fake_llama(binary: Path, source: Path) -> None:
    binary.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, binary.with_name(binary.name + ".py"))
    # Keep the shell as the supervised process so its executable identity stays stable.
    binary.write_text(
        f'#!/bin/sh\n{shlex.quote(sys.executable)} "$0.py" "$@"\nexit $?\n',
        encoding="utf-8", newline="\n",
    )
    binary.chmod(0o755)


def build_fake_llama(root: Path, source: Path | None = None) -> None:
    """Build the supplied test model as a supervised executable in an isolated installation."""
    source = source or Path(__file__).with_name("fake-llama-server.py")
    installation = root / "llama.cpp-bin"
    installation.mkdir()
    if os.name != "nt":
        install_posix_fake_llama(installation / "bin" / "llama-server", source)
        return
    build_directory = root / "fake-llama-build"
    build_directory.mkdir()
    temporary = build_directory / "temporary"
    temporary.mkdir()
    environment = isolated_environment(build_directory / "profile")
    environment.update({
        "PYINSTALLER_CONFIG_DIR": str(build_directory / "cache"),
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1",
        "TEMP": str(temporary), "TMP": str(temporary), "TMPDIR": str(temporary),
    })
    result = subprocess.run(
        [sys.executable, "-B", "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir",
         "--name", "llama-server", "--distpath", str(build_directory / "dist"),
         "--workpath", str(build_directory / "work"), "--specpath", str(build_directory), str(source)],
        cwd=build_directory, env=environment, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=180, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if result.returncode:
        raise RuntimeError(f"Simulated llama build failed ({result.returncode}):\n{result.stdout}{result.stderr}")
    (build_directory / "dist" / "llama-server").rename(installation / "bin")


def remember_runtime(runtime: dict, snapshots: dict[str, dict]) -> None:
    if not runtime.get("runId"):
        return
    for record in [*runtime.get("processes", {}).values(), runtime.get("supervisor")]:
        if record:
            processes.refresh_owned(record)
    snapshots[runtime["runId"]] = runtime


def run_records(runtime: dict) -> list[dict]:
    records = list(runtime.get("processes", {}).values())
    if runtime.get("supervisor"):
        records.append(runtime["supervisor"])
    return records


def fake_process_kinds(path: Path, offset: int, owned_pids: set[int]) -> set[str]:
    """Match this run's explicit fake-service records to confirmed owned PIDs."""
    try:
        with path.open("rb") as stream:
            stream.seek(offset)
            lines = stream.read().splitlines()
    except FileNotFoundError:
        return set()
    kinds = set()
    for line in lines:
        try:
            record = json.loads(line)
        except (ValueError, UnicodeError):
            # A concurrent append may leave the final line incomplete for this read.
            continue
        if record.get("pid") in owned_pids:
            if record.get("kind") == "server":
                flags = {arg.partition("=")[0] for arg in record["arguments"]}
                if "--models-preset" not in flags or "--models-dir" in flags:
                    raise RuntimeError("Expected llama-server to use only the configured preset")
            kinds.add(record.get("kind", ""))
    return kinds


def require_stopped(snapshots: list[dict], *, timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while True:
        pending = []
        for runtime in snapshots:
            for record in run_records(runtime):
                living = processes.all_alive(record)
                if living or record.get("identityUncertain"):
                    pending.append(record.get("name", str(record.get("pid"))))
        if not pending:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Frozen smoke could not confirm owned process exit: {pending}")
        time.sleep(0.05)


def cleanup_stack(config_path: Path, snapshots: dict[str, dict], stop: Callable[[str], None]) -> None:
    """Retire the private run, including descendants tracked before a failed CLI stop."""
    directory = state.state_dir(config_path, base=config_path.parent.parent / "state")
    errors = []
    try:
        current = state.read_state(directory)
        if current and state.canonical_config(current.get("configPath")) == config_path.resolve():
            remember_runtime(current, snapshots)
            stop(current["runId"])
    except Exception as exc:
        errors.append(str(exc))
    for name in ("last-run.json", "runtime.json"):
        try:
            saved = state.read_json(directory / name)
            if saved and state.canonical_config(saved.get("configPath")) == config_path.resolve():
                remember_runtime(saved, snapshots)
        except Exception as exc:
            errors.append(str(exc))
    for runtime in reversed(list(snapshots.values())):
        for record in reversed(run_records(runtime)):
            try:
                if not processes.terminate_owned(record):
                    errors.append(f"Unable to confirm termination of {record.get('name', record.get('pid'))}")
            except Exception as exc:
                errors.append(str(exc))
    require_stopped(list(snapshots.values()))
    if errors:
        raise RuntimeError("Test stack cleanup failed:\n" + "\n".join(errors))


def service_diagnostics(config: Path) -> None:
    for path in sorted((config.parent.parent / "state/logs").glob("*/*.log")):
        print(f"\nFrozen smoke diagnostics [{path.parent.name}/{path.name}]\n"
              + path.read_text(encoding="utf-8", errors="replace")[-12000:], flush=True)


def verify_session_reader(client: httpx.Client, gateway: str, admin: str, csrf: str) -> tuple[str, str]:
    """Read live frames before publication, then open the same archived branch."""
    conversation = "frozen-session-reader"
    writer = gateway + "/vastarmorai/archive/"
    headers = {"Origin": gateway, "X-Archive-Source": "7c" * 32}
    sessions = admin + "/vastarmorai/admin/api/sessions"
    opened = client.post(writer + "open", headers=headers, json={"convId": conversation}).raise_for_status().json()
    reservation = None
    if opened["revision"] == 0:
        frame = {"convId": conversation, "epoch": opened["epoch"], "messageId": "v2", "generation": 1}
        started = client.post(writer + "live", headers=headers, json={
            **frame, "op": "start", "seq": 0, "title": conversation,
            "node": {"id": "v2", "parent": "prompt", "role": "assistant", "type": "text", "timestamp": 3},
        }).raise_for_status().json()
        reservation = started["archiveId"]
        detail = sessions + "/" + reservation
        catalog = client.get(sessions + "/live").raise_for_status().json()
        state = client.get(detail + "/state").raise_for_status().json()
        if state["revision"] != 0 or reservation not in {item["id"] for item in catalog["sessions"]}:
            raise RuntimeError("Frozen admin cannot open a conversation before its first archive commit")
        cursor = None
        for seq, fragment in enumerate(("v", "2"), 1):
            client.post(writer + "live", headers=headers, json={
                **frame, "op": "patch", "run": started["run"], "archiveId": reservation,
                "seq": seq, "contentOffset": seq - 1, "content": fragment,
            }).raise_for_status()
            query = {"message": "v2"}
            if cursor:
                query["cursor"] = cursor
            preview = client.get(detail + "/live", params=query).raise_for_status().json()
            if preview["body"]["content"] != fragment or preview["body"]["contentOffset"] != seq - 1:
                raise RuntimeError("Frozen admin did not receive the uncommitted message in order")
            cursor = preview["cursor"]
        common = {"convId": conversation, "epoch": opened["epoch"], "revision": 1}
        records = {"header": {"id": conversation, "name": conversation, "currNode": "v2", "lastModified": 3}}
        for stamp, (key, parent, role) in enumerate((
            ("prompt", None, "user"), ("v1", "prompt", "assistant"), ("v2", "prompt", "assistant"),
        ), 1):
            records["message:" + key] = {"id": key, "convId": conversation, "role": role, "type": "text",
                                         "parent": parent, "timestamp": stamp, "content": key}
        items = []
        for key, record in records.items():
            content = json.dumps(record).encode()
            digest = hashlib.sha256(content).hexdigest()
            items.append({"key": key, "size": len(content), "sha256": digest})
            client.post(writer + "chunk", headers=headers, json={
                **common, "key": key, "sha256": digest, "index": 0, "total": 1,
                "data": base64.b64encode(content).decode("ascii"),
            }).raise_for_status()
        client.post(writer + "commit", headers=headers, json={
            **common, "baseline": True, "items": items, "originals": [],
        }).raise_for_status()
    rows = client.get(sessions).raise_for_status().json()["sessions"]
    archived = next(row for row in rows if row["title"] == conversation)
    if reservation is not None and archived["id"] != reservation:
        raise RuntimeError("First publication replaced the live session identity")
    detail = sessions + "/" + archived["id"]
    tree = client.get(detail + "/tree").raise_for_status().json()
    parents = {node["id"]: node["parent"] for node in tree["nodes"]}
    if tree["currNode"] != "v2" or parents != {"prompt": None, "v1": "prompt", "v2": "prompt"}:
        raise RuntimeError("Frozen session reader did not recover the archived branch topology")
    selected = ["prompt", "v2"]
    result = client.post(detail + "/messages/read", headers={"Origin": admin, "X-CSRF-Token": csrf},
                         json={"revision": tree["revision"], "ids": selected}).raise_for_status().json()
    if result["consumed"] != len(selected) or [message["content"] for message in result["messages"]] != selected:
        raise RuntimeError("Frozen session reader returned the wrong branch")
    state = client.get(detail + "/state").raise_for_status().json()
    snapshot = client.get(detail + "/tree", params={"snapshot": 1}).raise_for_status().json()
    view = client.get(detail + "/view", params={"selected": selected[-1]}).raise_for_status().json()
    if not (state["revision"] == view["revision"] == snapshot["revision"] == tree["revision"]
            and snapshot["nodes"] == tree["nodes"] and view["selectedId"] == selected[-1]
            and [node["id"] for node in view["nodes"]] == selected):
        raise RuntimeError("Frozen session reader returned an inconsistent first view or index snapshot")
    answer = next(message for message in view["messages"] if message["id"] == selected[-1])
    exported = client.get(detail + "/messages/" + answer["_archiveExportId"] + "/export",
                          params={"revision": view["revision"]}).raise_for_status()
    if answer["_archiveSHA256"] != hashlib.sha256(exported.content).hexdigest():
        raise RuntimeError("Frozen session reader reported a different SHA-256 than its committed message")
    return str(exported.url), answer["_archiveSHA256"]


def verify_webengine(runtime: dict, port: int, bundle: Path, password: str,
                     *, export: tuple[str, str] | None = None) -> None:
    """Use a fresh Qt profile per run, including after service restart."""
    from scripts.temporary_workspace import temporary_workspace

    with temporary_workspace(bundle, "qt-smoke-") as temporary:
        root = Path(temporary)
        env = dict(isolated_environment(root), QT_QPA_PLATFORM="offscreen",
                   TMPDIR=str(root), TEMP=str(root), TMP=str(root), XDG_RUNTIME_DIR=str(root))
        for name in ("QTWEBENGINE_DISABLE_SANDBOX", "QTWEBENGINE_CHROMIUM_FLAGS", "QTWEBENGINE_REMOTE_DEBUGGING",
                     "DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY"):
            env.pop(name, None)
        case = {
            "runId": runtime["runId"], "port": port, "password": password,
            "supervisor": {key: runtime["supervisor"][key] for key in ("pid", "createTime", "executablePath")},
        }
        if export is None:
            case["setupPath"] = runtime["adminSetupCodePath"]
        else:
            case["url"], case["sha256"] = export
        subprocess.run([sys.executable, "-I", "-B", PROJECT / "tests/qt_webengine_smoke.py"],
                       input=json.dumps(case).encode(), env=env, cwd=root, check=True, timeout=75)
    if export is None:
        print("Qt WebEngine first-time setup and login passed", flush=True)
    else:
        print("Qt WebEngine login, download cancellation and export digest passed", flush=True)


def verify_log_reader(client: httpx.Client, api: str, runtime: dict, raw: dict) -> None:
    catalog = client.get(api + "/logs").raise_for_status().json()
    files = {source["id"]: source["files"] for source in catalog["sources"]}
    expected = {"launcher", "supervisor", "gateway", "llama", *(service["id"] for service in raw["mcpServers"])}
    if raw.get("materialsSync", {}).get("hybrid"):
        expected.add("embedding")
    if catalog["runId"] != runtime["runId"] or set(files) != expected:
        raise RuntimeError("Frozen logs did not list the roles for this run")
    current = next(file for file in files["supervisor"] if file["generation"] == 0)
    page = client.get(api + "/logs/supervisor/files/0", params={"identity": current["identity"]})
    tail = page.raise_for_status().json()["text"]
    if f"runId={runtime['runId']} role=supervisor" not in tail:
        raise RuntimeError("Frozen logs did not read the running supervisor's output")


def verify_endpoints(runtime: dict, raw: dict, packaged_materials: bool, bundle: Path,
                     expected_references: dict[str, str], *, password: str, first_launch: bool) -> None:
    gateway = runtime["endpoints"]["gateway"]
    icons = {
        kind: (bundle / "_internal" / f"vastarmorai_mcp_{kind}" / "assets/icon.svg").read_bytes()
        for kind in {service["type"] for service in raw["mcpServers"]}
    }
    if len(set(icons.values())) != len(icons):
        raise RuntimeError("The frozen MCP services must have distinct icons")

    headers = {
        "accept": "application/json, text/event-stream", "content-type": "application/json",
        "origin": gateway,
    }
    with httpx.Client(trust_env=False, timeout=10) as client:
        admin = "http://127.0.0.1:" + str(raw["admin"]["port"])
        # A freshly extracted Windows bundle can take longer on its first static-file access.
        admin_page = client.get(admin + "/", timeout=60)
        admin_page.raise_for_status()
        scripts = re.findall(r'<script\b[^>]*\bsrc="([^"]+)"', admin_page.text)
        if not scripts:
            raise RuntimeError("Frozen admin page did not serve its compiled frontend")
        for asset in scripts:
            path = "/" + asset.lstrip("/")
            content = client.get(admin + path).raise_for_status().content
            if not content or client.get(gateway + path).content == content:
                raise RuntimeError("Chat gateway must not serve the administration frontend")
        if client.get(gateway + "/vastarmorai/admin/api/session").status_code != 404:
            raise RuntimeError("Chat gateway exposed a management route")
        api = admin + "/vastarmorai/admin/api"
        if client.get(api + "/session").raise_for_status().json() != {"authenticated": False}:
            raise RuntimeError("Frozen admin unexpectedly has an authenticated session")
        setup = client.get(api + "/setup").raise_for_status().json()
        if setup["setupRequired"] is not first_launch or ("adminSetupCodePath" in runtime) != first_launch:
            raise RuntimeError("Frozen admin setup state does not match the expected lifecycle")
        if first_launch:
            config = Path(runtime["configPath"])
            directory = state.state_dir(config, base=config.parent.parent / "state")
            code_path = directory / runtime["runId"] / "admin-setup.code"
            if (Path(runtime["adminSetupCodePath"]) != code_path
                    or setup["codePath"] != code_path.relative_to(directory.parent.parent).as_posix()):
                raise RuntimeError("Frozen admin setup file location does not match its run")
            if client.get(api + "/services").status_code != 401:
                raise RuntimeError("Frozen admin allowed management before first-time setup")
            if packaged_materials:
                verify_webengine(runtime, raw["admin"]["port"], bundle, password)
            else:
                client.post(api + "/setup", headers={"Origin": admin}, json={
                    "code": code_path.read_text().strip(), "password": password,
                }).raise_for_status()
            if code_path.exists() or client.get(api + "/session").raise_for_status().json() != {"authenticated": False}:
                raise RuntimeError("Frozen admin kept a used setup code or auto-authenticated the API client")
        login = client.post(api + "/login", headers={"Origin": admin}, json={"password": password}).raise_for_status()
        task = {"id": str(uuid.uuid4()), "token": os.urandom(32).hex()}
        for event in ("start", "heartbeat", "finish"):
            data = {**task, "state": "cancelled", "elapsedMs": 0} if event == "finish" else task
            reply = client.post(gateway + "/vastarmorai/tasks/" + event, headers={"Origin": gateway}, json=data)
            if reply.status_code != 204:
                raise RuntimeError(f"Frozen task {event} failed, HTTP {reply.status_code}")
        verify_log_reader(client, api, runtime, raw)
        export, digest = verify_session_reader(client, gateway, admin, login.json()["csrfToken"])
        if packaged_materials:
            verify_webengine(runtime, raw["admin"]["port"], bundle, password, export=(export, digest))
        listed = client.get(api + "/services")
        listed.raise_for_status()
        if {service["id"] for service in listed.json()["services"]} != {service["id"] for service in raw["mcpServers"]}:
            raise RuntimeError("Frozen admin service list differs from the deployment configuration")
        client.get(api + "/analytics").raise_for_status()
        root_response = client.get(gateway + "/")
        root_response.raise_for_status()
        chat_dir = bundle / "_internal/chat-ui"
        bundled_chat = (chat_dir / "index.html").read_bytes().decode("utf-8")
        original, injections = re.subn(
            r'<script id="vastarmorai-bootstrap">.*?</script>\n', "", root_response.text, flags=re.DOTALL,
        )
        if injections != 1 or original != bundled_chat:
            raise RuntimeError("Frozen gateway must serve the matched chat UI with exactly one MCP bootstrap")
        references = re.findall(r"""<(?:link|script)\b[^>]*?\b(?:href|src)=["']([^"']+)["']""", original, re.I)
        asset_paths = {ref.path for ref in map(urlsplit, references)
                       if not (ref.scheme or ref.netloc) and ref.path.endswith((".css", ".js"))}
        if {Path(path).suffix for path in asset_paths} != {".css", ".js"}:
            raise RuntimeError("Frozen chat page must reference both local JavaScript and CSS")
        for path in sorted(asset_paths):
            url = httpx.URL(gateway + "/").join(path)
            asset = client.get(url)
            asset.raise_for_status()
            if asset.content != (chat_dir / url.path.lstrip("/")).read_bytes():
                raise RuntimeError(f"Frozen gateway served different chat asset contents at {url.path}")
        raw_home = client.get(runtime["endpoints"]["llama"] + "/")
        if raw_home.status_code != 200 or "fake llama" not in raw_home.text:
            raise RuntimeError("The isolated raw llama endpoint lost its native UI")
        health = client.get(gateway + raw["gateway"]["healthPath"])
        health.raise_for_status()
        if health.json().get("status") != "ok":
            raise RuntimeError("Frozen gateway health is not ready")
        for service in raw["mcpServers"]:
            verify_service(client, gateway, runtime, service, headers, packaged_materials, icons[service["type"]],
                           expected_references.get(service["id"], ""))


def source_version(directory: Path) -> str:
    with (directory / "pyproject.toml").open("rb") as stream:
        return tomllib.load(stream)["project"]["version"]


def verify_websearch_metadata(instructions: str, listed: list[dict], reference_block: str) -> None:
    contracts = PROJECT / "src/vastarmorai-mcp-websearch/src/vastarmorai_mcp_websearch/contracts"
    registry = json.loads((contracts / "tools.json").read_text(encoding="utf-8"))
    if instructions != registry["instructions"]:
        raise RuntimeError("Frozen web search instructions differ from the source contract")
    if [tool["name"] for tool in listed] != [tool["name"] for tool in registry["tools"]]:
        raise RuntimeError("Frozen web search tools differ from the source registry")
    for tool, definition in zip(listed, registry["tools"], strict=True):
        name = definition["name"]
        expected = definition["description"] + (reference_block if name == "web_search" else "")
        if tool["description"] != expected:
            raise RuntimeError(f"Frozen {name} did not publish the expected description and references")
        if any(tool.get(field) != definition.get(field) for field in ("title", "annotations")):
            raise RuntimeError(f"Frozen {name} title or annotations differ from the source contract")
        schema = json.loads((contracts / f"{name}.schema.json").read_text(encoding="utf-8"))
        if tool["inputSchema"] != schema:
            raise RuntimeError(f"Frozen {name} input schema differs from the source contract")


def verify_service(
    client: httpx.Client, gateway: str, runtime: dict, service: dict,
    headers: dict[str, str], packaged_materials: bool, expected_icon: bytes, expected_references: str,
) -> None:
    service_id = service["id"]
    mcp_url = f"{gateway}/{service_id}/mcp"
    mcp_health = client.get(runtime["endpoints"][service_id].rsplit("/", 1)[0] + "/health")
    mcp_health.raise_for_status()
    if service["type"] == "materials":
        document_count = mcp_health.json()["documentCount"]
        if document_count < 1 or (not packaged_materials and document_count != 1):
            raise RuntimeError(f"Unexpected frozen MCP document count: {document_count}")
    initialized = client.post(mcp_url, headers=headers, json={
        "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "frozen-smoke", "version": "1"},
        },
    })
    handshake = rpc_payload(initialized)["result"]
    info = handshake["serverInfo"]
    if info.get("name") != service_id or not info.get("version"):
        raise RuntimeError(f"Unexpected frozen MCP identity for {service_id}")
    if service["type"] in {"materials", "websearch"}:
        package = "vastarmorai-mcp-" + service["type"]
        if info["version"] != source_version(PROJECT / "src" / package):
            raise RuntimeError(f"Frozen {package} handshake version differs from its source project")
    expected_src = "data:image/svg+xml;base64," + base64.b64encode(expected_icon).decode("ascii")
    if info.get("icons") != [{"mimeType": "image/svg+xml", "src": expected_src}]:
        raise RuntimeError(f"Frozen MCP handshake does not match the packaged SVG for {service_id}")
    headers = dict(headers)
    headers.update({"mcp-session-id": initialized.headers["mcp-session-id"],
                    "mcp-protocol-version": "2025-06-18"})
    client.post(mcp_url, headers=headers, json={
        "jsonrpc": "2.0", "method": "notifications/initialized",
    }).raise_for_status()
    listed = client.post(mcp_url, headers=headers, json={
        "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {},
    })
    listed_tools = rpc_payload(listed)["result"]["tools"]
    names = {item["name"] for item in listed_tools}
    if service["type"] == "materials":
        verify_materials_tool(client, mcp_url, headers, names, service, packaged_materials)
    elif service["type"] == "websearch":
        verify_websearch_metadata(handshake.get("instructions", ""), listed_tools, expected_references)
        response = client.post(mcp_url, headers=headers, json={
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "web_search_status", "arguments": {}},
        })
        result = rpc_payload(response)["result"]
        payload = result["structuredContent"]
        if (result.get("isError") or json.loads(result["content"][0]["text"]) != payload
                or payload["settings"]["provider"] != service["settings"].get("provider", "auto")):
            raise RuntimeError("Frozen web search status disagrees with its configuration")
    client.delete(mcp_url, headers=headers).raise_for_status()


def verify_materials_tool(
    client: httpx.Client, mcp_url: str, headers: dict[str, str], names: set[str],
    service: dict, packaged_materials: bool,
) -> None:
    expected = {"get_products_info", "get_service_support_info", "get_social_media_info",
                "get_sales_network_info", "get_about_vastarmor_info"}
    if packaged_materials:
        expected.add("get_knowledge_info")
    if names != expected:
        raise RuntimeError(f"Frozen MCP tools differ: {names}")
    query = ""
    expected_source = f"https://example.test/{service['id']}"
    if packaged_materials:
        manifest = Path(service["settings"]["root"]) / "_maintenance/source-manifest.json"
        products = json.loads(manifest.read_text(encoding="utf-8"))["products"]
        for product in products:
            sku = re.search(r"\b(?:AH-[A-Z0-9]+(?:-[A-Z0-9]+)*|VST\d[A-Z0-9]+)\b", product["model"], re.I)
            if sku:
                query = f"产品编号 {sku.group()} 的规格是什么？"
                expected_source = product["source_url"]
                break
        else:
            raise RuntimeError("Packaged materials have no product with a queryable SKU")
    called = client.post(mcp_url, headers=headers, json={
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "get_products_info", "arguments": {"query": query, "limit": 1}},
    })
    result = rpc_payload(called)["result"]
    if result.get("isError"):
        raise RuntimeError(f"Frozen MCP product lookup failed for {query!r}: {result}")
    rows = result["structuredContent"]["results"]
    if len(rows) != 1 or rows[0]["sourceUrl"] != expected_source or not rows[0]["content"].strip():
        raise RuntimeError(f"Frozen MCP did not return product content from {expected_source} for {query!r}")


def toggle_reference_fixtures(raw: dict, expected: dict[str, str]) -> None:
    """Edit only the isolated files; exercise both directions even for an initially empty template."""
    for service in raw["mcpServers"]:
        if service["type"] != "websearch" or "referencesFile" not in service["settings"]:
            continue
        service_id = service["id"]
        fixture = Path(service["settings"]["referencesFile"])
        if expected[service_id]:
            write_json(fixture, {"groups": []})
            expected[service_id] = ""
        else:
            # Use enough short URLs to detect a frozen executable with the old count cap.
            groups = []
            sections = []
            for label, first, last in (("乙", 1, 20), ("甲", 21, 40)):
                name = f"{service_id} · {label}"
                entries = [{"description": f"入口 {i}", "url": f"https://example.org/r/{i}"}
                           for i in range(first, last + 1)]
                groups.append({"name": name, "references": entries})
                sections.append(f"[{name}]\n" + "\n".join(
                    f"入口 {i} = https://example.org/r/{i}" for i in range(first, last + 1)
                ))
            groups.append({"name": "空组", "references": []})
            write_json(fixture, {"groups": groups})
            expected[service_id] = REFERENCE_HEADING + "\n\n".join(sections)


def verify_maintenance_stop(installation: Path, run_id: str, stop: Callable[[str, str], None]) -> None:
    """Exercise the actual helper handshake against the frozen stack, stopping before native installation."""
    from vastarmorai_service_manager import lifecycle_gate as gate
    from vastarmorai_service_manager.maintenance_runtime import drained

    stage = installation / ".vastarmorai-test-gate"
    if not stage.is_dir() or not stage.resolve().is_relative_to((PROJECT / "build").resolve()):
        raise RuntimeError("Maintenance smoke requires a staged installation")
    idle = processes.windows_programs_idle
    with (
        patch.object(gate, "_staged", return_value=stage),
        patch.object(gate, "_catalog", return_value=stage / "catalog"),
        patch.object(processes, "windows_programs_idle", lambda _: idle(installation)),
    ):
        with gate.maintenance_intent() as records:
            if [entry["runId"] for entry in records] != [run_id] or gate.registered_windows():
                raise RuntimeError("Unexpected active instance or window in the isolated installation")
            with drained(records) as tokens:
                expired = tokens[run_id]
        # A delayed helper child cannot turn a cancelled update into an ordinary stop.
        try:
            stop(run_id, expired)
        except RuntimeError:
            pass
        else:
            raise RuntimeError("An expired maintenance stop was accepted")
        with gate.maintenance_intent() as records:
            if [entry["runId"] for entry in records] != [run_id] or gate.registered_windows():
                raise RuntimeError("An expired request disturbed the running installation")
            with drained(records) as tokens:
                gate.commit_windows()
                stop(run_id, tokens[run_id])
            gate.confirm_idle()
    print("Maintenance drain, RunId stop and release of all runtime locks passed", flush=True)


def verify_lifecycle(
    executable: Path, config_path: Path, raw: dict, environment: dict[str, str], *,
    installation: Path, packaged_materials: bool, expected_references: dict[str, str],
) -> None:
    root = config_path.parent
    working_directory = root / "other working directory"
    working_directory.mkdir()
    snapshots: dict[str, dict] = {}
    config_arguments = ["--RuntimeConfig", str(config_path)]
    fake_records = Path(environment["VASTARMORAI_FAKE_RECORD_FILE"])

    def running_status(record_offset: int) -> dict:
        runtime = json.loads(command(executable, ["--Status", "--Json", *config_arguments], working_directory, environment))
        remember_runtime(runtime, snapshots)
        if runtime.get("status") != "running" or not runtime.get("supervisorAlive"):
            raise RuntimeError("Frozen supervisor is not running")
        if Path(runtime["configPath"]).resolve() != config_path.resolve():
            raise RuntimeError("Frozen supervisor selected the wrong data directory")
        if runtime.get("processStates") != dict.fromkeys(
            ["llama", "gateway", *(service["id"] for service in raw["mcpServers"])], "running",
        ):
            raise RuntimeError(f"Frozen component states are incomplete: {runtime.get('processStates')}")
        deadline = time.monotonic() + 10
        while True:
            owned = {item["pid"] for item in processes.all_alive(runtime["processes"]["llama"])}
            if {"server", "child", "grandchild"} <= fake_process_kinds(fake_records, record_offset, owned):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Frozen fake llama did not create its child and grandchild")
            time.sleep(0.05)
        remember_runtime(runtime, snapshots)
        return runtime

    def stop(run_id: str, token: str | None = None) -> None:
        action = "_maintenance_stop" if token else "--Stop"
        command(executable, [action, "--RunId", run_id, *config_arguments],
                working_directory, environment, timeout=60, input_text=token)

    try:
        first_offset = fake_records.stat().st_size if fake_records.exists() else 0
        command(executable, ["--Start", "--Detach", *config_arguments], working_directory, environment, timeout=150)
        current = running_status(first_offset)
        if not packaged_materials:
            # Local builds have both source UI assets. A standalone package check need not have them.
            source = [sys.executable, "-I", "-B", "-m", "vastarmorai_service_manager"]
            options = dict(cwd=working_directory, env=environment, capture_output=True, timeout=45, encoding="utf-8")
            report = subprocess.run([*source, "--Status", "--Json"], check=True, **options)
            peer = json.loads(report.stdout)
            if peer.get("runId") != current["runId"] or not peer.get("supervisorAlive"):
                raise RuntimeError("Source launcher cannot find the frozen supervisor in the same HOME")
            duplicate = subprocess.run([*source, "--Start", "--Detach"], **options)
            if duplicate.returncode != 1 or "已经运行" not in duplicate.stderr:
                raise RuntimeError("Source launcher did not reject a duplicate start: " + duplicate.stderr)
        logs = command(executable, ["--Logs", "--Role", "supervisor", "--Lines", "10", *config_arguments],
                       working_directory, environment)
        if "[supervisor.log]" not in logs:
            raise RuntimeError("Frozen launcher did not locate supervisor logs")
        password = os.urandom(24).hex()
        verify_endpoints(current, raw, packaged_materials, installation, expected_references,
                         password=password, first_launch=True)
        has_fixtures = any(service["type"] == "websearch" and "referencesFile" in service["settings"]
                           for service in raw["mcpServers"])
        for _ in range(2 if has_fixtures else 1):
            toggle_reference_fixtures(raw, expected_references)
            previous_id = current["runId"]
            record_offset = fake_records.stat().st_size
            command(executable, ["--Restart", "--Detach", *config_arguments], working_directory, environment, timeout=180)
            current = running_status(record_offset)
            if current["runId"] == previous_id:
                raise RuntimeError("Frozen restart did not create a new supervisor instance")
            require_stopped([snapshots[previous_id]])
            verify_endpoints(current, raw, packaged_materials, installation, expected_references,
                             password=password, first_launch=False)
        if packaged_materials:
            verify_maintenance_stop(installation, current["runId"], stop)
        else:
            stop(current["runId"])
        final = json.loads(command(executable, ["--Status", "--Json", *config_arguments], working_directory, environment))
        if final.get("status") != "stopped":
            raise RuntimeError("Frozen stop did not report stopped state")
        require_stopped(list(snapshots.values()))
    except BaseException:
        service_diagnostics(config_path)
        raise
    finally:
        try:
            cleanup_stack(config_path, snapshots, stop)
        except Exception:
            service_diagnostics(config_path)
            raise


def isolated_launcher(bundle: Path, root: Path) -> Path:
    """Exercise installation-scoped locks without touching the supplied bundle."""
    name = "vastarmorai-cli.exe" if os.name == "nt" else "vastarmorai-cli"
    for role in ("cli", "gui", "maintenance"):
        program = "vastarmorai-" + role + (".exe" if os.name == "nt" else "")
        shutil.copy2(bundle / program, root / program)
    shutil.copytree(state.io_directory(bundle / "_internal"), state.io_directory(root / "_internal"), symlinks=True)
    shutil.copytree(state.io_directory(bundle / "defaults"), state.io_directory(root / "defaults"))
    version = source_version(PROJECT)
    (root / "VERSION.txt").write_text(version + "\n", encoding="ascii")
    if os.name == "nt":
        gate = root / ".vastarmorai-test-gate"
        gate.mkdir()
        (gate / "version").write_text(version + "\n", encoding="ascii")
        (gate / "generation").write_text(os.urandom(16).hex() + "\n", encoding="ascii")
        (gate / "runtime.lock").touch()
    else:
        from scripts.linux_package import stage_test_launchers

        stage_test_launchers(root, version)
    return root / name


def profile_environment(profile: Path) -> dict[str, str]:
    """Keep the frozen launcher's automatically initialized user files inside the test workspace."""
    # Windows checks that the known folders under USERPROFILE exist before CLI startup.
    local = profile / "AppData/Local"
    roaming = profile / "AppData/Roaming"
    for folder in (local, roaming):
        folder.mkdir(parents=True, exist_ok=True)
    (profile / "runtime").mkdir(mode=0o700, exist_ok=True)
    return {
        "HOME": str(profile), "USERPROFILE": str(profile), "LOCALAPPDATA": str(local),
        "APPDATA": str(roaming), "XDG_RUNTIME_DIR": str(profile / "runtime"), "VASTARMORAI_HOME": "",
        "LLAMA_CACHE": str(profile / "llama-cache"),
        **{f"XDG_{area}_HOME": str(profile / area.lower()) for area in ("CONFIG", "DATA", "STATE", "CACHE")},
    }


def profile_config(environment: dict[str, str]) -> Path:
    """Expected path for the profiles without a persistent setting."""
    override = environment.get("VASTARMORAI_HOME")
    key = "LOCALAPPDATA" if os.name == "nt" else "XDG_DATA_HOME"
    home = Path(override) if override else Path(environment[key]) / "vastarmorai"
    return home / "config/vastarmorai.json"


def isolated_environment(profile: Path) -> dict[str, str]:
    env = dict(os.environ, **profile_environment(profile))
    for name in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "_VASTARMORAI_HOME_HANDOFF",
                 "LLAMA_API_KEY", "LLAMA_ARG_API_KEY_FILE"):
        env.pop(name, None)
    return env


def verify_installation_gate(executable: Path, env: dict[str, str]) -> Path:
    """Exercise the public wrapper and the binary in a disposable installation."""
    root = executable.parent
    gate = root / ".vastarmorai-test-gate"
    public = executable if os.name == "nt" else root / "bin" / executable.name
    expected = "vastarmorai-cli " + source_version(PROJECT)
    if command(public, ["--Version"], root, env).strip() != expected:
        raise RuntimeError("Public launcher returned the wrong version")
    marker = gate / "maintenance"
    marker.write_text("{}", encoding="ascii")
    try:
        for binary in {public, executable}:
            result = subprocess.run([binary, "--Version"], env=env, cwd=root, capture_output=True, timeout=20)
            if not result.returncode:
                raise RuntimeError(f"Launcher ignored active package maintenance: {binary}")
    finally:
        marker.unlink()
    return public


def verify_desktop_entry(root: Path, config: Path, desktop: dict[str, str], terminal: dict[str, str]) -> None:
    """A second first-run launch should activate the first window and exit cleanly."""
    gui = root / ("vastarmorai-gui.exe" if os.name == "nt" else "bin/vastarmorai-gui")
    lock = state.state_dir(config, base=config.parent.parent / "state") / "desktop.lock"
    with (root / "desktop-test.log").open("w+b") as log:
        options = dict(cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        first = subprocess.Popen([gui], env=dict(desktop, QT_QPA_PLATFORM="offscreen"), **options)
        try:
            deadline = time.monotonic() + 40
            while not lock.is_file() and first.poll() is None and time.monotonic() < deadline:
                time.sleep(0.1)
            if lock.is_file():
                second = subprocess.run([gui], env=dict(terminal, QT_QPA_PLATFORM="offscreen"), **options, timeout=40)
                if second.returncode == 0 and first.poll() is None and not config.exists():
                    print("Frozen GUI: first-run window and single-instance activation passed", flush=True)
                    return
            log.seek(0)
            raise RuntimeError("Frozen GUI startup failed: " + log.read(4096).decode("utf-8", "replace"))
        finally:
            if first.poll() is None:
                first.terminate()
                try:
                    first.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    first.kill()
                    first.wait()


def verify_first_launch(root: Path, executable: Path, terminal: dict[str, str], expected_home: Path) -> None:
    """Compare independent CLI and GUI observations with the chosen directory."""
    def check_status(env: dict[str, str], home: Path) -> None:
        status = json.loads(command(executable, ["--Status", "--Json"], root, env))
        if (status.get("status") != "stopped"
                or Path(status["configPath"]).resolve() != (home / "config/vastarmorai.json").resolve()
                or home.exists()):
            raise RuntimeError(f"Frozen read-only status selected or initialized an unexpected directory: {status}")

    desktop = terminal.copy()
    if sys.platform == "linux":
        check_status(terminal, Path(terminal["VASTARMORAI_HOME"]))
        profile = Path(terminal["HOME"])
        setting = profile / ".config/vastarmorai/vastarmorai.conf"
        setting.parent.mkdir(parents=True)
        setting.write_text(f"VASTARMORAI_HOME={expected_home}\n", encoding="utf-8")
        setting.chmod(0o600)
        desktop.pop("VASTARMORAI_HOME")
        desktop.update(XDG_CONFIG_HOME=str(profile / "desktop-config"), XDG_DATA_HOME=str(profile / "desktop-data"))
        check_status(desktop, expected_home)
    check_status(terminal, expected_home)
    verify_desktop_entry(root, expected_home / "config/vastarmorai.json", desktop, terminal)


def version_directory(version: str) -> str:
    system = "windows" if os.name == "nt" else "linux"
    return f"vastarmorai-{version}-{system}-x86_64"


@contextmanager
def foreground_instance(executable: Path, cwd: Path, environment: dict[str, str], *, timeout: float = 90):
    """Exercise a real zero-argument launch, including the default configuration lookup."""
    config = profile_config(environment)
    directory = state.state_dir(config, base=config.parent.parent / "state")
    snapshots = {}

    def stop(run_id: str) -> None:
        command(executable, ["--Stop", "--RunId", run_id], cwd, environment, timeout=60)

    def status() -> dict:
        return json.loads(command(executable, ["--Status", "--Json"], cwd, environment))

    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with config.with_name("foreground.log").open("wb") as log:
        child = subprocess.Popen([str(executable)], cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        try:
            deadline = time.monotonic() + timeout
            while True:
                if child.poll() is not None:
                    raise RuntimeError(f"Zero-argument launcher exited before readiness ({child.returncode})")
                saved = state.read_state(directory)
                if saved and saved.get("status") == "running":
                    remember_runtime(saved, snapshots)
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Zero-argument launcher never became ready: {executable}")
                time.sleep(.1)
            current = status()
            if (child.poll() is not None or current.get("status") != "running" or not current.get("supervisorAlive")
                    or current["supervisor"]["pid"] != child.pid or current["runId"] != saved["runId"]
                    or state.canonical_config(current["configPath"]) != config.resolve()
                    or current["processStates"] != {"gateway": "running", "llama": "running"}):
                raise RuntimeError("Zero-argument launch did not run the expected foreground supervisor")
            yield current["runId"]
            stop(current["runId"])
            if child.wait(timeout=15) != 0 or status().get("status") != "stopped":
                raise RuntimeError("Foreground launcher did not stop cleanly")
            require_stopped(list(snapshots.values()))
        except BaseException:
            log.flush()
            print(config.with_name("foreground.log").read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
            service_diagnostics(config)
            raise
        finally:
            try:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=5)
            finally:
                cleanup_stack(config, snapshots, stop)


def verify_foreground_pair(executable: Path, environment: dict[str, str], *, root: Path) -> None:
    """Two users of the same binary have independent default data roots and supervisors."""
    cwd = root.parent
    shared = environment.copy()
    shared.pop("VASTARMORAI_FAKE_RECORD_FILE", None)
    users = [dict(shared, **profile_environment(cwd / name)) for name in ("用户 A", "用户 B")]
    ports = iter(deployment_ports(6))
    for user in users:
        config = profile_config(user)
        command(executable, ["--Initialize"], cwd, user)
        if not config.is_file() or not config.with_name("vastarmorai-secrets.json").is_file():
            raise RuntimeError("Frozen initialization did not create the per-user configuration and keys")
        test = json.loads(config.read_bytes())
        for service in test["mcpServers"]:
            service["enabled"] = False
        test["gateway"]["port"] = next(ports)
        test["publicUrl"] = f"http://127.0.0.1:{test['gateway']['port']}/"
        test["admin"]["port"] = next(ports)
        test["llamaServer"].update(
            preferredPort=next(ports), arguments=[], installDirectory=str(cwd / "llama.cpp-bin"),
            modelsRoot=str(cwd / "ModelsData/TransformerModels"), modelsPreset=str(root / "models.ini"),
        )
        test["startup"]["llamaPortSearchLimit"] = 1
        write_json(config, test)
        command(executable, ["--Initialize"], cwd, user)
        if json.loads(config.read_bytes()) != test:
            raise RuntimeError("Repeat initialization overwrote user settings")
    with foreground_instance(executable, cwd, users[0]) as first:
        with foreground_instance(executable, cwd, users[1]) as second:
            if first == second:
                raise RuntimeError("Distinct users shared a run ID")
        remaining = json.loads(command(executable, ["--Status", "--Json"], cwd, users[0]))
        if remaining.get("status") != "running" or remaining.get("runId") != first:
            raise RuntimeError("Stopping one user's foreground service affected the other")


def smoke_bundle(bundle: Path, *, packaged_materials: bool = False,
                 approved_references: bool = False) -> str:
    if __name__ == "__main__":
        sys.path.insert(0, str(PROJECT))
    from scripts.temporary_workspace import temporary_workspace

    bundle = bundle.resolve()
    build_root = PROJECT / "build"
    corpus = "packaged materials" if packaged_materials else "isolated fixture materials"
    print(f"Frozen smoke: isolated full-stack lifecycle with fake llama and {corpus}, no real models", flush=True)
    with temporary_workspace(state.io_directory(build_root), "frozen-smoke-") as temporary:
        deployment = build_root / Path(temporary).name / "部署 with spaces"
        root = deployment / version_directory(source_version(PROJECT))
        root.mkdir(parents=True)
        binary = isolated_launcher(bundle, root)
        expected_home = deployment / "数据 C"
        override = deployment / "旧目录" if sys.platform == "linux" else expected_home
        environment = isolated_environment(deployment / "用户 C")
        environment.update({
            "PATH": str(Path(os.environ["SystemRoot"]) / "System32") if os.name == "nt" else "",
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1",
            "PYINSTALLER_RESET_ENVIRONMENT": "1", "VASTARMORAI_HOME": str(override),
            "PYINSTALLER_CONFIG_DIR": str(root / "runtime-cache"), "UV_CACHE_DIR": str(root / "uv-cache"),
            "TEMP": str(root), "TMP": str(root), "TMPDIR": str(root),
        })
        environment["VASTARMORAI_FAKE_RECORD_FILE"] = str(root / "fake-records.jsonl")
        executable = verify_installation_gate(binary, environment)
        verify_first_launch(root, executable, environment, expected_home)
        command(executable, ["--Help"], root, environment)
        version = command(executable, ["--Version"], root, environment).strip()
        if version != f"vastarmorai-cli {source_version(PROJECT)}":
            raise RuntimeError(f"Frozen version command differs from the source project: {version!r}")
        defaults = bundle / "defaults"
        raw = verify_bundle_resources(defaults)
        expected_references: dict[str, str] = {}
        if approved_references:
            verify_default_models(defaults, raw)
            service_id = "vastarmorai-mcp-websearch"
            default_service = next((s for s in raw["mcpServers"] if s["id"] == service_id and s["type"] == "websearch"), None)
            if default_service is None:
                raise ValueError("The default release must register the bundled web search service")
            expected_references[service_id] = verify_default_references(
                defaults, default_service["settings"].get("referencesFile", ""),
            )
        command(executable, ["--Initialize"], deployment, environment)
        config_path = expected_home / "config/vastarmorai.json"
        if not config_path.is_file() or not config_path.with_name("vastarmorai-secrets.json").is_file():
            raise RuntimeError("Frozen initialization did not create configuration and keys at the expected home")
        raw = json.loads(config_path.read_bytes())
        build_fake_llama(deployment)
        (deployment / "ModelsData/TransformerModels").mkdir(parents=True)
        (root / "models.ini").write_text("[smoke]\nctx-size = 64\n", encoding="utf-8")
        for service in raw["mcpServers"]:
            if service["type"] == "websearch":
                service_id = service["id"]
                settings = service["settings"]
                if "referencesFile" not in settings:
                    expected_references.setdefault(service_id, "")
                else:
                    fixture = config_path.parent / "configure" / (service_id + "-references.json")
                    if service_id in expected_references:
                        fixture.write_bytes(resolve_path(settings["referencesFile"], config_path.parent).read_bytes())
                    else:
                        # Use a unique public fixture instead of copying a deployment's private list.
                        url = f"https://example.org/{service_id}"
                        write_json(fixture, {"groups": [{"name": "检索来源", "references": [
                            {"description": "查看本实例的资料", "url": url},
                        ]}]})
                        expected_references[service_id] = REFERENCE_HEADING + f"[检索来源]\n查看本实例的资料 = {url}"
                    settings["referencesFile"] = str(fixture)
            if service["type"] != "materials":
                continue
            settings = service["settings"]
            if packaged_materials:
                settings["root"] = str(resolve_path(settings["root"], config_path.parent))
            else:
                service_id = service["id"]
                materials = root / service_id / "Products"
                materials.mkdir(parents=True)
                (materials / "index.md").write_text(
                    f'+++\ntitle = "Frozen smoke product"\nsource_url = "https://example.test/{service_id}"\n'
                    'source_status = "body_verified"\ntranscription_status = "not_required"\n'
                    '+++\n\n# Frozen smoke product\n\nIsolated smoke material.\n', encoding="utf-8",
                )
                settings["root"] = str(materials.parent)
        raw["llamaServer"].update({
            "installDirectory": str(deployment / "llama.cpp-bin"),
            "modelsRoot": str(deployment / "ModelsData/TransformerModels"),
            "modelsPreset": str(root / "models.ini"), "arguments": ["--fake-spawn-child"],
        })
        chat, admin, llama, *ports = deployment_ports(3 + len(raw["mcpServers"]))
        raw["gateway"]["port"] = chat
        raw["admin"]["port"] = admin
        raw["llamaServer"]["preferredPort"] = llama
        for service, port in zip(raw["mcpServers"], ports, strict=True):
            # Even custom packages exercise all of their independently managed services here.
            service.update({"enabled": True, "preferredPort": port, "portSearchLimit": 10})
        raw["publicUrl"] = f"http://127.0.0.1:{raw['gateway']['port']}/"
        raw["startup"].update({
            "llamaPortSearchLimit": 10, "mcpReadyTimeoutSeconds": 15,
            "llamaReadyTimeoutSeconds": 15, "gatewayReadyTimeoutSeconds": 15,
            "pollIntervalMilliseconds": 50,
        })
        verify_foreground_pair(executable, environment, root=root)
        write_json(config_path, raw)
        before = set(deployment.rglob("*"))
        command(executable, ["--Doctor", "--RuntimeConfig", str(config_path)], deployment, environment)
        if before != set(deployment.rglob("*")):
            raise RuntimeError("Frozen doctor unexpectedly wrote files")
        verify_lifecycle(executable, config_path, raw, environment, installation=root,
                         packaged_materials=packaged_materials, expected_references=expected_references)
        if sys.platform == "linux":
            profile = Path(environment["HOME"])
            for other in (override, profile / "data/vastarmorai", profile / "desktop-data/vastarmorai",
                          profile / ".local/share/vastarmorai"):
                if any((other / item).exists() for item in (".home.lock", "config", "data", "cache", "state")):
                    raise RuntimeError(f"Frozen launcher wrote managed data outside the chosen directory: {other}")
    print("Frozen smoke passed: zero-argument foreground and per-user HOME isolation, help, version, "
          "read-only doctor, full-stack start/status/restart/stop, "
          "root injection, configured MCP tools, retrieval and complete owned-process cleanup", flush=True)
    return version


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--approved-references", action="store_true",
                        help="Require the current source template check (automatic for standard installers)")
    args = parser.parse_args(argv)
    check_template = args.approved_references
    manifest = args.bundle / "manifest.json"
    if not check_template and manifest.is_file():
        check_template = json.loads(manifest.read_text(encoding="utf-8")).get("configuration") == "default"
    smoke_bundle(args.bundle, approved_references=check_template)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda sig, _: sys.exit(128 + sig))
    main()
