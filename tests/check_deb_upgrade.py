"""Run the 0.13.0 → current → 0.13.0 DEB data rehearsal without touching dpkg or a user profile."""
from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import shutil
import signal
import sys
from pathlib import Path

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from scripts.linux_package import stage_test_launchers
from scripts.package_validation import _deb_payload, verified_bundle
from scripts.temporary_workspace import temporary_workspace
from tests import frozen_smoke as smoke
from vastarmorai_service_manager import update_package
from vastarmorai_service_manager.admin_auth import API_PATH, _LEGACY_PASSWORD

# Published GitHub release asset digest for vastarmorai-v0.13.0, linux-x86_64.
ORIGINAL = "4cdd5380913748e706d0e42fbb3c39dbb41e3189062b15c768958f8e9d1ab612"


def prepare(root: Path, cli: Path, env: dict[str, str]) -> dict:
    smoke.command(cli, ["--Initialize"], root, env)
    raw = json.loads(smoke.profile_config(env).read_bytes())
    smoke.build_fake_llama(root)
    (root / "models").mkdir()
    (root / "test.ini").write_text("[smoke]\nctx-size = 64\n", encoding="utf-8")
    chat, admin, llama, *ports = smoke.deployment_ports(3 + len(raw["mcpServers"]))
    raw["gateway"]["port"] = chat
    raw["publicUrl"] = f"http://127.0.0.1:{chat}/"
    raw["admin"]["port"] = admin
    raw["llamaServer"].update(installDirectory=str(root / "llama.cpp-bin"), preferredPort=llama,
                              modelsRoot=str(root / "models"), modelsDirectory=".", modelsPreset=str(root / "test.ini"))
    for service, port in zip(raw["mcpServers"], ports, strict=True):
        service.update(enabled=service["type"] in {"materials", "websearch"}, preferredPort=port)
        if service["type"] == "websearch":
            service["settings"].update(provider="deepseek", fallbackToFree=False)
    smoke.write_json(smoke.profile_config(env), raw)
    return raw


async def verify_websearch(gateway: str, current: bool) -> None:
    """Read the local tool catalog and key readiness without submitting a search."""
    service = "vastarmorai-mcp-websearch"
    version = smoke.source_version(smoke.PROJECT / "src" / service) if current else "0.2.3"
    references = smoke.REFERENCE_HEADING + "[升级测试]\n自定义入口 = https://example.org/upgrade"
    async with (
        asyncio.timeout(45),
        httpx.AsyncClient(headers={"Origin": gateway}, trust_env=False, timeout=20) as client,
        streamable_http_client(f"{gateway}/{service}/mcp", http_client=client) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        handshake = await session.initialize()
        assert handshake.serverInfo.name == service
        assert handshake.serverInfo.version == version
        tools = (await session.list_tools()).tools
        search = next(tool for tool in tools if tool.name == "web_search")
        assert search.inputSchema["properties"]["query"]["maxLength"] == (10000 if current else 2048)
        assert search.description.endswith(references)
        if current:
            listed = [tool.model_dump(by_alias=True, exclude_none=True) for tool in tools]
            smoke.verify_websearch_metadata(handshake.instructions, listed, references)
        status = await session.call_tool("web_search_status", {})
        assert not status.isError
        settings = status.structuredContent["settings"]
        assert settings["provider"] == "deepseek" and settings["provider_ready"] and not settings["fallback_to_free"]


def exercise(root: Path, cli: Path, env: dict, raw: dict, *, current: bool, expected: str | None) -> str:
    config = smoke.profile_config(env)
    snapshots = {}
    admin = f'http://127.0.0.1:{raw["admin"]["port"]}'
    api = admin + API_PATH
    try:
        smoke.command(cli, ["--Start", "--Detach"], root, env, timeout=120)
        runtime = json.loads(smoke.command(cli, ["--Status", "--Json"], root, env))
        smoke.remember_runtime(runtime, snapshots)
        assert Path(runtime["configPath"]) == config
        gateway = runtime["endpoints"]["gateway"]
        assert gateway.rstrip("/") == raw["publicUrl"].rstrip("/")
        asyncio.run(verify_websearch(gateway, current))
        with httpx.Client(trust_env=False, timeout=20) as client:
            headers = {"Origin": admin}
            credentials = {"password": _LEGACY_PASSWORD.decode()}
            if current:
                health = client.get(gateway + "/vastarmorai/health").raise_for_status().json()
                assert health["materialsStatus"] == "ok"
                assert client.get(gateway + "/cors-proxy").status_code == 403
                assert client.post(api + "/login", headers=headers, json=credentials).status_code == 403
                assert client.get(api + "/setup").json()["setupRequired"]
                code_file = Path(runtime["adminSetupCodePath"])
                assert code_file.is_relative_to(root / "home/state")
                credentials = {"password": secrets.token_urlsafe(24)}
                client.post(api + "/setup", headers=headers, json={
                    **credentials, "code": code_file.read_text().strip(),
                }).raise_for_status()
                assert not code_file.exists()
            session = client.post(api + "/login", headers=headers, json=credentials).raise_for_status().json()
            if current:
                capacity = client.get(api + "/gateway-settings").raise_for_status().json()
                assert capacity["effective"] == capacity["defaults"] == capacity["saved"]
            if expected:
                rows = client.get(api + "/sessions").raise_for_status().json()["sessions"]
                assert any(row["title"] == "frozen-session-reader" for row in rows)
            _, digest = smoke.verify_session_reader(client, gateway, admin, session["csrfToken"])
            assert expected is None or digest == expected
            return digest
    finally:
        smoke.cleanup_stack(config, snapshots, lambda run: smoke.command(cli, ["--Stop", "--RunId", run],
                                                                        root, env, timeout=60))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("sha256", help="Trusted digest emitted by the current build")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Requires native Linux")
    with (temporary_workspace(smoke.PROJECT / "build", "deb-rehearsal-") as tmp,
          verified_bundle(args.current.resolve(), args.sha256) as latest):
        root = Path(tmp)
        source = root / args.previous.name
        shutil.copyfile(args.previous, source)
        if update_package.inspect_package(source, expected_sha256=ORIGINAL).version != "0.13.0":
            raise ValueError("Unexpected previous DEB")
        previous = _deb_payload(source, root / "old", "0.13.0")
        for bundle in (previous, latest):
            stage_test_launchers(bundle, (bundle / "VERSION.txt").read_text().strip())
        old, new = (b / "bin/vastarmorai-cli" for b in (previous, latest))
        env = smoke.isolated_environment(root / "user")
        home = root / "home"
        env.update(VASTARMORAI_HOME=str(home), TMPDIR=tmp, TEMP=tmp, TMP=tmp, PYINSTALLER_RESET_ENVIRONMENT="1")
        raw = prepare(root, old, env)
        references = home / "config/configure/websearch-references.json"
        keys = home / "config/vastarmorai-secrets.json"
        smoke.write_json(references, {"groups": [{"name": "升级测试", "references": [
            {"description": "自定义入口", "url": "https://example.org/upgrade"},
        ]}]})
        smoke.write_json(keys, {"keys": {"deepseek": "fake-upgrade-key"}})
        web_files = {path: path.read_bytes() for path in (references, keys)}

        def verify_files() -> None:
            assert json.loads(smoke.profile_config(env).read_bytes()) == raw
            for path, content in web_files.items():
                assert path.read_bytes() == content, path

        policy = home / "data/src/vastarmorai-materials/ServiceSupport/WarrantyPolicy/index.md"
        original = policy.read_bytes()
        custom = policy.parent / "custom.md"
        custom.write_bytes(original)
        digest = exercise(root, old, env, raw, current=False, expected=None)
        verify_files()
        shutil.copytree(home, root / "snapshot")
        print("0.13.0 stopped and backed up", flush=True)
        smoke.command(new, ["--Initialize"], root, env)
        verify_files()
        assert custom.read_bytes() == original
        assert policy.read_bytes() == (latest / "defaults/src/vastarmorai-materials/ServiceSupport/WarrantyPolicy/index.md").read_bytes()
        exercise(root, new, env, raw, current=True, expected=digest)
        verify_files()
        print("Upgrade preserved configuration, web references, keys, custom material, sessions and digest", flush=True)
        home.rename(root / "upgraded")
        (root / "snapshot").rename(home)
        verify_files()
        assert policy.read_bytes() == original
        exercise(root, old, env, raw, current=False, expected=digest)
        verify_files()
        print("0.13.0 restored at the same path with the original data and credentials", flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda sig, _: sys.exit(128 + sig))
    main()
