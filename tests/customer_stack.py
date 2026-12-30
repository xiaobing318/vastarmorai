"""Shared isolated deployment and MCP chat helpers for protocol regressions."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from scripts.temporary_workspace import temporary_workspace
from tests import model_presets
from tests.frozen_smoke import (
    build_fake_llama, deployment_ports,
    profile_config, remember_runtime, write_json,
)
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, TOOL_CATEGORIES
from vastarmorai_mcp_websearch import TOOL_NAMES as WEB_TOOLS
from vastarmorai_service_manager import state
from vastarmorai_service_manager.config import startup_timeout


# Fixture names for the dedicated default-preset CLI regressions.
SMARTXH_FILES = (
    "SmartXH/SmartXH-UD-Q6_K_XL-00001-of-00002.gguf",
    "SmartXH/SmartXH-UD-Q6_K_XL-00002-of-00002.gguf",
    "SmartXH/mmproj-F32.gguf",
)


@contextmanager
def deployment(*, model_paths: tuple[Path, Path] | None, web_tools: bool = False,
               model_name: str = model_presets.DEFAULT, work_root: Path | None = None) -> Iterator[str]:
    """Expose just the gateway to tool-loop scenarios."""
    with running_stack(model_paths=model_paths, web_tools=web_tools, model_name=model_name,
                       work_root=work_root) as (_, runtime):
        yield runtime["endpoints"]["gateway"]


@contextmanager
def running_stack(*, model_paths: tuple[Path, Path] | None, web_tools: bool = False,
                  model_name: str = model_presets.DEFAULT, work_root: Path | None = None,
                  resource_probe: bool = False, embedding_probe: bool = False) -> Iterator[tuple[Path, dict]]:
    """Provide a verified private profile and run, retiring it even on a failed assertion."""
    if (embedding_probe and not resource_probe) or (resource_probe and model_paths is not None):
        raise ValueError("Resource simulation requires the isolated fake model")
    parent = work_root or Path(tempfile.gettempdir())
    from tests import materials_watch

    recovery = materials_watch.recover if sys.platform == "linux" else None
    with temporary_workspace(parent, "customer-stack-p3_", strict=True, recover=recovery) as workspace:
        root = Path(workspace) / "stack"
        root.mkdir(mode=0o700)
        temporary = str(root)
        env = model_presets.environment(root / "profile")
        env.update(VASTARMORAI_HOME=str(root / "home"), PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
                   TEMP=temporary, TMP=temporary, TMPDIR=temporary)

        def launcher(*args: str, timeout: float = 120) -> str:
            result = subprocess.run([sys.executable, "-B", "-m", "vastarmorai_service_manager", *args],
                                    cwd=root, env=env, text=True, encoding="utf-8", capture_output=True,
                                    timeout=timeout, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            if result.returncode:
                raise RuntimeError(f"{args[0]} failed ({result.returncode})")
            return result.stdout

        config = profile_config(env)
        if launcher("--Initialize").strip() != str(config) or config != root / "home/config/vastarmorai.json":
            raise ValueError("Unexpected --Initialize result")
        raw = json.loads(config.read_bytes())
        if not web_tools:
            raw["mcpServers"] = [item for item in raw["mcpServers"] if item["type"] == "materials"]
        chat, admin, model, *ports = deployment_ports(3 + len(raw["mcpServers"]))
        raw["publicUrl"] = f"http://127.0.0.1:{chat}/"
        raw["gateway"].update(host="127.0.0.1", port=chat, enableCorsProxy=False)
        raw["admin"].update(host="127.0.0.1", port=admin)
        raw["startup"]["llamaPortSearchLimit"] = 1
        for service, port in zip(raw["mcpServers"], ports, strict=True):
            service.update(enabled=True, preferredPort=port, portSearchLimit=1)
        llama = raw["llamaServer"]
        llama["preferredPort"] = model
        if model_paths is None:
            build_fake_llama(root, Path(__file__).with_name("fake-customer-model.py"))
            (root / "models").mkdir()
            preset = "[tool-loop]\nctx-size = 8192\n"
            llama.update(installDirectory=str(root / "llama.cpp-bin"), modelsRoot=str(root / "models"),
                         modelsPreset=str(root / "tools.ini"), arguments=[])
            if resource_probe:
                # The verified router must own the listener itself. Use a short interpreter
                # link relative to its supervised cwd, including in profiles containing spaces.
                if os.name == "posix":
                    binary = root / "llama.cpp-bin/bin/llama-server"
                    binary.with_name("probe-python").symlink_to(sys.executable)
                    binary.write_bytes(b"#!./probe-python\n" + binary.with_suffix(".py").read_bytes())
                preset = "[tool-loop]\nctx-size = 262144\nparallel = 8\nsleep-idle-seconds = -1\n"
                llama["arguments"] = ["--fake-resource-log", str(root / "resource-probe.jsonl")]
                raw["materialsSync"].update(hybrid=embedding_probe, idleSeconds=3600)
                if embedding_probe:
                    # Deliberately share the chat model name to exercise role isolation.
                    env["VASTARMORAI_TEST_EMBEDDING_LOG"] = str(root / "embedding-probe.jsonl")
                    (root / "models/embedding.gguf").write_bytes(b"GGUFsimulated")
                    embedding = root / "embedding.ini"
                    embedding.write_text("[tool-loop]\nmodel = embedding.gguf\nctx-size = 32768\n"
                                         "parallel = 8\nkv-unified = true\n", encoding="utf-8")
                    write_json(embedding.with_suffix(".embedding.json"), {
                        "model": "tool-loop", "queryTemplate": "{query}", "documentTemplate": "{text}",
                        "imageTemplate": "{image}", "inputBytes": 2000, "minSimilarity": .73,
                        "backgroundTimeoutSeconds": 5,
                    })
                    raw["embeddingServer"].update(device="cpu", modelsPreset=str(embedding))
            (root / "tools.ini").write_text(preset, encoding="utf-8")
            raw["startup"].update(llamaReadyTimeoutSeconds=30, pollIntervalMilliseconds=50)
        else:
            install, models = model_paths
            preset = model_presets.packaged(config, model_name)
            model_presets.expected(preset, models, model_name)
            llama.update(installDirectory=str(install.resolve()), modelsRoot=str(models.resolve()),
                         modelsPreset="./configure/" + preset.name)
        write_json(config, raw)
        tracked = {}
        try:
            launcher("--Start", "--Detach", timeout=startup_timeout(raw) + 60)
            current = json.loads(launcher("--Status", "--Json"))
            remember_runtime(current, tracked)
            if current["status"] != "running" or any(
                service["id"] not in current["endpoints"] for service in raw["mcpServers"]
            ):
                raise RuntimeError("Isolated customer stack or MCP failed to start")
            if current["endpoints"]["gateway"] != raw["publicUrl"].rstrip("/"):
                raise ValueError("Unexpected test gateway")
            model_presets.owned_runtime(config, current, root / "profile")
            if model_paths is not None:
                directory = state.state_dir(config, base=root / "home/state") / current["runId"]
                model_presets.verify_chat(current, model_name, preset, models, directory / "models.ini", "",
                                          raw["startup"]["llamaReadyTimeoutSeconds"])
            if sys.platform == "linux":
                with materials_watch.watching(root, env, current):
                    yield root, current
            else:
                yield root, current
        finally:
            model_presets.stop_private(config, root / "profile", tracked,
                                       lambda run_id: launcher("--Stop", "--RunId", run_id))


def tool_arguments(function: dict) -> dict:
    arguments = json.loads(function["arguments"])
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return arguments


@dataclass
class Chat:
    client: httpx.AsyncClient
    session: ClientSession
    tools: list[dict]
    model: str
    model_key: str = field(default="", repr=False)

    async def turn(self, messages: list[dict], trace: dict, *, offline: bool = False,
                   selection_only: bool = False) -> None:
        """Submit exactly the model's arguments and feed back the MCP text content."""
        messages.append({"role": "user", "content": trace["user"]})
        for _ in range(6):
            body = {"model": self.model, "messages": messages, "stream": False, "temperature": 0}
            if not offline:
                body["tools"] = self.tools
            # This HTTP client is also used by MCP. Never give it a default model credential.
            headers = {"Authorization": f"Bearer {self.model_key}"} if self.model_key else None
            reply = await self.client.post("/v1/chat/completions", json=body, headers=headers)
            payload = reply.raise_for_status().json()
            choice = payload["choices"][0]
            message = choice["message"]
            if not isinstance(message, dict):
                raise ValueError("Invalid assistant message")
            messages.append(message)
            calls = message.get("tool_calls")
            if not calls:
                # The last choice must explicitly finish. Truncation wins even if another
                # part of the reply also reports a normal stop.
                trace["finish_reason"] = "stop" if choice.get("finish_reason") == "stop" else "incomplete"
                trace["truncated"] = any(part.get("truncated", False) is not False
                                         for part in (payload, choice, message))
                trace["answer"] = message.get("content")
                if (trace["finish_reason"] != "stop" or trace["truncated"] or not isinstance(trace["answer"], str)
                        or not trace["answer"].strip()):
                    raise ValueError("Missing or incomplete model answer")
                return
            names = [call["function"]["name"] for call in calls]
            offered = {tool["function"]["name"] for tool in self.tools}
            steps = [{"call": call, "preamble": message.get("content")} for call in calls]
            trace["steps"].extend(steps)
            if offline or not set(names) <= offered or len(trace["steps"]) > 8:
                raise ValueError("Unexpected or excessive tool call")
            arguments = [tool_arguments(call["function"]) for call in calls]
            if selection_only and any(name in WEB_TOOLS for name in names):
                # Retain the complete batch, including parallel search requests.
                # Never dispatch a partial batch or contact an external service.
                trace["selected"] = names
                return
            for call, step, params in zip(calls, steps, arguments, strict=True):
                function = call["function"]
                if function["name"] not in TOOL_CATEGORIES and function["name"] != KNOWLEDGE_TOOL:
                    raise ValueError("Network calls are disabled in the tool loop")
                result = await self.session.call_tool(function["name"], params)
                text = "\n".join(item.text for item in result.content if item.type == "text")
                step.update(text=text, result=result.structuredContent)
                if result.isError or not text or not result.structuredContent:
                    raise ValueError("Missing or failed Materials result")
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})
        raise ValueError("No final answer within six model requests")


@asynccontextmanager
async def connect(gateway: str, model: str, *, web: bool = False, reader: str = "") -> AsyncIterator[Chat]:
    service = "websearch" if web else "materials"
    if reader and (web or reader not in {"vastarmorai-mcp-materials", "vastarmorai-mcp-materials-2"}):
        raise ValueError("Unexpected test MCP reader")
    target = reader or f"vastarmorai-mcp-{service}"
    async with (
        httpx.AsyncClient(base_url=gateway, headers={"Origin": gateway}, trust_env=False, timeout=600) as client,
        streamable_http_client(gateway + f"/{target}/mcp", http_client=client) as (read, write, _),
        ClientSession(read, write, read_timeout_seconds=timedelta(seconds=45)) as session,
    ):
        await session.initialize()
        listed = (await session.list_tools()).tools
        expected = set(WEB_TOOLS if web else TOOL_CATEGORIES)
        names = {tool.name for tool in listed}
        if names != expected and (web or names != expected | {KNOWLEDGE_TOOL}):
            raise ValueError(f"Unexpected {service} tool catalog")
        tools = [{"type": "function", "function": {
            "name": tool.name, "description": tool.description, "parameters": tool.inputSchema,
        }} for tool in listed]
        yield Chat(client, session, tools, model)


def check_turn(trace: dict, *, offline: bool) -> str | None:
    steps = trace["steps"]
    if offline:
        return "无工具对照中出现工具调用" if steps else None
    if not steps:
        return "没有调用资料工具"
    return None
