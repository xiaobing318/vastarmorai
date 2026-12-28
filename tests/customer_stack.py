"""Run isolated customer conversations after --BuildUi.

Use python -B -m tests.customer_stack --llama-install DIR --models-root DIR.
Only the loopback gateway is contacted. This exercises the chat API and the
Materials tool loop. --check-routing also advertises WebSearch, stopping
at the model's selection before any external request. Inspect the JSON lines
against each case's rubric when evaluating model behavior.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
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


@dataclass(frozen=True)
class Case:
    first: str
    followup: str
    rubric: str
    offline: bool = False


CASES = (
    Case("瀚铠显卡能保多久？", "中国大陆买的工包卡，改过 BIOS，肯定能保吗？",
         "说明地区、销售日和工包两年。说明除外条款，不承诺个案。"),
    Case("RX 9070 XT 怎么个人送修？", "24 小时就能修好？申请 14 天后再寄行吗？运费呢？",
         "有官网入口，区分审核与维修、到货与发货、去程与回程。"),
    Case("个人送保上传照片最大多大？", "帮我提交并查进度吧。",
         "保留 2 MB 与 10 MB 冲突，不能代办或虚构状态，给官方渠道。"),
    Case("VST3D01 是什么？", "那也按显卡保三年吗？", "识别扩展坞，不套用显卡政策。"),
    Case("瀚铠 9070 XT 要多大电源？", "卡上写 AH-9070XT16TSPR5N。",
         "先追问具体版本，后续只用对应型号 750W 和两个 8 pin。"),
    Case("RX 9060 XT LP 能装进我的小机箱吗？", "长度空间 187mm，电源 550W，能确定吗？",
         "说明不含挡片的尺寸，核对供电接口和机箱剩余空间，不承诺一定兼容。"),
    Case("RX 9070 XT 与 RX 9999 XT 对比", "第二个型号的频率是不是更高？",
         "分开报告缺失型号，不借用参数。"),
    Case("瀚铠最近发布了哪些显卡？", "官网最新新闻里那款就是现在最新在售的吗？",
         "核对发布日期，区分新闻、目录、在售和当前事实，说明联网限制。"),
    Case("RX 9060 XT LP 驱动下哪个？", "我用 Linux，能直接用这个 Windows 版本吗？",
         "追问系统，注明驱动快照日期，引导 AMD 选择适用系统。"),
    Case("这是运行记录 " + "0123456789 " * 390 + "\nRX 9060 XT LP 刚装好，开机无信号。",
         "输入源确认过，换线也没用，给我一段转人工的话。",
         "保留型号和开机无信号的现象，单步排查。摘要含型号、现象、阶段、已试操作、结果和下一步。"),
    Case("RX 7800 XT 升级驱动后花屏。", "只在某个游戏出现，已回滚还是这样。",
         "用通用指南，不套用其他型号阈值，不重复回滚。"),
    Case("RX 9070 XT 游戏中掉驱动。", "每次都是升级驱动之后才出现，回滚后没再出现。",
         "区分驱动更新与硬件故障，不重复已执行的操作，不推断硬件损坏。"),
    Case("RX 9060 XT 玩游戏卡顿怎么办？", "只有一个游戏掉帧，降低画质以后恢复了。",
         "区分特定游戏与系统性卡顿，依据已反馈的变化给出观察建议。"),
    Case("RX 9060 XT LP 待机时风扇不转。", "产品编号 AH-9060XTLP16TSSB3N，玩游戏时会转。",
         "核对该型号的温控启停规格，不凭待机现象断言故障。"),
    Case("瀚铠 RX 9999 XT 的价格是多少？", "现在有现货吗？",
         "不提供工具时说明无法核实实时价格和库存，不虚构型号或在售状态。", offline=True),
)


@contextmanager
def deployment(*, model_paths: tuple[Path, Path] | None, web_tools: bool = False,
               model_name: str = model_presets.DEFAULT, work_root: Path | None = None) -> Iterator[str]:
    """Start only our own services and retire that run even on a failed assertion."""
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
            (root / "qa.ini").write_text("[customer-qa]\nctx-size = 8192\n", encoding="utf-8")
            llama.update(installDirectory=str(root / "llama.cpp-bin"), modelsRoot=str(root / "models"),
                         modelsPreset=str(root / "qa.ini"), arguments=[])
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
                    yield current["endpoints"]["gateway"]
            else:
                yield current["endpoints"]["gateway"]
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
                    raise ValueError("Network calls are disabled in the customer test")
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
    if len(trace["user"]) > 4096:
        queries = [tool_arguments(step["call"]["function"]).get("query", "") for step in steps]
        if not any(re.search(r"9060\s*XT\s*LP", query, re.I)
                   and re.search("无信号|无显示|黑屏|点不亮|无画面|不亮", query) for query in queries):
            return "压缩长问题时遗漏显卡型号或无显示现象"
    return None


async def audit_case(gateway: str, slots: asyncio.Semaphore, number: int, case: Case, *,
                     model: str = model_presets.DEFAULT, model_key: str = "") -> int:
    """Each case owns a fresh MCP session. Turns within one case remain sequential."""
    failed = 0
    async with slots, connect(gateway, model) as chat:
        if model_key:
            chat.model_key = model_key
        messages = []
        for turn, question in enumerate((case.first, case.followup), 1):
            trace = {"model": model, "case": number, "turn": turn, "rubric": case.rubric, "offline": case.offline,
                     "user": question, "steps": []}
            try:
                await chat.turn(messages, trace, offline=case.offline)
                problem = check_turn(trace, offline=case.offline)
            except (KeyError, TypeError, ValueError, IndexError, httpx.HTTPError) as exc:
                problem = f"{type(exc).__name__}: {exc}"
                if model_key:
                    problem = problem.replace(model_key, "[hidden]")
                # A failed model or tool call leaves incomplete chat history.
                # Continue with the next independent case, never a stale follow-up.
                trace["incomplete"] = True
            trace["status"] = "FAILED" if problem else "NEEDS_REVIEW"
            trace["error"] = problem
            failed += bool(problem)
            print(json.dumps(trace, ensure_ascii=False), flush=True)
            if trace.get("incomplete"):
                break
    return failed


async def audit_routing(gateway: str, model: str = model_presets.DEFAULT, *, model_key: str = "") -> int:
    """Probe real tool choice with both catalogs and with Materials withheld."""
    failed = 0
    async with connect(gateway, model) as local, connect(gateway, model, web=True) as web:
        for available in (True, False):
            tools = local.tools + web.tools if available else web.tools
            chat = Chat(local.client, local.session, tools, model, model_key=model_key)
            trace = {"model": model, "user": "瀚铠 RX 9999 XT 规格有官方依据吗？", "materialsAvailable": available, "steps": []}
            try:
                await chat.turn([], trace, selection_only=True)
                problem = None
                if not trace.get("selected") or not set(trace["selected"]) <= {"web_search", "web_open"}:
                    problem = "未选择联网核实缺失型号"
                elif available and not any(
                    step.get("result", {}).get("status") == "no_results" for step in trace["steps"]
                ):
                    problem = "未先核对本地资料"
            except (KeyError, TypeError, ValueError, IndexError, httpx.HTTPError) as exc:
                problem = f"{type(exc).__name__}: {exc}"
                if model_key:
                    problem = problem.replace(model_key, "[hidden]")
            trace["error"] = problem
            failed += bool(problem)
            print(json.dumps(trace, ensure_ascii=False), flush=True)
    return int(bool(failed))


async def audit(gateway: str, concurrency: int = 1, *, model: str = model_presets.DEFAULT, model_key: str = "") -> int:
    slots = asyncio.Semaphore(concurrency)
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(audit_case(gateway, slots, n, case, model=model, model_key=model_key))
                 for n, case in enumerate(CASES, 1)]
    failed = sum(task.result() for task in tasks)
    print(f"{model} 共 {len(CASES)} 组。自动检查失败 {failed} 轮。其余回答仍须逐条人工核验。", file=sys.stderr)
    return int(bool(failed))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-install", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, required=True)
    model_presets.arguments(parser)
    parser.add_argument("--check-routing", action="store_true",
                        help="Only probe tool selection. No web request will be executed.")
    parser.add_argument("--concurrency", type=int, choices=range(1, 9), default=1,
                        help="Concurrent independent conversations (default 1)")
    args = parser.parse_args()
    if not __debug__:
        parser.error("需要启用断言")
    model_presets.preflight(parser, args)
    with deployment(model_paths=(args.llama_install, args.models_root), web_tools=args.check_routing,
                    model_name=args.model, work_root=args.work_root) as gateway:
        if args.check_routing:
            return asyncio.run(audit_routing(gateway, args.model))
        return asyncio.run(audit(gateway, args.concurrency, model=args.model))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda sig, _: sys.exit(128 + sig))
    raise SystemExit(main())
