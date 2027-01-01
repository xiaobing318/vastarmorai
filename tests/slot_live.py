"""Measure native slot occupancy in an isolated offline checkout.

Run python -B -m tests.slot_live --cli /absolute/path/to/vastarmorai-cli
--llama-install DIR --models-root DIR --output DIR. The default three independent
profiles each index the bundled official materials and ingest 48 private inputs.
A timed-out reading is recorded as incomplete and cannot pass as a completed batch.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager, ExitStack, nullcontext
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import sqlite3
from statistics import median
import subprocess
import sys
import tarfile
from tempfile import TemporaryFile
from threading import Event
import time

import httpx

from tests import customer_stack, knowledge_live, materials_installed as installed, materials_live, materials_stages
from tests import model_presets
from tests.materials_versions import API, status


_BASELINE = "da2b3472ae3adcd8426a2cab301def65635cadb9"
REFERENCE = "f95b8eeecdc094dad212e05a1f3d4ae800a0d056"
_PRELOAD_SECONDS = 1


def _align_baseline_preset(checkout, project):
    """Permit only the one documented cache setting in the isolated archive."""
    from vastarmorai_service_manager import ui_assets

    relative = Path("configure/Qwen3.8-27B.ini")
    original = installed.runtime_paths.checked_path(checkout / relative)
    current = installed.runtime_paths.checked_path(project / relative).read_bytes()
    reverted, changes = re.subn(rb"(?m)^(parallel = 8\n\n)# [^\r\n]+\ncache-ram = 0\n\n", rb"\1", current)
    if changes != 1 or reverted != original.read_bytes():
        raise ValueError("原版对照只允许 Qwen3.8-27B 在 parallel 后增加 cache-ram = 0 及其说明")
    original.write_bytes(current)
    if ui_assets.directory_digest(checkout / "configure") != ui_assets.directory_digest(project / "configure"):
        raise ValueError("两版 configure 目录还有其他差异")


def _preset_evidence(config, model):
    """Record the effective files after validating their full contents against the checkout."""
    raw_config = json.loads(config.read_bytes())
    result = {"maxConcurrentModelRequests": raw_config["gateway"].get("maxConcurrentModelRequests")}
    for role, name in (("main", model), ("embedding", model_presets.EMBEDDING)):
        reference = model_presets.packaged(config, name)
        actual = config.parent / "configure" / reference.name
        raw = actual.read_bytes()
        options = model_presets.options(raw.decode("utf-8-sig"), name)
        result[role] = dict(model=name, sha256=sha256(raw).hexdigest(), parallel=int(options["parallel"]),
                            cacheRamMiB=int(options["cache-ram"]) if "cache-ram" in options else None)
        if role == "embedding":
            result[role]["templateSha256"] = sha256(actual.with_suffix(".embedding.json").read_bytes()).hexdigest()
    return result


def _preset_files(root):
    folder = installed.runtime_paths.checked_path(root / "configure")
    return {p.name: sha256(installed.runtime_paths.checked_path(p).read_bytes()).digest()
            for p in folder.iterdir() if p.name != "README.md"}


def _baseline_cli(root, *, reference=False):
    """Extract a pinned control. Match every preset file, excluding the human-readable guide."""
    from vastarmorai_service_manager import ui_assets

    project = installed.smoke.PROJECT
    revision = REFERENCE if reference else _BASELINE
    checkout = root / "baseline"
    checkout.mkdir(mode=0o700)
    with TemporaryFile(dir=root) as stream:
        subprocess.run(["git", "--no-replace-objects", "archive", "--format=tar", revision],
                       cwd=project, stdout=stream, check=True)
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:") as archive:
            if archive.pax_headers.get("comment") != revision:
                raise ValueError("基线源码提交不匹配")
            archive.extractall(checkout, filter="data")
    materials = Path("src/vastarmorai-materials")
    if ui_assets.directory_digest(checkout / materials) != ui_assets.directory_digest(project / materials):
        raise ValueError("两版官网原始样本不一致")
    if reference:
        if _preset_files(checkout) != _preset_files(project):
            raise ValueError("当前工作区预设与 f95b8ee 不同")
    else:
        _align_baseline_preset(checkout, project)
    # No browser workload runs in baseline mode. Reuse only the verified static UI pair.
    with ui_assets.ui_read_lock(project):
        tools = checkout / ".build-tools"
        (tools / "locks").mkdir(parents=True)
        (tools / "locks/ui.lock").touch()
        (tools / "ui").mkdir()
        shutil.copyfile(project / ".build-tools/ui/batch.json", tools / "ui/batch.json")
        for name in ("admin", "chat"):
            assets = Path("ui") / name / "dist"
            shutil.copytree(project / assets, checkout / assets)
    roots = [str(checkout / p) for p in ("src", "src/vastarmorai-mcp-materials/src", "src/vastarmorai-mcp-websearch/src")]
    launcher = root / "baseline-cli"
    launcher.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "from importlib.util import find_spec\n"
        "from pathlib import Path\n"
        f"roots = {roots!r}\n"
        "sys.path[:0] = roots\n"
        "os.environ['PYTHONPATH'] = os.pathsep.join(roots)\n"
        "for name in ('vastarmorai_service_manager', 'vastarmorai_mcp_runtime', 'vastarmorai_mcp_materials'):\n"
        "    if str(Path(find_spec(name).origin).resolve().parents[1]) not in roots:\n"
        "        raise RuntimeError('基线应用模块不属于目标提交')\n"
        "from vastarmorai_service_manager.cli import main\n"
        "sys.exit(main())\n", encoding="utf-8")
    launcher.chmod(0o700)
    return launcher


# Native output uses minutes.seconds.milliseconds.microseconds. The wall-clock
# prefix is written by the supervisor after receiving a log line and is coarser.
_TASK = re.compile(
    r"^(\S+) INFO runId=([a-f0-9]{32}) role=(\w+) pid=\d+ \[child_pid=(\d+) role=\3 (?:stdout|stderr)\]"
    r" \[(\d+)\] (\d+)\.(\d\d)\.(\d{3})\.(\d{3}) I slot\s+\w+: id\s+(\d+) \| task (\d+) \| "
    r"(processing task|stop processing)"
)


def native_intervals(logs: Path, run: str, role: str) -> list[dict]:
    """Pair native launch/release lines within this run and one model worker only."""
    if role not in ("llama", "embedding") or not re.fullmatch(r"[a-f0-9]{32}", run):
        raise ValueError("无效的原生日志来源")
    events = []
    for path in (logs / run).glob(role + ".log*"):
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                row = _TASK.match(line)
                if row is None or row[2] != run or row[3] != role:
                    continue
                stamp = datetime.fromisoformat(row[1])
                wall_ns = int(stamp.timestamp()) * 10**9 + stamp.microsecond * 1000
                pid, port, minute, sec, ms, us, slot, task = map(int, row.groups()[3:11])
                tick = ((minute * 60 + sec) * 1000 + ms) * 1000 + us
                events.append((wall_ns, tick, pid, port, slot, task, row[12] == "processing task"))
    active = {}
    results = []
    for wall, tick, pid, port, slot, task, opening in sorted(events):
        key = pid, port, slot
        if opening:
            if key in active:
                raise ValueError("同一个原生槽出现未闭合的任务")
            active[key] = (task, tick, wall)
        elif key in active:
            previous, start, start_ns = active.pop(key)
            if task != previous or tick <= start:
                raise ValueError("原生槽位归属或起止时刻不一致")
            results.append(dict(pid=pid, port=port, slot=slot, task=task,
                                start=start, end=tick, startNs=start_ns, endNs=wall))
    return sorted(results, key=lambda item: (item["startNs"], item["start"]))


def peak(intervals: list[dict]) -> list[dict]:
    """Return the actual witnesses with a nonempty time intersection."""
    groups = defaultdict(list)
    for row in intervals:
        groups[row["pid"], row["port"]].append(row)
    best = []
    for rows in groups.values():
        live = {}
        for row in sorted(rows, key=lambda x: x["start"]):
            live = {slot: r for slot, r in live.items() if r["end"] > row["start"]}
            if row["slot"] in live or any(row["task"] == r["task"] for r in live.values()):
                raise ValueError("重复的原生槽位或任务号")
            live[row["slot"]] = row
            if len(live) > len(best):
                best = list(live.values())
    return best


def _short(chat, model, number, tokens):
    prompt = f"编号 {number:04d}。请顺序列出数字一到一百，不要解释。"
    body = {"model": model, "temperature": 0, "max_tokens": tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": prompt}]}
    reply = chat.post("/v1/chat/completions", json=body).raise_for_status().json()
    if not reply["choices"][0]["message"]["content"].strip():
        raise ValueError("前台聊天没有可见输出")
    return reply["usage"]["completion_tokens"]


def chat_trials(gateway, model, logs, run, width, *, rounds=3, items=48, tokens=12):
    """A short gateway throughput control, independent from the document tests."""
    reports = []
    with (httpx.Client(base_url=gateway, trust_env=False, timeout=60) as chat,
          ThreadPoolExecutor(max_workers=width) as pool):
        _short(chat, model, 0, tokens)
        for turn in range(rounds):
            first = turn * items + 1
            offset = _clock_offset()
            before = time.time_ns()
            started = time.monotonic_ns()
            counts = list(pool.map(lambda i: _short(chat, model, i, tokens), range(first, first + items)))
            duration = (time.monotonic_ns() - started) / 10**9
            finished = time.time_ns()
            _check_clock(offset)
            time.sleep(.15)
            rows = [row for row in native_intervals(logs, run, "llama")
                    if row["startNs"] >= before and row["endNs"] <= finished + 100_000_000]
            if len(rows) != items:
                raise ValueError(f"前台负载与原生任务数不一致，期望 {items}，实际 {len(rows)}")
            witnesses = peak(rows)
            reports.append(dict(round=turn + 1, width=width, items=items, seconds=duration, peak=len(witnesses),
                                tokens=sum(counts), itemsPerSecond=items / duration, witnesses=witnesses))
            print("Chats", turn + 1, items, width, len(witnesses), f"{duration:.3f}s", flush=True)
    return dict(width=width, items=items, maxTokens=tokens, trials=reports,
                medianItemsPerSecond=median(row["itemsPerSecond"] for row in reports))


_INDEX = re.compile(
    r"materials-index (dispatch|sent|deferred|complete|interrupted) monotonic_ns=(\d+) pid=(\d+) batch=(\d+) kind=text count=(\d+)"
)


def _embedding_generation(settings):
    return dict(routerPid=settings.pid, routerStarted=settings.started, parallel=settings.parallel,
                workerPort=settings.worker_port, workerPid=settings.worker_pid, workerStarted=settings.worker_started)


def _same_embedding_worker(rows, generation):
    """The router writes the child PID prefix, the worker writes its port and elapsed microseconds."""
    if not generation or not all(generation.values()):
        return False
    started = int(generation["workerStarted"] * 1e9)
    return (generation["routerStarted"] <= generation["workerStarted"]
            and generation["routerPid"] != generation["workerPid"]
            and len({r["task"] for r in rows}) == len(rows)
            and all(r["pid"] == generation["routerPid"] and r["port"] == generation["workerPort"]
                    and 0 <= r["slot"] < generation["parallel"] and r["task"] >= 0
                    and 0 <= r["start"] < r["end"] and r["startNs"] <= r["endNs"]
                    and started + r["start"] * 1000 <= r["startNs"] + 2_000_000
                    and started + r["end"] * 1000 <= r["endNs"] + 2_000_000 for r in rows))


def index_trials(logs: Path, run: str, total: int, *, settings, legacy=False) -> list[dict]:
    """Match each complete manifest to independent raw tasks, excluding model warmup."""
    if total < 48 or not re.fullmatch(r"[a-f0-9]{32}", run):
        raise ValueError("每轮索引需至少 48 个独立输入")
    generation = _embedding_generation(settings)
    if legacy != (settings.parallel is None) or not legacy and not _same_embedding_worker([], generation):
        raise ValueError("缺少当前索引的驻留模型代次")
    events = []
    for file in (logs / run).glob("supervisor.log*"):
        with file.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if " source=knowledge" in line:
                    continue
                if (m := _INDEX.search(line)) and f"runId={run} " in line:
                    stamp = datetime.fromisoformat(line.split(" ", 1)[0])
                    wall = int(stamp.timestamp()) * 10**9 + stamp.microsecond * 1000
                    events.append((int(m[2]), m[1], int(m[3]), int(m[4]), int(m[5]), wall))
    native = native_intervals(logs, run, "embedding")
    reports = []
    begin = active = None
    done = deferred = 0
    sent = None
    receipts = []
    for row in sorted(events):
        at, event, pid, batch, count, wall = row
        if pid != settings.pid or wall + 1_000_000 < int((settings.worker_started or settings.started) * 1e9):
            raise ValueError("索引批次的嵌入模型进程代次不符")
        if event == "dispatch":
            if active or at != batch or not count:
                raise ValueError("索引批次缺失终态或序号错误")
            begin = begin or row
            active = row
            continue
        if active is None or active[2:5] != row[2:5] or at <= active[0]:
            raise ValueError("索引请求中断或进程已更换")
        if event == "sent" and sent is None:
            sent = at
            continue
        active = None
        if event == "deferred" and sent is None:
            # An admission was withdrawn before the socket write. Retain
            # the delay and count it separately from native completions.
            deferred += 1
            continue
        if event != "complete" or sent is None or at <= sent:
            raise ValueError("索引批次缺少唯一实发回执或终态错误")
        receipts.append(dict(dispatchNs=batch, sentNs=sent, completeNs=at, count=count))
        sent = None
        done += count
        if done >= total:
            rows = [r for r in native if begin[-1] <= r["startNs"] <= wall
                    and r["endNs"] <= wall + 100_000_000]
            if len(rows) != done or done != total:
                raise ValueError("同一索引窗口的原生任务与已完成的输入数不相符")
            if legacy:
                # da2b3472 has no resident worker in its descriptor. Its timings are comparison-only.
                if len({r["port"] for r in rows}) != 1 or any(r["pid"] != pid for r in rows):
                    raise ValueError("旧版索引原生任务来自多个进程或端口")
            elif not _same_embedding_worker(rows, generation):
                raise ValueError("索引原生任务的进程代次、端口或槽位不符")
            seconds = (at - begin[0]) / 10**9
            proof = peak(rows)
            reports.append(dict(round=len(reports) + 1, items=total, seconds=seconds, deferred=deferred,
                                generation=generation, receipts=receipts, batchMax=max(r["count"] for r in receipts),
                                itemsPerSecond=total / seconds, peak=len(proof), witnesses=proof,
                                firstNs=begin[0], lastNs=at))
            begin = None
            receipts = []
            done = deferred = 0
    if active or begin:
        raise ValueError("索引批次缺少完整终态")
    return reports


def _set_low(client):
    settings = installed.sync_settings(client)
    current = status(client)["reasoning"]
    if not current["ready"] or current["levels"][0] != "low":
        raise RuntimeError("后台模型尚未确认最低档位")
    fixed = materials_stages.settings(dict.fromkeys(materials_stages.FIELDS, "low"), current["identity"])
    settings["settings"].update(fixed)
    saved = client.put(API + "/settings", json=settings).raise_for_status().json()
    if not fixed.items() <= saved["settings"].items():
        raise RuntimeError("后台推理档位生效失败")


def _reading(number, images):
    speed = 1200 + 10 * number
    return (f"GPU Fan Speed {speed} RPM" if images
            else f"显卡在测试工况 {number + 1:02d} 下的风扇转速为 {speed} RPM。")


def _files(batch, count, *, images=False):
    files = {}
    for i in range(count):
        number = (batch - 1) * count + i
        text = _reading(number, images)
        if images:
            from tests.fixtures.manual_inputs import _pdf
            from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments

            page = (f"BT /F1 9 Tf 8 48 Td (GPU Test {number + 1:02d}) Tj "
                    f"0 -20 Td (Fan Speed: {text.removeprefix('GPU Fan Speed ')}) Tj ET")
            scan, = iter_fragments("scan.pdf", _pdf([page.encode("ascii")]))
            files[f"sample-{batch:03d}-{i:03d}.png"] = scan["image"]
            continue
        files[f"sample-{batch:03d}-{i:03d}.txt"] = text.encode()
    return files


def _tickets(batch, count):
    return {f"sample-{batch:03d}-{i:03d}.txt":
            f"测试单号 VAST-{batch:03d}-{i:03d}。该单号仅用于隔离测试。测试环境温度 {20 + i % 10} 摄氏度。".encode()
            for i in range(count)}


def upload(client, gateway, db, batch=1, count=48, *, images=False, tickets=False, prepared=None):
    knowledge_live._isolated(client, gateway, db)
    revision = knowledge_live._status(client)["revision"]
    dataset = f"隔离样本{batch:03d}"
    files = prepared or (_tickets(batch, count) if tickets else _files(batch, count, images=images))
    knowledge_live._upload(client, dataset, revision, files)
    return {(dataset, name): sha256(data).hexdigest() for name, data in files.items()}


def _official_snapshot(root):
    """A real searchable About page, 46 driver pages and a manual with its original image."""
    from vastarmorai_service_manager.materials_sync import backup, repository

    source = installed.smoke.PROJECT / "src/vastarmorai-materials/ServiceSupport"
    target = root / "seed/ServiceSupport"
    pages = target / "DriverDownload"
    pages.mkdir(parents=True)
    for item in sorted((source / "DriverDownload").glob("[0-9]*.md"))[:46]:
        shutil.copyfile(installed.runtime_paths.checked_path(item), pages / item.name)
    # Driver entries cannot be expanded by semantic search. Include a verified passage.
    about = Path("AboutVASTARMOR/About/index.md")
    (target.parent / about).parent.mkdir(parents=True)
    shutil.copyfile(installed.runtime_paths.checked_path(source.parent / about), target.parent / about)
    shutil.copytree(source / "UserManual", target / "UserManual", symlinks=True)
    repo = repository.Repository(root / "original/materials.sqlite3")
    repo.initialize(target.parent)
    if len(repo.snapshot().documents) != 48 or not repo.assets():
        raise ValueError("官网测试样本或手册原件不完整")
    snapshot = root / "official.sqlite3"
    backup.export_database(repo.path, snapshot, version=repo.head().active)
    return snapshot


def _request_official(client):
    response = client.post(API + "/understand", json={"revision": status(client)["revision"]})
    if response.raise_for_status().status_code != 202 or response.json().get("accepted") is not True:
        raise RuntimeError("未确认接受官网补充理解任务")


def _official_ready(db, expected=None):
    from vastarmorai_mcp_materials import database

    with database.reader(db) as conn:
        head = database.read_head(conn)
        docs = dict(conn.execute(
            "SELECT path, restriction='' AND json_extract(source,'$.understanding.state')='ready' "
            "AND json_array_length(source,'$.understanding.fragments')>0 FROM documents WHERE version=?",
            (head.active,),
        ))
    if len(docs) != 48 or expected is not None and expected != docs.keys():
        raise ValueError("当前修订与官网原始样本不符")
    return head, docs


def _manual_ready(rows, expected, *, tickets=False, assess=False):
    entries = rows["entries"]
    if len(entries) != len(expected) or len({e["id"] for e in entries}) != len(entries):
        return False
    if {(e["dataset"], e["name"]): e["digest"] for e in entries} != expected:
        raise ValueError("登记的资料与上传文件不一致")
    if any(e["revision"] != rows["revision"] for e in entries):
        return False
    batches = {}
    demand = {name: sum(k[0] == name for k in expected) for name, _ in expected}
    for action in ("import", "enrich"):
        jobs = [j for j in rows["jobs"] if j["action"] == action]
        if any(j["status"] != "completed" or j["done"] != j["total"] for j in jobs):
            return False
        actual = {j["dataset"]: j["total"] for j in jobs}
        if len(actual) != len(jobs) or actual != demand:
            return False
        batches[action] = {j["dataset"]: j["batchId"] for j in jobs}
    if (batches["import"] != batches["enrich"] or not all(batches["import"].values())
            or len(set(batches["import"].values())) != len(demand)):
        return False
    if tickets or assess:
        # Check unresolved counts against individual publication decisions below.
        return True
    # No remaining job can resolve an unverified candidate in these isolated batches.
    unresolved = sum(1 for e in entries if e["restricted"] or e["state"] != "ready" or not e["fragments"]
                     or e["pending"] or e["unverifiedCount"] or e["unreviewedTextCount"])
    if unresolved:
        raise ValueError(f"全部录入任务已完成，仍有 {unresolved} 份资料受限、未就绪或待核对")
    return True


def _cache_ready(path, target):
    from vastarmorai_mcp_materials import database, vector_store

    if not path.exists():
        return False
    uri = installed.runtime_paths.ordinary_path(database.checked_file(path)).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.execute("BEGIN")
        vector_store.check_format(conn)
        metadata = conn.execute("SELECT revision,model,manifest,total,ready FROM metadata WHERE id=1").fetchone()
        if metadata != (*target.identity, 1):
            return False
        vector_store.check_rows(conn, target)
    return True


def _authorized_plan(db, source, official, settings, preview):
    """Use the same private, revision-bound frame decisions as the indexer, without creating a queue."""
    from tests import pixel_permissions
    from vastarmorai_mcp_materials import knowledge_vectors, pixel_access

    revision = source.head.revision
    permits = pixel_access.NONE
    if any(part.get("visual") for collection in (official, source.knowledge)
           for item in collection.values() for part in item["fragments"]):
        if not preview or any(preview.get(k) for k in ("pending", "retry", "unavailable", "refreshing")):
            return None
        permits = pixel_permissions.current(db, revision)
        if preview.get("allowed") and not permits.frames:
            return None
    return knowledge_vectors.plan(revision, source.knowledge, settings, official=official, permits=permits)


def _covers_entries(plan, knowledge, official):
    """Website pictures share this manifest but cannot satisfy a missing intake owner."""
    manual = set()
    for key, owners in plan.owners.items():
        for owner, position in owners:
            if owner in official:
                if plan.images.get(key) != (owner, position):
                    return False
            else:
                manual.add(owner)
    return manual == knowledge.keys()


def _check_published_samples(source):
    """These single-frame samples must all be eligible. Never unlock a denied frame."""
    from vastarmorai_mcp_materials.fragment_scope import safety_blocks

    denied = sum(bool(safety_blocks(item)) or not item["fragments"]
                 or any(f.get("safety") != "allowed" for f in item["fragments"])
                 for item in source.knowledge.values())
    if denied:
        raise ValueError(f"{denied} 份录入样本存在禁止公开或未确认的内容，无法通过完整向量验收")


def _ticket_scope(rows, source):
    """Each synthetic ticket has one fragment. Only an explicit allow can count toward 48."""
    from vastarmorai_mcp_materials.fragment_scope import safety_blocks

    entries = {e["id"]: e for e in rows["entries"]}
    if entries.keys() != source.knowledge.keys():
        raise ValueError("单号回执与发布的原件集合不一致")
    allowed, verdicts = set(), {}
    for identity, item in source.knowledge.items():
        entry = entries[identity]
        if (entry["restricted"] or entry["state"] != "ready" or entry["fragments"] != 1
                or len(item["fragments"]) != 1 or any(entry[k] != item[k] for k in ("name", "dataset", "digest"))):
            raise ValueError("测试单号未就绪、原件不符或缺少独立判定")
        verdict = item["fragments"][0].get("safety")
        if verdict not in ("allowed", "blocked", "unknown") or bool(safety_blocks(item)) != (verdict != "allowed"):
            raise ValueError("测试单号的公开判定缺失或不一致")
        if verdict == "allowed":
            if entry["pending"] or entry["unverifiedCount"] or entry["unreviewedTextCount"]:
                raise ValueError("允许公开的测试单号存在待核对内容")
            allowed.add(identity)
        verdicts[entry["name"]] = verdict
    if len(verdicts) != len(entries):
        raise ValueError("测试单号文件重名")
    blocked = sum(v == "blocked" for v in verdicts.values())
    return allowed, dict(byFile=verdicts, allowed=len(allowed), blocked=blocked,
                         unknown=len(entries) - blocked - len(allowed), blockedRate=blocked / len(entries))


def _supplement(decisions, batch):
    shortfall = 48 - decisions["allowed"]
    if shortfall <= 0:
        return 0
    if batch >= 8:
        raise ValueError("测试单号补充后仍不足 48 份可公开资料")
    return shortfall


def _ticket_query(decisions):
    name = min(k for k, verdict in decisions["byFile"].items() if verdict == "allowed")
    _, batch, index = name.removesuffix(".txt").split("-")
    # The temperature and the disclaimer are separate facts. Asking for all
    # three on one row excludes the ticket before semantic scoring can begin.
    ticket = f"VAST-{batch}-{index}"
    return f"测试单号 {ticket}。", ticket


def _input_digest(expected):
    return sha256(json.dumps(sorted(expected.items()), ensure_ascii=False).encode()).hexdigest()


def _official_digest(db):
    """Pin the submitted raw pages and linked asset digests independently of database UUIDs."""
    from vastarmorai_mcp_materials import database

    with database.reader(db) as conn:
        version = database.read_head(conn).active
        records = dict(conn.execute("SELECT path,raw FROM documents WHERE version=?", (version,)))
        for path, position, url, digest in conn.execute(
                "SELECT path,position,url,digest FROM links JOIN assets USING(version,url) WHERE version=?", (version,)):
            records[path, position, url] = digest
    return _input_digest({json.dumps(k): v for k, v in records.items()})


def _fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _membership(item, text_keys, images):
    """Keep ordered content and decisions. Omit per-run row IDs, stamps and pixel tokens."""
    fields = ("location", "visual", "name", "url", "sha256", "pixelDigest", "safety", "frameBlocked",
              "facts", "literals", "records", "observations", "approved", "automatic", "pending")
    parts = [{key: fragment[key] for key in fields if key in fragment} for fragment in item.get("fragments", ())]
    return _fingerprint([item.get("digest"), item.get("state"), parts, sorted(text_keys), sorted(images)])


def _decisions(db, head, official):
    """Hash approved, denied and unresolved claims before the serving projection omits them."""
    from vastarmorai_mcp_materials import database

    fields = ("kind", "index", "digest", "decision", "manual", "stage")
    decisions = {}
    with database.reader(db) as conn:
        if database.read_head(conn) != head:
            raise ValueError("原件判定不属于最终修订")
        rows = conn.execute("SELECT path,source FROM documents WHERE version=? AND (section='Knowledge')=?",
                            (head.active, not official))
        for path, payload in rows:
            original = json.loads(payload)["understanding" if official else "knowledge"]
            name = path if official else original["name"]
            fragments = []
            for part in original["fragments"]:
                proofs = [{k: row[k] for k in fields if k in row} for row in part.get("proofs", ())]
                fragments.append((part["location"], part.get("safety"), proofs, part.get("unreviewedText", ())))
            if name in decisions:
                raise ValueError("固定原件出现重复审核记录")
            decisions[name] = _fingerprint(fragments)
    return decisions


def _expected_reading(name, facts):
    match = re.fullmatch(r"sample-(\d{3})-(\d{3})\.(txt|png)", name)
    if not match:
        raise ValueError("不属于固定工作量的原件")
    batch, index = int(match[1]), int(match[2])
    if not 1 <= batch <= 48 or not 0 <= index < 48 or batch > 1 and (index or match[3] == "png"):
        raise ValueError("原件编号不符合固定工作量")
    number = batch + index
    rpm = {m for line in facts for m in re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)\s*RPM(?![a-z])", line, re.I)}
    ids = {int(m) for line in facts for m in re.findall(r"(?:GPU\s*Test|工况)\s*(\d+)", line, re.I)}
    if ((facts and match[3] == "txt" and not rpm) or rpm - {str(1190 + 10 * number)} or ids - {number}):
        raise ValueError("原件与获准的测试工况或转速不符")
    return [int(v) for v in rpm]


def _scope(rows, source, plan, permits, target, *, official=None):
    """Compare each original's projected facts and pixel grants, including zero-vector owners."""
    from vastarmorai_mcp_materials.fragment_scope import frame_key, unavailable_frames

    for owner, i in plan.images.values():
        if owner in source.documents:
            item = official[owner]
            if (frame_key(item["fragments"][i]) in unavailable_frames(item)
                    or not permits.key(source.head.revision, owner, item, i)):
                raise ValueError("官网图像缺少当前修订许可")
    if rows is None:
        scope = {}
        for path, item in source.official.items():
            keys = target.documents.get(path, ())
            images = sorted(i for owner, i in plan.images.values() if owner == path)
            scope[path] = dict(text=len(keys), images=images, membership=_membership(item, keys, images),
                               safety=[p.get("safety", "unknown") for p in item["fragments"]])
        return scope
    entries = {e["id"]: e for e in rows["entries"]}
    if not source.knowledge.keys() <= entries.keys():
        raise ValueError("发布的录入资料超出本轮范围")
    channels = defaultdict(lambda: {"text": [], "images": [], "keys": []})
    for key, owners in plan.owners.items():
        for owner, position in owners:
            if owner in source.documents:
                continue
            entry = entries[owner]
            item = source.knowledge[owner]
            fragment = item["fragments"][position]
            if (entry["restricted"] or fragment.get("safety") != "allowed"
                    or any(entry[k] != item[k] for k in ("name", "digest", "dataset"))):
                raise ValueError("未授权或映射不一致的原件进入向量索引")
            if key in plan.images:
                if (plan.images[key] != (owner, position) or frame_key(fragment) in unavailable_frames(item)
                        or not permits.key(source.head.revision, owner, item, position)):
                    raise ValueError("图像索引中的画面缺少当前修订许可")
                channels[owner]["images"].append(position)
            else:
                if not (fragment.get("facts") or fragment.get("records") or fragment.get("observations")):
                    raise ValueError("没有发布证据的原件进入文字向量索引")
                channels[owner]["text"].append(position)
                channels[owner]["keys"].append((position, key))
    scope = {}
    for owner, entry in entries.items():
        item = source.knowledge.get(owner, {})
        name = entry["name"]
        if name in scope:
            raise ValueError("固定工作量中的原件文件名重复")
        if not item and not entry["restricted"] and entry["state"] != "skipped":
            raise ValueError("录入资料缺少对应的发布副本")
        if item and any(entry[k] != item[k] for k in ("name", "dataset", "digest")):
            raise ValueError("发布的资料与原件身份不一致")
        positions = channels[owner]
        if any(fragment.get("facts") and i not in positions["text"]
               for i, fragment in enumerate(item.get("fragments", ()))):
            raise ValueError("已公开的原件事实缺少对应文字向量")
        for i, fragment in enumerate(item.get("fragments", ())):
            if (fragment.get("visual") and (fragment.get("facts") or fragment.get("records"))
                    and frame_key(fragment) not in unavailable_frames(item)
                    and permits.key(source.head.revision, owner, item, i) and i not in positions["images"]):
                raise ValueError("已具备图像许可的原件缺少对应图片向量")
        facts = [text for i in positions["text"] for text in item["fragments"][i].get("facts", ())]
        scope[name] = dict(**{k: entry[k] for k in ("state", "restricted", "pending", "unverifiedCount",
                                                    "unreviewedTextCount")},
                           safety=[p.get("safety", "unknown") for p in item.get("fragments", ())],
                           text=sorted(positions["text"]), images=sorted(positions["images"]),
                           membership=_membership(item, positions["keys"], positions["images"]),
                           rpm=_expected_reading(name, facts))
    return scope


def _scan_query(scope):
    """Use the first predeclared sample with its exact expected measurement and both grants."""
    for i in range(48):
        row = scope[f"sample-001-{i:03d}.png"]
        expected = 1200 + 10 * i
        if row["images"] and row["text"] and expected in row["rpm"]:
            return _reading(i, True), str(expected)
    raise ValueError("扫描图中没有同时可查原图与已核实转速的样本")


def _vectors(client, db, head, settings, *, official, images, eligible=None, receipts=None):
    from vastarmorai_mcp_materials import database, database_index, knowledge_vectors, vector_store

    info = status(client)
    index = knowledge_live._status(client).get("knowledgeIndex") or {}
    if (info["revision"] != head.revision or info["hybridStatus"] != "ready"
            or index.get("revision") != head.revision or index.get("reason")):
        return None
    total = info["indexProgress"]["total"]
    if not total or info["indexProgress"]["done"] != total:
        return None
    counts = {k: index.get(k + "Total", 0) for k in ("text", "image", "officialImage")}
    if (any(index.get(k + "Done", 0) != v for k, v in counts.items())
            or not official and receipts is None and not counts["text"]):
        return None
    # snapshot revalidates the original links, serving projection and publication receipts.
    source = database.snapshot(db)
    if source.head != head or (eligible is None and receipts is None and
                               len(source.official if official else source.knowledge) != 48):
        return None
    snapshot = database_index.build_snapshot(source)
    target = vector_store.manifest(head.revision, snapshot.documents, settings)
    cache = vector_store.cache_path(db)
    stamp = vector_store.stamp(cache)
    if len(target.prompts) != total or not vector_store.load(cache, target):
        return None
    plan = _authorized_plan(db, source, snapshot.official, settings, info.get("publicPreview"))
    if plan is None:
        return None
    website = sum(owner in snapshot.official for owner, _ in plan.images.values())
    if (counts["officialImage"] != website or counts["image"] != len(plan.images) - website
            or counts["text"] != len(plan.target.prompts) - len(plan.images)):
        return None
    owners = source.knowledge if eligible is None else dict.fromkeys(eligible)
    if receipts is None and not _covers_entries(plan, owners, snapshot.official):
        if eligible is not None:
            raise ValueError("单号向量归属不等于实际允许公开的原件集合")
        return None
    if plan.target.prompts and not _cache_ready(knowledge_vectors.cache_path(db), plan.target):
        return None
    if stamp != vector_store.stamp(cache):
        return None
    result = dict(officialText=total, **counts), plan.target.digest, target.digest, stamp
    scope = None
    if receipts is not None or official:
        from tests import pixel_permissions

        grants = pixel_permissions.current(db, head.revision)
        scope = _scope(receipts, source, plan, grants, target, official=snapshot.official)
        decisions = _decisions(db, head, official)
        if decisions.keys() != scope.keys():
            raise ValueError("逐件审核证据与实际发布清单不同")
        for name, digest in decisions.items():
            scope[name]["decisions"] = digest
    groups = {("official", "text"): set(target.prompts),
              ("knowledge", "text"): plan.target.prompts.keys() - plan.images.keys(),
              ("official", "image"): {k for k, (owner, _) in plan.images.items() if owner in snapshot.official},
              ("knowledge", "image"): {k for k, (owner, _) in plan.images.items() if owner in source.knowledge}}
    return *result, scope, groups


_VISION = re.compile(r"materials-vision complete monotonic_ns=(\d+) purpose=(\w+) wave=\d+ request=(\d+) ")
_SELECTION = re.compile(r"materials-vision selection monotonic_ns=(\d+) purpose=(\w+) candidates=(\d+) "
                        r"compatible=(\d+) preparedWidth=(\d+) selected=(\d+) waitMs=([0-9.]+) reason=(\w+)")
_IMAGE = re.compile(r"materials-embedding complete monotonic_ns=(\d+) pid=(\d+) wave=(\d+) request=\d+ count=\d+")
_LEGACY_TEXT = re.compile(r"materials-index (dispatch|complete|interrupted) monotonic_ns=(\d+) kind=text count=(\d+)")
_COMMIT = re.compile(r"materials-index-commit monotonic_ns=(\d+) pid=(\d+) batch=(\d+) kind=(text|image) "
                     r"count=(\d+) source=(official|knowledge) revision=([a-f0-9]{24}) digest=([a-f0-9]{64}) "
                     r"keys=([a-f0-9,]+)(?: request=(\d+))?")
_PICTURE = re.compile(r"materials-embedding (sent|complete) monotonic_ns=(\d+) pid=(\d+) wave=(\d+) "
                      r"request=(\d+) count=(\d+)")


def _commits(logs, run, pid, start, end, head, groups):
    """Verify the fresh candidate's durable receipts, including reusable seed vectors."""
    keys = {group: {sha256(k.encode("ascii")).hexdigest()[:24]: k for k in values}
            for group, values in groups.items()}
    current = sha256(head.revision.encode()).hexdigest()[:24]
    sends, completions, rows = defaultdict(list), {}, []
    for path in (logs / run).glob("supervisor.log*"):
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if f"runId={run} " not in line:
                    continue
                if m := _COMMIT.search(line):
                    if int(m[2]) == pid and int(m[1]) <= end:
                        rows.append(m.groups())
                elif (m := _INDEX.search(line)) and int(m[3]) == pid:
                    source = "knowledge" if " source=knowledge" in line else "official"
                    if m[1] == "complete":
                        completions[int(m[4]), None] = int(m[2]), int(m[5]), source
                    elif m[1] == "sent":
                        sends[int(m[4]), None].append((int(m[2]), int(m[5]), source))
                elif (m := _PICTURE.search(line)) and int(m[3]) == pid and int(m[5]) < int(m[6]):
                    key = int(m[4]), int(m[5])
                    if m[1] == "complete":
                        completions[key] = int(m[2]), 1, None
                    elif " transport=array" in line:
                        sends[key].append((int(m[2]), int(m[6]), None))
    seen, covered, receipts = set(), defaultdict(set), []
    counts = defaultdict(int)
    arrays = defaultdict(list)
    for at, _, batch, kind, weight, source, revision, digest, fingerprints, request in sorted(rows, key=lambda x: int(x[0])):
        at, batch, weight = int(at), int(batch), int(weight)
        lane = int(request) if request is not None else None
        done, completed, channel = completions.get((batch, lane), (0, 0, None))
        group = source, kind
        markers = fingerprints.split(",")
        if (not batch < done <= at or completed != weight or channel and source != channel
                or (lane is None) != (kind == "text") or (batch, lane) in seen
                or len(markers) != weight or len(set(markers)) != weight or any(len(k) != 24 for k in markers)):
            raise ValueError("向量提交与实际完成的批次、来源、条数或修订不符")
        seen.add((batch, lane))
        full = [keys[group][k] for k in markers if k in keys[group]]
        if len(full) == weight:
            if sha256("\n".join(full).encode("ascii")).hexdigest() != digest:
                raise ValueError("向量提交键顺序或摘要不符")
        elif revision == current:
            raise ValueError("向量提交超出最终修订许可范围")
        covered[group].update(full)
        if at >= start:
            counts[f"{source}.{kind}"] += weight
        sent = sends.get((batch, lane), ())
        if len(sent) == 1:
            stamp, width, origin = sent[0]
            if start <= batch < stamp < done and width == 6 and origin == channel and (lane is not None or weight == 6):
                arrays[batch, stamp, kind].extend([source] * weight)
        receipts.append(dict(committedNs=at, completedNs=done, batch=batch, request=lane, count=weight,
                             kind=kind, source=source, revision=revision, digest=digest, keys=markers))
    if any(covered[group] != values for group, values in groups.items()):
        raise ValueError("缺少覆盖最终许可清单的向量提交凭据")
    # Each row of an image array shares one wire timestamp. Separate HTTP requests do not count.
    six = next((dict(batch=batch, sentNs=stamp, kind=kind, sources=sorted(set(sources)))
                for (batch, stamp, kind), sources in arrays.items() if len(sources) == 6), None)
    return dict(committed=dict(counts), receipts=receipts, sixInputBatch=six)


def _clock_offset():
    return time.time_ns() - time.monotonic_ns()


def _check_clock(offset):
    if abs(_clock_offset() - offset) >= 1_000_000:
        raise ValueError("系统时钟与单调时钟的偏移变化达到 1 毫秒，无法关联原生日志，请重测")


def _timeline(logs, run, start, end):
    """Export only admission metadata and per-lane milestones, without prompts or model output."""
    from tests import materials_latency

    events = []
    for path in (logs / run).glob("supervisor.log*"):
        for match in _SELECTION.finditer(path.read_text(encoding="utf-8", errors="replace")):
            if start <= int(match[1]) <= end:
                events.append(dict(stamp=int(match[1]), kind="selection", purpose=match[2],
                                   candidates=int(match[3]), compatible=int(match[4]), preparedWidth=int(match[5]),
                                   selected=int(match[6]), waitMs=float(match[7]), reason=match[8]))
    for read in (materials_latency._vision_events, materials_latency._vision_handoffs):
        events.extend(event._asdict() for event in read(logs, run)
                      if start <= event.stamp <= end and event.kind != "selection")
    return sorted(events, key=lambda row: row["stamp"])


def _legacy_text(events, native, pid, offset):
    """The original intake logs provide no batch ID. Reject ambiguous pairing with native tasks."""
    _check_clock(offset)
    pending = None
    used = set()
    for at, event, count in sorted(events):
        if event == "dispatch" and pending is None:
            pending = (at, count)
            continue
        if event != "complete" or pending is None or count != pending[1] or pending[0] >= at or not count:
            raise ValueError("旧版录入嵌入批次缺少完整的派发及完成事件")
        first = pending[0]
        # The launcher records the wall clock only to the millisecond.
        matches = [(row["port"], row["task"]) for row in native if row["pid"] == pid and
                   first + offset - 1_000_000 <= row["startNs"] <= row["endNs"] <= at + offset]
        if len(matches) != count or len(set(matches)) != count or any(pair in used for pair in matches):
            raise ValueError("旧版录入批次与原生任务无法逐一对应")
        used.update(matches)
        pending = None
        yield first, at, count
    if pending:
        raise ValueError("旧版录入嵌入批次尚未结束")


def _stages(logs, run, pid, start, end, *, baseline_offset=None):
    """Only completed inferences inside the measured business window, excluding startup and retrieval."""
    phases = defaultdict(list, {"text": [], "image": []})
    legacy = []
    for path in (logs / run).glob("supervisor.log*"):
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if f"runId={run} " not in line:
                    continue
                if m := _VISION.search(line):
                    key, first, last, count = m[2], int(m[3]), int(m[1]), 1
                elif (m := _INDEX.search(line)) and m[1] == "complete" and int(m[3]) == pid:
                    key, first, last, count = "text", int(m[4]), int(m[2]), int(m[5])
                elif (m := _IMAGE.search(line)) and int(m[2]) == pid:
                    key, first, last, count = "image", int(m[3]), int(m[1]), 1
                elif baseline_offset is not None and (m := _LEGACY_TEXT.search(line)):
                    if start <= int(m[2]) <= end:
                        legacy.append((int(m[2]), m[1], int(m[3])))
                    continue
                else:
                    continue
                if start <= first < last <= end:
                    phases[key].append((first, last, count))
                    if key == "text":
                        source = "knowledgeText" if " source=knowledge" in line else "officialText"
                        phases[source].append((first, last, count))
    if legacy:
        native = native_intervals(logs, run, "embedding")
        phases["text"].extend(_legacy_text(legacy, native, pid, baseline_offset))
    result = {}
    for key, records in phases.items():
        if not records:
            result[key] = {"items": 0, "itemsPerSecond": None}
            continue
        first = min(row[0] for row in records)
        last = max(row[1] for row in records)
        seconds = (last - first) / 1e9
        count = sum(row[2] for row in records)
        result[key] = dict(firstNs=first, lastNs=last, seconds=seconds, items=count, itemsPerSecond=count / seconds)
    return result


def _stable_vectors(client, db, head, settings, *, official, images, eligible=None, **options):
    verified = _vectors(client, db, head, settings, official=official, images=images, eligible=eligible, **options)
    if verified is None or not official:
        return verified
    # The website reader preloads independently every 500 ms. Check the same
    # manifest across two refresh intervals before the single scored query.
    # Include this wait in both versions' end-to-end time.
    time.sleep(_PRELOAD_SECONDS)
    if _vectors(client, db, head, settings, official=True, images=images, eligible=eligible) != verified:
        return None
    return verified


def _main_worker(runtime, model):
    from vastarmorai_service_manager.analytics_sampler import loaded_workers

    port = int(runtime["endpoints"]["llama"].rsplit(":", 1)[-1])
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5, trust_env=False) as client:
        listing = client.get("/models").raise_for_status().json()
    return loaded_workers(runtime["processes"]["llama"], port, listing)[model]


_THREADPOOL = re.compile(
    r"^(\S+) INFO runId=([a-f0-9]{32}) role=(llama|embedding) pid=\d+ "
    r"\[child_pid=(\d+) role=\3 (?:stdout|stderr)\] \[(\d+)\] "
    r"(\d+)\.(\d\d)\.(\d{3})\.(\d{3}) I cmn\s+init: llama threadpool init, n_threads = (\d+)\s*$"
)


def _worker_cpus(worker):
    import psutil

    _, pid, started = worker
    process = psutil.Process(pid)
    cpus = sorted(os.sched_getaffinity(pid))
    if not cpus or process.create_time() != started or not process.is_running():
        raise ValueError("读取可用 CPU 时驻留进程已更换")
    return cpus


def _worker_cpu_profile(logs, run, role, router, worker):
    """Match native pool initialization to the verified worker, independently of the OS allowance."""
    port, _, started = worker
    pools = []
    for path in (logs / run).glob(role + ".log*"):
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if "threadpool init" not in line or not (m := _THREADPOOL.match(line)):
                    continue
                if (m[2], m[3], int(m[4]), int(m[5])) != (run, role, router, port):
                    continue
                minute, sec, ms, us, threads = map(int, m.groups()[5:])
                elapsed = ((minute * 60 + sec) * 1000 + ms) * 1000 + us
                if started + elapsed / 1e6 <= datetime.fromisoformat(m[1]).timestamp() + .002:
                    pools.append(threads)
    if len(pools) != 1 or pools[0] <= 0:
        raise ValueError(f"{role} 缺少同代唯一线程池初始化记录")
    return dict(threadpoolThreads=pools[0], allowedCpus=_worker_cpus(worker))


def _cpu_evidence(logs, runtime, model, settings, presets, *, required):
    import psutil

    workers = {}
    for name, role in (("main", "llama"), ("embedding", "embedding")):
        try:
            if role == "llama":
                router = runtime["processes"]["llama"]["pid"]
                worker = _main_worker(runtime, model)
            else:
                router = settings.pid
                worker = settings.worker_port, settings.worker_pid, settings.worker_started
            profile = _worker_cpu_profile(logs, runtime["runId"], role, router, worker)
        except (OSError, KeyError, ValueError, RuntimeError, psutil.Error, httpx.HTTPError):
            if required:
                raise
            continue
        presets[name].update(profile)
        workers[name] = worker
    return workers


def _partition_cores(presets, root=Path("/sys/devices/system/cpu")):
    """Reconstruct each whole physical core independently of the launcher's CPU placement."""
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise ValueError("CPU 分区验证需要 Linux x86_64")
    affinity = os.sched_getaffinity(0)
    count = len(affinity)
    if (count < 3 or affinity != set(range(count))
            or any((root / field).read_text().strip() != f"0-{count - 1}" for field in ("online", "present"))):
        raise ValueError("CPU 分区验证需要全部逻辑 CPU 在线、编号从 0 连续且亲和性完整")
    cores = Counter()
    for cpu in range(count):
        raw = (root / f"cpu{cpu}/topology/thread_siblings_list").read_text().strip()
        if not (m := re.fullmatch(r"(0|[1-9][0-9]*)(?:([,-])(0|[1-9][0-9]*))?", raw)):
            raise ValueError("无法核实 SMT 兄弟线程")
        core = (int(m[1]),) if m[3] is None else (int(m[1]), int(m[3]))
        if (cpu not in core or len(core) == 2 and core[0] >= core[1]
                or m[2] == "-" and core[1] != core[0] + 1):
            raise ValueError("SMT 兄弟线程记录不一致")
        cores[core] += 1
    if any(votes != len(core) for core, votes in cores.items()):
        raise ValueError("SMT 兄弟线程未相互确认")
    n = len(cores)
    if n < 3:
        raise ValueError("CPU 分区验证至少需要 3 个物理核")
    ordered = sorted(cores)
    main = n // 2
    end = main + max(1, n * 3 // 10)
    groups = dict(main=ordered[:main], embedding=ordered[main:end], reserve=ordered[end:])
    for role in ("main", "embedding"):
        expected = sorted(cpu for core in groups[role] for cpu in core)
        if (presets[role]["threadpoolThreads"] != len(groups[role])
                or presets[role]["allowedCpus"] != expected):
            raise ValueError(f"{role} 线程池或 CPU 掩码与完整物理核分区不符")
    return groups


def _thread_masks(pid, started, cpus):
    import psutil

    process = psutil.Process(pid)
    if process.create_time() != started:
        raise ValueError("CPU 抽查进程代次已变化")
    task = f"/proc/{pid}/task"
    masks = Counter()
    departed = 0
    tids = set(map(int, os.listdir(task)))
    if pid not in tids:
        raise ValueError("CPU 抽查缺少进程主线程")
    for tid in tids:
        try:
            allowed = os.sched_getaffinity(tid)
        except ProcessLookupError:
            if tid == pid or os.path.exists(f"{task}/{tid}"):
                raise
            departed += 1
            continue
        if not allowed or not allowed <= cpus or tid == pid and allowed != cpus:
            raise ValueError(f"进程 {pid} 的线程 {tid} CPU 掩码不符合分区")
        masks[tuple(sorted(allowed))] += 1
    if not masks or not process.is_running():
        raise ValueError("未完成同代进程 CPU 掩码抽查")
    return dict(pid=pid, started=started, checkedTids=sum(masks.values()), departed=departed,
                masks=[dict(allowedCpus=list(mask), tids=count) for mask, count in sorted(masks.items())])


def _pressure_samples(trial, samples):
    if "semantic" in trial:
        report = trial["semantic"]
        windows = [(report["firstNs"], report["lastNs"])]
    else:
        report = trial.get("overflow") or trial["mixed"]
        windows = [(r["mainForwardNs"], r["endNs"]) for r in report["foregroundRequests"]]
    return [i for i, sample in enumerate(samples) if sample["phase"] == "during"
            and any(start <= sample["startNs"] < sample["endNs"] <= end for start, end in windows)]


@contextmanager
def _verify_partition(args, trial, runtime, settings, db, gateway):
    """Observe four processes at low frequency. Short semantic bursts also wake the sampler directly."""
    from tests import vision_index_probe as probe

    run, presets, workers = trial["run"], trial["presets"], trial["cpuWorkers"]
    main = runtime["processes"]["llama"]
    routers = dict(main=(main["pid"], main["createTime"]), embedding=(settings.pid, settings.started))
    samples = []
    evidence = dict(verified=False, samples=samples)
    wake, stop = Event(), Event()

    def sample(phase):
        start = time.monotonic_ns()
        processes = {}
        for role, router in routers.items():
            cpus = set(presets[role]["allowedCpus"])
            processes[role + "Router"] = _thread_masks(*router, cpus)
            processes[role + "Worker"] = _thread_masks(*workers[role][1:], cpus)
        samples.append(dict(phase=phase, startNs=start, endNs=time.monotonic_ns(), processes=processes))

    def collect():
        while not stop.is_set():
            wake.wait(.5)
            wake.clear()
            if not stop.is_set():
                sample("during")

    try:
        evidence["cores"] = _partition_cores(presets)
        if len({pid for pid, _ in routers.values()} | {worker[1] for worker in workers.values()}) != 4:
            raise ValueError("双模型路由器与驻留进程归属重复")
        sample("before")
        with ThreadPoolExecutor(1, thread_name_prefix="partition") as pool:
            try:
                sampler = pool.submit(collect)
                yield wake
            finally:
                stop.set()
                wake.set()
            sampler.result()
        sample("after")
        if (_partition_cores(presets) != evidence["cores"] or _main_worker(runtime, args.model) != workers["main"]
                or probe._instance(db, gateway) != (run, settings)):
            raise ValueError("压力测量期间模型或 CPU 拓扑变化")
        evidence["pressureSamples"] = _pressure_samples(trial, samples)
        if not evidence["pressureSamples"]:
            raise ValueError("实际前台请求窗口内缺少完整 CPU 分区抽查")
        evidence["verified"] = True
    finally:
        evidence["processChecks"] = sum(len(row["processes"]) for row in samples)
        evidence["tidChecks"] = sum(p["checkedTids"] for row in samples for p in row["processes"].values())
        _save(args.output, run, "cpu-partition", evidence)


def _cumulative(runtime, model, settings):
    """Sample only outside the timed workload. Native rates reset on observation."""
    from http.client import HTTPException
    from vastarmorai_mcp_materials import embedding_client
    from vastarmorai_service_manager import analytics_sampler

    sample = {}
    for role in ("main", "embedding"):
        started = time.monotonic_ns()
        try:
            if role == "main":
                with httpx.Client(base_url=runtime["endpoints"]["llama"], timeout=1, trust_env=False) as client:
                    response = client.get("/metrics", params=dict(model=model, autoload="false"))
                    values, rounding = analytics_sampler._counts(response.raise_for_status().text)
                    counts = dict(prompt=values[0] if not rounding[0] else None,
                                  predicted=values[2] if not rounding[2] else None)
            else:
                counts = dict(prompt=analytics_sampler._input_count(embedding_client.request_metrics(settings)))
        except (OSError, ValueError, RuntimeError, HTTPException, httpx.HTTPError):
            counts = {}
        sample[role] = dict(probeNs=time.monotonic_ns() - started, counts=counts)
    return sample


def _deltas(before, after):
    result = {}
    for role, sample in before.items():
        values = {}
        for key, first in sample["counts"].items():
            last = after[role]["counts"].get(key)
            values[key] = last - first if first is not None and last is not None and last >= first else None
        result[role] = values
    return result


def _documents(args, client, gateway, db, logs, run, *, runtime=None):
    from tests import vision_index_probe as probe
    from vastarmorai_mcp_materials import database

    initial = database.head(db)
    instance, settings = probe._instance(db, gateway)
    if instance != run:
        raise ValueError("后台实例换代")
    if runtime:
        worker = _main_worker(runtime, args.model)
        before = _cumulative(runtime, args.model, settings)
    expected = {}
    assess = not args.official and (args.images or getattr(args, "matrix", False))
    if args.official:
        _, docs = _official_ready(db)
        expected = docs.keys()
        if any(docs.values()):
            raise ValueError("官网种子非冷启动")
        digest = _official_digest(db)
    origin = _clock_offset()
    started = time.monotonic_ns()
    deadline = started + args.timeout * 10**9
    if args.official:
        _request_official(client)
    else:
        for i in range(1, 49 if args.separate else 2):
            expected.update(upload(client, gateway, db, i, 1 if args.separate else 48,
                                   images=args.images, tickets=args.tickets,
                                   prepared=args.prepared[i - 1] if getattr(args, "matrix", False) else None))
            if args.separate:
                while len(knowledge_live._status(client)["entries"]) != i:
                    if time.monotonic_ns() >= deadline:
                        raise TimeoutError("无法确认分批录入结果")
                    time.sleep(.25)
    result = dict(complete=False, processed=0, firstNs=started, submitted=len(expected))
    result["inputSha256"] = digest if args.official else _input_digest(expected)
    if getattr(args, "matrix", False) and result["inputSha256"] != args.input_digest:
        raise ValueError("提交的样本与预先固定的输入摘要不同")
    published = None
    eligible = None
    ticket_query = None
    progress = []
    while time.monotonic_ns() < deadline:
        current = status(client)
        if (joint := current.get("jointProgress")) and (not progress or joint != progress[-1]["snapshot"]):
            progress.append(dict(observedNs=time.monotonic_ns(), snapshot=joint))
        if current["visionProgress"].get("unreleased"):
            raise RuntimeError("后台槽位未释放")
        if args.official:
            head, docs = _official_ready(db, expected)
            result["processed"] = sum(map(bool, docs.values()))
            ready = all(docs.values())
        else:
            rows = knowledge_live._status(client)
            if any(j["status"] in ("failed", "cancelled") for j in rows["jobs"]):
                raise RuntimeError("录入任务失败或取消")
            result["processed"] = sum(e["state"] == "ready" for e in rows["entries"])
            head = database.head(db)
            ready = rows["revision"] == head.revision and _manual_ready(
                rows, expected, tickets=args.tickets, assess=assess)
        if ready and head.revision != initial.revision:
            if published != head.revision:
                published = head.revision
                result.update(publishedNs=time.monotonic_ns(), version=head.active, epoch=head.epoch)
                if not args.official:
                    source = database.snapshot(db)
                    if source.head != head:
                        raise RuntimeError("核对录入安全判定时资料修订已变化")
                    if args.tickets:
                        eligible, decisions = _ticket_scope(rows, source)
                        round_number = len({e["dataset"] for e in rows["entries"]})
                        decisions.update(revision=head.revision, inputSha256=result["inputSha256"])
                        result.setdefault("ticketRounds", []).append(decisions)
                        _save(args.output, run, f"tickets-{round_number}", decisions)
                        if shortfall := _supplement(decisions, round_number):
                            if time.monotonic_ns() >= deadline:
                                raise TimeoutError("补充测试单号前已超期")
                            expected.update(upload(client, gateway, db, round_number + 1, shortfall, tickets=True))
                            result.update(submitted=len(expected), inputSha256=_input_digest(expected))
                            continue
                        ticket_query = _ticket_query(decisions)
                        result.update(eligible=len(eligible), queryTicket=ticket_query[1])
                    elif not assess:
                        _check_published_samples(source)
                    result.update(verifiedFiles=len(rows["entries"]),
                                  verifiedBatches=len({e["dataset"] for e in rows["entries"]}),
                                  completedJobs=sum(j["action"] in ("import", "enrich") for j in rows["jobs"]))
            options = dict(official=args.official, images=args.images, eligible=eligible)
            if assess:
                options["receipts"] = rows
            verified = _stable_vectors(client, db, head, settings, **options)
            if verified is not None:
                if args.official or assess:
                    result["scope"] = verified[4]
                    _save(args.output, run, "scope", result["scope"])
                    if args.images:
                        ticket_query = _scan_query(result["scope"])
                        result["queryRpm"] = int(ticket_query[1])
                indexed = time.monotonic_ns()
                if indexed >= deadline:
                    break
                calls = asyncio.run(_readback(gateway, args, head, logs, run, settings, deadline, ticket_query))
                # Exclude log flushing and post-run integrity checks from the timed request.
                finished = calls["lastNs"]
                if database.head(db) != head or probe._instance(db, gateway) != (run, settings):
                    raise RuntimeError("检索期间资料修订或模型代次已变更")
                if _vectors(client, db, head, settings, **options) != verified:
                    raise RuntimeError("检索期间索引或图像许可发生变化")
                if finished >= deadline:
                    raise TimeoutError("最终回查已超期，不能判定通过")
                elapsed = (finished - started) / 1e9
                if args.tickets:
                    result.update(eligiblePerSecond=result["eligible"] / elapsed, knowledgeManifest=verified[1])
                result.update(complete=True, seconds=elapsed, itemsPerSecond=len(expected) / elapsed,
                              vectors=verified[0], indexedNs=indexed, search=calls, lastNs=finished,
                              publicationSeconds=(result["publishedNs"] - started) / 1e9,
                              indexWaitSeconds=(indexed - result["publishedNs"]) / 1e9,
                              retrievalSeconds=(finished - indexed) / 1e9)
                break
        time.sleep(.5)
    until = result.get("indexedNs", time.monotonic_ns())
    _check_clock(origin)
    result["stages"] = _stages(logs, run, settings.pid, started, until,
                               baseline_offset=origin if args.baseline else None)
    raw = [r for r in native_intervals(logs, run, "llama")
           if started + origin <= r["startNs"] < r["endNs"] <= until + origin]
    result["mainWitnesses"] = peak(raw)
    if runtime:
        result["jointProgress"] = progress
        after = _cumulative(runtime, args.model, settings)
        if _main_worker(runtime, args.model) != worker or probe._instance(db, gateway) != (run, settings):
            raise ValueError("驻留模型进程在测量窗口中已更换")
        result["counters"] = dict(before=before, after=after, deltas=_deltas(before, after))
        embedding = [r for r in native_intervals(logs, run, "embedding")
                     if started + origin <= r["startNs"] <= r["endNs"] <= until + origin]
        result.update(mainWorker=worker, embeddingGeneration=_embedding_generation(settings),
                      embeddingWitnesses=peak(embedding),
                      jointWitness=probe.joint_overlap(raw, embedding, settings,
                                                       main_pid=runtime["processes"]["llama"]["pid"],
                                                       main_worker=worker))
        if result["complete"] and not (args.baseline or args.reference):
            commits = _commits(logs, run, settings.pid, started, until, head, verified[5])
            result["committed"] = commits["committed"]
            result["sixInputBatch"] = commits["sixInputBatch"]
            _save(args.output, run, "commits", commits)
        _save(args.output, run, "native", dict(llama=raw, embedding=embedding,
                                                schedule=_timeline(logs, run, started, until)))
    expected_text = sum(bool(d["text"]) for d in result.get("scope", {}).values()) if assess else 48
    source_key = "knowledgeText" if runtime and not args.baseline else "text"
    if result["complete"] and (not raw or result["stages"].get("validity", {}).get("items", 0) < len(expected)
                               or not args.official and result["stages"].get(source_key, {}).get("items", 0) < expected_text
                               or args.images and result["stages"]["image"]["items"] < result["vectors"]["image"]):
        raise ValueError("缺少覆盖本轮独立输入的阶段计时或原生任务证据")
    return result


async def _query(session, index, head=None):
    # An unscoped, verified passage in the shipped AboutVASTARMOR collection.
    excerpt = ("瀚铠为广大的DIY爱好者而生，让最新的科技技术真正惠及广大DIY爱好者。"
               "瀚铠这样的产品理念，也得到众多行业巨擎的鼎立支持。"
               "瀚铠在上海，深圳等地建立强大的技术研发团队，投入大量研发。")
    title = ("关于瀚铠", "品牌愿景")[index % 2]
    result = await session.call_tool("get_about_vastarmor_info", {"query": title + " " + excerpt})
    data = result.structuredContent or {}
    if head and (data.get("materialsVersion"), data.get("materialsEpoch")) != (head.active, head.epoch):
        return False
    rows = data.get("results") or []
    return not result.isError and any("DIY" in row["content"] and row["relativePath"].startswith("AboutVASTARMOR/")
                                      for row in rows)


def _baseline_readback(logs, run, settings, start, end, offset, *, official):
    """A response and native embedding are observable on da2b3472. Its scoring is not."""
    if settings.parallel is not None:
        raise ValueError("原版基线不应出现新版运行描述")
    _check_clock(offset)
    activity = re.compile(r"materials-(?:index|embedding) \w+ monotonic_ns=(\d+)")
    trace = False
    for file in (logs / run).glob("supervisor.log*"):
        with file.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if f"runId={run} " in line and (m := activity.search(line)):
                    if start <= int(m[1]) <= end:
                        raise ValueError("旧版检索窗口与后台向量化重叠")
                    trace |= int(m[1]) < start
    rows = [r for r in native_intervals(logs, run, "embedding")
            if r["endNs"] >= start + offset - 1_000_000 and r["startNs"] <= end + offset]
    if (not trace or not 1 <= len(rows) <= (1 if official else 2) or len({r["port"] for r in rows}) != 1
            or any(r["pid"] != settings.pid or r["startNs"] < start + offset - 1_000_000
                   or r["endNs"] > end + offset for r in rows)):
        raise ValueError("旧版最终修订的回查无可核验的原生嵌入记录")
    return dict(firstNs=start, lastNs=end, offsetNs=offset, native=rows, scoring="unobserved", comparisonOnly=True)


async def _readback(gateway, args, head, logs, run, settings, deadline, ticket_query=None):
    from tests.vision_index_probe import SemanticFailure, _semantic_rows, metrics_probe_ns, semantic_hits

    async with customer_stack.connect(gateway, args.model) as client:
        offset = _clock_offset()
        start = time.monotonic_ns()
        if start >= deadline:
            raise TimeoutError("建立 MCP 会话后已过验收时限，停止回查")
        if args.official:
            match = await _query(client.session, 0, head)
        else:
            query = ticket_query[0] if ticket_query else _reading(0, args.images)
            pattern = re.escape(ticket_query[1]) + r"(?!\d)" if ticket_query else r"(?<![\d.])1200\s*RPM\b"
            if args.images:
                pattern = r"(?<![\d.])" + re.escape(ticket_query[1]) + r"\s*RPM\b"
            answer = await client.session.call_tool("get_knowledge_info", {"query": query})
            data = answer.structuredContent or {}
            match = (not answer.isError and (data.get("materialsVersion"), data.get("materialsEpoch"))
                     == (head.active, head.epoch)
                     and any(re.search(pattern, r["content"], re.IGNORECASE)
                             for r in data.get("results", ())))
        end = time.monotonic_ns()
    await asyncio.sleep(.1)
    if args.baseline:
        if not match:
            raise ValueError("未在最终发布修订上检索到样本")
        return _baseline_readback(logs, run, settings, start, end, offset, official=args.official)
    calls = semantic_hits(logs, run, settings.pid, start, end, 1, settings=settings, offset=offset,
                          reference=getattr(args, "reference", False),
                          source="official" if args.official else "knowledge")
    if not calls or any(call["started"] != settings.started for call in calls):
        raise ValueError("检索模型代次不一致")
    if not match:
        raise SemanticFailure("未在最终发布修订上检索到样本", _semantic_rows(logs, run, start, end))
    return dict(firstNs=start, lastNs=end, calls=calls, scoring="scored", hit=True,
                metricsProbeNs=metrics_probe_ns(calls))


def _foreground(logs, run, settings, start, end, calls, offset):
    """Record observable native work. Short requests may finish before the last batch is sent."""
    from tests import vision_index_probe as probe

    _check_clock(offset)
    if len({c["queryIndex"] for c in calls}) != 8 or any(
            c["pid"] != settings.pid or c["started"] != settings.started for c in calls):
        raise ValueError("八路语义检索未在同一模型代次完成")
    seen = False
    for path in (logs / run).glob("supervisor.log*"):
        with path.open("rb") as stream:
            for line in stream:
                for stamp, _, pid, *_ in probe._events(line):
                    if pid == settings.pid:
                        seen = True
                        if start <= stamp <= end:
                            raise ValueError("前台窗口内发现后台索引活动")
    if not seen:
        raise ValueError("没有本次进程的后台索引记录，无法确认纯前台窗口")
    rows = [row for row in native_intervals(logs, run, "embedding")
            if row["endNs"] >= start + offset - 1_000_000 and row["startNs"] <= end + offset]
    port = getattr(settings, "worker_port", None)
    if (len({row["port"] for row in rows}) > 1 or any(
            row["pid"] != settings.pid or port and row["port"] != port
            or not 0 <= row["slot"] < settings.parallel for row in rows)):
        raise ValueError("原生任务不属于本次受管嵌入模型")
    return rows


async def semantic_trials(gateway, model, db, *, mixed=False, timeout=90, foreground=2, exhausted=None, sample=None):
    """Prepare MCP connections before arming the native-slot measurement."""
    from contextlib import AsyncExitStack
    from tests import vision_index_probe as probe

    logs = db.parents[2] / "state/logs"
    run, settings = probe._instance(db, gateway)
    async with AsyncExitStack() as stack:
        n = foreground if mixed else 8
        clients = [await stack.enter_async_context(customer_stack.connect(gateway, model)) for _ in range(n)]
        if mixed:
            loop = asyncio.get_running_loop()
            stop = Event()

            def query(i):
                if stop.is_set():
                    raise CancelledError
                future = asyncio.run_coroutine_threadsafe(_query(clients[i].session, i), loop)
                if sample is not None and i == 0:
                    sample.set()
                deadline = time.monotonic() + 5
                try:
                    while not wait([future], timeout=.05).done:
                        if stop.is_set():
                            raise CancelledError
                        if time.monotonic() >= deadline:
                            raise TimeoutError("前台语义检索未在运行时限内完成")
                    return future.result()
                finally:
                    future.cancel()

            handler = probe.mixed_slots if n <= 2 else probe.release_slots
            try:
                return await asyncio.to_thread(handler, db, gateway, query, timeout=timeout, foreground=n,
                                               stop=stop, exhausted=exhausted)
            finally:
                # Cancelling the asyncio task alone leaves its synchronous worker
                # running until the original deadline, including during SIGINT shutdown.
                stop.set()
        if not settings.parallel or settings.parallel < n or probe._busy(settings, settings.parallel):
            raise ValueError("八路纯前台测试需要空闲的嵌入模型")
        offset = _clock_offset()
        start = time.monotonic_ns()
        if sample is not None:
            sample.set()
        replies = await asyncio.gather(*(_query(c.session, i) for i, c in enumerate(clients)))
        end = time.monotonic_ns()
        if probe._busy(settings, settings.parallel) or probe._instance(db, gateway) != (run, settings):
            raise ValueError("检索期间嵌入模型切换或存在未释放槽位")
        await asyncio.sleep(.1)
        calls = probe.semantic_hits(logs, run, settings.pid, start, end, n, source="official",
                                    settings=settings, offset=offset)
        if not all(replies):
            raise probe.SemanticFailure("并发检索未全部返回已核验的官网内容", probe._semantic_rows(logs, run, start, end))
        native = _foreground(logs, run, settings, start, end, calls, offset)
        return dict(run=run, hits=n, firstNs=start, lastNs=end, offsetNs=offset, calls=calls,
                    metricsProbeNs=probe.metrics_probe_ns(calls),
                    native=native, peak=len(peak(native)) if native else None)


def _save(output, run, name, payload):
    target = output / f"{run}-{name}.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(dict(run=run, measurement=payload), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print("Evidence", target, flush=True)


def _rebuild(client, gateway, db):
    window = installed.rebuild_target(client, gateway, db)
    window.remove()
    ready = installed._index_ready(client, gateway, db)
    window.verify(ready)
    return ready[1]


def _interactive(args, root, client, gateway, db, password, logs, run):
    """Only the holder of the private test directory can request a predefined test action."""
    login, action = root / "browser-login", root / "action"
    with open(login, "x", opener=lambda p, flags: os.open(p, flags, 0o600)) as file:
        file.write(password)
    print(f"ROOT={root} run={run} db={db} logs={logs}", flush=True)
    print("Remove browser-login to stop. action = low | upload | single | index | official | semantic | mixed | "
          "release3..8 | chat | main2 | main3 | main5 | main6 | main7 | main8 | main16 | report | "
          "latency1 | latency2 | latency3 | latency6 | latency8 | prefill | early", flush=True)
    deadline = time.monotonic() + args.timeout
    batch = 1
    try:
        while login.exists() and time.monotonic() < deadline:
            if not action.is_file() or action.is_symlink() or not 0 < action.stat().st_size <= 16:
                time.sleep(.2)
                continue
            label = action.read_text(encoding="ascii").strip()
            action.unlink()
            print("Start", label, flush=True)
            try:
                if label == "low":
                    _set_low(client)
                elif label in ("upload", "single"):
                    upload(client, gateway, db, batch, 48 if label == "upload" else 1)
                    batch += 1
                elif label == "index":
                    _rebuild(client, gateway, db)
                elif label == "official":
                    _request_official(client)
                elif label in ("main2", "main3", "main5", "main6", "main7", "main8", "main16",
                               "latency1", "latency2", "latency3", "latency6",
                               "latency8", "prefill", "early"):
                    from tests import materials_latency

                    _, runtime = materials_live._runtime(db, gateway)
                    if runtime["runId"] != run:
                        raise RuntimeError("主模型测试实例已变化")
                    if label.startswith("main"):
                        result = materials_latency.mixed_chat(client, gateway, runtime, logs, model=args.model,
                                                             foreground=int(label.removeprefix("main")), timeout=args.timeout)
                    else:
                        settings = installed.sync_settings(client)["settings"]
                        requested = {k: settings.get(v, "auto") for k, v in materials_stages.FIELDS.items()}
                        result = materials_latency._public(materials_latency.wave_preemption(
                            client, gateway, "", runtime, logs, width=6, purpose="understand",
                            foreground=int(label[-1]) if label.startswith("latency") else 8,
                            prefill=label == "prefill", early=label == "early", model=args.model, requested=requested,
                        ))
                    _save(args.output, run, f"{label}-{time.monotonic_ns()}", result)
                elif label in ("semantic", "mixed") or re.fullmatch("release[3-8]", label):
                    n = int(label[-1]) if label.startswith("release") else 2
                    result = asyncio.run(semantic_trials(gateway, args.model, db, mixed=label != "semantic",
                                                         foreground=n))
                    _save(args.output, run, f"{label}-{time.monotonic_ns()}", result)
                elif label == "chat":
                    result = chat_trials(gateway, args.model, logs, run, 8, rounds=1, items=8, tokens=128)
                    _save(args.output, run, f"{label}-{time.monotonic_ns()}", result)
                    if result["trials"][0]["peak"] != 8:
                        raise ValueError("纯前台聊天未出现八个原生忙槽的共同时间交集")
                elif label == "report":
                    _save(args.output, run, f"native-{time.monotonic_ns()}",
                          {role: native_intervals(logs, run, role) for role in ("llama", "embedding")})
                else:
                    raise ValueError("未知的测试操作")
            except (OSError, ValueError, RuntimeError, httpx.HTTPError, AssertionError, ExceptionGroup) as exc:
                _failure(args.output, run, exc)
                print("Failed", label, type(exc).__name__, str(exc)[:150], flush=True)
            else:
                print("Done", label, flush=True)
    finally:
        login.unlink(missing_ok=True)


def _report_tickets(documents):
    groups = defaultdict(list)
    for doc in documents:
        groups[doc["inputSha256"]].append(doc)
    for digest, rows in groups.items():
        print("Tickets", digest, "rounds", len(rows),
              "submitted median items/s", median(r["itemsPerSecond"] for r in rows),
              "eligible median items/s", median(r["eligiblePerSecond"] for r in rows))


def _failure(output, run, exc):
    payload = dict(error=type(exc).__name__, complete=False)
    # MCP session cleanup and task groups can wrap the original failure more than once.
    pending = [exc]
    while pending:
        error = pending.pop()
        if isinstance(error, BaseExceptionGroup):
            pending.extend(error.exceptions)
        if hasattr(error, "evidence"):
            payload.setdefault("semantic", []).append(error.evidence)
        if hasattr(error, "foreground_evidence"):
            payload.setdefault("foreground", []).append(error.foreground_evidence)
    _save(output, run, f"failure-{time.monotonic_ns()}", payload)


def _search_exhausted(client, expected):
    """Only the fixed 48-file run can establish that no more index work can arrive."""
    try:
        response = client.get(API + "/knowledge/status", timeout=.5)
        if response.status_code == 409:
            return False
        rows = response.raise_for_status().json()
        if (len(expected) != 48 or not _manual_ready(rows, expected, assess=True)
                or any(e["state"] != "ready" or e["pending"] for e in rows["entries"])
                or any(job["status"] != "completed" for job in rows["jobs"])):
            return False
        index = rows.get("knowledgeIndex") or {}
        if (index.get("revision") != rows["revision"] or index.get("reason") or not index.get("textTotal")
                or any(index.get(k + "Done") != index.get(k + "Total") for k in ("text", "image", "officialImage"))):
            return False
        info = client.get(API + "/status", timeout=.5).raise_for_status().json()
    except httpx.TimeoutException:
        return False
    progress = info.get("indexProgress") or {}
    return bool(info.get("revision") == rows["revision"] and info.get("hybridStatus") == "ready"
                and progress.get("total") and progress.get("done") == progress["total"]
                and (info.get("embeddingProgress") or {}).get("parallelActive") == 0)


def _mixed_search(args, client, gateway, db, logs, runtime, *, sample=None):
    from tests import vision_index_probe as probe

    run = runtime["runId"]
    identity = probe._instance(db, gateway)
    worker = _main_worker(runtime, args.model)
    offset = _clock_offset()
    started = time.monotonic_ns()
    expected = upload(client, gateway, db)
    report = asyncio.run(semantic_trials(gateway, args.model, db, mixed=True,
                                         timeout=args.timeout, foreground=args.mixed_search, sample=sample,
                                         exhausted=lambda: _search_exhausted(client, expected)))
    if (identity[0] != run or identity != probe._instance(db, gateway)
            or worker != _main_worker(runtime, args.model)):
        raise ValueError("混合检索窗口内模型代次发生变化")
    _check_clock(offset)
    # Only pair tasks launched before the first foreground query, including
    # those whose logged release occurs during the query.
    def original(role):
        return [r for r in native_intervals(logs, run, role)
                if started + offset <= r["startNs"] < report["firstNs"] + offset - 1_000_000]

    report["jointWitness"] = probe.joint_overlap(original("llama"), original("embedding"), identity[1],
                                                  main_pid=runtime["processes"]["llama"]["pid"],
                                                  main_worker=worker)
    return report


def _check_refill(report, foreground):
    if foreground not in (3, 5, 6, 7):
        return
    width = 8 - foreground
    recovery = report["recovery"]
    ended = recovery["endedNs"]
    cutoff = ended + recovery["idleSeconds"] * 10**9
    traces = report["foregroundRequests"]
    clear = ended
    if foreground == 6:
        pause = report["suspended"]
        queued = [t for t in traces if t.get("mainNativeQueue")]
        clear = max((t["endNs"] for t in queued), default=0)
        if (len(queued) != 4 or any(t.get("mainPinned") is not (i < 2) or t.get("mainNativeQueue") is not (i >= 2)
                                    for i, t in enumerate(traces))
                or clear != report.get("queueClearedNs") or not pause.get("observedNs", clear) < clear <= ended
                or pause.get("wave") != report.get("wave") or not report.get("wave")
                or recovery.get("wave", 0) <= pause["wave"]):
            raise ValueError("恢复派发缺少排队结束或新波次证据")
    if (len(report["busy"]) != 8 or len(traces) != foreground
            or recovery["budget"] != 6 or recovery["foreground"] or recovery["waiting"]
            or not recovery["beforeIdle"] or ended != max(t["endNs"] for t in traces)
            or not ended <= recovery["budgetObservedNs"] < cutoff
            or not recovery["budgetObservedNs"] <= recovery["observedNs"]
            or not clear < recovery["request"] <= recovery["dispatchedNs"] <= recovery["authorizedNs"]
            <= recovery["submittedNs"] <= recovery["outboundNs"] < cutoff
            or not recovery["outboundNs"] < recovery["acceptedNs"] <= recovery["observedNs"]):
        raise ValueError("未在完整空闲周期前恢复派发")
    if foreground == 6:
        pause = report["suspended"]
        if "completedNs" in recovery and (recovery["nativeTask"] < 0 or not recovery["outboundNs"]
                < recovery["signalNs"] <= recovery["acceptedNs"] <= recovery["completedNs"]
                <= recovery["deliveredNs"] <= recovery["observedNs"]):
            raise ValueError("已结束的恢复任务缺少原生确权或完整交付")
        if (report["queued"] != 4 or report["retained"] != 6 or report["completed"] != 6
                or pause["budget"] or pause["foreground"] != 6 or pause["nativeQueued"] != 4):
            raise ValueError("未确认前台排队时暂时停发")
    elif (report["backgroundLimit"] != width or report["queued"] != 0
          or any(row["completed"] != width or row["retained"] != width for row in (report, report["refill"]))):
        raise ValueError("未确认真实动态补位、完成交付及临时停发后的恢复")


def _trial(args, turn):
    from dataclasses import asdict
    from tests import materials_latency, vision_index_probe as probe

    resources = {}
    args.record_peaks = lambda peaks: resources.update(asdict(peaks))
    run = "startup"
    trial = None
    try:
        with installed.workspace(args.work_root, "knowledge-live-") as root:
            cli = _baseline_cli(root, reference=args.reference) if args.baseline or args.reference else args.cli
            snapshot = _official_snapshot(root) if args.official else None
            with installed.deployment(cli, root / "stack", args, snapshot) as (client, gateway, db, password):
                directory, runtime = materials_live._runtime(db, gateway)
                run, logs = runtime["runId"], db.parents[2] / "state/logs"
                matrix = getattr(args, "matrix", False)
                if args.reference or matrix:
                    import psutil

                    checkout = root / "baseline" if args.reference else installed.smoke.PROJECT
                    if Path(psutil.Process(runtime["supervisor"]["pid"]).cwd()) != checkout:
                        raise ValueError("运行中的监管进程不属于当前对照源码目录")
                presets = _preset_evidence(Path(runtime["configPath"]), args.model)
                if (args.cli or matrix) and presets["maxConcurrentModelRequests"] != 16:
                    raise ValueError("隔离网关未使用 16 路普通模型请求额度")
                if args.hold:
                    _save(args.output, run, "presets", presets)
                    _interactive(args, root, client, gateway, db, password, logs, run)
                else:
                    _, total = installed._index_ready(client, gateway, db)
                    identity = probe._instance(db, gateway)
                    if identity[0] != run:
                        raise ValueError("索引运行号发生变化")
                    index, = index_trials(logs, run, total, settings=identity[1], legacy=args.baseline)
                    if probe._instance(db, gateway) != identity:
                        raise ValueError("读取索引日志期间嵌入进程已更换")
                    presets["embedding"]["renderedSha256"] = sha256(
                        (directory / run / "materials-embedding.ini").read_bytes()).hexdigest()
                    trial = dict(run=run, round=turn, index=index, official=args.official, separate=args.separate,
                                 images=args.images, tickets=args.tickets, comparisonOnly=args.baseline, presets=presets,
                                 preloadSeconds=_PRELOAD_SECONDS if args.official else 0,
                                 source=REFERENCE if args.reference else _BASELINE if args.baseline else "candidate")
                    pressure = args.foreground or args.mixed_chat or args.mixed_search or args.semantic
                    if matrix or pressure:
                        workers = _cpu_evidence(logs, runtime, args.model, identity[1], presets,
                                                required=matrix or args.verify_cpu_partition)
                        trial["cpuWorkers"] = workers
                        _save(args.output, run, "cpu", dict(workers=workers, presets=presets))
                    if args.semantic:
                        # A ready cache is published before MCP refreshes its immutable snapshot.
                        time.sleep(_PRELOAD_SECONDS)
                    elif not args.index_only:
                        installed._wait_review_policy(client, latency_sample=args.foreground)
                        if not args.foreground:
                            _set_low(client)
                    if pressure:
                        monitor = (_verify_partition(args, trial, runtime, identity[1], db, gateway)
                                   if args.verify_cpu_partition else nullcontext())
                        with monitor as sample:
                            if args.foreground:
                                trial["overflow"] = materials_latency.foreground_overflow(
                                    gateway, runtime, logs, model=args.model, timeout=args.timeout)
                            elif args.semantic:
                                trial["semantic"] = asyncio.run(semantic_trials(gateway, args.model, db, sample=sample))
                            elif args.mixed_search:
                                trial["semantic"] = _mixed_search(args, client, gateway, db, logs, runtime, sample=sample)
                            else:
                                upload(client, gateway, db)
                                trial["mixed"] = materials_latency.mixed_chat(
                                    client, gateway, runtime, logs, model=args.model,
                                    foreground=args.mixed_chat, timeout=args.timeout)
                                if presets["main"]["parallel"] != 8 or trial["mixed"]["total"] != 8:
                                    raise ValueError("主模型混合测试需要八个实际槽位")
                                _check_refill(trial["mixed"], args.mixed_chat)
                    elif not args.index_only:
                        trial["documents"] = _documents(args, client, gateway, db, logs, run, runtime=runtime)
                        if trial["documents"]["embeddingGeneration"] != index["generation"]:
                            raise ValueError("初始索引与处理资料的嵌入进程代次不同")
                        if matrix and (trial["documents"]["mainWorker"] != workers["main"]
                                       or any(_worker_cpus(w) != presets[k]["allowedCpus"] for k, w in workers.items())):
                            raise ValueError("资料测量期间驻留进程或可用 CPU 发生变化")
                    _save(args.output, run, "trial", trial)
        _save(args.output, run, "resources", resources)
        if resources.get("worker_lost"):
            raise RuntimeError("主模型驻留进程在本轮运行期间退出")
        return trial
    except BaseException as exc:
        _failure(args.output, run, exc)
        raise


def _run(args):
    runs = []
    for turn in range(1 if args.hold else args.rounds):
        if trial := _trial(args, turn + 1):
            runs.append(trial)
    if runs:
        print("Index median items/s", median(r["index"]["itemsPerSecond"] for r in runs))
        if not (args.index_only or args.foreground or args.mixed_chat or args.semantic or args.mixed_search):
            if not all(r["documents"]["complete"] for r in runs):
                raise TimeoutError("资料端到端处理未完成，不能判定通过")
            if args.tickets:
                _report_tickets(r["documents"] for r in runs)
            else:
                print("Documents median items/s", median(r["documents"]["itemsPerSecond"] for r in runs))


def _parser(description=__doc__, *, matrix=False):
    parser = argparse.ArgumentParser(description=description)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cli", type=Path)
    if not matrix:
        source.add_argument("--baseline-da2b3472", action="store_true", dest="baseline",
                            help="仅用于从固定原版提交启动吞吐对照，不验收候选版本")
        source.add_argument("--baseline-f95b8ee", action="store_true", dest="reference",
                            help="从固定的同预设基线运行，核验原评分记录")
    for name in ("llama-install", "models-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    model_presets.arguments(parser)
    parser.set_defaults(model="Qwen3.8-27B", installed=False, live=True, materials_only=True, browser=False,
                        hybrid=True, full_update=False, latency=False, work_root=installed.smoke.PROJECT / "build")
    parser.add_argument("--timeout", type=int, default=3600, help="单轮录入或交互等待时限，单位秒")
    parser.set_defaults(rounds=3, hold=False, index_only=False, separate=False, images=False, baseline=False,
                        tickets=False, foreground=False, mixed_chat=None, semantic=False, mixed_search=None,
                        official=False)
    return parser


def main():
    parser = _parser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--hold", action="store_true")
    parser.add_argument("--verify-cpu-partition", action="store_true",
                        help="按物理核核对候选压力场景的主模型 50%%、嵌入模型 30%% 分区和剩余预留核")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--index-only", action="store_true")
    modes.add_argument("--official", action="store_true")
    modes.add_argument("--separate", action="store_true")
    modes.add_argument("--images", action="store_true")
    modes.add_argument("--tickets", action="store_true", help="复测原始 48 份单号，按实测公开范围补齐并核对向量")
    modes.add_argument("--foreground", action="store_true", help="纯前台 16 路聊天并核验满额时第 17 路被拒绝")
    modes.add_argument("--mixed-chat", type=int, choices=(2, 3, 5, 6, 7, 8, 16), help="后台与指定数量的前台聊天共享八槽")
    modes.add_argument("--semantic", action="store_true", help="纯前台 8 路 MCP 评分与命中")
    modes.add_argument("--mixed-search", type=int, choices=range(1, 9), help="6 路后台嵌入期间的并发 MCP 检索")
    args = parser.parse_args()
    pressure = args.foreground or args.mixed_chat or args.semantic or args.mixed_search
    if args.verify_cpu_partition and not pressure:
        parser.error("--verify-cpu-partition 需要 --foreground、--mixed-chat、--semantic 或 --mixed-search")
    if (pressure or args.hold) and not args.cli:
        parser.error("交互和前台压力验收仅适用于候选版本")
    if args.hold and (pressure or args.index_only or args.separate or args.images or args.tickets):
        parser.error("--hold 只能与 --official 或默认数据集搭配")
    if not __debug__ or sys.platform != "linux":
        parser.error("需要启用断言的 Linux 环境")
    if not 1 <= args.rounds <= 10 or not 1 <= args.timeout <= 86400:
        parser.error("测试轮次须为 1 到 10，超时须为 1 到 86400 秒")
    model_presets.preflight(parser, args)
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
            stack.callback(signal.signal, sig, signal.signal(sig, signal.default_int_handler))
        signal.alarm((args.timeout + 1200) * (1 if args.hold else args.rounds))
        stack.callback(signal.alarm, 0)
        _run(args)


if __name__ == "__main__":
    main()
