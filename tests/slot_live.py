"""Measure native slot occupancy in an isolated offline checkout.

Run python -B -m tests.slot_live --cli /absolute/path/to/vastarmorai-cli
--llama-install DIR --models-root DIR --output DIR. The default three independent
profiles each index the bundled official materials and ingest 48 private inputs.
A timed-out reading is recorded as incomplete and cannot pass as a completed batch.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
from statistics import median
import subprocess
import sys
import tarfile
from tempfile import TemporaryFile
import time

import httpx

from tests import customer_stack, knowledge_live, materials_installed as installed, materials_live, materials_stages
from tests import model_presets
from tests.materials_versions import API, status


_BASELINE = "da2b3472ae3adcd8426a2cab301def65635cadb9"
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
    result = {}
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


def _baseline_cli(root):
    """Only this fresh Git archive may opt into the pre-instrumentation observations."""
    from vastarmorai_service_manager import ui_assets

    project = installed.smoke.PROJECT
    checkout = root / "baseline"
    checkout.mkdir(mode=0o700)
    with TemporaryFile(dir=root) as stream:
        subprocess.run(["git", "--no-replace-objects", "archive", "--format=tar", _BASELINE],
                       cwd=project, stdout=stream, check=True)
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:") as archive:
            if archive.pax_headers.get("comment") != _BASELINE:
                raise ValueError("基线源码提交不匹配")
            archive.extractall(checkout, filter="data")
    materials = Path("src/vastarmorai-materials")
    if ui_assets.directory_digest(checkout / materials) != ui_assets.directory_digest(project / materials):
        raise ValueError("两版官网原始样本不一致")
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
    r"materials-index (dispatch|complete|interrupted) monotonic_ns=(\d+) pid=(\d+) batch=(\d+) kind=text count=(\d+)"
)


def index_trials(logs: Path, run: str, total: int) -> list[dict]:
    """Match each complete manifest to independent raw tasks, excluding model warmup."""
    if total < 48 or not re.fullmatch(r"[a-f0-9]{32}", run):
        raise ValueError("每轮索引需至少 48 个独立输入")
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
    done = 0
    sizes = []
    for row in sorted(events):
        at, event, pid, batch, count, wall = row
        if event == "dispatch":
            if active or at != batch or not count:
                raise ValueError("索引批次缺失终态或序号错误")
            begin = begin or row
            active = row
            continue
        if event != "complete" or active is None or active[2:5] != row[2:5] or begin[2] != pid:
            raise ValueError("索引请求中断或进程已更换")
        active = None
        sizes.append(count)
        done += count
        if done >= total:
            rows = [r for r in native if r["pid"] == pid and begin[-1] <= r["startNs"] <= wall
                    and r["endNs"] <= wall + 100_000_000]
            if len(rows) != done or done != total:
                raise ValueError("同一索引窗口的原生任务与已完成的输入数不相符")
            seconds = (at - begin[0]) / 10**9
            proof = peak(rows)
            reports.append(dict(round=len(reports) + 1, items=total, seconds=seconds, batchMax=max(sizes),
                                itemsPerSecond=total / seconds, peak=len(proof), witnesses=proof,
                                firstNs=begin[0], lastNs=at))
            begin = None
            sizes = []
            done = 0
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


def upload(client, gateway, db, batch=1, count=48, *, images=False, tickets=False):
    knowledge_live._isolated(client, gateway, db)
    revision = knowledge_live._status(client)["revision"]
    dataset = f"隔离样本{batch:03d}"
    files = _tickets(batch, count) if tickets else _files(batch, count, images=images)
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


def _manual_ready(rows, expected, *, tickets=False):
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
    if tickets:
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


def _vectors(client, db, head, settings, *, official, images, eligible=None):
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
            or not official and not counts["text"] or images and counts["image"] < 48):
        return None
    # snapshot revalidates the original links, serving projection and publication receipts.
    source = database.snapshot(db)
    if source.head != head or (eligible is None and len(source.official if official else source.knowledge) != 48):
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
    if not _covers_entries(plan, owners, snapshot.official):
        if eligible is not None:
            raise ValueError("单号向量归属不等于实际允许公开的原件集合")
        return None
    if plan.target.prompts and not _cache_ready(knowledge_vectors.cache_path(db), plan.target):
        return None
    if stamp != vector_store.stamp(cache):
        return None
    return dict(officialText=total, **counts), plan.target.digest, target.digest, stamp


_VISION = re.compile(r"materials-vision complete monotonic_ns=(\d+) purpose=(\w+) wave=\d+ request=(\d+) ")
_IMAGE = re.compile(r"materials-embedding complete monotonic_ns=(\d+) pid=(\d+) wave=(\d+) request=\d+ count=\d+")
_LEGACY_TEXT = re.compile(r"materials-index (dispatch|complete|interrupted) monotonic_ns=(\d+) kind=text count=(\d+)")


def _clock_offset():
    return time.time_ns() - time.monotonic_ns()


def _check_clock(offset):
    if abs(_clock_offset() - offset) >= 1_000_000:
        raise ValueError("系统时钟与单调时钟的偏移变化达到 1 毫秒，无法关联原生日志，请重测")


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


def _stable_vectors(client, db, head, settings, *, official, images, eligible=None):
    verified = _vectors(client, db, head, settings, official=official, images=images, eligible=eligible)
    if verified is None or not official:
        return verified
    # The website reader preloads independently every 500 ms. Check the same
    # manifest across two refresh intervals before the single scored query.
    # Include this wait in both versions' end-to-end time.
    time.sleep(_PRELOAD_SECONDS)
    if _vectors(client, db, head, settings, official=True, images=images, eligible=eligible) != verified:
        return None
    return verified


def _documents(args, client, gateway, db, logs, run):
    from tests import vision_index_probe as probe
    from vastarmorai_mcp_materials import database

    initial = database.head(db)
    instance, settings = probe._instance(db, gateway)
    if instance != run:
        raise ValueError("后台实例换代")
    expected = {}
    origin = _clock_offset()
    started = time.monotonic_ns()
    deadline = started + args.timeout * 10**9
    if args.official:
        _, docs = _official_ready(db)
        expected = docs.keys()
        if any(docs.values()):
            raise ValueError("官网种子非冷启动")
        _request_official(client)
    else:
        for i in range(1, 49 if args.separate else 2):
            expected.update(upload(client, gateway, db, i, 1 if args.separate else 48,
                                   images=args.images, tickets=args.tickets))
            if args.separate:
                while len(knowledge_live._status(client)["entries"]) != i:
                    if time.monotonic_ns() >= deadline:
                        raise TimeoutError("无法确认分批录入结果")
                    time.sleep(.25)
    result = dict(complete=False, processed=0, firstNs=started, submitted=len(expected))
    if not args.official:
        result["inputSha256"] = _input_digest(expected)
    published = None
    eligible = None
    ticket_query = None
    while time.monotonic_ns() < deadline:
        if status(client)["visionProgress"].get("unreleased"):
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
            ready = rows["revision"] == head.revision and _manual_ready(rows, expected, tickets=args.tickets)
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
                    else:
                        _check_published_samples(source)
                    result.update(verifiedFiles=len(rows["entries"]),
                                  verifiedBatches=len({e["dataset"] for e in rows["entries"]}),
                                  completedJobs=sum(j["action"] in ("import", "enrich") for j in rows["jobs"]))
            options = dict(official=args.official, images=args.images, eligible=eligible)
            verified = _stable_vectors(client, db, head, settings, **options)
            if verified is not None:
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
    if result["complete"] and (not raw or result["stages"].get("validity", {}).get("items", 0) < len(expected)
                               or not args.official and result["stages"]["text"]["items"] < 48
                               or args.images and result["stages"]["image"]["items"] < 48):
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
    from tests.vision_index_probe import semantic_hits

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
            answer = await client.session.call_tool("get_knowledge_info", {"query": query})
            data = answer.structuredContent or {}
            match = (not answer.isError and (data.get("materialsVersion"), data.get("materialsEpoch"))
                     == (head.active, head.epoch)
                     and any(re.search(pattern, r["content"], re.IGNORECASE)
                             for r in data.get("results", ())))
        end = time.monotonic_ns()
    if not match:
        raise ValueError("未在最终发布修订上检索到样本")
    await asyncio.sleep(.1)
    if args.baseline:
        return _baseline_readback(logs, run, settings, start, end, offset, official=args.official)
    calls = semantic_hits(logs, run, settings.pid, start, end, 1,
                          source="official" if args.official else "knowledge")
    if not calls or any(call["started"] != settings.started for call in calls):
        raise ValueError("检索模型代次不一致")
    return dict(firstNs=start, lastNs=end, calls=calls, scoring="scored")


def _foreground(logs, run, settings, start, end, calls, offset):
    """Require a one-to-one mapping of eight calls to one simultaneous, foreground-only native wave."""
    from tests import vision_index_probe as probe

    _check_clock(offset)
    if (len(calls) != 8 or any(c["pid"] != settings.pid or c["started"] != settings.started for c in calls)
            or max(c["sentNs"] for c in calls) >= min(c["headersNs"] for c in calls)):
        raise ValueError("没有同时在途的八路语义检索")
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
    if (len(rows) != 8 or any(row["endNs"] > end + offset for row in rows)
            or len({row["port"] for row in rows}) != 1
            or any(not 0 <= row["slot"] < settings.parallel for row in rows)
            or not probe._native_overlap(rows, set(), calls, settings.pid, offset)):
        raise ValueError("未观察到同一模型八个原生任务在检索期间同时执行")
    return rows


async def semantic_trials(gateway, model, db, *, mixed=False, timeout=90, foreground=2):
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

            def query(i):
                return asyncio.run_coroutine_threadsafe(_query(clients[i].session, i), loop).result(5)

            handler = probe.mixed_slots if n == 2 else probe.release_slots
            return await asyncio.to_thread(handler, db, gateway, query, timeout=timeout, foreground=n)
        if not settings.parallel or settings.parallel < n or probe._busy(settings, settings.parallel):
            raise ValueError("八路纯前台测试需要空闲的嵌入模型")
        offset = _clock_offset()
        start = time.monotonic_ns()
        replies = await asyncio.gather(*(_query(c.session, i) for i, c in enumerate(clients)))
        end = time.monotonic_ns()
        if probe._busy(settings, settings.parallel) or probe._instance(db, gateway) != (run, settings):
            raise ValueError("检索期间嵌入模型切换或存在未释放槽位")
        if not all(replies):
            raise ValueError("并发检索未全部返回已核验的官网内容")
        await asyncio.sleep(.1)
        calls = probe.semantic_hits(logs, run, settings.pid, start, end, n, source="official")
        native = _foreground(logs, run, settings, start, end, calls, offset)
        return dict(run=run, hits=n, firstNs=start, lastNs=end, offsetNs=offset, calls=calls, native=native)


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
          "release3 | release6 | chat | main2 | main3 | main6 | report | "
          "latency1 | latency2 | latency3 | latency6 | prefill | early", flush=True)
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
                elif label in ("main2", "main3", "main6", "latency1", "latency2", "latency3", "latency6",
                               "prefill", "early"):
                    from tests import materials_latency

                    _, runtime = materials_live._runtime(db, gateway)
                    if runtime["runId"] != run:
                        raise RuntimeError("主模型测试实例已变化")
                    if label.startswith("main"):
                        result = materials_latency.mixed_chat(client, gateway, runtime, logs, model=args.model,
                                                             foreground=int(label[-1]))
                    else:
                        settings = installed.sync_settings(client)["settings"]
                        requested = {k: settings.get(v, "auto") for k, v in materials_stages.FIELDS.items()}
                        result = materials_latency._public(materials_latency.wave_preemption(
                            client, gateway, "", runtime, logs, width=6, purpose="understand",
                            foreground=int(label[-1]) if label.startswith("latency") else 6,
                            prefill=label == "prefill", early=label == "early", model=args.model, requested=requested,
                        ))
                    _save(args.output, run, f"{label}-{time.monotonic_ns()}", result)
                elif label in ("semantic", "mixed", "release3", "release6"):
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


def _run(args):
    from dataclasses import asdict

    runs = []
    for turn in range(1 if args.hold else args.rounds):
        resources = {}
        args.record_peaks = lambda peaks: resources.update(asdict(peaks))
        with installed.workspace(args.work_root, "knowledge-live-") as root:
            cli = _baseline_cli(root) if args.baseline else args.cli
            snapshot = _official_snapshot(root) if args.official else None
            with installed.deployment(cli, root / "stack", args, snapshot) as (client, gateway, db, password):
                _, runtime = materials_live._runtime(db, gateway)
                run, logs = runtime["runId"], db.parents[2] / "state/logs"
                presets = _preset_evidence(Path(runtime["configPath"]), args.model)
                if args.hold:
                    _save(args.output, run, "presets", presets)
                    _interactive(args, root, client, gateway, db, password, logs, run)
                else:
                    _, total = installed._index_ready(client, gateway, db)
                    index, = index_trials(logs, run, total)
                    trial = dict(run=run, round=turn + 1, index=index, official=args.official, separate=args.separate,
                                 images=args.images, tickets=args.tickets, comparisonOnly=args.baseline, presets=presets,
                                 preloadSeconds=_PRELOAD_SECONDS if args.official else 0,
                                 source=_BASELINE if args.baseline else "candidate")
                    if not args.index_only:
                        installed._wait_review_policy(client)
                        _set_low(client)
                        trial["documents"] = _documents(args, client, gateway, db, logs, run)
                    runs.append(trial)
                    _save(args.output, run, "trial", trial)
        _save(args.output, run, "resources", resources)
    if runs:
        print("Index median items/s", median(r["index"]["itemsPerSecond"] for r in runs))
        if not args.index_only:
            if not all(r["documents"]["complete"] for r in runs):
                raise TimeoutError("资料端到端处理未完成，不能判定通过")
            if args.tickets:
                _report_tickets(r["documents"] for r in runs)
            else:
                print("Documents median items/s", median(r["documents"]["itemsPerSecond"] for r in runs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cli", type=Path)
    source.add_argument("--baseline-da2b3472", action="store_true", dest="baseline",
                        help="仅用于从固定原版提交启动吞吐对照，不验收候选版本")
    for name in ("llama-install", "models-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    model_presets.arguments(parser)
    parser.set_defaults(model="Qwen3.8-27B", installed=False, live=True, materials_only=True, browser=False,
                        hybrid=True, full_update=False, latency=False, work_root=installed.smoke.PROJECT / "build")
    parser.add_argument("--timeout", type=int, default=3600, help="单轮录入或交互等待时限，单位秒")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--hold", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--index-only", action="store_true")
    modes.add_argument("--official", action="store_true")
    modes.add_argument("--separate", action="store_true")
    modes.add_argument("--images", action="store_true")
    modes.add_argument("--tickets", action="store_true", help="复测原始 48 份单号，按实测公开范围补齐并核对向量")
    args = parser.parse_args()
    if args.hold and (args.baseline or args.index_only or args.separate or args.images or args.tickets):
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
