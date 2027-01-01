"""Slot and semantic evidence for one isolated embedding service."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import http.client
import json
from pathlib import Path
import re
from threading import Event, Thread
from time import monotonic_ns, sleep, time_ns

from vastarmorai_mcp_materials import embedding_client
from vastarmorai_mcp_materials.config import EmbeddingSettings, MaterialSettings, current_embedding
from vastarmorai_mcp_runtime.paths import ordinary_path
from vastarmorai_service_manager import processes, state
from vastarmorai_service_manager.analytics_sampler import loaded_workers
from vastarmorai_service_manager.materials_sync.slot_policy import background_limit

_EVENT = re.compile(rb"materials-embedding (\w+) monotonic_ns=(\d+) pid=(\d+) wave=(\d+) request=(\d+) count=(\d+)"
                    rb"(?: transport=(array|single))?")
_BATCH = re.compile(rb"materials-index (\w+) monotonic_ns=(\d+) pid=(\d+) batch=(\d+) kind=text count=(\d+)")
_KEY = re.compile(rb"materials-embedding-capacity pid=(\d+) binding=([0-9a-f]{64})\b")
_RELEASE = re.compile(rb"materials-index release kind=(\w+) pressure_ns=(\d+) release_ns=(\d+) "
                      rb"count=(\d+) limit=(\d+)(?: issued=(\d+) target=\d+)?")
_ERRORS = (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError, http.client.HTTPException)


def _events(source):
    """Images log one row per input even when sharing a socket. Text logs one event per array."""
    for event in _rows(source):
        yield event[:-1]


def _rows(source):
    for kind, stamp, pid, wave, lane, count, transport in _EVENT.findall(source):
        yield int(stamp), kind, int(pid), int(wave), int(lane), int(count), "image", transport == b"array"
    for kind, stamp, pid, wave, count in _BATCH.findall(source):
        if kind != b"dispatch":
            yield int(stamp), kind, int(pid), int(wave), 0, int(count), "text", True


def _instance(db: Path, gateway: str) -> tuple[str, EmbeddingSettings]:
    home = ordinary_path(db.parents[2])
    config = home / "config/vastarmorai.json"
    if (not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", gateway)
            or ordinary_path(db) != ordinary_path(state.data_dir(config, base=home / "data")) / "materials.sqlite3"):
        raise ValueError("资料库与本机隔离实例路径不一致")
    directory = state.state_dir(config, base=home / "state")
    current = state.read_state(directory)
    if (not current or ordinary_path(Path(current["configPath"])) != config
            or current["endpoints"]["gateway"] != gateway
            or not re.fullmatch(r"[a-f0-9]{32}", current["runId"]) or not processes.is_alive(current["supervisor"])):
        raise RuntimeError("本机实例已切换或退出")
    service = current["processes"].get("embedding")
    descriptor = directory / current["runId"] / "materials-embedding.json"
    settings = current_embedding(MaterialSettings(home, 3, 10, 6000, 24000, db, embedding_state=descriptor))
    if (not service or not settings or settings.pid != service["pid"] or settings.port != service["port"]
            or abs(settings.started - service["createTime"]) >= 0.001 or not processes.is_alive(service)):
        raise RuntimeError("本次运行没有可核验的嵌入服务")
    # f95b8ee did not publish a worker generation. Independently resolve it on
    # both sides of the measurement and cross-check any candidate descriptor.
    if getattr(settings, "parallel", None):
        listing = embedding_client.router_request(settings, "GET", "/models")
        workers = loaded_workers(service, settings.port, listing, private=True)
        if workers.keys() != {settings.model}:
            raise RuntimeError("未确认唯一受管嵌入模型")
        port, pid, started = workers[settings.model]
        resolved = replace(settings, worker_port=port, worker_pid=pid, worker_started=started)
        if settings.worker_pid and settings != resolved:
            raise RuntimeError("嵌入模型驻留进程已更换")
        settings = resolved
    return current["runId"], settings


@contextmanager
def observe(db, gateway):
    """Poll only while all lanes have sent their bodies in this isolated run."""
    if len(db.parents) < 5 or ordinary_path(db.parents[2]) != ordinary_path(db.parents[4]) / "stack/home":
        raise ValueError("嵌入观测仅适用于隔离测试实例")
    stop = Event()
    data = {"start": monotonic_ns(), "samples": []}

    def sample():
        while not stop.is_set():
            try:
                run, settings = _instance(db, gateway)
                break
            except _ERRORS:
                stop.wait(0.25)
        else:
            return
        data.update(run=run, settings=settings, pid=settings.pid, timeoutSeconds=settings.background_timeout_seconds)
        budget = settings.background_timeout_seconds * 1_000_000_000
        log = db.parents[2] / "state/logs" / run / "supervisor.log"
        signature = active = captured = None
        while not stop.wait(0.01):
            try:
                stat = log.stat()
                current = stat.st_ino, stat.st_mtime_ns, stat.st_size
                if signature != current:
                    with log.open("rb") as stream:
                        stream.seek(max(0, stat.st_size - 32768))
                        events = sorted(_events(stream.read(65536)))
                    signature = current
                    active = None
                    if events:
                        _, kind, pid, wave, _, count, channel = events[-1]
                        sent = {e[4] for e in events if e[1] == b"sent" and e[2:4] == (pid, wave)}
                        if (kind == b"sent" and pid == settings.pid and 2 <= count <= 65536
                                and len(sent) == (count if channel == "image" else 1)):
                            active = wave
                start = monotonic_ns()
                if active and active != captured and data["start"] <= active <= start < active + budget:
                    slots = embedding_client.request_slots(settings)
                    end = monotonic_ns()
                    if not all(type(s) is dict for s in slots):
                        continue
                    rows = [(s["id"], s["is_processing"], s.get("id_task")) for s in slots]
                    if sum(r[1] is True for r in rows) == count:
                        data["samples"].append((active, start, end, rows))
                        captured = active
            except _ERRORS:
                stop.wait(0.05)

    thread = Thread(target=sample, name="vision-index-probe", daemon=True)
    thread.start()
    try:
        yield data
    finally:
        stop.set()
        thread.join(2)
        try:
            if thread.is_alive() or _instance(db, gateway) != (data["run"], data["settings"]):
                data.clear()
        except _ERRORS:
            data.clear()
        data.pop("settings", None)


def _valid(row):
    fields = {"key", "channel", "width", "wave", "times", "sample", "busy", "total", "timeoutSeconds"}
    if type(row) is not dict or row.keys() != fields:
        return False
    n, wave, total, seconds = row["width"], row["wave"], row["total"], row["timeoutSeconds"]
    if (not all(type(x) is int for x in (n, wave, total, seconds)) or not 1 <= seconds <= 60
            or not (2 <= n < total <= 65536 and 0 < wave < 2**63)
            or n > background_limit(total, 0)
            or type(row["key"]) is not str or not re.fullmatch("[a-f0-9]{64}", row["key"])
            or row["channel"] not in ("text", "image")):
        return False
    for key, length in (("busy", n), ("times", n if row["channel"] == "image" else 1), ("sample", 2)):
        if type(row[key]) is not list or len(row[key]) != length:
            return False
    if not all(type(slot) is int and 0 <= slot < total for slot in row["busy"]) or len(set(row["busy"])) != n:
        return False
    start, end = row["sample"]
    return (type(start) is int and type(end) is int and all(
        type(t) is list and len(t) == 3 and all(type(v) is int for v in t)
        and wave < t[0] <= start < end <= t[1] <= t[2] <= wave + seconds * 1_000_000_000 for t in row["times"]))


def confirmed(rows):
    """Recheck the timings and unique slot numbers on import, without IDs or paths."""
    if (type(rows) is not list or not all(map(_valid, rows))
            or len({(r["key"], r["timeoutSeconds"], r["total"]) for r in rows}) > 1
            or len({(r["channel"], r["width"]) for r in rows}) != len(rows)
            or len({r["wave"] for r in rows}) != len(rows)):
        raise ValueError("嵌入校准波次、时序或槽位无效")
    limits = {}
    for channel in ("image", "text"):
        widths = {r["width"] for r in rows if r["channel"] == channel}
        top = 1
        while top + 1 in widths:
            top += 1
        if top > 1:
            limits[channel] = top
    return dict(key=rows[0]["key"], limits=limits) if limits else {}


def evidence(data, root):
    """Match one complete HTTP wave to an independent, simultaneous slot snapshot."""
    folder = root / "stack/home/state/logs" / data["run"]
    waves, blocked, accepted, keys = {}, set(), {}, set()
    try:
        for path in folder.glob("supervisor.log*"):
            source = path.read_bytes()
            keys.update(binding.decode() for pid, binding in _KEY.findall(source) if int(pid) == data["pid"])
            for stamp, kind, pid, wave, lane, n, channel in _events(source):
                if wave < data["start"] or n < 2 or n > 65536:
                    continue
                if pid != data["pid"]:
                    return []
                if kind not in (b"sent", b"headers", b"complete"):
                    blocked.add((channel, n))
                waves.setdefault(wave, []).append((stamp, kind, lane, n, channel))
    except _ERRORS:
        return []
    if len(keys) != 1:
        return []
    binding, = keys
    for wave, start, end, rows in data["samples"]:
        n = sum(s[1] is True for s in rows)
        events = waves.get(wave, [])
        if not events:
            continue
        channel = events[0][4]
        count = n if channel == "image" else 1
        if ((channel, n) in blocked or (channel, n) in accepted or n < 2 or len(events) != count * 3
                or any(e[3:] != (n, channel) for e in events)
                or not all(type(s[0]) is int and type(s[1]) is bool for s in rows)
                or sorted(s[0] for s in rows) != list(range(len(rows)))):
            continue
        tasks = [s[2] for s in rows if s[1]]
        if not all(type(t) is int and t >= 0 for t in tasks) or len(set(tasks)) != n:
            continue
        lanes = [sorted((t, k) for t, k, j, *_ in events if j == i) for i in range(count)]
        if not all([kind for _, kind in lane] == [b"sent", b"headers", b"complete"] for lane in lanes):
            continue
        row = dict(key=binding, channel=channel, width=n, wave=wave, timeoutSeconds=data["timeoutSeconds"],
                   times=[[t for t, _ in lane] for lane in lanes],
                   sample=[start, end], total=len(rows), busy=[s[0] for s in rows if s[1]])
        if _valid(row):
            accepted[channel, n] = row
    return list(accepted.values())


class SemanticFailure(ValueError):
    """Keep timeouts, fallback counts and failed query evidence for the test report."""

    def __init__(self, reason, rows):
        super().__init__(reason)
        self.evidence = dict(rows=rows, fallbacks=sum(r["event"] == "mcp_semantic" and r.get("status") != "scored"
                                                     for r in rows))


def _semantic_rows(logs, run, started_ns, finished_ns):
    rows = []
    for log in (logs / run).glob("*.log*"):
        if log.name.startswith(("supervisor.", "gateway.", "llama.", "embedding.")):
            continue
        with log.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if "mcp_semantic" not in line:
                    continue
                start = line.find('{"event"')
                if start < 0:
                    continue
                row, _ = json.JSONDecoder().raw_decode(line[start:])
                if (row["event"] in ("mcp_semantic", "mcp_semantic_discarded")
                        and started_ns <= row["startedNs"] <= finished_ns):
                    rows.append(row)
    return sorted(rows, key=lambda r: r["startedNs"])


def _check_batches(calls, reference):
    batches = defaultdict(list)
    seen = set()
    for c in calls:
        # f95b8ee records shared transport timestamps and row numbers, without an explicit batch ID.
        peer = () if reference else (c["mcpPid"], c["mcpStarted"])
        key = (c["sentNs"], c["headersNs"]) if reference else (*peer, c["batchId"])
        ticket = (*peer, c["demandSequence"])
        if (type(c["batchRow"]) is not int or type(c["batchSize"]) is not int
                or type(c["demandSequence"]) is not int or c["demandSequence"] <= 0
                or not reference and ticket in seen):
            raise ValueError("检索需求重复或缺少合批行号")
        seen.add(ticket)
        batches[key].append(c)
    for rows in batches.values():
        rows.sort(key=lambda c: c["batchRow"])
        if any(r["batchRow"] != i or r["batchSize"] != len(rows)
               or (r["sentNs"], r["headersNs"]) != (rows[0]["sentNs"], rows[0]["headersNs"])
               for i, r in enumerate(rows)):
            raise ValueError("检索合批行号或物理时序不一致")
        if not reference:
            deadline = min(r["deadlineNs"] for r in rows)
            if (rows[0]["batchId"] != rows[0]["demandSequence"]
                    or any(r["physicalDeadlineNs"] != deadline or r["headersNs"] >= deadline for r in rows)):
                raise ValueError("物理请求未采用合批中最早的查询截止时间")
    return list(batches.values())


def _probe_evidence(first, budget, settings):
    """A positive observation is valid only before both the probe and original deadlines."""
    status = first["probeStatus"]
    start, original = first["budgetStartNs"], first["originalDeadlineNs"]
    before, after = first["probeStartNs"], first["probeEndNs"]
    processing, deferred = first["processing"], first["deferred"]
    if (status not in ("busy", "idle", "unknown") or status != first["probeResult"]
            or type(original) is not int or not start <= first["enteredNs"] < original <= start + budget
            or type(first["probeNs"]) is not int or first["probeNs"] < 0):
        raise ValueError("检索探测状态或预算起点无效")
    if before is None and after is None:
        if status != "unknown" or first["probeNs"]:
            raise ValueError("未探测时不得声称模型忙碌")
    elif (not first["enteredNs"] <= before <= after <= first["sentNs"]
          or first["probeNs"] != after - before):
        raise ValueError("探测开销与物理调用时序不符")
    if status == "unknown":
        if (processing, deferred) != (None, None):
            raise ValueError("未确认模型负载时不得记录有效计数")
    elif (not all(type(n) is int and n >= 0 for n in (processing, deferred))
          or processing > settings.parallel or bool(processing + deferred) != (status == "busy")
          or after >= original or first["probeNs"] >= 50_000_000):
        raise ValueError("探测超出时限或原生负载与结论不符")
    # When the outer deadline already shortened the original window, it cannot be extended.
    latest = start + 2_000_000_000 if status == "busy" and original == start + budget else original
    if first["deadlineNs"] > latest:
        raise ValueError("检索超过允许的总预算")


def _inputs(calls):
    for call in calls:
        yield from call.get("discardedCalls", ())
        yield call


def metrics_probe_ns(calls):
    return sum(c.get("probeNs", 0) for c in _inputs(calls))


def _semantic_calls(rows, pid, finished_ns, count, source, reference, settings):
    budget = 250_000_000 if source == "official" else 450_000_000
    tool = "get_about_vastarmor_info" if source == "official" else "get_knowledge_info"
    final = [row for row in rows if row["event"] == "mcp_semantic"]
    if not count or len(final) != count or len({r["startedNs"] for r in final}) != count:
        raise ValueError(f"本次语义检索应有 {count} 条独立记录，收到 {len(final)} 条")
    discarded = {}
    for row in rows:
        if row["event"] == "mcp_semantic_discarded":
            if reference or row["startedNs"] in discarded or not row["calls"] or row["endedNs"] > finished_ns:
                raise ValueError("出现无法归属的旧修订查询")
            discarded[row["startedNs"]] = row
    calls = []
    queries = set()
    scores = ("scored", "matches", "returnedMatches", "resultCount")
    identity_fields = ("mcpPid", "mcpStarted", "activitySequence")
    shared = ("budgetStartNs", "deadlineNs", "originalDeadlineNs", "probeResult", "probeStartNs",
              "probeEndNs", "processing", "deferred")
    for query, row in enumerate(final):
        if (row["tool"] != tool or row["status"] != "scored" or not row["calls"] or row["endedNs"] > finished_ns
                or any(type(row.get(k)) is not int or row[k] <= 0 for k in scores)
                or row["returnedMatches"] > row["resultCount"]):
            raise ValueError("检索未取得真实向量评分及命中")
        old = discarded.pop(row["startedNs"], None)
        previous = old["calls"] if old else []
        group = previous + row["calls"]
        first = group[0]
        details = {}
        if reference:
            if "mcpPid" in row or "mcpStarted" in row or any("batchId" in c for c in group):
                raise ValueError("基线出现候选版本的检索记录")
        else:
            identity = tuple(row[k] for k in identity_fields)
            if (identity in queries or type(identity[0]) is not int or identity[0] <= 0
                    or not identity[1] > 0 or type(identity[2]) is not int or identity[2] <= 0
                    or old and any(old[k] != row[k] for k in (*identity_fields, "tool"))):
                raise ValueError("逻辑查询编号重复或 MCP 进程身份无效")
            queries.add(identity)
            details.update(zip(identity_fields, identity))
            if first["budgetStartNs"] < row["startedNs"]:
                raise ValueError("语义预算早于逻辑查询")
            _probe_evidence(first, budget, settings)
        rejected = []
        for i, call in enumerate(group):
            if reference:
                if call["deadlineNs"] > call["enteredNs"] + budget:
                    raise ValueError("基线语义查询超过原时限")
            elif (any(call[k] != first[k] for k in shared)
                    or i and (call["probeStatus"] != "shared" or call["probeNs"] != 0)
                    or not settings.worker_pid or (call["workerPid"], call["workerPort"], call["workerStarted"])
                    != (settings.worker_pid, settings.worker_port, settings.worker_started)):
                raise ValueError("检索未共享预算或驻留进程身份变化")
            # A discarded attempt may have completed inference before its revision was withdrawn.
            # Its HTTP input still participates in batch checks, never in the final hit count.
            at = call.get("scoredNs", call["endedNs"]) if i < len(previous) else call["scoredNs"]
            if (call["status"] != "ok" or call["pid"] != pid or type(call.get("deadlineNs")) is not int
                    or settings.pid != pid or settings.started != call["started"]
                    or at >= call["deadlineNs"] or i and group[i-1]["endedNs"] > call["enteredNs"] or not (
                    row["startedNs"] <= call["enteredNs"] <= call["sentNs"] < call["headersNs"]
                    <= call["endedNs"] <= at <= row["endedNs"])):
                raise ValueError("检索使用了不同的嵌入进程或请求时序无效")
            entry = dict(call, queryIndex=query, **details)
            if reference:
                entry.update(workerPid=settings.worker_pid, workerStarted=settings.worker_started,
                             workerPort=settings.worker_port)
            if i < len(previous):
                rejected.append(entry)
            else:
                if i == len(previous) and rejected:
                    entry["discardedCalls"] = rejected
                entry.update({k: row[k] for k in scores})
                calls.append(entry)
    if discarded:
        raise ValueError("旧修订物理调用缺少对应的最终查询")
    return calls, _check_batches(_inputs(calls), reference)


def _native_batches(batches, native, offset, settings):
    """Associate each physical request with distinct completed tasks, without requiring overlap."""
    if any(r["pid"] != settings.pid or r["port"] != settings.worker_port
           or r["startNs"] + 1_000_000 < round(settings.worker_started * 1e9)
           or not 0 <= r["slot"] < settings.parallel or r["task"] < 0 for r in native):
        raise ValueError("原生任务所属路由器或驻留进程不符")
    claims = Counter()
    for batch in batches:
        first = batch[0]
        until = min(c["endedNs"] for c in batch)
        candidates = [(r["slot"], r["task"]) for r in native
                      if first["sentNs"] + offset - 1_000_000 <= r["startNs"] <= first["headersNs"] + offset
                      and r["startNs"] <= r["endNs"] <= until + offset]
        claims.update(task for _, task in candidates)
        for call in batch:
            call["nativeCandidates"] = candidates
    for batch in batches:
        candidates = batch[0]["nativeCandidates"]
        ambiguous = len(candidates) > len(batch) or any(claims[t] > 1 for _, t in candidates)
        for call in batch:
            call.update(nativeEvidenceComplete=not ambiguous and len(candidates) == len(batch),
                        nativeEvidenceAmbiguous=ambiguous)


def semantic_hits(logs: Path, run: str, pid: int, started_ns: int, finished_ns: int, count: int,
                  *, source: str = "knowledge", reference=False, settings, offset=None) -> list[dict]:
    """Validate every logical answer and physical input, retaining all rows on failure."""
    if source not in ("knowledge", "official"):
        raise ValueError("未知的资料检索来源")
    rows = _semantic_rows(logs, run, started_ns, finished_ns)
    calls, native = [], []
    try:
        if not settings.worker_pid:
            raise ValueError("缺少受管嵌入进程身份")
        calls, batches = _semantic_calls(rows, pid, finished_ns, count, source, reference, settings)
        if offset is not None:
            from tests.slot_live import _check_clock, native_intervals

            _check_clock(offset)
            native = [r for r in native_intervals(logs, run, "embedding")
                      if r["endNs"] >= started_ns + offset - 1_000_000 and r["startNs"] <= finished_ns + offset]
        _native_batches(batches, native, offset, settings)
        if reference and not all(batch[0]["nativeEvidenceComplete"] for batch in batches):
            raise ValueError("基线回查的物理请求缺少可唯一归属的原生任务")
        return calls
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        failure = SemanticFailure(str(exc), rows)
        failure.evidence.update(calls=calls, native=native, reason=str(exc))
        raise failure from exc


def _busy(settings, total):
    slots = embedding_client.request_slots(settings)
    busy = [(s["id"], s.get("id_task")) for s in slots if s["is_processing"]]
    if (not all(type(s["is_processing"]) is bool and type(s["id"]) is int for s in slots)
            or sorted(s["id"] for s in slots) != list(range(total))
            or not all(type(task) is int and task >= 0 for _, task in busy)
            or len({task for _, task in busy}) != len(busy)):
        raise ValueError("嵌入槽位不完整或原生任务无法确认")
    return set(busy)


def _background(logs, run, pid, before, after, count):
    """A short wave may finish while the first /slots response is in transit."""
    waves = {}
    for log in (logs / run).glob("supervisor.log*"):
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 131072))
            for stamp, kind, owner, wave, lane, size, channel in _events(stream.read()):
                if owner == pid and stamp <= after:
                    waves.setdefault(wave, []).append((stamp, kind, lane, size, channel))
    candidates = []
    for wave, events in waves.items():
        channel = events[0][-1]
        expected = range(count if channel == "image" else 1)
        sent = [(t, lane, size, kind) for t, k, lane, size, kind in events if k == b"sent"]
        if sorted(e[1:] for e in sent) != [(i, count, channel) for i in expected]:
            continue
        terminal = min((t for t, k, *_ in events if k != b"sent"), default=after + 1)
        if terminal > max(before, *(e[0] for e in sent)):
            candidates.append(dict(channel=channel, wave=wave))
    return candidates[0] if len(candidates) == 1 else None


def _wait_wave(log, pid, count, armed, deadline, stop=None, exhausted=None):
    """Follow only new supervisor lines. Do not poll /slots through minutes of preparation."""
    inode, position, partial = None, 0, b""
    latest, sent = None, set()
    maximum, check_at, finished = 0, armed, False
    while monotonic_ns() < deadline:
        if stop is not None and stop.is_set():
            raise CancelledError
        try:
            stat = log.stat()
            if inode != stat.st_ino or stat.st_size < position:
                inode, position, partial = stat.st_ino, max(0, stat.st_size - 32768), b""
                latest, sent = None, set()
            if stat.st_size > position:
                with log.open("rb") as stream:
                    stream.seek(position)
                    raw = partial + stream.read(65536)
                    position = stream.tell()
                lines, _, partial = raw.rpartition(b"\n")
                partial = partial[-32768:]
                for stamp, event, owner, wave, lane, width, channel in sorted(_events(lines), key=lambda e: e[0]):
                    if owner != pid or wave < armed:
                        continue
                    if latest != (channel, wave) or event != b"sent":
                        sent.clear()
                        latest = channel, wave
                    if event == b"sent":
                        sent.add(lane)
                        maximum = max(maximum, len(sent) if channel == "image" else width)
                        if width == count and sent == set(range(count if channel == "image" else 1)):
                            return dict(channel=channel, wave=wave)
                if position < stat.st_size:
                    continue
        except FileNotFoundError:
            pass  # The supervisor may be rotating its log.
        if exhausted is not None and monotonic_ns() >= check_at:
            # Re-read the log after the status round trip. A final short batch
            # can be submitted and completed while the status requests are in flight.
            if finished:
                break
            finished = exhausted()
            check_at = monotonic_ns() + 1_000_000_000
        sleep(.005)
    error = TimeoutError(f"未观察到 {count} 路后台嵌入派发，最高 {maximum} 路，未发送检索请求")
    error.evidence = dict(reason="exhausted" if finished else "timeout", backgroundInputs=count,
                          maximumSent=maximum, attempts=0, hits=0)
    raise error


def _native_overlap(events, old, calls, pid, offset):
    """Match the original tasks and exact additions in the child's own microsecond clock."""
    rows = [r for r in events if r["pid"] == pid and (r["slot"], r["task"]) in old]
    if not calls or len(rows) != len(old):
        return None
    # Unix log prefixes have millisecond precision. They bound origin matching only.
    # The actual overlap below always uses native timestamps, without tolerance.
    if rows:
        until = min(r["end"] for r in rows)
        start = max(r["start"] for r in rows)
        new = [r for r in events if r["pid"] == pid and r["port"] == rows[0]["port"]
               and start < r["start"] < until and (r["slot"], r["task"]) not in old]
    else:
        start = min(c["sentNs"] for c in calls) + offset - 1_000_000
        until = max(c["headersNs"] for c in calls) + offset
        new = [r for r in events if r["pid"] == pid and start <= r["startNs"] <= until]
    if len(new) != len(calls) or len({r["port"] for r in rows + new}) != 1:
        return None
    pending = sorted(calls, key=lambda c: c["headersNs"])
    for row in sorted(new, key=lambda r: r["startNs"]):
        match = next((c for c in pending if
                      c["sentNs"] + offset - 1_000_000 <= row["startNs"] <= c["headersNs"] + offset), None)
        if not match:
            return None
        pending.remove(match)
    combined = rows + new
    if (len({r["task"] for r in combined}) != len(combined)
            or len({r["slot"] for r in combined}) != len(combined)
            or max(r["start"] for r in combined) >= min(r["end"] for r in combined)):
        return None
    return combined


def joint_overlap(main, embedding, settings, *, main_pid, main_worker):
    """Prove cross-process overlap without comparing two different logger clocks.

    The caller brackets the observation with worker identities and a wall clock
    drift check. A launch precedes receipt of its log line. A release follows
    process creation plus the worker's elapsed time since logger initialization.
    These bounds allow short embeddings strictly inside a long generation.
    """
    if not settings.worker_pid:
        return None
    second = settings.worker_port, settings.worker_pid, settings.worker_started
    if len({main_pid, settings.pid, main_worker[1], second[1]}) != 4 or main_worker[0] == second[0]:
        raise ValueError("主模型与嵌入模型进程归属重复")

    def intervals(rows, pid, worker):
        for row in rows:
            if row["pid"] != pid or row["port"] != worker[0] or row["start"] >= row["end"]:
                raise ValueError("原生任务所属路由器或驻留进程不符")
            latest_start = row["startNs"] + 1_000_000  # millisecond-precision log prefix
            earliest_end = int(worker[2] * 1_000_000_000) + row["end"] * 1000 - 1_000_000
            if earliest_end > row["endNs"] + 1_000_000:
                raise ValueError("进程起点与原生任务时钟不一致")
            yield row, latest_start, earliest_end

    first = list(intervals(main, main_pid, main_worker))
    witness = None
    for b, b_start, b_end in intervals(embedding, settings.pid, second):
        for a, a_start, a_end in first:
            overlap = min(b_end - a_start, a_end - b_start,
                          (a["end"] - a["start"]) * 1000, (b["end"] - b["start"]) * 1000)
            if overlap > 0 and (not witness or overlap > witness["minimumNs"]):
                witness = dict(main=a, embedding=b, minimumNs=overlap, mainWorker=main_worker,
                               embeddingWorker=second, latestStartNs=[a_start, b_start],
                               earliestEndNs=[a_end, b_end])
    return witness


def _elapsed(start, end):
    if end < start:
        raise ValueError("嵌入让槽时间早于触发时间")
    return (end - start) / 1e6


def _crossings(total, calls):
    """Only overlapping demand can lower the budget, even for a second query."""
    levels = {}
    for call in sorted(calls, key=lambda c: c["enteredNs"]):
        at = call["enteredNs"]
        demand = sum(c["enteredNs"] <= at < c["endedNs"] for c in calls)
        limit = background_limit(total, demand)
        if limit < background_limit(total, 0):
            levels.setdefault(limit, at)
    return levels


def _wave_times(source, proof):
    """Bracket each grant's release between response headers and its terminal trace."""
    width = len(proof["background"])
    lanes = [[] for _ in range(width if proof["channel"] == "image" else 1)]
    transports = set()
    for stamp, event, pid, wave, lane, count, channel, array in _rows(source):
        if (pid, wave) != (proof["pid"], proof["wave"]):
            continue
        if count != width or channel != proof["channel"] or lane >= len(lanes):
            return None
        transports.add(array)
        lanes[lane].append((stamp, event))
    times = []
    for lane in lanes:
        lane.sort()
        events = [event for _, event in lane]
        if events != [b"sent", b"headers", b"complete"]:
            return None
        if not proof["wave"] <= lane[0][0] <= proof["sampledNs"][1] < lane[1][0]:
            return None
        times.append((lane[1][0], lane[2][0]))
    if len(transports) != 1 or (True in transports and any(lane != lanes[0] for lane in lanes)):
        return None
    # One array response releases all its input grants together.
    return times * width if proof["channel"] == "text" else times


def _check_refills(source, total, pid, calls):
    """An observed excess cannot be erased by resampling a later wave."""
    until = max(c["endedNs"] for c in calls)
    limits = _crossings(total, calls)
    if not limits:
        return True

    # A text or image array has one send with weight=count. Independent images
    # can be deferred individually, so only their distinct sent lanes count.
    sent, headers = {}, {}
    clear = True
    for stamp, event, owner, wave, lane, count, channel, array in _rows(source):
        if owner != pid or wave > until:
            continue
        request = wave, channel, None if array else lane
        if event == b"headers":
            headers[request] = stamp
        elif event == b"sent" and stamp <= until:
            record = stamp, count if array else 1
            if sent.setdefault(request, record) != record:
                clear = False

    # A long semantic extension may outlive an earlier peak. Do not reuse
    # that stale peak to reject a new wave under lighter actual pressure.
    for limit, entered in limits.items():
        issued = {}
        for request, (stamp, weight) in sent.items():
            if stamp < entered:
                continue
            wave, channel, _ = request
            key = wave, channel
            issued[key] = issued.get(key, 0) + weight
            # Charge an earlier request across waves only while its own
            # sent-to-headers interval proves that it has not released yet.
            live = weight + sum(size for other, (start, size) in sent.items()
                                if other != request and start <= stamp < headers.get(other, 0))
            width = max(issued[key], live)
            if width > limit:
                # Admission precedes the sent trace. Only a new wave proves
                # that admission itself happened after the crossing.
                demand = sum(c["enteredNs"] < wave < c["endedNs"] for c in calls)
                if entered < wave <= stamp and width > background_limit(total, demand):
                    raise ValueError(f"嵌入越档后超额派发，{channel} 批次 {wave} 已发 {width} 路，上限 {limit}")
                clear = False
    return clear


def _http_tiers(source, total, proof):
    if not _check_refills(source, total, proof["pid"], proof["calls"]):
        return None
    times = _wave_times(source, proof)
    if not times:
        return None
    calls, channel = proof["calls"], proof["channel"].encode()
    headers = sorted(start for start, _ in times)
    completed = sorted(end for _, end in times)
    measurements = []
    previous = len(times)
    for limit, entered in _crossings(total, calls).items():
        if limit >= len(times):
            continue
        # One or more image requests may already have finished at each crossing.
        # The application relinquishes the grant just before writing its terminal trace.
        low = sum(start > entered for start in headers)
        high = sum(end > entered for end in completed)
        first, last = headers[-limit - 1], completed[-limit - 1]
        records = [(int(end), int(count)) for kind, at, end, count, left, issued in _RELEASE.findall(source)
                   if kind == channel and int(at) == entered and int(left) == limit
                   and (not issued or int(issued) == len(times)) and first <= int(end) <= last]
        if len(records) != 1:
            return None
        released, width = records[0]
        if not low <= width <= min(high, previous) or width <= limit:
            return None
        if measurements and released < measurements[-1]["releasedNs"]:
            return None
        previous = width
        measurements.append(dict(triggerNs=entered, releasedNs=released, remaining=limit, count=width,
                                 releaseMs=_elapsed(entered, released)))
    return measurements


def _native_releases(events, proof, tiers, offset):
    """Confirm the original tasks finished on the same llama-server instance."""
    old = set(proof["background"])
    rows = [r for r in events if r["pid"] == proof["pid"] and (r["slot"], r["task"]) in old]
    if (len(old) != len(rows) or {(r["slot"], r["task"]) for r in rows} != old
            or len({r["port"] for r in rows}) != 1
            or max(r["start"] for r in rows) >= min(r["end"] for r in rows)):
        return None
    # Rank by the engine's own microsecond timestamps. The supervisor truncates to
    # milliseconds. The lower bound proves crossing and the upper bound records elapsed time.
    rows.sort(key=lambda r: r["end"])
    for tier in tiers:
        end = rows[-tier["remaining"] - 1]
        lower = end["endNs"] - offset
        trigger = tier["triggerNs"]
        if lower <= trigger:
            return None
        at = lower + 1_000_000
        tier.update(httpReleasedNs=tier["releasedNs"], httpReleaseMs=tier["releaseMs"],
                    nativeEndUs=end["end"], releasedNs=at, releaseMs=_elapsed(trigger, at))
    return rows


def _recent_traces(logs, run):
    chunks = []
    for log in (logs / run).glob("supervisor.log*"):
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 131072))
            chunks.append(stream.read())
    return b"\n".join(chunks)


def _tier_releases(logs, run, total, proof, offset):
    from tests.slot_live import _check_clock, native_intervals

    tiers = _http_tiers(_recent_traces(logs, run), total, proof)
    if tiers:
        events = native_intervals(logs, run, "embedding")
        _check_clock(offset)
        if native := _native_releases(events, proof, tiers, offset):
            proof.update(native=native, offsetNs=offset)
            return tiers
    return None


def release_slots(db, gateway, query, *, timeout=90, background=6, foreground=3, stop=None, exhausted=None):
    """Record any observed withdrawals without imposing a release deadline."""
    return _query_slots(db, gateway, query, timeout, background, foreground,
                        release=True, stop=stop, exhausted=exhausted)


def mixed_slots(db: Path, gateway: str, query: Callable[[int], bool], *, timeout=90, background=6, foreground=2,
                stop=None, exhausted=None):
    return _query_slots(db, gateway, query, timeout, background, foreground,
                        release=False, stop=stop, exhausted=exhausted)


def _query_slots(db, gateway, query, timeout, background, foreground, *, release, stop, exhausted):
    """Submit one burst. Missing native intersections never cause a second attempt."""
    from tests.slot_live import native_intervals

    if len(db.parents) < 5 or ordinary_path(db.parents[2]) != ordinary_path(db.parents[4]) / "stack/home":
        raise ValueError("混合检索只允许使用当前隔离实例")
    run, settings = _instance(db, gateway)
    total = settings.parallel
    limit = background_limit(total, foreground) if total else -1
    if (not total or not 1 <= foreground <= min(total, 8) or not 1 <= background <= background_limit(total, 0)
            or (limit >= background if release else background > limit or background + foreground > total)):
        raise ValueError("后台与前台输入不符合本次分档")
    logs = db.parents[2] / "state/logs"
    armed = monotonic_ns()
    deadline = armed + timeout * 10**9
    origin = _wait_wave(logs / run / "supervisor.log", settings.pid, background, armed, deadline, stop, exhausted)
    if stop is not None and stop.is_set():
        raise CancelledError
    before = monotonic_ns()
    try:
        old = _busy(settings, total)
    except TimeoutError:
        old = set()
    sampled = monotonic_ns()
    probes, probe_ns = 1, sampled - before
    if len(old) != background:
        old = set()
    offset = time_ns() - sampled
    with ThreadPoolExecutor(foreground, thread_name_prefix="mixed-query") as pool:
        if stop is not None and stop.is_set():
            raise CancelledError
        started = monotonic_ns()
        pending = [pool.submit(query, i) for i in range(foreground)]
        snapshot = None
        while old and monotonic_ns() < deadline and not all(f.done() for f in pending):
            if stop is not None and stop.is_set():
                raise CancelledError
            left = monotonic_ns()
            try:
                active = _busy(settings, total)
            except TimeoutError:
                break
            finally:
                probes += 1
                probe_ns += monotonic_ns() - left
            if (release and len(old & active) <= limit
                    or not release and old <= active and len(active) == background + foreground):
                snapshot = left, monotonic_ns(), active
                break
            if not release and not old <= active:
                break
            sleep(.005)
        replies = [f.result() for f in pending]
        finished = monotonic_ns()
    if _instance(db, gateway) != (run, settings):
        raise ValueError("嵌入服务在混合采样期间发生了切换")
    sleep(.05)
    calls = semantic_hits(logs, run, settings.pid, started, finished, foreground, source="official",
                          settings=settings, offset=offset)
    if not all(replies):
        raise SemanticFailure("检索未返回预期的官网内容", _semantic_rows(logs, run, started, finished))
    source = _recent_traces(logs, run)
    inputs = list(_inputs(calls))
    clear = _check_refills(source, total, settings.pid, inputs)
    if old and origin != _background(logs, run, settings.pid, before, sampled, background):
        old = set()
    terminal = min((stamp for stamp, event, pid, wave, *_ in _events(source)
                    if pid == settings.pid and wave == origin["wave"] and event != b"sent"), default=None)
    proof = dict(run=run, pid=settings.pid, attempts=1, background=sorted(old), **origin,
                 firstNs=started, lastNs=finished, sampledNs=[before, sampled], calls=calls,
                 backgroundInputs=background, nativeBackgroundObserved=bool(old),
                 httpOverlapObserved=terminal is not None and terminal > min(c["enteredNs"] for c in inputs),
                 slotProbeCount=probes, slotProbeNs=probe_ns, hits=foreground,
                 metricsProbeNs=metrics_probe_ns(calls), refillsConfirmed=clear,
                 demandToScoreMs=[(c["scoredNs"] - c["enteredNs"]) / 1e6 for c in calls])
    if release:
        tiers = _tier_releases(logs, run, total, proof, offset) if old and len(inputs) == len(calls) else None
        if tiers:
            proof.update(**tiers[-1], tiers=tiers)
            if snapshot and snapshot[0] >= tiers[-1]["triggerNs"]:
                proof.update(sampleNs=list(snapshot[:2]), retained=sorted(old & snapshot[2]))
        proof["releaseObserved"] = bool(tiers)
    elif old and len(inputs) == foreground:
        if snapshot and all(c["sentNs"] <= snapshot[0] < snapshot[1] <= c["headersNs"] for c in calls):
            proof.update(sampleNs=list(snapshot[:2]), busy=sorted(snapshot[2]))
        elif abs(offset - (time_ns() - monotonic_ns())) < 1_000_000:
            events = [row for row in native_intervals(logs, run, "embedding") if row["port"] == settings.worker_port]
            if native := _native_overlap(events, old, calls, settings.pid, offset):
                proof.update(native=native, busy=sorted((r["slot"], r["task"]) for r in native))
    proof["fullIntersectionObserved"] = "busy" in proof
    return proof
