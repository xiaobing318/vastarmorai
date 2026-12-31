"""Slot and semantic evidence for one isolated embedding service."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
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
from vastarmorai_service_manager.materials_sync.slot_policy import EMBEDDING_RELEASE_NS, background_limit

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


def semantic_hits(logs: Path, run: str, pid: int, started_ns: int, finished_ns: int, count: int,
                  *, source: str = "knowledge") -> list[dict]:
    """Require real semantic scoring for every query in an otherwise isolated test window."""
    if source not in ("knowledge", "official"):
        raise ValueError("未知的资料检索来源")
    budget = 250_000_000 if source == "official" else 450_000_000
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
                if row["event"] == "mcp_semantic" and started_ns <= row["startedNs"] <= finished_ns:
                    rows.append(row)
    if not count or len(rows) != count or len({r["startedNs"] for r in rows}) != count:
        raise ValueError(f"本次语义检索应有 {count} 条独立记录，收到 {len(rows)} 条")
    calls = []
    for row in rows:
        if (row["status"] != "scored" or not row["calls"] or row["endedNs"] > finished_ns
                or any(type(row.get(k)) is not int or row[k] <= 0
                       for k in ("scored", "matches", "returnedMatches", "resultCount"))):
            raise ValueError("检索未取得真实向量评分及命中")
        for call in row["calls"]:
            if (call["status"] != "ok" or call["pid"] != pid or type(call.get("deadlineNs")) is not int
                    or not call["scoredNs"] < call["deadlineNs"] <= call["enteredNs"] + budget or not (
                    row["startedNs"] <= call["enteredNs"] <= call["sentNs"] < call["headersNs"]
                    <= call["endedNs"] <= call["scoredNs"] <= row["endedNs"])):
                raise ValueError("检索使用了不同的嵌入进程或请求时序无效")
            calls.append(call)
    return calls


def _busy(settings, total):
    slots = embedding_client.request_slots(settings)
    busy = [(s["id"], s.get("id_task")) for s in slots if s["is_processing"]]
    if (not all(type(s["is_processing"]) is bool and type(s["id"]) is int for s in slots)
            or sorted(s["id"] for s in slots) != list(range(total))
            or not all(type(task) is int and task >= 0 for _, task in busy)
            or len({task for _, task in busy}) != len(busy)):
        raise ValueError("嵌入槽位不完整或原生任务无法确认")
    return set(busy)


def _background(logs, run, pid, at, count):
    """The first native sample must fall inside one identifiable background wave."""
    waves = {}
    for log in (logs / run).glob("supervisor.log*"):
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 131072))
            for stamp, kind, owner, wave, lane, size, channel in _events(stream.read()):
                if owner == pid and stamp <= at:
                    waves.setdefault(wave, []).append((kind, lane, size, channel))
    if not waves:
        return None
    wave = max(waves)
    events = waves[wave]
    channel = events[0][-1]
    expected = range(count if channel == "image" else 1)
    if sorted(events) != [(b"sent", i, count, channel) for i in expected]:
        return None
    return dict(channel=channel, wave=wave)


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


def _elapsed(start, end):
    if not 0 <= end - start <= EMBEDDING_RELEASE_NS:
        raise ValueError(f"嵌入让槽超过时限，触发至释放 {(end - start) / 1e6:.3f} ms")
    return (end - start) / 1e6


def _trigger(total, limit, calls):
    # The first entry to cross this tier starts its clock, even if the burst
    # contains more requests than needed to trigger the transition.
    first = next(f for f in range(1, len(calls) + 1) if background_limit(total, f) == limit)
    return sorted(c["enteredNs"] for c in calls)[first - 1]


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
    limits = {}
    for call in calls:
        at = call["enteredNs"]
        demand = sum(c["enteredNs"] <= at < c["endedNs"] for c in calls)
        limit = background_limit(total, demand)
        if limit < background_limit(total, 0):
            limits[limit] = min(at, limits.get(limit, at))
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

    # All scored calls in this short burst share one interval. A full pause
    # cannot restart before they leave, and partial recovery needs three ticks.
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
                if entered < wave <= stamp:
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
    for limit in dict.fromkeys(background_limit(total, f) for f in range(1, len(calls) + 1)):
        if limit >= len(times):
            continue
        entered = _trigger(total, limit, calls)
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
    # milliseconds. The lower bound must prove crossing and the upper bound must meet the deadline.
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

    deadline = monotonic_ns() + 1_000_000_000
    while monotonic_ns() < deadline:
        tiers = _http_tiers(_recent_traces(logs, run), total, proof)
        if tiers:
            events = native_intervals(logs, run, "embedding")
            _check_clock(offset)
            if native := _native_releases(events, proof, tiers, offset):
                proof.update(native=native, offsetNs=offset)
                return tiers
        sleep(.05)
    return None


def release_slots(db, gateway, query, *, timeout=90, background=6, foreground=3):
    """Prove the drop from six to three or zero, including already submitted short jobs."""
    return _query_slots(db, gateway, query, timeout, background, foreground, release=True)


def mixed_slots(db: Path, gateway: str, query: Callable[[int], bool], *, timeout=90, background=6, foreground=2):
    return _query_slots(db, gateway, query, timeout, background, foreground, release=False)


def _query_slots(db, gateway, query, timeout, background, foreground, *, release):
    """Launch real MCP calls only after seeing the original isolated background tasks."""
    from tests.slot_live import native_intervals

    if len(db.parents) < 5 or ordinary_path(db.parents[2]) != ordinary_path(db.parents[4]) / "stack/home":
        raise ValueError("混合检索只允许使用当前隔离实例")
    run, settings = _instance(db, gateway)
    total = settings.parallel
    limit = background_limit(total, foreground) if total else -1
    if (not total or not 1 <= foreground <= min(total, 8) or not 1 <= background <= background_limit(total, 0)
            or (limit >= background if release else background > limit or background + foreground != total)):
        raise ValueError("后台与前台输入不符合本次分档")
    logs = db.parents[2] / "state/logs"
    deadline = monotonic_ns() + timeout * 10**9
    attempts = missed = 0
    with ThreadPoolExecutor(foreground, thread_name_prefix="mixed-query") as pool:
        while monotonic_ns() < deadline:
            before = monotonic_ns()
            try:
                old = _busy(settings, total)
            except TimeoutError:
                # No foreground query has been sent. A slow idle probe supplies
                # no occupancy evidence, so retry within the original deadline.
                continue
            if len(old) != background:
                sleep(.005)
                continue
            attempts += 1
            offset = time_ns() - monotonic_ns()
            started = monotonic_ns()
            pending = [pool.submit(query, i) for i in range(foreground)]
            snapshot = None
            while monotonic_ns() < deadline and (release or not any(f.done() for f in pending)):
                left = monotonic_ns()
                active = _busy(settings, total)
                if release:
                    if len(old & active) <= limit:
                        snapshot = left, monotonic_ns(), active
                        break
                    if left - started > 1_000_000_000:
                        raise TimeoutError("前台越档后一秒内未观察到原生槽收缩")
                    continue
                if not old <= active:
                    break
                if len(active) == total:
                    snapshot = left, monotonic_ns(), active
                    break
            if not all(f.result() for f in pending):
                raise ValueError("检索结果为空")
            finished = monotonic_ns()
            if _instance(db, gateway) != (run, settings):
                raise ValueError("嵌入服务在混合采样期间发生了切换")
            sleep(.05)
            calls = semantic_hits(logs, run, settings.pid, started, finished, foreground, source="official")
            if len(calls) != foreground or any(abs(c["started"] - settings.started) >= .001 for c in calls):
                raise ValueError("无法一一确认混合检索任务")
            # Even when the slot sample or original wave proves inconclusive,
            # a later over-budget send in the same run remains a hard failure.
            if release and not _check_refills(_recent_traces(logs, run), total, settings.pid, calls):
                continue
            if max(c["enteredNs"] for c in calls) >= min(c["endedNs"] for c in calls):
                missed += 1
                continue
            origin = _background(logs, run, settings.pid, started, background)
            if not origin:
                continue
            proof = dict(run=run, pid=settings.pid, attempts=attempts, background=sorted(old), **origin,
                         sampledNs=[before, started], calls=calls)
            if release:
                entered = _trigger(total, limit, calls)
                if snapshot and snapshot[0] < entered <= snapshot[1]:
                    # A short batch may finish while /slots is in flight.
                    # Re-read after admission rather than treating the boundary
                    # sample as proof of release. The clock still starts at F.
                    left = monotonic_ns()
                    current = _busy(settings, total)
                    if len(old & current) <= limit and _instance(db, gateway) == (run, settings):
                        snapshot = left, monotonic_ns(), current
                if not snapshot or snapshot[0] < entered:
                    continue
                if tiers := _tier_releases(logs, run, total, proof, offset):
                    if _instance(db, gateway) != (run, settings):
                        raise ValueError("嵌入服务在让槽核验期间发生了切换")
                    return dict(proof, **tiers[-1], tiers=tiers, sampleNs=list(snapshot[:2]),
                                demandToScoreMs=[(c["scoredNs"] - c["enteredNs"]) / 1e6 for c in calls],
                                retained=sorted(old & snapshot[2]))
                continue
            if snapshot and all(c["sentNs"] <= snapshot[0] < snapshot[1] <= c["headersNs"] for c in calls):
                return dict(proof, sampleNs=list(snapshot[:2]), busy=sorted(snapshot[2]))
            # A short batch can finish between reads. Require the same original tasks and
            # a positive eight-way intersection in one native model process.
            if abs(offset - (time_ns() - monotonic_ns())) < 1_000_000:
                native = _native_overlap(native_intervals(logs, run, "embedding"), old, calls, settings.pid, offset)
                if native:
                    return dict(proof, native=native, busy=sorted((r["slot"], r["task"]) for r in native))
    scenario = f"释放至 {limit} 槽" if release else f"混合占槽 {background}+{foreground}"
    raise TimeoutError(f"未确认嵌入{scenario}，尝试 {attempts} 次，前台错峰 {missed} 次")
