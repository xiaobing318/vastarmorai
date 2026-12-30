"""Passive, local slot observations for isolated image indexing."""
from __future__ import annotations

from contextlib import contextmanager
import http.client
from pathlib import Path
import re
from threading import Event, Thread
from time import monotonic_ns

from vastarmorai_mcp_materials import embedding_client
from vastarmorai_mcp_materials.config import EmbeddingSettings, MaterialSettings, current_embedding
from vastarmorai_mcp_runtime.paths import ordinary_path
from vastarmorai_service_manager import processes, state

_EVENT = re.compile(rb"materials-embedding (\w+) monotonic_ns=(\d+) pid=(\d+) wave=(\d+) request=(\d+) count=(\d+)")
_ERRORS = (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError, http.client.HTTPException)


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
                        events = _EVENT.findall(stream.read(65536))
                    signature = current
                    if events:
                        kind, _, pid, wave, _, count = events[-1]
                        sent = {e[4] for e in events if e[0] == b"sent" and e[2:4] == (pid, wave)}
                        active = int(wave) if (kind == b"sent" and int(pid) == settings.pid
                                               and 2 <= int(count) <= 7 and len(sent) == int(count)) else None
                start = monotonic_ns()
                if active and active != captured and data["start"] <= active <= start < active + budget:
                    slots = embedding_client.request_slots(settings)
                    end = monotonic_ns()
                    if not all(type(s) is dict for s in slots):
                        continue
                    rows = [(s["id"], s["is_processing"], s.get("id_task")) for s in slots]
                    if sum(r[1] is True for r in rows) == int(count):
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
    fields = {"width", "wave", "times", "sample", "busy", "total", "timeoutSeconds"}
    if type(row) is not dict or row.keys() != fields:
        return False
    n, wave, total, seconds = row["width"], row["wave"], row["total"], row["timeoutSeconds"]
    if (not all(type(x) is int for x in (n, wave, total, seconds)) or not 1 <= seconds <= 60
            or not (2 <= n <= 7 and n < total <= 65536 and 0 < wave < 2**63)):
        return False
    for key, length in (("busy", n), ("times", n), ("sample", 2)):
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
    if (type(rows) is not list or len(rows) > 6 or not all(map(_valid, rows))
            or len({r["timeoutSeconds"] for r in rows}) > 1
            or len({r["width"] for r in rows}) != len(rows) or len({r["wave"] for r in rows}) != len(rows)):
        raise ValueError("嵌入校准波次、时序或槽位无效")
    return {r["width"] for r in rows}


def evidence(data, root):
    """Match one complete HTTP wave to an independent, simultaneous slot snapshot."""
    folder = root / "stack/home/state/logs" / data["run"]
    waves, blocked, accepted = {}, set(), {}
    try:
        for path in folder.glob("supervisor.log*"):
            for kind, stamp, pid, wave, lane, count in _EVENT.findall(path.read_bytes()):
                wave, n = int(wave), int(count)
                if wave < data["start"] or n < 2 or n > 7:
                    continue
                if int(pid) != data["pid"]:
                    return []
                if kind not in (b"sent", b"headers", b"complete"):
                    blocked.add(n)
                waves.setdefault(wave, []).append((int(stamp), kind, int(lane), n))
    except _ERRORS:
        return []
    for wave, start, end, rows in data["samples"]:
        n = sum(s[1] is True for s in rows)
        events = waves.get(wave, [])
        if (n in blocked or n in accepted or not 2 <= n <= 7 or len(events) != n * 3
                or any(e[3] != n for e in events)
                or not all(type(s[0]) is int and type(s[1]) is bool for s in rows)
                or sorted(s[0] for s in rows) != list(range(len(rows)))):
            continue
        tasks = [s[2] for s in rows if s[1]]
        if not all(type(t) is int and t >= 0 for t in tasks) or len(set(tasks)) != n:
            continue
        lanes = [sorted((t, k) for t, k, j, _ in events if j == i) for i in range(n)]
        if not all([kind for _, kind in lane] == [b"sent", b"headers", b"complete"] for lane in lanes):
            continue
        row = dict(width=n, wave=wave, timeoutSeconds=data["timeoutSeconds"], times=[[t for t, _ in lane] for lane in lanes],
                   sample=[start, end], total=len(rows), busy=[s[0] for s in rows if s[1]])
        if _valid(row):
            accepted[n] = row
    return list(accepted.values())
