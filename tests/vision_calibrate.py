"""Collect local vision evidence after shutdown and apply it only after cleanup.

Export with tests.knowledge_live --calibration-ticket FILE. On the same machine,
without changing the installation or restarting the target profile, run

    .venv/bin/python -B -m tests.vision_calibrate --apply FILE [FILE ...] --target CONFIG

Each file contains complete trials from one isolated session. Recompute the
tiers from the observations on import. Never accept a supplied capacity table.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock

from vastarmorai_mcp_runtime.paths import checked_path
from vastarmorai_service_manager import __version__, state
from vastarmorai_service_manager.materials_sync import vision_calibration


_FORMAT = f"vision-trials-v3/{__version__}"
_LIMIT = 16 << 20
_TRIALS = 20
_PURPOSES = {"validity", "understand", "verify", "align", "ocr", "confirm", "synthesize", "diff", "public_review"}
_WAVE = {"key", "binding", "width", "elapsedMs", "success", "vram", "ram", "cpu",
         "tokens", "tailMs", "peak", "purposes"}
_PROBE = {"width", "prefill", "purposes", "resumed", "unreleased", "baseline", "preempting", "cancel",
          "slotRelease", "entryToRelease", "maxEntryToReleaseMs", "waves", "lastSlots",
          "purposesByWave", "calibrationByWave"}
_PERCENTILES = {"baselineP95", "preemptingP95", "incrementP95"}


def _require(ok, message="校准数据缺失或格式无效") -> None:
    if not ok:
        raise ValueError(message)


def _integer(value, lo=0, hi=2**63 - 1):
    return type(value) is int and lo <= value <= hi


def _number(value):
    return (type(value) is float and math.isfinite(value)) or _integer(value, -(2**63))


def _unique(pairs):
    row = dict(pairs)
    _require(len(row) == len(pairs), "测量记录含重复字段")
    return row


def _probe(row: dict) -> None:
    """The wave runner checks real slot traces. Recheck its samples and aggregate arithmetic here."""
    _require(type(row) is dict and type(row.get("prefill")) is bool and _integer(row.get("width"), 1, 7))
    prefill = row["prefill"]
    count = 1 if prefill else _TRIALS
    _require(row.keys() == (_PROBE if prefill else _PROBE | _PERCENTILES))
    _require(_integer(row["unreleased"], 0, 0) and (
        _integer(row["resumed"], 0, 0) if prefill else _integer(row["resumed"], 19, 20)), "槽位释放或恢复未达标")
    for field in ("baseline", "preempting", "cancel", "slotRelease", "entryToRelease"):
        values = row[field]
        _require(type(values) is list and len(values) == (0 if field == "baseline" and prefill else count)
                 and all(_number(x) and x >= 0 for x in values), "抢占样本长度或计时无效")
    _require(all(t > 0 for t in row["baseline"] + row["preempting"]))
    for cancel, release, total in zip(row["cancel"], row["slotRelease"], row["entryToRelease"], strict=True):
        # The last cancellation and the slowest release need not be on the same lane.
        _require(0 < cancel <= total <= 5000 and release <= total <= cancel + release + 1e-6,
                 "最迟槽释放超过五秒或计时不一致")
    _require(_number(row["maxEntryToReleaseMs"]) and row["maxEntryToReleaseMs"] == max(row["entryToRelease"]))
    waves = row["waves"]
    _require(type(waves) is list and len(waves) == count and all(_integer(n, 1) for n in waves)
             and waves == sorted(set(waves)), "波次缺失或重复")
    _require(type(row["lastSlots"]) is list and len(row["lastSlots"]) == count
             and all(_integer(n) for n in row["lastSlots"]))
    groups = row["purposesByWave"]
    _require(type(groups) is list and len(groups) == count and all(
        type(g) is list and len(g) == row["width"] and all(type(p) is str and p in _PURPOSES for p in g)
        and len(set(g)) == 1 for g in groups), "未确认同一阶段每波全部请求重叠")
    bindings = row["calibrationByWave"]
    _require(type(bindings) is list and len(bindings) == count and all(
        type(g) is list and len(g) == row["width"]
        and all(type(v) is str and re.fullmatch("[0-9a-f]{64}", v) for v in g) and len(set(g)) == 1
        for g in bindings), "同一波次的阶段或档位指纹不一致")
    purposes = {p for group in groups for p in group}
    _require(row["purposes"] == sorted(purposes))
    if not prefill:
        plain, busy = sorted(row["baseline"])[18], sorted(row["preempting"])[18]
        _require(all(_number(row[k]) for k in _PERCENTILES) and row["baselineP95"] == plain
                 and row["preemptingP95"] == busy and row["incrementP95"] == round(busy - plain, 6) <= 300,
                 "首字延迟 P95 增量超过 300 ms 或汇总与样本不符")


def _peak(samples):
    return [max(values) for values in zip(*samples, strict=True)]


def _assess(documents: list[dict]) -> tuple[str, list[dict], dict]:
    """Combine whole, matching sessions. Never splice partial tests into a passing result."""
    key = None
    devices = None
    foreground, blocked, eligible, seen = [], set(), set(), set()
    indexed = set()
    index_timeouts = set()
    probes, waves = defaultdict(list), defaultdict(list)
    for doc in documents:
        fields = {"format", "token", "measurements", "probes", "failed"}
        _require(doc.keys() in (fields, fields | {"index"}) and doc["format"] == _FORMAT)
        _require(type(doc["failed"]) is list and all(_integer(i, 1, 7) for i in doc["failed"]))
        blocked.update(doc["failed"])
        _require(type(doc["measurements"]) is list and doc["measurements"] and type(doc["probes"]) is list)
        complete, normal, prefill = set(), set(), set()
        measured = set()
        for row in doc["measurements"]:
            _require(type(row) is dict and row.keys() in ({"key", "binding", "foreground"}, _WAVE))
            binding = row["binding"]
            _require(type(binding) is str and re.fullmatch("[0-9a-f]{64}", binding))
            _require(type(row["key"]) is str and re.fullmatch("[0-9a-f]{64}", row["key"]))
            key = key or row["key"]
            _require(row["key"] == key, "测量期间设备、模型或配置指纹发生变化")
            memory = row.get("foreground", row.get("vram"))
            _require(type(memory) is list and 1 <= len(memory) <= 64 and all(_integer(n) for n in memory))
            devices = devices or len(memory)
            _require(len(memory) == devices, "测量期间显卡数量发生变化")
            if "foreground" in row:
                foreground.append(memory)
                measured.add(binding)
                continue
            n = row["width"]
            _require(_integer(n, 1, 7) and _integer(row["peak"], 0, n) and type(row["success"]) is bool
                     and _integer(row["tokens"], 0, 524288) and _integer(row["ram"])
                     and all(_number(row[k]) and row[k] >= 0 for k in ("cpu", "elapsedMs", "tailMs"))
                     and row["tailMs"] <= row["elapsedMs"] and type(row["purposes"]) is list
                     and len(row["purposes"]) <= 1
                     and all(type(p) is str and p in _PURPOSES for p in row["purposes"]))
            waves[n].append(row)
            if row["success"] and row["peak"] == n and row["tokens"] and row["purposes"] and row["elapsedMs"]:
                complete.add((n, binding, row["purposes"][0]))
        for row in doc["probes"]:
            _probe(row)
            _require(seen.isdisjoint(row["waves"]), "同一抢占波次不可重复计数")
            seen.update(row["waves"])
            n = row["width"]
            probes[n].append(row)
            # A mixed session can measure latency but cannot qualify any purpose with a partial trial.
            identities = {(g[0], p[0]) for g, p in zip(row["calibrationByWave"], row["purposesByWave"], strict=True)}
            if len(identities) == 1:
                binding, purpose = identities.pop()
                (prefill if row["prefill"] else normal).add((n, binding, purpose))
        passed = {(n, binding) for n, binding, _ in complete & normal & prefill if binding in measured}
        eligible.update(passed)
        if "index" in doc:
            from tests.vision_index_probe import confirmed
            indexed.update({n for n, _ in passed} & confirmed(doc["index"]))
            index_timeouts.update(row["timeoutSeconds"] for row in doc["index"])
            _require(len(index_timeouts) <= 1, "测量期间嵌入模型后台时限发生变化")

    tiers, report = [], []
    for n in sorted(waves.keys() | probes.keys() | blocked):
        done = [r for r in waves[n] if r["success"]]
        trials = [r for r in probes[n] if not r["prefill"]]
        elapsed, tail = sum(r["elapsedMs"] for r in done), sum(r["tailMs"] for r in done)
        _require(_number(elapsed) and _number(tail), "波次统计计时无效")
        bindings = {binding for width, binding in eligible if width == n and n not in blocked}
        if tiers:
            bindings.intersection_update(tiers[-1]["bindings"])
        report.append(dict(width=n, completed=len(done), interrupted=len(waves[n]) - len(done),
                           peak=max((r["peak"] for r in done), default=0),
                           elapsedMs=elapsed, tailMs=tail, trials=len(trials) * _TRIALS,
                           prefill=len(probes[n]) > len(trials),
                           failed=n in blocked, qualified=bool(bindings)))
        if not bindings or n != 2 + len(tiers):
            continue
        # Reserve at least 8K, with 25% headroom on the observed peak. These
        # are admission estimates, never generation limits.
        high = max(r["tokens"] for r in done)
        tiers.append(dict(width=n, bindings=sorted(bindings), vram=_peak(r["vram"] for r in done),
                          foreground=_peak(foreground), ram=max(r["ram"] for r in done), cpu=max(r["cpu"] for r in done),
                          tokens=min(524288, max(8192, (high * 5 + 3) // 4)),
                          p95=max(r["incrementP95"] for r in trials),
                          release=max(r["maxEntryToReleaseMs"] for r in probes[n]),
                          recoveries=min(r["resumed"] for r in trials), trials=_TRIALS, prefill=True,
                          embedding=max((i for i in indexed if i <= n), default=1), overlap=False))
    if tiers:
        vision_calibration.validate_tiers(tiers)
    return key, tiers, dict(limit=1 + len(tiers), widths=report, foregroundSamples=len(foreground), tiers=tiers)


def _checksum(document: dict) -> str:
    return sha256(json.dumps(document, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


class Calibration:
    """One session. Capture the intended instance before the isolated stack starts."""

    def __init__(self, target: Path | None):
        self._target = target
        self._token = vision_calibration.token(target) if target else None
        self._lock = Lock()
        self._worker = None
        self._probes = []
        self._failed = set()
        self._document = self._root = None
        self._used = False
        self._index = None

    @contextmanager
    def observe_index(self, db: Path, gateway: str):
        from tests.vision_index_probe import observe

        with observe(db, gateway) as index:
            yield
        self._index = index

    def failed(self, width: int) -> None:
        with self._lock:
            _require(self._document is None and _integer(width, 1, 7))
            self._failed.add(width)

    def record(self, width: int, prefill: bool, result: dict) -> None:
        with self._lock:
            _require(self._document is None and _integer(width, 1, 7))
            try:
                _require(type(result) is dict and type(result.get("model")) is str
                         and re.fullmatch(r"[\w][\w./-]{0,127}", result["model"]) and result.get("width") == width
                         and result.get("prefill") is prefill and _integer(result.get("workerPid"), 1)
                         and type(result.get("runId")) is str and bool(result["runId"]))
                worker = result["runId"], result["workerPid"], result["model"]
                _require(self._worker in (None, worker), "校准期间运行实例或推理进程已变化")
                row = deepcopy({k: v for k, v in result.items() if k in _PROBE | _PERCENTILES})
                _probe(row)
                self._worker = worker
                self._probes.append(row)
            except ValueError:
                self._failed.add(width)
                raise

    def collect(self, root: Path) -> dict:
        with self._lock:
            _require(self._document is None, "当前会话已经汇总")
            path = root.absolute() / "vision-measurements.jsonl"
            raw = vision_calibration.read_private_bytes(path, _LIMIT)
            _require(raw.endswith(b"\n"), "测量文件为空或写入不完整")
            measurements = [json.loads(line.decode(), object_pairs_hook=_unique) for line in raw.splitlines()]
            doc = dict(format=_FORMAT, token=self._token, probes=self._probes,
                       measurements=measurements, failed=sorted(self._failed))
            if self._index and self._worker and self._index.get("run") == self._worker[0]:
                from tests.vision_index_probe import evidence
                doc["index"] = evidence(self._index, root)
            _, _, report = _assess([doc])
            self._root, self._document = path.parent, doc
            print(json.dumps({"visionCalibration": report}, allow_nan=False), flush=True)
            return report

    def _ready(self):
        _require(self._document is not None and not self._used and not os.path.lexists(self._root),
                 "隔离校准尚未完成清理或已交接")

    def apply(self) -> None:
        with self._lock:
            if self._target is None:
                return
            self._ready()
            key, tiers, _ = _assess([self._document])
            _require(tiers, "没有连续通过的多路档位")
            vision_calibration.apply(self._target, key, tiers, self._token)
            self._used = True

    def export(self, path: Path) -> None:
        """Publish a private, no-overwrite handoff. A later session can supply missing lower widths."""
        with self._lock:
            self._ready()
            _require(self._target is not None, "仅报告模式不可导出")
            _, _, report = _assess([self._document])
            _require(any(r["qualified"] and r["width"] > 1 for r in report["widths"]), "无通过的多路档位")
            path = checked_path(path.absolute())
            with TemporaryDirectory(dir=path.parent) as work:
                tmp = Path(work) / "handoff"
                state.write_json(tmp, {"evidence": self._document, "checksum": _checksum(self._document)})
                _require(tmp.stat().st_size <= _LIMIT, "交接文件过大")
                os.link(tmp, path)
            self._used = True


def _stamp(path: Path) -> tuple:
    info = checked_path(path).lstat()
    return info.st_dev, info.st_ino, info.st_ctime_ns, info.st_size


class _CleanupFailed(RuntimeError):
    """The new capacity is already installed. Never imply that application failed."""


def _apply(paths: list[Path], target: Path) -> dict:
    _require(1 <= len(paths) <= 6, "一次最多合并六份本机校准记录")
    stamps = {p.absolute(): _stamp(p.absolute()) for p in paths}
    _require(len(stamps) == len(paths), "交接文件不能重复")
    docs = []
    for path in stamps:
        packet = vision_calibration.read_private(path, _LIMIT)
        doc = packet.get("evidence")
        _require(packet.keys() == {"evidence", "checksum"} and type(doc) is dict
                 and packet["checksum"] == _checksum(doc), "校准交接文件校验失败")
        _require(type(doc.get("token")) is str and re.fullmatch("[0-9a-f]{64}", doc["token"])
                 and (not docs or doc["token"] == docs[0]["token"]),
                 "校准交接目标不一致")
        docs.append(doc)
    key, tiers, report = _assess(docs)
    _require(tiers, "没有从二路开始连续通过的多路档位")
    _require(all(_stamp(path) == stamp for path, stamp in stamps.items()), "校准交接文件已变化")
    vision_calibration.apply(target, key, tiers, docs[0]["token"])
    try:
        for path, stamp in stamps.items():
            _require(_stamp(path) == stamp)
            path.unlink()
    except (OSError, ValueError) as exc:
        raise _CleanupFailed("校准已应用，交接文件已变化或无法清理，请检查剩余文件") from exc
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", required=True, type=Path, nargs="+", metavar="FILE")
    parser.add_argument("--target", required=True, type=Path, metavar="CONFIG")
    args = parser.parse_args(argv)
    try:
        report = _apply(args.apply, args.target)
    except _CleanupFailed as exc:
        parser.error(str(exc))
    except (OSError, ValueError, RuntimeError, RecursionError) as exc:
        parser.error(f"校准应用失败（{type(exc).__name__}），请核对交接文件、安装代次和已停服的受管实例")
    print(json.dumps({"appliedVisionCalibration": report}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
