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


_FORMAT = f"vision-trials-v6/{__version__}"
_LIMIT = 16 << 20
_TRIALS = 20
_PURPOSES = {"validity", "understand", "verify", "align", "ocr", "confirm", "synthesize", "diff", "public_review"}
_WAVE = {"key", "binding", "width", "elapsedMs", "success", "vram", "ram", "cpu",
         "tokens", "tailMs", "peak", "purposes"}
_PROBE = {"width", "prefill", "early", "purposes", "resumed", "unreleased", "baseline", "preempting",
          "slots", "foreground", "generation", "retained", "completed", "queued", "backgroundLimit",
          "excessDispatches", "gatewayWaitMs", "nativeAdmissionMs", "waves", "purposesByWave", "calibrationByWave"}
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
    _require(type(row) is dict and type(row.get("prefill")) is bool and _integer(row.get("width"), 1, vision_calibration.MAX_WIDTH))
    prefill = row["prefill"]
    count = 1 if prefill else _TRIALS
    _require(row.keys() == (_PROBE if prefill else _PROBE | _PERCENTILES))
    _require(row["early"] is False and _integer(row["generation"]) and _integer(row["resumed"])
             and _integer(row["unreleased"], 0, 0), "波次未确权、执行代次无效或存在未释放任务")
    expected = vision_calibration.queue_counts(row["width"], row["slots"], row["foreground"])
    for field, total in expected.items():
        values = row[field]
        _require(type(values) is list and len(values) == count and all(_integer(v, total, total) for v in values),
                 "后台任务未全部保留并自然完成、前台排队数量不符或后台超额派发")
    for field in ("baseline", "preempting", "gatewayWaitMs", "nativeAdmissionMs"):
        values = row[field]
        _require(type(values) is list and len(values) == (0 if field == "baseline" and prefill else count)
                 and all(_number(x) and x >= 0 for x in values), "排队样本长度或计时无效")
    _require(all(t > 0 for t in row["baseline"] + row["preempting"]))
    # Each burst uses its slowest first token. Native admission includes the
    # one-millisecond uncertainty of the worker's wall-clock log prefix.
    for gateway, native, elapsed in zip(row["gatewayWaitMs"], row["nativeAdmissionMs"], row["preempting"], strict=True):
        _require(gateway <= elapsed and native <= elapsed + 1, "网关转发或原生排队计时与首字延迟不符")
    waves = row["waves"]
    _require(type(waves) is list and len(waves) == count and all(_integer(n, 1) for n in waves)
             and waves == sorted(set(waves)), "波次缺失或重复")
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
                 and row["preemptingP95"] == busy and row["incrementP95"] == round(busy - plain, 6),
                 "首字延迟 P95 汇总与样本不符")


def _peak(samples):
    return [max(values) for values in zip(*samples, strict=True)]


def _assess(documents: list[dict]) -> tuple[str | None, list[dict], dict]:
    """Combine whole, matching sessions. Never splice partial tests into a passing result."""
    key = None
    devices = None
    slots = None
    foreground = defaultdict(list)
    blocked, unknown, eligible, seen = set(), set(), set(), set()
    embedding = {}
    index_timeouts = set()
    probes, waves = defaultdict(list), defaultdict(list)
    for doc in documents:
        fields = {"format", "token", "measurements", "probes", "failed"}
        _require(doc.keys() in (fields, fields | {"index"}) and doc["format"] == _FORMAT)
        _require(type(doc["failed"]) is list)
        for failure in doc["failed"]:
            _require(type(failure) is dict and failure.keys() == {"width", "binding", "purpose"})
            n, binding, purpose = failure["width"], failure["binding"], failure["purpose"]
            _require(_integer(n, 1, vision_calibration.MAX_WIDTH) and type(binding) is type(purpose) is str)
            if binding:
                _require(re.fullmatch("[0-9a-f]{64}", binding) and not purpose)
                blocked.add((n, binding))
            else:
                # A failed warmup can precede the first observed execution.
                _require(purpose in _PURPOSES)
                unknown.add((n, purpose))
        _require(type(doc["measurements"]) is list and type(doc["probes"]) is list)
        _require(doc["measurements"] or doc.get("index") and not doc["probes"])
        complete, normal, prefill = set(), set(), set()
        measured = set()
        for row in doc["measurements"]:
            _require(type(row) is dict and row.keys() in ({"key", "binding", "width", "foreground"}, _WAVE))
            binding = row["binding"]
            _require(type(binding) is str and re.fullmatch("[0-9a-f]{64}", binding))
            _require(type(row["key"]) is str and re.fullmatch("[0-9a-f]{64}", row["key"]))
            key = key or row["key"]
            _require(row["key"] == key, "测量期间设备、模型或配置指纹发生变化")
            memory = row.get("foreground", row.get("vram"))
            _require(type(memory) is list and 1 <= len(memory) <= 64 and all(_integer(n) for n in memory))
            devices = devices or len(memory)
            _require(len(memory) == devices, "测量期间显卡数量发生变化")
            n = row["width"]
            _require(_integer(n, 1, vision_calibration.MAX_WIDTH))
            if "foreground" in row:
                foreground[n, binding].append(memory)
                measured.add((n, binding))
                continue
            _require(_integer(row["peak"], 0, n) and type(row["success"]) is bool
                     and _integer(row["tokens"], 0, 524288) and _integer(row["ram"])
                     and all(_number(row[k]) and row[k] >= 0 for k in ("cpu", "elapsedMs", "tailMs"))
                     and row["tailMs"] <= row["elapsedMs"] and type(row["purposes"]) is list
                     and len(row["purposes"]) <= 1
                     and all(type(p) is str and p in _PURPOSES for p in row["purposes"]))
            waves[n, binding].append(row)
            if row["success"] and row["peak"] == n and row["tokens"] and row["purposes"] and row["elapsedMs"]:
                complete.add((n, binding, row["purposes"][0]))
        epochs = {}
        for row in doc["probes"]:
            _probe(row)
            slots = slots or row["slots"]
            _require(row["slots"] == slots, "测量期间原生槽数发生变化")
            _require(seen.isdisjoint(row["waves"]), "同一波次不可重复计数")
            seen.update(row["waves"])
            n = row["width"]
            # A mixed session can measure latency but cannot qualify any purpose with a partial trial.
            identities = {(g[0], p[0]) for g, p in zip(row["calibrationByWave"], row["purposesByWave"], strict=True)}
            if len(identities) == 1:
                binding, purpose = identities.pop()
                epoch = epochs.setdefault((binding, purpose), row["generation"])
                _require(row["generation"] == epoch, "同一校准阶段的执行代次发生变化")
                probes[n, binding].append(row)
                (prefill if row["prefill"] else normal).add((n, binding, purpose))
        passed = {(n, binding) for n, binding, _ in complete & normal & prefill if (n, binding) in measured}
        eligible.update(passed)
        if "index" in doc:
            from tests.vision_index_probe import confirmed
            index = confirmed(doc["index"])
            if index:
                _require(not embedding or embedding["key"] == index["key"], "测量期间嵌入模型或设备发生变化")
                if not embedding:
                    embedding = dict(key=index["key"], limits={})
                limits = embedding["limits"]
                for channel, limit in index["limits"].items():
                    limits[channel] = max(limits.get(channel, 1), limit)
            index_timeouts.update(row["timeoutSeconds"] for row in doc["index"])
            _require(len(index_timeouts) <= 1, "测量期间嵌入模型后台时限发生变化")

    tiers, report, limits = [], [], {}
    for pair in sorted(waves.keys() | probes.keys() | blocked):
        n, binding = pair
        done = [r for r in waves[pair] if r["success"]]
        trials = [r for r in probes[pair] if not r["prefill"]]
        elapsed, tail = sum(r["elapsedMs"] for r in done), sum(r["tailMs"] for r in done)
        _require(_number(elapsed) and _number(tail), "波次统计计时无效")
        failed = pair in blocked or any((n, p) in unknown for r in waves[pair] for p in r["purposes"])
        qualified = pair in eligible and not failed
        report.append(dict(width=n, binding=binding, completed=len(done), interrupted=len(waves[pair]) - len(done),
                           peak=max((r["peak"] for r in done), default=0),
                           elapsedMs=elapsed, tailMs=tail, trials=len(trials) * _TRIALS,
                           prefill=len(probes[pair]) > len(trials), failed=failed, qualified=qualified))
        if not qualified or n != 1 + limits.get(binding, 1):
            continue
        limits[binding] = n
        # Never charge another channel's high-water marks to this execution.
        high = max(r["tokens"] for r in done)
        evidence = probes[pair]
        tiers.append(dict(width=n, binding=binding, vram=_peak(r["vram"] for r in done),
                          foreground=_peak(foreground[pair]), ram=max(r["ram"] for r in done),
                          cpu=max(r["cpu"] for r in done), tokens=min(524288, max(8192, (high * 5 + 3) // 4)),
                          p95=max(r["incrementP95"] for r in trials), trials=_TRIALS, prefill=True, overlap=False,
                          slots=slots, demand=trials[0]["foreground"],
                          retained=min(min(r["retained"]) for r in evidence),
                          completed=min(min(r["completed"]) for r in evidence),
                          queued=max(max(r["queued"]) for r in evidence),
                          backgroundLimit=max(max(r["backgroundLimit"]) for r in evidence),
                          excessDispatches=max(max(r["excessDispatches"]) for r in evidence),
                          maxGatewayWaitMs=max(max(r["gatewayWaitMs"]) for r in evidence),
                          maxNativeAdmissionMs=max(max(r["nativeAdmissionMs"]) for r in evidence)))
    if tiers:
        vision_calibration.validate_tiers(tiers)
    return key, tiers, dict(limit=max(limits.values(), default=1), widths=report,
                            foregroundSamples=sum(map(len, foreground.values())), tiers=tiers, embedding=embedding)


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

    def failed(self, width: int, *, bindings: set[str], purpose: str) -> None:
        with self._lock:
            _require(self._document is None and _integer(width, 1, vision_calibration.MAX_WIDTH))
            _require(purpose in _PURPOSES)
            if bindings:
                for binding in bindings:
                    _require(type(binding) is str and re.fullmatch("[0-9a-f]{64}", binding))
                    self._failed.add((width, binding, ""))
            else:
                self._failed.add((width, "", purpose))

    def record(self, width: int, prefill: bool, result: dict) -> None:
        with self._lock:
            _require(self._document is None and _integer(width, 1, vision_calibration.MAX_WIDTH))
            try:
                _require(type(result) is dict and type(result.get("model")) is str
                         and re.fullmatch(r"[\w][\w./-]{0,127}", result["model"]) and result.get("width") == width
                         and result.get("prefill") is prefill and _integer(result.get("workerPid"), 1)
                         and _integer(result.get("routerPid"), 1) and result["workerPid"] != result["routerPid"]
                         and _integer(result.get("workerPort"), 1, 65535)
                         and _number(result.get("workerStarted")) and result["workerStarted"] > 0
                         and type(result.get("runId")) is str and bool(result["runId"]))
                worker = tuple(result[k] for k in (
                    "runId", "routerPid", "workerPid", "workerPort", "workerStarted", "model"))
                _require(self._worker in (None, worker), "校准期间运行实例或推理进程已变化")
                row = deepcopy({k: v for k, v in result.items() if k in _PROBE | _PERCENTILES})
                _probe(row)
                self._worker = worker
                self._probes.append(row)
            except ValueError:
                if isinstance(result, dict) and isinstance(result.get("calibrationByWave"), list):
                    for group in result["calibrationByWave"]:
                        if isinstance(group, list):
                            self._failed.update((width, b, "") for b in group
                                                if type(b) is str and re.fullmatch("[0-9a-f]{64}", b))
                raise

    def collect(self, root: Path) -> dict:
        with self._lock:
            _require(self._document is None, "当前会话已经汇总")
            path = root.absolute() / "vision-measurements.jsonl"
            try:
                raw = vision_calibration.read_private_bytes(path, _LIMIT)
                _require(raw.endswith(b"\n"), "测量文件为空或写入不完整")
            except FileNotFoundError:
                # A text-only or single-slot main model can have no generation trial.
                if self._probes or not self._index:
                    raise
                raw = b""
            measurements = [json.loads(line.decode(), object_pairs_hook=_unique) for line in raw.splitlines()]
            doc = dict(format=_FORMAT, token=self._token, probes=self._probes,
                       measurements=measurements, failed=[dict(width=n, binding=b, purpose=p)
                                                          for n, b, p in sorted(self._failed)])
            if self._index and (not self._worker or self._index.get("run") == self._worker[0]):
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
            key, tiers, report = _assess([self._document])
            _require(tiers or report["embedding"], "没有连续通过的多路档位")
            vision_calibration.apply(self._target, key, tiers, self._token, embedding=report["embedding"])
            self._used = True

    def export(self, path: Path) -> None:
        """Publish a private, no-overwrite handoff. A later session can supply missing lower widths."""
        with self._lock:
            self._ready()
            _require(self._target is not None, "仅报告模式不可导出")
            _, _, report = _assess([self._document])
            _require(report["embedding"] or any(r["qualified"] and r["width"] > 1 for r in report["widths"]),
                     "无通过的多路档位")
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
    _require(1 <= len(paths) <= 64, "一次最多合并 64 份本机校准记录")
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
    _require(tiers or report["embedding"], "没有从二路开始连续通过的多路档位")
    _require(all(_stamp(path) == stamp for path, stamp in stamps.items()), "校准交接文件已变化")
    vision_calibration.apply(target, key, tiers, docs[0]["token"], embedding=report["embedding"])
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
