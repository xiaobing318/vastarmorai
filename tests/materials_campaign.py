"""One disposable, package-verified workspace for capture, model comparison and scheduled soak.

This test deliberately uses a real website and GPUs. Run explicitly on an isolated Linux host.
Only JSONL validation summaries survive the workspace. Do not use the installed system launchers.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import secrets
import signal
import sys
import time
from uuid import uuid4

from scripts.linux_package import stage_test_launchers
from scripts.package_validation import verified_bundle
from tests import materials_capture as capture, materials_cohort as cohort, materials_installed as installed
from tests import materials_live, materials_schedule as schedule, materials_versions, model_presets
from tests.validation_report import Report, digest_file


@dataclass(frozen=True)
class Archive:
    path: Path
    checksum: str
    contents: capture.Inventory

    @classmethod
    def sealed(cls, path: Path):
        return cls(path, digest_file(path), capture.inventory(path))

    def verify(self) -> Path:
        if (self.path.is_symlink() or digest_file(self.path) != self.checksum
                or capture.inventory(self.path) != self.contents):
            raise ValueError("冻结原件或对比样本已发生变化")
        return self.path


def _models(names) -> tuple[str, ...]:
    result = tuple(names)
    if len(result) != 3 or len(set(result)) != 3:
        raise ValueError("需指定三份不同的完整推理预设")
    return result


def _highest(names, peaks) -> str:
    if set(peaks) != set(_models(names)) or any(type(x) is not int or x <= 0 for x in peaks.values()):
        raise ValueError("三款模型均须提供同次采样的实际显存峰值")
    return max(names, key=peaks.__getitem__)


def _select_minimum(client, model, report):
    """Probe on a disposable, synthetic-only profile, never on the frozen evidence."""
    from tests import materials_latency, materials_scenarios, materials_stages

    info = materials_scenarios._capabilities(client, model)
    if info["savedByStage"] != materials_stages.selections("auto") or not info["levels"]:
        raise ValueError("对比档位需要未修改且可选择推理档位的新配置")
    requested = dict.fromkeys(materials_stages.FIELDS, info["levels"][0])
    before = installed.sync_settings(client)
    active = materials_scenarios._save(client, info, requested)
    after = installed.sync_settings(client)
    settings = after["settings"]
    saved = materials_stages.settings(requested, info["identity"])
    if (settings["enabled"] or not settings["hybrid"] or settings["idleSeconds"] != materials_latency.IDLE_SECONDS
            or before["revision"] == after["revision"] or settings != before["settings"] | saved
            or active["identity"] != info["identity"] or active["levels"] != info["levels"]
            or active["effectiveByStage"] != requested or active["savedByStage"] != requested):
        raise ValueError("独立校准实例的实际档位、身份或配置修订不符")
    report.event("selected-" + info["levels"][0], digests={"identity": info["identity"]},
                 supported=len(info["levels"]), stages=len(requested), idleSeconds=settings["idleSeconds"])
    return {field: active[field] for field in (
        "model", "identity", "ready", "levels", "effectiveByStage", "savedByStage")}


def _verify_minimum(client, model, expected, report):
    from tests import materials_latency, materials_scenarios, materials_stages

    active = materials_scenarios._capabilities(client, model)
    settings = installed.sync_settings(client)["settings"]
    saved = materials_stages.settings(expected["savedByStage"], expected["identity"])
    if (settings["enabled"] or not settings["hybrid"] or settings["idleSeconds"] != materials_latency.IDLE_SECONDS
            or not saved.items() <= settings.items()
            or any(active[k] != expected[k] for k in ("identity", "levels", "effectiveByStage", "savedByStage"))):
        raise ValueError("分层对照实例与独立校准身份或档位不一致")
    report.event("minimum-" + active["levels"][0], digests={"identity": active["identity"]},
                 supported=len(active["levels"]), stages=len(active["savedByStage"]), idleSeconds=settings["idleSeconds"])


def _hold(client, gateway, db, run_id, started, report):
    # Count wall time from this deployment's readiness, never add separate restarts.
    while True:
        elapsed = time.monotonic() - started
        _, now = materials_live._runtime(db, gateway)
        state = materials_versions.status(client)
        if (now["runId"] != run_id or now["status"] != "running" or state["visionProgress"]["unreleased"]
                or state["hybridStatus"] == "unavailable"):
            raise RuntimeError("模型稳定性验证期间进程或服务状态异常")
        report.event("residency", seconds=elapsed)
        if elapsed >= 1800:
            return
        time.sleep(min(60, 1800 - elapsed))


class IncompleteComparison(RuntimeError):
    """Completed workloads remain measurable even when their quality gates fail."""


class Campaign:
    """Own immutable snapshots, never keep test credentials or reuse a deployment."""

    def __init__(self, args, cli: Path, root: Path):
        self.args, self.cli, self.root = args, cli, root
        self.models = _models(args.models)
        self.source: Archive | None = None
        self.sample: Archive | None = None
        self.selected = ()
        self.peaks = {}
        self.sustained = False
        self.attempts = {}

    def _report(self, stage, case, model, archive=None):
        digests = dict(package=self.args.sha256, preset=digest_file(model_presets.reference(model)))
        if archive:
            digests.update(corpus=archive.contents.fingerprint, file=archive.checksum)
        if stage == "S9":
            digests["embedding"] = digest_file(model_presets.reference(model_presets.EMBEDDING))
        report = Report(self.args.reports, stage, case, model=model, digests=digests,
                        retry=self.attempts.get((case, model), "none"))
        self.attempts[case, model] = report.run
        print(stage, model, report.run, flush=True)
        return report.recording()

    @contextmanager
    def _control_instance(self, model):
        from tests import deep_samples

        profile = self.root / ("calibration-" + uuid4().hex)
        snapshot = deep_samples.snapshot(self.root / ("controls-" + uuid4().hex), export=True)
        args = argparse.Namespace(**vars(self.args))
        args.model, args.hybrid, args.dual_mcp = model, True, True
        args.record_peaks = None
        key = secrets.token_hex(24)
        with installed.deployment(self.cli, profile, args, snapshot, key=key) as (client, gateway, db, _):
            yield client, gateway, db, key

    def _calibrate(self, model, report):
        with self._control_instance(model) as (client, *_):
            return _select_minimum(client, model, report)

    def public_controls(self, model):
        """Run fresh, publishable counterparts. Never replace a primary sample or its measured outcome."""
        from tests import materials_scenarios, materials_synthetic

        if model not in self.models:
            raise ValueError("对照组需要已核验的模型预设")
        minimum = getattr(self.args, "effort", "auto") == "minimum"
        case = "public-controls-minimum" if minimum else "public-controls"
        with self._report("S9", case, model) as report:
            with self._control_instance(model) as (client, gateway, db, key):
                if minimum:
                    _select_minimum(client, model, report)
                else:
                    info = materials_scenarios._capabilities(client, model, "auto")
                    report.event("selected-auto", digests={"identity": info["identity"]},
                                 supported=len(info["levels"]))
                materials_synthetic.exercise(client, gateway, db, model, key, run=report, seed=self.args.seed,
                                             attribute=True, public_controls=True,
                                             converters=self.cli.parent.parent / "converters")
            report.event("stopped-clean")

    @contextmanager
    def _deploy(self, model, report, archive=None, *, evaluating=False, record_peaks=None, comparison=None):
        start = time.monotonic()
        key = secrets.token_hex(24)
        args = argparse.Namespace(**vars(self.args))
        args.model = model
        args.hybrid = args.dual_mcp = evaluating
        args.capture_originals = not evaluating
        args.comparison_effort = comparison
        args.frozen_sha256 = archive.checksum if archive else None
        args.frozen_complete = archive is self.source if archive else None
        args.record_peaks = record_peaks
        snapshot = archive.verify() if archive else None
        profile = self.root / ("case-" + uuid4().hex)
        try:
            with installed.deployment(self.cli, profile, args, snapshot, key=key) as (client, gateway, db, _):
                report.event("started-service", seconds=time.monotonic() - start)
                yield client, gateway, db, key
        finally:
            if archive:
                archive.verify()
        report.event("stopped-clean")

    def acquire(self):
        if self.source:
            raise RuntimeError("已完成原件采集，禁止重复抓取")
        model = self.models[0]
        with self._report("S8", "capture", model) as report:
            path = self.root / (report.run + ".sqlite3")
            with self._deploy(model, report) as (client, gateway, db, _):
                captured = capture.acquire(client, gateway, db, model, path, report)
            original = Archive.sealed(path)
            if captured != original.contents:
                raise ValueError("官网原件未完整冻结")
            self.source = original

    def select(self):
        if not self.source or self.sample:
            raise RuntimeError("必须从同一已冻结整库创建一次样本")
        with self._report("S8", "selection", self.models[0], self.source) as report:
            destination = self.root / (report.run + ".sqlite3")
            selected = cohort.create(self.source.verify(), destination, expected=self.source.checksum,
                                     seed=self.args.seed, run=report)
            self.source.verify()
            self.sample = Archive.sealed(destination)
            self.selected = tuple(selected)

    def evaluate(self, model: str, *, official: Callable, synthetic: Callable):
        from tests import materials_official_matrix, materials_synthetic

        if not self.sample or not self.source or not self.selected or model not in self.models or self.sustained:
            raise RuntimeError("需要冻结的分层样本和已验证的预设")
        self.peaks.pop(model, None)
        minimum = getattr(self.args, "effort", "auto") == "minimum"
        case = "comparison-minimum" if minimum else "comparison"
        with self._report("S9", case, model, self.sample) as report:
            observed = []
            comparison = self._calibrate(model, report) if minimum else None
            with self._deploy(model, report, self.sample, evaluating=True,
                              record_peaks=observed.append, comparison=comparison) as (client, gateway, db, key):
                start = time.monotonic()
                _, runtime = materials_live._runtime(db, gateway)
                if minimum:
                    _verify_minimum(client, model, comparison, report)
                inputs = (client, gateway, db, model, key)
                # Keep independent measurements when a model missed evidence.
                # Timeouts, identity changes and incomplete operations still abort.
                gaps = []
                try:
                    official(*inputs, run=report, selected=self.selected)
                except materials_official_matrix.CoverageGap:
                    gaps.append("official")
                try:
                    synthetic(*inputs, run=report, seed=self.args.seed, attribute=True,
                              converters=self.cli.parent.parent / "converters")
                except materials_synthetic.CoverageGap:
                    gaps.append("synthetic")
                _hold(client, gateway, db, runtime["runId"], start, report)
            peaks, = observed
            observed_seconds = peaks.last_check - peaks.first_check
            report.event("worker-residency", seconds=observed_seconds, checks=peaks.checks,
                         longestGap=peaks.max_gap, processLost=peaks.worker_lost)
            if (peaks.worker_lost or peaks.max_gap > 60 or peaks.checks < 31 or observed_seconds < 1800):
                raise RuntimeError("未能连续核实同一模型进程驻留满 30 分钟")
            if not peaks.samples or not peaks.aggregate_vram:
                raise RuntimeError("未取得受管推理进程树的显存计数")
            report.event("workload", samples=peaks.samples, missed=peaks.skipped, rss=peaks.rss,
                         totalVram=peaks.aggregate_vram, devices=len(peaks.vram))
            self.peaks[model] = peaks.aggregate_vram
            if gaps:
                raise IncompleteComparison("、".join(gaps))

    def sustain(self):
        if not self.source or self.sustained:
            raise RuntimeError("定时复查需要本轮冻结的官网整库")
        model = _highest(self.models, self.peaks)
        with self._report("S10", "scheduled-soak", model, self.source) as report:
            report.event("selected-peak", totalVram=self.peaks[model])
            with self._deploy(model, report, self.source) as (client, gateway, db, key):
                schedule.sustain(client, gateway, db, model, key, minutes=480, run=report)
        self.sustained = True


@contextmanager
def campaign(args):
    with installed.workspace(args.work_root, "materials-campaign-") as root:
        with verified_bundle(args.package.absolute(), args.sha256, work_root=root) as bundle:
            stage_test_launchers(bundle, (bundle / "VERSION.txt").read_text().strip())
            yield Campaign(args, bundle / "bin/vastarmorai-cli", root)
    assert not root.exists()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "work-root", "llama-install", "models-root", "reports"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--models", nargs=3, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--public-controls", action="store_true",
                        help="单独在三个全新合成库录入有明确标题和表头的阳性对照，不采集官网或折算主组得分")
    parser.add_argument("--effort", choices=("auto", "minimum"), default="auto",
                        help="分别执行自动档或在三套独立副本中用管理 API 选择各模型支持的首档")
    parser.set_defaults(installed=False, context=None, live=True, materials_only=True, full_update=False,
                        manual_update=False, latency=False, hybrid=True)
    args = parser.parse_args()
    if not __debug__ or sys.platform != "linux":
        parser.error("需要启用断言的 Linux 隔离环境")
    for args.model in _models(args.models):
        model_presets.preflight(parser, args)

    def stop(sig, _frame):
        raise SystemExit(128 + sig)

    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)

    from tests import materials_official_matrix, materials_synthetic

    with campaign(args) as batch:
        failures = []
        if not args.public_controls:
            batch.acquire()
            batch.select()
        for model in batch.models:
            try:
                if args.public_controls:
                    batch.public_controls(model)
                else:
                    batch.evaluate(model, official=materials_official_matrix.exercise, synthetic=materials_synthetic.exercise)
            except (IncompleteComparison, materials_synthetic.CoverageGap) as gap:
                failures.append(IncompleteComparison(f"{model} {gap}"))
        if not args.public_controls:
            batch.sustain()
        if failures:
            raise ExceptionGroup("实机运行结束，仍有未通过的质量检查", failures)


if __name__ == "__main__":
    main()
