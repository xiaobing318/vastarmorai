"""Structured, private evidence for repeatable acceptance runs. Never serialize command lines or prompts."""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from uuid import uuid4


_ROOT = Path(__file__).resolve().parents[1]
_LABEL = re.compile(r"[\w.+-]{1,120}")
_DIGEST = re.compile("[0-9a-f]{64}")


def _label(value: str) -> str:
    if not isinstance(value, str) or not _LABEL.fullmatch(value):
        raise ValueError("Use a short case or metric identifier, without paths or raw input")
    return value


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def _source() -> str:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
        if subprocess.check_output(["git", "--no-optional-locks", "status", "--porcelain"], cwd=_ROOT):
            commit += "-dirty"
        return commit
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class Report:
    """Each run owns a new file, so parallel validations never interleave records."""

    def __init__(self, folder: Path, stage: str, case: str, *, model: str = "none", retry: str = "none",
                 digests: dict[str, str] | None = None):
        self.run = uuid4().hex
        self.info = dict(stage=_label(stage), case=_label(case), model=_label(model), retryOf=_label(retry),
                         run=self.run, commit=_source(), system=platform.system(), arch=platform.machine(),
                         python=platform.python_version())
        self.digests = {}
        for key, value in (digests or {}).items():
            if not _DIGEST.fullmatch(value):
                raise ValueError("Invalid SHA-256")
            self.digests[_label(key)] = value
        self.folder = Path(folder)
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = self.folder / f"{self.run}.jsonl"
        self._start = time.monotonic()
        self._file = None

    def event(self, step: str, *, digests: dict[str, str] | None = None, **metrics: float | int | bool):
        if not self._file:
            raise RuntimeError("Validation run is closed")
        if any(not _DIGEST.fullmatch(d) or not _LABEL.fullmatch(k) for k, d in (digests or {}).items()):
            raise ValueError("Expected only digest identities")
        for key, value in metrics.items():
            _label(key)
            if type(value) not in (bool, int, float) or not math.isfinite(value):
                raise ValueError("Metrics must be finite numbers or flags")
        data = dict(**self.info, at=_now(), elapsed=round(time.monotonic() - self._start, 4), step=_label(step),
                    digests={**self.digests, **(digests or {})}, metrics=metrics)
        self._file.write(json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
        self._file.flush()

    @contextmanager
    def recording(self) -> Iterator[Report]:
        with self.path.open("x", encoding="utf-8") as stream:
            self._file = stream
            try:
                self.event("started")
                yield self
            except BaseException as exc:
                self.event("failed", **{type(exc).__name__: True})
                raise
            else:
                self.event("passed")
            finally:
                self._file = None


def summary(folder: Path) -> str:
    rows = []
    for path in folder.glob("*.jsonl"):
        if not re.fullmatch("[0-9a-f]{32}", path.stem) or path.is_symlink():
            continue
        latest = None
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n"):
                    latest = json.loads(line)
        if latest and latest["run"] == path.stem:
            rows.append(latest)
    text = ["# 验收运行记录", "", "| UTC 时间 | 阶段 | 用例 | 模型 | 运行编号 | 用时（秒） | 结果 |",
            "|---|---|---|---|---|---:|---|"]
    for row in sorted(rows, key=lambda item: item["at"]):
        status = {"passed": "通过", "failed": "失败"}.get(row["step"], "未完成")
        text.append("| {at} | {stage} | {case} | {model} | {run} | {elapsed} | ".format(**row) + status + " |")
    if any(row["case"] in ("comparison-functional", "comparison-minimum-functional") for row in rows):
        text.extend(["", "功能采样（-functional）未执行恰好 512 段的持续推理、30 分钟驻留补时和 8 小时定时压力测试。"])
    return "\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--stage")
    parser.add_argument("--case")
    parser.add_argument("--model", default="none")
    parser.add_argument("--retry", default="none")
    parser.add_argument("--package", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.summary:
        print(summary(args.reports), end="")
        return 0
    if not args.stage or not args.case or len(args.command) < 2 or args.command[0] != "--":
        parser.error("Pass --stage Sx --case ID -- COMMAND ...")
    digests = {}
    if args.model != "none":
        digests["preset"] = digest_file(_ROOT / "configure" / (_label(args.model) + ".ini"))
    if args.package:
        digests["package"] = digest_file(args.package)
    report = Report(args.reports, args.stage, args.case, model=args.model, retry=args.retry, digests=digests)
    print(f"Validation run {report.run}", flush=True)
    try:
        with report.recording():
            exit_code = subprocess.run(args.command[1:]).returncode
            report.event("exit", code=exit_code)
            if exit_code:
                raise SystemExit(exit_code)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
