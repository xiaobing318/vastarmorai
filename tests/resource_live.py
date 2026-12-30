"""Exercise a real preset and the authenticated resources page on a private checkout or verified package."""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import secrets
import signal
import sys
import threading
import time
from unittest.mock import patch

import httpx

from scripts.package_validation import verified_bundle
from tests import materials_installed as installed, materials_live, model_presets, resource_live_metrics as metrics
from tests.validation_report import Report, digest_file
from vastarmorai_service_manager.admin_auth import API_PATH


async def _request(url: str, model: str, key: str, marker: str, tokens: int = 1800) -> metrics.Stream:
    prompt = f"按行列出从 1 到 1000 的整数和它们的平方。测试编号 {marker}。"
    async with (asyncio.timeout(180) as deadline,
                httpx.AsyncClient(base_url=url, headers={"Authorization": f"Bearer {key}"}, trust_env=False,
                                  timeout=180) as chat):
        started = time.monotonic()
        wall = time.time()
        first = last = None
        frames = 0
        saw_done = False
        async with chat.stream("POST", "/v1/chat/completions", json={
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": tokens, "temperature": 0, "stream": True,
        }) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if asyncio.get_running_loop().time() >= deadline.when():
                    raise TimeoutError("流式请求超时")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                assert not saw_done, "Unexpected SSE data after completion"
                if data == "[DONE]":
                    # Consume the HTTP tail too. Closing after the SSE sentinel can
                    # race the final chunk and be reported as a client disconnect.
                    saw_done = True
                    continue
                row = json.loads(data)
                delta = row["choices"][0].get("delta") if row.get("choices") else None
                if delta and any(isinstance(delta.get(field), str) and delta[field].strip()
                                 for field in ("reasoning_content", "content")):
                    frames += 1
                    last = time.monotonic() - started
                    if first is None:
                        first = last
        assert first is not None and last is not None and saw_done
        elapsed = time.monotonic() - started
        if asyncio.get_running_loop().time() >= deadline.when():
            raise TimeoutError("流式响应尾部超时")
        if abs(time.time() - wall - elapsed) > .05:
            raise metrics.InsufficientData("系统时钟变化，无法对齐本次日志")
        return metrics.Stream(wall + first, wall + last, wall + elapsed, frames, first * 1000, elapsed * 1000)


def _main_rows(samples, name):
    for sample in samples:
        for row in sample["models"]:
            if row["role"] == "main" and row["name"] == name:
                yield row


def _encoder(sample):
    return next((row for row in sample["models"] if row["role"] == "embedding"), {})


def _check_encoder(client, model: str, directory: Path, run):
    """Measure one text request against both the private counter and the shared public sample."""
    from vastarmorai_mcp_materials.config import EmbeddingSettings
    from vastarmorai_mcp_materials.embedding_client import request_embeddings, request_metrics, request_slots
    from vastarmorai_mcp_materials.retrieval import query_prompt
    from vastarmorai_service_manager import state

    def idle(report, _):
        row = _encoder(report["samples"][-1])
        return (row.get("status") == "loaded" and row.get("liveActive") == row.get("liveUsed") == 0
                and row.get("promptTps") == 0 and time.time() - row["at"] < 1)

    _, sample, _ = _wait(client, model, idle, timeout=240)
    baseline = _encoder(sample)
    settings = EmbeddingSettings(**state.read_json(directory / "materials-embedding.json"))
    assert settings.model == baseline["name"] == model_presets.EMBEDDING
    assert Path(settings.api_key_file).parent == directory
    assert baseline["slots"] == 8 and baseline["context"] == 32768
    native = request_slots(settings, timeout=1)
    assert len(native) == baseline["slots"] and not any(row["is_processing"] for row in native)

    def counter():
        values = re.findall(r"^llamacpp:prompt_tokens_total ([0-9]+)$", request_metrics(settings), re.M)
        assert len(values) == 1
        return int(values[0])

    previous = counter()
    marker = secrets.token_hex(8)
    started = time.monotonic()
    vector, = request_embeddings(settings, [query_prompt("显卡监控 " + marker, settings)],
                                 timeout=settings.background_timeout_seconds)
    elapsed = time.monotonic() - started
    assert len(vector) == settings.dimensions
    delta = counter() - previous
    assert delta > 0
    report, sample, _ = _wait(client, model, lambda report, _: (
        (_encoder(report["samples"][-1]).get("at") or 0) > baseline["at"]), timeout=15)
    latest = _encoder(sample)
    assert latest["generation"] == baseline["generation"] and latest["promptTps"] > 0
    assert latest.get("generationTps") is None and latest.get("liveGenerationTps") is None
    assert marker not in json.dumps(report)
    observed = latest["promptTps"] * (latest["at"] - baseline["at"])
    assert abs(observed - delta) < .1, (observed, delta)
    run.event("encoder", seconds=elapsed, tokens=delta, observedTokens=observed,
              inputTps=latest["promptTps"], slots=baseline["slots"], context=baseline["context"])
    print(f"Encoder request {elapsed:.3f}s, {delta} tokens, {latest['promptTps']:.3f} tok/s", flush=True)


@dataclass
class _EncoderWindow:
    """Require a continuous, correctly switched embedding series through the end of a stream."""

    generation: str
    enabled: bool
    end: float = 0
    samples: int = 0
    metrics_at: float = 0
    slots_at: float = 0
    metrics_reads: int = 0
    slot_reads: int = 0

    def check(self, sample: dict) -> None:
        now = sample["at"]
        assert not self.samples or 0 < now - self.end <= 1.5, "资源样本时间中断"
        rows = [row for row in sample["models"] if row["role"] == "embedding"]
        assert len(rows) == 1, "对照期间嵌入模型缺失或重复"
        row = rows[0]
        assert row["name"] == model_presets.EMBEDDING and row.get("generation") == self.generation
        assert row["status"] == "loaded" and 0 <= now - row["statusAt"] <= 15
        if self.enabled:
            assert row.get("liveStatus") in ("live", "partial")
            assert row.get("liveIntervalMs") == 500, "对照启用时嵌入槽位采样周期必须为 500 毫秒"
            assert row.get("liveAt") and row.get("at"), "对照启用时嵌入观测缺失"
            assert self.metrics_at <= row["at"] <= now <= row["at"] + 7.5
            assert self.slots_at <= row["liveAt"] <= now <= row["liveAt"] + 1.5
            self.metrics_reads += int(row["at"] > self.metrics_at)
            self.slot_reads += int(row["liveAt"] > self.slots_at)
            self.metrics_at, self.slots_at = row["at"], row["liveAt"]
        else:
            assert row.get("liveStatus") == "unverified" and all(
                row.get(key) is None for key in ("liveAt", "at", "liveUsed", "liveActive", "promptTps", "livePromptTps")
            ), "对照停用时仍有嵌入观测"
        self.end = now
        self.samples += 1


async def _observe(client, cursor, gateway, model, key, marker, tokens, encoder: _EncoderWindow | None = None):
    # Keep the SSE deadline on the event loop even if a synchronous admin read stalls.
    task = asyncio.create_task(_request(gateway, model, key, marker, tokens))
    rows = []

    async def poll(*, tail=False):
        nonlocal cursor
        reply = await asyncio.to_thread(client.get, API_PATH + "/resources", params={"cursor": cursor}, timeout=3)
        seen = time.time()
        snap = reply.raise_for_status().json()
        assert marker not in json.dumps(snap) and snap["intervalSeconds"] == .5 and not snap["stale"]
        cursor = snap["cursor"]
        if encoder is not None:
            assert not snap["reset"], "对照期间资源历史游标重置"
            for sample in snap["samples"]:
                encoder.check(sample)
        if not tail:
            rows.extend((seen, row) for row in _main_rows(snap["samples"], model))

    try:
        await asyncio.sleep(0)
        while not task.done():
            due = time.monotonic() + .5
            await poll()
            await asyncio.wait({task}, timeout=max(0, due - time.monotonic()))
        stream = await task
        if encoder is not None:
            # A last delta can arrive just after the SSE sentinel. Never use
            # these post-stream reads to improve chat throughput coverage.
            async with asyncio.timeout(3):
                while encoder.end < stream.completed:
                    await asyncio.sleep(.1)
                    await poll(tail=True)
        return stream, rows
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def _run_observation(*args):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_observe(*args))

    # Synchronous Playwright owns the caller's event loop. Keep the SSE task and
    # its cancellation on a separate loop without moving the browser off its thread.
    interrupted = threading.Event()

    async def watch():
        task = asyncio.create_task(_observe(*args))
        try:
            while not interrupted.is_set():
                done, _ = await asyncio.wait({task}, timeout=.1)
                if done:
                    return task.result()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            return pool.submit(lambda: asyncio.run(watch())).result()
        finally:
            interrupted.set()


def _wait(client: httpx.Client, model: str, predicate, *, timeout: int = 65):
    deadline = time.monotonic() + timeout
    while True:
        reply = client.get(API_PATH + "/resources").raise_for_status()
        assert reply.headers.get("cache-control") == "no-store"
        report = reply.json()
        assert len(report["samples"]) <= 6000 and len(report["requests"]) <= 20
        if report["samples"] and not report["stale"]:
            current = report["samples"][-1]
            row = next(_main_rows([current], model), None)
            if row and row["status"] == "loaded" and predicate(report, row):
                return report, current, row
        if time.monotonic() >= deadline:
            latest = report["samples"][-1]["models"] if report["samples"] else []
            states = [(item["role"], item["name"], item["status"]) for item in latest]
            outcomes = [(r["route"], r["outcome"], r["status"]) for r in report["requests"]]
            series = _main_rows(report["samples"], model)
            rates = [r.get("generationTps") for r in series if r.get("generationTps") is not None]
            raise TimeoutError(f"未等到预期资源样本 {states}，请求摘要 {outcomes}，"
                               f"有效生成窗口 {len(rates)}，峰值 {max(rates, default=None)}")
        time.sleep(.5)


def _history(client, pause, name, initial, run):
    """Check the selected window and its eviction while any open tabs keep polling."""
    first = initial["samples"][0]["at"]
    window = initial["windowMinutes"] * 60
    interval = initial["intervalSeconds"]
    expiry = first + window
    deadline = time.monotonic() + window + 60
    maximum, largest = 0, 0.0
    while time.monotonic() < deadline:
        report = client.get(API_PATH + "/resources").raise_for_status().json()
        assert not report["stale"] and not report["requestsStale"] and not report["servicesStale"]
        samples = report["samples"]
        timestamps = [item["at"] for item in samples]
        assert 1 <= len(samples) <= 6000 and timestamps[-1] - timestamps[0] < window
        assert all(left < right for left, right in zip(timestamps, timestamps[1:]))
        assert any(row["status"] == "loaded" for row in _main_rows(samples[-1:], name))
        maximum = max(maximum, len(samples))
        largest = max(largest, max((b - a for a, b in zip(timestamps, timestamps[1:])), default=0))
        if timestamps[-1] >= expiry + 10:
            assert first < timestamps[0] and maximum >= .99 * window / interval
            assert largest < 15
            run.event("history", samples=maximum, longestIntervalSec=round(largest, 3),
                      seconds=round(timestamps[-1] - first, 3), evicted=True)
            print(f"Observed {maximum} samples and eviction, longest gap {largest:.3f}s", flush=True)
            return
        pause()
    raise TimeoutError("未观察到所选监视窗口的资源趋势轮转")


@contextmanager
def _view(args, client, password, run):
    if args.api_only:
        yield lambda: time.sleep(5)
        return

    from playwright.sync_api import expect, sync_playwright
    from scripts.chrome import chrome_workspace, find_chrome

    with chrome_workspace() as chrome_env, sync_playwright() as playwright:
        with playwright.chromium.launch(executable_path=str(find_chrome().path), chromium_sandbox=True,
                                       env=chrome_env, args=["--disable-gpu"]) as browser:
            session = browser.new_context(viewport={"width": 1430, "height": 990})
            page = session.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(type(error).__name__))
            page.goto(str(client.base_url))
            field = page.locator('input[autocomplete=current-password]')
            field.fill(password)
            field.press("Enter")
            tab = re.compile(r"^(资源监控|Resources)$")
            page.get_by_role("tab", name=tab).click()
            title = re.compile(r"^(主模型|Main model) · " + re.escape(args.model) + "$")
            expect(page.get_by_role("heading", name=title)).to_be_visible(timeout=15_000)
            other = session.new_page()
            other.goto(str(client.base_url))
            other.get_by_role("tab", name=tab).click()
            expect(other.locator(".res-requests")).to_be_visible()
            yield lambda: page.wait_for_timeout(5000)
            expect(page.locator(".res-requests tbody tr").first).to_be_visible(timeout=14_000)
            for width in (1430, 390):
                page.set_viewport_size({"width": width, "height": 950})
                page.wait_for_function("document.documentElement.scrollWidth <= innerWidth + 1", timeout=5000)
                if args.screenshots:
                    page.screenshot(path=str(run.folder / f"{run.run}-{width}.png"), full_page=True)
            assert not errors


@contextmanager
def _source_control(root):
    """Only the isolated source supervisor sees this fixture. It cannot alter the DEB."""
    control = root / "control"
    control.mkdir(mode=0o700)
    disabled = control / "disabled"
    (control / "sitecustomize.py").write_text("""
import sys
from pathlib import Path

if sys.argv[1:2] == ["_supervisor"]:
    from vastarmorai_service_manager.analytics_sampler import UsageSampler
    original = UsageSampler.resource_models
    observe = UsageSampler._sample_embedding
    switch = Path(__file__).with_name("disabled")

    def read(sampler):
        if not sampler.stopping.is_set():
            sampler.live.configure(None if switch.exists() else 500)
        return original(sampler)

    async def sample(sampler):
        if switch.exists():
            sampler.live.embedding(None, 0)
        else:
            await observe(sampler)

    UsageSampler.resource_models = read
    UsageSampler._sample_embedding = sample
    switch.with_name("installed").touch()
""", encoding="utf-8")
    environment = model_presets.environment

    def private(profile):
        return environment(profile) | {"PYTHONPATH": str(control)}

    with patch.object(model_presets, "environment", private):
        yield disabled


def _pairs(args, client, gateway, key, marker, run, log, disabled):
    """Hold the worker, prompt, preset and polling loop constant across the six measured streams."""
    assert disabled.with_name("installed").is_file(), "未载入隔离的观测对照夹具"
    generations = set()
    encoders = set()

    def measure(enabled, pair, tokens):
        if enabled:
            disabled.unlink(missing_ok=True)
        else:
            disabled.touch()
        changed = time.time()

        def applied(report, row):
            if report["samples"][-1]["at"] < changed + 1:
                return False
            if getattr(args, "hybrid", False):
                encoder = _encoder(report["samples"][-1])
                if encoder.get("status") != "loaded":
                    return False
                if enabled:
                    if (encoder.get("liveAt") or 0) <= changed or (encoder.get("at") or 0) <= changed:
                        return False
                elif encoder.get("at") is not None or encoder.get("liveAt") is not None:
                    return False
                encoders.add(encoder["generation"])
                assert len(encoders) == 1 and all(encoders), "嵌入进程代次在对照期间改变"
            if enabled:
                return (row.get("liveAt") or 0) > changed and row.get("liveActive") == 0
            return row.get("liveStatus") == "waiting" and row.get("liveAt") is None

        ready, sample, loaded = _wait(client, args.model, applied, timeout=15)
        window = None
        if getattr(args, "hybrid", False):
            window = _EncoderWindow(next(iter(encoders)), enabled)
            window.check(sample)
        stream, samples = _run_observation(client, ready["cursor"], gateway, args.model, key, marker, tokens,
                                           *([window] if window else []))
        if window:
            assert window.end >= stream.completed
            run.event("encoder-window", pair=pair, enabled=enabled, samples=window.samples,
                      metricsReads=window.metrics_reads, slotReads=window.slot_reads)
        generations.add(loaded.get("generation"))
        generations.update(row.get("generation") for _, row in samples)
        assert len(generations) == 1 and all(generations), "对照期间模型代次改变或缺失"
        reads = [row for seen, row in samples if stream.stable <= seen <= stream.last]
        assert reads and all(row["status"] == "loaded" for row in reads)
        if enabled:
            metrics.observed(stream, samples, run)
        else:
            assert all(row.get("liveStatus") == "waiting" and row.get("liveAt") is None
                       and row.get("liveGenerationTps") is None for row in reads)
        native = metrics.timings(log, stream)
        rate = metrics.steady_rate(stream, native)
        run.event("throughput", pair=pair, enabled=enabled, stableTps=rate, tokens=tokens,
                  stableSeconds=stream.last - stream.stable, prints=len(native))
        print(f"pair={pair} enabled={enabled} stableTps={rate:.3f}", flush=True)
        return rate

    for attempt, warmup in enumerate((800, 1800), start=1):
        try:
            rate = measure(True, 0, warmup)
            # Target 25 stable seconds after the initial two seconds. Choose
            # once from the warmup and keep all six measured streams identical.
            tokens = max(128, round(rate * (27 if attempt == 1 else 45)))
            pairs = []
            for pair in range(1, 4):
                order = (True, False) if pair % 2 else (False, True)
                speeds = {enabled: measure(enabled, pair, tokens) for enabled in order}
                pairs.append((speeds[True], speeds[False]))
            return metrics.compare(pairs, run)
        except metrics.InsufficientData:
            run.event("insufficient", attempt=attempt)
            if attempt == 2:
                raise


def _check_stream(client, gateway, model, key, marker, run, log, initial):
    for attempt, tokens in enumerate((1800, 3600), start=1):
        try:
            stream, samples = _run_observation(client, initial["cursor"], gateway, model, key, marker, tokens)
            run.event("stream", attempt=attempt, frames=stream.frames,
                      firstMs=stream.first_ms, streamMs=stream.stream_ms)
            stable = metrics.observed(stream, samples, run)
            # Wait through a complete settlement interval. No post-stream response contributes
            # to the coverage, first positive rate, growth or accuracy checks.
            report, current, _ = _wait(client, model, lambda r, m:
                (m.get("liveAt") or 0) > stream.completed + 6 and any(
                    req["route"] == "llama_completion" and req["outcome"] == "complete"
                    and req["status"] == 200 and req["at"] >= stream.first - stream.first_ms / 1000
                    for req in r["requests"]))
            metrics.released(stream, list(_main_rows(report["samples"], model)), run)
            metrics.accuracy(stable, metrics.timings(log, stream), run)
            return report, current, stream
        except metrics.InsufficientData:
            run.event("insufficient", attempt=attempt)
            if attempt == 2:
                raise
            initial, _, _ = _wait(client, model, lambda r, m: m.get("liveActive") == 0)


def _exercise(args, client, gateway, password, key, run, log, disabled=None):
    initial, sample, row = _wait(client, args.model, lambda report, m: not report["requestsStale"])
    settings = model_presets.expected(model_presets.reference(args.model), args.models_root, args.model)
    for src, dst in (("ctx-size", "context"), ("parallel", "slots")):
        if src in settings:
            assert row[dst] == int(settings[src]), (dst, row[dst], settings[src])
    cards = {gpu["pci"] for gpu in sample["gpus"]}
    assert len(cards) == len(sample["gpus"])
    if args.gpus is not None:
        assert len(cards) == args.gpus
    assert all(gpu["vramTotal"] and gpu["vramUsed"] is not None for gpu in sample["gpus"])
    assert not initial["servicesStale"] and initial["services"]
    run.event("loaded", gpus=len(cards), volumes=len(sample["volumes"]), logicalCpus=sample["logicalCpus"],
              startupSamples=len(initial["samples"]))
    print(f"Loaded {args.model}, {len(cards)} GPUs, {row['context']} context, {row['slots']} slots", flush=True)
    assert initial["intervalSeconds"] == .5
    marker = secrets.token_hex(16)
    if disabled is not None:
        return _pairs(args, client, gateway, key, marker, run, log, disabled)
    with _view(args, client, password, run) as pause:
        before = sample["at"]
        report, sample, stream = _check_stream(client, gateway, args.model, key, marker, run, log, initial)
        text = json.dumps(report)
        for secret in (marker, key, password, str(args.models_root), str(args.llama_install)):
            assert secret not in text
        assert sample["at"] > before
        if args.history:
            _history(client, pause, args.model, initial, run)
    run.event("resources", browser=not args.api_only, sampleCount=len(report["samples"]),
              requests=len(report["requests"]),
              elapsedWindows=round((sample["at"] - before) / report["intervalSeconds"], 2))
    print(json.dumps({"frames": stream.frames, "streamMs": stream.stream_ms, "samples": len(report["samples"]),
                      "requests": len(report["requests"]), "gpus": len(sample["gpus"])}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_presets.arguments(parser)
    parser.add_argument("--llama-install", required=True, type=Path)
    parser.add_argument("--models-root", required=True, type=Path)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--reports", required=True, type=Path)
    parser.add_argument("--retry", default="none")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--screenshots", action="store_true")
    mode.add_argument("--api-only", action="store_true", help="Run resource and model checks without a browser")
    parser.add_argument("--history", action="store_true", help="Observe a complete configured rolling window")
    parser.add_argument("--compare-live", action="store_true", help="Three paired source-only observation controls")
    parser.add_argument("--gpus", type=int)
    parser.add_argument("--main-only", dest="hybrid", action="store_false",
                        help="Disable the embedding service for the single-role baseline")
    parser.set_defaults(model="Qwen3.8-27B", materials_only=True, hybrid=True, full_update=False,
                        latency=False, context=None)
    args = parser.parse_args()
    if bool(args.package) != bool(args.sha256):
        parser.error("Use --package and --sha256 together")
    if args.compare_live and (args.package or args.history or not args.api_only or sys.platform != "linux"):
        parser.error("--compare-live requires a Linux source checkout and --api-only without a package or --history")
    if not __debug__:
        parser.error("Live checks require assertions")
    model_presets.preflight(parser, args)

    def interrupt(sig, _frame):
        raise SystemExit(128 + sig)

    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)):
        signal.signal(sig, interrupt)
    stamp = {"preset": digest_file(model_presets.reference(args.model))}
    if args.package:
        stamp["package"] = args.sha256
    case = "resources-compare" if args.compare_live else "resources-live"
    run = Report(args.reports, "S1", case, model=args.model, digests=stamp, retry=args.retry)
    print("Run", run.run, flush=True)
    with run.recording(), ExitStack() as stack:
        root = stack.enter_context(installed.workspace(args.work_root, "resources-live-"))
        binary = "vastarmorai-cli.exe" if os.name == "nt" else "vastarmorai-cli"
        cli = Path(sys.executable).parent / binary
        if args.package:
            bundle = stack.enter_context(verified_bundle(args.package, args.sha256, work_root=root))
            if os.name == "nt":
                cli = bundle / binary
            else:
                from scripts.linux_package import stage_test_launchers

                stage_test_launchers(bundle, (bundle / "VERSION.txt").read_text().strip())
                cli = bundle / "bin" / binary
        disabled = stack.enter_context(_source_control(root)) if args.compare_live else None
        if args.hybrid:
            # Isolate the short-request counter and paired streams from indexing
            # the built-in documents. The production idle threshold is untouched.
            stack.enter_context(patch.object(installed.materials_latency, "IDLE_SECONDS", 3600))
        key = secrets.token_hex(16)
        with installed.deployment(cli, root / "service", args, None, key=key) as (client, gateway, db, password):
            directory, runtime = materials_live._runtime(db, gateway)
            if args.hybrid:
                _check_encoder(client, args.model, directory / runtime["runId"], run)
            log = root / "service/home/state/logs" / runtime["runId"] / "llama.log"
            _exercise(args, client, gateway, password, key, run, log, disabled)


if __name__ == "__main__":
    main()
