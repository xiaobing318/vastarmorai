"""Exercise a real preset and the authenticated resources page on a private checkout or verified package."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import re
import secrets
import sys
import time

import httpx

from scripts.package_validation import verified_bundle
from tests import materials_installed as installed, model_presets
from tests.validation_report import Report, digest_file
from vastarmorai_service_manager.admin_auth import API_PATH


def _request(url: str, model: str, key: str, marker: str) -> dict:
    prompt = f"按行列出从 1 到 1000 的整数和它们的平方。测试编号 {marker}。"
    with httpx.Client(base_url=url, headers={"Authorization": f"Bearer {key}"}, timeout=180, trust_env=False) as chat:
        started = time.monotonic()
        first = None
        frames = 0
        saw_done = False
        with chat.stream("POST", "/v1/chat/completions", json={
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1800, "temperature": 0, "stream": True,
        }) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    # Consume the HTTP tail too. Closing after the SSE sentinel can
                    # race the final chunk and be reported as a client disconnect.
                    saw_done = True
                    continue
                assert not saw_done, "Unexpected SSE data after completion"
                row = json.loads(data)
                if row.get("choices") and row["choices"][0].get("delta"):
                    frames += 1
                    if first is None:
                        first = time.monotonic()
        assert first is not None and frames and saw_done
        return {"frames": frames, "firstMs": round(1000 * (first - started), 1),
                "streamMs": round(1000 * (time.monotonic() - started), 1)}


def _main_rows(samples, name):
    for sample in samples:
        for row in sample["models"]:
            if row["role"] == "main" and row["name"] == name:
                yield row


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


def _exercise(args, client, gateway, password, key, run):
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
    marker = secrets.token_hex(16)
    with _view(args, client, password, run) as pause:
        before = sample["at"]
        with ThreadPoolExecutor(max_workers=1) as pool:
            request = pool.submit(_request, gateway, args.model, key, marker)
            cursor = initial["cursor"]
            while not request.done():
                snap = client.get(API_PATH + "/resources", params={"cursor": cursor}).raise_for_status().json()
                cursor = snap["cursor"]
                assert marker not in json.dumps(snap)
                time.sleep(.5)
            stream = request.result()
        # Model throughput and host metrics have independent sampling clocks.
        # Check by the underlying metric timestamp, including the sample published
        # immediately after completion. The counter only settles on slot release.
        report, sample, row = _wait(client, args.model, lambda r, m:
            r["samples"][-1]["at"] > before and any(
                item["at"] >= before and (item.get("generationTps") or 0) > 0
                for item in _main_rows(r["samples"], args.model)) and any(
                req["route"] == "llama_completion" and req["outcome"] == "complete"
                and req["status"] == 200 for req in r["requests"]))
        series = [item for item in _main_rows(report["samples"], args.model) if item["at"] >= before]
        busy = any(item.get("active") for item in series)
        run.event("stream", **stream, observedBusy=busy,
                  peakWindowTps=max(item.get("generationTps") or 0 for item in series))
        if stream["streamMs"] > 15000:
            assert busy, "长请求跨越多个窗口，但未采到活跃请求"
        text = json.dumps(report)
        for secret in (marker, key, password, str(args.models_root), str(args.llama_install)):
            assert secret not in text
        assert sample["at"] > before
        if args.history:
            _history(client, pause, args.model, initial, run)
    run.event("resources", browser=not args.api_only, sampleCount=len(report["samples"]),
              requests=len(report["requests"]),
              elapsedWindows=round((sample["at"] - before) / report["intervalSeconds"], 2))
    print(json.dumps({**stream, "observedBusy": busy, "samples": len(report["samples"]),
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
    parser.add_argument("--gpus", type=int)
    parser.set_defaults(materials_only=True, hybrid=True, full_update=False, latency=False, context=None)
    args = parser.parse_args()
    if bool(args.package) != bool(args.sha256):
        parser.error("Use --package and --sha256 together")
    model_presets.preflight(parser, args)
    stamp = {"preset": digest_file(model_presets.reference(args.model))}
    if args.package:
        stamp["package"] = args.sha256
    run = Report(args.reports, "S1", "resources-live", model=args.model, digests=stamp, retry=args.retry)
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
        key = secrets.token_hex(16)
        with installed.deployment(cli, root / "service", args, None, key=key) as (client, gateway, db, password):
            _exercise(args, client, gateway, password, key, run)


if __name__ == "__main__":
    main()
