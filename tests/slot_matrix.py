"""Run the fixed 24 isolated profiles and compare the medians of three mixed totals.

Use python -B -m tests.slot_matrix --cli PATH --llama-install DIR --models-root DIR
--output NEW_DIRECTORY. Only measurements and their manifest survive shutdown.
"""
from __future__ import annotations

from argparse import Namespace
from contextlib import ExitStack
from hashlib import sha256
import math
from pathlib import Path
import re
import signal
from statistics import median
import sys

from tests import model_presets, slot_live as live


CASES = ("official", "batch", "separate", "images")
SOURCES = (live.REFERENCE, "candidate")
ROUNDS = (1, 2, 3)


def _inputs(parent):
    with live.installed.workspace(parent, "knowledge-live-") as root:
        seed = live._official_snapshot(root)
        digests = {"official": live._official_digest(seed)}
    prepared = dict(official=[], batch=[live._files(1, 48)], separate=[live._files(i, 1) for i in range(1, 49)],
                    images=[live._files(1, 48, images=True)])
    for case in CASES[1:]:
        entries = {(f"隔离样本{i:03d}", name): sha256(data).hexdigest()
                   for i, batch in enumerate(prepared[case], 1) for name, data in batch.items()}
        if len(entries) != 48 or len(set(entries.values())) != 48:
            raise ValueError("每个固定场景需要 48 个独立原件")
        digests[case] = live._input_digest(entries)
    return prepared, digests


def _environment(args):
    """Detect worktree, engine, model, projector, template or GPU changes between profiles."""
    project = live.installed.smoke.PROJECT
    digest = sha256()
    for path in sorted((project / "src").rglob("*.py")):
        digest.update(str(path.relative_to(project)).encode() + b"\0" + sha256(path.read_bytes()).digest())
    for filename in ("vastarmorai.json", "tests/slot_live.py", "tests/slot_matrix.py", "tests/vision_index_probe.py",
                     "tests/materials_installed.py"):
        digest.update(sha256((project / filename).read_bytes()).digest())
    weights = {}
    for name in (args.model, model_presets.EMBEDDING):
        source = model_presets.reference(name)
        digest.update(sha256(source.read_bytes()).digest())
        if name == model_presets.EMBEDDING:
            digest.update(sha256(source.with_suffix(".embedding.json").read_bytes()).digest())
        settings = model_presets.expected(source, args.models_root, name)
        for field in ("model", "mmproj"):
            for path in model_presets._weights(Path(settings[field])):
                st = path.stat()
                weights[path.name] = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    cards = {p.parent.resolve().name: int(p.read_text())
             for p in Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_total")}
    return dict(sourceSha256=digest.hexdigest(), weights=weights, cards=cards,
                engineSha256=sha256((args.llama_install / "bin/llama-server").read_bytes()).hexdigest())


def _embedding_six(index, doc):
    generation = index.get("generation")
    if generation and generation == doc.get("embeddingGeneration"):
        for source, witnesses in (("seed", index.get("witnesses", [])), ("documents", doc["embeddingWitnesses"])):
            if (len(witnesses) == 6 and live._same_embedding_worker(witnesses, generation)
                    and len(live.peak(witnesses)) == 6):
                return source
    return None


def _summary(trials, digests):
    """Never discard a failed, extra, missing or incomparable trial."""
    if len(trials) != len(ROUNDS) * len(CASES) * len(SOURCES):
        raise ValueError("混合工作量轮次不完整")
    signatures, by_case, totals, seen = {}, {}, {}, set()
    differences = set()
    profiles = []
    for turn in ROUNDS:
        for side in SOURCES:
            seconds = []
            for case in CASES:
                item = trials[len(seen)]
                run, doc = item["run"], item["documents"]
                query = doc.get("search", {})
                for role in ("main", "embedding"):
                    profile = item["presets"].get(role, {})
                    threads, cpus = profile.get("threadpoolThreads"), profile.get("allowedCpus")
                    if (type(threads) is not int or threads < 1 or not cpus
                            or any(type(cpu) is not int or cpu < 0 for cpu in cpus) or sorted(set(cpus)) != cpus):
                        raise ValueError(f"{role} 线程池或可用 CPU 证据不完整")
                if (run in seen or (item["round"], item["source"], item["case"]) != (turn, side, case)
                        or not doc["complete"] or doc["submitted"] != 48 or len(doc["scope"]) != 48
                        or doc["inputSha256"] != digests[case] or not math.isfinite(doc["seconds"])
                        or doc["seconds"] <= 0
                        or any(not re.fullmatch("[0-9a-f]{64}", row.get(key, ""))
                               for row in doc["scope"].values() for key in ("membership", "decisions"))
                        or query.get("scoring") != "scored" or not query.get("hit") or not query.get("calls")
                        or any(not call["returnedMatches"] or not call["scored"] for call in query["calls"])):
                    raise ValueError("原件、轮次、完成状态或真实评分命中不符")
                seen.add(run)
                if side == "candidate":
                    generation = item["index"].get("generation")
                    same_worker = generation == doc.get("embeddingGeneration") and live._same_embedding_worker([], generation)
                    profiles.append(dict(run=run, case=case, round=turn, mainPeak=len(doc["mainWitnesses"]),
                                         embeddingPeak=len(doc["embeddingWitnesses"]),
                                         embeddingSixSource=_embedding_six(item["index"], doc),
                                         seedPeak=item["index"]["peak"], seedBatchMax=item["index"]["batchMax"],
                                         documentSixInputBatch=doc.get("sixInputBatch") if same_worker else None,
                                         jointNs=(doc["jointWitness"] or {}).get("minimumNs"),
                                         resourceWaitObserved=any(step["snapshot"].get("mode") == "rotation"
                                                                  and step["snapshot"].get("reason") == "resource"
                                                                  for step in doc.get("jointProgress", [])),
                                         committed=doc["committed"]))
                signature = dict(presets=item["presets"], warmup=item["index"]["items"], scope=doc["scope"],
                                 vectors=doc["vectors"], rpm=doc.get("queryRpm"))
                first = signatures.setdefault(case, signature)
                differences.update(f"{case}.{k}" for k, v in signature.items() if first[k] != v)
                seconds.append(doc["seconds"])
                by_case.setdefault(case, {}).setdefault(side, []).append(doc["seconds"])
            totals.setdefault(side, []).append(sum(seconds))
    medians = {side: median(times) for side, times in totals.items()}
    control, candidate = (medians[side] for side in SOURCES)
    for row in by_case.values():
        row["medianDeltaSeconds"] = median(row["candidate"]) - median(row[live.REFERENCE])
    evidence = dict(mainSix=[r["run"] for r in profiles if r["mainPeak"] == 6],
                    embeddingSix=[r["run"] for r in profiles if r["embeddingSixSource"]],
                    embeddingSixInputs=[r["run"] for r in profiles
                                        if r["seedBatchMax"] == 6 or r["documentSixInputBatch"]],
                    jointWitness=[r["run"] for r in profiles if r["jointNs"] and r["jointNs"] > 0])
    missing = [name for name, runs in evidence.items() if not runs]
    return dict(totals=totals, medianSeconds=medians, scenarios=by_case, differences=sorted(differences),
                improvementPercent=None if differences else 100 * (control - candidate) / control,
                efficiencyPassed=not differences and candidate < control,
                functionalEvidence=dict(profiles=profiles, observed=evidence, missing=missing,
                                        status="incomplete" if missing else "requiresIndependentChecks",
                                        externalChecks=["foreground", "mixed-chat", "semantic", "mixed-search",
                                                        "resource-rotation", "recovery"]))


def _run(args):
    prepared, digests = _inputs(args.work_root)
    environment = _environment(args)
    live._save(args.output, "matrix", "inputs", dict(
        environment=environment, inputSha256=digests, sources=SOURCES, cases=CASES, rounds=ROUNDS,
        eligibility="当前修订的已审公开证据，图像另需有效审图许可，不人工放行或补样",
        readback=dict(official="AboutVASTARMOR DIY", batch="1200 RPM", separate="1200 RPM",
                      images="按原件编号选首个已核验转速且兼有图文向量的样本，期望转速为 1200 + 10 × 零基编号 RPM")))
    trials = []
    for turn in ROUNDS:
        for side in SOURCES:
            for case in CASES:
                if _environment(args) != environment:
                    raise ValueError("混合工作量运行期间代码、硬件或模型发生变化")
                print(f"Matrix {turn} {side} {case}", flush=True)
                run = Namespace(**vars(args))
                run.reference = side == live.REFERENCE
                run.official, run.separate, run.images = case == "official", case == "separate", case == "images"
                run.matrix, run.input_digest, run.prepared = True, digests[case], prepared[case]
                with ExitStack() as stack:
                    signal.alarm(args.timeout + 1200)
                    stack.callback(signal.alarm, 0)
                    trial = live._trial(run, turn)
                if not trial["documents"]["complete"]:
                    raise TimeoutError("本轮未完成，不能宣称提速")
                trials.append(dict(trial, case=case))
    if _environment(args) != environment:
        raise ValueError("最后一轮运行环境发生变化")
    summary = _summary(trials, digests)
    live._save(args.output, "matrix", "summary", summary)
    print(summary, flush=True)
    if not summary["efficiencyPassed"]:
        raise RuntimeError("两版工作量不同或三轮中位总耗时未缩短，整体效率验收未通过")


def main():
    parser = live._parser(__doc__, matrix=True)
    args = parser.parse_args()
    if (not __debug__ or sys.platform != "linux" or not args.cli or args.model != "Qwen3.8-27B"
            or model_presets.EMBEDDING != "Qwen3-VL-Embedding-8B" or not 1 <= args.timeout <= 86400
            or args.work_root.name != "build"):
        parser.error("需在 Linux 开启断言，指定候选 --cli、双 Qwen 预设、build 工作目录及 1 到 86400 秒超时")
    model_presets.preflight(parser, args)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("--output 需要独立的空目录，禁止覆盖或筛选旧轮次")
    with ExitStack() as stack:
        for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
            stack.callback(signal.signal, sig, signal.signal(sig, signal.default_int_handler))
        _run(args)


if __name__ == "__main__":
    main()
