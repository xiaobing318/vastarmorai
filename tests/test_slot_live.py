"""Check the native evidence parser without starting a model server."""
from array import array
from contextlib import asynccontextmanager
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests import slot_live
from tests.fixtures.manual_vectors import _official, _png, _publish, repository, settings
from tests.slot_live import native_intervals, peak


RUN = "d" * 32


def test_six_chat_early_resumption_cannot_reuse_the_blocked_wave_or_skip_final_budget():
    traces = [dict(mainPinned=i < 2, mainNativeQueue=i >= 2, endNs=100 if i == 1 else 40)
              for i in range(6)]
    recovery = dict(budget=6, foreground=0, waiting=0, beforeIdle=True, idleSeconds=5, endedNs=100, wave=3,
                    budgetObservedNs=101, request=41, dispatchedNs=42, authorizedNs=43, submittedNs=44,
                    outboundNs=45, acceptedNs=47, observedNs=102, nativeTask=2, signalNs=46, completedNs=53,
                    deliveredNs=55)
    report = dict(wave=2, queued=4, completed=6, retained=6, busy=list(range(8)), foregroundRequests=traces,
                  suspended=dict(budget=0, foreground=6, waiting=0, nativeQueued=4, observedNs=20, wave=2),
                  queueClearedNs=40, recovery=recovery)
    slot_live._check_refill(report, 6)
    late = dict(recovery, request=105, dispatchedNs=106, authorizedNs=107, submittedNs=108, outboundNs=109,
                signalNs=110, acceptedNs=111, completedNs=112, deliveredNs=113, observedNs=114)
    slot_live._check_refill(dict(report, recovery=late), 6)
    with pytest.raises(ValueError, match="新波次"):
        slot_live._check_refill(dict(report, recovery=dict(late, wave=2)), 6)
    for change in (dict(wave=2), dict(request=40), dict(authorizedNs=39), dict(deliveredNs=52), dict(signalNs=45),
                   dict(nativeTask=-1), dict(budgetObservedNs=90), dict(foreground=1), dict(waiting=1), dict(budget=5)):
        with pytest.raises(ValueError):
            slot_live._check_refill(dict(report, recovery=recovery | change), 6)
    for change in (dict(wave=1), dict(queueClearedNs=35), dict(retained=5), dict(completed=5),
                   dict(foregroundRequests=[dict(traces[0], mainPinned=False), *traces[1:]])):
        with pytest.raises(ValueError):
            slot_live._check_refill(report | change, 6)


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal cleanup")
@pytest.mark.parametrize("sig", ["SIGINT", "SIGTERM"])
def test_mixed_search_one_signal_stops_the_log_worker(tmp_path, sig):
    # Signal only this isolated child, using the same signal policy as slot_live.main.
    script = """
import asyncio, os, signal, sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from tests import slot_live, vision_index_probe as probe

@asynccontextmanager
async def connect(*args):
    yield None

sig = getattr(signal, sys.argv[1])
signal.signal(sig, signal.default_int_handler)
slot_live.customer_stack.connect = connect
probe._instance = lambda *_: ("run", SimpleNamespace(parallel=8, pid=123))
db = Path(sys.argv[2]) / "stack/home/data/profile/db"

def interrupt():
    os.kill(os.getpid(), sig)
    return False

try:
    asyncio.run(slot_live.semantic_trials("local", "test", db, mixed=True, timeout=600, exhausted=interrupt))
except KeyboardInterrupt:
    print("cancelled")
"""
    result = subprocess.run([sys.executable, "-B", "-c", script, sig, str(tmp_path)],
                            cwd=Path(__file__).resolve().parents[1], start_new_session=True,
                            timeout=15, capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip() == "cancelled", result.stderr


def test_mixed_search_only_finishes_when_fixed_publication_and_both_indices_are_done():
    expected = {("sample", str(i)): str(i) for i in range(48)}
    entries = [dict(id=i, dataset="sample", name=str(i), digest=str(i), revision="r", state="ready", pending=0)
               for i in range(48)]
    jobs = [dict(action=k, total=48, done=48, status="completed", dataset="sample", batchId="one")
            for k in ("import", "enrich")]
    index = dict(revision="r", textDone=48, textTotal=48, imageDone=0, imageTotal=0, reason="")
    rows = dict(revision="r", entries=entries, jobs=jobs, knowledgeIndex=index)
    info = dict(revision="r", hybridStatus="ready", indexProgress=dict(done=5, total=5),
                embeddingProgress=dict(parallelActive=0))

    def read(path, timeout):
        assert 0 < timeout <= 1
        return SimpleNamespace(raise_for_status=lambda: SimpleNamespace(
            json=lambda: rows if path.endswith("/knowledge/status") else info), status_code=200)

    client = SimpleNamespace(get=read)
    assert slot_live._search_exhausted(client, expected)
    for target, key, value in [(entries[-1], "pending", 1), (entries[-1], "state", "waiting"),
                               (jobs[-1], "status", "running"), (index, "textDone", 47),
                               (index, "revision", "older"), (info, "revision", "newer"),
                               (info, "hybridStatus", "waiting"), (info["embeddingProgress"], "parallelActive", 1)]:
        old, target[key] = target[key], value
        assert not slot_live._search_exhausted(client, expected)
        target[key] = old


@pytest.mark.parametrize("official,first,second,expected", [
    (False, "ready", None, "ready"),
    (True, None, "ready", None),
    (True, "ready", None, None),
    (True, "ready", "changed", None),
    (True, "ready", "ready", "ready"),
])
def test_reader_preload_window_precedes_official_query(monkeypatch, official, first, second, expected):
    checks = iter((first, second))
    calls = []
    head = object()

    def vectors(client, db, current, settings, **options):
        assert current is head and options == dict(official=official, images=False, eligible=None)
        calls.append("verify")
        return next(checks)

    monkeypatch.setattr(slot_live, "_vectors", vectors)
    monkeypatch.setattr(slot_live, "time", SimpleNamespace(sleep=calls.append))
    assert slot_live._stable_vectors(None, None, head, None, official=official, images=False) == expected
    assert calls == (["verify", 1, "verify"] if official and first else ["verify"])


@pytest.mark.parametrize("other", ["", "wrong-cache", "duplicate", "context", "embedding"])
def test_baseline_preset_permits_only_cache_disable(tmp_path, other):
    checkout, project = tmp_path / "baseline", tmp_path / "candidate"
    path = Path("configure/Qwen3.8-27B.ini")
    old = b"parallel = 8\n\nctx-size = 131072\n"
    current = old.replace(b"ctx-size", b"# disable cache\ncache-ram = 0\n\nctx-size")
    if other == "wrong-cache":
        current = current.replace(b"cache-ram = 0", b"cache-ram = 4096")
    elif other == "duplicate":
        current += b"cache-ram = 0\n"
    elif other == "context":
        current = current.replace(b"131072", b"65536")
    for root, content in ((checkout, old), (project, current)):
        (root / path.parent).mkdir(parents=True)
        (root / path).write_bytes(content)
    if other == "embedding":
        (project / path.parent / "embedding.ini").write_bytes(b"changed")
    if other:
        with pytest.raises(ValueError, match="cache-ram|其他差异"):
            slot_live._align_baseline_preset(checkout, project)
    else:
        slot_live._align_baseline_preset(checkout, project)
        assert (checkout / path).read_bytes() == current
    assert (project / path).read_bytes() == current


def test_preset_evidence_uses_verified_profile_copies(tmp_path):
    presets = slot_live.model_presets
    folder = tmp_path / "configure"
    folder.mkdir()
    model = "Qwen3.8-27B"
    for name in (model, presets.EMBEDDING):
        source = presets.reference(name)
        (folder / source.name).write_bytes(presets.portable_preset(source).replace("\r\n", "\n").encode())
    template = source.with_suffix(".embedding.json")
    (folder / template.name).write_bytes(template.read_bytes())
    config = tmp_path / "vastarmorai.json"
    config.write_text('{"gateway":{"maxConcurrentModelRequests":16}}')
    proof = slot_live._preset_evidence(config, model)
    assert proof["maxConcurrentModelRequests"] == 16
    actual = folder / (model + ".ini")
    assert proof["main"]["sha256"] == sha256(actual.read_bytes()).hexdigest()
    assert proof["main"]["cacheRamMiB"] == 0 and proof["embedding"]["cacheRamMiB"] is None
    assert proof["embedding"]["templateSha256"] == sha256(template.read_bytes()).hexdigest()
    actual.write_bytes(actual.read_bytes().replace(b"cache-ram = 0", b"cache-ram = 1024"))
    with pytest.raises(ValueError, match="预设不一致"):
        slot_live._preset_evidence(config, model)


def test_cpu_evidence_matches_role_identity_and_uses_worker_affinity(tmp_path, monkeypatch):
    import psutil

    runtime = dict(runId=RUN, processes=dict(llama=dict(pid=100)))
    settings = SimpleNamespace(pid=200, worker_port=8020, worker_pid=202, worker_started=1798675199.)
    presets = dict(main={}, embedding={})
    main = (8010, 101, 1798675199.)
    monkeypatch.setattr(slot_live, "_main_worker", lambda *_: main)
    monkeypatch.setattr(psutil, "Process", lambda pid: SimpleNamespace(create_time=lambda: 1798675199.,
                                                                       is_running=lambda: True))
    monkeypatch.setattr(slot_live.os, "sched_getaffinity", {101: {4, 1, 3}, 202: {8, 6}}.__getitem__, raising=False)
    folder = tmp_path / RUN
    folder.mkdir()
    for role, router, port, threads in (("llama", 100, 8010, 2), ("embedding", 200, 8020, 1)):
        line = (f"2026-12-31T00:00:00.000+00:00 INFO runId={RUN} role={role} pid=42 "
                f"[child_pid={router} role={role} stdout] [{port}] 0.00.569.104 I cmn          init: "
                f"llama threadpool init, n_threads = {threads}\n")
        (folder / f"{role}.log.1").write_text(line)
        (folder / f"{role}.log").write_text(line.replace(str(port), "8011") + line.replace("0.00.", "0.04.")
                                          + line.replace(f"child_pid={router}", "child_pid=88"))
    args = tmp_path, runtime, "test", settings, presets
    workers = slot_live._cpu_evidence(*args, required=True)
    assert workers == {"main": main, "embedding": (8020, 202, 1798675199.)}
    assert presets == dict(main=dict(threadpoolThreads=2, allowedCpus=[1, 3, 4]),
                           embedding=dict(threadpoolThreads=1, allowedCpus=[6, 8]))
    with pytest.raises(ValueError, match="驻留进程"):
        slot_live._worker_cpus((8010, 101, 1798675198.))
    (folder / "embedding.log.1").unlink()
    with pytest.raises(ValueError, match="线程池"):
        slot_live._cpu_evidence(*args, required=True)
    assert slot_live._cpu_evidence(*args, required=False) == {"main": main}


def _partition_host(tmp_path, monkeypatch, cores):
    cpus = {cpu for core in cores for cpu in core}
    monkeypatch.setattr(slot_live, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(slot_live, "platform", SimpleNamespace(machine=lambda: "x86_64"))
    monkeypatch.setattr(slot_live, "os", SimpleNamespace(sched_getaffinity=lambda _: cpus))
    for name in ("present", "online"):
        (tmp_path / name).write_text(f"0-{len(cpus) - 1}\n")
    for core in cores:
        separator = "-" if core[-1] == core[0] + 1 else ","
        for cpu in core:
            folder = tmp_path / f"cpu{cpu}/topology"
            folder.mkdir(parents=True)
            (folder / "thread_siblings_list").write_text(separator.join(map(str, core)))
    return cpus


@pytest.mark.parametrize("cores,main,embedding", [
    ([(i,) for i in range(3)], 1, 1),
    ([(0, 5), (1,), (2, 6), (3,), (4,)], 2, 1),
    ([(i,) for i in range(7)], 3, 2),
    ([(i * 2, i * 2 + 1) for i in range(10)], 5, 3),
    ([(i, i + 16) for i in range(16)], 8, 4),
    ([(i, i + 24) for i in range(24)], 12, 7),
])
def test_partition_reconstructs_whole_smt_cores(tmp_path, monkeypatch, cores, main, embedding):
    _partition_host(tmp_path, monkeypatch, cores)
    end = main + embedding
    expected = dict(main=cores[:main], embedding=cores[main:end], reserve=cores[end:])
    profiles = {role: dict(threadpoolThreads=len(expected[role]),
                           allowedCpus=sorted(i for core in expected[role] for i in core))
                for role in ("main", "embedding")}
    assert slot_live._partition_cores(profiles, tmp_path) == expected
    for role, profile in profiles.items():
        for change in (dict(threadpoolThreads=profile["threadpoolThreads"] + 1),
                       dict(allowedCpus=profile["allowedCpus"][:-1])):
            with pytest.raises(ValueError, match=role):
                slot_live._partition_cores(profiles | {role: profile | change}, tmp_path)


@pytest.mark.parametrize("raw", ["0", "0,4", "0,3,4", "0-3", "0,0", "3,0", "1,3", "0,9", ""])
def test_partition_rejects_inconsistent_siblings(tmp_path, monkeypatch, raw):
    _partition_host(tmp_path, monkeypatch, [(0, 3), (1, 4), (2, 5)])
    (tmp_path / "cpu0/topology/thread_siblings_list").write_text(raw)
    with pytest.raises(ValueError, match="SMT"):
        slot_live._partition_cores({}, tmp_path)


def test_partition_needs_three_physical_cores_and_complete_host(tmp_path, monkeypatch):
    cpus = _partition_host(tmp_path, monkeypatch, [(0, 2), (1, 3)])
    with pytest.raises(ValueError, match="物理核"):
        slot_live._partition_cores({}, tmp_path)
    for name in ("online", "present"):
        (tmp_path / name).write_text("0-2")
        with pytest.raises(ValueError, match="在线"):
            slot_live._partition_cores({}, tmp_path)
        (tmp_path / name).write_text("0-3")
    cpus.remove(1)
    with pytest.raises(ValueError, match="亲和性"):
        slot_live._partition_cores({}, tmp_path)
    slot_live.platform.machine = lambda: "aarch64"
    with pytest.raises(ValueError, match="x86_64"):
        slot_live._partition_cores({}, tmp_path)


def test_thread_masks_require_full_leader_and_all_live_tids_inside_partition(monkeypatch):
    import psutil

    monkeypatch.setattr(psutil, "Process", lambda pid: SimpleNamespace(create_time=lambda: 10., is_running=lambda: True))
    masks = {11: {0, 2}, 12: {2}}

    def affinity(tid):
        if tid not in masks:
            raise ProcessLookupError
        return masks[tid]

    monkeypatch.setattr(slot_live, "os", SimpleNamespace(sched_getaffinity=affinity, listdir=lambda _: ["11", "12", "13"],
                                                       path=SimpleNamespace(exists=lambda _: False)))
    snapshot = slot_live._thread_masks(11, 10., {0, 2})
    assert snapshot["checkedTids"] == 2 and snapshot["departed"] == 1
    assert [m["allowedCpus"] for m in snapshot["masks"]] == [[0, 2], [2]]
    with pytest.raises(ValueError, match="代次"):
        slot_live._thread_masks(11, 9., {0, 2})
    for tid, changed in ((11, {2}), (12, {0, 3}), (12, set())):
        with monkeypatch.context() as change:
            change.setitem(masks, tid, changed)
            with pytest.raises(ValueError, match="掩码"):
                slot_live._thread_masks(11, 10., {0, 2})


@pytest.mark.parametrize("within", [True, False])
def test_partition_samples_both_roles_during_real_request_window(tmp_path, monkeypatch, within):
    from threading import Event, current_thread
    from tests import vision_index_probe

    main = (8010, 101, 10.)
    settings = SimpleNamespace(pid=200, started=20.)
    sampled = Event()

    def sample(pid, started, cpus):
        if current_thread().name.startswith("partition"):
            sampled.set()
        return dict(checkedTids=3, pid=pid)

    monkeypatch.setattr(slot_live, "_thread_masks", sample)
    monkeypatch.setattr(slot_live, "_partition_cores", lambda _: {"reserve": []})
    monkeypatch.setattr(slot_live, "_main_worker", lambda *_: main)
    monkeypatch.setattr(vision_index_probe, "_instance", lambda *_: (RUN, settings))
    result = {}
    monkeypatch.setattr(slot_live, "_save", lambda out, run, name, row: result.update(row))
    trial = dict(run=RUN, presets=dict(main=dict(allowedCpus=[0]), embedding=dict(allowedCpus=[1])),
                 cpuWorkers=dict(main=main, embedding=(8020, 201, 21.)))
    runtime = dict(processes=dict(llama=dict(pid=100, createTime=9.)))

    def observe():
        with slot_live._verify_partition(SimpleNamespace(model="test", output=tmp_path), trial,
                                         runtime, settings, None, None) as wake:
            wake.set()
            assert sampled.wait(2)
            trial["overflow"] = dict(foregroundRequests=[dict(mainForwardNs=0, endNs=10**20 if within else 1)])

    if within:
        observe()
        assert result["verified"] and result["pressureSamples"]
    else:
        with pytest.raises(ValueError, match="前台请求窗口"):
            observe()
        assert not result["verified"]
    assert result["samples"][0]["phase"] == "before" and result["samples"][-1]["phase"] == "after"
    assert result["processChecks"] == 4 * len(result["samples"]) >= 12
    assert result["tidChecks"] == result["processChecks"] * 3


def event(slot, task, tick, *, end=False, port=30123, run=RUN):
    action = "     release" if end else "launch_slot_"
    kind = "stop processing: n_tokens = 456" if end else "processing task, is_child = 0"
    return (f"2026-12-30T21:38:07.138+08:00 INFO runId={run} role=embedding pid=42 "
            f"[child_pid=100 role=embedding stdout] [{port}] 2.03.102.{tick:03d} I slot {action}: "
            f"id {slot:2} | task {task} | {kind}\n")


def test_native_overlap_and_rotated_log(tmp_path: Path):
    logs = tmp_path / RUN
    logs.mkdir()
    (logs / "embedding.log.1").write_text(
        event(0, 512, 1) + event(1, 513, 2) + event(2, 514, 3, run="a" * 32)
        + event(0, 515, 4, port=30124))
    (logs / "embedding.log").write_text(
        event(0, 512, 5, end=True) + event(2, 516, 5) + event(1, 513, 6, end=True)
        + event(2, 516, 7, end=True) + event(0, 515, 8, port=30124, end=True) + event(7, 517, 9))
    rows = native_intervals(tmp_path, RUN, "embedding")
    assert len(rows) == 4
    assert rows[0]["pid"] == 100 and rows[0]["start"] == 123_102_001
    assert {r["task"] for r in peak(rows)} == {512, 513}
    assert native_intervals(tmp_path, RUN, "llama") == []


def test_native_mismatch_does_not_count(tmp_path: Path):
    logs = tmp_path / RUN
    logs.mkdir()
    (logs / "embedding.log").write_text(event(1, 512, 1) + event(1, 513, 2, end=True))
    with pytest.raises(ValueError, match="归属"):
        native_intervals(tmp_path, RUN, "embedding")


@pytest.mark.parametrize("drift", [-1_000_000, 1_000_000])
def test_chat_rejects_clock_drift_before_matching_native_tasks(tmp_path, monkeypatch, drift):
    offsets = iter((100, 100 + drift))
    monkeypatch.setattr(slot_live, "_clock_offset", lambda: next(offsets))
    monkeypatch.setattr(slot_live, "_short", lambda *_: 12)
    monkeypatch.setattr(slot_live, "native_intervals", lambda *_: pytest.fail("时钟偏移后仍在关联原生日志"))
    with pytest.raises(ValueError, match="重测"):
        slot_live.chat_trials("http://127.0.0.1:1", "test", tmp_path, RUN, 1, rounds=1, items=1)


def test_native_foreground_records_short_tasks_without_requiring_eight_slot_overlap(tmp_path, monkeypatch):
    folder = tmp_path / RUN
    folder.mkdir()
    log = folder / "supervisor.log"
    log.write_text("materials-index complete monotonic_ns=4 pid=100 batch=1 kind=text count=6\n")
    worker = SimpleNamespace(pid=100, started=123.0, parallel=8)
    calls = [dict(pid=100, started=123.0, sentNs=20 + i, headersNs=80 + i, queryIndex=i) for i in range(8)]
    rows = [dict(pid=100, port=3789, task=30 + i, slot=i, start=30 + i, end=55 + i,
                 startNs=130 + i, endNs=155 + i) for i in range(8)]
    monkeypatch.setattr(slot_live, "native_intervals", lambda *_: rows)
    monkeypatch.setattr(slot_live, "_clock_offset", lambda: 100)

    def verify():
        return slot_live._foreground(tmp_path, RUN, worker, 10, 90, calls, 100)

    assert verify() == rows
    rows[0]["end"] = 37
    assert verify() == rows
    for change in (dict(pid=101), dict(port=5000), dict(slot=8)):
        original = rows[0]
        rows[0] = original | change
        with pytest.raises(ValueError, match="原生任务"):
            verify()
        rows[0] = original
    calls[-1]["started"] += 1
    with pytest.raises(ValueError, match="同一模型"):
        verify()
    calls[-1]["started"] -= 1
    log.write_text("materials-embedding sent monotonic_ns=23 pid=100 wave=9 request=3 count=6\n")
    with pytest.raises(ValueError, match="后台索引活动"):
        verify()
    monkeypatch.setattr(slot_live, "_clock_offset", lambda: 1_000_100)
    with pytest.raises(ValueError, match="重测"):
        verify()


def test_measurements_include_only_completed_stages_inside_business_window(tmp_path):
    folder = tmp_path / RUN
    folder.mkdir()
    lines = [
        "index complete monotonic_ns=20 pid=100 batch=5 kind=text count=48",
        "index complete monotonic_ns=40 pid=100 batch=20 kind=text count=3 source=knowledge",
        "index complete monotonic_ns=43 pid=101 batch=24 kind=text count=4 source=knowledge",
        "index complete monotonic_ns=60 pid=100 batch=43 kind=text count=6 source=official",
        "index complete monotonic_ns=96 pid=100 batch=85 kind=text count=3",
        "embedding complete monotonic_ns=30 pid=100 wave=20 request=0 count=2",
        "embedding deferred monotonic_ns=40 pid=100 wave=20 request=1 count=2",
        "vision complete monotonic_ns=87 purpose=understand wave=72 request=75 slot=0",
    ]
    (folder / "supervisor.log").write_text("".join(f"runId={RUN} materials-{line}\n" for line in lines))
    phases = slot_live._stages(tmp_path, RUN, 100, 10, 90)
    assert phases["text"]["items"] == 9
    assert phases["text"]["itemsPerSecond"] == pytest.approx(9 / 4e-8)
    assert phases["image"]["items"] == phases["understand"]["items"] == 1


def test_manual_readiness_requires_file_identity_and_batch_receipts():
    expected = {("set", "file"): "original"}
    entry = dict(id="a", dataset="set", name="file", digest="original", restricted=False,
                 revision="x", state="ready", fragments=1, pending=0, unverifiedCount=0, unreviewedTextCount=0)
    jobs = [dict(action=kind, status="completed", done=1, total=1, dataset="set", batchId="first")
            for kind in ("import", "enrich")]
    rows = dict(revision="x", entries=[entry], jobs=jobs)
    assert slot_live._manual_ready(rows, expected)
    assert not slot_live._manual_ready(rows | {"entries": [entry | dict(revision="y")]}, expected)
    for change in (dict(state="pending"), dict(unverifiedCount=1),
                   dict(restricted=True), dict(pending=2), dict(fragments=0), dict(unreviewedTextCount=1)):
        incomplete = rows | {"entries": [entry | change]}
        with pytest.raises(ValueError, match="仍有 1 份资料"):
            slot_live._manual_ready(incomplete, expected)
        assert not slot_live._manual_ready(incomplete | {"jobs": jobs[:1]}, expected)
        assert not slot_live._manual_ready(incomplete | {"jobs": jobs[:1]}, expected, tickets=True)
    for change in (dict(batchId="other"), dict(status="running"), dict(total=2)):
        assert not slot_live._manual_ready(rows | {"jobs": [jobs[0], jobs[1] | change]}, expected)
    with pytest.raises(ValueError, match="上传文件"):
        slot_live._manual_ready(rows, {("set", "file"): "replacement"})


@pytest.mark.parametrize("verdict", ["blocked", "unknown", None])
def test_published_safety_restriction_is_terminal_even_when_jobs_completed(verdict):
    allowed = dict(location="正文", safety="allowed")
    sample = SimpleNamespace(knowledge={"a": dict(fragments=[allowed])})
    slot_live._check_published_samples(sample)
    part = dict(location="正文")
    if verdict:
        part["safety"] = verdict
    sample.knowledge["b"] = dict(fragments=[part])
    with pytest.raises(ValueError, match="1 份录入样本"):
        slot_live._check_published_samples(sample)
    assert part.get("safety") == verdict


def test_original_tickets_exclude_denied_and_require_independent_supplements():
    files = slot_live._tickets(1, 48)
    assert files["sample-001-000.txt"].decode() == "测试单号 VAST-001-000。该单号仅用于隔离测试。测试环境温度 20 摄氏度。"
    assert files["sample-001-047.txt"].decode().endswith("测试环境温度 27 摄氏度。")
    rows = {"entries": []}
    source = SimpleNamespace(knowledge={})
    for i, (name, data) in enumerate(files.items()):
        verdict = "blocked" if i in (0, 11, 21) else "allowed"
        item = dict(name=name, dataset="隔离样本001", digest=sha256(data).hexdigest())
        rows["entries"].append(dict(item, id=i, restricted=False, state="ready", fragments=1,
                                    pending=0, unverifiedCount=0, unreviewedTextCount=0))
        source.knowledge[i] = dict(item, fragments=[dict(location="正文", safety=verdict)])
    eligible, stats = slot_live._ticket_scope(rows, source)
    assert eligible == set(range(48)) - {0, 11, 21}
    assert stats["blockedRate"] == 3 / 48 and stats["unknown"] == 0
    assert slot_live._ticket_query(stats) == ("测试单号 VAST-001-001。", "VAST-001-001")
    supplement = slot_live._tickets(2, slot_live._supplement(stats, 1))
    assert len(files | supplement) == len(set(files.values()) | set(supplement.values())) == 51
    assert slot_live._supplement({"allowed": 48}, 8) == 0
    with pytest.raises(ValueError, match="仍不足"):
        slot_live._supplement(stats, 8)
    targets = dict.fromkeys(eligible)
    owners = {str(i): [(i, 0)] for i in eligible}
    plan = SimpleNamespace(owners=owners)
    assert slot_live._covers_entries(plan, targets, {})
    owners["1"].append((0, 0))
    assert not slot_live._covers_entries(plan, targets, {})
    del owners["1"]
    assert not slot_live._covers_entries(plan, targets, {})
    source.knowledge[2]["fragments"][0]["safety"] = "unknown"
    checked, stats = slot_live._ticket_scope(rows, source)
    assert checked == eligible - {2} and stats["unknown"] == 1 and stats["blocked"] == 3
    rows["entries"][1]["unreviewedTextCount"] = 1
    with pytest.raises(ValueError, match="待核对"):
        slot_live._ticket_scope(rows, source)


@pytest.mark.parametrize("late", [False, True])
def test_ticket_rollover_checks_every_receipt_and_queries_once(monkeypatch, tmp_path, late):
    from tests import vision_index_probe
    from vastarmorai_mcp_materials import database

    args = SimpleNamespace(official=False, images=False, tickets=True, separate=False, baseline=False,
                           output=tmp_path, timeout=10)
    items, jobs, entries, requests = {}, [], [], []
    head = SimpleNamespace(active=1, epoch=1, revision="initial")
    settings = SimpleNamespace(pid=7)
    clock = iter(range(100, 10000, 10))
    monkeypatch.setattr(slot_live, "time", SimpleNamespace(monotonic_ns=lambda: next(clock)))
    monkeypatch.setattr(slot_live, "_clock_offset", lambda: 0)
    monkeypatch.setattr(slot_live, "_check_clock", lambda *_: None)
    monkeypatch.setattr(slot_live, "status", lambda *_: {"visionProgress": {}})
    monkeypatch.setattr(vision_index_probe, "_instance", lambda *_: (RUN, settings))
    monkeypatch.setattr(database, "head", lambda _: head)
    monkeypatch.setattr(database, "snapshot", lambda _: SimpleNamespace(head=head, knowledge=items))
    monkeypatch.setattr(slot_live.knowledge_live, "_status",
                        lambda _: dict(revision=head.revision, entries=entries, jobs=jobs))

    def upload(client, gateway, db, batch, count, **options):
        nonlocal head
        assert options["tickets"] and count == (48, 3, 1)[batch - 1]
        head = SimpleNamespace(active=batch + 1, epoch=batch, revision=str(batch))
        for entry in entries:
            entry["revision"] = head.revision
        dataset = str(batch)
        expected = {}
        for i, (name, data) in enumerate(slot_live._tickets(batch, count).items()):
            digest = expected[dataset, name] = sha256(data).hexdigest()
            item = dict(name=name, dataset=dataset, digest=digest)
            entries.append(dict(item, id=name, restricted=False, revision=head.revision, state="ready",
                                fragments=1, pending=0, unverifiedCount=0, unreviewedTextCount=0))
            denied = batch == 1 and i in (0, 11, 21) or batch == 2 and i == 1
            part = dict(location="正文", safety="blocked" if denied else "allowed")
            items[name] = dict(item, fragments=[part])
        jobs.extend(dict(action=a, status="completed", dataset=dataset, batchId=dataset, done=count, total=count)
                    for a in ("import", "enrich"))
        return expected

    def vectors(*args, eligible, **kwargs):
        assert len(eligible) == 48 and len(items) == 52 and "sample-001-000.txt" not in eligible
        return {"text": 48}, "manifest", "official", "stamp"

    async def readback(gateway, args, published, logs, run, settings, deadline, query):
        assert published.revision == "3" and query == ("测试单号 VAST-001-001。", "VAST-001-001")
        requests.append(query)
        return dict(lastNs=deadline if late else 900)

    monkeypatch.setattr(slot_live, "upload", upload)
    monkeypatch.setattr(slot_live, "_vectors", vectors)
    monkeypatch.setattr(slot_live, "_readback", readback)
    monkeypatch.setattr(slot_live, "_stages", lambda *a, **kw: {"text": {"items": 48}, "validity": {"items": 52}})
    monkeypatch.setattr(slot_live, "native_intervals", lambda *_: [
        dict(pid=7, port=8, slot=1, task=2, start=110, end=120, startNs=110, endNs=120)])
    if late:
        with pytest.raises(TimeoutError, match="回查已超期"):
            slot_live._documents(args, None, None, None, None, RUN)
    else:
        doc = slot_live._documents(args, None, None, None, None, RUN)
        assert doc["complete"] and doc["submitted"] == 52 and doc["eligible"] == 48
        assert doc["completedJobs"] == 6 and doc["verifiedBatches"] == 3
        assert [r["allowed"] for r in doc["ticketRounds"]] == [45, 47, 48]
        assert doc["ticketRounds"][-1]["blockedRate"] == 4 / 52
        assert doc["eligiblePerSecond"] == 48 / doc["seconds"]
    assert len(requests) == 1 and len(list(tmp_path.glob("*-tickets-*.json"))) == 3


def test_ticket_summaries_separate_different_inputs(capsys):
    slot_live._report_tickets([dict(inputSha256=key, itemsPerSecond=a, eligiblePerSecond=b)
                               for key, a, b in [("a", 10, 8), ("b", 20, 15), ("a", 12, 10)]])
    first, second = capsys.readouterr().out.splitlines()
    assert "a rounds 2" in first and "11.0" in first and first.endswith("9.0")
    assert "b rounds 1" in second and second.endswith("15")


async def test_readback_deadline_checked_after_opening_mcp(monkeypatch):
    @asynccontextmanager
    async def connect(*args):
        yield SimpleNamespace()

    monkeypatch.setattr(slot_live.customer_stack, "connect", connect)
    with pytest.raises(TimeoutError, match="停止回查"):
        await slot_live._readback(None, SimpleNamespace(model="test"), None, None, RUN, None, 0)


@pytest.mark.parametrize("images", [False, True])
def test_thermal_examples_are_distinct_and_repeatable(images):
    files = slot_live._files(1, 48, images=images)
    assert len(set(files.values())) == len(files) == 48
    assert files == slot_live._files(1, 48, images=images)
    if not images:
        assert {slot_live._files(i, 1).popitem()[1] for i in range(1, 49)} == set(files.values())
        assert "工况 01 下的风扇转速为 1200 RPM" in files["sample-001-000.txt"].decode()


def test_offline_official_and_upload_fixtures_are_independent(tmp_path):
    from vastarmorai_service_manager.materials_sync import official_store, repository

    slot_live._official_snapshot(tmp_path)
    repo = repository.Repository(tmp_path / "original/materials.sqlite3")
    _, paths = official_store.pending(repo, "d" * 64)
    assert len(set(paths)) == 48 and "AboutVASTARMOR/About/index.md" in paths
    _, docs = slot_live._official_ready(repo.path)
    assert docs.keys() == set(paths) and not any(docs.values())
    assert len(set(slot_live._files(1, 48).values())) == 48


def test_knowledge_vectors_must_match_revision_and_all_authorized_keys(tmp_path):
    from vastarmorai_mcp_materials import vector_store
    from vastarmorai_service_manager.materials_sync import vector_cache

    cache = tmp_path / vector_store.FILENAME
    target = vector_store.Manifest("final", "model", "manifest", 2, {"text": "passage", "image": ""}, {})
    generation, _ = vector_cache.prepare(cache, target)
    for key in target.prompts:
        vector_cache.put(cache, target, generation, key, array("f", [0.0, 1.0]))
    assert not slot_live._cache_ready(cache, target)
    vector_cache.finish(cache, target, generation)
    assert slot_live._cache_ready(cache, target)
    assert not slot_live._cache_ready(cache, replace(target, revision="previous"))
    assert not slot_live._cache_ready(cache, replace(target, digest="foreign"))
    with pytest.raises(ValueError, match="过期"):
        slot_live._cache_ready(cache, replace(target, prompts={"text": "passage", "other": ""}))


@pytest.mark.parametrize("official", [False, True])
def test_slot_manifest_reads_only_actual_approved_pixels(repository, settings, official):
    from vastarmorai_mcp_materials.database_index import build_snapshot
    from vastarmorai_service_manager.materials_sync import knowledge_intake, preview_store

    if official:
        owner = _official(repository, _png(128), archive=False)
    else:
        _publish(repository, _png(128), counts=(1,))
        owner, = repository.snapshot().knowledge
    source = repository.snapshot()
    snapshot = build_snapshot(source)
    revision = source.head.revision
    intake = knowledge_intake.Intake(repository)
    intake.preview_generation = preview_store.bind_reasoning(intake, "model", "low", managed="resident")
    target, = [t for t in preview_store.targets(intake, revision, "model") if t["owner"] == owner]
    args = repository.path, source, snapshot.official, settings.embedding
    assert slot_live._authorized_plan(*args, {"pending": 1}) is None
    preview_store.save_review(intake, revision, "model", target, target["cursor"] + 1, "allowed")
    before = intake.path.stat()
    plan = slot_live._authorized_plan(*args, {"allowed": 1})
    assert intake.path.stat().st_mtime_ns == before.st_mtime_ns
    assert len(plan.images) == 1 and next(iter(plan.images.values()))[0] == owner
    preview_store.invalidate_reasoning(intake)
    assert slot_live._authorized_plan(*args, {"allowed": 1}) is None


def test_mixed_image_plan_separates_approved_website_and_intake_owners(repository, settings):
    from vastarmorai_mcp_materials.database_index import build_snapshot
    from vastarmorai_service_manager.materials_sync import knowledge_intake, preview_store

    page = _official(repository, _png(128), archive=False)
    _publish(repository, _png(160), counts=(1,))
    source = repository.snapshot()
    snapshot = build_snapshot(source)
    revision = source.head.revision
    intake = knowledge_intake.Intake(repository)
    intake.preview_generation = preview_store.bind_reasoning(intake, "model", "low", managed="resident")
    for target in preview_store.targets(intake, revision, "model"):
        preview_store.save_review(intake, revision, "model", target, target["cursor"] + 1, "allowed")
    plan = slot_live._authorized_plan(repository.path, source, snapshot.official, settings.embedding, {"allowed": 2})
    assert {owner for owner, _ in plan.images.values()} == {page, *source.knowledge}
    assert slot_live._covers_entries(plan, source.knowledge, snapshot.official)
    assert not slot_live._covers_entries(plan, source.knowledge | {"missing": {}}, snapshot.official)
    assert not slot_live._covers_entries(plan, source.knowledge, {})
    assert not slot_live._covers_entries(replace(plan, images={}), source.knowledge, snapshot.official)


def test_baseline_text_requires_native_pairs_and_never_applies_to_candidate(monkeypatch, tmp_path):
    logs = tmp_path / RUN
    logs.mkdir()
    (logs / "supervisor.log").write_text(
        f"runId={RUN} materials-index dispatch monotonic_ns=10000000 kind=text count=1\n"
        f"runId={RUN} materials-index complete monotonic_ns=17000000 kind=text count=1\n")
    native = [dict(pid=10, port=30, task=1, startNs=11000200, endNs=16000200)]
    monkeypatch.setattr(slot_live, "native_intervals", lambda *_: native)
    monkeypatch.setattr(slot_live, "_clock_offset", lambda: 200)
    args = tmp_path, RUN, 10, 0, 20000000
    assert slot_live._stages(*args)["text"]["items"] == 0
    assert slot_live._stages(*args, baseline_offset=200)["text"]["items"] == 1
    native[0]["pid"] = 11
    with pytest.raises(ValueError, match="逐一对应"):
        slot_live._stages(*args, baseline_offset=200)
    with pytest.raises(ValueError, match="重测"):
        slot_live._stages(*args, baseline_offset=1_000_200)


def test_baseline_readback_is_distinct_from_candidate_scoring(monkeypatch, tmp_path):
    logs = tmp_path / RUN
    logs.mkdir()
    log = logs / "supervisor.log"
    log.write_text(f"runId={RUN} materials-index complete monotonic_ns=5 kind=text count=1\n")
    worker = SimpleNamespace(pid=100, parallel=None)
    native = [dict(pid=100, port=30, startNs=11000200, endNs=16000200)]
    monkeypatch.setattr(slot_live, "native_intervals", lambda *_: native)
    monkeypatch.setattr(slot_live, "_clock_offset", lambda: 200)
    args = tmp_path, RUN, worker, 10000000, 17000000, 200
    result = slot_live._baseline_readback(*args, official=True)
    assert result["comparisonOnly"] and result["scoring"] == "unobserved"
    with pytest.raises(ValueError, match="重测"):
        slot_live._baseline_readback(*args[:-1], -999_800, official=True)
    worker.parallel = 8
    with pytest.raises(ValueError, match="新版"):
        slot_live._baseline_readback(*args, official=True)
    worker.parallel = None
    log.write_text(f"runId={RUN} materials-index dispatch monotonic_ns=10000100 kind=text count=1\n")
    with pytest.raises(ValueError, match="重叠"):
        slot_live._baseline_readback(*args, official=True)
    log.unlink()
    with pytest.raises(ValueError, match="原生嵌入记录"):
        slot_live._baseline_readback(*args, official=True)



def test_official_index_deferral_is_not_a_native_completion(tmp_path, monkeypatch):
    path = tmp_path / RUN
    path.mkdir()
    def event(name, at, batch):
        return (f"2026-12-31T00:00:00.000+00:00 DEBUG runId={RUN} materials-index {name} "
                f"monotonic_ns={at} pid=100 batch={batch} kind=text count=6 source=official\n")

    timeline = event("dispatch", 1, 1) + event("deferred", 2, 1)
    for start in range(10, 90, 10):
        timeline += event("dispatch", start, start) + event("sent", start+1, start) + event("complete", start+2, start)
    stamp = 1798675200 * 10**9
    rows = [dict(pid=100, port=8000, slot=i % 6, task=i, start=i // 6 * 2, end=i // 6 * 2 + 1,
                 startNs=stamp, endNs=stamp + 1) for i in range(48)]
    monkeypatch.setattr(slot_live, "native_intervals", lambda *_: rows)
    file = path / "supervisor.log"
    file.write_text(timeline)
    identity = dict(pid=100, started=1798675198., parallel=8, worker_port=8000, worker_pid=123,
                    worker_started=1798675199.)
    current = SimpleNamespace(**identity)
    result, = slot_live.index_trials(tmp_path, RUN, 48, settings=current)
    assert result["items"] == 48 and result["firstNs"] == 1 and result["deferred"] == 1
    assert len(result["receipts"]) == 8 and result["peak"] == 6
    assert result["receipts"][0] == dict(dispatchNs=10, sentNs=11, completeNs=12, count=6)
    legacy = SimpleNamespace(**dict(identity, parallel=None, worker_pid=None, worker_started=None, worker_port=None))
    previous, = slot_live.index_trials(tmp_path, RUN, 48, settings=legacy, legacy=True)
    assert previous["generation"]["workerPid"] is None
    for changed in (dict(pid=200), dict(worker_started=1798675201.), dict(worker_port=9000),
                    dict(worker_pid=None), dict(parallel=4)):
        with pytest.raises(ValueError):
            slot_live.index_trials(tmp_path, RUN, 48, settings=SimpleNamespace(**dict(identity, **changed)))
    rows[-1]["port"] = 9000
    for snapshot, historical in ((current, False), (legacy, True)):
        with pytest.raises(ValueError, match="端口"):
            slot_live.index_trials(tmp_path, RUN, 48, settings=snapshot, legacy=historical)
    rows[-1]["port"] = 8000
    for invalid in (timeline.replace("deferred", "interrupted"), timeline.replace("complete", "deferred"),
                    timeline.replace(event("sent", 11, 10), ""), timeline + event("sent", 11, 10),
                    timeline + event("dispatch", 91, 91)):
        file.write_text(invalid)
        with pytest.raises(ValueError):
            slot_live.index_trials(tmp_path, RUN, 48, settings=current)
