"""End-to-end comparison invariants without running models."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests import slot_live as live, slot_matrix as matrix


def _trials():
    digests = {case: str(i) * 64 for i, case in enumerate(matrix.CASES)}
    trials = []
    for turn in matrix.ROUNDS:
        for side in matrix.SOURCES:
            for i, case in enumerate(matrix.CASES):
                # Candidate has a slower scenario. The median of the sums still improves.
                seconds = (15 if i == turn else 5) if side == "candidate" else 10
                doc = dict(submitted=48, complete=True, inputSha256=digests[case], seconds=seconds,
                           vectors=dict(text=48), scope={str(i): dict(approved=True, membership="a" * 64,
                                                                    decisions="b" * 64) for i in range(48)},
                           mainWitnesses=[1] * 6, embeddingWitnesses=[1], jointWitness={"minimumNs": 2},
                           committed={"knowledge.text": 48},
                           search=dict(scoring="scored", hit=True, calls=[dict(scored=12, returnedMatches=1)]))
                presets = {role: dict(parallel=8, threadpoolThreads=2, allowedCpus=[1, 3, 5, 7])
                           for role in ("main", "embedding")}
                trials.append(dict(round=turn, source=side, case=case, run=str(len(trials)),
                                   documents=doc, presets=presets, index=dict(items=52, peak=3, batchMax=6)))
    return trials, digests


def test_median_of_three_totals_not_sum_of_medians():
    summary = matrix._summary(*_trials())
    assert summary["efficiencyPassed"] and summary["improvementPercent"] == 25
    assert summary["totals"]["candidate"] == [30, 30, 30]
    assert summary["medianSeconds"] == {live.REFERENCE: 40, "candidate": 30}
    trials, digests = _trials()
    for trial in trials:
        trial["documents"]["seconds"] = 10
    assert not matrix._summary(trials, digests)["efficiencyPassed"]


def test_efficiency_does_not_substitute_baseline_for_candidate_slot_evidence():
    trials, digests = _trials()
    for row in trials:
        if row["source"] == "candidate":
            row["documents"].update(jointWitness=None, mainWitnesses=[])
    report = matrix._summary(trials, digests)
    assert report["efficiencyPassed"]
    assert report["functionalEvidence"]["missing"] == ["mainSix", "embeddingSix", "jointWitness"]
    assert len(report["functionalEvidence"]["observed"]["embeddingSixInputs"]) == 12
    assert report["functionalEvidence"]["status"] == "incomplete"
    trials[-1]["documents"]["scope"]["1"]["membership"] = "f" * 64
    assert matrix._summary(trials, digests)["improvementPercent"] is None


def test_quarantine_is_not_evidence_of_resource_rotation():
    trials, digests = _trials()
    trials[-1]["documents"]["jointProgress"] = [dict(snapshot=dict(mode="blocked", reason="unreleased"))]
    profiles = matrix._summary(trials, digests)["functionalEvidence"]["profiles"]
    assert not profiles[-1]["resourceWaitObserved"]
    trials[-1]["documents"]["jointProgress"].append(dict(snapshot=dict(mode="rotation", reason="resource")))
    assert matrix._summary(trials, digests)["functionalEvidence"]["profiles"][-1]["resourceWaitObserved"]


@pytest.mark.parametrize("source", ["seed", "documents"])
def test_embedding_six_requires_one_worker_and_native_overlap(source):
    trials, digests = _trials()
    row = trials[-1]
    generation = dict(routerPid=11, routerStarted=1, workerPid=12, workerStarted=2, workerPort=8080, parallel=8)
    rows = [dict(pid=11, port=8080, slot=i, task=i, start=300, end=400, startNs=3*10**9, endNs=3*10**9)
            for i in range(6)]
    row["index"].update(generation=generation, witnesses=rows if source == "seed" else [])
    row["documents"].update(embeddingGeneration=generation, embeddingWitnesses=rows if source == "documents" else [])

    def six():
        return matrix._summary(trials, digests)["functionalEvidence"]["observed"]["embeddingSix"]

    assert six() == [row["run"]]
    rows[0]["port"] += 1
    assert not six()
    rows[0]["port"] -= 1
    rows[0].update(start=400, end=500)
    assert not six()
    rows[0].update(start=300, end=400)
    row["documents"]["embeddingGeneration"] = dict(generation, workerStarted=4)
    assert not six()


@pytest.mark.parametrize("field", ["scope", "vectors", "presets", "index"])
def test_refuse_speedup_if_grants_or_workload_changed(field):
    trials, digests = _trials()
    last = trials[-1]
    if field == "scope":
        last["documents"][field]["0"]["approved"] = False
    elif field == "vectors":
        last["documents"][field]["text"] = 47
    elif field == "presets":
        last[field]["main"]["parallel"] = 4
    else:
        last[field]["items"] = 50
    report = matrix._summary(trials, digests)
    assert report["differences"] and report["improvementPercent"] is None
    assert not report["efficiencyPassed"]


def test_only_matrix_candidate_opts_out_of_cpu_partition():
    old = dict(gateway={"maxConcurrentModelRequests": 8}, llamaServer={})
    new = dict(gateway={"maxConcurrentModelRequests": 16}, llamaServer={})
    live.installed._matrix_settings(old, reference=True)
    live.installed._matrix_settings(new, reference=False)
    assert old["gateway"] == new["gateway"] == {"maxConcurrentModelRequests": 16}
    assert "partitionCpu" not in old["llamaServer"] and new["llamaServer"]["partitionCpu"] is False
    with pytest.raises(ValueError, match="f95b8ee"):
        live.installed._matrix_settings(new, reference=True)


@pytest.mark.parametrize("role,field,value", [("main", "threadpoolThreads", 3),
                                             ("embedding", "allowedCpus", [0, 2, 4, 6])])
def test_compare_worker_thread_counts_and_actual_cpu_ids_independently(role, field, value):
    trials, digests = _trials()
    worker = trials[-1]["presets"][role]
    worker[field] = value
    report = matrix._summary(trials, digests)
    assert not report["efficiencyPassed"] and "images.presets" in report["differences"]
    del worker[field]
    with pytest.raises(ValueError, match="CPU"):
        matrix._summary(trials, digests)


@pytest.mark.parametrize("mutation", ["lost", "duplicate", "incomplete", "fallback", "wrong-input", "not-returned"])
def test_refuse_invalid_runs(mutation):
    trials, digests = _trials()
    doc = trials[-1]["documents"]
    if mutation == "lost":
        trials.pop()
    if mutation == "duplicate":
        trials[-1]["run"] = trials[0]["run"]
    if mutation == "incomplete":
        doc["complete"] = False
    if mutation == "fallback":
        doc["search"]["scoring"] = "keyword"
    if mutation == "wrong-input":
        doc["inputSha256"] = "other"
    if mutation == "not-returned":
        doc["search"]["calls"][0]["returnedMatches"] = 0
    with pytest.raises(ValueError):
        matrix._summary(trials, digests)


def test_scope_records_denials_and_verifies_pixels_independently():
    rows = dict(entries=[])
    knowledge = {}
    for i in range(48):
        name = f"sample-001-{i:03d}.png"
        info = dict(name=name, dataset="set", digest=str(i))
        rows["entries"].append(dict(**info, id=i, state="ready", restricted=i == 0,
                                    pending=int(i == 1), unverifiedCount=0, unreviewedTextCount=0))
        if i:
            part = dict(location="图片 总览", visual=True, safety="allowed",
                        facts=[live._reading(i, True)] if i == 2 else [])
            knowledge[i] = dict(**info, fragments=[part])
    source = SimpleNamespace(knowledge=knowledge, documents={}, head=SimpleNamespace(revision="A"))
    plan = SimpleNamespace(owners={"text": [(2, 0)], "png": [(2, 0)]}, images={"png": (2, 0)})
    permits = SimpleNamespace(key=lambda rev, owner, item, i: rev == "A" and owner == 2 and i == 0)
    scope = live._scope(rows, source, plan, permits, None)
    assert len(scope) == 48
    assert scope["sample-001-000.png"]["restricted"] and scope["sample-001-001.png"]["pending"] == 1
    assert live._scan_query(scope) == ("GPU Fan Speed 1220 RPM", "1220")
    part = knowledge[2]["fragments"][0]
    part["facts"] = ["GPU Test 03 1250 RPM"]
    with pytest.raises(ValueError, match="转速"):
        live._scope(rows, source, plan, permits, None)
    part["facts"] = ["GPU Test 03 1220 RPM"]
    changed = live._scope(rows, source, plan, permits, None)
    assert scope["sample-001-002.png"]["membership"] != changed["sample-001-002.png"]["membership"]
    source.head.revision = "B"
    with pytest.raises(ValueError, match="许可"):
        live._scope(rows, source, plan, permits, None)
    scope["sample-001-002.png"]["rpm"] = [1290]
    with pytest.raises(ValueError, match="没有"):
        live._scan_query(scope)


def test_fixed_inputs_are_pinned_before_profiles_and_workspace_reclaimed(tmp_path):
    prepared, digests = matrix._inputs(tmp_path)
    assert set(digests) == set(matrix.CASES)
    assert all(len(digest) == 64 for digest in digests.values())
    assert [len(b) for b in prepared["separate"]] == [1] * 48
    assert set(prepared["batch"][0].values()) == {next(iter(b.values())) for b in prepared["separate"]}
    assert len(prepared["images"][0]) == 48
    assert not list(tmp_path.glob("knowledge-live-p3_*"))


def test_run_uses_all_profiles_in_order_and_checks_environment(tmp_path, monkeypatch):
    import json
    import sys

    if sys.platform != "linux":
        pytest.skip("Linux-only process isolation")
    trials, digests = _trials()
    args = SimpleNamespace(work_root=tmp_path, output=tmp_path, timeout=1, cli="candidate")
    invoked = []
    monkeypatch.setattr(matrix, "_environment", lambda _: {"devices": [1, 2]})
    monkeypatch.setattr(matrix, "_inputs", lambda *_: (dict.fromkeys(matrix.CASES), digests))

    def trial(run, turn):
        source = live.REFERENCE if run.reference else "candidate"
        case = next((k for k in ("official", "separate", "images") if getattr(run, k)), "batch")
        assert run.input_digest == digests[case] and run.matrix and (tmp_path / "matrix-inputs.json").is_file()
        row = trials[len(invoked)]
        assert (row["source"], row["round"], row["case"]) == (source, turn, case)
        invoked.append(row)
        return row

    monkeypatch.setattr(live, "_trial", trial)
    matrix._run(args)
    assert invoked == trials
    summary = json.loads((tmp_path / "matrix-summary.json").read_text())["measurement"]
    assert summary["improvementPercent"] == 25


def test_counter_resets_missing_data_and_timeline(tmp_path):
    before = {"embedding": {"counts": {"prompt": 4}}, "main": {"counts": {"prompt": 8, "predicted": 2}}}
    after = {"embedding": {"counts": {"prompt": 3}}, "main": {"counts": {"prompt": 9}}}
    assert live._deltas(before, after) == {"embedding": {"prompt": None}, "main": {"prompt": 1, "predicted": None}}
    run = "a" * 32
    folder = tmp_path / run
    folder.mkdir()
    (folder / "supervisor.log").write_text(
        "materials-vision selection monotonic_ns=2 purpose=verify candidates=7 compatible=5 preparedWidth=6 "
        "selected=5 waitMs=0.45 reason=ready\n"
        "materials-vision authorized monotonic_ns=3 purpose=verify wave=1 request=3 slot=4\n"
        "materials-vision submitted monotonic_ns=4 purpose=verify wave=1 request=3 slot=4\n"
        "materials-vision complete monotonic_ns=5 purpose=verify wave=1 request=3 slot=4\n"
        "materials-vision delivered monotonic_ns=6 purpose=verify wave=1 request=3 slot=4\n"
        "materials-vision delivered monotonic_ns=7 purpose=verify wave=1 request=4 slot=5\n")
    rows = live._timeline(tmp_path, run, 1, 6)
    assert [r["kind"] for r in rows] == ["selection", "authorized", "submitted", "complete", "delivered"]
    assert rows[0]["compatible"] == 5 and rows[0]["preparedWidth"] == 6


def test_committed_sources_and_digests_match_transport_and_current_manifest(tmp_path):
    from vastarmorai_service_manager.materials_sync.embeddings import _receipt

    run = "f" * 32
    (tmp_path / run).mkdir()
    head = SimpleNamespace(revision="a" * 32 + ":2:1")
    lines = []
    logger = SimpleNamespace(debug=lambda msg, *a: lines.append(msg % a))
    text = ["a" * 64, "b" * 64]
    picture = "c" * 64
    seed = "d" * 64
    groups = {("official", "text"): {seed}, ("knowledge", "text"): set(text), ("knowledge", "image"): {picture}}
    lines.append("materials-index complete monotonic_ns=110 pid=42 batch=101 kind=text count=1 source=official")
    _receipt(logger, 42, 101, "seed", [seed], source="official")
    lines.append("materials-index complete monotonic_ns=130 pid=42 batch=120 kind=text count=2 source=knowledge")
    _receipt(logger, 42, 120, head.revision, text, source="knowledge")
    lines.append("materials-embedding complete monotonic_ns=150 pid=42 wave=140 request=0 count=1")
    _receipt(logger, 42, 140, head.revision, [picture], source="knowledge", request=0)
    path = tmp_path / run / "supervisor.log"
    source = "".join(f"runId={run} {line}\n" for line in lines)

    def read(data):
        path.write_text(data)
        return live._commits(tmp_path, run, 42, 0, 10**20, head, groups)

    report = read(source)
    assert report["committed"] == {"official.text": 1, "knowledge.text": 2, "knowledge.image": 1}
    assert all(r["committedNs"] > r["completedNs"] for r in report["receipts"])
    assert head.revision not in source and picture not in source
    for bad in (source.replace("request=0", "request=1", 1), source.replace(lines[1], ""),
                source.replace("count=2", "count=3", 1), source.replace("source=official", "source=knowledge", 1),
                source.replace(report["receipts"][0]["digest"], "b"*64), source+source):
        with pytest.raises(ValueError):
            read(bad)


@pytest.mark.parametrize("source,kind", [("official", "text"), ("knowledge", "text"), ("knowledge", "image")])
def test_document_six_inputs_require_same_worker_and_one_completed_array(tmp_path, source, kind):
    from vastarmorai_service_manager.materials_sync.embeddings import _receipt

    run = "e" * 32
    (tmp_path / run).mkdir()
    head = SimpleNamespace(revision="revision")
    lines = []
    logger = SimpleNamespace(debug=lambda msg, *a: lines.append(msg % a))
    keys = [str(i) * 64 for i in range(6)]
    if kind == "text":
        for event, stamp in (("dispatch", 10), ("sent", 11), ("complete", 12)):
            lines.append(f"materials-index {event} monotonic_ns={stamp} pid=42 batch=10 kind=text count=6 source={source}")
        _receipt(logger, 42, 10, head.revision, keys, source=source)
    else:
        for i, key in enumerate(keys):
            for event, stamp in (("sent", 11), ("complete", 12)):
                lines.append(f"materials-embedding {event} monotonic_ns={stamp} pid=42 wave=10 request={i} "
                             "count=6 transport=array")
            _receipt(logger, 42, 10, head.revision, [key], source=source, request=i)
    log = "".join(f"runId={run} {line}\n" for line in lines)

    def read(data, start=10):
        (tmp_path / run / "supervisor.log").write_text(data)
        return live._commits(tmp_path, run, 42, start, 10**20, head, {(source, kind): set(keys)})["sixInputBatch"]

    batch = read(log)
    assert batch == dict(batch=10, sentNs=11, kind=kind, sources=[source])
    assert not read(log, 11)
    assert not read(log.replace("sent monotonic_ns=11 pid=42", "sent monotonic_ns=11 pid=24", 1))
    if kind == "image":
        assert not read(log.replace("transport=array", "transport=single"))
    trials, digests = _trials()
    for row in trials:
        row["index"]["batchMax"] = 4
    row = trials[-1]
    generation = dict(routerPid=42, routerStarted=1, workerPid=43, workerStarted=2, workerPort=8080, parallel=8)
    row["index"]["generation"] = generation
    row["documents"].update(embeddingGeneration=generation, sixInputBatch=batch)
    observed = matrix._summary(trials, digests)["functionalEvidence"]["observed"]
    assert observed["embeddingSixInputs"] == [row["run"]] and not observed["embeddingSix"]
    row["documents"]["embeddingGeneration"] = dict(generation, workerStarted=3)
    assert not matrix._summary(trials, digests)["functionalEvidence"]["observed"]["embeddingSixInputs"]


def _recovery():
    return dict(budget=6, foreground=0, waiting=0, beforeIdle=True, idleSeconds=30, endedNs=100,
                budgetObservedNs=100, request=101, dispatchedNs=102, authorizedNs=103, submittedNs=104,
                outboundNs=105, acceptedNs=106, observedNs=107)


@pytest.mark.parametrize("foreground", [3, 5, 7])
def test_refill_requires_new_wave_and_early_budget_recovery(foreground):
    width = 8 - foreground
    waveform = dict(completed=width, retained=width)
    report = dict(backgroundLimit=width, queued=0, busy=list(range(8)),
                  foregroundRequests=[dict(endNs=100)] * foreground, **waveform, refill=waveform,
                  recovery=_recovery())
    live._check_refill(report, foreground)
    cutoff = 100 + 30 * 10**9
    late = dict(acceptedNs=cutoff + 1, observedNs=cutoff + 2)
    live._check_refill(dict(report, recovery=dict(_recovery(), **late)), foreground)
    for bad in (dict(endedNs=99), dict(request=100), dict(authorizedNs=101), dict(submittedNs=102),
                dict(outboundNs=103), dict(acceptedNs=105), dict(observedNs=104),
                dict(outboundNs=cutoff, **late), dict(budgetObservedNs=cutoff, **late)):
        with pytest.raises(ValueError, match="恢复"):
            live._check_refill(dict(report, recovery=dict(_recovery(), **bad)), foreground)
    for bad in (dict(queued=1), dict(refill=dict(completed=0, retained=width)),
                dict(recovery=report["recovery"] | {"beforeIdle": False})):
        with pytest.raises(ValueError):
            live._check_refill(report | bad, foreground)


def test_pressure_pause_must_show_actual_waiters_and_new_work_after_recovery():
    traces = [dict(endNs=100, mainPinned=i < 2, mainNativeQueue=i >= 2) for i in range(6)]
    evidence = dict(wave=2, queued=4, completed=6, retained=6, busy=list(range(8)), foregroundRequests=traces,
                    suspended=dict(wave=2, observedNs=50, budget=0, foreground=6, waiting=0, nativeQueued=4),
                    queueClearedNs=100, recovery=dict(_recovery(), wave=3))
    live._check_refill(evidence, 6)
    evidence["suspended"]["nativeQueued"] = 0
    with pytest.raises(ValueError, match="排队"):
        live._check_refill(evidence, 6)


def test_normalized_membership_omits_per_run_tokens_only():
    item = dict(digest="photo", id="run1", fragments=[dict(facts=["approved"], safety="allowed", reviewIds=["r1"])])
    other = dict(item, id="run2", fragments=[dict(item["fragments"][0], reviewIds=["r2"])])
    expected = live._membership(item, [(0, "k1")], [0])
    assert live._membership(other, [(0, "k1")], [0]) == expected
    assert live._membership(other, [(0, "k2")], [0]) != expected
    assert live._membership(other, [(0, "k1")], []) != expected
    other["fragments"][0]["facts"] = ["different"]
    assert live._membership(other, [(0, "k1")], [0]) != expected


@pytest.mark.parametrize("name, facts", [
    ("sample-001-001.png", ["1190 RPM"]), ("sample-003-000.txt", ["GPU Test 08 1220 RPM"]),
    ("sample-001-000.txt", ["1200 RPM", "1560 RPM"]), ("sample-001-000.txt", ["工况 01"]),
])
def test_refuse_wrong_published_measurements(name, facts):
    with pytest.raises(ValueError, match="转速"):
        live._expected_reading(name, facts)
