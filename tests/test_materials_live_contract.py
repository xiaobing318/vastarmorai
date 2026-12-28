"""Keep the live runner fail-closed without starting a server or a real model."""

from contextlib import asynccontextmanager
from hashlib import sha256
import json
import socket
from types import SimpleNamespace

import httpx
import pytest

from tests import materials_evidence as evidence, materials_installed as installed
from tests import materials_scenarios as cases, materials_soak as soak, materials_stages as stages
from tests.review_responses import supported
from tests.test_materials_tool_contract import _HEAD, payload, step, wire
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import evidence_review


@pytest.mark.parametrize("levels", [[], ["tiny"], ["tiny", "low", "advanced"]])
def test_native_stage_matrix_and_rejected_update_are_independent(levels, monkeypatch):
    info = {"model": "Demo", "identity": "a" * 64, "levels": levels, "ready": True, "multimodal": True}
    current = {"revision": 1, "settings": stages.settings("auto", "") | {"other": "unchanged"}}
    updates = []

    def status(_):
        raw = {stage: current["settings"][field] for stage, field in stages.FIELDS.items()}
        effective = stages.effective(levels, raw)
        return {"reasoning": info | dict(savedByStage=raw, effectiveByStage=effective, effective=effective["understand"])}

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json=current)
        value = json.loads(request.content)
        assert request.method == "PUT"
        if value["revision"] != current["revision"]:
            return httpx.Response(409)
        update = value["settings"]
        if update.get("reviewEffort") == "invalid value":
            return httpx.Response(400)
        updates.append(update)
        current["revision"] += 1
        current["settings"].update(update)
        return httpx.Response(200, json=current)

    monkeypatch.setattr(cases, "status", status)
    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://localhost") as client:
        result = cases._matrix(client, status(client)["reasoning"])
        assert result["savedByStage"] == stages.mixed(levels)
        assert current["settings"]["other"] == "unchanged"
        if levels:
            assert len(updates) == 9 and all("reasoningModel" in u for u in updates)
            assert stages.effective(levels, "auto")["validity"] == ("low" if "low" in levels else levels[0])
            assert stages.outbound(levels, stages.mixed(levels))["confirm"] == levels[-1]
        else:
            assert not updates and set(stages.outbound(levels, "auto").values()) == {"webui-max"}


@pytest.mark.parametrize("fault", ["", "position", "input", "execution", "blindInput", "effort", "library", "omitted"])
def test_proof_requires_completed_matching_position_and_execution(tmp_path, capsys, fault):
    library = "e" * 32
    origin, location = "c" * 64, "私人原件 第 1 页"
    raw = json.dumps([origin, location], ensure_ascii=False).encode()
    position = sha256(len(raw).to_bytes(8) + raw).hexdigest()
    proof = dict(origin=origin, location=location, stage="verify", input="a" * 64, execution="b" * 64,
                 blindInput="d" * 64, effort="high")
    events = []
    for number, purpose in enumerate(("verify", "align")):
        identity = f"wave={number + 1} request={10 + number} slot=3"
        value = proof["input" if number else "blindInput"]
        meta = (f"field=present stage=verify generation=1 revision={library}:1:2 input={value} "
                f"execution={proof['execution']} position={position} calibration={'1' * 64}")
        events.append(f"materials-vision outbound model=Demo purpose={purpose} reasoning=high "
                      f"monotonic_ns={10 + number * 2} {identity} {meta}")
        events.append(f"materials-vision complete monotonic_ns={11 + number * 2} purpose={purpose} {identity}")
    if fault == "position":
        proof["location"] = "other"
    elif fault == "library":
        library = "1" * 32
    elif fault == "omitted":
        events[0] = events[0].replace("field=present", "field=omitted")
    elif fault:
        proof[fault] = "2" * 64
    (tmp_path / "supervisor.log").write_text("\n".join(events), encoding="utf-8")

    def check():
        return evidence.outbound(tmp_path, "Demo", {"verify": "high"}, 3, {"verify", "align"},
                                 library=library, proofs=[proof])
    if fault:
        with pytest.raises(AssertionError):
            check()
    else:
        assert check() == ["align", "verify"]
    output = capsys.readouterr().out
    assert location not in output and origin not in output


async def test_auto_markdown_review_is_alignment_only_but_visual_batch_still_requires_blind_read(tmp_path):
    source, library = "7" * 64, "e" * 32
    levels = stages.outbound(["low", "high", "xhigh"], "auto")
    part = {"inputDigest": source, "actualByStage": {p: levels[p] for p in ("validity", "understand")}}
    text = cases.knowledge_samples.samples()["spec.md"].decode().splitlines()[-1]
    fragment = {"location": "自动档.md", "text": text}

    async def generate(request):
        assert request.purpose == "align" and request.keywords["image"] is None
        request.effort = levels["verify"]
        request.execution = "b" * 64
        return supported(request)

    assert await evidence_review.verify(fragment, [text], generate, part=part) == {text: ""}
    proof, = part["proofs"]
    assert "blindInput" not in proof and proof["stage"] == "verify"
    proof = dict(proof, sourcePosition=source, actualByStage=part["actualByStage"])
    lines = []
    for n, purpose in enumerate(("validity", "understand", "align")):
        stage = stages.stage(purpose)
        identity = f"wave={n + 1} request={n + 1} slot=0"
        digest = proof["input"] if purpose == "align" else "d" * 64
        lines.append(f"materials-vision outbound model=Demo purpose={purpose} reasoning={levels[stage]} "
                     f"monotonic_ns={10 + n * 2} {identity} field=present stage={stage} generation=1 "
                     f"revision={library}:1:2 input={digest} execution={proof['execution']} "
                     f"position={evidence.position_digest(source)}")
        lines.append(f"materials-vision complete monotonic_ns={11 + n * 2} purpose={purpose} {identity}")
    log = tmp_path / "supervisor.log"
    log.write_text("\n".join(lines), encoding="utf-8")

    def check(required):
        return evidence.outbound(tmp_path, "Demo", levels, 1, required, library=library, proofs=[proof])

    assert check(cases._TEXT_PURPOSES) == ["align", "understand", "validity"]
    with pytest.raises(AssertionError, match="verify"):
        check(cases._VISUAL_PURPOSES)
    log.write_text("\n".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(AssertionError, match="原件复核"):
        check(cases._TEXT_PURPOSES)


@pytest.mark.parametrize("stage", ["understand", "confirm"])
def test_approved_proof_requires_the_same_position_and_recorded_levels_in_earlier_stages(stage):
    source = "8" * 64
    raw = json.dumps(source).encode()
    position = sha256(len(raw).to_bytes(8) + raw).hexdigest()
    levels = {"validity": "low", stage: "high", "verify": ""}
    proof = dict(sourcePosition=source, stage="verify", actualByStage=levels, input="a" * 64,
                 execution="b" * 64, effort="")
    events = {("align", position, proof["input"], "webui-max", proof["execution"]),
              ("validity", position, "c" * 64, "low", "d" * 64),
              (stage, position, "e" * 64, "high", "f" * 64)}
    evidence._link(proof, events)
    for purpose, location, request, level, execution in events:
        others = {e for e in events if e[0] != purpose}
        for value, effort in (("0" * 64, level), (location, "wrong")):
            with pytest.raises(AssertionError):
                evidence._link(proof, others | {(purpose, value, request, effort, execution)})


@pytest.mark.parametrize("fault", ["", "onlyEco", "reversed", "wrongRig", "missingTool", "truncated"])
async def test_birch_requires_both_modes_in_direct_call_tool_result_and_final(monkeypatch, fault):
    content = "BIRCH ECO flow = 26 L/min\nBIRCH BOOST flow = 42 L/min"
    name = cases.KNOWLEDGE_TOOL
    data = payload(name, content)

    class Chat:
        @property
        def session(self):
            return self

        async def call_tool(self, tool, arguments):
            assert tool == name and "BIRCH" in arguments["query"]
            return wire(data)

        async def turn(self, history, trace):
            body = content
            if fault == "wrongRig":
                body = body.replace("BIRCH", "CEDAR")
            trace.update(steps=[] if fault == "missingTool" else [step(payload(name, body), name=name)],
                         answer=content, finish_reason="stop", truncated=fault == "truncated")
            if fault == "onlyEco":
                trace["answer"] = content.splitlines()[0]
            if fault == "reversed":
                trace["answer"] = content.replace("26", "42")

    @asynccontextmanager
    async def connect(*_):
        yield Chat()

    monkeypatch.setattr(cases.customer_stack, "connect", connect)
    failures = await cases._birch("http://localhost", _HEAD, "Demo", "")
    assert bool(failures) == bool(fault)


def test_only_known_builtin_instances_can_restart_and_ports_cannot_float(tmp_path):
    home = tmp_path.resolve()
    primary = dict(id=installed._PRIMARY, type="materials", settings={"root": str(home / "data/src/vastarmorai-materials")})
    config = {"mcpServers": [primary, dict(id="vastarmorai-mcp-websearch", type="websearch")]}
    installed._offline_services(config, home, restart=False, dual=True)
    first, second = config["mcpServers"]
    assert first is primary and second["id"] == installed._SECOND and first["settings"] is not second["settings"]
    installed._offline_services(config, home, restart=True, dual=True)
    second["settings"]["root"] = str(home / "other")
    with pytest.raises(ValueError):
        installed._offline_services(config, home, restart=True, dual=True)
    with pytest.raises(ValueError):
        installed._offline_services(config, home, restart=True, dual=False)
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
        with pytest.raises(ValueError):
            installed._loopback_ports([port, port])
        with pytest.raises((ValueError, OSError)):
            installed._loopback_ports([port])
    installed._loopback_ports([port])


@pytest.mark.parametrize("reason", ["stopping", "maintenance", "unavailable"])
def test_stop_gate_requires_explicit_refusal_of_heartbeat_new_task_and_model(monkeypatch, reason):
    calls = []

    def request(message):
        calls.append(message.url.path)
        return httpx.Response(503, headers={"X-Vastarmor-Gate": reason})

    monkeypatch.setattr(soak, "_ask", lambda *_: httpx.Client(base_url="http://localhost",
                                                               transport=httpx.MockTransport(request)))
    if reason != "stopping":
        with pytest.raises(AssertionError):
            soak._heartbeat("", "", soak._ticket())
    else:
        assert soak._heartbeat("", "", soak._ticket()) == 0
        assert calls == [soak._TASKS + "heartbeat", soak._TASKS + "start", soak._CHAT]


@pytest.mark.parametrize("outcome", ["success", "interrupted", "cancelled"])
def test_cutover_recovery_has_one_exact_outcome(outcome, monkeypatch):
    prepared = database.Head(active=2, previous=1, pending=1, epoch=7, uuid="a" * 32)
    success = outcome == "success"
    expected = database.Head(active=1 if success else 2, previous=None, pending=None, epoch=7 + success,
                             uuid=prepared.uuid)
    client = SimpleNamespace(get=lambda *_a, **_kw: httpx.Response(
        200, request=httpx.Request("GET", "http://localhost"), json={"id": "job", "status": outcome}))
    monkeypatch.setattr(soak.database, "head", lambda _: expected)
    soak._reconcile(client, None, "job", prepared)
    for key in ("active", "epoch", "pending", "uuid"):
        other = SimpleNamespace(**{**{k: getattr(expected, k) for k in ("active", "epoch", "pending", "uuid")}, key: 99})
        monkeypatch.setattr(soak.database, "head", lambda _: other)
        with pytest.raises(AssertionError):
            soak._reconcile(client, None, "job", prepared)


def test_shutdown_requires_real_acceptance_stream_cancellation_and_release(tmp_path):
    path = tmp_path / "one/supervisor.log"
    path.parent.mkdir()
    lane = dict(wave=1, request=13, slot=3, purpose="understand")
    trace = [f"materials-vision {kind} monotonic_ns={n} purpose=understand wave=1 request=13 slot=3"
             for n, kind in enumerate(("dispatch", "prefill", "streaming", "cancel", "released"))]
    path.write_text("\n".join(trace))
    soak._cancelled(tmp_path, "one", lane)
    for stale in ("two", "one"):
        path.write_text("\n".join(trace[:-1] + [trace[-1].replace("slot=3", "slot=2")]))
        with pytest.raises(AssertionError):
            soak._cancelled(tmp_path, stale, lane)


@pytest.mark.parametrize("installed_cli", [True, False])
def test_soak_distinguishes_installed_cli_from_verified_payload(
        installed_cli, tmp_path, monkeypatch, capsys):
    from contextlib import contextmanager

    from tests import materials_acceptance as live

    package = tmp_path / "candidate.deb"
    signature = "a" * 64
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/llama-server").touch()
    (tmp_path / "VERSION.txt").write_text("0.22.0")
    for name in installed.customer_stack.SMARTXH_FILES:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"GGUF")
    observed = []

    @contextmanager
    def authenticated(path, checksum, *, work_root):
        assert work_root.parent == tmp_path and (work_root / ".vastarmorai-test").is_file()
        assert not installed_cli and (path, checksum) == (package, signature)
        observed.append("authenticated")
        yield tmp_path

    def soak_run(cli, root, args, snapshot, key):
        assert args.installed == installed_cli and args.soak == 30 and args.dual_mcp and args.same_origin
        assert cli.name == "vastarmorai-cli" and cli.is_relative_to(tmp_path) != installed_cli
        assert snapshot == tmp_path and key
        observed.append("soak")

    choice = ["--installed"] if installed_cli else ["--package", str(package), "--sha256", signature]
    argv = ["runner", "--llama-install", str(tmp_path), "--models-root", str(tmp_path), "--work-root", str(tmp_path),
            *choice, "--soak", "30"]
    monkeypatch.setattr(live.sys, "platform", "linux")
    monkeypatch.setattr(live.sys, "argv", argv)
    monkeypatch.setattr(live, "signal", SimpleNamespace(SIGALRM=1, SIGTERM=2, SIGHUP=3, SIGINT=4,
                                                        signal=lambda *_: None, alarm=lambda *_: None))
    monkeypatch.setattr(live, "verified_bundle", authenticated)
    monkeypatch.setattr(live, "stage_test_launchers", lambda *args: observed.append("staged"))
    monkeypatch.setattr(live.deep_samples, "snapshot", lambda *args, **kw: tmp_path)
    monkeypatch.setattr(soak, "run", soak_run)
    live.main()
    assert observed == (["soak"] if installed_cli else ["authenticated", "staged", "soak"])
    output = capsys.readouterr().out
    assert ("verifiedFrozenPackage" in output) != installed_cli
    assert (signature in output) != installed_cli
    assert "systemInstallation" in output and not list(tmp_path.glob("materials-live-*"))
    for wrong in (argv[:-1] + ["29"], argv + ["--browser"], argv + ["--switch-context", "12345"],
                  argv + ["--hybrid"], argv + ["--migrate"],
                  argv + ["--sha256", signature] if installed_cli else argv[:-4] + ["--soak", "30"]):
        monkeypatch.setattr(live.sys, "argv", wrong)
        with pytest.raises(SystemExit) as failure:
            live.main()
        assert failure.value.code == 2


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("fault", ["", "unconfirmed", "sameGeneration", "noDiscard", "differentPosition", "tooLate"])
def test_policy_switch_needs_a_discard_and_new_completed_same_position(tmp_path, streaming, fault):
    from tests import materials_transitions as transitions

    library = "d" * 32
    value = "c" * 64
    origin = "a" * 64
    execution = "b" * 64
    purpose = "understand" if streaming else "validity"
    identity = "wave=1 request=2 slot=3"
    row = dict(wave=1, request=2, slot=3, input=value, revision=library + ":1:5", stage=purpose, purpose=purpose,
               position=origin, generation=19, effort="low", execution=execution, streaming=streaming, new="high")
    events = []
    for key, stamp, level, generation, worker, position in (
            (identity, 7, "low", 19, execution, origin),
            ("wave=2 request=5 slot=3", 27, "high", 19 if fault == "sameGeneration" else 20,
             "e" * 64, "f" * 64 if fault == "differentPosition" else origin)):
        events.append(f"materials-vision outbound model=Demo purpose={purpose} reasoning={level} monotonic_ns={stamp} "
                      f"{key} field=present stage={purpose} generation={generation} revision={row['revision']} "
                      f"input={value} execution={worker} position={position}")
    trace = [(6, "dispatch"), (8, "prefill")]
    if streaming:
        trace.append((9, "streaming"))
    trace += [(14, "cancel"), (15, "unreleased" if fault == "unconfirmed" else "released")]
    for stamp, kind in trace:
        events.append(f"materials-vision {kind} monotonic_ns={stamp} purpose={purpose} {identity}")
    for stamp, state in ((11, "invalidated"), (17, "discarded")):
        if fault == "noDiscard" and state == "discarded":
            continue
        events.append(f"materials-vision-policy event={state} {identity} eventNs={stamp} submitted=1 policyChanged=1 "
                      f"resultDiscarded={int(state == 'discarded')} foreground=0 hardCancel=0 queueChanged=0 "
                      f"normalTerminal=0 deadlineNs={14 if fault == 'tooLate' else 19}")
    events.append(f"materials-vision complete monotonic_ns=29 purpose={purpose} wave=2 request=5 slot=3")
    (tmp_path / "supervisor.log").write_text("\n".join(events))
    if fault:
        with pytest.raises((AssertionError, ValueError)):
            transitions._lane(tmp_path, row, library)
    else:
        transitions._lane(tmp_path, row, library)


@pytest.mark.parametrize("outcome", ["approved", "zero", "unrelated", "partial", "denied"])
def test_transition_waits_for_independent_permission_on_its_baseline(
        tmp_path, monkeypatch, capsys, outcome):
    from tests import materials_transitions as transitions

    clock = SimpleNamespace(now=100)
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda _: setattr(clock, "now", clock.now + 1)
    owner = "sensitive-test-owner"

    def current(_):
        preview = dict(allowed=int(clock.now >= 103 and outcome not in ("zero", "denied")), pending=0,
                       denied=int(outcome == "denied"), retry=0, unavailable=False)
        return dict(revision="r", running=False, visionStatus="ready", publicPreview=preview,
                    visionProgress=dict(unreleased=0, active=0))

    def eligibility(*_):
        permitted = clock.now >= 103 and outcome in ("approved", "partial")
        return {"baseline.png": [dict(public=permitted, records=1 if outcome == "partial" else 2, originals=2)]}

    snapshot = dict(revision="r", jobs=[], batches=[dict(id="batch", status="completed")],
                    entries=[dict(name="baseline.png", id=owner)])
    monkeypatch.setattr(transitions, "time", clock)
    monkeypatch.setattr(transitions, "status", current)
    monkeypatch.setattr(transitions, "_status", lambda _: snapshot)
    monkeypatch.setattr(transitions.materials_visuals, "review_state", eligibility)
    args = (None, "batch", {"levels": []}, tmp_path, {"baseline.png"})
    if outcome == "approved":
        _, _, location = transitions._watch(*args)
        assert location == evidence.position_digest([owner, 0, 0]) and clock.now >= 103
    else:
        with pytest.raises(AssertionError, match="基准图"):
            transitions._watch(*args)
    output = capsys.readouterr().out
    assert "reviewEligibility" in output and owner not in output


def test_completed_review_of_another_page_cannot_replace_baseline_evidence(tmp_path):
    library = "e" * 32
    position = evidence.position_digest(["entry", 0, 0])
    identity = "wave=2 request=8 slot=1"
    (tmp_path / "supervisor.log").write_text(
        f"materials-vision outbound model=Demo purpose=public_review reasoning=high monotonic_ns=1 {identity} "
        f"field=present stage=public_review generation=4 revision={library}:1:1 "
        f"input={'1' * 64} execution={'2' * 64} position={position}\n"
        f"materials-vision complete monotonic_ns=3 purpose=public_review {identity}\n")
    args = tmp_path, "Demo", "high", 0, {"public_review"}
    assert evidence.outbound(*args, library=library, public_position=position) == ["public_review"]
    with pytest.raises(AssertionError, match="指定公开图片"):
        evidence.outbound(*args, library=library, public_position=evidence.position_digest(["entry", 1, 0]))


def test_transition_sources_retain_no_text_layer_and_only_change_embedded_values():
    pytest.importorskip("PySide6.QtPdf")
    from PySide6.QtGui import QImage
    from tests import materials_transitions as transitions
    from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments

    source = {}
    for name, data in transitions._scans().items():
        part, = iter_fragments(name, data)
        assert not part["text"] and part["image"]
        source[name] = part

    def darkest(key):
        image = QImage.fromData(source[key]["image"]).convertToFormat(QImage.Format.Format_Grayscale8)
        return min(bytes(image.constBits()))

    assert darkest("blank.pdf") == 255 and 100 < darkest("faint.pdf") < 250
    original, changed = source["native.png"], source["conflict.png"]
    assert original["image"] == changed["image"] and original["records"][1] == changed["records"][1]
    assert original["records"][0]["median"] == 126.4 and changed["records"][0]["median"] == 912.3


@pytest.mark.parametrize("bad_revival", [False, True])
def test_restart_checks_read_only_receipt_and_task_against_the_live_wal(
        tmp_path, monkeypatch, bad_revival, capsys):
    from contextlib import closing
    import sqlite3

    run = "a" * 32
    ticket = soak._ticket()
    receipt = dict(id=ticket["id"], runId=run, receipt="b" * 64)
    requests = []

    def handle(message):
        action = message.url.path.rsplit("/", 1)[-1]
        requests.append(action)
        if action == "status":
            assert json.loads(message.content) in (receipt, ticket)
            return httpx.Response(200, json={"runId": run, "state": "incomplete", "current": False})
        if action == "completions":
            assert message.headers[soak.TASK_HEADER] == ticket["token"]
        return httpx.Response({"start": 409, "heartbeat": 404, "finish": 404, "completions": 409}[action])

    monkeypatch.setattr(soak, "_ask", lambda *_: httpx.Client(base_url="http://localhost",
                                                               transport=httpx.MockTransport(handle)))
    with closing(sqlite3.connect(tmp_path / "analytics.sqlite3")) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE webui_tasks(id,run_id,state,ended,inference_started)")
        conn.execute("INSERT INTO webui_tasks VALUES (?,?,?,100,10)",
                     (ticket["id"], run, "completed" if bad_revival else "incomplete"))
        conn.commit()
        args = ("", "", (ticket, receipt), run, tmp_path / "materials.sqlite3")
        if bad_revival:
            with pytest.raises(AssertionError):
                soak._check_chat(*args)
        else:
            soak._check_chat(*args)
    assert requests == ["status", "status", "finish", "heartbeat", "start", "completions", "status", "status"]
    output = capsys.readouterr().out
    assert ticket["token"] not in output and receipt["receipt"] not in output


@pytest.mark.parametrize("minutes", [30, 480])
def test_sustained_run_requires_active_foreground_and_completed_background(monkeypatch, capsys, minutes):
    from contextlib import nullcontext

    seconds, calls, jobs, logins = [0], [], [], []

    def request(message):
        path = message.url.path
        if path == soak.API_PATH + "/login":
            logins.append(seconds[0])
            return httpx.Response(200, headers={"Set-Cookie": f"session={len(logins)}; Path=/"},
                                  json={"authenticated": True, "csrfToken": f"csrf-{len(logins)}"})
        if path == soak.API + "/export":
            return httpx.Response(403)
        assert seconds[0] < logins[-1] + installed.SESSION_SECONDS
        assert message.headers["Cookie"] == f"session={len(logins)}"
        assert message.headers["X-CSRF-Token"] == f"csrf-{len(logins)}"
        if path == soak.API + "/status":
            return httpx.Response(200, json=dict(available=True, documentCount=1, assetCount=1,
                                                 visionProgress={"unreleased": 0}, running=False, visionStatus="ready"))
        body = json.loads(message.content)
        assert path == soak.API + "/settings" and body["settings"] == {"maxVersions": 1}
        return httpx.Response(200, json=body)

    def submit(client, files, *, mode):
        assert mode == "append" and len(files) == 1
        jobs.append(next(iter(files.values())))
        return len(jobs)

    monkeypatch.setattr(soak, "time", SimpleNamespace(monotonic=lambda: seconds[0],
                                                      sleep=lambda delta: seconds.__setitem__(0, seconds[0] + delta)))
    monkeypatch.setattr(installed, "time", soak.time)
    monkeypatch.setattr(soak.installed, "sync_settings", lambda c: {"revision": 1})
    monkeypatch.setattr(soak, "_ask", lambda *_: nullcontext("chat"))
    monkeypatch.setattr(soak, "catalog", lambda c: {"items": [1]})
    monkeypatch.setattr(soak, "_runtime", lambda *_: (None, {"runId": "active"}))
    monkeypatch.setattr(soak, "_status", lambda c: {
        "batches": [dict(id=len(jobs), status="completed", done=1, total=1)]})
    monkeypatch.setattr(soak, "_verify_note", lambda *args: None)
    monkeypatch.setattr(soak.cases, "_submit", submit)
    monkeypatch.setattr(soak.latency, "_request", lambda *args: calls.append(1))
    with installed.AdminClient("http://127.0.0.1:8010", lambda: None, transport=httpx.MockTransport(request)) as client:
        client.login("private-password")
        soak._sustain(client, "", None, "Demo", "", "active", minutes, b"note", "23 L/min")
    assert seconds[0] == minutes * 60 and len(calls) >= minutes and len(set(jobs)) == len(jobs) == minutes // 5
    assert logins == ([0] if minutes == 30 else [0, 6 * 3600])
    output = capsys.readouterr().out
    assert "private-password" not in output and "csrf-" not in output
    summary = json.loads(output.splitlines()[-1])
    assert summary["completedBatches"] == len(jobs) and summary["retainedVersions"] == 1


@pytest.mark.parametrize("fault", [
    "", "truncated", "other", "empty", "missing", "blank", "duplicate", "wrongType", "wrongRole",
    "payload", "choice", "message", "call", "function",
])
async def test_pending_shutdown_requires_an_unexecuted_complete_query(monkeypatch, fault):
    ticket = soak._ticket()
    receipt = {"receipt": "proof"}
    monkeypatch.setattr(soak, "_start", lambda *_: (ticket, receipt))
    tool = {"type": "function", "function": {"name": soak.KNOWLEDGE_TOOL}}
    requests = []

    def dispatch(request):
        requests.append(request.url.path)
        assert request.headers[soak.TASK_HEADER] == ticket["token"]
        body = json.loads(request.content)
        assert body["tool_choice"] == "required" and body["tools"] == [tool]
        assert 0 < body["max_tokens"] <= 1024
        assert body["chat_template_kwargs"]["enable_thinking"] is False
        function = {"name": "other" if fault == "other" else soak.KNOWLEDGE_TOOL,
                    "arguments": json.dumps({"query": " " if fault == "empty" else "measurement"})}
        call = {"id": "call-1", "type": "function", "function": function}
        message = {"role": "assistant", "tool_calls": [call]}
        choice = {"finish_reason": "length" if fault == "truncated" else "tool_calls", "message": message}
        payload = {"choices": [choice]}
        if fault == "missing":
            del call["id"]
        elif fault == "blank":
            call["id"] = " "
        elif fault == "duplicate":
            message["tool_calls"].append(call.copy())
        elif fault == "wrongType":
            call["type"] = "other"
        elif fault == "wrongRole":
            message["role"] = "user"
        for name, part in (("payload", payload), ("choice", choice), ("message", message),
                           ("call", call), ("function", function)):
            if fault == name:
                part["truncated"] = True
        return httpx.Response(200, json=payload)

    @asynccontextmanager
    async def connect(gateway, model):
        async with httpx.AsyncClient(base_url=gateway, transport=httpx.MockTransport(dispatch)) as client:
            yield SimpleNamespace(client=client, tools=[tool])

    monkeypatch.setattr(soak.customer_stack, "connect", connect)
    pending = soak._waiting_tool("http://localhost", "key", "model", "run")
    if fault:
        with pytest.raises(AssertionError):
            await pending
    else:
        assert await pending == (ticket, receipt)
    assert requests == [soak._CHAT]


@pytest.mark.parametrize("action,outcome", [
    ("revoke", "completed"), ("revoke", "early"), ("revoke", "failed"),
    ("withdraw", "completed"), ("withdraw", "failed"),
])
def test_migration_waits_for_new_job_and_exact_publication(tmp_path, monkeypatch, action, outcome):
    from contextlib import closing
    from dataclasses import replace
    import sqlite3

    from tests import materials_migration as migration

    db = tmp_path / "迁入 演练.sqlite3"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(f"PRAGMA application_id={database.APPLICATION_ID}")
        conn.execute(f"PRAGMA user_version={database.FORMAT}")
        conn.execute("CREATE TABLE versions(id INTEGER PRIMARY KEY AUTOINCREMENT)")
        conn.execute("INSERT INTO versions VALUES (21)")
        conn.execute("DELETE FROM versions")
    initial = database.Head(7, 5, None, 11, "library", 2)
    protected = replace(initial, epoch=12)
    final = replace(protected, active=22, previous=7, epoch=13, operation=3) if action == "revoke" else protected
    service = SimpleNamespace(head=initial)
    previous = dict(action=action, id="old", status="completed", done=1, total=1)
    states = [(initial, None), (protected, "running"),
              (protected if outcome == "early" else final, "failed" if outcome == "failed" else "completed")]
    posts = []

    def status(_):
        head, state = states.pop(0)
        service.head = head
        jobs = [previous]
        if state:
            jobs.append(dict(previous, id="new", status=state, done=int(state == "completed")))
        return dict(revision=head.revision, jobs=jobs)

    def post(url, json):
        posts.append(json)
        return httpx.Response(200 if len(posts) == 1 else 409, request=httpx.Request("POST", url), json={"ok": True})

    monkeypatch.setattr(migration, "_status", status)
    monkeypatch.setattr(database, "head", lambda _: service.head)
    monkeypatch.setattr(migration, "time", SimpleNamespace(monotonic=lambda: 1, sleep=lambda _: None))
    client = SimpleNamespace(post=post)
    if outcome == "completed":
        assert migration._action(client, db, "item", action) == final
        assert posts == [dict(id="item", action=action, revision=initial.revision)] * 2
    else:
        with pytest.raises(AssertionError):
            migration._action(client, db, "item", action)
        assert len(posts) == 1
    assert not states
