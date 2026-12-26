"""Offline checks for synthetic DEB acceptance. No real installation or model is needed."""
from contextlib import asynccontextmanager, closing, contextmanager
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from starlette.testclient import TestClient

from tests import materials_acceptance as live, materials_installed as installed, materials_scenarios as cases
from tests.test_knowledge_intake import _ORIGIN, _PASSWORD, queue, server
from tests.test_knowledge_store import _publish, _request
from vastarmorai_service_manager.admin_auth import API_PATH


def test_context_is_limited_to_private_copy(tmp_path, monkeypatch):
    project = tmp_path / "校验 项目"
    config = tmp_path / "临时 配置/vastarmorai.json"
    monkeypatch.setattr(live.smoke, "PROJECT", project)
    name = "Model-v2.2"
    original = "[Model-v2.2]\nmodel = folder/model.gguf\nctx-size = 65536\n"
    for root in [project, config.parent]:
        path = root / "configure" / (name + ".ini")
        path.parent.mkdir(parents=True)
        path.write_text(original, encoding="utf-8")
    llama = {}
    reference = installed._test_preset(config, llama, name, None)
    assert reference.parent == project / "configure" and llama == {"modelsPreset": "./configure/" + reference.name}
    test = installed._test_preset(config, llama, name, 8192)
    assert installed._test_preset(config, llama, name, 8192) == test == Path(llama["modelsPreset"])
    assert test.read_text(encoding="utf-8") == original.replace("65536", "8192")
    assert path.read_text(encoding="utf-8") == reference.read_text(encoding="utf-8") == original
    with pytest.raises(ValueError):
        installed._test_preset(config, llama, "../model", 8192)
    with pytest.raises(ValueError):
        installed._test_preset(config, llama, name, 0)


@pytest.mark.parametrize("failure", [None, "chat", SystemExit, TimeoutError, KeyboardInterrupt])
def test_same_profile_restart_then_model_switch_or_cleanup(tmp_path, monkeypatch, capsys, failure):
    sessions = []
    marker = "private-test-only"

    @contextmanager
    def deployment(cli, root, args, snapshot, *, key, model_name, restart=None):
        assert not key and args.browser
        if not sessions:
            assert snapshot.is_file()
        else:
            assert sessions[-1][1] == "closed" and restart == (marker, None) and snapshot is None
        sessions.append([model_name, "open"])
        try:
            yield SimpleNamespace(base_url="http://127.0.0.1"), "", root / "home/data/profile/db", marker
        finally:
            sessions[-1][1] = "closed"

    def console():
        login, = (tmp_path / "build").glob("*/browser-login")
        assert login.read_text() == marker
        if os.name != "nt":
            assert login.stat().st_mode & 0o777 == 0o600
        yield "run\n"

    def exercise(*_):
        assert not list((tmp_path / "build").glob("*/browser-login"))
        if failure and failure != "chat":
            raise failure()
        return "native", ["聊天"] if failure == "chat" else []

    restored = []
    monkeypatch.setattr(live.sys, "stdin", console())
    monkeypatch.setattr(live.smoke, "PROJECT", tmp_path)
    monkeypatch.setattr(live, "_isolated", lambda *args: None)
    monkeypatch.setattr(installed, "deployment", deployment)
    monkeypatch.setattr(cases, "exercise", exercise)
    monkeypatch.setattr(cases, "restart", lambda *args: restored.append((args[3], args[-1])))
    args = SimpleNamespace(package=None, browser=True, model="A", switch_model="B")
    if failure and failure != "chat":
        with pytest.raises(failure):
            live.run(args)
    else:
        if failure == "chat":
            with pytest.raises(AssertionError, match="资料查询未通过"):
                live.run(args)
        else:
            live.run(args)
        assert restored == [("A", "native"), ("B", "auto")]
    assert all(state == "closed" for _, state in sessions)
    assert not list((tmp_path / "build").iterdir()) and marker not in capsys.readouterr().out


async def test_batch_retries_bind_original_draft_and_can_cancel_before_publication(server):
    with TestClient(server, base_url=_ORIGIN, headers={"Origin": _ORIGIN}, client=("127.0.0.1", 52000)) as client:
        login = client.post(API_PATH + "/login", json={"password": _PASSWORD}).raise_for_status().json()
        client.headers["X-CSRF-Token"] = login["csrfToken"]
        files = {"中文 验收.txt": "合成资料".encode()}
        cases._submit(client, files, draft=True)
        uid = cases._submit(client, files)
        batch = cases._batch(client, uid, "open")
        assert batch["total"] == 1
        client.post(cases._BASE + "cancel-batch",
                    json={"batchId": uid, "revision": batch["revision"]}).raise_for_status()
        assert cases._batch(client, uid, "cancelled")["done"] == 0


def test_model_trace_matches_phase_identity_omission_and_success_after_rotation(tmp_path):
    logs = tmp_path / "supervisor.log"
    old = tmp_path / "supervisor.log.1"
    request = ("materials-vision outbound model=Demo purpose=understand reasoning=webui-max "
               "monotonic_ns=150 wave=1 request=13 slot=7 field=omitted")
    done = "materials-vision complete monotonic_ns=200 purpose=understand wave=1 request=13 slot=7"
    old.write_text(request.replace("webui-max", "low").replace("=150", "=50") + "\n" + request)
    logs.write_text(done)
    read = cases.evidence.outbound
    assert read(tmp_path, "Demo", "webui-max", 100, {"understand"}) == ["understand"]
    for model, effort, start in [("Other", "webui-max", 100), ("Demo", "high", 100), ("Demo", "webui-max", 151)]:
        with pytest.raises(AssertionError):
            read(tmp_path, model, effort, start, {"understand"})
    for bad in [request.replace("omitted", "present"), request.replace("=13", "=12"), ""]:
        old.write_text(bad)
        with pytest.raises(AssertionError):
            read(tmp_path, "Demo", "webui-max", 100, {"understand"})
    old.write_text(request.replace("webui-max", "auto").replace("omitted", "present"))
    with pytest.raises(AssertionError):
        read(tmp_path, "Demo", "high", 100, {"understand"})
    old.write_text(request.replace("webui-max", "high").replace("omitted", "present"))
    with pytest.raises(AssertionError):
        read(tmp_path, "Demo", "high", 100, {"understand", "verify"})
    logs.write_text("")
    with pytest.raises(AssertionError):
        read(tmp_path, "Demo", "high", 100, {"understand"})


def test_reapproval_needs_new_generation_positive_case_and_persistent_veto():
    before = ("a", {"veto"}, 0)
    after = ("b", {"veto", "other"}, 0)
    stats = dict(allowed=1, pending=0, retry=0, denied=1, unavailable=False)
    cases.evidence.check_review(before, after, stats)
    for wrong in (before, ("b", {"other"}, 0)):
        with pytest.raises(AssertionError):
            cases.evidence.check_review(before, wrong, stats)
    for delta in (dict(retry=1), dict(allowed=0), dict(denied=0), dict(pending=1), dict(unavailable=True)):
        with pytest.raises(AssertionError):
            cases.evidence.check_review(before, after, stats | delta)


def test_official_pause_retries_once_and_keeps_failure(monkeypatch, tmp_path, capsys):
    db = cases.deep_samples.snapshot(tmp_path / "offline", challenge=True)
    actions = []
    activity = dict(publicPreview={}, visionStatus="ready", visionProgress={"unreleased": 0},
                    hybridStatus="disabled", revision="rev")
    monkeypatch.setattr(cases, "_status", lambda _: {"revision": "rev"})
    monkeypatch.setattr(cases, "status", lambda _: activity)
    monkeypatch.setattr(cases.evidence, "private", lambda *args: ("generation", set(), 3))
    monkeypatch.setattr(cases, "_official_idle", lambda *args: True)
    monkeypatch.setattr(cases, "_backfill", lambda _: actions.append("backfill"))
    with pytest.raises(RuntimeError, match="官网理解三次失败暂停"):
        cases._ready(None, db, False, retry_official=True)
    assert actions == ["backfill"] and "ordinaryFailures" in capsys.readouterr().out


async def test_current_edition_joins_the_original_instead_of_document_url(queue, server):
    repo = queue.repository
    item = _request(repo, dataset=cases._DATASET)
    item.update(reasoningEffort="low", overview="理解副本", processor="stable", executionProcessor="low-run")
    _publish(repo, item)
    with TestClient(server, base_url=_ORIGIN, headers={"Origin": _ORIGIN}, client=("127.0.0.1", 52000)) as client:
        login = client.post(API_PATH + "/login", json={"password": _PASSWORD}).raise_for_status().json()
        client.headers["X-CSRF-Token"] = login["csrfToken"]
        files = {item["name"]: item["data"]}
        assert set(cases._copies(client, repo.path, files, "low")) == {item["id"]}
        with pytest.raises(AssertionError):
            cases._copies(client, repo.path, files, "high")


async def test_lost_receipt_is_recovered_by_one_administrator_only(server, queue, monkeypatch, capsys):
    from tests import materials_soak as soak

    def new_session(*, base_url, headers, trust_env, timeout):
        assert base_url == _ORIGIN and headers == {"Origin": _ORIGIN}
        assert not trust_env and timeout > 0
        return closing(TestClient(server, base_url=base_url, headers=headers, client=("127.0.0.1", 52001)))

    monkeypatch.setattr(soak, "httpx", SimpleNamespace(Client=new_session))
    with TestClient(server, base_url=_ORIGIN, headers={"Origin": _ORIGIN}, client=("127.0.0.1", 52000)) as client:
        auth = client.post(API_PATH + "/login", json={"password": _PASSWORD}).raise_for_status().json()
        client.headers["X-CSRF-Token"] = auth["csrfToken"]
        operation = soak._batch_with_receipt(client, _PASSWORD, b"proof")
        batch, = cases._status(client)["batches"]
        assert batch["id"] == operation and batch["total"] == 1
        assert queue.load(queue.next_job(), 0)["data"] == b"proof"
        output = capsys.readouterr().out
        assert _PASSWORD not in output and auth["csrfToken"] not in output and operation not in output


@pytest.mark.parametrize("recovers", [True, False])
def test_synthetic_acceptance_reports_and_bounds_failed_child_retry(monkeypatch, recovers, capsys):
    posts = []
    batch = {"id": "batch", "status": "open", "total": 2}
    job = {"id": "child", "batchId": "batch", "action": "enrich", "status": "failed", "done": 0, "message": "临时失败"}

    def post(url, *, json):
        posts.append((url, json))
        if recovers:
            batch["status"] = "completed"
        return SimpleNamespace(raise_for_status=lambda: None)

    monkeypatch.setattr(cases, "_status", lambda _: {"batches": [batch], "jobs": [job], "entries": []})
    monkeypatch.setattr(cases.time, "sleep", lambda _: None)
    client = SimpleNamespace(post=post)
    if recovers:
        assert cases._batch(client, "batch", "completed")["status"] == "completed"
    else:
        with pytest.raises(RuntimeError, match="临时失败"):
            cases._batch(client, "batch", "completed")
    assert "临时失败" in capsys.readouterr().out
    assert posts == [(cases._BASE + "control", {"id": "child", "action": "retry"})]


@pytest.mark.parametrize("model", ["SmartXH", "Ornith"])
async def test_direct_hits_do_not_imply_chat_coverage(monkeypatch, model, capsys):
    from tests.test_materials_tool_contract import payload, wire

    prompts = []

    async def call(name, question):
        return wire(payload(name))

    async def turn(messages, trace):
        trace["finish_reason"] = "stop"
        prompts.append(trace["user"])
        trace["answer"] = "没有资料。"

    @asynccontextmanager
    async def connect(*args):
        yield SimpleNamespace(session=SimpleNamespace(call_tool=call), turn=turn)

    monkeypatch.setattr(cases.customer_stack, "connect", connect)
    failures = await cases._queries("gateway", SimpleNamespace(active=5, epoch=9), model, "")
    assert len(failures) == 2 and all(f"{model} 聊天" in failure for failure in failures)
    output = capsys.readouterr().out
    assert len(set(prompts)) == 2
    assert all("一行" in prompt and "23" not in prompt and "76" not in prompt for prompt in prompts)
    assert output.count('"matched": true') == 2 and output.count('"covered": false') == 2


def test_exhausted_summary_never_authorises_a_retry_or_reports_private_details(tmp_path, monkeypatch, capsys):
    wait = {"id": "private", "location": "不可外传", "attempts": 3}
    batch = {"id": "test", "status": "open", "total": 2}
    job = {"batchId": "test", "action": "enrich", "status": "failed", "done": 0, "message": "不可外传"}
    current = {"revision": "v1", "batches": [batch],
               "jobs": [dict(job, id="other"), dict(job, id="target", summaryWait=wait)]}
    activity = {"publicPreview": {}, "visionProgress": {"unreleased": 0}, "hybridStatus": "disabled"}
    monkeypatch.setattr(cases, "_status", lambda _: current)
    monkeypatch.setattr(cases, "status", lambda _: activity)
    monkeypatch.setattr(cases.evidence, "private", lambda *args: ("generation", set(), 3))
    db = cases.deep_samples.snapshot(tmp_path / "source", challenge=True)

    def get_wait(request):
        assert request.method == "GET" and request.url.path == cases._BASE + "official-wait"
        assert request.url.params["revision"] == "v1"
        return httpx.Response(200, json={"count": 1, "items": [wait]})

    with httpx.Client(base_url="http://unit", transport=httpx.MockTransport(get_wait)) as client:
        for check in (lambda: cases._batch(client, "test", "completed"), lambda: cases._backfill(client),
                      lambda: cases._ready(client, db, False, retry_official=True)):
            with pytest.raises(RuntimeError, match="需人工核查") as exc:
                check()
            output = capsys.readouterr().out + str(exc.value)
            assert "private" not in output and "不可外传" not in output


def test_manual_pdf_requires_both_original_modes_and_visible_page_without_optional_readings(capsys):
    pytest.importorskip("PySide6.QtPdf")
    from tests.evidence_fixtures import accepted
    from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_understand

    data = cases.knowledge_samples.samples()["manual.pdf"]
    fragment, = knowledge_files.iter_fragments("manual.pdf", data)
    page = knowledge_understand.extract(fragment) | {"summary": "合成设备不同档位的流量说明"}
    item = {"fragments": [page]}
    assert page["candidates"] and not page["facts"]
    with pytest.raises(AssertionError):
        cases._check_pdf(item)
    cases._check_pdf(accepted(item))
    report = capsys.readouterr().out
    assert all(text in report for text in ("BIRCH", "ECO", "26 L/min", "BOOST", "42 L/min"))
    assert page["summary"] not in report
    for wrong in (dict(visual=False), dict(location="PDF 第 2 页"), dict(summary=""), dict(facts=[]),
                  dict(text=page["text"].replace("26", "42")), dict(facts=[page["text"].splitlines()[0]])):
        with pytest.raises(AssertionError):
            cases._check_pdf({"fragments": [page | wrong]})
