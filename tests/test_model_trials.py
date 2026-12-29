"""No GPU, website or browser is needed to verify the comparison protocol."""
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import httpx
import pytest

from tests import customer_stack, model_trials as trials
from tests.evidence_fixtures import reviewed
from tests.fixtures.manual_store import _publish, _request, _withdraw, repo
from tests.model_stream import StreamTrace
from vastarmorai_mcp_materials import knowledge
from vastarmorai_mcp_materials.config import MaterialSettings
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL
from vastarmorai_service_manager.materials_sync import knowledge_store, knowledge_understand, review_manual


def _sample():
    return dict(url="https://www.vastarmor.com.cn/product/", text="测试样本 32 GB",
                question="容量是多少？", expected="32 GB")


def test_small_sources_are_checked_and_the_answer_key_stays_separate():
    product = _sample()
    service = _sample() | dict(url="https://www.vastarmor.com.cn/service/", text="期限 6 个月", expected="6 个月")
    cases = trials._text_cases(dict(service=service, product=product))
    assert [c.source for c in cases] == [product["text"].encode(), service["text"].encode()]
    for change in ({"expected": "33 GB"}, {"url": "https://www.vastarmor.com.cn.test/"},
                   {"url": "https://www.vastarmor.com.cn/?private=1"}, {"question": " "}):
        with pytest.raises(ValueError):
            trials._text_cases(dict(product=product | change, service=service))


def _frame(finish=None, **delta):
    payload = {"choices": [{"delta": delta, "finish_reason": finish}]}
    return "data: " + json.dumps(payload) + "\n\n"


_DONE = "data: [DONE]\n\n"
_CASE = trials.Case("memory.txt", b"data", "容量", "32 GB")
_MATCH = "测试样本容量 32 GB"
_POINT = dict(state="automatic", text=_MATCH, location="第 1 段")


def test_literal_matches_use_the_full_public_answer_tool_and_review_before_log_limits(capsys):
    review = "公开内容" * 300 + _MATCH
    function = {"name": KNOWLEDGE_TOOL, "arguments": json.dumps({"query": "容量"})}
    content = "来源" * 2000 + review
    trace = {"answer": review + "\n依据：" + _MATCH, "steps": [
        {"call": {"function": function}, "result": {"results": [{"content": content}]}},
    ]}
    point = _POINT | {"queue": "automatic", "text": trials._public(review)}
    result = trials._evidence(_CASE, trace, [point])
    assert result["matchesAnswer"] and result["matchesTool"] and result["matchesQuote"]
    assert result["locations"] == [_POINT["location"]]
    assert result["evidence"] == [content] and result["answer"] == trace["answer"]
    trials._emit("answer", **result)
    logged = json.loads(capsys.readouterr().out)
    assert logged["answer"] == review[:1024] and logged["evidence"] == [content[:1024]]
    assert all("32 GB" in hit for hit in logged["answerTailHits"]) and len(logged["answerTailHits"]) == 2
    assert "32 GB" in logged["toolTailHits"][0]["excerpts"][0]
    trace["answer"] += " Bearer private-data"
    trace["steps"][0]["result"]["results"][0]["content"] += " Bearer private-data"
    blocked = trials._evidence(_CASE, trace, [point])
    assert not blocked["answerTailHits"] and not blocked["toolTailHits"] and "private-data" not in str(blocked)


@pytest.mark.parametrize("fault", ["", "deferred", "withheld", "withdrawn", "digest", "original", "revision"])
def test_published_literal_has_a_location_even_when_there_are_no_opinions(repo, fault):
    fact = "工包卡为两年质保。"
    case = trials.Case("service.txt", fact.encode(), "工包卡", "两年")
    item = _request(repo, dataset=trials._DATASET, data=case.source)
    part = knowledge_understand.extract(dict(location="正文", text=fact))
    if fault != "deferred":
        part.update(facts=part["candidates"], approved=part["candidates"], pending=[])
    if fault == "withheld":
        part["safety"] = "blocked"
    elif fault != "deferred":
        part["automatic"] = part["candidates"]
    item.update(name=case.name, related={}, fragments=[part])
    _publish(repo, reviewed(item))
    if fault == "withdrawn":
        _withdraw(repo)
    state = dict(entries=knowledge_store.list_entries(repo), revision=repo.head().revision)
    assert not list(review_manual.rows(repo))
    if fault in {"digest", "revision", "original"}:
        if fault == "digest":
            state["entries"][0]["digest"] = "0" * 64
        elif fault == "original":
            case = replace(case, source=b"replaced")
            state["entries"][0]["digest"] = sha256(case.source).hexdigest()
        else:
            state["revision"] = "stale"
        with pytest.raises(ValueError):
            trials._published(repo.path, state, [case])
        return
    rows = trials._published(repo.path, state, [case])[case.name]
    view = repo.snapshot()
    result = knowledge.search(MaterialSettings(Path("."), 5, 10, 6000, 24000),
                              view.head, view.knowledge, case.question, 5)
    assert bool(result["results"]) == (not fault)
    # An old or unrelated tool response containing the number is not proof for an unpublished sentence.
    if fault:
        result = {"results": [{"content": fact}]}
    function = {"name": KNOWLEDGE_TOOL, "arguments": json.dumps({"query": case.question})}
    trace = {"steps": [{"call": {"function": function}, "result": result}], "answer": "两年\n依据：" + fact}
    observed = trials._evidence(case, trace, rows)
    assert observed["matchesQuote"] == (not fault)
    assert observed["locations"] == ([] if fault else ["正文"])


@pytest.mark.parametrize("source", [
    _frame("stop", content="ok"), _frame(content="ok") + _DONE,
    _frame("length", content="ok") + _DONE, _frame("stop", content="ok") + _DONE * 2,
    _frame("tool_calls", tool_calls=[{"index": 1}]) + _DONE, 'data: {"error": true}\n\n' + _DONE,
])
async def test_incomplete_sse_cannot_pass_as_an_answer(source):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=source))
    async with httpx.AsyncClient(transport=transport, base_url="http://mock") as client:
        stream = StreamTrace(client)
        with pytest.raises(ValueError):
            await stream.post("/v1/chat/completions", json={}, headers={})
        assert not stream.calls and not stream.replies


@pytest.mark.parametrize("trial", [0, 1])
async def test_failed_turn_reports_only_stage_and_numeric_http_status(trial, capsys):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(429, text="private-data body")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="https://private-data") as client:
        chat = customer_stack.Chat(client, None, [], "example", model_key="private-data")
        row = await trials._turn(chat, _CASE, [], trial)
    output = capsys.readouterr()
    assert len(requests) == 1 and "private-data" not in output.out + output.err
    assert json.loads(output.out) == row | {"event": "answer" if trial else "warmup"}
    assert row["stage"] == ("answer" if trial else "warmup")
    assert row["error"] == "HTTPStatusError" and row["httpStatus"] == 429
    assert row.get("replay") == ("no_complete_frames" if trial else None)


@pytest.mark.parametrize(("state", "answer", "value", "evidence", "cited"), [
    ("automatic", "32GB", _MATCH, _MATCH, True),
    ("automatic", "132 GB", _MATCH, _MATCH, True),
    ("automatic", "32GB", _MATCH, "32 GB", False),
    ("automatic", "32GB", _MATCH, "容量未知", False),
    ("deferred", "32GB", _MATCH, _MATCH, False),
    ("automatic", "32GB", "异源 32 GB", "异源 32 GB", False),
])
async def test_model_replies_tool_hits_review_positions_and_quotes_are_independent(
        state, answer, value, evidence, cited):
    requests = []
    tools = []

    def respond(request):
        payload = json.loads(request.content)
        assert payload["stream"] and payload["model"] == "example"
        requests.append(payload)
        if len(requests) == 1:
            body = (_frame(content="检索") + _frame(tool_calls=[{"index": 0, "id": "q"}])
                    + _frame(tool_calls=[{"index": 0, "function": {"name": KNOWLEDGE_TOOL, "arguments": "{"}}])
                    + _frame(tool_calls=[{"index": 0, "function": {"arguments": '"query":"容量"}'}}])
                    + _frame("tool_calls"))
        else:
            assert payload["messages"][-1] == {"role": "tool", "tool_call_id": "q", "content": value}
            body = (_frame(reasoning_content="不要保留") + _frame(content=answer)
                    + _frame("stop", content="\n依据：" + evidence)
                    + 'data: {"choices": [], "timings": {"predicted_per_second": 17}}\n\n')
        return httpx.Response(200, text=body + _DONE)

    async def call_tool(name, params):
        assert name == KNOWLEDGE_TOOL and params == {"query": "容量"}
        tools.append(name)
        return SimpleNamespace(isError=False, content=[SimpleNamespace(text=value, type="text")],
                               structuredContent={"results": [{"content": value}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://mock") as client:
        chat = customer_stack.Chat(client, SimpleNamespace(call_tool=call_tool),
                                   [{"function": {"name": KNOWLEDGE_TOOL}}], "example")
        row = await trials._turn(chat, _CASE, [_POINT] if state == "automatic" else [], 1)
    assert row["matchesAnswer"] is (answer == "32GB")
    assert row["matchesTool"] and row["matchesQuote"] is cited
    assert row["tokensPerSecond"] == 17 and row["firstAnswerMs"] is not None
    assert "firstAnswerMs" not in row["calls"][0]
    assert "不要保留" not in str(row) and len(requests) == 2
    direct = cited and row["matchesAnswer"]
    assert row.get("replay") == (None if direct else "same") and len(tools) == (1 if direct else 2)


async def test_exactly_one_warmup_and_three_rounds_do_not_assert_model_quality(monkeypatch):
    calls = []

    @asynccontextmanager
    async def connected(gateway, model):
        yield SimpleNamespace(tools=[{"function": {"name": KNOWLEDGE_TOOL}}])

    async def turn(chat, case, rows, trial):
        calls.append((trial, case.name))
        return dict(error=None, firstAnswerMs=1, elapsedMs=2, tokensPerSecond=None, matchesAnswer=False,
                    matchesQuote=False, matchesTool=False, locations=[])

    monkeypatch.setattr(customer_stack, "connect", connected)
    monkeypatch.setattr(trials, "_turn", turn)
    names = ["product", "service", "chart"]
    cases = [replace(_CASE, name=name) for name in names]
    assert await trials._questions("example", "url", cases, dict.fromkeys(names, []), lambda: None)
    assert calls == [(0, names[0]), *((i, name) for i in range(1, 4) for name in names)]


def test_batch_waits_for_publication_and_verifies_the_original(monkeypatch):
    entry = {"name": _CASE.name, "digest": sha256(_CASE.source).hexdigest()}
    batch = dict(id="x", dataset=trials._DATASET, total=1, understood=1, partial=0, skipped=0, done=1)
    done = dict(entries=[entry], jobs=[dict(batchId="x", status="completed")],
                batches=[dict(batch, status="completed")])
    states = iter([dict(entries=[], jobs=[], batches=[], revision="first"), done])
    monkeypatch.setattr(trials.knowledge_live, "_status", lambda client: next(states))
    submitted = []
    monkeypatch.setattr(trials.knowledge_live, "_upload", lambda *args: submitted.append(args))
    files = {_CASE.name: _CASE.source}
    assert trials._upload(None, files, lambda: None) == done
    assert submitted == [(None, trials._DATASET, "first", files)]


def test_supplement_budget_separates_batches_and_candidates(tmp_path):
    line = "materials-review-retry kind=fact missing=2\n"
    sent = ("materials-vision outbound model=m purpose={} reasoning=high monotonic_ns=234 "
            "wave=1 request=123 slot=0 field=present stage={} generation=1\n")
    (tmp_path / "supervisor.log").write_text(line + "materials-review-retry kind=row missing=1\n"
                                              + sent.format("align", "verify") + sent.format("verify", "verify"))
    (tmp_path / "supervisor.log.1").write_text(line + sent.format("synthesize", "understand"))
    (tmp_path / "gateway.log").write_text(line)
    assert trials._background(tmp_path) == {
        "supplements": {"batches": {"fact": 2, "row": 1}, "candidates": {"fact": 4, "row": 1}},
        "outboundByStage": {"verify": 2, "understand": 1},
    }


@pytest.mark.parametrize("mismatch", ["", "listing", "totals", "detail"])
def test_mixed_queue_totals_location_and_private_fields(mismatch, capsys):
    entries = [dict(id="entry", name="chart.png", version=1, restriction="private-data",
                    skipped=["private-data"], state="ready", fragments=1, unverifiedCount=0,
                    unreviewedTextCount=0)]
    counts = dict(pending=0, conflict=0, automatic=1, restricted=0, deferred=1)
    wrong = counts | dict(deferred=0)

    def respond(request):
        meta = dict(version=1, revision="rev", epoch=4)
        if request.url.path.endswith("/review-sheets"):
            assert request.url.params["state"] == "all"
            row = dict(entryId="entry", sheetId="sheet", counts=wrong if mismatch == "listing" else counts)
            return httpx.Response(200, json=dict(meta, items=[row], total=1,
                                                 totals=wrong if mismatch == "totals" else counts))
        items = [dict(_POINT, queue="automatic", original={"text": "private-data"}),
                 dict(state="pending", queue="deferred", text="Bearer private-data", location="/private-data"),
                 dict(state="approved", queue=None, text="user@private-data.example")]
        return httpx.Response(200, json=dict(meta, items=items, total=3, snapshot="s",
                                             counts=wrong if mismatch == "detail" else counts))

    with httpx.Client(base_url="http://mock", transport=httpx.MockTransport(respond)) as client:
        state = dict(revision="rev", entries=entries)
        if mismatch:
            with pytest.raises(AssertionError):
                trials._reviews(client, state)
            return
        trials._reviews(client, state)
    output = capsys.readouterr().out
    assert "private-data" not in output and _MATCH in output
    entry, review, summary = map(json.loads, output.splitlines())
    assert review["items"][1]["queue"] == "deferred"
    assert entry["restricted"] and entry["skipped"] == 1 and summary["counts"] == counts


@pytest.mark.parametrize("fault", ["load", "cleanup", "preflight", "shared", "samples", "upload", "materialsIndex",
                                   "knowledgeIndex", "questions", ""])
def test_same_package_and_samples_in_three_isolated_profiles(tmp_path, monkeypatch, capsys, fault):
    cases, verified, profiles = [], [], []
    samples = tmp_path / "private-data 资料.json"
    if fault != "samples":
        samples.write_text(json.dumps(dict(product=_sample(), service=_sample())))
    package = tmp_path / "demo"
    package.touch()
    binary = tmp_path / "bin" / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    binary.parent.mkdir()
    binary.touch()
    digest = "0" * 64
    monkeypatch.setattr(sys, "argv", ["model_trials", str(package), digest, "--samples", str(samples),
                                    "--llama-install", str(tmp_path), "--models-root", str(tmp_path),
                                    "--work-root", str(tmp_path)])
    monkeypatch.setattr(trials, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(trials, "signal", SimpleNamespace(SIGTERM=15, SIGHUP=1, signal=lambda *args: None))
    checked = []

    def expected(source, root, name):
        checked.append(name)
        if (fault == "shared" and name == trials.model_presets.EMBEDDING
                or fault == "preflight" and name == trials._MODELS[1]):
            raise FileNotFoundError(str(tmp_path / "private-data"))

    monkeypatch.setattr(trials.model_presets, "expected", expected)
    monkeypatch.setattr(trials, "stage_test_launchers", lambda *args: None)
    monkeypatch.setattr(trials, "_chart", lambda: b"raster")

    @contextmanager
    def workspace(parent, prefix):
        assert parent == tmp_path and not any(p.exists() for p in profiles)
        with TemporaryDirectory(prefix=prefix, dir=parent) as root:
            profiles.append(Path(root))
            yield profiles[-1]

    @contextmanager
    def verify(package, checksum, *, work_root):
        assert package.is_absolute() and checksum == digest and work_root == profiles[-1]
        verified.append(work_root)
        (work_root / "VERSION.txt").write_text("1.0.0")
        yield work_root

    original_trial = trials._trial

    def phase(name, result):
        def run(*args):
            if fault == name:
                request = httpx.Request("GET", "https://private-data/", headers={"Authorization": "private-data"})
                httpx.Response(503, request=request, text="private-data body").raise_for_status()
            return result
        return run

    @contextmanager
    def deployment(*args):
        with httpx.Client(base_url="https://private-data", transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"cursor": "next", "samples": []}))) as client:
            yield client, "", None, None

    state = {"revision": "v"}
    monkeypatch.setattr(trials.materials_installed, "deployment", deployment)
    monkeypatch.setattr(trials.materials_live, "_runtime", lambda *args: (None, {"runId": "run"}))
    monkeypatch.setattr(trials, "_upload", phase("upload", state))
    monkeypatch.setattr(trials.materials_installed, "_index_ready", phase("materialsIndex", (None, {})))
    monkeypatch.setattr(trials, "_knowledge_ready", phase("knowledgeIndex", {}))
    monkeypatch.setattr(trials.materials_installed, "status", lambda client: state)
    monkeypatch.setattr(trials, "_reviews", lambda *args: None)
    monkeypatch.setattr(trials, "_published", lambda *args: {})
    monkeypatch.setattr(trials, "_questions", phase("questions", None))

    def trial(cli, profile, args, inputs):
        assert cli.parent.parent == profile.parent == verified[-1] and args.materials_only and args.hybrid
        assert len(inputs) == 3 and inputs[-1].source == b"raster"
        cases.append((args.model, inputs))
        if len(cases) == 1:
            samples.unlink()
            if fault == "load":
                raise RuntimeError("simulate failed load")
            if fault == "cleanup":
                error = RuntimeError("private-data load failure")
                error.add_note(trials.materials_installed.DIAGNOSTIC_FAILURE + "OSError")
                error.add_note(trials.materials_installed.CLEANUP_FAILURE + "OSError: private-data")
                raise error
            if fault in {"upload", "materialsIndex", "knowledgeIndex", "questions"}:
                return original_trial(cli, profile, args, inputs)
        return True

    monkeypatch.setattr(trials.materials_installed, "workspace", workspace)
    monkeypatch.setattr(trials, "verified_bundle", verify)
    monkeypatch.setattr(trials, "_trial", trial)
    if fault in ("shared", "samples"):
        with pytest.raises(SystemExit) as failed:
            trials.main()
        assert failed.value.code == 2 and not profiles and not cases
        assert checked == [trials.model_presets.EMBEDDING] and "private-data" not in capsys.readouterr().err
        return
    assert trials.main() == int(bool(fault))
    selected = list(trials._MODELS[:1] if fault == "cleanup" else trials._MODELS)
    assert checked == [trials.model_presets.EMBEDDING, *selected]
    if fault:
        output = capsys.readouterr()
        assert not output.err and "private-data" not in output.out
        failure, = [row for row in map(json.loads, output.out.splitlines()) if row["event"] == "trialFailed"]
        if fault == "preflight":
            assert failure == dict(event="trialFailed", stage="preflight", model=selected.pop(1),
                                   error="FileNotFoundError")
        elif fault == "load":
            assert failure["stage"] == "startup" and "httpStatus" not in failure and "secondaryFailures" not in failure
        elif fault == "cleanup":
            assert failure["stage"] == "startup" and failure["error"] == "RuntimeError"
            assert failure["secondaryFailures"] == ["cleanup", "diagnostics"]
        else:
            assert failure["stage"] == fault and failure["model"] == selected[0]
            assert failure["error"] == "HTTPStatusError" and failure["httpStatus"] == 503
    assert [name for name, _ in cases] == selected
    assert all(inputs is cases[0][1] for _, inputs in cases)
    assert len(set(verified)) == len(selected) and not any(p.exists() for p in profiles)


def test_wait_for_current_intake_vectors_including_permitted_images(monkeypatch):
    counts = dict(textDone=4, textTotal=4, imageDone=1, imageTotal=1)
    final = dict(revision="current", reason="", **counts)
    phases = iter([{}, dict(final, revision="old"), dict(final, textDone=0), dict(final, imageDone=0), final])
    waits = []
    monkeypatch.setattr(trials, "time", SimpleNamespace(monotonic=lambda: len(waits), sleep=waits.append))
    monkeypatch.setattr(trials.knowledge_live, "_status", lambda _: dict(revision="current", knowledgeIndex=next(phases)))
    assert trials._knowledge_ready(None, "current") == counts
    assert len(waits) == 4


@pytest.mark.parametrize(("status", "error"), [
    (dict(revision="new"), RuntimeError),
    (dict(revision="current", knowledgeIndex=dict(revision="current", reason="degraded")), RuntimeError),
    (dict(revision="current", knowledgeIndex=dict(revision="old")), TimeoutError),
])
def test_intake_index_must_not_hide_failure_or_change_of_edition(monkeypatch, status, error):
    ticks = iter([0, 0, 181])
    monkeypatch.setattr(trials, "time", SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None))
    monkeypatch.setattr(trials.knowledge_live, "_status", lambda _: status)
    with pytest.raises(error):
        trials._knowledge_ready(None, "current")
