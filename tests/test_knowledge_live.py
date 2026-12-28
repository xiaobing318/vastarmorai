"""Offline coverage of the small Linux package acceptance runner."""

from contextlib import asynccontextmanager, nullcontext
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import zlib

import httpx
import pytest

from tests import knowledge_live as live


@pytest.mark.parametrize("hybrid", [True, False])
@pytest.mark.parametrize("stop", [{"unreleased": 1}, {"reasonCode": "unreleased"}])
def test_automatic_wait_distinguishes_a_temporary_pause_from_a_permanent_stop(monkeypatch, tmp_path, hybrid, stop):
    states = iter([{"visionStatus": "paused"}, {"visionStatus": "unavailable", "visionProgress": stop}])
    monkeypatch.setattr(live, "_status", lambda _: {"entries": [{"state": "pending"}], "jobs": []})
    monkeypatch.setattr(live.materials_live, "status", lambda _: next(states))
    monkeypatch.setattr(live.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="已停派"):
        live._wait(None, tmp_path, hybrid, small=True)
    assert not list(states)


@pytest.mark.parametrize("hours", ["0", "25", "-1", "1.5"])
def test_bad_live_deadline_is_rejected_before_any_test_setup(monkeypatch, hours, capsys):
    monkeypatch.setattr(live.sys, "platform", "linux")
    monkeypatch.setattr(live.sys, "argv", [
        "tests.knowledge_live", "--package", "pkg", "--sha256", "digest", "--llama-install", "llama",
        "--models-root", "models", "--samples", "samples", "--timeout-hours", hours,
    ])
    monkeypatch.setattr(live, "_files", lambda *a, **kw: pytest.fail("unexpected sample scan"))
    with pytest.raises(SystemExit) as err:
        live.main()
    assert err.value.code == 2 and "--timeout-hours" in capsys.readouterr().err


def test_calibration_requires_exact_release(monkeypatch):
    monkeypatch.setattr(live, "__version__", "1.2.3")
    live._calibration_release("1.2.3")
    for rejected in ("1.2.2", "1.2.4"):
        with pytest.raises(ValueError, match="校准程序"):
            live._calibration_release(rejected)


@pytest.mark.skipif(live.sys.platform != "linux", reason="Linux calibration workspace")
@pytest.mark.parametrize("base", ["build", "自定义 scratch"])
@pytest.mark.parametrize("width", [0, 4])
def test_calibration_uses_the_packaged_marker_boundary(tmp_path, monkeypatch, base, width):
    from vastarmorai_service_manager import state
    from vastarmorai_service_manager.materials_sync import vision_calibration

    parent = tmp_path / base
    parent.mkdir()
    unrelated = parent / "build"
    unrelated.mkdir()
    (unrelated / "keep").write_bytes(b"existing")
    with live.ExitStack() as stack:
        root = live._workspace(stack, parent, width)
        assert root.is_relative_to(parent) and root.name.startswith("knowledge-live-p3_")
        assert root.parent != unrelated
        if width:
            assert root.parent.name == "build"
        else:
            assert root.parent == parent
        home = root / "stack/home"
        config = home / "config/vastarmorai.json"
        state.write_json(config, {})
        monkeypatch.setenv("VASTARMORAI_HOME", str(home))
        assert vision_calibration.testing(config) is None
        if width:
            live._calibration_width(root, width)
            marker = root / "calibration-width"
            assert marker.stat().st_mode & 0o777 == 0o600
            assert vision_calibration.testing(config) == root
            assert vision_calibration.width(root) == width
            marker.chmod(0o644)
            assert vision_calibration.testing(config) is None
    assert list(parent.iterdir()) == [unrelated] and (unrelated / "keep").read_bytes() == b"existing"


@pytest.mark.skipif(live.sys.platform != "linux", reason="Linux calibration workspace")
def test_killed_calibration_recovers_only_the_nested_private_build(tmp_path):
    script = """
import os, signal, sys
from pathlib import Path
from contextlib import ExitStack
sys.path.insert(0, sys.argv[1])
from tests import knowledge_live
with ExitStack() as stack:
    root = knowledge_live._workspace(stack, Path(sys.argv[2]), 3)
    knowledge_live._calibration_width(root, 3)
    print(root, flush=True)
    os.kill(os.getpid(), signal.SIGKILL)
"""
    child = subprocess.run([live.sys.executable, "-IB", "-c", script, live.materials_installed.smoke.PROJECT,
                            tmp_path], capture_output=True, text=True, timeout=20)
    assert child.returncode == -live.signal.SIGKILL, child.stderr
    root = Path(child.stdout.strip())
    assert root.parents[2] == tmp_path and (root / "calibration-width").is_file()
    with live.ExitStack() as stack:
        fresh = live._workspace(stack, tmp_path, 2)
        assert not root.parents[1].exists() and fresh.is_dir()
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(live.sys.platform != "linux", reason="Requires Linux checkout launcher")
def test_checkout_uses_selected_model_without_authorizing_calibration(monkeypatch, tmp_path, capsys):
    model = "Muse-Glimmer-1.5-30B"
    cli = tmp_path / "launcher"
    args = ["test", "--cli", str(cli), "--model", model, "--work-root", str(tmp_path),
            "--models-root", "models", "--samples", "samples", "--llama-install", "llama"]
    calls = []

    def launch(command, profile, options, database, *, key):
        assert command == cli and options.model == model and key and profile.parent.parent == tmp_path
        calls.append("launch")
        return nullcontext((None, None, None, None))

    monkeypatch.setattr(live.model_presets, "preflight", lambda *args: None)
    monkeypatch.setattr(live.sys, "argv", args)
    monkeypatch.setattr(live.signal, "signal", lambda *a: None)
    monkeypatch.setattr(live.signal, "alarm", lambda *a: None)
    monkeypatch.setattr(live.materials_installed, "deployment", launch)
    for name in ("_files", "_import", "_wait"):
        monkeypatch.setattr(live, name, lambda *a, **kw: None)
    monkeypatch.setattr(live, "check", lambda *a, **kw: calls.append(kw["model"]))
    live.main()
    monkeypatch.setattr(live.sys, "argv", [*args, "--calibrate", "2", "--browser"])
    with pytest.raises(SystemExit) as exc:
        live.main()
    assert exc.value.code == 2 and "--package" in capsys.readouterr().err
    assert calls == ["launch", model] and not list(tmp_path.iterdir())


def test_verified_images_require_a_complete_current_manifest_after_review(tmp_path, monkeypatch):
    from tests import materials_visuals

    index = dict(revision="r", textDone=2, textTotal=2, imageDone=1, imageTotal=1)
    state = dict(revision="r", knowledgeIndex=index)
    preview = dict(pending=0, unavailable=False, retry=0)
    current = dict(revision="r", hybridStatus="ready", publicPreview=preview)
    monkeypatch.setattr(live.database, "head", lambda _: "head")
    monkeypatch.setattr(materials_visuals, "index_ready", lambda *args: args == (tmp_path, "head", index))
    assert live._indexed(state, tmp_path, current)
    for field in preview:
        assert not live._indexed(state, tmp_path, dict(current, publicPreview=preview | {field: 1}))
    assert not live._indexed(state, tmp_path, dict(current, revision="old"))
    assert not live._indexed(state, tmp_path / "unverified", current)
    index.update(imageTotal=0, imageDone=0)
    with pytest.raises(RuntimeError, match="无法验证图像检索"):
        live._indexed(state, tmp_path, current)


def test_small_import_uses_exactly_eight_sources_and_keeps_full_oracle_strict(tmp_path):
    (tmp_path / "SystemInfo.pdf").write_bytes(b"pdf")
    charts = tmp_path / "性能测试图表"
    for name in (*live._SMALL_CHARTS, "extra.png"):
        path = charts / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    uploaded = []

    def request(req):
        action = req.url.path.split("/")[-1]
        if action == "status":
            return httpx.Response(200, json={"entries": [], "revision": "first"})
        if action == "create":
            return httpx.Response(200, json={"id": "test"})
        if action == "upload":
            name = req.url.params["name"]
            uploaded.append(name)
            assert req.url.params["id"] == "test" and req.content == (
                b"pdf" if name == "SystemInfo.pdf" else name.encode())
            return httpx.Response(200, json={"name": name, "change": "new", "warnings": []})
        assert action == "commit"
        return httpx.Response(202)

    with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(request)) as client:
        live._import(client, tmp_path, small=True)
    assert uploaded == ["SystemInfo.pdf", *live._SMALL_CHARTS] and len(uploaded) == 8
    with pytest.raises(AssertionError, match="96"):
        live._files(tmp_path)
    (charts / live._SMALL_CHARTS[0]).unlink()
    with pytest.raises(AssertionError, match="02-decode"):
        live._files(tmp_path, small=True)


def _chart(path, rows, *, width=1920):
    def chunk(kind, data):
        return len(data).to_bytes(4) + kind + data + zlib.crc32(kind + data).to_bytes(4)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", width.to_bytes(4) + (width * 9 // 16).to_bytes(4))
                     + chunk(b"tEXt", b"Records\0" + json.dumps(rows).encode())
                     + chunk(b"IDAT", path.name.encode()) + chunk(b"IEND", b""))


def _numbered_samples(root, *, width=1920):
    from tests.test_knowledge_recall import _MARKDOWN
    from tests.test_knowledge_search import _record

    (root / "SystemInfo.md").write_text(_MARKDOWN, encoding="utf-8")
    groups = [[_record(cards, pp=pp) for cards in (2, 3)] for pp in (512, 1024, 2048, 4096)]
    for name, rows in zip(live._SMALL_CHARTS, [*groups, groups[0], groups[1], groups[2] + groups[3]], strict=True):
        path = root / name.replace("Qwen4-35B-A3B", "model-12")
        _chart(path, rows, width=width)
        if path.parent.name == "model-12":
            _chart(path.parents[1] / "model-01" / path.name, [dict(r, quantization="Q4_K") for r in rows])
    return live._files(root, small=True)


def test_numbered_charts_follow_embedded_identity_and_keep_relative_names(tmp_path):
    from tests.knowledge_formats import _plain_chart

    files = _numbered_samples(tmp_path)
    names = [name.replace("Qwen4-35B-A3B", "model-12") for name in live._SMALL_CHARTS]
    assert list(files) == ["SystemInfo.md", *names]
    assert all(path == tmp_path / name for name, path in files.items())
    with pytest.raises(ValueError, match="1920×1080"):
        _plain_chart(tmp_path)
    with pytest.raises(AssertionError, match="96"):
        live._files(tmp_path)
    first = files[names[0]]
    rows = live._records(first.read_bytes())
    other = first.parents[1] / "model-01" / first.name
    _chart(other, rows)
    with pytest.raises(AssertionError, match="不唯一"):
        live._files(tmp_path, small=True)
    first.unlink()
    _chart(other, [rows[0], dict(rows[1], model="different")])
    with pytest.raises(AssertionError, match="缺失"):
        live._files(tmp_path, small=True)


@pytest.mark.parametrize("width,expected", [(1920, 8), (7680, 14)])
def test_markdown_original_chart_gaps_and_approved_rows_are_counted_separately(tmp_path, monkeypatch,
                                                                              width, expected):
    from tests.evidence_fixtures import reviewed
    from tests.test_knowledge_recall import _markdown

    files = _numbered_samples(tmp_path, width=width)
    entries, stored = [], []
    for name, path in files.items():
        data = path.read_bytes()
        digest = sha256(data).hexdigest()
        entry = dict(id=digest[:32], digest=digest, name=name, dataset="test", restricted=False)
        entries.append(entry)
        if path.suffix == ".md":
            parts = _markdown()["fragments"]
        else:
            parts = [dict(location="图片 总览", visual=True, records=live._records(data))]
            if width == 7680:
                parts.append(dict(location="图片 局部 0,0,1,1", visual=True, records=[]))
        item = dict(entry, state="ready", model="f" * 64, overview="ok", fragments=parts)
        if width == 7680 and len(stored) == 1:
            label = parts.pop()["location"]
            item.update(skipped=[label], skipDetails=[dict(location=label, reason="detail", attempts=1)])
        for part in parts:
            part["summary"] = "ok"
        reviewed(item)
        if path.suffix == ".png":
            parts[0]["proofs"] = [p for p in parts[0]["proofs"] if p["index"] % 2 == 0]
        else:
            parts[0]["proofs"] = [p for p in parts[0]["proofs"] if parts[0]["rows"][p["index"]] < 13]
        stored.append((item, digest, data))

    head = SimpleNamespace(revision="r", active=1)

    def rows(*_):
        return [(json.dumps(dict(sourceKind="manual", knowledge=item)), digest, data)
                for item, digest, data in stored]

    monkeypatch.setattr(live.database, "reader", lambda _: nullcontext(SimpleNamespace(execute=rows)))
    monkeypatch.setattr(live.database, "read_head", lambda _: head)
    monkeypatch.setattr(live, "_counts", lambda rows, **_: {"raw": len(rows)})
    report = live._pairs(tmp_path, head, files, entries, small=True)
    assert report["verifiedOriginals"] == 8 and report["fragments"] == expected
    assert report["understood"] == report["citable"] == 8
    assert report["omittedDetails"] == int(width == 7680)
    assert report["raw"] == 16 and report["approvedRecords"] == report["withheldRecords"] == 8
    assert report["byProjection"] == {
        "across-hardwares": {"raw": 8, "approved": 4, "withheld": 4},
        "across-models": {"raw": 8, "approved": 4, "withheld": 4},
    }
    assert report["approvedInBoth"] == 4
    assert report["eligible"]["unique"] == 4 and report["eligible"]["coverage"] == [0, 1, 0]
    assert report["eligible"]["recall"]["platform"]
    assert not report["eligible"]["recall"]["matrix"]
    assert "7965WX" not in json.dumps(report)
    stored[0][0]["fragments"][0]["proofs"] = []
    withheld = live._pairs(tmp_path, head, files, entries, small=True)
    assert withheld["understood"] == 8 and withheld["citable"] == 7
    assert not withheld["eligible"]["recall"]["platform"]
    first = stored[1][0]["fragments"][0]
    proofs, first["proofs"] = first["proofs"], []
    one_sided = live._pairs(tmp_path, head, files, entries, small=True)
    assert one_sided["byProjection"]["across-hardwares"] == {"raw": 8, "approved": 3, "withheld": 5}
    assert one_sided["approvedInBoth"] == 3 and one_sided["eligible"]["unique"] == 4
    first["proofs"] = proofs
    if width == 7680:
        stored[1][0]["skipDetails"][0]["reason"] = "missing"
        with pytest.raises(AssertionError):
            live._pairs(tmp_path, head, files, entries, small=True)
        stored[1][0]["skipDetails"][0]["reason"] = "detail"
    stored[0][0]["fragments"][0]["text"] += " changed"
    with pytest.raises(AssertionError):
        live._pairs(tmp_path, head, files, entries, small=True)


async def test_live_mcp_scope_follows_approved_positions_only(monkeypatch, tmp_path):
    from tests.test_knowledge_search import HEAD, SETTINGS, _entry, _record, knowledge

    approved = _record(2, 1737.015747)
    rows = [approved]
    eligible = live._eligible(rows * 2, [])

    async def call_tool(name, args):
        assert name == live.KNOWLEDGE_TOOL
        result = knowledge.search(SETTINGS, HEAD, {"test": _entry(records=rows)}, args["query"], 5)
        return SimpleNamespace(isError=False, structuredContent=result,
                               content=[SimpleNamespace(type="text", text=json.dumps(result))])

    @asynccontextmanager
    async def connect(*_):
        yield SimpleNamespace(session=SimpleNamespace(call_tool=call_tool))

    monkeypatch.setattr(live.customer_stack, "connect", connect)
    result = await live._questions("local", HEAD, tmp_path, False, eligible=eligible, small=True)
    assert result["overview"] and not result["exact"] and not result["covered"]
    assert result["verification"] == [{"result": "notApproved"}]
    rows.append(_record(3, 1698.837158))
    with pytest.raises(AssertionError):
        await live._questions("local", HEAD, tmp_path, False, eligible=eligible, small=True)
    complete = await live._questions("local", HEAD, tmp_path, False, eligible=live._eligible(rows, []), small=True)
    assert complete["exact"] and not complete["covered"]
    rows.clear()
    missing = await live._questions("local", HEAD, tmp_path, True, eligible=live._eligible([], []), recall=True)
    assert not missing["overview"] and not missing["exact"] and not missing["covered"]
    assert [row["result"] for row in missing["chartVerification"]] == ["notApproved"] * 2
    assert missing["recall"]["platform"] is None and missing["recall"]["missing"] is True


@pytest.fixture
def chart_check(tmp_path, monkeypatch):
    from tests.test_knowledge_recall import _markdown
    from tests.test_knowledge_search import HEAD, SETTINGS, _entry, _record, knowledge

    rows = [_record(2, 1737.015747), _record(3, 1698.837158)]
    items = {"a": _markdown(), "b": _entry(records=rows, dataset="test")}
    scope = live._eligible(rows, live.database.serving_pair(items["a"])["fragments"]) | {"markdown": True}
    events = []

    def select(settings, revision, entry, index, query, *, records=None, facts=None):
        part = entry["fragments"][index]
        if records is not None:
            return knowledge.knowledge_verify.record_facts(part, query, records)
        return [part["facts"][i] for i in facts]

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", select)
    monkeypatch.setattr(live, "_verification_events", lambda _: events)

    async def check(target=None, old="", new="", *, guidance=None, edit_rows=None):
        async def call_tool(name, args):
            query = args["query"]
            result = knowledge.search(SETTINGS, HEAD, items, query, 5)
            if query.startswith("请核对原"):
                events.append("已完成 3ms")
                if guidance is not None and target in query:
                    result["answerGuidance"] = guidance
                if edit_rows is not None and target in query:
                    edit_rows(result["results"])
            if old and target and ((target == "比较" and query == live._EXACT)
                           or (query.startswith("请核对原图") and target in query)):
                content = result["results"][0]["content"]
                assert old in content
                result["results"][0]["content"] = content.replace(old, new)
            return SimpleNamespace(isError=False, structuredContent=result,
                                   content=[SimpleNamespace(type="text", text=json.dumps(result))])

        @asynccontextmanager
        async def connect(*_):
            yield SimpleNamespace(session=SimpleNamespace(call_tool=call_tool))

        monkeypatch.setattr(live.customer_stack, "connect", connect)
        return await live._questions("local", HEAD, tmp_path, True, eligible=scope, small=True)

    return check


@pytest.mark.parametrize("target", ["操作系统", "双卡", "三卡"])
@pytest.mark.parametrize("guidance", ["", "本次未取得可返回的原件核读确认。", "本次原件核读仅确认第 2 项结果中列出的原文事实或测试记录。"])
async def test_completed_event_requires_confirmation_for_the_returned_result(chart_check, monkeypatch, target, guidance):
    async def no_delay(_):
        pass

    monkeypatch.setattr(live.asyncio, "sleep", no_delay)
    with pytest.raises(AssertionError, match="原件核读未确认成功"):
        await chart_check(target, guidance=guidance)


@pytest.mark.parametrize("legacy", [False, True])
async def test_strict_chart_check_accepts_full_rows_with_or_without_the_sample_note(chart_check, monkeypatch, legacy):
    if legacy:
        from tests.test_knowledge_search import knowledge
        monkeypatch.setattr(knowledge.metrics, "sample_note", lambda _: [])
    result = await chart_check()
    assert result["exact"] and result["covered"]
    assert all(row["verified"] and row["exact"] for row in result["chartVerification"])


@pytest.mark.parametrize("target", ["双卡", "三卡"])
@pytest.mark.parametrize("keep_original", [False, True], ids=["borrowed-reading", "duplicate-reading"])
async def test_chart_receipt_only_confirms_its_own_reading(chart_check, target, keep_original):
    def split_rows(rows):
        header, reading = rows[0]["content"].split("\n", 1)
        if not keep_original:
            rows[0]["content"] = header
        rows.append({"content": reading})

    with pytest.raises(AssertionError, match="图表原件核读未确认成功"):
        await chart_check(target, edit_rows=split_rows)


@pytest.mark.parametrize("target,old,new", [
    ("比较", "Q6_K", "Q4_K_M"), ("比较", "输入 2048", "输入 5555"), ("比较", "1737.015747", "1737.0157479"),
    ("比较", "并发 8", "并发 4"), ("比较", "tokens/s", "秒"), ("比较", "R9700 × 2", "R9600D × 2"),
    ("双卡", "Q6_K", "Q4_K_M"), ("双卡", "1737.015747", "11737.015747"), ("双卡", "tokens/s", "秒"),
    ("三卡", "输入 2048", "输入 5555"), ("三卡", "× 3", "× 2"), ("三卡", "1698.837158", "1698.8371581"),
    ("三卡", "本次仅核读一处原件，以下为选中的已确认记录。", "匹配 1 条去重记录。"),
])
async def test_completed_event_cannot_credit_another_measurement(chart_check, target, old, new):
    message = "与获准原件不符" if target == "比较" else "图表原件核读未确认成功"
    with pytest.raises(AssertionError, match=message):
        await chart_check(target, old, new)


async def _answers(approved, **answers):
    questions = {case.question: case.name for case in live.knowledge_recall._CASES}

    async def ask(question, *, first_only):
        assert first_only
        name = questions[question]
        if name in ("missing", "unrelated"):
            return ""
        return answers[name]

    return await live._recall_answers(ask, approved["recall"])


async def test_matrix_first_hit_must_bind_the_approved_model_device_count_and_status():
    from tests.test_knowledge_recall import _MATRIX, _markdown
    from tests.test_knowledge_search import _search

    item = _markdown((7,))
    scope = live._eligible([], live.database.serving_pair(item)["fragments"])
    question = next(c.question for c in live.knowledge_recall._CASES if c.name == "matrix")
    answer = _search({"a": item}, question)
    assert (await _answers(scope, matrix=answer))["matrix"]
    for invalid in (answer.replace("Qwen4-", "Qwen5-"), answer.replace("× 2 有实测", "× 1 有实测"),
                    answer.replace("× 1 —", "× 1 有实测"), answer.replace("A3B\t", "A3B\n"),
                    _search({"a": _markdown((13, 14))}, question)):
        with pytest.raises(AssertionError, match="'matrix': False"):
            await _answers(scope, matrix=invalid)
    withheld = live._eligible([], live.database.serving_pair(_markdown((7, 13, 14)))["fragments"])
    assert (await _answers(withheld))["matrix"] is None
    pdf = live._eligible([], [{"literals": [_MATRIX], "facts": [_MATRIX]}])
    assert (await _answers(pdf, matrix=_MATRIX))["matrix"]
    with pytest.raises(AssertionError, match="'matrix': False"):
        await _answers(pdf, matrix=_MATRIX.replace("R9700 × 2", "R9700 × 1"))


@pytest.mark.parametrize("device", ["Radeon AI PRO R9700 × 2", "Radeon AI PRO R9600D × 1", "Radeon 8060S Graphics × 1"])
async def test_platform_requires_approved_cpu_and_memory_in_the_same_projection(device):
    from tests.test_knowledge_recall import _markdown
    from tests.test_knowledge_search import _search

    item = _markdown((13, 14), device=device)
    scope = live._eligible([], live.database.serving_pair(item)["fragments"])
    question = next(c.question for c in live.knowledge_recall._CASES if c.name == "platform")
    answer = _search({"a": item}, question)
    full = _search({"a": item}, "测试环境")
    valid = await _answers(scope, platform=answer, paraphrase=full)
    assert valid["platform"] and valid["paraphrase"]
    label = f"显卡配置 {device}\t"
    for bad in (answer.replace(label, ""), answer.replace(device, "Radeon AI PRO R9700 × 3"),
                answer.replace("系统内存 ", "系统内存 9"), answer.replace("处理器 AMD", "处理器 Other"),
                answer.replace(" GiB", " MiB"), answer.replace("\t系统内存", "\n系统内存"),
                answer.replace("Ubuntu 26.04.1", "Ubuntu 26.04.2")):
        with pytest.raises(AssertionError, match="'platform': False"):
            await _answers(scope, platform=bad, paraphrase=full)
    with pytest.raises(AssertionError, match="'paraphrase': False"):
        await _answers(scope, platform=answer, paraphrase=full.replace(label, ""))


async def test_original_check_requires_the_device_and_ram_but_pdf_still_asks_for_r9700(tmp_path, monkeypatch):
    from tests.test_knowledge_recall import _PLATFORM, _markdown
    from tests.test_knowledge_search import HEAD, _search

    item = _markdown((13, 14), device="Radeon AI PRO R9600D × 1")
    scope = live._eligible([], live.database.serving_pair(item)["fragments"]) | {"markdown": True}
    approved = _search({"a": item}, live._VERIFY_ENVIRONMENT)
    observed = []

    async def call_tool(name, args):
        rows = []
        if args["query"] in (live._VERIFY_ENVIRONMENT, live._VERIFY):
            observed.append(args["query"])
            rows = [{"content": answer}]
        result = dict(source="后台录入资料", materialsVersion=HEAD.active, materialsEpoch=HEAD.epoch, results=rows,
                      answerGuidance="本次原件核读仅确认第 1 项结果中列出的原文事实或测试记录。")
        return SimpleNamespace(isError=False, structuredContent=result,
                               content=[SimpleNamespace(type="text", text=json.dumps(result))])

    @asynccontextmanager
    async def connect(*_):
        yield SimpleNamespace(session=SimpleNamespace(call_tool=call_tool))

    monkeypatch.setattr(live.customer_stack, "connect", connect)
    monkeypatch.setattr(live, "_verification_events", lambda _: ["已完成 3ms"] * len(observed))
    for answer in (approved, approved.replace("显卡配置 Radeon AI PRO R9600D × 1\t", ""),
                   approved.replace("\t系统内存 246.95 GiB", "")):
        result = await live._questions("local", HEAD, tmp_path, False, eligible=scope, small=True)
        assert result["verification"][0]["result"] == ("verified" if answer == approved else "fallback")
    assert observed == [live._VERIFY_ENVIRONMENT] * 3
    for answer in (_PLATFORM, _PLATFORM.replace("R9700", "R9600D")):
        pdf = live._eligible([], [{"literals": [answer], "facts": [answer]}])
        assert pdf["recall"]["platform"]
        result = await live._questions("local", HEAD, tmp_path, False, eligible=pdf, small=True)
        assert result["verification"][0]["result"] == ("verified" if answer == _PLATFORM else "notApproved")
    assert observed[3:] == [live._VERIFY]


@pytest.mark.parametrize("name,channel,metric,unit", [
    ("bars", "batched", "total_tps", "tokens/s"), ("latency", "fixed", "latency_s", "秒"),
    ("latency", "speed", "latency_s", "秒"),
])
async def test_first_chart_hit_requires_an_approved_reading_with_its_conditions(name, channel, metric, unit):
    from tests.test_knowledge_search import _entry, _record, _search

    row = _record(median=123.4, channel=channel, metric=metric)
    question = next(c.question for c in live.knowledge_recall._CASES if c.name == name)
    answer = _search({"a": _entry(records=[row])}, question)
    scope = live._eligible([row], [])
    assert (await _answers(scope, **{name: answer}))[name]
    for bad in (answer.replace("123.4", "123.5"), answer.replace(f"123.4 {unit}", f"123.4\n{unit}"),
                answer.replace("输入 2048", "输入 512")):
        with pytest.raises(AssertionError, match=f"'{name}': False"):
            await _answers(scope, **{name: bad})


def test_model_diagnostic_checks_worker_limits_without_dumping_secrets(tmp_path, monkeypatch):
    runtime = {"runId": "run", "endpoints": {"llama": "http://127.0.0.1:5000"}, "processes": {"llama": {"pid": 1}}}
    props = {"chat_template_caps": {"reasoning_effort_levels": ["low", "xhigh", "max"],
                                    "reasoning_effort_rejected": ["max"]},
             "default_generation_settings": {"params": {"n_predict": -1}}, "chat_template": "private",
             "model_alias": live.model_presets.DEFAULT}

    def response(request):
        if request.url.path == "/models":
            return httpx.Response(200, json={})
        assert request.url.path == "/props"
        assert dict(request.url.params) == {"model": live.model_presets.DEFAULT, "autoload": "false"}
        return httpx.Response(200, json=props)

    def connect(**opts):
        assert not opts["trust_env"]
        return httpx.Client(transport=httpx.MockTransport(response), **opts)

    args = ["worker", "--api-key", "private", "--reasoning-budget=-1"]
    env = {"SECRET": "private"}
    worker = SimpleNamespace(create_time=lambda: 4, cmdline=lambda: args, environ=lambda: env)
    monkeypatch.setattr(live, "httpx", SimpleNamespace(Client=connect))
    monkeypatch.setattr(live, "loaded_workers", lambda *_: {live.model_presets.DEFAULT: (1, 2, 4)})
    monkeypatch.setattr(live, "psutil", SimpleNamespace(Process=lambda _: worker))
    monkeypatch.setattr(live.materials_latency, "supervisor_peak", lambda _: 20)
    result = live._model(runtime, tmp_path, {"reasoningEffort": "xhigh"})
    assert "private" not in str(result)
    assert result["observed"] == result["expected"] == "xhigh"
    del props["model_alias"]
    with pytest.raises(AssertionError, match="模型别名"):
        live._model(runtime, tmp_path, {"reasoningEffort": "xhigh"})
    props["model_alias"] = live.model_presets.DEFAULT
    for progress in ({}, {"reasoningEffort": ""}):
        assert not live._model(runtime, tmp_path, progress, diagnostic=True)["observed"]
        with pytest.raises(AssertionError, match="未观察"):
            live._model(runtime, tmp_path, progress)
    with pytest.raises(AssertionError):
        live._model(runtime, tmp_path, {"reasoningEffort": "low"})
    monkeypatch.setattr(live.processes, "listener_ownership", lambda *_, **kw: "unowned")
    with pytest.raises(AssertionError):
        live._model(runtime, tmp_path, {"reasoningEffort": "xhigh"}, key="private")
    for field in ("max_tokens", "max_completion_tokens", "thinking_budget_tokens", "reasoning_budget_tokens"):
        limits = props["default_generation_settings"]["params"]
        limits[field] = 0
        with pytest.raises(AssertionError, match="上限"):
            live._model(runtime, tmp_path, {"reasoningEffort": "xhigh"})
        del limits[field]
    for name in ("LLAMA_ARG_N_PREDICT", "LLAMA_ARG_THINK_BUDGET"):
        env[name] = "512"
        with pytest.raises(AssertionError, match="上限"):
            live._model(runtime, tmp_path, {"reasoningEffort": "xhigh"})
        del env[name]
    args.extend(["-n", "512"])
    with pytest.raises(AssertionError, match="上限"):
        live._model(runtime, tmp_path, {"reasoningEffort": "xhigh"})


@pytest.mark.parametrize(("levels", "selection", "expected"), [
    (["off", "light", "future", "light", "disabled", "invalid"], "auto", "future"),
    (["off", "light", "future", "default", "invalid"], "light", "light"),
    ([], "auto", "webui-max"),
])
def test_actual_preset_and_manual_or_automatic_level(tmp_path, monkeypatch, levels, selection, expected):
    model = "另一个模型"
    runtime = {"runId": "id", "endpoints": {"llama": "http://127.0.0.1:5000"}, "processes": {"llama": {"pid": 1}}}

    def request(req):
        if req.url.path == "/models":
            return httpx.Response(200, json={})
        assert req.url.path == "/props" and dict(req.url.params) == {"model": model, "autoload": "false"}
        return httpx.Response(200, json={
            "chat_template_caps": {"reasoning_effort_levels": levels, "reasoning_effort_rejected": ["invalid"]},
            "default_generation_settings": {"params": {"n_predict": -1}},
            "model_alias": model, "modalities": {"vision": True},
        })

    worker = SimpleNamespace(create_time=lambda: 4, cmdline=lambda: [], environ=lambda: {})
    transport = httpx.MockTransport(request)
    monkeypatch.setattr(live, "httpx", SimpleNamespace(Client=lambda **kw: httpx.Client(transport=transport, **kw)))
    monkeypatch.setattr(live, "loaded_workers", lambda *_: {model: (1, 2, 4)})
    monkeypatch.setattr(live, "psutil", SimpleNamespace(Process=lambda _: worker))
    monkeypatch.setattr(live.materials_latency, "supervisor_peak", lambda _: 20)
    progress = {"reasoningEffort": expected}
    result = live._model(runtime, tmp_path, progress, model=model, requested=selection)
    assert result["model"] == model and result["vision"] and result["aliasMatches"]
    assert result["valid"] == (["light", "future"] if levels else [])
    assert result["expected"] == expected
    with pytest.raises(AssertionError, match="手选"):
        live._model(runtime, tmp_path, progress, model=model, requested="invalid")


def test_final_package_check_requires_observation_except_on_old_baseline(tmp_path, monkeypatch):
    gateway = "http://127.0.0.1:1234"
    runtime = {"runId": "run", "endpoints": {"admin": gateway}}
    current = {"revision": "1", "entries": [], "hybridStatus": "disabled"}
    monkeypatch.setattr(live.materials_live, "_runtime", lambda *_: (None, runtime))
    monkeypatch.setattr(live.materials_live, "check_snapshot", lambda *_: current)
    monkeypatch.setattr(live.database, "head", lambda _: SimpleNamespace(active=1, revision="1"))
    monkeypatch.setattr(live, "_status", lambda _: current)
    monkeypatch.setattr(live, "_files", lambda *_, **kw: {})
    monkeypatch.setattr(live, "_pairs", lambda *_, **kw: {"verifiedOriginals": 8, "understood": 8,
                                                         "models": 1, "eligible": {}})

    async def questions(*args, **opts):
        return True

    def model(runtime, logs, progress, *, key, model):
        assert progress.get("reasoningEffort"), "missing effort"
        assert key == "token" and model == "Muse-Glimmer-1.5-30B"
        return {"observed": progress["reasoningEffort"]}

    monkeypatch.setattr(live, "_questions", questions)
    monkeypatch.setattr(live, "_model", model)
    with httpx.Client(base_url=gateway, transport=httpx.MockTransport(lambda _: pytest.fail())) as client:
        args = client, gateway, tmp_path / "data/profile/materials.sqlite3", tmp_path
        assert live.check(*args, require_ready=True, release="0.19.0")["mcp"]
        assert live.check(*args, require_ready=False, release="0.19.1")["mcp"]
        with pytest.raises(AssertionError, match="missing effort"):
            live.check(*args, require_ready=True, release="0.19.1")
        current["visionProgress"] = {"reasoningEffort": "xhigh"}
        result = live.check(*args, require_ready=True, release="0.19.1", key="token", model="Muse-Glimmer-1.5-30B")
        assert result["model"] == {"observed": "xhigh"}

        partial = {"verifiedOriginals": 8, "understood": 6, "models": 1, "originalsOnly": 2}
        monkeypatch.setattr(live, "_pairs", lambda *_, **kw: partial.copy())
        assert not live.check(*args, require_ready=False)["mcp"]["covered"]
        with pytest.raises(AssertionError):
            live.check(*args, require_ready=True)


def test_official_check_distinguishes_stale_revision_waits_and_skipped_documents():
    replies = iter([httpx.Response(409), httpx.Response(200, json={"count": 0, "total": 0}),
                    httpx.Response(200, json={"count": 0, "total": 1})])
    transport = httpx.MockTransport(lambda _: next(replies))
    with httpx.Client(base_url="http://unit", transport=transport) as client:
        assert not live._official_idle(client, "old")
        assert live._official_idle(client, "current")
        with pytest.raises(RuntimeError, match="被跳过"):
            live._official_idle(client, "new")
