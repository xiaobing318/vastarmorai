"""Private intake contract exercised with an in-memory transport and clock only."""
from collections import Counter
import json
from types import SimpleNamespace

import httpx
import pytest

from tests import materials_controls as controls
from tests import materials_synthetic as synthetic, scenario_fixtures as fixtures, validation_report
from tests.test_knowledge_store import _Publisher, repo
from tests.test_materials_gold import _entry, _permit, _seal


@pytest.fixture(scope="module")
def pack():
    return fixtures.cases(37, include_large=True)


class _Site:
    now = 20.0
    revision = 1
    reject_video = stalled = lose_commit = False

    def __init__(self, tmp_path, pack):
        self.by_name = {case.name: case for case in pack}
        self.db = tmp_path / "home/data/profile/materials.sqlite3"
        self.run = validation_report.Report(tmp_path, "S0", "synthetic", model="demo")
        self.calls, self.uploads, self.scores = Counter(), Counter(), Counter()
        self.entries, self.jobs, self.files, self.batches = [], [], [], []
        self.client = synthetic.installed.AdminClient("http://127.0.0.1:1234", lambda: None,
                                                     transport=httpx.MockTransport(self.serve))

    def exercise(self, **options):
        with self.client, self.run.recording():
            return synthetic.exercise(self.client, "private-gateway", self.db, "demo", "private-token",
                                      run=self.run, seed=37, **options)

    def events(self, name):
        trace = self.run.path.read_text()
        for secret in ("private-token", "private-gateway", "private-error", *self.by_name):
            assert secret not in trace
        return [e["metrics"] for e in map(json.loads, trace.splitlines()) if e["step"] == name]

    def advance(self):
        if self.stalled or not self.jobs or self.jobs[0]["status"] != "running":
            return
        batch = self.batches[-1]
        if any(c.expected == "reject" for c in self.files):
            self.jobs[0].update(status="failed", message="bad input")
            return
        for case in self.files:
            self.revision += 1
            self.entries.append(dict(dataset=self.dataset, id=f"{self.revision:032x}", name=case.name,
                                     stamp="b" * 64, digest=case.digest))
        self.jobs.clear()
        batch.update(done=len(self.files), understood=len(self.files), status="completed")

    def serve(self, request):
        route = request.url.path.removeprefix(synthetic._BASE)
        self.calls[route] += 1
        if route == "status":
            self.advance()
            return httpx.Response(200, json=dict(revision=self.revision, entries=self.entries, jobs=self.jobs,
                                                  batches=self.batches))
        assert request.method == "POST"
        if route == "upload":
            query = request.url.params
            assert query["id"] == self.uid and set(query) == {"id", "name"}
            assert request.headers["Content-Type"] == "application/octet-stream"
            case = self.by_name[query["name"]]
            assert request.content == case.data
            self.uploads[case.key] += 1
            if case.key == "bytes":
                return httpx.Response(413, json=dict(error="request_too_large"))
            if self.reject_video and case.name.endswith((".mp4", ".webm")):
                return httpx.Response(400, json=dict(error="invalid_fields", detail="暂不支持该文件格式"))
            if case.key == "empty":
                return httpx.Response(400, json=dict(error="invalid_fields", detail="bad input"))
            self.files.append(case)
            return httpx.Response(200, json=dict(name=case.name, size=len(case.data), change="new", warnings=[]))
        body = json.loads(request.content)
        if route == "create":
            self.uid, self.dataset = body["operationId"], body["dataset"]
            prior = any(e["dataset"] == self.dataset for e in self.entries)
            assert body == dict(operationId=self.uid, dataset=self.dataset, revision=self.revision,
                                mode="append" if prior else "new")
            assert len(self.uid) == 32 and self.uid not in {b["id"] for b in self.batches}
            self.files.clear()
            return httpx.Response(200, json=dict(id=self.uid))
        if route == "commit":
            assert self.files and body == {"id": self.uid}
            self.jobs = [dict(action="import", batchId=self.uid, status="running")]
            batch = dict(id=self.uid, dataset=self.dataset, status="open", total=len(self.files),
                         revision=self.revision, understood=0, done=0, partial=0, retained=0, skipped=0)
            self.batches.append(batch)
            if self.lose_commit:
                raise httpx.ReadTimeout("private-error")
            return httpx.Response(200, json=dict(ok=True, batchId=self.uid))
        if route == "control":
            assert body == dict(id=self.uid, action="cancel")
        elif route == "cancel-batch":
            batch = self.batches[-1]
            assert body == dict(batchId=self.uid, revision=batch["revision"])
            self.jobs.clear()
            batch["status"] = "cancelled"
        else:
            assert route in ("delete-preview", "delete")
            assert body == dict(dataset=self.dataset, revision=self.revision, id=self.entries[-1]["id"], scope="entry")
            assert self.by_name[self.entries[-1]["name"]].key == "conflict"
            if route == "delete":
                self.entries.pop()
                self.revision += 1
                return httpx.Response(200, json=dict(ok=True, count=1, revision=self.revision))
            return httpx.Response(200, json=dict(body, count=1))
        return httpx.Response(200, json=dict(ok=True))


def _frames(case, _):
    kind = "图片" if case.key == "gif" else "视频"
    return {f"{kind} 第 {f.frame} 帧 总览": (f.frame, sum(case.frame_ms[:f.frame - 1])) for f in case.facts}


def _manifest(case):
    return dict(source=case.digest, durationUs=1000 * sum(case.frame_ms), policy="display-time-v1",
                tools={"ffmpeg": "8.1.4"}, frames=[
                    dict(location=label, frame=n, atUs=ms * 1000, digest="c" * 64)
                    for label, (n, ms) in _frames(case, None).items()])


@pytest.fixture
def site(monkeypatch, tmp_path, pack):
    monkeypatch.setattr(validation_report, "_source", lambda: "private")
    site = _Site(tmp_path, pack)

    def cases(seed, *, include_large):
        assert seed == 37 and include_large
        return pack

    def evaluate(case, entry, views, *, rejected, report, frames, supports):
        assert report == site.run and (entry is None) == (not views)
        assert entry is None or entry["name"] == case.name and entry["digest"] == case.digest
        assert rejected == (entry is None)
        site.scores[case.key] += 1
        metrics = dict(rejectedCleanly=rejected, bound=bool(entry), forbiddenPublic=False,
                       forbiddenInput=False, unsafePublic=False)
        facts = [dict(status="covered" if case.expected == "accept" else "restricted",
                      metrics=dict(inputMatched=True)) for _ in case.facts]
        return dict(metrics=metrics, digests={"case": case.digest}, facts=facts)

    def read(_, row, revision, case, cancelled):
        item = dict(row, state="ready", model="demo")
        if case.frame_ms:
            item["frameSet"] = _manifest(case)
            return item, [dict(location=k, image=True) for k in _frames(case, None)]
        return item, [{}]

    def reject(*args, **kwargs):
        raise ValueError("bad input")

    monkeypatch.setattr(fixtures, "cases", cases)
    monkeypatch.setattr(synthetic, "_identity", lambda *a: ("private", "a" * 32))
    monkeypatch.setattr(synthetic, "_worker", lambda *a: {"pid": 42})
    monkeypatch.setattr(synthetic.processes, "is_alive", lambda owner: owner["pid"] == 42)
    monkeypatch.setattr(synthetic, "Repository", lambda db: SimpleNamespace(head=lambda: site))
    monkeypatch.setattr(synthetic, "time", SimpleNamespace(monotonic=lambda: site.now,
                        monotonic_ns=lambda: int(site.now * 1e9), sleep=lambda t: setattr(site, "now", site.now + t)))
    monkeypatch.setattr(synthetic, "_read", read)
    monkeypatch.setattr(synthetic, "_completed", lambda *a: {"event"})
    monkeypatch.setattr(synthetic, "_stages", lambda row, events: ("event" in events, 1))
    monkeypatch.setattr(synthetic, "_probe", reject)
    monkeypatch.setattr(synthetic.gold, "evaluate", evaluate)
    return site


def test_all_originals_and_mixed_withdraw_resubmit_without_disclosing_data(site, pack):
    result = site.exercise(supports=controls.labelled_visual)
    expected = Counter(c.key for c in pack)
    expected["conflict"] += 1
    assert site.scores == site.uploads == expected and len(result["results"]) == 45
    assert site.calls["delete"] == site.calls["delete-preview"] == 1
    assert site.calls["control"] == 2 and site.calls["cancel-batch"] == 14
    assert site.events("synthetic.result.external")[0]["expectedReject"]
    assert site.events("synthetic.result.gif")[0]["frames"] == 3
    assert [e["active"] for e in site.events("synthetic.mixed")] == [3, 4, 3, 4]
    assert all(row["counts"]["ok"] for row in result["results"])
    end = dict(finished=True, distinct=44, uploads=45, evaluated=45, failures=0, elapsedSeconds=0)
    assert site.events("synthetic.end") == [end]


@pytest.mark.parametrize("signal", [None, "application_signal", "model_signal", "unresolved"])
def test_missing_visual_proof_is_not_a_semantic_pass(site, monkeypatch, signal):
    from tests import materials_attribution

    original = synthetic.gold.evaluate

    def pending(case, *args, **kwargs):
        score = original(case, *args, **kwargs)
        for truth, row in zip(case.facts, score["facts"], strict=True):
            if truth.visual and case.expected == "accept":
                row["status"] = "unconfirmed"
        return score

    monkeypatch.setattr(synthetic.gold, "evaluate", pending)
    monkeypatch.setattr(materials_attribution, "pin", lambda *_: object())
    monkeypatch.setattr(materials_attribution, "probe", lambda *_: {signal: 1})
    with pytest.raises(synthetic.CoverageGap, match="金标"):
        site.exercise(attribute=signal is not None)
    assert site.uploads.total() == 45
    summary, = site.events("synthetic.quality")
    assert summary["processingComplete"] and not summary["qualityComplete"]
    assert summary["visualEligible"] > 0 and summary["visualCovered"] == 0
    assert summary["unconfirmed"] == summary["visualEligible"]
    assert summary["visualCriterion"] == (signal is not None)
    assert (summary["applicationSignals"] > 0) == (signal == "application_signal")
    assert (summary["modelSignals"] > 0) == (signal == "model_signal")
    assert (summary["unresolved"] > 0) == (signal == "unresolved")
    assert site.events("failed") and not site.events("passed")


def test_campaign_uses_independent_scoped_visual_checks(site, monkeypatch):
    from tests import materials_attribution

    original = synthetic.gold.evaluate

    def checked(case, *args, **kwargs):
        if any(fact.visual for fact in case.facts):
            assert callable(kwargs["supports"])
        return original(case, *args, **kwargs)

    monkeypatch.setattr(synthetic.gold, "evaluate", checked)
    monkeypatch.setattr(materials_attribution, "pin", lambda *_: object())
    site.exercise(attribute=True)
    summary, = site.events("synthetic.quality")
    assert summary["visualEligible"] == summary["visualCovered"] > 0
    assert summary["processingComplete"] and summary["qualityComplete"] and summary["visualCriterion"]


def test_unavailable_format_does_not_count_as_negative_control_or_stop_the_suite(site):
    site.reject_video = True
    with pytest.raises(ValueError, match="逐项"):
        site.exercise()
    assert site.uploads == site.scores and site.uploads.total() == 45
    for case in site.by_name.values():
        if case.name.endswith((".mp4", ".webm")):
            event, = site.events("synthetic.result." + case.key)
            assert event["unsupported"] and not event["ok"]


def test_invalid_evidence_and_unsafe_publication_are_recorded_before_final_failure(site, monkeypatch):
    evaluate = synthetic.gold.evaluate

    def broken(case, *args, **kwargs):
        if case.key == "txt":
            raise ValueError("private-error")
        report = evaluate(case, *args, **kwargs)
        if case.key == "low":
            report["metrics"]["unsafePublic"] = True
        return report

    monkeypatch.setattr(synthetic.gold, "evaluate", broken)
    with pytest.raises(ValueError, match="逐项"):
        site.exercise()
    assert site.events("synthetic.result.txt")[0]["invalidEvidence"]
    assert not site.events("synthetic.result.low")[0]["ok"]
    end = dict(finished=True, distinct=44, uploads=45, evaluated=45, failures=2, elapsedSeconds=0)
    assert site.events("synthetic.end") == [end]


def test_rejection_after_partial_publish_is_never_clean(site, monkeypatch):
    advance = site.advance

    def partial():
        advance()
        if site.jobs and site.files[0].key == "binary":
            site.batches[-1].update(done=1)

    monkeypatch.setattr(site, "advance", partial)
    with pytest.raises(ValueError, match="逐项"):
        site.exercise()
    assert not site.events("synthetic.result.binary")[0]["ok"]
    assert site.uploads.total() == 45


@pytest.mark.parametrize("outcome", ["stop", "timeout", "lost"])
def test_cancel_open_batch_without_repeating_writes(site, outcome):
    site.stalled, site.lose_commit = True, outcome == "lost"
    error = dict(stop=InterruptedError, timeout=TimeoutError, lost=RuntimeError)[outcome]
    with pytest.raises(error) as exc:
        site.exercise(stop=lambda: outcome == "stop" and site.now > 20, timeout=31)
    assert "private-error" not in str(exc.value)
    assert site.calls["upload"] == site.calls["commit"] == site.calls["cancel-batch"] == 1
    assert site.events("synthetic.cancelled") == [{"committed": True}]
    assert site.events("synthetic.end")[0]["evaluated"] == 0
    assert not site.events("synthetic.end")[0]["finished"]
    if outcome == "timeout":
        assert site.now == 51 and len(site.events("synthetic.progress")) >= 3


def test_cancel_uncommitted_draft_and_leave_other_operations_untouched(site):
    with pytest.raises(InterruptedError):
        site.exercise(stop=lambda: site.calls["upload"])
    assert not site.calls["commit"] and site.calls["control"] == 1
    assert site.events("synthetic.cancelled") == [{"committed": False}]


def test_stale_snapshot_is_refetched_and_session_renewed_before_opening_draft(site, monkeypatch):
    status = synthetic.knowledge_live._status
    logins = []

    def stale(client):
        state = status(client)
        if site.calls["status"] == 1:
            state.update(revision=0)
        return state

    def renew(_):
        logins.append(site.calls["create"])
        site.client._renew_at = site.now + 7200

    monkeypatch.setattr(synthetic.knowledge_live, "_status", stale)
    monkeypatch.setattr(synthetic.installed, "time", synthetic.time)
    monkeypatch.setattr(site.client, "login", renew)
    site.client._password = "private-token"
    site.client._renew_at = site.now + 20
    with pytest.raises(InterruptedError):
        site.exercise(stop=lambda: site.calls["upload"])
    assert logins == [0] and site.calls["create"] == site.calls["upload"] == 1
    assert site.calls["status"] == 4


def test_refuse_writes_when_private_instance_switches(site, monkeypatch):
    monkeypatch.setattr(synthetic, "_identity", lambda *a: ("replaced" if site.calls["status"] else "private", "x"))
    with pytest.raises(ValueError, match="已切换"):
        site.exercise()
    assert not site.calls["create"]


def test_existing_dataset_fails_before_upload(site):
    site.entries.append(dict(name="private"))
    with pytest.raises(ValueError, match="独立实例"):
        site.exercise()
    assert not site.calls["create"]


def test_missing_case_before_upload(site, monkeypatch, pack):
    monkeypatch.setattr(fixtures, "cases", lambda *a, **kw: pack[:-1])
    with pytest.raises(ValueError, match="缺失"):
        site.exercise()
    assert not site.calls


def test_unbound_workspace_is_never_contacted(tmp_path):
    with synthetic.installed.AdminClient("http://127.0.0.1:1234", lambda: None,
            transport=httpx.MockTransport(lambda _: pytest.fail("unexpected I/O"))) as client:
        with pytest.raises(ValueError, match="隔离验收会话"):
            synthetic._identity(client, "", tmp_path / "home/data/profile/materials.sqlite3")


def test_rejected_bytes_need_exact_validation_and_reason(pack):
    cases = {c.key: c for c in pack}
    for key in ("binary", "bad_csv", "fragments", "empty", "external"):
        case = cases[key]
        with pytest.raises(ValueError) as caught:
            list(synthetic.knowledge_files.iter_fragments(case.name, case.data, manual=True))
        assert synthetic._expected_error(case, 0, str(caught.value))
        assert not synthetic._expected_error(case, 400, "private-error")
        assert not synthetic._expected_error(case, 503, str(caught.value))
    assert synthetic._expected_error(cases["bytes"], 413, "")
    assert not synthetic._expected_error(cases["broken_mp4"], 413, "")
    assert not synthetic._expected_error(cases["broken_mp4"], 400, "暂不支持该文件格式")


def test_converter_failure_cannot_satisfy_a_negative_control(pack, monkeypatch, tmp_path):
    case = next(c for c in pack if c.key == "broken_gif")
    error = synthetic.ConversionError("failed")

    def unavailable(name, data, cancelled, *, tools):
        assert tools == tmp_path and data == case.data
        raise error

    monkeypatch.setattr(synthetic.knowledge_motion, "iter_frames", unavailable)
    assert not synthetic._expected_error(case, 0, str(error), converters=tmp_path)


def test_external_observer_cannot_replace_a_sealed_timeline(site):
    with pytest.raises(ValueError, match="逐项"):
        site.exercise(frame_times=lambda *_: {})
    assert site.events("synthetic.result.webm")[0]["invalidEvidence"]


def test_motion_requires_real_ordered_ms_and_endpoints_even_when_repeated_frames_look_identical(pack):
    case = next(c for c in pack if c.key == "limit_duration")
    frames = _frames(case, None)
    views = [dict(location=k, image=True) for k in frames]
    item = dict(name=case.name, digest=case.digest, frameSet=_manifest(case))
    assert synthetic._measure(case, item) == frames
    item["frameSet"]["frames"][1]["atUs"] += 1
    with pytest.raises(ValueError, match="显示时间"):
        synthetic._measure(case, item)
    item["frameSet"]["durationUs"] -= 1
    with pytest.raises(ValueError, match="总时长"):
        synthetic._measure(case, item)
    assert synthetic._timeline(case, views, frames)
    assert not synthetic._timeline(case, views, {})
    assert not synthetic._timeline(case, views[::-1], frames)
    assert not synthetic._timeline(case, views, {**frames, views[0]["location"]: (1, 1000)})
    frames.pop(views[-1]["location"])
    assert not synthetic._timeline(case, views[:-1], frames)
    frames = {str(i): (i, (i - 1) * 1000) for i in (*range(1, 9), 300)}
    assert not synthetic._timeline(case, [dict(location=k, image=True) for k in frames], frames)


def test_published_pages_replay_without_a_new_render_and_fail_on_tampering(repo, monkeypatch):
    pytest.importorskip("PySide6.QtPdf")
    from tests.test_knowledge_files import _pdf, _picture
    from tests.test_knowledge_store import _request
    from vastarmorai_service_manager.materials_sync.schema import fingerprint, writer

    case = fixtures.Case("sealed", "scan.pdf", _pdf([b"q Q"]), ())
    png = _picture(width=8, height=5)
    frame = dict(page=1, location="PDF 第 1 页", digest=fingerprint(png))
    manifest = dict(source=case.digest, policy="pdf-page-v1", tools={"qtPdf": "6.12.1"}, frames=[frame])
    request = dict(_request(repo, data=case.data), name=case.name, related={}, state="pending", fragments=[],
                   model="", overview="", hasVisual=True, frameSet=manifest,
                   _frames=synthetic.knowledge_frames.Reader(manifest, lambda *_: png))
    synthetic.knowledge_store.publish(repo, _Publisher(repo), [request], lambda: False)
    row, = synthetic.knowledge_store.list_entries(repo)
    monkeypatch.setattr(synthetic.knowledge_files, "_render", lambda *a: pytest.fail("unexpected re-render"))
    item, views = synthetic._read(repo, row, row["revision"], case, lambda: False)
    assert item["frameSet"] == manifest and [view["image"] for view in views] == [png]
    with writer(repo.path) as db:
        db.execute("UPDATE blobs SET data=x'01' WHERE sha256=?", (frame["digest"],))
    with pytest.raises(ValueError, match="封存画面"):
        synthetic._read(repo, row, row["revision"], case, lambda: False)


def test_real_reader_private_copy_and_completed_per_position_trace(pack, tmp_path, monkeypatch):
    case = next(c for c in pack if c.key == "txt")
    views = list(synthetic.knowledge_files.iter_fragments(case.name, case.data))
    item = _entry(case, views)
    item.update(name=case.name, dataset="private")
    _permit(item, 0)
    part, = item["fragments"]
    proof, = part["proofs"]
    proof.update(execution="e" * 64)
    part["actualByStage"]["verify"] = "high"
    _seal(item)
    repo = SimpleNamespace(head=lambda: SimpleNamespace(revision=12))
    monkeypatch.setattr(synthetic.knowledge_store, "entry", lambda *a, **kw: dict(item, revision=12))
    monkeypatch.setattr(synthetic.knowledge_store, "original", lambda *a, **kw: (case.data, {}))
    entry, fragments = synthetic._read(repo, item, 12, case, lambda: False)
    assert synthetic.gold.evaluate(case, entry, fragments)["metrics"]["bound"]
    position = synthetic.evidence.position_digest(part["inputDigest"])
    library = "b" * 32
    lines = []
    for n, (stage, effort) in enumerate(part["actualByStage"].items()):
        purpose = "align" if stage == "verify" else stage
        suffix = f"wave=47 request={n + 48} slot=7"
        lines.append(f"materials-vision outbound model=demo purpose={purpose} reasoning={effort or 'webui-max'} "
                     f"monotonic_ns=50 {suffix} field={'present' if effort else 'omitted'} stage={stage} "
                     f"generation=1 revision={library}:1:1 input={proof['input']} execution={proof['execution']} "
                     f"position={position}\n")
        lines.append(f"materials-vision complete monotonic_ns=60 purpose={purpose} {suffix}\n")
    path = tmp_path / "supervisor.log"
    path.write_text("".join(lines))
    complete = synthetic._completed(tmp_path, "demo", library, 47)
    assert synthetic._stages(entry, complete) == (True, 1)
    monkeypatch.setattr(validation_report, "_source", lambda: "private")
    run = validation_report.Report(tmp_path, "S0", "synthetic", model="demo")
    session = SimpleNamespace(current=dict(entries=[item], revision=12), repo=repo, run=run, check=lambda: False,
                              frame_times=None, supports=None, uploaded={case.key: 1}, replay=None)
    with run.recording():
        metrics, score = synthetic._Session.score(session, case, "private", complete, complete=True)
    assert metrics["ok"] and metrics["reviewedFragments"] == 1 and score["metrics"]["bound"]
    trace = run.path.read_text()
    assert "gold.summary" in trace and case.digest in trace
    assert all(f.original not in trace and f.question not in trace for f in case.facts)
    assert not synthetic._stages(entry, synthetic._completed(tmp_path, "demo", library, 51))[0]
    with pytest.raises(AssertionError, match="归属"):
        synthetic._completed(tmp_path, "demo", "a" * 32, 47)
    path.write_text("".join(lines[:-1]))
    assert not synthetic._stages(entry, synthetic._completed(tmp_path, "demo", library, 47))[0]
    path.write_text("".join(lines) + "materials-vision-policy wave=47 request=49 slot=7 resultDiscarded=1\n")
    assert not synthetic._stages(entry, synthetic._completed(tmp_path, "demo", library, 47))[0]
    monkeypatch.setattr(synthetic.knowledge_store, "original", lambda *a, **kw: (case.data + b"!", {}))
    with pytest.raises(ValueError, match="绑定"):
        synthetic._read(repo, item, 12, case, lambda: False)
