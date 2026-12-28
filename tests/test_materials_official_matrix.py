"""Offline counterparts of the installed-catalog observations. Never open a model or website."""
from contextlib import asynccontextmanager
from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace as NS

import pytest

from tests import materials_official_matrix as matrix, validation_report
from tests.test_knowledge_store import repo  # noqa: F401
from tests.test_knowledge_worker import service  # noqa: F401
from tests.test_materials_reviews import KEY, TRANSCRIPT, _copy, _publish, _request, site  # noqa: F401
from tests.test_official_understanding import manual, worker  # noqa: F401


@pytest.fixture
def report(tmp_path, monkeypatch):
    monkeypatch.setattr(validation_report, "_source", lambda: "offline")
    return validation_report.Report(tmp_path, "S0", "official", model="fixture")


def test_sealed_original_survives_publication_only_at_its_own_location(site):
    repo, _ = site
    selected = matrix.materials_cohort._originals(repo)
    assert selected[KEY].eligible and selected[KEY].links
    _copy(repo, TRANSCRIPT)
    item, = [row for row in matrix.reviews.listing(repo)["items"] if row["method"] == "understanding"]
    _publish(repo, _request(repo, "approve", item["id"]))
    page = matrix._pages(repo.path, repo.head(), selected)[KEY]
    assert page.state(0) == "ready" and TRANSCRIPT in page.raw
    snapshot = matrix.build_snapshot(matrix.database.snapshot(repo.path))
    listed = matrix.reviews.listing(repo)["items"]
    details = matrix._decisions(page, set(), snapshot.official[KEY], listed)
    assert details["manual"] == details["publicEvidence"] == 1 and not details["automatic"]
    assert matrix._archives(repo.path, repo.head(), matrix._Budget(float("inf"), None)) == 2
    with pytest.raises(matrix.MatrixIncomplete, match="original"):
        matrix._pages(repo.path, repo.head(), {KEY: replace(selected[KEY], fingerprint="0" * 64)})
    page.copy["fragments"][0]["location"] = "邻图"
    with pytest.raises(matrix.MatrixIncomplete):
        matrix._decisions(page, set(), snapshot.official[KEY], listed)


def _pin():
    requested = matrix.stages.selections("auto")
    info = dict(ready=True, model="unit", identity="c" * 64, levels=["low", "high"],
                savedByStage=requested, effectiveByStage=matrix.stages.effective(["low", "high"], requested))
    pin = NS(identity=NS(library="a" * 32), target=NS(name="unit"), worker=(111, 222), check=lambda: None,
             inputs={"text": "a" * 64, "visual": "b" * 64})
    return pin, info


def _page(path="Products/secret-one.md", *, ready=True, auto=True, eligible=True):
    identity = sha256(path.encode()).hexdigest()
    raw = "# " + path.split("/")[-1].removesuffix(".md") + "\n- GPU容量：13 GB"
    original = matrix.materials_cohort.Original("Products", path, identity, eligible, False, 0, frozenset({"text"}),
                                                *matrix.materials_cohort.question(raw, {}))
    source = {"htmlSha256": identity} if auto else {}
    copy = dict(binding=identity, processor="7" * 64, executionProcessor=matrix._execution(*_pin()), state="ready",
                reasoningEffort="high", fragments=[]) if ready and eligible else {}
    return matrix._Page(original, raw, source, {}, copy, {})


def test_position_tied_to_run_dispatch_real_body_and_member(monkeypatch, tmp_path):
    pin, info = _pin()
    page = _page()
    origin = page.copy["binding"]
    source = dict(name="正文.md", url="https://example.invalid/", sha256="d" * 64)
    view = dict(text="内部段落", location="第 1 段")
    digest = matrix.Position("official", origin, 0, matrix.encode(source)).fingerprint([view])
    part = dict(**source, **view, inputDigest=digest, visual=False,
                actualByStage={"validity": "low", "understand": "high"})
    page.copy["fragments"].append(part)
    monkeypatch.setattr(matrix.official_store, "read", lambda *a: {"binding": origin})
    monkeypatch.setattr(matrix.official, "_parts", lambda *a: [(0, source, view)])
    log = tmp_path / "supervisor.log"
    lines = []
    for n, (purpose, effort) in enumerate(part["actualByStage"].items()):
        execution = matrix.reasoning_policy.execution(pin.inputs, effort, purpose=purpose)["text"]
        key = f"wave=1 request={n} slot=2"
        lines += [f"materials-vision outbound model=unit purpose={purpose} reasoning={effort} monotonic_ns=1 {key} "
                  f"field=present stage={purpose} generation=1 revision={pin.identity.library}:1:1 "
                  f"execution={execution} input={origin} position={matrix.traces.position_digest(digest)}",
                  f"materials-vision complete monotonic_ns=2 purpose={purpose} {key}"]
    log.write_text("\n".join(lines))
    events = matrix._events(tmp_path, pin, info)

    def score():
        return matrix._positions(tmp_path / "library.sqlite3", NS(revision="R"), page, events,
                                 matrix._Budget(float("inf"), None))
    assert score()["processed"] == 1
    part["inputDigest"] = matrix.Position("official", "e" * 64, 0, matrix.encode(source)).fingerprint([view])
    with pytest.raises(matrix.MatrixIncomplete, match="physical-input"):
        score()
    part["inputDigest"] = digest
    log.write_text("\n".join(lines + ["materials-vision-policy resultDiscarded=1 wave=1 request=1 slot=2"]))
    events = matrix._events(tmp_path, pin, info)
    with pytest.raises(matrix.MatrixIncomplete, match="position-trace"):
        score()


async def test_independent_checks_reopen_locally_generated_pdf_and_review(manual, repo, monkeypatch):
    engine, probe, path, calls = manual
    engine.vision._inputs = _pin()[0].inputs
    generate = engine.vision.generate

    async def dispatch(probe, operation, cancelled):
        operation.execution = engine.vision.execution_for(operation.purpose)["text"]
        return await generate(probe, operation, cancelled)
    monkeypatch.setattr(engine.vision, "generate", dispatch)
    selected = matrix.materials_cohort._originals(repo)
    for _ in range(2):
        assert await engine.step(probe)
    assert calls == ["blind", "text"]
    head = repo.head()
    page = matrix._pages(repo.path, head, selected)[path]
    events = set()
    for part in page.copy["fragments"]:
        position = matrix.traces.position_digest(part["inputDigest"])
        for stage, level in part["actualByStage"].items():
            events.add((stage, position, "", level or "webui-max", ""))
        for proof in part.get("proofs", []):
            level = proof["effort"] or "webui-max"
            events.add(("align", position, proof["input"], level, proof["execution"]))
            if proof.get("blindInput"):
                events.add(("verify", position, proof["blindInput"], level, ""))
    snapshot = matrix.build_snapshot(matrix.database.snapshot(repo.path))
    scored = matrix._positions(repo.path, head, page, events, matrix._Budget(float("inf"), None))
    assert scored["processed"] == scored["positions"] > 0
    listed = matrix.reviews.listing(repo)["items"]
    counts = matrix._decisions(page, events, snapshot.official[path], listed)
    assert counts["automatic"] == counts["publicEvidence"] == counts["pendingReview"] == 1


def _document(page):
    path = page.original.path
    title = path.split("/")[-1].replace(".md", "")
    return NS(relative_path=path, title=title, category="Products", managed=False,
              source_url="https://example.invalid/" + title,
              metadata=dict(page_type="product_detail", source_status="body_verified", verified_at="2026-02-01",
                            transcription_status="verified"),
              body="# " + title + "\n- GPU容量：13 GB", content_body="")


@pytest.mark.parametrize("kind", ["driver_entry", "product_series", "product_catalog"])
def test_processing_a_directory_preserves_body_but_cannot_publish_interpretation(site, kind):
    repo, _ = site
    selected = matrix.materials_cohort._originals(repo)
    _copy(repo)
    page = matrix._pages(repo.path, repo.head(), selected)[KEY]
    raw = page.raw.replace("brand_vision", kind)
    reading = dict(page.copy, binding=matrix.official_copies.binding(KEY, raw, page.source, page.links))
    page = replace(page, raw=raw, copy=reading, source=dict(page.source, understanding=reading))
    projected, public = matrix.official_copies.publication(KEY, raw, page.source.copy(), page.links)
    assert projected == raw and public
    state = matrix.database.snapshot(repo.path)
    snapshot = matrix.build_snapshot(replace(state, documents={KEY: raw}, official={KEY: public}))
    assert not snapshot.errors and KEY not in snapshot.official
    doc, = snapshot.documents
    assert doc.body and doc.metadata["page_type"] == kind
    details = matrix._decisions(page, set(), {}, [])
    assert details["withheldCopies"] == 1 and details["publicEvidence"] == 0
    with pytest.raises(matrix.MatrixIncomplete, match="publication"):
        matrix._decisions(page, set(), public, [])


def test_missing_interpretation_for_an_ordinary_published_page_remains_an_error(site):
    repo, _ = site
    selected = matrix.materials_cohort._originals(repo)
    _copy(repo)
    page = matrix._pages(repo.path, repo.head(), selected)[KEY]
    with pytest.raises(matrix.MatrixIncomplete, match="publication"):
        matrix._decisions(page, set(), {}, [])


def _reply(head, query, doc, **changes):
    row = dict(title=doc.title, sourceUrl=doc.source_url, relativePath=doc.relative_path, pageType="product_detail",
               collectedAt="2026-01-31", verifiedAt="2026-02-01", transcriptionStatus="verified",
               sourceStatus="body_verified", excerpt="", content=doc.body, score=1.0, relatedUrls=[])
    data = dict(category=doc.category, query=query, status="ok", results=[row], materialsVersion=head.active,
                materialsEpoch=head.epoch, truncated=False, answerGuidance="核对原件")
    data.update(changes)
    return NS(isError=False, structuredContent=data, meta=None,
              content=[NS(text=matrix.wire._prefix(data) + json.dumps(data, ensure_ascii=False))])


@pytest.mark.parametrize("values", [("速度：27 FPS", "速度：44 FPS"), ("固件：甲", "缓存：56 MB")])
def test_published_multiline_excerpt_cannot_write_the_comparison_question(values):
    page = _page("ServiceSupport/guide.md")
    page.raw = "# 安装指南\n\n请检查安装位置。"
    query, expected = matrix.materials_cohort.question(page.raw, page.source)
    page.original = replace(page.original, query=query, expected=expected)
    base = page.raw
    questions = []
    for value in values:
        page.raw = base + "\n\n## 官网原件核验摘录\n\n- 附录\n" + value + "\n结束"
        assert matrix.materials_cohort.question(page.raw, page.source) == (query, expected)
        questions.append(matrix._probe(page))
    assert questions == [("安装指南", ())] * len(values)


def test_parameter_requires_a_verified_returned_passage_from_expected_page():
    head = NS(active=1, epoch=2)
    page, other = _page(), _page("Products/secret-two.md")
    doc, second = _document(page), _document(other)
    docs = {d.relative_path: d for d in (doc, second)}
    snapshot = NS(restricted_paths={}, measurements={})
    query, expected = matrix._probe(page)
    assert expected == ("GPU容量", "13 GB") and "13 GB" not in query and doc.title in query

    def inspect(reply):
        return matrix._citation(reply, head, page, query, expected, snapshot, docs)
    assert inspect(_reply(head, query, doc))["matched"] == 1
    doc.body += "\n- GPU容量：113 GB"
    truncated = NS(**vars(doc) | {"body": "- GPU容量：113 GB"})
    assert inspect(_reply(head, query, truncated))["retrievalMiss"] == 1
    assert inspect(_reply(head, query, second))["retrievalMiss"] == 1
    scope = dict(topic="product", query=query, status="verified", returned=False,
                 relativePath=doc.relative_path, sourceUrl=doc.source_url)
    assert inspect(_reply(head, query, doc, responseMode="partial_evidence", evidenceScopes=[scope]))["cited"] == 0
    with pytest.raises(matrix.MatrixIncomplete, match="mcp-owner"):
        inspect(_reply(head, query, NS(**vars(doc) | {"source_url": second.source_url})))
    with pytest.raises(matrix.MatrixIncomplete, match="mcp-content"):
        inspect(_reply(head, query, NS(**vars(doc) | {"body": "容量 15 GB"})))
    with pytest.raises(matrix.MatrixIncomplete, match="mcp-revision"):
        inspect(_reply(head, query, doc, materialsEpoch=8))
    with pytest.raises(matrix.MatrixIncomplete, match="mcp-owner"):
        matrix._citation(_reply(head, query, doc, category="ServiceSupport"), head, page, query, expected, snapshot,
                         docs, section="ServiceSupport")


def test_approved_dual_album_binding_can_supply_another_official_category():
    head = NS(active=1, epoch=2)
    page = _page("SocialMedia/album.md")
    doc = _document(page)
    doc.managed, doc.category = True, "SocialMedia"
    doc.source_url = "https://mp.weixin.qq.com/s/sample"
    doc.metadata.update(page_type="technical_support_article", source_url=doc.source_url,
                        wechat_categories=["SocialMedia", "ServiceSupport"])
    query, expected = matrix._probe(page)
    reply = _reply(head, query, doc, category="ServiceSupport")
    data = reply.structuredContent
    data["results"][0]["pageType"] = doc.metadata["page_type"]
    reply.content[0].text = matrix.wire._prefix(data) + json.dumps(data, ensure_ascii=False)
    snapshot = NS(restricted_paths={}, measurements={})

    def inspect():
        return matrix._citation(reply, head, page, query, expected, snapshot, {doc.relative_path: doc},
                                section="ServiceSupport")

    assert inspect()["matched"] == 1
    doc.metadata["wechat_categories"].remove("ServiceSupport")
    with pytest.raises(matrix.MatrixIncomplete, match="mcp-owner"):
        inspect()


def _fake_arm(monkeypatch, pages, *, failures=(), preview_retry=False):
    pin, info = _pin()
    head = NS(active=1, epoch=2, revision="v1", uuid=pin.identity.library, pending=None)
    records = {p.original.path: p for p in pages}
    docs = [_document(p) for p in pages]
    status = dict(version=1, revision="v1", hybridStatus="ready", visionStatus="ready", running=False,
                  visionProgress=dict(unreleased=0), reasoning=info,
                  publicPreview=dict(pending=0, retry=int(preview_retry), unavailable=False, allowed=0, denied=0))
    waiting = [dict(path=path, skipped=p.marker["state"] == "skipped") for path, p in records.items() if p.marker]
    responses = {matrix.API + "/status": status,
                 matrix.knowledge_live._BASE + "status": dict(revision="v1", entries=[]),
                 matrix.knowledge_live._BASE + "official-wait": dict(count=sum(not r["skipped"] for r in waiting),
                                                                   total=len(waiting), items=waiting),
                 matrix.API + "/reviews": dict(revision="v1", items=[])}
    posted, queried = [], []
    attempts = iter(failures)

    def private(*args):
        n = next(attempts, 0)
        return ({pages[0].original.path: (n, 0)} if n else {}), bool(n), 7

    def response(data):
        row = NS(status_code=200, json=lambda: data)
        row.raise_for_status = lambda: row
        return row

    def post(url, json):
        posted.append((url, json))
        return response(dict(accepted=True))

    async def call_tool(tool, payload):
        query = payload["query"]
        queried.append((tool, query))
        doc, = [d for d in docs if d.title in query]
        return _reply(head, query, doc)

    @asynccontextmanager
    async def connect(*args):
        yield NS(session=NS(call_tool=call_tool))

    async def ask(chat, *, key, page, query, expected, run, levels, verify):
        assert key == "secret-key" and levels == info["levels"]
        assert query == queried[-1][1] and expected == ("GPU容量", "13 GB")
        doc, = [d for d in docs if d.relative_path == page.original.path]
        assert verify(_reply(head, "fresh", doc), "fresh", doc.category)["matched"] == 1
        return {"chatQuestions": 1, "chatCompleted": 1}

    monkeypatch.setattr(matrix.materials_campaign_chat, "ask", ask)
    async def worker(*args):
        return pin.worker

    def delay(*args):
        # The same request may stay queued across multiple snapshots.
        delay.turn += 1
        if delay.turn == 3 and not pages[0].marker:
            for page in pages:
                if page.original.eligible:
                    page.copy = _page(page.original.path).copy
        assert delay.turn < 8
    delay.turn = 0

    snapshot = NS(documents=docs, official={}, measurements={}, restricted_paths={})
    monkeypatch.setattr(matrix.database, "head", lambda *args: head)
    monkeypatch.setattr(matrix, "_profile", lambda *a: (pin, info, None))
    monkeypatch.setattr(matrix, "_private", private)
    monkeypatch.setattr(matrix, "_pages", lambda *a: records)
    monkeypatch.setattr(matrix._Budget, "pause", delay)
    monkeypatch.setattr(matrix, "_preview_exhausted", lambda *a: int(preview_retry))
    monkeypatch.setattr(matrix, "_index", lambda *a: (snapshot, matrix.pixel_access.NONE, matrix.Counter(),
                                                      matrix.Counter(), 5, set()))
    monkeypatch.setattr(matrix, "_archives", lambda *a: 3)
    monkeypatch.setattr(matrix, "_events", lambda *a: set())
    monkeypatch.setattr(matrix, "_positions", lambda *a: dict(positions=1, processed=1))
    monkeypatch.setattr(matrix, "_decisions", lambda *a: dict(manual=0, automatic=1, pendingReview=4))
    monkeypatch.setattr(matrix.customer_stack, "connect", connect)
    monkeypatch.setattr(matrix.materials_replay, "_worker", worker)
    monkeypatch.setattr(matrix.pixel_permissions, "current", lambda *a: matrix.pixel_access.NONE)
    client = NS(get=lambda url, **kwargs: response(responses[url]), post=post)
    return client, posted, queried


@pytest.mark.parametrize("automatic,failures", [(False, []), (True, []), (True, [1, 2, 2])])
def test_each_sample_runs_once_even_when_already_queued(monkeypatch, report, tmp_path, automatic, failures):
    pages = [_page(ready=False, auto=automatic), _page("Products/secret-two.md", ready=False, auto=automatic),
             _page("Products/not-selected-for-vision.md", eligible=False, auto=automatic)]
    client, posted, queried = _fake_arm(monkeypatch, pages, failures=failures)
    with report.recording():
        result = matrix.exercise(client, "unused", tmp_path, "unit", "secret-key", run=report,
                                 selected=[p.original for p in pages])
    assert result["complete"] and result["automatic"] == result["eligible"] == result["queried"] == 2
    assert result["chatFlowComplete"] and result["chatQuestions"] == 2
    assert result["controls"] == 1 and result["pendingReview"] == 8 and result["transientSamples"] == int(bool(failures))
    assert posted == ([] if automatic else [(matrix.API + "/understand", {"revision": "v1"})])
    assert len(set(queried)) == 2
    data = report.path.read_text()
    assert all(secret not in data for secret in ("secret", "example.invalid", "GPU容量", "13 GB"))


async def _timed_out(*args, **kwargs):
    return {"chatQuestions": 1, "chatTimeouts": 1}


def test_chat_timeout_preserves_independently_measured_retrieval_and_processing(monkeypatch, report, tmp_path):
    page = _page()
    client, _, _ = _fake_arm(monkeypatch, [page])
    monkeypatch.setattr(matrix.materials_campaign_chat, "ask", _timed_out)
    with pytest.raises(matrix.CoverageGap), report.recording():
        matrix.exercise(client, "unused", tmp_path, "unit", "secret-key", run=report, selected=[page.original])
    summary = json.loads(report.path.read_text().splitlines()[-2])["metrics"]
    assert summary["retrievalCoverage"] and summary["modelCoverage"] and not summary["chatFlowComplete"]
    assert summary["chatTimeouts"] == 1 and not summary["complete"]


@pytest.mark.parametrize("reason", ["exhausted", "waiting", "skipped", "previewExhausted"])
def test_incomplete_model_run_keeps_other_sample_scores(monkeypatch, report, tmp_path, reason):
    pages = [_page(ready=reason == "previewExhausted"), _page("Products/secret-two.md")]
    if reason in ("waiting", "skipped"):
        pages[0].marker = {"state": reason, "attempts": 3}
    client, posted, queried = _fake_arm(monkeypatch, pages, failures=[3, 3] if reason == "exhausted" else (),
                                        preview_retry=reason == "previewExhausted")
    with pytest.raises(matrix.MatrixIncomplete, match="coverage"), report.recording():
        matrix.exercise(client, "unused", tmp_path, "unit", "secret-key", run=report,
                        selected=[p.original for p in pages])
    assert not posted and len(queried) == 2
    events = [json.loads(line) for line in report.path.read_text().splitlines()]
    summary = events[-2]["metrics"]
    assert events[-1]["step"] == "failed" and events[-2]["step"] == "official-incomplete"
    assert summary[reason] == 1 and summary["automatic"] >= 1 and not summary["complete"]


def test_cancel_before_any_client_access(report, tmp_path):
    with pytest.raises(matrix.MatrixIncomplete, match="cancelled"), report.recording():
        matrix.exercise(None, "unused", tmp_path, "unit", "unused", run=report, selected=[], stop=lambda: True)


@pytest.mark.parametrize("decision", ["allowed", "denied"])
def test_index_and_current_frame_policy_agree_without_manual_vectors(repo, monkeypatch, decision):
    from tests.test_official_previews import _site, _approve, _search
    from vastarmorai_mcp_materials import retrieval
    from vastarmorai_service_manager.materials_sync import vector_cache

    _site(repo)
    _approve(repo)
    head = repo.head()
    db = repo.path
    queue = matrix.Intake(repo)
    pin, info = _pin()
    level = info["effectiveByStage"]["public_review"]
    execution = matrix.reasoning_policy.execution(pin.inputs, level, purpose="public_review")["visual"]
    queue.preview_generation = matrix.preview_store.bind_reasoning(queue, "profile", level,
                                                                  managed=info["identity"], execution=execution)
    target, = matrix.preview_store.targets(queue, head.revision, "profile")
    matrix.preview_store.save_review(queue, head.revision, "profile", target, 1, decision)
    _, _, policy = matrix._private(db, head, {}, info, pin)
    embedding = matrix.materials_visuals._embedding(db, False)
    monkeypatch.setattr(matrix.materials_visuals, "_embedding", lambda *args: embedding)
    snapshot = matrix.build_snapshot(matrix.database.snapshot(db))
    permits = matrix.pixel_permissions.current(db, head.revision)
    text = matrix.vector_store.manifest(head.revision, snapshot.documents, embedding)
    plan = matrix.knowledge_vectors.plan(head.revision, {}, embedding, official=snapshot.official, permits=permits)
    for path, manifest in ((matrix.vector_store.cache_path(db), text),
                           (matrix.knowledge_vectors.cache_path(db), plan.target)):
        if manifest.prompts:
            generation, _ = vector_cache.prepare(path, manifest)
            for key in manifest.prompts:
                vector_cache.put(path, manifest, generation, key, retrieval.checked_vector([1, 0, 0]))
            vector_cache.finish(path, manifest, generation)
    status = dict(embeddingModel=embedding.model, embeddingDimensions=3,
                  indexProgress=dict(done=len(text.prompts), total=len(text.prompts)))
    progress = dict(revision=head.revision, officialImageDone=len(plan.images), officialImageTotal=len(plan.images))
    _, verified, by_owner, indexed, vectors, reviews = matrix._index(db, head, status, progress, policy)
    assert vectors > 0 and verified == permits
    assert len(reviews) == by_owner[KEY] == indexed[KEY] == int(decision == "allowed")
    assert matrix._index(db, head, status, dict(progress, revision="obsolete"), policy) is None
    candidates, result = _search(repo)
    receipts = matrix.preview_refs.register(queue, "instance", "profile", head.revision, candidates)
    assert len(receipts) == int(decision == "allowed")
    if decision == "allowed":
        fields = {"ref", "kind", "source", "caption", "page"}
        items = [{k: v for k, v in item.items() if k in fields} for item in receipts]
        reply = NS(content=[NS(text=json.dumps(result))], isError=False, structuredContent=result,
                   meta={"vastarmorai/previews": {"version": 1, "items": items}})
        page = _page(KEY)
        page.original = replace(page.original, section="AboutVASTARMOR")
        docs = {doc.relative_path: doc for doc in snapshot.documents}
        stats = matrix._citation(reply, head, page, result["query"], (), snapshot, docs,
                                 db=db, policy=policy, permits=verified)
        assert stats["previews"] == stats["cited"] == 1
        with pytest.raises(matrix.MatrixIncomplete, match="preview-grant"):
            matrix._previews(reply, db, head, policy, matrix.pixel_access.NONE)
        items[0]["caption"] = "另一图片的说明"
        with pytest.raises(matrix.MatrixIncomplete, match="preview-source"):
            matrix._previews(reply, db, head, policy, permits)
        monkeypatch.setattr(matrix.pixel_permissions, "current", lambda *a: matrix.pixel_access.NONE)
        with pytest.raises(matrix.MatrixIncomplete, match="pixel-grants"):
            matrix._index(db, head, status, progress, policy)


def test_stale_failures_do_not_close_a_new_execution_or_open_summary_round(site):
    repo, _ = site
    pin, info = _pin()
    queue = matrix.Intake(repo)
    level = info["effectiveByStage"]["public_review"]
    execution = matrix.reasoning_policy.execution(pin.inputs, level, purpose="public_review")["visual"]
    matrix.preview_store.bind_reasoning(queue, "profile", level, managed=info["identity"], execution=execution)
    pages = matrix._pages(repo.path, repo.head(), matrix.materials_cohort._originals(repo))
    page = pages[KEY]
    binding = matrix.official_wait.origin(KEY, page.raw, page.source, page.links)
    stamp = matrix.reviews_cache.key(matrix._execution(pin, info), binding, "", [],
                                     page.source.get("conflicts", []))

    def observed():
        failures, started, _ = matrix._private(repo.path, repo.head(), pages, info, pin)
        return started, page.state(*failures.get(KEY, (0, 0)))

    with queue._db() as conn:
        conn.execute("CREATE TABLE official_failures(path TEXT PRIMARY KEY,stamp TEXT,attempts INTEGER) STRICT")
        conn.execute("INSERT INTO official_failures VALUES(?,?,3)", (KEY, "old"))
    assert observed() == (False, "pending")
    with queue._db() as conn:
        matrix.official_wait._create(conn)
        matrix.official_wait._write(conn, dict(matrix.official_wait._trial(binding), attempts=4))
    assert observed() == (True, "transient")
    with queue._db() as conn:
        conn.execute("UPDATE official_failures SET stamp=?", (stamp,))
    assert observed() == (True, "exhausted")
    page.copy = _page().copy
    assert observed() == (True, "exhausted")


def test_cannot_report_success_with_a_different_execution(monkeypatch, report, tmp_path):
    page = _page()
    page.copy["executionProcessor"] = "f" * 64
    client, posted, queried = _fake_arm(monkeypatch, [page])
    with pytest.raises(matrix.MatrixIncomplete, match="copy-execution"), report.recording():
        matrix.exercise(client, "unused", tmp_path, "unit", "secret-key", run=report, selected=[page.original])
    assert not posted and not queried
    assert "failure-copy-execution" in report.path.read_text()


def test_publish_lock_at_head_read_can_release_without_duplicate_backfill(monkeypatch, report, tmp_path):
    page = _page(ready=False, auto=False)
    client, posted, queried = _fake_arm(monkeypatch, [page])
    original = matrix.database.head
    count = 0

    def locked(path):
        nonlocal count
        count += 1
        if count == 2:
            error = matrix.sqlite3.OperationalError("private/path")
            error.sqlite_errorcode = matrix.sqlite3.SQLITE_BUSY
            raise error
        return original(path)

    monkeypatch.setattr(matrix.database, "head", locked)
    with report.recording():
        result = matrix.exercise(client, "unused", tmp_path, "unit", "secret-key", run=report, selected=[page.original])
    assert result["complete"] and len(queried) == len(posted) == 1
    assert "private/path" not in report.path.read_text()


def test_no_exception_text_or_paths_in_incomplete_report(monkeypatch, report, tmp_path):
    def failed(*args):
        raise ValueError("secret-key in /private/credentials")
    monkeypatch.setattr(matrix, "_profile", failed)
    with pytest.raises(matrix.MatrixIncomplete, match="^profile$"), report.recording():
        matrix.exercise(None, "unused", tmp_path, "unit", "secret-key", run=report, selected=[_page().original])
    data = report.path.read_text()
    assert "failure-profile" in data and not any(word in data for word in ("secret", "private", "credentials"))
    assert "faultValue" in data and "checkLine" in data
