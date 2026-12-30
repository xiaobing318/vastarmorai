"""Check the DEB acceptance probes offline with no external service or weights."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from starlette.testclient import TestClient

from tests import customer_stack, materials_latency as latency, materials_recovery, materials_versions as versions
from tests import materials_installed as installed
from tests.materials_exchange import _DOCUMENT, _IMAGE, _KEY
from vastarmorai_service_manager import admin, admin_auth, state
from vastarmorai_service_manager.materials_sync.repository import Repository


def test_latency_sample_contains_fixed_products_and_long_chunks(tmp_path):
    from vastarmorai_service_manager.materials_sync import embedding_profile, portable

    source = installed._latency_snapshot(tmp_path)
    assert not portable.inspect_file(source).complete
    snap = installed.database.snapshot(source)
    assert len(snap.documents) == 23 and all(path.startswith("Products/GraphicsCards/Alloy/product")
                                             for path in snap.documents)
    assert installed._reader_document(source, snap.head)
    name = installed.model_presets.EMBEDDING
    profile = embedding_profile.read_profile(installed.model_presets.reference(name), name)
    settings = installed.EmbeddingSettings(
        12345, "a" * 64, 123, 1.0, name, str(tmp_path / "materials-embedding-0123456789abcdef.key"),
        dimensions=4096, input_bytes=profile["inputBytes"], query_template=profile["queryTemplate"],
        document_template=profile["documentTemplate"],
    )
    manifest = installed.vector_store.manifest(snap.head.revision, installed.build_snapshot(snap).documents, settings)
    assert len(manifest.prompts) >= 3 * latency.TRIALS
    assert max(len(prompt.encode()) for prompt in manifest.prompts.values()) == settings.input_bytes == 2000


@pytest.mark.parametrize("latency_sample", [False, True])
def test_rebuild_pins_the_target_after_binding_the_review_policy(tmp_path, monkeypatch, latency_sample):
    db = tmp_path / "home/data/test/materials.sqlite3"
    monkeypatch.setattr(installed, "_INITIALIZED", {tmp_path: ()})
    monkeypatch.setattr(installed, "_identity", lambda _: ())
    sequence = []
    samples = iter([("ready", False, False, False), ("ready", True, True, False),
                    ("ready", True, False, True), ("processing", True, False, False),
                    ("ready", True, False, False)])

    def snapshot(_):
        phase, bound, failed, refreshing = next(samples)
        sequence.append(phase)
        return dict(visionStatus=phase, reasoning={"ready": bound, "multimodal": True},
                    publicPreview={"unavailable": failed, "refreshing": refreshing})

    monkeypatch.setattr(installed, "_index_ready", lambda *_: sequence.append("index"))
    monkeypatch.setattr(installed, "Rebuild", lambda *_: sequence.append("pinned"))
    monkeypatch.setattr(installed, "status", snapshot)
    monkeypatch.setattr(installed, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None))
    installed.rebuild_target(SimpleNamespace(base_url=""), "", db, latency_sample=latency_sample)
    assert sequence == ["index", "ready", "ready", "ready", "processing", *(["ready"] if latency_sample else []),
                        "pinned"]


@pytest.mark.parametrize("latency_sample", [False, True])
def test_review_policy_accepts_only_confirmed_text_only_models(monkeypatch, latency_sample):
    states = iter([(False, False), (True, True), (True, False)])
    sleeps = []

    def snapshot(_):
        ready, multimodal = next(states)
        return dict(visionStatus="unavailable", reasoning={"ready": ready, "multimodal": multimodal},
                    publicPreview={"unavailable": True}, visionProgress={"reasonCode": "no_projection"})

    monkeypatch.setattr(installed, "status", snapshot)
    monkeypatch.setattr(installed, "time", SimpleNamespace(monotonic=lambda: 0, sleep=sleeps.append))
    installed._wait_review_policy(None, latency_sample=latency_sample)
    assert sleeps == [0.5, 0.5]


@pytest.mark.parametrize("preview", [{}, {"unavailable": True}, {"unavailable": False, "refreshing": True}])
def test_failed_policy_binding_does_not_pin_an_unstable_target(monkeypatch, preview):
    clock = iter([0, 1, 180])
    monkeypatch.setattr(installed, "status", lambda _: dict(
        visionStatus="ready", reasoning={"ready": True, "multimodal": True}, publicPreview=preview))
    monkeypatch.setattr(installed, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda _: None))
    with pytest.raises(TimeoutError, match="review policy"):
        installed._wait_review_policy(None)


def test_long_index_extends_wait_only_for_newly_completed_chunks(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    now = [0]
    counts = iter([0, 1, 1, 2, 1, 2])

    def status(_):
        return dict(hybridStatus="building", indexProgress=dict(done=next(counts), total=100))

    monkeypatch.setattr(installed, "status", status)
    chat = MagicMock()
    chat.get.return_value.raise_for_status.return_value.json.return_value = {"materialsStatus": "ok"}
    monkeypatch.setattr(installed.httpx, "Client", MagicMock(return_value=MagicMock(__enter__=lambda _: chat)))
    monkeypatch.setattr(installed, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda _: now.__setitem__(0, now[0] + 250)))
    with pytest.raises(TimeoutError, match="indexed 2"):
        installed._index_ready(None, "", tmp_path / "materials.sqlite3")
    assert now == [1500]


@pytest.mark.parametrize("single", [False, True])
def test_fresh_profile_uses_real_import_cli_before_any_model_or_server(tmp_path, monkeypatch, single):
    from tests import materials_capture as capture, materials_exchange as exchange
    from vastarmorai_service_manager.materials_sync import backup, ownership, portable

    commands = []

    def command(cli, arguments, root, env, **kwargs):
        if arguments[0] == "--Start":
            raise InterruptedError("stop before starting")
        assert arguments[0] in {"--Version", "--Initialize", "--ImportMaterials"}
        commands.append(arguments)
        return subprocess.run([cli, "-IB", "-m", "vastarmorai_service_manager", *arguments],
                              cwd=root, env=env, timeout=30, capture_output=True, text=True,
                              encoding="utf-8", check=True).stdout

    monkeypatch.setattr(installed.smoke, "command", command)
    monkeypatch.setattr(installed.smoke, "deployment_ports", lambda n: range(12341, 12341 + n))
    monkeypatch.setattr(installed, "_loopback_ports", lambda ports: None)
    monkeypatch.setattr(installed.model_presets, "expected", lambda *args: {})
    with installed.workspace(tmp_path, "materials-dry-") as work:
        original = exchange.initialize(work / "原件")
        source = work / "资料库.sqlite3"
        backup.export_database(original.path, source, version=original.head().active if single else None)
        transfer = portable.inspect_file(source)
        assert transfer.complete is not single
        root = work / "隔离 服务"
        args = SimpleNamespace(live=True, installed=False, materials_only=True, capture_originals=not single,
                               frozen_sha256=transfer.sha256, frozen_complete=not single, full_update=False,
                               hybrid=False, latency=False, models_root=work, llama_install=work,
                               model=installed.model_presets.DEFAULT)
        with pytest.raises(InterruptedError, match="stop before starting"):
            with installed.deployment(Path(sys.executable), root, args, source):
                pytest.fail("Unexpected deployment")
        assert commands == [["--Version"], ["--Initialize"], ["--ImportMaterials", str(source)]]
        config = root / "home/config/vastarmorai.json"
        target = state.data_dir(config, base=root / "home/data") / "materials.sqlite3"
        head = versions.imported_snapshot(source, target).head
        assert head.uuid != transfer.uuid and head.epoch == installed.database.head(source).epoch + 1
        assert capture.inventory(source) == capture.inventory(target)
        assert portable.inspect_file(source) == transfer
        assert ownership.registered(target, ownership.registration(target))
        assert not ownership.is_owned(target)
        assert not state.read_state(state.state_dir(config, base=root / "home/state"))
        with pytest.raises(ValueError, match="重启"):
            with installed.deployment(Path(sys.executable), root, args, source, restart=("private", None)):
                pytest.fail("Frozen inputs may only be imported once")
        assert len(commands) == 3
    assert not work.exists()


def test_both_export_scopes_include_sealed_frames_and_exclude_private_drafts(tmp_path):
    from tests import materials_exchange_fixture as fixture
    from tests.portable_materials import localize
    from vastarmorai_service_manager.materials_sync import backup

    seed = tmp_path / "seed"
    (seed / _KEY).parent.mkdir(parents=True)
    (seed / _KEY).write_text(_DOCUMENT, encoding="utf-8", newline="")
    (seed / "Products/图.png").write_bytes(_IMAGE)
    repo = Repository(tmp_path / "materials.sqlite3")
    repo.initialize(seed)
    fixture.publish(repo)
    for selected in (None, repo.head().active):
        target = tmp_path / f"export-{selected}.sqlite3"
        backup.export_database(repo.path, target, version=selected)
        versions.validate_export(repo.path, target, selected)
        fixture.verify_copy(Repository(target))
        localize(target)
        fixture.verify_reread(Repository(target))


@pytest.mark.parametrize("fault", ["", "owner", "login", "write"])
def test_long_session_renews_before_sending_and_never_repeats_writes(monkeypatch, capsys, fault):
    now, checks, logins, writes = [0], [], [], []
    monkeypatch.setattr(installed, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def verify():
        checks.append(now[0])
        if fault == "owner" and len(checks) > 1:
            raise ValueError("instance changed")

    def request(message):
        if message.url.path == admin_auth.API_PATH + "/login":
            assert json.loads(message.content) == {"password": "private-password"}
            logins.append(now[0])
            if fault == "login" and len(logins) > 1:
                return httpx.Response(401)
            cookie = f"session=private-cookie-{len(logins)}; Path=/; HttpOnly"
            return httpx.Response(200, headers={"Set-Cookie": cookie},
                                  json={"authenticated": True, "csrfToken": f"private-csrf-{len(logins)}"})
        assert message.headers["Cookie"] == f"session=private-cookie-{len(logins)}"
        if message.url.path == installed.API + "/export":
            assert "X-CSRF-Token" not in message.headers
            return httpx.Response(403)
        assert message.headers["X-CSRF-Token"] == f"private-csrf-{len(logins)}"
        if message.method == "POST":
            writes.append(message.content)
            return httpx.Response(401 if fault == "write" else 202)
        return httpx.Response(200)

    with installed.AdminClient("http://127.0.0.1:8010", verify, transport=httpx.MockTransport(request)) as client:
        client.login("private-password")
        now[0] = 6 * 3600 - 1
        client.get(installed.API + "/status").raise_for_status()
        assert logins == [0]
        now[0] += 1
        if fault in {"owner", "login"}:
            with pytest.raises(ValueError if fault == "owner" else httpx.HTTPStatusError):
                client.post(installed.API + "/update", json={})
            assert not writes and len(logins) == (1 if fault == "owner" else 2)
        else:
            result = client.post(installed.API + "/update", json={})
            assert result.status_code == (401 if fault == "write" else 202)
            assert writes == [b"{}"] and logins == [0, 6 * 3600]
            for hour in (8, 18, 24):
                now[0] = hour * 3600
                client.get(installed.API + "/status").raise_for_status()
            assert logins == checks == [0, 6 * 3600, 18 * 3600, 24 * 3600]
    assert "private-" not in "".join(capsys.readouterr())


@pytest.mark.parametrize("materials_only", [True, False])
def test_isolated_profiles_start_with_local_runtime_settings(monkeypatch, tmp_path, materials_only):
    private = ("AWS_SECRET_ACCESS_KEY", "AWS_SHARED_CREDENTIALS_FILE", "GOOGLE_APPLICATION_CREDENTIALS",
               "SSH_AUTH_SOCK", "GPG_AGENT_INFO", "DBUS_SESSION_BUS_ADDRESS", "HF_TOKEN", "CUSTOM_CREDENTIAL",
               "HTTP_PROXY", "https_proxy", "ALL_PROXY", "no_proxy")
    for name in (*private, "LLAMA_API_KEY", "LLAMA_ARG_N_PREDICT", "LLAMA_API_KEY_FILE"):
        monkeypatch.setenv(name, "external")
    runtime = {"HIP_VISIBLE_DEVICES": "1", "ROCR_VISIBLE_DEVICES": "1", "LD_LIBRARY_PATH": "/opt/rocm/lib"}
    for name, value in runtime.items():
        monkeypatch.setenv(name, value)

    def inspect(cli, command, root, env):
        assert command == ["--Initialize"]
        names = {name.upper() for name in env}
        assert not {name.upper() for name in private}.intersection(names)
        assert all(env[name] == value for name, value in runtime.items())
        assert env["LLAMA_API_KEY"] == "temporary"
        assert "LLAMA_ARG_N_PREDICT" not in env and "LLAMA_API_KEY_FILE" not in env
        for name in ("HOME", "XDG_RUNTIME_DIR", "XDG_CACHE_HOME", "VASTARMORAI_HOME", "LLAMA_CACHE"):
            assert Path(env[name]).is_relative_to(tmp_path)
        raise InterruptedError("before launch")

    monkeypatch.setattr(installed.smoke, "command", inspect)
    args = SimpleNamespace(materials_only=materials_only)
    with (installed.temporary_workspace(tmp_path, "test-environment-") as work,
          pytest.raises(InterruptedError, match="before launch")):
        with installed.deployment(tmp_path / "cli", Path(work) / "stack", args, None, key="temporary"):
            pytest.fail("Unexpected launch")


def test_installed_crawl_defaults_distinguish_old_profiles_and_new_packages():
    template = json.loads((installed.smoke.PROJECT / "vastarmorai.json").read_bytes())["materialsSync"]
    installed._check_crawl_defaults(template, legacy=False)
    installed._check_crawl_defaults({**template, "idleSeconds": latency.IDLE_SECONDS}, legacy=False)
    installed._check_crawl_defaults({"requestsPerSecond": 2}, legacy=True)
    for key in installed.CrawlLimits().as_dict():
        with pytest.raises(AssertionError):
            installed._check_crawl_defaults({k: v for k, v in template.items() if k != key}, legacy=False)
    with pytest.raises(AssertionError):
        installed._check_crawl_defaults(template, legacy=True)


@pytest.mark.parametrize(("settings", "minutes"), [({}, 60), ({"maxRoundMinutes": 120}, 135)])
async def test_installed_full_update_uses_the_running_budget(monkeypatch, settings, minutes, tmp_path):
    def request(req):
        assert req.method == "GET" and req.url.path == installed.API + "/settings"
        return httpx.Response(200, json={"revision": "r", "settings": settings})

    clock = iter([0, minutes * 60])
    monkeypatch.setattr(installed, "time", SimpleNamespace(monotonic=clock.__next__))
    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(request)) as client:
        with pytest.raises(TimeoutError, match=f"{minutes} minute"):
            await installed.full_update(client, "http://localhost", tmp_path, manual=False)


def test_reader_requires_a_verified_source_in_the_current_publication(tmp_path):
    seed = tmp_path / "seed"
    (seed / _KEY).parent.mkdir(parents=True)
    (seed / _KEY).write_text(_DOCUMENT, encoding="utf-8")
    (seed / "Products/图.png").write_bytes(_IMAGE)
    repo = Repository(tmp_path / "materials.sqlite3")
    repo.initialize(seed)
    original = repo.head()
    document = installed._reader_document(repo.path, original)
    assert document.relative_path == _KEY and document.title == "AH-CI 测试卡"
    with pytest.raises(ValueError, match="No verified document"):
        installed._reader_document(repo.path, original, official=True)
    repo.restrict({_KEY: "待核验"})
    with pytest.raises(ValueError, match="Publication changed"):
        installed._reader_document(repo.path, original)
    with pytest.raises(ValueError, match="No verified document"):
        installed._reader_document(repo.path, repo.head())


@pytest.mark.parametrize("mixed", [False, True])
def test_installed_version_probes(monkeypatch, mixed):
    """Drive the real admin selection, conflict and one-time download handlers."""
    from tests.fixtures.manual_store import _publish, _request

    config = state.default_config_path()
    root = config.parent.parent
    state.write_json(config, state.read_json(Path(__file__).resolve().parents[1] / "vastarmorai.json"))
    directory = state.data_dir(config)
    password = "test-only-materials-installed"
    monkeypatch.setattr(admin_auth, "PASSWORD_ITERATIONS", 25)
    state.write_json(directory / "admin-auth.json", admin_auth.Credential.create(password.encode()).serialize())
    seed = root / "seed"
    (seed / _KEY).parent.mkdir(parents=True)
    document = _DOCUMENT.replace("测试卡", "测试卡 +++ 版本") if mixed else _DOCUMENT
    (seed / _KEY).write_text(document, encoding="utf-8")
    (seed / "Products/图.png").write_bytes(_IMAGE)
    repo = Repository(directory / "materials.sqlite3")
    repo.initialize(seed)
    for parent in (1, 2):
        if mixed and parent == 2:
            pending = _request(repo, identifier=uuid4().hex, dataset="待理解", data=b"pending")
            pending.update(state="pending", model="", overview="", hasVisual=True, fragments=[])
            _publish(repo, _request(repo), pending)
            continue
        version = repo.stage(parent, {_KEY: document + f"\nrevision {parent + 1}"})
        repo.activate(version, parent)

    def submit(action, expected, revision):
        assert action == "rollback"
        if repo.head().revision != revision:
            raise ValueError("stale")
        task = uuid4().hex
        repo.start(task, action)
        repo.rollback(expected[1])
        repo.finish(task, "success", {})
        return task

    scheduler = SimpleNamespace(repository=repo, available=True, submit=submit, status=lambda: {"running": False},
                                save_settings=lambda store, rev, data: store.save_materials(rev, data))
    app = admin.create_admin_app(SimpleNamespace(materials_sync=scheduler), config, directory, 31811, root)
    origin = "http://127.0.0.1:31811"
    with TestClient(app, base_url=origin, headers={"Origin": origin}, client=("127.0.0.1", 52000)) as client:
        response = client.post(admin_auth.API_PATH + "/login", json={"password": password})
        client.headers["X-CSRF-Token"] = response.raise_for_status().json()["csrfToken"]
        assert versions.verify_admin(client, root, repo.path)["version"] == 3
        versions.save_snapshot(client, repo.path, root / "full.sqlite3")
        versions.save_snapshot(client, repo.path, root / "version.sqlite3", selected=1)


@pytest.mark.parametrize("drift", [{}, {"revision": "new"}, {"version": 5}, {"total": 102}, {"page": 1}])
def test_version_list_checks_pin_every_page(drift):
    scope = {"version": 4, "revision": "pinned"}
    expected = [(f"Knowledge/{i:03}.md", "Knowledge") for i in range(101)]

    def respond(request):
        query = request.url.params
        assert query["version"] == "4" and query["revision"] == "pinned" and query["origin"] == "manual"
        assert query["pageSize"] == "100" and query["page"] in {"1", "2"}
        page = int(query["page"])
        items = [{"path": k, "section": s} for k, s in expected[(page - 1) * 100:page * 100]]
        result = dict(scope, total=len(expected), page=page, pageSize=100, items=items)
        if page == 2:
            result.update(drift)
        return httpx.Response(200, json=result)

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(respond)) as client:
        if drift:
            with pytest.raises(AssertionError):
                versions._selection_rows(client, scope, origin="manual")
        else:
            assert versions._selection_rows(client, scope, origin="manual") == expected


@pytest.mark.parametrize("fault", ["", "no_query", "no_section", "title_only", "body_only", "first_only", "fallback"])
def test_version_search_distinguishes_fields_and_no_match(fault):
    scope = {"version": 8, "revision": "pinned"}
    products = {"a": ("甲", ""), "b": ("乙", "产品编号 AA-01\n可搭配甲"), "c": ("丙", "测试款")}
    queries = []

    def respond(request):
        query = request.url.params.get("q", "")
        queries.append(query)
        keys = {"": ["a", "b", "c"], "甲": ["a", "b"], "产品编号 AA-01": ["b"]}.get(query, [])
        if fault == "no_query":
            keys = list(products)
        if fault == "title_only" and query:
            keys = [k for k in keys if query in products[k][0]]
        if fault == "body_only" and query:
            keys = [k for k in keys if query in products[k][1]]
        if fault == "first_only" and query:
            keys = keys[:1]
        if fault == "fallback" and not keys:
            keys = ["a"]
        items = [{"path": k, "section": "Products"} for k in keys]
        if fault == "no_section" and not query:
            items.append({"path": "other", "section": "Knowledge"})
        return httpx.Response(200, json=dict(scope, total=len(items), page=1, pageSize=100, items=items))

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(respond)) as client:
        if fault:
            with pytest.raises(AssertionError):
                versions._verify_product_search(client, scope, products, "a")
        else:
            versions._verify_product_search(client, scope, products, "a")
            assert queries[:3] == ["", "甲", "产品编号 AA-01"] and len(queries) == 4


def test_visible_token_requires_nonblank_content_and_complete_stream():
    events = [
        'data: {"choices":[{"delta":{"role":"assistant","reasoning_content":"ignore"}}]}',
        'data: {"choices":[{"delta":{"content":" "}}]}',
        'data: {"choices":[{"delta":{"content":"好"}}]}',
        "data: [DONE]",
    ]

    def stream(request):
        return httpx.Response(200, text="\n\n".join(events), headers={"x-request-id": "id"})

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(stream)) as chat:
        assert latency._request(chat)[0] == "id"
        events.pop()
        with pytest.raises(AssertionError, match="Incomplete"):
            latency._request(chat)
        events[-1] = "data: [DONE]"
        with pytest.raises(AssertionError, match="visible"):
            latency._request(chat)


def test_trace_rejects_dispatch_after_observation_and_multiple_racing_chunks(monkeypatch):
    reports = []
    monkeypatch.setattr(latency, "_emit", reports.append)
    logs = state.default_config_path().parent
    run = logs / "run"
    run.mkdir(parents=True)
    (run / "gateway.log").write_text(
        'prefix {"event":"http_request","requestId":"a","route":"llama_completion",'
        '"activityStartNs":100,"activityEndNs":180,"activityStartSequence":1,"activityEndSequence":2,'
        '"status":200,"outcome":"complete"}',
        encoding="utf-8",
    )
    worker = run / "supervisor.log"
    valid = ("materials-index dispatch monotonic_ns=60 pid=12 batch=60 kind=text\n"
             "materials-index sent monotonic_ns=70 pid=12 batch=60 kind=text\n"
             "materials-index headers monotonic_ns=190 pid=12 batch=60 kind=text\n"
             "materials-index complete monotonic_ns=200 pid=12 batch=60 kind=text\n"
             "materials-index suspended monotonic_ns=210\n")

    def check(seconds=2):
        return latency._check_trace(logs, ["a"], timeout_seconds=seconds, run_id="run", worker=12)

    worker.write_text(valid, encoding="utf-8")
    assert check()
    assert (reports[-1]["sentNs"], reports[-1]["headersNs"]) == (70, 190)
    for received in (90, 100, 101, 200):
        worker.write_text(valid.replace("ns=190 ", f"ns={received} "), encoding="utf-8")
        assert check() is (received > 100)
        assert reports[-1]["headersNs"] == received
        assert reports[-1]["inFlight"] == int(received > 100)
    worker.write_text(valid.replace("ns=70 ", "ns=100 "), encoding="utf-8")
    assert check()
    for bad in (valid.replace("ns=70 ", "ns=120 "), valid.replace("ns=200 ", "ns=100 "),
                valid.replace("pid=12", "pid=13"), valid.replace("batch=60", "batch=61"),
                valid.replace("sent ", "missing ")):
        worker.write_text(bad, encoding="utf-8")
        assert not check()
    worker.write_text(valid.replace("ns=200", "ns=3000000120").replace("ns=210", "ns=3000000130"),
                      encoding="utf-8")
    assert check(5)
    with pytest.raises(AssertionError, match="profile timeout"):
        check()
    assert not latency.startup_verified(logs, "a", 12)
    worker.write_text("materials-index loading monotonic_ns=30 pid=12\n"
                      "materials-index loaded monotonic_ns=130 pid=12\n", encoding="utf-8")
    assert latency.startup_verified(logs, "a", 12)
    assert not latency.startup_verified(logs, "a", 13)
    for at, error in ((140, "Multiple"), (230, "paused"), (5_000_000_120, "paused")):
        extra = "materials-index dispatch monotonic_ns=120\n" if error == "Multiple" else ""
        worker.write_text(valid + extra + f"materials-index dispatch monotonic_ns={at}", encoding="utf-8")
        with pytest.raises(AssertionError, match=error):
            check()
    worker.write_text(valid + "materials-index dispatch monotonic_ns=120\nmaterials-index complete monotonic_ns=205",
                      encoding="utf-8")
    with pytest.raises(AssertionError, match="Concurrent"):
        check()


def test_sustained_stream_cannot_replace_an_unobserved_preemption(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    offset = 6_000_000_000
    monkeypatch.setattr(latency, "_entries", lambda *args, **kwargs: {
        "a": (100, 180, 1, 2), "long": (offset + 100, offset + 180, 3, 4)})

    def trial(base, sent):
        return "".join(f"materials-index {kind} monotonic_ns={base + at} pid=12 batch={base + 60} kind=text\n"
                       for kind, at in (("dispatch", 60), ("sent", sent), ("headers", 190), ("complete", 200),
                                        ("suspended", 210)))

    for first, sustained, expected in ((120, 70, False), (70, 120, True)):
        (run / "supervisor.log").write_text(trial(0, first) + trial(offset, sustained))
        assert latency._check_trace(tmp_path, ["a"], stream_id="long", run_id="run", worker=12,
                                    timeout_seconds=5) is expected


@pytest.mark.parametrize("seconds", [1, 2, 5, 8, 60])
def test_timeout_requires_retirement_before_dispatch(seconds):
    end = seconds * 1_000_000_000
    events = [(10, "dispatch", 0), (15, "sent", 21), (end - 49_000_000, "interrupted", 0),
              (end + 201_000_000, "retired", 21), (end + 2_201_000_000, "loading", 22),
              (end + 3_201_000_000, "loaded", 22), (end + 4_201_000_000, "dispatch", 0)]
    assert materials_recovery._verify(events, 21, 100, seconds)
    for elapsed, expected in ((end - 50_000_001, None), (end - 50_000_000, 22), (end, 22)):
        boundary = [*events[:2], (10 + elapsed, "interrupted", 0), *events[3:]]
        assert materials_recovery._verify(boundary, 21, 100, seconds) == expected
    overdue = [*events[:2], (end + 11, "interrupted", 0), *events[3:]]
    assert not materials_recovery._verify(overdue, 21, 100, seconds)
    for bad in (events[:1], events[:1] + events[2:], events[:1] + [(15, "sent", 18)] + events[2:],
                events[:2] + [(80, "headers", 21)] + events[2:], events[:2] + [(110, "complete", 0)] + events[2:]):
        assert not materials_recovery._verify(bad, 21, 100, seconds)
    for bad in (events[:3] + events[4:], events[:3] + [(end + 10_000_000, "dispatch", 0)] + events[3:]):
        with pytest.raises(AssertionError):
            materials_recovery._verify(bad, 21, 100, seconds)


def test_preemption_probe_uses_the_verified_slot_reader(monkeypatch):
    from unittest.mock import Mock

    reader = Mock(side_effect=[[{"is_processing": False}], OSError, [{"is_processing": True}]])
    monkeypatch.setattr(latency, "request_slots", reader)
    settings = object()
    assert latency._server_idle(settings)
    reader.assert_called_once_with(settings, timeout=1)
    assert not latency._server_idle(settings)
    with pytest.raises(AssertionError):
        latency._server_idle(settings)


async def test_hybrid_model_key_is_not_shared_with_mcp():
    def handler(request):
        assert request.headers["authorization"] == "Bearer private"
        choice = {"message": {"role": "assistant", "content": "response"}, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice]})

    async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(handler)) as client:
        chat = customer_stack.Chat(client, None, [], "SmartXH", model_key="private")
        trace = {"user": "test", "steps": []}
        await chat.turn([], trace)
        assert trace["answer"] == "response"
        assert "private" not in repr(chat) and "private" not in repr(trace)
        assert "authorization" not in client.headers
