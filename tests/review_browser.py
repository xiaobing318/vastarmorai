"""Opt-in offline review smoke test. Run .venv/bin/python -IB tests/review_browser.py.

Requires a completed --BuildUi, a real Google Chrome and Playwright.
Both administrators use the real UI, loopback API, scheduler and SQLite repository.
The fixture preloads both candidate snapshots in-process and steps the worker without starting a model.
"""

import asyncio
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import secrets
import socket
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _seed(work, directory):
    from tests.fixtures.manual_store import _DOC, _KEY, _publish
    from tests.fixtures.website_review import KEY, _copy
    from tests.fixtures.website_previews import _site
    from tests.fixtures.manual_review import _copy as manual_copy
    from vastarmorai_mcp_materials import evidence_projection
    from vastarmorai_service_manager.materials_sync.repository import Repository

    seed = work / "seed"
    (seed / _KEY).parent.mkdir(parents=True)
    (seed / _KEY).write_text(_DOC, encoding="utf-8")
    repository = Repository(directory / "materials.sqlite3")
    repository.initialize(seed)
    _site(repository)
    texts = [f"工艺标记{i:03d}" for i in range(62)]
    _copy(repository, *texts, name="poster.png", location="图片 总览")
    copy = repository.sources()[KEY]["understanding"]
    part, = copy["fragments"]
    part["witnesses"] = {"fact": texts}
    for i, proof in enumerate(part["proofs"]):
        proof.update(evidence=i, evidenceDigest=evidence_projection.digest(texts[i]))
    current = repository.head().active
    repository.activate(repository.stage(current, {}, understandings={KEY: copy}), current)
    _publish(repository, manual_copy(repository))
    return repository


def _publisher(repo):
    """Use the production two-pass publisher, with a local reader and no supervisor process."""
    from vastarmorai_mcp_materials.database_index import build_snapshot
    from vastarmorai_service_manager.materials_sync.publisher import Publisher

    preloads = []

    class LocalPublisher(Publisher):
        def _wait(self, targets, head, cancelled, *, final):
            assert targets.active == head.active and not cancelled() and head == repo.head()
            assert build_snapshot(repo.snapshot(head.pending)).documents
            preloads.append(final)

    def command(payload):
        if not payload:
            return repo.head()
        head = payload["head"]
        assert head == repo.head()
        if "task" not in payload:
            assert preloads == [False]
            return
        assert preloads == [False, True]
        preloads.clear()
        with payload["activation"]() as receipt:
            repo.activate(head.pending, head.active, task=payload["task"], report=payload["report"], receipt=receipt)

    return LocalPublisher(repo, command)


def _private_paths(work):
    from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path
    from vastarmorai_service_manager import state

    config = checked_path(state.default_config_path())
    directory = state.data_dir(config)
    # Windows uses extended-length I/O paths even under a short local profile.
    home = ordinary_path(checked_path(work).resolve()) / "home"
    if (ordinary_path(config.resolve()) != home / "config/vastarmorai.json"
            or ordinary_path(directory.resolve()).parent != home / "data"):
        raise ValueError("双会话审核测试的配置或数据目录不在当前隔离实例内")
    return config, directory


@asynccontextmanager
async def _server(work, password):
    from tests.fixtures.access import existing_credential
    from vastarmorai_service_manager import admin, state
    from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
    from vastarmorai_service_manager.materials_sync.review_worker import Worker
    from vastarmorai_service_manager.materials_sync.scheduler import Scheduler
    from vastarmorai_service_manager.materials_sync.vision import VisionRuntime

    config, directory = _private_paths(work)
    state.write_json(config, state.read_json(ROOT / "vastarmorai.json"))
    existing_credential(directory, password)
    repo = _seed(work, directory)
    scheduler = Scheduler(repo, _publisher(repo), lambda: {"enabled": False, "dailyAt": "03:00"},
                          logging.getLogger("review_browser"), hybrid=False)
    scheduler.intake = Intake(repo)
    controller = SimpleNamespace(materials_sync=scheduler, admin_snapshot=lambda: {})
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        host, port = listener.getsockname()
        app = admin.create_admin_app(controller, config, directory, port)
        server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, proxy_headers=False,
                                                access_log=False, log_level="error", ws="none"))
        runner = asyncio.create_task(server.serve(sockets=[listener]))
        scheduler.start(app.state.writes)
        try:
            # Drive the production queue explicitly so this test never probes a GPU or starts inference.
            scheduler.vision = VisionRuntime(controller, scheduler)
            scheduler.set_available(True)
            async with asyncio.timeout(10):
                while not server.started:
                    if runner.done():
                        await runner
                        raise RuntimeError("Admin server exited before startup")
                    await asyncio.sleep(.02)
            yield f"http://{host}:{port}", repo, Worker(scheduler.vision)
        finally:
            server.should_exit = True
            try:
                await runner
            finally:
                scheduler.stop()


async def _login(browser, origin, password, errors):
    from playwright.async_api import expect

    page = await browser.new_page(viewport={"width": 1440, "height": 1050}, locale="zh-CN", service_workers="block")
    page.set_default_timeout(10000)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("response", lambda reply: errors.append((urlsplit(reply.url).path, reply.status))
            if reply.status >= 500 else None)
    await page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(origin + "/")
                     else route.abort())
    await page.goto(origin + "/")
    field = page.locator('.login-wrap input[autocomplete="current-password"]')
    await field.fill(password)
    await field.press("Enter")
    await page.get_by_role("tab", name="资料库").click()
    await page.locator(".workbench .other summary").click()
    await page.locator(".workbench [data-target=reviews][data-review=deferred]").click()
    await page.locator(".sheets .inspect").click()
    await expect(page.locator(".sheet .facts article")).to_have_count(20)
    image = page.locator(".sheet aside img")
    await expect(image).to_be_visible()
    await expect(image).to_have_js_property("complete", True)
    assert await image.evaluate("element => element.naturalWidth > 0")
    return page


async def _submit(page):
    await page.locator(".sheet .primary").click()
    await page.locator("[aria-labelledby=confirm-title][open] .primary").click()


async def _official(first, second, origin, repo, worker):
    from playwright.async_api import expect

    from tests.fixtures.website_review import _body
    from vastarmorai_service_manager.admin_auth import API_PATH
    from vastarmorai_service_manager.materials_sync import review_official

    api = origin + API_PATH
    base = api + "/materials-sync/review-sheets"
    initial = repo.head()
    rows = review_official.rows(repo)
    assert len(rows) == 62
    assets = repo.assets()
    stages = []
    first.on("request", lambda req: stages.append(req.post_data_json) if req.url == base + "/stage" else None)
    facts = first.locator(".sheet .facts article")
    await facts.nth(0).locator('[value="original"]').check()
    await facts.nth(1).get_by_role("checkbox").check()
    for start in range(0, len(rows), 20):
        if start:
            await first.locator(".sheet .pager button:last-child").click()
        await expect(facts.first.locator(".fact")).to_have_text(rows[start]["text"])
        await expect(first.locator(".sheet .accept-page")).to_be_disabled()
        # These fixtures are deliberately uncertain. Only individual decisions are valid.
        for offset in range(2 if not start else 0, min(20, len(rows) - start)):
            await facts.nth(offset).locator('[value="accept"]').check()

    # Pause only the second administrator's commit. Both staged bodies and both commits
    # reach the real API, in a deterministic order, with distinct cookies and CSRF tokens.
    held, release = asyncio.Event(), asyncio.Event()

    async def hold(route):
        held.set()
        await release.wait()
        await route.continue_()

    await second.route(base + "/commit", hold)
    guide = "请核对图中所标型号的最后一位"
    await second.locator('.sheet [value="guide"]').first.check()
    await second.locator(".sheet textarea").fill(guide)
    try:
        await _submit(second)
        await asyncio.wait_for(held.wait(), 10)
        assert not await second.evaluate("v => [sessionStorage, localStorage].some(s => JSON.stringify(s).includes(v))",
                                         guide)
        async with first.expect_response(base + "/commit") as committing:
            await _submit(first)
        response = await committing.value
        assert response.status == 202 and (await response.json())["state"] == "queued"
        commit = response.request.post_data_json
        key = commit["operationId"]
        assert [(p["seq"], p["last"], len(p["items"])) for p in stages] == [(0, False, 50), (1, True, 11)]
        assert all(p["operationId"] == key and p["version"] == initial.active for p in stages)
        assert {i["itemId"]: i["choice"] for p in stages for i in p["items"]} == {
            row["itemId"]: "original" if i == 0 else "accept" for i, row in enumerate(rows) if i != 1}
        assert repo.head() == initial
        assert await worker.step(None)
        after = repo.head()
        assert after.active == initial.active + 1 and after.pending is None
        async with second.expect_response(base + "/commit") as conflict:
            release.set()
        stale = await conflict.value
        assert stale.status == 409
    finally:
        release.set()

    await expect(second.locator(".submission [role=alert]")).to_contain_text("放弃暂存")
    await expect(second.locator(".submission .primary")).to_have_count(0)
    other = stale.request.post_data_json["operationId"]
    async with second.expect_response(base + "/operations/" + other + "/abort") as abort:
        await second.get_by_role("button", name="放弃暂存").click()
    assert (await (await abort.value).json())["state"] == "aborted"
    await expect(first.locator(".sheets .feedback.success")).to_contain_text(key, timeout=10000)
    receipt = base + "/operations/" + key
    assert (await second.request.get(receipt)).status == 404
    result = await (await first.request.get(receipt)).json()
    assert result["state"] == "done" and result["version"] == after.active
    assert (result["accepted"], result["original"], result["guided"]) == (60, 1, 0)
    session = await (await first.request.get(api + "/session")).json()
    duplicate = await first.request.post(base + "/commit", data=commit,
                                         headers={"Origin": origin, "X-CSRF-Token": session["csrfToken"]})
    assert duplicate.status == 200 and await duplicate.json() == result
    assert repo.head() == after and repo.assets() == assets
    body = _body(repo)
    assert guide not in body
    assert all((row["text"] in body) == (i >= 2) for i, row in enumerate(rows))


async def _manual(page, repo, worker):
    from playwright.async_api import expect

    from tests.fixtures.manual_review import _AUTO, _CLAIM, _LITERAL
    from tests.fixtures.manual_store import _ID
    from vastarmorai_service_manager.materials_sync import knowledge_store

    initial = repo.head()
    original = knowledge_store.original(repo, _ID)
    await page.locator("[data-view=importReviews]").click()
    await page.locator(".knowledge .sheets select").select_option("deferred")
    await page.locator(".knowledge .sheets .inspect").press("Enter")
    await expect(page.locator(".sheet .accept-page")).to_be_disabled()
    await expect(page.locator(".sheet aside")).to_contain_text(_LITERAL)
    facts = page.locator(".sheet .facts article")
    pending = facts.filter(has_text=_CLAIM)
    automatic = facts.filter(has_text=_AUTO)
    await expect(automatic.locator('[value="accept"]')).to_be_disabled()
    await expect(pending.locator('[value="guide"]')).to_be_disabled()
    await pending.locator('[value="accept"]').check()
    await automatic.locator('[value="original"]').check()
    async with page.expect_response("**/review-sheets/commit") as committing:
        await _submit(page)
    receipt = await (await committing.value).json()
    assert receipt["state"] == "queued"
    assert await worker.step(None)
    await expect(page.locator(".sheets .feedback.success")).to_contain_text(receipt["operationId"], timeout=10000)
    assert repo.head().active == initial.active + 1
    assert knowledge_store.original(repo, _ID) == original
    part, = knowledge_store.entry(repo, _ID)["fragments"]
    assert part["facts"] == [_LITERAL, _CLAIM]


async def _check(work, chrome):
    from playwright.async_api import async_playwright

    password = secrets.token_hex(24)
    errors = []
    async with _server(work, password) as (origin, repo, worker), async_playwright() as driver:
        async with await driver.chromium.launch(
            executable_path=chrome.path, chromium_sandbox=True,
            args=["--disable-gpu", "--disable-extensions", "--disable-background-networking",
                  "--no-proxy-server", "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"],
        ) as browser:
            first = await _login(browser, origin, password, errors)
            second = await _login(browser, origin, password, errors)
            await _official(first, second, origin, repo, worker)
            await _manual(first, repo, worker)
            assert not errors, errors


def main():
    from vastarmorai_service_manager.ui_assets import ui_read_lock
    from scripts.chrome import chrome_workspace, find_chrome
    from scripts.temporary_workspace import profile_environment

    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    chrome = find_chrome()
    with chrome_workspace() as env:
        folder = env["VASTARMORAI_BROWSER_TMPDIR"]
        work = Path(folder).resolve()
        env.update(profile_environment(work / "home"), CHROME_BIN=str(chrome.path), NO_PROXY="127.0.0.1")
        with patch.dict(os.environ, env), patch.object(tempfile, "tempdir", folder):
            os.environ.pop("_VASTARMORAI_HOME_HANDOFF", None)
            Path.home().mkdir(parents=True)
            with ui_read_lock():
                asyncio.run(_check(work, chrome))
    print(f"{chrome.product}: 2 admin sessions, 61 website decisions, 2 manual decisions, "
          "1 publication per sheet, stale commit blocked")


if __name__ == "__main__":
    main()
