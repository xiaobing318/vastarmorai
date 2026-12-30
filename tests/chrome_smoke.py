"""Exercise the frozen administration site with Google Chrome in an isolated profile."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from playwright.sync_api import CDPSession, Download, Locator, Page, expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.chrome import find_chrome
from vastarmorai_mcp_materials.database import reader, snapshot


def sign_in(page: Page, case: dict) -> None:
    if "setupPath" in case:
        path = Path(case["setupPath"])
        expect(page.locator("#setup-form")).to_be_visible()
        expect(page.locator(".setup code")).to_have_text("/".join(path.parts[-4:]))
        page.locator("#setup-code").fill(path.read_text().strip())
        page.locator("#setup-password").fill(case["password"])
        page.locator("#setup-confirmation").fill(case["password"])
        page.locator("#setup-submit").click()
    password = page.locator(".login-panel input[autocomplete=current-password]")
    password.fill(case["password"])
    password.press("Enter")
    expect(page.get_by_role("tab", name="MCP Servers")).to_have_attribute("aria-selected", "true")


def verify_resize(page: Page, cdp: CDPSession) -> None:
    """Check real viewport changes and pinch zoom without a reload or sign-out."""
    start = page.evaluate("performance.timeOrigin")
    for width, height in ((900, 760), (1360, 900), (980, 820), (1210, 860)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("([w,h]) => innerWidth === w && innerHeight === h", arg=[width, height])
    for scale in (1.25, 1):
        cdp.send("Emulation.setPageScaleFactor", {"pageScaleFactor": scale})
        page.wait_for_function("scale => visualViewport.scale === scale", arg=scale)
    if (page.evaluate("performance.timeOrigin") != start or page.get_by_role("tab").count() < 5
            or page.evaluate("getComputedStyle(document.documentElement).backgroundColor") != "rgb(248, 250, 248)"):
        raise RuntimeError("Resize reloaded the administration site or changed the signed-in page")


def verify_collection_input(page: Page, cdp: CDPSession) -> None:
    """Dispatch composition through Chrome's IME while a real status request completes."""
    page.locator(".materials button[data-view=knowledge]").click()
    page.locator(".knowledge button[data-action=create]").click()
    name = page.locator("#collection-name")
    preview = page.locator("button[data-action=preview]")
    expect(name).to_be_focused()
    page.locator("dialog[open] input[type=file]:not([webkitdirectory])").set_input_files({
        "name": "说明.txt", "mimeType": "text/plain", "buffer": "中文资料".encode(),
    })
    cdp.send("Input.imeSetComposition", {"text": "zhongwen", "selectionStart": 8, "selectionEnd": 8})
    expect(name).to_have_value("zhongwen")
    with page.expect_response(lambda reply: urlsplit(reply.url).path.endswith("/knowledge/status")) as refresh:
        page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    if not refresh.value.ok or not isinstance(refresh.value.json(), dict):
        raise RuntimeError("The collection status refresh failed during composition")
    page.keyboard.press("Enter")
    expect(name).to_be_focused()
    expect(name).to_have_value("zhongwen")
    expect(preview).to_be_disabled()
    cdp.send("Input.insertText", {"text": "中文"})
    expect(name).to_have_value("中文")
    page.keyboard.type("A3")
    expect(name).to_have_value("中文A3")
    preview.click()
    expect(page.locator("dialog[open] h3")).to_contain_text("中文A3")
    page.locator("button[data-action=discard]").click()
    expect(name).to_have_count(0)


def download(page: Page, cdp: CDPSession, action: Locator, *, cancel: bool = False) -> Download:
    folder = Path.cwd() / "downloads"
    before = set(folder.iterdir())
    # An instant message export can finish before Download.cancel() reaches the browser.
    # Deny it at the browser boundary, then require Chrome to report cancellation.
    cdp.send("Browser.setDownloadBehavior", {
        "behavior": "deny" if cancel else "allowAndName",
        "downloadPath": str(folder), "eventsEnabled": True,
    })
    with page.expect_download(timeout=30_000) as event:
        action.click()
    transfer = event.value
    if cancel:
        if transfer.failure() != "canceled" or set(folder.iterdir()) != before:
            raise RuntimeError("Chrome did not cancel the transfer cleanly")
    elif transfer.failure() is not None:
        raise RuntimeError("Chrome could not complete the authenticated download")
    return transfer


def verify_message(page: Page, cdp: CDPSession, case: dict) -> None:
    page.get_by_role("tab", name=re.compile("会话数据|Session Data")).click()
    page.get_by_role("button", name=re.compile("查看会话|View session|阅读会话|Open session", re.I)).first.click()
    details = page.locator("article.selected-message .session-metadata")
    details.locator("summary").click()
    link = details.get_by_role("link", name=re.compile("下载完整消息|Download full message", re.I))
    expect(link).to_have_js_property("href", case["url"])
    download(page, cdp, link, cancel=True)
    transfer = download(page, cdp, link)
    if transfer.url != case["url"] or hashlib.sha256(transfer.path().read_bytes()).hexdigest() != case["sha256"]:
        raise RuntimeError("Downloaded message differs from its committed SHA-256")


def verify_materials_export(page: Page, cdp: CDPSession) -> None:
    # Exercise Chrome's native download manager without a system save dialog.
    page.evaluate("Object.defineProperty(window, 'showSaveFilePicker', {value: undefined})")
    page.get_by_role("tab", name=re.compile("^(资料库|Materials)$")).click()
    page.locator(".materials button[data-view=knowledge], .materials .unavailable").first.wait_for()
    if page.locator(".materials .unavailable").count():
        return  # A custom materials directory has no managed database.
    verify_collection_input(page, cdp)
    page.locator(".materials button[data-view=versions]").click()
    selection = page.locator(".materials .selection select")
    expect(selection).to_be_visible()
    version, = selection.select_option(index=selection.locator("option").count() - 1)
    buttons = page.locator(".materials .switcher .download button")
    canceled = download(page, cdp, buttons.first, cancel=True)
    for index, prefix in enumerate(("materials", "materials-all")):
        transfer = download(page, cdp, buttons.nth(index))
        if transfer.url == canceled.url:
            raise RuntimeError("Export reused a canceled download ticket")
        target = Path.cwd() / f"{prefix}-资料库.sqlite3"
        transfer.save_as(target)
        if not snapshot(target).documents:
            raise RuntimeError("The exported database has no readable materials snapshot")
        with reader(target) as db:
            editions = {v: datetime.fromisoformat(created)
                        for v, created in db.execute("SELECT id,created FROM versions")}
            if int(version) not in editions or index == 0 and len(editions) != 1:
                raise RuntimeError("Materials export contains the wrong edition")
            stamp = max(editions.values()).astimezone(ZoneInfo("Asia/Shanghai"))
            if transfer.suggested_filename != f"{prefix}-{stamp:%Y-%m-%d-%H-%M-%S}.sqlite3":
                raise RuntimeError("Materials export filename does not match the creation time")
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name='vectors'").fetchone():
                raise RuntimeError("Materials export contains a derived index")
    print("Chrome materials IME, canceled draft, fresh export tickets and SQLite checks passed", flush=True)


def main() -> None:
    case = json.load(sys.stdin)
    admin = f"http://127.0.0.1:{int(case['port'])}"
    if "url" in case and urlsplit(case["url"])[:2] != urlsplit(admin)[:2]:
        raise ValueError("Expected a local export from the isolated administration site")
    chrome = find_chrome()
    print(chrome.describe(), flush=True)
    with sync_playwright() as api, api.chromium.launch_persistent_context(
        user_data_dir=Path.cwd() / "profile", executable_path=chrome.path, chromium_sandbox=True,
        downloads_path=Path.cwd() / "downloads", accept_downloads=True, service_workers="block",
    ) as context:
        page = context.pages[0]
        page.set_default_timeout(15_000)
        page.goto(admin)
        sign_in(page, case)
        if "setupPath" in case:
            print("Chrome first-time setup and login passed", flush=True)
            return
        cdp = context.new_cdp_session(page)
        verify_resize(page, cdp)
        verify_message(page, cdp, case)
        print("Chrome login, resize, zoom, download cancellation and message SHA-256 passed", flush=True)
        verify_materials_export(page, cdp)


if __name__ == "__main__":
    main()
