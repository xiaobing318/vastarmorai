# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright==1.57.0"]
# ///
"""Live-reader acceptance against both built UIs and an actual delayed SSE response.

Run with an installed Chromium (or set CHROME_BIN) after building both UIs:
  python -B tests/run-live-session-stack.py -- uv run --no-project --no-cache tests/check-live-session-browser.py

Only this browser intercepts archive commits. Product code, clocks, live requests,
and all other archive traffic run normally.
"""

import asyncio
from collections import deque
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import time
from urllib.parse import quote, urlsplit

from playwright.async_api import async_playwright, expect


SAMPLES = 36
PROMPT = "Live reader acceptance. Reply with the supplied measurement markers."
END = "终🌿e\u0301"

# The upstream WebUI parses each SSE frame immediately before invoking its generation
# callback. Sampling that parse excludes model time and uses the same monotonic clock
# origin as the independent admin window (High Resolution Time, across same-host contexts).
SOURCE_CLOCK = """
(() => {
  const nativeParse = JSON.parse;
  const times = window.qaReceived = Object.create(null);
  const sent = window.qaSent = Object.create(null);
  const originalFetch = window.fetch;
  window.fetch = function(url, options) {
    if (typeof url === 'string' && url.endsWith('/vastarmorai/archive/live') && options?.body) {
      const frame = nativeParse(options.body);
      for (const marker of String(frame.content || '').match(/Q\\d{2}~/g) || []) {
        sent[marker] ??= performance.timeOrigin + performance.now();
      }
    }
    return originalFetch.apply(this, arguments);
  };
  JSON.parse = function(...args) {
    const result = nativeParse.apply(this, args);
    const text = result?.choices?.[0]?.delta?.content;
    if (typeof text === 'string') {
      window.qaLastSourceFrame = text;
      for (const marker of text.match(/Q\\d{2}~/g) || []) {
        times[marker] ??= performance.timeOrigin + performance.now();
      }
    }
    return result;
  };
})()
"""

# Record only laid-out text in the *selected article*, after the browser has had
# a paint opportunity. Labels on the tree, accessibility text and hidden content
# must not pass the latency test.
RENDER_CLOCK = """
(() => {
  const times = window.qaPainted = Object.create(null);
  const responses = window.qaDelivered = Object.create(null);
  const originalJSON = Response.prototype.json;
  Response.prototype.json = async function() {
    const value = await originalJSON.apply(this, arguments);
    const suffix = typeof value?.body?.content === 'string' ? value.body.content : '';
    for (const marker of suffix.match(/Q\\d{2}~/g) || []) {
      responses[marker] ??= performance.timeOrigin + performance.now();
    }
    return value;
  };
  const visibleMarkers = () => {
      const markers = new Set();
      const area = document.querySelector('.session-transcript');
      const field = area?.querySelector('article.selected-message .session-text');
      if (!field || document.visibilityState !== 'visible') return markers;
      if (!field.checkVisibility({opacityProperty: true, visibilityProperty: true})) return markers;
      const panel = area.getBoundingClientRect();
      const walker = document.createTreeWalker(field, NodeFilter.SHOW_TEXT);
      while (walker.nextNode()) {
        const node = walker.currentNode;
        for (const hit of node.textContent.matchAll(/Q\\d{2}~/g)) {
          if (Object.hasOwn(times, hit[0])) continue;
          const range = document.createRange();
          range.setStart(node, hit.index);
          range.setEnd(node, hit.index + hit[0].length);
          const box = range.getBoundingClientRect();
          const hitTarget = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
          if (box.width && box.height && box.bottom <= Math.min(innerHeight, panel.bottom) + 1 &&
              box.top >= Math.max(0, panel.top) - 1 && box.left >= Math.max(0, panel.left) - 1 &&
              box.right <= Math.min(innerWidth, panel.right) + 1 && field.contains(hitTarget)) {
            markers.add(hit[0]);
          }
        }
      }
      return markers;
  };
  let scheduled = false;
  const sample = () => {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      const beforePaint = visibleMarkers();
      if (!beforePaint.size) return;
      requestAnimationFrame(() => {
        const afterPaint = visibleMarkers();
        const now = performance.timeOrigin + performance.now();
        for (const marker of beforePaint) if (afterPaint.has(marker)) times[marker] ??= now;
      });
    });
  };
  new MutationObserver(sample).observe(document, {subtree:true, childList:true, characterData:true});
  addEventListener('scroll', sample, true);
})()
"""


def chromium_executable():
    candidates = [
        os.environ.get("CHROME_BIN"),
        shutil.which("chromium"), shutil.which("google-chrome"), shutil.which("chromium-browser"),
        Path(os.environ.get("ProgramFiles", "")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise RuntimeError("An installed Chromium is required. Set CHROME_BIN to its executable.")


def read_archive(db: Path):
    # SQLite must interpret Windows extended paths as filenames, not URI hosts.
    uri = "file:" + quote(str(db.absolute()), safe="") + "?mode=ro"
    return closing(sqlite3.connect(uri, uri=True))


def archive_row():
    """Query only this stack's private DB. A missing table before begin is valid."""
    db = Path(os.environ["QA_ARCHIVE_DB"])
    if not db.exists():
        return None
    with read_archive(db) as connection:
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE name='archives'").fetchone():
            return None
        rows = connection.execute("SELECT id,revision FROM archives WHERE deleted=0").fetchall()
        assert len(rows) <= 1, "The isolated test source must keep a single conversation identity"
        return rows[0] if rows else None


async def wait_stream(model, previous=None):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        response = await model.get("/__qa/state")
        assert response.ok, response.status
        stream = (await response.json())["active"]
        if stream and stream != previous:
            return stream
        await asyncio.sleep(.05)
    raise AssertionError("The patched WebUI did not open the expected chat completion stream")


async def emit(model, stream, **fields):
    response = await model.post("/__qa/emit", data={"id": stream, **fields})
    assert response.ok, (response.status, await response.text())


async def recover_without_commit(admin, chat, model, stream, field, before, suffix, baseline):
    disconnected = asyncio.Event()

    def failed(request):
        if "/sessions/" in request.url and "/live" in request.url and "INTERNET_DISCONNECTED" in (request.failure or ""):
            disconnected.set()

    admin.on("requestfailed", failed)
    await admin.context.set_offline(True)
    try:
        await asyncio.wait_for(disconnected.wait(), 25)
        await emit(model, stream, content=suffix)
        await chat.wait_for_function("suffix => window.qaLastSourceFrame === suffix", arg=suffix)
        assert await field.text_content() == before, "Offline reader must retain its last complete text"
    finally:
        await admin.context.set_offline(False)
        admin.remove_listener("requestfailed", failed)
    await expect(field).to_have_text(before + suffix, timeout=20000)
    assert archive_row() == baseline, "Live recovery must not depend on a new archive commit"


async def check_export(page, article, message_id, content, digests):
    db = Path(os.environ["QA_ARCHIVE_DB"])
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        with read_archive(db) as connection:
            stored = connection.execute("""SELECT p.sha256, a.revision FROM archive_message_rows AS m
                JOIN archive_payloads AS p ON p.id=m.payload_id JOIN archives AS a ON a.id=m.archive_id
                WHERE m.id=?""", (message_id,)).fetchone()
        if stored and stored[0] == digests.get(message_id):
            break
        await asyncio.sleep(.08)
    else:
        raise AssertionError("The exact final native message SHA was not published")
    link = article.get_by_role("link", name=re.compile("下载完整消息|Download full message", re.I))
    await expect(link).to_be_visible(timeout=15000)
    await expect(link).to_have_attribute("href", re.compile(rf"[?&]revision={stored[1]}(?:&|$)"), timeout=15000)
    async with page.expect_download(timeout=10000) as event:
        await link.click()
    handle = await event.value
    assert await handle.failure() is None
    data = (await handle.path()).read_bytes()
    message = json.loads(data)
    assert (message["id"], message["content"]) == (message_id, content)
    sha = hashlib.sha256(data).hexdigest()
    assert digests.get(message_id) == sha, "Exported bytes differ from the WebUI's final native message"
    return sha, stored[1]


async def sign_in(admin):
    await expect(admin.locator("#setup-form")).to_be_visible()
    relative = await admin.locator(".setup code").inner_text()
    if not re.fullmatch(r"state/[a-f0-9]{24}/[a-f0-9]{32}/admin-setup\.code", relative):
        raise RuntimeError("Expected a code file under the isolated runtime directory")
    home = Path(os.environ["VASTARMORAI_HOME"]).resolve(strict=True)
    code_file = (home / relative).resolve(strict=True)
    if not code_file.is_relative_to(home / "state") or admin.url != os.environ["QA_ADMIN_URL"] + "/":
        raise RuntimeError("The setup code must belong to the isolated test deployment")
    secret = os.urandom(24).hex()
    await admin.locator("#setup-code").fill(code_file.read_text().strip())
    await admin.locator("#setup-password").fill(secret)
    await admin.locator("#setup-confirmation").fill(secret)
    await admin.locator("#setup-submit").click()
    password = admin.locator('input[autocomplete=current-password]')
    await password.fill(secret)
    assert not code_file.exists(), "The setup code must be removed before login"
    await password.press("Enter")


async def exercise(chat, admin, model):
    held = 0
    release = asyncio.Event()
    saw_commit = asyncio.Event()
    digests = {}
    finished = asyncio.Event()

    def capture_finish(request):
        if request.method == "POST" and request.url.endswith("/vastarmorai/archive/live"):
            frame = request.post_data_json
            if frame["op"] == "finish":
                digests[frame["messageId"]] = frame["sha256"]
                finished.set()

    chat.on("request", capture_finish)

    async def hold_commit(route):
        nonlocal held
        if not release.is_set():
            held += 1
            saw_commit.set()
            await release.wait()
        await route.continue_()

    await chat.route("**/vastarmorai/archive/commit", hold_commit)
    await chat.add_init_script(SOURCE_CLOCK)
    await admin.add_init_script(RENDER_CLOCK)
    await asyncio.gather(chat.goto(os.environ["QA_CHAT_URL"]), admin.goto(os.environ["QA_ADMIN_URL"]))
    assert await chat.evaluate("document.visibilityState") == await admin.evaluate("document.visibilityState") == "visible"
    await sign_in(admin)
    await admin.get_by_role("tab", name=re.compile("Session Data|会话数据")).click()
    composer = chat.locator('textarea:visible, [contenteditable=true]:visible').last
    await composer.fill(PROMPT)
    await composer.press("Enter")
    first = await wait_stream(model)

    # Hold the model's first frame independently of the first commit. The admin
    # must already be able to discover and enter the running conversation.
    view = admin.get_by_role("button", name=re.compile("查看会话|View session|阅读会话|Open session", re.I))
    entry = admin.get_by_role("row").filter(has=view).first
    await expect(entry.locator('td[data-label="Questions"], td[data-label="用户提问数"]')).to_have_text("—", timeout=15000)
    await view.first.click(timeout=15000)
    before = archive_row()
    assert before and before[1] == 0, before
    assistant = admin.get_by_role("treeitem", name=re.compile("助手|Assistant", re.I)).first
    await assistant.click(timeout=10000)
    original_id = await assistant.get_attribute("data-node-id")
    assert original_id
    selected = admin.locator("article.selected-message")
    field = selected.locator(".session-text")
    warmup = "Reader is live "
    await emit(model, first, content=warmup)
    await expect(field).to_contain_text(warmup.strip())
    await field.scroll_into_view_if_needed()
    await asyncio.wait_for(saw_commit.wait(), 15)
    started = time.monotonic()

    try:
        fragments = [f"Q{index:02d}~ " for index in range(SAMPLES)]
        for fragment in fragments:
            await emit(model, first, content=fragment)
            await asyncio.sleep(.145)
        await expect(field).to_contain_text(fragments[-1].strip())
        await admin.wait_for_function("(n) => Object.keys(window.qaPainted).length === n", arg=SAMPLES)
        source_times, paint_times = await asyncio.gather(
            chat.evaluate("window.qaReceived"), admin.evaluate("window.qaPainted")
        )
        delays = [paint_times[p.strip()] - source_times[p.strip()] for p in fragments]
        assert min(delays) >= 0, "The reader cannot paint a marker before its source received it"
        p95 = sorted(delays)[math.ceil(.95 * len(delays)) - 1]
        sent, delivered = await asyncio.gather(chat.evaluate("window.qaSent"), admin.evaluate("window.qaDelivered"))
        stages = [[round(sent[p] - source_times[p]), round(delivered[p] - sent[p]),
                   round(paint_times[p] - delivered[p])] for p in source_times]
        print("Receive to send / send to admin / admin to paint (ms):", stages, flush=True)
        time_base = source_times[fragments[0].strip()]
        markers = [part.strip() for part in fragments]
        receive_offsets = [round(source_times[marker] - time_base, 3) for marker in markers]
        paint_offsets = [round(paint_times[marker] - time_base, 3) for marker in markers]
        assert archive_row() == before and held > 0
        assert time.monotonic() - started > 4, "Test must withhold commit across two 2-second checkpoints"
        # Cut the admin connection after measuring latency, while even the first
        # archive is still unavailable. Keep this out of the 36 timed markers.
        measured_text = warmup + "".join(fragments)
        live_rejoin = "Rejoined-before-first-archive "
        await recover_without_commit(admin, chat, model, first, field, measured_text, live_rejoin, before)
        await emit(model, first, content=END)
        await emit(model, first, done=True)
        complete = measured_text + live_rejoin + END
        await expect(field).to_have_text(complete)
        while original_id not in digests:
            finished.clear()
            await asyncio.wait_for(finished.wait(), 10)
        await admin.evaluate("""([id, text]) => {
          window.qaHandoffFrames = 0;
          window.qaHandoffErrors = [];
          function check() {
            const article = document.querySelector('article.selected-message');
            if (article?.dataset.messageId !== id || article.querySelector('.session-text')?.textContent !== text) {
              window.qaHandoffErrors.push(performance.now());
            }
            window.qaHandoffFrames++;
            window.qaHandoffMonitor = requestAnimationFrame(check);
          }
          check();
        }""", [original_id, complete])
    finally:
        release.set()

    deadline = time.monotonic() + 30
    while (row := archive_row()) == before and time.monotonic() < deadline:
        await asyncio.sleep(.08)
    assert row and row[0] == before[0] and row[1] > 0, (before, row)
    await expect(field).to_have_text(complete)
    await selected.locator(".session-metadata summary").click()
    first_export_sha, first_revision = await check_export(admin, selected, original_id, complete, digests)
    handoff_frames, failed_frames = await admin.evaluate("""() => {
      cancelAnimationFrame(window.qaHandoffMonitor);
      return [window.qaHandoffFrames, window.qaHandoffErrors.length];
    }""")
    assert handoff_frames > 0 and failed_frames == 0, "The final answer vanished or rolled back during archive handoff"

    # Real regeneration creates a sibling. Even a focused reader control must
    # survive; late selection of that sibling must include its earlier text.
    summary = selected.locator(".session-metadata summary")
    await summary.focus()
    release.clear()
    saw_commit.clear()
    baseline = archive_row()
    before_offline = "Sibling-before-selection new-tail"
    after_offline = before_offline + " offline-prefix"
    try:
        await chat.get_by_role("button", name="Regenerate", exact=True).last.click()
        second = await wait_stream(model, first)
        await emit(model, second, content="Sibling-before-selection ")
        next_node = admin.get_by_role("treeitem", name=re.compile("Sibling-before-selection"))
        await expect(next_node).to_be_visible()
        await expect(selected).to_have_attribute("data-message-id", original_id)
        await expect(summary).to_be_focused()
        await expect(selected.locator(".session-metadata")).to_have_attribute("open", "")
        await next_node.click()
        await expect(field).to_have_text("Sibling-before-selection ")
        second_id = await selected.get_attribute("data-message-id")
        assert second_id and second_id != original_id
        await emit(model, second, content="new-tail")
        await expect(field).to_have_text(before_offline)
        await asyncio.wait_for(saw_commit.wait(), 15)
        await recover_without_commit(admin, chat, model, second, field, before_offline, " offline-prefix", baseline)
        assert archive_row() == baseline, "Late selection and recovery must succeed without a new archive commit"
        await emit(model, second, done=True)
        while second_id not in digests:
            finished.clear()
            await asyncio.wait_for(finished.wait(), 10)
    finally:
        release.set()
    if await selected.locator(".session-metadata").get_attribute("open") is None:
        await selected.locator(".session-metadata summary").click()
    second_export_sha, second_revision = await check_export(admin, selected, second_id, after_offline, digests)
    assert p95 <= 500, f"P95 {p95:.1f} ms from WebUI receive to visible admin text"
    return {"markers": SAMPLES, "p95Ms": round(p95, 2), "maxMs": round(max(delays), 2),
            "latencySamplesMs": [round(value, 2) for value in delays],
            "receiveOffsetsMs": receive_offsets, "paintOffsetsMs": paint_offsets,
            "heldCommits": held, "liveRevision": before[1], "firstPublishedRevision": row[1],
            "exportRevisions": [first_revision, second_revision],
            "handoffFrames": handoff_frames, "bothWindowsVisible": True,
            "regeneratedSiblingSelectedManually": True, "offlineRecovery": True, "rev0OfflineRecovery": True,
            "revisionDuringReconnect": baseline[1], "exportSHA256": [first_export_sha, second_export_sha]}


async def main():
    async with async_playwright() as api:
        options = {"executable_path": chromium_executable(), "args": ["--disable-gpu", "--disable-extensions"]}
        # Separate Chromium windows keep RAF and document visibility meaningful in both UIs.
        async with await api.chromium.launch(**options) as first, await api.chromium.launch(**options) as second:
            size = {"width": 1440, "height": 1100}
            chat = await first.new_page(viewport=size, service_workers="block")
            admin = await second.new_page(viewport=size, service_workers="block")
            model = await api.request.new_context(base_url=os.environ["QA_MODEL_URL"])
            trace = deque(maxlen=20)
            for window in (chat, admin):
                window.on("pageerror", lambda error: trace.append(str(error)[:240]))
                window.on("response", lambda response: trace.append(
                    (urlsplit(response.url).path, response.status))
                    if "live" in urlsplit(response.url).path or response.status >= 400 else None)
            try:
                result = await exercise(chat, admin, model)
                print(json.dumps(result, ensure_ascii=False), flush=True)
            except Exception:
                print("Isolated UI after failure:", ascii((await admin.locator("body").inner_text())[:800]),
                      "archive", archive_row(), "recent responses", list(trace), flush=True)
                raise
            finally:
                await model.dispose()


if __name__ == "__main__":
    asyncio.run(main())
