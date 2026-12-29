import { mount } from 'svelte';
import App from '../src/App.svelte';
import '../src/app.css';

const api = '/vastarmorai/admin/api';
const longId = 'vastarmorai-mcp-websearch-' + 'long-instance-id-'.repeat(2) + 'b';
const compact = innerWidth === 390;
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const expect = (condition, message) => { if (!condition) throw Error(message); };
async function until(check, message, timeout = 8000) {
  const deadline = performance.now() + timeout;
  while (performance.now() < deadline) {
    if (check()) return;
    await sleep(20);
  }
  throw Error(message);
}

// Model the server's opaque cursors and per-file identity. Each response is
// at most one page, including when a retry starts from a previously read EOF.
const files = new Map();
function addFile(source, generation, identity, lines) {
  const file = { source, generation, identity, lines,
    name: source + '.log' + (generation ? '.' + generation : '') };
  files.set(source + '/' + generation, file);
  return file;
}
const sources = ['launcher', 'supervisor', 'gateway', 'llama', longId];
addFile('supervisor', 0, 's0', ['SUPERVISOR ready\n']);
const gateway = addFile('gateway', 0, 'g0', Array.from({ length: 225 }, (_, i) => 'gateway event ' + i + '\n'));
gateway.lines.push('  <strong id="injected">原始日志</strong>\n');
addFile('gateway', 1, 'g1', Array.from({ length: 410 }, (_, i) => 'archive line ' + i + '\n'));
addFile('gateway', 2, 'g2', Array.from({ length: 3000 }, (_, i) => 'long archive ' + i + '\n'));
// 4,464 UTF-8 bytes before the 64 KiB tail of one unterminated 70,000-byte line.
const widePrefix = '界\t🚀'.repeat(558);
const wideTail = 'b'.repeat(800) + '锚' + 'z'.repeat(65536 - 803);
addFile('gateway', 3, 'g3', [widePrefix, wideTail]).pageSize = 1;
const headOfFullWindow = 'old record\n'.repeat(199) + widePrefix;
const trailingPages = Array.from({ length: 10 }, (_, i) =>
  (i === 0 ? '\n' : '') + ('later page ' + i + '\n').repeat(i === 0 ? 199 : 200));
const filledFile = addFile('gateway', 4, 'g4', [headOfFullWindow, wideTail, ...trailingPages]);
filledFile.pageSize = 1;
addFile('llama', 0, 'l0', ['model ready\n']);
const mixedEndings = '独立 MCP 日志\rstdout\r\nstderr';
addFile(longId, 0, 'm0', [mixedEndings]);
const cursor = (file, offset) => file.identity + ':' + offset;
function page(file, params) {
  const limit = file.pageSize ?? 200;
  let end = file.lines.length, start = Math.max(0, end - limit);
  for (const dir of ['before', 'after']) {
    if (!params.has(dir)) continue;
    const token = params.get(dir);
    expect(token.startsWith(file.identity + ':'), 'Cursor belongs to the wrong file');
    const offset = Number(token.slice(file.identity.length + 1));
    expect(Number.isSafeInteger(offset) && offset >= 0 && offset <= file.lines.length, 'Unexpected cursor');
    if (dir === 'before') {
      end = offset;
      start = Math.max(0, end - limit);
    } else {
      start = offset;
      end = Math.min(start + limit, file.lines.length);
    }
  }
  return { identity: file.identity, text: file.lines.slice(start, end).join(''),
    before: cursor(file, start), after: cursor(file, end), hasEarlier: start > 0, hasLater: end < file.lines.length };
}

let expired = false, offline = false, heldSupervisor, startedOffline = false;
let badCatalog = false, badRead = false;
const reads = [];
const json = (body, status = 200) => new Response(JSON.stringify(body), {
  status, headers: { 'content-type': 'application/json' },
});
const truncatedJson = () => new Response('{"incomplete":', { headers: { 'content-type': 'application/json' } });
const nativeFetch = window.fetch.bind(window);
window.fetch = async (input, options = {}) => {
  const url = new URL(input instanceof Request ? input.url : input, location.href === 'about:srcdoc' ? document.baseURI : location.href);
  if (!url.pathname.startsWith(api + '/')) return nativeFetch(input, options);
  const endpoint = url.pathname.slice(api.length);
  if (endpoint === '/session') return json({ authenticated: true, csrfToken: 'fixture' });
  if (endpoint === '/services') return json({ services: [], revision: 'initial', autoEngineCatalog: [],
    defaultAutoEngineOrder: [], configuredKeys: {} });
  if (expired) return json({ error: 'login_required' }, 401);
  if (endpoint === '/logs') {
    if (badCatalog) {
      badCatalog = false;
      return truncatedJson();
    }
    return json({ runId: 'current-run', sources: sources.map(id => ({
      id, files: Array.from(files.values()).filter(file => file.source === id).map(({ generation, name, identity }) =>
        ({ generation, name, identity })),
    })) });
  }
  const match = endpoint.match(/^\/logs\/([^/]+)\/files\/(\d+)$/);
  if (!match) return json({ error: 'unexpected_fixture_endpoint' }, 404);
  const [, source, generation] = match;
  const file = files.get(source + '/' + generation);
  reads.push({ source, params: url.searchParams });
  if (badRead) {
    badRead = false;
    return truncatedJson();
  }
  if (!file) return json({ error: 'log_file_missing' }, 404);
  if (offline && source === 'gateway') {
    startedOffline = true;
    throw new TypeError('offline');
  }
  if (url.searchParams.get('identity') !== file.identity) return json({ error: 'log_file_changed' }, 409);
  if (source === 'supervisor' && url.searchParams.has('after') && heldSupervisor) {
    const hold = heldSupervisor;
    hold.started = true;
    // Deliberately deliver the old response even if switching files aborted fetch.
    await hold.release.promise;
    return json({ ...page(file, url.searchParams), text: 'LATE SUPERVISOR CONTENT\n' });
  }
  return json(page(file, url.searchParams));
};

const main = () => document.querySelector('main');
const text = () => main()?.querySelector('.log-text')?.textContent ?? '';
const sourceButton = label => [...main().querySelectorAll('button.log-source')].find(button =>
  button.getAttribute('aria-label') === label || button.textContent.trim() === label);
const fileButton = name => main().querySelector('button.log-file[aria-label="' + name + '"]');
const action = label => [...main().querySelectorAll('button')].find(button => button.textContent.trim() === label);
const headerButton = label => [...document.querySelectorAll('header button')].find(button => button.textContent.trim() === label);
function toggleSource(label) {
  const button = sourceButton(label);
  expect(button, 'Missing source ' + label);
  if (button.getAttribute('aria-expanded') !== 'true') button.click();
}
async function openFile(label, name, marker) {
  toggleSource(label);
  await until(() => fileButton(name), 'Could not expand ' + name);
  fileButton(name).click();
  await until(() => text().includes(marker), 'Did not load ' + name);
}

// Identify a fully visible source line using the pre's real line height and
// padding. Checking pixel placement also catches half-line jumps.
function visibleLine(viewport) {
  const pre = viewport.querySelector('.log-text');
  const style = getComputedStyle(pre);
  const top = pre.getBoundingClientRect().top + parseFloat(style.paddingTop);
  const step = parseFloat(style.lineHeight);
  const index = Math.max(0, Math.ceil((viewport.getBoundingClientRect().top - top) / step));
  return { text: pre.textContent.split('\n')[index], top: top + index * step };
}

async function checkPagedAnchors() {
  await openFile('Gateway', 'gateway.log.2', 'long archive 2999');
  const viewport = document.querySelector('.log-viewport');
  for (let start = 2600; start >= 1000; start -= 200) {
    action('Load earlier').click();
    await until(() => text().startsWith('long archive ' + start + '\n'), 'Cannot fill the backup reading window');
  }
  expect(text().trimEnd().split('\n').length === 2000, 'Backup fixture did not fill the 2,000-line window');
  const preserve = async (control, offset, expectedStart) => {
    viewport.scrollTop = offset;
    const before = visibleLine(viewport);
    action(control).click();
    await until(() => text().startsWith('long archive ' + expectedStart + '\n'), 'Did not page a full window ' + control);
    const after = visibleLine(viewport);
    expect(after.text === before.text && Math.abs(after.top - before.top) <= 1,
      control + ' moved the visible line when trimming the opposite edge: ' + before.text + ' / ' + after.text);
  };
  await preserve('Load earlier', 185, 800);
  await preserve('Load newer', viewport.scrollHeight - 2 * viewport.clientHeight, 1000);
}

function glyphRect(pre, token) {
  const walker = document.createTreeWalker(pre, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode, offset = node.textContent.indexOf(token);
    if (offset === -1) continue;
    const range = document.createRange();
    range.setStart(node, offset);
    range.setEnd(node, offset + token.length);
    return range.getBoundingClientRect();
  }
  throw Error('Missing text ' + token);
}

async function checkLongLineAnchor() {
  await openFile('Gateway', 'gateway.log.3', '锚');
  const viewport = main().querySelector('.log-viewport');
  expect(text() === wideTail, 'Initial 64 KiB tail of the long line was not displayed');
  const marker = () => glyphRect(viewport.querySelector('.log-text'), '锚');
  const reader = viewport.getBoundingClientRect();
  async function preserve(control, changed) {
    // Keep this glyph in the top visible line and horizontally in the middle.
    viewport.scrollTop += marker().top - reader.top - 3;
    viewport.scrollLeft += marker().left - reader.left - viewport.clientWidth / 2;
    const before = marker();
    expect(viewport.scrollLeft > 0 && before.left > reader.left && before.right < reader.right &&
      before.top >= reader.top && before.bottom < reader.bottom, 'The probe must be a visible horizontally scrolled glyph');
    action(control).click();
    await until(changed, control + ' did not update the expected file range');
    const after = marker();
    expect(Math.abs(before.left - after.left) <= 1 && Math.abs(before.top - after.top) <= 1,
      control + ' moved the visible glyph from (' + before.left + ', ' + before.top + ') to (' + after.left + ', ' + after.top + ')');
  }
  await preserve('Load earlier', () => text() === widePrefix + wideTail);

  // Page backwards until adding the first chunk evicts the last one. Reading
  // forwards now evicts the prefix of the long line beneath the visible glyph.
  await openFile('Gateway', 'gateway.log.4', 'later page 9');
  for (let i = 1; i < filledFile.lines.length; i++) {
    const previous = text();
    action('Load earlier').click();
    await until(() => text() !== previous, 'Could not reach the first page in the full-window fixture');
  }
  expect(text().startsWith(headOfFullWindow) && !text().includes('later page 9'), 'The opposite edge was not evicted');
  await preserve('Load newer', () => text().startsWith(wideTail) && text().includes('later page 9'));
}

async function readWorkspace() {
  localStorage.setItem('vastarmorai.admin.language', 'zh');
  mount(App, { target: document.querySelector('#app') });
  await until(() => document.querySelector('nav [data-page=logs]'), 'Missing management tabs');
  const logs = document.querySelector('nav [data-page=logs]');
  const gatewayTab = document.querySelector('nav [data-page=gateway]');
  expect(logs.textContent.trim() === '日志', 'Logs tab must start in Chinese');
  gatewayTab.focus();
  gatewayTab.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
  await until(() => text().includes('SUPERVISOR ready'), 'Keyboard navigation did not open the default file');
  expect(document.activeElement === logs && logs.getAttribute('aria-selected') === 'true', 'Logs tab did not receive focus');
  toggleSource('启动器');
  await until(() => main().textContent.includes('尚无日志'), 'No empty state for a foreground launcher');
  headerButton('EN').click();
  await until(() => logs.textContent.trim() === 'Logs', 'Logs tab did not change language');
  expect(text().includes('SUPERVISOR ready'), 'Changing language cleared raw output');
  if (new URLSearchParams(parent.location.search).has('wide')) {
    await checkLongLineAnchor();
    return;
  }
  if (compact) {
    const source = sourceButton(longId);
    expect(source && source.tabIndex >= 0, 'The full instance ID was unavailable to the keyboard');
    source.focus();
    expect(document.activeElement === source, 'Cannot focus the long MCP source');
    await openFile(longId, longId + '.log', '独立 MCP 日志');
    expect(fileButton(longId + '.log').getAttribute('aria-current') === 'page', 'No accessible selected file');
    const pre = main().querySelector('.log-text');
    expect(text() === mixedEndings && main().querySelector('.log-numbers').textContent === '1\n2\n3',
      'Original CR and CRLF or their line numbers were lost');
    const lineHeight = parseFloat(getComputedStyle(pre).lineHeight);
    const lineTops = ['独立', 'stdout', 'stderr'].map(token => glyphRect(pre, token).top);
    expect(lineTops.slice(1).every((top, i) => Math.abs(top - lineTops[i] - lineHeight) <= 1),
      'Raw text and gutter disagree on the visible CR or CRLF lines');
    const rail = source.getBoundingClientRect();
    const reader = document.querySelector('.log-viewport').getBoundingClientRect();
    expect(rail.right <= reader.left + 2 && reader.width >= 120, 'Narrow reading columns overlap or have no text space');
    expect(document.documentElement.scrollWidth <= innerWidth + 1, '390px layout overflows the page');
    headerButton('中文').click();
    await until(() => logs.textContent.trim() === '日志', 'Could not switch back to Chinese');
    expect(text().includes('独立 MCP 日志'), 'Changing language lost the long instance selection');
    Object.defineProperty(document, 'hidden', { configurable: true, value: true });
    Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'hidden' });
    document.dispatchEvent(new Event('visibilitychange'));
    const beforeHidden = reads.length;
    await sleep(1300);
    expect(reads.length === beforeHidden, 'Hidden logs page kept reading the file');
    delete document.hidden;
    delete document.visibilityState;
    document.dispatchEvent(new Event('visibilitychange'));
    await until(() => reads.length > beforeHidden, 'Returning to the visible page did not restart updates');
    document.querySelector('nav [data-page=services]').click();
    await until(() => !document.querySelector('.log-viewport'), 'Leaving the logs tab did not unmount the reader');
    const beforeLeave = reads.length;
    await sleep(1300);
    expect(reads.length === beforeLeave, 'The log reader continued to poll after leaving its tab');
    return;
  }

  heldSupervisor = { started: false, release: Promise.withResolvers() };
  await until(() => heldSupervisor.started, 'No live poll to exercise a stale file response');
  await openFile('Gateway', 'gateway.log', '原始日志');
  heldSupervisor.release.resolve();
  heldSupervisor = null;
  await sleep(100);
  expect(!text().includes('LATE SUPERVISOR CONTENT'), 'A stale response overwrote the selected file');
  expect(!document.getElementById('injected') && text().includes('  <strong id="injected">'), 'Raw text or indentation changed');
  expect(!text().includes('gateway event 0\n') && text().includes('gateway event 224\n'), 'Initial page did not open at the tail');
  const gutter = main().querySelector('.log-numbers');
  expect(gutter.getAttribute('aria-hidden') === 'true' && gutter.textContent.trim().split('\n').at(-1) === '200' &&
    gutter.textContent.startsWith('1\n'), 'Line numbers must describe the visible page separately from raw text');

  gateway.lines.push('real-time append\n');
  await until(() => text().includes('real-time append'), 'A new record did not reach the active file');
  action('Pause').click();
  const paused = text();
  gateway.lines.push('held while paused\n');
  await sleep(1250);
  expect(text() === paused, 'A paused reader changed');
  expect(main().querySelector('.log-end').textContent.includes('End of last read'), 'Paused footer claimed to show live EOF');
  const viewport = document.querySelector('.log-viewport');
  const anchor = visibleLine(viewport);
  action('Load newer').click();
  await until(() => text().includes('held while paused'), 'A paused reader at its previous EOF could not page forward');
  const nextAnchor = visibleLine(viewport);
  expect(action('Back to latest') && nextAnchor.text === anchor.text && Math.abs(nextAnchor.top - anchor.top) <= 1,
    'Manual forward reading lost the visible line or resumed automatic following');
  gateway.lines.push('resume following\n');
  action('Back to latest').click();
  await until(() => text().includes('resume following'), 'Resume skipped a paused record');
  expect(viewport.scrollHeight > viewport.clientHeight, 'The fixture does not exercise scrolling');
  const bottom = viewport.scrollTop;
  viewport.scrollTop -= 1;
  viewport.dispatchEvent(new Event('scroll'));
  expect(bottom - viewport.scrollTop === 1, 'The reader did not move exactly one pixel from the live bottom');
  await until(() => action('Back to latest'), 'One upward pixel from live EOF did not pause following');
  const readingAt = viewport.scrollTop;
  const scrolled = text();
  gateway.lines.push('held while reading\n');
  await sleep(1250);
  expect(viewport.scrollTop === readingAt && text() === scrolled, 'Live output moved the reader away from earlier text');
  action('Back to latest').click();
  await until(() => text().includes('held while reading'), 'Cannot return to the newest records after scrolling');

  const resumeCursor = cursor(gateway, gateway.lines.length);
  offline = true;
  await until(() => startedOffline, 'No request while testing a disconnection');
  expect(text().includes('held while reading'), 'A network outage discarded the last good text');
  const interruptedReads = reads.length;
  gateway.lines.push('retained across disconnect\n');
  offline = false;
  await until(() => text().includes('retained across disconnect'), 'Reader did not reconnect');
  expect(reads.slice(interruptedReads).some(read => read.params.get('after') === resumeCursor),
    'Reconnect did not use the saved cursor');

  await checkPagedAnchors();
  await openFile('Gateway', 'gateway.log.1', 'archive line 409');
  action('Load earlier').click();
  await until(() => text().includes('archive line 10\n'), 'Backup could not read an earlier page');
  expect(!text().includes('gateway event'), 'Current file and backup output were mixed');
  addFile('gateway', 1, 'replacement', ['replacement content\n']);
  action('Load earlier').click();
  await until(() => main().querySelector('.log-notice')?.textContent.match(/chang|rotat|replac|refresh/i),
    'The replaced backup did not produce a notice');
  expect(!text().includes('replacement content'), 'A reused backup slot silently changed file');
  badRead = true;
  action('Reload file').click();
  await until(() => main().textContent.includes('Cannot read the file'), 'Backup reload did not exercise a transient failure');
  expect(text().includes('archive line 409') && !main().textContent.includes('Loaded the updated backup.'),
    'A failed backup reload discarded original text or announced success');
  await until(() => text().includes('replacement content') && main().textContent.includes('Loaded the updated backup.'),
    'Retry did not show the new backup and confirm loading it');
  await openFile('Gateway', 'gateway.log', 'retained across disconnect');
  action('Pause').click();
  const oldTail = text();
  const rotated = addFile('gateway', 0, 'new-current', ['fresh current file\n']);
  // Wait for the independent directory refresh to detect rotation without a file poll.
  await until(() => main().querySelector('.log-notice')?.textContent.includes('gap'),
    'A paused selection did not report that its original was rotated away');
  expect(text() === oldTail, 'Detecting a new current file changed paused text');
  action('Back to latest').click();
  await until(() => text() === rotated.lines.join(''), 'Resume did not switch to the new file');
  expect(main().querySelector('.log-notice')?.textContent.includes('gap'), 'Resuming silently discarded a gap');
  rotated.lines.push('after the gap\n');
  await until(() => text().includes('after the gap'), 'The new file was not followed after rotation');
  const previous = text();
  const lastCursor = cursor(rotated, rotated.lines.length);
  badCatalog = true;
  badRead = true;
  // A foreground transition requests the catalogue and selected file together.
  document.dispatchEvent(new Event('visibilitychange'));
  await until(() => main().textContent.includes('Cannot read the log directory') &&
    main().textContent.includes('Cannot read the file'), 'Incomplete 200 JSON was accepted as a response');
  expect(text() === previous && sourceButton('Gateway'), 'A malformed reply discarded the last valid file or catalogue');
  const readsBeforeRetry = reads.length;
  rotated.lines.push('after a truncated response\n');
  await until(() => text().includes('after a truncated response'), 'Reading failed to retry the interrupted response');
  expect(reads.slice(readsBeforeRetry).some(read => read.params.get('after') === lastCursor),
    'Reading did not retry from the last valid cursor');
  await until(() => !main().textContent.includes('Cannot read the log directory') && sourceButton('Gateway'),
    'A malformed catalogue did not recover on the next retry', 15000);
  expired = true;
  await until(() => document.querySelector('.login-wrap'), 'An expired session did not return to sign-in');
  expect(!main().textContent.includes('after the gap'), 'Logging out retained visible original text');
}

try {
  await readWorkspace();
  parent.document.querySelector('#result').textContent = 'passed';
} catch (error) {
  parent.document.querySelector('#result').textContent = String(error);
} finally {
  navigator.sendBeacon('/tests/layout-complete');
}
