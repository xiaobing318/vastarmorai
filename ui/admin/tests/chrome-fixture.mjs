import { spawn } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

// Keep assertion text and source locations. Never forward a page dump, Chrome's
// stderr, request bodies, local paths, query strings or credentials into CI.
function diagnostic(message) {
  return String(message).slice(0, 1500)
    .replace(/http:\/\/127\.0\.0\.1:\d+\/(?:src|tests)\/([\w.-]+\.(?:svelte|ts|js|html))(?:\?[^:\s)]*)?(:\d+:\d+)/g,
      '$1$2')
    .replace(/(?:https?|wss?|file):\/\/[^\s)]+|[A-Z]:\\[^\n]+|\/(?:home|tmp|Users)\/[^\n]+/gi, '[path]')
    .replace(/(?:token|password|cookie|authorization|secret)\b.*/gi, '[redacted]')
    .replace(/[\u0000-\u001f]+/g, ' ');
}

// Chrome writes this file in its new, per-test profile. Accept only a port
// number and browser UUID. Never accept a hostname from the endpoint file.
async function endpoint(profile) {
  let text;
  try { text = await readFile(join(profile, 'DevToolsActivePort'), 'utf8'); }
  catch (e) {
    if (['ENOENT', 'EBUSY', 'EACCES'].includes(e.code)) return;
    throw e;
  }
  const parts = /^([1-9]\d{0,4})\r?\n(\/devtools\/browser\/[\da-f-]{36})$/i.exec(text.trim());
  if (parts && Number(parts[1]) <= 65535) return 'ws://127.0.0.1:' + parts[1] + parts[2];
}

// One Chrome process, one page and one outstanding CDP command per test.
export async function checkPage(browser, args, env, { url, profile, waitForLayout, release }) {
  const started = performance.now();
  const chrome = spawn(browser, [
    ...args, '--user-data-dir=' + profile, '--remote-debugging-address=127.0.0.1', '--remote-debugging-port=0', url,
  ], { env, windowsHide: true, stdio: 'ignore' });
  const closed = Promise.withResolvers();
  const layout = new URL('/tests/layout-complete', url).href;
  let error, pending, socket, sessionId, beacon, networkError;
  let id = 0, stage = 'starting Chrome', since = started, state = 'no document', complete = false, passed = false;
  function enter(name) {
    stage = name;
    since = performance.now();
  }
  function fail(reason) {
    error ??= Error(reason);
    pending?.reject(error);
  }
  const timeout = setTimeout(() => fail('Chrome timed out after 45s'), 45000);
  chrome.once('close', (code, signal) => {
    fail('Chrome exited with ' + (signal || code));
    closed.resolve(code);
  });
  chrome.on('error', e => fail('Chrome process error ' + e.code));
  function command(method, params = {}) {
    if (error) throw error;
    pending = { method, ...Promise.withResolvers() };
    socket.send(JSON.stringify({ id: ++id, method, params, sessionId }));
    return pending.promise;
  }
  function resourceFailure(type, message) {
    networkError = type + ' ' + message;
    if (['Document', 'Script', 'Stylesheet'].includes(type)) fail('Could not load a fixture resource');
  }
  function receive(message) {
    if (message.id === id && pending) {
      if (message.error) fail(pending.method + ' ' + message.error.message);
      else pending.resolve(message.result);
      pending = undefined;
    } else if (message.sessionId === sessionId) {
      const { method, params } = message;
      if (method === 'Runtime.exceptionThrown') {
        const detail = params.exceptionDetails;
        fail(detail.exception?.description || detail.text);
      } else if (method === 'Inspector.targetCrashed') {
        fail('Chrome renderer crashed');
      } else if (method === 'Network.requestWillBeSent' && params.request.url === layout &&
                 params.request.method === 'POST') {
        beacon = params.requestId;
      } else if (method === 'Network.responseReceived') {
        const { status } = params.response;
        if (params.requestId === beacon) {
          if (status !== 204) fail('Layout beacon returned HTTP ' + status);
          else complete = true;
        }
        if (status >= 400 && !params.response.url.endsWith('/favicon.ico')) resourceFailure(params.type, 'HTTP ' + status);
      } else if (method === 'Network.loadingFailed') {
        if (params.requestId === beacon) fail('Layout beacon failed');
        if (!params.canceled) resourceFailure(params.type, params.errorText);
      }
    }
  }
  try {
    let address;
    while (!error && !address) {
      address = await endpoint(profile);
      if (!address) await delay(40);
    }
    if (error) throw error;
    enter('connecting DevTools');
    socket = new WebSocket(address);
    pending = Promise.withResolvers();
    socket.addEventListener('open', pending.resolve, { once: true });
    socket.addEventListener('error', () => fail('DevTools connection failed'));
    socket.addEventListener('close', () => fail('DevTools disconnected'));
    socket.addEventListener('message', event => {
      try { receive(JSON.parse(event.data)); }
      catch { fail('Invalid DevTools message'); }
    });
    await pending.promise;
    enter('attaching to startup page');
    let targetId;
    while (!targetId) {
      const { targetInfos } = await command('Target.getTargets');
      const pages = targetInfos.filter(t => t.type === 'page');
      if (pages.length > 1) throw Error('Unexpected extra Chrome page');
      targetId = pages[0]?.targetId;
      if (!targetId) await delay(40);
    }
    ({ sessionId } = await command('Target.attachToTarget', { targetId, flatten: true }));
    await command('Runtime.enable');
    await command('Network.enable');
    await command('Page.enable');
    enter('loading fixture');
    release(true);
    // Check the committed frame directly. A one-shot DOMContentLoaded event
    // can be missed when Chrome changes renderer during the initial load.
    for (;;) {
      const { frameTree } = await command('Page.getFrameTree');
      if (frameTree.frame.unreachableUrl) throw Error('Chrome could not load the fixture');
      if (frameTree.frame.url === url) break;
      await delay(40);
    }
    enter('checking fixture');
    state = 'waiting for result';
    // Page load can finish before asynchronous assertions and ResizeObserver.
    // Read only the result element, with real time and normal animation frames.
    const expression = 'location.href === ' + JSON.stringify(url) + ' && ({ready: document.readyState,' +
      ' result: document.querySelector("output#result")?.textContent.slice(0, 1500)})';
    for (;;) {
      const reply = await command('Runtime.evaluate', { expression, returnByValue: true });
      if (reply.exceptionDetails) throw Error(reply.exceptionDetails.text);
      const { ready, result } = reply.result.value || {};
      if (result !== undefined && result !== 'pending' && result !== 'passed') throw Error(result || 'Empty result');
      state = (ready || 'navigating') + '/' + (result ?? 'no result');
      if (ready === 'complete' && result === 'passed' && (!waitForLayout || complete)) break;
      await delay(80);
    }
    if (error) throw error;
    passed = true;
  } catch (problem) {
    const now = performance.now();
    const status = [url.split('/').pop(), stage, pending?.method, state, 'layout=' + complete, networkError,
      'stage=' + Math.round(now - since) + 'ms', 'total=' + Math.round(now - started) + 'ms'].filter(Boolean);
    throw Error(diagnostic(status.join(', ') + ' — ' + problem.message));
  } finally {
    clearTimeout(timeout);
    release(false);
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ id: ++id, method: 'Browser.close' }));
    const kill = setTimeout(() => chrome.kill('SIGKILL'), 5000);
    const code = await closed.promise;
    clearTimeout(kill);
    socket?.close();
    if (passed && code !== 0) throw Error('Chrome did not close cleanly');
  }
}
