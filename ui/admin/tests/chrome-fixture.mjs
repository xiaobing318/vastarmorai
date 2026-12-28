import { spawn } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';

// Keep assertion text and source locations. Never forward a page dump, Chrome's
// stderr, request bodies, local paths, query strings or credentials into CI.
function diagnostic(message) {
  return String(message).slice(0, 1500)
    .replace(/http:\/\/127\.0\.0\.1:\d+\/(?:src|tests)\/([\w.-]+\.(?:svelte|ts|js|html))(?:\?[^:\s)]*)?(:\d+:\d+)/g,
      '$1$2')
    .replace(/(?:https?|file):\/\/[^\s)]+|[A-Z]:\\[^\n]+|\/(?:home|tmp|Users)\/[^\n]+/gi, '[path]')
    .replace(/(?:token|password|cookie|authorization|secret)\b.*/gi, '[redacted]')
    .replace(/[\u0000-\u001f]+/g, ' ');
}

// One page per process, one command outstanding. Chrome's DevTools pipe uses
// NUL-delimited JSON on child fds 3 and 4, with no debugging port or bridge.
export async function checkPage(browser, args, env, url, waitForLayout) {
  const chrome = spawn(browser, [...args, '--remote-debugging-pipe', '--no-startup-window'], {
    env, windowsHide: true, stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'],
  });
  const [, , , input, output] = chrome.stdio;
  const closed = Promise.withResolvers();
  const layout = new URL('/tests/layout-complete', url).href;
  let error, pending, sessionId, beacon, networkError;
  let id = 0, buffer = '', stage = 'starting', state = 'no document', complete = false, passed = false;
  let documentReady = false, navigating = false;
  function fail(reason) {
    error ??= Error(reason);
    pending?.reject(error);
  }
  const timeout = setTimeout(() => fail('Chrome timed out after 45s'), 45000);
  chrome.once('close', (code, signal) => {
    fail('Chrome exited with ' + (signal || code));
    closed.resolve(code);
  });
  for (const stream of [chrome, input, output]) {
    stream.on('error', e => fail('Chrome pipe error ' + e.code));
  }
  function command(method, params = {}) {
    if (error) throw error;
    stage = method;
    pending = Promise.withResolvers();
    input.write(JSON.stringify({ id: ++id, method, params, sessionId }) + '\0');
    return pending.promise;
  }
  function resourceFailure(type, message) {
    networkError = type + ' ' + message;
    if (['Document', 'Script', 'Stylesheet'].includes(type)) fail('Could not load a fixture resource');
  }
  function receive(message) {
    if (message.id === id && pending) {
      if (message.error) fail(message.error.message);
      else pending.resolve(message.result);
      pending = undefined;
    } else if (message.sessionId === sessionId) {
      const { method, params } = message;
      if (method === 'Page.domContentEventFired' && navigating) {
        documentReady = true;
      } else if (method === 'Runtime.exceptionThrown') {
        const detail = params.exceptionDetails;
        fail(detail.exception?.description || detail.text);
      } else if (method === 'Inspector.targetCrashed') {
        fail('Chrome renderer crashed');
      } else if (method === 'Network.requestWillBeSent' && params.request.url === layout &&
                 params.request.method === 'POST') {
        beacon = params.requestId;
      } else if (method === 'Network.responseReceived') {
        const { status } = params.response;
        if (params.requestId === beacon && status === 204) complete = true;
        if (status >= 400 && !params.response.url.endsWith('/favicon.ico')) resourceFailure(params.type, 'HTTP ' + status);
      } else if (method === 'Network.loadingFailed' && !params.canceled) {
        resourceFailure(params.type, params.errorText);
      }
    }
  }
  output.setEncoding('utf8').on('data', chunk => {
    const packets = (buffer + chunk).split('\0');
    buffer = packets.pop();
    try { for (const packet of packets) receive(JSON.parse(packet)); }
    catch { fail('Invalid Chrome pipe message'); }
  });
  try {
    // An empty target can still be committing its initial document when the
    // inspector attaches on Windows. Start the fixture from a committed page.
    const { targetId } = await command('Target.createTarget', {
      url: 'data:text/html,<title>fixture-launcher</title>',
    });
    ({ sessionId } = await command('Target.attachToTarget', { targetId, flatten: true }));
    await command('Runtime.enable');
    await command('Network.enable');
    await command('Page.enable');
    state = 'waiting for launcher';
    for (;;) {
      const initial = await command('Runtime.evaluate', {
        expression: 'document.readyState === "complete" && document.title === "fixture-launcher"',
        returnByValue: true,
      });
      if (initial.result.value) break;
      await delay(40);
    }
    navigating = true;
    state = 'waiting for fixture';
    const navigation = await command('Runtime.evaluate', {
      expression: 'location.replace(' + JSON.stringify(url) + ')',
    });
    if (navigation.exceptionDetails) throw Error(navigation.exceptionDetails.text);
    while (!documentReady && !error) await delay(40);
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
    const status = [url.split('/').pop(), stage, state, 'layout=' + complete, networkError].filter(Boolean);
    throw Error(diagnostic(status.join(', ') + ' — ' + problem.message));
  } finally {
    clearTimeout(timeout);
    if (input.writable) input.end(JSON.stringify({ id: ++id, method: 'Browser.close' }) + '\0');
    const kill = setTimeout(() => chrome.kill('SIGKILL'), 5000);
    const code = await closed.promise;
    clearTimeout(kill);
    if (passed && code !== 0) throw Error('Chrome did not close cleanly');
  }
}
