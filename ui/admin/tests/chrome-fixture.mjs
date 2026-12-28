import { chromium } from 'playwright-core';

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

// The executable comes exclusively from the project's Google Chrome verifier.
// Open one fresh profile and observe errors before navigating, including on
// Windows where startup pages can be replaced during the initial navigation.
export async function checkPage(executablePath, env, { url, profile, size, reducedMotion, waitForLayout }) {
  const started = performance.now();
  const timeout = 45000;
  const layout = new URL('/tests/layout-complete', url).href;
  const [width, height] = (size || '800,600').split(',').map(Number);
  let context, timer, stage = 'starting Chrome', responseSeen = false;
  try {
    context = await chromium.launchPersistentContext(profile, {
      executablePath, env, headless: true, chromiumSandbox: true, timeout,
      viewport: { width, height }, reducedMotion: reducedMotion ? 'reduce' : 'no-preference',
      args: ['--disable-gpu', '--no-first-run', '--disable-extensions', '--disable-background-networking',
        '--no-proxy-server', '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1'],
    });
    const pages = context.pages();
    if (pages.length !== 1) throw Error('Expected exactly one startup page');
    const [page] = pages;
    const error = Promise.withResolvers();
    const beacon = Promise.withResolvers();
    const fail = message => error.reject(Error(message));
    const remaining = Math.max(1, timeout - (performance.now() - started));
    timer = setTimeout(() => fail('Chrome timed out after 45s'), remaining);
    page.on('pageerror', problem => fail(problem.stack || problem.message));
    page.on('crash', () => fail('Chrome renderer crashed'));
    page.on('requestfailed', request => {
      const reason = request.failure()?.errorText;
      if (reason !== 'net::ERR_ABORTED' && ['document', 'script', 'stylesheet'].includes(request.resourceType()))
        fail('Could not load fixture ' + request.resourceType() + ' ' + reason);
    });
    page.on('response', response => {
      const request = response.request();
      if (response.url() === layout && request.method() === 'POST') {
        if (response.status() !== 204) fail('Layout beacon returned HTTP ' + response.status());
        else {
          responseSeen = true;
          beacon.resolve();
        }
      }
      if (response.status() >= 400 && ['document', 'script', 'stylesheet'].includes(request.resourceType()))
        fail('Fixture ' + request.resourceType() + ' returned HTTP ' + response.status());
    });
    async function inspect() {
      stage = 'loading fixture';
      const response = await page.goto(url, { waitUntil: 'load', timeout: remaining });
      if (!response?.ok() || page.url() !== url) throw Error('Unexpected fixture document');
      stage = 'checking fixture';
      const result = await page.waitForFunction(() => {
        const value = document.querySelector('output#result')?.textContent;
        return value !== undefined && value !== 'pending' && { text: value.slice(0, 1500) };
      }, undefined, { timeout: remaining });
      const { text } = await result.jsonValue();
      if (text !== 'passed') throw Error(text || 'Empty result');
      if (waitForLayout) {
        stage = 'waiting for layout acknowledgement';
        await beacon.promise;
      }
    }
    await Promise.race([inspect(), error.promise]);
  } catch (problem) {
    const elapsed = Math.round(performance.now() - started);
    const details = [url.split('/').pop(), stage, 'layout=' + responseSeen, 'total=' + elapsed + 'ms'];
    throw Error(diagnostic(details.join(', ') + ' — ' + problem.message));
  } finally {
    clearTimeout(timer);
    await context?.close();
  }
}
