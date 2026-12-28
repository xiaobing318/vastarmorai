import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { promisify } from 'node:util';
import { createServer } from 'vite';

const browser = process.env.CHROME_BIN || [
  path.join(process.env.ProgramFiles || '', 'Google/Chrome/Application/chrome.exe'),
  path.join(process.env['ProgramFiles(x86)'] || '', 'Microsoft/Edge/Application/msedge.exe'),
  '/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
].find(existsSync);

if (!browser) throw Error('Chromium is required. Set CHROME_BIN or use --SkipBrowser for local builds.');
test('mounted MCP workspace reconciles polling, instance changes and read-only links',
  t => runBrowserFixture(t, 'mcp-browser.html'));
test('first setup, renewal and gateway edits preserve authentication and saved values',
  t => runBrowserFixture(t, 'gateway-browser.html', { size: '390,844' }));
test('materials browsing, synchronization, migration and rollback remain safe on a narrow viewport',
  t => runBrowserFixture(t, 'materials-browser.html', { size: '390,844' }));
test('manual materials preview, import, progress and evidence review use the active edition',
  t => runBrowserFixture(t, 'knowledge-browser.html', { size: '390,844' }));
test('session branch graph selects true message paths and preserves ledger navigation',
  t => runBrowserFixture(t, 'sessions-browser.html', { size: '1440,1000' }));
test('session ledger uses cards and respects reduced motion on a narrow viewport',
  t => runBrowserFixture(t, 'sessions-browser.html?compact', { size: '390,844', reducedMotion: true }));
test('long session paths load only the bodies near the reader viewport',
  t => runBrowserFixture(t, 'session-path-browser.html', { size: '1440,1000' }));
test('the session graph can keyboard-navigate and draw virtualized distant nodes',
  t => runBrowserFixture(t, 'session-tree-browser.html', { size: '1024,768' }));
test('live changes preserve the selected branch, reading anchor and disclosures',
  t => runBrowserFixture(t, 'session-live-reader.html', { size: '1440,1000' }));
test('session titles scroll while full titles load and track text metric changes',
  t => runBrowserFixture(t, 'session-title-browser.html'));
test('log files follow appends and keep paused, offline and rotated views consistent',
  t => runBrowserFixture(t, 'logs-browser.html', { size: '1440,1000' }));
test('the logs workspace fits a 390px viewport and supports keyboard and language changes',
  t => runBrowserFixture(t, 'logs-browser.html?compact', { size: '800,950' }));
test('reading the start of a 70,000-byte log line preserves its visible character',
  t => runBrowserFixture(t, 'logs-browser.html?wide', { size: '1440,1000' }));

async function runBrowserFixture(t, fixture, { size, reducedMotion = false } = {}) {
  // On Linux Chromium creates a Unix socket under TMPDIR. The build directory can exceed its path limit.
  const linux = process.platform === 'linux';
  const waitForLayout = fixture.startsWith('session') || fixture.startsWith('logs-') || fixture === 'materials-browser.html';
  const override = process.env.VASTARMORAI_BROWSER_TMPDIR;
  const roots = override ? [override] : [tmpdir(), linux && process.env.XDG_RUNTIME_DIR];
  // Allow for the random suffix, Chromium's nested socket directory and the NUL terminator.
  const root = roots.find(dir => dir && existsSync(dir) &&
    (!linux || Buffer.byteLength(path.resolve(dir, 'vai-XXXXXX')) <= 44));
  if (!root) throw Error('Set VASTARMORAI_BROWSER_TMPDIR to a short, writable temporary directory.');
  const profile = await mkdtemp(path.resolve(root, 'vai-'));
  t.after(() => rm(profile, { recursive: true, force: true, maxRetries: 8, retryDelay: 200 }));
  // Chromium's virtual clock skips some ResizeObserver deliveries. For layout tests
  // keep the load event open until the page has checked the painted frames.
  const done = Promise.withResolvers();
  const vite = await createServer({
    root: path.resolve(import.meta.dirname, '..'),
    configLoader: 'runner',
    logLevel: 'error',
    plugins: waitForLayout ? [{
      name: 'browser-layout-test',
      configureServer(server) {
        server.middlewares.use('/tests/layout-complete', async (req, res) => {
          if (req.method === 'POST') done.resolve();
          await done.promise;
          res.writeHead(204).end();
        });
      },
    }] : [],
    server: { host: '127.0.0.1', port: 0, hmr: false },
    cacheDir: path.join(profile, 'vite-cache'),
  });
  try {
    await vite.listen();
    const url = 'http://127.0.0.1:' + vite.httpServer.address().port + '/tests/' + fixture;
    const { stdout } = await promisify(execFile)(browser, [
      '--headless', '--disable-gpu', '--no-first-run', '--disable-extensions',
      // Set both cases explicitly. Headless Chromium otherwise inherits the desktop's accessibility settings.
      reducedMotion ? '--force-prefers-reduced-motion' : '--force-prefers-no-reduced-motion',
      ...(size ? ['--window-size=' + size] : []),
      '--user-data-dir=' + profile, '--dump-dom', ...(waitForLayout ? [] : ['--virtual-time-budget=5000']), url,
    ], {
      env: linux ? { ...process.env, TMPDIR: profile } : process.env,
      windowsHide: true, timeout: 45000, maxBuffer: 4 * 1024 * 1024,
    });
    const result = stdout.match(/<output id="result">([^<]*)<\/output>/)?.[1];
    assert.equal(result, 'passed', result || 'Test page did not run.');
  } finally {
    done.resolve();
    await vite.close();
  }
}
