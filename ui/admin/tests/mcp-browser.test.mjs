import { once } from 'node:events';
import { existsSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test, { after, before } from 'node:test';
import { createServer } from 'vite';
import { testBrowser } from './browser-path.ts';
import { checkPage } from './chrome-fixture.mjs';

const browser = testBrowser();
const linux = process.platform === 'linux';
const override = process.env.VASTARMORAI_BROWSER_TMPDIR;
const roots = override ? [override] : [tmpdir(), linux && process.env.XDG_RUNTIME_DIR];
// On Linux, Chrome creates another Unix socket subdirectory below TMPDIR.
const root = roots.find(dir => dir && existsSync(dir) && (!linux || Buffer.byteLength(path.resolve(dir)) <= 44));
if (!root) throw Error('Set VASTARMORAI_BROWSER_TMPDIR to a short, writable temporary directory.');
const clean = dir => rm(dir, { recursive: true, force: true, maxRetries: 8, retryDelay: 200 });

// Reuse transformed modules, never a Chrome profile or an assertion result.
// The Svelte plugin already supplies its runtime entries to the optimizer.
let vite, cacheDir;
const launches = new Map();
before(async () => {
  cacheDir = await mkdtemp(path.resolve(root, 'vai-vite-'));
  vite = await createServer({
    root: path.resolve(import.meta.dirname, '..'),
    configLoader: 'runner',
    logLevel: 'error',
    optimizeDeps: { noDiscovery: true },
    server: { host: '127.0.0.1', watch: null, hmr: false },
    cacheDir,
    plugins: [{
      name: 'browser-layout-test',
      configureServer(server) {
        // Start Chrome at the fixture URL but withhold its HTML until the
        // inspector can observe even the first script and layout beacon.
        server.middlewares.use((req, res, next) => {
          const pending = req.method === 'GET' && launches.get(req.url);
          if (!pending) return next();
          pending.then(ready => {
            if (res.destroyed) return;
            if (ready) next();
            else res.writeHead(503).end();
          });
        });
        server.middlewares.use('/tests/layout-complete', (_req, res) => res.writeHead(204).end());
      },
    }],
  });
  // Vite's listen(0) resolves to its default port. Let the OS select a
  // loopback port for both HTTP and Vite's client connection instead.
  const listening = once(vite.httpServer, 'listening');
  vite.httpServer.listen(0, '127.0.0.1');
  await listening;
});
after(async () => {
  try { await vite?.close(); }
  finally { if (cacheDir) await clean(cacheDir); }
});

test('mounted MCP workspace reconciles polling, instance changes and read-only links',
  t => runBrowserFixture(t, 'mcp-browser.html'));
test('resources track live samples, keyboard inspection and paused reads at desktop and mobile widths',
  t => runBrowserFixture(t, 'resources-browser.html', { size: '1440,1000' }));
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
  const profile = await mkdtemp(path.resolve(root, 'vai-'));
  t.after(() => clean(profile));
  const route = '/tests/' + fixture;
  const url = 'http://127.0.0.1:' + vite.httpServer.address().port + route;
  const waitForLayout = !['mcp-browser.html', 'gateway-browser.html'].includes(fixture);
  const env = linux ? { ...process.env, TMPDIR: path.resolve(root), HOME: profile,
    XDG_CONFIG_HOME: profile, XDG_CACHE_HOME: profile } : process.env;
  const args = [
    '--headless', '--disable-gpu', '--no-first-run', '--disable-extensions', '--disable-background-networking',
    '--no-proxy-server', '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1',
    // Set both cases explicitly. Headless Chrome otherwise inherits the desktop's accessibility settings.
    reducedMotion ? '--force-prefers-reduced-motion' : '--force-prefers-no-reduced-motion',
    ...(size ? ['--window-size=' + size] : []),
  ];
  const gate = Promise.withResolvers();
  launches.set(route, gate.promise);
  try {
    await checkPage(browser, args, env, { url, profile, waitForLayout, release: gate.resolve });
  } finally {
    launches.delete(route);
    gate.resolve(false);
  }
}
