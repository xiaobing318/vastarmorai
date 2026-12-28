import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, win32 } from 'node:path';
import test, { type TestContext } from 'node:test';
import { findBrowser } from './browser-path.ts';

const linux = { platform: 'linux', arch: 'x64', home: '/home/测试', env: {} } as const;
const cache = linux.home + '/.cache/ms-playwright';
const available = (...files: string[]) => (candidate: string) => files.includes(candidate);
const noScan = () => assert.fail('Unexpected cache scan');

function temporaryDirectory(t: TestContext) {
  const dir = mkdtempSync(join(tmpdir(), '浏览器 测试-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

test('CHROME_BIN requires an absolute executable file and preserves spaces and Unicode', t => {
  const dir = temporaryDirectory(t);
  const path = join(dir, 'chrome.exe');
  const locate = (CHROME_BIN: string) => findBrowser({ env: { CHROME_BIN }, readDirectories: noScan });
  assert.throws(() => locate(dir), /CHROME_BIN/);
  assert.throws(() => locate(path), /CHROME_BIN/);
  // Temporary storage may be mounted noexec. Only the running Node binary needs to be executable.
  assert.deepEqual(locate(process.execPath), { path: process.execPath, source: 'CHROME_BIN' });
  assert.deepEqual(findBrowser({ env: { CHROME_BIN: path }, isExecutable: available(path), readDirectories: noScan }),
    { path, source: 'CHROME_BIN' });
  if (process.platform !== 'win32') {
    writeFileSync(path, '', { mode: 0o644 });
    assert.throws(() => locate(path), /CHROME_BIN/);
  }
});

test('Windows overrides must identify a program on a drive or UNC share', () => {
  const locate = (CHROME_BIN: string) => findBrowser({ platform: 'win32', env: { CHROME_BIN },
    isExecutable: () => true, readDirectories: noScan });
  for (const file of ['C:chrome.exe', '\\tools\\chrome.exe', '/chrome.exe', 'C:\\tools\\file.txt', 'D:\\helper.bat']) {
    assert.throws(() => locate(file), /CHROME_BIN/);
  }
  for (const path of ['C:\\Chrome 测试\\chrome.EXE', '\\\\server\\share\\chrome.exe']) {
    assert.deepEqual(locate(path), { path, source: 'CHROME_BIN' });
  }
});

test('explicit choices precede system browsers and never silently fall back', () => {
  const options = { ...linux, isExecutable: () => true, readDirectories: noScan };
  assert.throws(() => findBrowser({ ...options, env: { CHROME_BIN: './chrome' } }), /CHROME_BIN/);
  const path = '/custom/chrome';
  assert.deepEqual(findBrowser({ ...options, env: { CHROME_BIN: path } }), { path, source: 'CHROME_BIN' });
  assert.deepEqual(findBrowser({ ...options, env: { CHROME_BIN: '', PLAYWRIGHT_BROWSERS_PATH: 'relative' } }),
    { path: '/usr/bin/google-chrome', source: 'system' });
});

test('system paths are platform-specific and precede Playwright', () => {
  const playwrightPath = cache + '/chromium-10/chrome-linux64/chrome';
  for (const path of ['/usr/bin/chromium', '/usr/bin/chromium-browser']) {
    assert.deepEqual(findBrowser({ ...linux, playwrightPath, isExecutable: available(path, playwrightPath),
      readDirectories: noScan }), { path, source: 'system' });
  }
  const path = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
  assert.deepEqual(findBrowser({ ...linux, platform: 'darwin', isExecutable: available(path), readDirectories: noScan }),
    { path, source: 'system' });
  const env = { ProgramFiles: 'D:\\Program Files', 'ProgramFiles(x86)': 'D:\\Program Files (x86)', LOCALAPPDATA: 'D:\\用户' };
  for (const root of Object.values(env)) {
    for (const app of ['Google/Chrome/Application/chrome.exe', 'Microsoft/Edge/Application/msedge.exe']) {
      const path = win32.join(root, app);
      assert.deepEqual(findBrowser({ platform: 'win32', env, isExecutable: available(path), readDirectories: noScan }),
        { path, source: 'system' });
    }
  }
});

test('the matching Playwright browser wins, then complete Chromium revisions sort numerically', () => {
  const older = cache + '/chromium-9/chrome-linux/chrome';
  const newer = cache + '/chromium-10/chrome-linux64/chrome';
  const shell = cache + '/chromium_headless_shell-99/chrome-headless-shell-linux64/chrome-headless-shell';
  const options = {
    ...linux, isExecutable: available(older, newer, shell, cache + '/chromium-12-beta/chrome-linux64/chrome'),
    readDirectories: (root: string) => {
      assert.equal(root, cache);
      return ['chromium-11', 'chromium-9', 'chromium-12-beta', 'chromium_headless_shell-99', 'chromium-10'];
    },
  };
  assert.deepEqual(findBrowser({ ...options, playwrightPath: older, readDirectories: noScan }),
    { path: older, source: 'playwright' });
  assert.deepEqual(findBrowser({ ...options, playwrightPath: shell }), { path: newer, source: 'cache' });
  assert.deepEqual(findBrowser({ ...options, isExecutable: available(older) }), { path: older, source: 'cache' });
  assert.equal(findBrowser({ ...options, isExecutable: available(shell) }), undefined);
});

test('cache enumeration ignores missing roots and files named like browser directories', t => {
  const root = join(temporaryDirectory(t), 'ms-playwright');
  const windows = process.platform === 'win32';
  const layout = windows ? 'chrome-win64/chrome.exe' : 'chrome-linux64/chrome';
  const path = join(root, 'chromium-1', layout);
  const options = {
    ...linux, platform: windows ? 'win32' : 'linux', env: { PLAYWRIGHT_BROWSERS_PATH: root },
    isExecutable: available(path, join(root, 'chromium-2', layout)),
  } as const;
  assert.equal(findBrowser(options), undefined);
  mkdirSync(join(root, 'chromium-1'), { recursive: true });
  writeFileSync(join(root, 'chromium-2'), '');
  assert.deepEqual(findBrowser(options), { path, source: 'cache' });
});

test('an absolute Playwright cache overrides the platform default and rejects stale driver paths', () => {
  const root = '/shared/浏览器 缓存';
  const path = root + '/chromium-5/chrome-linux64/chrome';
  const playwrightPath = cache + '/chromium-6/chrome-linux64/chrome';
  const options = {
    ...linux, env: { PLAYWRIGHT_BROWSERS_PATH: root }, playwrightPath, isExecutable: available(path, playwrightPath),
    readDirectories: (dir: string) => { assert.equal(dir, root); return ['chromium-5']; },
  };
  assert.deepEqual(findBrowser(options), { path, source: 'cache' });
  assert.equal(findBrowser({ ...options, isExecutable: available(playwrightPath) }), undefined);
  assert.throws(() => findBrowser({ ...options, env: { PLAYWRIGHT_BROWSERS_PATH: 'browsers' } }),
    /PLAYWRIGHT_BROWSERS_PATH/);
});

test('PLAYWRIGHT_BROWSERS_PATH=0 uses only an available package-local browser', () => {
  const root = '/opt/playwright-core/.local-browsers';
  const layout = '/chromium-5/chrome-linux64/chrome';
  const path = root + layout;
  const outside = cache + layout;
  const shell = root + '/chromium_headless_shell-5/chrome-headless-shell-linux64/chrome-headless-shell';
  const options = { ...linux, env: { PLAYWRIGHT_BROWSERS_PATH: '0' },
    isExecutable: available(path, outside, shell), readDirectories: noScan };
  assert.deepEqual(findBrowser({ ...options, playwrightPath: path }), { path, source: 'playwright' });
  for (const playwrightPath of [undefined, path.replace('-5/', '-6/'), outside, shell]) {
    assert.equal(findBrowser({ ...options, playwrightPath }), undefined);
  }
});

test('platform caches support current and legacy browser layouts', () => {
  const mac = '/Users/test/Library/Caches/ms-playwright';
  const app = 'Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing';
  for (const [platform, arch, root, layout] of [
    ['linux', 'x64', '/cache/ms-playwright', 'chrome-linux64/chrome'],
    ['linux', 'arm64', '/cache/ms-playwright', 'chrome-linux-arm64/chrome'],
    ['win32', 'x64', 'D:\\Local\\ms-playwright', 'chrome-win64/chrome.exe'],
    ['win32', 'x64', 'D:\\Local\\ms-playwright', 'chrome-win/chrome.exe'],
    ['darwin', 'arm64', mac, 'chrome-mac-arm64/' + app],
    ['darwin', 'x64', mac, 'chrome-mac-x64/' + app],
    ['darwin', 'x64', mac, 'chrome-mac/Chromium.app/Contents/MacOS/Chromium'],
  ] as const) {
    const path = platform === 'win32' ? win32.join(root, 'chromium-1', layout) : root + '/chromium-1/' + layout;
    const env = { LOCALAPPDATA: 'D:\\Local', XDG_CACHE_HOME: '/cache' };
    assert.deepEqual(findBrowser({ platform, arch, home: '/Users/test', env, isExecutable: available(path),
      readDirectories: (dir: string) => { assert.equal(dir, root); return ['chromium-1']; } }),
    { path, source: 'cache' });
  }
});
