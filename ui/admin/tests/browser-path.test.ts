import assert from 'node:assert/strict';
import { join } from 'node:path';
import test from 'node:test';
import { testBrowser } from './browser-path.ts';

// These overrides must fail before any browser is started, including in --SkipBrowser unit runs.
for (const binary of ['relative/chrome', process.execPath, join(import.meta.dirname, '用户 missing', 'chrome.exe')]) {
  test('invalid CHROME_BIN never falls back to a cached or system browser: ' + binary, () => {
    const env = { ...process.env, CHROME_BIN: binary, PLAYWRIGHT_BROWSERS_PATH: 'ignored' };
    assert.throws(() => testBrowser(env), /CHROME_BIN must be an absolute path to an executable Google Chrome/);
  });
}
