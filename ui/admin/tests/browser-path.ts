import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';

// Both UI builds run from temporary copies. Ask the original checkout's Python
// resolver to apply exactly the same product and checksum checks as package tests.
export function testBrowser(env: NodeJS.ProcessEnv = process.env) {
  const root = env.VASTARMORAI_BROWSER_PROJECT || resolve(import.meta.dirname, '../../..');
  const python = resolve(root, process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python');
  const result = execFileSync(python, ['-IB', resolve(root, 'scripts/chrome.py'), '--json'], {
    env, encoding: 'utf8', windowsHide: true, stdio: 'pipe',
  });
  const { path, product } = JSON.parse(result);
  if (!path || !product) throw new Error('Google Chrome is required. Set CHROME_BIN to the executable.');
  process.stdout.write(`${product} (${path})\n`);
  return path as string;
}
