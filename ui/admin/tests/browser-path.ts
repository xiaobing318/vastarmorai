import { accessSync, constants, readdirSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { posix, win32 } from 'node:path';

type Browser = { path: string; source: 'CHROME_BIN' | 'system' | 'playwright' | 'cache' };
type Options = {
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  arch?: string;
  home?: string;
  playwrightPath?: string;
  isExecutable?: (file: string) => boolean;
  readDirectories?: (root: string) => string[];
};

function executable(file: string) {
  try {
    if (!statSync(file).isFile()) return false;
    accessSync(file, constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

function directories(root: string) {
  try {
    return readdirSync(root, { withFileTypes: true }).filter(entry => entry.isDirectory()).map(entry => entry.name);
  } catch {
    return [];
  }
}

// Playwright switched from Chromium to Chrome for Testing. Only consider full browsers.
function layouts(platform: NodeJS.Platform, arch: string): string[] {
  switch (platform) {
    case 'linux':
      return [arch === 'arm64' ? 'chrome-linux-arm64/chrome' : 'chrome-linux64/chrome', 'chrome-linux/chrome'];
    case 'win32':
      return ['chrome-win64/chrome.exe', 'chrome-win/chrome.exe'];
    case 'darwin':
      return [`chrome-mac-${arch}/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing`,
        'chrome-mac/Chromium.app/Contents/MacOS/Chromium'];
    default:
      return [];
  }
}

export function findBrowser({
  env = process.env, platform = process.platform, arch = process.arch, home = homedir(), playwrightPath,
  isExecutable = executable, readDirectories = directories,
}: Options = {}): Browser | undefined {
  const path = platform === 'win32' ? win32 : posix;
  // On Windows X_OK only checks existence, and a rooted path may still depend on the current drive.
  const absolute = (file: string) => path.isAbsolute(file) && (platform !== 'win32' || path.parse(file).root.length > 1);
  const specified = env.CHROME_BIN;
  if (specified) {
    if (!absolute(specified) || (platform === 'win32' && !/\.(exe|com)$/i.test(specified)) || !isExecutable(specified)) {
      throw new Error(`CHROME_BIN must be an absolute path to an executable browser: ${specified}`);
    }
    return { path: specified, source: 'CHROME_BIN' };
  }

  let system: string[];
  let cache: string;
  switch (platform) {
    case 'win32':
      system = [env.ProgramFiles, env['ProgramFiles(x86)'], env.LOCALAPPDATA].flatMap(root =>
        root && absolute(root) ? ['Google/Chrome/Application/chrome.exe', 'Microsoft/Edge/Application/msedge.exe']
          .map(file => path.join(root, file)) : []);
      cache = env.LOCALAPPDATA || path.join(home, 'AppData', 'Local');
      break;
    case 'darwin':
      system = ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'];
      cache = path.join(home, 'Library', 'Caches');
      break;
    case 'linux':
      system = ['/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser'];
      cache = env.XDG_CACHE_HOME || path.join(home, '.cache');
      break;
    default:
      return;
  }
  const installed = system.find(isExecutable);
  if (installed) return { path: installed, source: 'system' };

  const root = env.PLAYWRIGHT_BROWSERS_PATH || path.join(cache, 'ms-playwright');
  if (root !== '0' && !absolute(root)) {
    throw new Error('Use an absolute Playwright cache directory (PLAYWRIGHT_BROWSERS_PATH) or set CHROME_BIN.');
  }

  const files = layouts(platform, arch);
  const revision = /^chromium-([0-9]+)$/;
  // A shared cache may allow execution of a known file without granting permission to list it.
  if (playwrightPath && absolute(playwrightPath)) {
    const parts = (root === '0' ? path.normalize(playwrightPath) : path.relative(root, playwrightPath)).split(path.sep);
    const index = root === '0' ? parts.lastIndexOf('.local-browsers') + 1 : 0;
    if ((root !== '0' || index > 0) && revision.test(parts[index]) &&
        files.includes(parts.slice(index + 1).join('/')) && isExecutable(playwrightPath)) {
      return { path: playwrightPath, source: 'playwright' };
    }
  }
  if (root === '0') return;
  const revisions = readDirectories(root).filter(name => revision.test(name))
    .sort((a, b) => Number(b.slice('chromium-'.length)) - Number(a.slice('chromium-'.length)));
  for (const name of revisions) {
    for (const file of files) {
      const candidate = path.join(root, name, file);
      if (isExecutable(candidate)) return { path: candidate, source: 'cache' };
    }
  }
}

export function testBrowser(playwrightPath?: string) {
  const browser = findBrowser({ playwrightPath });
  if (browser) process.stdout.write(`Chromium (${browser.source}): ${browser.path}\n`);
  return browser?.path;
}
