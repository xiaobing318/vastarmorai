import { mount } from 'svelte';
import App from '../src/App.svelte';
import type { ResourceReport } from '../src/resources';
import '../src/app.css';

const settle = () => new Promise(resolve => setTimeout(resolve, 0));
function get(selector: string) {
  const element = document.querySelector<HTMLElement>(selector);
  if (!element) throw Error('Missing ' + selector + ' in ' + document.body.innerText.slice(0, 180));
  return element;
}
async function waitFor(selector: string) {
  const deadline = performance.now() + 5000;
  while (!document.querySelector(selector) && performance.now() < deadline) await settle();
  return get(selector);
}
function expect(condition: unknown, message: string) {
  if (!condition) throw Error(message);
}

function snapshot(): ResourceReport {
  const now = Date.now() / 1000;
  const gib = 1024 ** 3;
  return {
    intervalSeconds: 5, stale: false,
    samples: Array.from({ length: 180 }, (_, i) => {
      const at = now - 5 * (179 - i);
      return {
        at, cpuPercent: i % 100, logicalCpus: 24,
        ramUsed: 24 * gib, ramAvailable: 40 * gib, ramTotal: 64 * gib,
        readBps: 0, writeBps: null, volumes: [{ roles: ['data', 'models'], free: 99 * gib, total: 120 * gib }],
        gpus: ['01', '03', '05'].map(id => ({
          pci: '0000:' + id + ':00.0', vramTotal: 24 * gib, vramUsed: i * gib / 10,
          usage: i % 85, powerWatts: 130, temperature: 45, hotspot: 55,
          memoryTemperature: null, linkSpeed: '32 GT/s', linkWidth: 16,
        })),
        models: [{
          at, role: 'main', name: 'demo-model', generation: 'a', status: 'loaded',
          active: 1, queued: 0, slots: 8, used: 6500, context: 65536, highWater: 3100,
          generationTps: 12, promptTps: 123, nativePromptTps: 150, nativeGenerationTps: 32,
        }, {
          at, role: 'main', name: 'sleeping-model', status: i < 120 ? 'loaded' : 'sleeping',
          generation: 'b', generationTps: i < 120 ? 14 : 999,
        }, { at, role: 'embedding', name: 'demo-model', status: 'loaded', slots: 4, context: 16384 }],
      };
    }),
    servicesAt: now, servicesStale: false, services: [{ id: 'gateway', status: 'ready', restarts: 0 }],
    requestsAt: now, requestsStale: false,
    requests: Array.from({ length: 21 }, (_, i) => ({
      at: now - i, route: i ? 'mcp' : 'llama_completion', outcome: i ? 'complete' : 'error',
      status: i ? 200 : 503, durationMs: 10 + i, requestBytes: 512, responseBytes: 1024,
    })),
  };
}

const prefix = '/vastarmorai/admin/api';
const reads: RequestInit[] = [];
let hidden = false;
let waiting: Promise<Response> | undefined;
let report = snapshot();
Object.defineProperty(document, 'hidden', { get: () => hidden });
function visibility(value: boolean) {
  hidden = value;
  document.dispatchEvent(new Event('visibilitychange'));
}
window.fetch = async (url, options = {}) => {
  if (url === prefix + '/session') return Response.json({ authenticated: true, csrfToken: 'test' });
  if (url === prefix + '/services') return Response.json({ services: [], revision: 'test',
    configuredKeys: {}, autoEngineCatalog: [], defaultAutoEngineOrder: [] });
  if (url === prefix + '/resources') {
    reads.push(options);
    return waiting ?? Response.json(report);
  }
  throw Error('Unexpected request ' + url);
};

async function exercise() {
  localStorage.setItem('vastarmorai.admin.language', 'zh');
  mount(App, { target: get('#app') });
  const services = await waitFor('nav [data-page=services]');
  const resources = get('nav [data-page=resources]');
  expect(!reads.length && resources.textContent === '资源监控' &&
    resources.nextElementSibling === get('nav [data-page=usage]'), 'Unexpected tab order or initial poll');
  services.focus();
  services.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
  await waitFor('.res-requests td');
  expect(document.activeElement === resources && resources.ariaSelected === 'true', 'Keyboard tab selection failed');
  expect(reads.length === 1 && reads[0].method === 'GET' && reads[0].cache === 'no-store' &&
    reads[0].credentials === 'same-origin' && !reads[0].body, 'Unauthenticated or cacheable resource read');
  const page = get('.resource-page');
  expect([...page.querySelectorAll('h2')].map(h => h.textContent).join() ===
    '主机,显卡,模型与吞吐,服务状态,最近请求', 'Incorrect resource section order');
  expect(document.querySelectorAll('.res-gpu').length === 3 && page.textContent?.includes('32 GT/s × 16'),
    'Missing GPU or PCIe telemetry');
  const mode = (field: string) => get('.res-gpu-mode input[value=' + field + ']') as HTMLInputElement;
  for (const [field, value] of [['vramUsed', '17.9 GiB'], ['powerWatts', '130 W'], ['usage', '9%']]) {
    const control = mode(field);
    control.focus();
    control.click();
    await settle();
    const readings = document.querySelectorAll<HTMLInputElement>('.res-gpu input[type=range]');
    expect(control.checked && document.activeElement === control && readings.length === 3 &&
      [...readings].every(input => input.ariaValueText?.endsWith(value)), 'Wrong GPU trend for ' + field);
  }
  expect(page.textContent?.includes('6,500') && page.textContent.includes('65,536') &&
    page.textContent.includes('3,100 tokens') && !page.textContent.includes('999 tok/s'),
    'Context accounting or sleeping metrics are incorrect');
  const compact = page.querySelectorAll('.res-model.compact');
  expect(get('.res-model h3').textContent === '主模型 · demo-model' &&
    get('.res-model input[aria-label="主模型 · demo-model 预填吞吐"]').ariaValueText?.endsWith('123 tok/s') &&
    compact[1]?.querySelector('h3')?.textContent === '嵌入模型 · demo-model',
    'Model titles and throughput labels must distinguish roles even for identical names');
  expect(compact.length === 2 && !compact[1].querySelector('svg') && compact[1].textContent?.includes('16,384 tokens') &&
    compact[1].textContent.includes('槽位 4'), 'Status-only model lost known limits or kept empty charts');
  get('.res-model details summary').click();
  await settle();
  expect(get('.res-model details input').ariaValueText?.endsWith('14 tok/s'), 'Missing historical throughput');
  const rows = document.querySelectorAll('.res-requests tbody tr');
  expect(rows.length === 20 && rows[0].textContent?.includes('503') && rows[19].textContent?.includes('29 ms'),
    'Requests were reordered or the last-20 limit was lost');
  const cpu = get('input[aria-label=CPU]') as HTMLInputElement;
  expect(cpu.max === '179' && get('.res-period [aria-pressed=true]').textContent?.trim() === '15 分钟',
    'The initial trend must show 15 minutes');
  cpu.focus();
  cpu.stepDown();
  cpu.dispatchEvent(new Event('input', { bubbles: true }));
  await settle();
  expect(cpu.ariaValueText?.endsWith('78%') && cpu.parentElement?.textContent?.includes('78%'),
    'Keyboard-accessible point inspection failed');
  get('.res-period button').click();
  await settle();
  expect(cpu.max === '12', 'One-minute trend did not retain the correct range');

  frameElement!.setAttribute('width', '390');
  get('.language-switch [lang=en]').click();
  await settle();
  expect(innerWidth === 390 && document.documentElement.scrollWidth <= innerWidth, 'Mobile layout escaped its viewport');
  expect(resources.textContent === 'Resources' && get('.res-period [aria-pressed=true]').textContent?.trim() === '1 min' &&
    page.textContent?.includes('Recent requests') && page.textContent.includes('Sleeping') &&
    page.textContent.includes('Main model · demo-model') && page.textContent.includes('Embedding model · demo-model'),
    'Language switch lost the current window or failed to translate content');
  mode('powerWatts').click();
  await settle();
  expect(get('.res-gpu input[type=range]').ariaLabel?.endsWith('Power') &&
    get('.res-gpu-mode').scrollWidth <= get('.res-gpu-mode').clientWidth,
    'GPU controls do not fit the mobile viewport');

  const delayed = Promise.withResolvers<Response>();
  waiting = delayed.promise;
  visibility(false);
  visibility(false);
  expect(reads.length === 2, 'Overlapping requests');
  visibility(true);
  expect(reads[1].signal?.aborted, 'Hidden workspace kept a snapshot request running');
  waiting = undefined;
  report = { ...snapshot(), requestsStale: true };
  visibility(false);
  await waitFor('.res-stamp.old');
  delayed.resolve(Response.json({ error: 'expired' }, { status: 401 }));
  await settle();
  expect(page.isConnected && document.querySelectorAll('.res-stamp.old').length === 1 &&
    get('.res-stamp.old').textContent?.includes('Last known') && get('.res-requests td'),
    'A stale read signed out the user or a failed request feed erased valid readings');
  const leaving = Promise.withResolvers<Response>();
  waiting = leaving.promise;
  visibility(false);
  services.click();
  await settle();
  expect(reads.at(-1)?.signal?.aborted && !page.isConnected, 'Leaving resources did not cancel the active read');
  leaving.resolve(Response.json(snapshot()));
  waiting = Promise.resolve(Response.json({ error: 'expired' }, { status: 401 }));
  resources.click();
  await waitFor('.login-wrap');
  expect(!document.querySelector('.resource-page'), 'Session expiry left telemetry visible');
}

try {
  await exercise();
  parent.document.querySelector('#result')!.textContent = 'passed';
} catch (error) {
  parent.document.querySelector('#result')!.textContent = String(error);
} finally {
  navigator.sendBeacon('/tests/layout-complete');
}
