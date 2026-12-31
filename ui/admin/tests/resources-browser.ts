import { flushSync, mount, unmount } from 'svelte';
import App from '../src/App.svelte';
import ResourceModel from '../src/ResourceModel.svelte';
import type { MonitorSettings, MonitorValues, ResourceReport } from '../src/resources';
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

const measure = parent.location.search === '?measure';
const defaults: MonitorValues = { windowMinutes: 5, intervalMs: 500 };
const config: MonitorSettings = {
  settings: measure ? { windowMinutes: 10, intervalMs: 100 } : defaults,
  defaults, ranges: { windowMinutes: { min: 1, max: 10, step: 1 }, intervalMs: { min: 100, max: 5000, step: 100 } },
  revision: 'r1', activeRevision: 'r1', invalid: false,
};
let revision = 1;
let settingsDown = false;
let pendingSave: Promise<void> | undefined;
let checks = 0;
let tick = 0;
let epoch = 0;
function snapshot(delta = false): ResourceReport {
  const { windowMinutes, intervalMs } = config.settings;
  const intervalSeconds = intervalMs / 1000;
  // Collection runs on the wall clock, independently of the browser. A late
  // poll receives every due sample and an early poll can receive none.
  const previous = tick;
  if (!delta) {
    epoch = Date.now();
    tick = 0;
  } else {
    tick = Math.max(previous, Math.floor((Date.now() - epoch) / intervalMs));
  }
  const now = (epoch + tick * intervalMs) / 1000;
  const count = Math.floor(windowMinutes * 60 / intervalSeconds);
  const size = delta ? Math.min(count, tick - previous) : count;
  const gib = 1024 ** 3;
  return {
    windowMinutes, intervalSeconds, stale: false, cursor: config.revision + '.' + tick,
    snapshotAt: now, reset: !delta, revision: config.revision,
    storage: { state: 'ok', lastWriteAt: now, dropped: 0 },
    samples: Array.from({ length: size }, (_, j) => {
      const i = count + tick - size + j;
      const atMs = epoch + (i - count + 1) * intervalMs;
      const at = atMs / 1000;
      const observed = (atMs - i % Math.round(5000 / intervalMs) * intervalMs) / 1000;
      const liveIntervalMs = Math.max(200, intervalMs);
      const slotTick = intervalMs === 100 ? i - i % 2 : i;
      const liveAt = (atMs - (i - slotTick) * intervalMs) / 1000;
      const sleeping = i >= count * .75;
      return {
        at, intervalMs, cpuPercent: i % 100, logicalCpus: 24,
        ramUsed: (24 + i % 4) * gib, ramAvailable: 40 * gib, ramTotal: 64 * gib,
        readBps: i % 72, writeBps: measure ? i % 100 : null,
        volumesAt: observed, volumes: [{ roles: ['data', 'models'], free: 99 * gib, total: 120 * gib }],
        gpus: ['01', '03', '05'].map(id => ({
          pci: '0000:' + id + ':00.0', vramTotal: 24 * gib, vramUsed: (i % 200) * gib / 10,
          usage: i % 85, powerWatts: 130, temperature: 45, hotspot: 55,
          memoryTemperature: null, linkSpeed: '32 GT/s', linkWidth: 16, linkAt: observed,
        })),
        models: [{
          at: observed, slotsAt: at, statusAt: observed, role: 'main', name: 'demo-model', generation: 'a', status: 'loaded',
          active: 0, queued: 0, slots: 8, used: null, context: 65536, highWater: 3100,
          generationTps: 0, promptTps: 0, nativePromptTps: 150, nativeGenerationTps: 32,
          liveStatus: 'live', liveAt, liveIntervalMs,
          livePromptWindowMs: Math.max(3000, intervalMs), liveGenerationWindowMs: Math.max(2500, intervalMs),
          livePromptTps: measure ? slotTick % 120 : 123, liveGenerationTps: measure ? 12 + slotTick % 7 : 12,
          liveActive: 1, liveUsed: 6500,
          idleCached: 2048, idleReportedSlots: 5,
        }, {
          at: observed, statusAt: observed, role: 'main', name: 'sleeping-model', status: sleeping ? 'sleeping' : 'loaded',
          generation: 'b', generationTps: sleeping ? 999 : 14, liveStatus: sleeping ? 'sleep' : 'disabled',
        }, {
          at: observed, statusAt: observed, role: 'embedding', name: 'demo-model', generation: 'c', status: 'loaded',
          slots: 8, context: 32768, active: 1, queued: 2, highWater: 960,
          promptTps: measure ? Math.floor(observed) % 90 : 81, nativePromptTps: 190,
          liveStatus: 'live', liveAt, liveIntervalMs, livePromptWindowMs: Math.max(3000, intervalMs),
          livePromptTps: measure ? slotTick % 80 : 48, liveActive: 2, liveUsed: 2048,
          idleCached: 0, idleReportedSlots: 6,
        }],
      };
    }),
    servicesAt: now, servicesStale: false, services: [{ id: 'gateway', status: 'ready', restarts: 0 }],
    requestsAt: now, requestsStale: false,
    requests: Array.from({ length: 21 }, (_, i) => ({
      previousRun: i >= 18,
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
let sent: number | undefined;
let deltas = 0;
function change(settings: MonitorValues) {
  config.settings = settings;
  config.revision = config.activeRevision = 'r' + ++revision;
  report = snapshot();
}
Object.defineProperty(document, 'hidden', { get: () => hidden || (measure && document.visibilityState !== 'visible') });
function visibility(value: boolean) {
  hidden = value;
  document.dispatchEvent(new Event('visibilitychange'));
}
window.fetch = async (url, options = {}) => {
  if (url === prefix + '/session') return Response.json({ authenticated: true, csrfToken: 'test' });
  if (url === prefix + '/services') return Response.json({ services: [], revision: 'test',
    snapshotAt: Date.now() / 1000, materialsStatus: 'disabled',
    configuredKeys: {}, autoEngineCatalog: [], defaultAutoEngineOrder: [] });
  if (url === prefix + '/resource-settings') {
    if (options.method === 'PUT') {
      expect(new Headers(options.headers).get('X-CSRF-Token') === 'test', 'No CSRF token');
      const body = JSON.parse(String(options.body));
      if (body.revision !== config.revision) return Response.json({ error: 'stale_revision' }, { status: 409 });
      if (pendingSave) await pendingSave;
      change(body.settings);
    } else {
      checks++;
      if (settingsDown) return Response.json({ error: 'settings_unavailable' }, { status: 503 });
    }
    return Response.json(config);
  }
  if (url === prefix + '/resources?cursor=' + report.cursor) {
    reads.push(options);
    deltas++;
    if (measure) {
      report = snapshot(true);
      const response = Response.json(report);
      sent = report.samples?.length ? performance.now() : undefined;
      return response;
    }
    return waiting ?? Response.json({ ...report, reset: false, samples: [] });
  }
  if (url === prefix + '/resources') {
    reads.push(options);
    return waiting ?? Response.json(report);
  }
  throw Error('Unexpected request ' + url);
};

async function checkModelLayout() {
  const target = document.createElement('div');
  target.className = 'resource-page';
  target.style.cssText = 'position:fixed;inset:0 auto auto 0;visibility:hidden';
  document.body.append(target);
  try {
    for (const language of ['zh', 'en']) {
      const t = (zh: string, en: string) => language === 'zh' ? zh : en;
      for (const width of [1067, 360]) {
        target.style.width = width + 'px';
        for (const role of ['main', 'embedding'] as const) {
          const name = role === 'main' ? t('主模型', 'Main model') + ' · Qwen3.8-27B'
            : t('嵌入模型', 'Embedding model') + ' · Qwen3-VL-Embedding-8B';
          const offsets = [];
          for (const liveStatus of ['live', 'partial', 'waiting'] as const) {
            const full = liveStatus === 'live';
            const component = mount(ResourceModel, {target, props: {
              t, name, status: t('已加载', 'Loaded'), samples: [{at: 100}], now: 100, seconds: 300, hostOld: false,
              model: { role, name, status: 'loaded', at: 99, statusAt: 99, liveStatus, liveAt: 100,
                slots: 8, liveIntervalMs: 500, liveActive: full ? 8 : 0 },
              scheduling: { parallelLimit: 6, parallelForeground: full ? 2 : 12, parallelBudget: full ? 6 : 0,
                parallelForegroundWaiting: full ? 0 : 10,
                parallelTarget: full ? 6 : 0, parallelActive: full ? 6 : 0, parallelBatch: 5,
                parallelReasonCode: full ? 'automatic' : 'foreground_pressure' },
            }});
            try {
              flushSync();
              const header = target.querySelector('header')!;
              const chart = target.querySelector('.res-plot')!;
              const lastStamp = header.querySelector('.res-stamp:last-child')!;
              offsets.push([chart.getBoundingClientRect().top, lastStamp.getBoundingClientRect().top].join());
              expect(header.scrollWidth <= header.clientWidth, 'Model header overflow ' + [language, width, role]);
            } finally {
              await unmount(component);
            }
          }
          expect(new Set(offsets).size === 1, 'Moving model charts ' + [language, width, role, offsets]);
        }
      }
    }
  } finally {
    target.remove();
  }
}

async function exercise() {
  localStorage.setItem('vastarmorai.admin.language', 'zh');
  mount(App, { target: get('#app') });
  const services = await waitFor('nav [data-page=mcp]');
  const resources = get('nav [data-page=resources]');
  expect(!reads.length && resources.textContent === '资源监控' &&
    resources.nextElementSibling === get('nav [data-page=usage]'), 'Unexpected tab order or initial poll');
  services.focus();
  services.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
  await waitFor('.res-requests td');
  expect(document.activeElement === resources && resources.ariaSelected === 'true', 'Keyboard tab selection failed');
  expect(reads.length >= 1 && reads[0].method === 'GET' && reads[0].cache === 'no-store' &&
    reads[0].credentials === 'same-origin' && !reads[0].body, 'Unauthenticated or cacheable resource read');
  if (measure) return measureTrends();
  await checkModelLayout();
  if (parent.location.search === '?slots') return;
  const page = get('.resource-page');
  expect([...page.querySelectorAll('h2')].map(h => h.textContent).join() ===
    '主机,显卡,模型与吞吐,最近请求' && !page.textContent?.includes('gateway'),
    'Incorrect resource sections or duplicate service status');
  expect(document.querySelectorAll('.res-gpu').length === 3 && page.textContent?.includes('32 GT/s × 16'),
    'Missing GPU or PCIe telemetry');
  const mode = (field: string) => get('.res-gpu-mode input[value=' + field + ']') as HTMLInputElement;
  for (const [field, value] of [['vramUsed', '19.9 GiB'], ['powerWatts', '130 W'], ['usage', '4%']]) {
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
    get('.res-model input[aria-label="主模型 · demo-model 实时预填吞吐"]').ariaValueText?.endsWith('123 tok/s') &&
    get('.res-model input[aria-label="主模型 · demo-model 实时生成吞吐"]').ariaValueText?.endsWith('12 tok/s') &&
    get('.res-model-grid').textContent?.includes('2,500 ms') &&
    get('.res-model-grid').textContent?.includes('2,048 tokens') &&
    get('.res-model-grid').textContent?.includes('5 / 7') &&
    get('.res-model-grid').textContent?.includes('9.9%') &&
    get('input[aria-label="嵌入模型 · demo-model 输入吞吐"]').ariaValueText?.endsWith('81 tok/s') &&
    get('input[aria-label="嵌入模型 · demo-model 忙槽输入速率"]').ariaValueText?.endsWith('48 tok/s'),
    'Model titles and throughput labels must distinguish roles even for identical names');
  const embedding = page.querySelectorAll('.res-model')[2];
  expect(compact.length === 1 && embedding.querySelectorAll('svg').length === 2 &&
    embedding.textContent?.includes('2,048') && embedding.textContent.includes('32,768') &&
    embedding.textContent.includes('6.3%') && !embedding.textContent.includes('生成'),
    'Embedding charts should show input, the shared context pool and no generated tokens');
  get('.res-model.compact details summary').click();
  await waitFor('.res-model.compact details input');
  expect(get('.res-model.compact details input').ariaValueText?.endsWith('14 tok/s'), 'Missing historical throughput');
  const rows = document.querySelectorAll('.res-requests tbody tr');
  expect(rows[19]?.textContent?.includes('重启前') && !rows[0]?.textContent?.includes('重启前'),
    'Restored request history should be distinguishable from live rows');
  expect(rows.length === 20 && rows[0].textContent?.includes('503') && rows[19].textContent?.includes('29 ms'),
    'Requests were reordered or the last-20 limit was lost');
  const cpu = get('input[aria-label=CPU]') as HTMLInputElement;
  const minutes = get('[name=windowMinutes]') as HTMLInputElement;
  const seconds = get('[name=intervalSeconds]') as HTMLInputElement;
  const apply = get('.res-settings button.primary') as HTMLButtonElement;
  expect(+cpu.max > 100 && minutes.value === '5' && seconds.value === '0.5', 'Incorrect defaults');
  cpu.focus();
  const latest = cpu.ariaValueText;
  cpu.stepDown();
  cpu.dispatchEvent(new Event('input', { bubbles: true }));
  await settle();
  expect(cpu.ariaValueText !== latest && cpu.parentElement?.textContent?.includes(cpu.ariaValueText!),
    'Keyboard-accessible point inspection failed');
  function edit(field: HTMLInputElement, value: string) {
    field.value = value;
    field.dispatchEvent(new Event('input', { bubbles: true }));
  }
  edit(minutes, '11');
  edit(seconds, '0.15');
  expect(!minutes.checkValidity() && !seconds.checkValidity(), 'Invalid range or step accepted');
  edit(minutes, '1');
  edit(seconds, '0.1');
  await settle();
  const deadline = performance.now() + 3000;
  while (!deltas && performance.now() < deadline) await settle();
  expect(deltas && minutes.value === '1' && seconds.value === '0.1', 'Incremental refresh dropped draft');
  change({ windowMinutes: 7, intervalMs: 500 });
  apply.click();
  await waitFor('.res-settings .warning button');
  expect(minutes.value === '1' && seconds.value === '0.1' && apply.disabled, 'Conflict lost draft');
  get('.res-settings .warning button:last-child').click();
  await settle();
  const saving = Promise.withResolvers<void>();
  pendingSave = saving.promise;
  apply.click();
  await waitFor('.res-model .res-stamp.old');
  expect(get('.res-model').textContent?.includes('实时读数已过期') &&
    get('.res-model-grid .res-cell:nth-child(2) strong').textContent === '—' &&
    get('.res-model-grid').textContent?.includes('原生均值 32 tok/s') &&
    embedding.querySelector('.res-model-grid .res-cell:first-child strong')?.textContent === '81 tok/s' &&
    embedding.querySelector('.res-model-grid .res-cell:nth-child(2) strong')?.textContent === '—',
    'Live expiry did not survive a delayed settings save');
  pendingSave = undefined;
  saving.resolve();
  await waitFor('.res-settings .saved');
  expect(config.settings.windowMinutes === 1 && config.settings.intervalMs === 100, '0.1s did not apply');
  edit(minutes, '2');
  settingsDown = true;
  visibility(true);
  visibility(false);
  await waitFor('.res-settings-error button');
  expect(apply.matches(':disabled') && minutes.value === '2', 'Missing settings allowed writes or erased the draft');
  settingsDown = false;
  config.invalid = true;
  get('.res-settings-error button').click();
  await waitFor('.res-settings .invalid-file');
  expect(get('.res-settings').textContent?.includes('resource-monitor.json') &&
    minutes.value === '2', 'Broken settings file not protected');
  config.invalid = false;
  config.revision = 'repaired';
  config.settings = { windowMinutes: 4, intervalMs: 100 };
  get('.res-settings .recheck').click();
  await waitFor('.res-settings .warning button');
  expect(apply.disabled && minutes.value === '2', 'Recheck discarded an edit or accepted a stale revision');
  get('.res-settings .warning button').click();
  await settle();
  expect(!apply.disabled && minutes.value === '4', 'Repaired settings require an explicit apply action');
  const before = checks;
  const countBefore = deltas;
  const until = performance.now() + 3000;
  while (deltas === countBefore && performance.now() < until) await settle();
  expect(deltas > countBefore && checks === before, 'Disk revision caused a settings request loop');
  get('.res-settings .actions button:first-child').click();
  await settle();
  expect(minutes.value === '5' && seconds.value === '0.5' && config.settings.intervalMs === 100, 'Reset wrote the file');
  edit(minutes, '1');
  edit(seconds, '5');
  await settle();
  apply.click();
  await waitFor('.res-settings .saved');
  await settle();
  expect(cpu.max === '11' && config.settings.intervalMs === 5000, 'One-minute trend has wrong number of readings');

  frameElement!.setAttribute('width', '390');
  get('.language-switch [lang=en]').click();
  await settle();
  expect(innerWidth === 390 && document.documentElement.scrollWidth <= innerWidth, 'Mobile layout escaped its viewport');
  expect(resources.textContent === 'Resources' && minutes.value === '1' && page.textContent?.includes('Sampling interval') &&
    page.textContent?.includes('Recent requests') && page.textContent.includes('Sleeping') &&
    page.textContent.includes('Main model · demo-model') && page.textContent.includes('Embedding model · demo-model') &&
    embedding.textContent?.includes('Input throughput') && embedding.textContent.includes('Active slot input rate'),
    'Language switch lost the current window or failed to translate content');
  mode('powerWatts').click();
  await settle();
  expect(get('.res-gpu input[type=range]').ariaLabel?.endsWith('Power') &&
    get('.res-gpu-mode').scrollWidth <= get('.res-gpu-mode').clientWidth,
    'GPU controls do not fit the mobile viewport');

  const delayed = Promise.withResolvers<Response>();
  const count = reads.length;
  waiting = delayed.promise;
  visibility(false);
  visibility(false);
  expect(reads.length === count + 1, 'Overlapping requests');
  visibility(true);
  expect(reads[count].signal?.aborted, 'Hidden workspace kept a snapshot request running');
  waiting = undefined;
  report = { ...snapshot(), requestsStale: true, storage: { state: 'degraded', dropped: 3, lastWriteAt: null } };
  visibility(false);
  await waitFor('.res-stamp.old');
  delayed.resolve(Response.json({ error: 'expired' }, { status: 401 }));
  await settle();
  expect(page.isConnected && document.querySelectorAll('.res-stamp.old').length === 1 &&
    get('.res-stamp.old').textContent?.includes('Last known') && get('.res-requests td'),
    'A stale read signed out the user or a failed request feed erased valid readings');
  expect(get('.res-storage').textContent?.includes('Dropped records') &&
    page.textContent?.includes('Monitoring continues in memory'), 'Database failure is invisible');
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

// Opt in with ?measure. Record the first 100 updates, including slow ones.
// Separate layout work from the browser's next two animation frames. A
// throttled renderer can delay many callbacks until the same frame.
async function measureTrends() {
  const layout: number[] = [], frames: number[] = [], ticks: number[] = [];
  let delivered = 0, largest = 0, missing = 0;
  let hiddenCount = 0, frame = 0, last = performance.now();
  function track() {
    const now = performance.now();
    ticks.push(now - last);
    last = now;
    frame = requestAnimationFrame(track);
  }
  frame = requestAnimationFrame(track);
  function changed() {
    if (document.visibilityState !== 'visible') hiddenCount++;
  }
  document.addEventListener('visibilitychange', changed);
  const observer = new MutationObserver(() => {
    if (sent === undefined || layout.length >= 100) return;
    const started = sent;
    sent = undefined;
    // Force pending layout before recording the DOM update duration.
    document.querySelector('.res-host-grid')!.getBoundingClientRect();
    layout.push(performance.now() - started);
    const size = report.samples?.length ?? 0;
    delivered += size;
    largest = Math.max(largest, size);
    const expected = report.samples?.at(-1)?.models?.[0].liveGenerationTps;
    if (get('.res-model-grid .res-cell:nth-child(2) strong').textContent !== expected + ' tok/s') missing++;
    const embedding = report.samples?.at(-1)?.models?.[2];
    const cells = document.querySelectorAll('.res-model-grid')[1]?.querySelectorAll('.res-cell strong');
    if (cells?.[0].textContent !== embedding?.promptTps + ' tok/s' ||
      cells?.[1].textContent !== embedding?.livePromptTps + ' tok/s') missing++;
    requestAnimationFrame(() => requestAnimationFrame(() => frames.push(performance.now() - started)));
  });
  observer.observe(get('.res-host-grid .res-cell svg path[stroke=currentColor]'), {
    attributes: true, attributeFilter: ['d'],
  });
  const started = performance.now();
  while (frames.length < 100 && performance.now() - started < 30000) {
    await new Promise(resolve => setTimeout(resolve, 100));
  }
  observer.disconnect();
  cancelAnimationFrame(frame);
  document.removeEventListener('visibilitychange', changed);
  const summary = (values: number[]) => {
    if (!values.length) return 'none';
    values.sort((a, b) => a - b);
    const p = (q: number) => values[Math.ceil(values.length * q) - 1].toFixed(2);
    return values.length + ' observations, median ' + p(.50) + ' ms, P95 ' + p(.95) + ' ms';
  };
  const metrics = parent.document.createElement('p');
  metrics.textContent = '6000 samples, 3 GPUs, 10 Hz. Layout ' + summary(layout) +
    '. Two frames ' + summary(frames) + '. Frame interval ' + summary(ticks) +
    '. Visibility ' + document.visibilityState + ', hidden ' + hiddenCount + ' times. ' +
    delivered + ' samples, largest delta ' + largest + ', missing live readings ' + missing + '.';
  parent.document.querySelector('#result')!.after(metrics);
  visibility(true);
  expect(!hiddenCount && frames.length === 100, 'Incomplete foreground measurement');
  expect(!missing, 'Live readings missing during measurement');
}

try {
  await exercise();
  parent.document.querySelector('#result')!.textContent = 'passed';
} catch (error) {
  parent.document.querySelector('#result')!.textContent = String(error);
} finally {
  navigator.sendBeacon('/tests/layout-complete');
}
